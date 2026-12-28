# Copyright (c) 2026 ByteDance Ltd. and/or its affiliates
# SPDX-License-Identifier: MIT

"""Zero-ULP performance optimizations for FSDP2 CPU-offloaded training on VeOmni.

Applies symmetrically to both default and invariant ``model_engine: veomni``
arms with zero change to forward/backward model arithmetic:

1. **Auto-derived physical-core thread scoping & GPU-NUMA socket pinning**
   (:func:`optimal_cpu_offload_threads`, :func:`optimal_pipelined_cpu_adamw_threads`,
   :func:`apply_gpu_numa_affinity`, :func:`_scoped_cpu_threads`):
   derives ``max(1, physical_cores // local_world_size)`` and pins each GPU rank's
   threads (including existing OpenMP/worker threads) to the physical cores of its
   GPU's PCIe NUMA socket via sysfs without reading or mutating environment
   variables (Decision 0011), eliminating cross-socket UPI thrashing on params,
   grads, optimizer states, and HtoD/DtoH PCIe DMA while scoping
   ``torch.set_num_threads`` only to CPU offload work.
2. **Bit-exact 0-ULP async pinned double-buffered gradient accumulation**
   (:class:`_AsyncCpuGradAccumulator`, :func:`install_fsdp2_async_grad_acc_patch`,
   :func:`drain_async_cpu_grad_acc`):
   eliminates per-parameter blocking ``cudaStreamSynchronize``, pageable host
   ``mmap``/page-fault/``munmap`` contention, and single-threaded main-thread
   ``grad += new_grad`` stalls on micro-batch 2+ under FSDP2 ``CPUOffloadPolicy``
   by issuing a single flat async D2H copy into a bounded reusable pinned pool
   and running deterministic FIFO FP32 ``dst.add_(src)`` on a single per-process
   background worker thread, drained in ``FSDPParamGroup.finalize_backward`` and
   defensively before ``clip_grad_norm_``, ``optimizer.step()``, and
   ``optimizer.zero_grad()``.
3. **Bit-exact 0-ULP forward-order cross-step pipelined CPU ``AdamW``**
   (:class:`_FsdpForwardOrderTracker`, :class:`_ForwardPipelinedCpuAdamWExecutor`,
   :func:`install_fsdp2_forward_pipeline_patch`,
   :func:`drain_forward_pipelined_cpu_adamw`):
   compatible with multi-microbatch gradient accumulation, global
   ``clip_grad_norm_``, and ``LRScheduler.step()``. After all microbatches and
   gradient clipping finish for step ``t``, ``optimizer.step()`` snapshots scalar
   hyperparameters synchronously, detaches each eligible CPU-offloaded FSDP2
   parameter's ``grad`` (setting ``param.grad = None`` immediately), groups
   parameters by ``FSDPParamGroup`` in observed **Forward Execution Order**
   (``embed -> Layer 0 -> ... -> lm_head`` across single ``AdamW`` or
   ``MultiOptimizer``), enqueues per-group units onto a single NUMA-pinned FIFO
   background worker thread (``optimal_pipelined_cpu_adamw_threads()`` leaving
   ~40% physical cores free for GPU forward/FSDP2/NCCL), and returns
   immediately. Step ``t+1`` ``FSDPParamGroup.pre_forward`` / ``unshard`` waits
   strictly on its own ``threading.Event`` before issuing ``HtoD + AllGather``,
   overlapping step ``t``'s CPU ``AdamW`` with step ``t+1``'s GPU forward pass.
   ``FSDPParamGroup._to_sharded``, ``optimizer.state_dict`` / ``load_state_dict``,
   DCP checkpoint helpers, and ``release_async_cpu_grad_acc_buffers`` enforce
   fail-safe synchronization before any global parameter/state access.
4. **Fast CPU ``AdamW(fused=True, foreach=False)``, THP state init, MKL
   ``torch.dot`` grad clipping & zero-DRAM-writeback deferred clip**
   (:func:`configure_cpu_offload_adamw`, :func:`deferred_cpu_grad_clip`,
   :func:`install_fast_cpu_clip_grad_norm_patch`):
   switches eligible CPU-offloaded ``AdamW`` param groups (including CPU
   ``DTensor``s and VeOmni ``MultiOptimizer``) to PyTorch 2.13 CPU
   ``fused=True, foreach=False`` with NUMA-local ``MADV_HUGEPAGE`` (2 MiB THP)
   state initialization, computes CPU L2 grad norms via multi-threaded MKL
   ``torch.dot`` with FP64 cross-param accumulation, skips redundant
   ``g.mul_(1.0)`` writes whenever ``clip_coef >= 1.0``, and inside
   :func:`deferred_cpu_grad_clip` fuses ``clip_coef < 1.0`` scaling into
   ``torch._fused_adamw_`` via reusable 4 MiB L2/L3-hot chunks
   (``torch.mul(g[off:end], coef, out=scratch)``), eliminating the redundant
   full-model gradient read+write DRAM pass at exact 0-ULP parity with
   fail-safe materialization on context exit.
"""

from __future__ import annotations

from array import array
from collections import deque
from collections.abc import Callable, Iterable, Iterator, Sequence
from contextlib import contextmanager
import ctypes
from dataclasses import replace as _dc_replace
from functools import wraps
import glob
import hashlib
import importlib
import math
import os
from pathlib import Path
import queue
import shutil
import subprocess
import sys
import tempfile
import threading
import types
from typing import Any
import weakref

import torch
import torch.distributed as dist

try:
    from torch.distributed.tensor import DTensor
except Exception:  # pragma: no cover - fallback for older torch builds
    from torch.distributed._tensor import DTensor  # type: ignore[no-redef]


from invariant_kernel.integrations.veomni.host_memory import (
    pop_best_fit_buffer,
    read_host_effective_meminfo_bytes,
)

_STOP_SENTINEL = object()
_DEFAULT_POOL_SLOTS: int = 3
_DEFAULT_QUEUE_MAXSIZE: int = 2


# ---------------------------------------------------------------------------
# Component A — Auto-Derived Physical-Core Thread Context Manager
# ---------------------------------------------------------------------------


def _detect_physical_cpu_cores() -> int:
    """Return physical CPU core count without hardcoding host topology."""
    try:
        import psutil

        phys = psutil.cpu_count(logical=False)
        if isinstance(phys, int) and phys > 0:
            return phys
    except Exception:
        pass

    try:
        pairs: set[tuple[str, str]] = set()
        for core_path in glob.glob("/sys/devices/system/cpu/cpu[0-9]*/topology/core_id"):
            topo_dir = os.path.dirname(core_path)
            pkg_path = os.path.join(topo_dir, "physical_package_id")
            with open(core_path, encoding="utf-8") as cf:
                core_id = cf.read().strip()
            pkg_id = "0"
            if os.path.isfile(pkg_path):
                with open(pkg_path, encoding="utf-8") as pf:
                    pkg_id = pf.read().strip()
            if core_id:
                pairs.add((pkg_id, core_id))
        if pairs:
            return len(pairs)
    except Exception:
        pass

    return max(1, (os.cpu_count() or 1) // 2)


_RAW_DETECT_PHYSICAL_CPU_CORES = _detect_physical_cpu_cores
_CACHED_PHYS_CORES: tuple[int, int] | None = None


def _get_physical_cpu_cores_cached() -> int:
    """Return physical CPU cores cached per PID (transparent to monkeypatching)."""
    global _CACHED_PHYS_CORES
    if _detect_physical_cpu_cores is not _RAW_DETECT_PHYSICAL_CPU_CORES:
        return _detect_physical_cpu_cores()
    pid = os.getpid()
    cached = _CACHED_PHYS_CORES
    if cached is not None and cached[0] == pid:
        return cached[1]
    cores = _detect_physical_cpu_cores()
    _CACHED_PHYS_CORES = (pid, cores)
    return cores


def _detect_host_nvidia_gpus() -> int:
    """Return physical NVIDIA GPU device nodes on host (ignores ``CUDA_VISIBLE_DEVICES``)."""
    try:
        devs = [
            p
            for p in glob.glob("/dev/nvidia[0-9]*")
            if os.path.basename(p)[6:].isdigit()
        ]
        return len(devs)
    except Exception:
        return 0


def _detect_local_world_size() -> int:
    """Derive local ranks per host cleanly from host GPUs & dist world size.

    Reads zero environment variables (Decision 0011):
    - Under Ray per-GPU actor isolation, ``CUDA_VISIBLE_DEVICES`` exposes only
      one GPU per worker so ``torch.cuda.device_count() == 1`` even when 8
      ranks share the same node. When ``dist.get_world_size() > 1`` and
      ``device_count() == 1``, query physical ``/dev/nvidia[0-9]*`` device
      count so 8-GPU nodes resolve ``local_world_size == min(host_gpus, ws)``
      instead of oversubscribing all host cores per rank.
    - On CPU-only hosts, returns ``dist.get_world_size()`` if initialized else ``1``.
    """
    world_size: int | None = None
    if dist.is_available() and dist.is_initialized():
        try:
            ws = int(dist.get_world_size())
            if ws > 0:
                world_size = ws
        except Exception:
            world_size = None

    if torch.cuda.is_available():
        try:
            n_gpus = int(torch.cuda.device_count())
        except Exception:
            n_gpus = 0
        if n_gpus > 0:
            if world_size is not None:
                if world_size > 1 and n_gpus == 1:
                    host_gpus = max(n_gpus, _detect_host_nvidia_gpus())
                    return max(1, min(host_gpus, world_size))
                return max(1, min(n_gpus, world_size))
            return n_gpus

    if world_size is not None:
        return max(1, world_size)
    return 1


def optimal_cpu_offload_threads(local_world_size: int | None = None) -> int:
    """Return physical-core thread budget per local rank: ``max(1, phys // lws)``."""
    phys_cores = _get_physical_cpu_cores_cached()
    resolved_lws = _detect_local_world_size() if local_world_size is None else int(local_world_size)
    resolved_lws = max(1, resolved_lws)
    return max(1, phys_cores // resolved_lws)


def optimal_pipelined_cpu_adamw_threads(local_world_size: int | None = None) -> int:
    """Return NUMA-friendly thread budget for forward-overlapped CPU AdamW.

    On dual-socket DDR5 nodes (e.g. 54 physical cores/socket shared across 4
    ranks -> ``optimal_cpu_offload_threads() == 13``), 8 threads/rank already
    saturates ~99% of dual-socket DDR5 AdamW bandwidth while leaving ~40% of
    each socket's physical cores completely free for GPU forward launch,
    FSDP2 HtoD/AllGather, and NCCL proxy threads during cross-step overlap.
    """
    base = optimal_cpu_offload_threads(local_world_size=local_world_size)
    if base <= 4:
        return base
    return max(4, min(base, (base * 2) // 3))


def _optimal_avx512_pipelined_threads(local_world_size: int | None = None) -> int:
    """Return optimal physical-core thread budget for single-pass AVX-512 CPU AdamW.

    Caps threads strictly to this rank's NUMA socket share
    (``socket_phys_cores // ranks_on_same_socket`` minus ~1–2 cores reserved for
    GPU forward launch & NCCL proxy threads), preventing catastrophic
    ``libgomp`` spin-wait oversubscription when a subset of GPUs (e.g. 2 or 4
    GPUs) all sit on Socket 0 while still saturating all 8 DDR5 channels
    (12 threads/rank on 8-GPU dual-socket, 24 threads/rank on 2-GPU Socket 0).
    """
    resolved_lws = _detect_local_world_size() if local_world_size is None else max(1, int(local_world_size))
    base = optimal_cpu_offload_threads(local_world_size=resolved_lws)

    # Cap by local NUMA socket physical-core share when pinned to a single socket.
    pid = os.getpid()
    with _NUMA_LOCK:
        cached = _CACHED_NUMA_AFFINITY
    if cached is not None and cached[0] == pid and cached[2] is not None and cached[3]:
        my_node = int(cached[2])
        socket_cores = len(cached[3])
        ranks_on_socket = resolved_lws
        if torch.cuda.is_available():
            try:
                n_vis = int(torch.cuda.device_count())
            except Exception:
                n_vis = 0
            if n_vis >= resolved_lws and n_vis > 0:
                same_node = 0
                for dev_i in range(n_vis):
                    if _detect_cuda_device_numa_node(dev_i) == my_node:
                        same_node += 1
                if same_node > 0:
                    ranks_on_socket = min(resolved_lws, same_node)
            else:
                phys_total = _get_physical_cpu_cores_cached()
                n_sockets = max(1, (phys_total + socket_cores // 2) // max(1, socket_cores))
                ranks_on_socket = max(1, (resolved_lws + n_sockets - 1) // n_sockets)
        socket_base = max(1, socket_cores // max(1, ranks_on_socket))
        base = min(base, socket_base)

    if base <= 4:
        return base
    # Saturates ~99% of dual-socket DDR5 bandwidth (8 threads/rank on 46-54-core
    # Emerald Rapids sockets = 8.69s fused AdamW+FP8 vs 9.55s at 12 threads)
    # while leaving ~30-40% of each socket's physical cores free for GPU forward
    # launch, FSDP2 HtoD/AllGather, NCCL proxy, and D2H threads.
    return max(4, min(base, (base * 2 + 2) // 3))


def _optimal_speculative_avx512_threads(local_world_size: int | None = None) -> int:
    """Thread budget for speculative backward-overlapped CPU AdamW.

    Caps speculative backward workers to 4 threads/rank on 8-GPU dual-socket
    hosts (16 threads/socket, 32 threads/node) to prevent host DDR5 bandwidth
    saturation against concurrent PCIe activation reload HtoD and BF16 grad DtoH
    (measured on live 32xB200 Step-505 vs R4 traces: 5 threads/rank throttled
    HtoD 20.9 -> 17.8 GB/s and DtoH 26.1 -> 24.0 GB/s, adding +260 ms/step in BWD).
    """
    base = _optimal_avx512_pipelined_threads(local_world_size=local_world_size)
    if base >= 5:
        return min(base, 4)
    return base


def _read_host_meminfo_bytes() -> tuple[int, int]:
    """Return ``(mem_total_bytes, effective_available_bytes)`` from Linux ``/proc/meminfo``.

    Delegates to :func:`read_host_effective_meminfo_bytes` (``compute_effective_avail_bytes``)
    so clean reclaimable file page cache (e.g. post-checkpoint) or Linux 5.15 THP watermark
    boosts never artificially throttle speculative backward shadow budgets.
    """
    return read_host_effective_meminfo_bytes()


def _resolve_speculative_budget_bytes_per_rank(
    explicit_node_budget_gib: float | None = None,
    *,
    local_world_size: int | None = None,
) -> int:
    """Compute safe per-rank Host-RAM budget for speculative backward ping-pong shadow buffers.

    Leaves ``min(800 GiB, 25% of MemTotal)`` hard free headroom on the node (+250 GiB
    above the 550 GiB watchdog floor on 3.8-4.0 TiB nodes) and caps node shadow footprint
    at ``950 GiB/node`` (``118.75 GiB/rank`` on 8-GPU nodes -> ~32-37/40 DeepSeek-V4.1 MoE
    layers so speculative backward runs end-to-end without mid-backward starvation while
    keeping ``>= 800 GiB`` flat free Host RAM).
    """
    gib = 1024**3
    lws = (
        _detect_local_world_size()
        if local_world_size is None
        else max(1, int(local_world_size))
    )
    if explicit_node_budget_gib is not None:
        node_bytes = max(0, int(float(explicit_node_budget_gib) * gib))
        return node_bytes // max(1, lws)
    total_b, avail_b = _read_host_meminfo_bytes()
    if total_b <= 0 or avail_b <= 0:
        return 0
    reserve_b = min(int(800 * gib), int(0.25 * total_b))
    usable_node_b = min(int(950 * gib), max(0, avail_b - reserve_b))
    return usable_node_b // max(1, lws)


def _hparams_equal(
    a: tuple[float | torch.Tensor, float, float, float, float, bool, bool],
    b: tuple[float | torch.Tensor, float, float, float, float, bool, bool],
) -> bool:
    lr_a = float(a[0].item()) if isinstance(a[0], torch.Tensor) else float(a[0])
    lr_b = float(b[0].item()) if isinstance(b[0], torch.Tensor) else float(b[0])
    return (
        lr_a == lr_b
        and float(a[1]) == float(b[1])
        and float(a[2]) == float(b[2])
        and float(a[3]) == float(b[3])
        and float(a[4]) == float(b[4])
        and bool(a[5]) == bool(b[5])
        and bool(a[6]) == bool(b[6])
    )


def _find_fsdp_param_for_sharded_tensor(group: Any, param: torch.Tensor) -> Any | None:
    for fp in getattr(group, "fsdp_params", ()) or ():
        if getattr(fp, "sharded_param", None) is param:
            return fp
    return None


class _SpeculativeParamJob:
    """Single-parameter speculative out-of-place backward CPU AdamW + FP8 quant job."""

    __slots__ = (
        "pid",
        "gid",
        "group",
        "fsdp_param",
        "leaf_opt",
        "pg",
        "param",
        "local_p_in",
        "local_m_in",
        "local_v_in",
        "p_out",
        "m_out",
        "v_out",
        "grad_ref",
        "local_g",
        "fp8_hook",
        "hparams",
        "step_num_next",
        "avx512_threads",
        "cancel_flag",
        "done_event",
        "commit_event",
        "state",
        "auto_commit",
        "grad_owned",
        "fp8_finalized",
        "pre_events",
    )

    def __init__(
        self,
        *,
        pid: int,
        gid: int,
        group: Any,
        fsdp_param: Any | None,
        leaf_opt: torch.optim.AdamW,
        pg: dict[str, Any],
        param: torch.Tensor,
        local_p_in: torch.Tensor,
        local_m_in: torch.Tensor,
        local_v_in: torch.Tensor,
        p_out: torch.Tensor | None,
        m_out: torch.Tensor | None,
        v_out: torch.Tensor | None,
        grad_ref: torch.Tensor,
        local_g: torch.Tensor,
        fp8_hook: Any,
        hparams: tuple[float | torch.Tensor, float, float, float, float, bool, bool],
        step_num_next: int,
        avx512_threads: int,
        pre_events: tuple[Any, ...] = (),
    ) -> None:
        self.pid = pid
        self.gid = gid
        self.group = group
        self.fsdp_param = fsdp_param
        self.leaf_opt = leaf_opt
        self.pg = pg
        self.param = param
        self.local_p_in = local_p_in
        self.local_m_in = local_m_in
        self.local_v_in = local_v_in
        self.p_out = p_out
        self.m_out = m_out
        self.v_out = v_out
        self.grad_ref = grad_ref
        self.local_g = local_g
        self.fp8_hook = fp8_hook
        self.hparams = hparams
        self.step_num_next = step_num_next
        self.avx512_threads = avx512_threads
        self.cancel_flag = ctypes.c_int(0)
        self.done_event = threading.Event()
        self.commit_event = threading.Event()
        self.state = "prepared"
        self.auto_commit = False
        self.grad_owned = False
        self.fp8_finalized = False
        self.pre_events = pre_events


# ---------------------------------------------------------------------------
# Component A.1 — Single-Pass AVX-512 + OpenMP CPU Offload Kernels (Optional JIT)
# ---------------------------------------------------------------------------

_AVX512_CPU_OFFLOAD_C_SRC = r"""
#include <stdint.h>
#include <stddef.h>
#include <string.h>
#include <math.h>
#include <immintrin.h>
#include <omp.h>

static inline __m512 _bf16_to_f32_512(const uint16_t* ptr) {
    __m256i v16 = _mm256_loadu_si256((const __m256i*)ptr);
    __m512i v32 = _mm512_cvtepu16_epi32(v16);
    return _mm512_castsi512_ps(_mm512_slli_epi32(v32, 16));
}

static inline float _bf16_to_f32_scalar(uint16_t x) {
    uint32_t u = ((uint32_t)x) << 16;
    float f;
    __builtin_memcpy(&f, &u, sizeof(f));
    return f;
}

static inline void _f32_to_bf16_sr_pair_vals_512(
    __m512 vm, __m512 vv,
    __m512i idx_vec, __m512i seed_vec,
    __m256i* out_m, __m256i* out_v
) {
    /* Exact 0-ULP match with _f32_to_bf16_sr_pair_512 returning registers for NT streaming stores. */
    __m512i h = _mm512_xor_si512(idx_vec, seed_vec);
    h = _mm512_mullo_epi32(h, _mm512_set1_epi32((int)0x9E3779B1u));
    h = _mm512_xor_si512(h, _mm512_srli_epi32(h, 15));

    __m512i rnd_m = _mm512_and_si512(h, _mm512_set1_epi32(0xFFFF));
    __m512i rnd_v = _mm512_srli_epi32(h, 16);
    __m512i exp_mask = _mm512_set1_epi32(0x7F800000);

    __m512i um = _mm512_castps_si512(vm);
    __mmask16 fin_m = _mm512_cmpneq_epi32_mask(_mm512_and_si512(um, exp_mask), exp_mask);
    __m512i am = _mm512_mask_add_epi32(um, fin_m, um, rnd_m);
    *out_m = _mm512_cvtepi32_epi16(_mm512_srli_epi32(am, 16));

    __m512i uv = _mm512_castps_si512(vv);
    __mmask16 fin_v = _mm512_cmpneq_epi32_mask(_mm512_and_si512(uv, exp_mask), exp_mask);
    __m512i av = _mm512_mask_add_epi32(uv, fin_v, uv, rnd_v);
    *out_v = _mm512_cvtepi32_epi16(_mm512_srli_epi32(av, 16));
}

static inline void _f32_to_bf16_sr_pair_512(
    uint16_t* dst_m, __m512 vm,
    uint16_t* dst_v, __m512 vv,
    __m512i idx_vec, __m512i seed_vec
) {
    __m256i om, ov;
    _f32_to_bf16_sr_pair_vals_512(vm, vv, idx_vec, seed_vec, &om, &ov);
    _mm256_storeu_si256((__m256i*)dst_m, om);
    _mm256_storeu_si256((__m256i*)dst_v, ov);
}

static inline void _f32_to_bf16_sr_pair_scalar(
    uint16_t* dst_m, float fm,
    uint16_t* dst_v, float fv,
    int64_t idx64, uint32_t seed
) {
    uint32_t idx = (uint32_t)idx64 ^ (uint32_t)((uint64_t)idx64 >> 32);
    uint32_t h = (idx ^ seed) * 0x9E3779B1u;
    h ^= (h >> 15);
    uint32_t um, uv;
    __builtin_memcpy(&um, &fm, 4);
    __builtin_memcpy(&uv, &fv, 4);
    if ((um & 0x7F800000u) != 0x7F800000u) um += (h & 0xFFFFu);
    if ((uv & 0x7F800000u) != 0x7F800000u) uv += (h >> 16);
    *dst_m = (uint16_t)(um >> 16);
    *dst_v = (uint16_t)(uv >> 16);
}

/* Single-pass AVX-512 FP32 p, BF16 g, FP32 m/v (26 B/param). */
void adamw_f32p_bf16g_f32mv(
    float* __restrict__ p,
    const uint16_t* __restrict__ g,
    float* __restrict__ m,
    float* __restrict__ v,
    int64_t n,
    float lr, float beta1, float beta2, float wd, float eps,
    float bc1_inv, float bc2_inv_sqrt, float grad_scale, int maximize,
    int num_threads
) {
    const float one_minus_b1 = 1.0f - beta1;
    const float one_minus_b2 = 1.0f - beta2;
    const float step_size = lr * bc1_inv;
    const float wd_scale = 1.0f - lr * wd;
    const float eff_gs = maximize ? -grad_scale : grad_scale;
    const int do_gs = (eff_gs != 1.0f);
    const int64_t n_vec = n & ~15LL;

    #pragma omp parallel num_threads(num_threads) if(n >= 16384 && num_threads > 1)
    {
        const __m512 v_b1 = _mm512_set1_ps(beta1);
        const __m512 v_1mb1 = _mm512_set1_ps(one_minus_b1);
        const __m512 v_b2 = _mm512_set1_ps(beta2);
        const __m512 v_1mb2 = _mm512_set1_ps(one_minus_b2);
        const __m512 v_ss = _mm512_set1_ps(step_size);
        const __m512 v_wd = _mm512_set1_ps(wd_scale);
        const __m512 v_bc2s = _mm512_set1_ps(bc2_inv_sqrt);
        const __m512 v_eps = _mm512_set1_ps(eps);
        const __m512 v_gs = _mm512_set1_ps(eff_gs);

        #pragma omp for schedule(static)
        for (int64_t i = 0; i < n_vec; i += 16) {
            __m512 vp = _mm512_loadu_ps(p + i);
            __m512 vg = _bf16_to_f32_512(g + i);
            if (do_gs) vg = _mm512_mul_ps(vg, v_gs);
            __m512 vm = _mm512_loadu_ps(m + i);
            __m512 vv = _mm512_loadu_ps(v + i);

            vp = _mm512_mul_ps(vp, v_wd);
            vm = _mm512_fmadd_ps(v_1mb1, vg, _mm512_mul_ps(v_b1, vm));
            vv = _mm512_fmadd_ps(v_1mb2, _mm512_mul_ps(vg, vg), _mm512_mul_ps(v_b2, vv));
            __m512 denom = _mm512_fmadd_ps(_mm512_sqrt_ps(vv), v_bc2s, v_eps);
            vp = _mm512_fnmadd_ps(v_ss, _mm512_div_ps(vm, denom), vp);

            _mm512_storeu_ps(p + i, vp);
            _mm512_storeu_ps(m + i, vm);
            _mm512_storeu_ps(v + i, vv);
        }
    }
    for (int64_t i = n_vec; i < n; ++i) {
        float gf = _bf16_to_f32_scalar(g[i]) * eff_gs;
        float pf = p[i] * wd_scale;
        float mf = beta1 * m[i] + one_minus_b1 * gf;
        float vf = beta2 * v[i] + one_minus_b2 * gf * gf;
        float denom = sqrtf(vf) * bc2_inv_sqrt + eps;
        p[i] = pf - step_size * (mf / denom);
        m[i] = mf;
        v[i] = vf;
    }
}

/* Single-pass AVX-512 FP32 p, BF16/FP32 g, BF16 m/v with deterministic SR (18–20 B/param). */
void adamw_f32p_bf16mv_sr(
    float* __restrict__ p,
    const void* __restrict__ g_raw,
    uint16_t* __restrict__ m,
    uint16_t* __restrict__ v,
    int64_t n,
    int g_is_bf16,
    float lr, float beta1, float beta2, float wd, float eps,
    float bc1_inv, float bc2_inv_sqrt, float grad_scale, int maximize,
    uint32_t seed, int num_threads
) {
    const float one_minus_b1 = 1.0f - beta1;
    const float one_minus_b2 = 1.0f - beta2;
    const float step_size = lr * bc1_inv;
    const float wd_scale = 1.0f - lr * wd;
    const float eff_gs = maximize ? -grad_scale : grad_scale;
    const int do_gs = (eff_gs != 1.0f);
    const int64_t n_vec = n & ~15LL;
    const uint16_t* g_bf = (const uint16_t*)g_raw;
    const float* g_f32 = (const float*)g_raw;

    #pragma omp parallel num_threads(num_threads) if(n >= 16384 && num_threads > 1)
    {
        const __m512 v_b1 = _mm512_set1_ps(beta1);
        const __m512 v_1mb1 = _mm512_set1_ps(one_minus_b1);
        const __m512 v_b2 = _mm512_set1_ps(beta2);
        const __m512 v_1mb2 = _mm512_set1_ps(one_minus_b2);
        const __m512 v_ss = _mm512_set1_ps(step_size);
        const __m512 v_wd = _mm512_set1_ps(wd_scale);
        const __m512 v_bc2s = _mm512_set1_ps(bc2_inv_sqrt);
        const __m512 v_eps = _mm512_set1_ps(eps);
        const __m512 v_gs = _mm512_set1_ps(eff_gs);
        const __m512i lane_offs = _mm512_set_epi32(
            15, 14, 13, 12, 11, 10, 9, 8, 7, 6, 5, 4, 3, 2, 1, 0
        );
        const __m512i seed_vec = _mm512_set1_epi32((int)seed);

        if (g_is_bf16) {
            #pragma omp for schedule(static)
            for (int64_t i = 0; i < n_vec; i += 16) {
                __m512 vp = _mm512_loadu_ps(p + i);
                __m512 vg = _bf16_to_f32_512(g_bf + i);
                if (do_gs) vg = _mm512_mul_ps(vg, v_gs);
                __m512 vm = _bf16_to_f32_512(m + i);
                __m512 vv = _bf16_to_f32_512(v + i);

                vp = _mm512_mul_ps(vp, v_wd);
                vm = _mm512_fmadd_ps(v_1mb1, vg, _mm512_mul_ps(v_b1, vm));
                vv = _mm512_fmadd_ps(v_1mb2, _mm512_mul_ps(vg, vg), _mm512_mul_ps(v_b2, vv));
                __m512 denom = _mm512_fmadd_ps(_mm512_sqrt_ps(vv), v_bc2s, v_eps);
                vp = _mm512_fnmadd_ps(v_ss, _mm512_div_ps(vm, denom), vp);

                _mm512_storeu_ps(p + i, vp);
                uint32_t hi = (uint32_t)((uint64_t)i >> 32);
                __m512i idx = _mm512_xor_si512(
                    _mm512_add_epi32(_mm512_set1_epi32((int)(uint32_t)i), lane_offs),
                    _mm512_set1_epi32((int)hi)
                );
                _f32_to_bf16_sr_pair_512(m + i, vm, v + i, vv, idx, seed_vec);
            }
        } else {
            #pragma omp for schedule(static)
            for (int64_t i = 0; i < n_vec; i += 16) {
                __m512 vp = _mm512_loadu_ps(p + i);
                __m512 vg = _mm512_loadu_ps(g_f32 + i);
                if (do_gs) vg = _mm512_mul_ps(vg, v_gs);
                __m512 vm = _bf16_to_f32_512(m + i);
                __m512 vv = _bf16_to_f32_512(v + i);

                vp = _mm512_mul_ps(vp, v_wd);
                vm = _mm512_fmadd_ps(v_1mb1, vg, _mm512_mul_ps(v_b1, vm));
                vv = _mm512_fmadd_ps(v_1mb2, _mm512_mul_ps(vg, vg), _mm512_mul_ps(v_b2, vv));
                __m512 denom = _mm512_fmadd_ps(_mm512_sqrt_ps(vv), v_bc2s, v_eps);
                vp = _mm512_fnmadd_ps(v_ss, _mm512_div_ps(vm, denom), vp);

                _mm512_storeu_ps(p + i, vp);
                uint32_t hi = (uint32_t)((uint64_t)i >> 32);
                __m512i idx = _mm512_xor_si512(
                    _mm512_add_epi32(_mm512_set1_epi32((int)(uint32_t)i), lane_offs),
                    _mm512_set1_epi32((int)hi)
                );
                _f32_to_bf16_sr_pair_512(m + i, vm, v + i, vv, idx, seed_vec);
            }
        }
    }
    for (int64_t i = n_vec; i < n; ++i) {
        float gf = (g_is_bf16 ? _bf16_to_f32_scalar(g_bf[i]) : g_f32[i]) * eff_gs;
        float pf = p[i] * wd_scale;
        float mf = beta1 * _bf16_to_f32_scalar(m[i]) + one_minus_b1 * gf;
        float vf = beta2 * _bf16_to_f32_scalar(v[i]) + one_minus_b2 * gf * gf;
        float denom = sqrtf(vf) * bc2_inv_sqrt + eps;
        p[i] = pf - step_size * (mf / denom);
        _f32_to_bf16_sr_pair_scalar(m + i, mf, v + i, vf, i, seed);
    }
}

/* Fast AVX-512 BF16 L2 sum-of-squares with FP64 cross-lane/cross-thread reduction. */
double bf16_sum_sq(const uint16_t* __restrict__ g, int64_t n, int num_threads) {
    double total = 0.0;
    const int64_t n_vec = n & ~15LL;
    #pragma omp parallel num_threads(num_threads) if(n >= 32768 && num_threads > 1) reduction(+:total)
    {
        __m512 acc0 = _mm512_setzero_ps();
        __m512 acc1 = _mm512_setzero_ps();
        #pragma omp for schedule(static)
        for (int64_t i = 0; i < n_vec; i += 32) {
            __m512 v0 = _bf16_to_f32_512(g + i);
            acc0 = _mm512_fmadd_ps(v0, v0, acc0);
            if (i + 16 < n_vec) {
                __m512 v1 = _bf16_to_f32_512(g + i + 16);
                acc1 = _mm512_fmadd_ps(v1, v1, acc1);
            }
        }
        float tmp[16];
        _mm512_storeu_ps(tmp, _mm512_add_ps(acc0, acc1));
        double local_sum = 0.0;
        for (int k = 0; k < 16; ++k) local_sum += (double)tmp[k];
        total += local_sum;
    }
    for (int64_t i = n_vec; i < n; ++i) {
        double v = (double)_bf16_to_f32_scalar(g[i]);
        total += v * v;
    }
    return total;
}

/* Aligned non-temporal AVX-512 streaming BF16 memcpy (avoids RFO on fresh MB1 grads). */
void bf16_copy_nt(uint16_t* __restrict__ dst, const uint16_t* __restrict__ src, int64_t n, int num_threads) {
    if (n <= 0) return;
    int64_t start = 0;
    while (start < n && (((uintptr_t)(dst + start)) & 63u) != 0) {
        dst[start] = src[start];
        ++start;
    }
    int64_t rem = n - start;
    int64_t n_vec = start + (rem & ~31LL);
    if (n_vec > start) {
        #pragma omp parallel num_threads(num_threads) if((n_vec - start) >= 65536 && num_threads > 1)
        {
            #pragma omp for schedule(static) nowait
            for (int64_t i = start; i < n_vec; i += 32) {
                __m512i v = _mm512_loadu_si512((const void*)(src + i));
                _mm512_stream_si512((void*)(dst + i), v);
            }
            _mm_sfence();
        }
    }
    for (int64_t i = n_vec; i < n; ++i) {
        dst[i] = src[i];
    }
}

/* Fused non-temporal BF16 copy + exact L2 sum-of-squares (0 extra DRAM reads). */
double bf16_copy_nt_sum_sq(
    uint16_t* __restrict__ dst,
    const uint16_t* __restrict__ src,
    int64_t n,
    int num_threads
) {
    if (n <= 0) return 0.0;
    double total = 0.0;
    int64_t start = 0;
    while (start < n && (((uintptr_t)(dst + start)) & 63u) != 0) {
        uint16_t b = src[start];
        dst[start] = b;
        double v = (double)_bf16_to_f32_scalar(b);
        total += v * v;
        ++start;
    }
    int64_t rem = n - start;
    int64_t n_vec = start + (rem & ~31LL);
    if (n_vec > start) {
        #pragma omp parallel num_threads(num_threads) if((n_vec - start) >= 65536 && num_threads > 1) reduction(+:total)
        {
            __m512 acc0 = _mm512_setzero_ps();
            __m512 acc1 = _mm512_setzero_ps();
            #pragma omp for schedule(static) nowait
            for (int64_t i = start; i < n_vec; i += 32) {
                __m512i v = _mm512_loadu_si512((const void*)(src + i));
                _mm512_stream_si512((void*)(dst + i), v);
                __m512 f0 = _mm512_castsi512_ps(
                    _mm512_slli_epi32(_mm512_cvtepu16_epi32(_mm512_castsi512_si256(v)), 16)
                );
                __m512 f1 = _mm512_castsi512_ps(
                    _mm512_slli_epi32(_mm512_cvtepu16_epi32(_mm512_extracti64x4_epi64(v, 1)), 16)
                );
                acc0 = _mm512_fmadd_ps(f0, f0, acc0);
                acc1 = _mm512_fmadd_ps(f1, f1, acc1);
            }
            _mm_sfence();
            float tmp[16];
            _mm512_storeu_ps(tmp, _mm512_add_ps(acc0, acc1));
            double local_sum = 0.0;
            for (int k = 0; k < 16; ++k) local_sum += (double)tmp[k];
            total += local_sum;
        }
    }
    for (int64_t i = n_vec; i < n; ++i) {
        uint16_t b = src[i];
        dst[i] = b;
        double v = (double)_bf16_to_f32_scalar(b);
        total += v * v;
    }
    return total;
}

/* Single-pass exact 0-ULP MB2 promotion: dst_f32[i] = f32(prev_bf16[i]) + f32(src_bf16[i]). */
void bf16_pair_add_to_f32(
    float* __restrict__ dst,
    const uint16_t* __restrict__ prev,
    const uint16_t* __restrict__ src,
    int64_t n,
    int num_threads
) {
    if (n <= 0) return;
    int64_t start = 0;
    while (start < n && (((uintptr_t)(dst + start)) & 63u) != 0) {
        dst[start] = _bf16_to_f32_scalar(prev[start]) + _bf16_to_f32_scalar(src[start]);
        ++start;
    }
    int64_t rem = n - start;
    int64_t n_vec = start + (rem & ~15LL);
    if (n_vec > start) {
        #pragma omp parallel num_threads(num_threads) if((n_vec - start) >= 32768 && num_threads > 1)
        {
            #pragma omp for schedule(static) nowait
            for (int64_t i = start; i < n_vec; i += 16) {
                __m512 s = _mm512_add_ps(_bf16_to_f32_512(prev + i), _bf16_to_f32_512(src + i));
                _mm512_stream_ps(dst + i, s);
            }
            _mm_sfence();
        }
    }
    for (int64_t i = n_vec; i < n; ++i) {
        dst[i] = _bf16_to_f32_scalar(prev[i]) + _bf16_to_f32_scalar(src[i]);
    }
}

/* Fused exact 0-ULP MB2 promotion + L2 sum-of-squares (0 extra DRAM reads). */
double bf16_pair_add_to_f32_sum_sq(
    float* __restrict__ dst,
    const uint16_t* __restrict__ prev,
    const uint16_t* __restrict__ src,
    int64_t n,
    int num_threads
) {
    if (n <= 0) return 0.0;
    double total = 0.0;
    int64_t start = 0;
    while (start < n && (((uintptr_t)(dst + start)) & 63u) != 0) {
        float s = _bf16_to_f32_scalar(prev[start]) + _bf16_to_f32_scalar(src[start]);
        dst[start] = s;
        total += (double)s * (double)s;
        ++start;
    }
    int64_t rem = n - start;
    int64_t n_vec = start + (rem & ~15LL);
    if (n_vec > start) {
        #pragma omp parallel num_threads(num_threads) if((n_vec - start) >= 32768 && num_threads > 1) reduction(+:total)
        {
            __m512 acc = _mm512_setzero_ps();
            #pragma omp for schedule(static) nowait
            for (int64_t i = start; i < n_vec; i += 16) {
                __m512 s = _mm512_add_ps(_bf16_to_f32_512(prev + i), _bf16_to_f32_512(src + i));
                _mm512_stream_ps(dst + i, s);
                acc = _mm512_fmadd_ps(s, s, acc);
            }
            _mm_sfence();
            float tmp[16];
            _mm512_storeu_ps(tmp, acc);
            double local_sum = 0.0;
            for (int k = 0; k < 16; ++k) local_sum += (double)tmp[k];
            total += local_sum;
        }
    }
    for (int64_t i = n_vec; i < n; ++i) {
        float s = _bf16_to_f32_scalar(prev[i]) + _bf16_to_f32_scalar(src[i]);
        dst[i] = s;
        total += (double)s * (double)s;
    }
    return total;
}

/* Single-pass exact 0-ULP MB3+ accumulation: dst_f32[i] += f32(src_bf16[i]). */
void f32_add_bf16_inplace(
    float* __restrict__ dst,
    const uint16_t* __restrict__ src,
    int64_t n,
    int num_threads
) {
    if (n <= 0) return;
    const int64_t n_vec = n & ~15LL;
    #pragma omp parallel for num_threads(num_threads) if(n_vec >= 32768 && num_threads > 1) schedule(static)
    for (int64_t i = 0; i < n_vec; i += 16) {
        __m512 vd = _mm512_loadu_ps(dst + i);
        __m512 vs = _bf16_to_f32_512(src + i);
        _mm512_storeu_ps(dst + i, _mm512_add_ps(vd, vs));
    }
    for (int64_t i = n_vec; i < n; ++i) {
        dst[i] += _bf16_to_f32_scalar(src[i]);
    }
}

/* Fused exact 0-ULP MB3+ BF16->F32 accumulation + L2 sum-of-squares (0 extra DRAM reads). */
double f32_add_bf16_inplace_sum_sq(
    float* __restrict__ dst,
    const uint16_t* __restrict__ src,
    int64_t n,
    int num_threads
) {
    if (n <= 0) return 0.0;
    double total = 0.0;
    const int64_t n_vec = n & ~15LL;
    if (n_vec > 0) {
        #pragma omp parallel num_threads(num_threads) if(n_vec >= 32768 && num_threads > 1) reduction(+:total)
        {
            __m512 acc = _mm512_setzero_ps();
            #pragma omp for schedule(static)
            for (int64_t i = 0; i < n_vec; i += 16) {
                __m512 vd = _mm512_loadu_ps(dst + i);
                __m512 vs = _bf16_to_f32_512(src + i);
                __m512 s = _mm512_add_ps(vd, vs);
                _mm512_storeu_ps(dst + i, s);
                acc = _mm512_fmadd_ps(s, s, acc);
            }
            float tmp[16];
            _mm512_storeu_ps(tmp, acc);
            double local_sum = 0.0;
            for (int k = 0; k < 16; ++k) local_sum += (double)tmp[k];
            total += local_sum;
        }
    }
    for (int64_t i = n_vec; i < n; ++i) {
        float s = dst[i] + _bf16_to_f32_scalar(src[i]);
        dst[i] = s;
        total += (double)s * (double)s;
    }
    return total;
}

/* Fused exact F32 in-place accumulation + L2 sum-of-squares (0 extra DRAM reads). */
double f32_add_inplace_sum_sq(
    float* __restrict__ dst,
    const float* __restrict__ src,
    int64_t n,
    int num_threads
) {
    if (n <= 0) return 0.0;
    double total = 0.0;
    const int64_t n_vec = n & ~15LL;
    if (n_vec > 0) {
        #pragma omp parallel num_threads(num_threads) if(n_vec >= 32768 && num_threads > 1) reduction(+:total)
        {
            __m512 acc = _mm512_setzero_ps();
            #pragma omp for schedule(static)
            for (int64_t i = 0; i < n_vec; i += 16) {
                __m512 vd = _mm512_loadu_ps(dst + i);
                __m512 vs = _mm512_loadu_ps(src + i);
                __m512 s = _mm512_add_ps(vd, vs);
                _mm512_storeu_ps(dst + i, s);
                acc = _mm512_fmadd_ps(s, s, acc);
            }
            float tmp[16];
            _mm512_storeu_ps(tmp, acc);
            double local_sum = 0.0;
            for (int k = 0; k < 16; ++k) local_sum += (double)tmp[k];
            total += local_sum;
        }
    }
    for (int64_t i = n_vec; i < n; ++i) {
        float s = dst[i] + src[i];
        dst[i] = s;
        total += (double)s * (double)s;
    }
    return total;
}

/* -------------------------------------------------------------------------
 * Exact 0-ULP Bit-Identical 128x128 UE8M0 FP8 E4M3FN Weight Quantization
 * (Matches SM100 CuTe _Sm100Fp8WeightQuant128x128PackedUe8m0 bit-for-bit!)
 * ------------------------------------------------------------------------- */

static inline __m256i _f32_to_bf16_rn_16(__m512 v) {
    __m512i u = _mm512_castps_si512(v);
    __m512i abs_u = _mm512_and_si512(u, _mm512_set1_epi32(0x7FFFFFFF));
    __mmask16 is_nan = _mm512_cmpgt_epu32_mask(abs_u, _mm512_set1_epi32(0x7F800000));
    __m512i lsb = _mm512_and_si512(_mm512_srli_epi32(u, 16), _mm512_set1_epi32(1));
    __m512i rb = _mm512_add_epi32(_mm512_set1_epi32(0x7FFF), lsb);
    __m512i rounded = _mm512_srli_epi32(_mm512_add_epi32(u, rb), 16);
    rounded = _mm512_mask_mov_epi32(rounded, is_nan, _mm512_set1_epi32(0x7FC0));
    return _mm512_cvtepi32_epi16(rounded);
}

static inline uint16_t _f32_to_bf16_rn_scalar(float f) {
    uint32_t u;
    __builtin_memcpy(&u, &f, 4);
    if ((u & 0x7FFFFFFFu) > 0x7F800000u) return 0x7FC0u;
    uint32_t rb = 0x7FFFu + ((u >> 16) & 1u);
    return (uint16_t)((u + rb) >> 16);
}

static inline __m128i _f32_to_e4m3fn_16(__m512 v) {
    const __m512i u = _mm512_castps_si512(v);
    const __m512i sign32 = _mm512_and_si512(u, _mm512_set1_epi32((int)0x80000000u));
    const __m512i abs_u = _mm512_and_si512(u, _mm512_set1_epi32(0x7FFFFFFF));
    const __m512 abs_f = _mm512_castsi512_ps(abs_u);

    __m512i shifted = _mm512_sub_epi32(abs_u, _mm512_set1_epi32(0x3C000000));
    __m512i lsb = _mm512_and_si512(_mm512_srli_epi32(shifted, 20), _mm512_set1_epi32(1));
    __m512i norm_mag = _mm512_srli_epi32(
        _mm512_add_epi32(_mm512_add_epi32(shifted, _mm512_set1_epi32(0x7FFFF)), lsb),
        20
    );

    /* Exact IEEE-754 RNE subnormal conversion (ULP = 2^-9 via +2^14 magic add). */
    __m512i sub_mag = _mm512_sub_epi32(
        _mm512_castps_si512(_mm512_add_ps(abs_f, _mm512_set1_ps(16384.0f))),
        _mm512_set1_epi32(0x46800000)
    );

    __mmask16 is_sub = _mm512_cmplt_epu32_mask(abs_u, _mm512_set1_epi32(0x3C800000));
    __mmask16 is_sat = _mm512_cmpge_epu32_mask(abs_u, _mm512_set1_epi32(0x43E00000));
    __mmask16 is_nan = _mm512_cmpgt_epu32_mask(abs_u, _mm512_set1_epi32(0x7F800000));

    __m512i mag = _mm512_mask_mov_epi32(norm_mag, is_sub, sub_mag);
    mag = _mm512_mask_mov_epi32(mag, is_sat, _mm512_set1_epi32(0x7E));
    mag = _mm512_mask_mov_epi32(mag, is_nan, _mm512_set1_epi32(0x7F));
    return _mm512_cvtepi32_epi8(_mm512_or_si512(_mm512_srli_epi32(sign32, 24), mag));
}

static inline void _ue8m0_from_bf16_vmax(
    __m512i vmax_vec, uint16_t scalar_max, float* out_inv_sc, uint32_t* out_exp_byte
) {
    uint16_t tmp[32] __attribute__((aligned(64)));
    _mm512_store_si512((void*)tmp, vmax_vec);
    uint16_t m16 = scalar_max;
    for (int i = 0; i < 32; ++i) {
        if (tmp[i] > m16) m16 = tmp[i];
    }
    uint32_t mu32 = ((uint32_t)m16) << 16;
    float blk_max;
    __builtin_memcpy(&blk_max, &mu32, 4);
    /* Exact 3-insn PTX _fp8_ue8m0_from_amax_f32 (0x38D1B717 = 1e-4f exact). */
    const uint32_t floor_bits = 0x38D1B717u;
    float floor_f;
    __builtin_memcpy(&floor_f, &floor_bits, 4);
    float mx = (blk_max > floor_f) ? blk_max : floor_f;
    uint32_t mx_bits;
    __builtin_memcpy(&mx_bits, &mx, 4);
    mx_bits = mx_bits + 0x001FFFFFu;
    uint32_t exp_bits = (mx_bits & 0x7F800000u) - 0x04000000u;
    uint32_t inv_bits = 0x7F000000u - exp_bits;
    __builtin_memcpy(out_inv_sc, &inv_bits, 4);
    *out_exp_byte = exp_bits >> 23;
}

static __thread uint16_t* _tls_fp8_strip = NULL;
static __thread size_t _tls_fp8_strip_cap = 0;

static inline uint16_t* _get_tls_fp8_strip(size_t need_elems) {
    if (_tls_fp8_strip_cap < need_elems) {
        if (_tls_fp8_strip != NULL) {
            _mm_free(_tls_fp8_strip);
            _tls_fp8_strip = NULL;
            _tls_fp8_strip_cap = 0;
        }
        if (need_elems > (SIZE_MAX / sizeof(uint16_t))) {
            return NULL;
        }
        _tls_fp8_strip = (uint16_t*)_mm_malloc(need_elems * sizeof(uint16_t), 64);
        _tls_fp8_strip_cap = (_tls_fp8_strip != NULL) ? need_elems : 0;
    }
    return _tls_fp8_strip;
}

static inline void _quant_strip_pass2_row(
    const uint16_t* __restrict__ bp,
    uint8_t* __restrict__ qp,
    int64_t nt_sub,
    int64_t cols_total,
    const float* __restrict__ inv_sc_arr,
    int can_stream
) {
    for (int64_t t = 0; t < nt_sub; ++t) {
        int64_t tc = t * 128;
        int64_t cols = (tc + 128 <= cols_total) ? 128 : (cols_total - tc);
        __m512 vinv = _mm512_set1_ps(inv_sc_arr[t]);
        if (can_stream && cols == 128) {
            for (int64_t c = 0; c < 128; c += 64) {
                __m128i q0 = _f32_to_e4m3fn_16(_mm512_mul_ps(_bf16_to_f32_512(bp + tc + c), vinv));
                __m128i q1 = _f32_to_e4m3fn_16(_mm512_mul_ps(_bf16_to_f32_512(bp + tc + c + 16), vinv));
                __m128i q2 = _f32_to_e4m3fn_16(_mm512_mul_ps(_bf16_to_f32_512(bp + tc + c + 32), vinv));
                __m128i q3 = _f32_to_e4m3fn_16(_mm512_mul_ps(_bf16_to_f32_512(bp + tc + c + 48), vinv));
                __m512i q64 = _mm512_inserti32x4(
                    _mm512_inserti32x4(
                        _mm512_inserti32x4(_mm512_castsi128_si512(q0), q1, 1),
                        q2, 2
                    ),
                    q3, 3
                );
                _mm512_stream_si512((void*)(qp + tc + c), q64);
            }
        } else {
            int64_t c = 0;
            for (; c + 16 <= cols; c += 16) {
                __m128i q0 = _f32_to_e4m3fn_16(_mm512_mul_ps(_bf16_to_f32_512(bp + tc + c), vinv));
                _mm_storeu_si128((__m128i*)(qp + tc + c), q0);
            }
            if (c < cols) {
                uint16_t pad_b[16] = {0};
                for (int64_t j = 0; j < cols - c; ++j) pad_b[j] = bp[tc + c + j];
                uint8_t pad_q[16];
                _mm_storeu_si128((__m128i*)pad_q, _f32_to_e4m3fn_16(_mm512_mul_ps(_bf16_to_f32_512(pad_b), vinv)));
                for (int64_t j = 0; j < cols - c; ++j) qp[tc + c + j] = pad_q[j];
            }
        }
    }
}

/* Parallel AVX-512 bulk 128x128 UE8M0 FP8 weight quantizer (FP32 or BF16 input, arbitrary [B,N,K]). */
int fp8_quant_weight_128x128_cpu(
    const void* __restrict__ w_raw,
    uint8_t* __restrict__ q,
    int32_t* __restrict__ tw,
    int64_t B, int64_t N, int64_t K,
    int in_is_bf16,
    int num_threads
) {
    if (B <= 0 || N <= 0 || K <= 0) return 0;
    const int64_t n_tiles = (N + 127) / 128;
    const int64_t k_tiles = (K + 127) / 128;
    const int64_t k_packed = (k_tiles + 3) / 4;
    const int64_t total_strips = B * n_tiles;
    const int64_t k_super_tiles = (k_tiles <= 48) ? k_tiles : 48;
    const int64_t k_super = k_super_tiles * 128;
    const int can_stream = ((((uintptr_t)q) & 63u) == 0) && ((K & 63) == 0);
    const float* w_f32 = (const float*)w_raw;
    const uint16_t* w_bf = (const uint16_t*)w_raw;
    int alloc_failed = 0;

    #pragma omp parallel num_threads(num_threads) if(total_strips >= 2 && B * N * K >= 32768 && num_threads > 1)
    {
        uint16_t* strip_bf16 = _get_tls_fp8_strip((size_t)128 * (size_t)k_super);
        if (strip_bf16 == NULL) {
            #pragma omp atomic write
            alloc_failed = 1;
        }
        #pragma omp barrier
        if (!alloc_failed) {
            __m512i tile_vmax[48];
            uint16_t tile_smax[48];
            float inv_sc_arr[48];
            const __m512i mask_abs512 = _mm512_set1_epi16(0x7FFF);
            const __m512i inf16_512 = _mm512_set1_epi16(0x7F80);

            #pragma omp for schedule(static) nowait
            for (int64_t strip = 0; strip < total_strips; ++strip) {
                int64_t b = strip / n_tiles;
                int64_t nt = strip % n_tiles;
                int64_t r0 = nt * 128;
                int64_t rows = (r0 + 128 <= N) ? 128 : (N - r0);
                int64_t b_off = b * N * K;
                int32_t* tw_row = tw + (b * n_tiles + nt) * k_packed;
                for (int64_t kp = 0; kp < k_packed; ++kp) tw_row[kp] = 0;

                for (int64_t kt0 = 0; kt0 < k_tiles; kt0 += k_super_tiles) {
                    int64_t nt_sub = (kt0 + k_super_tiles <= k_tiles) ? k_super_tiles : (k_tiles - kt0);
                    int64_t c_base = kt0 * 128;
                    int64_t cols_total = (c_base + nt_sub * 128 <= K) ? (nt_sub * 128) : (K - c_base);
                    int64_t stride_bp = nt_sub * 128;

                    for (int64_t t = 0; t < nt_sub; ++t) {
                        tile_vmax[t] = _mm512_setzero_si512();
                        tile_smax[t] = 0;
                    }

                    for (int64_t r = 0; r < rows; ++r) {
                        int64_t row_off = b_off + (r0 + r) * K + c_base;
                        uint16_t* bp = strip_bf16 + r * stride_bp;
                        for (int64_t t = 0; t < nt_sub; ++t) {
                            int64_t tc = t * 128;
                            int64_t cols = (tc + 128 <= cols_total) ? 128 : (cols_total - tc);
                            __m512i vmax = tile_vmax[t];
                            uint16_t smax = tile_smax[t];
                            int64_t c = 0;
                            if (in_is_bf16) {
                                const uint16_t* rp = w_bf + row_off + tc;
                                for (; c + 32 <= cols; c += 32) {
                                    __m512i b32 = _mm512_loadu_si512((const void*)(rp + c));
                                    _mm512_store_si512((void*)(bp + tc + c), b32);
                                    __m512i ab = _mm512_and_si512(b32, mask_abs512);
                                    __mmask32 nan_m = _mm512_cmpgt_epu16_mask(ab, inf16_512);
                                    vmax = _mm512_max_epu16(vmax, _mm512_maskz_mov_epi16((__mmask32)~nan_m, ab));
                                }
                                for (; c < cols; ++c) {
                                    uint16_t b16 = rp[c];
                                    bp[tc + c] = b16;
                                    uint16_t ab = b16 & 0x7FFFu;
                                    if (ab <= 0x7F80u && ab > smax) smax = ab;
                                }
                            } else {
                                const float* rp = w_f32 + row_off + tc;
                                for (; c + 32 <= cols; c += 32) {
                                    __m256i bf0 = _f32_to_bf16_rn_16(_mm512_loadu_ps(rp + c));
                                    __m256i bf1 = _f32_to_bf16_rn_16(_mm512_loadu_ps(rp + c + 16));
                                    __m512i b32 = _mm512_inserti64x4(_mm512_castsi256_si512(bf0), bf1, 1);
                                    _mm512_store_si512((void*)(bp + tc + c), b32);
                                    __m512i ab = _mm512_and_si512(b32, mask_abs512);
                                    __mmask32 nan_m = _mm512_cmpgt_epu16_mask(ab, inf16_512);
                                    vmax = _mm512_max_epu16(vmax, _mm512_maskz_mov_epi16((__mmask32)~nan_m, ab));
                                }
                                for (; c < cols; ++c) {
                                    uint16_t b16 = _f32_to_bf16_rn_scalar(rp[c]);
                                    bp[tc + c] = b16;
                                    uint16_t ab = b16 & 0x7FFFu;
                                    if (ab <= 0x7F80u && ab > smax) smax = ab;
                                }
                            }
                            tile_vmax[t] = vmax;
                            tile_smax[t] = smax;
                        }
                    }

                    for (int64_t t = 0; t < nt_sub; ++t) {
                        uint32_t exp_byte = 0;
                        _ue8m0_from_bf16_vmax(tile_vmax[t], tile_smax[t], &inv_sc_arr[t], &exp_byte);
                        int64_t kt = kt0 + t;
                        tw_row[kt >> 2] |= (int32_t)((exp_byte & 0xFFu) << ((kt & 3) * 8));
                    }

                    for (int64_t r = 0; r < rows; ++r) {
                        _quant_strip_pass2_row(
                            strip_bf16 + r * stride_bp,
                            q + b_off + (r0 + r) * K + c_base,
                            nt_sub,
                            cols_total,
                            inv_sc_arr,
                            can_stream
                        );
                    }
                }
            }
            if (can_stream) _mm_sfence();
        }
    }
    return alloc_failed ? -1 : 0;
}

/* Fused single-pass AVX-512 CPU AdamW (FP32 p, BF16/FP32 g, BF16 m/v SR) + 128x128 UE8M0 FP8 quant.
 * 0-ULP bit-identical on p, m, v, q_u8, and tile_words to unfused adamw_f32p_bf16mv_sr + GPU quant! */
int adamw_f32p_bf16mv_sr_fp8_quant(
    float* __restrict__ p,
    const void* __restrict__ g_raw,
    uint16_t* __restrict__ m,
    uint16_t* __restrict__ v,
    uint8_t* __restrict__ q,
    int32_t* __restrict__ tw,
    int64_t B, int64_t N, int64_t K,
    int g_is_bf16,
    float lr, float beta1, float beta2, float wd, float eps,
    float bc1_inv, float bc2_inv_sqrt, float grad_scale, int maximize,
    uint32_t seed, int num_threads
) {
    if (B <= 0 || N <= 0 || K <= 0) return 0;
    const float one_minus_b1 = 1.0f - beta1;
    const float one_minus_b2 = 1.0f - beta2;
    const float step_size = lr * bc1_inv;
    const float wd_scale = 1.0f - lr * wd;
    const float eff_gs = maximize ? -grad_scale : grad_scale;
    const int do_gs = (eff_gs != 1.0f);
    const int64_t n_tiles = (N + 127) / 128;
    const int64_t k_tiles = (K + 127) / 128;
    const int64_t k_packed = (k_tiles + 3) / 4;
    const int64_t total_strips = B * n_tiles;
    const int64_t k_super_tiles = (k_tiles <= 48) ? k_tiles : 48;
    const int64_t k_super = k_super_tiles * 128;
    const int can_stream = ((((uintptr_t)q) & 63u) == 0) && ((K & 63) == 0);
    const uint16_t* g_bf = (const uint16_t*)g_raw;
    const float* g_f32 = (const float*)g_raw;
    int alloc_failed = 0;

    #pragma omp parallel num_threads(num_threads) if(total_strips >= 2 && B * N * K >= 16384 && num_threads > 1)
    {
        uint16_t* strip_bf16 = _get_tls_fp8_strip((size_t)128 * (size_t)k_super);
        if (strip_bf16 == NULL) {
            #pragma omp atomic write
            alloc_failed = 1;
        }
        #pragma omp barrier
        if (!alloc_failed) {
            __m512i tile_vmax[48];
            uint16_t tile_smax[48];
            float inv_sc_arr[48];
            const __m512 v_b1 = _mm512_set1_ps(beta1);
            const __m512 v_1mb1 = _mm512_set1_ps(one_minus_b1);
            const __m512 v_b2 = _mm512_set1_ps(beta2);
            const __m512 v_1mb2 = _mm512_set1_ps(one_minus_b2);
            const __m512 v_ss = _mm512_set1_ps(step_size);
            const __m512 v_wd = _mm512_set1_ps(wd_scale);
            const __m512 v_bc2s = _mm512_set1_ps(bc2_inv_sqrt);
            const __m512 v_eps = _mm512_set1_ps(eps);
            const __m512 v_gs = _mm512_set1_ps(eff_gs);
            const __m512i lane_offs = _mm512_set_epi32(
                15, 14, 13, 12, 11, 10, 9, 8, 7, 6, 5, 4, 3, 2, 1, 0
            );
            const __m512i seed_vec = _mm512_set1_epi32((int)seed);
            const __m512i mask_abs512 = _mm512_set1_epi16(0x7FFF);
            const __m512i inf16_512 = _mm512_set1_epi16(0x7F80);

            #pragma omp for schedule(static) nowait
            for (int64_t strip = 0; strip < total_strips; ++strip) {
                int64_t b = strip / n_tiles;
                int64_t nt = strip % n_tiles;
                int64_t r0 = nt * 128;
                int64_t rows = (r0 + 128 <= N) ? 128 : (N - r0);
                int64_t b_off = b * N * K;
                int32_t* tw_row = tw + (b * n_tiles + nt) * k_packed;
                for (int64_t kp = 0; kp < k_packed; ++kp) tw_row[kp] = 0;

                for (int64_t kt0 = 0; kt0 < k_tiles; kt0 += k_super_tiles) {
                    int64_t nt_sub = (kt0 + k_super_tiles <= k_tiles) ? k_super_tiles : (k_tiles - kt0);
                    int64_t c_base = kt0 * 128;
                    int64_t cols_total = (c_base + nt_sub * 128 <= K) ? (nt_sub * 128) : (K - c_base);
                    int64_t stride_bp = nt_sub * 128;

                    for (int64_t t = 0; t < nt_sub; ++t) {
                        tile_vmax[t] = _mm512_setzero_si512();
                        tile_smax[t] = 0;
                    }

                    for (int64_t r = 0; r < rows; ++r) {
                        int64_t row_off = b_off + (r0 + r) * K + c_base;
                        uint16_t* bp = strip_bf16 + r * stride_bp;
                        for (int64_t t = 0; t < nt_sub; ++t) {
                            int64_t tc = t * 128;
                            int64_t cols = (tc + 128 <= cols_total) ? 128 : (cols_total - tc);
                            __m512i vmax = tile_vmax[t];
                            uint16_t smax = tile_smax[t];
                            int64_t c = 0;
                            for (; c + 32 <= cols; c += 32) {
                                int64_t i0 = row_off + tc + c;
                                __m512 vp0 = _mm512_loadu_ps(p + i0);
                                __m512 vg0 = g_is_bf16 ? _bf16_to_f32_512(g_bf + i0) : _mm512_loadu_ps(g_f32 + i0);
                                if (do_gs) vg0 = _mm512_mul_ps(vg0, v_gs);
                                __m512 vm0 = _bf16_to_f32_512(m + i0);
                                __m512 vv0 = _bf16_to_f32_512(v + i0);
                                vp0 = _mm512_mul_ps(vp0, v_wd);
                                vm0 = _mm512_fmadd_ps(v_1mb1, vg0, _mm512_mul_ps(v_b1, vm0));
                                vv0 = _mm512_fmadd_ps(v_1mb2, _mm512_mul_ps(vg0, vg0), _mm512_mul_ps(v_b2, vv0));
                                vp0 = _mm512_fnmadd_ps(
                                    v_ss,
                                    _mm512_div_ps(vm0, _mm512_fmadd_ps(_mm512_sqrt_ps(vv0), v_bc2s, v_eps)),
                                    vp0
                                );
                                _mm512_storeu_ps(p + i0, vp0);
                                uint32_t hi0 = (uint32_t)((uint64_t)i0 >> 32);
                                __m512i idx0 = _mm512_xor_si512(
                                    _mm512_add_epi32(_mm512_set1_epi32((int)(uint32_t)i0), lane_offs),
                                    _mm512_set1_epi32((int)hi0)
                                );
                                _f32_to_bf16_sr_pair_512(m + i0, vm0, v + i0, vv0, idx0, seed_vec);
                                __m256i bf0 = _f32_to_bf16_rn_16(vp0);

                                int64_t i1 = i0 + 16;
                                __m512 vp1 = _mm512_loadu_ps(p + i1);
                                __m512 vg1 = g_is_bf16 ? _bf16_to_f32_512(g_bf + i1) : _mm512_loadu_ps(g_f32 + i1);
                                if (do_gs) vg1 = _mm512_mul_ps(vg1, v_gs);
                                __m512 vm1 = _bf16_to_f32_512(m + i1);
                                __m512 vv1 = _bf16_to_f32_512(v + i1);
                                vp1 = _mm512_mul_ps(vp1, v_wd);
                                vm1 = _mm512_fmadd_ps(v_1mb1, vg1, _mm512_mul_ps(v_b1, vm1));
                                vv1 = _mm512_fmadd_ps(v_1mb2, _mm512_mul_ps(vg1, vg1), _mm512_mul_ps(v_b2, vv1));
                                vp1 = _mm512_fnmadd_ps(
                                    v_ss,
                                    _mm512_div_ps(vm1, _mm512_fmadd_ps(_mm512_sqrt_ps(vv1), v_bc2s, v_eps)),
                                    vp1
                                );
                                _mm512_storeu_ps(p + i1, vp1);
                                uint32_t hi1 = (uint32_t)((uint64_t)i1 >> 32);
                                __m512i idx1 = _mm512_xor_si512(
                                    _mm512_add_epi32(_mm512_set1_epi32((int)(uint32_t)i1), lane_offs),
                                    _mm512_set1_epi32((int)hi1)
                                );
                                _f32_to_bf16_sr_pair_512(m + i1, vm1, v + i1, vv1, idx1, seed_vec);
                                __m256i bf1 = _f32_to_bf16_rn_16(vp1);

                                __m512i b32 = _mm512_inserti64x4(_mm512_castsi256_si512(bf0), bf1, 1);
                                _mm512_store_si512((void*)(bp + tc + c), b32);
                                __m512i ab = _mm512_and_si512(b32, mask_abs512);
                                __mmask32 nan_m = _mm512_cmpgt_epu16_mask(ab, inf16_512);
                                vmax = _mm512_max_epu16(vmax, _mm512_maskz_mov_epi16((__mmask32)~nan_m, ab));
                            }
                            for (; c < cols; ++c) {
                                int64_t idx64 = row_off + tc + c;
                                float gf = (g_is_bf16 ? _bf16_to_f32_scalar(g_bf[idx64]) : g_f32[idx64]) * eff_gs;
                                float pf = p[idx64] * wd_scale;
                                float mf = beta1 * _bf16_to_f32_scalar(m[idx64]) + one_minus_b1 * gf;
                                float vf = beta2 * _bf16_to_f32_scalar(v[idx64]) + one_minus_b2 * gf * gf;
                                float denom = sqrtf(vf) * bc2_inv_sqrt + eps;
                                float pnew = pf - step_size * (mf / denom);
                                p[idx64] = pnew;
                                _f32_to_bf16_sr_pair_scalar(m + idx64, mf, v + idx64, vf, idx64, seed);
                                uint16_t b16 = _f32_to_bf16_rn_scalar(pnew);
                                bp[tc + c] = b16;
                                uint16_t ab = b16 & 0x7FFFu;
                                if (ab <= 0x7F80u && ab > smax) smax = ab;
                            }
                            tile_vmax[t] = vmax;
                            tile_smax[t] = smax;
                        }
                    }

                    for (int64_t t = 0; t < nt_sub; ++t) {
                        uint32_t exp_byte = 0;
                        _ue8m0_from_bf16_vmax(tile_vmax[t], tile_smax[t], &inv_sc_arr[t], &exp_byte);
                        int64_t kt = kt0 + t;
                        tw_row[kt >> 2] |= (int32_t)((exp_byte & 0xFFu) << ((kt & 3) * 8));
                    }

                    for (int64_t r = 0; r < rows; ++r) {
                        _quant_strip_pass2_row(
                            strip_bf16 + r * stride_bp,
                            q + b_off + (r0 + r) * K + c_base,
                            nt_sub,
                            cols_total,
                            inv_sc_arr,
                            can_stream
                        );
                    }
                }
            }
            if (can_stream) _mm_sfence();
        }
    }
    return alloc_failed ? -1 : 0;
}

/* Out-of-place non-temporal speculative AVX-512 CPU AdamW (FP32 p, BF16/FP32 g, BF16 m/v SR)
 * + 128x128 UE8M0 FP8 quant. Reads (p_in, g, m_in, v_in) without mutating originals and
 * streams updated (p_out, m_out, v_out, q, tw) with exact 0-ULP parity vs in-place
 * adamw_f32p_bf16mv_sr_fp8_quant. Supports sub-ms cooperative cancellation via cancel_flag.
 * Returns 0 on full completion, 1 if cancelled, -1 on TLS scratch allocation failure. */
int adamw_f32p_bf16mv_sr_fp8_quant_oop(
    const float* __restrict__ p_in,
    float* __restrict__ p_out,
    const void* __restrict__ g_raw,
    const uint16_t* __restrict__ m_in,
    uint16_t* __restrict__ m_out,
    const uint16_t* __restrict__ v_in,
    uint16_t* __restrict__ v_out,
    uint8_t* __restrict__ q,
    int32_t* __restrict__ tw,
    int64_t B, int64_t N, int64_t K,
    int g_is_bf16,
    float lr, float beta1, float beta2, float wd, float eps,
    float bc1_inv, float bc2_inv_sqrt, float grad_scale, int maximize,
    uint32_t seed, int num_threads,
    const int* cancel_flag
) {
    if (B <= 0 || N <= 0 || K <= 0) return 0;
    if (cancel_flag != NULL && __atomic_load_n(cancel_flag, __ATOMIC_RELAXED) != 0) return 1;
    const float one_minus_b1 = 1.0f - beta1;
    const float one_minus_b2 = 1.0f - beta2;
    const float step_size = lr * bc1_inv;
    const float wd_scale = 1.0f - lr * wd;
    const float eff_gs = maximize ? -grad_scale : grad_scale;
    const int do_gs = (eff_gs != 1.0f);
    const int64_t n_tiles = (N + 127) / 128;
    const int64_t k_tiles = (K + 127) / 128;
    const int64_t k_packed = (k_tiles + 3) / 4;
    const int64_t total_strips = B * n_tiles;
    const int64_t k_super_tiles = (k_tiles <= 48) ? k_tiles : 48;
    const int64_t k_super = k_super_tiles * 128;
    const int can_stream_q = ((((uintptr_t)q) & 63u) == 0) && ((K & 63) == 0);
    const int can_stream_p = ((((uintptr_t)p_out) & 63u) == 0) && ((K & 15) == 0);
    const int can_stream_mv = ((((uintptr_t)m_out) & 63u) == 0) && ((((uintptr_t)v_out) & 63u) == 0) && ((K & 31) == 0);
    const uint16_t* g_bf = (const uint16_t*)g_raw;
    const float* g_f32 = (const float*)g_raw;
    int alloc_failed = 0;
    int was_cancelled = 0;

    #pragma omp parallel num_threads(num_threads) if(total_strips >= 2 && B * N * K >= 16384 && num_threads > 1)
    {
        uint16_t* strip_bf16 = _get_tls_fp8_strip((size_t)128 * (size_t)k_super);
        if (strip_bf16 == NULL) {
            #pragma omp atomic write
            alloc_failed = 1;
        }
        #pragma omp barrier
        if (!alloc_failed) {
            __m512i tile_vmax[48];
            uint16_t tile_smax[48];
            float inv_sc_arr[48];
            const __m512 v_b1 = _mm512_set1_ps(beta1);
            const __m512 v_1mb1 = _mm512_set1_ps(one_minus_b1);
            const __m512 v_b2 = _mm512_set1_ps(beta2);
            const __m512 v_1mb2 = _mm512_set1_ps(one_minus_b2);
            const __m512 v_ss = _mm512_set1_ps(step_size);
            const __m512 v_wd = _mm512_set1_ps(wd_scale);
            const __m512 v_bc2s = _mm512_set1_ps(bc2_inv_sqrt);
            const __m512 v_eps = _mm512_set1_ps(eps);
            const __m512 v_gs = _mm512_set1_ps(eff_gs);
            const __m512i lane_offs = _mm512_set_epi32(
                15, 14, 13, 12, 11, 10, 9, 8, 7, 6, 5, 4, 3, 2, 1, 0
            );
            const __m512i seed_vec = _mm512_set1_epi32((int)seed);
            const __m512i mask_abs512 = _mm512_set1_epi16(0x7FFF);
            const __m512i inf16_512 = _mm512_set1_epi16(0x7F80);

            #pragma omp for schedule(static) nowait
            for (int64_t strip = 0; strip < total_strips; ++strip) {
                if (cancel_flag != NULL && __atomic_load_n(cancel_flag, __ATOMIC_RELAXED) != 0) {
                    #pragma omp atomic write
                    was_cancelled = 1;
                    continue;
                }
                int64_t b = strip / n_tiles;
                int64_t nt = strip % n_tiles;
                int64_t r0 = nt * 128;
                int64_t rows = (r0 + 128 <= N) ? 128 : (N - r0);
                int64_t b_off = b * N * K;
                int32_t* tw_row = tw + (b * n_tiles + nt) * k_packed;
                for (int64_t kp = 0; kp < k_packed; ++kp) tw_row[kp] = 0;

                for (int64_t kt0 = 0; kt0 < k_tiles; kt0 += k_super_tiles) {
                    if (cancel_flag != NULL && __atomic_load_n(cancel_flag, __ATOMIC_RELAXED) != 0) {
                        #pragma omp atomic write
                        was_cancelled = 1;
                        break;
                    }
                    int64_t nt_sub = (kt0 + k_super_tiles <= k_tiles) ? k_super_tiles : (k_tiles - kt0);
                    int64_t c_base = kt0 * 128;
                    int64_t cols_total = (c_base + nt_sub * 128 <= K) ? (nt_sub * 128) : (K - c_base);
                    int64_t stride_bp = nt_sub * 128;

                    for (int64_t t = 0; t < nt_sub; ++t) {
                        tile_vmax[t] = _mm512_setzero_si512();
                        tile_smax[t] = 0;
                    }

                    for (int64_t r = 0; r < rows; ++r) {
                        int64_t row_off = b_off + (r0 + r) * K + c_base;
                        uint16_t* bp = strip_bf16 + r * stride_bp;
                        for (int64_t t = 0; t < nt_sub; ++t) {
                            int64_t tc = t * 128;
                            int64_t cols = (tc + 128 <= cols_total) ? 128 : (cols_total - tc);
                            __m512i vmax = tile_vmax[t];
                            uint16_t smax = tile_smax[t];
                            int64_t c = 0;
                            for (; c + 32 <= cols; c += 32) {
                                int64_t i0 = row_off + tc + c;
                                __m512 vp0 = _mm512_loadu_ps(p_in + i0);
                                __m512 vg0 = g_is_bf16 ? _bf16_to_f32_512(g_bf + i0) : _mm512_loadu_ps(g_f32 + i0);
                                if (do_gs) vg0 = _mm512_mul_ps(vg0, v_gs);
                                __m512 vm0 = _bf16_to_f32_512(m_in + i0);
                                __m512 vv0 = _bf16_to_f32_512(v_in + i0);
                                vp0 = _mm512_mul_ps(vp0, v_wd);
                                vm0 = _mm512_fmadd_ps(v_1mb1, vg0, _mm512_mul_ps(v_b1, vm0));
                                vv0 = _mm512_fmadd_ps(v_1mb2, _mm512_mul_ps(vg0, vg0), _mm512_mul_ps(v_b2, vv0));
                                vp0 = _mm512_fnmadd_ps(
                                    v_ss,
                                    _mm512_div_ps(vm0, _mm512_fmadd_ps(_mm512_sqrt_ps(vv0), v_bc2s, v_eps)),
                                    vp0
                                );
                                if (can_stream_p) {
                                    _mm512_stream_ps(p_out + i0, vp0);
                                } else {
                                    _mm512_storeu_ps(p_out + i0, vp0);
                                }
                                uint32_t hi0 = (uint32_t)((uint64_t)i0 >> 32);
                                __m512i idx0 = _mm512_xor_si512(
                                    _mm512_add_epi32(_mm512_set1_epi32((int)(uint32_t)i0), lane_offs),
                                    _mm512_set1_epi32((int)hi0)
                                );
                                __m256i sm0, sv0;
                                _f32_to_bf16_sr_pair_vals_512(vm0, vv0, idx0, seed_vec, &sm0, &sv0);
                                __m256i bf0 = _f32_to_bf16_rn_16(vp0);

                                int64_t i1 = i0 + 16;
                                __m512 vp1 = _mm512_loadu_ps(p_in + i1);
                                __m512 vg1 = g_is_bf16 ? _bf16_to_f32_512(g_bf + i1) : _mm512_loadu_ps(g_f32 + i1);
                                if (do_gs) vg1 = _mm512_mul_ps(vg1, v_gs);
                                __m512 vm1 = _bf16_to_f32_512(m_in + i1);
                                __m512 vv1 = _bf16_to_f32_512(v_in + i1);
                                vp1 = _mm512_mul_ps(vp1, v_wd);
                                vm1 = _mm512_fmadd_ps(v_1mb1, vg1, _mm512_mul_ps(v_b1, vm1));
                                vv1 = _mm512_fmadd_ps(v_1mb2, _mm512_mul_ps(vg1, vg1), _mm512_mul_ps(v_b2, vv1));
                                vp1 = _mm512_fnmadd_ps(
                                    v_ss,
                                    _mm512_div_ps(vm1, _mm512_fmadd_ps(_mm512_sqrt_ps(vv1), v_bc2s, v_eps)),
                                    vp1
                                );
                                if (can_stream_p) {
                                    _mm512_stream_ps(p_out + i1, vp1);
                                } else {
                                    _mm512_storeu_ps(p_out + i1, vp1);
                                }
                                uint32_t hi1 = (uint32_t)((uint64_t)i1 >> 32);
                                __m512i idx1 = _mm512_xor_si512(
                                    _mm512_add_epi32(_mm512_set1_epi32((int)(uint32_t)i1), lane_offs),
                                    _mm512_set1_epi32((int)hi1)
                                );
                                __m256i sm1, sv1;
                                _f32_to_bf16_sr_pair_vals_512(vm1, vv1, idx1, seed_vec, &sm1, &sv1);
                                __m256i bf1 = _f32_to_bf16_rn_16(vp1);

                                if (can_stream_mv) {
                                    _mm512_stream_si512(
                                        (void*)(m_out + i0),
                                        _mm512_inserti64x4(_mm512_castsi256_si512(sm0), sm1, 1)
                                    );
                                    _mm512_stream_si512(
                                        (void*)(v_out + i0),
                                        _mm512_inserti64x4(_mm512_castsi256_si512(sv0), sv1, 1)
                                    );
                                } else {
                                    _mm256_storeu_si256((__m256i*)(m_out + i0), sm0);
                                    _mm256_storeu_si256((__m256i*)(v_out + i0), sv0);
                                    _mm256_storeu_si256((__m256i*)(m_out + i1), sm1);
                                    _mm256_storeu_si256((__m256i*)(v_out + i1), sv1);
                                }

                                __m512i b32 = _mm512_inserti64x4(_mm512_castsi256_si512(bf0), bf1, 1);
                                _mm512_store_si512((void*)(bp + tc + c), b32);
                                __m512i ab = _mm512_and_si512(b32, mask_abs512);
                                __mmask32 nan_m = _mm512_cmpgt_epu16_mask(ab, inf16_512);
                                vmax = _mm512_max_epu16(vmax, _mm512_maskz_mov_epi16((__mmask32)~nan_m, ab));
                            }
                            for (; c < cols; ++c) {
                                int64_t idx = row_off + tc + c;
                                float fp = p_in[idx];
                                float fg = g_is_bf16 ? _bf16_to_f32_scalar(g_bf[idx]) : g_f32[idx];
                                if (do_gs) fg *= eff_gs;
                                float fm = beta1 * _bf16_to_f32_scalar(m_in[idx]) + one_minus_b1 * fg;
                                float fv = beta2 * _bf16_to_f32_scalar(v_in[idx]) + one_minus_b2 * (fg * fg);
                                fp = fp * wd_scale - step_size * (fm / (sqrtf(fv) * bc2_inv_sqrt + eps));
                                p_out[idx] = fp;
                                _f32_to_bf16_sr_pair_scalar(m_out + idx, fm, v_out + idx, fv, idx, seed);
                                uint16_t b16 = _f32_to_bf16_rn_scalar(fp);
                                bp[tc + c] = b16;
                                uint16_t ab = b16 & 0x7FFFu;
                                if (ab <= 0x7F80u && ab > smax) smax = ab;
                            }
                            tile_vmax[t] = vmax;
                            tile_smax[t] = smax;
                        }
                    }

                    for (int64_t t = 0; t < nt_sub; ++t) {
                        uint32_t exp_byte = 0;
                        _ue8m0_from_bf16_vmax(tile_vmax[t], tile_smax[t], &inv_sc_arr[t], &exp_byte);
                        int64_t kt = kt0 + t;
                        tw_row[kt >> 2] |= (int32_t)((exp_byte & 0xFFu) << ((kt & 3) * 8));
                    }

                    for (int64_t r = 0; r < rows; ++r) {
                        _quant_strip_pass2_row(
                            strip_bf16 + r * stride_bp,
                            q + b_off + (r0 + r) * K + c_base,
                            nt_sub,
                            cols_total,
                            inv_sc_arr,
                            can_stream_q
                        );
                    }
                }
            }
            if (can_stream_q || can_stream_p || can_stream_mv) _mm_sfence();
        }
    }
    if (alloc_failed) return -1;
    if (was_cancelled || (cancel_flag != NULL && __atomic_load_n(cancel_flag, __ATOMIC_RELAXED) != 0)) return 1;
    return 0;
}

/* Fused single-pass AVX-512 CPU AdamW (FP32 p, BF16/FP32 g, FP32 m/v) + 128x128 UE8M0 FP8 quant. */
int adamw_f32p_f32mv_fp8_quant(
    float* __restrict__ p,
    const void* __restrict__ g_raw,
    float* __restrict__ m,
    float* __restrict__ v,
    uint8_t* __restrict__ q,
    int32_t* __restrict__ tw,
    int64_t B, int64_t N, int64_t K,
    int g_is_bf16,
    float lr, float beta1, float beta2, float wd, float eps,
    float bc1_inv, float bc2_inv_sqrt, float grad_scale, int maximize,
    int num_threads
) {
    if (B <= 0 || N <= 0 || K <= 0) return 0;
    const float one_minus_b1 = 1.0f - beta1;
    const float one_minus_b2 = 1.0f - beta2;
    const float step_size = lr * bc1_inv;
    const float wd_scale = 1.0f - lr * wd;
    const float eff_gs = maximize ? -grad_scale : grad_scale;
    const int do_gs = (eff_gs != 1.0f);
    const int64_t n_tiles = (N + 127) / 128;
    const int64_t k_tiles = (K + 127) / 128;
    const int64_t k_packed = (k_tiles + 3) / 4;
    const int64_t total_strips = B * n_tiles;
    const int64_t k_super_tiles = (k_tiles <= 48) ? k_tiles : 48;
    const int64_t k_super = k_super_tiles * 128;
    const int can_stream = ((((uintptr_t)q) & 63u) == 0) && ((K & 63) == 0);
    const uint16_t* g_bf = (const uint16_t*)g_raw;
    const float* g_f32 = (const float*)g_raw;
    int alloc_failed = 0;

    #pragma omp parallel num_threads(num_threads) if(total_strips >= 2 && B * N * K >= 16384 && num_threads > 1)
    {
        uint16_t* strip_bf16 = _get_tls_fp8_strip((size_t)128 * (size_t)k_super);
        if (strip_bf16 == NULL) {
            #pragma omp atomic write
            alloc_failed = 1;
        }
        #pragma omp barrier
        if (!alloc_failed) {
            __m512i tile_vmax[48];
            uint16_t tile_smax[48];
            float inv_sc_arr[48];
            const __m512 v_b1 = _mm512_set1_ps(beta1);
            const __m512 v_1mb1 = _mm512_set1_ps(one_minus_b1);
            const __m512 v_b2 = _mm512_set1_ps(beta2);
            const __m512 v_1mb2 = _mm512_set1_ps(one_minus_b2);
            const __m512 v_ss = _mm512_set1_ps(step_size);
            const __m512 v_wd = _mm512_set1_ps(wd_scale);
            const __m512 v_bc2s = _mm512_set1_ps(bc2_inv_sqrt);
            const __m512 v_eps = _mm512_set1_ps(eps);
            const __m512 v_gs = _mm512_set1_ps(eff_gs);
            const __m512i mask_abs512 = _mm512_set1_epi16(0x7FFF);
            const __m512i inf16_512 = _mm512_set1_epi16(0x7F80);

            #pragma omp for schedule(static) nowait
            for (int64_t strip = 0; strip < total_strips; ++strip) {
                int64_t b = strip / n_tiles;
                int64_t nt = strip % n_tiles;
                int64_t r0 = nt * 128;
                int64_t rows = (r0 + 128 <= N) ? 128 : (N - r0);
                int64_t b_off = b * N * K;
                int32_t* tw_row = tw + (b * n_tiles + nt) * k_packed;
                for (int64_t kp = 0; kp < k_packed; ++kp) tw_row[kp] = 0;

                for (int64_t kt0 = 0; kt0 < k_tiles; kt0 += k_super_tiles) {
                    int64_t nt_sub = (kt0 + k_super_tiles <= k_tiles) ? k_super_tiles : (k_tiles - kt0);
                    int64_t c_base = kt0 * 128;
                    int64_t cols_total = (c_base + nt_sub * 128 <= K) ? (nt_sub * 128) : (K - c_base);
                    int64_t stride_bp = nt_sub * 128;

                    for (int64_t t = 0; t < nt_sub; ++t) {
                        tile_vmax[t] = _mm512_setzero_si512();
                        tile_smax[t] = 0;
                    }

                    for (int64_t r = 0; r < rows; ++r) {
                        int64_t row_off = b_off + (r0 + r) * K + c_base;
                        uint16_t* bp = strip_bf16 + r * stride_bp;
                        for (int64_t t = 0; t < nt_sub; ++t) {
                            int64_t tc = t * 128;
                            int64_t cols = (tc + 128 <= cols_total) ? 128 : (cols_total - tc);
                            __m512i vmax = tile_vmax[t];
                            uint16_t smax = tile_smax[t];
                            int64_t c = 0;
                            for (; c + 32 <= cols; c += 32) {
                                int64_t i0 = row_off + tc + c;
                                __m512 vp0 = _mm512_loadu_ps(p + i0);
                                __m512 vg0 = g_is_bf16 ? _bf16_to_f32_512(g_bf + i0) : _mm512_loadu_ps(g_f32 + i0);
                                if (do_gs) vg0 = _mm512_mul_ps(vg0, v_gs);
                                __m512 vm0 = _mm512_loadu_ps(m + i0);
                                __m512 vv0 = _mm512_loadu_ps(v + i0);
                                vp0 = _mm512_mul_ps(vp0, v_wd);
                                vm0 = _mm512_fmadd_ps(v_1mb1, vg0, _mm512_mul_ps(v_b1, vm0));
                                vv0 = _mm512_fmadd_ps(v_1mb2, _mm512_mul_ps(vg0, vg0), _mm512_mul_ps(v_b2, vv0));
                                vp0 = _mm512_fnmadd_ps(
                                    v_ss,
                                    _mm512_div_ps(vm0, _mm512_fmadd_ps(_mm512_sqrt_ps(vv0), v_bc2s, v_eps)),
                                    vp0
                                );
                                _mm512_storeu_ps(p + i0, vp0);
                                _mm512_storeu_ps(m + i0, vm0);
                                _mm512_storeu_ps(v + i0, vv0);
                                __m256i bf0 = _f32_to_bf16_rn_16(vp0);

                                int64_t i1 = i0 + 16;
                                __m512 vp1 = _mm512_loadu_ps(p + i1);
                                __m512 vg1 = g_is_bf16 ? _bf16_to_f32_512(g_bf + i1) : _mm512_loadu_ps(g_f32 + i1);
                                if (do_gs) vg1 = _mm512_mul_ps(vg1, v_gs);
                                __m512 vm1 = _mm512_loadu_ps(m + i1);
                                __m512 vv1 = _mm512_loadu_ps(v + i1);
                                vp1 = _mm512_mul_ps(vp1, v_wd);
                                vm1 = _mm512_fmadd_ps(v_1mb1, vg1, _mm512_mul_ps(v_b1, vm1));
                                vv1 = _mm512_fmadd_ps(v_1mb2, _mm512_mul_ps(vg1, vg1), _mm512_mul_ps(v_b2, vv1));
                                vp1 = _mm512_fnmadd_ps(
                                    v_ss,
                                    _mm512_div_ps(vm1, _mm512_fmadd_ps(_mm512_sqrt_ps(vv1), v_bc2s, v_eps)),
                                    vp1
                                );
                                _mm512_storeu_ps(p + i1, vp1);
                                _mm512_storeu_ps(m + i1, vm1);
                                _mm512_storeu_ps(v + i1, vv1);
                                __m256i bf1 = _f32_to_bf16_rn_16(vp1);

                                __m512i b32 = _mm512_inserti64x4(_mm512_castsi256_si512(bf0), bf1, 1);
                                _mm512_store_si512((void*)(bp + tc + c), b32);
                                __m512i ab = _mm512_and_si512(b32, mask_abs512);
                                __mmask32 nan_m = _mm512_cmpgt_epu16_mask(ab, inf16_512);
                                vmax = _mm512_max_epu16(vmax, _mm512_maskz_mov_epi16((__mmask32)~nan_m, ab));
                            }
                            for (; c < cols; ++c) {
                                int64_t idx64 = row_off + tc + c;
                                float gf = (g_is_bf16 ? _bf16_to_f32_scalar(g_bf[idx64]) : g_f32[idx64]) * eff_gs;
                                float pf = p[idx64] * wd_scale;
                                float mf = beta1 * m[idx64] + one_minus_b1 * gf;
                                float vf = beta2 * v[idx64] + one_minus_b2 * gf * gf;
                                float denom = sqrtf(vf) * bc2_inv_sqrt + eps;
                                float pnew = pf - step_size * (mf / denom);
                                p[idx64] = pnew;
                                m[idx64] = mf;
                                v[idx64] = vf;
                                uint16_t b16 = _f32_to_bf16_rn_scalar(pnew);
                                bp[tc + c] = b16;
                                uint16_t ab = b16 & 0x7FFFu;
                                if (ab <= 0x7F80u && ab > smax) smax = ab;
                            }
                            tile_vmax[t] = vmax;
                            tile_smax[t] = smax;
                        }
                    }

                    for (int64_t t = 0; t < nt_sub; ++t) {
                        uint32_t exp_byte = 0;
                        _ue8m0_from_bf16_vmax(tile_vmax[t], tile_smax[t], &inv_sc_arr[t], &exp_byte);
                        int64_t kt = kt0 + t;
                        tw_row[kt >> 2] |= (int32_t)((exp_byte & 0xFFu) << ((kt & 3) * 8));
                    }

                    for (int64_t r = 0; r < rows; ++r) {
                        _quant_strip_pass2_row(
                            strip_bf16 + r * stride_bp,
                            q + b_off + (r0 + r) * K + c_base,
                            nt_sub,
                            cols_total,
                            inv_sc_arr,
                            can_stream
                        );
                    }
                }
            }
            if (can_stream) _mm_sfence();
        }
    }
    return alloc_failed ? -1 : 0;
}

/* Coalesced batch pack (+ exact IEEE-754 RN-even FP32->BF16 cast) for CPU-offloaded FSDP2 AllGather.
 * mode == 0: byte-exact memcpy of src_counts[t] bytes into dst_bytes + dst_byte_offsets[t].
 * mode == 1: exact 0-ULP IEEE-754 RN-even float32->bfloat16 of src_counts[t] float32 elems. */
void pack_cpu_shards_batch(
    uint8_t* __restrict__ dst_bytes,
    const int64_t* __restrict__ dst_byte_offsets,
    const uintptr_t* __restrict__ src_ptrs,
    const int64_t* __restrict__ src_counts,
    const int32_t* __restrict__ src_modes,
    int64_t n_tensors,
    int64_t total_out_bytes,
    int64_t max_out_bytes,
    int num_threads
) {
    if (n_tensors <= 0) return;
    if (max_out_bytes >= (512LL * 1024LL) && total_out_bytes >= (512LL * 1024LL) && num_threads > 1) {
        /* Single barrier-free parallel region across all tensors in the FSDP group. */
        #pragma omp parallel num_threads(num_threads)
        {
            const int tid = omp_get_thread_num();
            const int nthr = omp_get_num_threads();
            for (int64_t t = 0; t < n_tensors; ++t) {
                int64_t count = src_counts[t];
                if (count <= 0) continue;
                uint8_t* dst = dst_bytes + dst_byte_offsets[t];
                const void* src = (const void*)src_ptrs[t];
                if (src_modes[t] == 1) {
                    const float* sp = (const float*)src;
                    uint16_t* dp = (uint16_t*)dst;
                    if (count >= 131072) {
                        int64_t n_vec = count & ~15LL;
                        int64_t n_chunks = n_vec >> 4;
                        int64_t c_lo = (n_chunks * (int64_t)tid) / nthr;
                        int64_t c_hi = (n_chunks * (int64_t)(tid + 1)) / nthr;
                        for (int64_t c = c_lo; c < c_hi; ++c) {
                            int64_t i = c << 4;
                            __m256i bf = _f32_to_bf16_rn_16(_mm512_loadu_ps(sp + i));
                            _mm256_storeu_si256((__m256i*)(dp + i), bf);
                        }
                        if (tid == 0) {
                            for (int64_t i = n_vec; i < count; ++i) {
                                dp[i] = _f32_to_bf16_rn_scalar(sp[i]);
                            }
                        }
                    } else if (tid == (int)(t % nthr)) {
                        int64_t n_vec = count & ~15LL;
                        for (int64_t i = 0; i < n_vec; i += 16) {
                            __m256i bf = _f32_to_bf16_rn_16(_mm512_loadu_ps(sp + i));
                            _mm256_storeu_si256((__m256i*)(dp + i), bf);
                        }
                        for (int64_t i = n_vec; i < count; ++i) {
                            dp[i] = _f32_to_bf16_rn_scalar(sp[i]);
                        }
                    }
                } else {
                    if (count >= (512LL * 1024LL)) {
                        const uint8_t* sp = (const uint8_t*)src;
                        int64_t lo = (count * (int64_t)tid) / nthr;
                        int64_t hi = (count * (int64_t)(tid + 1)) / nthr;
                        if (lo < hi) memcpy(dst + lo, sp + lo, (size_t)(hi - lo));
                    } else if (tid == (int)(t % nthr)) {
                        memcpy(dst, src, (size_t)count);
                    }
                }
            }
        }
        return;
    }

    #pragma omp parallel for num_threads(num_threads) if(total_out_bytes >= (512LL * 1024LL) && n_tensors >= 4 && num_threads > 1) schedule(guided)
    for (int64_t t = 0; t < n_tensors; ++t) {
        int64_t count = src_counts[t];
        if (count <= 0) continue;
        uint8_t* dst = dst_bytes + dst_byte_offsets[t];
        const void* src = (const void*)src_ptrs[t];
        if (src_modes[t] == 1) {
            const float* sp = (const float*)src;
            uint16_t* dp = (uint16_t*)dst;
            int64_t n_vec = count & ~15LL;
            for (int64_t i = 0; i < n_vec; i += 16) {
                __m256i bf = _f32_to_bf16_rn_16(_mm512_loadu_ps(sp + i));
                _mm256_storeu_si256((__m256i*)(dp + i), bf);
            }
            for (int64_t i = n_vec; i < count; ++i) {
                dp[i] = _f32_to_bf16_rn_scalar(sp[i]);
            }
        } else {
            memcpy(dst, src, (size_t)count);
        }
    }
}
"""

_AVX512_LIB_LOCK = threading.Lock()
_AVX512_LIB_LOADED: bool = False
_AVX512_LIB_HANDLE: Any = None


def _cpu_supports_avx512f_bw() -> bool:
    if not sys.platform.startswith("linux"):
        return False
    try:
        with open("/proc/cpuinfo", encoding="utf-8") as fh:
            for line in fh:
                if line.startswith("flags"):
                    flags = set(line.split())
                    return "avx512f" in flags and "avx512bw" in flags and "fma" in flags
    except Exception:
        return False
    return False


def _resolve_cpu_ext_cache_dir() -> Path:
    """Resolve compiler-cache directory for compiled AVX-512 CPU-offload helpers.

    Explicit ``XDG_CACHE_HOME`` takes precedence over the default local NVMe
    cache directory so isolated test runs and custom deployments can always
    redirect ``cpu_ext`` builds cleanly.
    """
    xdg_cache = os.environ.get("XDG_CACHE_HOME", "").strip()
    if xdg_cache:
        return Path(xdg_cache).expanduser() / "invariant_kernel" / "cpu_ext"
    default_cache = Path.home() / ".cache" / "invariant_kernel" / "cpu_ext"
    try:
        default_cache.mkdir(parents=True, exist_ok=True)
        if os.access(default_cache, os.W_OK):
            return default_cache
    except OSError:
        pass
    return Path(tempfile.gettempdir()) / "invariant_kernel_cpu_ext"


def _get_avx512_cpu_offload_lib() -> Any:
    """Lazily compile/load the content-hashed AVX-512 OpenMP helper library (fail-open to None)."""
    global _AVX512_LIB_LOADED, _AVX512_LIB_HANDLE
    if _AVX512_LIB_LOADED:
        return _AVX512_LIB_HANDLE
    with _AVX512_LIB_LOCK:
        if _AVX512_LIB_LOADED:
            return _AVX512_LIB_HANDLE
        lib: Any = None
        try:
            if _cpu_supports_avx512f_bw():
                compiler = shutil.which("gcc")
                if compiler is not None:
                    src_hash = hashlib.sha256(_AVX512_CPU_OFFLOAD_C_SRC.encode("utf-8")).hexdigest()[:16]
                    cache_dir = _resolve_cpu_ext_cache_dir()
                    cache_dir.mkdir(parents=True, exist_ok=True)
                    so_path = cache_dir / f"cpu_offload_avx512_{src_hash}.so"
                    if not so_path.is_file():
                        pid = os.getpid()
                        tmp_c = cache_dir / f"cpu_offload_avx512_{src_hash}_{pid}.c"
                        tmp_so = cache_dir / f"cpu_offload_avx512_{src_hash}_{pid}.so"
                        try:
                            tmp_c.write_text(_AVX512_CPU_OFFLOAD_C_SRC, encoding="utf-8")
                            proc = subprocess.run(
                                [
                                    compiler,
                                    "-O3",
                                    "-mavx512f",
                                    "-mavx512bw",
                                    "-mfma",
                                    "-fopenmp",
                                    "-shared",
                                    "-fPIC",
                                    str(tmp_c),
                                    "-o",
                                    str(tmp_so),
                                    "-lm",
                                ],
                                stdout=subprocess.PIPE,
                                stderr=subprocess.PIPE,
                                check=False,
                            )
                            if proc.returncode == 0 and tmp_so.is_file():
                                os.replace(str(tmp_so), str(so_path))
                        finally:
                            for p_tmp in (tmp_c, tmp_so):
                                try:
                                    if p_tmp.exists():
                                        p_tmp.unlink()
                                except OSError:
                                    pass
                    if so_path.is_file():
                        loaded = ctypes.CDLL(str(so_path))
                        loaded.adamw_f32p_bf16g_f32mv.argtypes = [
                            ctypes.c_void_p,
                            ctypes.c_void_p,
                            ctypes.c_void_p,
                            ctypes.c_void_p,
                            ctypes.c_int64,
                            ctypes.c_float,
                            ctypes.c_float,
                            ctypes.c_float,
                            ctypes.c_float,
                            ctypes.c_float,
                            ctypes.c_float,
                            ctypes.c_float,
                            ctypes.c_float,
                            ctypes.c_int,
                            ctypes.c_int,
                        ]
                        loaded.adamw_f32p_bf16mv_sr.argtypes = [
                            ctypes.c_void_p,
                            ctypes.c_void_p,
                            ctypes.c_void_p,
                            ctypes.c_void_p,
                            ctypes.c_int64,
                            ctypes.c_int,
                            ctypes.c_float,
                            ctypes.c_float,
                            ctypes.c_float,
                            ctypes.c_float,
                            ctypes.c_float,
                            ctypes.c_float,
                            ctypes.c_float,
                            ctypes.c_float,
                            ctypes.c_int,
                            ctypes.c_uint32,
                            ctypes.c_int,
                        ]
                        loaded.bf16_sum_sq.argtypes = [
                            ctypes.c_void_p,
                            ctypes.c_int64,
                            ctypes.c_int,
                        ]
                        loaded.bf16_sum_sq.restype = ctypes.c_double
                        loaded.bf16_copy_nt.argtypes = [
                            ctypes.c_void_p,
                            ctypes.c_void_p,
                            ctypes.c_int64,
                            ctypes.c_int,
                        ]
                        loaded.bf16_copy_nt_sum_sq.argtypes = [
                            ctypes.c_void_p,
                            ctypes.c_void_p,
                            ctypes.c_int64,
                            ctypes.c_int,
                        ]
                        loaded.bf16_copy_nt_sum_sq.restype = ctypes.c_double
                        loaded.bf16_pair_add_to_f32.argtypes = [
                            ctypes.c_void_p,
                            ctypes.c_void_p,
                            ctypes.c_void_p,
                            ctypes.c_int64,
                            ctypes.c_int,
                        ]
                        loaded.bf16_pair_add_to_f32_sum_sq.argtypes = [
                            ctypes.c_void_p,
                            ctypes.c_void_p,
                            ctypes.c_void_p,
                            ctypes.c_int64,
                            ctypes.c_int,
                        ]
                        loaded.bf16_pair_add_to_f32_sum_sq.restype = ctypes.c_double
                        loaded.f32_add_bf16_inplace.argtypes = [
                            ctypes.c_void_p,
                            ctypes.c_void_p,
                            ctypes.c_int64,
                            ctypes.c_int,
                        ]
                        loaded.f32_add_bf16_inplace_sum_sq.argtypes = [
                            ctypes.c_void_p,
                            ctypes.c_void_p,
                            ctypes.c_int64,
                            ctypes.c_int,
                        ]
                        loaded.f32_add_bf16_inplace_sum_sq.restype = ctypes.c_double
                        loaded.f32_add_inplace_sum_sq.argtypes = [
                            ctypes.c_void_p,
                            ctypes.c_void_p,
                            ctypes.c_int64,
                            ctypes.c_int,
                        ]
                        loaded.f32_add_inplace_sum_sq.restype = ctypes.c_double
                        loaded.fp8_quant_weight_128x128_cpu.argtypes = [
                            ctypes.c_void_p,
                            ctypes.c_void_p,
                            ctypes.c_void_p,
                            ctypes.c_int64,
                            ctypes.c_int64,
                            ctypes.c_int64,
                            ctypes.c_int,
                            ctypes.c_int,
                        ]
                        loaded.fp8_quant_weight_128x128_cpu.restype = ctypes.c_int
                        loaded.adamw_f32p_bf16mv_sr_fp8_quant.argtypes = [
                            ctypes.c_void_p,
                            ctypes.c_void_p,
                            ctypes.c_void_p,
                            ctypes.c_void_p,
                            ctypes.c_void_p,
                            ctypes.c_void_p,
                            ctypes.c_int64,
                            ctypes.c_int64,
                            ctypes.c_int64,
                            ctypes.c_int,
                            ctypes.c_float,
                            ctypes.c_float,
                            ctypes.c_float,
                            ctypes.c_float,
                            ctypes.c_float,
                            ctypes.c_float,
                            ctypes.c_float,
                            ctypes.c_float,
                            ctypes.c_int,
                            ctypes.c_uint32,
                            ctypes.c_int,
                        ]
                        loaded.adamw_f32p_bf16mv_sr_fp8_quant.restype = ctypes.c_int
                        loaded.adamw_f32p_bf16mv_sr_fp8_quant_oop.argtypes = [
                            ctypes.c_void_p,
                            ctypes.c_void_p,
                            ctypes.c_void_p,
                            ctypes.c_void_p,
                            ctypes.c_void_p,
                            ctypes.c_void_p,
                            ctypes.c_void_p,
                            ctypes.c_void_p,
                            ctypes.c_void_p,
                            ctypes.c_int64,
                            ctypes.c_int64,
                            ctypes.c_int64,
                            ctypes.c_int,
                            ctypes.c_float,
                            ctypes.c_float,
                            ctypes.c_float,
                            ctypes.c_float,
                            ctypes.c_float,
                            ctypes.c_float,
                            ctypes.c_float,
                            ctypes.c_float,
                            ctypes.c_int,
                            ctypes.c_uint32,
                            ctypes.c_int,
                            ctypes.c_void_p,
                        ]
                        loaded.adamw_f32p_bf16mv_sr_fp8_quant_oop.restype = ctypes.c_int
                        loaded.adamw_f32p_f32mv_fp8_quant.argtypes = [
                            ctypes.c_void_p,
                            ctypes.c_void_p,
                            ctypes.c_void_p,
                            ctypes.c_void_p,
                            ctypes.c_void_p,
                            ctypes.c_void_p,
                            ctypes.c_int64,
                            ctypes.c_int64,
                            ctypes.c_int64,
                            ctypes.c_int,
                            ctypes.c_float,
                            ctypes.c_float,
                            ctypes.c_float,
                            ctypes.c_float,
                            ctypes.c_float,
                            ctypes.c_float,
                            ctypes.c_float,
                            ctypes.c_float,
                            ctypes.c_int,
                            ctypes.c_int,
                        ]
                        loaded.adamw_f32p_f32mv_fp8_quant.restype = ctypes.c_int
                        loaded.pack_cpu_shards_batch.argtypes = [
                            ctypes.c_void_p,
                            ctypes.c_void_p,
                            ctypes.c_void_p,
                            ctypes.c_void_p,
                            ctypes.c_void_p,
                            ctypes.c_int64,
                            ctypes.c_int64,
                            ctypes.c_int64,
                            ctypes.c_int,
                        ]
                        lib = loaded
        except Exception:
            lib = None
        _AVX512_LIB_HANDLE = lib
        _AVX512_LIB_LOADED = True
        return _AVX512_LIB_HANDLE


def quantize_fp8_weight_128x128_cpu(
    weight: torch.Tensor,
    *,
    out_q_u8: torch.Tensor | None = None,
    out_tile_words: torch.Tensor | None = None,
    num_threads: int | None = None,
) -> tuple[torch.Tensor, torch.Tensor] | None:
    """Bit-exact (0-ULP vs SM100 GPU) AVX-512 128x128 UE8M0 FP8 E4M3FN CPU weight quantizer.

    Accepts 2D ``[N, K]`` or 3D ``[B, N, K]`` CPU ``float32`` or ``bfloat16`` weights
    (including non-128 ``N``/``K`` tails) and writes contiguous ``uint8`` FP8 E4M3FN
    payload + compact ``int32`` packed UE8M0 ``tile_words`` of shape
    ``[..., ceil(N/128), ceil(ceil(K/128)/4)]``. Returns ``None`` when the AVX-512
    helper library is unavailable so callers can fail-open cleanly.
    """
    lib = _get_avx512_cpu_offload_lib()
    if lib is None:
        return None
    if weight.device.type != "cpu" or weight.ndim not in (2, 3):
        return None
    if weight.dtype not in (torch.float32, torch.bfloat16):
        return None
    w = weight if weight.is_contiguous() else weight.contiguous()
    is_2d = w.ndim == 2
    b = 1 if is_2d else int(w.shape[0])
    n = int(w.shape[-2])
    k = int(w.shape[-1])
    n_tiles = (n + 127) // 128
    k_tiles = (k + 127) // 128
    k_packed = (k_tiles + 3) // 4
    q_shape = (n, k) if is_2d else (b, n, k)
    tw_shape = (n_tiles, k_packed) if is_2d else (b, n_tiles, k_packed)

    if out_q_u8 is not None:
        if (
            out_q_u8.device.type != "cpu"
            or out_q_u8.dtype is not torch.uint8
            or not out_q_u8.is_contiguous()
            or tuple(out_q_u8.shape) != q_shape
        ):
            raise ValueError(
                f"out_q_u8 must be contiguous CPU uint8 with shape {q_shape}, "
                f"got {tuple(out_q_u8.shape)} ({out_q_u8.dtype}, {out_q_u8.device})"
            )
        q_u8 = out_q_u8
    else:
        q_u8 = torch.empty(q_shape, dtype=torch.uint8, device="cpu")

    if out_tile_words is not None:
        if (
            out_tile_words.device.type != "cpu"
            or out_tile_words.dtype is not torch.int32
            or not out_tile_words.is_contiguous()
            or tuple(out_tile_words.shape) != tw_shape
        ):
            raise ValueError(
                f"out_tile_words must be contiguous CPU int32 with shape {tw_shape}, "
                f"got {tuple(out_tile_words.shape)} ({out_tile_words.dtype}, {out_tile_words.device})"
            )
        tw = out_tile_words
    else:
        tw = torch.empty(tw_shape, dtype=torch.int32, device="cpu")

    n_thr = (
        max(1, int(num_threads))
        if num_threads is not None
        else max(1, int(optimal_cpu_offload_threads()))
    )
    rc = int(
        lib.fp8_quant_weight_128x128_cpu(
            w.data_ptr(),
            q_u8.data_ptr(),
            tw.data_ptr(),
            b,
            n,
            k,
            1 if w.dtype is torch.bfloat16 else 0,
            n_thr,
        )
    )
    if rc != 0:
        return None
    return q_u8, tw


def pack_cpu_shards_for_all_gather(
    dst_flat: torch.Tensor,
    src_tensors: Sequence[torch.Tensor],
    *,
    num_threads: int | None = None,
) -> None:
    """Pack (and exact IEEE-754 RN-even FP32->BF16 cast) CPU shards into one flat host buffer.

    Matches PyTorch CUDA ``src.to(cuda).to(bfloat16)`` bit-for-bit (0-ULP) while
    cutting fragmented per-parameter HtoD DMAs into a single bulk transfer and
    halving PCIe5 HtoD bytes for FP32-master -> BF16-compute parameter groups.
    """
    n_tensors = len(src_tensors)
    if n_tensors == 0:
        return
    dst_dtype = dst_flat.dtype
    dst_elem_size = int(dst_flat.element_size())
    lib = _get_avx512_cpu_offload_lib()
    if (
        lib is not None
        and dst_flat.device.type == "cpu"
        and dst_flat.is_contiguous()
        and dst_dtype in (torch.bfloat16, torch.float32)
    ):
        dst_offsets = array("q")
        src_ptrs = array("Q")
        src_counts = array("q")
        src_modes = array("i")
        byte_off = 0
        max_out_bytes = 0
        all_supported = True
        for src in src_tensors:
            if src.device.type != "cpu" or not src.is_contiguous():
                all_supported = False
                break
            numel = int(src.numel())
            out_bytes = numel * dst_elem_size
            if src.dtype == dst_dtype:
                mode = 0
                count = out_bytes
            elif src.dtype is torch.float32 and dst_dtype is torch.bfloat16:
                mode = 1
                count = numel
            else:
                all_supported = False
                break
            dst_offsets.append(byte_off)
            src_ptrs.append(int(src.data_ptr()) if numel > 0 else 0)
            src_counts.append(count)
            src_modes.append(mode)
            byte_off += out_bytes
            if out_bytes > max_out_bytes:
                max_out_bytes = out_bytes
        if all_supported:
            if byte_off == 0:
                return
            if num_threads is not None:
                n_thr = max(1, int(num_threads))
            elif (
                _has_active_speculative_backward_cpu_adamw()
                and byte_off <= (16 * 1024 * 1024)
            ):
                # Avoid waking a multi-thread libgomp team on pt_autograd_0 while
                # speculative backward CPU AdamW runs: dense FSDP=32 shards (<=16 MiB)
                # pack in ~1.5 ms on 1 AVX-512 core with zero spin-wait barrier risk.
                n_thr = 1
            else:
                # Stay strictly inside the NUMA socket headroom left free by
                # forward-pipelined CPU AdamW (_optimal_avx512_pipelined_threads)
                # so main-thread packing never oversubscribes physical cores or
                # injects libgomp spin-wait rank skew into NCCL AllGather.
                sock_thr = max(1, int(_optimal_avx512_pipelined_threads()))
                n_thr = min(4, max(1, sock_thr // 2))
            lib.pack_cpu_shards_batch(
                dst_flat.data_ptr(),
                dst_offsets.buffer_info()[0],
                src_ptrs.buffer_info()[0],
                src_counts.buffer_info()[0],
                src_modes.buffer_info()[0],
                n_tensors,
                byte_off,
                max_out_bytes,
                n_thr,
            )
            return

    elem_off = 0
    for src in src_tensors:
        numel = int(src.numel())
        if numel > 0:
            dst_flat[elem_off : elem_off + numel].copy_(src)
            elem_off += numel


# ---------------------------------------------------------------------------
# Component A.2 — Hardware-Topology GPU-NUMA Affinity & THP (MADV_HUGEPAGE)
# ---------------------------------------------------------------------------

_MADV_HUGEPAGE: int = 14
_HUGEPAGE_MIN_BYTES: int = 2 * 1024 * 1024
_LIBC_LOCK = threading.Lock()
_LIBC_HANDLE: Any = None
_LIBC_LOADED: bool = False

_NUMA_LOCK = threading.Lock()
_INITIAL_AFFINITY: frozenset[int] | None = None
_INITIAL_AFFINITY_PID: int | None = None
_CACHED_NUMA_AFFINITY: tuple[int, int | None, int | None, tuple[int, ...]] | None = None


def _parse_cpu_list(spec: str) -> tuple[int, ...]:
    """Parse Linux sysfs cpulist syntax (e.g. ``'0-53,108-161'``) into sorted CPU IDs."""
    cpus: set[int] = set()
    for raw_part in spec.strip().split(","):
        part = raw_part.strip()
        if not part:
            continue
        if "-" in part:
            bounds = part.split("-", 1)
            try:
                lo, hi = int(bounds[0]), int(bounds[1])
            except ValueError:
                continue
            if 0 <= lo <= hi:
                cpus.update(range(lo, hi + 1))
        else:
            try:
                cid = int(part)
            except ValueError:
                continue
            if cid >= 0:
                cpus.add(cid)
    return tuple(sorted(cpus))


def _detect_online_numa_nodes(
    sysfs_node_root: str = "/sys/devices/system/node",
) -> dict[int, tuple[int, ...]]:
    """Return ``{numa_node_id: sorted_cpu_ids}`` from Linux sysfs."""
    nodes: dict[int, tuple[int, ...]] = {}
    try:
        for node_dir in glob.glob(os.path.join(sysfs_node_root, "node[0-9]*")):
            base = os.path.basename(node_dir)
            suffix = base[4:]
            if not suffix.isdigit():
                continue
            cpulist_path = os.path.join(node_dir, "cpulist")
            if not os.path.isfile(cpulist_path):
                continue
            with open(cpulist_path, encoding="utf-8") as fh:
                parsed = _parse_cpu_list(fh.read())
            if parsed:
                nodes[int(suffix)] = parsed
    except Exception:
        return {}
    return nodes


def _detect_physical_cpu_ids(
    sysfs_cpu_root: str = "/sys/devices/system/cpu",
) -> set[int]:
    """Return one canonical (lowest) logical CPU ID per physical core (excluding SMT siblings)."""
    core_to_cpu: dict[tuple[str, str], int] = {}
    try:
        for core_path in glob.glob(os.path.join(sysfs_cpu_root, "cpu[0-9]*", "topology", "core_id")):
            topo_dir = os.path.dirname(core_path)
            cpu_dir = os.path.dirname(topo_dir)
            cpu_name = os.path.basename(cpu_dir)
            if not cpu_name.startswith("cpu") or not cpu_name[3:].isdigit():
                continue
            cpu_id = int(cpu_name[3:])
            with open(core_path, encoding="utf-8") as cf:
                core_id = cf.read().strip()
            pkg_id = "0"
            pkg_path = os.path.join(topo_dir, "physical_package_id")
            if os.path.isfile(pkg_path):
                with open(pkg_path, encoding="utf-8") as pf:
                    pkg_id = pf.read().strip()
            if not core_id:
                continue
            key = (pkg_id, core_id)
            prev = core_to_cpu.get(key)
            if prev is None or cpu_id < prev:
                core_to_cpu[key] = cpu_id
    except Exception:
        return set()
    return set(core_to_cpu.values())


def _detect_cuda_device_numa_node(
    device_index: int | None = None,
    *,
    sysfs_pci_root: str = "/sys/bus/pci/devices",
) -> int | None:
    """Resolve the active CUDA GPU's hardware PCIe NUMA node via sysfs (zero env vars)."""
    if not torch.cuda.is_available():
        return None
    try:
        idx = int(torch.cuda.current_device()) if device_index is None else int(device_index)
        props = torch.cuda.get_device_properties(idx)
        domain = int(getattr(props, "pci_domain_id", 0))
        bus = getattr(props, "pci_bus_id", None)
        dev = getattr(props, "pci_device_id", None)
        if bus is None or dev is None:
            return None
        bus_i = int(bus)
        dev_i = int(dev)
        if bus_i < 0 or dev_i < 0:
            return None
        bdf = f"{domain:04x}:{bus_i:02x}:{dev_i:02x}.0"
        numa_path = os.path.join(sysfs_pci_root, bdf, "numa_node")
        if not os.path.isfile(numa_path):
            return None
        with open(numa_path, encoding="utf-8") as fh:
            node_val = int(fh.read().strip())
        return node_val if node_val >= 0 else None
    except Exception:
        return None


def _capture_initial_process_affinity() -> frozenset[int] | None:
    """Lazily record the process's initial OS CPU affinity mask (per PID)."""
    global _INITIAL_AFFINITY, _INITIAL_AFFINITY_PID
    if not hasattr(os, "sched_getaffinity"):
        return None
    pid = os.getpid()
    with _NUMA_LOCK:
        if _INITIAL_AFFINITY is not None and _INITIAL_AFFINITY_PID == pid:
            return _INITIAL_AFFINITY
        try:
            mask = frozenset(os.sched_getaffinity(0))
        except Exception:
            return None
        _INITIAL_AFFINITY = mask
        _INITIAL_AFFINITY_PID = pid
        return mask


def _resolve_gpu_numa_cpu_affinity(
    device_index: int | None = None,
    *,
    local_world_size: int | None = None,
    sysfs_node_root: str = "/sys/devices/system/node",
    sysfs_cpu_root: str = "/sys/devices/system/cpu",
    sysfs_pci_root: str = "/sys/bus/pci/devices",
) -> tuple[int | None, tuple[int, ...]]:
    """Compute the GPU-local NUMA socket physical-core CPU set for this rank.

    Safety invariants:
    - Zero environment-variable reads (Decision 0011).
    - Never pins a multi-GPU parent launcher/driver (requires ``dist.is_initialized()``
      or ``torch.cuda.device_count() == 1`` or explicit ``device_index``).
    - Never halves host DDR5 bandwidth on a standalone 1-GPU job running alone on
      a multi-socket host (requires ``local_world_size >= len(numa_nodes) >= 2``).
    - Respects explicit external single-node ``numactl`` / ``taskset`` pinning.
    """
    if not torch.cuda.is_available():
        return None, ()

    dist_ready = dist.is_available() and dist.is_initialized()
    if device_index is None and not dist_ready:
        try:
            if int(torch.cuda.device_count()) != 1:
                return None, ()
        except Exception:
            return None, ()

    numa_nodes = _detect_online_numa_nodes(sysfs_node_root=sysfs_node_root)
    if len(numa_nodes) < 2:
        return None, ()

    resolved_lws = (
        _detect_local_world_size() if local_world_size is None else max(1, int(local_world_size))
    )
    if (
        local_world_size is None
        and not dist_ready
        and resolved_lws == 1
        and int(torch.cuda.device_count()) == 1
    ):
        # Ray / container single-GPU isolation on a multi-GPU multi-NUMA host
        # (before dist.init_process_group): infer physical GPUs on host so params
        # allocated during model build still first-touch the GPU's local socket.
        resolved_lws = max(1, _detect_host_nvidia_gpus())
    if resolved_lws < len(numa_nodes):
        return None, ()

    numa_node = _detect_cuda_device_numa_node(device_index, sysfs_pci_root=sysfs_pci_root)
    if numa_node is None or numa_node not in numa_nodes:
        return numa_node, ()

    initial_mask = _capture_initial_process_affinity()
    if not initial_mask:
        return numa_node, ()

    # Respect explicit external single-node pinning (numactl / taskset / cgroup).
    overlapping_nodes = [
        nid for nid, ncpus in numa_nodes.items() if initial_mask.intersection(ncpus)
    ]
    if len(overlapping_nodes) <= 1:
        return numa_node, ()

    node_allowed = set(numa_nodes[numa_node]) & initial_mask
    if not node_allowed:
        return numa_node, ()

    phys_cpus = _detect_physical_cpu_ids(sysfs_cpu_root=sysfs_cpu_root)
    phys_on_node = node_allowed & phys_cpus
    target = tuple(sorted(phys_on_node if phys_on_node else node_allowed))
    return numa_node, target


def apply_gpu_numa_affinity(
    *,
    device_index: int | None = None,
    local_world_size: int | None = None,
    all_threads: bool = True,
) -> dict[str, Any]:
    """Pin this rank's CPU threads to its GPU's local PCIe NUMA socket physical cores.

    Updates both the calling thread and (when ``all_threads=True`` on Linux)
    every existing thread in ``/proc/self/task`` so already-spawned OpenMP pool
    threads migrate onto the GPU's local socket before first-touch allocation.
    """
    global _CACHED_NUMA_AFFINITY
    if not hasattr(os, "sched_setaffinity"):
        return {"applied": False, "numa_node": None, "cpus": (), "threads_updated": 0}

    pid = os.getpid()
    resolved_dev = device_index
    if resolved_dev is None and torch.cuda.is_available():
        try:
            resolved_dev = int(torch.cuda.current_device())
        except Exception:
            resolved_dev = None

    numa_node, target_cpus = _resolve_gpu_numa_cpu_affinity(
        device_index=device_index,
        local_world_size=local_world_size,
    )
    if not target_cpus:
        return {"applied": False, "numa_node": numa_node, "cpus": (), "threads_updated": 0}

    target_set = set(target_cpus)
    updated = 0
    try:
        os.sched_setaffinity(0, target_set)
        updated = 1
    except Exception:
        return {"applied": False, "numa_node": numa_node, "cpus": (), "threads_updated": 0}

    if all_threads and os.path.isdir("/proc/self/task"):
        seen_self = (
            threading.get_native_id() if hasattr(threading, "get_native_id") else None
        )
        try:
            tids = os.listdir("/proc/self/task")
        except Exception:
            tids = []
        for tid_str in tids:
            if not tid_str.isdigit():
                continue
            tid = int(tid_str)
            if seen_self is not None and tid == seen_self:
                continue
            try:
                os.sched_setaffinity(tid, target_set)
                updated += 1
            except (ProcessLookupError, PermissionError, OSError):
                continue

    with _NUMA_LOCK:
        _CACHED_NUMA_AFFINITY = (pid, resolved_dev, numa_node, target_cpus)

    return {
        "applied": True,
        "numa_node": numa_node,
        "cpus": target_cpus,
        "threads_updated": updated,
    }


def update_cached_gpu_numa_affinity_cpus(cpus: Sequence[int]) -> bool:
    """Update cached NUMA physical-core mask after carving out disjoint DataLoader cores."""
    global _CACHED_NUMA_AFFINITY
    cleaned = tuple(sorted({int(c) for c in cpus if int(c) >= 0}))
    if not cleaned:
        return False
    pid = os.getpid()
    with _NUMA_LOCK:
        cached = _CACHED_NUMA_AFFINITY
        if cached is None or cached[0] != pid:
            return False
        _CACHED_NUMA_AFFINITY = (pid, cached[1], cached[2], cleaned)
    with _NUMA_PINNED_TIDS_LOCK:
        _NUMA_PINNED_TIDS.clear()
    return True


def _apply_cached_numa_affinity_current_thread() -> bool:
    """Fast-path bind a newly spawned worker thread to the rank's resolved NUMA socket."""
    if not hasattr(os, "sched_setaffinity"):
        return False
    pid = os.getpid()
    with _NUMA_LOCK:
        cached = _CACHED_NUMA_AFFINITY
    if cached is not None and cached[0] == pid and cached[3]:
        try:
            os.sched_setaffinity(0, set(cached[3]))
            return True
        except Exception:
            return False
    res = apply_gpu_numa_affinity(all_threads=False)
    return bool(res["applied"])


_NUMA_PINNED_TIDS_LOCK = threading.Lock()
_NUMA_PINNED_TIDS: set[tuple[int, int]] = set()


def _ensure_current_thread_numa_pinned() -> None:
    """Fast O(1) one-shot GPU-local NUMA pin for the calling thread (e.g. ``pt_autograd_0``)."""
    key = (os.getpid(), threading.get_ident())
    if key in _NUMA_PINNED_TIDS:
        return
    _apply_cached_numa_affinity_current_thread()
    with _NUMA_PINNED_TIDS_LOCK:
        if len(_NUMA_PINNED_TIDS) > 4096:
            _NUMA_PINNED_TIDS.clear()
        _NUMA_PINNED_TIDS.add(key)


_GRAD_D2H_STREAMS: dict[tuple[int, int], Any] = {}
_GRAD_D2H_STREAMS_LOCK = threading.Lock()


def _get_grad_d2h_stream(device: torch.device) -> Any:
    """Return a dedicated per-device CUDA stream for async gradient D2H offload.

    Decouples PCIe5 gradient D2H DMA from FSDP2's ``reduce_scatter_stream`` so
    consecutive IB ``ReduceScatter`` collectives overlap 100% with PCIe5 D2H
    instead of stalling behind per-rank PCIe latency and jitter.
    """
    dev_idx = 0 if device.index is None else int(device.index)
    key = (os.getpid(), dev_idx)
    stream = _GRAD_D2H_STREAMS.get(key)
    if stream is not None:
        return stream
    with _GRAD_D2H_STREAMS_LOCK:
        stream = _GRAD_D2H_STREAMS.get(key)
        if stream is None:
            stream = torch.cuda.Stream(device=device)
            _GRAD_D2H_STREAMS[key] = stream
        return stream


def _get_libc() -> Any:
    global _LIBC_HANDLE, _LIBC_LOADED
    if _LIBC_LOADED:
        return _LIBC_HANDLE
    with _LIBC_LOCK:
        if _LIBC_LOADED:
            return _LIBC_HANDLE
        if sys.platform.startswith("linux"):
            try:
                libc = ctypes.CDLL("libc.so.6", use_errno=True)
                libc.madvise.argtypes = [ctypes.c_void_p, ctypes.c_size_t, ctypes.c_int]
                libc.madvise.restype = ctypes.c_int
                _LIBC_HANDLE = libc
            except Exception:
                _LIBC_HANDLE = None
        _LIBC_LOADED = True
        return _LIBC_HANDLE


def _madvise_hugepage(tensor: torch.Tensor) -> bool:
    """Hint Linux ``MADV_HUGEPAGE`` (2 MiB THP) on a freshly allocated CPU tensor >= 2 MiB."""
    if not sys.platform.startswith("linux"):
        return False
    local = tensor._local_tensor if isinstance(tensor, DTensor) else tensor
    if local.device.type != "cpu":
        return False
    nbytes = int(local.numel()) * int(local.element_size())
    if nbytes < _HUGEPAGE_MIN_BYTES:
        return False
    libc = _get_libc()
    if libc is None:
        return False
    try:
        ptr = int(local.data_ptr())
        if ptr <= 0:
            return False
        aligned_ptr = ptr & ~4095
        aligned_len = nbytes + (ptr - aligned_ptr)
        rc = int(
            libc.madvise(
                ctypes.c_void_p(aligned_ptr),
                ctypes.c_size_t(aligned_len),
                ctypes.c_int(_MADV_HUGEPAGE),
            )
        )
        return rc == 0
    except Exception:
        return False


def _alloc_zero_state_like_with_hugepage(
    param: torch.Tensor,
    *,
    dtype: torch.dtype | None = None,
) -> torch.Tensor:
    """Allocate a zero optimizer state matching ``param`` shape/spec (optional ``dtype``) using THP."""
    target_dtype = param.dtype if dtype is None else dtype
    if isinstance(param, DTensor):
        local_p = param._local_tensor
        local_buf = torch.empty_like(
            local_p, dtype=target_dtype, memory_format=torch.preserve_format
        )
        _madvise_hugepage(local_buf)
        local_buf.zero_()
        spec = param._spec
        if target_dtype != local_p.dtype and spec.tensor_meta is not None:
            from torch.distributed.tensor._dtensor_spec import TensorMeta

            tm = spec.tensor_meta
            spec = _dc_replace(spec, tensor_meta=TensorMeta(tm.shape, tm.stride, target_dtype))
        return DTensor(local_buf, spec, requires_grad=False)
    buf = torch.empty_like(param, dtype=target_dtype, memory_format=torch.preserve_format)
    _madvise_hugepage(buf)
    buf.zero_()
    return buf


def _resolve_cpu_adamw_state_dtype(
    pg: dict[str, Any],
    param: torch.Tensor,
) -> torch.dtype | None:
    """Return requested precision-aware state dtype for ``param`` (or ``None`` for param dtype)."""
    req_dtype = pg.get("_cpu_offload_state_dtype", None)
    if req_dtype is None or pg.get("amsgrad", False):
        return None
    local_p = _unwrap_local_tensor(param)
    if (
        req_dtype is torch.bfloat16
        and local_p.device.type == "cpu"
        and local_p.dtype is torch.float32
    ):
        excl = pg.get("_cpu_offload_fp32_state_param_ids")
        if excl and id(param) in excl:
            return None
        return torch.bfloat16
    return None


def _init_cpu_adamw_param_state(
    leaf_opt: torch.optim.AdamW,
    pg: dict[str, Any],
    param: torch.Tensor,
    *,
    force_param_dtype: bool = False,
) -> dict[str, Any]:
    """Lazily initialize CPU fused AdamW state for ``param`` with THP zeroing."""
    state = leaf_opt.state[param]
    if len(state) > 0:
        return state
    state_dtype = None if force_param_dtype else _resolve_cpu_adamw_state_dtype(pg, param)
    state["step"] = torch.zeros((), dtype=torch.float32, device="cpu")
    state["exp_avg"] = _alloc_zero_state_like_with_hugepage(param, dtype=state_dtype)
    state["exp_avg_sq"] = _alloc_zero_state_like_with_hugepage(param, dtype=state_dtype)
    if pg.get("amsgrad", False):
        state["max_exp_avg_sq"] = _alloc_zero_state_like_with_hugepage(param)
    return state


def _preinit_cpu_adamw_states_with_hugepage(
    opt: Any,
    *,
    force_param_dtype: bool = False,
) -> int:
    """Pre-initialize fresh CPU fused AdamW states with THP before first-touch in ``step()``."""
    if not isinstance(opt, torch.optim.AdamW):
        return 0
    inited = 0
    for pg in opt.param_groups:
        if not pg.get("fused", False) or pg.get("differentiable", False):
            continue
        for p in pg.get("params") or ():
            if (
                not isinstance(p, torch.Tensor)
                or p.device.type != "cpu"
                or p.grad is None
                or torch.is_complex(p)
                or not torch.is_floating_point(p)
            ):
                continue
            if len(opt.state[p]) == 0:
                _init_cpu_adamw_param_state(
                    opt,
                    pg,
                    p,
                    force_param_dtype=force_param_dtype,
                )
                inited += 1
    return inited


@contextmanager
def _scoped_cpu_threads(num_threads: int | None = None) -> Iterator[int]:
    """Temporarily set PyTorch intra-op CPU threads and restore on exit/exception."""
    target = optimal_cpu_offload_threads() if num_threads is None else max(1, int(num_threads))
    prev = torch.get_num_threads()
    if target != prev:
        torch.set_num_threads(target)
    try:
        yield target
    finally:
        if torch.get_num_threads() != prev:
            torch.set_num_threads(prev)


# ---------------------------------------------------------------------------
# Component B — Bit-Exact 0-ULP Async Pinned Double-Buffered Grad Accumulation
# ---------------------------------------------------------------------------


_ViewSpec = tuple[torch.Tensor, int, tuple[int, ...], tuple[int, ...]]


_pop_best_fit_buffer = pop_best_fit_buffer


class _AsyncCpuGradAccumulator:
    """Single-worker FIFO async FP32 CPU gradient accumulator with bounded pinned pool.

    Preserves exact 0-ULP bitwise determinism: every enqueued layer/micro-batch
    job runs strictly in FIFO order on one worker thread performing exact FP32
    ``dst_local.add_(src_view)``, producing bit-for-bit identical bits to
    synchronous ``((g_mb1 + g_mb2) + g_mb3)``.
    """

    def __init__(
        self,
        *,
        pool_size: int = _DEFAULT_POOL_SLOTS,
        queue_maxsize: int = _DEFAULT_QUEUE_MAXSIZE,
        pin_memory: bool | None = None,
        num_threads: int | None = None,
    ) -> None:
        self._pool_size = max(2, int(pool_size))
        self._queue_maxsize = max(1, int(queue_maxsize))
        self._pin_memory = (
            bool(torch.cuda.is_available()) if pin_memory is None else bool(pin_memory)
        )
        self._num_threads = num_threads

        self._lock = threading.RLock()
        self._pool_cond = threading.Condition(self._lock)
        self._free_buffers: list[torch.Tensor | None] = [None] * self._pool_size
        self._queue: queue.Queue[Any] = queue.Queue(maxsize=self._queue_maxsize)
        self._worker: threading.Thread | None = None
        self._error: BaseException | None = None
        self._enqueued_jobs: int = 0
        self._completed_jobs: int = 0

    def _ensure_worker_started(self) -> None:
        with self._lock:
            if self._worker is not None and self._worker.is_alive():
                return
            worker = threading.Thread(
                target=self._worker_loop,
                name="fsdp2-async-grad-acc",
                daemon=True,
            )
            self._worker = worker
            worker.start()

    def _pop_error_locked(self) -> BaseException | None:
        err = self._error
        self._error = None
        return err

    def _check_and_raise_error(self) -> None:
        with self._lock:
            has_err = self._error is not None
        if has_err:
            self._queue.join()
            with self._lock:
                err = self._pop_error_locked()
            if err is not None:
                raise err

    def acquire_buffer(self, numel: int) -> torch.Tensor:
        """Acquire a reusable flat FP32 host buffer of capacity ``>= numel``."""
        needed = max(1, int(numel))
        self._check_and_raise_error()

        with self._pool_cond:
            while not self._free_buffers and self._error is None:
                self._pool_cond.wait()
            if self._error is None:
                reused = _pop_best_fit_buffer(self._free_buffers, needed)
                if reused is not None:
                    return reused

        # If we exited the lock because self._error became non-None, surface it now.
        self._check_and_raise_error()

        try:
            if self._pin_memory:
                _ensure_current_thread_numa_pinned()
            return torch.empty(
                (needed,),
                dtype=torch.float32,
                device="cpu",
                pin_memory=self._pin_memory,
            )
        except BaseException:
            # Never leak a pool slot if host allocation fails.
            self.release_buffer(None)
            raise

    def release_buffer(self, buf: torch.Tensor | None) -> None:
        """Return a buffer slot back to the free pool."""
        with self._pool_cond:
            self._free_buffers.append(buf)
            self._pool_cond.notify_all()

    def enqueue_copied(
        self,
        d2h_event: Any,
        host_flat: torch.Tensor,
        views: Sequence[_ViewSpec],
        reduce_output_ref: Any = None,
        *,
        prior_events: Sequence[Any] = (),
    ) -> None:
        """Enqueue an already-launched async D2H copy for background FP32 ``add_``."""
        try:
            self._check_and_raise_error()
            self._ensure_worker_started()
            job = (
                d2h_event,
                tuple(prior_events),
                host_flat,
                tuple(views),
                reduce_output_ref,
            )
            self._queue.put(job)
            with self._lock:
                self._enqueued_jobs += 1
        except BaseException:
            self.release_buffer(host_flat)
            raise

    def enqueue(
        self,
        flat_src: torch.Tensor,
        views: Sequence[_ViewSpec],
        *,
        record_event_fn: Callable[[], Any] | None = None,
        prior_events: Sequence[Any] = (),
    ) -> Any:
        """Copy ``flat_src`` asynchronously into a pooled pinned buffer and enqueue ``add_``."""
        numel = flat_src.numel()
        if numel == 0 or not views:
            self._check_and_raise_error()
            return None
        host_flat = self.acquire_buffer(numel)
        try:
            host_flat[:numel].copy_(flat_src, non_blocking=True)
            d2h_event = record_event_fn() if record_event_fn is not None else None
        except BaseException:
            self.release_buffer(host_flat)
            raise
        self.enqueue_copied(
            d2h_event,
            host_flat,
            views,
            flat_src,
            prior_events=prior_events,
        )
        return d2h_event

    def _worker_loop(self) -> None:
        _apply_cached_numa_affinity_current_thread()
        while True:
            item = self._queue.get()
            if item is _STOP_SENTINEL:
                item = None
                self._queue.task_done()
                break

            d2h_event, prior_events, host_flat, views, reduce_output_ref = item
            # Release tuple ref immediately so reduce_output_ref is not kept
            # alive in this frame after DMA completes or while idle on get().
            item = None
            try:
                with self._lock:
                    already_failed = self._error is not None
                if not already_failed:
                    for ev in prior_events:
                        if ev is not None:
                            ev.synchronize()
                    if d2h_event is not None:
                        d2h_event.synchronize()
                    # Free the GPU reduce_output reference immediately after DMA
                    # completes so the caching allocator can reuse it while CPU
                    # FP32 accumulation runs.
                    reduce_output_ref = None
                    with _scoped_cpu_threads(self._num_threads):
                        avx_lib = _get_avx512_cpu_offload_lib()
                        n_thr = max(1, int(torch.get_num_threads()))
                        for dst_local, offset, size, stride in views:
                            src_view = torch.as_strided(host_flat, size, stride, offset)
                            if (
                                avx_lib is not None
                                and dst_local.dtype is torch.float32
                                and src_view.dtype is torch.float32
                                and dst_local.is_contiguous()
                                and src_view.is_contiguous()
                                and int(dst_local.numel()) > 0
                            ):
                                ss = float(
                                    avx_lib.f32_add_inplace_sum_sq(
                                        dst_local.data_ptr(),
                                        src_view.data_ptr(),
                                        int(dst_local.numel()),
                                        n_thr,
                                    )
                                )
                                record_cpu_grad_l2_sum_sq(dst_local, ss)
                            else:
                                dst_local.add_(src_view)
                                invalidate_cpu_grad_l2_sum_sq(dst_local)
                    with self._lock:
                        self._completed_jobs += 1
            except BaseException as exc:
                with self._lock:
                    if self._error is None:
                        self._error = exc
            finally:
                reduce_output_ref = None
                d2h_event = None
                prior_events = ()
                views = ()
                buf_to_return = host_flat
                host_flat = None
                with self._pool_cond:
                    self._free_buffers.append(buf_to_return)
                    buf_to_return = None
                    self._pool_cond.notify_all()
                self._queue.task_done()

    def drain(self) -> None:
        """Block until all queued D2H + CPU ``add_`` jobs finish; re-raise any worker error."""
        self._queue.join()
        with self._lock:
            err = self._pop_error_locked()
        if err is not None:
            raise err

    def release_idle_buffers(self) -> None:
        """Drain pending work and drop pooled host buffers."""
        self.drain()
        with self._pool_cond:
            self._free_buffers = [None] * len(self._free_buffers)

    def shutdown(self) -> None:
        """Drain pending jobs, stop the background worker, and release host buffers."""
        worker: threading.Thread | None = None
        try:
            self.drain()
        finally:
            with self._lock:
                worker = self._worker
                self._worker = None
            if worker is not None and worker.is_alive():
                self._queue.put(_STOP_SENTINEL)
                self._queue.join()
                worker.join(timeout=5.0)
            with self._pool_cond:
                self._free_buffers = [None] * self._pool_size


_GLOBAL_ACC_LOCK = threading.Lock()
_GLOBAL_ACC: _AsyncCpuGradAccumulator | None = None
_GLOBAL_ACC_PID: int | None = None


def get_async_cpu_grad_accumulator(*, create: bool = True) -> _AsyncCpuGradAccumulator | None:
    """Return the process-local lazy ``_AsyncCpuGradAccumulator`` singleton."""
    global _GLOBAL_ACC, _GLOBAL_ACC_PID
    pid = os.getpid()
    acc = _GLOBAL_ACC
    if acc is not None and _GLOBAL_ACC_PID == pid:
        return acc
    if not create:
        return None
    with _GLOBAL_ACC_LOCK:
        if _GLOBAL_ACC is None or _GLOBAL_ACC_PID != pid:
            _GLOBAL_ACC = _AsyncCpuGradAccumulator()
            _GLOBAL_ACC_PID = pid
        return _GLOBAL_ACC


def drain_async_cpu_grad_acc() -> None:
    """Wait for all pending async CPU gradient accumulations and re-raise any error."""
    acc = get_async_cpu_grad_accumulator(create=False)
    if acc is not None:
        acc.drain()
    fp8_ag = sys.modules.get("invariant_kernel.integrations.veomni.fp8_all_gather")
    if fp8_ag is not None:
        drain_bf16 = getattr(fp8_ag, "drain_bf16_grad_d2h", None)
        if callable(drain_bf16):
            drain_bf16()


def release_async_cpu_grad_acc_buffers() -> bool:
    """Drain pending async CPU grad & forward-pipelined AdamW work and release pooled host buffers."""
    released = False
    acc = get_async_cpu_grad_accumulator(create=False)
    if acc is not None:
        acc.release_idle_buffers()
        released = True
    # Drain forward-pipelined CPU AdamW executors BEFORE releasing persistent CPU BF16
    # grad buffers so no background AdamW worker is still reading a persistent grad slot.
    for executor in _iter_registered_forward_executors():
        executor.release_idle_buffers()
        released = True
    fp8_ag = sys.modules.get("invariant_kernel.integrations.veomni.fp8_all_gather")
    if fp8_ag is not None:
        release_bf16 = getattr(fp8_ag, "release_bf16_grad_d2h_buffers", None)
        if callable(release_bf16) and bool(release_bf16()):
            released = True
    if _release_sync_clip_scratch():
        released = True
    if release_coalesced_offload_ag_buffers():
        released = True
    invalidate_cpu_grad_l2_sum_sq(None)
    return released


# ---------------------------------------------------------------------------
# Component B.1b — Fail-Closed L2 Sum-of-Squares Cache for CPU-Offloaded Grads
# ---------------------------------------------------------------------------
# Eliminates the synchronous ~226 GiB/node CPU DRAM rescan in clip_grad_norm by
# caching exact per-param L2 sum-of-squares computed in registers during async
# background CPU offload/accumulation (BF16/FP32) or in a single fused GPU
# _foreach_norm on post_reduce_stream right before MB1 FP32 D2H copy.
# Entries are keyed by (data_ptr, numel, dtype) and strictly validated against
# both a live weakref to the owning tensor and its exact `_version` counter so
# any in-place mutation (`mul_`, `zero_`, `add_`) or GC/reallocation misses safely.

_CPU_GRAD_L2_SUM_SQ_LOCK = threading.Lock()
_CPU_GRAD_L2_SUM_SQ_CACHE: dict[
    tuple[int, int, torch.dtype],
    tuple[weakref.ReferenceType[torch.Tensor], int, float | torch.Tensor, Any],
] = {}


def record_cpu_grad_l2_sum_sq(
    grad_local: torch.Tensor,
    sum_sq: float | torch.Tensor,
    *,
    ready_event: Any = None,
) -> None:
    """Record precomputed exact L2 sum-of-squares for CPU-offloaded ``grad_local``."""
    if not isinstance(grad_local, torch.Tensor) or grad_local.device.type != "cpu":
        return
    n = int(grad_local.numel())
    if n <= 0:
        return
    key = (int(grad_local.data_ptr()), n, grad_local.dtype)
    ver = int(grad_local._version)
    val: float | torch.Tensor = sum_sq if isinstance(sum_sq, torch.Tensor) else float(sum_sq)

    def _on_gc(dead_ref: Any, _k: tuple[int, int, torch.dtype] = key) -> None:
        with _CPU_GRAD_L2_SUM_SQ_LOCK:
            cur = _CPU_GRAD_L2_SUM_SQ_CACHE.get(_k)
            if cur is not None and cur[0] is dead_ref:
                _CPU_GRAD_L2_SUM_SQ_CACHE.pop(_k, None)

    ref = weakref.ref(grad_local, _on_gc)
    with _CPU_GRAD_L2_SUM_SQ_LOCK:
        _CPU_GRAD_L2_SUM_SQ_CACHE[key] = (ref, ver, val, ready_event)


def invalidate_cpu_grad_l2_sum_sq(grad_local: torch.Tensor | None = None) -> None:
    """Invalidate cached L2 sum-of-squares for ``grad_local`` (or all entries if ``None``)."""
    with _CPU_GRAD_L2_SUM_SQ_LOCK:
        if grad_local is None:
            _CPU_GRAD_L2_SUM_SQ_CACHE.clear()
            return
        if not isinstance(grad_local, torch.Tensor):
            return
        key = (int(grad_local.data_ptr()), int(grad_local.numel()), grad_local.dtype)
        _CPU_GRAD_L2_SUM_SQ_CACHE.pop(key, None)


def lookup_cpu_grad_l2_sum_sq(
    grad_local: torch.Tensor,
) -> tuple[float | torch.Tensor, Any] | None:
    """Return ``(sum_sq, ready_event)`` if ``grad_local`` matches a live unmutated cache entry."""
    if not isinstance(grad_local, torch.Tensor) or grad_local.device.type != "cpu":
        return None
    n = int(grad_local.numel())
    if n <= 0:
        return None
    key = (int(grad_local.data_ptr()), n, grad_local.dtype)
    with _CPU_GRAD_L2_SUM_SQ_LOCK:
        entry = _CPU_GRAD_L2_SUM_SQ_CACHE.get(key)
        if entry is None:
            return None
        owner_ref, recorded_ver, val, ready_event = entry
        owner = owner_ref()
        if owner is None:
            _CPU_GRAD_L2_SUM_SQ_CACHE.pop(key, None)
            return None
        if (
            int(owner.data_ptr()) != key[0]
            or int(owner.numel()) != n
            or owner.dtype is not grad_local.dtype
            or int(owner._version) != recorded_ver
            or int(grad_local._version) != recorded_ver
        ):
            _CPU_GRAD_L2_SUM_SQ_CACHE.pop(key, None)
            return None
        return (val, ready_event)


# ---------------------------------------------------------------------------
# Component B.2 — Exact 0-ULP Forward-Order Cross-Step Pipelined CPU AdamW
#                 & Zero-DRAM-Writeback Deferred Gradient Clipping
# ---------------------------------------------------------------------------

_CLIP_CHUNK_BYTES: int = 4 * 1024 * 1024  # 4 MiB L2/L3-hot scratch per rank

_ForwardAdamWParamSpec = tuple[
    torch.optim.AdamW,
    dict[str, Any],
    torch.Tensor,
    torch.Tensor,
    torch.Tensor,
    torch.Tensor,
    float | torch.Tensor,
    float,
    float,
    float,
    float,
    bool,
    bool,
    torch.Tensor | None,
]


def _release_persistent_bf16_grad_slot(tensor: torch.Tensor | None) -> bool:
    """Release a persistent CPU BF16 grad buffer slot once AdamW/zero_grad finishes reading it."""
    if tensor is None:
        return False
    local = tensor._local_tensor if isinstance(tensor, DTensor) else tensor
    slot = getattr(local, "_fsdp2_cpu_bf16_grad_slot", None)
    if isinstance(slot, list) and len(slot) == 2 and slot[0] is local:
        invalidate_cpu_grad_l2_sum_sq(local)
        slot[1] = False
        return True
    return False


def _release_optimizer_persistent_bf16_grad_slots(optimizer: Any) -> None:
    """Mark any live persistent CPU BF16 grad buffers idle before ``zero_grad`` drops them."""
    for leaf_opt in _iter_leaf_adamw_optimizers(optimizer):
        for pg in leaf_opt.param_groups:
            for p in pg.get("params") or ():
                if isinstance(p, torch.Tensor) and p.grad is not None:
                    _release_persistent_bf16_grad_slot(p.grad)


def _unwrap_local_tensor(tensor: torch.Tensor) -> torch.Tensor:
    return tensor._local_tensor if isinstance(tensor, DTensor) else tensor


def _iter_leaf_adamw_optimizers(optimizer: Any) -> list[torch.optim.AdamW]:
    if optimizer is None:
        return []
    is_multi = hasattr(optimizer, "optimizers_dict") and isinstance(
        optimizer.optimizers_dict, dict
    )
    candidates = list(optimizer.optimizers_dict.values()) if is_multi else [optimizer]
    return [opt for opt in candidates if isinstance(opt, torch.optim.AdamW)]


def _has_optimizer_step_hooks(opt: Any) -> bool:
    if bool(getattr(opt, "_optimizer_step_pre_hooks", None)):
        return True
    if bool(getattr(opt, "_optimizer_step_post_hooks", None)):
        return True
    try:
        from torch.optim import optimizer as optim_base

        if bool(getattr(optim_base, "_global_optimizer_pre_hooks", None)):
            return True
        if bool(getattr(optim_base, "_global_optimizer_post_hooks", None)):
            return True
    except Exception:
        pass
    return False


def _snapshot_param_group_hyperparams(
    pg: dict[str, Any],
) -> tuple[float | torch.Tensor, float, float, float, float, bool, bool]:
    """Snapshot scalar/CPU-tensor AdamW hyperparameters synchronously on the main thread."""
    lr_raw = pg["lr"]
    lr_snap: float | torch.Tensor = (
        lr_raw.detach().clone() if isinstance(lr_raw, torch.Tensor) else float(lr_raw)
    )
    b1_raw, b2_raw = pg["betas"]
    b1 = float(b1_raw.item() if isinstance(b1_raw, torch.Tensor) else b1_raw)
    b2 = float(b2_raw.item() if isinstance(b2_raw, torch.Tensor) else b2_raw)
    return (
        lr_snap,
        b1,
        b2,
        float(pg["weight_decay"]),
        float(pg["eps"]),
        bool(pg.get("amsgrad", False)),
        bool(pg.get("maximize", False)),
    )


def _is_cpu_fused_param_and_grad_eligible(
    pg: dict[str, Any],
    param: torch.Tensor,
    grad: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor] | None:
    """Return ``(local_p, local_g)`` when ``(pg, param, grad)`` can run fast CPU AdamW.

    Zero-element local shards (``local_p.numel() == 0 and local_g.numel() == 0``,
    e.g. parameters with ``dim0 < fsdp_size`` such as Inkling-2 AttnRes queries
    ``[3, H]``, dynamic sconv ``static_weight [4, D]``, or relative position
    projections ``[16, 1024]`` under ``FSDP=32``) are explicitly admitted so
    ranks with empty shards stay on the backward-overlapped / forward-pipelined
    worker path instead of falling back to ``leaves_with_remaining_grads`` and
    forcing a synchronous ``self.drain()`` stall inside ``optimizer.step()``.
    """
    if pg.get("fused") is not True:
        return None
    if pg.get("decoupled_weight_decay", True) is not True:
        return None
    if pg.get("differentiable", False) or pg.get("capturable", False):
        return None
    lr = pg.get("lr")
    if isinstance(lr, torch.Tensor) and (lr.device.type != "cpu" or lr.numel() != 1):
        return None
    local_p = _unwrap_local_tensor(param)
    local_g = _unwrap_local_tensor(grad)
    if (
        local_p.device.type != "cpu"
        or local_g.device.type != "cpu"
        or local_g.is_sparse
        or torch.is_complex(local_p)
        or local_p.numel() != local_g.numel()
        or local_p.dtype not in (torch.float32, torch.bfloat16, torch.float16)
    ):
        return None
    if local_p.dtype != local_g.dtype and not (
        local_p.dtype is torch.float32 and local_g.dtype is torch.bfloat16
    ):
        return None
    return local_p, local_g


def _get_cpu_fp8_writeback_hook(param: torch.Tensor) -> Any | None:
    """Return attached CPU-cached FP8 hook on ``param`` when pinned CPU FP8 cache is active."""
    hook = getattr(param, "_glm5_fp8_ag_hook", None)
    if hook is not None and getattr(hook, "cpu_fp8_cache", False):
        return hook
    return None


def _param_uses_mixed_cpu_adamw(
    leaf_opt: torch.optim.AdamW,
    pg: dict[str, Any],
    param: torch.Tensor,
    local_p: torch.Tensor,
    local_g: torch.Tensor,
) -> bool:
    if local_p.dtype != local_g.dtype:
        return True
    if (
        local_p.dtype is torch.float32
        and _get_cpu_fp8_writeback_hook(param) is not None
        and _get_avx512_cpu_offload_lib() is not None
    ):
        return True
    state = leaf_opt.state.get(param)
    if state:
        m = state.get("exp_avg")
        v = state.get("exp_avg_sq")
        if m is not None and _unwrap_local_tensor(m).dtype != local_p.dtype:
            return True
        if v is not None and _unwrap_local_tensor(v).dtype != local_p.dtype:
            return True
    elif _resolve_cpu_adamw_state_dtype(pg, param) is not None:
        return True
    return False


def _optimizer_has_mixed_cpu_grad_or_state(optimizer: Any) -> bool:
    avx_ok: bool | None = None
    for leaf_opt in _iter_leaf_adamw_optimizers(optimizer):
        for pg in leaf_opt.param_groups:
            if pg.get("fused") is not True:
                continue
            has_state_dtype = pg.get("_cpu_offload_state_dtype", None) is not None
            for p in pg.get("params") or ():
                if not isinstance(p, torch.Tensor) or p.grad is None:
                    continue
                lp = _unwrap_local_tensor(p)
                lg = _unwrap_local_tensor(p.grad)
                if lp.device.type != "cpu" or lg.device.type != "cpu":
                    continue
                if lp.dtype != lg.dtype or has_state_dtype:
                    return True
                if lp.dtype is torch.float32 and _get_cpu_fp8_writeback_hook(p) is not None:
                    if avx_ok is None:
                        avx_ok = _get_avx512_cpu_offload_lib() is not None
                    if avx_ok:
                        return True
                st = leaf_opt.state.get(p)
                if st:
                    m = st.get("exp_avg")
                    if m is not None and _unwrap_local_tensor(m).dtype != lp.dtype:
                        return True
    return False


def _promote_mixed_cpu_grads_and_states_for_stock_step(
    opt: Any,
    *,
    only_with_grad: bool = False,
) -> None:
    """Fail-safe promote CPU BF16 grads/states to param dtype before stock PyTorch ``AdamW.step()``.

    When ``only_with_grad=True`` (used when stock ``AdamW.step()`` is invoked
    only for leftover non-pipelined / FP32-state parameters after BF16-moment
    parameters have already been detached or stepped with ``p.grad = None``),
    parameters without a live ``p.grad`` are skipped so their BF16 optimizer
    states are never silently promoted back to FP32.
    """
    for leaf_opt in _iter_leaf_adamw_optimizers(opt):
        for pg in leaf_opt.param_groups:
            for p in pg.get("params") or ():
                if not isinstance(p, torch.Tensor) or p.device.type != "cpu":
                    continue
                lp = _unwrap_local_tensor(p)
                g = p.grad
                if only_with_grad and g is None:
                    continue
                if g is not None:
                    lg = _unwrap_local_tensor(g)
                    if lg.device.type == "cpu" and lg.dtype != lp.dtype:
                        promoted = lg.to(dtype=lp.dtype)
                        if isinstance(p, DTensor):
                            p.grad = DTensor(promoted, p._spec, requires_grad=False)
                        else:
                            p.grad = promoted
                        _release_persistent_bf16_grad_slot(g)
                st = leaf_opt.state.get(p)
                if st:
                    for key in ("exp_avg", "exp_avg_sq"):
                        t = st.get(key)
                        if t is None:
                            continue
                        lt = _unwrap_local_tensor(t)
                        if lt.device.type == "cpu" and lt.dtype != lp.dtype:
                            promoted_st = lt.to(dtype=lp.dtype)
                            if isinstance(p, DTensor):
                                st[key] = DTensor(promoted_st, p._spec, requires_grad=False)
                            else:
                                st[key] = promoted_st


_SYNC_CLIP_SCRATCH_LOCK = threading.Lock()
_SYNC_CLIP_SCRATCH: list[torch.Tensor | None] = [None]


def _release_sync_clip_scratch() -> bool:
    with _SYNC_CLIP_SCRATCH_LOCK:
        had = _SYNC_CLIP_SCRATCH[0] is not None
        _SYNC_CLIP_SCRATCH[0] = None
        return had


def _run_mixed_dtype_cpu_adamw_spec(
    local_p: torch.Tensor,
    local_g: torch.Tensor,
    local_m: torch.Tensor,
    local_v: torch.Tensor,
    local_mv: torch.Tensor | None,
    step_t: torch.Tensor,
    *,
    lr_val: float | torch.Tensor,
    beta1: float,
    beta2: float,
    weight_decay: float,
    eps: float,
    amsgrad: bool,
    maximize: bool,
    clip_coef_cpu: torch.Tensor | None,
    scratch_holder: list[torch.Tensor | None],
    avx512_threads: int | None,
    fp8_hook: Any | None = None,
) -> None:
    """Execute single-pass AVX-512 (or chunked PyTorch fallback) mixed-dtype CPU AdamW.

    When ``fp8_hook`` is provided (pinned CPU FP8 shard cache active), fuses exact
    0-ULP 128x128 UE8M0 FP8 E4M3FN quantization directly into the AVX-512 AdamW
    writeback pass while updated ``local_p`` is L2-hot, writing ``(q_u8, tile_words)``
    via non-temporal streaming stores into the pinned CPU cache.
    """
    try:
        torch._foreach_add_([step_t], 1)
        n = int(local_p.numel())
        if n == 0:
            if fp8_hook is not None:
                fp8_hook.abort_cpu_fp8_writeback()
            return

        all_contig = (
            local_p.is_contiguous()
            and local_g.is_contiguous()
            and local_m.is_contiguous()
            and local_v.is_contiguous()
            and (local_mv is None or local_mv.is_contiguous())
        )
        lib = _get_avx512_cpu_offload_lib()
        n_thr = (
            max(1, int(avx512_threads))
            if avx512_threads is not None
            else max(1, int(torch.get_num_threads()))
        )
        if (
            lib is not None
            and all_contig
            and not amsgrad
            and local_p.dtype is torch.float32
            and local_g.dtype in (torch.bfloat16, torch.float32)
            and local_m.dtype == local_v.dtype
            and local_m.dtype in (torch.bfloat16, torch.float32)
        ):
            step_num = max(1, int(round(float(step_t.item()))))
            lr_f = float(lr_val.item()) if isinstance(lr_val, torch.Tensor) else float(lr_val)
            gs_f = float(clip_coef_cpu.item()) if clip_coef_cpu is not None else 1.0
            bc1_inv = float(1.0 / (1.0 - (beta1 ** step_num)))
            bc2_inv_sqrt = float((1.0 / (1.0 - (beta2 ** step_num))) ** 0.5)
            g_is_bf16 = 1 if local_g.dtype is torch.bfloat16 else 0

            # Fused AdamW + 0-ULP 128x128 UE8M0 FP8 quantization directly into pinned CPU cache!
            if fp8_hook is not None and local_p.ndim in (2, 3):
                targets = fp8_hook.prepare_cpu_fp8_writeback(local_p)
                if targets is not None:
                    cpu_q, cpu_tw = targets
                    b_dim = 1 if local_p.ndim == 2 else int(local_p.shape[0])
                    n_dim = int(local_p.shape[-2])
                    k_dim = int(local_p.shape[-1])
                    if local_m.dtype is torch.bfloat16:
                        seed = ((step_num * 0x9E3779B9) ^ 0x85EBCA6B) & 0xFFFFFFFF
                        rc = int(
                            lib.adamw_f32p_bf16mv_sr_fp8_quant(
                                local_p.data_ptr(),
                                local_g.data_ptr(),
                                local_m.data_ptr(),
                                local_v.data_ptr(),
                                cpu_q.data_ptr(),
                                cpu_tw.data_ptr(),
                                b_dim,
                                n_dim,
                                k_dim,
                                g_is_bf16,
                                lr_f,
                                float(beta1),
                                float(beta2),
                                float(weight_decay),
                                float(eps),
                                bc1_inv,
                                bc2_inv_sqrt,
                                gs_f,
                                1 if maximize else 0,
                                seed,
                                n_thr,
                            )
                        )
                    else:
                        rc = int(
                            lib.adamw_f32p_f32mv_fp8_quant(
                                local_p.data_ptr(),
                                local_g.data_ptr(),
                                local_m.data_ptr(),
                                local_v.data_ptr(),
                                cpu_q.data_ptr(),
                                cpu_tw.data_ptr(),
                                b_dim,
                                n_dim,
                                k_dim,
                                g_is_bf16,
                                lr_f,
                                float(beta1),
                                float(beta2),
                                float(weight_decay),
                                float(eps),
                                bc1_inv,
                                bc2_inv_sqrt,
                                gs_f,
                                1 if maximize else 0,
                                n_thr,
                            )
                        )
                    if rc == 0:
                        fp8_hook.commit_cpu_fp8_writeback(local_p)
                        return
                    # TLS strip allocation failed before any parameter/state mutation;
                    # abort FP8 writeback cleanly and fall through to unfused AdamW.
                    fp8_hook.abort_cpu_fp8_writeback()
                    fp8_hook = None

            if local_m.dtype is torch.bfloat16:
                seed = ((step_num * 0x9E3779B9) ^ 0x85EBCA6B) & 0xFFFFFFFF
                lib.adamw_f32p_bf16mv_sr(
                    local_p.data_ptr(),
                    local_g.data_ptr(),
                    local_m.data_ptr(),
                    local_v.data_ptr(),
                    n,
                    g_is_bf16,
                    lr_f,
                    float(beta1),
                    float(beta2),
                    float(weight_decay),
                    float(eps),
                    bc1_inv,
                    bc2_inv_sqrt,
                    gs_f,
                    1 if maximize else 0,
                    seed,
                    n_thr,
                )
                if fp8_hook is not None:
                    if not fp8_hook.fill_cpu_cache_from_local_cpu(local_p, num_threads=n_thr):
                        fp8_hook.abort_cpu_fp8_writeback()
                return
            if local_g.dtype is torch.bfloat16:
                lib.adamw_f32p_bf16g_f32mv(
                    local_p.data_ptr(),
                    local_g.data_ptr(),
                    local_m.data_ptr(),
                    local_v.data_ptr(),
                    n,
                    lr_f,
                    float(beta1),
                    float(beta2),
                    float(weight_decay),
                    float(eps),
                    bc1_inv,
                    bc2_inv_sqrt,
                    gs_f,
                    1 if maximize else 0,
                    n_thr,
                )
                if fp8_hook is not None:
                    if not fp8_hook.fill_cpu_cache_from_local_cpu(local_p, num_threads=n_thr):
                        fp8_hook.abort_cpu_fp8_writeback()
                return

        # Pure-PyTorch chunked L2-hot fallback (non-AVX512, non-contiguous, or amsgrad=True).
        if all_contig and local_p.dtype is torch.float32:
            chunk_elems = max(1, _CLIP_CHUNK_BYTES // 4)
            p_f = local_p.view(-1)
            g_f = local_g.view(-1)
            m_f = local_m.view(-1)
            v_f = local_v.view(-1)
            mv_f = local_mv.view(-1) if local_mv is not None else None

            need_m_buf = local_m.dtype != torch.float32
            need_v_buf = local_v.dtype != torch.float32
            num_bufs = 1 + (1 if need_m_buf else 0) + (1 if need_v_buf else 0)
            per_chunk = min(n, chunk_elems)
            needed_bytes = per_chunk * 4 * num_bufs
            buf = scratch_holder[0]
            if buf is None or buf.numel() < needed_bytes:
                buf = torch.empty((needed_bytes,), dtype=torch.uint8, device="cpu")
                scratch_holder[0] = buf
            f32_pool = buf[:needed_bytes].view(torch.float32)
            g_scr = f32_pool[:per_chunk]
            m_scr = f32_pool[per_chunk : 2 * per_chunk] if need_m_buf else None
            v_scr = (
                f32_pool[(2 if need_m_buf else 1) * per_chunk : num_bufs * per_chunk]
                if need_v_buf
                else None
            )

            for off in range(0, n, per_chunk):
                end = min(off + per_chunk, n)
                cnt = end - off
                cg = g_scr[:cnt]
                cg.copy_(g_f[off:end])
                if clip_coef_cpu is not None:
                    cg.mul_(clip_coef_cpu)
                if m_scr is not None:
                    cm = m_scr[:cnt]
                    cm.copy_(m_f[off:end])
                else:
                    cm = m_f[off:end]
                if v_scr is not None:
                    cv = v_scr[:cnt]
                    cv.copy_(v_f[off:end])
                else:
                    cv = v_f[off:end]
                torch._fused_adamw_(
                    [p_f[off:end]],
                    [cg],
                    [cm],
                    [cv],
                    [mv_f[off:end]] if mv_f is not None else [],
                    [step_t],
                    amsgrad=amsgrad,
                    lr=lr_val,
                    beta1=beta1,
                    beta2=beta2,
                    weight_decay=weight_decay,
                    eps=eps,
                    maximize=maximize,
                )
                if m_scr is not None:
                    m_f[off:end].copy_(cm)
                if v_scr is not None:
                    v_f[off:end].copy_(cv)
            if fp8_hook is not None:
                if not fp8_hook.fill_cpu_cache_from_local_cpu(local_p, num_threads=n_thr):
                    fp8_hook.abort_cpu_fp8_writeback()
            return

        p_work = local_p if local_p.is_contiguous() else local_p.contiguous()
        g_work = local_g.to(dtype=local_p.dtype) if local_g.dtype != local_p.dtype else local_g
        if clip_coef_cpu is not None:
            g_work = g_work * clip_coef_cpu
        if not g_work.is_contiguous():
            g_work = g_work.contiguous()
        m_work = local_m.to(dtype=local_p.dtype) if local_m.dtype != local_p.dtype else local_m
        if not m_work.is_contiguous():
            m_work = m_work.contiguous()
        v_work = local_v.to(dtype=local_p.dtype) if local_v.dtype != local_p.dtype else local_v
        if not v_work.is_contiguous():
            v_work = v_work.contiguous()
        mv_work = (
            None
            if local_mv is None
            else (local_mv if local_mv.is_contiguous() else local_mv.contiguous())
        )
        torch._fused_adamw_(
            [p_work],
            [g_work],
            [m_work],
            [v_work],
            [mv_work] if mv_work is not None else [],
            [step_t],
            amsgrad=amsgrad,
            lr=lr_val,
            beta1=beta1,
            beta2=beta2,
            weight_decay=weight_decay,
            eps=eps,
            maximize=maximize,
        )
        if p_work is not local_p:
            local_p.copy_(p_work)
        if m_work is not local_m:
            local_m.copy_(m_work)
        if v_work is not local_v:
            local_v.copy_(v_work)
        if mv_work is not None and mv_work is not local_mv:
            local_mv.copy_(mv_work)
        if fp8_hook is not None:
            if not fp8_hook.fill_cpu_cache_from_local_cpu(local_p, num_threads=n_thr):
                fp8_hook.abort_cpu_fp8_writeback()
    except BaseException:
        if fp8_hook is not None:
            fp8_hook.abort_cpu_fp8_writeback()
        raise


def _run_fused_adamw_param_specs(
    param_specs: Sequence[_ForwardAdamWParamSpec],
    scratch_holder: list[torch.Tensor | None],
    *,
    avx512_threads: int | None = None,
) -> None:
    """Execute exact 0-ULP CPU ``torch._fused_adamw_`` or single-pass AVX-512 mixed-dtype AdamW.

    Homogeneous unclipped params (``clip_coef_cpu is None``) are bucketed by
    hyperparameters and executed in a single ``torch._fused_adamw_`` call at
    the theoretical ``28 B/param`` DDR5 floor.

    Mixed-dtype params (direct BF16 grads and/or precision-aware BF16
    ``exp_avg``/``exp_avg_sq`` with deterministic AVX-512 stochastic rounding)
    run in a single OpenMP AVX-512 pass (`18–26 B/param`) with deferred
    ``clip_coef`` fused directly into registers.

    Homogeneous clipped contiguous params run in reusable 4 MiB L2/L3-hot chunks
    via ``torch.mul(g_f[off:end], coef, out=scratch)`` immediately followed by
    ``torch._fused_adamw_`` at exact 0-ULP parity.
    """
    unclipped_buckets: dict[
        tuple[Any, ...],
        tuple[
            float | torch.Tensor,
            float,
            float,
            float,
            float,
            bool,
            bool,
            list[torch.Tensor],
            list[torch.Tensor],
            list[torch.Tensor],
            list[torch.Tensor],
            list[torch.Tensor],
            list[torch.Tensor],
        ],
    ] = {}
    clipped_specs: list[_ForwardAdamWParamSpec] = []
    mixed_specs: list[tuple[_ForwardAdamWParamSpec, torch.Tensor, torch.Tensor, torch.Tensor | None, torch.Tensor, Any | None]] = []
    post_bucket_fp8_hooks: list[tuple[Any, torch.Tensor]] = []
    avx_available = _get_avx512_cpu_offload_lib() is not None

    for spec in param_specs:
        (
            leaf_opt,
            pg,
            param,
            local_p,
            _grad_ref,
            local_g,
            lr_val,
            beta1,
            beta2,
            weight_decay,
            eps,
            amsgrad,
            maximize,
            clip_coef_cpu,
        ) = spec
        state = _init_cpu_adamw_param_state(leaf_opt, pg, param)
        local_m = _unwrap_local_tensor(state["exp_avg"])
        local_v = _unwrap_local_tensor(state["exp_avg_sq"])
        local_mv = _unwrap_local_tensor(state["max_exp_avg_sq"]) if amsgrad else None
        step_t = state["step"]
        fp8_hook = _get_cpu_fp8_writeback_hook(param)

        # Zero-element FSDP2 local shards (e.g. dim0 < fsdp_size on high ranks):
        # advance state["step"] to stay bit-exact with stock PyTorch AdamW without
        # dispatching empty tensors to C++ _fused_adamw_ or AVX-512 kernels.
        if int(local_p.numel()) == 0:
            torch._foreach_add_([step_t], 1)
            if fp8_hook is not None:
                fp8_hook.abort_cpu_fp8_writeback()
            continue

        if (
            local_g.dtype != local_p.dtype
            or local_m.dtype != local_p.dtype
            or local_v.dtype != local_p.dtype
            or (fp8_hook is not None and local_p.dtype is torch.float32 and avx_available)
        ):
            mixed_specs.append((spec, local_m, local_v, local_mv, step_t, fp8_hook))
            continue

        if fp8_hook is not None:
            post_bucket_fp8_hooks.append((fp8_hook, local_p))

        if clip_coef_cpu is not None:
            clipped_specs.append(spec)
            continue

        lr_key: Any = ("t", id(lr_val)) if isinstance(lr_val, torch.Tensor) else ("f", lr_val)
        bkey = (lr_key, beta1, beta2, weight_decay, eps, amsgrad, maximize, local_p.dtype)
        bucket = unclipped_buckets.get(bkey)
        if bucket is None:
            bucket = (
                lr_val,
                beta1,
                beta2,
                weight_decay,
                eps,
                amsgrad,
                maximize,
                [],
                [],
                [],
                [],
                [],
                [],
            )
            unclipped_buckets[bkey] = bucket
        bucket[7].append(local_p)
        bucket[8].append(local_g)
        bucket[9].append(local_m)
        bucket[10].append(local_v)
        if amsgrad:
            assert local_mv is not None
            bucket[11].append(local_mv)
        bucket[12].append(step_t)

    for (
        lr_val,
        beta1,
        beta2,
        weight_decay,
        eps,
        amsgrad,
        maximize,
        ps,
        gs,
        ms,
        vs,
        max_vs,
        steps,
    ) in unclipped_buckets.values():
        torch._foreach_add_(steps, 1)
        torch._fused_adamw_(
            ps,
            gs,
            ms,
            vs,
            max_vs,
            steps,
            amsgrad=amsgrad,
            lr=lr_val,
            beta1=beta1,
            beta2=beta2,
            weight_decay=weight_decay,
            eps=eps,
            maximize=maximize,
        )

    for (spec, local_m, local_v, local_mv, step_t, fp8_hook) in mixed_specs:
        (
            _leaf_opt,
            _pg,
            _param,
            local_p,
            _grad_ref,
            local_g,
            lr_val,
            beta1,
            beta2,
            weight_decay,
            eps,
            amsgrad,
            maximize,
            clip_coef_cpu,
        ) = spec
        _run_mixed_dtype_cpu_adamw_spec(
            local_p,
            local_g,
            local_m,
            local_v,
            local_mv,
            step_t,
            lr_val=lr_val,
            beta1=beta1,
            beta2=beta2,
            weight_decay=weight_decay,
            eps=eps,
            amsgrad=amsgrad,
            maximize=maximize,
            clip_coef_cpu=clip_coef_cpu,
            scratch_holder=scratch_holder,
            avx512_threads=avx512_threads,
            fp8_hook=fp8_hook,
        )

    for (
        leaf_opt,
        pg,
        param,
        local_p,
        _grad_ref,
        local_g,
        lr_val,
        beta1,
        beta2,
        weight_decay,
        eps,
        amsgrad,
        maximize,
        clip_coef_cpu,
    ) in clipped_specs:
        assert clip_coef_cpu is not None
        state = _init_cpu_adamw_param_state(leaf_opt, pg, param)
        local_m = _unwrap_local_tensor(state["exp_avg"])
        local_v = _unwrap_local_tensor(state["exp_avg_sq"])
        local_mv = _unwrap_local_tensor(state["max_exp_avg_sq"]) if amsgrad else None
        step_t = state["step"]
        torch._foreach_add_([step_t], 1)

        all_contig = (
            local_p.is_contiguous()
            and local_g.is_contiguous()
            and local_m.is_contiguous()
            and local_v.is_contiguous()
            and (local_mv is None or local_mv.is_contiguous())
        )
        if all_contig:
            n = local_p.numel()
            elem_size = int(local_g.element_size())
            chunk_elems = max(1, _CLIP_CHUNK_BYTES // elem_size)
            needed_bytes = min(n, chunk_elems) * elem_size
            buf = scratch_holder[0]
            if buf is None or buf.numel() < needed_bytes:
                buf = torch.empty(
                    (max(needed_bytes, _CLIP_CHUNK_BYTES if n >= chunk_elems else needed_bytes),),
                    dtype=torch.uint8,
                    device="cpu",
                )
                buf.zero_()
                scratch_holder[0] = buf
            scratch_typed = buf[:needed_bytes].view(local_g.dtype)

            p_f = local_p.view(-1)
            g_f = local_g.view(-1)
            m_f = local_m.view(-1)
            v_f = local_v.view(-1)
            mv_f = local_mv.view(-1) if local_mv is not None else None
            for off in range(0, n, chunk_elems):
                end = min(off + chunk_elems, n)
                cg = scratch_typed[: end - off]
                torch.mul(g_f[off:end], clip_coef_cpu, out=cg)
                torch._fused_adamw_(
                    [p_f[off:end]],
                    [cg],
                    [m_f[off:end]],
                    [v_f[off:end]],
                    [mv_f[off:end]] if mv_f is not None else [],
                    [step_t],
                    amsgrad=amsgrad,
                    lr=lr_val,
                    beta1=beta1,
                    beta2=beta2,
                    weight_decay=weight_decay,
                    eps=eps,
                    maximize=maximize,
                )
        else:
            local_g.mul_(clip_coef_cpu)
            torch._fused_adamw_(
                [local_p],
                [local_g],
                [local_m],
                [local_v],
                [local_mv] if local_mv is not None else [],
                [step_t],
                amsgrad=amsgrad,
                lr=lr_val,
                beta1=beta1,
                beta2=beta2,
                weight_decay=weight_decay,
                eps=eps,
                maximize=maximize,
            )

    if post_bucket_fp8_hooks:
        n_thr = (
            max(1, int(avx512_threads))
            if avx512_threads is not None
            else max(1, int(torch.get_num_threads()))
        )
        for fp8_hook, lp in post_bucket_fp8_hooks:
            if not fp8_hook.fill_cpu_cache_from_local_cpu(lp, num_threads=n_thr):
                fp8_hook.abort_cpu_fp8_writeback()


class _DeferredCpuGradClipScope:
    """Thread-local scope deferring CPU ``g.mul_(clip_coef)`` into ``optimizer.step()``.

    Ensures zero stale unscaled gradients can ever escape:
    - Consumed gradients are detached (``p.grad = None``) and scaled in 4 MiB
      L2/L3-hot chunks inside ``_run_fused_adamw_param_specs``.
    - ``optimizer.zero_grad()`` discards pending clips cleanly (e.g. non-finite skip).
    - ``__exit__`` materializes ``g.mul_(clip_coef)`` for any unconsumed live ``p.grad``.
    """

    def __init__(self, optimizer: Any) -> None:
        self._optimizer = optimizer
        self.eligible_param_ids: set[int] = set()
        self.eligible_param_refs: dict[int, torch.Tensor] = {}
        for leaf_opt in _iter_leaf_adamw_optimizers(optimizer):
            if (
                _has_optimizer_step_hooks(leaf_opt)
                or getattr(leaf_opt, "grad_scale", None) is not None
                or getattr(leaf_opt, "found_inf", None) is not None
            ):
                continue
            for pg in leaf_opt.param_groups:
                if (
                    pg.get("fused") is not True
                    or pg.get("decoupled_weight_decay", True) is not True
                    or pg.get("differentiable", False)
                    or pg.get("capturable", False)
                ):
                    continue
                for p in pg.get("params") or ():
                    if (
                        isinstance(p, torch.Tensor)
                        and p.device.type == "cpu"
                        and torch.is_floating_point(p)
                        and not torch.is_complex(p)
                    ):
                        pid = id(p)
                        self.eligible_param_ids.add(pid)
                        self.eligible_param_refs[pid] = p
        # param_id -> (param, grad_obj, local_grad_version, coef_cpu)
        self.pending: dict[int, tuple[torch.Tensor, torch.Tensor, int, torch.Tensor]] = {}

    def can_defer_param(self, param: torch.Tensor, grad: torch.Tensor) -> bool:
        pid = id(param)
        if pid not in self.eligible_param_ids:
            return False
        if self.eligible_param_refs.get(pid) is not param:
            return False
        local_p = _unwrap_local_tensor(param)
        local_g = _unwrap_local_tensor(grad)
        return (
            local_p.device.type == "cpu"
            and local_g.device.type == "cpu"
            and not local_g.is_sparse
            and (
                local_p.dtype == local_g.dtype
                or (local_p.dtype is torch.float32 and local_g.dtype is torch.bfloat16)
            )
            and local_p.dtype in (torch.float32, torch.bfloat16, torch.float16)
            and local_p.numel() > 0
        )

    def defer_param(self, param: torch.Tensor, grad: torch.Tensor, coef_cpu: torch.Tensor) -> None:
        pid = id(param)
        existing = self.pending.pop(pid, None)
        if existing is not None:
            self._materialize_entry(existing)
        local_g = _extract_local_grad(grad)
        self.pending[pid] = (param, grad, int(local_g._version), coef_cpu)

    def pop_for_param(self, param: torch.Tensor) -> torch.Tensor | None:
        entry = self.pending.pop(id(param), None)
        if entry is None:
            return None
        ref_param, grad_obj, expected_ver, coef_cpu = entry
        if ref_param is not param or param.grad is not grad_obj:
            return None
        local_g = _extract_local_grad(grad_obj)
        if int(local_g._version) != expected_ver:
            return None
        return coef_cpu

    def discard_for_optimizer(self, optimizer: Any) -> int:
        if not self.pending:
            return 0
        discarded = 0
        for leaf_opt in _iter_leaf_adamw_optimizers(optimizer):
            for pg in leaf_opt.param_groups:
                for p in pg.get("params") or ():
                    if self.pending.pop(id(p), None) is not None:
                        discarded += 1
        return discarded

    def _materialize_entry(
        self,
        entry: tuple[torch.Tensor, torch.Tensor, int, torch.Tensor],
    ) -> bool:
        param, grad_obj, expected_ver, coef_cpu = entry
        if param.grad is not grad_obj:
            return False
        local_g = _extract_local_grad(grad_obj)
        if int(local_g._version) != expected_ver:
            return False
        grad_obj.mul_(coef_cpu)
        return True

    def materialize_for_optimizer(self, optimizer: Any) -> int:
        if not self.pending:
            return 0
        to_materialize: list[tuple[torch.Tensor, torch.Tensor, int, torch.Tensor]] = []
        for leaf_opt in _iter_leaf_adamw_optimizers(optimizer):
            for pg in leaf_opt.param_groups:
                for p in pg.get("params") or ():
                    entry = self.pending.pop(id(p), None)
                    if entry is not None:
                        to_materialize.append(entry)
        if not to_materialize:
            return 0
        count = 0
        with _scoped_cpu_threads():
            for entry in to_materialize:
                if self._materialize_entry(entry):
                    count += 1
        return count

    def materialize_all(self) -> int:
        if not self.pending:
            return 0
        entries = list(self.pending.values())
        self.pending.clear()
        count = 0
        with _scoped_cpu_threads():
            for entry in entries:
                if self._materialize_entry(entry):
                    count += 1
        return count


_DEFERRED_CLIP_TLS = threading.local()
_DEFERRED_CLIP_STATE_LOCK = threading.Lock()
_ACTIVE_DEFERRED_CLIP_COUNT: int = 0


def _get_deferred_clip_stack() -> list[_DeferredCpuGradClipScope]:
    stack = getattr(_DEFERRED_CLIP_TLS, "stack", None)
    if stack is None:
        stack = []
        _DEFERRED_CLIP_TLS.stack = stack
    return stack


def _get_active_deferred_clip_scope() -> _DeferredCpuGradClipScope | None:
    stack = getattr(_DEFERRED_CLIP_TLS, "stack", None)
    return stack[-1] if stack else None


def _has_any_active_deferred_clip_scope() -> bool:
    """Cross-thread check (visible from PyTorch CUDA autograd worker threads too)."""
    return _ACTIVE_DEFERRED_CLIP_COUNT > 0 or _get_active_deferred_clip_scope() is not None


def _pop_active_deferred_clip_for_param(param: torch.Tensor) -> torch.Tensor | None:
    stack = getattr(_DEFERRED_CLIP_TLS, "stack", None)
    if not stack:
        return None
    for scope in reversed(stack):
        coef = scope.pop_for_param(param)
        if coef is not None:
            return coef
    return None


def _materialize_all_active_deferred_clips() -> int:
    stack = getattr(_DEFERRED_CLIP_TLS, "stack", None)
    if not stack:
        return 0
    total = 0
    for scope in reversed(stack):
        total += scope.materialize_all()
    return total


def _materialize_active_deferred_clips_for_optimizer(optimizer: Any) -> int:
    stack = getattr(_DEFERRED_CLIP_TLS, "stack", None)
    if not stack:
        return 0
    total = 0
    for scope in reversed(stack):
        total += scope.materialize_for_optimizer(optimizer)
    return total


def _discard_active_deferred_clips_for_optimizer(optimizer: Any) -> int:
    stack = getattr(_DEFERRED_CLIP_TLS, "stack", None)
    if not stack:
        return 0
    total = 0
    for scope in reversed(stack):
        total += scope.discard_for_optimizer(optimizer)
    return total


def _has_active_deferred_clips() -> bool:
    stack = getattr(_DEFERRED_CLIP_TLS, "stack", None)
    return bool(stack and any(scope.pending for scope in stack))


@contextmanager
def deferred_cpu_grad_clip(optimizer: Any) -> Iterator[_DeferredCpuGradClipScope]:
    """Defer CPU ``clip_grad_norm_`` scaling (``clip_coef < 1.0``) into ``optimizer.step()``.

    Usage::

        with deferred_cpu_grad_clip(optimizer):
            grad_norm = model.clip_grad_norm_(max_norm)
            if torch.isfinite(grad_norm):
                optimizer.step()
            else:
                optimizer.zero_grad()

    Inside this scope, ``clip_grads_with_norm_`` records the exact ``clip_coef``
    instead of running a synchronous full-model ``g.mul_(clip_coef)`` DRAM
    read+write pass. ``optimizer.step()`` consumes the deferred coefficient and
    scales gradients in 4 MiB L2/L3-hot chunks directly before
    ``torch._fused_adamw_`` (0-ULP bit-identical, zero gradient DRAM writeback).
    On scope exit, any unconsumed live ``p.grad`` is materialized automatically
    so stale unscaled gradients can never escape.
    """
    global _ACTIVE_DEFERRED_CLIP_COUNT
    scope = _DeferredCpuGradClipScope(optimizer)
    stack = _get_deferred_clip_stack()
    stack.append(scope)
    with _DEFERRED_CLIP_STATE_LOCK:
        _ACTIVE_DEFERRED_CLIP_COUNT += 1
    try:
        yield scope
    finally:
        with _DEFERRED_CLIP_STATE_LOCK:
            _ACTIVE_DEFERRED_CLIP_COUNT = max(0, _ACTIVE_DEFERRED_CLIP_COUNT - 1)
        if stack and stack[-1] is scope:
            stack.pop()
        elif scope in stack:
            stack.remove(scope)
        scope.materialize_all()


class _FsdpForwardOrderTracker:
    """Process-local FSDP2 ``FSDPParamGroup`` forward-order & per-group event tracker.

    Automatically discovers the exact Forward Execution Order of every
    ``FSDPParamGroup`` during ``pre_forward`` (zero hardcoded model structure)
    and synchronizes Step ``t+1`` ``pre_forward`` / ``unshard`` / ``_to_sharded``
    against Step ``t``'s background CPU ``AdamW`` at per-group granularity.
    """

    def __init__(self) -> None:
        # Use RLock so a weakref.finalize -> executor.shutdown() -> clear_pending_for_executor()
        # triggered by GC while holding this lock on the same thread can never self-deadlock.
        self._lock = threading.RLock()
        # Fast-path flag checked without lock on hot unshard/pre_forward when idle.
        self._has_pending: bool = False
        # id(sharded_param) -> (weakref(param), weakref(group))
        self._param_to_group: dict[int, tuple[Callable[[], Any], Callable[[], Any]]] = {}
        # id(group) -> (weakref(group), forward_rank_int)
        self._group_order_rank: dict[int, tuple[Callable[[], Any], int]] = {}
        self._pass_seen_ids: set[int] = set()
        self._pass_counter: int = 0
        # id(group) -> list of (weakref(group), done_event, executor)
        self._pending_events: dict[
            int, list[tuple[Callable[[], Any], threading.Event, _ForwardPipelinedCpuAdamWExecutor]]
        ] = {}
        # Executors that encountered a worker error not yet surfaced to the caller.
        self._failed_executors: list[_ForwardPipelinedCpuAdamWExecutor] = []

    @staticmethod
    def _make_ref(obj: Any) -> Callable[[], Any]:
        try:
            return weakref.ref(obj)
        except TypeError:
            return lambda _o=obj: _o

    def _register_group_params_locked(self, group: Any, group_ref: Callable[[], Any]) -> None:
        for fp in getattr(group, "fsdp_params", ()) or ():
            if not getattr(fp, "offload_to_cpu", False):
                continue
            sp = getattr(fp, "sharded_param", None)
            if isinstance(sp, torch.Tensor):
                self._param_to_group[id(sp)] = (self._make_ref(sp), group_ref)

    def register_group_params(self, group: Any) -> None:
        """Record ``offload_to_cpu`` parameter ownership for ``group`` (idempotent)."""
        fsdp_params = getattr(group, "fsdp_params", None)
        if not fsdp_params:
            return
        with self._lock:
            gid = id(group)
            entry = self._group_order_rank.get(gid)
            g_ref = entry[0] if (entry is not None and entry[0]() is group) else self._make_ref(group)
            self._register_group_params_locked(group, g_ref)

    def record_forward_group(self, group: Any) -> None:
        """Record ``group`` in the current forward execution pass order."""
        gid = id(group)
        with self._lock:
            if gid in self._pass_seen_ids:
                # Start of a new forward pass (next microbatch or next step).
                self._pass_seen_ids.clear()
                self._pass_counter = 0
                # Prune dead weakrefs opportunistically at pass boundary.
                dead_gids = [k for k, (gr, _) in self._group_order_rank.items() if gr() is None]
                for k in dead_gids:
                    self._group_order_rank.pop(k, None)
                dead_pids = [
                    k
                    for k, (pr, gr) in self._param_to_group.items()
                    if pr() is None or gr() is None
                ]
                for k in dead_pids:
                    self._param_to_group.pop(k, None)

            g_ref = self._make_ref(group)
            self._group_order_rank[gid] = (g_ref, self._pass_counter)
            self._pass_counter += 1
            self._pass_seen_ids.add(gid)
            self._register_group_params_locked(group, g_ref)

    def get_param_group(self, param: torch.Tensor) -> Any | None:
        """Return the live owning ``FSDPParamGroup`` for ``param`` if CPU-offloaded, else None."""
        pid = id(param)
        with self._lock:
            entry = self._param_to_group.get(pid)
            if entry is None:
                return None
            p_ref, g_ref = entry
            p_obj = p_ref()
            g_obj = g_ref()
            if p_obj is not param or g_obj is None:
                self._param_to_group.pop(pid, None)
                return None
            return g_obj

    def get_group_order_rank(self, group: Any) -> int | None:
        gid = id(group)
        with self._lock:
            entry = self._group_order_rank.get(gid)
            if entry is None:
                return None
            g_ref, rank = entry
            if g_ref() is not group:
                return None
            return rank

    def register_pending_groups(
        self,
        entries: Sequence[tuple[Any, threading.Event]],
        executor: _ForwardPipelinedCpuAdamWExecutor,
    ) -> None:
        if not entries:
            return
        with self._lock:
            for group, ev in entries:
                gid = id(group)
                bucket = self._pending_events.get(gid)
                item = (self._make_ref(group), ev, executor)
                if bucket is None:
                    self._pending_events[gid] = [item]
                else:
                    bucket.append(item)
            self._has_pending = True

    def clear_pending_event(self, group_id: int, event: threading.Event) -> None:
        with self._lock:
            bucket = self._pending_events.get(group_id)
            if bucket is not None:
                remaining = [entry for entry in bucket if entry[1] is not event]
                if remaining:
                    self._pending_events[group_id] = remaining
                else:
                    self._pending_events.pop(group_id, None)
                if not self._pending_events and not self._failed_executors:
                    self._has_pending = False

    def record_executor_error(self, executor: _ForwardPipelinedCpuAdamWExecutor) -> None:
        with self._lock:
            if executor not in self._failed_executors:
                self._failed_executors.append(executor)
            self._has_pending = True

    def clear_pending_for_executor(self, executor: _ForwardPipelinedCpuAdamWExecutor) -> None:
        with self._lock:
            empty_gids: list[int] = []
            for gid, bucket in self._pending_events.items():
                remaining = [entry for entry in bucket if entry[2] is not executor]
                if remaining:
                    self._pending_events[gid] = remaining
                else:
                    empty_gids.append(gid)
            for gid in empty_gids:
                self._pending_events.pop(gid, None)
            if executor in self._failed_executors:
                self._failed_executors.remove(executor)
            if not self._pending_events and not self._failed_executors:
                self._has_pending = False

    def wait_for_group(self, group: Any) -> None:
        """Block strictly until all pending CPU AdamW units for ``group`` finish (and surface errors)."""
        if not self._has_pending:
            return
        gid = id(group)
        while True:
            failed_ex: _ForwardPipelinedCpuAdamWExecutor | None = None
            entries: list[
                tuple[Callable[[], Any], threading.Event, _ForwardPipelinedCpuAdamWExecutor]
            ] = []
            with self._lock:
                if self._failed_executors:
                    failed_ex = self._failed_executors[0]
                else:
                    bucket = self._pending_events.get(gid)
                    if bucket:
                        entries = [entry for entry in bucket if entry[0]() is group]
            if failed_ex is not None:
                failed_ex.check_and_raise_error()
                return
            if not entries:
                return
            for _g_ref, ev, executor in entries:
                ev.wait()
                self.clear_pending_event(gid, ev)
                executor.check_and_raise_error()

    def reset(self) -> None:
        with self._lock:
            self._has_pending = False
            self._param_to_group.clear()
            self._group_order_rank.clear()
            self._pass_seen_ids.clear()
            self._pass_counter = 0
            self._pending_events.clear()
            self._failed_executors.clear()


_GLOBAL_FWD_TRACKER_LOCK = threading.Lock()
_GLOBAL_FWD_TRACKER: _FsdpForwardOrderTracker | None = None
_GLOBAL_FWD_TRACKER_PID: int | None = None
_FSDP2_FORWARD_HOOKS_INSTALLED: bool = False


def _get_fsdp_forward_tracker() -> _FsdpForwardOrderTracker:
    global _GLOBAL_FWD_TRACKER, _GLOBAL_FWD_TRACKER_PID
    pid = os.getpid()
    tracker = _GLOBAL_FWD_TRACKER
    if tracker is not None and _GLOBAL_FWD_TRACKER_PID == pid:
        return tracker
    with _GLOBAL_FWD_TRACKER_LOCK:
        if _GLOBAL_FWD_TRACKER is None or _GLOBAL_FWD_TRACKER_PID != pid:
            _GLOBAL_FWD_TRACKER = _FsdpForwardOrderTracker()
            _GLOBAL_FWD_TRACKER_PID = pid
        return _GLOBAL_FWD_TRACKER


def _unwrap_original_step(step_fn: Any) -> Any:
    """Unwrap stacked ``_original_step`` wrappers (e.g. FP8 cache hook over CPU offload)."""
    cur = step_fn
    seen: set[int] = set()
    while getattr(cur, "_original_step", None) is not None and id(cur) not in seen:
        seen.add(id(cur))
        cur = cur._original_step
    return cur


class _ForwardPipelinedCpuAdamWExecutor:
    """Single-worker FIFO forward-order cross-step pipelined CPU ``AdamW`` executor.

    100% compatible with multi-microbatch gradient accumulation, global
    ``clip_grad_norm_``, and ``LRScheduler.step()``:

    - Called at ``optimizer.step()`` AFTER all microbatches and global
      ``clip_grad_norm_`` complete for step ``t``.
    - Synchronously snapshots all scalar hyperparameters (``lr``, ``betas``,
      ``weight_decay``, ``eps``, ``amsgrad``, ``maximize``) so immediate
      ``lr_scheduler.step()`` never races.
    - Detaches each eligible FSDP2 CPU param's ``grad`` and sets
      ``param.grad = None`` immediately so ``optimizer.zero_grad(set_to_none=True)``
      is an instant non-blocking no-op and host gradient memory frees progressively
      as each layer completes.
    - Groups eligible parameters by ``FSDPParamGroup`` in observed **Forward
      Execution Order** (unified across ``MultiOptimizer`` leaves so dense and EP
      expert groups interleave layer-by-layer) and enqueues per-group units onto
      a single NUMA-pinned FIFO worker thread using
      ``optimal_pipelined_cpu_adamw_threads()``.
    - Step ``t+1`` ``FSDPParamGroup.pre_forward`` / ``unshard`` waits strictly
      on its own ``threading.Event`` before issuing ``HtoD + AllGather``.
    """

    def __init__(
        self,
        optimizer: Any,
        *,
        num_threads: int | None = None,
        enabled: bool = True,
    ) -> None:
        try:
            self._optimizer_ref: Callable[[], Any] = weakref.ref(optimizer)
        except TypeError:
            self._optimizer_ref = lambda _opt=optimizer: _opt
        self._num_threads = num_threads
        self._enabled = bool(enabled)

        self._lock = threading.RLock()
        self._queue: queue.PriorityQueue[Any] = queue.PriorityQueue()
        self._reaper_queue: queue.Queue[Any] = queue.Queue()
        self._worker: threading.Thread | None = None
        self._reaper: threading.Thread | None = None
        self._error: BaseException | None = None
        self._seq_counter: int = 0
        self._step_epoch: int = 0
        self._enqueued_units: int = 0
        self._completed_units: int = 0
        self._clip_scratch: list[torch.Tensor | None] = [None]
        self._on_unit_start_hook: Callable[[Any], None] | None = None  # test hook

        # Opt-in backward-overlapped per-layer CPU AdamW state (default OFF;
        # never auto-enabled for grad_accum > 1 or clip_grad_norm).
        self._bwd_overlap_enabled: bool = False
        self._bwd_param_index: dict[int, tuple[torch.optim.AdamW, dict[str, Any]]] | None = None
        self._bwd_param_index_sig: tuple[int, ...] | None = None
        self._bwd_stepped_param_ids: set[int] = set()
        self._bwd_pg_hparams_cache: dict[
            int, tuple[float | torch.Tensor, float, float, float, float, bool, bool]
        ] = {}
        # id(fp8_hook) -> (id(param), pre_backward_cpu_writeback_seq)
        self._bwd_pre_writeback_seqs: dict[int, tuple[int, int]] = {}
        self._bwd_active_in_step: bool = False
        self._bwd_overlapped_enqueued_units: int = 0
        self._bwd_overlapped_completed_units: int = 0
        self._bwd_overlapped_enqueued_params: int = 0

        # Speculative backward-overlapped CPU AdamW (0-ULP exact global clip):
        # ping-pong shadow buffers (p_out, m_out, v_out) bounded by Host RAM budget.
        self._committed_pending_events: set[threading.Event] = set()
        self._spec_jobs: dict[int, _SpeculativeParamJob] = {}
        self._spec_pre_writeback_seqs: dict[int, tuple[int, int]] = {}
        self._spec_shadow_pool: dict[int, tuple[torch.Tensor, torch.Tensor, torch.Tensor]] = {}
        self._spec_shadow_reserved_bytes: dict[int, int] = {}
        self._spec_shadow_allocated_bytes: int = 0
        self._spec_budget_bytes_per_rank: int | None = None
        self._spec_budget_override_gib: float | None = None
        self._spec_threads_override: int | None = None
        self._spec_enqueued_params: int = 0
        self._spec_completed_params: int = 0
        self._spec_committed_params: int = 0
        self._spec_aborted_params: int = 0

    @property
    def enabled(self) -> bool:
        with self._lock:
            return self._enabled

    def set_enabled(self, value: bool) -> bool:
        with self._lock:
            prev = self._enabled
            self._enabled = bool(value)
            return prev

    @property
    def backward_overlap_enabled(self) -> bool:
        with self._lock:
            return self._bwd_overlap_enabled

    def set_backward_overlap_enabled(self, value: bool) -> bool:
        new_val = bool(value)
        with self._lock:
            prev = self._bwd_overlap_enabled
            self._bwd_overlap_enabled = new_val
        _update_persistent_bwd_overlap_registry(self, enabled=new_val)
        return prev

    def has_bwd_stepped_params(self) -> bool:
        with self._lock:
            return bool(self._bwd_stepped_param_ids or self._bwd_active_in_step)

    def has_speculative_jobs(self) -> bool:
        with self._lock:
            return bool(self._spec_jobs)

    def get_bwd_pre_writeback_seqs(self) -> dict[int, int]:
        with self._lock:
            out = {hid: seq for hid, (_pid, seq) in self._bwd_pre_writeback_seqs.items()}
            for hid, (_pid, seq) in self._spec_pre_writeback_seqs.items():
                prev = out.get(hid)
                if prev is None or seq < prev:
                    out[hid] = seq
            return out

    def set_speculative_budget_gib(self, node_budget_gib: float | None) -> None:
        with self._lock:
            self._spec_budget_override_gib = (
                None if node_budget_gib is None else max(0.0, float(node_budget_gib))
            )
            self._spec_budget_bytes_per_rank = None

    def set_speculative_threads(self, num_threads: int | None) -> None:
        with self._lock:
            self._spec_threads_override = (
                None if num_threads is None else max(1, int(num_threads))
            )

    def _get_speculative_budget_bytes_locked(self) -> int:
        if self._spec_budget_bytes_per_rank is None:
            self._spec_budget_bytes_per_rank = _resolve_speculative_budget_bytes_per_rank(
                self._spec_budget_override_gib
            )
        return self._spec_budget_bytes_per_rank

    def _release_speculative_reservation_locked(self, pid: int) -> None:
        res_b = self._spec_shadow_reserved_bytes.pop(pid, 0)
        if res_b > 0:
            self._spec_shadow_allocated_bytes = max(
                0, self._spec_shadow_allocated_bytes - res_b
            )

    def _abort_spec_job_fp8_once(self, job: _SpeculativeParamJob) -> bool:
        """Finalize FP8 writeback abort at most once per speculative job (kills stale-job races)."""
        with self._lock:
            if job.fp8_finalized:
                return False
            job.fp8_finalized = True
        job.fp8_hook.abort_cpu_fp8_writeback()
        return True

    def _detach_shadow_pool_hooks_and_clear_locked(self) -> None:
        """Clear ping-pong shadow buffers and strip bound FSDP hook refcycles immediately."""
        for p_buf, _m_buf, _v_buf in self._spec_shadow_pool.values():
            if isinstance(p_buf, torch.Tensor):
                p_buf.__dict__.pop("fsdp_pre_all_gather", None)
                p_buf.__dict__.pop("fsdp_post_all_gather", None)
        self._spec_shadow_pool.clear()
        self._spec_shadow_reserved_bytes.clear()
        self._spec_shadow_allocated_bytes = 0
        self._spec_pre_writeback_seqs.clear()

    def speculative_shadow_allocated_bytes(self) -> int:
        with self._lock:
            return int(self._spec_shadow_allocated_bytes)

    def reset_speculative_state(self) -> None:
        """Abort speculative jobs, drain pending updates, and clear shadow pools & param index."""
        self.abort_speculative_jobs(invalidate_fp8=True)
        self.drain()
        self._reaper_queue.join()
        self.reset_backward_step_state()
        with self._lock:
            self._detach_shadow_pool_hooks_and_clear_locked()
            self._bwd_param_index = None
            self._bwd_param_index_sig = None

    def _reserve_speculative_shadow_slot(
        self,
        pid: int,
        local_p: torch.Tensor,
        local_m: torch.Tensor,
        local_v: torch.Tensor,
    ) -> tuple[tuple[torch.Tensor, torch.Tensor, torch.Tensor] | None, bool]:
        """O(1) budget check/reservation on ``pt_autograd_0`` (zero ``torch.empty`` / ``madvise``).

        Returns ``(cached_slot_or_None, accepted)``; when ``cached_slot`` is ``None`` and
        ``accepted`` is ``True``, the background worker thread materializes the shadow
        tensors lazily off the autograd critical path.
        """
        needed_bytes = (
            int(local_p.numel()) * int(local_p.element_size())
            + int(local_m.numel()) * int(local_m.element_size())
            + int(local_v.numel()) * int(local_v.element_size())
        )
        with self._lock:
            cached = self._spec_shadow_pool.get(pid)
            if cached is not None:
                cp, cm, cv = cached
                if (
                    cp.shape == local_p.shape
                    and cp.dtype is local_p.dtype
                    and cm.shape == local_m.shape
                    and cm.dtype is local_m.dtype
                    and cv.shape == local_v.shape
                    and cv.dtype is local_v.dtype
                    and cp.data_ptr() != local_p.data_ptr()
                    and cm.data_ptr() != local_m.data_ptr()
                    and cv.data_ptr() != local_v.data_ptr()
                ):
                    return cached, True
                old_b = (
                    int(cp.numel()) * int(cp.element_size())
                    + int(cm.numel()) * int(cm.element_size())
                    + int(cv.numel()) * int(cv.element_size())
                )
                self._spec_shadow_pool.pop(pid, None)
                self._spec_shadow_allocated_bytes = max(
                    0, self._spec_shadow_allocated_bytes - old_b
                )

            if pid in self._spec_shadow_reserved_bytes:
                prev_b = self._spec_shadow_reserved_bytes[pid]
                if prev_b == needed_bytes:
                    return None, True
                self._release_speculative_reservation_locked(pid)

            budget = self._get_speculative_budget_bytes_locked()
            if needed_bytes <= 0 or (self._spec_shadow_allocated_bytes + needed_bytes) > budget:
                return None, False
            self._spec_shadow_allocated_bytes += needed_bytes
            self._spec_shadow_reserved_bytes[pid] = needed_bytes
            return None, True

    def _materialize_speculative_shadow_buffers(
        self,
        pid: int,
        local_p: torch.Tensor,
        local_m: torch.Tensor,
        local_v: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor] | None:
        """Lazily allocate NUMA-local pageable THP shadow buffers on the background worker thread."""
        with self._lock:
            cached = self._spec_shadow_pool.get(pid)
            if cached is not None:
                cp, cm, cv = cached
                if (
                    cp.shape == local_p.shape
                    and cp.dtype is local_p.dtype
                    and cm.shape == local_m.shape
                    and cm.dtype is local_m.dtype
                    and cv.shape == local_v.shape
                    and cv.dtype is local_v.dtype
                    and cp.data_ptr() != local_p.data_ptr()
                    and cm.data_ptr() != local_m.data_ptr()
                    and cv.data_ptr() != local_v.data_ptr()
                ):
                    return cached
            if pid not in self._spec_shadow_reserved_bytes:
                return None

        try:
            _ensure_current_thread_numa_pinned()
            p_out = torch.empty(local_p.shape, dtype=local_p.dtype, device="cpu", pin_memory=False)
            m_out = torch.empty(local_m.shape, dtype=local_m.dtype, device="cpu", pin_memory=False)
            v_out = torch.empty(local_v.shape, dtype=local_v.dtype, device="cpu", pin_memory=False)
            _madvise_hugepage(p_out)
            _madvise_hugepage(m_out)
            _madvise_hugepage(v_out)
        except BaseException:
            with self._lock:
                self._release_speculative_reservation_locked(pid)
            return None

        slot = (p_out, m_out, v_out)
        with self._lock:
            self._spec_shadow_reserved_bytes.pop(pid, None)
            self._spec_shadow_pool[pid] = slot
        return slot

    def _commit_speculative_swap_unlocked(
        self,
        job: _SpeculativeParamJob,
        *,
        step_tensors: list[torch.Tensor] | None = None,
    ) -> tuple[int, tuple[torch.Tensor, torch.Tensor, torch.Tensor]]:
        """O(1) pointer swap committing one verified speculative output without acquiring ``self._lock``."""
        param = job.param
        fp = job.fsdp_param
        st = job.leaf_opt.state[param]

        if isinstance(param, DTensor):
            old_p = job.local_p_in
            param._local_tensor = job.p_out
            if fp is not None and hasattr(fp, "_sharded_param_data"):
                fp._sharded_param_data = job.p_out.view(-1)
        else:
            # Capture a zero-copy Tensor view over the old storage BEFORE replacing param.data
            # so ping-pong recycling never aliases the live nn.Parameter wrapper.
            old_p = torch.empty((), dtype=job.local_p_in.dtype, device="cpu").set_(
                job.local_p_in.untyped_storage(),
                int(job.local_p_in.storage_offset()),
                tuple(int(d) for d in job.local_p_in.shape),
                tuple(int(s) for s in job.local_p_in.stride()),
            )
            param.data = job.p_out
            if fp is not None and hasattr(fp, "_sharded_param_data"):
                fp._sharded_param_data = job.p_out.view(-1)

        exp_avg = st["exp_avg"]
        if isinstance(exp_avg, DTensor):
            exp_avg._local_tensor = job.m_out
        else:
            st["exp_avg"] = job.m_out

        exp_avg_sq = st["exp_avg_sq"]
        if isinstance(exp_avg_sq, DTensor):
            exp_avg_sq._local_tensor = job.v_out
        else:
            st["exp_avg_sq"] = job.v_out

        if step_tensors is not None:
            step_tensors.append(st["step"])
        else:
            torch._foreach_add_([st["step"]], 1)
        job.fp8_hook.commit_cpu_fp8_writeback(job.p_out)
        return job.pid, (old_p, job.local_m_in, job.local_v_in)

    def _commit_speculative_swap(self, job: _SpeculativeParamJob) -> None:
        """O(1) pointer swap committing verified unclipped speculative outputs into model & state."""
        pid, recycled_slot = self._commit_speculative_swap_unlocked(job)
        # Return old (p_in, m_in, v_in) as next step's ping-pong shadow buffers (0 alloc/munmap).
        with self._lock:
            if pid in self._spec_shadow_pool:
                self._spec_shadow_pool[pid] = recycled_slot

    def prepare_speculative_backward_specs(
        self,
        param_grad_items: Sequence[tuple[torch.Tensor, torch.Tensor, tuple[Any, ...]]],
        *,
        tracker: _FsdpForwardOrderTracker | None = None,
    ) -> tuple[Callable[[], None], Callable[[], None]] | None:
        """Prepare out-of-place speculative backward CPU AdamW jobs (0-ULP exact global clip).

        Never detaches ``param.grad`` and never mutates original ``(p, m, v, step)`` so
        ``clip_grad_norm_`` reads cached L2 sum-of-squares untouched and clipped/non-finite
        steps abort in <1 ms with 100% untouched weights and optimizer states.
        """
        if (
            not param_grad_items
            or not self.enabled
            or not _FSDP2_FORWARD_HOOKS_INSTALLED
            or _get_avx512_cpu_offload_lib() is None
        ):
            return None
        parent_opt = self._optimizer_ref()
        if parent_opt is None or _has_optimizer_step_hooks(parent_opt):
            return None

        fwd_tracker = _get_fsdp_forward_tracker() if tracker is None else tracker
        param_index = self._refresh_bwd_param_index()
        if not param_index:
            return None

        with self._lock:
            spec_thr_override = self._spec_threads_override
            step_epoch = self._step_epoch
        if spec_thr_override is not None:
            avx_thr = max(1, int(spec_thr_override))
        elif self._num_threads is not None:
            avx_thr = max(1, int(self._num_threads))
        else:
            avx_thr = _optimal_speculative_avx512_threads()
        fallback_rank = 1 << 30

        prepared: list[tuple[int, _SpeculativeParamJob]] = []

        for param, grad_tensor, pre_events in param_grad_items:
            pid = id(param)
            owner = param_index.get(pid)
            if owner is None:
                continue
            with self._lock:
                if pid in self._spec_jobs or pid in self._bwd_stepped_param_ids:
                    continue
            leaf_opt, pg = owner
            if (
                _has_optimizer_step_hooks(leaf_opt)
                or getattr(leaf_opt, "grad_scale", None) is not None
                or getattr(leaf_opt, "found_inf", None) is not None
                or bool(pg.get("amsgrad", False))
            ):
                continue
            if bool(getattr(param, "_post_accumulate_grad_hooks", None)):
                continue
            elig = _is_cpu_fused_param_and_grad_eligible(pg, param, grad_tensor)
            if elig is None:
                continue
            local_p, local_g = elig
            if (
                local_p.dtype is not torch.float32
                or local_p.ndim not in (2, 3)
                or not local_p.is_contiguous()
                or not local_g.is_contiguous()
                or local_g.dtype not in (torch.bfloat16, torch.float32)
                or int(local_p.numel()) == 0
            ):
                continue

            fp8_hk = _get_cpu_fp8_writeback_hook(param)
            if fp8_hk is None or not getattr(fp8_hk, "cpu_fp8_cache", False):
                continue

            group = fwd_tracker.get_param_group(param)
            if (
                group is None
                or not getattr(group, "reshard_after_backward", True)
                or getattr(group, "_bwd_overlap_skip_in_pb", False)
            ):
                continue
            mods = getattr(group, "modules", None)
            if mods is not None and len(mods) > 1:
                continue
            pfi = getattr(group, "_post_forward_indices", None)
            if pfi is not None and len(pfi) > 1:
                continue

            fp = _find_fsdp_param_for_sharded_tensor(group, param)
            if fp is not None:
                if not getattr(fp, "offload_to_cpu", False):
                    continue
                padded_sz = tuple(
                    int(d) for d in getattr(fp, "padded_sharded_param_size", local_p.shape)
                )
                if padded_sz != tuple(local_p.shape):
                    continue
                sharded_flat = getattr(fp, "_sharded_param_data", None)
                if isinstance(sharded_flat, torch.Tensor):
                    if (
                        int(sharded_flat.numel()) != int(local_p.numel())
                        or sharded_flat.untyped_storage().data_ptr()
                        != local_p.untyped_storage().data_ptr()
                    ):
                        continue

            # Require already-initialized BF16 (m, v) states (Step 1 naturally skips speculation
            # and initializes states cleanly through normal forward-pipelined submit_step).
            st = leaf_opt.state.get(param)
            if not st or "exp_avg" not in st or "exp_avg_sq" not in st or "step" not in st:
                continue
            local_m = _unwrap_local_tensor(st["exp_avg"])
            local_v = _unwrap_local_tensor(st["exp_avg_sq"])
            if (
                local_m.device.type != "cpu"
                or local_v.device.type != "cpu"
                or local_m.dtype is not torch.bfloat16
                or local_v.dtype is not torch.bfloat16
                or not local_m.is_contiguous()
                or not local_v.is_contiguous()
                or local_m.shape != local_p.shape
                or local_v.shape != local_p.shape
            ):
                continue

            step_t = st["step"]
            step_num = int(round(float(step_t.item())))
            if step_num <= 0:
                continue

            shadow, accepted = self._reserve_speculative_shadow_slot(
                pid, local_p, local_m, local_v
            )
            if not accepted:
                continue
            p_out, m_out, v_out = shadow if shadow is not None else (None, None, None)

            pg_hparams = _snapshot_param_group_hyperparams(pg)
            fwd_rank = fwd_tracker.get_group_order_rank(group)
            rank_key = fallback_rank if fwd_rank is None else int(fwd_rank)
            job = _SpeculativeParamJob(
                pid=pid,
                gid=id(group),
                group=group,
                fsdp_param=fp,
                leaf_opt=leaf_opt,
                pg=pg,
                param=param,
                local_p_in=local_p,
                local_m_in=local_m,
                local_v_in=local_v,
                p_out=p_out,
                m_out=m_out,
                v_out=v_out,
                grad_ref=grad_tensor,
                local_g=local_g,
                fp8_hook=fp8_hk,
                hparams=pg_hparams,
                step_num_next=step_num + 1,
                avx512_threads=avx_thr,
                pre_events=tuple(pre_events),
            )
            with self._lock:
                if pid in self._spec_jobs:
                    self._release_speculative_reservation_locked(pid)
                    continue
                self._spec_jobs[pid] = job
                self._spec_pre_writeback_seqs.setdefault(
                    id(fp8_hk),
                    (pid, int(getattr(fp8_hk, "_cpu_writeback_seq", -1))),
                )
            fp8_hk.mark_cpu_writeback_pending()
            prepared.append((rank_key, job))

        if not prepared:
            return None

        finalized = [False]

        def _abort_from(start_idx: int = 0) -> None:
            for _rk, job in prepared[start_idx:]:
                with self._lock:
                    job.cancel_flag.value = 1
                    job.state = "aborted"
                    self._spec_jobs.pop(job.pid, None)
                    self._spec_pre_writeback_seqs.pop(id(job.fp8_hook), None)
                    self._release_speculative_reservation_locked(job.pid)
                    self._spec_aborted_params += 1
                self._abort_spec_job_fp8_once(job)
                job.done_event.set()
                job.commit_event.set()

        def _on_abort() -> None:
            with self._lock:
                if finalized[0]:
                    return
                finalized[0] = True
            _abort_from(0)

        def _on_commit() -> None:
            with self._lock:
                if finalized[0]:
                    return
                finalized[0] = True
            enqueued = 0
            try:
                self._ensure_worker_started()
                for rank_key, job in prepared:
                    with self._lock:
                        if job.state != "prepared" or job.cancel_flag.value != 0:
                            job.state = "aborted"
                            self._release_speculative_reservation_locked(job.pid)
                            job.done_event.set()
                            job.commit_event.set()
                            enqueued += 1
                            continue
                        job.state = "queued"
                        seq_id = self._next_seq_locked()
                        self._spec_enqueued_params += 1
                    self._queue.put((step_epoch, rank_key, seq_id, job))
                    enqueued += 1
            except BaseException:
                _abort_from(enqueued)
                raise

        return _on_commit, _on_abort

    def abort_speculative_jobs(self, *, invalidate_fp8: bool = True) -> int:
        """Cooperatively cancel all uncommitted speculative jobs (<1 ms) and leave p/m/v untouched."""
        running_events: list[threading.Event] = []
        aborted_jobs: list[_SpeculativeParamJob] = []
        with self._lock:
            if not self._spec_jobs:
                self._spec_pre_writeback_seqs.clear()
                return 0
            jobs = list(self._spec_jobs.values())
            self._spec_jobs.clear()
            self._spec_pre_writeback_seqs.clear()
            for job in jobs:
                job.cancel_flag.value = 1
                if job.state == "running":
                    running_events.append(job.done_event)
                    aborted_jobs.append(job)
                elif job.state in ("prepared", "queued", "ready"):
                    job.state = "aborted"
                    self._release_speculative_reservation_locked(job.pid)
                    aborted_jobs.append(job)
                    self._spec_aborted_params += 1

        for ev in running_events:
            ev.wait()

        if invalidate_fp8:
            for job in aborted_jobs:
                self._abort_spec_job_fp8_once(job)
        else:
            with self._lock:
                for job in aborted_jobs:
                    job.fp8_finalized = True
        for job in aborted_jobs:
            job.done_event.set()
            job.commit_event.set()
        return len(aborted_jobs)

    def _execute_speculative_job(
        self,
        job: _SpeculativeParamJob,
        tracker: _FsdpForwardOrderTracker,
    ) -> None:
        with self._lock:
            if self._error is not None or job.state != "queued" or job.cancel_flag.value != 0:
                was_auto_commit = bool(job.auto_commit)
                if was_auto_commit and self._error is None:
                    self._error = RuntimeError(
                        f"Speculative auto-committed CPU AdamW job skipped before execution "
                        f"(pid={job.pid}, state={job.state!r}, cancel={job.cancel_flag.value})"
                    )
                job.state = "aborted"
                was_grad_owned = job.grad_owned
                job.grad_owned = False
                self._committed_pending_events.discard(job.commit_event)
                skip = True
            else:
                job.state = "running"
                was_auto_commit = False
                was_grad_owned = False
                skip = False

        if skip:
            with self._lock:
                self._release_speculative_reservation_locked(job.pid)
            if was_auto_commit:
                tracker.record_executor_error(self)
            self._abort_spec_job_fp8_once(job)
            if was_grad_owned and not _release_persistent_bf16_grad_slot(job.grad_ref):
                self._reaper_queue.put((job.grad_ref,))
            job.done_event.set()
            job.commit_event.set()
            tracker.clear_pending_event(job.gid, job.commit_event)
            return

        do_commit_now = False
        do_abort_cleanup = False
        record_auto_commit_err = False
        was_grad_owned = False
        try:
            for ev in job.pre_events:
                if ev is not None:
                    ev.synchronize()
            job.pre_events = ()
            with self._lock:
                hook = self._on_unit_start_hook
            if hook is not None:
                hook(job.gid)

            if (
                job.cancel_flag.value == 0
                and (job.p_out is None or job.m_out is None or job.v_out is None)
            ):
                mat = self._materialize_speculative_shadow_buffers(
                    job.pid, job.local_p_in, job.local_m_in, job.local_v_in
                )
                if mat is not None:
                    job.p_out, job.m_out, job.v_out = mat

            lib = _get_avx512_cpu_offload_lib()
            targets = (
                job.fp8_hook.prepare_cpu_fp8_writeback(job.local_p_in)
                if (
                    lib is not None
                    and job.cancel_flag.value == 0
                    and job.p_out is not None
                    and job.m_out is not None
                    and job.v_out is not None
                )
                else None
            )
            rc = 1
            if targets is not None and lib is not None:
                cpu_q, cpu_tw = targets
                lr_val, beta1, beta2, wd, eps, _amsgrad, maximize = job.hparams
                lr_f = float(lr_val.item()) if isinstance(lr_val, torch.Tensor) else float(lr_val)
                bc1_inv = float(1.0 / (1.0 - (beta1 ** job.step_num_next)))
                bc2_inv_sqrt = float((1.0 / (1.0 - (beta2 ** job.step_num_next))) ** 0.5)
                seed = ((job.step_num_next * 0x9E3779B9) ^ 0x85EBCA6B) & 0xFFFFFFFF
                g_is_bf16 = 1 if job.local_g.dtype is torch.bfloat16 else 0
                b_dim = 1 if job.local_p_in.ndim == 2 else int(job.local_p_in.shape[0])
                n_dim = int(job.local_p_in.shape[-2])
                k_dim = int(job.local_p_in.shape[-1])
                rc = int(
                    lib.adamw_f32p_bf16mv_sr_fp8_quant_oop(
                        job.local_p_in.data_ptr(),
                        job.p_out.data_ptr(),
                        job.local_g.data_ptr(),
                        job.local_m_in.data_ptr(),
                        job.m_out.data_ptr(),
                        job.local_v_in.data_ptr(),
                        job.v_out.data_ptr(),
                        cpu_q.data_ptr(),
                        cpu_tw.data_ptr(),
                        b_dim,
                        n_dim,
                        k_dim,
                        g_is_bf16,
                        lr_f,
                        float(beta1),
                        float(beta2),
                        float(wd),
                        float(eps),
                        bc1_inv,
                        bc2_inv_sqrt,
                        1.0,
                        1 if maximize else 0,
                        seed,
                        int(job.avx512_threads),
                        ctypes.addressof(job.cancel_flag),
                    )
                )

            with self._lock:
                if rc == 0 and job.state == "running" and job.cancel_flag.value == 0:
                    if job.auto_commit:
                        job.state = "committing"
                        job.fp8_finalized = True
                        do_commit_now = True
                    else:
                        job.state = "ready"
                        self._spec_completed_params += 1
                        job.done_event.set()
                else:
                    if job.auto_commit:
                        if self._error is None:
                            self._error = RuntimeError(
                                f"Speculative auto-committed CPU AdamW failed "
                                f"(pid={job.pid}, rc={rc}, cancel={job.cancel_flag.value}, "
                                f"has_shadow={job.p_out is not None}, has_fp8_targets={targets is not None})"
                            )
                        record_auto_commit_err = True
                    job.state = "aborted"
                    was_grad_owned = job.grad_owned
                    job.grad_owned = False
                    self._spec_aborted_params += 1
                    self._committed_pending_events.discard(job.commit_event)
                    do_abort_cleanup = True
        except BaseException as exc:
            with self._lock:
                if self._error is None:
                    self._error = exc
                job.state = "aborted"
                was_grad_owned = job.grad_owned
                job.grad_owned = False
                self._committed_pending_events.discard(job.commit_event)
            tracker.record_executor_error(self)
            do_abort_cleanup = True

        if do_commit_now:
            try:
                self._commit_speculative_swap(job)
            except BaseException as exc:
                with self._lock:
                    if self._error is None:
                        self._error = exc
                    job.state = "aborted"
                    self._committed_pending_events.discard(job.commit_event)
                tracker.record_executor_error(self)
                job.fp8_hook.abort_cpu_fp8_writeback()
            else:
                with self._lock:
                    job.state = "committed"
                    job.grad_owned = False
                    self._spec_completed_params += 1
                    self._spec_committed_params += 1
                    self._committed_pending_events.discard(job.commit_event)
            finally:
                if not _release_persistent_bf16_grad_slot(job.grad_ref):
                    self._reaper_queue.put((job.grad_ref,))
                job.done_event.set()
                job.commit_event.set()
                tracker.clear_pending_event(job.gid, job.commit_event)
        elif do_abort_cleanup:
            with self._lock:
                self._release_speculative_reservation_locked(job.pid)
            if record_auto_commit_err:
                tracker.record_executor_error(self)
            self._abort_spec_job_fp8_once(job)
            if was_grad_owned and not _release_persistent_bf16_grad_slot(job.grad_ref):
                self._reaper_queue.put((job.grad_ref,))
            job.done_event.set()
            job.commit_event.set()
            tracker.clear_pending_event(job.gid, job.commit_event)

    def _next_seq_locked(self) -> int:
        seq = self._seq_counter
        self._seq_counter += 1
        return seq

    def _refresh_bwd_param_index(self) -> dict[int, tuple[torch.optim.AdamW, dict[str, Any]]]:
        opt = self._optimizer_ref()
        if opt is None:
            return {}
        sig_parts: list[int] = []
        leaves = _iter_leaf_adamw_optimizers(opt)
        for leaf in leaves:
            sig_parts.append(id(leaf))
            sig_parts.append(len(leaf.param_groups))
            for pg in leaf.param_groups:
                sig_parts.append(id(pg))
                sig_parts.append(len(pg.get("params") or ()))
        sig = tuple(sig_parts)
        with self._lock:
            if self._bwd_param_index is not None and self._bwd_param_index_sig == sig:
                return self._bwd_param_index
            index: dict[int, tuple[torch.optim.AdamW, dict[str, Any]]] = {}
            for leaf in leaves:
                for pg in leaf.param_groups:
                    if (
                        pg.get("fused") is not True
                        or pg.get("decoupled_weight_decay", True) is not True
                        or pg.get("differentiable", False)
                        or pg.get("capturable", False)
                    ):
                        continue
                    for p in pg.get("params") or ():
                        if isinstance(p, torch.Tensor) and p.device.type == "cpu":
                            index[id(p)] = (leaf, pg)
            self._bwd_param_index = index
            self._bwd_param_index_sig = sig
            return index

    def owns_bwd_param(self, param: torch.Tensor) -> bool:
        return id(param) in self._refresh_bwd_param_index()

    def reset_backward_step_state(
        self,
        *,
        leaf_optimizers: Sequence[Any] | None = None,
    ) -> None:
        if leaf_optimizers is None:
            with self._lock:
                self._bwd_stepped_param_ids.clear()
                self._bwd_pg_hparams_cache.clear()
                self._bwd_pre_writeback_seqs.clear()
                self._bwd_active_in_step = False
            _refresh_global_bwd_stepped_flag()
            return

        leaf_pids: set[int] = set()
        leaf_pg_ids: set[int] = set()
        for leaf in leaf_optimizers:
            if not isinstance(leaf, torch.optim.AdamW):
                continue
            for pg in leaf.param_groups:
                leaf_pg_ids.add(id(pg))
                for p in pg.get("params") or ():
                    if isinstance(p, torch.Tensor):
                        leaf_pids.add(id(p))
        with self._lock:
            self._bwd_stepped_param_ids.difference_update(leaf_pids)
            for pg_id in leaf_pg_ids:
                self._bwd_pg_hparams_cache.pop(pg_id, None)
            stale_hids = [
                hid for hid, (pid, _seq) in self._bwd_pre_writeback_seqs.items() if pid in leaf_pids
            ]
            for hid in stale_hids:
                self._bwd_pre_writeback_seqs.pop(hid, None)
            if not self._bwd_stepped_param_ids:
                self._bwd_active_in_step = False
        _refresh_global_bwd_stepped_flag()

    def prepare_backward_param_specs(
        self,
        param_grad_items: Sequence[tuple[torch.Tensor, torch.Tensor, tuple[Any, ...]]],
        *,
        tracker: _FsdpForwardOrderTracker | None = None,
    ) -> tuple[Callable[[], None], Callable[[], None]] | None:
        """Prepare & detach eligible single-microbatch params for backward-overlapped CPU AdamW.

        Must be called on the main thread inside FSDP2 post-reduce / post-backward
        ONLY for fresh MB1 gradients (never during MB2+ accumulation or active
        ``deferred_cpu_grad_clip``). Registers per-group completion events and CPU
        FP8 writeback pending flags synchronously on the main thread, returning
        ``(on_commit, on_abort)`` for the D2H offloader worker (or caller).
        """
        if (
            not param_grad_items
            or not self.enabled
            or not _FSDP2_FORWARD_HOOKS_INSTALLED
            or _has_any_active_deferred_clip_scope()
        ):
            return None
        parent_opt = self._optimizer_ref()
        if parent_opt is None or _has_optimizer_step_hooks(parent_opt):
            return None

        fwd_tracker = _get_fsdp_forward_tracker() if tracker is None else tracker
        param_index = self._refresh_bwd_param_index()
        if not param_index:
            return None

        units_by_gid: dict[
            int, tuple[Any, list[_ForwardAdamWParamSpec], list[Any]]
        ] = {}

        for param, grad_tensor, pre_events in param_grad_items:
            pid = id(param)
            owner = param_index.get(pid)
            if owner is None:
                continue
            with self._lock:
                already_stepped = pid in self._bwd_stepped_param_ids
            if already_stepped:
                raise RuntimeError(
                    "Parameter already received a backward-overlapped CPU AdamW update in "
                    "the current step; backward_overlapped_cpu_adamw requires grad_accum == 1 "
                    "and single-use parameters."
                )
            leaf_opt, pg = owner
            if (
                _has_optimizer_step_hooks(leaf_opt)
                or getattr(leaf_opt, "grad_scale", None) is not None
                or getattr(leaf_opt, "found_inf", None) is not None
            ):
                continue
            if bool(getattr(param, "_post_accumulate_grad_hooks", None)):
                continue
            elig = _is_cpu_fused_param_and_grad_eligible(pg, param, grad_tensor)
            if elig is None:
                continue
            local_p, local_g = elig
            group = fwd_tracker.get_param_group(param)
            if (
                group is None
                or not getattr(group, "reshard_after_backward", True)
                or getattr(group, "_bwd_overlap_skip_in_pb", False)
            ):
                continue
            mods = getattr(group, "modules", None)
            if mods is not None and len(mods) > 1:
                continue
            pfi = getattr(group, "_post_forward_indices", None)
            if pfi is not None and len(pfi) > 1:
                continue

            pg_id = id(pg)
            with self._lock:
                pg_hparams = self._bwd_pg_hparams_cache.get(pg_id)
                if pg_hparams is None:
                    pg_hparams = _snapshot_param_group_hyperparams(pg)
                    self._bwd_pg_hparams_cache[pg_id] = pg_hparams

            gid = id(group)
            unit = units_by_gid.get(gid)
            if unit is None:
                unit = (group, [], [])
                units_by_gid[gid] = unit
            unit[1].append(
                (
                    leaf_opt,
                    pg,
                    param,
                    local_p,
                    grad_tensor,
                    local_g,
                    pg_hparams[0],
                    pg_hparams[1],
                    pg_hparams[2],
                    pg_hparams[3],
                    pg_hparams[4],
                    pg_hparams[5],
                    pg_hparams[6],
                    None,
                )
            )
            if pre_events:
                unit[2].extend(pre_events)

        if not units_by_gid:
            return None

        avx512_threads = (
            _optimal_avx512_pipelined_threads()
            if self._num_threads is None
            else max(1, int(self._num_threads))
        )
        target_threads = (
            min(optimal_pipelined_cpu_adamw_threads(), avx512_threads)
            if self._num_threads is None
            else max(1, int(self._num_threads))
        )
        fallback_rank = 1 << 30
        with self._lock:
            step_epoch = self._step_epoch

        pending_reg: list[tuple[Any, threading.Event]] = []
        prepared_jobs: list[
            tuple[
                int,
                threading.Event,
                int,
                int,
                int,
                tuple[_ForwardAdamWParamSpec, ...],
                tuple[Any, ...],
            ]
        ] = []
        stepped_pids: list[int] = []

        for gid, (group, specs, pre_evs) in units_by_gid.items():
            ev = threading.Event()
            pending_reg.append((group, ev))
            fwd_rank = fwd_tracker.get_group_order_rank(group)
            rank_key = fallback_rank if fwd_rank is None else int(fwd_rank)
            for spec in specs:
                p = spec[2]
                p.grad = None
                pid = id(p)
                stepped_pids.append(pid)
                fp8_hk = _get_cpu_fp8_writeback_hook(p)
                if fp8_hk is not None:
                    with self._lock:
                        self._bwd_pre_writeback_seqs.setdefault(
                            id(fp8_hk),
                            (pid, int(getattr(fp8_hk, "_cpu_writeback_seq", -1))),
                        )
                    fp8_hk.mark_cpu_writeback_pending()
            prepared_jobs.append(
                (gid, ev, rank_key, target_threads, avx512_threads, tuple(specs), tuple(pre_evs))
            )

        with self._lock:
            self._bwd_stepped_param_ids.update(stepped_pids)
            self._bwd_active_in_step = True
        _set_global_bwd_stepped_flag_true()
        fwd_tracker.register_pending_groups(pending_reg, self)

        finalized = [False]

        def _abort_prepared(start_idx: int = 0) -> None:
            abort_hids: list[int] = []
            abort_pids: list[int] = []
            for gid, ev, _rk, _t, _at, specs, _pevs in prepared_jobs[start_idx:]:
                for spec in specs:
                    p = spec[2]
                    abort_pids.append(id(p))
                    fp8_hk = _get_cpu_fp8_writeback_hook(p)
                    if fp8_hk is not None:
                        fp8_hk.abort_cpu_fp8_writeback()
                        abort_hids.append(id(fp8_hk))
                    _release_persistent_bf16_grad_slot(spec[4])
                ev.set()
                fwd_tracker.clear_pending_event(gid, ev)
            with self._lock:
                for hid in abort_hids:
                    self._bwd_pre_writeback_seqs.pop(hid, None)
                for pid in abort_pids:
                    self._bwd_stepped_param_ids.discard(pid)
                if not self._bwd_stepped_param_ids:
                    self._bwd_active_in_step = False
            _refresh_global_bwd_stepped_flag()

        def _on_abort() -> None:
            with self._lock:
                if finalized[0]:
                    return
                finalized[0] = True
            _abort_prepared(0)

        def _on_commit() -> None:
            with self._lock:
                if finalized[0]:
                    return
                finalized[0] = True
            enqueued_jobs = 0
            enq_params = 0
            try:
                self._ensure_worker_started()
                for gid, ev, rank_key, t_thr, avx_thr, specs, pre_evs in prepared_jobs:
                    with self._lock:
                        seq_id = self._next_seq_locked()
                    payload = (gid, ev, t_thr, avx_thr, specs, pre_evs, True)
                    self._queue.put((step_epoch, rank_key, seq_id, payload))
                    enqueued_jobs += 1
                    enq_params += len(specs)
                with self._lock:
                    self._enqueued_units += enqueued_jobs
                    self._bwd_overlapped_enqueued_units += enqueued_jobs
                    self._bwd_overlapped_enqueued_params += enq_params
            except BaseException:
                if enqueued_jobs > 0:
                    with self._lock:
                        self._enqueued_units += enqueued_jobs
                        self._bwd_overlapped_enqueued_units += enqueued_jobs
                        self._bwd_overlapped_enqueued_params += enq_params
                _abort_prepared(enqueued_jobs)
                raise

        return _on_commit, _on_abort

    def _ensure_worker_started(self) -> None:
        with self._lock:
            if self._reaper is None or not self._reaper.is_alive():
                reaper = threading.Thread(
                    target=self._reaper_loop,
                    name="fsdp2-fwdpipe-grad-reaper",
                    daemon=True,
                )
                self._reaper = reaper
                reaper.start()
            if self._worker is not None and self._worker.is_alive():
                return
            worker = threading.Thread(
                target=self._worker_loop,
                name="fsdp2-fwdpipe-cpu-adamw",
                daemon=True,
            )
            self._worker = worker
            worker.start()

    def _reaper_loop(self) -> None:
        """Drop detached CPU grad tensors off the AdamW hot path so ``munmap()`` overlaps."""
        while True:
            obj = self._reaper_queue.get()
            if obj is _STOP_SENTINEL:
                obj = None
                self._reaper_queue.task_done()
                break
            obj = None
            self._reaper_queue.task_done()

    def _pop_error_locked(self) -> BaseException | None:
        err = self._error
        self._error = None
        return err

    def check_and_raise_error(self) -> None:
        with self._lock:
            has_err = self._error is not None
        if has_err:
            self._queue.join()
            _get_fsdp_forward_tracker().clear_pending_for_executor(self)
            with self._lock:
                err = self._pop_error_locked()
            if err is not None:
                raise err

    def _worker_loop(self) -> None:
        _apply_cached_numa_affinity_current_thread()
        tracker = _get_fsdp_forward_tracker()
        while True:
            item = self._queue.get()
            _p_epoch, _p_rank, _seq_id, payload = item
            item = None
            if payload is _STOP_SENTINEL:
                payload = None
                self._queue.task_done()
                break

            if isinstance(payload, _SpeculativeParamJob):
                spec_job = payload
                payload = None
                try:
                    self._execute_speculative_job(spec_job, tracker)
                finally:
                    self._queue.task_done()
                continue

            (
                group_id,
                done_event,
                target_threads,
                avx512_threads,
                param_specs,
                pre_events,
                is_bwd_overlapped,
            ) = payload
            payload = None
            try:
                with self._lock:
                    already_failed = self._error is not None
                    hook = self._on_unit_start_hook
                if not already_failed:
                    for ev in pre_events:
                        if ev is not None:
                            ev.synchronize()
                    pre_events = ()
                    if hook is not None:
                        hook(group_id)
                    with _scoped_cpu_threads(target_threads):
                        _run_fused_adamw_param_specs(
                            param_specs,
                            self._clip_scratch,
                            avx512_threads=avx512_threads,
                        )
                    with self._lock:
                        self._completed_units += 1
                        if is_bwd_overlapped:
                            self._bwd_overlapped_completed_units += 1
            except BaseException as exc:
                with self._lock:
                    if self._error is None:
                        self._error = exc
                tracker.record_executor_error(self)
            finally:
                pre_events = ()
                # Clear any still-pending CPU FP8 writeback flags (e.g. skipped after prior error)
                # and mark persistent THP CPU BF16 grad slots free (O(1) bool store, zero munmap)
                # BEFORE releasing Step t+1 pre_forward/unshard via done_event.set().
                non_persistent_grads = []
                if param_specs:
                    for spec in param_specs:
                        fp8_hk = _get_cpu_fp8_writeback_hook(spec[2])
                        if fp8_hk is not None and getattr(fp8_hk, "_cpu_writeback_pending", False):
                            fp8_hk.abort_cpu_fp8_writeback()
                        g_ref = spec[4]
                        if not _release_persistent_bf16_grad_slot(g_ref):
                            non_persistent_grads.append(g_ref)
                    param_specs = ()
                done_event.set()
                with self._lock:
                    self._committed_pending_events.discard(done_event)
                tracker.clear_pending_event(group_id, done_event)
                if non_persistent_grads:
                    self._reaper_queue.put(tuple(non_persistent_grads))
                    non_persistent_grads = []
                self._queue.task_done()

    def submit_step(
        self,
        leaf_optimizers: Sequence[Any],
        *,
        fallback_leaves: Sequence[Any] = (),
        tracker: _FsdpForwardOrderTracker | None = None,
    ) -> dict[str, int]:
        """Submit Step ``t`` in Forward Execution Order and step any non-eligible params sync."""
        self.check_and_raise_error()
        with self._lock:
            bwd_stepped_ids = set(self._bwd_stepped_param_ids)
            has_bwd_units = bool(self._bwd_active_in_step or bwd_stepped_ids)
            bwd_stepped_count = len(bwd_stepped_ids)
        if bwd_stepped_ids:
            for opt_leaf in (*leaf_optimizers, *fallback_leaves):
                if not isinstance(opt_leaf, torch.optim.AdamW):
                    continue
                for pg in opt_leaf.param_groups:
                    for p in pg.get("params") or ():
                        if (
                            isinstance(p, torch.Tensor)
                            and p.grad is not None
                            and id(p) in bwd_stepped_ids
                        ):
                            self.drain()
                            self.reset_backward_step_state(
                                leaf_optimizers=(*leaf_optimizers, *fallback_leaves)
                            )
                            raise RuntimeError(
                                "Parameter already received a backward-overlapped CPU AdamW "
                                "update in the current step and then accumulated a second "
                                "gradient before optimizer.step(); backward_overlapped_cpu_adamw "
                                "requires grad_accum == 1 and single-use parameters."
                            )
        if fallback_leaves:
            self.abort_speculative_jobs(invalidate_fp8=True)
            self.drain()
        elif not has_bwd_units:
            if self.has_speculative_jobs():
                self.drain_committed()
            else:
                self.drain()
        fwd_tracker = _get_fsdp_forward_tracker() if tracker is None else tracker

        with self._lock:
            spec_snapshot = dict(self._spec_jobs)
        has_spec_candidates = bool(spec_snapshot)
        spec_committed_count = 0
        spec_autocommit_count = 0

        # 1. Run fallback (hooked / non-AdamW / AMP-scaled) leaves synchronously first
        #    so no concurrent mutation of optimizer state or shared hooks can occur.
        for fb_opt in fallback_leaves:
            _materialize_active_deferred_clips_for_optimizer(fb_opt)
            _promote_mixed_cpu_grads_and_states_for_stock_step(fb_opt)
            orig_fn = _unwrap_original_step(fb_opt.step)
            with _scoped_cpu_threads():
                _preinit_cpu_adamw_states_with_hugepage(fb_opt, force_param_dtype=True)
                orig_fn()
            try:
                fb_opt._opt_called = True
            except Exception:
                pass

        # 2. Partition eligible leaf params into:
        #    - validated_spec_items: verified speculative jobs batched under 1 lock below
        #    - async_units_by_gid: tracked CPU-offloaded FSDPParamGroup params -> background worker
        #    - sync_clipped_specs: non-FSDP2 CPU fused params with deferred clip -> sync chunked
        #    - sync_fallback_leaves: leaves still holding un-pipelined params with .grad != None
        async_units_by_gid: dict[int, tuple[Any, int, list[_ForwardAdamWParamSpec]]] = {}
        sync_clipped_specs: list[_ForwardAdamWParamSpec] = []
        leaves_with_remaining_grads: list[torch.optim.AdamW] = []
        validated_spec_items: list[
            tuple[
                int,
                torch.optim.AdamW,
                dict[str, Any],
                torch.Tensor,
                torch.Tensor,
                torch.Tensor,
                torch.Tensor,
                tuple[float | torch.Tensor, float, float, float, float, bool, bool],
                _SpeculativeParamJob,
            ]
        ] = []
        enqueue_tiebreak = 0
        async_param_count = 0
        sync_clipped_count = 0

        def _enqueue_normal_param(
            leaf_opt_i: torch.optim.AdamW,
            pg_i: dict[str, Any],
            p_i: torch.Tensor,
            local_p_i: torch.Tensor,
            g_i: torch.Tensor,
            local_g_i: torch.Tensor,
            hparams_i: tuple[float | torch.Tensor, float, float, float, float, bool, bool],
            clip_coef_i: Any,
        ) -> None:
            nonlocal enqueue_tiebreak, async_param_count, sync_clipped_count
            group_i = fwd_tracker.get_param_group(p_i)
            spec_tuple: _ForwardAdamWParamSpec = (
                leaf_opt_i,
                pg_i,
                p_i,
                local_p_i,
                g_i,
                local_g_i,
                hparams_i[0],
                hparams_i[1],
                hparams_i[2],
                hparams_i[3],
                hparams_i[4],
                hparams_i[5],
                hparams_i[6],
                clip_coef_i,
            )
            if group_i is not None and getattr(group_i, "reshard_after_backward", True):
                p_i.grad = None
                gid_i = id(group_i)
                unit_i = async_units_by_gid.get(gid_i)
                if unit_i is None:
                    unit_i = (group_i, enqueue_tiebreak, [])
                    async_units_by_gid[gid_i] = unit_i
                    enqueue_tiebreak += 1
                unit_i[2].append(spec_tuple)
                async_param_count += 1
            else:
                p_i.grad = None
                sync_clipped_specs.append(spec_tuple)
                sync_clipped_count += 1

        for leaf_opt in leaf_optimizers:
            if not isinstance(leaf_opt, torch.optim.AdamW):
                continue
            leaf_has_remaining = False
            for pg in leaf_opt.param_groups:
                pg_hparams: tuple[
                    float | torch.Tensor, float, float, float, float, bool, bool
                ] | None = None
                for p in pg.get("params") or ():
                    if not isinstance(p, torch.Tensor):
                        continue
                    g = p.grad
                    if g is None:
                        continue
                    elig = _is_cpu_fused_param_and_grad_eligible(pg, p, g)
                    if elig is None:
                        leaf_has_remaining = True
                        continue
                    local_p, local_g = elig
                    if has_spec_candidates:
                        pid = id(p)
                        spec_job = spec_snapshot.get(pid)
                        if spec_job is not None:
                            if pg_hparams is None:
                                pg_hparams = _snapshot_param_group_hyperparams(pg)
                            clip_coef = _pop_active_deferred_clip_for_param(p)
                            st_cur = leaf_opt.state.get(p)
                            spec_valid = (
                                clip_coef is None
                                and spec_job.cancel_flag.value == 0
                                and spec_job.leaf_opt is leaf_opt
                                and spec_job.pg is pg
                                and _hparams_equal(pg_hparams, spec_job.hparams)
                                and local_p.data_ptr() == spec_job.local_p_in.data_ptr()
                                and local_g.data_ptr() == spec_job.local_g.data_ptr()
                                and st_cur is not None
                                and "exp_avg" in st_cur
                                and "exp_avg_sq" in st_cur
                                and "step" in st_cur
                                and _unwrap_local_tensor(st_cur["exp_avg"]).data_ptr()
                                == spec_job.local_m_in.data_ptr()
                                and _unwrap_local_tensor(st_cur["exp_avg_sq"]).data_ptr()
                                == spec_job.local_v_in.data_ptr()
                                and (int(round(float(st_cur["step"].item()))) + 1)
                                == spec_job.step_num_next
                            )
                            if spec_valid:
                                validated_spec_items.append(
                                    (
                                        pid,
                                        leaf_opt,
                                        pg,
                                        p,
                                        local_p,
                                        g,
                                        local_g,
                                        pg_hparams,
                                        spec_job,
                                    )
                                )
                                continue
                            # Clipped or hyperparams/state changed -> abort all speculative jobs
                            # immediately (<1 ms) and route any previously queued spec items plus
                            # this param cleanly onto the exact normal AdamW path.
                            self.abort_speculative_jobs(invalidate_fp8=True)
                            has_spec_candidates = False
                            spec_snapshot.clear()
                            for (
                                _vpid,
                                v_opt,
                                v_pg,
                                v_p,
                                v_lp,
                                v_g,
                                v_lg,
                                v_hp,
                                _vjob,
                            ) in validated_spec_items:
                                _enqueue_normal_param(v_opt, v_pg, v_p, v_lp, v_g, v_lg, v_hp, None)
                            validated_spec_items.clear()
                            _enqueue_normal_param(
                                leaf_opt, pg, p, local_p, g, local_g, pg_hparams, clip_coef
                            )
                            continue

                    group = fwd_tracker.get_param_group(p)
                    if group is not None and getattr(group, "reshard_after_backward", True):
                        if pg_hparams is None:
                            pg_hparams = _snapshot_param_group_hyperparams(pg)
                        clip_coef = _pop_active_deferred_clip_for_param(p)
                        # Detach grad ref for background worker and free p.grad immediately!
                        p.grad = None
                        gid = id(group)
                        unit = async_units_by_gid.get(gid)
                        if unit is None:
                            unit = (group, enqueue_tiebreak, [])
                            async_units_by_gid[gid] = unit
                            enqueue_tiebreak += 1
                        unit[2].append(
                            (
                                leaf_opt,
                                pg,
                                p,
                                local_p,
                                g,
                                local_g,
                                pg_hparams[0],
                                pg_hparams[1],
                                pg_hparams[2],
                                pg_hparams[3],
                                pg_hparams[4],
                                pg_hparams[5],
                                pg_hparams[6],
                                clip_coef,
                            )
                        )
                        async_param_count += 1
                    else:
                        clip_coef = _pop_active_deferred_clip_for_param(p)
                        if (
                            clip_coef is not None
                            or int(local_p.numel()) == 0
                            or _param_uses_mixed_cpu_adamw(leaf_opt, pg, p, local_p, local_g)
                        ):
                            if pg_hparams is None:
                                pg_hparams = _snapshot_param_group_hyperparams(pg)
                            p.grad = None
                            sync_clipped_specs.append(
                                (
                                    leaf_opt,
                                    pg,
                                    p,
                                    local_p,
                                    g,
                                    local_g,
                                    pg_hparams[0],
                                    pg_hparams[1],
                                    pg_hparams[2],
                                    pg_hparams[3],
                                    pg_hparams[4],
                                    pg_hparams[5],
                                    pg_hparams[6],
                                    clip_coef,
                                )
                            )
                            sync_clipped_count += 1
                        else:
                            leaf_has_remaining = True
            if leaf_has_remaining:
                leaves_with_remaining_grads.append(leaf_opt)

        # 2b. Batch-claim and commit all verified speculative jobs under ONE lock acquisition
        #     (cutting ~4x per-param lock acquisitions down to 2 total + 1 batched step increment).
        if validated_spec_items:
            ready_batch: list[tuple[torch.Tensor, torch.Tensor, _SpeculativeParamJob]] = []
            autocommit_groups: list[tuple[Any, threading.Event]] = []
            aborted_fallback: list[
                tuple[
                    torch.optim.AdamW,
                    dict[str, Any],
                    torch.Tensor,
                    torch.Tensor,
                    torch.Tensor,
                    torch.Tensor,
                    tuple[float | torch.Tensor, float, float, float, float, bool, bool],
                    _SpeculativeParamJob,
                ]
            ] = []
            with self._lock:
                for (
                    pid,
                    v_opt,
                    v_pg,
                    v_p,
                    v_lp,
                    v_g,
                    v_lg,
                    v_hp,
                    spec_job,
                ) in validated_spec_items:
                    if spec_job.state == "ready":
                        spec_job.state = "committing"
                        spec_job.fp8_finalized = True
                        self._spec_jobs.pop(pid, None)
                        ready_batch.append((v_p, v_g, spec_job))
                    elif spec_job.state in ("queued", "running"):
                        spec_job.auto_commit = True
                        spec_job.grad_owned = True
                        spec_job.grad_ref = v_g
                        v_p.grad = None
                        self._committed_pending_events.add(spec_job.commit_event)
                        autocommit_groups.append((spec_job.group, spec_job.commit_event))
                        self._spec_jobs.pop(pid, None)
                        spec_autocommit_count += 1
                    else:
                        self._spec_jobs.pop(pid, None)
                        aborted_fallback.append((v_opt, v_pg, v_p, v_lp, v_g, v_lg, v_hp, spec_job))

            if autocommit_groups:
                fwd_tracker.register_pending_groups(autocommit_groups, self)

            if ready_batch:
                step_tensors: list[torch.Tensor] = []
                recycled_slots: list[
                    tuple[int, tuple[torch.Tensor, torch.Tensor, torch.Tensor]]
                ] = []
                non_persistent_grads: list[torch.Tensor] = []
                for v_p, v_g, spec_job in ready_batch:
                    recycled_slots.append(
                        self._commit_speculative_swap_unlocked(
                            spec_job, step_tensors=step_tensors
                        )
                    )
                    v_p.grad = None
                    if not _release_persistent_bf16_grad_slot(v_g):
                        non_persistent_grads.append(v_g)
                if non_persistent_grads and self._reaper is not None and self._reaper.is_alive():
                    self._reaper_queue.put(tuple(non_persistent_grads))
                non_persistent_grads.clear()
                if step_tensors:
                    torch._foreach_add_(step_tensors, 1)
                with self._lock:
                    for r_pid, r_slot in recycled_slots:
                        if r_pid in self._spec_shadow_pool:
                            self._spec_shadow_pool[r_pid] = r_slot
                    for _, _, spec_job in ready_batch:
                        spec_job.state = "committed"
                    self._spec_committed_params += len(ready_batch)
                for _, _, spec_job in ready_batch:
                    spec_job.commit_event.set()
                spec_committed_count += len(ready_batch)

            for (
                v_opt,
                v_pg,
                v_p,
                v_lp,
                v_g,
                v_lg,
                v_hp,
                spec_job,
            ) in aborted_fallback:
                self._abort_spec_job_fp8_once(spec_job)
                _enqueue_normal_param(v_opt, v_pg, v_p, v_lp, v_g, v_lg, v_hp, None)

        # Clean up any orphaned uncommitted speculative jobs (e.g. param whose .grad was cleared).
        if has_spec_candidates:
            self.abort_speculative_jobs(invalidate_fp8=True)
        with self._lock:
            self._spec_pre_writeback_seqs.clear()

        # 3. Execute synchronous clipped / mixed-dtype CPU params and any remaining
        #    non-pipelined params synchronously BEFORE enqueueing async work.
        if has_bwd_units and (sync_clipped_specs or leaves_with_remaining_grads):
            # Drain in-flight backward units only if synchronous paths will touch leaf_opt.state.
            self.drain()

        if sync_clipped_specs:
            sync_avx_thr = (
                _optimal_avx512_pipelined_threads()
                if self._num_threads is None
                else max(1, int(self._num_threads))
            )
            with _SYNC_CLIP_SCRATCH_LOCK:
                with _scoped_cpu_threads():
                    try:
                        _run_fused_adamw_param_specs(
                            sync_clipped_specs,
                            _SYNC_CLIP_SCRATCH,
                            avx512_threads=sync_avx_thr,
                        )
                    finally:
                        for spec in sync_clipped_specs:
                            _release_persistent_bf16_grad_slot(spec[4])

        for leaf_opt in leaves_with_remaining_grads:
            _materialize_active_deferred_clips_for_optimizer(leaf_opt)
            _promote_mixed_cpu_grads_and_states_for_stock_step(leaf_opt, only_with_grad=True)
            orig_leaf_step = _unwrap_original_step(leaf_opt.step)
            with _scoped_cpu_threads():
                _preinit_cpu_adamw_states_with_hugepage(leaf_opt, force_param_dtype=True)
                orig_leaf_step()

        # Mark _opt_called on all participating leaves so PyTorch LRScheduler.step()
        # never emits a spurious "lr_scheduler.step() before optimizer.step()" warning.
        for leaf_opt in leaf_optimizers:
            try:
                leaf_opt._opt_called = True
            except Exception:
                pass

        # 4. Sort remaining FSDPParamGroup units into exact Forward Execution Order,
        #    register all completion Events BEFORE enqueueing (zero race with Step t+1 forward!),
        #    and dispatch onto the NUMA-pinned priority worker under the current step_epoch.
        with self._lock:
            step_epoch = self._step_epoch

        if async_units_by_gid:
            fallback_rank = 1 << 30
            ordered_units = sorted(
                async_units_by_gid.values(),
                key=lambda item: (
                    fwd_tracker.get_group_order_rank(item[0])
                    if fwd_tracker.get_group_order_rank(item[0]) is not None
                    else fallback_rank,
                    item[1],
                ),
            )
            self._ensure_worker_started()
            avx512_threads = (
                _optimal_avx512_pipelined_threads()
                if self._num_threads is None
                else max(1, int(self._num_threads))
            )
            target_threads = (
                min(optimal_pipelined_cpu_adamw_threads(), avx512_threads)
                if self._num_threads is None
                else max(1, int(self._num_threads))
            )
            pending_reg: list[tuple[Any, threading.Event]] = []
            jobs: list[
                tuple[int, int, threading.Event, int, int, tuple[_ForwardAdamWParamSpec, ...]]
            ] = []
            for group, _tb, specs in ordered_units:
                ev = threading.Event()
                pending_reg.append((group, ev))
                fwd_rank = fwd_tracker.get_group_order_rank(group)
                rank_key = fallback_rank if fwd_rank is None else int(fwd_rank)
                for spec in specs:
                    fp8_hk = _get_cpu_fp8_writeback_hook(spec[2])
                    if fp8_hk is not None:
                        fp8_hk.mark_cpu_writeback_pending()
                jobs.append((id(group), rank_key, ev, target_threads, avx512_threads, tuple(specs)))

            fwd_tracker.register_pending_groups(pending_reg, self)
            with self._lock:
                for _gid, _rk, ev, _t, _at, _specs in jobs:
                    self._committed_pending_events.add(ev)
            try:
                for gid, rank_key, ev, t_thr, avx_thr, specs in jobs:
                    with self._lock:
                        seq_id = self._next_seq_locked()
                    payload = (gid, ev, t_thr, avx_thr, specs, (), False)
                    self._queue.put((step_epoch, rank_key, seq_id, payload))
                with self._lock:
                    self._enqueued_units += len(jobs)
            except BaseException:
                for gid, _rk, ev, _t, _at, _specs in jobs:
                    for spec in _specs:
                        fp8_hk = _get_cpu_fp8_writeback_hook(spec[2])
                        if fp8_hk is not None:
                            fp8_hk.abort_cpu_fp8_writeback()
                        _release_persistent_bf16_grad_slot(spec[4])
                    ev.set()
                    with self._lock:
                        self._committed_pending_events.discard(ev)
                    fwd_tracker.clear_pending_event(gid, ev)
                raise

        if has_bwd_units:
            self.reset_backward_step_state(leaf_optimizers=(*leaf_optimizers, *fallback_leaves))
        with self._lock:
            self._step_epoch += 1

        return {
            "async_units": len(async_units_by_gid),
            "async_params": async_param_count,
            "sync_clipped_params": sync_clipped_count,
            "bwd_overlapped_params": bwd_stepped_count,
            "spec_committed_params": spec_committed_count,
            "spec_autocommit_params": spec_autocommit_count,
        }

    def drain_committed(self) -> None:
        """Block only until committed step units finish (leaving speculative jobs running)."""
        with self._lock:
            pending = list(self._committed_pending_events)
        for ev in pending:
            ev.wait()
        with self._lock:
            err = self._pop_error_locked()
        if err is not None:
            raise err

    def drain(self, *, committed_only: bool = False) -> None:
        """Block until queued forward-pipelined CPU AdamW units finish; re-raise any error.

        When ``committed_only=True``, waits only for committed step units (leaving
        in-flight speculative backward jobs overlapping with ``clip_grad_norm_``).
        """
        if committed_only:
            self.drain_committed()
            return
        self._queue.join()
        _get_fsdp_forward_tracker().clear_pending_for_executor(self)
        with self._lock:
            self._committed_pending_events.clear()
            err = self._pop_error_locked()
        if err is not None:
            raise err

    def release_idle_buffers(self) -> None:
        self.abort_speculative_jobs(invalidate_fp8=True)
        self.drain()
        self._reaper_queue.join()
        self._clip_scratch[0] = None
        with self._lock:
            self._detach_shadow_pool_hooks_and_clear_locked()

    def shutdown(self) -> None:
        worker: threading.Thread | None = None
        reaper: threading.Thread | None = None
        try:
            self.abort_speculative_jobs(invalidate_fp8=True)
            self.drain()
            if self._reaper is not None and self._reaper.is_alive():
                self._reaper_queue.join()
        finally:
            self.set_backward_overlap_enabled(False)
            self.reset_backward_step_state()
            with self._lock:
                self._detach_shadow_pool_hooks_and_clear_locked()
                self._enabled = False
                worker = self._worker
                self._worker = None
                reaper = self._reaper
                self._reaper = None
                stop_seq = self._next_seq_locked()
            if worker is not None and worker.is_alive():
                self._queue.put((1 << 62, 1 << 62, stop_seq, _STOP_SENTINEL))
                self._queue.join()
                worker.join(timeout=5.0)
            if reaper is not None and reaper.is_alive():
                self._reaper_queue.put(_STOP_SENTINEL)
                self._reaper_queue.join()
                reaper.join(timeout=5.0)
            self._clip_scratch[0] = None


# Use RLock so GC-triggered weakref.finalize -> executor.shutdown() on the same
# thread can never self-deadlock when pruning dead entries.
_FWD_EXEC_REG_LOCK = threading.RLock()
_FWD_EXECUTORS: list[weakref.ref[_ForwardPipelinedCpuAdamWExecutor]] = []
_FWD_EXEC_REG_PID: int | None = None


def _register_forward_executor(executor: _ForwardPipelinedCpuAdamWExecutor) -> None:
    global _FWD_EXEC_REG_PID
    pid = os.getpid()
    with _FWD_EXEC_REG_LOCK:
        if _FWD_EXEC_REG_PID != pid:
            _FWD_EXECUTORS.clear()
            _FWD_EXEC_REG_PID = pid
        alive: list[weakref.ref[_ForwardPipelinedCpuAdamWExecutor]] = []
        present = False
        for ref in _FWD_EXECUTORS:
            obj = ref()
            if obj is not None:
                alive.append(ref)
                if obj is executor:
                    present = True
        if not present:
            alive.append(weakref.ref(executor))
        _FWD_EXECUTORS[:] = alive


def _iter_registered_forward_executors() -> list[_ForwardPipelinedCpuAdamWExecutor]:
    pid = os.getpid()
    with _FWD_EXEC_REG_LOCK:
        if _FWD_EXEC_REG_PID != pid or not _FWD_EXECUTORS:
            return []
        result: list[_ForwardPipelinedCpuAdamWExecutor] = []
        alive: list[weakref.ref[_ForwardPipelinedCpuAdamWExecutor]] = []
        for ref in _FWD_EXECUTORS:
            obj = ref()
            if obj is not None:
                alive.append(ref)
                result.append(obj)
        if len(alive) != len(_FWD_EXECUTORS):
            _FWD_EXECUTORS[:] = alive
        return result


_BWD_OVERLAP_STATE_LOCK = threading.RLock()
_PERSISTENT_BWD_OVERLAP_EXECUTORS: list[weakref.ref[_ForwardPipelinedCpuAdamWExecutor]] = []
_PERSISTENT_BWD_OVERLAP_COUNT: int = 0
_ACTIVE_BWD_OVERLAP_SCOPES: list[_BackwardOverlappedCpuAdamWScope] = []
_ACTIVE_BWD_OVERLAP_SCOPE_COUNT: int = 0
_BWD_OVERLAP_SCOPE_PID: int | None = None
_HAS_PENDING_BWD_STEPPED_PARAMS: bool = False


def _update_persistent_bwd_overlap_registry(
    executor: _ForwardPipelinedCpuAdamWExecutor,
    *,
    enabled: bool,
) -> None:
    global _PERSISTENT_BWD_OVERLAP_COUNT
    with _BWD_OVERLAP_STATE_LOCK:
        alive: list[weakref.ref[_ForwardPipelinedCpuAdamWExecutor]] = []
        present = False
        for ref in _PERSISTENT_BWD_OVERLAP_EXECUTORS:
            obj = ref()
            if obj is None:
                continue
            if obj is executor:
                if enabled:
                    alive.append(ref)
                    present = True
                continue
            if obj.backward_overlap_enabled:
                alive.append(ref)
        if enabled and not present:
            alive.append(weakref.ref(executor))
        _PERSISTENT_BWD_OVERLAP_EXECUTORS[:] = alive
        _PERSISTENT_BWD_OVERLAP_COUNT = len(alive)


def _iter_persistent_bwd_overlap_executors() -> list[_ForwardPipelinedCpuAdamWExecutor]:
    global _PERSISTENT_BWD_OVERLAP_COUNT
    if _PERSISTENT_BWD_OVERLAP_COUNT <= 0:
        return []
    with _BWD_OVERLAP_STATE_LOCK:
        result: list[_ForwardPipelinedCpuAdamWExecutor] = []
        alive: list[weakref.ref[_ForwardPipelinedCpuAdamWExecutor]] = []
        for ref in _PERSISTENT_BWD_OVERLAP_EXECUTORS:
            obj = ref()
            if obj is not None and obj.backward_overlap_enabled:
                alive.append(ref)
                result.append(obj)
        if len(alive) != len(_PERSISTENT_BWD_OVERLAP_EXECUTORS):
            _PERSISTENT_BWD_OVERLAP_EXECUTORS[:] = alive
            _PERSISTENT_BWD_OVERLAP_COUNT = len(alive)
        return result


def _set_global_bwd_stepped_flag_true() -> None:
    global _HAS_PENDING_BWD_STEPPED_PARAMS
    _HAS_PENDING_BWD_STEPPED_PARAMS = True


def _refresh_global_bwd_stepped_flag() -> None:
    global _HAS_PENDING_BWD_STEPPED_PARAMS
    any_pending = any(ex.has_bwd_stepped_params() for ex in _iter_registered_forward_executors())
    _HAS_PENDING_BWD_STEPPED_PARAMS = any_pending


class _BackwardOverlappedCpuAdamWScope:
    """Process-scoped opt-in guard for backward-overlapped per-layer CPU ``AdamW``.

    Stored in a lock-protected process-wide scope stack (NOT ``threading.local``)
    because PyTorch's CUDA C++ autograd engine dispatches ``FSDPParamGroup.post_backward``
    and ``foreach_reduce`` hooks onto its dedicated CUDA device worker thread
    (whose ``threading.get_ident()`` differs from the calling Python main thread).
    Each scope matches strictly against its own ``executor`` (and parameter ownership),
    so distinct optimizers never interfere.
    """

    def __init__(
        self,
        optimizer: Any,
        executor: _ForwardPipelinedCpuAdamWExecutor | None,
        *,
        enabled: bool,
    ) -> None:
        self.optimizer = optimizer
        self.executor = executor
        self.enabled = bool(enabled)


def _push_bwd_overlap_scope(scope: _BackwardOverlappedCpuAdamWScope) -> None:
    global _ACTIVE_BWD_OVERLAP_SCOPE_COUNT, _BWD_OVERLAP_SCOPE_PID
    pid = os.getpid()
    with _BWD_OVERLAP_STATE_LOCK:
        if _BWD_OVERLAP_SCOPE_PID != pid:
            _ACTIVE_BWD_OVERLAP_SCOPES.clear()
            _BWD_OVERLAP_SCOPE_PID = pid
        _ACTIVE_BWD_OVERLAP_SCOPES.append(scope)
        _ACTIVE_BWD_OVERLAP_SCOPE_COUNT = sum(
            1 for s in _ACTIVE_BWD_OVERLAP_SCOPES if s.enabled
        )


def _pop_bwd_overlap_scope(scope: _BackwardOverlappedCpuAdamWScope) -> None:
    global _ACTIVE_BWD_OVERLAP_SCOPE_COUNT, _BWD_OVERLAP_SCOPE_PID
    pid = os.getpid()
    with _BWD_OVERLAP_STATE_LOCK:
        if _BWD_OVERLAP_SCOPE_PID != pid:
            _ACTIVE_BWD_OVERLAP_SCOPES.clear()
            _ACTIVE_BWD_OVERLAP_SCOPE_COUNT = 0
            _BWD_OVERLAP_SCOPE_PID = pid
            return
        for idx in range(len(_ACTIVE_BWD_OVERLAP_SCOPES) - 1, -1, -1):
            if _ACTIVE_BWD_OVERLAP_SCOPES[idx] is scope:
                del _ACTIVE_BWD_OVERLAP_SCOPES[idx]
                break
        _ACTIVE_BWD_OVERLAP_SCOPE_COUNT = sum(
            1 for s in _ACTIVE_BWD_OVERLAP_SCOPES if s.enabled
        )


def _snapshot_bwd_overlap_scopes() -> tuple[_BackwardOverlappedCpuAdamWScope, ...]:
    global _ACTIVE_BWD_OVERLAP_SCOPE_COUNT, _BWD_OVERLAP_SCOPE_PID
    if not _ACTIVE_BWD_OVERLAP_SCOPES:
        return ()
    pid = os.getpid()
    with _BWD_OVERLAP_STATE_LOCK:
        if _BWD_OVERLAP_SCOPE_PID != pid:
            _ACTIVE_BWD_OVERLAP_SCOPES.clear()
            _ACTIVE_BWD_OVERLAP_SCOPE_COUNT = 0
            _BWD_OVERLAP_SCOPE_PID = pid
            return ()
        return tuple(_ACTIVE_BWD_OVERLAP_SCOPES)


def _has_active_backward_overlapped_cpu_adamw() -> bool:
    """O(1) fast check: True iff any backward-overlapped CPU AdamW scope or optimizer is active."""
    return _PERSISTENT_BWD_OVERLAP_COUNT > 0 or _ACTIVE_BWD_OVERLAP_SCOPE_COUNT > 0


def _assert_no_backward_overlapped_stepped_params(
    params: Iterable[Any] | None = None,
    *,
    context: str = "clip_grad_norm_",
) -> None:
    """Fail closed if global grad norm/clipping is invoked after backward-overlapped AdamW stepped."""
    if not _HAS_PENDING_BWD_STEPPED_PARAMS:
        return
    param_ids = (
        {id(p) for p in params if isinstance(p, torch.Tensor)}
        if params is not None
        else None
    )
    for ex in _iter_registered_forward_executors():
        with ex._lock:
            stepped = set(ex._bwd_stepped_param_ids)
        if not stepped:
            continue
        if param_ids is None or not stepped.isdisjoint(param_ids):
            raise RuntimeError(
                f"Cannot invoke {context} after backward-overlapped CPU AdamW already stepped "
                f"{len(stepped)} parameter(s) in the current step; disable "
                "backward_overlapped_cpu_adamw when using gradient clipping."
            )


def _resolve_active_bwd_executor_for_param(
    param: torch.Tensor,
) -> _ForwardPipelinedCpuAdamWExecutor | None:
    """Return the active backward-overlapped executor owning ``param``, honoring scoped overrides."""
    if _has_any_active_deferred_clip_scope():
        return None
    scopes = _snapshot_bwd_overlap_scopes()
    if scopes:
        for scope in reversed(scopes):
            ex = scope.executor
            if ex is None:
                continue
            if ex.owns_bwd_param(param):
                return ex if scope.enabled else None
    for ex in _iter_persistent_bwd_overlap_executors():
        if ex.owns_bwd_param(param):
            return ex
    return None


def _prepare_backward_overlapped_adamw_for_params(
    param_grad_items: Sequence[
        tuple[torch.Tensor, torch.Tensor] | tuple[torch.Tensor, torch.Tensor, tuple[Any, ...]]
    ],
    *,
    tracker: _FsdpForwardOrderTracker | None = None,
) -> tuple[Callable[[], None], Callable[[], None]] | None:
    """Route fresh MB1 CPU gradients to their owning active backward-overlapped executor(s)."""
    if not param_grad_items or not _has_active_backward_overlapped_cpu_adamw():
        return None
    if _has_any_active_deferred_clip_scope():
        return None

    by_exec: dict[
        int,
        tuple[
            _ForwardPipelinedCpuAdamWExecutor,
            list[tuple[torch.Tensor, torch.Tensor, tuple[Any, ...]]],
        ],
    ] = {}
    for entry in param_grad_items:
        if len(entry) == 3:
            param, grad_tensor, pre_evs = entry
        else:
            param, grad_tensor = entry
            pre_evs = ()
        ex = _resolve_active_bwd_executor_for_param(param)
        if ex is None:
            continue
        ex_id = id(ex)
        bucket = by_exec.get(ex_id)
        if bucket is None:
            bucket = (ex, [])
            by_exec[ex_id] = bucket
        bucket[1].append((param, grad_tensor, pre_evs))

    if not by_exec:
        return None

    callbacks: list[tuple[Callable[[], None], Callable[[], None]]] = []
    try:
        for ex, items in by_exec.values():
            cb = ex.prepare_backward_param_specs(items, tracker=tracker)
            if cb is not None:
                callbacks.append(cb)
    except BaseException:
        for _commit_fn, abort_fn in callbacks:
            try:
                abort_fn()
            except Exception:
                pass
        raise

    if not callbacks:
        return None
    if len(callbacks) == 1:
        return callbacks[0]

    def _commit_all() -> None:
        for idx, (commit_fn, _abort_fn) in enumerate(callbacks):
            try:
                commit_fn()
            except BaseException:
                for _c, rem_abort in callbacks[idx + 1 :]:
                    try:
                        rem_abort()
                    except Exception:
                        pass
                raise

    def _abort_all() -> None:
        for _commit_fn, abort_fn in callbacks:
            try:
                abort_fn()
            except Exception:
                pass

    return _commit_all, _abort_all


def _register_module_fsdp_groups_for_tracker(module: Any) -> int:
    """Pre-register all CPU-offloaded ``FSDPParamGroup``s on ``module`` into the forward tracker."""
    if module is None:
        return 0
    try:
        from torch.distributed.fsdp import FSDPModule
    except Exception:
        FSDPModule = None  # type: ignore[assignment]
    tracker = _get_fsdp_forward_tracker()
    registered = 0
    modules_fn = getattr(module, "modules", None)
    submods = list(modules_fn()) if callable(modules_fn) else [module]
    for submod in submods:
        get_state = getattr(submod, "_get_fsdp_state", None)
        if not callable(get_state):
            continue
        if FSDPModule is not None and not isinstance(submod, FSDPModule):
            continue
        try:
            state = get_state()
        except Exception:
            continue
        groups = getattr(state, "_fsdp_param_groups", None)
        if groups is None:
            single = getattr(state, "_fsdp_param_group", None)
            groups = [single] if single is not None else []
        for grp in groups:
            if grp is not None:
                tracker.register_group_params(grp)
                registered += 1
    return registered


def enable_backward_overlapped_cpu_adamw(
    optimizer: Any,
    module: Any | None = None,
    *,
    enabled: bool = True,
) -> dict[str, Any]:
    """Explicitly opt in (or opt out) of backward-overlapped per-layer CPU ``AdamW``.

    Safe **ONLY** when ``grad_accum == 1`` and global ``clip_grad_norm_`` is NOT
    used (never auto-enabled for RL or multi-microbatch accumulation). Requires
    ``configure_cpu_offload_adamw(optimizer, forward_pipelined_step=True)``.

    As each FSDP2 parameter group's final CPU gradient completes D2H during
    Backward, its CPU ``AdamW`` (+ fused AVX-512 FP8 L1 quant) update is
    immediately enqueued onto the existing background
    :class:`_ForwardPipelinedCpuAdamWExecutor` worker thread, producing exact
    bit-for-bit (0-ULP) parity with standard forward-pipelined CPU ``AdamW``
    while eliminating the post-step Forward CPU AdamW overlap tail.
    """
    install_fsdp2_forward_pipeline_patch()
    ex = getattr(optimizer, "_cpu_offload_fwd_pipelined_executor", None)
    if not isinstance(ex, _ForwardPipelinedCpuAdamWExecutor):
        return {
            "enabled": False,
            "previous": False,
            "registered_groups": 0,
            "reason": "forward_pipelined_executor_not_attached",
        }
    registered_groups = _register_module_fsdp_groups_for_tracker(module) if enabled else 0
    if enabled and (not ex.enabled or not _FSDP2_FORWARD_HOOKS_INSTALLED):
        prev = ex.set_backward_overlap_enabled(False)
        return {
            "enabled": False,
            "previous": prev,
            "registered_groups": registered_groups,
            "reason": "forward_pipeline_disabled_or_unpatched",
        }
    if enabled:
        ex._refresh_bwd_param_index()
    prev = ex.set_backward_overlap_enabled(bool(enabled))
    return {
        "enabled": bool(enabled),
        "previous": prev,
        "registered_groups": registered_groups,
    }


@contextmanager
def backward_overlapped_cpu_adamw_step(
    optimizer: Any,
    *,
    enabled: bool = True,
) -> Iterator[_BackwardOverlappedCpuAdamWScope]:
    """Scoped opt-in context manager for a single ``grad_accum == 1``, unclipped training step.

    Usage::

        with backward_overlapped_cpu_adamw_step(optimizer):
            loss.backward()
            optimizer.step()

    Preconditions (enforced fail-closed):
    - ``grad_accum == 1`` (single microbatch per optimizer step; a second
      ``backward()`` before ``optimizer.step()`` raises ``RuntimeError``).
    - No global ``clip_grad_norm_`` (automatically stays disabled inside
      :func:`deferred_cpu_grad_clip` and raises ``RuntimeError`` if clipping is
      invoked after backward-overlapped parameters were stepped).
    - ``optimizer.step()`` is called unconditionally after ``loss.backward()``
      (check ``torch.isfinite(loss)`` before ``loss.backward()`` if skipping
      non-finite steps).

    Passing ``enabled=False`` temporarily suppresses backward overlap even when
    :func:`enable_backward_overlapped_cpu_adamw` was enabled persistently.
    """
    ex = getattr(optimizer, "_cpu_offload_fwd_pipelined_executor", None)
    resolved_ex = ex if isinstance(ex, _ForwardPipelinedCpuAdamWExecutor) else None
    effective_enabled = bool(
        enabled
        and resolved_ex is not None
        and resolved_ex.enabled
        and _FSDP2_FORWARD_HOOKS_INSTALLED
        and not _has_any_active_deferred_clip_scope()
    )
    if effective_enabled and resolved_ex is not None:
        resolved_ex._refresh_bwd_param_index()
    scope = _BackwardOverlappedCpuAdamWScope(
        optimizer,
        resolved_ex,
        enabled=effective_enabled,
    )
    _push_bwd_overlap_scope(scope)
    exc_occurred = False
    try:
        yield scope
    except BaseException:
        exc_occurred = True
        raise
    finally:
        _pop_bwd_overlap_scope(scope)
        if exc_occurred:
            try:
                drain_async_cpu_grad_acc()
            except Exception:
                pass
            if resolved_ex is not None:
                try:
                    resolved_ex.drain()
                except Exception:
                    pass
                resolved_ex.reset_backward_step_state()
        elif effective_enabled and resolved_ex is not None and resolved_ex.has_bwd_stepped_params():
            # Pattern B (backward inside context, optimizer.step() right after exit):
            # ensure async D2H has finished enqueueing onto the AdamW worker before
            # disarming the scope, leaving per-step state ready for optimizer.step().
            drain_async_cpu_grad_acc()


def drain_forward_pipelined_cpu_adamw(
    optimizer: Any | None = None,
    *,
    committed_only: bool = False,
) -> None:
    """Drain pending forward-pipelined CPU AdamW jobs (all or for ``optimizer``)."""
    if optimizer is not None:
        ex = getattr(optimizer, "_cpu_offload_fwd_pipelined_executor", None)
        if ex is not None:
            if committed_only and ex.has_speculative_jobs():
                ex.drain_committed()
            else:
                ex.drain()
        return
    for ex in _iter_registered_forward_executors():
        if committed_only and ex.has_speculative_jobs():
            ex.drain_committed()
        else:
            ex.drain()


_SPEC_BWD_STATE_LOCK = threading.RLock()
_ACTIVE_SPEC_BWD_SCOPES: list[_SpeculativeBackwardCpuAdamWScope] = []
_ACTIVE_SPEC_BWD_SCOPE_COUNT: int = 0
_SPEC_BWD_SCOPE_PID: int | None = None


class _SpeculativeBackwardCpuAdamWScope:
    """Process-scoped guard for speculative backward-overlapped CPU AdamW (0-ULP exact clip)."""

    def __init__(
        self,
        optimizer: Any,
        executor: _ForwardPipelinedCpuAdamWExecutor | None,
        *,
        enabled: bool,
    ) -> None:
        self.optimizer = optimizer
        self.executor = executor
        self.enabled = bool(enabled)


def _push_spec_bwd_scope(scope: _SpeculativeBackwardCpuAdamWScope) -> None:
    global _ACTIVE_SPEC_BWD_SCOPE_COUNT, _SPEC_BWD_SCOPE_PID
    pid = os.getpid()
    with _SPEC_BWD_STATE_LOCK:
        if _SPEC_BWD_SCOPE_PID != pid:
            _ACTIVE_SPEC_BWD_SCOPES.clear()
            _SPEC_BWD_SCOPE_PID = pid
        _ACTIVE_SPEC_BWD_SCOPES.append(scope)
        _ACTIVE_SPEC_BWD_SCOPE_COUNT = sum(
            1 for s in _ACTIVE_SPEC_BWD_SCOPES if s.enabled
        )


def _pop_spec_bwd_scope(scope: _SpeculativeBackwardCpuAdamWScope) -> None:
    global _ACTIVE_SPEC_BWD_SCOPE_COUNT, _SPEC_BWD_SCOPE_PID
    pid = os.getpid()
    with _SPEC_BWD_STATE_LOCK:
        if _SPEC_BWD_SCOPE_PID != pid:
            _ACTIVE_SPEC_BWD_SCOPES.clear()
            _ACTIVE_SPEC_BWD_SCOPE_COUNT = 0
            _SPEC_BWD_SCOPE_PID = pid
            return
        for idx in range(len(_ACTIVE_SPEC_BWD_SCOPES) - 1, -1, -1):
            if _ACTIVE_SPEC_BWD_SCOPES[idx] is scope:
                del _ACTIVE_SPEC_BWD_SCOPES[idx]
                break
        _ACTIVE_SPEC_BWD_SCOPE_COUNT = sum(
            1 for s in _ACTIVE_SPEC_BWD_SCOPES if s.enabled
        )


def _snapshot_spec_bwd_scopes() -> tuple[_SpeculativeBackwardCpuAdamWScope, ...]:
    global _ACTIVE_SPEC_BWD_SCOPE_COUNT, _SPEC_BWD_SCOPE_PID
    if not _ACTIVE_SPEC_BWD_SCOPES:
        return ()
    pid = os.getpid()
    with _SPEC_BWD_STATE_LOCK:
        if _SPEC_BWD_SCOPE_PID != pid:
            _ACTIVE_SPEC_BWD_SCOPES.clear()
            _ACTIVE_SPEC_BWD_SCOPE_COUNT = 0
            _SPEC_BWD_SCOPE_PID = pid
            return ()
        return tuple(_ACTIVE_SPEC_BWD_SCOPES)


def _has_active_speculative_backward_cpu_adamw() -> bool:
    """O(1) fast check: True iff any speculative backward CPU AdamW scope is active."""
    return _ACTIVE_SPEC_BWD_SCOPE_COUNT > 0


def _resolve_active_spec_executor_for_param(
    param: torch.Tensor,
) -> _ForwardPipelinedCpuAdamWExecutor | None:
    scopes = _snapshot_spec_bwd_scopes()
    if not scopes:
        return None
    for scope in reversed(scopes):
        ex = scope.executor
        if ex is None:
            continue
        if ex.owns_bwd_param(param):
            return ex if scope.enabled else None
    return None


def _prepare_speculative_backward_adamw_for_params(
    param_grad_items: Sequence[
        tuple[torch.Tensor, torch.Tensor] | tuple[torch.Tensor, torch.Tensor, tuple[Any, ...]]
    ],
    *,
    tracker: _FsdpForwardOrderTracker | None = None,
) -> tuple[Callable[[], None], Callable[[], None]] | None:
    """Route final-microbatch CPU gradients to speculative backward CPU AdamW executors."""
    if not param_grad_items or not _has_active_speculative_backward_cpu_adamw():
        return None

    by_exec: dict[
        int,
        tuple[
            _ForwardPipelinedCpuAdamWExecutor,
            list[tuple[torch.Tensor, torch.Tensor, tuple[Any, ...]]],
        ],
    ] = {}
    for entry in param_grad_items:
        if len(entry) == 3:
            param, grad_tensor, pre_evs = entry
        else:
            param, grad_tensor = entry
            pre_evs = ()
        ex = _resolve_active_spec_executor_for_param(param)
        if ex is None:
            continue
        ex_id = id(ex)
        bucket = by_exec.get(ex_id)
        if bucket is None:
            bucket = (ex, [])
            by_exec[ex_id] = bucket
        bucket[1].append((param, grad_tensor, pre_evs))

    if not by_exec:
        return None

    callbacks: list[tuple[Callable[[], None], Callable[[], None]]] = []
    try:
        for ex, items in by_exec.values():
            cb = ex.prepare_speculative_backward_specs(items, tracker=tracker)
            if cb is not None:
                callbacks.append(cb)
    except BaseException:
        for _commit_fn, abort_fn in callbacks:
            try:
                abort_fn()
            except Exception:
                pass
        raise

    if not callbacks:
        return None
    if len(callbacks) == 1:
        return callbacks[0]

    def _commit_all() -> None:
        for idx, (commit_fn, _abort_fn) in enumerate(callbacks):
            try:
                commit_fn()
            except BaseException:
                for _c, rem_abort in callbacks[idx + 1 :]:
                    try:
                        rem_abort()
                    except Exception:
                        pass
                raise

    def _abort_all() -> None:
        for _commit_fn, abort_fn in callbacks:
            try:
                abort_fn()
            except Exception:
                pass

    return _commit_all, _abort_all


def abort_speculative_backward_cpu_adamw(
    optimizer: Any | None = None,
    *,
    invalidate_fp8: bool = True,
) -> int:
    """Cancel uncommitted speculative backward CPU AdamW jobs (<1 ms), preserving untouched p/m/v."""
    if optimizer is not None:
        ex = getattr(optimizer, "_cpu_offload_fwd_pipelined_executor", None)
        if isinstance(ex, _ForwardPipelinedCpuAdamWExecutor):
            return ex.abort_speculative_jobs(invalidate_fp8=invalidate_fp8)
        return 0
    total = 0
    for ex in _iter_registered_forward_executors():
        total += ex.abort_speculative_jobs(invalidate_fp8=invalidate_fp8)
    return total


def reset_speculative_backward_state(optimizer: Any | None = None) -> None:
    """Abort/drain all CPU AdamW pipelines and clear speculative shadow pools & param indices."""
    if optimizer is not None:
        ex = getattr(optimizer, "_cpu_offload_fwd_pipelined_executor", None)
        if isinstance(ex, _ForwardPipelinedCpuAdamWExecutor):
            ex.reset_speculative_state()
        return
    for ex in _iter_registered_forward_executors():
        ex.reset_speculative_state()


def get_speculative_shadow_allocated_bytes(optimizer: Any | None = None) -> int:
    """Return live Host RAM bytes allocated/reserved by speculative backward shadow pools."""
    if optimizer is not None:
        ex = getattr(optimizer, "_cpu_offload_fwd_pipelined_executor", None)
        if isinstance(ex, _ForwardPipelinedCpuAdamWExecutor):
            return ex.speculative_shadow_allocated_bytes()
        return 0
    return sum(ex.speculative_shadow_allocated_bytes() for ex in _iter_registered_forward_executors())


@contextmanager
def speculative_backward_cpu_adamw_step(
    optimizer: Any,
    *,
    enabled: bool = True,
    host_ram_budget_gib: float | None = None,
    num_threads: int | None = None,
) -> Iterator[_SpeculativeBackwardCpuAdamWScope]:
    """Scoped 0-ULP speculative backward-overlapped CPU ``AdamW`` compatible with global clip.

    Wrap the **final microbatch's** ``loss.backward()``::

        with speculative_backward_cpu_adamw_step(optimizer, enabled=is_last_mb):
            scaled_loss.backward()

    As each FSDP2 FP8-hooked parameter's final gradient lands on CPU during backward,
    its unclipped (``grad_scale=1.0``) AdamW + 128x128 UE8M0 FP8 update executes out-of-place
    into Host-RAM-bounded ping-pong shadow buffers without mutating ``(p, m, v, step)`` or
    detaching ``p.grad``. At ``optimizer.step()``:
    - If global ``clip_grad_norm_`` produced ``clip_coef == 1.0`` (unclipped): O(1) pointer swap
      commits updated ``(p, m, v, step, FP8 L1)`` with 0-ULP exact parity and ~0 ms forward wait.
    - If clipped (``clip_coef < 1.0``) or non-finite skipped: cooperative C cancellation aborts
      in <1 ms, leaving original ``(p, m, v)`` 100% untouched for exact clipped AdamW / skip.
    """
    ex = getattr(optimizer, "_cpu_offload_fwd_pipelined_executor", None)
    resolved_ex = ex if isinstance(ex, _ForwardPipelinedCpuAdamWExecutor) else None
    effective_enabled = bool(
        enabled
        and resolved_ex is not None
        and resolved_ex.enabled
        and _FSDP2_FORWARD_HOOKS_INSTALLED
        and _get_avx512_cpu_offload_lib() is not None
    )
    if effective_enabled and resolved_ex is not None:
        if host_ram_budget_gib is not None:
            resolved_ex.set_speculative_budget_gib(host_ram_budget_gib)
        if num_threads is not None:
            resolved_ex.set_speculative_threads(num_threads)
        resolved_ex._refresh_bwd_param_index()
    scope = _SpeculativeBackwardCpuAdamWScope(
        optimizer,
        resolved_ex,
        enabled=effective_enabled,
    )
    _push_spec_bwd_scope(scope)
    exc_occurred = False
    try:
        yield scope
    except BaseException:
        exc_occurred = True
        raise
    finally:
        _pop_spec_bwd_scope(scope)
        if exc_occurred and resolved_ex is not None:
            try:
                drain_async_cpu_grad_acc()
            except Exception:
                pass
            try:
                resolved_ex.abort_speculative_jobs(invalidate_fp8=True)
            except Exception:
                pass


def _attach_forward_pipelined_executor(
    optimizer: Any,
    *,
    enabled: bool,
    num_threads: int | None = None,
) -> _ForwardPipelinedCpuAdamWExecutor:
    existing = getattr(optimizer, "_cpu_offload_fwd_pipelined_executor", None)
    if isinstance(existing, _ForwardPipelinedCpuAdamWExecutor):
        existing.set_enabled(enabled)
        if num_threads is not None:
            existing._num_threads = num_threads
        _register_forward_executor(existing)
        return existing

    executor = _ForwardPipelinedCpuAdamWExecutor(
        optimizer,
        num_threads=num_threads,
        enabled=enabled,
    )
    optimizer._cpu_offload_fwd_pipelined_executor = executor
    for leaf_opt in _iter_leaf_adamw_optimizers(optimizer):
        leaf_opt._cpu_offload_fwd_pipelined_executor = executor
    try:
        fin = weakref.finalize(optimizer, executor.shutdown)
        fin.atexit = False
    except TypeError:
        pass
    _register_forward_executor(executor)
    return executor


def install_fsdp2_forward_pipeline_patch() -> dict[str, bool]:
    """Idempotently patch FSDP2 ``pre_forward``/``unshard``/``_to_sharded``/``post_backward`` & DCP."""
    global _FSDP2_FORWARD_HOOKS_INSTALLED
    status = {
        "fsdp2_pre_forward_patched": False,
        "fsdp2_unshard_patched": False,
        "fsdp2_to_sharded_patched": False,
        "fsdp2_post_backward_patched": False,
        "dcp_optim_state_dict_patched": False,
    }
    try:
        from torch.distributed.fsdp._fully_shard import (
            _fsdp_common as fsdp_common,
            _fsdp_param_group as fsdp_param_group,
        )
    except Exception:
        return status

    training_state_forward = getattr(getattr(fsdp_common, "TrainingState", None), "FORWARD", None)
    is_bw_fn = getattr(fsdp_common, "is_bw", None)
    param_group_cls = getattr(fsdp_param_group, "FSDPParamGroup", None)

    if param_group_cls is not None:
        orig_pre_forward = getattr(param_group_cls, "pre_forward", None)
        if callable(orig_pre_forward):
            if getattr(orig_pre_forward, "_fsdp2_fwdpipe_patched", False):
                status["fsdp2_pre_forward_patched"] = True
            else:
                @wraps(orig_pre_forward)
                def _patched_pre_forward(self, *args, **kwargs):
                    tracker = _get_fsdp_forward_tracker()
                    entering = (
                        training_state_forward is None
                        or getattr(self, "_training_state", None) != training_state_forward
                    )
                    in_backward = bool(is_bw_fn()) if callable(is_bw_fn) else False
                    if entering and not in_backward:
                        tracker.record_forward_group(self)
                    tracker.wait_for_group(self)
                    return orig_pre_forward(self, *args, **kwargs)

                _patched_pre_forward._fsdp2_fwdpipe_patched = True
                _patched_pre_forward._original_pre_forward = orig_pre_forward
                param_group_cls.pre_forward = _patched_pre_forward
                status["fsdp2_pre_forward_patched"] = True

        orig_unshard = getattr(param_group_cls, "unshard", None)
        if callable(orig_unshard):
            if getattr(orig_unshard, "_fsdp2_fwdpipe_patched", False):
                status["fsdp2_unshard_patched"] = True
            else:
                @wraps(orig_unshard)
                def _patched_unshard(self, *args, **kwargs):
                    tracker = _get_fsdp_forward_tracker()
                    tracker.register_group_params(self)
                    tracker.wait_for_group(self)
                    return orig_unshard(self, *args, **kwargs)

                _patched_unshard._fsdp2_fwdpipe_patched = True
                _patched_unshard._original_unshard = orig_unshard
                param_group_cls.unshard = _patched_unshard
                status["fsdp2_unshard_patched"] = True

        orig_to_sharded = getattr(param_group_cls, "_to_sharded", None)
        if callable(orig_to_sharded):
            if getattr(orig_to_sharded, "_fsdp2_fwdpipe_patched", False):
                status["fsdp2_to_sharded_patched"] = True
            else:
                @wraps(orig_to_sharded)
                def _patched_to_sharded(self, *args, **kwargs):
                    _get_fsdp_forward_tracker().wait_for_group(self)
                    return orig_to_sharded(self, *args, **kwargs)

                _patched_to_sharded._fsdp2_fwdpipe_patched = True
                _patched_to_sharded._original_to_sharded = orig_to_sharded
                param_group_cls._to_sharded = _patched_to_sharded
                status["fsdp2_to_sharded_patched"] = True

        orig_post_backward = getattr(param_group_cls, "post_backward", None)
        if callable(orig_post_backward):
            if getattr(orig_post_backward, "_fsdp2_fwdpipe_patched", False):
                status["fsdp2_post_backward_patched"] = True
            else:
                @wraps(orig_post_backward)
                def _patched_post_backward(self, *args, **kwargs):
                    has_bwd = _has_active_backward_overlapped_cpu_adamw()
                    has_spec = _has_active_speculative_backward_cpu_adamw()
                    if not has_bwd and not has_spec:
                        return orig_post_backward(self, *args, **kwargs)

                    reduce_grads = bool(getattr(self, "reduce_grads", True))
                    reshard_after_bwd = bool(getattr(self, "reshard_after_backward", True))
                    mods = getattr(self, "modules", None)
                    pfi = getattr(self, "_post_forward_indices", None)
                    try:
                        ar_pg = getattr(self, "_all_reduce_process_group", None)
                    except Exception:
                        ar_pg = None
                    has_deferred_ar = ar_pg is not None and not bool(
                        getattr(self, "all_reduce_grads", True)
                    )
                    if (
                        not reduce_grads
                        or not reshard_after_bwd
                        or has_deferred_ar
                        or (mods is not None and len(mods) > 1)
                        or (pfi is not None and len(pfi) > 1)
                    ):
                        prev_skip = getattr(self, "_bwd_overlap_skip_in_pb", False)
                        self._bwd_overlap_skip_in_pb = True
                        try:
                            return orig_post_backward(self, *args, **kwargs)
                        finally:
                            self._bwd_overlap_skip_in_pb = prev_skip

                    tracker = _get_fsdp_forward_tracker()
                    tracker.register_group_params(self)

                    fsdp_params = getattr(self, "fsdp_params", ()) or ()
                    pre_grad_ids = {
                        id(fp.sharded_param)
                        for fp in fsdp_params
                        if getattr(fp, "offload_to_cpu", False)
                        and isinstance(getattr(fp, "sharded_param", None), torch.Tensor)
                        and getattr(fp.sharded_param, "grad", None) is not None
                    }
                    result = orig_post_backward(self, *args, **kwargs)

                    fresh_items: list[tuple[torch.Tensor, torch.Tensor, tuple[Any, ...]]] = []
                    spec_items: list[tuple[torch.Tensor, torch.Tensor, tuple[Any, ...]]] = []
                    event_owners: list[tuple[torch.Tensor, Any, Any]] = []
                    for fp in fsdp_params:
                        if not getattr(fp, "offload_to_cpu", False):
                            continue
                        sp = getattr(fp, "sharded_param", None)
                        if not isinstance(sp, torch.Tensor):
                            continue
                        g = sp.grad
                        if g is None:
                            continue
                        if getattr(g, "_glm5_bf16_d2h_async", False):
                            continue
                        if bool(getattr(sp, "_post_accumulate_grad_hooks", None)):
                            continue
                        local_g = _unwrap_local_tensor(g)
                        if local_g.device.type != "cpu":
                            continue
                        ev = getattr(fp, "grad_offload_event", None)
                        pre_evs: tuple[Any, ...] = (ev,) if ev is not None else ()
                        if has_bwd and id(sp) not in pre_grad_ids:
                            if ev is not None:
                                event_owners.append((sp, fp, ev))
                            fresh_items.append((sp, g, pre_evs))
                        elif has_spec:
                            spec_items.append((sp, g, pre_evs))

                    if fresh_items:
                        cb = _prepare_backward_overlapped_adamw_for_params(
                            fresh_items,
                            tracker=tracker,
                        )
                        if cb is not None:
                            # Only clear grad_offload_event for params actually detached and
                            # handed to the worker; unaccepted params still need finalize_backward.
                            for sp, fp, ev in event_owners:
                                if sp.grad is None and getattr(fp, "grad_offload_event", None) is ev:
                                    fp.grad_offload_event = None
                            on_commit, on_abort = cb
                            try:
                                on_commit()
                            except BaseException:
                                on_abort()
                                raise
                    elif spec_items:
                        cb = _prepare_speculative_backward_adamw_for_params(
                            spec_items,
                            tracker=tracker,
                        )
                        if cb is not None:
                            on_commit, on_abort = cb
                            try:
                                on_commit()
                            except BaseException:
                                on_abort()
                                raise
                    return result

                _patched_post_backward._fsdp2_fwdpipe_patched = True
                _patched_post_backward._original_post_backward = orig_post_backward
                param_group_cls.post_backward = _patched_post_backward
                status["fsdp2_post_backward_patched"] = True

    # Guard DCP checkpoint model & optimizer state_dict helpers so checkpoint save/load
    # aborts uncommitted speculative jobs and drains in-flight CPU AdamW before reading or
    # mutating parameters/optimizer states (and clears stale shadow pools after optim load).
    try:
        from torch.distributed.checkpoint import state_dict as dcp_sd

        patched_dcp = False
        dcp_reset_after = frozenset({"_load_optim_state_dict", "_set_optim_state_dict"})
        dcp_drain_after = frozenset({"_init_optim_state"})
        for attr_name in (
            "_init_optim_state",
            "_get_optim_state_dict",
            "_load_optim_state_dict",
            "_set_optim_state_dict",
            "_get_model_state_dict",
            "_load_model_state_dict",
            "_set_model_state_dict",
        ):
            orig_fn = getattr(dcp_sd, attr_name, None)
            if not callable(orig_fn):
                continue
            if getattr(orig_fn, "_fsdp2_fwdpipe_patched", False):
                patched_dcp = True
                continue

            def _make_dcp_wrapper(
                fn: Callable[..., Any],
                *,
                reset_after: bool,
                drain_after: bool,
            ) -> Callable[..., Any]:
                @wraps(fn)
                def _wrapped_dcp(*args, **kwargs):
                    abort_speculative_backward_cpu_adamw(invalidate_fp8=True)
                    drain_forward_pipelined_cpu_adamw()
                    res = fn(*args, **kwargs)
                    if drain_after:
                        drain_forward_pipelined_cpu_adamw()
                    if reset_after:
                        reset_speculative_backward_state()
                    return res

                _wrapped_dcp._fsdp2_fwdpipe_patched = True
                _wrapped_dcp._original_dcp_fn = fn
                return _wrapped_dcp

            setattr(
                dcp_sd,
                attr_name,
                _make_dcp_wrapper(
                    orig_fn,
                    reset_after=(attr_name in dcp_reset_after),
                    drain_after=(attr_name in dcp_drain_after),
                ),
            )
            patched_dcp = True
        status["dcp_optim_state_dict_patched"] = patched_dcp
    except Exception:
        pass

    _FSDP2_FORWARD_HOOKS_INSTALLED = bool(
        status["fsdp2_pre_forward_patched"]
        and status["fsdp2_unshard_patched"]
        and status["fsdp2_to_sharded_patched"]
    )
    return status


_COALESCED_OFFLOAD_AG_POOL_SLOTS: int = 4
# Cap coalesced staging at 64 MiB: captures 100% of multi-param dense decoder
# layers (~5.7 MiB/rank @FSDP=32, ~49 MiB/rank @FSDP=4) and coalesced root FP32
# leaves (~12 MiB/rank, 320 params) while letting huge 2-param embed/lm_head
# root shards stay on direct async HtoD without blocking the main thread.
_COALESCED_OFFLOAD_AG_MAX_BYTES: int = 64 * 1024 * 1024
_COALESCED_OFFLOAD_AG_LOCK = threading.Lock()
_COALESCED_OFFLOAD_AG_POOLS: dict[
    tuple[int, int, torch.dtype], deque[tuple[torch.Tensor | None, Any | None]]
] = {}


def _partition_coalesced_ag_chunks(
    entries: Sequence[tuple[int, Any, int]],
    *,
    elem_size: int,
    max_chunk_bytes: int = _COALESCED_OFFLOAD_AG_MAX_BYTES,
) -> tuple[list[tuple[list[tuple[int, Any, int]], int]], list[tuple[int, Any, int]]]:
    """Partition eligible offloaded AG entries into ``<= max_chunk_bytes`` coalesced sub-batches.

    Instead of silently abandoning an entire >64 MiB dense layer (e.g. DeepSeek-V4.1
    L14 at 78.7 MiB/rank on FSDP=8 or GLM-5.3 at 90 MiB/rank on FSDP=4), packs
    contiguous sub-batches of >=2 params up to ``max_chunk_bytes`` each while
    leaving individual giant shards (> ``max_chunk_bytes``, e.g. embed/lm_head)
    and lone singletons on direct async HtoD.
    """
    if elem_size <= 0 or max_chunk_bytes <= 0 or len(entries) < 2:
        return [], list(entries)
    max_chunk_numel = max(1, int(max_chunk_bytes) // int(elem_size))
    chunks: list[tuple[list[tuple[int, Any, int]], int]] = []
    skipped: list[tuple[int, Any, int]] = []
    cur_entries: list[tuple[int, Any, int]] = []
    cur_numel = 0

    def _flush() -> None:
        nonlocal cur_entries, cur_numel
        if len(cur_entries) >= 2:
            chunks.append((cur_entries, cur_numel))
        elif cur_entries:
            skipped.extend(cur_entries)
        cur_entries = []
        cur_numel = 0

    for entry in entries:
        numel = int(entry[2])
        if numel <= 0 or numel > max_chunk_numel:
            _flush()
            skipped.append(entry)
            continue
        if cur_entries and (cur_numel + numel) > max_chunk_numel:
            _flush()
        cur_entries.append(entry)
        cur_numel += numel
    _flush()
    return chunks, skipped


def _acquire_coalesced_ag_host_buf(
    device: torch.device,
    dtype: torch.dtype,
    needed_numel: int,
) -> torch.Tensor:
    """Acquire an event-gated pinned host staging buffer for coalesced offloaded AllGather."""
    dev_idx = 0 if device.index is None else int(device.index)
    key = (os.getpid(), dev_idx, dtype)
    chosen_buf: torch.Tensor | None = None
    wait_ev: Any | None = None

    with _COALESCED_OFFLOAD_AG_LOCK:
        pool = _COALESCED_OFFLOAD_AG_POOLS.get(key)
        if pool is None:
            pool = deque((None, None) for _ in range(_COALESCED_OFFLOAD_AG_POOL_SLOTS))
            _COALESCED_OFFLOAD_AG_POOLS[key] = pool
        if pool:
            best_idx = -1
            best_cap = -1
            first_ready_idx = -1
            for idx, (buf, ev) in enumerate(pool):
                if ev is None or ev.query():
                    if first_ready_idx < 0:
                        first_ready_idx = idx
                    if buf is not None and buf.numel() >= needed_numel:
                        cap = int(buf.numel())
                        if best_idx < 0 or cap < best_cap:
                            best_idx = idx
                            best_cap = cap
            pick = best_idx if best_idx >= 0 else (first_ready_idx if first_ready_idx >= 0 else 0)
            chosen_buf, wait_ev = pool[pick]
            del pool[pick]

    if wait_ev is not None:
        wait_ev.synchronize()

    if chosen_buf is not None and int(chosen_buf.numel()) >= needed_numel:
        return chosen_buf

    try:
        _ensure_current_thread_numa_pinned()
        return torch.empty(
            (needed_numel,),
            dtype=dtype,
            device="cpu",
            pin_memory=True,
        )
    except BaseException:
        _commit_coalesced_ag_host_buf(device, dtype, chosen_buf, None)
        raise


def _commit_coalesced_ag_host_buf(
    device: torch.device,
    dtype: torch.dtype,
    buf: torch.Tensor | None,
    done_event: Any | None,
) -> None:
    dev_idx = 0 if device.index is None else int(device.index)
    key = (os.getpid(), dev_idx, dtype)
    with _COALESCED_OFFLOAD_AG_LOCK:
        pool = _COALESCED_OFFLOAD_AG_POOLS.get(key)
        if pool is None:
            pool = deque()
            _COALESCED_OFFLOAD_AG_POOLS[key] = pool
        if len(pool) < _COALESCED_OFFLOAD_AG_POOL_SLOTS:
            pool.append((buf, done_event))


def release_coalesced_offload_ag_buffers() -> bool:
    """Synchronize any in-flight coalesced AllGather HtoDs and drop pooled pinned host buffers."""
    with _COALESCED_OFFLOAD_AG_LOCK:
        if not _COALESCED_OFFLOAD_AG_POOLS:
            return False
        events: list[Any] = []
        for pool in _COALESCED_OFFLOAD_AG_POOLS.values():
            for _buf, ev in pool:
                if ev is not None:
                    events.append(ev)
        _COALESCED_OFFLOAD_AG_POOLS.clear()
    for ev in events:
        try:
            ev.synchronize()
        except Exception:
            pass
    return True


def install_fsdp2_coalesced_offload_ag_patch() -> dict[str, bool]:
    """Idempotently patch ``_fsdp_collectives._get_param_all_gather_inputs`` for coalesced HtoD.

    PyTorch 2.13 disables ``use_foreach_copy`` whenever ``offload_to_cpu=True``,
    forcing every non-FP8 offloaded parameter (e.g. 16-18 dense linears/norms per
    layer and 320 coalesced FP32 leaves on Inkling-2) to launch an individual tiny
    FP32 HtoD DMA + individual GPU cast kernel. Coalescing eligible CPU-offloaded
    groups into a single event-gated pinned host staging buffer with bit-exact
    AVX-512 IEEE-754 RN-even FP32->BF16 packing cuts ``~1,856`` tiny HtoDs down
    to ``~50`` bulk PCIe5 transfers while halving dense HtoD bytes (2 B vs 4 B).
    """
    status = {"fsdp2_coalesced_offload_ag_patched": False}
    try:
        from torch.distributed.fsdp._fully_shard import (
            _fsdp_collectives as fsdp_collectives,
            _fsdp_param as fsdp_param_mod,
        )
    except Exception:
        return status

    orig_fn = getattr(fsdp_collectives, "_get_param_all_gather_inputs", None)
    if not callable(orig_fn):
        return status
    if getattr(orig_fn, "_fsdp2_coalesced_offload_ag_patched", False):
        status["fsdp2_coalesced_offload_ag_patched"] = True
        return status

    sharded_state_sharded = fsdp_param_mod.ShardedState.SHARDED

    @torch.no_grad()
    @wraps(orig_fn)
    def _patched_get_param_all_gather_inputs(fsdp_params: list[Any]) -> list[list[torch.Tensor]]:
        if len(fsdp_params) < 2 or not any(
            getattr(fp, "offload_to_cpu", False) for fp in fsdp_params
        ):
            return orig_fn(fsdp_params)

        buckets: dict[tuple[torch.dtype, torch.device], list[tuple[int, torch.Tensor, int]]] = {}
        eligible_indices: set[int] = set()
        for idx, fp in enumerate(fsdp_params):
            if not getattr(fp, "offload_to_cpu", False):
                continue
            if getattr(fp, "sharded_state", None) != sharded_state_sharded:
                continue
            dev = getattr(fp, "device", None)
            if not isinstance(dev, torch.device) or dev.type != "cuda":
                continue
            if getattr(fp, "_glm5_fp8_ag_hook", None) is not None:
                continue
            local = getattr(fp, "_sharded_local_tensor", None)
            if local is not None and hasattr(local, "fsdp_pre_all_gather"):
                continue
            src = getattr(fp, "_sharded_param_data", None)
            if (
                not isinstance(src, torch.Tensor)
                or src.device.type != "cpu"
                or src.ndim != 1
                or not src.is_contiguous()
            ):
                continue
            p_dtype = getattr(fp, "param_dtype", None)
            target_dtype = src.dtype if p_dtype is None else p_dtype
            if target_dtype not in (torch.bfloat16, torch.float32):
                continue
            if src.dtype != target_dtype and not (
                src.dtype is torch.float32 and target_dtype is torch.bfloat16
            ):
                continue
            numel = int(src.numel())
            if numel <= 0:
                continue
            key = (target_dtype, dev)
            bucket = buckets.get(key)
            if bucket is None:
                bucket = []
                buckets[key] = bucket
            bucket.append((idx, src, numel))

        active_buckets: list[tuple[torch.dtype, torch.device, list[tuple[int, torch.Tensor, int]], int]] = []
        for (target_dtype, dev), entries in buckets.items():
            if len(entries) < 2:
                continue
            elem_size = 2 if target_dtype is torch.bfloat16 else 4
            chunks, skipped = _partition_coalesced_ag_chunks(
                entries,
                elem_size=elem_size,
                max_chunk_bytes=_COALESCED_OFFLOAD_AG_MAX_BYTES,
            )
            for chunk_entries, chunk_numel in chunks:
                active_buckets.append((target_dtype, dev, chunk_entries, chunk_numel))
                for idx, _, _ in chunk_entries:
                    eligible_indices.add(idx)
            if not chunks and skipped:
                from invariant_kernel.kernels.common.degradation import record_degradation

                total_bytes = sum(int(e[2]) for e in entries) * elem_size
                record_degradation(
                    "fsdp",
                    "coalesced_offload_ag_skipped",
                    (
                        f"FSDP2 coalesced offload AllGather skipped {len(entries)} params "
                        f"({total_bytes / (1024**2):.1f} MiB, dtype={target_dtype}): "
                        f"no >=2-param sub-batch fits <= {_COALESCED_OFFLOAD_AG_MAX_BYTES // (1024**2)} MiB."
                    ),
                    bucket=f"{str(target_dtype).replace('torch.', '')}_{len(entries)}p",
                    severity="warning" if len(entries) >= 4 else "info",
                    num_params=len(entries),
                    total_bytes=int(total_bytes),
                    max_chunk_bytes=int(_COALESCED_OFFLOAD_AG_MAX_BYTES),
                )

        if not active_buckets:
            return orig_fn(fsdp_params)

        param_all_gather_inputs: list[list[torch.Tensor]] = [[] for _ in fsdp_params]
        for target_dtype, dev, entries, total_numel in active_buckets:
            srcs = [e[1] for e in entries]
            numels = [e[2] for e in entries]
            host_buf = _acquire_coalesced_ag_host_buf(dev, target_dtype, total_numel)
            committed = False
            try:
                pack_cpu_shards_for_all_gather(host_buf[:total_numel], srcs)
                flat_gpu = host_buf[:total_numel].to(dev, non_blocking=True)
                ev = torch.cuda.Event()
                ev.record(torch.cuda.current_stream(dev))
                _commit_coalesced_ag_host_buf(dev, target_dtype, host_buf, ev)
                committed = True
            finally:
                if not committed:
                    _commit_coalesced_ag_host_buf(dev, target_dtype, host_buf, None)
            splits = torch.split(flat_gpu, numels)
            for (idx, _, _), split in zip(entries, splits):
                param_all_gather_inputs[idx] = [split]

        if len(eligible_indices) < len(fsdp_params):
            rem_indices = [i for i in range(len(fsdp_params)) if i not in eligible_indices]
            rem_params = [fsdp_params[i] for i in rem_indices]
            rem_inputs = orig_fn(rem_params)
            for i, inp in zip(rem_indices, rem_inputs):
                param_all_gather_inputs[i] = inp

        return param_all_gather_inputs

    _patched_get_param_all_gather_inputs._fsdp2_coalesced_offload_ag_patched = True  # type: ignore[attr-defined]
    _patched_get_param_all_gather_inputs._original_get_param_all_gather_inputs = orig_fn  # type: ignore[attr-defined]
    fsdp_collectives._get_param_all_gather_inputs = _patched_get_param_all_gather_inputs
    status["fsdp2_coalesced_offload_ag_patched"] = True
    return status


def _is_param_flat_fp32_d2h_eligible(
    fsdp_param: Any,
    reduce_dtype: torch.dtype,
    reduce_device_type: str,
    *,
    allow_cpu_reduce_for_test: bool = False,
) -> bool:
    """Return True when a fresh MB1 FP32 CPU-offload param can coalesce into one flat D2H."""
    if not getattr(fsdp_param, "offload_to_cpu", False):
        return False
    if reduce_dtype != torch.float32:
        return False
    if reduce_device_type != "cuda" and not allow_cpu_reduce_for_test:
        return False
    if getattr(fsdp_param.sharded_param, "grad", None) is not None:
        return False
    if bool(getattr(fsdp_param.sharded_param, "_post_accumulate_grad_hooks", None)):
        return False
    return True


def _is_param_async_cpu_acc_eligible(
    fsdp_param: Any,
    reduce_dtype: torch.dtype,
    reduce_device_type: str,
    *,
    allow_cpu_reduce_for_test: bool = False,
) -> bool:
    """Return True when ``fsdp_param`` can safely use async pinned FP32 CPU accumulation."""
    if not getattr(fsdp_param, "offload_to_cpu", False):
        return False
    if reduce_dtype != torch.float32:
        return False
    if reduce_device_type != "cuda" and not allow_cpu_reduce_for_test:
        return False
    grad = getattr(fsdp_param.sharded_param, "grad", None)
    if grad is None:
        return False
    if bool(getattr(fsdp_param.sharded_param, "_post_accumulate_grad_hooks", None)):
        return False
    if not isinstance(grad, DTensor):
        return False
    dst_local = grad._local_tensor
    if (
        dst_local.device.type != "cpu"
        or dst_local.dtype != torch.float32
        or not dst_local.is_contiguous()
    ):
        return False
    if tuple(dst_local.shape) != tuple(fsdp_param.sharded_size):
        return False
    return True


def _post_reduce_accumulate_async_cpu(
    reduce_output: torch.Tensor,
    padded_unsharded_sizes: Sequence[torch.Size],
    fsdp_params: Sequence[Any],
    world_size: int,
    post_reduce_stream: Any,
    *,
    accumulator: _AsyncCpuGradAccumulator | None = None,
    allow_cpu_reduce_for_test: bool = False,
    d2h_stream: Any = None,
    out_stream_box: list[Any] | None = None,
) -> Any:
    """Post-reduce view/offload/accumulate step using single-copy async pinned staging.

    Matches PyTorch 2.13 ``_fsdp_collectives.foreach_reduce`` lines 698-762
    bit-for-bit while:
      - routing eligible CPU-offload ``to_accumulate_grad`` (MB2+) params
        through one flat async D2H copy + single FIFO background FP32 ``add_``,
      - routing eligible fresh MB1 CPU-offload FP32 groups (both single-param
        ``len == 1`` and coalesced multi-param ``len >= 2``) through one flat
        async D2H with contiguous ``as_strided`` views, one shared
        ``grad_offload_event``, and GPU ``_foreach_norm`` L2 ``sum_sq`` caching
        so ``clip_grad_norm`` achieves 100% cache hits without CPU rescans,
      - optionally running D2H DMA on a dedicated ``d2h_stream`` decoupled from
        ``reduce_scatter_stream`` so IB ``ReduceScatter`` never stalls on PCIe5.
    Mixed groups (e.g. a hooked param in the same group) seamlessly route
    non-eligible params through the exact stock path.
    """
    can_use_flat_async = (
        reduce_output.dim() == 1
        and reduce_output.is_contiguous()
        and reduce_output.dtype == torch.float32
        and (reduce_output.device.type == "cuda" or allow_cpu_reduce_for_test)
    )

    async_entries: list[tuple[torch.Tensor, int, tuple[int, ...], tuple[int, ...], int]] = []
    mb1_nonempty: list[tuple[Any, int, int]] = []
    mb1_empty: list[tuple[Any, int]] = []
    prior_events: list[Any] = []
    seen_prior_event_ids: set[int] = set()
    stock_entries: list[tuple[Any, int]] = []

    flat_grad_offset = 0
    for padded_unsharded_size, fsdp_param in zip(padded_unsharded_sizes, fsdp_params):
        padded_sharded_numel = padded_unsharded_size.numel() // world_size
        if can_use_flat_async and _is_param_async_cpu_acc_eligible(
            fsdp_param,
            reduce_output.dtype,
            reduce_output.device.type,
            allow_cpu_reduce_for_test=allow_cpu_reduce_for_test,
        ):
            dst_local = fsdp_param.sharded_param.grad._local_tensor
            prior_ev = getattr(fsdp_param, "grad_offload_event", None)
            if prior_ev is not None:
                fsdp_param.grad_offload_event = None
                ev_id = id(prior_ev)
                if ev_id not in seen_prior_event_ids:
                    seen_prior_event_ids.add(ev_id)
                    prior_events.append(prior_ev)
            numel = dst_local.numel()
            if numel > 0:
                async_entries.append(
                    (
                        dst_local,
                        flat_grad_offset,
                        tuple(fsdp_param.sharded_size),
                        tuple(fsdp_param.contiguous_sharded_stride),
                        numel,
                    )
                )
        elif can_use_flat_async and _is_param_flat_fp32_d2h_eligible(
            fsdp_param,
            reduce_output.dtype,
            reduce_output.device.type,
            allow_cpu_reduce_for_test=allow_cpu_reduce_for_test,
        ):
            numel = int(fsdp_param.sharded_size.numel())
            if numel > 0:
                mb1_nonempty.append((fsdp_param, flat_grad_offset, numel))
            else:
                mb1_empty.append((fsdp_param, flat_grad_offset))
        else:
            stock_entries.append((fsdp_param, flat_grad_offset))
        flat_grad_offset += padded_sharded_numel

    use_d2h_stream = (
        d2h_stream is not None
        and reduce_output.device.type == "cuda"
        and d2h_stream != post_reduce_stream
        and (bool(async_entries) or bool(mb1_nonempty))
    )
    copy_stream = d2h_stream if use_d2h_stream else post_reduce_stream
    if use_d2h_stream:
        post_div_ev = post_reduce_stream.record_event()
        d2h_stream.wait_event(post_div_ev)

    if prior_events and hasattr(copy_stream, "wait_event"):
        for prior_ev in prior_events:
            copy_stream.wait_event(prior_ev)

    d2h_done_event: Any = None
    if async_entries:
        copy_start = min(entry[1] for entry in async_entries)
        copy_end = max(entry[1] + entry[4] for entry in async_entries)
        flat_src = reduce_output[copy_start:copy_end]
        rel_views: tuple[_ViewSpec, ...] = tuple(
            (dst_local, offset - copy_start, size, stride)
            for dst_local, offset, size, stride, _ in async_entries
        )
        acc = (
            get_async_cpu_grad_accumulator(create=True)
            if accumulator is None
            else accumulator
        )
        assert acc is not None
        if use_d2h_stream:
            d2h_ok = False
            try:
                with torch.cuda.stream(d2h_stream):
                    d2h_done_event = acc.enqueue(
                        flat_src,
                        rel_views,
                        record_event_fn=d2h_stream.record_event,
                        prior_events=prior_events,
                    )
                reduce_output.record_stream(d2h_stream)
                d2h_ok = True
            finally:
                if not d2h_ok:
                    d2h_stream.synchronize()
        else:
            d2h_done_event = acc.enqueue(
                flat_src,
                rel_views,
                record_event_fn=post_reduce_stream.record_event,
                prior_events=prior_events,
            )

    if mb1_empty:
        for fsdp_param, _ in mb1_empty:
            empty_local = torch.empty(fsdp_param.sharded_size, dtype=torch.float32, device="cpu")
            fsdp_param.sharded_param.grad = fsdp_param.to_sharded_dtensor(empty_local)

    if mb1_nonempty:
        copy_start = min(entry[1] for entry in mb1_nonempty)
        copy_end = max(entry[1] + entry[2] for entry in mb1_nonempty)
        copy_len = copy_end - copy_start
        # Compute exact per-param L2 sum-of-squares on GPU (post_reduce_stream, 8 TB/s HBM,
        # 1 fused _foreach_norm kernel, zero host sync) while reduce_output is still resident
        # on device so clip_grad_norm skips synchronous CPU FP32 DRAM rescans for both
        # single-param (len == 1) and coalesced multi-param (len >= 2) MB1 FP32 groups.
        mb1_sq_gpu: list[torch.Tensor] | None = None
        mb1_sq_event: Any = None
        if reduce_output.device.type == "cuda" or allow_cpu_reduce_for_test:
            gpu_slices = [
                reduce_output[offset : offset + numel]
                for _, offset, numel in mb1_nonempty
            ]
            gpu_norms = torch._foreach_norm(gpu_slices, ord=2.0)
            mb1_sq_gpu = [n_t.to(torch.float64).square() for n_t in gpu_norms]
            if reduce_output.device.type == "cuda":
                reduce_output.record_stream(post_reduce_stream)
            mb1_sq_event = (
                post_reduce_stream.record_event()
                if hasattr(post_reduce_stream, "record_event")
                else None
            )
        use_pinned = (
            reduce_output.device.type == "cuda"
            and all(bool(getattr(fp, "pin_memory", False)) for fp, _, _ in mb1_nonempty)
        )
        if use_pinned:
            _ensure_current_thread_numa_pinned()
            flat_cpu = torch.empty(
                (copy_len,),
                dtype=torch.float32,
                device="cpu",
                pin_memory=True,
            )
            if use_d2h_stream:
                d2h_ok = False
                try:
                    with torch.cuda.stream(d2h_stream):
                        flat_cpu.copy_(reduce_output[copy_start:copy_end], non_blocking=True)
                        mb1_d2h_ev = d2h_stream.record_event()
                    reduce_output.record_stream(d2h_stream)
                    d2h_ok = True
                finally:
                    if not d2h_ok:
                        d2h_stream.synchronize()
            else:
                flat_cpu.copy_(reduce_output[copy_start:copy_end], non_blocking=True)
                mb1_d2h_ev = post_reduce_stream.record_event()
            d2h_done_event = mb1_d2h_ev
        else:
            flat_cpu = reduce_output[copy_start:copy_end].to(
                torch.device("cpu"), non_blocking=False, copy=True
            )
            mb1_d2h_ev = None

        base_storage_offset = int(flat_cpu.storage_offset())
        for idx_mb1, (fsdp_param, offset, _) in enumerate(mb1_nonempty):
            local_g = torch.as_strided(
                flat_cpu,
                size=fsdp_param.sharded_size,
                stride=fsdp_param.contiguous_sharded_stride,
                storage_offset=base_storage_offset + (offset - copy_start),
            )
            fsdp_param.sharded_param.grad = fsdp_param.to_sharded_dtensor(local_g)
            if mb1_d2h_ev is not None:
                fsdp_param.grad_offload_event = mb1_d2h_ev
            if mb1_sq_gpu is not None:
                record_cpu_grad_l2_sum_sq(
                    local_g,
                    mb1_sq_gpu[idx_mb1],
                    ready_event=mb1_sq_event,
                )

    for fsdp_param, offset in stock_entries:
        new_sharded_grad = torch.as_strided(
            reduce_output,
            size=fsdp_param.sharded_size,
            stride=fsdp_param.contiguous_sharded_stride,
            storage_offset=offset,
        )
        to_accumulate_grad = fsdp_param.sharded_param.grad is not None
        if fsdp_param.offload_to_cpu:
            has_post_acc_grad_hook = bool(
                getattr(
                    fsdp_param.sharded_param,
                    "_post_accumulate_grad_hooks",
                    None,
                )
            )
            non_blocking = (
                fsdp_param.pin_memory
                and not to_accumulate_grad
                and not has_post_acc_grad_hook
            )
            new_sharded_grad = new_sharded_grad.to(
                torch.device("cpu"), non_blocking=non_blocking
            )
            if non_blocking:
                fsdp_param.grad_offload_event = post_reduce_stream.record_event()
        if to_accumulate_grad:
            if fsdp_param.offload_to_cpu:
                if accumulator is not None:
                    accumulator.drain()
                else:
                    drain_async_cpu_grad_acc()
            if not isinstance(fsdp_param.sharded_param.grad, DTensor):
                raise AssertionError(
                    f"Expected fsdp_param.sharded_param.grad to be DTensor, "
                    f"got {type(fsdp_param.sharded_param.grad)}"
                )
            fsdp_param.sharded_param.grad._local_tensor += new_sharded_grad
        else:
            new_sharded_dtensor_grad = fsdp_param.to_sharded_dtensor(new_sharded_grad)
            fsdp_param.sharded_param.grad = new_sharded_dtensor_grad
        for hook in (
            getattr(fsdp_param.sharded_param, "_post_accumulate_grad_hooks", {}) or {}
        ).values():
            hook(fsdp_param.sharded_param)

    if use_d2h_stream and d2h_done_event is not None:
        if not stock_entries:
            if out_stream_box is not None:
                out_stream_box[0] = d2h_stream
            return d2h_done_event
        post_reduce_stream.wait_event(d2h_done_event)
    if out_stream_box is not None:
        out_stream_box[0] = post_reduce_stream
    return post_reduce_stream.record_event()


def install_fsdp2_async_grad_acc_patch() -> dict[str, bool]:
    """Idempotently patch PyTorch 2.13 FSDP2 ``foreach_reduce`` and ``finalize_backward``."""
    status = {
        "foreach_reduce_patched": False,
        "finalize_backward_patched": False,
    }
    try:
        from torch.distributed.fsdp._fully_shard import (
            _fsdp_collectives as fsdp_collectives,
            _fsdp_param_group as fsdp_param_group,
        )
    except Exception:
        return status

    required_helpers = (
        "_raise_assert_with_print",
        "_get_gradient_divide_factors",
        "_get_device_handle",
        "_get_dim0_padded_size",
        "foreach_reduce_scatter_copy_in",
        "_div_if_needed",
        "_to_dtype_if_needed",
    )
    if all(hasattr(fsdp_collectives, name) for name in required_helpers):
        orig_foreach_reduce = fsdp_collectives.foreach_reduce
        if getattr(orig_foreach_reduce, "_fsdp2_async_grad_acc_patched", False):
            # Ensure _fsdp_param_group's direct binding stays synchronized too.
            if fsdp_param_group.foreach_reduce is not orig_foreach_reduce:
                fsdp_param_group.foreach_reduce = orig_foreach_reduce
            status["foreach_reduce_patched"] = True
        else:
            @torch.no_grad()
            @wraps(orig_foreach_reduce)
            def _patched_foreach_reduce(
                fsdp_params,
                unsharded_grads,
                reduce_scatter_group,
                reduce_scatter_stream,
                reduce_scatter_comm,
                orig_dtype,
                reduce_dtype,
                device,
                gradient_divide_factor,
                all_reduce_group,
                all_reduce_stream,
                all_reduce_grads,
                partial_reduce_output,
                all_reduce_hook,
                force_sum_reduction_for_comms: bool = False,
            ):
                # Fast-path bypass when HSDP defers all-reduce or when no param
                # qualifies for async pinned FP32 CPU accumulation.
                if (
                    not unsharded_grads
                    or device.type != "cuda"
                    or (all_reduce_group is not None and not all_reduce_grads)
                ):
                    return orig_foreach_reduce(
                        fsdp_params,
                        unsharded_grads,
                        reduce_scatter_group,
                        reduce_scatter_stream,
                        reduce_scatter_comm,
                        orig_dtype,
                        reduce_dtype,
                        device,
                        gradient_divide_factor,
                        all_reduce_group,
                        all_reduce_stream,
                        all_reduce_grads,
                        partial_reduce_output,
                        all_reduce_hook,
                        force_sum_reduction_for_comms,
                    )

                grad_dtype = unsharded_grads[0].dtype
                effective_out_dtype = orig_dtype or reduce_dtype or grad_dtype
                has_async_acc = effective_out_dtype == torch.float32 and any(
                    _is_param_async_cpu_acc_eligible(
                        fp,
                        effective_out_dtype,
                        device.type,
                    )
                    for fp in fsdp_params
                )
                mb1_flat_count = (
                    sum(
                        1
                        for fp in fsdp_params
                        if _is_param_flat_fp32_d2h_eligible(
                            fp,
                            effective_out_dtype,
                            device.type,
                        )
                        and int(fp.sharded_size.numel()) > 0
                    )
                    if (effective_out_dtype == torch.float32 and not has_async_acc)
                    else 0
                )
                if not has_async_acc and mb1_flat_count < 1:
                    return orig_foreach_reduce(
                        fsdp_params,
                        unsharded_grads,
                        reduce_scatter_group,
                        reduce_scatter_stream,
                        reduce_scatter_comm,
                        orig_dtype,
                        reduce_dtype,
                        device,
                        gradient_divide_factor,
                        all_reduce_group,
                        all_reduce_stream,
                        all_reduce_grads,
                        partial_reduce_output,
                        all_reduce_hook,
                        force_sum_reduction_for_comms,
                    )

                # Exact PyTorch 2.13 foreach_reduce collective path with async
                # pinned double-buffered post-reduce CPU accumulation.
                grad_dtypes = {grad.dtype for grad in unsharded_grads}
                if len(grad_dtypes) != 1:
                    fsdp_collectives._raise_assert_with_print(
                        f"FSDP reduce-scatter expects uniform gradient dtype but got {grad_dtypes}"
                    )
                resolved_reduce_dtype = reduce_dtype or grad_dtype
                (
                    predivide_factor,
                    postdivide_factor,
                    reduce_scatter_op,
                    all_reduce_op,
                ) = fsdp_collectives._get_gradient_divide_factors(
                    reduce_scatter_group,
                    all_reduce_group,
                    resolved_reduce_dtype,
                    device.type,
                    gradient_divide_factor,
                    force_sum_reduction_for_comms,
                )

                world_size = 1 if reduce_scatter_group is None else reduce_scatter_group.size()
                device_handle = fsdp_collectives._get_device_handle(device.type)
                current_stream = device_handle.current_stream()

                direct_rs_copied = False
                if (
                    world_size > 1
                    and any(fp.fsdp_placement.dim != 0 for fp in fsdp_params)
                    and all(
                        grad.dtype == resolved_reduce_dtype
                        and grad.is_contiguous()
                        and (grad.size(fp.fsdp_placement.dim) % world_size) == 0
                        for fp, grad in zip(fsdp_params, unsharded_grads)
                    )
                ):
                    fp8_ag_mod = sys.modules.get(
                        "invariant_kernel.integrations.veomni.fp8_all_gather"
                    )
                    direct_rs_fn = (
                        getattr(fp8_ag_mod, "_try_direct_rs_copy_in_shard_dim", None)
                        if fp8_ag_mod is not None
                        else None
                    )
                    if callable(direct_rs_fn):
                        padded_unsharded_sizes = tuple(grad.size() for grad in unsharded_grads)
                        reduce_scatter_input_numel = sum(s.numel() for s in padded_unsharded_sizes)
                        reduce_scatter_output_numel = reduce_scatter_input_numel // world_size
                        reduce_scatter_input = reduce_scatter_comm.allocate(
                            (reduce_scatter_input_numel,),
                            dtype=resolved_reduce_dtype,
                            device=device,
                        )
                        direct_rs_copied = bool(
                            direct_rs_fn(
                                fsdp_params,
                                unsharded_grads,
                                reduce_scatter_input,
                                world_size,
                            )
                        )

                if not direct_rs_copied:
                    if world_size > 1:
                        for i, (fsdp_param, unsharded_grad) in enumerate(
                            zip(fsdp_params, unsharded_grads)
                        ):
                            if (shard_dim := fsdp_param.fsdp_placement.dim) == 0:
                                continue
                            if unsharded_grad.size(shard_dim) % world_size != 0:
                                raise AssertionError(
                                    f"Shard({shard_dim}) requires even sharding: "
                                    f"{unsharded_grad.size()=} {world_size=}"
                                )
                            chunks = torch.chunk(unsharded_grad, world_size, dim=shard_dim)
                            unsharded_grads[i] = torch.cat(chunks, dim=0)

                    padded_unsharded_sizes = tuple(
                        fsdp_collectives._get_dim0_padded_size(grad.size(), world_size)
                        for grad in unsharded_grads
                    )
                    reduce_scatter_input_numel = sum(s.numel() for s in padded_unsharded_sizes)
                    reduce_scatter_output_numel = reduce_scatter_input_numel // world_size
                    reduce_scatter_input = reduce_scatter_comm.allocate(
                        (reduce_scatter_input_numel,),
                        dtype=resolved_reduce_dtype,
                        device=device,
                    )

                    fsdp_collectives.foreach_reduce_scatter_copy_in(
                        unsharded_grads, reduce_scatter_input, world_size
                    )
                unsharded_grads.clear()
                reduce_scatter_stream.wait_stream(current_stream)
                all_reduce_input = None
                all_reduce_event = None

                with device_handle.stream(reduce_scatter_stream):
                    reduce_output = reduce_scatter_comm.allocate(
                        (reduce_scatter_output_numel,),
                        dtype=resolved_reduce_dtype,
                        device=device,
                    )
                    fsdp_collectives._div_if_needed(reduce_scatter_input, predivide_factor)
                    if world_size > 1:
                        reduce_scatter_comm(
                            output_tensor=reduce_output,
                            input_tensor=reduce_scatter_input,
                            group=reduce_scatter_group,
                            op=reduce_scatter_op,
                        )
                    else:
                        if gradient_divide_factor is not None:
                            reduce_output.copy_(reduce_scatter_input / gradient_divide_factor)
                        else:
                            reduce_output.copy_(reduce_scatter_input)
                    reduce_scatter_event = reduce_scatter_stream.record_event()
                    post_reduce_stream = reduce_scatter_stream
                    if all_reduce_group is not None:
                        if partial_reduce_output is not None:
                            reduce_output += partial_reduce_output
                        post_reduce_stream = all_reduce_stream
                        if world_size >= 1:
                            all_reduce_stream.wait_stream(reduce_scatter_stream)
                        else:
                            all_reduce_stream.wait_stream(current_stream)
                        with device_handle.stream(all_reduce_stream):
                            dist.all_reduce(
                                reduce_output,
                                group=all_reduce_group,
                                op=all_reduce_op,
                            )
                            all_reduce_input = reduce_output
                            all_reduce_event = all_reduce_stream.record_event()

                if all_reduce_hook is not None:
                    post_reduce_stream = all_reduce_stream
                    all_reduce_stream.wait_stream(reduce_scatter_stream)
                    with device_handle.stream(all_reduce_stream):
                        all_reduce_hook(reduce_output)

                d2h_stream = _get_grad_d2h_stream(device) if device.type == "cuda" else None
                out_stream_box: list[Any] = [post_reduce_stream]
                with device_handle.stream(post_reduce_stream):
                    fsdp_collectives._div_if_needed(reduce_output, postdivide_factor)
                    reduce_output = fsdp_collectives._to_dtype_if_needed(
                        reduce_output, orig_dtype
                    )
                    post_reduce_event = _post_reduce_accumulate_async_cpu(
                        reduce_output=reduce_output,
                        padded_unsharded_sizes=padded_unsharded_sizes,
                        fsdp_params=fsdp_params,
                        world_size=world_size,
                        post_reduce_stream=post_reduce_stream,
                        d2h_stream=d2h_stream,
                        out_stream_box=out_stream_box,
                    )
                out_post_reduce_stream = out_stream_box[0]

                return (
                    reduce_scatter_input,
                    reduce_scatter_event,
                    out_post_reduce_stream,
                    post_reduce_event,
                    all_reduce_input,
                    all_reduce_event,
                    None,
                )

            _patched_foreach_reduce._fsdp2_async_grad_acc_patched = True
            _patched_foreach_reduce._original_foreach_reduce = orig_foreach_reduce
            fsdp_collectives.foreach_reduce = _patched_foreach_reduce
            fsdp_param_group.foreach_reduce = _patched_foreach_reduce
            status["foreach_reduce_patched"] = True

    param_group_cls = getattr(fsdp_param_group, "FSDPParamGroup", None)
    if param_group_cls is not None and hasattr(param_group_cls, "finalize_backward"):
        orig_finalize = param_group_cls.finalize_backward
        if getattr(orig_finalize, "_fsdp2_async_grad_acc_patched", False):
            status["finalize_backward_patched"] = True
        else:
            @wraps(orig_finalize)
            def _patched_finalize_backward(self):
                result = orig_finalize(self)
                drain_async_cpu_grad_acc()
                return result

            _patched_finalize_backward._fsdp2_async_grad_acc_patched = True
            _patched_finalize_backward._original_finalize_backward = orig_finalize
            param_group_cls.finalize_backward = _patched_finalize_backward
            status["finalize_backward_patched"] = True

    return status


# ---------------------------------------------------------------------------
# Component C.1 — Fast CPU AdamW(fused=True, foreach=False) + Thread Scoping
# ---------------------------------------------------------------------------


def _cpu_fused_adamw_supported() -> bool:
    try:
        from torch.utils._foreach_utils import _get_fused_kernels_supported_devices

        return "cpu" in _get_fused_kernels_supported_devices()
    except Exception:
        return False


def _is_cpu_param_group(pg: dict[str, Any]) -> bool:
    params = pg.get("params")
    if not params:
        return False
    return all(isinstance(p, torch.Tensor) and p.device.type == "cpu" for p in params)


def _is_cpu_fused_adamw_eligible(pg: dict[str, Any]) -> bool:
    if not _cpu_fused_adamw_supported():
        return False
    if pg.get("differentiable", False) or pg.get("capturable", False):
        return False
    params = pg.get("params") or ()
    if not params:
        return False
    return all(
        isinstance(p, torch.Tensor)
        and p.device.type == "cpu"
        and torch.is_floating_point(p)
        and not torch.is_complex(p)
        for p in params
    )


def _step_sync_with_deferred_clip(
    self_opt: Any,
    orig_step_fn: Callable[..., Any],
    args: tuple[Any, ...],
    kwargs: dict[str, Any],
    *,
    wrap_threads: bool,
) -> Any:
    """Synchronous ``step()`` fusing active deferred clips & mixed-dtype BF16 grad/state AVX-512."""
    has_closure = (len(args) > 0 and args[0] is not None) or (
        kwargs.get("closure", None) is not None
    )
    has_mixed = (not has_closure) and _optimizer_has_mixed_cpu_grad_or_state(self_opt)
    if has_closure or (not _has_active_deferred_clips() and not has_mixed):
        if has_closure:
            _materialize_active_deferred_clips_for_optimizer(self_opt)
            _promote_mixed_cpu_grads_and_states_for_stock_step(self_opt)
            orig_closure = (
                args[0]
                if (len(args) > 0 and args[0] is not None)
                else kwargs.get("closure", None)
            )
            if callable(orig_closure):
                def _wrapped_closure(*c_args: Any, **c_kwargs: Any) -> Any:
                    res = orig_closure(*c_args, **c_kwargs)
                    _materialize_active_deferred_clips_for_optimizer(self_opt)
                    _promote_mixed_cpu_grads_and_states_for_stock_step(self_opt)
                    return res

                if len(args) > 0 and args[0] is not None:
                    args = (_wrapped_closure, *args[1:])
                else:
                    kwargs = dict(kwargs)
                    kwargs["closure"] = _wrapped_closure
        if wrap_threads:
            with _scoped_cpu_threads():
                for leaf in _iter_leaf_adamw_optimizers(self_opt):
                    _preinit_cpu_adamw_states_with_hugepage(leaf, force_param_dtype=True)
                return orig_step_fn(*args, **kwargs)
        return orig_step_fn(*args, **kwargs)

    is_multi = hasattr(self_opt, "optimizers_dict") and isinstance(
        self_opt.optimizers_dict, dict
    )
    all_leaves = list(self_opt.optimizers_dict.values()) if is_multi else [self_opt]
    if _has_optimizer_step_hooks(self_opt):
        _materialize_active_deferred_clips_for_optimizer(self_opt)
        _promote_mixed_cpu_grads_and_states_for_stock_step(self_opt)
        if wrap_threads:
            with _scoped_cpu_threads():
                for leaf in _iter_leaf_adamw_optimizers(self_opt):
                    _preinit_cpu_adamw_states_with_hugepage(leaf, force_param_dtype=True)
                return orig_step_fn(*args, **kwargs)
        return orig_step_fn(*args, **kwargs)

    sync_clipped_specs: list[_ForwardAdamWParamSpec] = []
    any_remaining = False
    for leaf in all_leaves:
        if (
            not isinstance(leaf, torch.optim.AdamW)
            or _has_optimizer_step_hooks(leaf)
            or getattr(leaf, "grad_scale", None) is not None
            or getattr(leaf, "found_inf", None) is not None
        ):
            _materialize_active_deferred_clips_for_optimizer(leaf)
            _promote_mixed_cpu_grads_and_states_for_stock_step(leaf)
            any_remaining = True
            continue
        for pg in leaf.param_groups:
            pg_hparams: tuple[
                float | torch.Tensor, float, float, float, float, bool, bool
            ] | None = None
            for p in pg.get("params") or ():
                if not isinstance(p, torch.Tensor):
                    continue
                g = p.grad
                if g is None:
                    continue
                elig = _is_cpu_fused_param_and_grad_eligible(pg, p, g)
                if elig is None:
                    any_remaining = True
                    continue
                local_p, local_g = elig
                clip_coef = _pop_active_deferred_clip_for_param(p)
                if clip_coef is None and not _param_uses_mixed_cpu_adamw(
                    leaf, pg, p, local_p, local_g
                ):
                    any_remaining = True
                    continue
                if pg_hparams is None:
                    pg_hparams = _snapshot_param_group_hyperparams(pg)
                p.grad = None
                sync_clipped_specs.append(
                    (
                        leaf,
                        pg,
                        p,
                        local_p,
                        g,
                        local_g,
                        pg_hparams[0],
                        pg_hparams[1],
                        pg_hparams[2],
                        pg_hparams[3],
                        pg_hparams[4],
                        pg_hparams[5],
                        pg_hparams[6],
                        clip_coef,
                    )
                )

    if sync_clipped_specs:
        with _SYNC_CLIP_SCRATCH_LOCK:
            try:
                if wrap_threads:
                    with _scoped_cpu_threads():
                        _run_fused_adamw_param_specs(
                            sync_clipped_specs,
                            _SYNC_CLIP_SCRATCH,
                            avx512_threads=_optimal_avx512_pipelined_threads(),
                        )
                else:
                    _run_fused_adamw_param_specs(sync_clipped_specs, _SYNC_CLIP_SCRATCH)
            finally:
                for spec in sync_clipped_specs:
                    _release_persistent_bf16_grad_slot(spec[4])

    if any_remaining or not sync_clipped_specs:
        _materialize_active_deferred_clips_for_optimizer(self_opt)
        _promote_mixed_cpu_grads_and_states_for_stock_step(self_opt, only_with_grad=True)
        if wrap_threads:
            with _scoped_cpu_threads():
                for leaf in _iter_leaf_adamw_optimizers(self_opt):
                    _preinit_cpu_adamw_states_with_hugepage(leaf, force_param_dtype=True)
                return orig_step_fn(*args, **kwargs)
        return orig_step_fn(*args, **kwargs)

    for leaf in all_leaves:
        try:
            leaf._opt_called = True
        except Exception:
            pass
    return None


def _wrap_optimizer_cpu_offload_methods(opt: Any, *, wrap_threads: bool = True) -> bool:
    """Idempotently wrap ``step``, ``zero_grad``, ``state_dict``, and ``load_state_dict``.

    Binds wrappers via ``types.MethodType`` so PyTorch's ``LRScheduler``
    ``patch_track_step_called`` (which reads ``opt.step.__func__``) works
    seamlessly when a scheduler is constructed after ``configure_cpu_offload_adamw``.
    """
    wrapped_any = False

    step_fn = getattr(opt, "step", None)
    if callable(step_fn) and not getattr(step_fn, "_cpu_offload_opt_wrapped", False):
        @wraps(step_fn)
        def _wrapped_step(self_opt, *args, **kwargs):
            drain_async_cpu_grad_acc()
            fwd_exec = getattr(self_opt, "_cpu_offload_fwd_pipelined_executor", None)
            has_closure = (len(args) > 0 and args[0] is not None) or (
                kwargs.get("closure", None) is not None
            )

            if (
                isinstance(fwd_exec, _ForwardPipelinedCpuAdamWExecutor)
                and fwd_exec.enabled
                and _FSDP2_FORWARD_HOOKS_INSTALLED
                and not has_closure
                and not _has_optimizer_step_hooks(self_opt)
            ):
                is_multi = hasattr(self_opt, "optimizers_dict") and isinstance(
                    self_opt.optimizers_dict, dict
                )
                candidates = list(self_opt.optimizers_dict.values()) if is_multi else [self_opt]
                eligible_leaves: list[torch.optim.AdamW] = []
                fallback_leaves: list[Any] = []
                for leaf in candidates:
                    if (
                        isinstance(leaf, torch.optim.AdamW)
                        and not _has_optimizer_step_hooks(leaf)
                        and getattr(leaf, "grad_scale", None) is None
                        and getattr(leaf, "found_inf", None) is None
                    ):
                        eligible_leaves.append(leaf)
                    else:
                        fallback_leaves.append(leaf)
                if eligible_leaves:
                    fwd_exec.submit_step(
                        eligible_leaves,
                        fallback_leaves=fallback_leaves,
                    )
                    return None

            had_bwd_stepped = False
            if isinstance(fwd_exec, _ForwardPipelinedCpuAdamWExecutor):
                if fwd_exec.has_speculative_jobs():
                    fwd_exec.abort_speculative_jobs(invalidate_fp8=True)
                if has_closure and fwd_exec.has_bwd_stepped_params():
                    fwd_exec.drain()
                    fwd_exec.reset_backward_step_state()
                    raise RuntimeError(
                        "Cannot invoke optimizer.step(closure=...) after backward-overlapped "
                        "CPU AdamW already stepped parameters in the current step."
                    )
                fwd_exec.drain()
                with fwd_exec._lock:
                    bwd_stepped_ids = set(fwd_exec._bwd_stepped_param_ids)
                had_bwd_stepped = bool(bwd_stepped_ids or fwd_exec.has_bwd_stepped_params())
                if bwd_stepped_ids:
                    for leaf in _iter_leaf_adamw_optimizers(self_opt):
                        for pg in leaf.param_groups:
                            for p in pg.get("params") or ():
                                if (
                                    isinstance(p, torch.Tensor)
                                    and p.grad is not None
                                    and id(p) in bwd_stepped_ids
                                ):
                                    fwd_exec.reset_backward_step_state()
                                    raise RuntimeError(
                                        "Parameter already received a backward-overlapped CPU "
                                        "AdamW update in the current step and then accumulated a "
                                        "second gradient before optimizer.step(); "
                                        "backward_overlapped_cpu_adamw requires grad_accum == 1 "
                                        "and single-use parameters."
                                    )
            try:
                return _step_sync_with_deferred_clip(
                    self_opt,
                    step_fn,
                    args,
                    kwargs,
                    wrap_threads=wrap_threads,
                )
            finally:
                if had_bwd_stepped and isinstance(fwd_exec, _ForwardPipelinedCpuAdamWExecutor):
                    fwd_exec.reset_backward_step_state()

        _wrapped_step._cpu_offload_opt_wrapped = True
        _wrapped_step._original_step = step_fn
        opt.step = types.MethodType(_wrapped_step, opt)
        wrapped_any = True

    zero_grad_fn = getattr(opt, "zero_grad", None)
    if callable(zero_grad_fn) and not getattr(zero_grad_fn, "_cpu_offload_opt_wrapped", False):
        @wraps(zero_grad_fn)
        def _wrapped_zero_grad(self_opt, *args, **kwargs):
            # Drain only async grad accumulation (NOT forward-pipelined AdamW,
            # whose detached p.grad is already None so zero_grad stays instant!).
            drain_async_cpu_grad_acc()
            fwd_exec = getattr(self_opt, "_cpu_offload_fwd_pipelined_executor", None)
            if isinstance(fwd_exec, _ForwardPipelinedCpuAdamWExecutor):
                if fwd_exec.has_speculative_jobs():
                    fwd_exec.abort_speculative_jobs(invalidate_fp8=True)
                if fwd_exec.has_bwd_stepped_params():
                    fwd_exec.drain()
                    fwd_exec.reset_backward_step_state()
            _discard_active_deferred_clips_for_optimizer(self_opt)
            _release_optimizer_persistent_bf16_grad_slots(self_opt)
            return zero_grad_fn(*args, **kwargs)

        _wrapped_zero_grad._cpu_offload_opt_wrapped = True
        _wrapped_zero_grad._original_zero_grad = zero_grad_fn
        opt.zero_grad = types.MethodType(_wrapped_zero_grad, opt)
        wrapped_any = True

    for sd_attr in ("state_dict", "load_state_dict", "_sparse_state_dict"):
        orig_sd = getattr(opt, sd_attr, None)
        if callable(orig_sd) and not getattr(orig_sd, "_cpu_offload_opt_wrapped", False):
            def _make_sd_wrapper(
                fn: Callable[..., Any],
                *,
                is_load: bool,
            ) -> Callable[..., Any]:
                @wraps(fn)
                def _wrapped_sd(self_opt, *args, **kwargs):
                    drain_async_cpu_grad_acc()
                    if is_load:
                        reset_speculative_backward_state(self_opt)
                    else:
                        abort_speculative_backward_cpu_adamw(self_opt, invalidate_fp8=True)
                        drain_forward_pipelined_cpu_adamw(self_opt)
                    res = fn(*args, **kwargs)
                    if is_load:
                        reset_speculative_backward_state(self_opt)
                    return res

                _wrapped_sd._cpu_offload_opt_wrapped = True
                _wrapped_sd._original_state_dict_fn = fn
                return _wrapped_sd

            setattr(
                opt,
                sd_attr,
                types.MethodType(_make_sd_wrapper(orig_sd, is_load=(sd_attr == "load_state_dict")), opt),
            )
            wrapped_any = True

    return wrapped_any


def enable_precision_aware_cpu_adamw_states(
    optimizer: Any,
    *,
    state_dtype: torch.dtype | None = torch.bfloat16,
    exclude_param_ids: Sequence[int] | set[int] | frozenset[int] = (),
) -> int:
    """Configure precision-aware CPU ``AdamW`` optimizer moment dtype (e.g. BF16 ``exp_avg``/``exp_avg_sq``).

    Leaves FP32 master parameters untouched in FP32, leaves GPU param groups
    untouched, and keeps any parameter in ``exclude_param_ids`` (e.g. FP32
    router gates, indexer ``weights_proj``, and 1D norms/biases) in exact FP32.
    When ``state_dtype=torch.bfloat16``, ``exp_avg`` and ``exp_avg_sq`` are
    stored in BF16 with deterministic counter-based AVX-512 stochastic rounding,
    cutting CPU AdamW DDR5 traffic from ``28 B/param`` to ``18 B/param`` (with
    BF16 grads) and halving host optimizer state RAM.
    """
    if optimizer is None:
        return 0
    if state_dtype not in (None, torch.bfloat16, torch.float32):
        raise ValueError(f"Unsupported CPU AdamW state_dtype: {state_dtype}")
    excl_frozen = frozenset(int(pid) for pid in exclude_param_ids)
    updated_groups = 0
    for leaf_opt in _iter_leaf_adamw_optimizers(optimizer):
        for pg in leaf_opt.param_groups:
            params = pg.get("params")
            if not params or not any(
                isinstance(p, torch.Tensor) and p.device.type == "cpu" for p in params
            ):
                continue
            if state_dtype is torch.bfloat16:
                pg["_cpu_offload_state_dtype"] = torch.bfloat16
                if excl_frozen:
                    prev = pg.get("_cpu_offload_fp32_state_param_ids") or frozenset()
                    pg["_cpu_offload_fp32_state_param_ids"] = prev | excl_frozen
            else:
                pg.pop("_cpu_offload_state_dtype", None)
                pg.pop("_cpu_offload_fp32_state_param_ids", None)
            updated_groups += 1
    return updated_groups


def summarize_cpu_offload_adamw_state_config(optimizer: Any) -> dict[str, Any]:
    """Return a read-only summary of CPU-offloaded AdamW moment dtype & AVX-512 configuration."""
    bf16_params = 0
    fp32_params = 0
    other_params = 0
    bf16_elems = 0
    fp32_elems = 0
    other_elems = 0
    cpu_param_groups = 0
    bf16_param_groups = 0
    leaf_count = 0
    fused_leaves = 0
    fwd_pipe_leaves = 0
    bwd_overlap_enabled = False
    bwd_overlapped_units = 0
    bwd_overlapped_params = 0
    spec_enqueued_params = 0
    spec_committed_params = 0
    spec_aborted_params = 0
    spec_shadow_bytes = 0
    spec_threads_reported: int | None = None
    seen_exec_ids: set[int] = set()

    for leaf_opt in _iter_leaf_adamw_optimizers(optimizer):
        leaf_count += 1
        leaf_fused = False
        ex = getattr(leaf_opt, "_cpu_offload_fwd_pipelined_executor", None)
        if isinstance(ex, _ForwardPipelinedCpuAdamWExecutor) and ex.enabled:
            fwd_pipe_leaves += 1
            if id(ex) not in seen_exec_ids:
                seen_exec_ids.add(id(ex))
                if ex.backward_overlap_enabled:
                    bwd_overlap_enabled = True
                with ex._lock:
                    bwd_overlapped_units += int(ex._bwd_overlapped_enqueued_units)
                    bwd_overlapped_params += int(ex._bwd_overlapped_enqueued_params)
                    spec_enqueued_params += int(ex._spec_enqueued_params)
                    spec_committed_params += int(ex._spec_committed_params)
                    spec_aborted_params += int(ex._spec_aborted_params)
                    spec_shadow_bytes += int(ex._spec_shadow_allocated_bytes)
                    if ex._spec_threads_override is not None and spec_threads_reported is None:
                        spec_threads_reported = int(ex._spec_threads_override)
        for pg in leaf_opt.param_groups:
            params = pg.get("params") or ()
            cpu_ps = [p for p in params if isinstance(p, torch.Tensor) and p.device.type == "cpu"]
            if not cpu_ps:
                continue
            cpu_param_groups += 1
            if pg.get("fused") is True:
                leaf_fused = True
            if pg.get("_cpu_offload_state_dtype", None) is torch.bfloat16:
                bf16_param_groups += 1
            for p in cpu_ps:
                local_p = _unwrap_local_tensor(p)
                n = int(local_p.numel())
                st = leaf_opt.state.get(p)
                if st and "exp_avg" in st:
                    eff_dtype = _unwrap_local_tensor(st["exp_avg"]).dtype
                else:
                    req = _resolve_cpu_adamw_state_dtype(pg, p)
                    eff_dtype = local_p.dtype if req is None else req
                if eff_dtype is torch.bfloat16:
                    bf16_params += 1
                    bf16_elems += n
                elif eff_dtype is torch.float32:
                    fp32_params += 1
                    fp32_elems += n
                else:
                    other_params += 1
                    other_elems += n
        if leaf_fused:
            fused_leaves += 1

    total_elems = bf16_elems + fp32_elems + other_elems
    if bf16_params > 0 and fp32_params == 0 and other_params == 0:
        state_dtype = "bfloat16"
    elif bf16_params > 0:
        state_dtype = "bfloat16_mixed_fp32_small"
    elif fp32_params > 0:
        state_dtype = "float32"
    else:
        state_dtype = "none"

    return {
        "state_dtype": state_dtype,
        "leaf_optimizers": leaf_count,
        "fused_leaves": fused_leaves,
        "forward_pipelined_leaves": fwd_pipe_leaves,
        "cpu_param_groups": cpu_param_groups,
        "bf16_param_groups": bf16_param_groups,
        "bf16_state_params": bf16_params,
        "fp32_state_params": fp32_params,
        "bf16_state_elems": bf16_elems,
        "fp32_state_elems": fp32_elems,
        "bf16_state_elems_pct": (100.0 * bf16_elems / total_elems) if total_elems > 0 else 0.0,
        "avx512_loaded": _get_avx512_cpu_offload_lib() is not None,
        "avx512_threads": _optimal_avx512_pipelined_threads(),
        "speculative_avx512_threads": (
            _optimal_speculative_avx512_threads()
            if spec_threads_reported is None
            else spec_threads_reported
        ),
        "backward_overlap_enabled": bwd_overlap_enabled,
        "backward_overlapped_units": bwd_overlapped_units,
        "backward_overlapped_params": bwd_overlapped_params,
        "speculative_enqueued_params": spec_enqueued_params,
        "speculative_committed_params": spec_committed_params,
        "speculative_aborted_params": spec_aborted_params,
        "speculative_shadow_gib": spec_shadow_bytes / (1024**3),
    }


def configure_cpu_offload_adamw(
    optimizer: Any,
    *,
    forward_pipelined_step: bool = True,
    state_dtype: torch.dtype | None = None,
    fp32_state_param_ids: Sequence[int] | set[int] | frozenset[int] = (),
) -> dict[str, int]:
    """Configure CPU-offloaded ``AdamW`` (flat or ``MultiOptimizer``) for fast CPU execution.

    For every ``torch.optim.AdamW`` param group whose parameters reside on CPU
    (including CPU ``DTensor``s):
    - Applies GPU-local NUMA socket physical-core affinity (zero env vars).
    - Sets ``fused=True, foreach=False`` when eligible under PyTorch 2.13 CPU
      fused kernels (real floating-point CPU params, ``differentiable=False``,
      ``capturable=False``).
    - Otherwise sets ``fused=False, foreach=False`` so multi-tensor ``foreach``
      never allocates full-model temporary buffers in host RAM.
    - Idempotently wraps ``step``, ``zero_grad``, ``state_dict``, and
      ``load_state_dict`` with physical-core thread scoping, THP state init,
      and fail-safe drains.
    - When ``forward_pipelined_step=True`` (default), installs FSDP2
      ``pre_forward`` / ``unshard`` / ``_to_sharded`` + DCP guards and attaches
      a :class:`_ForwardPipelinedCpuAdamWExecutor` so FSDP2 ``offload_to_cpu``
      parameters execute CPU ``AdamW`` asynchronously in **Forward Execution
      Order** overlapped with step ``t+1``'s GPU forward pass (100% 0-ULP
      compatible with multi-microbatch grad accumulation, global
      ``clip_grad_norm_``, and ``LRScheduler.step()``). Non-FSDP2 / un-sharded /
      GPU / hooked parameters always step synchronously inside ``opt.step()``.
    """
    summary = {
        "fused_enabled": 0,
        "foreach_disabled": 0,
        "fallback_single_tensor": 0,
        "optimizers_wrapped": 0,
        "forward_pipelined_leaves": 0,
    }
    if optimizer is None:
        return summary

    apply_gpu_numa_affinity(all_threads=True)

    is_multi = hasattr(optimizer, "optimizers_dict") and isinstance(
        optimizer.optimizers_dict, dict
    )
    leaf_opts = list(optimizer.optimizers_dict.values()) if is_multi else [optimizer]

    any_cpu_leaf = False
    cpu_fused_leaf_count = 0
    for leaf_opt in leaf_opts:
        if not isinstance(leaf_opt, torch.optim.AdamW):
            continue
        leaf_has_cpu = False
        leaf_uses_fused = False
        for pg in leaf_opt.param_groups:
            if not _is_cpu_param_group(pg):
                continue
            leaf_has_cpu = True
            if pg.get("foreach", None) in (True, None):
                summary["foreach_disabled"] += 1
            if _is_cpu_fused_adamw_eligible(pg):
                if pg.get("fused", None) is not True:
                    summary["fused_enabled"] += 1
                pg["fused"] = True
                pg["foreach"] = False
                leaf_uses_fused = True
                for p in pg["params"]:
                    if (
                        isinstance(p, torch.Tensor)
                        and p.device.type == "cpu"
                        and p.dtype is torch.float32
                    ):
                        setattr(p, "_fsdp2_cpu_offload_bf16_grad_ok", True)
            else:
                pg["fused"] = False
                pg["foreach"] = False
                summary["fallback_single_tensor"] += 1

        if leaf_uses_fused:
            leaf_opt._step_supports_amp_scaling = True
            cpu_fused_leaf_count += 1
        if leaf_has_cpu:
            any_cpu_leaf = True
            if _wrap_optimizer_cpu_offload_methods(leaf_opt, wrap_threads=True):
                summary["optimizers_wrapped"] += 1

    if is_multi and any_cpu_leaf:
        if _wrap_optimizer_cpu_offload_methods(optimizer, wrap_threads=True):
            summary["optimizers_wrapped"] += 1

    if any_cpu_leaf:
        if state_dtype is not None:
            enable_precision_aware_cpu_adamw_states(
                optimizer,
                state_dtype=state_dtype,
                exclude_param_ids=fp32_state_param_ids,
            )
        if forward_pipelined_step:
            install_fsdp2_forward_pipeline_patch()
        _attach_forward_pipelined_executor(optimizer, enabled=bool(forward_pipelined_step))
        if forward_pipelined_step and _FSDP2_FORWARD_HOOKS_INSTALLED:
            summary["forward_pipelined_leaves"] = cpu_fused_leaf_count

    return summary


# ---------------------------------------------------------------------------
# Component C.2 — Fast MKL torch.dot CPU clip_grad_norm_ (Skip mul_(1.0))
# ---------------------------------------------------------------------------


_SMALL_CPU_DOT_MAX_ELEMS: int = 1_048_576  # 4 MiB FP32: run single-threaded to avoid OpenMP barrier stalls


def _extract_local_grad(grad: torch.Tensor) -> torch.Tensor:
    if isinstance(grad, DTensor):
        grad = grad.to_local()
    return grad.detach()


def _has_any_cpu_grad(params: Sequence[Any]) -> bool:
    for p in params:
        g = getattr(p, "grad", None)
        if g is not None and g.device.type == "cpu":
            return True
    return False


def install_fast_cpu_clip_grad_norm_patch() -> dict[str, bool]:
    """Idempotently accelerate CPU-offloaded ``clip_grad_norm_`` (MKL dot + skip ``mul_(1.0)``)."""
    status = {
        "torch_get_total_norm_patched": False,
        "torch_clip_grads_with_norm_patched": False,
        "veomni_local_pth_sum_patched": False,
        "veomni_local_max_patched": False,
    }

    # 1. Patch torch.nn.utils.get_total_norm (and clip_grad._get_total_norm) +
    #    torch.nn.utils.clip_grads_with_norm_ (and clip_grad._clip_grads_with_norm_)
    #    so CPU-resident grads drain pending async work, materialize any active
    #    deferred clip before a second norm query, skip redundant g.mul_(1.0) when
    #    clip_coef >= 1.0, and defer scaling inside deferred_cpu_grad_clip(opt).
    #    GPU-only grads pass straight through untouched with zero GPU->CPU sync.
    from torch.nn import utils as nn_utils
    from torch.nn.utils import clip_grad as clip_grad_mod

    orig_get_total_norm = getattr(nn_utils, "get_total_norm", None)
    if callable(orig_get_total_norm):
        if getattr(orig_get_total_norm, "_fast_cpu_clip_grad_norm_patched", False):
            if getattr(clip_grad_mod, "_get_total_norm", None) is not orig_get_total_norm:
                clip_grad_mod._get_total_norm = orig_get_total_norm
            status["torch_get_total_norm_patched"] = True
        else:
            @torch.no_grad()
            @wraps(orig_get_total_norm)
            def _fast_get_total_norm(
                tensors,
                norm_type: float = 2.0,
                error_if_nonfinite: bool = False,
                foreach: bool | None = None,
            ) -> torch.Tensor:
                if isinstance(tensors, torch.Tensor):
                    tensors_list = [tensors]
                else:
                    tensors_list = list(tensors)
                if not any(isinstance(t, torch.Tensor) and t.device.type == "cpu" for t in tensors_list):
                    return orig_get_total_norm(
                        tensors_list,
                        norm_type=norm_type,
                        error_if_nonfinite=error_if_nonfinite,
                        foreach=foreach,
                    )
                drain_async_cpu_grad_acc()
                drain_forward_pipelined_cpu_adamw(committed_only=True)
                _materialize_all_active_deferred_clips()
                with _scoped_cpu_threads():
                    return orig_get_total_norm(
                        tensors_list,
                        norm_type=norm_type,
                        error_if_nonfinite=error_if_nonfinite,
                        foreach=foreach,
                    )

            _fast_get_total_norm._fast_cpu_clip_grad_norm_patched = True
            _fast_get_total_norm._original_get_total_norm = orig_get_total_norm
            nn_utils.get_total_norm = _fast_get_total_norm
            if hasattr(clip_grad_mod, "_get_total_norm"):
                clip_grad_mod._get_total_norm = _fast_get_total_norm
            status["torch_get_total_norm_patched"] = True

    orig_clip_grads = nn_utils.clip_grads_with_norm_
    if getattr(orig_clip_grads, "_fast_cpu_clip_grad_norm_patched", False):
        if clip_grad_mod._clip_grads_with_norm_ is not orig_clip_grads:
            clip_grad_mod._clip_grads_with_norm_ = orig_clip_grads
        status["torch_clip_grads_with_norm_patched"] = True
    else:
        @torch.no_grad()
        @wraps(orig_clip_grads)
        def _fast_clip_grads_with_norm_(
            parameters,
            max_norm: float,
            total_norm: torch.Tensor,
            foreach: bool | None = None,
        ) -> None:
            if isinstance(parameters, torch.Tensor):
                params_list = [parameters]
            else:
                params_list = list(parameters)
            _assert_no_backward_overlapped_stepped_params(
                params_list, context="clip_grads_with_norm_"
            )
            grads = [p.grad for p in params_list if p.grad is not None]
            if not grads:
                return

            if not any(g.device.type == "cpu" for g in grads):
                return orig_clip_grads(params_list, max_norm, total_norm, foreach=foreach)

            drain_async_cpu_grad_acc()
            drain_forward_pipelined_cpu_adamw(committed_only=True)

            if isinstance(total_norm, DTensor):
                norm_tensor = total_norm.full_tensor()
            elif isinstance(total_norm, torch.Tensor):
                norm_tensor = total_norm
            else:
                norm_tensor = torch.tensor(float(total_norm), dtype=torch.float32)

            clip_coef = float(max_norm) / (norm_tensor + 1e-6)
            clip_coef_f = float(clip_coef.item())
            if not math.isnan(clip_coef_f) and clip_coef_f >= 1.0:
                # Unclipped: skip mul_(1.0) completely (0 DRAM reads/writes on CPU)
                # and preserve in-flight speculative backward CPU AdamW jobs.
                return

            # Clipped or non-finite: abort speculative unclipped backward jobs immediately (<1 ms)
            # so untouched original (p, m, v) receive the exact clipped update or clean skip.
            abort_speculative_backward_cpu_adamw(invalidate_fp8=True)

            clip_coef_clamped = torch.clamp(clip_coef, max=1.0)
            coef_cpu = clip_coef_clamped.to(device="cpu", dtype=torch.float32)
            deferred_scope = _get_active_deferred_clip_scope()

            immediate_cpu_grads: list[torch.Tensor] = []
            non_cpu_params: list[torch.Tensor] = []
            for p in params_list:
                g = p.grad
                if g is None:
                    continue
                if g.device.type == "cpu":
                    if deferred_scope is not None and deferred_scope.can_defer_param(p, g):
                        deferred_scope.defer_param(p, g, coef_cpu)
                    else:
                        immediate_cpu_grads.append(g)
                else:
                    non_cpu_params.append(p)

            if immediate_cpu_grads:
                with _scoped_cpu_threads():
                    for g in immediate_cpu_grads:
                        g.mul_(coef_cpu)

            if non_cpu_params:
                orig_clip_grads(non_cpu_params, max_norm, total_norm, foreach=foreach)

        _fast_clip_grads_with_norm_._fast_cpu_clip_grad_norm_patched = True
        _fast_clip_grads_with_norm_._original_clip_grads_with_norm_ = orig_clip_grads
        nn_utils.clip_grads_with_norm_ = _fast_clip_grads_with_norm_
        clip_grad_mod._clip_grads_with_norm_ = _fast_clip_grads_with_norm_
        status["torch_clip_grads_with_norm_patched"] = True

    # 2. Patch VeOmni's FSDP2 _local_pth_sum and _local_max (fail-open if veomni
    #    is unavailable or minimally mocked in isolated unit tests).
    #    Note: veomni.distributed.fsdp2.__init__ re-exports the *function*
    #    ``clip_grad_norm``, so we must load the submodule via import_module.
    try:
        veomni_clip_mod = importlib.import_module("veomni.distributed.fsdp2.clip_grad_norm")
    except Exception:
        return status

    orig_cpu_offload_clip = getattr(veomni_clip_mod, "_cpu_offload_fsdp2_clip_grad_norm", None)
    if callable(orig_cpu_offload_clip) and not getattr(
        orig_cpu_offload_clip, "_fast_cpu_clip_grad_norm_patched", False
    ):
        @torch.no_grad()
        @wraps(orig_cpu_offload_clip)
        def _guarded_cpu_offload_clip(model, *args, **kwargs):
            if _HAS_PENDING_BWD_STEPPED_PARAMS:
                drain_async_cpu_grad_acc()
                params_iter = model.parameters() if hasattr(model, "parameters") else None
                _assert_no_backward_overlapped_stepped_params(
                    params_iter, context="veomni.clip_grad_norm"
                )
            return orig_cpu_offload_clip(model, *args, **kwargs)

        _guarded_cpu_offload_clip._fast_cpu_clip_grad_norm_patched = True
        _guarded_cpu_offload_clip._original_cpu_offload_clip = orig_cpu_offload_clip
        veomni_clip_mod._cpu_offload_fsdp2_clip_grad_norm = _guarded_cpu_offload_clip

    orig_ep_clip = getattr(veomni_clip_mod, "extra_parallel_fsdp2_clip_grad_norm", None)
    if callable(orig_ep_clip) and not getattr(
        orig_ep_clip, "_fast_cpu_clip_grad_norm_patched", False
    ):
        @torch.no_grad()
        @wraps(orig_ep_clip)
        def _guarded_ep_clip(model, *args, **kwargs):
            if _HAS_PENDING_BWD_STEPPED_PARAMS:
                drain_async_cpu_grad_acc()
                ep_groups = getattr(model, "_extra_parallel_param_groups", None)
                if isinstance(ep_groups, dict):
                    params_iter = (p for grp in ep_groups.values() for p in grp)
                elif hasattr(model, "parameters"):
                    params_iter = model.parameters()
                else:
                    params_iter = None
                _assert_no_backward_overlapped_stepped_params(
                    params_iter, context="veomni.clip_grad_norm"
                )
            return orig_ep_clip(model, *args, **kwargs)

        _guarded_ep_clip._fast_cpu_clip_grad_norm_patched = True
        _guarded_ep_clip._original_ep_clip = orig_ep_clip
        veomni_clip_mod.extra_parallel_fsdp2_clip_grad_norm = _guarded_ep_clip

    orig_pth_sum = getattr(veomni_clip_mod, "_local_pth_sum", None)
    if orig_pth_sum is not None:
        if getattr(orig_pth_sum, "_fast_cpu_clip_grad_norm_patched", False):
            status["veomni_local_pth_sum_patched"] = True
        else:
            @torch.no_grad()
            @wraps(orig_pth_sum)
            def _fast_local_pth_sum(params, p: float) -> torch.Tensor:
                drain_async_cpu_grad_acc()
                params_list = list(params)
                _assert_no_backward_overlapped_stepped_params(
                    params_list, context="clip_grad_norm"
                )
                drain_forward_pipelined_cpu_adamw(committed_only=True)
                _materialize_all_active_deferred_clips()
                if not _has_any_cpu_grad(params_list):
                    return orig_pth_sum(params_list, p)

                reduce_device = torch.device(veomni_clip_mod.get_device_type())
                cpu_acc: float = 0.0
                gpu_res: torch.Tensor | None = None
                gpu_sq_terms: list[torch.Tensor] = []
                gpu_sq_events: list[Any] = []
                seen_event_ids: set[int] = set()
                small_f32_cpu_grads: list[torch.Tensor] = []
                large_cpu_grads: list[torch.Tensor] = []
                p_float = float(p)
                is_l2 = p_float == 2.0

                for param in params_list:
                    g = param.grad
                    if g is None:
                        continue
                    g_local = _extract_local_grad(g)
                    if g_local.numel() == 0:
                        continue
                    if g_local.device.type == "cpu":
                        if is_l2:
                            cached_sq = lookup_cpu_grad_l2_sum_sq(g_local)
                            if cached_sq is not None:
                                c_val, c_ev = cached_sq
                                if isinstance(c_val, torch.Tensor):
                                    if c_ev is not None:
                                        eid = id(c_ev)
                                        if eid not in seen_event_ids:
                                            seen_event_ids.add(eid)
                                            gpu_sq_events.append(c_ev)
                                    gpu_sq_terms.append(c_val)
                                else:
                                    cpu_acc += float(c_val)
                                continue
                            if (
                                g_local.dtype == torch.float32
                                and g_local.is_contiguous()
                                and int(g_local.numel()) < _SMALL_CPU_DOT_MAX_ELEMS
                            ):
                                small_f32_cpu_grads.append(g_local)
                                continue
                        large_cpu_grads.append(g_local)
                    else:
                        if g_local.dtype in (
                            torch.float16,
                            torch.bfloat16,
                            torch.float32,
                        ):
                            norm = torch.linalg.vector_norm(
                                g_local, ord=p_float, dtype=torch.float32
                            )
                        else:
                            norm = torch.linalg.vector_norm(
                                g_local.to(torch.float32), ord=p_float
                            )
                        term = norm.pow(p_float).to(
                            device=reduce_device, dtype=torch.float32
                        )
                        gpu_res = term if gpu_res is None else (gpu_res + term)

                # Compute small uncached CPU FP32 dot products strictly single-threaded so
                # tiny router/indexer grads (~17.5 us each) never enter 9-thread MKL/OpenMP
                # fork-join barriers while background spec_bwd threads are finishing on-node.
                if small_f32_cpu_grads:
                    with _scoped_cpu_threads(1):
                        for g_local in small_f32_cpu_grads:
                            flat = g_local.reshape(-1)
                            cpu_acc += float(torch.dot(flat, flat))

                if large_cpu_grads:
                    with _scoped_cpu_threads():
                        for g_local in large_cpu_grads:
                            if is_l2 and g_local.dtype == torch.float32 and g_local.is_contiguous():
                                flat = g_local.reshape(-1)
                                cpu_acc += float(torch.dot(flat, flat))
                            elif (
                                is_l2
                                and g_local.dtype == torch.bfloat16
                                and g_local.is_contiguous()
                                and (avx_lib := _get_avx512_cpu_offload_lib()) is not None
                            ):
                                cpu_acc += float(
                                    avx_lib.bf16_sum_sq(
                                        g_local.data_ptr(),
                                        int(g_local.numel()),
                                        max(1, int(torch.get_num_threads())),
                                    )
                                )
                            elif g_local.dtype in (
                                torch.float16,
                                torch.bfloat16,
                                torch.float32,
                            ):
                                norm_val = float(
                                    torch.linalg.vector_norm(
                                        g_local, ord=p_float, dtype=torch.float32
                                    )
                                )
                                cpu_acc += norm_val * norm_val if is_l2 else (norm_val ** p_float)
                            else:
                                norm_val = float(
                                    torch.linalg.vector_norm(
                                        g_local.to(torch.float32), ord=p_float
                                    )
                                )
                                cpu_acc += norm_val * norm_val if is_l2 else (norm_val ** p_float)

                if gpu_sq_terms:
                    if reduce_device.type == "cuda":
                        cur_stream = torch.cuda.current_stream(reduce_device)
                        for ev in gpu_sq_events:
                            cur_stream.wait_event(ev)
                        for term_t in gpu_sq_terms:
                            if term_t.is_cuda:
                                term_t.record_stream(cur_stream)
                    cached_gpu_sum = torch.stack(gpu_sq_terms).sum().to(
                        device=reduce_device, dtype=torch.float64
                    )
                    res = (cached_gpu_sum + cpu_acc).to(dtype=torch.float32)
                else:
                    res = torch.tensor(cpu_acc, device=reduce_device, dtype=torch.float32)
                if gpu_res is not None:
                    res = res + gpu_res
                return res

            _fast_local_pth_sum._fast_cpu_clip_grad_norm_patched = True
            _fast_local_pth_sum._original_local_pth_sum = orig_pth_sum
            veomni_clip_mod._local_pth_sum = _fast_local_pth_sum
            status["veomni_local_pth_sum_patched"] = True

    orig_local_max = getattr(veomni_clip_mod, "_local_max", None)
    if orig_local_max is not None:
        if getattr(orig_local_max, "_fast_cpu_clip_grad_norm_patched", False):
            status["veomni_local_max_patched"] = True
        else:
            @torch.no_grad()
            @wraps(orig_local_max)
            def _fast_local_max(params) -> torch.Tensor:
                drain_async_cpu_grad_acc()
                params_list = list(params)
                _assert_no_backward_overlapped_stepped_params(
                    params_list, context="clip_grad_norm"
                )
                drain_forward_pipelined_cpu_adamw(committed_only=True)
                _materialize_all_active_deferred_clips()
                if not _has_any_cpu_grad(params_list):
                    return orig_local_max(params_list)

                reduce_device = torch.device(veomni_clip_mod.get_device_type())
                cpu_max: float = 0.0
                has_cpu = False
                gpu_max: torch.Tensor | None = None
                with _scoped_cpu_threads():
                    for param in params_list:
                        g = param.grad
                        if g is None:
                            continue
                        g_local = _extract_local_grad(g)
                        if g_local.numel() == 0:
                            continue
                        if g_local.device.type == "cpu":
                            val = float(torch.max(torch.abs(g_local.to(torch.float32))))
                            if not has_cpu or math.isnan(val) or val > cpu_max:
                                cpu_max = val
                            has_cpu = True
                        else:
                            gn = torch.max(torch.abs(g_local.to(torch.float32))).to(
                                device=reduce_device, dtype=torch.float32
                            )
                            gpu_max = gn if gpu_max is None else torch.maximum(gpu_max, gn)

                res = torch.tensor(
                    cpu_max if has_cpu else 0.0,
                    device=reduce_device,
                    dtype=torch.float32,
                )
                if gpu_max is not None:
                    res = torch.maximum(res, gpu_max)
                return res

            _fast_local_max._fast_cpu_clip_grad_norm_patched = True
            _fast_local_max._original_local_max = orig_local_max
            veomni_clip_mod._local_max = _fast_local_max
            status["veomni_local_max_patched"] = True

    return status


# ---------------------------------------------------------------------------
# Master Entrypoint
# ---------------------------------------------------------------------------


def install_fsdp2_cpu_offload_opt() -> dict[str, bool]:
    """Idempotently install all zero-ULP FSDP2 CPU-offload performance patches."""
    apply_gpu_numa_affinity(all_threads=True)
    status: dict[str, bool] = {}
    status.update(install_fsdp2_coalesced_offload_ag_patch())
    status.update(install_fsdp2_async_grad_acc_patch())
    status.update(install_fsdp2_forward_pipeline_patch())
    status.update(install_fast_cpu_clip_grad_norm_patch())
    return status


__all__ = [
    "_AsyncCpuGradAccumulator",
    "_BackwardOverlappedCpuAdamWScope",
    "_DeferredCpuGradClipScope",
    "_ForwardPipelinedCpuAdamWExecutor",
    "_FsdpForwardOrderTracker",
    "_SpeculativeBackwardCpuAdamWScope",
    "_post_reduce_accumulate_async_cpu",
    "_scoped_cpu_threads",
    "abort_speculative_backward_cpu_adamw",
    "apply_gpu_numa_affinity",
    "backward_overlapped_cpu_adamw_step",
    "configure_cpu_offload_adamw",
    "deferred_cpu_grad_clip",
    "drain_async_cpu_grad_acc",
    "drain_forward_pipelined_cpu_adamw",
    "enable_backward_overlapped_cpu_adamw",
    "enable_precision_aware_cpu_adamw_states",
    "get_async_cpu_grad_accumulator",
    "get_speculative_shadow_allocated_bytes",
    "install_fast_cpu_clip_grad_norm_patch",
    "install_fsdp2_async_grad_acc_patch",
    "install_fsdp2_coalesced_offload_ag_patch",
    "install_fsdp2_cpu_offload_opt",
    "install_fsdp2_forward_pipeline_patch",
    "invalidate_cpu_grad_l2_sum_sq",
    "lookup_cpu_grad_l2_sum_sq",
    "optimal_cpu_offload_threads",
    "optimal_pipelined_cpu_adamw_threads",
    "pack_cpu_shards_for_all_gather",
    "quantize_fp8_weight_128x128_cpu",
    "record_cpu_grad_l2_sum_sq",
    "release_async_cpu_grad_acc_buffers",
    "release_coalesced_offload_ag_buffers",
    "reset_speculative_backward_state",
    "speculative_backward_cpu_adamw_step",
    "summarize_cpu_offload_adamw_state_config",
]
