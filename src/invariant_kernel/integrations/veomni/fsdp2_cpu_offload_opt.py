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
   variables (docs/implementation/knobs.md), eliminating cross-socket UPI thrashing on params,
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

from collections.abc import Callable, Iterator, Sequence
from contextlib import contextmanager
import ctypes
from functools import wraps
import glob
import importlib
import math
import os
import queue
import sys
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

    Reads zero environment variables (docs/implementation/knobs.md):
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
    - Zero environment-variable reads (docs/implementation/knobs.md).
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


def _alloc_zero_state_like_with_hugepage(param: torch.Tensor) -> torch.Tensor:
    """Allocate a bit-exact zero optimizer state matching ``zeros_like(param)`` using THP."""
    if isinstance(param, DTensor):
        local_p = param._local_tensor
        local_buf = torch.empty_like(local_p, memory_format=torch.preserve_format)
        _madvise_hugepage(local_buf)
        local_buf.zero_()
        return DTensor(local_buf, param._spec, requires_grad=False)
    buf = torch.empty_like(param, memory_format=torch.preserve_format)
    _madvise_hugepage(buf)
    buf.zero_()
    return buf


def _init_cpu_adamw_param_state(
    leaf_opt: torch.optim.AdamW,
    pg: dict[str, Any],
    param: torch.Tensor,
) -> dict[str, Any]:
    """Lazily initialize CPU fused AdamW state for ``param`` with THP zeroing."""
    state = leaf_opt.state[param]
    if len(state) > 0:
        return state
    state["step"] = torch.zeros((), dtype=torch.float32, device="cpu")
    state["exp_avg"] = _alloc_zero_state_like_with_hugepage(param)
    state["exp_avg_sq"] = _alloc_zero_state_like_with_hugepage(param)
    if pg.get("amsgrad", False):
        state["max_exp_avg_sq"] = _alloc_zero_state_like_with_hugepage(param)
    return state


def _preinit_cpu_adamw_states_with_hugepage(opt: Any) -> int:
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
                _init_cpu_adamw_param_state(opt, pg, p)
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


def _pop_best_fit_buffer(
    free_buffers: list[torch.Tensor | None],
    needed: int,
) -> torch.Tensor | None:
    """Pop the smallest free buffer with ``numel() >= needed``, or pop the smallest slot to grow."""
    best_fit_idx: int | None = None
    best_fit_cap: int | None = None
    smallest_idx = 0
    smallest_cap: int | None = None
    for idx, candidate in enumerate(free_buffers):
        if candidate is None:
            if smallest_cap is None or 0 < smallest_cap:
                smallest_idx = idx
                smallest_cap = 0
            continue
        cap = candidate.numel()
        if cap >= needed:
            if best_fit_cap is None or cap < best_fit_cap:
                best_fit_idx = idx
                best_fit_cap = cap
        elif smallest_cap is None or cap < smallest_cap:
            smallest_idx = idx
            smallest_cap = cap

    if best_fit_idx is not None:
        buf = free_buffers.pop(best_fit_idx)
        assert buf is not None
        return buf
    free_buffers.pop(smallest_idx)
    return None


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

        self._lock = threading.Lock()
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
                        for dst_local, offset, size, stride in views:
                            src_view = torch.as_strided(host_flat, size, stride, offset)
                            dst_local.add_(src_view)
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


def release_async_cpu_grad_acc_buffers() -> bool:
    """Drain pending async CPU grad & forward-pipelined AdamW work and release pooled host buffers."""
    released = False
    acc = get_async_cpu_grad_accumulator(create=False)
    if acc is not None:
        acc.release_idle_buffers()
        released = True
    for executor in _iter_registered_forward_executors():
        executor.release_idle_buffers()
        released = True
    if _release_sync_clip_scratch():
        released = True
    return released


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
    """Return ``(local_p, local_g)`` when ``(pg, param, grad)`` can run CPU ``_fused_adamw_``."""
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
        or local_p.numel() == 0
        or local_p.dtype != local_g.dtype
        or local_p.dtype not in (torch.float32, torch.bfloat16, torch.float16)
    ):
        return None
    return local_p, local_g


_SYNC_CLIP_SCRATCH_LOCK = threading.Lock()
_SYNC_CLIP_SCRATCH: list[torch.Tensor | None] = [None]


def _release_sync_clip_scratch() -> bool:
    with _SYNC_CLIP_SCRATCH_LOCK:
        had = _SYNC_CLIP_SCRATCH[0] is not None
        _SYNC_CLIP_SCRATCH[0] = None
        return had


def _run_fused_adamw_param_specs(
    param_specs: Sequence[_ForwardAdamWParamSpec],
    scratch_holder: list[torch.Tensor | None],
) -> None:
    """Execute exact 0-ULP CPU ``torch._fused_adamw_`` (with L2/L3-hot chunked clip when needed).

    Unclipped params (``clip_coef_cpu is None``) are bucketed by homogeneous
    hyperparameters and executed in a single ``torch._fused_adamw_`` call at
    the theoretical ``28 B/param`` DDR5 floor.

    Clipped contiguous params (``clip_coef_cpu is not None``) run in reusable
    4 MiB L2/L3-hot chunks via ``torch.mul(g_f[off:end], coef, out=scratch)``
    immediately followed by ``torch._fused_adamw_`` on the same cache-resident
    slice, producing 0-ULP bit-identical weights and optimizer moments to
    ``g.mul_(coef); AdamW.step()`` while eliminating the full-model gradient
    DRAM writeback pass.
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

    for spec in param_specs:
        if spec[13] is not None:
            clipped_specs.append(spec)
            continue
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
            _clip_coef,
        ) = spec
        state = _init_cpu_adamw_param_state(leaf_opt, pg, param)
        local_m = _unwrap_local_tensor(state["exp_avg"])
        local_v = _unwrap_local_tensor(state["exp_avg_sq"])
        step_t = state["step"]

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
            bucket[11].append(_unwrap_local_tensor(state["max_exp_avg_sq"]))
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
            and local_p.dtype == local_g.dtype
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


def _get_deferred_clip_stack() -> list[_DeferredCpuGradClipScope]:
    stack = getattr(_DEFERRED_CLIP_TLS, "stack", None)
    if stack is None:
        stack = []
        _DEFERRED_CLIP_TLS.stack = stack
    return stack


def _get_active_deferred_clip_scope() -> _DeferredCpuGradClipScope | None:
    stack = getattr(_DEFERRED_CLIP_TLS, "stack", None)
    return stack[-1] if stack else None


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
    scope = _DeferredCpuGradClipScope(optimizer)
    stack = _get_deferred_clip_stack()
    stack.append(scope)
    try:
        yield scope
    finally:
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
        self._lock = threading.Lock()
        # Fast-path flag checked without lock on hot unshard/pre_forward when idle.
        self._has_pending: bool = False
        # id(sharded_param) -> (weakref(param), weakref(group))
        self._param_to_group: dict[int, tuple[Callable[[], Any], Callable[[], Any]]] = {}
        # id(group) -> (weakref(group), forward_rank_int)
        self._group_order_rank: dict[int, tuple[Callable[[], Any], int]] = {}
        self._pass_seen_ids: set[int] = set()
        self._pass_counter: int = 0
        # id(group) -> (weakref(group), done_event, executor)
        self._pending_events: dict[
            int, tuple[Callable[[], Any], threading.Event, _ForwardPipelinedCpuAdamWExecutor]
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
                self._pending_events[id(group)] = (self._make_ref(group), ev, executor)
            self._has_pending = True

    def clear_pending_event(self, group_id: int, event: threading.Event) -> None:
        with self._lock:
            entry = self._pending_events.get(group_id)
            if entry is not None and entry[1] is event:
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
            to_del = [gid for gid, entry in self._pending_events.items() if entry[2] is executor]
            for gid in to_del:
                self._pending_events.pop(gid, None)
            if executor in self._failed_executors:
                self._failed_executors.remove(executor)
            if not self._pending_events and not self._failed_executors:
                self._has_pending = False

    def wait_for_group(self, group: Any) -> None:
        """Block strictly until ``group``'s pending CPU AdamW unit completes (and surface errors)."""
        if not self._has_pending:
            return
        gid = id(group)
        failed_ex: _ForwardPipelinedCpuAdamWExecutor | None = None
        entry: tuple[Callable[[], Any], threading.Event, _ForwardPipelinedCpuAdamWExecutor] | None = None
        with self._lock:
            if self._failed_executors:
                failed_ex = self._failed_executors[0]
            else:
                entry = self._pending_events.get(gid)
                if entry is not None and entry[0]() is not group:
                    entry = None
        if failed_ex is not None:
            failed_ex.check_and_raise_error()
            return
        if entry is None:
            return
        _g_ref, ev, executor = entry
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

        self._lock = threading.Lock()
        self._queue: queue.Queue[Any] = queue.Queue()
        self._reaper_queue: queue.Queue[Any] = queue.Queue()
        self._worker: threading.Thread | None = None
        self._reaper: threading.Thread | None = None
        self._error: BaseException | None = None
        self._enqueued_units: int = 0
        self._completed_units: int = 0
        self._clip_scratch: list[torch.Tensor | None] = [None]
        self._on_unit_start_hook: Callable[[Any], None] | None = None  # test hook

    @property
    def enabled(self) -> bool:
        with self._lock:
            return self._enabled

    def set_enabled(self, value: bool) -> bool:
        with self._lock:
            prev = self._enabled
            self._enabled = bool(value)
            return prev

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
            if item is _STOP_SENTINEL:
                item = None
                self._queue.task_done()
                break

            group_id, done_event, target_threads, param_specs = item
            item = None
            try:
                with self._lock:
                    already_failed = self._error is not None
                    hook = self._on_unit_start_hook
                if not already_failed:
                    if hook is not None:
                        hook(group_id)
                    with _scoped_cpu_threads(target_threads):
                        _run_fused_adamw_param_specs(param_specs, self._clip_scratch)
                    with self._lock:
                        self._completed_units += 1
            except BaseException as exc:
                with self._lock:
                    if self._error is None:
                        self._error = exc
                tracker.record_executor_error(self)
            finally:
                # Signal Step t+1 pre_forward/unshard FIRST, then hand detached grad
                # refs to the dedicated reaper thread so kernel munmap() page-table
                # teardown overlaps with the next layer's AdamW instead of stalling it.
                done_event.set()
                tracker.clear_pending_event(group_id, done_event)
                if param_specs:
                    grad_refs = tuple(spec[4] for spec in param_specs)
                    param_specs = ()
                    self._reaper_queue.put(grad_refs)
                    grad_refs = ()
                else:
                    param_specs = ()
                self._queue.task_done()

    def submit_step(
        self,
        leaf_optimizers: Sequence[Any],
        *,
        fallback_leaves: Sequence[Any] = (),
        tracker: _FsdpForwardOrderTracker | None = None,
    ) -> dict[str, int]:
        """Submit Step ``t`` in Forward Execution Order and step any non-eligible params sync."""
        self.drain()
        fwd_tracker = _get_fsdp_forward_tracker() if tracker is None else tracker

        # 1. Run fallback (hooked / non-AdamW / AMP-scaled) leaves synchronously first
        #    so no concurrent mutation of optimizer state or shared hooks can occur.
        for fb_opt in fallback_leaves:
            _materialize_active_deferred_clips_for_optimizer(fb_opt)
            orig_fn = getattr(fb_opt.step, "_original_step", fb_opt.step)
            with _scoped_cpu_threads():
                _preinit_cpu_adamw_states_with_hugepage(fb_opt)
                orig_fn()
            try:
                fb_opt._opt_called = True
            except Exception:
                pass

        # 2. Partition eligible leaf params into:
        #    - async_units_by_gid: tracked CPU-offloaded FSDPParamGroup params -> background worker
        #    - sync_clipped_specs: non-FSDP2 CPU fused params with deferred clip -> sync chunked
        #    - sync_fallback_leaves: leaves still holding un-pipelined params with .grad != None
        async_units_by_gid: dict[int, tuple[Any, int, list[_ForwardAdamWParamSpec]]] = {}
        sync_clipped_specs: list[_ForwardAdamWParamSpec] = []
        leaves_with_remaining_grads: list[torch.optim.AdamW] = []
        enqueue_tiebreak = 0
        async_param_count = 0
        sync_clipped_count = 0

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
                        if clip_coef is not None:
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

        # 3. Execute synchronous clipped CPU params (4 MiB L2-hot chunks, zero DRAM writeback)
        #    and any remaining non-pipelined params synchronously BEFORE enqueueing async work.
        if sync_clipped_specs:
            with _SYNC_CLIP_SCRATCH_LOCK:
                with _scoped_cpu_threads():
                    _run_fused_adamw_param_specs(sync_clipped_specs, _SYNC_CLIP_SCRATCH)

        for leaf_opt in leaves_with_remaining_grads:
            _materialize_active_deferred_clips_for_optimizer(leaf_opt)
            orig_leaf_step = getattr(leaf_opt.step, "_original_step", leaf_opt.step)
            with _scoped_cpu_threads():
                _preinit_cpu_adamw_states_with_hugepage(leaf_opt)
                orig_leaf_step()

        # Mark _opt_called on all participating leaves so PyTorch LRScheduler.step()
        # never emits a spurious "lr_scheduler.step() before optimizer.step()" warning.
        for leaf_opt in leaf_optimizers:
            try:
                leaf_opt._opt_called = True
            except Exception:
                pass

        # 4. Sort FSDPParamGroup units into exact Forward Execution Order, register
        #    all completion Events BEFORE enqueueing (zero race with Step t+1 forward!),
        #    and dispatch onto the NUMA-pinned FIFO background worker.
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
            target_threads = (
                optimal_pipelined_cpu_adamw_threads()
                if self._num_threads is None
                else max(1, int(self._num_threads))
            )
            pending_reg: list[tuple[Any, threading.Event]] = []
            jobs: list[tuple[int, threading.Event, int, tuple[_ForwardAdamWParamSpec, ...]]] = []
            for group, _tb, specs in ordered_units:
                ev = threading.Event()
                pending_reg.append((group, ev))
                jobs.append((id(group), ev, target_threads, tuple(specs)))

            fwd_tracker.register_pending_groups(pending_reg, self)
            try:
                for job in jobs:
                    self._queue.put(job)
                with self._lock:
                    self._enqueued_units += len(jobs)
            except BaseException:
                for gid, ev, _t, _specs in jobs:
                    ev.set()
                    fwd_tracker.clear_pending_event(gid, ev)
                raise

        return {
            "async_units": len(async_units_by_gid),
            "async_params": async_param_count,
            "sync_clipped_params": sync_clipped_count,
        }

    def drain(self) -> None:
        """Block until all queued forward-pipelined CPU AdamW units finish; re-raise any error."""
        self._queue.join()
        _get_fsdp_forward_tracker().clear_pending_for_executor(self)
        with self._lock:
            err = self._pop_error_locked()
        if err is not None:
            raise err

    def release_idle_buffers(self) -> None:
        self.drain()
        self._reaper_queue.join()
        self._clip_scratch[0] = None

    def shutdown(self) -> None:
        worker: threading.Thread | None = None
        reaper: threading.Thread | None = None
        try:
            self.drain()
            self._reaper_queue.join()
        finally:
            with self._lock:
                self._enabled = False
                worker = self._worker
                self._worker = None
                reaper = self._reaper
                self._reaper = None
            if worker is not None and worker.is_alive():
                self._queue.put(_STOP_SENTINEL)
                self._queue.join()
                worker.join(timeout=5.0)
            if reaper is not None and reaper.is_alive():
                self._reaper_queue.put(_STOP_SENTINEL)
                self._reaper_queue.join()
                reaper.join(timeout=5.0)
            self._clip_scratch[0] = None


_FWD_EXEC_REG_LOCK = threading.Lock()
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


def drain_forward_pipelined_cpu_adamw(optimizer: Any | None = None) -> None:
    """Drain pending forward-pipelined CPU AdamW jobs (all or for ``optimizer``)."""
    if optimizer is not None:
        ex = getattr(optimizer, "_cpu_offload_fwd_pipelined_executor", None)
        if ex is not None:
            ex.drain()
        return
    for ex in _iter_registered_forward_executors():
        ex.drain()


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
    """Idempotently patch FSDP2 ``pre_forward``/``unshard``/``_to_sharded`` & DCP state_dict."""
    global _FSDP2_FORWARD_HOOKS_INSTALLED
    status = {
        "fsdp2_pre_forward_patched": False,
        "fsdp2_unshard_patched": False,
        "fsdp2_to_sharded_patched": False,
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
                    if entering:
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

    # Guard DCP checkpoint optimizer state_dict helpers so Step-1 checkpointing
    # drains background state initialization before _init_optim_state inspects opt.state.
    try:
        from torch.distributed.checkpoint import state_dict as dcp_sd

        patched_dcp = False
        for attr_name in ("_init_optim_state", "_get_optim_state_dict", "_set_optim_state_dict"):
            orig_fn = getattr(dcp_sd, attr_name, None)
            if not callable(orig_fn):
                continue
            if getattr(orig_fn, "_fsdp2_fwdpipe_patched", False):
                patched_dcp = True
                continue

            def _make_dcp_wrapper(fn: Callable[..., Any]) -> Callable[..., Any]:
                @wraps(fn)
                def _wrapped_dcp(*args, **kwargs):
                    drain_forward_pipelined_cpu_adamw()
                    return fn(*args, **kwargs)

                _wrapped_dcp._fsdp2_fwdpipe_patched = True
                _wrapped_dcp._original_dcp_fn = fn
                return _wrapped_dcp

            setattr(dcp_sd, attr_name, _make_dcp_wrapper(orig_fn))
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
) -> Any:
    """Post-reduce view/offload/accumulate step using single-copy async pinned staging.

    Matches PyTorch 2.13 ``_fsdp_collectives.foreach_reduce`` lines 698-762
    bit-for-bit while routing eligible CPU-offload ``to_accumulate_grad`` params
    through one flat async D2H copy + single FIFO background FP32 ``add_``.
    Mixed groups (e.g. a newly-grad param or hooked param in the same group)
    seamlessly route non-eligible params through the exact stock path.
    """
    can_use_flat_async = (
        reduce_output.dim() == 1
        and reduce_output.is_contiguous()
        and reduce_output.dtype == torch.float32
        and (reduce_output.device.type == "cuda" or allow_cpu_reduce_for_test)
    )

    async_entries: list[tuple[torch.Tensor, int, tuple[int, ...], tuple[int, ...], int]] = []
    prior_events: list[Any] = []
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
                if hasattr(post_reduce_stream, "wait_event"):
                    post_reduce_stream.wait_event(prior_ev)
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
        else:
            stock_entries.append((fsdp_param, flat_grad_offset))
        flat_grad_offset += padded_sharded_numel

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
        acc.enqueue(
            flat_src,
            rel_views,
            record_event_fn=post_reduce_stream.record_event,
            prior_events=prior_events,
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
                if effective_out_dtype != torch.float32 or not any(
                    _is_param_async_cpu_acc_eligible(
                        fp,
                        effective_out_dtype,
                        device.type,
                    )
                    for fp in fsdp_params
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
                    )

                return (
                    reduce_scatter_input,
                    reduce_scatter_event,
                    post_reduce_stream,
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
    """Synchronous ``step()`` that still fuses active deferred clips in 4 MiB L2-hot chunks."""
    has_closure = (len(args) > 0 and args[0] is not None) or (
        kwargs.get("closure", None) is not None
    )
    if has_closure or not _has_active_deferred_clips():
        if has_closure:
            _materialize_active_deferred_clips_for_optimizer(self_opt)
        if wrap_threads:
            with _scoped_cpu_threads():
                for leaf in _iter_leaf_adamw_optimizers(self_opt):
                    _preinit_cpu_adamw_states_with_hugepage(leaf)
                return orig_step_fn(*args, **kwargs)
        return orig_step_fn(*args, **kwargs)

    is_multi = hasattr(self_opt, "optimizers_dict") and isinstance(
        self_opt.optimizers_dict, dict
    )
    all_leaves = list(self_opt.optimizers_dict.values()) if is_multi else [self_opt]
    if _has_optimizer_step_hooks(self_opt):
        _materialize_active_deferred_clips_for_optimizer(self_opt)
        if wrap_threads:
            with _scoped_cpu_threads():
                for leaf in _iter_leaf_adamw_optimizers(self_opt):
                    _preinit_cpu_adamw_states_with_hugepage(leaf)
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
                clip_coef = _pop_active_deferred_clip_for_param(p)
                if clip_coef is None:
                    any_remaining = True
                    continue
                local_p, local_g = elig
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
            if wrap_threads:
                with _scoped_cpu_threads():
                    _run_fused_adamw_param_specs(sync_clipped_specs, _SYNC_CLIP_SCRATCH)
            else:
                _run_fused_adamw_param_specs(sync_clipped_specs, _SYNC_CLIP_SCRATCH)

    if any_remaining or not sync_clipped_specs:
        _materialize_active_deferred_clips_for_optimizer(self_opt)
        if wrap_threads:
            with _scoped_cpu_threads():
                for leaf in _iter_leaf_adamw_optimizers(self_opt):
                    _preinit_cpu_adamw_states_with_hugepage(leaf)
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

            if isinstance(fwd_exec, _ForwardPipelinedCpuAdamWExecutor):
                fwd_exec.drain()
            return _step_sync_with_deferred_clip(
                self_opt,
                step_fn,
                args,
                kwargs,
                wrap_threads=wrap_threads,
            )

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
            _discard_active_deferred_clips_for_optimizer(self_opt)
            return zero_grad_fn(*args, **kwargs)

        _wrapped_zero_grad._cpu_offload_opt_wrapped = True
        _wrapped_zero_grad._original_zero_grad = zero_grad_fn
        opt.zero_grad = types.MethodType(_wrapped_zero_grad, opt)
        wrapped_any = True

    for sd_attr in ("state_dict", "load_state_dict", "_sparse_state_dict"):
        orig_sd = getattr(opt, sd_attr, None)
        if callable(orig_sd) and not getattr(orig_sd, "_cpu_offload_opt_wrapped", False):
            def _make_sd_wrapper(fn: Callable[..., Any]) -> Callable[..., Any]:
                @wraps(fn)
                def _wrapped_sd(self_opt, *args, **kwargs):
                    drain_forward_pipelined_cpu_adamw(self_opt)
                    return fn(*args, **kwargs)

                _wrapped_sd._cpu_offload_opt_wrapped = True
                _wrapped_sd._original_state_dict_fn = fn
                return _wrapped_sd

            setattr(opt, sd_attr, types.MethodType(_make_sd_wrapper(orig_sd), opt))
            wrapped_any = True

    return wrapped_any


def configure_cpu_offload_adamw(
    optimizer: Any,
    *,
    forward_pipelined_step: bool = True,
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
        if forward_pipelined_step:
            install_fsdp2_forward_pipeline_patch()
        _attach_forward_pipelined_executor(optimizer, enabled=bool(forward_pipelined_step))
        if forward_pipelined_step and _FSDP2_FORWARD_HOOKS_INSTALLED:
            summary["forward_pipelined_leaves"] = cpu_fused_leaf_count

    return summary


# ---------------------------------------------------------------------------
# Component C.2 — Fast MKL torch.dot CPU clip_grad_norm_ (Skip mul_(1.0))
# ---------------------------------------------------------------------------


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
                drain_forward_pipelined_cpu_adamw()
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
            grads = [p.grad for p in params_list if p.grad is not None]
            if not grads:
                return

            if not any(g.device.type == "cpu" for g in grads):
                return orig_clip_grads(params_list, max_norm, total_norm, foreach=foreach)

            drain_async_cpu_grad_acc()
            drain_forward_pipelined_cpu_adamw()

            if isinstance(total_norm, DTensor):
                norm_tensor = total_norm.full_tensor()
            elif isinstance(total_norm, torch.Tensor):
                norm_tensor = total_norm
            else:
                norm_tensor = torch.tensor(float(total_norm), dtype=torch.float32)

            clip_coef = float(max_norm) / (norm_tensor + 1e-6)
            clip_coef_f = float(clip_coef.item())
            if not math.isnan(clip_coef_f) and clip_coef_f >= 1.0:
                # Unclipped: skip mul_(1.0) completely (0 DRAM reads/writes on CPU).
                return

            clip_coef_clamped = torch.clamp(clip_coef, max=1.0)
            coef_cpu = clip_coef_clamped.to(device="cpu")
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

    orig_pth_sum = getattr(veomni_clip_mod, "_local_pth_sum", None)
    if orig_pth_sum is not None:
        if getattr(orig_pth_sum, "_fast_cpu_clip_grad_norm_patched", False):
            status["veomni_local_pth_sum_patched"] = True
        else:
            @torch.no_grad()
            @wraps(orig_pth_sum)
            def _fast_local_pth_sum(params, p: float) -> torch.Tensor:
                drain_async_cpu_grad_acc()
                drain_forward_pipelined_cpu_adamw()
                _materialize_all_active_deferred_clips()
                params_list = list(params)
                if not _has_any_cpu_grad(params_list):
                    return orig_pth_sum(params_list, p)

                reduce_device = torch.device(veomni_clip_mod.get_device_type())
                cpu_acc: float = 0.0
                gpu_res: torch.Tensor | None = None
                p_float = float(p)
                is_l2 = p_float == 2.0

                with _scoped_cpu_threads():
                    for param in params_list:
                        g = param.grad
                        if g is None:
                            continue
                        g_local = _extract_local_grad(g)
                        if g_local.numel() == 0:
                            continue
                        if g_local.device.type == "cpu":
                            if is_l2 and g_local.dtype == torch.float32 and g_local.is_contiguous():
                                flat = g_local.reshape(-1)
                                cpu_acc += float(torch.dot(flat, flat))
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
                drain_forward_pipelined_cpu_adamw()
                _materialize_all_active_deferred_clips()
                params_list = list(params)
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
    status.update(install_fsdp2_async_grad_acc_patch())
    status.update(install_fsdp2_forward_pipeline_patch())
    status.update(install_fast_cpu_clip_grad_norm_patch())
    return status


__all__ = [
    "_AsyncCpuGradAccumulator",
    "_DeferredCpuGradClipScope",
    "_ForwardPipelinedCpuAdamWExecutor",
    "_FsdpForwardOrderTracker",
    "_post_reduce_accumulate_async_cpu",
    "_scoped_cpu_threads",
    "apply_gpu_numa_affinity",
    "configure_cpu_offload_adamw",
    "deferred_cpu_grad_clip",
    "drain_async_cpu_grad_acc",
    "drain_forward_pipelined_cpu_adamw",
    "get_async_cpu_grad_accumulator",
    "install_fast_cpu_clip_grad_norm_patch",
    "install_fsdp2_async_grad_acc_patch",
    "install_fsdp2_cpu_offload_opt",
    "install_fsdp2_forward_pipeline_patch",
    "optimal_cpu_offload_threads",
    "optimal_pipelined_cpu_adamw_threads",
    "release_async_cpu_grad_acc_buffers",
]
