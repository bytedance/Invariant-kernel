# Copyright (c) 2026 ByteDance Ltd. and/or its affiliates
# SPDX-License-Identifier: MIT

"""HBM-derived partial-layer async activation offload for VeOmni FSDP2 training.

Why partial-layer offload instead of offloading all ``L`` decoder layers:
  - Offloading all ``L - 1`` layers of a 40L 4-stream mHC model at ``65,536``
    tokens/GPU frees ``~97.5 GiB`` of HBM (leaving ``+74 GiB`` idle on a
    ``178.35 GiB`` B200) while moving ``~200 GiB`` per step across PCIe and
    pinning ``~800 GiB/node`` of host RAM.
  - Offloading only the **early** ``K`` layers (``0 .. K - 1``) and keeping the
    **late** ``L - K`` layers (``K .. L - 1``) resident in HBM exploits the idle
    HBM headroom to cut activation PCIe traffic and pinned host RAM by
    ``~40-70%`` while preserving exact ``0-ULP`` forward/backward arithmetic.
  - Because backward runs ``L - 1 -> 0``, keeping ``K .. L - 1`` in HBM means
    zero initial H2D wait at backward entry, and a lightweight autograd tensor
    hook on sentinel layer ``K``'s output launches asynchronous H2D prefetch for
    layer ``K - 1`` right as layer ``K`` backward starts.
  - Auto-sizing VeOmni's ``PinnedBufferPool`` to ``>= K * boundary_bytes``
    guarantees zero ``cudaFreeHost()`` evictions in ``PinnedBufferPool.release()``
    (which otherwise synchronizes swap events mid-backward and induces cross-rank
    NCCL ReduceScatter jitter). An explicit under-sized cap emits a one-shot
    ``degradation.py`` warning so the cliff can never recur silently.
"""

from __future__ import annotations

from collections import OrderedDict, deque
from dataclasses import dataclass
import logging
import math
import sys
from threading import Lock
from typing import Any

import torch
import torch.distributed as dist

from invariant_kernel.integrations.veomni.host_memory import (
    pop_best_fit_capacity_bucket,
)
from invariant_kernel.kernels.common.degradation import record_degradation

logger = logging.getLogger(__name__)

_GIB = 1024**3
_DEFAULT_USABLE_HBM_FRACTION = 0.84
_DEFAULT_HOST_CACHE_HEADROOM = 1.05
_MIN_HOST_CACHE_BYTES = 4 * _GIB
_DEFAULT_B200_HBM_BYTES = int(178.35 * _GIB)
# Reserves HBM for replicated frozen ViT weights/activations (~5-6 GiB) plus late-backward
# 4-stream mHC peak fragmentation headroom (~5 GiB) so CUDACachingAllocator never hits
# soft-OOM retries when offloaded early layers return to HBM.
_DEFAULT_MULTIMODAL_VISION_HBM_RESERVE_BYTES = int(11.0 * _GIB)
_DEFAULT_FORWARD_PREFETCH_EXTRA_BLOCK_HBM_BYTES = int(1.8 * _GIB)
_SLAB_KEY_TAG = "__invrl_slab_u8__"


def next_pow2_bytes(nbytes: int) -> int:
    """Return the smallest power-of-2 byte count ``>= nbytes`` (CachingHostAllocator bucket)."""
    n = int(nbytes)
    if n <= 0:
        return 0
    return 1 << (n - 1).bit_length()


def compute_pow2_optimal_slab_chunks(num_slots: int, slot_bytes: int) -> tuple[int, ...]:
    """Partition ``num_slots`` identical slots into contiguous chunks minimizing pow2 pinned waste.

    PyTorch's ``CachingHostAllocator`` rounds individual pinned host allocations up to the
    next power of 2 (e.g. ``2.50 GiB -> 4.00 GiB``, ``+60%`` waste). Packing slots into
    DP-optimal contiguous chunks eliminates both per-slot rounding (``24 x 4 GiB = 96 GiB``
    vs ``64 GiB`` at ``65K``) and single-slab pow2 cliffs (``28 x 2.99 GiB = 83.7 GiB -> 128 GiB``
    single slab vs ``21+5+2 -> 64+16+8 = 88 GiB``).
    """
    k = int(num_slots)
    sb = int(slot_bytes)
    if k <= 0 or sb <= 0:
        return ()
    # dp[i] = (min_physical_bytes, chunk_count_for_last_chunk)
    dp_cost: list[int] = [0] + [1 << 62] * k
    dp_chunks: list[int] = [0] * (k + 1)
    dp_choice: list[int] = [0] * (k + 1)
    for i in range(1, k + 1):
        best_cost = 1 << 62
        best_nchunks = 1 << 30
        best_c = 1
        for c in range(1, i + 1):
            chunk_phys = next_pow2_bytes(c * sb)
            cand_cost = dp_cost[i - c] + chunk_phys
            cand_nchunks = dp_chunks[i - c] + 1
            if cand_cost < best_cost or (
                cand_cost == best_cost and cand_nchunks < best_nchunks
            ):
                best_cost = cand_cost
                best_nchunks = cand_nchunks
                best_c = c
        dp_cost[i] = best_cost
        dp_chunks[i] = best_nchunks
        dp_choice[i] = best_c
    out: list[int] = []
    cur = k
    while cur > 0:
        c = dp_choice[cur]
        out.append(c)
        cur -= c
    out.sort(reverse=True)
    return tuple(out)


try:
    from veomni.distributed.async_offload import (
        PinnedBufferPool as _VeOmniPinnedBufferPoolBase,
        _is_active_accelerator_tensor as _veomni_is_active_accelerator_tensor,
    )
except ModuleNotFoundError:  # pragma: no cover - CPU-only environments without veomni
    class _VeOmniPinnedBufferPoolBase:  # type: ignore[no-redef]
        """Minimal fallback base matching VeOmni's PinnedBufferPool interface."""

        def __init__(self, max_cached_bytes: int = _MIN_HOST_CACHE_BYTES) -> None:
            if max_cached_bytes < 0:
                raise ValueError(
                    f"max_cached_bytes must be non-negative, got {max_cached_bytes}."
                )
            self.max_cached_bytes = int(max_cached_bytes)
            self._free_buffers: OrderedDict[Any, deque[torch.Tensor]] = OrderedDict()
            self._cached_bytes = 0
            self._lock = Lock()
            self.allocations = 0
            self.reuses = 0
            self.evictions = 0
            self.drops = 0

        @property
        def cached_bytes(self) -> int:
            return self._cached_bytes

        @staticmethod
        def _key(tensor: torch.Tensor) -> tuple[Any, ...]:
            return (tuple(tensor.shape), tuple(tensor.stride()), tensor.dtype)

        @staticmethod
        def _wait_for_last_swap(buffer: torch.Tensor) -> None:
            event = buffer.__dict__.pop("_last_swap_event", None)
            if event is not None:
                event.synchronize()

        def acquire(self, tensor: torch.Tensor) -> tuple[torch.Tensor, Any]:
            key = self._key(tensor)
            with self._lock:
                free_buffers = self._free_buffers.get(key)
                buffer = None
                if free_buffers:
                    buffer = free_buffers.pop()
                    self._cached_bytes -= buffer.numel() * buffer.element_size()
                    if free_buffers:
                        self._free_buffers.move_to_end(key)
                    else:
                        del self._free_buffers[key]
                    self.reuses += 1
            if buffer is not None:
                self._wait_for_last_swap(buffer)
                return buffer, key
            pin_memory = _veomni_is_active_accelerator_tensor(tensor)
            buffer = torch.empty_strided(
                tensor.shape,
                tensor.stride(),
                dtype=tensor.dtype,
                device="cpu",
                pin_memory=pin_memory,
            )
            with self._lock:
                self.allocations += 1
            return buffer, key

        def release(self, buffer: torch.Tensor | None, key: Any) -> None:
            if buffer is None:
                return
            buffer_nbytes = buffer.numel() * buffer.element_size()
            evicted: list[torch.Tensor] = []
            with self._lock:
                if self.max_cached_bytes == 0 or buffer_nbytes > self.max_cached_bytes:
                    self.drops += 1
                    dropped = True
                else:
                    dropped = False
                    while self._cached_bytes + buffer_nbytes > self.max_cached_bytes:
                        oldest_key, oldest_buffers = next(iter(self._free_buffers.items()))
                        oldest = oldest_buffers.popleft()
                        self._cached_bytes -= oldest.numel() * oldest.element_size()
                        self.evictions += 1
                        evicted.append(oldest)
                        if not oldest_buffers:
                            del self._free_buffers[oldest_key]
                    free_buffers = self._free_buffers.setdefault(key, deque())
                    free_buffers.append(buffer)
                    self._free_buffers.move_to_end(key)
                    self._cached_bytes += buffer_nbytes
            if dropped:
                self._wait_for_last_swap(buffer)
            for oldest in evicted:
                self._wait_for_last_swap(oldest)

    def _veomni_is_active_accelerator_tensor(tensor: torch.Tensor) -> bool:  # type: ignore[misc]
        return bool(torch.cuda.is_available() and tensor.device.type == "cuda")


class CapacityReusingPinnedBufferPool(_VeOmniPinnedBufferPoolBase):
    """Fixed-capacity, miss-evicting ``PinnedBufferPool`` eliminating dynamic-``T`` 2x RAM spikes.

    Stock VeOmni ``PinnedBufferPool`` keys ``_free_buffers`` by exact ``(shape, stride, dtype)``
    and only evicts inside ``release()`` (backward), never inside ``acquire()`` (forward). Under
    variable-length packed multimodal batches, every microbatch/step with a
    different packed length ``T`` misses all ``K`` cached buffers and allocates a second full set
    of pinned buffers simultaneously (``+768 GiB/node`` at ``65K``, ``K=24``), followed by
    mid-backward ``cudaFreeHost()`` evictions that stall NCCL ReduceScatter.

    This subclass fixes both root causes while keeping exact ``0-ULP`` copy semantics:
      1. Allocates 1-D ``uint8`` pinned backing buffers sized to ``slot_capacity_bytes`` (the
         planned ``max_length`` layer boundary) and returns zero-copy typed views
         ``backing[:req_nbytes].view(dtype).view(shape)`` — giving 100% cache reuse across all
         variable ``T <= packing_max_length`` with zero ``cudaFreeHost()`` churn.
      2. On any unexpected shape/size miss, proactively evicts LRU idle buffers *before*
         allocating so ``in_use_bytes + cached_bytes`` never doubles past ``max_cached_bytes``.
    """

    def __init__(
        self,
        max_cached_bytes: int = _MIN_HOST_CACHE_BYTES,
        *,
        slot_capacity_bytes: int = 0,
        planned_num_slots: int = 0,
    ) -> None:
        super().__init__(max_cached_bytes=max_cached_bytes)
        if int(slot_capacity_bytes) < 0:
            raise ValueError(
                f"slot_capacity_bytes must be >= 0, got {slot_capacity_bytes!r}"
            )
        if int(planned_num_slots) < 0:
            raise ValueError(
                f"planned_num_slots must be >= 0, got {planned_num_slots!r}"
            )
        self.slot_capacity_bytes = int(slot_capacity_bytes)
        self.planned_num_slots = int(planned_num_slots)
        self._in_use_bytes = 0
        self.peak_allocated_bytes = 0
        self.acquire_evictions = 0
        self.capacity_reuses = 0
        self.slab_chunks_allocated = 0
        self.physical_pow2_pinned_bytes = 0
        self.physical_pageable_bytes = 0
        self.pageable_fallback_allocations = 0
        self._slab_plan_chunks: tuple[int, ...] = self._build_slab_plan_chunks()
        self._remaining_slab_chunks: deque[int] = deque(self._slab_plan_chunks)

    def _build_slab_plan_chunks(self) -> tuple[int, ...]:
        if self.planned_num_slots <= 1 or self.slot_capacity_bytes <= 0:
            return ()
        eff_slots = self.planned_num_slots
        if self.max_cached_bytes > 0:
            eff_slots = min(eff_slots, self.max_cached_bytes // self.slot_capacity_bytes)
        if eff_slots <= 1:
            return ()
        return compute_pow2_optimal_slab_chunks(eff_slots, self.slot_capacity_bytes)

    def _select_target_capacity(self, req_nbytes: int) -> int:
        slot = self.slot_capacity_bytes
        if slot > 0 and (slot // 8) <= req_nbytes <= slot:
            return slot
        return req_nbytes

    def _evict_for_budget_locked(self, incoming_bytes: int) -> list[torch.Tensor]:
        evicted: list[torch.Tensor] = []
        if self.max_cached_bytes <= 0:
            return evicted
        while self._free_buffers and (
            self._in_use_bytes + self._cached_bytes + incoming_bytes > self.max_cached_bytes
        ):
            oldest_key, oldest_buffers = next(iter(self._free_buffers.items()))
            oldest = oldest_buffers.popleft()
            self._cached_bytes = max(
                0, self._cached_bytes - int(oldest.numel()) * int(oldest.element_size())
            )
            self.evictions += 1
            self.acquire_evictions += 1
            evicted.append(oldest)
            if not oldest_buffers:
                del self._free_buffers[oldest_key]
        return evicted

    def acquire(self, tensor: torch.Tensor) -> tuple[torch.Tensor, Any]:
        req_nbytes = int(tensor.numel()) * int(tensor.element_size())
        if req_nbytes <= 0 or not tensor.is_contiguous():
            return super().acquire(tensor)

        target_cap = self._select_target_capacity(req_nbytes)
        backing: torch.Tensor | None = None
        chosen_cap = target_cap
        evicted: list[torch.Tensor] = []

        chunk_slots = 1
        with self._lock:
            free_buffers = self._free_buffers.get(target_cap)
            if free_buffers:
                backing = free_buffers.pop()
                chosen_cap = target_cap
                if free_buffers:
                    self._free_buffers.move_to_end(target_cap)
                else:
                    del self._free_buffers[target_cap]
            else:
                # Best-fit reuse across existing capacity buckets when req_nbytes fits cleanly.
                max_acceptable = max(req_nbytes * 2, self.slot_capacity_bytes)
                reused_bucket = pop_best_fit_capacity_bucket(
                    self._free_buffers, req_nbytes, max_acceptable
                )
                if reused_bucket is not None:
                    chosen_cap, backing = reused_bucket

            if backing is not None:
                self._cached_bytes = max(0, self._cached_bytes - chosen_cap)
                self._in_use_bytes += chosen_cap
                self.reuses += 1
                if chosen_cap != req_nbytes:
                    self.capacity_reuses += 1
                self.peak_allocated_bytes = max(
                    self.peak_allocated_bytes, self._in_use_bytes + self._cached_bytes
                )
            else:
                # If an external clear_host_pool() drained all buffers between steps,
                # re-arm the pow2 slab plan cleanly before allocating fresh chunks.
                if (
                    self._slab_plan_chunks
                    and not self._remaining_slab_chunks
                    and not self._free_buffers
                    and self._in_use_bytes == 0
                ):
                    self._remaining_slab_chunks = deque(self._slab_plan_chunks)
                if (
                    target_cap == self.slot_capacity_bytes
                    and self._remaining_slab_chunks
                ):
                    chunk_slots = self._remaining_slab_chunks.popleft()
                evicted = self._evict_for_budget_locked(chunk_slots * target_cap)

        if backing is not None:
            self._wait_for_last_swap(backing)
            view = backing[:req_nbytes].view(tensor.dtype).view(tensor.shape)
            return view, (_SLAB_KEY_TAG, chosen_cap, backing)

        for oldest in evicted:
            self._wait_for_last_swap(oldest)
        evicted.clear()

        slab_stride = ((target_cap + 15) & ~15) if chunk_slots > 1 else target_cap
        alloc_total_bytes = chunk_slots * slab_stride
        pin_memory = _veomni_is_active_accelerator_tensor(tensor)
        pinned_fallback_to_pageable = False
        try:
            slab = torch.empty(
                (alloc_total_bytes,),
                dtype=torch.uint8,
                device="cpu",
                pin_memory=pin_memory,
            )
        except RuntimeError as exc:
            if not pin_memory:
                raise
            pinned_fallback_to_pageable = True
            logger.warning(
                "Pinned host allocation (%d B, %d slots) for async activation offload failed; "
                "falling back to pageable host memory: %s",
                alloc_total_bytes,
                chunk_slots,
                exc,
            )
            record_degradation(
                "activation_offload",
                "pinned_host_alloc_fallback_pageable",
                (
                    f"Pinned host allocation ({alloc_total_bytes} B, {chunk_slots} slots) for "
                    f"async activation offload failed ({exc}); fell back to pageable host memory."
                ),
                bucket=f"slots_{chunk_slots}",
                severity="warning",
                alloc_total_bytes=int(alloc_total_bytes),
                chunk_slots=int(chunk_slots),
                slot_capacity_bytes=int(target_cap),
                error=str(exc),
            )
            slab = torch.empty(
                (alloc_total_bytes,),
                dtype=torch.uint8,
                device="cpu",
                pin_memory=False,
            )
        actual_pinned = bool(slab.is_pinned())
        backing = slab[:target_cap]
        extra_slices = [
            slab[idx * slab_stride : idx * slab_stride + target_cap]
            for idx in range(1, chunk_slots)
        ]
        with self._lock:
            self.allocations += 1
            self.slab_chunks_allocated += 1
            if actual_pinned:
                self.physical_pow2_pinned_bytes += next_pow2_bytes(alloc_total_bytes)
            else:
                self.physical_pageable_bytes += int(alloc_total_bytes)
                if pinned_fallback_to_pageable:
                    self.pageable_fallback_allocations += 1
            self._in_use_bytes += target_cap
            if extra_slices:
                bucket = self._free_buffers.setdefault(target_cap, deque())
                bucket.extend(extra_slices)
                self._free_buffers.move_to_end(target_cap)
                self._cached_bytes += len(extra_slices) * target_cap
            self.peak_allocated_bytes = max(
                self.peak_allocated_bytes, self._in_use_bytes + self._cached_bytes
            )
        view = backing[:req_nbytes].view(tensor.dtype).view(tensor.shape)
        return view, (_SLAB_KEY_TAG, target_cap, backing)

    def release(self, buffer: torch.Tensor | None, key: Any) -> None:
        if buffer is None:
            return
        if not (isinstance(key, tuple) and len(key) == 3 and key[0] == _SLAB_KEY_TAG):
            super().release(buffer, key)
            return

        _, cap_bytes, backing = key
        # Preserve async transfer ordering recorded by SwapTensor on the returned view.
        swap_event = buffer.__dict__.pop("_last_swap_event", None)
        if swap_event is not None:
            backing._last_swap_event = swap_event

        evicted: list[torch.Tensor] = []
        with self._lock:
            self._in_use_bytes = max(0, self._in_use_bytes - int(cap_bytes))
            if self.max_cached_bytes == 0 or int(cap_bytes) > self.max_cached_bytes:
                self.drops += 1
                dropped = True
            else:
                dropped = False
                while self._free_buffers and (
                    self._cached_bytes + int(cap_bytes) > self.max_cached_bytes
                ):
                    oldest_key, oldest_buffers = next(iter(self._free_buffers.items()))
                    oldest = oldest_buffers.popleft()
                    self._cached_bytes = max(
                        0,
                        self._cached_bytes
                        - int(oldest.numel()) * int(oldest.element_size()),
                    )
                    self.evictions += 1
                    evicted.append(oldest)
                    if not oldest_buffers:
                        del self._free_buffers[oldest_key]
                free_buffers = self._free_buffers.setdefault(int(cap_bytes), deque())
                free_buffers.append(backing)
                self._free_buffers.move_to_end(int(cap_bytes))
                self._cached_bytes += int(cap_bytes)
            self.peak_allocated_bytes = max(
                self.peak_allocated_bytes, self._in_use_bytes + self._cached_bytes
            )

        if dropped:
            self._wait_for_last_swap(backing)
        for oldest in evicted:
            self._wait_for_last_swap(oldest)

    def stats(self) -> dict[str, int]:
        with self._lock:
            free_buf_count = sum(len(q) for q in self._free_buffers.values())
            return {
                "allocations": int(self.allocations),
                "reuses": int(self.reuses),
                "capacity_reuses": int(self.capacity_reuses),
                "evictions": int(self.evictions),
                "acquire_evictions": int(self.acquire_evictions),
                "drops": int(self.drops),
                "cached_bytes": int(self._cached_bytes),
                "in_use_bytes": int(self._in_use_bytes),
                "peak_allocated_bytes": int(self.peak_allocated_bytes),
                "max_cached_bytes": int(self.max_cached_bytes),
                "slot_capacity_bytes": int(self.slot_capacity_bytes),
                "planned_num_slots": int(self.planned_num_slots),
                "slab_chunks_allocated": int(self.slab_chunks_allocated),
                "physical_pow2_pinned_bytes": int(self.physical_pow2_pinned_bytes),
                "physical_pageable_bytes": int(self.physical_pageable_bytes),
                "pageable_fallback_allocations": int(self.pageable_fallback_allocations),
                "free_bucket_count": int(len(self._free_buffers)),
                "free_buffer_count": int(free_buf_count),
            }


def collect_activation_offload_pool_stats(model: Any) -> list[dict[str, int]]:
    """Collect host-buffer pool diagnostics from all VeOmni offload managers on ``model``."""
    if model is None or not hasattr(model, "modules"):
        return []
    pools: dict[int, Any] = {}
    for submod in model.modules():
        manager = getattr(submod, "_veomni_offload_manager", None)
        pool = getattr(manager, "host_buffer_pool", None) if manager is not None else None
        if pool is not None:
            pools[id(pool)] = pool
    out: list[dict[str, int]] = []
    for pool in pools.values():
        stats_fn = getattr(pool, "stats", None)
        if callable(stats_fn):
            out.append(dict(stats_fn()))
            continue
        free_buffers = getattr(pool, "_free_buffers", {})
        out.append(
            {
                "allocations": int(getattr(pool, "allocations", 0)),
                "reuses": int(getattr(pool, "reuses", 0)),
                "evictions": int(getattr(pool, "evictions", 0)),
                "drops": int(getattr(pool, "drops", 0)),
                "cached_bytes": int(getattr(pool, "cached_bytes", 0)),
                "max_cached_bytes": int(getattr(pool, "max_cached_bytes", 0)),
                "free_bucket_count": int(len(free_buffers)),
                "free_buffer_count": int(sum(len(q) for q in free_buffers.values())),
            }
        )
    return out


@dataclass(frozen=True)
class LayerBoundaryGeometry:
    """Per-layer checkpoint boundary geometry extracted from a model or HF config."""

    num_layers: int
    hidden_size: int
    hc_mult: int
    top_k: int
    dtype_bytes: int
    boundary_bytes_per_layer: int
    total_params: int = 0


@dataclass(frozen=True)
class PartialActivationOffloadPlan:
    """Rank-invariant partial-layer async activation offload plan."""

    num_layers: int
    offloaded_layers: int
    kept_on_hbm_layers: int
    offloaded_layer_indices: tuple[int, ...]
    kept_hbm_layer_indices: tuple[int, ...]
    sentinel_layer_index: int | None
    module_patterns: tuple[str, ...]
    boundary_bytes_per_layer: int
    live_offload_bytes: int
    kept_hbm_ckpt_bytes: int
    available_ckpt_hbm_budget_bytes: int
    recommended_host_cache_limit_bytes: int
    effective_host_cache_limit_bytes: int
    host_cache_underprovisioned: bool
    source: str
    fp8_gpu_l2_reserve_bytes: int = 0
    budget_infeasible: bool = False
    budget_deficit_bytes: int = 0

    def to_dict(self) -> dict[str, Any]:
        return {
            "num_layers": self.num_layers,
            "offloaded_layers": self.offloaded_layers,
            "kept_on_hbm_layers": self.kept_on_hbm_layers,
            "sentinel_layer_index": self.sentinel_layer_index,
            "boundary_gib_per_layer": round(self.boundary_bytes_per_layer / _GIB, 4),
            "live_offload_gib": round(self.live_offload_bytes / _GIB, 3),
            "kept_hbm_ckpt_gib": round(self.kept_hbm_ckpt_bytes / _GIB, 3),
            "available_ckpt_hbm_budget_gib": round(
                self.available_ckpt_hbm_budget_bytes / _GIB, 3
            ),
            "fp8_gpu_l2_reserve_gib": round(self.fp8_gpu_l2_reserve_bytes / _GIB, 3),
            "budget_infeasible": self.budget_infeasible,
            "budget_deficit_bytes": self.budget_deficit_bytes,
            "budget_deficit_gib": round(self.budget_deficit_bytes / _GIB, 3),
            "recommended_host_cache_limit_gib": round(
                self.recommended_host_cache_limit_bytes / _GIB, 3
            ),
            "effective_host_cache_limit_gib": round(
                self.effective_host_cache_limit_bytes / _GIB, 3
            ),
            "host_cache_underprovisioned": self.host_cache_underprovisioned,
            "source": self.source,
        }


def resolve_decoder_layer_container(model: Any) -> tuple[str, Any]:
    """Locate the sequential decoder layer container and its dotted attribute prefix."""
    inner = getattr(model, "model", None)
    if inner is not None:
        lm = getattr(inner, "language_model", None)
        if lm is not None and hasattr(lm, "layers"):
            return "model.language_model.layers", lm.layers
        if hasattr(inner, "layers"):
            return "model.layers", inner.layers
    lm = getattr(model, "language_model", None)
    if lm is not None and hasattr(lm, "layers"):
        return "language_model.layers", lm.layers
    if hasattr(model, "layers"):
        return "layers", model.layers
    raise ValueError(
        f"Cannot locate decoder layers container on model of type {type(model).__name__}"
    )


def _extract_text_config(model_or_config: Any) -> Any:
    cfg = getattr(model_or_config, "config", model_or_config)
    text_cfg = getattr(cfg, "text_config", None)
    if text_cfg is not None:
        return text_cfg
    if isinstance(cfg, dict):
        return cfg.get("text_config", cfg)
    return cfg


def _cfg_get(cfg: Any, key: str, default: Any = None) -> Any:
    if isinstance(cfg, dict):
        return cfg.get(key, default)
    return getattr(cfg, key, default)


def extract_layer_boundary_geometry(
    model_or_config: Any,
    *,
    tokens_per_gpu: int,
    dtype_bytes: int = 2,
    num_layers_override: int | None = None,
) -> LayerBoundaryGeometry:
    """Derive exact per-layer checkpoint boundary size from model/config metadata."""
    if int(tokens_per_gpu) <= 0:
        raise ValueError(f"tokens_per_gpu must be > 0, got {tokens_per_gpu}")
    if int(dtype_bytes) <= 0:
        raise ValueError(f"dtype_bytes must be > 0, got {dtype_bytes}")

    text_cfg = _extract_text_config(model_or_config)
    num_layers = num_layers_override
    if num_layers is None:
        try:
            _, layers = resolve_decoder_layer_container(model_or_config)
            num_layers = len(layers)
        except ValueError:
            num_layers = _cfg_get(text_cfg, "num_hidden_layers")
    if num_layers is None or int(num_layers) <= 0:
        raise ValueError(f"Unable to determine positive num_layers (got {num_layers!r})")

    hidden_size = _cfg_get(text_cfg, "hidden_size")
    if hidden_size is None or int(hidden_size) <= 0:
        raise ValueError(f"Unable to determine positive hidden_size (got {hidden_size!r})")

    hc_mult = int(_cfg_get(text_cfg, "hc_mult", 1) or 1)
    if hc_mult <= 0:
        hc_mult = 1

    top_k = int(
        _cfg_get(text_cfg, "num_experts_per_tok", None)
        or _cfg_get(text_cfg, "top_k", None)
        or 1
    )
    if top_k <= 0:
        top_k = 1

    total_params = 0
    params_fn = getattr(model_or_config, "parameters", None)
    if callable(params_fn):
        total_params = sum(int(p.numel()) for p in params_fn())

    boundary_bytes = int(tokens_per_gpu) * int(hidden_size) * hc_mult * int(dtype_bytes)
    return LayerBoundaryGeometry(
        num_layers=int(num_layers),
        hidden_size=int(hidden_size),
        hc_mult=hc_mult,
        top_k=top_k,
        dtype_bytes=int(dtype_bytes),
        boundary_bytes_per_layer=boundary_bytes,
        total_params=total_params,
    )


def query_rank_invariant_hbm_bytes(
    *,
    device: torch.device | int | None = None,
    fallback_bytes: int | None = None,
) -> int:
    """Return total GPU HBM bytes reduced with ``MIN`` across all distributed ranks."""
    local_bytes: int
    if torch.cuda.is_available():
        dev = torch.cuda.current_device() if device is None else device
        local_bytes = int(torch.cuda.get_device_properties(dev).total_memory)
    elif fallback_bytes is not None and int(fallback_bytes) > 0:
        local_bytes = int(fallback_bytes)
    else:
        local_bytes = _DEFAULT_B200_HBM_BYTES

    if dist.is_available() and dist.is_initialized() and dist.get_world_size() > 1:
        backend = str(dist.get_backend()).lower()
        t_dev = (
            torch.device("cuda", torch.cuda.current_device())
            if "nccl" in backend and torch.cuda.is_available()
            else torch.device("cpu")
        )
        buf = torch.tensor([local_bytes], dtype=torch.int64, device=t_dev)
        dist.all_reduce(buf, op=dist.ReduceOp.MIN)
        return int(buf.item())
    return local_bytes


def estimate_available_ckpt_hbm_budget_bytes(
    *,
    total_hbm_bytes: int,
    tokens_per_gpu: int,
    hidden_size: int,
    num_layers: int,
    top_k: int = 1,
    dtype_bytes: int = 2,
    fsdp_cpu_offload: bool = True,
    fsdp_size: int = 1,
    total_params: int = 0,
    include_optimizer_step: bool = True,
    use_swap_adamw: bool = False,
    usable_hbm_fraction: float = _DEFAULT_USABLE_HBM_FRACTION,
    keep_dense_unsharded_after_forward: bool = True,
    multimodal_vision_reserve_bytes: int = 0,
    forward_prefetch_blocks: int = 1,
    fp8_gpu_l2_reserve_bytes: int = 0,
) -> int:
    """Estimate rank-invariant HBM budget available for resident checkpoint boundaries.

    Leaves ``1 - usable_hbm_fraction`` (~16%, ~28.5 GiB on B200) for caching-allocator
    fragmentation and worst-rank MoE token-routing skew, and subtracts static model/FSDP
    residency plus single-layer backward transient memory. When
    ``keep_dense_unsharded_after_forward=False``, credits back the freed unsharded dense
    layer footprint (~12.8 GiB on 40L DeepSeek-V4.1 -> ~5 fewer offloaded layers). When
    ``multimodal_vision_reserve_bytes > 0``, reserves HBM for replicated frozen ViT weights,
    ViT forward activations, and trainable vision aligner states. When
    ``forward_prefetch_blocks > 1``, reserves ``1.8 GiB * (forward_prefetch_blocks - 1)``
    for the additional simultaneously unsharded FSDP2 decoder block(s). When
    ``fp8_gpu_l2_reserve_bytes > 0``, subtracts the planned lazy GPU L2 FP8 AllGather
    slab reservation so Step-1 slab materialization does not trigger allocator OOM retries.
    """
    if int(total_hbm_bytes) <= 0:
        raise ValueError(f"total_hbm_bytes must be > 0, got {total_hbm_bytes}")
    if not (0.0 < float(usable_hbm_fraction) <= 1.0):
        raise ValueError(
            f"usable_hbm_fraction must be in (0, 1], got {usable_hbm_fraction}"
        )
    if int(multimodal_vision_reserve_bytes) < 0:
        raise ValueError(
            f"multimodal_vision_reserve_bytes must be >= 0, got {multimodal_vision_reserve_bytes}"
        )
    if (
        isinstance(fp8_gpu_l2_reserve_bytes, bool)
        or not isinstance(fp8_gpu_l2_reserve_bytes, int)
        or fp8_gpu_l2_reserve_bytes < 0
    ):
        raise ValueError(
            f"fp8_gpu_l2_reserve_bytes must be an integer >= 0, got {fp8_gpu_l2_reserve_bytes!r}"
        )
    if (
        isinstance(forward_prefetch_blocks, bool)
        or not isinstance(forward_prefetch_blocks, int)
        or forward_prefetch_blocks < 1
    ):
        raise ValueError(
            f"forward_prefetch_blocks must be an integer >= 1, got {forward_prefetch_blocks!r}"
        )

    usable_bytes = int(float(total_hbm_bytes) * float(usable_hbm_fraction))
    token_hidden_bytes = int(tokens_per_gpu) * int(hidden_size) * int(dtype_bytes)
    transient_multiplier = 40.0 + 9.0 * float(max(1, int(top_k)))
    transient_bytes = int(token_hidden_bytes * transient_multiplier)

    if fsdp_cpu_offload:
        # Weights & optimizer live on CPU; GPU holds compact dense/L2 FP8 cache + FSDP buffers.
        # Calibrated to live Step-505 mem_step505_rank0.pickle (22.75 GiB persistent active
        # HBM on 40L DeepSeek-V4.1 when dense layers reshard after forward -> 23.2 GiB static
        # base; 36.0 GiB when dense layers stay unsharded) and live 32xB200 R7 gates
        # (65K K=18: -72% soft-OOM retries & -410 ms bwd_s vs K=17; 73K pf=2 K=24: 10/10 PASS
        # vs Step-1 ncclCuMemAlloc OOM at K=22). Derives K=18/40 at 65K (48 GiB pow2 slab)
        # and K=24/40 at 73K under forward_prefetch_blocks=2.
        static_base_bytes = int((10.0 + 0.65 * float(max(1, int(num_layers)))) * _GIB)
        if not keep_dense_unsharded_after_forward:
            # Resharding dense layers after forward frees ~0.32 GiB/layer (capped at 14 GiB).
            dense_credit = min(int(14.0 * _GIB), int(0.32 * float(max(1, int(num_layers))) * _GIB))
            static_base_bytes = max(int(16.0 * _GIB), static_base_bytes - dense_credit)
    else:
        bytes_per_param = 4  # BF16/FP8 weight shard + grad shard
        if include_optimizer_step and not use_swap_adamw:
            bytes_per_param += 8  # FP32 master + moments (or BF16 moments + FP32 master)
        sharded_state_bytes = (
            (int(total_params) * bytes_per_param) // max(1, int(fsdp_size))
            if int(total_params) > 0
            else int(48.0 * _GIB)
        )
        static_base_bytes = int(12.0 * _GIB) + sharded_state_bytes

    prefetch_reserve_bytes = (
        max(0, int(forward_prefetch_blocks) - 1)
        * _DEFAULT_FORWARD_PREFETCH_EXTRA_BLOCK_HBM_BYTES
    )
    return max(
        0,
        usable_bytes
        - static_base_bytes
        - transient_bytes
        - int(multimodal_vision_reserve_bytes)
        - prefetch_reserve_bytes
        - int(fp8_gpu_l2_reserve_bytes),
    )


def compute_partial_activation_offload_plan(
    *,
    num_layers: int,
    boundary_bytes_per_layer: int,
    available_ckpt_hbm_budget_bytes: int,
    layer_prefix: str = "model.layers",
    explicit_offload_layers: int | None = None,
    host_cache_limit_gb: float | None = None,
    fp8_gpu_l2_reserve_bytes: int = 0,
) -> PartialActivationOffloadPlan:
    """Compute a rank-invariant early-offload / late-HBM partial activation offload plan.

    VeOmni's ``async_save_on_cpu`` keeps the final wrapped module (``block_idx == depth - 1``)
    in HBM while using its forward entry to detach the previous layer's GPU storage.
    To offload exactly ``K`` early layers (``0 .. K - 1``) and keep ``L - K`` late layers
    (``K .. L - 1``) in HBM, we pass ``K + 1`` module paths (``0 .. K``) so layer ``K``
    acts as the HBM-resident sentinel and backward prefetch trigger for layer ``K - 1``.
    """
    n_layers = int(num_layers)
    b_per_layer = int(boundary_bytes_per_layer)
    budget = max(0, int(available_ckpt_hbm_budget_bytes))

    if n_layers <= 0:
        raise ValueError(f"num_layers must be > 0, got {num_layers}")
    if b_per_layer < 0:
        raise ValueError(
            f"boundary_bytes_per_layer must be >= 0, got {boundary_bytes_per_layer}"
        )
    if host_cache_limit_gb is not None:
        if isinstance(host_cache_limit_gb, bool) or float(host_cache_limit_gb) <= 0.0:
            raise ValueError(
                f"host_cache_limit_gb must be > 0 when set, got {host_cache_limit_gb!r}"
            )

    max_offloadable = max(0, n_layers - 1)
    if explicit_offload_layers is not None:
        if isinstance(explicit_offload_layers, bool):
            raise ValueError(
                f"explicit_offload_layers must be an int, got {explicit_offload_layers!r}"
            )
        req_k = int(explicit_offload_layers)
        if req_k < 0 or req_k > n_layers:
            raise ValueError(
                f"explicit_offload_layers must be in [0, {n_layers}], got {req_k}"
            )
        offloaded_layers = min(req_k, max_offloadable)
        source = "explicit_layers"
    else:
        total_ckpt_bytes = n_layers * b_per_layer
        if b_per_layer == 0 or total_ckpt_bytes <= budget:
            offloaded_layers = 0
            source = "disabled_fits_hbm"
        elif budget < b_per_layer:
            # At least 1 layer must remain HBM-resident as the offload sentinel
            # (or the sole layer when num_layers == 1), so even maximal offload
            # cannot fit within the stated checkpoint HBM budget.
            offloaded_layers = max_offloadable
            source = "auto_hbm_infeasible"
        else:
            kept_layers = max(1, min(n_layers, budget // b_per_layer))
            offloaded_layers = max(0, min(max_offloadable, n_layers - kept_layers))
            source = "auto_hbm"

    kept_on_hbm_layers = n_layers - offloaded_layers
    offloaded_indices = tuple(range(offloaded_layers))
    kept_indices = tuple(range(offloaded_layers, n_layers))
    sentinel_idx = offloaded_layers if offloaded_layers > 0 else None
    prefix = str(layer_prefix).rstrip(".")
    module_patterns = (
        tuple(f"{prefix}.{idx}" for idx in range(offloaded_layers + 1))
        if offloaded_layers > 0
        else ()
    )

    live_offload_bytes = offloaded_layers * b_per_layer
    kept_hbm_ckpt_bytes = kept_on_hbm_layers * b_per_layer
    budget_deficit_bytes = max(0, kept_hbm_ckpt_bytes - budget) if b_per_layer > 0 else 0
    budget_infeasible = bool(b_per_layer > 0 and kept_hbm_ckpt_bytes > budget)
    if live_offload_bytes == 0:
        recommended_host_cache_bytes = 0
    else:
        raw_rec = live_offload_bytes * _DEFAULT_HOST_CACHE_HEADROOM
        recommended_host_cache_bytes = max(
            _MIN_HOST_CACHE_BYTES,
            int(math.ceil(raw_rec / _GIB)) * _GIB,
        )

    if host_cache_limit_gb is None:
        effective_host_cache_bytes = recommended_host_cache_bytes
    else:
        effective_host_cache_bytes = int(float(host_cache_limit_gb) * _GIB)

    underprovisioned = (
        offloaded_layers > 0
        and live_offload_bytes > 0
        and effective_host_cache_bytes < live_offload_bytes
    )

    return PartialActivationOffloadPlan(
        num_layers=n_layers,
        offloaded_layers=offloaded_layers,
        kept_on_hbm_layers=kept_on_hbm_layers,
        offloaded_layer_indices=offloaded_indices,
        kept_hbm_layer_indices=kept_indices,
        sentinel_layer_index=sentinel_idx,
        module_patterns=module_patterns,
        boundary_bytes_per_layer=b_per_layer,
        live_offload_bytes=live_offload_bytes,
        kept_hbm_ckpt_bytes=kept_hbm_ckpt_bytes,
        available_ckpt_hbm_budget_bytes=budget,
        recommended_host_cache_limit_bytes=recommended_host_cache_bytes,
        effective_host_cache_limit_bytes=effective_host_cache_bytes,
        host_cache_underprovisioned=underprovisioned,
        source=source,
        fp8_gpu_l2_reserve_bytes=max(0, int(fp8_gpu_l2_reserve_bytes)),
        budget_infeasible=budget_infeasible,
        budget_deficit_bytes=budget_deficit_bytes,
    )


def _first_grad_tensor(output: Any) -> torch.Tensor | None:
    if isinstance(output, torch.Tensor):
        return output if output.requires_grad else None
    if isinstance(output, (tuple, list)):
        for item in output:
            if isinstance(item, torch.Tensor) and item.requires_grad:
                return item
    return None


def _attach_sentinel_backward_prefetch_hook(
    sentinel_module: torch.nn.Module,
    *,
    sentinel_layer_idx: int,
) -> Any:
    """Trigger async H2D prefetch of layer ``K - 1`` as sentinel layer ``K`` enters backward.

    Uses a lightweight autograd tensor hook attached to ``sentinel_module``'s output
    during grad-enabled forward (zero module ``BackwardHook`` wrappers, zero FSDP2
    hook interference, zero gradient modification -> exact 0-ULP).
    """
    if getattr(sentinel_module, "_invrl_sentinel_prefetch_hook_installed", False):
        return None

    def _forward_hook(module: torch.nn.Module, _inputs: Any, output: Any) -> None:
        if not torch.is_grad_enabled() or torch.is_inference_mode_enabled():
            return
        manager = getattr(module, "_veomni_offload_manager", None)
        if manager is None:
            return
        out_tensor = _first_grad_tensor(output)
        if out_tensor is None:
            return

        def _on_sentinel_bwd_entry(_grad: torch.Tensor) -> None:
            if getattr(manager, "items", None):
                swap_stream = getattr(manager, "swap_stream", None)
                manager.prefetch_get(sentinel_layer_idx, swap_stream, swap_stream)
            return None

        out_tensor.register_hook(_on_sentinel_bwd_entry)

    handle = sentinel_module.register_forward_hook(_forward_hook)
    sentinel_module._invrl_sentinel_prefetch_hook_installed = True
    sentinel_module._invrl_sentinel_prefetch_hook_handle = handle
    return handle


def apply_partial_async_activation_offload(
    model: torch.nn.Module,
    *,
    tokens_per_gpu: int,
    fsdp_cpu_offload: bool = True,
    fsdp_size: int = 1,
    explicit_offload_layers: int | None = None,
    host_cache_limit_gb: float | None = None,
    include_optimizer_step: bool = True,
    use_swap_adamw: bool = False,
    dtype_bytes: int = 2,
    total_hbm_bytes: int | None = None,
    available_ckpt_hbm_budget_bytes: int | None = None,
    keep_dense_unsharded_after_forward: bool = True,
    multimodal_vision_reserve_bytes: int = 0,
    forward_prefetch_blocks: int = 1,
    fp8_gpu_l2_reserve_bytes: int = 0,
    rank: int = 0,
) -> PartialActivationOffloadPlan:
    """Plan and attach HBM-derived partial-layer async activation offload to ``model``.

    Must be called on the unparallelized model *before* ``build_parallelize_model``
    so VeOmni's ``saved_tensors_hooks`` wrap outside gradient checkpointing and FSDP2.
    """
    layer_prefix, layers = resolve_decoder_layer_container(model)
    geom = extract_layer_boundary_geometry(
        model,
        tokens_per_gpu=tokens_per_gpu,
        dtype_bytes=dtype_bytes,
        num_layers_override=len(layers),
    )

    if available_ckpt_hbm_budget_bytes is None:
        hbm_bytes = (
            int(total_hbm_bytes)
            if total_hbm_bytes is not None
            else query_rank_invariant_hbm_bytes()
        )
        budget_bytes = estimate_available_ckpt_hbm_budget_bytes(
            total_hbm_bytes=hbm_bytes,
            tokens_per_gpu=tokens_per_gpu,
            hidden_size=geom.hidden_size,
            num_layers=geom.num_layers,
            top_k=geom.top_k,
            dtype_bytes=geom.dtype_bytes,
            fsdp_cpu_offload=fsdp_cpu_offload,
            fsdp_size=fsdp_size,
            total_params=geom.total_params,
            include_optimizer_step=include_optimizer_step,
            use_swap_adamw=use_swap_adamw,
            keep_dense_unsharded_after_forward=keep_dense_unsharded_after_forward,
            multimodal_vision_reserve_bytes=multimodal_vision_reserve_bytes,
            forward_prefetch_blocks=forward_prefetch_blocks,
            fp8_gpu_l2_reserve_bytes=fp8_gpu_l2_reserve_bytes,
        )
    else:
        budget_bytes = max(0, int(available_ckpt_hbm_budget_bytes))

    plan = compute_partial_activation_offload_plan(
        num_layers=geom.num_layers,
        boundary_bytes_per_layer=geom.boundary_bytes_per_layer,
        available_ckpt_hbm_budget_bytes=budget_bytes,
        layer_prefix=layer_prefix,
        explicit_offload_layers=explicit_offload_layers,
        host_cache_limit_gb=host_cache_limit_gb,
        fp8_gpu_l2_reserve_bytes=fp8_gpu_l2_reserve_bytes,
    )

    if plan.budget_infeasible:
        kept_gib = plan.kept_hbm_ckpt_bytes / _GIB
        budget_gib = plan.available_ckpt_hbm_budget_bytes / _GIB
        deficit_gib = plan.budget_deficit_bytes / _GIB
        record_degradation(
            "activation_offload",
            "hbm_budget_infeasible",
            (
                f"activation offload plan requires {kept_gib:.2f} GiB of resident HBM "
                f"checkpoint boundaries ({plan.kept_on_hbm_layers}/{plan.num_layers} layers) "
                f"exceeding the available budget of {budget_gib:.2f} GiB "
                f"(deficit={deficit_gib:.2f} GiB, source={plan.source})."
            ),
            bucket=f"L{plan.num_layers}_K{plan.offloaded_layers}",
            severity="warning",
            num_layers=plan.num_layers,
            offloaded_layers=plan.offloaded_layers,
            kept_on_hbm_layers=plan.kept_on_hbm_layers,
            kept_hbm_ckpt_gib=round(kept_gib, 3),
            available_ckpt_hbm_budget_gib=round(budget_gib, 3),
            budget_deficit_gib=round(deficit_gib, 3),
            source=plan.source,
        )

    if plan.host_cache_underprovisioned:
        live_gib = plan.live_offload_bytes / _GIB
        cap_gib = plan.effective_host_cache_limit_bytes / _GIB
        rec_gib = plan.recommended_host_cache_limit_bytes / _GIB
        record_degradation(
            "activation_offload",
            "host_cache_underprovisioned",
            (
                f"async activation offload host cache limit ({cap_gib:.2f} GiB) is smaller than "
                f"live offloaded activations ({live_gib:.2f} GiB across {plan.offloaded_layers}/"
                f"{plan.num_layers} layers); PinnedBufferPool.release() will evict buffers and "
                f"synchronize cudaFreeHost() mid-backward, causing cross-rank NCCL stalls. "
                f"Omit host_cache_limit_gb for auto-sizing or set >= {rec_gib:.1f} GiB."
            ),
            bucket=f"L{plan.num_layers}_K{plan.offloaded_layers}",
            severity="warning",
            offloaded_layers=plan.offloaded_layers,
            num_layers=plan.num_layers,
            live_offload_gib=round(live_gib, 3),
            host_cache_limit_gib=round(cap_gib, 3),
            recommended_host_cache_limit_gib=round(rec_gib, 3),
        )

    if plan.offloaded_layers > 0:
        from veomni.distributed.async_offload import apply_async_activation_offload

        host_pool = CapacityReusingPinnedBufferPool(
            max_cached_bytes=plan.effective_host_cache_limit_bytes,
            slot_capacity_bytes=plan.boundary_bytes_per_layer,
            planned_num_slots=plan.offloaded_layers,
        )
        apply_async_activation_offload(
            model,
            list(plan.module_patterns),
            host_buffer_pool=host_pool,
        )
        assert plan.sentinel_layer_index is not None
        _attach_sentinel_backward_prefetch_hook(
            layers[plan.sentinel_layer_index],
            sentinel_layer_idx=plan.sentinel_layer_index,
        )

    model._invrl_activation_offload_plan = plan
    if rank == 0:
        off_rng = (
            f"0..{plan.offloaded_layers - 1}" if plan.offloaded_layers > 0 else "none"
        )
        kept_rng = (
            f"{plan.offloaded_layers}..{plan.num_layers - 1}"
            if plan.kept_on_hbm_layers > 0
            else "none"
        )
        msg = (
            f"[activation-offload] source={plan.source} "
            f"offloaded_layers={plan.offloaded_layers}/{plan.num_layers} ({off_rng}) "
            f"kept_on_hbm={plan.kept_on_hbm_layers} ({kept_rng}) "
            f"sentinel={plan.sentinel_layer_index} "
            f"boundary={plan.boundary_bytes_per_layer / _GIB:.3f}GiB/L "
            f"live_offload={plan.live_offload_bytes / _GIB:.2f}GiB "
            f"kept_hbm={plan.kept_hbm_ckpt_bytes / _GIB:.2f}GiB "
            f"ckpt_budget={plan.available_ckpt_hbm_budget_bytes / _GIB:.2f}GiB "
            f"fp8_l2_reserve={plan.fp8_gpu_l2_reserve_bytes / _GIB:.2f}GiB "
            f"budget_infeasible={plan.budget_infeasible} "
            f"budget_deficit={plan.budget_deficit_bytes / _GIB:.2f}GiB "
            f"host_pool_cap={plan.effective_host_cache_limit_bytes / _GIB:.2f}GiB "
            f"(recommended={plan.recommended_host_cache_limit_bytes / _GIB:.2f}GiB, "
            f"underprovisioned={plan.host_cache_underprovisioned})"
        )
        logger.info("%s", msg)
        print(msg, file=sys.stderr, flush=True)
    return plan


__all__ = [
    "CapacityReusingPinnedBufferPool",
    "LayerBoundaryGeometry",
    "PartialActivationOffloadPlan",
    "apply_partial_async_activation_offload",
    "collect_activation_offload_pool_stats",
    "compute_partial_activation_offload_plan",
    "compute_pow2_optimal_slab_chunks",
    "estimate_available_ckpt_hbm_budget_bytes",
    "extract_layer_boundary_geometry",
    "next_pow2_bytes",
    "query_rank_invariant_hbm_bytes",
    "resolve_decoder_layer_container",
]
