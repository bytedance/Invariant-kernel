# Copyright (c) 2026 ByteDance Ltd. and/or its affiliates
# SPDX-License-Identifier: MIT

"""Shared VeOmni host-memory guardrails, reusable pinned HtoD staging, and best-fit pool helpers.

Lives in ``integrations/veomni/`` (strictly acyclic — zero trainer/dataset-helper imports)
so standalone benchmarks, VeRL RL engines, CPU-offload AdamW, FP8 all-gather, activation
offload, and multi-node SFT share one canonical host-RAM and pinned-memory toolkit:
  - Watermark-boost- and clean-page-cache-immune ``compute_effective_avail_bytes`` +
    ``read_proc_meminfo`` + ``read_host_effective_meminfo_bytes``.
  - Fail-closed cluster-synchronized :class:`HostRamGuardrail` +
    :func:`compute_host_ram_drift_warmup_steps`.
  - Zero-churn single-buffer :class:`ReusablePinnedH2DStage` for ~25 GB/s async DMA HtoD.
  - Shared best-fit pinned buffer selection (:func:`pop_best_fit_buffer` and
    :func:`pop_best_fit_capacity_bucket`).

Zero environment variables are read or mutated inside this module (Decision 0011).
"""

from __future__ import annotations

from collections import OrderedDict, deque
from collections.abc import Mapping
import json
import logging
from pathlib import Path
import sys
import threading
from typing import Any, NoReturn

import torch
import torch.distributed as dist

logger = logging.getLogger(__name__)

HOST_RAM_MEMINFO_KEYS: tuple[str, ...] = (
    "MemTotal",
    "MemFree",
    "MemAvailable",
    "Buffers",
    "Cached",
    "Active(file)",
    "Inactive(file)",
    "Dirty",
    "Writeback",
    "AnonPages",
    "Shmem",
    "Mlocked",
    "Unevictable",
    "Active(anon)",
    "Inactive(anon)",
    "Slab",
    "SReclaimable",
    "SUnreclaim",
)
_GIB_BYTES: float = float(1024**3)


# ---------------------------------------------------------------------------
# Linux /proc/meminfo & Watermark-Boost-Immune Effective Available RAM
# ---------------------------------------------------------------------------


def read_proc_meminfo(meminfo_path: str | Path = "/proc/meminfo") -> dict[str, int]:
    """Parse Linux ``/proc/meminfo`` counters into a ``{field: bytes}`` mapping."""
    out: dict[str, int] = {}
    p = Path(meminfo_path)
    try:
        raw = p.read_text(encoding="utf-8")
    except OSError:
        return out
    for line in raw.splitlines():
        if ":" not in line:
            continue
        key, rest = line.split(":", 1)
        parts = rest.strip().split()
        if not parts:
            continue
        try:
            val = int(parts[0])
        except ValueError:
            continue
        unit = parts[1].lower() if len(parts) >= 2 else ""
        if unit == "kb":
            val *= 1024
        elif unit == "mb":
            val *= 1024 * 1024
        elif unit == "gb":
            val *= 1024**3
        out[key.strip()] = val
    return out


def compute_effective_avail_bytes(info: Mapping[str, int]) -> int:
    """Compute checkpoint- and watermark-boost-safe effective available Host RAM in bytes.

    Matches Layer-A watchdog formula:
    ``clean_reclaim = max(0, Buffers + Active(file) + Inactive(file) + SReclaimable - Dirty - Writeback)``
    ``eff = min(MemTotal, max(MemAvailable, MemFree + (clean_reclaim * 85) // 100))``.
    On Linux 5.15 hosts with high ``vm.watermark_scale_factor`` / ``watermark_boost_factor``,
    transient THP extfrag watermark boosts can temporarily subtract >300 GiB from
    ``MemAvailable`` and multi-TB NAS checkpoint saves temporarily populate >500 GiB of
    clean reclaimable file page cache while anonymous RSS and Shmem remain flat.
    """
    mem_avail = int(info.get("MemAvailable", 0))
    mem_free = int(info.get("MemFree", 0))
    clean_reclaim = max(
        0,
        int(info.get("Buffers", 0))
        + int(info.get("Active(file)", 0))
        + int(info.get("Inactive(file)", 0))
        + int(info.get("SReclaimable", 0))
        - int(info.get("Dirty", 0))
        - int(info.get("Writeback", 0)),
    )
    eff = max(mem_avail, mem_free + (clean_reclaim * 85) // 100)
    mem_total = int(info.get("MemTotal", 0))
    if mem_total > 0:
        eff = min(mem_total, eff)
    return max(0, eff)


def read_host_effective_meminfo_bytes(
    meminfo_path: str | Path = "/proc/meminfo",
) -> tuple[int, int]:
    """Return ``(mem_total_bytes, effective_available_bytes)`` from Linux ``/proc/meminfo``.

    Uses :func:`compute_effective_avail_bytes` so clean reclaimable page cache
    (e.g. after a multi-TB DCP checkpoint save) or transient kernel watermark boosts
    never artificially deflate available host RAM budgets.
    """
    info = read_proc_meminfo(meminfo_path)
    total_b = int(info.get("MemTotal", 0))
    if total_b <= 0 or "MemAvailable" not in info:
        return 0, 0
    return total_b, compute_effective_avail_bytes(info)


def compute_host_ram_drift_warmup_steps(
    *,
    start_step: int,
    enable_speculative_bwd: bool,
    profile_step: int,
) -> int:
    """Compute the global step index through which rolling Host-RAM drift checks wait.

    Ensures post-resume pool warmup (``start_step + base_warmup``) and any future
    one-shot CUDA profiler step (``profile_step + 1`` when ``profile_step > start_step``)
    settle before rolling 20-step drift comparison begins, without double-adding
    ``start_step + profile_step`` on resumed runs.
    """
    base_warmup = 5 if enable_speculative_bwd else 2
    warmup_until = int(start_step) + base_warmup
    if int(profile_step) > int(start_step):
        warmup_until = max(warmup_until, int(profile_step) + 1)
    return warmup_until


class HostRamGuardrail:
    """Layer-B in-process Host-RAM floor & drift guardrail for multi-node training.

    Enforces two fail-closed checks (exiting with code ``137`` after dumping full
    diagnostics to ``stderr`` and ``<output_dir>/host_ram_guard_rank<rank>.log``):
      1. **Pre-microbatch local check:** fast local ``/proc/meminfo`` effective-available
         check before each forward pass (zero collective overhead mid-step).
      2. **Post-step synchronized check:** 4-int ``dist.all_reduce(MIN)`` of
         ``(eff_avail, MemTotal, MemAvailable, MemFree)`` across all ranks enforcing both
         the cluster-min available floor (default ``550 GiB``) and a rolling ``W``-step
         drift ceiling (default ``<= +25 GiB`` drop in cluster-min ``eff_avail`` over
         ``20`` steady-state steps after warmup).
    """

    def __init__(
        self,
        *,
        min_avail_gib: float = 550.0,
        drift_window_steps: int = 20,
        max_drift_gib: float = 25.0,
        drift_warmup_steps: int = 2,
        meminfo_path: str | Path = "/proc/meminfo",
        log_tag: str = "sft",
    ) -> None:
        self.min_avail_gib = max(0.0, float(min_avail_gib))
        self.drift_window_steps = max(0, int(drift_window_steps))
        self.max_drift_gib = max(0.0, float(max_drift_gib))
        self.drift_warmup_steps = max(0, int(drift_warmup_steps))
        self.meminfo_path = Path(meminfo_path)
        self.log_tag = str(log_tag)
        self._avail_history: deque[float] = deque(
            maxlen=max(1, self.drift_window_steps + 1)
        )
        self._last_spec_shadow_bytes: int = 0
        self._warned_small_host = False

    def on_checkpoint_saved(self, *, step: int, settle_steps: int = 2) -> None:
        """Reset rolling drift history after a multi-TB checkpoint save.

        A multi-TB DCP checkpoint write temporarily fills hundreds of GiB of Linux file
        page cache and dirty writeback buffers, shifting ``eff_avail`` even when anonymous
        RSS is flat. Clearing the rolling window and allowing ``settle_steps`` for
        writeback drain prevents false drift aborts on steps immediately following a save
        while keeping the hard ``min_avail_gib`` floor enforced on every microbatch/step.
        """
        self._avail_history.clear()
        self.drift_warmup_steps = max(
            self.drift_warmup_steps,
            int(step) + max(0, int(settle_steps)),
        )

    def _effective_min_avail_gib(self, mem_total_gib: float) -> float:
        if self.min_avail_gib <= 0.0:
            return 0.0
        if mem_total_gib > 0.0 and mem_total_gib <= self.min_avail_gib:
            clamped = max(1.0, mem_total_gib * 0.05)
            if not self._warned_small_host:
                self._warned_small_host = True
                logger.warning(
                    "[%s-ram-guard] host MemTotal=%.1f GiB <= configured host_ram_min_avail_gib=%.1f GiB; "
                    "clamping local floor to %.1f GiB (5%% of MemTotal).",
                    self.log_tag,
                    mem_total_gib,
                    self.min_avail_gib,
                    clamped,
                )
            return clamped
        return self.min_avail_gib

    def _format_diagnostics(
        self,
        *,
        reason: str,
        step: int,
        mb_idx: int | None,
        model: Any,
        device: torch.device,
        rank: int,
        local_info: Mapping[str, int],
        extra: Mapping[str, Any] | None = None,
    ) -> str:
        from invariant_kernel.integrations.veomni.activation_offload import (
            collect_activation_offload_pool_stats,
        )

        lines = [
            f"[{self.log_tag}-ram-guard] ABORT(exit=137) reason={reason} "
            f"step={step} mb_idx={mb_idx} rank={rank}",
        ]
        if extra:
            lines.append(
                f"[{self.log_tag}-ram-guard] metrics={json.dumps(dict(extra), sort_keys=True)}"
            )
        lines.append("=== /proc/meminfo (selected) ===")
        for key in HOST_RAM_MEMINFO_KEYS:
            if key in local_info:
                lines.append(f"  {key}: {local_info[key] / _GIB_BYTES:.3f} GiB ({local_info[key]} B)")
        try:
            pool_stats = collect_activation_offload_pool_stats(model)
        except Exception as exc:
            pool_stats = [{"error": str(exc)}]  # type: ignore[list-item]
        lines.append("=== PinnedBufferPool stats ===")
        lines.append(json.dumps(pool_stats, indent=2, sort_keys=True))
        if device.type == "cuda" and torch.cuda.is_available():
            lines.append("=== torch.cuda.memory_summary() ===")
            try:
                lines.append(torch.cuda.memory_summary(device=device, abbreviated=False))
            except Exception as exc:
                lines.append(f"<failed to collect cuda memory_summary: {exc}>")
        return "\n".join(lines) + "\n"

    def _abort(
        self,
        *,
        reason: str,
        step: int,
        mb_idx: int | None,
        model: Any,
        device: torch.device,
        output_dir: Path | None,
        rank: int,
        local_info: Mapping[str, int],
        extra: Mapping[str, Any] | None = None,
    ) -> NoReturn:
        diag = self._format_diagnostics(
            reason=reason,
            step=step,
            mb_idx=mb_idx,
            model=model,
            device=device,
            rank=rank,
            local_info=local_info,
            extra=extra,
        )
        if output_dir is not None:
            try:
                output_dir.mkdir(parents=True, exist_ok=True)
                dump_path = output_dir / f"host_ram_guard_rank{rank}.log"
                dump_path.write_text(diag, encoding="utf-8")
            except Exception as exc:
                print(
                    f"[{self.log_tag}-ram-guard] failed writing diagnostic dump: {exc}",
                    file=sys.stderr,
                    flush=True,
                )
        print(diag, file=sys.stderr, flush=True)
        sys.exit(137)

    def check_pre_microbatch(
        self,
        *,
        step: int,
        mb_idx: int,
        model: Any,
        device: torch.device,
        output_dir: Path | None,
        rank: int,
    ) -> dict[str, float]:
        info = read_proc_meminfo(self.meminfo_path)
        if "MemAvailable" not in info:
            return {
                "local_avail_gib": float("nan"),
                "local_eff_avail_gib": float("nan"),
                "memfree_gib": float("nan"),
                "unevictable_gib": float("nan"),
                "shmem_gib": float("nan"),
            }
        avail_gib = info["MemAvailable"] / _GIB_BYTES
        eff_avail_gib = compute_effective_avail_bytes(info) / _GIB_BYTES
        memfree_gib = info.get("MemFree", 0) / _GIB_BYTES
        total_gib = info.get("MemTotal", 0) / _GIB_BYTES
        unevict_gib = info.get("Unevictable", 0) / _GIB_BYTES
        shmem_gib = info.get("Shmem", 0) / _GIB_BYTES
        eff_min = self._effective_min_avail_gib(total_gib)
        if eff_min > 0.0 and eff_avail_gib < eff_min:
            self._abort(
                reason="pre_microbatch_min_avail_breach",
                step=step,
                mb_idx=mb_idx,
                model=model,
                device=device,
                output_dir=output_dir,
                rank=rank,
                local_info=info,
                extra={
                    "local_avail_gib": round(avail_gib, 3),
                    "local_eff_avail_gib": round(eff_avail_gib, 3),
                    "memfree_gib": round(memfree_gib, 3),
                    "threshold_gib": round(eff_min, 3),
                    "mem_total_gib": round(total_gib, 3),
                    "unevictable_gib": round(unevict_gib, 3),
                    "shmem_gib": round(shmem_gib, 3),
                },
            )
        return {
            "local_avail_gib": avail_gib,
            "local_eff_avail_gib": eff_avail_gib,
            "memfree_gib": memfree_gib,
            "unevictable_gib": unevict_gib,
            "shmem_gib": shmem_gib,
        }

    def check_post_step(
        self,
        *,
        step: int,
        model: Any,
        device: torch.device,
        output_dir: Path | None,
        rank: int,
        world_size: int,
        speculative_shadow_allocated_bytes: int | None = None,
    ) -> dict[str, float]:
        info = read_proc_meminfo(self.meminfo_path)
        has_meminfo = "MemAvailable" in info
        local_raw_avail_bytes = int(info["MemAvailable"]) if has_meminfo else (1 << 60)
        local_eff_avail_bytes = (
            compute_effective_avail_bytes(info) if has_meminfo else (1 << 60)
        )
        local_memfree_bytes = int(info.get("MemFree", 0)) if has_meminfo else (1 << 60)
        local_total_bytes = int(info.get("MemTotal", 0)) if has_meminfo else 0

        if world_size > 1 and dist.is_available() and dist.is_initialized():
            backend = str(dist.get_backend()).lower()
            t_dev = (
                device
                if "nccl" in backend and device.type == "cuda" and torch.cuda.is_available()
                else torch.device("cpu")
            )
            buf = torch.tensor(
                [
                    local_eff_avail_bytes,
                    local_total_bytes,
                    local_raw_avail_bytes,
                    local_memfree_bytes,
                ],
                dtype=torch.int64,
                device=t_dev,
            )
            dist.all_reduce(buf, op=dist.ReduceOp.MIN)
            min_eff_avail_bytes = int(buf[0].item())
            min_total_bytes = int(buf[1].item())
            min_raw_avail_bytes = int(buf[2].item())
            min_memfree_bytes = int(buf[3].item())
        else:
            min_eff_avail_bytes = local_eff_avail_bytes
            min_total_bytes = local_total_bytes
            min_raw_avail_bytes = local_raw_avail_bytes
            min_memfree_bytes = local_memfree_bytes

        if min_eff_avail_bytes >= (1 << 59):
            return {
                "local_avail_gib": float("nan"),
                "local_eff_avail_gib": float("nan"),
                "memfree_gib": float("nan"),
                "min_avail_gib": float("nan"),
                "min_eff_avail_gib": float("nan"),
                "min_memfree_gib": float("nan"),
                "unevictable_gib": float("nan"),
                "shmem_gib": float("nan"),
                "drift_gib": 0.0,
            }

        local_avail_gib = (info["MemAvailable"] / _GIB_BYTES) if has_meminfo else float("nan")
        local_eff_avail_gib = (
            (local_eff_avail_bytes / _GIB_BYTES) if has_meminfo else float("nan")
        )
        local_memfree_gib = (
            (local_memfree_bytes / _GIB_BYTES) if has_meminfo else float("nan")
        )
        min_eff_avail_gib = min_eff_avail_bytes / _GIB_BYTES
        min_avail_gib = min_raw_avail_bytes / _GIB_BYTES
        min_memfree_gib = min_memfree_bytes / _GIB_BYTES
        min_total_gib = min_total_bytes / _GIB_BYTES
        unevict_gib = info.get("Unevictable", 0) / _GIB_BYTES
        shmem_gib = info.get("Shmem", 0) / _GIB_BYTES
        eff_min = self._effective_min_avail_gib(min_total_gib)

        shadow_grew = False
        if speculative_shadow_allocated_bytes is not None:
            cur_shadow = max(0, int(speculative_shadow_allocated_bytes))
            if cur_shadow > self._last_spec_shadow_bytes:
                shadow_grew = True
                self._avail_history.clear()
            self._last_spec_shadow_bytes = cur_shadow

        drift_gib = 0.0
        if step > self.drift_warmup_steps and not shadow_grew:
            self._avail_history.append(min_eff_avail_gib)
            if (
                self.drift_window_steps > 0
                and len(self._avail_history) > self.drift_window_steps
            ):
                drift_gib = float(self._avail_history[0] - self._avail_history[-1])

        if eff_min > 0.0 and min_eff_avail_gib < eff_min:
            self._abort(
                reason="post_step_min_avail_breach",
                step=step,
                mb_idx=None,
                model=model,
                device=device,
                output_dir=output_dir,
                rank=rank,
                local_info=info,
                extra={
                    "local_avail_gib": round(local_avail_gib, 3),
                    "local_eff_avail_gib": round(local_eff_avail_gib, 3),
                    "memfree_gib": round(local_memfree_gib, 3),
                    "cluster_min_avail_gib": round(min_avail_gib, 3),
                    "cluster_min_eff_avail_gib": round(min_eff_avail_gib, 3),
                    "cluster_min_memfree_gib": round(min_memfree_gib, 3),
                    "threshold_gib": round(eff_min, 3),
                    "cluster_min_total_gib": round(min_total_gib, 3),
                    "unevictable_gib": round(unevict_gib, 3),
                    "shmem_gib": round(shmem_gib, 3),
                },
            )

        if (
            self.drift_window_steps > 0
            and self.max_drift_gib > 0.0
            and len(self._avail_history) > self.drift_window_steps
            and drift_gib > self.max_drift_gib
        ):
            self._abort(
                reason="post_step_host_ram_drift_breach",
                step=step,
                mb_idx=None,
                model=model,
                device=device,
                output_dir=output_dir,
                rank=rank,
                local_info=info,
                extra={
                    "local_avail_gib": round(local_avail_gib, 3),
                    "local_eff_avail_gib": round(local_eff_avail_gib, 3),
                    "memfree_gib": round(local_memfree_gib, 3),
                    "cluster_min_avail_gib": round(min_avail_gib, 3),
                    "cluster_min_eff_avail_gib": round(min_eff_avail_gib, 3),
                    "cluster_min_memfree_gib": round(min_memfree_gib, 3),
                    "baseline_eff_avail_gib": round(float(self._avail_history[0]), 3),
                    "drift_gib": round(drift_gib, 3),
                    "drift_window_steps": self.drift_window_steps,
                    "max_drift_gib": round(self.max_drift_gib, 3),
                    "unevictable_gib": round(unevict_gib, 3),
                    "shmem_gib": round(shmem_gib, 3),
                },
            )

        return {
            "local_avail_gib": local_avail_gib,
            "local_eff_avail_gib": local_eff_avail_gib,
            "memfree_gib": local_memfree_gib,
            "min_avail_gib": min_avail_gib,
            "min_eff_avail_gib": min_eff_avail_gib,
            "min_memfree_gib": min_memfree_gib,
            "unevictable_gib": unevict_gib,
            "shmem_gib": shmem_gib,
            "drift_gib": drift_gib,
        }


# ---------------------------------------------------------------------------
# Reusable Single-Slot Pinned HtoD Staging Buffer
# ---------------------------------------------------------------------------


class ReusablePinnedH2DStage:
    """Reusable single-buffer pinned host staging area for fast async tensor HtoD.

    Multiprocessing dataloader queues deliver pageable CPU tensors (e.g. 336-420 MB
    multimodal ``pixel_values``), forcing CUDA to run synchronous ~4.3 GB/s pageable
    HtoD copies. Staging into one reusable pinned byte buffer (high-water marked,
    zero per-step ``cudaHostAlloc`` churn) converts HtoD to ~25 GB/s asynchronous DMA
    with exact 0-ULP bitwise identity.
    """

    def __init__(self) -> None:
        self._lock = threading.Lock()
        self._buf: torch.Tensor | None = None
        self._prev_event: Any = None

    def stage_to_device(
        self,
        src: torch.Tensor,
        *,
        device: torch.device,
    ) -> torch.Tensor:
        if (
            device.type != "cuda"
            or src.device.type != "cpu"
            or src.numel() == 0
            or src.is_pinned()
        ):
            return src.to(device=device, non_blocking=(device.type == "cuda"))

        try:
            from torch._guards import detect_fake_mode

            if detect_fake_mode() is not None:
                return src.to(device=device, non_blocking=True)
        except Exception:
            pass

        src_c = src.contiguous()
        nbytes = int(src_c.numel()) * int(src_c.element_size())
        with self._lock:
            if self._prev_event is not None:
                self._prev_event.synchronize()
                self._prev_event = None
            if self._buf is None or int(self._buf.numel()) < nbytes:
                self._buf = torch.empty((nbytes,), dtype=torch.uint8, pin_memory=True)
            stage_view = self._buf[:nbytes].view(src_c.dtype).view(src_c.shape)
            stage_view.copy_(src_c)
            dst = torch.empty(src_c.shape, dtype=src_c.dtype, device=device)
            dst.copy_(stage_view, non_blocking=True)
            self._prev_event = torch.cuda.current_stream(device).record_event()
            return dst

    def release(self) -> None:
        with self._lock:
            if self._prev_event is not None:
                try:
                    self._prev_event.synchronize()
                except Exception:
                    pass
                self._prev_event = None
            self._buf = None


DEFAULT_PINNED_H2D_STAGE = ReusablePinnedH2DStage()


def release_pinned_h2d_stage() -> None:
    """Release the default reusable pinned HtoD staging buffer."""
    DEFAULT_PINNED_H2D_STAGE.release()


# ---------------------------------------------------------------------------
# Shared Best-Fit Pinned Buffer Pool Helpers
# ---------------------------------------------------------------------------


def pop_best_fit_buffer(
    free_buffers: list[torch.Tensor | None],
    needed: int,
) -> torch.Tensor | None:
    """Pop the smallest free buffer with ``numel() >= needed``, or pop the smallest slot to grow.

    Shared by both ``fp8_all_gather`` (BF16 D2H host pool) and ``fsdp2_cpu_offload_opt``
    (async FP32 CPU grad-accumulation pinned pool) so neither incurs ``cudaHostAlloc``
    churn across heterogeneous layer shapes.
    """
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
        cap = int(candidate.numel())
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


def pop_best_fit_capacity_bucket(
    free_buckets: OrderedDict[Any, deque[torch.Tensor]],
    min_bytes: int,
    max_bytes: int,
) -> tuple[int, torch.Tensor] | None:
    """Pop the smallest cached ``int`` capacity bucket in ``[min_bytes, max_bytes]``.

    Maintains LRU ordering on ``free_buckets`` without modifying budget accounting
    or CUDA event synchronization owned by the caller (e.g.
    :class:`CapacityReusingPinnedBufferPool`).
    """
    best_cap: int | None = None
    for cap_key, bucket in free_buckets.items():
        if (
            isinstance(cap_key, int)
            and bucket
            and min_bytes <= cap_key <= max_bytes
            and (best_cap is None or cap_key < best_cap)
        ):
            best_cap = cap_key
    if best_cap is None:
        return None
    bucket = free_buckets[best_cap]
    backing = bucket.pop()
    if bucket:
        free_buckets.move_to_end(best_cap)
    else:
        del free_buckets[best_cap]
    return best_cap, backing


__all__ = [
    "DEFAULT_PINNED_H2D_STAGE",
    "HOST_RAM_MEMINFO_KEYS",
    "HostRamGuardrail",
    "ReusablePinnedH2DStage",
    "compute_effective_avail_bytes",
    "compute_host_ram_drift_warmup_steps",
    "pop_best_fit_buffer",
    "pop_best_fit_capacity_bucket",
    "read_host_effective_meminfo_bytes",
    "read_proc_meminfo",
    "release_pinned_h2d_stage",
]
