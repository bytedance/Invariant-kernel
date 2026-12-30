# Copyright (c) 2026 ByteDance Ltd. and/or its affiliates
# SPDX-License-Identifier: MIT

"""Shared multi-GPU NCCL ``mp.spawn`` and 0-ULP P2P vs single-GPU test helpers."""

from __future__ import annotations

from collections.abc import Callable
from datetime import timedelta
import os
from typing import Any

import pytest
import torch
import torch.distributed as dist
import torch.multiprocessing as mp

from .cuda import require_sm100
from .loaders import free_port
from .numerics import assert_zero_ulp


def has_multi_gpu(
    min_gpus: int = 2,
    *,
    allowed_sms: frozenset[int] | tuple[int, ...] | None = None,
) -> bool:
    """Return True when CUDA + NCCL have ``>= min_gpus`` devices matching ``allowed_sms``."""
    if not torch.cuda.is_available() or not dist.is_nccl_available():
        return False
    if torch.cuda.device_count() < min_gpus:
        return False
    if allowed_sms is None:
        from invariant_kernel.kernels.common.arch import registered_sms

        target_sms: frozenset[int] = registered_sms() | {90}
    else:
        target_sms = frozenset(int(s) for s in allowed_sms)
    return all(
        (int(cap[0]) * 10 + int(cap[1])) in target_sms
        for cap in (torch.cuda.get_device_capability(idx) for idx in range(min_gpus))
    )


def require_multi_gpu(
    min_gpus: int = 2,
    *,
    allowed_sms: frozenset[int] | tuple[int, ...] | None = None,
    reason: str = "Multi-GPU CUDA (NCCL) required",
) -> None:
    """Skip unless ``>= min_gpus`` NCCL-capable devices matching ``allowed_sms`` are present."""
    if not has_multi_gpu(min_gpus, allowed_sms=allowed_sms):
        pytest.skip(reason)


def has_sm100_multi_gpu(min_gpus: int = 2) -> bool:
    """Return True when CUDA + NCCL are available with ``>= min_gpus`` SM100-family GPUs."""
    return has_multi_gpu(min_gpus, allowed_sms=(100, 103))


def require_sm100_multi_gpu(
    min_gpus: int = 2,
    *,
    reason: str = "SM100 CUDA required",
) -> None:
    """Skip the active test unless ``>= min_gpus`` SM100-family GPUs and NCCL are available."""
    require_sm100(reason)
    if not has_sm100_multi_gpu(min_gpus):
        pytest.skip(reason)


def scrub_gib_nccl_env() -> None:
    """Scrub pod gIB NCCL plugin env vars so single-node NVLink tests use Socket bootstrap."""
    if os.environ.get("NCCL_NET", "") == "gIB":
        os.environ["NCCL_NET"] = "Socket"
        os.environ["NCCL_IB_DISABLE"] = "1"
        os.environ.pop("NCCL_TUNER_CONFIG_PATH", None)
        os.environ.pop("NCCL_DEBUG_SUBSYS", None)
        os.environ.pop("NCCL_DEBUG", None)
    os.environ.setdefault("NCCL_DEBUG", "WARN")
    if os.environ.get("NCCL_DEBUG") == "INFO":
        os.environ["NCCL_DEBUG"] = "WARN"


def init_nccl_worker(
    rank: int,
    world_size: int,
    port: int,
    *,
    timeout_s: int = 120,
) -> torch.device:
    """Initialize CUDA device ``rank`` and an NCCL process group on localhost ``port``."""
    scrub_gib_nccl_env()
    os.environ["MASTER_ADDR"] = "127.0.0.1"
    os.environ["MASTER_PORT"] = str(port)
    torch.cuda.set_device(rank)
    dist.init_process_group(
        "nccl",
        rank=rank,
        world_size=world_size,
        timeout=timedelta(seconds=timeout_s),
    )
    return torch.device(f"cuda:{rank}")


def _nccl_mp_entry(
    rank: int,
    world_size: int,
    port: int,
    timeout_s: int,
    worker_fn: Callable[..., Any],
    args: tuple[Any, ...],
    err_queue: Any,
) -> None:
    try:
        init_nccl_worker(rank, world_size, port, timeout_s=timeout_s)
        worker_fn(rank, world_size, *args)
    except BaseException as exc:
        err_queue.put((rank, repr(exc)))
        raise
    finally:
        if dist.is_initialized():
            dist.destroy_process_group()


def run_nccl_mp(
    worker_fn: Callable[..., Any],
    world_size: int,
    *args: Any,
    timeout_s: int = 120,
    max_port_retries: int = 3,
) -> None:
    """Spawn ``world_size`` NCCL worker processes running ``worker_fn(rank, world_size, *args)``.

    Initializes ``dist`` with ``nccl`` before calling ``worker_fn``, tears down the
    process group cleanly on exit, and surfaces any per-rank exception via ``err_queue``.
    Retries automatically if an ephemeral loopback port collides (``EADDRINUSE``) during
    ``TCPStore`` setup.
    """
    ctx = mp.get_context("spawn")
    last_exc: BaseException | None = None
    for attempt in range(max_port_retries):
        err_queue = ctx.Queue()
        port = free_port()
        try:
            mp.spawn(
                _nccl_mp_entry,
                args=(world_size, port, timeout_s, worker_fn, args, err_queue),
                nprocs=world_size,
                join=True,
            )
        except Exception as exc:
            msg = str(exc)
            if ("EADDRINUSE" in msg or "address already in use" in msg) and attempt + 1 < max_port_retries:
                last_exc = exc
                continue
            raise
        if not err_queue.empty():
            errors = [err_queue.get() for _ in range(err_queue.qsize())]
            raise AssertionError(f"NCCL world_size={world_size} worker failure(s): {errors}")
        return
    assert last_exc is not None
    raise last_exc


def assert_p2p_vs_single_gpu_0ulp(
    p2p_out: torch.Tensor,
    single_gpu_ref: torch.Tensor,
    *,
    label: str = "",
    rank: int | None = None,
    world_size: int | None = None,
    pool: Any | None = None,
) -> None:
    """Assert 0-ULP bitwise equality between a multi-GPU P2P output and single-GPU reference."""
    if pool is not None and getattr(pool, "unsupported", False):
        raise AssertionError(
            f"{label}: expected active SymmetricMemory NVLink P2P pool, but unsupported=True"
        )
    parts: list[str] = []
    if label:
        parts.append(label)
    if world_size is not None:
        parts.append(f"world={world_size}")
    if rank is not None:
        parts.append(f"rank={rank}")
    full_label = " ".join(parts)
    assert_zero_ulp(p2p_out, single_gpu_ref, label=full_label)


__all__ = [
    "assert_p2p_vs_single_gpu_0ulp",
    "has_multi_gpu",
    "has_sm100_multi_gpu",
    "init_nccl_worker",
    "require_multi_gpu",
    "require_sm100_multi_gpu",
    "run_nccl_mp",
    "scrub_gib_nccl_env",
]
