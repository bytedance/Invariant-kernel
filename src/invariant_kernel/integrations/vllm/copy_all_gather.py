# Copyright (c) 2026 ByteDance Ltd. and/or its affiliates
# SPDX-License-Identifier: MIT

"""Shared 32-CTA copy-only NCCL AllGather helper for vLLM TP runtimes.

Creates a secondary copy-only NCCL communicator via ``ncclCommSplit`` with
``minCTAs = maxCTAs = 32`` so pure-copy vocabulary AllGather bypasses
``VLLM_BATCH_INVARIANT=1``'s 1-channel NCCL cap while preserving exact bitwise
identity (zero arithmetic). The primary communicator and process-wide invariant
reduction settings remain untouched; no reducing operation is exposed here.
"""

from __future__ import annotations

from collections.abc import Callable
import ctypes as C
import threading
from typing import Any

import torch

_SUPPORTED_WORLD_SIZES: tuple[int, ...] = (2, 4, 8)
_COPY_COMM_CTAS: int = 32
_NCCL_MIN_SPLIT_VERSION: int = 22800
COPY_COMM_ATTR: str = "_batch_invariant_copy_comm"

_INSTALLED: bool = False


class _NcclCopyConfig(C.Structure):
    """NCCL 2.28+ public ``ncclConfig_t`` prefix (later fields remain undefined)."""

    _fields_ = [
        ("size", C.c_size_t),
        ("magic", C.c_uint),
        ("version", C.c_uint),
        ("blocking", C.c_int),
        ("cgaClusterSize", C.c_int),
        ("minCTAs", C.c_int),
        ("maxCTAs", C.c_int),
        ("netName", C.c_void_p),
        ("splitShare", C.c_int),
        ("trafficClass", C.c_int),
        ("commName", C.c_void_p),
        ("collnetEnable", C.c_int),
        ("CTAPolicy", C.c_int),
        ("shrinkShare", C.c_int),
        ("nvlsCTAs", C.c_int),
    ]


def get_copy_nccl_comm(pynccl_comm: Any) -> Any | None:
    """Return an existing 32-CTA copy-only NCCL communicator attached to ``pynccl_comm``."""
    if pynccl_comm is None:
        return None
    return getattr(pynccl_comm, COPY_COMM_ATTR, None)


def create_copy_nccl_comm(
    pynccl_comm: Any,
    *,
    supported_world_sizes: tuple[int, ...] = _SUPPORTED_WORLD_SIZES,
    strict_version: bool = False,
) -> Any | None:
    """Split a 32-CTA copy-only NCCL communicator for non-reducing AllGather."""
    if pynccl_comm is None:
        return None
    if not getattr(pynccl_comm, "available", False) or getattr(pynccl_comm, "disabled", True):
        return None
    world_size = int(getattr(pynccl_comm, "world_size", 1))
    if world_size not in supported_world_sizes:
        return None
    if int(getattr(pynccl_comm, "nccl_version", 0)) < _NCCL_MIN_SPLIT_VERSION:
        if strict_version:
            raise RuntimeError("Copy-only NCCL communicator requires NCCL >= 2.28")
        return None

    from vllm.distributed.device_communicators.pynccl_wrapper import ncclComm_t

    config = _NcclCopyConfig()
    for field_name, field_type in config._fields_:
        if field_type is C.c_int:
            setattr(config, field_name, -2147483648)
    config.size = C.sizeof(config)
    config.magic = 0xCAFEBEEF
    config.version = _NCCL_MIN_SPLIT_VERSION
    config.minCTAs = _COPY_COMM_CTAS
    config.maxCTAs = _COPY_COMM_CTAS
    config.splitShare = 0

    nccl_lib = pynccl_comm.nccl
    split_fn = nccl_lib.lib.ncclCommSplit
    split_fn.restype = C.c_int
    split_fn.argtypes = [
        ncclComm_t,
        C.c_int,
        C.c_int,
        C.POINTER(ncclComm_t),
        C.POINTER(_NcclCopyConfig),
    ]
    split_comm = ncclComm_t()
    with torch.cuda.device(pynccl_comm.device):
        nccl_lib.NCCL_CHECK(
            split_fn(
                pynccl_comm.comm,
                0,
                int(pynccl_comm.rank),
                C.byref(split_comm),
                C.byref(config),
            )
        )
    return split_comm


def run_copy_all_gather(
    pynccl_comm: Any,
    copy_comm: Any,
    output_tensor: torch.Tensor,
    input_tensor: torch.Tensor,
    stream: Any | None = None,
) -> None:
    """Execute a pure-copy 32-CTA NCCL AllGather into ``output_tensor``."""
    if input_tensor.device != pynccl_comm.device or output_tensor.device != pynccl_comm.device:
        raise RuntimeError("Copy-only all-gather device mismatch")
    if output_tensor.dtype != input_tensor.dtype or not input_tensor.is_contiguous():
        raise RuntimeError("Copy-only all-gather requires contiguous same-dtype buffers")
    if output_tensor.numel() != input_tensor.numel() * int(pynccl_comm.world_size):
        raise RuntimeError("Copy-only all-gather output extent mismatch")

    from vllm.distributed.device_communicators.pynccl_wrapper import (
        buffer_type,
        cudaStream_t,
        ncclDataTypeEnum,
    )
    from vllm.utils.torch_utils import current_stream

    active_stream = current_stream() if stream is None else stream
    pynccl_comm.nccl.ncclAllGather(
        buffer_type(input_tensor.data_ptr()),
        buffer_type(output_tensor.data_ptr()),
        input_tensor.numel(),
        ncclDataTypeEnum.from_torch(input_tensor.dtype),
        copy_comm,
        cudaStream_t(active_stream.cuda_stream),
    )


def abort_copy_nccl_comm(
    pynccl_comm: Any,
    copy_comm: Any,
    *,
    timeout: float = 5.0,
) -> None:
    """Abort a split copy-only NCCL communicator with bounded teardown time."""
    if copy_comm is None or pynccl_comm is None:
        return

    def _abort() -> None:
        try:
            with torch.cuda.device(pynccl_comm.device):
                pynccl_comm.nccl.ncclCommAbort(copy_comm)
        except Exception:
            pass

    worker = threading.Thread(target=_abort, daemon=True)
    worker.start()
    worker.join(timeout=timeout)


def install_copy_all_gather_vllm(
    *,
    enable_predicate: Callable[[Any], bool] | None = None,
    supported_world_sizes: tuple[int, ...] = _SUPPORTED_WORLD_SIZES,
    strict_version: bool = False,
) -> bool:
    """Patch vLLM's ``PyNcclCommunicator`` to route ``all_gather`` over a 32-CTA copy comm."""
    global _INSTALLED
    if _INSTALLED:
        return True

    from vllm.distributed.device_communicators.pynccl import PyNcclCommunicator

    original_init = PyNcclCommunicator.__init__
    original_gather = PyNcclCommunicator.all_gather
    original_destroy = PyNcclCommunicator.destroy

    def _init(self: Any, *args: Any, **kwargs: Any) -> None:
        original_init(self, *args, **kwargs)
        setattr(self, COPY_COMM_ATTR, None)
        if enable_predicate is not None and not enable_predicate(self):
            return
        comm = create_copy_nccl_comm(
            self,
            supported_world_sizes=supported_world_sizes,
            strict_version=strict_version,
        )
        setattr(self, COPY_COMM_ATTR, comm)

    def _all_gather(
        self: Any,
        output_tensor: torch.Tensor,
        input_tensor: torch.Tensor,
        stream: Any | None = None,
    ) -> Any:
        comm = getattr(self, COPY_COMM_ATTR, None)
        if comm is None or getattr(self, "disabled", False):
            return original_gather(self, output_tensor, input_tensor, stream)
        run_copy_all_gather(self, comm, output_tensor, input_tensor, stream=stream)
        return None

    def _destroy(self: Any) -> Any:
        comm = getattr(self, COPY_COMM_ATTR, None)
        if comm is not None:
            setattr(self, COPY_COMM_ATTR, None)
            abort_copy_nccl_comm(self, comm)
        return original_destroy(self)

    PyNcclCommunicator.__init__ = _init
    PyNcclCommunicator.all_gather = _all_gather
    PyNcclCommunicator.destroy = _destroy
    _INSTALLED = True
    return True


__all__ = [
    "COPY_COMM_ATTR",
    "abort_copy_nccl_comm",
    "create_copy_nccl_comm",
    "get_copy_nccl_comm",
    "install_copy_all_gather_vllm",
    "run_copy_all_gather",
]
