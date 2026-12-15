# Copyright (c) 2026 ByteDance Ltd. and/or its affiliates
# SPDX-License-Identifier: MIT

"""GLM-5.3 TP={2,4,8} SymmetricMemory P2P AllReduce & 32-CTA Copy-Only AllGather.

Scoped strictly to ``GlmMoeDsaForCausalLM`` without mutating process-wide vLLM
communicators for other models:

1. **Deterministic TP AllReduce** (:func:`glm5_tp_all_reduce_symm`):
   Reuses ``CudaCommunicator._symm_p2p`` (``tag="vllm_tp"``) when already
   initialized on the ``tp_group`` (preventing duplicate 40 MiB SymmP2P pools
   in standalone vLLM), or creates :class:`SymmP2PAllReduce` (``tag="vllm_tp"``)
   for canonical BF16 binary-tree reduction. Fails closed with ``RuntimeError``
   instead of silently falling back to non-canonical NCCL AllReduce.
2. **Copy-Only 32-CTA Logits AllGather** (:func:`glm5_tp_all_gather_fast`):
   Reuses an existing 32-CTA copy-only NCCL sub-communicator on ``pynccl_comm``
   if present, or splits one via :mod:`invariant_kernel.integrations.vllm.copy_all_gather`
   so pure-copy vocabulary AllGather bypasses ``VLLM_BATCH_INVARIANT=1``'s
   1-channel NCCL cap while preserving exact bitwise identity (zero arithmetic).
"""

from __future__ import annotations

import threading
from typing import Any
import weakref

import torch
import torch.distributed as dist

from invariant_kernel.integrations.vllm.copy_all_gather import (
    abort_copy_nccl_comm,
    create_copy_nccl_comm,
    get_copy_nccl_comm,
    run_copy_all_gather,
)

_SUPPORTED_TP_SIZES: tuple[int, ...] = (2, 4, 8)


def _resolve_existing_symm_p2p(dev_comm: Any, world_size: int) -> Any | None:
    """Reuse an already-initialized enabled ``SymmP2PAllReduce`` on ``dev_comm``."""
    if dev_comm is None:
        return None
    from invariant_kernel.integrations.vllm.symm_p2p import SymmP2PAllReduce

    for attr in ("_symm_p2p", "ca_comm"):
        candidate = getattr(dev_comm, attr, None)
        if (
            candidate is not None
            and isinstance(candidate, SymmP2PAllReduce)
            and not getattr(candidate, "disabled", False)
            and int(getattr(candidate, "world_size", 0)) == world_size
        ):
            return candidate
    return None


class _Glm5TPCommState:
    """Per-TP-group SymmetricMemory P2P AllReduce & 32-CTA copy-only AllGather state."""

    def __init__(self, tp_group: Any, tp_size: int) -> None:
        self.tp_group_ref = weakref.ref(tp_group)
        self.world_size = int(tp_size)
        self.device = getattr(tp_group, "device", None)
        self.symm_ar: Any | None = None
        self._owns_symm_ar: bool = False
        self.pynccl_comm: Any | None = None
        self.copy_comm: Any | None = None
        self._owns_copy_comm: bool = False

        device_group = getattr(tp_group, "device_group", None)
        dev_comm = getattr(tp_group, "device_communicator", None)
        if self.device is None and dev_comm is not None:
            self.device = getattr(dev_comm, "device", None)

        existing_symm = _resolve_existing_symm_p2p(dev_comm, self.world_size)
        if existing_symm is not None:
            self.symm_ar = existing_symm
            self._owns_symm_ar = False
        elif (
            self.world_size in _SUPPORTED_TP_SIZES
            and device_group is not None
            and self.device is not None
            and torch.cuda.is_available()
        ):
            from invariant_kernel.integrations.vllm.symm_p2p import (
                SymmP2PAllReduce,
            )

            self.symm_ar = SymmP2PAllReduce(
                device_group,
                self.device,
                world_size=self.world_size,
                tag="vllm_tp",
            )
            self._owns_symm_ar = True

        if dev_comm is not None:
            pynccl = getattr(dev_comm, "pynccl_comm", None)
            if pynccl is not None:
                existing_copy = get_copy_nccl_comm(pynccl)
                if existing_copy is not None:
                    self.pynccl_comm = pynccl
                    self.copy_comm = existing_copy
                    self._owns_copy_comm = False
                else:
                    copy_comm = create_copy_nccl_comm(
                        pynccl,
                        supported_world_sizes=_SUPPORTED_TP_SIZES,
                        strict_version=False,
                    )
                    if copy_comm is not None:
                        self.pynccl_comm = pynccl
                        self.copy_comm = copy_comm
                        self._owns_copy_comm = True

    def close(self) -> None:
        symm = self.symm_ar
        owns_symm = self._owns_symm_ar
        self.symm_ar = None
        self._owns_symm_ar = False
        if symm is not None and owns_symm:
            symm.close()

        comm = self.copy_comm
        pynccl = self.pynccl_comm
        owns_copy = self._owns_copy_comm
        self.copy_comm = None
        self.pynccl_comm = None
        self._owns_copy_comm = False
        if comm is not None and pynccl is not None and owns_copy:
            abort_copy_nccl_comm(pynccl, comm)


_COMM_LOCK = threading.Lock()
_COMM_BY_GROUP_ID: dict[int, _Glm5TPCommState] = {}


def _cleanup_group_state(group_id: int, state: _Glm5TPCommState) -> None:
    with _COMM_LOCK:
        if _COMM_BY_GROUP_ID.get(group_id) is state:
            _COMM_BY_GROUP_ID.pop(group_id, None)
    state.close()


def _resolve_tp_group() -> Any | None:
    try:
        from vllm.distributed import get_tp_group
    except (ImportError, ModuleNotFoundError):
        return None
    try:
        from vllm.distributed import model_parallel_is_initialized
    except (ImportError, ModuleNotFoundError):
        model_parallel_is_initialized = None
    if callable(model_parallel_is_initialized) and not model_parallel_is_initialized():
        return None
    return get_tp_group()


def init_glm5_tp_comm(tp_size: int) -> _Glm5TPCommState | None:
    """Initialize GLM-5.3 TP P2P AllReduce & copy-only AllGather state in lockstep."""
    tp_size = int(tp_size)
    if tp_size not in _SUPPORTED_TP_SIZES:
        return None
    if not torch.cuda.is_available() or not dist.is_initialized():
        return None
    tp_group = _resolve_tp_group()
    if tp_group is None or int(getattr(tp_group, "world_size", 1)) != tp_size:
        return None

    gid = id(tp_group)
    cached = _COMM_BY_GROUP_ID.get(gid)
    if cached is not None and cached.tp_group_ref() is tp_group:
        return cached

    with _COMM_LOCK:
        cached = _COMM_BY_GROUP_ID.get(gid)
        if cached is not None and cached.tp_group_ref() is tp_group:
            return cached
        state = _Glm5TPCommState(tp_group, tp_size)
        _COMM_BY_GROUP_ID[gid] = state
        weakref.finalize(tp_group, _cleanup_group_state, gid, state)
        return state


def _get_active_comm_state(tp_size: int) -> _Glm5TPCommState | None:
    tp_size = int(tp_size)
    if tp_size not in _SUPPORTED_TP_SIZES:
        return None
    if not _COMM_BY_GROUP_ID:
        return init_glm5_tp_comm(tp_size)
    tp_group = _resolve_tp_group()
    if tp_group is None:
        return None
    gid = id(tp_group)
    state = _COMM_BY_GROUP_ID.get(gid)
    if state is not None and state.tp_group_ref() is tp_group:
        return state
    return init_glm5_tp_comm(tp_size)


def glm5_tp_all_reduce_symm(tensor: torch.Tensor, tp_size: int) -> torch.Tensor:
    """Run canonical SM100 SymmetricMemory P2P tree AllReduce (fail-closed 0-ULP)."""
    tp_size = int(tp_size)
    if tp_size <= 1 or tensor.numel() == 0:
        return tensor
    if tp_size not in _SUPPORTED_TP_SIZES:
        raise RuntimeError(
            f"GLM-5.3 batch-invariant TP AllReduce requires tp_size in "
            f"{_SUPPORTED_TP_SIZES}, got {tp_size} (refusing non-canonical fallback)."
        )
    if not tensor.is_cuda:
        raise RuntimeError(
            "GLM-5.3 batch-invariant TP AllReduce requires a CUDA tensor, "
            f"got device={tensor.device}"
        )
    state = _get_active_comm_state(tp_size)
    symm = None if state is None else state.symm_ar
    if symm is None or getattr(symm, "disabled", False):
        raise RuntimeError(
            f"GLM-5.3 batch-invariant TP={tp_size} SymmP2PAllReduce is unavailable "
            "or closed (refusing non-canonical NCCL AllReduce fallback)."
        )
    if not symm.should_custom_ar(tensor):
        raise RuntimeError(
            f"GLM-5.3 batch-invariant TP={tp_size} SymmP2PAllReduce rejected tensor "
            f"(dtype={tensor.dtype}, device={tensor.device}; refusing non-canonical fallback)."
        )
    return symm.all_reduce(tensor)


def glm5_tp_all_gather_fast(
    tensor: torch.Tensor,
    tp_size: int,
    dim: int = -1,
) -> torch.Tensor:
    """Run 32-CTA copy-only NCCL AllGather (bit-exact, zero arithmetic) when available."""
    tp_size = int(tp_size)
    if tp_size <= 1:
        return tensor
    if tensor.is_cuda:
        state = _get_active_comm_state(tp_size)
        if (
            state is not None
            and state.copy_comm is not None
            and state.pynccl_comm is not None
            and not getattr(state.pynccl_comm, "disabled", False)
            and tensor.device == state.pynccl_comm.device
        ):
            ndim = tensor.ndim
            norm_dim = dim + ndim if dim < 0 else dim
            input_size = tuple(tensor.shape)
            if tensor.numel() == 0:
                out_shape = (
                    *input_size[:norm_dim],
                    input_size[norm_dim] * state.world_size,
                    *input_size[norm_dim + 1 :],
                )
                return torch.empty(out_shape, dtype=tensor.dtype, device=tensor.device)

            inp_c = tensor if tensor.is_contiguous() else tensor.contiguous()
            gathered = torch.empty(
                (state.world_size, *input_size),
                dtype=inp_c.dtype,
                device=inp_c.device,
            )
            run_copy_all_gather(state.pynccl_comm, state.copy_comm, gathered, inp_c)
            if norm_dim != 0:
                gathered = gathered.movedim(0, norm_dim)
            return gathered.reshape(
                *input_size[:norm_dim],
                state.world_size * input_size[norm_dim],
                *input_size[norm_dim + 1 :],
            )

    from vllm.distributed import tensor_model_parallel_all_gather

    return tensor_model_parallel_all_gather(tensor, dim=dim)


__all__ = [
    "glm5_tp_all_gather_fast",
    "glm5_tp_all_reduce_symm",
    "init_glm5_tp_comm",
]
