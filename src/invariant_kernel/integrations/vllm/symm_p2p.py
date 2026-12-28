# Copyright (c) 2026 ByteDance Ltd. and/or its affiliates
# SPDX-License-Identifier: MIT

"""Shared SymmetricMemory NVLink P2P TP AllReduce & RowParallel backend for vLLM."""

from __future__ import annotations

from collections.abc import Callable
from contextlib import contextmanager
from functools import wraps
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

from invariant_kernel.kernels.common.arch import is_sm100
from invariant_kernel.kernels.common.dist_p2p import (
    DEFAULT_SYMM_MAX_BYTES,
    SYMM_NUM_SLOTS,
    SYMM_SIG_BYTES,
    SYMM_SLOT_ALIGN_BYTES,
    SymmP2PPool,
    SymmSlotRing,
    bounded_all_gather_fallback,
    launch_tree_reduce,
    p2p_allreduce_into,
)
from invariant_kernel.kernels.common.linear.tp_tree import (
    tp_row_parallel_linear_forward,
)


_SUPPORTED_TP_SIZES: tuple[int, ...] = (2, 4, 8)
_DEFAULT_ROW_PARALLEL_SHAPES: tuple[tuple[int, int], ...] = (
    (2560, 6144),
    (2048, 4096),
)
_ALL_GATHER_FN = getattr(dist, "all_gather_single", dist.all_gather_into_tensor)
_INSTALLED = False
_SM100_DEVICE = False
_ROW_PARALLEL_SHAPES: set[tuple[int, int]] = set(_DEFAULT_ROW_PARALLEL_SHAPES)


def _canonical_fp32_tree_reduce(leaves: torch.Tensor, output: torch.Tensor) -> None:
    """Reduce ``[world_size, ...]`` FP32 leaves in canonical binary-tree order."""
    world = int(leaves.shape[0])
    if world == 1:
        output.copy_(leaves[0])
        return
    if world == 2:
        torch.add(leaves[0], leaves[1], out=output)
        return
    if world == 4:
        p01 = leaves[0] + leaves[1]
        p23 = leaves[2] + leaves[3]
        torch.add(p01, p23, out=output)
        return
    if world == 8:
        q03 = (leaves[0] + leaves[1]) + (leaves[2] + leaves[3])
        q47 = (leaves[4] + leaves[5]) + (leaves[6] + leaves[7])
        torch.add(q03, q47, out=output)
        return
    raise ValueError(f"Unsupported FP32 tree world_size={world}")


class SymmP2PAllReduce:
    """Topology-invariant canonical BF16 binary-tree AllReduce over SymmetricMemory P2P.

    Uses :class:`SymmSlotRing` (``<= 40 MiB`` per rank, 3 slots) on NVLink P2P
    and falls back automatically to bounded-memory ``dist.all_gather_single`` +
    canonical binary-tree reduction when ``SymmetricMemory`` is unavailable.
    """

    fully_connected = True
    supports_dynamic_hidden_dim = False
    supports_per_group_quant = False

    def __init__(
        self,
        group: Any,
        device: int | str | torch.device,
        world_size: int | None = None,
        *,
        tag: str = "vllm_tp",
    ) -> None:
        self.group = group
        self.device = torch.device(f"cuda:{device}" if isinstance(device, int) else device)
        if self.device.type == "cuda" and self.device.index is None:
            self.device = torch.device("cuda", torch.cuda.current_device())
        self.world_size = int(world_size) if world_size is not None else int(dist.get_world_size(group))
        if self.world_size not in _SUPPORTED_TP_SIZES:
            raise ValueError(
                f"SymmP2PAllReduce requires world_size in {_SUPPORTED_TP_SIZES}, got {self.world_size}"
            )
        self.disabled = False
        self.calls = 0

        payload_budget = max(0, DEFAULT_SYMM_MAX_BYTES - SYMM_SIG_BYTES)
        slot_bytes = (
            payload_budget // (SYMM_NUM_SLOTS * SYMM_SLOT_ALIGN_BYTES)
        ) * SYMM_SLOT_ALIGN_BYTES
        total_bytes = SYMM_NUM_SLOTS * slot_bytes + SYMM_SIG_BYTES
        pool = SymmP2PPool.get_or_create(
            self.group,
            self.device,
            total_bytes,
            expected_world_size=self.world_size,
            tag=tag,
            max_bytes=DEFAULT_SYMM_MAX_BYTES,
        )
        self._ring: SymmSlotRing | None = None
        self._max_slot_elems: int = 0
        if pool is not None:
            self._ring = SymmSlotRing(
                pool,
                slot_bytes=slot_bytes,
                sig_bytes=SYMM_SIG_BYTES,
                num_slots=SYMM_NUM_SLOTS,
                max_bytes=DEFAULT_SYMM_MAX_BYTES,
            )
            if self.world_size >= 4:
                # Cap per-call chunks to 2-stage RS+AG capacity (16-byte aligned) so
                # large prefill payloads (M >= 2048) stay on 2-stage RS+AG (1.5x NVLink
                # traffic) rather than falling back to 1-stage pull (3x NVLink traffic).
                max_2s_bytes = max(
                    0,
                    (self._ring.slot_bytes - (self.world_size + 2) * SYMM_SLOT_ALIGN_BYTES) // 2,
                )
                self._max_slot_elems = (max_2s_bytes // 16) * 8
            else:
                self._max_slot_elems = (self._ring.slot_bytes // 16) * 8

    @contextmanager
    def allocation_scope(self):
        """No-op allocation scope (SymmetricMemory staging requires no custom MemPool)."""
        yield

    @contextmanager
    def capture(self):
        """No-op CUDA graph capture context (SymmetricMemory ring buffers are pre-registered)."""
        yield

    def register_graph_buffers(self) -> None:
        return None

    def effective_max_size(self) -> int:
        return int(self._ring.slot_bytes) if self._ring is not None else 0

    def should_custom_all_gather(self, inp: torch.Tensor) -> bool:
        del inp
        return False

    def should_custom_reduce_scatter(self, inp: torch.Tensor) -> bool:
        del inp
        return False

    def should_custom_ar(self, inp: torch.Tensor) -> bool:
        if self.disabled:
            return False
        if not inp.is_cuda or inp.device != self.device:
            return False
        return inp.dtype in (torch.bfloat16, torch.float32)

    def all_reduce(
        self,
        inp: torch.Tensor,
        *,
        out: torch.Tensor | None = None,
        residual: torch.Tensor | None = None,
        pre_addend: torch.Tensor | None = None,
        registered: bool = False,
    ) -> torch.Tensor:
        del registered
        if self.disabled:
            raise RuntimeError("SymmP2PAllReduce is closed")
        if inp.device != self.device or inp.dtype not in (torch.bfloat16, torch.float32):
            raise RuntimeError(
                f"SymmP2PAllReduce requires BF16/FP32 on {self.device}, got {inp.dtype}/{inp.device}"
            )
        inp_c = inp if inp.is_contiguous() else inp.contiguous()
        if out is None:
            out = torch.empty_like(inp_c)
        elif (
            out.shape != inp_c.shape
            or out.dtype != inp_c.dtype
            or out.device != self.device
            or not out.is_contiguous()
        ):
            raise RuntimeError("SymmP2PAllReduce output must match contiguous input shape/dtype/device")
        res_c: torch.Tensor | None = None
        if residual is not None:
            if residual.shape != inp_c.shape or residual.dtype != inp_c.dtype or residual.device != self.device:
                raise RuntimeError("SymmP2PAllReduce residual must match input shape/dtype/device")
            res_c = residual if residual.is_contiguous() else residual.contiguous()
        pre_c: torch.Tensor | None = None
        if pre_addend is not None:
            if pre_addend.shape != inp_c.shape or pre_addend.dtype != inp_c.dtype or pre_addend.device != self.device:
                raise RuntimeError("SymmP2PAllReduce pre_addend must match input shape/dtype/device")
            pre_c = pre_addend if pre_addend.is_contiguous() else pre_addend.contiguous()

        elem_count = int(inp_c.numel())
        if elem_count == 0:
            return out

        if inp_c.dtype is torch.float32:
            src_1d = inp_c.view(-1) if pre_c is None else (inp_c + pre_c).view(-1)
            gathered = torch.empty(
                (self.world_size, elem_count),
                dtype=torch.float32,
                device=self.device,
            )
            _ALL_GATHER_FN(gathered, src_1d, group=self.group)
            _canonical_fp32_tree_reduce(gathered, out.view(-1))
            if res_c is not None:
                torch.add(out.view(-1), res_c.view(-1), out=out.view(-1))
            self.calls += 1
            return out

        if self._ring is not None and self._max_slot_elems > 0:
            is_capturing = torch.cuda.is_current_stream_capturing()
            inp_1d = inp_c.view(-1)
            out_1d = out.view(-1)
            res_1d = None if res_c is None else res_c.view(-1)
            pre_1d = None if pre_c is None else pre_c.view(-1)
            max_elems = self._max_slot_elems
            if elem_count <= max_elems or (
                self._ring.meta_ptrs_dev is not None
                and self._ring.epoch_dev is not None
                and is_sm100(self.device)
            ):
                p2p_allreduce_into(
                    self._ring,
                    inp_1d,
                    out_1d,
                    elem_count,
                    is_capturing=is_capturing,
                    residual=res_1d,
                    pre_addend=pre_1d,
                )
            else:
                num_chunks = (elem_count + max_elems - 1) // max_elems
                chunk_step = min(
                    max_elems,
                    (((elem_count + num_chunks - 1) // num_chunks + 7) // 8) * 8,
                )
                for off in range(0, elem_count, chunk_step):
                    chunk = min(chunk_step, elem_count - off)
                    p2p_allreduce_into(
                        self._ring,
                        inp_1d[off : off + chunk],
                        out_1d[off : off + chunk],
                        chunk,
                        is_capturing=is_capturing,
                        residual=None if res_1d is None else res_1d[off : off + chunk],
                        pre_addend=None if pre_1d is None else pre_1d[off : off + chunk],
                    )
            self.calls += 1
            return out

        n = int(inp_c.shape[-1]) if inp_c.ndim >= 2 else elem_count
        m = elem_count // n
        out_2d = out.view(m, n)
        if pre_c is not None:
            torch.add(inp_c.view(m, n), pre_c.view(m, n), out=out_2d)
        else:
            out_2d.copy_(inp_c.view(m, n))
        bounded_all_gather_fallback(
            out_2d,
            m=m,
            n=n,
            world_size=self.world_size,
            group=self.group,
            all_gather_fn=_ALL_GATHER_FN,
            reduce_fn=launch_tree_reduce,
        )
        if res_c is not None:
            torch.add(out_2d, res_c.view(m, n), out=out_2d)
        self.calls += 1
        return out

    def all_reduce_with_pre_addend(
        self,
        inp: torch.Tensor,
        pre_addend: torch.Tensor,
        *,
        out: torch.Tensor | None = None,
        residual: torch.Tensor | None = None,
    ) -> torch.Tensor:
        """Fuse ``bf16(inp + pre_addend)`` before P2P push with exact fallback."""
        if self.disabled:
            raise RuntimeError("SymmP2PAllReduce is closed")
        if (
            pre_addend.shape != inp.shape
            or pre_addend.dtype != inp.dtype
            or pre_addend.device != inp.device
        ):
            raise RuntimeError("SymmP2PAllReduce pre_addend must match input shape/dtype/device")
        if self._ring is None or not self.should_custom_ar(inp) or inp.dtype is not torch.bfloat16:
            return self.all_reduce(inp + pre_addend, out=out, residual=residual)
        return self.all_reduce(inp, out=out, residual=residual, pre_addend=pre_addend)

    def custom_all_reduce(self, inp: torch.Tensor) -> torch.Tensor:
        return self.all_reduce(inp)

    def custom_all_gather(self, inp: torch.Tensor) -> None:
        del inp
        return None

    def custom_reduce_scatter(self, inp: torch.Tensor) -> None:
        del inp
        return None

    def close(self) -> None:
        self.disabled = True
        self._ring = None


def _aligned_row_major(t: torch.Tensor) -> bool:
    return (
        t.stride(1) == 1
        and t.data_ptr() % 16 == 0
        and (t.shape[0] <= 1 or (t.stride(0) * t.element_size()) % 16 == 0)
    )


def _resolve_tp_ca_comm(tp_group: Any) -> Any:
    dev_comm = getattr(tp_group, "device_communicator", None)
    if dev_comm is not None:
        return getattr(dev_comm, "ca_comm", None)
    return getattr(tp_group, "ca_comm", None)


def can_symm_tp_all_reduce_with_pre_addend() -> bool:
    """Return True iff the active vLLM TP group exposes an enabled pre_addend communicator."""
    try:
        from vllm.distributed import get_tp_group
    except ImportError:
        return False
    try:
        from vllm.distributed import model_parallel_is_initialized
    except ImportError:
        model_parallel_is_initialized = None
    if callable(model_parallel_is_initialized) and not model_parallel_is_initialized():
        return False
    try:
        tp_group = get_tp_group()
    except Exception:
        return False
    if int(getattr(tp_group, "world_size", 1)) <= 1:
        return False
    ca_comm = _resolve_tp_ca_comm(tp_group)
    return (
        ca_comm is not None
        and not getattr(ca_comm, "disabled", False)
        and hasattr(ca_comm, "all_reduce_with_pre_addend")
    )


@torch.library.custom_op(
    "invariant_kernel::symm_tp_all_reduce_with_pre_addend",
    mutates_args=(),
)
def symm_tp_all_reduce_with_pre_addend(
    inp: torch.Tensor,
    pre_addend: torch.Tensor,
) -> torch.Tensor:
    """Compiler-opaque TP AllReduce fusing ``bf16(inp + pre_addend)`` before P2P push."""
    from vllm.distributed import tensor_model_parallel_all_reduce

    try:
        from vllm.distributed import get_tp_group
    except ImportError:
        get_tp_group = None
    if get_tp_group is not None:
        tp_group = get_tp_group()
        if int(getattr(tp_group, "world_size", 1)) == 1:
            return inp + pre_addend
        ca_comm = _resolve_tp_ca_comm(tp_group)
        if (
            ca_comm is not None
            and not getattr(ca_comm, "disabled", False)
            and hasattr(ca_comm, "all_reduce_with_pre_addend")
            and (not hasattr(ca_comm, "should_custom_ar") or ca_comm.should_custom_ar(inp))
        ):
            return ca_comm.all_reduce_with_pre_addend(inp, pre_addend)
    return tensor_model_parallel_all_reduce(inp + pre_addend)


@symm_tp_all_reduce_with_pre_addend.register_fake
def _symm_tp_all_reduce_with_pre_addend_fake(
    inp: torch.Tensor,
    pre_addend: torch.Tensor,
) -> torch.Tensor:
    if pre_addend.shape != inp.shape or pre_addend.dtype != inp.dtype:
        raise ValueError("symm_tp_all_reduce_with_pre_addend requires matching shape and dtype")
    return torch.empty_like(inp)


@torch.library.custom_op(
    "invariant_kernel::symm_row_parallel_linear",
    mutates_args=(),
)
def symm_row_parallel_linear(
    input_: torch.Tensor,
    weight: torch.Tensor,
    tp_size: int,
) -> torch.Tensor:
    """Compiler-opaque SM100 K-tree + SymmetricMemory P2P RowParallelLinear op."""
    from vllm.distributed import get_tp_group

    n, k_local = int(weight.shape[0]), int(weight.shape[1])
    input_2d = input_.reshape(-1, k_local)
    if not input_2d.is_contiguous():
        input_2d = input_2d.contiguous()
    if not _aligned_row_major(input_2d):
        input_2d = input_2d.clone()
    w_use = weight if _aligned_row_major(weight) else weight.contiguous()
    if not _aligned_row_major(w_use):
        w_use = w_use.clone()
    tp_group = get_tp_group() if tp_size > 1 else None
    device_group = None if tp_group is None else getattr(tp_group, "device_group", None)
    out = torch.empty(
        (*input_.shape[:-1], n),
        dtype=torch.bfloat16,
        device=input_.device,
    )
    if (n, k_local * tp_size) == (2048, 4096):
        if tp_size == 1:
            from invariant_kernel.kernels.qwen38.linear_sm100 import (
                run_qwen38_vllm_sm100_linear_into,
            )

            run_qwen38_vllm_sm100_linear_into(input_2d, w_use, out.view(-1, n))
            return out
        num_leaves = tp_size
    else:
        num_leaves = 4 if tp_size in (1, 2, 4) else 8
    tp_row_parallel_linear_forward(
        input_2d,
        w_use,
        group=device_group,
        num_leaves=num_leaves,
        tp_size=tp_size,
        output=out,
    )
    return out


@symm_row_parallel_linear.register_fake
def _symm_row_parallel_linear_fake(
    input_: torch.Tensor,
    weight: torch.Tensor,
    tp_size: int,
) -> torch.Tensor:
    del tp_size
    return torch.empty(
        (*input_.shape[:-1], int(weight.shape[0])),
        dtype=torch.bfloat16,
        device=input_.device,
    )


def install_symm_p2p_vllm(
    *,
    row_parallel_shapes: tuple[tuple[int, int], ...] = _DEFAULT_ROW_PARALLEL_SHAPES,
) -> None:
    """Install shared SymmetricMemory P2P AllReduce & K-tree RowParallel backend for vLLM."""
    global _INSTALLED, _SM100_DEVICE
    _ROW_PARALLEL_SHAPES.update(row_parallel_shapes)
    if _INSTALLED:
        return

    from vllm.distributed.device_communicators.cuda_communicator import CudaCommunicator
    from vllm.model_executor.layers.linear import RowParallelLinear, UnquantizedLinearMethod

    _SM100_DEVICE = is_sm100()

    original_init = CudaCommunicator.__init__
    original_reduce = CudaCommunicator.all_reduce
    original_destroy = CudaCommunicator.destroy
    original_row_forward = RowParallelLinear.forward

    @wraps(original_init)
    def symm_comm_init(self, *args, **kwargs):
        original_init(self, *args, **kwargs)
        self._symm_p2p = None
        if (
            self.unique_name.split(":")[0] == "tp"
            and self.world_size in _SUPPORTED_TP_SIZES
            and self.device_group is not None
        ):
            existing_ca = getattr(self, "ca_comm", None)
            if existing_ca is not None and hasattr(existing_ca, "close"):
                existing_ca.close()
            symm = SymmP2PAllReduce(
                self.device_group,
                self.device,
                world_size=self.world_size,
            )
            self._symm_p2p = symm
            self.ca_comm = symm

    def symm_all_reduce(self, inp):
        symm = getattr(self, "_symm_p2p", None)
        if symm is not None and not symm.disabled and symm.should_custom_ar(inp):
            return symm.custom_all_reduce(inp)
        return original_reduce(self, inp)

    @wraps(original_destroy)
    def symm_destroy(self):
        symm = getattr(self, "_symm_p2p", None)
        if symm is not None:
            symm.close()
            self._symm_p2p = None
        return original_destroy(self)

    @wraps(original_row_forward)
    def symm_row_parallel_forward(self, input_):
        tp_size = int(getattr(self, "tp_size", 1))
        weight = getattr(self, "weight", None)
        if (
            self.reduce_results
            and self.input_is_parallel
            and self.bias is None
            and not self.skip_bias_add
            and tp_size in (1, 2, 4, 8)
            and isinstance(getattr(self, "quant_method", None), UnquantizedLinearMethod)
            and isinstance(weight, torch.Tensor)
            and weight.ndim == 2
            and weight.dtype is torch.bfloat16
            and input_.is_cuda
            and input_.dtype is torch.bfloat16
            and input_.ndim >= 2
            and (
                _SM100_DEVICE
                if torch.compiler.is_compiling()
                else is_sm100(input_.device)
            )
        ):
            n, k_local = int(weight.shape[0]), int(weight.shape[1])
            full_shape = (n, k_local * tp_size)
            # Qwen4-35B TP=1 (2048, 4096) uses a single direct SM100 GEMM (not a 4-leaf tree).
            if (
                full_shape in _ROW_PARALLEL_SHAPES
                and int(input_.shape[-1]) == k_local
                and not (tp_size == 1 and full_shape == (2048, 4096))
            ):
                out = symm_row_parallel_linear(input_, weight, tp_size)
                if not self.return_bias:
                    return out
                return out, None
        return original_row_forward(self, input_)

    CudaCommunicator.__init__ = symm_comm_init
    CudaCommunicator.all_reduce = symm_all_reduce
    CudaCommunicator.destroy = symm_destroy
    RowParallelLinear.forward = symm_row_parallel_forward
    _INSTALLED = True


# ---------------------------------------------------------------------------
# Per-Model Scoped TP/EP SymmP2P Tree AllReduce & 32-CTA Copy-Only AllGather
# ---------------------------------------------------------------------------
# Deferred out of ``CuMemAllocator(tag='weights')`` (invoked lazily on first
# forward, never inside ``__init__``) so ring buffers and 32-CTA copy-only NCCL
# sub-communicators stay at fixed GPU addresses across CUDA Graph capture and
# ``sleep(level=2)`` / ``wake_up()`` cycles without mutating process-wide
# communicators for unrelated models.


def canonical_bf16_binary_tree_reduce_local(leaves: torch.Tensor) -> torch.Tensor:
    """Reduce ``[world_size, ...]`` BF16 leaves in canonical binary-tree order.

    Matches :class:`SymmP2PAllReduce` and ``kernels/common/dist_p2p`` bit-for-bit:
      - ``world_size == 1``: ``r0``
      - ``world_size == 2``: ``bf16(r0 + r1)``
      - ``world_size == 4``: ``bf16(bf16(r0 + r1) + bf16(r2 + r3))``
      - ``world_size == 8``: ``bf16(bf16(bf16(r0 + r1) + bf16(r2 + r3)) + bf16(bf16(r4 + r5) + bf16(r6 + r7)))``
    """
    if leaves.dtype is not torch.bfloat16:
        raise ValueError(
            f"canonical_bf16_binary_tree_reduce_local expects torch.bfloat16, got {leaves.dtype}"
        )
    world = int(leaves.shape[0])
    if world not in (1, 2, 4, 8):
        raise ValueError(
            f"canonical_bf16_binary_tree_reduce_local requires world_size in (1, 2, 4, 8), got {world}"
        )
    if world == 1:
        return leaves[0]

    if leaves.is_cuda and torch.cuda.is_current_stream_capturing():
        from invariant_kernel.kernels.common.dist_p2p import (
            canonical_bf16_tree_reduce as _dist_bf16_tree_reduce,
        )

        orig_shape = leaves.shape[1:]
        leaves_3d = leaves.reshape(world, -1, int(orig_shape[-1])).contiguous()
        out_2d = torch.empty(
            (int(leaves_3d.shape[1]), int(leaves_3d.shape[2])),
            dtype=torch.bfloat16,
            device=leaves.device,
        )
        return _dist_bf16_tree_reduce(leaves_3d, output=out_2d).view(orig_shape)

    from invariant_kernel.kernels.common.moe.ep_tree import canonical_bf16_tree_reduce

    return canonical_bf16_tree_reduce([leaves[i] for i in range(world)])


def canonical_fp32_binary_tree_reduce_local(leaves: torch.Tensor) -> torch.Tensor:
    """Reduce ``[world_size, ...]`` FP32 leaves in canonical binary-tree order."""
    if leaves.dtype is not torch.float32:
        raise ValueError(
            f"canonical_fp32_binary_tree_reduce_local expects torch.float32, got {leaves.dtype}"
        )
    world = int(leaves.shape[0])
    if world == 1:
        return leaves[0]
    if world == 2:
        return leaves[0] + leaves[1]
    if world == 4:
        return (leaves[0] + leaves[1]) + (leaves[2] + leaves[3])
    if world == 8:
        q03 = (leaves[0] + leaves[1]) + (leaves[2] + leaves[3])
        q47 = (leaves[4] + leaves[5]) + (leaves[6] + leaves[7])
        return q03 + q47
    raise ValueError(
        f"canonical_fp32_binary_tree_reduce_local requires world_size in (1, 2, 4, 8), got {world}"
    )


def _resolve_existing_symm_p2p(dev_comm: Any, world_size: int) -> Any | None:
    """Reuse an already-initialized enabled ``SymmP2PAllReduce`` on ``dev_comm``."""
    if dev_comm is None:
        return None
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


class ModelTPCommState:
    """Per-TP/EP-group SymmetricMemory P2P AllReduce & 32-CTA copy-only AllGather state."""

    def __init__(self, tp_group: Any, tp_size: int) -> None:
        self.tp_group_ref = weakref.ref(tp_group)
        self.world_size = int(tp_size)
        self.device = getattr(tp_group, "device", None)
        self.device_group = getattr(tp_group, "device_group", None)
        self.symm_ar: Any | None = None
        self._owns_symm_ar: bool = False
        self.pynccl_comm: Any | None = None
        self.copy_comm: Any | None = None
        self._owns_copy_comm: bool = False

        dev_comm = getattr(tp_group, "device_communicator", None)
        if self.device is None and dev_comm is not None:
            self.device = getattr(dev_comm, "device", None)

        existing_symm = _resolve_existing_symm_p2p(dev_comm, self.world_size)
        if existing_symm is not None:
            self.symm_ar = existing_symm
            self._owns_symm_ar = False
        elif (
            self.world_size in _SUPPORTED_TP_SIZES
            and self.device_group is not None
            and self.device is not None
            and torch.cuda.is_available()
        ):
            self.symm_ar = SymmP2PAllReduce(
                self.device_group,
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


_MODEL_COMM_LOCK = threading.Lock()
_MODEL_COMM_BY_GROUP_ID: dict[int, ModelTPCommState] = {}


def _cleanup_model_tp_comm_state(group_id: int, state: ModelTPCommState) -> None:
    with _MODEL_COMM_LOCK:
        if _MODEL_COMM_BY_GROUP_ID.get(group_id) is state:
            _MODEL_COMM_BY_GROUP_ID.pop(group_id, None)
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


def init_model_tp_comm(tp_size: int) -> ModelTPCommState | None:
    """Lazily initialize scoped TP/EP SymmP2P AllReduce & 32-CTA copy-only AllGather state."""
    tp_size = int(tp_size)
    if tp_size not in _SUPPORTED_TP_SIZES:
        return None
    if not torch.cuda.is_available() or not dist.is_initialized():
        return None
    tp_group = _resolve_tp_group()
    if tp_group is None or int(getattr(tp_group, "world_size", 1)) != tp_size:
        return None

    gid = id(tp_group)
    cached = _MODEL_COMM_BY_GROUP_ID.get(gid)
    if cached is not None and cached.tp_group_ref() is tp_group:
        return cached

    with _MODEL_COMM_LOCK:
        cached = _MODEL_COMM_BY_GROUP_ID.get(gid)
        if cached is not None and cached.tp_group_ref() is tp_group:
            return cached
        state = ModelTPCommState(tp_group, tp_size)
        _MODEL_COMM_BY_GROUP_ID[gid] = state
        weakref.finalize(tp_group, _cleanup_model_tp_comm_state, gid, state)
        return state


def reset_model_tp_comm() -> None:
    """Close and detach all cached scoped TP/EP communicator states."""
    with _MODEL_COMM_LOCK:
        states = list(_MODEL_COMM_BY_GROUP_ID.values())
        _MODEL_COMM_BY_GROUP_ID.clear()
    for state in states:
        state.close()


def _get_active_model_tp_comm_state(tp_size: int) -> ModelTPCommState | None:
    tp_size = int(tp_size)
    if tp_size not in _SUPPORTED_TP_SIZES:
        return None
    if not _MODEL_COMM_BY_GROUP_ID:
        return init_model_tp_comm(tp_size)
    tp_group = _resolve_tp_group()
    if tp_group is None:
        return None
    gid = id(tp_group)
    state = _MODEL_COMM_BY_GROUP_ID.get(gid)
    if state is not None and state.tp_group_ref() is tp_group and state.world_size == tp_size:
        return state
    return init_model_tp_comm(tp_size)


def model_tp_all_reduce_symm(
    tensor: torch.Tensor,
    tp_size: int,
    *,
    model_label: str = "vLLM",
) -> torch.Tensor:
    """Run canonical SM100 SymmetricMemory P2P binary-tree AllReduce (fail-closed 0-ULP)."""
    tp_size = int(tp_size)
    if tp_size <= 1 or tensor.numel() == 0:
        return tensor
    if tp_size not in _SUPPORTED_TP_SIZES:
        raise RuntimeError(
            f"{model_label} batch-invariant TP AllReduce requires tp_size in "
            f"{_SUPPORTED_TP_SIZES}, got {tp_size} (refusing non-canonical fallback)."
        )
    if not tensor.is_cuda:
        raise RuntimeError(
            f"{model_label} batch-invariant TP AllReduce requires a CUDA tensor, "
            f"got device={tensor.device}"
        )
    state = _get_active_model_tp_comm_state(tp_size)
    symm = None if state is None else state.symm_ar
    if symm is None or getattr(symm, "disabled", False):
        raise RuntimeError(
            f"{model_label} batch-invariant TP={tp_size} SymmP2PAllReduce is unavailable "
            "or closed (refusing non-canonical NCCL AllReduce fallback)."
        )
    if not symm.should_custom_ar(tensor):
        raise RuntimeError(
            f"{model_label} batch-invariant TP={tp_size} SymmP2PAllReduce rejected tensor "
            f"(dtype={tensor.dtype}, device={tensor.device}; refusing non-canonical fallback)."
        )
    return symm.all_reduce(tensor)


def model_ep_all_reduce_symm(
    tensor: torch.Tensor,
    ep_size: int,
    *,
    model_label: str = "vLLM",
) -> torch.Tensor:
    """Run canonical SM100 SymmetricMemory P2P BF16 binary-tree EP combine reduction."""
    return model_tp_all_reduce_symm(tensor, ep_size, model_label=model_label)


def model_fp32_all_reduce_symm(
    tensor: torch.Tensor,
    tp_size: int,
    *,
    p2p_fn: Callable[..., torch.Tensor] | None = None,
    model_label: str = "vLLM",
) -> torch.Tensor:
    """Run canonical FP32 binary-tree AllReduce over P2P (or SymmP2P FP32 fallback)."""
    tp_size = int(tp_size)
    if tp_size <= 1 or tensor.numel() == 0:
        return tensor
    if tensor.dtype is not torch.float32:
        raise RuntimeError(
            f"{model_label} FP32 tree AllReduce requires float32, got {tensor.dtype}"
        )
    if tp_size not in _SUPPORTED_TP_SIZES:
        raise RuntimeError(
            f"{model_label} FP32 tree AllReduce requires tp_size in {_SUPPORTED_TP_SIZES}, got {tp_size}"
        )
    if not tensor.is_cuda:
        raise RuntimeError(
            f"{model_label} FP32 tree AllReduce requires CUDA tensor, got {tensor.device}"
        )
    state = _get_active_model_tp_comm_state(tp_size)
    if p2p_fn is not None and state is not None and state.device_group is not None:
        return p2p_fn(tensor, group=state.device_group, tp_size=tp_size)
    return model_tp_all_reduce_symm(tensor, tp_size, model_label=model_label)


def model_tp_all_gather_fast(
    tensor: torch.Tensor,
    tp_size: int,
    dim: int = -1,
) -> torch.Tensor:
    """Run 32-CTA copy-only NCCL AllGather (bit-exact, zero arithmetic) when available."""
    tp_size = int(tp_size)
    if tp_size <= 1:
        return tensor
    if tensor.is_cuda:
        state = _get_active_model_tp_comm_state(tp_size)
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


def get_tp_rank_and_size(vllm_config: Any = None) -> tuple[int, int]:
    """Return ``(tp_rank, tp_size)`` safely even when distributed groups are uninitialized."""
    try:
        from vllm.distributed import (
            get_tensor_model_parallel_rank,
            get_tensor_model_parallel_world_size,
        )

        tp_size = int(get_tensor_model_parallel_world_size())
        tp_rank = int(get_tensor_model_parallel_rank()) if tp_size > 1 else 0
        return tp_rank, tp_size
    except Exception:
        if vllm_config is not None:
            parallel = getattr(vllm_config, "parallel_config", None)
            if parallel is not None:
                return 0, max(1, int(getattr(parallel, "tensor_parallel_size", 1)))
        return 0, 1


__all__ = [
    "ModelTPCommState",
    "SymmP2PAllReduce",
    "can_symm_tp_all_reduce_with_pre_addend",
    "canonical_bf16_binary_tree_reduce_local",
    "canonical_fp32_binary_tree_reduce_local",
    "get_tp_rank_and_size",
    "init_model_tp_comm",
    "install_symm_p2p_vllm",
    "model_ep_all_reduce_symm",
    "model_fp32_all_reduce_symm",
    "model_tp_all_gather_fast",
    "model_tp_all_reduce_symm",
    "reset_model_tp_comm",
    "symm_row_parallel_linear",
    "symm_tp_all_reduce_with_pre_addend",
]
