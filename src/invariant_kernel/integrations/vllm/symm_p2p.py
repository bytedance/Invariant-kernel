# Copyright (c) 2026 ByteDance Ltd. and/or its affiliates
# SPDX-License-Identifier: MIT

"""Shared SymmetricMemory NVLink P2P TP AllReduce & RowParallel backend for vLLM."""

from __future__ import annotations

from contextlib import contextmanager
from functools import wraps
from typing import Any

import torch
import torch.distributed as dist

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


__all__ = [
    "SymmP2PAllReduce",
    "can_symm_tp_all_reduce_with_pre_addend",
    "install_symm_p2p_vllm",
    "symm_row_parallel_linear",
    "symm_tp_all_reduce_with_pre_addend",
]
