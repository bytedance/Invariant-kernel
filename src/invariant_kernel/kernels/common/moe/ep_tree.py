# Copyright (c) 2026 ByteDance Ltd. and/or its affiliates
# SPDX-License-Identifier: MIT

"""Shared canonical EP BF16 binary-tree reducers and K=8 virtual-EP combine.

Provides model-agnostic, topology-invariant Expert Parallelism (EP) primitives
shared across GLM-5.3, Inkling-2, and future MoE models:

- :func:`canonical_bf16_tree_reduce`: canonical pairwise BF16 binary-tree
  reduction matching :mod:`invariant_kernel.kernels.common.dist_p2p` for
  either a stacked ``[L, M, N]`` tensor or a sequence of ``1, 2, 4, or 8``
  leaf tensors.
- :func:`combine_k8_ep_tree`: combines ``K=8`` routed MoE outputs across
  ``ep_tree_leaves in (2, 4, 8)`` virtual EP leaves via
  :func:`sm100_swiglu_moe_combine_slots`.
- :func:`get_ep_symm_ring`, :func:`reduce_ep_bf16_tree`,
  :class:`EpAllReduceGradFn`, and :class:`EpTreeReduceOutputFn`: reusable
  ``SymmP2P`` NVLink BF16 binary-tree collective & autograd wrappers with
  bounded NCCL ``all_gather`` fallback.
"""

from __future__ import annotations

from collections.abc import Sequence
import threading

import torch
import torch.distributed as dist

from ..dist_p2p import (
    DEFAULT_SYMM_MAX_BYTES,
    SYMM_NUM_SLOTS,
    SYMM_SIG_BYTES,
    SYMM_SLOT_ALIGN_BYTES,
    SymmP2PPool,
    SymmSlotRing,
    align_up,
    bounded_all_gather_fallback,
    canonical_bf16_tree_reduce as _dist_canonical_bf16_tree_reduce,
    p2p_allreduce_into,
)
from .sm100_swiglu import sm100_swiglu_moe_combine_slots

SUPPORTED_TREE_LEAVES: tuple[int, ...] = (1, 2, 4, 8)
SUPPORTED_K8_EP_TREE_LEAVES: tuple[int, ...] = (2, 4, 8)

_SYMM_RING_LOCK = threading.Lock()
_SYMM_RING_CACHE: dict[int, SymmSlotRing] = {}


def canonical_bf16_tree_reduce(
    leaves: Sequence[torch.Tensor] | torch.Tensor,
    out: torch.Tensor | None = None,
) -> torch.Tensor:
    """Reduce ``1, 2, 4, or 8`` BF16 leaf tensors in canonical SymmP2P binary-tree order."""
    if isinstance(leaves, torch.Tensor):
        return _dist_canonical_bf16_tree_reduce(leaves, output=out)
    n = len(leaves)
    if n not in SUPPORTED_TREE_LEAVES:
        raise ValueError(
            f"canonical_bf16_tree_reduce requires 1, 2, 4, or 8 leaves, got {n}"
        )
    if n == 1:
        res = leaves[0]
        if out is not None and out is not res:
            out.copy_(res)
            return out
        return res
    first = leaves[0]
    if first.is_cuda and first.dtype is torch.bfloat16 and first.ndim == 2:
        return _dist_canonical_bf16_tree_reduce(
            torch.stack(list(leaves), dim=0).contiguous(), output=out
        )
    if n == 2:
        res = leaves[0] + leaves[1]
    elif n == 4:
        res = (leaves[0] + leaves[1]) + (leaves[2] + leaves[3])
    else:
        lo = (leaves[0] + leaves[1]) + (leaves[2] + leaves[3])
        hi = (leaves[4] + leaves[5]) + (leaves[6] + leaves[7])
        res = lo + hi
    if out is not None:
        out.copy_(res)
        return out
    return res


def combine_k8_ep_tree(
    y_rows: torch.Tensor,
    inv_perm: torch.Tensor | None,
    topk_ids: torch.Tensor,
    topk_weights: torch.Tensor,
    out: torch.Tensor | None = None,
    *,
    num_experts: int,
    ep_tree_leaves: int,
    caller_name: str = "combine_k8_ep_tree",
) -> torch.Tensor:
    """Combine ``K=8`` routed MoE outputs across ``ep_tree_leaves in (2, 4, 8)`` virtual EP leaves."""
    leaves = int(ep_tree_leaves)
    if leaves not in SUPPORTED_K8_EP_TREE_LEAVES:
        raise ValueError(
            f"{caller_name} requires ep_tree_leaves in (2, 4, 8), got {leaves}"
        )
    top_k = int(topk_ids.shape[1])
    if top_k != 8:
        raise ValueError(f"{caller_name} requires top_k=8, got {top_k}")
    if int(num_experts) % leaves != 0:
        raise ValueError(
            f"num_experts={num_experts} must be divisible by ep_tree_leaves={leaves}"
        )
    y_c = y_rows if y_rows.is_contiguous() else y_rows.contiguous()
    ids_c = (
        topk_ids
        if (topk_ids.dtype is torch.int32 and topk_ids.is_contiguous())
        else topk_ids.to(torch.int32).contiguous()
    )
    w_c = (
        topk_weights
        if (topk_weights.dtype is torch.float32 and topk_weights.is_contiguous())
        else topk_weights.to(torch.float32).contiguous()
    )
    inv_c = (
        (
            inv_perm
            if (inv_perm.dtype is torch.int32 and inv_perm.is_contiguous())
            else inv_perm.to(torch.int32).contiguous()
        )
        if inv_perm is not None
        else None
    )
    return sm100_swiglu_moe_combine_slots(
        y_c,
        w_c,
        ids_c,
        int(num_experts),
        expert_offset=0,
        inverse=inv_c,
        out=out,
        ep_tree_leaves=leaves,
    )


def resolve_ep_rank_world(ep_group: dist.ProcessGroup | None) -> tuple[int, int]:
    """Return ``(rank, world_size)`` for ``ep_group``, or ``(0, 1)`` when distributed is inactive."""
    if ep_group is None or not dist.is_available() or not dist.is_initialized():
        return 0, 1
    world_size = int(dist.get_world_size(ep_group))
    if world_size <= 1:
        return 0, 1
    return int(dist.get_rank(ep_group)), world_size


def get_ep_symm_ring(
    ep_group: dist.ProcessGroup,
    device: torch.device,
    ep_size: int,
    slot_bytes_needed: int,
    *,
    tag: str = "moe_ep",
) -> SymmSlotRing | None:
    """Return a cached :class:`SymmSlotRing` for ``ep_group`` when payload fits the 40 MiB budget."""
    payload_budget = DEFAULT_SYMM_MAX_BYTES - SYMM_SIG_BYTES
    max_slot_bytes = (
        payload_budget // (SYMM_NUM_SLOTS * SYMM_SLOT_ALIGN_BYTES)
    ) * SYMM_SLOT_ALIGN_BYTES
    slot_bytes = align_up(
        max(int(slot_bytes_needed), SYMM_SLOT_ALIGN_BYTES), SYMM_SLOT_ALIGN_BYTES
    )
    if slot_bytes > max_slot_bytes:
        return None
    total_bytes = SYMM_NUM_SLOTS * slot_bytes + SYMM_SIG_BYTES
    pool = SymmP2PPool.get_or_create(
        ep_group,
        device,
        total_bytes,
        expected_world_size=ep_size,
        tag=tag,
        max_bytes=DEFAULT_SYMM_MAX_BYTES,
    )
    if pool is None:
        return None
    with _SYMM_RING_LOCK:
        ring = _SYMM_RING_CACHE.get(id(pool))
        if ring is None or ring.pool is not pool:
            ring = SymmSlotRing(
                pool,
                slot_bytes=slot_bytes,
                sig_bytes=SYMM_SIG_BYTES,
                num_slots=SYMM_NUM_SLOTS,
                max_bytes=DEFAULT_SYMM_MAX_BYTES,
            )
            _SYMM_RING_CACHE[id(pool)] = ring
            return ring
        if ring.slot_bytes < slot_bytes or ring._generation != pool.generation:
            if not ring.ensure_layout(slot_bytes, sig_bytes=SYMM_SIG_BYTES):
                return None
        return ring


def reduce_ep_bf16_tree(
    local_partial: torch.Tensor,
    *,
    ep_group: dist.ProcessGroup,
    ep_size: int,
    use_symm_p2p: bool = True,
    tag: str = "moe_ep",
) -> torch.Tensor:
    """Reduce ``ep_size`` BF16 rank partials in canonical SymmP2P binary-tree order."""
    m, hidden = int(local_partial.shape[0]), int(local_partial.shape[1])
    if m == 0 or ep_size <= 1:
        return local_partial
    out = local_partial if local_partial.is_contiguous() else local_partial.contiguous()
    elem_count = m * hidden
    if use_symm_p2p and out.is_cuda and out.dtype is torch.bfloat16:
        slot_bytes_needed = elem_count * 2
        ring = get_ep_symm_ring(ep_group, out.device, ep_size, slot_bytes_needed, tag=tag)
        if ring is not None and ring.slot_bytes >= slot_bytes_needed:
            is_capturing = torch.cuda.is_current_stream_capturing()
            p2p_allreduce_into(
                ring,
                out,
                out,
                elem_count,
                is_capturing=is_capturing,
            )
            return out
    bounded_all_gather_fallback(
        out,
        m=m,
        n=hidden,
        world_size=ep_size,
        group=ep_group,
    )
    return out


class EpAllReduceGradFn(torch.autograd.Function):
    """Identity in forward; FP32 sum-reduces replicated-input gradient across ``ep_group``."""

    @staticmethod
    def forward(
        ctx: torch.autograd.function.FunctionCtx,
        tensor: torch.Tensor,
        ep_group: dist.ProcessGroup,
    ) -> torch.Tensor:
        ctx.ep_group = ep_group
        ctx.orig_dtype = tensor.dtype
        return tensor

    @staticmethod
    def backward(
        ctx: torch.autograd.function.FunctionCtx,
        grad_output: torch.Tensor | None,
    ) -> tuple[torch.Tensor | None, None]:
        if grad_output is None or not ctx.needs_input_grad[0]:
            return None, None
        grad_f32 = grad_output.to(torch.float32)
        dist.all_reduce(  # p2p-exempt: FP32 backward gradient reduction across EP ranks (forward uses dist_p2p SymmP2PPool)
            grad_f32, op=dist.ReduceOp.SUM, group=ctx.ep_group
        )
        return grad_f32.to(ctx.orig_dtype), None


class EpTreeReduceOutputFn(torch.autograd.Function):
    """Canonical BF16 binary-tree forward reduce across ``ep_group``; identity in backward."""

    @staticmethod
    def forward(
        ctx: torch.autograd.function.FunctionCtx,
        local_out: torch.Tensor,
        ep_group: dist.ProcessGroup,
        ep_size: int,
        use_symm_p2p: bool,
        tag: str = "moe_ep",
    ) -> torch.Tensor:
        del ctx
        return reduce_ep_bf16_tree(
            local_out,
            ep_group=ep_group,
            ep_size=ep_size,
            use_symm_p2p=use_symm_p2p,
            tag=tag,
        )

    @staticmethod
    def backward(
        ctx: torch.autograd.function.FunctionCtx,
        grad_output: torch.Tensor,
    ) -> tuple[torch.Tensor, None, None, None, None]:
        del ctx
        return grad_output, None, None, None, None


__all__ = [
    "EpAllReduceGradFn",
    "EpTreeReduceOutputFn",
    "SUPPORTED_K8_EP_TREE_LEAVES",
    "SUPPORTED_TREE_LEAVES",
    "canonical_bf16_tree_reduce",
    "combine_k8_ep_tree",
    "get_ep_symm_ring",
    "reduce_ep_bf16_tree",
    "resolve_ep_rank_world",
]
