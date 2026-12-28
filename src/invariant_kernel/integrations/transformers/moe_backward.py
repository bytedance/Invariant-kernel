# Copyright (c) 2026 ByteDance Ltd. and/or its affiliates
# SPDX-License-Identifier: MIT

"""Default HF grouped-MoE/autograd bridge for invariant Qwen forwards.

Only discrete expert IDs are held fixed. Continuous backward-side recomputation
uses the default BF16 Linear/SiLU, FP32 softmax and HF grouped experts graph;
it does not reproduce the invariant forward's rounding or TP reduction tree.
"""
from __future__ import annotations

import torch
import torch.nn.functional as F


def _activation(gate, up, round_activation):
    if round_activation:
        return F.silu(gate) * up
    return (F.silu(gate.float()) * up.float()).to(gate.dtype)


def _shared_reference(x, sg, su, sd, scalar, *, round_activation=True, shared_partitions=1):
    gate = torch.sigmoid(F.linear(x,scalar))
    parts = []
    width = sg.shape[0] // shared_partitions
    for owner in range(shared_partitions):
        lo,hi = owner*width,(owner+1)*width
        act = _activation(F.linear(x,sg[lo:hi]), F.linear(x,su[lo:hi]), round_activation)
        parts.append(F.linear(act,sd[:,lo:hi]) * gate)
    return parts


def fixed_route_reference(x, w13, w2, sg, su, sd, scalar, weights, ids,
                           *, round_activation=True, shared_partitions=1):
    """Slow forward diagnostic oracle; never used by training backward."""
    m, h = x.shape
    top_k = ids.shape[1]
    slots = x.new_zeros((m * top_k, h))
    for expert in range(w13.shape[0]):
        rows, route = torch.where(ids == expert)
        gate, up = F.linear(x[rows], w13[expert]).chunk(2, dim=-1)
        value = F.linear(_activation(gate,up,round_activation).float(), w2[expert].float())
        weighted = (value.float() * weights[rows, route, None]).to(x.dtype)
        slots.index_copy_(0, rows * top_k + route, weighted)
    slots = slots.view(m, top_k, h).float()
    shared = _shared_reference(x,sg,su,sd,scalar,round_activation=round_activation,
                                shared_partitions=shared_partitions)
    leaves = []
    experts_per_owner = w13.shape[0] // shared_partitions
    for owner in range(shared_partitions):
        local = (ids >= owner*experts_per_owner) & (ids < (owner+1)*experts_per_owner)
        routed = torch.zeros_like(x,dtype=torch.float32)
        for route in range(top_k):
            routed = routed + torch.where(local[:,route,None],slots[:,route],0.)
        leaves.append(routed.to(x.dtype) + shared[owner])
    if shared_partitions == 1:
        return leaves[0]
    if shared_partitions != 4:
        raise ValueError("only TP1 or fixed TP4 tree is supported")
    return (leaves[0]+leaves[1]) + (leaves[2]+leaves[3])


class _DefaultGroupedExperts:
    """Tensor-only view, following the existing Gemma HF grouped-backward seam."""

    has_gate = True
    has_bias = False
    has_post_expert_norm = False
    is_transposed = False
    _is_expert_parallel = False
    act_fn = staticmethod(F.silu)

    def __init__(self, w13, w2):
        self.num_experts = w13.shape[0]
        self.gate_up_proj = w13
        self.down_proj = w2

    def _apply_gate(self, gate_up):
        from transformers.integrations.moe import _default_apply_gate

        return _default_apply_gate(self, gate_up)


def default_moe_vjp(saved, needs, grad_output, ids):
    """Delegate all derivatives to the default HF/PyTorch training graph.

    No per-expert Python VJP, custom softmax Jacobian, invariant replay, or
    mutable module/Parameter replacement. The caller unpacks saved hooks once.
    Casts remain differentiable back to FP32 masters. Saved IDs replace top-k;
    default continuous recomputation is an explicit policy, not bitwise replay.
    """
    from transformers.integrations.moe import grouped_mm_experts_forward

    leaves = [value.detach().requires_grad_(need)
              for value, need in zip(saved, needs, strict=True)]
    active = [value for value in leaves if value.requires_grad]
    if not active:
        return (None,) * len(leaves)
    with torch.enable_grad():
        x = leaves[0].reshape(-1, leaves[0].shape[-1])
        router, w13, w2, sg, su, sd, scalar = [p.to(torch.bfloat16) for p in leaves[1:]]
        shared = F.linear(F.silu(F.linear(x, sg)) * F.linear(x, su), sd)
        # HF default router, except that actual forward IDs replace top-k.
        logits = F.linear(x, router)
        probabilities = F.softmax(logits, dim=-1, dtype=torch.float32)
        weights = probabilities.gather(1, ids.long())
        weights = (weights / weights.sum(-1, keepdim=True)).to(logits.dtype)
        routed = grouped_mm_experts_forward(_DefaultGroupedExperts(w13, w2), x, ids, weights)
        output = routed + torch.sigmoid(F.linear(x, scalar)) * shared
    computed = iter(torch.autograd.grad(output, active, grad_output.reshape_as(output)))
    return tuple(next(computed) if value.requires_grad else None for value in leaves)


def dispatch_qwen_moe_vjp(saved, needs, grad_output, ids, *, routed_state=None):
    """Route CUDA Qwen3.5/Qwen3.8 MoE backward to SM100 native VJP, CPU to reference."""
    if saved[0].is_cuda:
        from .moe_native_backward import native_moe_vjp

        if routed_state is not None:
            return native_moe_vjp(saved, needs, grad_output, ids, routed_state=routed_state)
        return native_moe_vjp(saved, needs, grad_output, ids)
    return default_moe_vjp(saved, needs, grad_output, ids)
