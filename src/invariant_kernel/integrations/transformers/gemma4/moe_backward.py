# Copyright (c) 2026 ByteDance Ltd. and/or its affiliates
# SPDX-License-Identifier: MIT

"""Native grouped-GEMM derivatives for Gemma's fixed forward expert routes.

Only backward uses Quack. Preserve Gemma's GELU(tanh) and routing weights
applied after the down projection; no backward invariance is required.
"""
from __future__ import annotations

import torch
import torch.nn.functional as F


def native_moe_vjp(saved, needs, grad_output, ids):
    from quack.gemm_interface import gemm

    if not any(needs):
        return (None,) * 4
    hidden, gate_up_weight, down_weight, weights = saved
    if hidden.dtype != torch.bfloat16 or not hidden.is_cuda:
        raise ValueError("Gemma native expert backward requires CUDA BF16 hidden states")
    x = hidden.reshape(-1, hidden.shape[-1]).contiguous()
    w13, w2 = gate_up_weight.to(x.dtype), down_weight.to(x.dtype)
    flat_ids = ids.reshape(-1)
    _, order = torch.sort(flat_ids)
    rows = (order // ids.shape[-1]).int()
    counts = torch.histc(flat_ids.int(), bins=w13.shape[0], min=0, max=w13.shape[0] - 1)
    cu = torch.cat((torch.zeros(1, device=x.device, dtype=torch.int32), counts.cumsum(0, dtype=torch.int32)))

    # Same existing Quack grouped route as Q35/VeOmni. Reconstruct only the
    # activations needed by the derivatives, without replaying an autograd graph.
    fc1 = gemm(x, w13.transpose(1, 2), cu_seqlens_m=cu, A_idx=rows, tuned=False)
    gate, up = fc1.chunk(2, dim=-1)
    activated = F.gelu(gate, approximate="tanh")
    intermediate = activated * up
    dy = grad_output.reshape_as(x)[rows.long()]
    route = weights.reshape(-1)[order, None]
    weighted_dy = (dy * route).to(x.dtype)
    gradients = [None] * 4
    if needs[3]:
        down = gemm(intermediate, w2.transpose(1, 2), cu_seqlens_m=cu, tuned=False)
        route_grad = (dy.to(torch.promote_types(down.dtype, weights.dtype)) * down).sum(-1)
        unsorted = torch.empty_like(route_grad)
        unsorted[order] = route_grad
        gradients[3] = unsorted.reshape_as(weights)
    if needs[2]:
        gradients[2] = gemm(weighted_dy.T, intermediate, cu_seqlens_k=cu, tuned=False)
    if needs[0] or needs[1]:
        dintermediate = gemm(weighted_dy, w2, cu_seqlens_m=cu, tuned=False)
        dgate = torch.ops.aten.gelu_backward(dintermediate * up, gate, approximate="tanh")
        dfc1 = torch.cat((dgate, dintermediate * activated), dim=-1)
        if needs[1]:
            gradients[1] = gemm(dfc1.T, x[rows.long()], cu_seqlens_k=cu, tuned=False)
        if needs[0]:
            sorted_dx = gemm(dfc1, w13, cu_seqlens_m=cu, tuned=False)
            slots = torch.empty_like(sorted_dx)
            slots[order] = sorted_dx
            gradients[0] = slots.view(x.shape[0], ids.shape[-1], x.shape[-1]).sum(1).view_as(hidden)
    return tuple(g.to(t.dtype) if need else None for g, t, need in zip(gradients, saved, needs, strict=True))
