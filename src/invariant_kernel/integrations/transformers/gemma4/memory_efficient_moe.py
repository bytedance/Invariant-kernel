# Copyright (c) 2026 ByteDance Ltd. and/or its affiliates
# SPDX-License-Identifier: MIT

"""Explicit bounded-memory candidate for Gemma's HF/FSDP expert operator.

The same shared forward arithmetic runs in ascending 16K-token chunks.
Backward retains ordered routes, recomputes disposable activations, and folds
chunk dW values in FP32. Parameters, checkpoint names and router are untouched.
"""
from __future__ import annotations

from types import MethodType

import torch

from ._installation import modules_before_fsdp
from .invariant_moe import (
    _fixed_route_hf_reference, _invariant_experts_forward, _is_target_experts,
    _load_shared_complete_expert_api,
)


TOKEN_CHUNK = 16384


def _cpu_vjp(saved, needs, grad_output, ids):
    # Explicit test-only semantic path. Production calls cannot reach this
    # unless the existing invariant installer also permits the CPU reference.
    values = [t.detach().requires_grad_(need) for t, need in zip(saved, needs, strict=True)]
    with torch.enable_grad():
        output = _fixed_route_hf_reference(*values, ids)
    computed = iter(torch.autograd.grad(output, [v for v, need in zip(values, needs, strict=True) if need],
                                       grad_output, allow_unused=True))
    return tuple(next(computed) if need else None for need in needs)


def fixed_route_backward(saved, needs, grad_output, ids, *, token_chunk=TOKEN_CHUNK,
                         direct_accumulation=True, allow_reference_on_cpu=False):
    """Bound scratch by token_chunk, never reroute or mutate saved tensors."""
    if token_chunk <= 0:
        raise ValueError("MoE token chunk must be positive")
    if not any(needs):
        return (None,) * 4
    hidden, w13, w2, weights = saved
    tokens = hidden.shape[0]
    if not tokens:
        return tuple(torch.zeros_like(t) if need else None
                     for t, need in zip(saved, needs, strict=True))
    if hidden.is_cuda:
        from invariant_kernel.kernels.gemma4.moe.backward import gemma4_moe_route_vjp
        route_vjp = gemma4_moe_route_vjp
    else:
        if not allow_reference_on_cpu:
            raise RuntimeError("Gemma bounded MoE requires CUDA; CPU reference is test-only")
        route_vjp = _cpu_vjp
    if tokens <= token_chunk:
        return route_vjp(saved, needs, grad_output, ids)
    dx = torch.empty_like(hidden) if needs[0] else None
    dw13 = torch.zeros_like(w13, dtype=torch.float32) if needs[1] else None
    dw2 = torch.zeros_like(w2, dtype=torch.float32) if needs[2] else None
    dr = torch.empty_like(weights) if needs[3] else None
    for start in range(0, tokens, token_chunk):
        rows = slice(start, min(start + token_chunk, tokens))
        chunk_saved = (hidden[rows], w13, w2, weights[rows])
        if hidden.is_cuda:
            chunk = route_vjp(chunk_saved, needs, grad_output[rows], ids[rows],
                              (dw13, dw2), direct_accumulation=direct_accumulation)
        else:
            chunk = route_vjp(chunk_saved, needs, grad_output[rows], ids[rows])
            if dw13 is not None:
                dw13.add_(chunk[1])
            if dw2 is not None:
                dw2.add_(chunk[2])
        if dx is not None:
            dx[rows] = chunk[0]
        if dr is not None:
            dr[rows] = chunk[3]
        del chunk
    return dx, None if dw13 is None else dw13.to(w13.dtype), None if dw2 is None else dw2.to(w2.dtype), dr


class _MemoryEfficientExperts(torch.autograd.Function):
    @staticmethod
    def forward(ctx, hidden, w13, w2, weights, ids, allow_reference_on_cpu,
                token_chunk, direct_accumulation):
        if token_chunk <= 0:
            raise ValueError("MoE token chunk must be positive")
        ids = ids.to(torch.int32).contiguous()
        ctx.save_for_backward(hidden, w13, w2, weights, ids)
        ctx.allow_reference_on_cpu = allow_reference_on_cpu
        ctx.token_chunk = token_chunk
        ctx.direct_accumulation = direct_accumulation
        if hidden.is_cuda:
            operation = _load_shared_complete_expert_api()
        else:
            if not allow_reference_on_cpu:
                raise RuntimeError("Gemma bounded MoE requires CUDA; CPU reference is test-only")
            operation = _fixed_route_hf_reference
        if not hidden.shape[0]:
            return torch.empty_like(hidden)
        if hidden.shape[0] <= token_chunk:
            return operation(hidden, w13, w2, weights, ids)
        output = torch.empty_like(hidden)
        for start in range(0, hidden.shape[0], token_chunk):
            rows = slice(start, min(start + token_chunk, hidden.shape[0]))
            output[rows] = operation(hidden[rows], w13, w2, weights[rows], ids[rows])
        return output

    @staticmethod
    def backward(ctx, grad_output):
        hidden, w13, w2, weights, ids = ctx.saved_tensors
        gradients = fixed_route_backward(
            (hidden, w13, w2, weights), ctx.needs_input_grad[:4], grad_output, ids,
            token_chunk=ctx.token_chunk, direct_accumulation=ctx.direct_accumulation,
            allow_reference_on_cpu=ctx.allow_reference_on_cpu,
        )
        return (*gradients, None, None, None, None)


def _candidate_forward(self, hidden_states, topk_ids, topk_weights):
    return _MemoryEfficientExperts.apply(
        hidden_states, self.gate_up_proj, self.down_proj, topk_weights, topk_ids,
        self._gemma4_allow_reference_experts, self._gemma4_moe_token_chunk,
        self._gemma4_moe_direct_accumulation,
    )


def install_gemma4_memory_efficient_moe(model, *, token_chunk=TOKEN_CHUNK,
                                       direct_accumulation=True):
    """Install explicitly after invariant experts, before FSDP inventories them.

    Validate all targets before replacing any method; existing Parameters and
    module hooks keep their identity. No default caller enables the candidate.
    """
    if not isinstance(token_chunk, int) or isinstance(token_chunk, bool) or token_chunk <= 0:
        raise ValueError("MoE token chunk must be a positive integer")
    modules = modules_before_fsdp(model, "install the bounded MoE candidate")
    targets = [m for m in modules if _is_target_experts(m)]
    pending = []
    for module in targets:
        method = getattr(module.forward, "__func__", None)
        if method is _candidate_forward:
            if (module._gemma4_moe_token_chunk != token_chunk or
                    module._gemma4_moe_direct_accumulation != bool(direct_accumulation)):
                raise RuntimeError("Gemma MoE candidate is already installed with different settings")
            continue
        if (method is not _invariant_experts_forward or
                not getattr(module, "_gemma4_invariant_experts_installed", False)):
            raise RuntimeError("install invariant Gemma experts before the bounded MoE candidate")
        pending.append(module)
    for module in pending:
        module.forward = MethodType(_candidate_forward, module)
        module._gemma4_moe_token_chunk = token_chunk
        module._gemma4_moe_direct_accumulation = bool(direct_accumulation)
        module._gemma4_experts_backward_backend = "bounded_quack_fixed_route_vjp"
    return {"installed": len(pending), "already_installed": len(targets) - len(pending)}


__all__ = ["install_gemma4_memory_efficient_moe"]
