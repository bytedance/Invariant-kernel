# Copyright (c) 2026 ByteDance Ltd. and/or its affiliates
# SPDX-License-Identifier: MIT

"""Opt-in gather dX for the existing bounded HF/FSDP expert adapter.

Forward and saved routes are inherited unchanged. Install before sharding;
Parameters, public keys, hooks and the existing chunk policy are retained.
"""
from __future__ import annotations

from types import MethodType

from invariant_kernel.kernels.gemma4.moe.backward_gather import (
    gemma4_moe_gather_backward,
)
from ._installation import modules_before_fsdp
from .invariant_moe import _is_target_experts
from .memory_efficient_moe import _MemoryEfficientExperts, _candidate_forward


class _GatherExperts(_MemoryEfficientExperts):
    @staticmethod
    def backward(ctx, grad_output):
        x, w13, w2, weights, ids = ctx.saved_tensors
        gradients = gemma4_moe_gather_backward(
            (x, w13, w2, weights), ctx.needs_input_grad[:4], grad_output, ids,
            token_chunk=ctx.token_chunk, direct_accumulation=ctx.direct_accumulation,
        )
        return (*gradients, None, None, None, None)


def _gather_experts_forward(self, hidden_states, topk_ids, topk_weights):
    return _GatherExperts.apply(
        hidden_states, self.gate_up_proj, self.down_proj, topk_weights, topk_ids,
        self._gemma4_allow_reference_experts, self._gemma4_moe_token_chunk,
        self._gemma4_moe_direct_accumulation,
    )


def install_gemma4_gather_moe(model):
    """Validate the complete target set, then bind the qualified backward.

This entry deliberately has no chunk-policy argument. The bounded adapter
must already be installed, and its settings remain the owning policy.
"""
    modules = modules_before_fsdp(model, "install Gemma gather MoE")
    targets = [m for m in modules if _is_target_experts(m)]
    pending = []
    for module in targets:
        method = getattr(module.forward, "__func__", None)
        installed = getattr(module, "_gemma4_gather_moe_installed", False)
        chunk = getattr(module, "_gemma4_moe_token_chunk", None)
        if (not getattr(module, "_gemma4_invariant_experts_installed", False)
                or type(chunk) is not int or chunk <= 0
                or type(getattr(module, "_gemma4_moe_direct_accumulation", None)) is not bool
                or type(getattr(module, "_gemma4_allow_reference_experts", None)) is not bool):
            raise RuntimeError("install the bounded invariant Gemma experts before gather MoE")
        if method is _gather_experts_forward and installed is True:
            continue
        if method is not _candidate_forward or installed:
            raise RuntimeError("gather MoE requires the exact bounded Gemma expert forward")
        pending.append(module)
    for module in pending:
        module.forward = MethodType(_gather_experts_forward, module)
        module._gemma4_gather_moe_installed = True
        module._gemma4_experts_backward_backend = "bounded_quack_gather_dx_fixed_route_vjp"
    return {"installed": len(pending), "already_installed": len(targets) - len(pending)}


__all__ = ["install_gemma4_gather_moe"]
