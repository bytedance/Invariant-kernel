# Copyright (c) 2026 ByteDance Ltd. and/or its affiliates
# SPDX-License-Identifier: MIT

"""Bind stable router scale gradients without changing router forward math."""
from __future__ import annotations

from types import MethodType

import torch

from ._installation import modules_before_fsdp
from .invariant_router import (
    _ForwardFp32RouterProjection, _invariant_router_forward, _is_target_router,
)
from .stable_router_gradient import _StableInvariantRouteWeights


def _stable_router_forward(self, hidden_states):
    hidden_states = self.norm(hidden_states)
    hidden_states = hidden_states * self._gemma4_root_size_bf16
    hidden_states = hidden_states * self.scale
    router_logits = _ForwardFp32RouterProjection.apply(
        hidden_states,
        self.proj.weight,
    )
    router_probabilities = torch.softmax(router_logits, dim=-1)
    top_k_weights, top_k_ids = _StableInvariantRouteWeights.apply(
        router_logits,
        self.per_expert_scale,
        self._gemma4_allow_reference_routing,
    )
    return router_probabilities, top_k_weights, top_k_ids.long()


def install_gemma4_stable_router_gradients(model):
    """Atomically bind after invariant routing, before any FSDP wrapping."""
    modules = modules_before_fsdp(model, "install stable Gemma router gradients")
    targets = [m for m in modules if _is_target_router(m)]
    pending = []
    for module in targets:
        method = getattr(module.forward, "__func__", None)
        installed = getattr(module, "_gemma4_stable_router_gradient_installed", False)
        if (not getattr(module, "_gemma4_invariant_router_installed", False)
                or type(getattr(module, "_gemma4_allow_reference_routing", None)) is not bool):
            raise RuntimeError("install invariant Gemma routing before stable router gradients")
        if method is _stable_router_forward and installed is True:
            continue
        if method is not _invariant_router_forward or installed:
            raise RuntimeError("stable router gradients require the exact invariant router forward")
        pending.append(module)
    for module in pending:
        module.forward = MethodType(_stable_router_forward, module)
        module._gemma4_stable_router_gradient_installed = True
        module._gemma4_router_scale_backward_backend = "fixed_compensated_fp32_rounded_terms"
    return {"installed": len(pending), "already_installed": len(targets) - len(pending)}


__all__ = ["install_gemma4_stable_router_gradients"]
