# Copyright (c) 2026 ByteDance Ltd. and/or its affiliates
# SPDX-License-Identifier: MIT

"""Opt-in autograd seam for stable Gemma router scale accumulation.

The forward is inherited unchanged from the existing router. This isolated
candidate is not installed by the aggregate training preparation entry.
"""
from __future__ import annotations

import torch

from invariant_kernel.kernels.common.arch import is_sm100
from invariant_kernel.kernels.gemma4.moe.router_gradient import (
    gemma4_stable_router_backward,
    stable_router_scale_gradient,
)
from .invariant_router import _InvariantRouteWeights


class _StableInvariantRouteWeights(_InvariantRouteWeights):
    @staticmethod
    def backward(ctx, grad_weights, _grad_ids):
        router_logits, per_expert_scale, ids = ctx.saved_tensors
        if grad_weights is None:
            return None, None, None
        if (
            router_logits.is_cuda
            and is_sm100(router_logits.device)
            and router_logits.dtype is torch.float32
            and router_logits.ndim == 2
            and router_logits.shape[1] == 128
            and ids.ndim == 2
            and ids.shape[1] == 8
            and per_expert_scale.dtype in (torch.bfloat16, torch.float32)
        ):
            grad_logits, grad_scale = gemma4_stable_router_backward(
                router_logits, per_expert_scale, ids, grad_weights
            )
            return grad_logits, grad_scale, None
        ids_long = ids.long()
        selected_logits = router_logits.gather(1, ids_long)
        selected_probabilities = torch.softmax(selected_logits, dim=-1)
        selected_scales = per_expert_scale[ids_long].float()
        grad_weighted_probabilities = grad_weights.float() * selected_scales
        correction = (grad_weighted_probabilities * selected_probabilities).sum(dim=-1, keepdim=True)
        grad_selected_logits = selected_probabilities * (grad_weighted_probabilities - correction)
        grad_logits = torch.zeros_like(router_logits)
        grad_logits.scatter_add_(1, ids_long, grad_selected_logits)
        # Preserve E's per-route dtype boundary; change only its accumulator.
        source = (grad_weights.float() * selected_probabilities).to(per_expert_scale.dtype)
        if source.is_cuda:
            grad_scale = stable_router_scale_gradient(source, ids, per_expert_scale.numel())
        else:
            grad_scale = torch.zeros_like(per_expert_scale, dtype=torch.float64)
            grad_scale.scatter_add_(0, ids_long.reshape(-1), source.reshape(-1).double())
            grad_scale = grad_scale.to(per_expert_scale.dtype)
        return grad_logits, grad_scale, None
