# Copyright (c) 2026 ByteDance Ltd. and/or its affiliates
# SPDX-License-Identifier: MIT

"""Training operator adapter for the shared Gemma 4 invariant router.

The shared package owns forward device arithmetic.  This module owns the HF
method binding, output ABI conversion, and backward formulas needed by FSDP.
It does not add or replace Parameters, so checkpoint and optimizer names stay
identical to the Transformers Gemma 4 checkpoint.
"""

from __future__ import annotations

from collections.abc import Callable
from types import MethodType
from typing import Any

import torch

GEMMA4_TARGET_HIDDEN_SIZE = 2816
GEMMA4_TARGET_NUM_EXPERTS = 128
GEMMA4_TARGET_TOP_K = 8

RoutingCallable = Callable[
    [torch.Tensor, torch.Tensor],
    tuple[torch.Tensor, torch.Tensor],
]
RouterProjectionCallable = Callable[[torch.Tensor, torch.Tensor], torch.Tensor]


def _load_shared_routing_api() -> tuple[RoutingCallable, RoutingCallable]:
    from invariant_kernel.kernels.gemma4.moe.routing import (
        gemma4_26b_a4b_routing_forward,
        gemma4_26b_a4b_routing_reference,
    )

    return (
        gemma4_26b_a4b_routing_forward,
        gemma4_26b_a4b_routing_reference,
    )


def _load_shared_router_projection_api() -> RouterProjectionCallable:
    from invariant_kernel.kernels.gemma4.moe.router_projection import (
        gemma4_26b_a4b_router_projection_forward,
    )
    return gemma4_26b_a4b_router_projection_forward


class _ForwardFp32RouterProjection(torch.autograd.Function):
    """Shared fixed-split CuTe forward plus the training projection backward.

    Forward keeps logits in FP32.  Backward deliberately consumes BF16
    ``grad_logits``, matching the group's established relaxed router contract.
    """

    @staticmethod
    def forward(
        ctx: Any,
        hidden_states: torch.Tensor,
        weight: torch.Tensor,
    ) -> torch.Tensor:
        if hidden_states.dtype is not torch.bfloat16 or weight.dtype is not torch.bfloat16:
            raise RuntimeError(
                "Gemma 4 invariant router projection requires BF16 activation and weight"
            )
        ctx.save_for_backward(hidden_states, weight)
        if hidden_states.is_cuda:
            return _load_shared_router_projection_api()(hidden_states, weight)
        # CPU-only semantic path for standalone operator tests.
        return torch.mm(hidden_states.float(), weight.float().transpose(0, 1))

    @staticmethod
    def backward(
        ctx: Any,
        grad_logits: torch.Tensor,
    ) -> tuple[torch.Tensor | None, torch.Tensor | None]:
        hidden_states, weight = ctx.saved_tensors
        grad_logits_bf16 = grad_logits.to(torch.bfloat16)
        grad_hidden_states = grad_weight = None
        if ctx.needs_input_grad[0]:
            grad_hidden_states = torch.mm(grad_logits_bf16, weight)
        if ctx.needs_input_grad[1]:
            grad_weight = torch.mm(
                grad_logits_bf16.transpose(0, 1),
                hidden_states,
            )
        return grad_hidden_states, grad_weight


class _InvariantRouteWeights(torch.autograd.Function):
    """Autograd shell around the shared forward-only routing kernel."""

    @staticmethod
    def forward(
        ctx: Any,
        router_logits: torch.Tensor,
        per_expert_scale: torch.Tensor,
        allow_reference_on_cpu: bool,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        routing_forward, routing_reference = _load_shared_routing_api()
        if router_logits.is_cuda:
            weights, ids = routing_forward(router_logits, per_expert_scale)
        elif allow_reference_on_cpu:
            weights, ids = routing_reference(router_logits, per_expert_scale)
        else:
            raise RuntimeError(
                "Gemma 4 invariant routing requires B200/SM100 CUDA; "
                "the CPU reference is test-only"
            )
        ctx.save_for_backward(router_logits, per_expert_scale, ids)
        ctx.mark_non_differentiable(ids)
        return weights, ids

    @staticmethod
    def backward(
        ctx: Any,
        grad_weights: torch.Tensor | None,
        _grad_ids: None,
    ) -> tuple[torch.Tensor | None, torch.Tensor | None, None]:
        router_logits, per_expert_scale, ids = ctx.saved_tensors
        if grad_weights is None:
            return None, None, None

        ids_long = ids.long()
        selected_logits = router_logits.gather(1, ids_long)
        selected_probabilities = torch.softmax(selected_logits, dim=-1)
        selected_scales = per_expert_scale[ids_long].float()
        grad_weighted_probabilities = grad_weights.float() * selected_scales
        correction = (
            grad_weighted_probabilities * selected_probabilities
        ).sum(dim=-1, keepdim=True)
        grad_selected_logits = selected_probabilities * (
            grad_weighted_probabilities - correction
        )

        grad_logits = torch.zeros_like(router_logits)
        grad_logits.scatter_add_(1, ids_long, grad_selected_logits)

        grad_scale = torch.zeros_like(per_expert_scale)
        grad_scale.scatter_add_(
            0,
            ids_long.reshape(-1),
            (grad_weights.float() * selected_probabilities).reshape(-1).to(
                grad_scale.dtype
            ),
        )
        return grad_logits, grad_scale, None


def _invariant_router_forward(
    self: torch.nn.Module,
    hidden_states: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    hidden_states = self.norm(hidden_states)
    # Match rollout's physical multiply order; the equivalent HF expression
    # applies scale first, which is not a safe bitwise substitution in BF16.
    hidden_states = hidden_states * self._gemma4_root_size_bf16
    hidden_states = hidden_states * self.scale
    router_logits = _ForwardFp32RouterProjection.apply(
        hidden_states,
        self.proj.weight,
    )

    # Preserve HF's probability output for auxiliary consumers.  The complete
    # MoE path consumes the shared kernel's ordered weights and ids below.
    router_probabilities = torch.softmax(router_logits, dim=-1)
    top_k_weights, top_k_ids = _InvariantRouteWeights.apply(
        router_logits,
        self.per_expert_scale,
        self._gemma4_allow_reference_routing,
    )
    # HF one_hot/advanced indexing expects int64.  The shared device ABI stays
    # int32 and rollout can consume it without this operator-level conversion.
    return router_probabilities, top_k_weights, top_k_ids.long()


def _is_target_router(module: torch.nn.Module) -> bool:
    if module.__class__.__name__ != "Gemma4TextRouter":
        return False
    config = getattr(module, "config", None)
    return bool(
        config is not None
        and getattr(config, "hidden_size", None) == GEMMA4_TARGET_HIDDEN_SIZE
        and getattr(config, "num_experts", None) == GEMMA4_TARGET_NUM_EXPERTS
        and getattr(config, "top_k_experts", None) == GEMMA4_TARGET_TOP_K
    )


def install_gemma4_invariant_routers(
    model: torch.nn.Module,
    *,
    strict: bool = False,
    allow_reference_on_cpu: bool = False,
) -> dict[str, int]:
    """Bind the shared routing operator before FSDP without changing state.

    ``strict=True`` is the gate for invariant qualification runs: a missing
    bundled provider becomes an immediate error rather than a silent fallback.
    """

    target_routers = [module for module in model.modules() if _is_target_router(module)]
    try:
        _load_shared_routing_api()
        _load_shared_router_projection_api()
    except ImportError as exc:
        if strict and target_routers:
            raise RuntimeError(
                "Gemma 4 invariant training requires the bundled fixed-split "
                "router projection and "
                "ordered routing providers"
            ) from exc
        return {
            "installed_routers": 0,
            "already_installed_routers": 0,
            "target_routers": len(target_routers),
            "shared_provider_available": 0,
        }

    installed = 0
    already_installed = 0
    for router in target_routers:
        if getattr(router, "_gemma4_invariant_router_installed", False):
            already_installed += 1
            continue
        router.forward = MethodType(_invariant_router_forward, router)
        router_scale = getattr(router, "scale", None)
        buf_device = (
            router_scale.device
            if isinstance(router_scale, torch.Tensor) and not router_scale.is_meta
            else torch.device("cpu")
        )
        router.register_buffer(
            "_gemma4_root_size_bf16",
            torch.tensor(router.scalar_root_size, dtype=torch.float32).to(
                device=buf_device,
                dtype=torch.bfloat16,
            ),
            persistent=False,
        )
        router._gemma4_invariant_router_installed = True
        router._gemma4_allow_reference_routing = bool(allow_reference_on_cpu)
        router._gemma4_router_backend = (
            "shared_routing_cutedsl_fixed_split6_stages4"
        )
        installed += 1

    return {
        "installed_routers": installed,
        "already_installed_routers": already_installed,
        "target_routers": len(target_routers),
        "shared_provider_available": 1,
    }


__all__ = [
    "GEMMA4_TARGET_HIDDEN_SIZE",
    "GEMMA4_TARGET_NUM_EXPERTS",
    "GEMMA4_TARGET_TOP_K",
    "install_gemma4_invariant_routers",
]
