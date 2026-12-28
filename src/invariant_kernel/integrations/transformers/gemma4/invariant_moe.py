# Copyright (c) 2026 ByteDance Ltd. and/or its affiliates
# SPDX-License-Identifier: MIT

"""Training adapter for the shared Gemma 4 26B-A4B expert operator.

The shared package owns route-slot assignment and forward device arithmetic.
This module keeps the existing HF packed Parameters and supplies a fixed-route
grouped-MoE backward, so checkpoint, optimizer, and FSDP ownership do not
move into the kernel package.
"""

from __future__ import annotations

from types import MethodType
from typing import Any, Callable

import torch
import torch.nn.functional as F

GEMMA4_TARGET_HIDDEN_SIZE = 2816
GEMMA4_TARGET_INTERMEDIATE_SIZE = 704
GEMMA4_TARGET_NUM_EXPERTS = 128
GEMMA4_TARGET_TOP_K = 8

CompleteExpertCallable = Callable[
    [torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor],
    torch.Tensor,
]
GroupedExpertCallable = Callable[
    [Any, torch.Tensor, torch.Tensor, torch.Tensor],
    torch.Tensor,
]


def _load_shared_complete_expert_api() -> CompleteExpertCallable:
    from invariant_kernel.kernels.gemma4.moe.moe import (
        gemma4_26b_a4b_complete_expert_forward,
    )
    return gemma4_26b_a4b_complete_expert_forward


def _load_hf_grouped_expert_api() -> GroupedExpertCallable:
    from transformers.integrations.moe import grouped_mm_experts_forward

    return grouped_mm_experts_forward


class _FixedRouteGroupedExperts:
    """Tensor-only facade for the Transformers grouped-MoE training graph."""

    has_gate = True
    has_bias = False
    has_post_expert_norm = False
    is_transposed = False
    _is_expert_parallel = False

    def __init__(
        self,
        gate_up_weight: torch.Tensor,
        down_weight: torch.Tensor,
    ) -> None:
        self.num_experts = gate_up_weight.shape[0]
        self.gate_up_proj = gate_up_weight
        self.down_proj = down_weight

    @staticmethod
    def _apply_gate(gate_up_out: torch.Tensor) -> torch.Tensor:
        gate, up = gate_up_out.chunk(2, dim=-1)
        return F.gelu(gate, approximate="tanh") * up


def _fixed_route_grouped_mm_reference(
    hidden_states: torch.Tensor,
    gate_up_weight: torch.Tensor,
    down_weight: torch.Tensor,
    topk_weights: torch.Tensor,
    topk_ids: torch.Tensor,
) -> torch.Tensor:
    """Run the native HF grouped-MoE graph with forward routes held fixed."""

    experts = _FixedRouteGroupedExperts(gate_up_weight, down_weight)
    return _load_hf_grouped_expert_api()(
        experts,
        hidden_states,
        topk_ids,
        topk_weights,
    )


def _fixed_route_hf_reference(
    hidden_states: torch.Tensor,
    gate_up_weight: torch.Tensor,
    down_weight: torch.Tensor,
    topk_weights: torch.Tensor,
    topk_ids: torch.Tensor,
) -> torch.Tensor:
    """Rebuild the native HF expert graph with discrete routes held fixed."""

    num_experts = gate_up_weight.shape[0]
    final_hidden_states = torch.zeros_like(hidden_states)
    expert_mask = F.one_hot(topk_ids.long(), num_classes=num_experts).permute(2, 1, 0)
    with torch.no_grad():
        expert_hit = torch.greater(expert_mask.sum(dim=(-1, -2)), 0).nonzero()

    for expert_idx_tensor in expert_hit:
        expert_idx = expert_idx_tensor[0]
        topk_pos, token_idx = torch.where(expert_mask[expert_idx])
        current_state = hidden_states[token_idx]
        gate, up = F.linear(current_state, gate_up_weight[expert_idx]).chunk(
            2, dim=-1
        )
        current_hidden_states = F.gelu(gate, approximate="tanh") * up
        current_hidden_states = F.linear(
            current_hidden_states,
            down_weight[expert_idx],
        )
        current_hidden_states = (
            current_hidden_states * topk_weights[token_idx, topk_pos, None]
        )
        final_hidden_states = final_hidden_states.index_add(
            0,
            token_idx,
            current_hidden_states.to(final_hidden_states.dtype),
        )
    return final_hidden_states


class _InvariantCompleteExperts(torch.autograd.Function):
    """Opaque shared forward plus the native grouped fixed-route backward."""

    @staticmethod
    def forward(
        ctx: Any,
        hidden_states: torch.Tensor,
        gate_up_weight: torch.Tensor,
        down_weight: torch.Tensor,
        topk_weights: torch.Tensor,
        topk_ids: torch.Tensor,
        allow_reference_on_cpu: bool,
    ) -> torch.Tensor:
        ids_int32 = topk_ids.to(torch.int32).contiguous()
        ctx.save_for_backward(
            hidden_states,
            gate_up_weight,
            down_weight,
            topk_weights,
            ids_int32,
        )
        if hidden_states.is_cuda:
            return _load_shared_complete_expert_api()(
                hidden_states,
                gate_up_weight,
                down_weight,
                topk_weights,
                ids_int32,
            )
        if not allow_reference_on_cpu:
            raise RuntimeError(
                "Gemma 4 invariant complete experts require B200/SM100 CUDA; "
                "the CPU reference is test-only"
            )
        return _fixed_route_hf_reference(
            hidden_states,
            gate_up_weight,
            down_weight,
            topk_weights,
            ids_int32,
        )

    @staticmethod
    def backward(
        ctx: Any,
        grad_output: torch.Tensor,
    ) -> tuple[
        torch.Tensor | None,
        torch.Tensor | None,
        torch.Tensor | None,
        torch.Tensor | None,
        None,
        None,
    ]:
        saved = ctx.saved_tensors
        if saved[0].is_cuda:
            from .moe_backward import native_moe_vjp

            gradients = native_moe_vjp(saved[:4], ctx.needs_input_grad[:4], grad_output, saved[4])
            return (*gradients, None, None)
        values: list[torch.Tensor] = []
        differentiable: list[torch.Tensor] = []
        differentiable_indices: list[int] = []
        for index, tensor in enumerate(saved[:4]):
            value = tensor.detach().requires_grad_(ctx.needs_input_grad[index])
            values.append(value)
            if ctx.needs_input_grad[index]:
                differentiable.append(value)
                differentiable_indices.append(index)

        gradients: list[torch.Tensor | None] = [None, None, None, None]
        if differentiable:
            with torch.enable_grad():
                reference = _fixed_route_grouped_mm_reference(
                    values[0],
                    values[1],
                    values[2],
                    values[3],
                    saved[4],
                )
            computed = torch.autograd.grad(
                reference,
                differentiable,
                grad_outputs=grad_output,
                allow_unused=True,
            )
            for index, gradient in zip(differentiable_indices, computed):
                gradients[index] = gradient

        return (*gradients, None, None)


def _invariant_experts_forward(
    self: torch.nn.Module,
    hidden_states: torch.Tensor,
    topk_ids: torch.Tensor,
    topk_weights: torch.Tensor,
) -> torch.Tensor:
    return _InvariantCompleteExperts.apply(
        hidden_states,
        self.gate_up_proj,
        self.down_proj,
        topk_weights,
        topk_ids,
        self._gemma4_allow_reference_experts,
    )


def _is_target_experts(module: torch.nn.Module) -> bool:
    return bool(
        module.__class__.__name__ == "Gemma4TextExperts"
        and getattr(module, "num_experts", None) == GEMMA4_TARGET_NUM_EXPERTS
        and getattr(module, "hidden_dim", None) == GEMMA4_TARGET_HIDDEN_SIZE
        and getattr(module, "intermediate_dim", None)
        == GEMMA4_TARGET_INTERMEDIATE_SIZE
        and tuple(getattr(module, "gate_up_proj", torch.empty(0)).shape)
        == (
            GEMMA4_TARGET_NUM_EXPERTS,
            2 * GEMMA4_TARGET_INTERMEDIATE_SIZE,
            GEMMA4_TARGET_HIDDEN_SIZE,
        )
        and tuple(getattr(module, "down_proj", torch.empty(0)).shape)
        == (
            GEMMA4_TARGET_NUM_EXPERTS,
            GEMMA4_TARGET_HIDDEN_SIZE,
            GEMMA4_TARGET_INTERMEDIATE_SIZE,
        )
    )


def install_gemma4_invariant_experts(
    model: torch.nn.Module,
    *,
    strict: bool = False,
    allow_reference_on_cpu: bool = False,
) -> dict[str, int]:
    """Bind shared expert forward before FSDP without replacing Parameters."""

    target_experts = [module for module in model.modules() if _is_target_experts(module)]
    try:
        _load_shared_complete_expert_api()
    except ImportError as exc:
        if strict and target_experts:
            raise RuntimeError(
                "Gemma 4 invariant training requires the bundled shared "
                "complete-expert provider"
            ) from exc
        return {
            "installed_experts": 0,
            "already_installed_experts": 0,
            "target_experts": len(target_experts),
            "shared_provider_available": 0,
        }

    try:
        _load_hf_grouped_expert_api()
    except ImportError as exc:
        if strict and target_experts:
            raise RuntimeError(
                "Gemma 4 invariant training requires the Transformers "
                "grouped-MoE training backend for fixed-route backward"
            ) from exc
        return {
            "installed_experts": 0,
            "already_installed_experts": 0,
            "target_experts": len(target_experts),
            "shared_provider_available": 1,
        }

    installed = 0
    already_installed = 0
    for experts in target_experts:
        if getattr(experts, "_gemma4_invariant_experts_installed", False):
            already_installed += 1
            continue
        experts.forward = MethodType(_invariant_experts_forward, experts)
        experts._gemma4_invariant_experts_installed = True
        experts._gemma4_allow_reference_experts = bool(allow_reference_on_cpu)
        experts._gemma4_experts_backend = "shared_fixed_triton_complete_experts"
        experts._gemma4_experts_backward_backend = (
            "hf_grouped_mm_fixed_route_recompute"
        )
        installed += 1

    return {
        "installed_experts": installed,
        "already_installed_experts": already_installed,
        "target_experts": len(target_experts),
        "shared_provider_available": 1,
    }


__all__ = [
    "GEMMA4_TARGET_HIDDEN_SIZE",
    "GEMMA4_TARGET_INTERMEDIATE_SIZE",
    "GEMMA4_TARGET_NUM_EXPERTS",
    "GEMMA4_TARGET_TOP_K",
    "install_gemma4_invariant_experts",
]
