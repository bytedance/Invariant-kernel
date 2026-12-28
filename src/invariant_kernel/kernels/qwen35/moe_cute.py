# Copyright (c) 2026 ByteDance Ltd. and/or its affiliates
# SPDX-License-Identifier: MIT

"""Canonical Qwen3.5 composition over the shared SM100 SwiGLU MoE kernels.

Weights are borrowed on every invocation. Scratch belongs to the invocation
and its CUDA Graph pool, never a persistent per-model/stream GPU cache.
"""
from __future__ import annotations

from dataclasses import dataclass

import torch

from ..common.arch import SUPPORTED_CUTE_DSL_VERSIONS
from ..common.moe.sm100_swiglu import (
    _patch_quack_sm100,
    sm100_swiglu_moe_forward,
    sm100_swiglu_moe_forward_with_state,
)
from ..common.moe.pointwise import bf16_silu_mul
from .moe import (
    QWEN35_MOE_DEFAULT_MAX_TOKENS,
    QWEN35_MOE_STRUCTURAL_MAX_TOKENS,
)


@dataclass(frozen=True)
class MoEGeometry:
    """Shape and capacity metadata for canonical SM100 MoE workspaces."""

    hidden: int
    intermediate: int
    local_experts: int
    top_k: int
    activation: str = "silu"
    round_activation: bool = False

    def capacity(self, tokens: int) -> int:
        if tokens < 0:
            raise ValueError("negative token count")
        routes = tokens * self.top_k
        return min(routes * 64, routes + self.local_experts * 63)


QWEN35_MOE = MoEGeometry(2048, 512, 256, 8, "silu", True)


class Qwen35CuteRuntime:
    """Invocation-owned workspace wrapper checking structural capacity bounds."""

    def __init__(
        self,
        device: torch.device,
        max_tokens: int,
        geometry: MoEGeometry = QWEN35_MOE,
    ):
        if max_tokens <= 0 or max_tokens > QWEN35_MOE_STRUCTURAL_MAX_TOKENS:
            raise ValueError("unsupported MoE invocation capacity")
        self.device = device
        self.geometry = geometry
        self.storage = torch.empty(
            (geometry.capacity(max_tokens), geometry.intermediate),
            device=device,
            dtype=torch.bfloat16,
        )

    def activation(self, capacity: int) -> torch.Tensor:
        if not 0 < capacity <= self.storage.shape[0]:
            raise ValueError("MoE assignment exceeds invocation workspace capacity")
        return self.storage[:capacity]


def qwen35_require_cute_api() -> None:
    import cutlass
    if getattr(cutlass, "__version__", None) not in SUPPORTED_CUTE_DSL_VERSIONS:
        raise RuntimeError(
            "Qwen3.5 canonical MoE requires CUTLASS DSL in "
            f"{sorted(SUPPORTED_CUTE_DSL_VERSIONS)}"
        )


def qwen35_prepare_cute_runtime(device: torch.device, max_tokens: int) -> None:
    qwen35_require_cute_api()
    if device.type != "cuda" or not 0 < max_tokens <= QWEN35_MOE_STRUCTURAL_MAX_TOKENS:
        raise ValueError(
            "Qwen3.5 CuTe MoE requires CUDA and capacity in "
            f"[1,{QWEN35_MOE_STRUCTURAL_MAX_TOKENS}]")
    if torch.cuda.is_available():
        torch.cuda.set_device(device.index if device.index is not None else torch.cuda.current_device())
    _patch_quack_sm100()


def _qwen35_canonical_moe_parts_impl(
    x, router_weight, w13, w2, shared_gate, shared_up, shared_down, scalar_gate,
    *, max_tokens: int, shared_expert_stream: torch.cuda.Stream | None = None,
    return_state: bool = False,
):
    from .moe import qwen35_route, qwen35_fused_scalar_gate_mul_into
    from .linear import qwen35_bf16_linear_forward

    m = x.shape[0]
    tensors = (x, w13, w2, shared_gate, shared_up, shared_down, scalar_gate)
    shapes = ((m, 2048), (256, 1024, 2048), (256, 2048, 512),
              (512, 2048), (512, 2048), (2048, 512), (1, 2048))
    if any(t.shape != s or t.dtype != torch.bfloat16 or t.device != x.device
           or not t.is_contiguous() for t, s in zip(tensors, shapes, strict=True)):
        raise ValueError("Qwen3.5 MoE requires contiguous canonical BF16 tensors")
    if (not x.is_cuda or max_tokens == 0
            or not 0 <= m <= max_tokens <= QWEN35_MOE_STRUCTURAL_MAX_TOKENS):
        raise ValueError("Qwen3.5 MoE input device/capacity mismatch")
    if (router_weight.shape != (256,2048) or router_weight.device != x.device
            or router_weight.dtype not in (torch.bfloat16,torch.float32)
            or not router_weight.is_contiguous()):
        raise ValueError("Qwen3.5 MoE requires a canonical BF16/FP32 router")
    if m == 0:
        empty_weights = torch.empty((0, 8), dtype=torch.float32, device=x.device)
        empty_ids = torch.empty((0, 8), dtype=torch.int32, device=x.device)
        empty_logits = torch.empty((0, 256), dtype=torch.float32, device=x.device)
        if not return_state:
            return (torch.empty_like(x), torch.empty_like(x), empty_logits, empty_weights, empty_ids)
        routed_sum, state = sm100_swiglu_moe_forward_with_state(x, w13, w2, empty_weights, empty_ids)
        return (routed_sum, torch.empty_like(x), empty_logits, empty_weights, empty_ids, state)

    def shared_forward():
        # Preserve the split Parameters, providers, casts and expression order.
        gate = qwen35_bf16_linear_forward(x, shared_gate)
        up = qwen35_bf16_linear_forward(x, shared_up)
        activation = bf16_silu_mul(gate, up)
        shared = qwen35_bf16_linear_forward(activation, shared_down)
        qwen35_fused_scalar_gate_mul_into(x, scalar_gate, shared, shared)
        return shared

    current = torch.cuda.current_stream(x.device)
    if shared_expert_stream is not None:
        if shared_expert_stream.device != x.device:
            raise ValueError("Qwen3.5 shared expert stream must match the input device")
        shared_expert_stream.wait_stream(current)
        # Borrowed inputs/weights can be released by the caller after return.
        # No persistent tensor workspace or Parameter copy is introduced.
        for tensor in (x, shared_gate, shared_up, shared_down, scalar_gate):
            tensor.record_stream(shared_expert_stream)
    try:
        if shared_expert_stream is not None:
            with torch.cuda.stream(shared_expert_stream):
                gated_shared = shared_forward()
        logits, weights, ids = qwen35_route(x, router_weight)
        if return_state:
            routed_sum, routed_state = sm100_swiglu_moe_forward_with_state(x, w13, w2, weights, ids)
        else:
            routed_sum = sm100_swiglu_moe_forward(x, w13, w2, weights, ids)
    finally:
        if shared_expert_stream is not None:
            # Join even when dispatch raises; no auxiliary work escapes this
            # invocation's stream contract, including during Graph capture.
            current.wait_stream(shared_expert_stream)
    if shared_expert_stream is None:
        gated_shared = shared_forward()
    else:
        # These outputs were allocated on the auxiliary stream and are consumed
        # on current. Track that consumption for eager allocator reuse as well.
        gated_shared.record_stream(current)
    if return_state:
        return routed_sum, gated_shared, logits, weights, ids, routed_state
    return routed_sum, gated_shared, logits, weights, ids


def qwen35_canonical_moe_parts(
    x, router_weight, w13, w2, shared_gate, shared_up, shared_down, scalar_gate,
    *, max_tokens: int = QWEN35_MOE_DEFAULT_MAX_TOKENS, shared_expert_stream: torch.cuda.Stream | None = None,
):
    return _qwen35_canonical_moe_parts_impl(
        x, router_weight, w13, w2, shared_gate, shared_up, shared_down, scalar_gate,
        max_tokens=max_tokens, shared_expert_stream=shared_expert_stream, return_state=False,
    )


def qwen35_canonical_moe_forward(
    x, router_weight, w13, w2, shared_gate, shared_up, shared_down, scalar_gate,
    *, max_tokens: int = QWEN35_MOE_DEFAULT_MAX_TOKENS, shared_expert_stream: torch.cuda.Stream | None = None,
):
    """Keep the training/saved-route ABI; rollout can expose the two summands."""
    routed, shared, logits, weights, ids = qwen35_canonical_moe_parts(
        x, router_weight, w13, w2, shared_gate, shared_up, shared_down, scalar_gate,
        max_tokens=max_tokens, shared_expert_stream=shared_expert_stream,
    )
    return routed + shared, logits, weights, ids


def qwen35_canonical_moe_forward_with_state(
    x, router_weight, w13, w2, shared_gate, shared_up, shared_down, scalar_gate,
    *, max_tokens: int = QWEN35_MOE_STRUCTURAL_MAX_TOKENS, shared_expert_stream: torch.cuda.Stream | None = None,
):
    """Run canonical Qwen3.5 MoE forward and return routed backward state."""
    routed, shared, logits, weights, ids, routed_state = _qwen35_canonical_moe_parts_impl(
        x, router_weight, w13, w2, shared_gate, shared_up, shared_down, scalar_gate,
        max_tokens=max_tokens, shared_expert_stream=shared_expert_stream, return_state=True,
    )
    return routed + shared, logits, weights, ids, routed_state
