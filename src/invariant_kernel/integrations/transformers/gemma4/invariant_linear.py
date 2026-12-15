# Copyright (c) 2026 ByteDance Ltd. and/or its affiliates
# SPDX-License-Identifier: MIT

"""Training adapter for shared Gemma 4 invariant linear forwards.

The shared package owns the DeepGEMM forward ABI.  This module owns HF method
binding, persistent Parameter semantics, reshape rules, and mathematical
backward.  Q, K, V remain separate official-checkpoint Parameters and separate
device calls; this adapter never packs their state or activations.
"""

from __future__ import annotations

from types import MethodType
from typing import Any, Callable

import torch

GEMMA4_TARGET_O_PROJ_SHAPES = {
    (2816, 4096): "sliding_o",
    (2816, 8192): "global_o",
}
GEMMA4_TARGET_SPLIT_QKV_PROJ_SHAPES = {
    "q_proj": {
        (4096, 2816): "sliding_q",
        (8192, 2816): "global_q",
    },
    "k_proj": {
        (2048, 2816): "sliding_k",
        (1024, 2816): "global_k",
    },
    "v_proj": {
        (2048, 2816): "sliding_v",
    },
}

LinearCallable = Callable[[torch.Tensor, torch.Tensor], torch.Tensor]
StatusCallable = Callable[[], dict[str, str | bool | None]]


def _load_shared_linear_api() -> tuple[
    LinearCallable,
    LinearCallable,
    StatusCallable,
]:
    from invariant_kernel.kernels.gemma4.linear import (
        gemma4_26b_a4b_deepgemm_linear_forward,
        gemma4_26b_a4b_deepgemm_status,
        gemma4_26b_a4b_linear_reference,
    )
    return (
        gemma4_26b_a4b_deepgemm_linear_forward,
        gemma4_26b_a4b_linear_reference,
        gemma4_26b_a4b_deepgemm_status,
    )


class _InvariantLinear(torch.autograd.Function):
    """Opaque rollout-equivalent forward with standard linear dgrad/wgrad."""

    @staticmethod
    def forward(
        ctx: Any,
        hidden_states: torch.Tensor,
        weight: torch.Tensor,
        allow_reference_on_cpu: bool,
    ) -> torch.Tensor:
        shared_forward, reference, _ = _load_shared_linear_api()
        input_shape = hidden_states.shape
        input_2d = hidden_states.reshape(-1, input_shape[-1]).contiguous()
        # A future FSDP policy may keep an FP32 master Parameter.  Rollout's
        # forward contract is the checkpoint's BF16 byte representation.
        forward_weight = weight.to(
            device=hidden_states.device,
            dtype=hidden_states.dtype,
        ).contiguous()
        if hidden_states.is_cuda:
            output = shared_forward(input_2d, forward_weight)
        elif allow_reference_on_cpu:
            output = reference(input_2d, forward_weight)
        else:
            raise RuntimeError(
                "Gemma 4 invariant output projection requires B200/SM100 CUDA; "
                "the CPU reference is test-only"
            )

        ctx.save_for_backward(input_2d, weight)
        ctx.input_shape = input_shape
        return output.view(*input_shape[:-1], output.shape[-1])

    @staticmethod
    def backward(
        ctx: Any,
        grad_output: torch.Tensor,
    ) -> tuple[torch.Tensor | None, torch.Tensor | None, None]:
        input_2d, weight = ctx.saved_tensors
        grad_2d = grad_output.reshape(-1, grad_output.shape[-1]).contiguous()
        forward_weight = weight.to(
            device=input_2d.device,
            dtype=input_2d.dtype,
        ).contiguous()

        grad_input = grad_weight = None
        if ctx.needs_input_grad[0]:
            grad_input = torch.mm(grad_2d, forward_weight)
            grad_input = grad_input.view(ctx.input_shape)
        if ctx.needs_input_grad[1]:
            grad_weight = torch.mm(grad_2d.transpose(0, 1), input_2d)
            # Preserve the derivative of FP32-master -> BF16 materialization.
            grad_weight = grad_weight.to(input_2d.dtype).to(weight.dtype)
        return grad_input, grad_weight, None


def gemma4_controlled_linear(
    hidden_states: torch.Tensor,
    weight: torch.Tensor,
    *,
    allow_reference_on_cpu: bool = False,
) -> torch.Tensor:
    """Run a Gemma linear on the controlled DeepGEMM provider.

    Callers that previously used ``torch.nn.functional.linear`` route here so no
    Gemma linear depends on cuBLAS kernel selection. The CPU reference stays
    test-only and must be requested explicitly. The autograd wrapper is the one
    the three models share; only the device kernel below is Gemma's.
    """
    from ..controlled_linear import controlled_linear

    shared_forward, _, _ = _load_shared_linear_api()
    return controlled_linear(
        hidden_states,
        weight,
        shared_forward,
        allow_cpu_reference=allow_reference_on_cpu,
    )


def _invariant_projection_forward(
    self: torch.nn.Module,
    hidden_states: torch.Tensor,
) -> torch.Tensor:
    from .row_metadata import current_rows

    rows = current_rows()
    if rows is not None:
        hidden_states = rows.gather(hidden_states)
    output = _InvariantLinear.apply(
        hidden_states,
        self.weight,
        self._gemma4_allow_reference_linear,
    )
    return rows.scatter(output) if rows is not None else output


GEMMA4_TARGET_DENSE_MLP_SHAPES = {
    "gate_proj": {(2112, 2816): "dense_gate"},
    "up_proj": {(2112, 2816): "dense_up"},
    "down_proj": {(2816, 2112): "dense_down"},
}


def _controlled_dense_mlp_forward(
    self: torch.nn.Module,
    hidden_states: torch.Tensor,
) -> torch.Tensor:
    # Provider swap only: no row gathering here, so the computed rows and the
    # arithmetic stay exactly as the native forward had them.
    return gemma4_controlled_linear(
        hidden_states,
        self.weight,
        allow_reference_on_cpu=not hidden_states.is_cuda,
    )


def _is_target_dense_mlp(name: str, module: torch.nn.Module) -> bool:
    weight = getattr(module, "weight", None)
    if not isinstance(module, torch.nn.Linear) or module.bias is not None:
        return False
    if not isinstance(weight, torch.Tensor) or "vision_tower" in name:
        return False
    parts = name.split(".")
    if len(parts) < 2 or parts[-2] != "mlp":
        return False
    shapes = GEMMA4_TARGET_DENSE_MLP_SHAPES.get(parts[-1])
    return bool(shapes and tuple(weight.shape) in shapes)


def install_gemma4_controlled_dense_mlp(model: torch.nn.Module) -> dict[str, int]:
    """Move the dense MLP projections off ``torch.nn.functional.linear``.

    The rollout runs these shapes on the shared DeepGEMM provider. cuBLAS may
    choose a CTA-level split-K kernel, whose reduction order is not the one the
    rollout uses, so the Hugging Face path must not call it either. Backward
    keeps the standard linear dgrad/wgrad the operator graph already expects for
    an opaque forward.
    """
    installed = already = 0
    for name, module in model.named_modules():
        if not _is_target_dense_mlp(name, module):
            continue
        if getattr(module, "_gemma4_controlled_dense_mlp", False):
            already += 1
            continue
        module.forward = MethodType(_controlled_dense_mlp_forward, module)
        module._gemma4_controlled_dense_mlp = True
        installed += 1
    return {
        "installed_dense_mlp_projections": installed,
        "already_installed_dense_mlp_projections": already,
    }


def _is_target_o_proj(name: str, module: torch.nn.Module) -> bool:
    weight = getattr(module, "weight", None)
    return bool(
        name.endswith(".self_attn.o_proj")
        and isinstance(weight, torch.Tensor)
        and tuple(weight.shape) in GEMMA4_TARGET_O_PROJ_SHAPES
        and getattr(module, "bias", None) is None
    )


def _is_target_split_qkv_proj(name: str, module: torch.nn.Module) -> bool:
    projection_name = name.rsplit(".", 1)[-1]
    expected_shapes = GEMMA4_TARGET_SPLIT_QKV_PROJ_SHAPES.get(projection_name)
    weight = getattr(module, "weight", None)
    return bool(
        ".self_attn." in name
        and expected_shapes is not None
        and isinstance(weight, torch.Tensor)
        and tuple(weight.shape) in expected_shapes
        and getattr(module, "bias", None) is None
    )


def install_gemma4_invariant_split_qkv_projections(
    model: torch.nn.Module,
    *,
    strict: bool = False,
    allow_reference_on_cpu: bool = False,
) -> dict[str, int]:
    """Bind separate Q/K/V projections without replacing or packing state."""
    named_targets = [
        (name, module)
        for name, module in model.named_modules()
        if _is_target_split_qkv_proj(name, module)
    ]
    targets = [module for _, module in named_targets]
    target_counts = {
        projection: sum(name.endswith(f".{projection}") for name, _ in named_targets)
        for projection in ("q_proj", "k_proj", "v_proj")
    }
    if strict and target_counts != {"q_proj": 30, "k_proj": 30, "v_proj": 25}:
        raise RuntimeError(
            "Gemma 4 invariant split-QKV graph mismatch for the qualified "
            f"26B-A4B checkpoint: {target_counts}"
        )
    try:
        _, _, status_fn = _load_shared_linear_api()
    except ImportError as exc:
        if strict and targets:
            raise RuntimeError(
                "Gemma 4 invariant split QKV requires the bundled shared "
                "linear provider"
            ) from exc
        return {
            "installed_split_qkv_projections": 0,
            "already_installed_split_qkv_projections": 0,
            "target_split_qkv_projections": len(targets),
            "target_q_projections": target_counts["q_proj"],
            "target_k_projections": target_counts["k_proj"],
            "target_v_projections": target_counts["v_proj"],
            "shared_provider_available": 0,
            "deep_gemm_runtime_available": 0,
        }

    status = (
        status_fn()
        if targets
        else {"available": False, "version": None, "error": None}
    )
    runtime_available = int(bool(status["available"]))
    if strict and targets and not runtime_available and not allow_reference_on_cpu:
        raise RuntimeError(
            "Gemma 4 invariant split QKV requires the exact shared "
            f"DeepGEMM runtime: {status['error']}"
        )

    installed = already_installed = 0
    for module in targets:
        if getattr(module, "_gemma4_invariant_split_qkv_installed", False):
            already_installed += 1
            continue
        module.forward = MethodType(_invariant_projection_forward, module)
        module._gemma4_invariant_split_qkv_installed = True
        module._gemma4_allow_reference_linear = bool(allow_reference_on_cpu)
        module._gemma4_split_qkv_backend = "shared_deepgemm_2_6_1"
        installed += 1

    return {
        "installed_split_qkv_projections": installed,
        "already_installed_split_qkv_projections": already_installed,
        "target_split_qkv_projections": len(targets),
        "target_q_projections": target_counts["q_proj"],
        "target_k_projections": target_counts["k_proj"],
        "target_v_projections": target_counts["v_proj"],
        "shared_provider_available": 1,
        "deep_gemm_runtime_available": runtime_available,
    }


def install_gemma4_invariant_output_projections(
    model: torch.nn.Module,
    *,
    strict: bool = False,
    allow_reference_on_cpu: bool = False,
) -> dict[str, int]:
    """Bind target O-proj methods without replacing checkpoint Parameters."""
    targets = [
        module
        for name, module in model.named_modules()
        if _is_target_o_proj(name, module)
    ]
    try:
        _, _, status_fn = _load_shared_linear_api()
    except ImportError as exc:
        if strict and targets:
            raise RuntimeError(
                "Gemma 4 invariant training requires the bundled shared "
                "linear provider"
            ) from exc
        return {
            "installed_output_projections": 0,
            "already_installed_output_projections": 0,
            "target_output_projections": len(targets),
            "shared_provider_available": 0,
            "deep_gemm_runtime_available": 0,
        }

    status = (
        status_fn()
        if targets
        else {"available": False, "version": None, "error": None}
    )
    runtime_available = int(bool(status["available"]))
    if strict and targets and not runtime_available and not allow_reference_on_cpu:
        raise RuntimeError(
            "Gemma 4 invariant output projection requires the exact shared "
            f"DeepGEMM runtime: {status['error']}"
        )

    installed = already_installed = 0
    for module in targets:
        if getattr(module, "_gemma4_invariant_o_proj_installed", False):
            already_installed += 1
            continue
        module.forward = MethodType(_invariant_projection_forward, module)
        module._gemma4_invariant_o_proj_installed = True
        module._gemma4_allow_reference_linear = bool(allow_reference_on_cpu)
        module._gemma4_o_proj_backend = "shared_deepgemm_2_6_1"
        installed += 1

    return {
        "installed_output_projections": installed,
        "already_installed_output_projections": already_installed,
        "target_output_projections": len(targets),
        "shared_provider_available": 1,
        "deep_gemm_runtime_available": runtime_available,
    }


__all__ = [
    "GEMMA4_TARGET_O_PROJ_SHAPES",
    "GEMMA4_TARGET_DENSE_MLP_SHAPES",
    "gemma4_controlled_linear",
    "install_gemma4_controlled_dense_mlp",
    "GEMMA4_TARGET_SPLIT_QKV_PROJ_SHAPES",
    "install_gemma4_invariant_output_projections",
    "install_gemma4_invariant_split_qkv_projections",
]
