# Copyright (c) 2026 ByteDance Ltd. and/or its affiliates
# SPDX-License-Identifier: MIT

"""Training adapter for the shared Gemma 4 invariant RMSNorm forward."""

from __future__ import annotations
from invariant_kernel.kernels.common.arch import is_sm100

from types import MethodType
from typing import Any, Callable

import torch

GEMMA4_TARGET_RMS_NORM_WIDTHS = (256, 512, 2816)

RmsNormCallable = Callable[
    [torch.Tensor, torch.Tensor | None, float],
    torch.Tensor,
]


def _load_shared_rms_norm_api() -> tuple[RmsNormCallable, RmsNormCallable]:
    from invariant_kernel.kernels.gemma4.rms_norm import (
        gemma4_26b_a4b_rms_norm_forward,
        gemma4_26b_a4b_rms_norm_reference,
    )
    return gemma4_26b_a4b_rms_norm_forward, gemma4_26b_a4b_rms_norm_reference


def _load_shared_rms_norm_math_backward() -> Callable[..., tuple[torch.Tensor | None, torch.Tensor | None]]:
    from invariant_kernel.kernels.gemma4.rms_norm import (
        gemma4_26b_a4b_rms_norm_math_backward,
    )
    return gemma4_26b_a4b_rms_norm_math_backward


def _reference_rms_norm_backward(
    hidden_states: torch.Tensor,
    grad_output: torch.Tensor,
    weight: torch.Tensor | None,
    eps: float,
    *,
    needs_input_grad: bool,
    needs_weight_grad: bool,
) -> tuple[torch.Tensor | None, torch.Tensor | None]:
    """PyTorch FP32 mathematical RMSNorm backward with BF16 master-cast boundary."""
    x = hidden_states.float()
    grad = grad_output.float()
    inv_rms = torch.pow(x.pow(2).mean(-1, keepdim=True) + eps, -0.5)

    has_weight = weight is not None
    grad_input = grad_weight = None
    if has_weight:
        forward_weight = weight.to(hidden_states.dtype).float()
        grad_normed = grad * forward_weight
    else:
        grad_normed = grad

    if needs_input_grad:
        projection = (grad_normed * x).mean(-1, keepdim=True)
        grad_input = inv_rms * (
            grad_normed - x * inv_rms.square() * projection
        )
        grad_input = grad_input.to(hidden_states.dtype)

    if has_weight and needs_weight_grad:
        normalized = x * inv_rms
        grad_weight = (grad * normalized).reshape(-1, x.shape[-1]).sum(0)
        # Match the derivative of the FP32-master -> BF16 forward
        # materialization: autograd rounds the accumulated gradient at the
        # BF16 cast boundary before returning it to the master Parameter.
        grad_weight = grad_weight.to(hidden_states.dtype).to(weight.dtype)

    return grad_input, grad_weight


class _InvariantRMSNorm(torch.autograd.Function):
    """Shared rollout-equivalent forward with a mathematical RMSNorm backward."""

    @staticmethod
    def forward(
        ctx: Any,
        hidden_states: torch.Tensor,
        weight: torch.Tensor | None,
        eps: float,
        allow_reference_on_cpu: bool,
    ) -> torch.Tensor:
        shared_forward, reference = _load_shared_rms_norm_api()
        # FSDP may retain an FP32 master Parameter.  The materialized forward
        # weight must match rollout BF16 bytes; backward below returns a grad in
        # the master Parameter's dtype.
        forward_weight = (
            weight.to(device=hidden_states.device, dtype=hidden_states.dtype)
            if weight is not None
            else None
        )
        if hidden_states.is_cuda:
            output = shared_forward(hidden_states, forward_weight, eps)
        elif allow_reference_on_cpu:
            output = reference(hidden_states, forward_weight, eps)
        else:
            raise RuntimeError(
                "Gemma 4 invariant RMSNorm requires B200/SM100 CUDA; "
                "the CPU reference is test-only"
            )

        saved_weight = (
            weight
            if weight is not None
            else torch.empty(0, device=hidden_states.device, dtype=hidden_states.dtype)
        )
        ctx.save_for_backward(hidden_states, saved_weight)
        ctx.has_weight = weight is not None
        ctx.eps = float(eps)
        return output

    @staticmethod
    def backward(
        ctx: Any,
        grad_output: torch.Tensor,
    ) -> tuple[torch.Tensor | None, torch.Tensor | None, None, None]:
        hidden_states, weight = ctx.saved_tensors
        has_weight = bool(ctx.has_weight)
        need_dx = bool(ctx.needs_input_grad[0])
        need_dw = has_weight and bool(ctx.needs_input_grad[1])
        if not need_dx and not need_dw:
            return None, None, None, None

        effective_weight = weight if has_weight else None
        if (
            hidden_states.is_cuda
            and grad_output.is_cuda
            and hidden_states.dtype is torch.bfloat16
            and grad_output.dtype is torch.bfloat16
            and grad_output.shape == hidden_states.shape
            and grad_output.device == hidden_states.device
            and hidden_states.ndim >= 1
            and hidden_states.shape[-1] in GEMMA4_TARGET_RMS_NORM_WIDTHS
            and (
                effective_weight is None
                or (
                    effective_weight.device == hidden_states.device
                    and effective_weight.shape == (hidden_states.shape[-1],)
                    and effective_weight.dtype in (torch.bfloat16, torch.float32)
                )
            )
            and is_sm100(hidden_states.device)
        ):
            math_backward = _load_shared_rms_norm_math_backward()
            grad_input, grad_weight = math_backward(
                hidden_states,
                grad_output,
                effective_weight,
                ctx.eps,
                needs_input_grad=need_dx,
                needs_weight_grad=need_dw,
            )
            return grad_input, grad_weight, None, None

        grad_input, grad_weight = _reference_rms_norm_backward(
            hidden_states,
            grad_output,
            effective_weight,
            ctx.eps,
            needs_input_grad=need_dx,
            needs_weight_grad=need_dw,
        )
        return grad_input, grad_weight, None, None


def _invariant_rms_norm_forward(
    self: torch.nn.Module,
    hidden_states: torch.Tensor,
) -> torch.Tensor:
    weight = getattr(self, "weight", None) if getattr(self, "with_scale", True) else None
    eps = getattr(self, "eps", None)
    if eps is None:
        eps = getattr(self, "variance_epsilon", 1e-6)
    return _InvariantRMSNorm.apply(
        hidden_states,
        weight,
        float(eps),
        self._gemma4_allow_reference_rms_norm,
    )


def _is_target_text_rms_norm(name: str, module: torch.nn.Module) -> bool:
    if module.__class__.__name__ != "Gemma4RMSNorm":
        return False
    # The target multimodal wrapper exposes text norms below language_model.
    # A root module is accepted for isolated operator tests.
    if name and "language_model" not in name.split("."):
        return False
    weight = getattr(module, "weight", None)
    return weight is None or weight.numel() in GEMMA4_TARGET_RMS_NORM_WIDTHS


def install_gemma4_invariant_rms_norms(
    model: torch.nn.Module,
    *,
    strict: bool = False,
    allow_reference_on_cpu: bool = False,
) -> dict[str, int]:
    """Bind text RMSNorm methods before FSDP without replacing Parameters."""
    targets = [
        module
        for name, module in model.named_modules()
        if _is_target_text_rms_norm(name, module)
    ]
    try:
        _load_shared_rms_norm_api()
    except ImportError as exc:
        if strict and targets:
            raise RuntimeError(
                "Gemma 4 invariant training requires the bundled shared "
                "RMSNorm provider"
            ) from exc
        return {
            "installed_rms_norms": 0,
            "already_installed_rms_norms": 0,
            "target_rms_norms": len(targets),
            "shared_provider_available": 0,
        }

    installed = already_installed = 0
    for module in targets:
        if getattr(module, "_gemma4_invariant_rms_norm_installed", False):
            already_installed += 1
            continue
        module.forward = MethodType(_invariant_rms_norm_forward, module)
        module._gemma4_invariant_rms_norm_installed = True
        module._gemma4_allow_reference_rms_norm = bool(allow_reference_on_cpu)
        module._gemma4_rms_norm_backend = "shared_fixed_block_1024"
        installed += 1

    return {
        "installed_rms_norms": installed,
        "already_installed_rms_norms": already_installed,
        "target_rms_norms": len(targets),
        "shared_provider_available": 1,
    }


__all__ = [
    "GEMMA4_TARGET_RMS_NORM_WIDTHS",
    "install_gemma4_invariant_rms_norms",
]
