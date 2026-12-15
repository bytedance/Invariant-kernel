# Copyright (c) 2026 ByteDance Ltd. and/or its affiliates
# SPDX-License-Identifier: MIT

"""Explicit opt-in to the extracted RMS backward; shared forward stays intact."""
from invariant_kernel.kernels.common.arch import is_sm100
from types import MethodType

import torch

from ._installation import modules_before_fsdp
from .invariant_rms_norm import (
    _InvariantRMSNorm,
    _invariant_rms_norm_forward,
    _is_target_text_rms_norm,
)


class _FusedBackwardRMSNorm(_InvariantRMSNorm):
    @staticmethod
    def backward(ctx, grad_output):
        # Unpack only once: non-reentrant checkpoint may provide one-shot hooks.
        hidden, saved_weight = ctx.saved_tensors
        from invariant_kernel.kernels.gemma4.rms_norm import gemma4_rms_norm_backward

        dx, dw = gemma4_rms_norm_backward(
            hidden, grad_output, saved_weight if ctx.has_weight else None, ctx.eps,
            needs_input_grad=ctx.needs_input_grad[0],
            needs_weight_grad=ctx.needs_input_grad[1],
        )
        return dx, dw, None, None


def _candidate_forward(self, hidden):
    weight = getattr(self, "weight", None) if getattr(self, "with_scale", True) else None
    eligible = (type(hidden) is torch.Tensor and hidden.is_cuda
                and hidden.dtype == torch.bfloat16 and hidden.ndim >= 1
                and hidden.shape[-1] in (256, 512, 2816)
                and is_sm100(hidden.device)
                and (weight is None or (type(weight) in (torch.Tensor, torch.nn.Parameter)
                     and weight.dtype in (torch.bfloat16, torch.float32)
                     and weight.device == hidden.device)))
    operation = _FusedBackwardRMSNorm if eligible else _InvariantRMSNorm
    return operation.apply(hidden, weight, float(getattr(self, "eps", 1e-6)),
                           self._gemma4_allow_reference_rms_norm)


def install_gemma4_rms_norm_backward(model: torch.nn.Module) -> dict[str, int]:
    """Opt in after invariant norms are installed, before FSDP wrapping.

    No default caller enables this candidate. Keep original Parameters, module
    hooks, forward arithmetic, and CPU reference backward. All targets are
    validated before any method is replaced.
    """
    modules_before_fsdp(model, "install Gemma RMS backward")
    targets = [module for name, module in model.named_modules()
               if _is_target_text_rms_norm(name, module)]
    pending = []
    for module in targets:
        method = getattr(module.forward, "__func__", None)
        if method is _candidate_forward:
            continue
        if (method is not _invariant_rms_norm_forward
                or not getattr(module, "_gemma4_invariant_rms_norm_installed", False)):
            raise RuntimeError("install invariant Gemma RMS norms before the fused backward candidate")
        pending.append(module)
    for module in pending:
        module.forward = MethodType(_candidate_forward, module)
    return {"installed": len(pending), "already_installed": len(targets) - len(pending)}


__all__ = ["install_gemma4_rms_norm_backward"]
