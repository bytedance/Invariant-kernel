# Copyright (c) 2026 ByteDance Ltd. and/or its affiliates
# SPDX-License-Identifier: MIT

"""VeRL selected-logprob adapter for Inkling-2 (``V=200,058``, FP32 ``softcap=30.0``)."""

from __future__ import annotations

from collections.abc import Callable

import torch

from invariant_kernel.kernels.common.logprob.sm100_selected import (
    apply_sm100_fp32_softcap,
    launch_sm100_selected_logprobs,
)

from .._invariant_logprob_base import (
    build_verl_logprob_adapter,
    load_selected_logprob_logits_vjp_fast,
    selected_logprobs_sm100,
)

_ORIGINAL_LOGPROBS: Callable[..., torch.Tensor] | None = None
_ORIGINAL_ENTROPY: Callable[..., torch.Tensor] | None = None
INKLING2_VOCAB_SIZE: int = 200_058
INKLING2_FINAL_LOGIT_SOFTCAP: float = 30.0


class _Inkling2Fp32SoftcapFn(torch.autograd.Function):
    """0-ULP FP32 softcap forward (PTX ``tanh.approx.f32``) with exact analytic backward."""

    @staticmethod
    def forward(ctx, logits: torch.Tensor, cap: float) -> torch.Tensor:
        out = apply_sm100_fp32_softcap(logits, cap)
        if ctx.needs_input_grad[0]:
            ctx.cap = cap
            ctx.save_for_backward(out)
        return out

    @staticmethod
    def backward(ctx, grad_output: torch.Tensor):
        if not ctx.needs_input_grad[0]:
            return None, None
        (y,) = ctx.saved_tensors
        t = y / ctx.cap
        return grad_output.to(torch.float32) * (1.0 - t * t), None


def apply_inkling2_logit_softcap_fp32(
    logits: torch.Tensor,
    softcap: float | None = INKLING2_FINAL_LOGIT_SOFTCAP,
) -> torch.Tensor:
    """Apply Inkling-2's exact FP32 ``softcap * tanh(z / softcap)`` via ``apply_sm100_fp32_softcap``.

    Uses the single shared PTX ``tanh.approx.f32`` kernel across vLLM rollout and
    HF/VeOmni training (``0-ULP`` match) with exact analytic autograd backward.
    """
    z = logits if logits.dtype is torch.float32 else logits.to(torch.float32)
    if softcap is None or float(softcap) <= 0.0:
        return z
    cap = float(softcap)
    if z.requires_grad and torch.is_grad_enabled():
        return _Inkling2Fp32SoftcapFn.apply(z, cap)
    return apply_sm100_fp32_softcap(z, cap)


def inkling2_selected_logprobs(
    logits: torch.Tensor,
    token_ids: torch.Tensor,
    *,
    softcap: float | None = None,
) -> torch.Tensor:
    """Return one FP32 selected-token log-probability per Inkling-2 logits row.

    Matches the frozen 1024-column ``max_contiguous(..., 4)`` reduction tree
    (``196 = 49 * 4 = 28 * 7`` tiles for ``V = 200,058``) and sequential tile
    accumulation order on SM100 (``0-ULP`` with vLLM rollout).

    When ``softcap`` is provided, applies FP32 ``softcap * tanh(z / softcap)``
    via ``sm100_selected`` (if supported by the loaded kernel) or exact FP32
    pre-transform before the selected-logprob reduction.
    """
    if not logits.is_cuda:
        z = apply_inkling2_logit_softcap_fp32(logits, softcap)
        log_z = torch.logsumexp(z, dim=-1)
        selected = z.gather(-1, token_ids.to(device=z.device, dtype=torch.long).unsqueeze(-1)).squeeze(-1)
        return selected - log_z

    if softcap is not None and float(softcap) > 0.0:
        if (
            logits.ndim >= 2
            and int(logits.shape[-1]) == INKLING2_VOCAB_SIZE
            and logits.dtype in (torch.bfloat16, torch.float32)
            and not (torch.is_grad_enabled() and logits.requires_grad)
            and tuple(token_ids.shape) == tuple(logits.shape[:-1])
        ):
            orig_shape = logits.shape[:-1]
            logits_2d = logits.reshape(-1, INKLING2_VOCAB_SIZE)
            if logits_2d.stride(1) != 1:
                logits_2d = logits_2d.contiguous()
            ids_1d = token_ids.reshape(-1).to(device=logits.device, dtype=torch.int64).contiguous()
            out = torch.empty((int(logits_2d.shape[0]),), device=logits.device, dtype=torch.float32)
            launch_sm100_selected_logprobs(
                logits_2d,
                ids_1d,
                out,
                num_token_ids=1,
                max_contiguous_4=True,
                scalar_topk=True,
                softcap=float(softcap),
            )
            return out.view(orig_shape)
        logits = apply_inkling2_logit_softcap_fp32(logits, softcap)

    return selected_logprobs_sm100(
        logits,
        token_ids,
        vocab_size=INKLING2_VOCAB_SIZE,
        error_prefix="Inkling-2",
        max_contiguous_4=True,
        scalar_topk=True,
    )


def _load_inkling2_provider():
    return inkling2_selected_logprobs


(
    _InvariantSelectedLogprobs,
    _inkling2_logprobs_from_logits,
    _inkling2_entropy_from_logits,
    install_inkling2_invariant_logprobs,
) = build_verl_logprob_adapter(
    module_name=__name__,
    model_slug="inkling2",
    vocab_size=INKLING2_VOCAB_SIZE,
    provider_loader=_load_inkling2_provider,
    strict_error=(
        "Inkling-2 invariant training requires the shared selected-logprob provider and VeRL"
    ),
    include_entropy=True,
    logits_vjp_loader=load_selected_logprob_logits_vjp_fast,
    installer_doc="Install Inkling-2 selected-logprob hooks before VeRL engines bind globals.",
)

__all__ = [
    "INKLING2_FINAL_LOGIT_SOFTCAP",
    "INKLING2_VOCAB_SIZE",
    "_inkling2_entropy_from_logits",
    "_inkling2_logprobs_from_logits",
    "apply_inkling2_logit_softcap_fp32",
    "inkling2_selected_logprobs",
    "install_inkling2_invariant_logprobs",
]
