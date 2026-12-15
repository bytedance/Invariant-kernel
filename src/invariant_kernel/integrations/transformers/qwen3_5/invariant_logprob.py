# Copyright (c) 2026 ByteDance Ltd. and/or its affiliates
# SPDX-License-Identifier: MIT

"""VeRL selected-logprob adapter for Qwen3.5 rollout arithmetic."""

from __future__ import annotations

from collections.abc import Callable

import torch

from .._invariant_logprob_base import build_verl_logprob_adapter

_ORIGINAL_LOGPROBS: Callable[..., torch.Tensor] | None = None
_ORIGINAL_ENTROPY: Callable[..., torch.Tensor] | None = None
_QWEN35_VOCAB_SIZE = 248_320


def _load_qwen35_provider():
    from invariant_kernel.kernels.qwen35.log_softmax import qwen35_selected_logprobs

    return qwen35_selected_logprobs


(
    _InvariantSelectedLogprobs,
    _qwen35_logprobs_from_logits,
    _qwen35_entropy_from_logits,
    install_qwen35_invariant_logprobs,
) = build_verl_logprob_adapter(
    module_name=__name__,
    model_slug="qwen35",
    vocab_size=_QWEN35_VOCAB_SIZE,
    provider_loader=_load_qwen35_provider,
    strict_error=(
        "Qwen3.5 invariant training requires the shared selected-logprob provider and VeRL"
    ),
    include_entropy=True,
    installer_doc="Install before actor/reference engines bind their module globals.",
)

__all__ = ["install_qwen35_invariant_logprobs"]
