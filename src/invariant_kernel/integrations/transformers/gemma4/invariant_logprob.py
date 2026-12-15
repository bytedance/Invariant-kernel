# Copyright (c) 2026 ByteDance Ltd. and/or its affiliates
# SPDX-License-Identifier: MIT

"""VeRL selected-logprob adapter for the shared rollout reduction DAG."""

from __future__ import annotations

from collections.abc import Callable

import torch

from .._invariant_logprob_base import (
    build_verl_logprob_adapter,
    make_full_log_softmax_selected_autograd,
)

_ORIGINAL_LOGPROBS: Callable[..., torch.Tensor] | None = None
_GEMMA4_VOCAB_SIZE = 262_144
# `<|image|>` and `<|video|>`. The rollout's selected log-probabilities behave as
# if these two entries carry no mass, so including them here makes the HF
# denominator the heavier one.
_GEMMA4_SUPPRESSED_TOKEN_IDS = (258880, 258884)


def _load_shared_log_softmax() -> Callable[..., torch.Tensor]:
    from invariant_kernel.kernels.gemma4.head.log_softmax import gemma4_log_softmax

    return gemma4_log_softmax


_InvariantSelectedLogprobs, _gemma4_logprobs_from_logits, _, install_gemma4_invariant_logprobs = (
    build_verl_logprob_adapter(
        module_name=__name__,
        model_slug="gemma4",
        vocab_size=_GEMMA4_VOCAB_SIZE,
        provider_loader=_load_shared_log_softmax,
        strict_error="Gemma 4 invariant training requires shared log-softmax and VeRL",
        include_entropy=False,
        autograd_cls=make_full_log_softmax_selected_autograd(
            module_name=__name__,
            provider_attr="_load_shared_log_softmax",
            suppress_token_ids=_GEMMA4_SUPPRESSED_TOKEN_IDS,
        ),
    )
)

__all__ = ["install_gemma4_invariant_logprobs"]
