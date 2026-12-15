# Copyright (c) 2026 ByteDance Ltd. and/or its affiliates
# SPDX-License-Identifier: MIT

"""VeRL selected-logprob adapter for GLM-5.3 (``V=154,880``) rollout arithmetic."""

from __future__ import annotations

from collections.abc import Callable

import torch

from .._invariant_logprob_base import (
    build_verl_logprob_adapter,
    selected_logprobs_sm100,
)

_ORIGINAL_LOGPROBS: Callable[..., torch.Tensor] | None = None
_ORIGINAL_ENTROPY: Callable[..., torch.Tensor] | None = None
GLM5_VOCAB_SIZE = 154_880


def glm5_selected_logprobs(
    logits: torch.Tensor,
    token_ids: torch.Tensor,
) -> torch.Tensor:
    """Return one FP32 selected-token log-probability per GLM-5.3 logits row.

    Matches the frozen 1024-column ``max_contiguous(..., 4)`` reduction tree
    and sequential tile accumulation order on SM100 (``0-ULP`` with vLLM
    rollout).
    """
    return selected_logprobs_sm100(
        logits,
        token_ids,
        vocab_size=GLM5_VOCAB_SIZE,
        error_prefix="GLM-5.3",
        max_contiguous_4=True,
        scalar_topk=True,
    )


def _load_glm5_provider():
    return glm5_selected_logprobs


(
    _InvariantSelectedLogprobs,
    _glm5_logprobs_from_logits,
    _glm5_entropy_from_logits,
    install_glm5_invariant_logprobs,
) = build_verl_logprob_adapter(
    module_name=__name__,
    model_slug="glm5",
    vocab_size=GLM5_VOCAB_SIZE,
    provider_loader=_load_glm5_provider,
    strict_error=(
        "GLM-5.3 invariant training requires the shared selected-logprob provider and VeRL"
    ),
    include_entropy=True,
    installer_doc="Install GLM-5.3 selected-logprob hooks before VeRL engines bind globals.",
)

__all__ = [
    "GLM5_VOCAB_SIZE",
    "_glm5_entropy_from_logits",
    "_glm5_logprobs_from_logits",
    "glm5_selected_logprobs",
    "install_glm5_invariant_logprobs",
]
