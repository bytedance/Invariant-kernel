# Copyright (c) 2026 ByteDance Ltd. and/or its affiliates
# SPDX-License-Identifier: MIT

"""VeRL selected-logprob adapter for the Qwen3.8 vLLM-DAG F forward."""

from __future__ import annotations

from collections.abc import Callable

import torch

from .._invariant_logprob_base import build_verl_logprob_adapter

_ORIGINAL_LOGPROBS: Callable[..., torch.Tensor] | None = None
_QWEN38_VOCAB_SIZE = 248_320


def _load_qwen38_provider():
    from invariant_kernel.kernels.qwen38.log_softmax import qwen38_selected_logprobs

    return qwen38_selected_logprobs


(
    _InvariantSelectedLogprobs,
    _qwen38_logprobs_from_logits,
    _,
    install_qwen38_invariant_logprobs,
) = build_verl_logprob_adapter(
    module_name=__name__,
    model_slug="qwen38",
    vocab_size=_QWEN38_VOCAB_SIZE,
    provider_loader=_load_qwen38_provider,
    strict_error=(
        "Qwen3.8 invariant training requires the vLLM-DAG selected-logprob provider and VeRL"
    ),
    include_entropy=False,
    installer_doc="Install the Qwen3.8 scorer before actor/reference callables are bound.",
)

__all__ = ["install_qwen38_invariant_logprobs"]
