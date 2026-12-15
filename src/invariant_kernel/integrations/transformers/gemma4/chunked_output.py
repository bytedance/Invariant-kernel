# Copyright (c) 2026 ByteDance Ltd. and/or its affiliates
# SPDX-License-Identifier: MIT

"""Score valid Gemma rows in bounded vocabulary blocks through the native head.

Adapted from the Qwen3.5 HF/FSDP organization. Gemma retains its tied head,
full vocabulary, native softcap and the existing selected-logprob provider.
This chunks output rows, not attention inputs or sequence positions.
"""
from __future__ import annotations

import torch

from .._chunked_output_base import (
    ScoringRequestBase as ScoringRequest,
    entropy_from_logits,
    install_chunked_output_hooks,
    make_chunked_head_forward,
    score_chunked_lm_head_rows,
)
from .invariant_logprob import _gemma4_logprobs_from_logits


def score_hidden_rows(hidden, weight, request, *, softcap=None, linear=None):
    # Preserve HF's BF16 divide -> tanh -> multiply (Gemma IT does not suppress
    # vision-token IDs) and vLLM Sampler's FP32 temperature division.
    return score_chunked_lm_head_rows(
        hidden,
        weight,
        request,
        linear=_head_linear if linear is None else linear,
        logprobs_fn=_gemma4_logprobs_from_logits,
        entropy_fn=entropy_from_logits,
        error_prefix="Gemma",
        softcap=softcap,
        reject_empty_in_metadata=True,
    )


def _head_linear(hidden_states: torch.Tensor, weight: torch.Tensor) -> torch.Tensor:
    from .invariant_linear import gemma4_controlled_linear

    # The tied head must not reach cuBLAS: its kernel selection depends on the
    # batch height, which differs between rollout decode and this scoring path.
    return gemma4_controlled_linear(
        hidden_states, weight, allow_reference_on_cpu=not hidden_states.is_cuda
    )


_head_forward = make_chunked_head_forward(
    module_name=__name__,
    scoring_kwarg="_gemma4_scoring",
    dense_head_attr="_gemma4_dense_head_forward",
    linear_fn=_head_linear,
    softcap_attr="_gemma4_output_softcap",
)


def _validate_gemma4_head(head: torch.nn.Module) -> None:
    if (
        type(head) is not torch.nn.Linear
        or head.bias is not None
        or getattr(head.forward, "__func__", None) is not torch.nn.Linear.forward
    ):
        raise RuntimeError(
            "Gemma chunked scoring requires the original bias-free HF Linear head before FSDP"
        )


def _setup_gemma4_head(model: torch.nn.Module, head: torch.nn.Module) -> None:
    head._gemma4_output_softcap = model.config.get_text_config().final_logit_softcapping


def install_chunked_output(model):
    # Invoke the real module hook even for a tied head owned by root FSDP.
    install_chunked_output_hooks(
        model,
        error_prefix="Gemma",
        scoring_kwarg="_gemma4_scoring",
        score_result_key="gemma4_scores",
        installed_attr="_gemma4_chunked_output_installed",
        dense_head_attr="_gemma4_dense_head_forward",
        head_forward_fn=_head_forward,
        validate_head_fn=_validate_gemma4_head,
        setup_head_fn=_setup_gemma4_head,
        pop_extra_kwargs=("num_items_in_batch",),
        check_installed_first=True,
    )
