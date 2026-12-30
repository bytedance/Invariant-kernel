# Copyright (c) 2026 ByteDance Ltd. and/or its affiliates
# SPDX-License-Identifier: MIT

"""Bounded-memory GLM-5.3 LM-head scoring using the unchanged 0-ULP providers.

Calls ``lm_head`` through its native FSDP2 module boundary so a separately
sharded head gathers its own Parameters before chunked scoring. On SM100/B200,
selected-only scoring routes through ``_chunked_output_base.run_fused_selected_head``
with ``deep_gemm.bf16_gemm_nt(..., compiled_dims="nk")`` (``V=154,880, H=6,144``),
optional sparse vocabulary masking, fused in-register FP32 temperature division,
and in-place online VJP backward with FP32 weight accumulation. Requested
entropy / ``sum(p^2)`` stay on that path, computed in the exp-sum pass, unless
``ScoringRequest.fused_aux_metrics`` is ``False``, which keeps the chunked route.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import torch

from .._chunked_output_base import (
    FusedSelectedHeadSpec,
    install_chunked_output_hooks,
    make_chunked_head_forward,
    score_hidden_rows_with_sm100_fastpath,
)
from .invariant_logprob import (
    GLM5_VOCAB_SIZE,
    _glm5_entropy_from_logits,
    _glm5_logprobs_from_logits,
)

GLM5_HEAD_HIDDEN_SIZE = 6144
GLM5_DEFAULT_OUTPUT_CHUNK_SIZE = 2048


@dataclass(frozen=True)
class ScoringRequest:
    """Per-valid-row GLM-5.3 scoring inputs with optional vocabulary mask.

    Accepts both masked VeRL rollout scoring (where tail logits beyond
    ``len(tokenizer)`` are masked to ``-inf``) and unmasked full-vocabulary
    scoring (``vocabulary_mask=None``).
    """

    indices: torch.Tensor
    labels: torch.Tensor
    temperatures: torch.Tensor | float | None = None
    calculate_entropy: bool = False
    calculate_sum_pi_squared: bool = False
    chunk_size: int = GLM5_DEFAULT_OUTPUT_CHUNK_SIZE
    vocabulary_mask: torch.Tensor | None = None
    temperature_is_one: bool | None = None
    fused_aux_metrics: bool = True


def _glm5_head_spec() -> FusedSelectedHeadSpec:
    from .modeling import (
        glm5_bf16_linear_into,
        glm5_head_sm100_linear_with_rowmax_into,
    )

    return FusedSelectedHeadSpec(
        vocab_size=GLM5_VOCAB_SIZE,
        hidden_size=GLM5_HEAD_HIDDEN_SIZE,
        error_prefix="GLM-5.3",
        max_contiguous_4=True,
        linear_into=glm5_bf16_linear_into,
        linear_with_rowmax_into=glm5_head_sm100_linear_with_rowmax_into,
    )


def score_hidden_rows(
    hidden: torch.Tensor,
    weight: torch.Tensor,
    request: Any,
    *,
    linear=None,
) -> dict[str, torch.Tensor]:
    return score_hidden_rows_with_sm100_fastpath(
        hidden,
        weight,
        request,
        vocab_size=GLM5_VOCAB_SIZE,
        hidden_size=GLM5_HEAD_HIDDEN_SIZE,
        error_prefix="GLM-5.3",
        spec_fn=_glm5_head_spec,
        default_linear=_head_linear,
        fastpath_linears=(_head_linear,),
        logprobs_fn=_glm5_logprobs_from_logits,
        entropy_fn=_glm5_entropy_from_logits,
        linear=linear,
        require_vocabulary_mask=None,
    )


def _head_linear(hidden_states: torch.Tensor, weight: torch.Tensor) -> torch.Tensor:
    """Project hidden states through the frozen 0-ULP GLM-5.3 BF16 linear provider."""
    from ..controlled_linear import controlled_linear
    from .modeling import glm5_bf16_linear_forward

    return controlled_linear(
        hidden_states,
        weight,
        glm5_bf16_linear_forward,
        allow_cpu_reference=not hidden_states.is_cuda,
    )


_head_forward = make_chunked_head_forward(
    module_name=__name__,
    scoring_kwarg="_glm5_scoring",
    dense_head_attr="_glm5_dense_head_forward",
    linear_fn=_head_linear,
)


def install_chunked_output(model: torch.nn.Module) -> None:
    """Install bounded-memory chunked LM-head scoring hooks on ``model``."""
    install_chunked_output_hooks(
        model,
        error_prefix="GLM-5.3",
        scoring_kwarg="_glm5_scoring",
        score_result_key="glm5_scores",
        installed_attr="_glm5_chunked_output_installed",
        dense_head_attr="_glm5_dense_head_forward",
        head_forward_fn=_head_forward,
    )


__all__ = [
    "GLM5_HEAD_HIDDEN_SIZE",
    "GLM5_VOCAB_SIZE",
    "ScoringRequest",
    "_head_linear",
    "install_chunked_output",
    "score_hidden_rows",
]
