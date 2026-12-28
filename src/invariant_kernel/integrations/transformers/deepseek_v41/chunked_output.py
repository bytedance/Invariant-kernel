# Copyright (c) 2026 ByteDance Ltd. and/or its affiliates
# SPDX-License-Identifier: MIT

"""Bounded-memory DeepSeek-V4.1-Flash LM-head scoring (``V=129,280, H=5,120``).

Calls ``lm_head`` through its native FSDP2 module boundary so a separately
sharded head gathers its own Parameters before chunked scoring. On SM100/B200,
selected-only scoring routes through ``_chunked_output_base.run_fused_selected_head``
with ``deep_gemm.bf16_gemm_nt(..., compiled_dims="nk")`` (``V=129,280 = 1010*128``,
``H=5,120 = 40*128``, both natively 128-aligned with zero padding overhead),
optional sparse vocabulary masking, fused in-register FP32 temperature division,
and in-place online VJP backward with FP32 weight accumulation.
"""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass
from typing import Any

import torch

from .._chunked_output_base import (
    FusedSelectedHeadSpec,
    install_chunked_output_hooks,
    make_chunked_head_forward,
    score_hidden_rows_with_sm100_fastpath,
)
from .._invariant_logprob_base import (
    build_verl_logprob_adapter,
    selected_logprobs_sm100,
)

_ORIGINAL_LOGPROBS: Callable[..., torch.Tensor] | None = None
_ORIGINAL_ENTROPY: Callable[..., torch.Tensor] | None = None

DEEPSEEK_V41_VOCAB_SIZE: int = 129_280
DEEPSEEK_V41_HEAD_HIDDEN_SIZE: int = 5_120
DEEPSEEK_V41_DEFAULT_OUTPUT_CHUNK_SIZE: int = 2_048


def deepseek_v41_selected_logprobs(
    logits: torch.Tensor,
    token_ids: torch.Tensor,
) -> torch.Tensor:
    """Return one FP32 selected-token log-probability per DeepSeek-V4.1 logits row.

    Matches the frozen 1024-column ``max_contiguous(..., 4)`` reduction tree
    and sequential tile accumulation order on SM100 (``0-ULP`` with vLLM
    rollout for ``V=129,280``).
    """
    return selected_logprobs_sm100(
        logits,
        token_ids,
        vocab_size=DEEPSEEK_V41_VOCAB_SIZE,
        error_prefix="DeepSeek-V4.1",
        max_contiguous_4=True,
        scalar_topk=True,
    )


def _load_deepseek_v41_provider():
    return deepseek_v41_selected_logprobs


(
    _InvariantSelectedLogprobs,
    _deepseek_v41_logprobs_from_logits,
    _deepseek_v41_entropy_from_logits,
    install_deepseek_v41_invariant_logprobs,
) = build_verl_logprob_adapter(
    module_name=__name__,
    model_slug="deepseek_v41",
    vocab_size=DEEPSEEK_V41_VOCAB_SIZE,
    provider_loader=_load_deepseek_v41_provider,
    strict_error=(
        "DeepSeek-V4.1 invariant training requires the shared selected-logprob provider and VeRL"
    ),
    include_entropy=True,
    installer_doc="Install DeepSeek-V4.1 selected-logprob hooks before VeRL engines bind globals.",
)


@dataclass(frozen=True)
class ScoringRequest:
    """Per-valid-row DeepSeek-V4.1 scoring inputs with optional vocabulary mask."""

    indices: torch.Tensor
    labels: torch.Tensor
    temperatures: torch.Tensor | float | None = None
    calculate_entropy: bool = False
    calculate_sum_pi_squared: bool = False
    chunk_size: int = DEEPSEEK_V41_DEFAULT_OUTPUT_CHUNK_SIZE
    vocabulary_mask: torch.Tensor | None = None
    temperature_is_one: bool | None = None
    fused_aux_metrics: bool = True


def _deepseek_v41_head_spec() -> FusedSelectedHeadSpec:
    from .modeling import deepseek_v41_bf16_linear_into

    return FusedSelectedHeadSpec(
        vocab_size=DEEPSEEK_V41_VOCAB_SIZE,
        hidden_size=DEEPSEEK_V41_HEAD_HIDDEN_SIZE,
        error_prefix="DeepSeek-V4.1",
        max_contiguous_4=True,
        linear_into=deepseek_v41_bf16_linear_into,
    )


def _head_linear(hidden_states: torch.Tensor, weight: torch.Tensor) -> torch.Tensor:
    """Project hidden states through the frozen 0-ULP DeepSeek-V4.1 BF16 linear provider."""
    from ..controlled_linear import controlled_linear
    from .modeling import deepseek_v41_bf16_linear_forward

    return controlled_linear(
        hidden_states,
        weight,
        deepseek_v41_bf16_linear_forward,
        allow_cpu_reference=not hidden_states.is_cuda,
    )


def _safe_logprobs_from_logits(logits: torch.Tensor, labels: torch.Tensor) -> torch.Tensor:
    """Route ``V=129280`` through SM100 selected logprobs; fall back cleanly when VeRL is unpatched."""
    if _ORIGINAL_LOGPROBS is not None or (logits.is_cuda and logits.shape[-1] == DEEPSEEK_V41_VOCAB_SIZE):
        return _deepseek_v41_logprobs_from_logits(logits, labels)
    return (
        torch.nn.functional.log_softmax(logits.float(), dim=-1)
        .gather(-1, labels.to(dtype=torch.long).unsqueeze(-1))
        .squeeze(-1)
    )


def _safe_entropy_from_logits(logits: torch.Tensor) -> torch.Tensor:
    """Compute exact FP32 per-row entropy cleanly even when VeRL is not installed/patched."""
    if _ORIGINAL_ENTROPY is not None:
        return _deepseek_v41_entropy_from_logits(logits)
    log_p = torch.nn.functional.log_softmax(logits.float(), dim=-1)
    return -(log_p.exp() * log_p).sum(dim=-1)


def score_hidden_rows(
    hidden: torch.Tensor,
    weight: torch.Tensor,
    request: Any,
    *,
    linear=None,
) -> dict[str, torch.Tensor]:
    """Score selected rows of ``hidden`` against ``weight`` without full ``[B, T, V]`` logits."""
    return score_hidden_rows_with_sm100_fastpath(
        hidden,
        weight,
        request,
        vocab_size=DEEPSEEK_V41_VOCAB_SIZE,
        hidden_size=DEEPSEEK_V41_HEAD_HIDDEN_SIZE,
        error_prefix="DeepSeek-V4.1",
        spec_fn=_deepseek_v41_head_spec,
        default_linear=_head_linear,
        fastpath_linears=(_head_linear,),
        logprobs_fn=_safe_logprobs_from_logits,
        entropy_fn=_safe_entropy_from_logits,
        linear=linear,
        require_vocabulary_mask=None,
    )


_head_forward = make_chunked_head_forward(
    module_name=__name__,
    scoring_kwarg="_deepseek_v41_scoring",
    dense_head_attr="_deepseek_v41_dense_head_forward",
    linear_fn=_head_linear,
)


def install_chunked_output(model: torch.nn.Module) -> None:
    """Install bounded-memory chunked LM-head scoring hooks on ``model``."""
    install_chunked_output_hooks(
        model,
        error_prefix="DeepSeek-V4.1",
        scoring_kwarg="_deepseek_v41_scoring",
        score_result_key="deepseek_v41_scores",
        installed_attr="_deepseek_v41_chunked_output_installed",
        dense_head_attr="_deepseek_v41_dense_head_forward",
        head_forward_fn=_head_forward,
    )


__all__ = [
    "DEEPSEEK_V41_DEFAULT_OUTPUT_CHUNK_SIZE",
    "DEEPSEEK_V41_HEAD_HIDDEN_SIZE",
    "DEEPSEEK_V41_VOCAB_SIZE",
    "ScoringRequest",
    "_deepseek_v41_entropy_from_logits",
    "_deepseek_v41_logprobs_from_logits",
    "_head_linear",
    "deepseek_v41_selected_logprobs",
    "install_chunked_output",
    "install_deepseek_v41_invariant_logprobs",
    "score_hidden_rows",
]
