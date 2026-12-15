# Copyright (c) 2026 ByteDance Ltd. and/or its affiliates
# SPDX-License-Identifier: MIT

"""Qwen3.8 F selected-logprob reduction matched to vLLM V2 sampling."""

from __future__ import annotations

import torch

from ..common.logprob.dispatch import sm100_token_logprobs
from ..common.logprob.sm100_selected import (
    DEFAULT_SPLIT_MAX_ROWS,
    QWEN_LOGPROB_BLOCK_SIZE,
    QWEN_VOCAB_SIZE,
    _sm100_selected_logprob_kernel as _qwen38_selected_logprob_kernel,
)

QWEN38_VOCAB_SIZE = QWEN_VOCAB_SIZE
QWEN38_LOGPROB_BLOCK_SIZE = QWEN_LOGPROB_BLOCK_SIZE

_QWEN38_FORWARD_ONLY_ERROR = (
    "Qwen3.8 direct selected-logprob kernel is forward-only; use the "
    "HF/VeRL autograd adapter when gradients are required"
)


def qwen38_token_logprobs(
    logits: torch.Tensor,
    token_ids: torch.Tensor,
    *,
    output: torch.Tensor | None = None,
    split_max_rows: int = DEFAULT_SPLIT_MAX_ROWS,
) -> torch.Tensor:
    """Score selected IDs with vLLM's full-vocabulary reduction DAG."""
    return sm100_token_logprobs(
        logits,
        token_ids,
        vocab_size=QWEN38_VOCAB_SIZE,
        error_prefix="Qwen3.8",
        max_contiguous_4=False,
        scalar_topk=False,
        output=output,
        split_max_rows=split_max_rows,
        require_bf16_or_fp32=True,
        forward_only_error=_QWEN38_FORWARD_ONLY_ERROR,
    )


def qwen38_selected_logprobs(
    logits: torch.Tensor,
    token_ids: torch.Tensor,
) -> torch.Tensor:
    """Return one vLLM-DAG FP32 selected log-probability per logits row."""
    if logits.ndim < 2 or tuple(token_ids.shape) != tuple(logits.shape[:-1]):
        raise ValueError(
            "Qwen3.8 selected token IDs must match every leading logits dimension"
        )
    logits_2d = logits.reshape(-1, logits.shape[-1])
    ids_2d = token_ids.reshape(-1, 1)
    selected = qwen38_token_logprobs(logits_2d, ids_2d)
    return selected[:, 0].view(token_ids.shape)


__all__ = [
    "QWEN38_LOGPROB_BLOCK_SIZE",
    "QWEN38_VOCAB_SIZE",
    "_qwen38_selected_logprob_kernel",
    "qwen38_selected_logprobs",
    "qwen38_token_logprobs",
]
