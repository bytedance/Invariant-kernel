# Copyright (c) 2026 ByteDance Ltd. and/or its affiliates
# SPDX-License-Identifier: MIT

"""Qwen3.5 selected-logprob reduction matched to vLLM V1 sampling."""

from __future__ import annotations

import torch

from ..common.logprob.dispatch import sm100_selected_logprobs
from ..common.logprob.sm100_selected import (
    DEFAULT_SPLIT_MAX_ROWS,
    QWEN_LOGPROB_BLOCK_SIZE,
    QWEN_VOCAB_SIZE,
)

QWEN35_VOCAB_SIZE = QWEN_VOCAB_SIZE
QWEN35_LOGPROB_BLOCK_SIZE = QWEN_LOGPROB_BLOCK_SIZE


def qwen35_selected_logprobs(
    logits: torch.Tensor,
    token_ids: torch.Tensor,
) -> torch.Tensor:
    """Return one FP32 selected-token log-probability per logits row.

    Loads native BF16/FP32 logits directly without materializing a full-vocab
    FP32 tensor copy, while preserving the exact 1024-column ``max_contiguous(..., 4)``
    reduction tree and sequential 243-tile accumulation order of vLLM V1 (0-ULP).
    """
    return sm100_selected_logprobs(
        logits,
        token_ids,
        vocab_size=QWEN35_VOCAB_SIZE,
        error_prefix="Qwen3.5",
        max_contiguous_4=True,
        scalar_topk=True,
        split_max_rows=DEFAULT_SPLIT_MAX_ROWS,
    )


__all__ = ["qwen35_selected_logprobs"]
