# Copyright (c) 2026 ByteDance Ltd. and/or its affiliates
# SPDX-License-Identifier: MIT

"""Shared SM100 validation and launch dispatch for selected-token log-probabilities."""

from __future__ import annotations

import torch

from ..arch import is_sm100
from .sm100_selected import (
    DEFAULT_SPLIT_MAX_ROWS,
    launch_sm100_selected_logprobs,
)


def sm100_token_logprobs(
    logits: torch.Tensor,
    token_ids: torch.Tensor,
    *,
    vocab_size: int,
    error_prefix: str,
    max_contiguous_4: bool,
    scalar_topk: bool,
    output: torch.Tensor | None = None,
    split_max_rows: int = DEFAULT_SPLIT_MAX_ROWS,
    require_bf16_or_fp32: bool = False,
    forward_only_error: str | None = None,
) -> torch.Tensor:
    """Validate 2D logits + 2D ``[rows, k]`` token IDs and launch SM100 selected logprobs."""
    if not logits.is_cuda or not is_sm100(logits.device):
        raise RuntimeError(f"{error_prefix} selected logprobs support only B200/SM100")
    if logits.ndim != 2 or logits.shape[1] != vocab_size:
        raise ValueError(
            f"{error_prefix} selected logprobs require 2D logits with vocabulary width "
            f"{vocab_size}"
        )
    if require_bf16_or_fp32 and (
        logits.dtype is not torch.bfloat16 and logits.dtype is not torch.float32
    ):
        raise ValueError(
            f"{error_prefix} invariant selected logprobs require gathered-equivalent "
            "BF16 logits or vLLM's processed FP32 logits"
        )
    if logits.requires_grad:
        raise RuntimeError(
            forward_only_error
            or f"{error_prefix} selected-logprob backward is not admitted by this forward candidate"
        )
    if (
        token_ids.ndim != 2
        or token_ids.shape[0] != logits.shape[0]
        or token_ids.shape[1] < 1
    ):
        raise ValueError(
            f"{error_prefix} selected token IDs must be [logits rows, one or more IDs]"
        )
    if token_ids.device != logits.device:
        raise ValueError(f"{error_prefix} selected token IDs and logits must share a device")
    if token_ids.dtype not in (torch.int32, torch.int64):
        raise ValueError(f"{error_prefix} selected token IDs must be int32 or int64")

    logits_2d = logits.contiguous()
    ids_2d = token_ids if token_ids.is_contiguous() else token_ids.contiguous()
    if output is None:
        output = torch.empty(ids_2d.shape, dtype=torch.float32, device=logits.device)
    elif (
        tuple(output.shape) != tuple(ids_2d.shape)
        or output.dtype is not torch.float32
        or output.device != logits.device
        or not output.is_contiguous()
    ):
        raise ValueError(
            f"{error_prefix} selected-logprob output must be contiguous FP32 with the "
            "same shape and device as token IDs"
        )

    return launch_sm100_selected_logprobs(
        logits_2d,
        ids_2d,
        output,
        num_token_ids=int(ids_2d.shape[1]),
        max_contiguous_4=max_contiguous_4,
        scalar_topk=scalar_topk,
        split_max_rows=split_max_rows,
    )


def sm100_selected_logprobs(
    logits: torch.Tensor,
    token_ids: torch.Tensor,
    *,
    vocab_size: int,
    error_prefix: str,
    max_contiguous_4: bool,
    scalar_topk: bool,
    split_max_rows: int = DEFAULT_SPLIT_MAX_ROWS,
    require_bf16_or_fp32: bool = False,
    forward_only_error: str | None = None,
) -> torch.Tensor:
    """Return one FP32 selected-token log-probability per row for arbitrary leading dims."""
    if logits.ndim < 2 or logits.shape[-1] != vocab_size:
        raise ValueError(
            f"{error_prefix} selected logprobs require vocabulary width {vocab_size}, "
            f"got {tuple(logits.shape)}"
        )
    if tuple(token_ids.shape) != tuple(logits.shape[:-1]):
        raise ValueError(
            f"{error_prefix} selected token IDs must match every leading logits dimension"
        )
    if token_ids.device != logits.device:
        raise ValueError(f"{error_prefix} selected token IDs and logits must share a device")
    if token_ids.dtype not in (torch.int32, torch.int64):
        raise ValueError(f"{error_prefix} selected token IDs must be int32 or int64")
    if logits.requires_grad:
        raise RuntimeError(
            forward_only_error
            or f"{error_prefix} selected-logprob backward is not admitted by this forward candidate"
        )
    if not logits.is_cuda or not is_sm100(logits.device):
        raise RuntimeError(f"{error_prefix} selected logprobs support only B200/SM100")
    if require_bf16_or_fp32 and (
        logits.dtype is not torch.bfloat16 and logits.dtype is not torch.float32
    ):
        raise ValueError(
            f"{error_prefix} invariant selected logprobs require gathered-equivalent "
            "BF16 logits or vLLM's processed FP32 logits"
        )

    logits_2d = logits.reshape(-1, logits.shape[-1])
    if not logits_2d.is_contiguous():
        logits_2d = logits_2d.contiguous()
    if scalar_topk:
        ids_1d = token_ids.reshape(-1)
        if not ids_1d.is_contiguous():
            ids_1d = ids_1d.contiguous()
        output = torch.empty(ids_1d.shape, dtype=torch.float32, device=logits.device)
        launch_sm100_selected_logprobs(
            logits_2d,
            ids_1d,
            output,
            num_token_ids=1,
            max_contiguous_4=max_contiguous_4,
            scalar_topk=True,
            split_max_rows=split_max_rows,
        )
        return output.view(token_ids.shape)

    ids_2d = token_ids.reshape(-1, 1)
    if not ids_2d.is_contiguous():
        ids_2d = ids_2d.contiguous()
    output = torch.empty(ids_2d.shape, dtype=torch.float32, device=logits.device)
    launch_sm100_selected_logprobs(
        logits_2d,
        ids_2d,
        output,
        num_token_ids=1,
        max_contiguous_4=max_contiguous_4,
        scalar_topk=False,
        split_max_rows=split_max_rows,
    )
    return output[:, 0].view(token_ids.shape)


__all__ = [
    "sm100_selected_logprobs",
    "sm100_token_logprobs",
]
