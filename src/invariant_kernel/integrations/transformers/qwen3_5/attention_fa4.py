# Copyright (c) 2026 ByteDance Ltd. and/or its affiliates
# SPDX-License-Identifier: MIT

"""HF contiguous Qwen3.5 FA4 forward; backward stays in the HF autograd bridge."""
from __future__ import annotations

import torch

from ....kernels.qwen35 import attention as _qwen35_attention
from ....kernels.qwen35.attention import Qwen35FA4RaggedRunner
from ....kernels.qwen35.attention_config import qwen35_attention_region_size


class Qwen35FA4RaggedAttention(Qwen35FA4RaggedRunner):
    """HF contiguous ragged frontend backed by ``Qwen35FA4RaggedRunner``.

    The HF adapter packs valid dense/right-padded rows into a contiguous token
    stream without creating a paged cache or persistent KV state. Each request
    executes one virtual-split launch over its full causal range with zero
    partial workspace and identical arithmetic to paged rollout.
    """


def qwen35_ragged_attention_forward(
    query: torch.Tensor,
    key: torch.Tensor,
    value: torch.Tensor,
    gate: torch.Tensor,
    indptr: torch.Tensor,
    *,
    return_aux: bool = False,
    lengths: tuple[int, ...] | None = None,
    region_size: int | None = None,
):
    resolved_region = qwen35_attention_region_size(region_size)
    key_id = (query.device.index or 0, resolved_region)
    cache = _qwen35_attention._RAGGED
    frontend = cache.get(key_id)
    if frontend is None:
        frontend = Qwen35FA4RaggedAttention(query.device, region_size=resolved_region)
        cache[key_id] = frontend
    return frontend.run(query, key, value, gate, indptr, return_aux=return_aux, lengths=lengths)
