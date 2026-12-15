# Copyright (c) 2026 ByteDance Ltd. and/or its affiliates
# SPDX-License-Identifier: MIT

"""Qwen3.5 vLLM Model Runner V2 0-ULP sampler adapter.

Delegates exact temperature scaling and selected-token log-probabilities directly
to :mod:`invariant_kernel.integrations.vllm.sampling_v2`. Legacy Model Runner V1
graph sampling (``sampling_graph.py``, ``PrebuiltParallelSampler``, ``attach_runner``)
is retired.
"""

from __future__ import annotations

from typing import Any

from invariant_kernel.integrations.vllm.sampling_v2 import (
    InvariantV2Sampler,
    QWEN35_V2_SAMPLER_CONFIG,
)


class Qwen35V2Sampler(InvariantV2Sampler):
    """vLLM V2 sampler wrapper preserving exact 0-ULP Qwen3.5 logprobs & temperature."""

    def __init__(self, base_sampler: Any) -> None:
        super().__init__(base_sampler, config=QWEN35_V2_SAMPLER_CONFIG)


def wrap_v2_sampler(sampler: Any) -> Qwen35V2Sampler:
    """Wrap a vLLM V2 Sampler with Qwen3.5 0-ULP logprobs & temperature scaling."""
    if isinstance(sampler, Qwen35V2Sampler):
        return sampler
    return Qwen35V2Sampler(sampler)


__all__ = [
    "Qwen35V2Sampler",
    "wrap_v2_sampler",
]
