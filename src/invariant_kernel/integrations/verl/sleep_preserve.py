# Copyright (c) 2026 ByteDance Ltd. and/or its affiliates
# SPDX-License-Identifier: MIT

"""Stdlib-only helpers for vLLM ``sleep_preserve_parameter_names`` negotiation.

Kept strictly stdlib-only so early VeRL worker hooks can import this module
before Ray sets CUDA visibility without loading Torch or framework providers.
"""

from __future__ import annotations

from collections.abc import Sequence
import dataclasses
from typing import Any


def vllm_supports_sleep_preserve_parameter_names() -> bool:
    """Return True iff installed vLLM ``ModelConfig`` supports ``sleep_preserve_parameter_names``."""
    try:
        from vllm.config.model import ModelConfig
    except Exception:
        return False
    if dataclasses.is_dataclass(ModelConfig):
        return any(
            field.name == "sleep_preserve_parameter_names"
            for field in dataclasses.fields(ModelConfig)
        )
    return hasattr(ModelConfig, "sleep_preserve_parameter_names")


def merge_preserve_patterns(existing: Any, extra: Sequence[str]) -> list[str]:
    """Deduplicate and merge ``sleep_preserve_parameter_names`` pattern lists preserving order."""
    merged: list[str] = []
    if isinstance(existing, str):
        if existing:
            merged.append(existing)
    elif existing is not None:
        for item in existing:
            text = str(item)
            if text and text not in merged:
                merged.append(text)
    for pattern in extra:
        if pattern not in merged:
            merged.append(pattern)
    return merged


__all__ = [
    "merge_preserve_patterns",
    "vllm_supports_sleep_preserve_parameter_names",
]
