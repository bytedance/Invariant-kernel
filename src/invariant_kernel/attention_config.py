# Copyright (c) 2026 ByteDance Ltd. and/or its affiliates
# SPDX-License-Identifier: MIT

"""Process-wide configuration for the Gemma 4 invariant attention family."""

from __future__ import annotations

# Freeze one process-wide value at package import. P, D, and training F all
# consume this value; environment overrides are retired under Decision 0011.
GEMMA4_FULL_ATTENTION_REGION_SIZE = 512


def get_gemma4_full_attention_region_size(region_size: int | None = None) -> int:
    """Return the P/D/F logical region size (frozen default: 512)."""
    resolved = GEMMA4_FULL_ATTENTION_REGION_SIZE if region_size is None else region_size
    if type(resolved) is not int or resolved not in (256, 512):
        raise RuntimeError(
            f"Gemma 4 full-attention region_size must be 256 or 512, found {resolved!r}"
        )
    return resolved


__all__ = [
    "GEMMA4_FULL_ATTENTION_REGION_SIZE",
    "get_gemma4_full_attention_region_size",
]
