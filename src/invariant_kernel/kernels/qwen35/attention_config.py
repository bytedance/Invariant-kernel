# Copyright (c) 2026 ByteDance Ltd. and/or its affiliates
# SPDX-License-Identifier: MIT

"""Process-frozen Qwen3.5 FA4 forward family; independent of Gemma settings."""
from __future__ import annotations

# Provider identity for diagnostics, not a selectable fallback.
QWEN35_ATTENTION_BACKEND = "fa4"
# Frozen P, D and HF/FSDP F region size (docs/implementation/knobs.md).
QWEN35_ATTENTION_REGION = 512
_SUPPORTED_QWEN35_ATTENTION_REGIONS = (256, 512, 1024, 2048, 4096)


def qwen35_attention_region_size(region_size: int | None = None) -> int:
    resolved = QWEN35_ATTENTION_REGION if region_size is None else region_size
    if type(resolved) is not int or resolved not in _SUPPORTED_QWEN35_ATTENTION_REGIONS:
        raise RuntimeError("Unsupported frozen Qwen3.5 attention region")
    return resolved
