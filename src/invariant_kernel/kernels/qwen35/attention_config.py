# Copyright (c) 2026 ByteDance Ltd. and/or its affiliates
# SPDX-License-Identifier: MIT

"""Process-frozen Qwen3.5 FA4 forward family; independent of Gemma settings."""
from __future__ import annotations

from typing import Any

# Provider identity for diagnostics, not a selectable fallback.
QWEN35_ATTENTION_BACKEND = "fa4"
# Frozen P, D and HF/FSDP F region size (Decision 0011).
QWEN35_ATTENTION_REGION = 512
_SUPPORTED_QWEN35_ATTENTION_REGIONS = (256, 512, 1024, 2048, 4096)
# Admitted D=256 (query heads, KV heads) pairs. The arithmetic of one query head never
# depends on how many heads share its KV head, so every pair computes the same
# fixed-region reduction; the pair only selects the physical schedule.
QWEN35_ATTENTION_HEAD_GEOMETRIES = ((16, 2), (24, 4))


def qwen35_attention_region_size(region_size: int | None = None) -> int:
    resolved = QWEN35_ATTENTION_REGION if region_size is None else region_size
    if type(resolved) is not int or resolved not in _SUPPORTED_QWEN35_ATTENTION_REGIONS:
        raise RuntimeError("Unsupported frozen Qwen3.5 attention region")
    return resolved


def qwen35_attention_head_geometry(query_heads: int, kv_heads: int) -> tuple[int, int, int]:
    """Validate a head pair and return ``(query_heads, kv_heads, qhead_per_kvhead)``."""
    pair = (int(query_heads), int(kv_heads))
    if pair not in QWEN35_ATTENTION_HEAD_GEOMETRIES:
        raise ValueError(
            f"Unsupported D=256 attention heads {pair[0]}Q/{pair[1]}KV; "
            f"expected one of {QWEN35_ATTENTION_HEAD_GEOMETRIES}"
        )
    return pair[0], pair[1], pair[0] // pair[1]


def qwen35_attention_tensor_heads(q: Any, kv: Any) -> tuple[int, int, int]:
    """:func:`qwen35_attention_head_geometry` of ``q [..., Hq, 256]`` and ``kv [..., Hkv, 256]``."""
    q_shape, kv_shape = tuple(getattr(q, "shape", ())), tuple(getattr(kv, "shape", ()))
    if len(q_shape) < 3 or len(kv_shape) < 3 or q_shape[-1] != 256 or kv_shape[-1] != 256:
        raise ValueError(f"Expected Q [..., Hq, 256] and K/V [..., Hkv, 256], got {q_shape} and {kv_shape}")
    return qwen35_attention_head_geometry(q_shape[-2], kv_shape[-2])
