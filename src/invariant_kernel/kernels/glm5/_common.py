# Copyright (c) 2026 ByteDance Ltd. and/or its affiliates
# SPDX-License-Identifier: MIT

"""Shared internal utilities for GLM-5.3 kernels (AOT cache holder and Triton doc-meta search)."""

from __future__ import annotations

import threading
from typing import Any

import triton
import triton.language as tl


def make_compiled_cache() -> tuple[threading.Lock, dict[tuple[Any, ...], Any]]:
    """Create an isolated ``(lock, cache_dict)`` pair for compiled CuTe/TVM-FFI runners."""
    return threading.Lock(), {}


@triton.jit
def triton_upper_bound_cu_seqlens(
    cu_ptr,
    row_i32,
    num_docs,
    mask,
    BLOCK_N: tl.constexpr,
):
    """24-iter GPU binary search over ``cu_ptr[1..num_docs]`` -> smallest ``doc_id`` with ``cu[doc_id+1] > row``."""
    lo = tl.zeros((BLOCK_N,), dtype=tl.int32)
    hi = tl.full((BLOCK_N,), num_docs - 1, dtype=tl.int32)
    for _ in range(24):
        active = lo < hi
        mid = (lo + hi) >> 1
        end_val = tl.load(cu_ptr + (mid + 1).to(tl.int64), mask=mask, other=0).to(tl.int32)
        go_right = active & (end_val <= row_i32)
        lo = tl.where(go_right, mid + 1, lo)
        hi = tl.where(active & (~go_right), mid, hi)
    return lo


__all__ = [
    "make_compiled_cache",
    "triton_upper_bound_cu_seqlens",
]
