# Copyright (c) 2026 ByteDance Ltd. and/or its affiliates
# SPDX-License-Identifier: MIT
"""Static Gemma FA4 decode scratch capacity for a native vLLM configuration.

This helper owns only resource sizing. The builder allocates its returned byte
count once, before any capture; frontends and existing graphs never resize or
rebind that arena. One-token decode uses the fixed Hq16, two PV256 partials and
FP32 partial-LSE layouts from gemma4_fa4_phase.runtime.workspace_size_bytes.
"""
from dataclasses import dataclass


@dataclass(frozen=True)
class Gemma4FA4WorkspaceSpec:
    max_requests: int
    kv_capacity: int
    region_size: int
    page_size: int
    capture_request_counts: tuple[int, ...]
    bytes: int


def plan_gemma4_fa4_workspace(
    *,
    max_num_seqs: int,
    max_model_len: int,
    page_size: int,
    region_size: int,
    cudagraph_capture_sizes: tuple[int, ...] | list[int] | None = None,
    num_query_heads: int = 16,
    tensor_parallel_size: int = 1,
) -> Gemma4FA4WorkspaceSpec:
    """Size a nonmoving arena for every permitted native decode request bucket.

    vLLM 0.28's CudagraphDispatcher clamps padded request counts to max_num_seqs.
    Its capture sizes count tokens, so a large prefill capture size must not be
    interpreted as that many active one-token decode requests. Eager decode also
    reaches max_num_seqs even when no full CUDA Graph buckets are configured.
    """
    for name, value in (("max_num_seqs", max_num_seqs), ("max_model_len", max_model_len)):
        if type(value) is not int or value <= 0:
            raise ValueError(f"{name} must be a positive integer")
    if tensor_parallel_size != 1 or num_query_heads != 16:
        raise ValueError("Gemma FA4 workspace supports TP1 and16 query heads")
    if page_size not in (32, 64, 128) or region_size not in (256, 512):
        raise ValueError("Gemma FA4 requires page32/64/128 and the frozen R256/R512 family")
    sizes = () if cudagraph_capture_sizes is None else tuple(cudagraph_capture_sizes)
    if any(type(size) is not int or size <= 0 for size in sizes):
        raise ValueError("Native capture sizes must be positive integers")
    capacity = (max_model_len + page_size - 1) // page_size * page_size
    regions = (capacity + region_size - 1) // region_size
    # Two PV256 slices: each region stores16 heads of256 FP32 values +1 LSE.
    required = 2 * regions * max_num_seqs * 16 * 257 * 4
    return Gemma4FA4WorkspaceSpec(
        max_requests=max_num_seqs,
        kv_capacity=capacity,
        region_size=region_size,
        page_size=page_size,
        capture_request_counts=tuple(sorted({min(size, max_num_seqs) for size in sizes})),
        bytes=required,
    )
