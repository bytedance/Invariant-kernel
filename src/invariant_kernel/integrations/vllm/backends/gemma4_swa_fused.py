# Copyright (c) 2026 ByteDance Ltd. and/or its affiliates
# SPDX-License-Identifier: MIT
"""Preflighted native vLLM dispatch for the qualified page16 SWA kernel.

The backend constructor owns static Gemma dtype/layout/device validation, as in
its inherited provider. Scheduler metadata and native cache writes are unchanged.
"""
from __future__ import annotations

import torch
import triton

from ....kernels.gemma4.swa.triton import (
    gemma4_swa_num_region_slots,
    gemma4_swa_paged_forward_vllm,
)
from ....kernels.gemma4.swa.fa4 import (
    can_use_fa4_paged,
    gemma4_swa_fa4_paged_forward,
)
from ....kernels.gemma4.swa.paged_fused import _gemma4_swa_paged_fused_canonical

_route_stats: dict[str,int] = {}


def gemma4_swa_paged_fused_forward_vllm(
    query, key_cache, value_cache, *, query_start_loc, seq_lens, block_table,
    max_query_len, max_seq_len, scale=1.0, workspace=None, output=None, lse=None,
):
    """Preserve the native causal ABI: Q1 uses paged decode, Q>1 uses fused prefill."""
    if max_query_len == 1:
        result = gemma4_swa_paged_forward_vllm(
            query, key_cache, value_cache, query_start_loc=query_start_loc,
            seq_lens=seq_lens, block_table=block_table, max_query_len=max_query_len,
            max_seq_len=max_seq_len, scale=scale, workspace=workspace,
            output=output, lse=lse,
        )
        _route_stats["fallback_decode"] = _route_stats.get("fallback_decode", 0) + 1
        return result
    if output is None:
        output = torch.empty_like(query)
    if lse is None:
        lse = torch.empty(query.shape[:2], device=query.device, dtype=torch.float32)
    if can_use_fa4_paged(
        query, key_cache, value_cache, max_query_len, scale, output=output, lse=lse
    ):
        with torch.cuda.device(query.device):
            gemma4_swa_fa4_paged_forward(
                query, key_cache, value_cache,
                query_start_loc=query_start_loc, seq_lens=seq_lens, block_table=block_table,
                max_query_len=max_query_len, output=output, lse=lse,
            )
    else:
        slots = gemma4_swa_num_region_slots(max_query_len=max_query_len, max_seq_len=max_seq_len)
        num_requests = query_start_loc.numel() - 1
        _gemma4_swa_paged_fused_canonical[(num_requests * triton.cdiv(max_query_len, 16), 8)](
            query, key_cache, value_cache, query_start_loc, seq_lens, block_table, output, lse,
            *query.stride(), *key_cache.stride(), *value_cache.stride(), *block_table.stride(),
            *output.stride(), *lse.stride(), max_query_len, NUM_REGION_SLOTS=slots,
            num_warps=4, num_stages=3,
        )
    _route_stats["causal_paged_fused_r128"] = _route_stats.get("causal_paged_fused_r128", 0) + 1
    return output, lse, None


def get_gemma4_swa_fused_dispatch_stats(*,reset=False):
    result=dict(_route_stats)
    if reset:_route_stats.clear()
    return result
