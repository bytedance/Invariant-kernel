# Copyright (c) 2026 ByteDance Ltd. and/or its affiliates
# SPDX-License-Identifier: MIT

"""Shared Gemma 4 26B-A4B complete-expert forward building blocks.

This module is intentionally target-scoped.  It owns engine-neutral route-slot
assignment and, once qualified, the fixed Triton expert arithmetic consumed by
both rollout and training frontends.  Model registration, Parameters,
autograd, FSDP state, and engine workspace lifecycle stay with their frontends.
"""

from __future__ import annotations
from ...common.arch import is_sm100, is_sm103, sm_count

import torch
import triton
import triton.language as tl

from ...common.moe.sm100_swiglu import (
    W13_ACTIVATION_GEGLU,
    _HAS_QUACK_SM100,
    _QuackGemmConfig,
    _patch_quack_sm100,
    _quack_gi,
    fused_moe_w13_gated_fast_kernel,
)
from ...common.moe.triton_sort import (
    _fast_wsum_k8_kernel,
    _wcomb_k8_1d_kernel,
    fused_moe_w2_fast_kernel,
    gemma4_fwd_padded_starts_kernel,
    gemma4_fwd_sort_scan_experts_kernel,
    gemma4_sort_v2_scan_cu_kernel,
    sm100_cast_expert_weights_bf16 as gemma4_cast_expert_weights_bf16,
    sm100_fwd_sort_hist_kernel,
    sm100_fwd_sort_scatter_and_pad_kernel,
    sm100_sort_v2_hist_kernel,
    sm100_sort_v2_scatter_kernel,
)
from .triton import (
    fused_moe_kernel,
    fused_moe_w13_geglu_kernel,
)

GEMMA4_26B_MOE_NUM_EXPERTS = 128
GEMMA4_26B_MOE_TOP_K = 8
GEMMA4_26B_MOE_BLOCK_SIZE_M = 64
GEMMA4_26B_MOE_BLOCK_SIZE_N = 64
GEMMA4_26B_MOE_BLOCK_SIZE_K = 32
GEMMA4_26B_MOE_GROUP_SIZE_M = 8
GEMMA4_26B_MOE_SPLIT_K = 1
GEMMA4_26B_MOE_HIDDEN_SIZE = 2816
GEMMA4_26B_MOE_INTERMEDIATE_SIZE = 704


def gemma4_prepare_expert_assignment_for_block(
    topk_ids: torch.Tensor,
    block_m: int,
) -> tuple[torch.Tensor | None, torch.Tensor, torch.Tensor]:
    """Build deterministic padded MoE route assignment without global memsets."""
    if topk_ids.ndim != 2 or topk_ids.shape[1] != GEMMA4_26B_MOE_TOP_K:
        raise RuntimeError("Gemma 4 expert assignment requires route IDs [M, 8]")
    if topk_ids.dtype not in (torch.int32, torch.int64):
        raise RuntimeError("Gemma 4 expert assignment requires INT32 or INT64 IDs")
    if not topk_ids.is_cuda:
        raise RuntimeError("Gemma 4 expert assignment requires CUDA")
    if not is_sm100(topk_ids.device):
        raise RuntimeError("Gemma 4 expert assignment supports only B200/SM100")
    if not topk_ids.is_contiguous():
        raise RuntimeError("Gemma 4 expert assignment requires contiguous route IDs")

    flat_ids = topk_ids.to(torch.int32).view(-1)
    num_route_slots = flat_ids.numel()
    if num_route_slots * 4 <= GEMMA4_26B_MOE_NUM_EXPERTS:
        num_tokens_post_pad = torch.full(
            (1,),
            num_route_slots * block_m,
            dtype=torch.int32,
            device=topk_ids.device,
        )
        return None, flat_ids, num_tokens_post_pad

    if num_route_slots <= 256:
        slots_per_block = 64
    elif num_route_slots <= 2048:
        slots_per_block = 128
    elif num_route_slots <= 16384:
        slots_per_block = 256
    else:
        slots_per_block = 512

    n_tiles = triton.cdiv(num_route_slots, slots_per_block)
    max_num_tokens_padded = (
        num_route_slots
        + GEMMA4_26B_MOE_NUM_EXPERTS * (block_m - 1)
    )
    max_num_blocks = (max_num_tokens_padded + block_m - 1) // block_m
    dev = topk_ids.device

    sorted_token_ids = torch.empty((max_num_tokens_padded,), dtype=torch.int32, device=dev)
    expert_ids = torch.empty((max_num_blocks,), dtype=torch.int32, device=dev)
    partial_sum = torch.empty((GEMMA4_26B_MOE_NUM_EXPERTS, n_tiles), dtype=torch.int32, device=dev)
    counts = torch.empty((GEMMA4_26B_MOE_NUM_EXPERTS,), dtype=torch.int32, device=dev)
    padded_starts = torch.empty((GEMMA4_26B_MOE_NUM_EXPERTS,), dtype=torch.int32, device=dev)
    total_tokens_post_pad = torch.empty((1,), dtype=torch.int32, device=dev)

    sm100_fwd_sort_hist_kernel[(n_tiles,)](
        flat_ids,
        partial_sum,
        num_route_slots,
        n_tiles,
        SLOTS_PER_TILE=slots_per_block,
        E=GEMMA4_26B_MOE_NUM_EXPERTS,
        E_POW2=GEMMA4_26B_MOE_NUM_EXPERTS,
    )
    gemma4_fwd_sort_scan_experts_kernel[(GEMMA4_26B_MOE_NUM_EXPERTS,)](
        partial_sum,
        counts,
        n_tiles,
        BLOCK_M=min(512, max(16, triton.next_power_of_2(n_tiles))),
    )
    gemma4_fwd_padded_starts_kernel[(1,)](
        counts,
        padded_starts,
        total_tokens_post_pad,
        NUM_EXPERTS=GEMMA4_26B_MOE_NUM_EXPERTS,
        BLOCK_SIZE_M=block_m,
    )
    sm100_fwd_sort_scatter_and_pad_kernel[(max(n_tiles, GEMMA4_26B_MOE_NUM_EXPERTS),)](
        flat_ids,
        partial_sum,
        counts,
        padded_starts,
        sorted_token_ids,
        expert_ids,
        num_route_slots,
        n_tiles,
        E=GEMMA4_26B_MOE_NUM_EXPERTS,
        SLOTS_PER_BLOCK=slots_per_block,
        BLOCK_SIZE_M=block_m,
    )
    return sorted_token_ids, expert_ids, total_tokens_post_pad


def _launch_configured_expert_gemm(
    a: torch.Tensor,
    b: torch.Tensor,
    c: torch.Tensor,
    topk_weights: torch.Tensor,
    sorted_token_ids: torch.Tensor | None,
    expert_ids: torch.Tensor,
    num_tokens_post_padded: torch.Tensor,
    *,
    mul_routed_weight: bool,
    top_k: int,
    block_m: int,
    block_n: int,
    block_k: int,
    group_m: int,
    num_warps: int,
    num_stages: int,
) -> None:
    """Launch an admitted native-style tile with exact outer arithmetic."""
    num_valid_tokens = a.shape[0] * top_k
    em = (
        sorted_token_ids.shape[0]
        if sorted_token_ids is not None
        else num_valid_tokens * block_m
    )
    if sorted_token_ids is not None and a.shape[0] < block_m:
        em = min(em, a.shape[0] * top_k * block_m)
    grid = (
        triton.cdiv(em, block_m) * triton.cdiv(b.shape[1], block_n),
    )
    fused_moe_kernel[grid](
        a,
        b,
        c,
        topk_weights,
        sorted_token_ids,
        expert_ids,
        num_tokens_post_padded,
        b.shape[1],
        b.shape[2],
        em,
        num_valid_tokens,
        a.stride(0),
        a.stride(1),
        b.stride(0),
        b.stride(2),
        b.stride(1),
        c.stride(1),
        c.stride(2),
        naive_block_assignment=sorted_token_ids is None,
        BLOCK_SIZE_M=block_m,
        BLOCK_SIZE_N=block_n,
        BLOCK_SIZE_K=block_k,
        GROUP_SIZE_M=group_m,
        MUL_ROUTED_WEIGHT=mul_routed_weight,
        top_k=top_k,
        compute_type=tl.bfloat16,
        NUM_EXPERTS=b.shape[0],
        num_warps=num_warps,
        num_stages=num_stages,
        enable_fp_fusion=False,
    )


def _validate_complete_expert_forward(
    hidden_states: torch.Tensor,
    gate_up_weight: torch.Tensor,
    down_weight: torch.Tensor,
    topk_weights: torch.Tensor,
    topk_ids: torch.Tensor,
) -> None:
    expected = {
        "hidden_states": (None, GEMMA4_26B_MOE_HIDDEN_SIZE),
        "gate_up_weight": (
            GEMMA4_26B_MOE_NUM_EXPERTS,
            2 * GEMMA4_26B_MOE_INTERMEDIATE_SIZE,
            GEMMA4_26B_MOE_HIDDEN_SIZE,
        ),
        "down_weight": (
            GEMMA4_26B_MOE_NUM_EXPERTS,
            GEMMA4_26B_MOE_HIDDEN_SIZE,
            GEMMA4_26B_MOE_INTERMEDIATE_SIZE,
        ),
    }
    if hidden_states.ndim != 2 or hidden_states.shape[1] != expected["hidden_states"][1]:
        raise RuntimeError("Gemma 4 complete experts require hidden states [M, 2816]")
    if tuple(gate_up_weight.shape) != expected["gate_up_weight"]:
        raise RuntimeError("Gemma 4 complete experts require gate/up [128, 1408, 2816]")
    if tuple(down_weight.shape) != expected["down_weight"]:
        raise RuntimeError("Gemma 4 complete experts require down [128, 2816, 704]")
    if tuple(topk_ids.shape) != (hidden_states.shape[0], GEMMA4_26B_MOE_TOP_K):
        raise RuntimeError("Gemma 4 complete experts require route IDs [M, 8]")
    if topk_weights.shape != topk_ids.shape:
        raise RuntimeError("Gemma 4 complete experts require route weights [M, 8]")
    if any(
        tensor.dtype is not torch.bfloat16
        for tensor in (hidden_states, gate_up_weight, down_weight)
    ):
        raise RuntimeError("Gemma 4 complete experts require BF16 activation/weights")
    if topk_weights.dtype is not torch.float32:
        raise RuntimeError("Gemma 4 complete experts require FP32 route weights")
    if topk_ids.dtype is not torch.int32:
        raise RuntimeError("Gemma 4 complete experts require INT32 route IDs")
    tensors = (hidden_states, gate_up_weight, down_weight, topk_weights, topk_ids)
    if not hidden_states.is_cuda or any(t.device != hidden_states.device for t in tensors):
        raise RuntimeError("Gemma 4 complete experts require CUDA tensors on one device")
    if not is_sm100(hidden_states.device):
        raise RuntimeError("Gemma 4 complete experts support only B200/SM100")
    if any(not tensor.is_contiguous() for tensor in tensors):
        raise RuntimeError("Gemma 4 complete experts require contiguous tensors")


def _native_expert_config(m_size: int) -> tuple[int, ...]:
    """Literal E rollout table for BF16 E128/I704 with SM100 small-M decode."""
    if m_size <= 96:
        return (16, 128, 64, 1, 4, 4)
    if m_size <= 128:
        return (64, 128, 64, 1, 4, 3)
    if m_size <= 512:
        return (64, 128, 64, 1, 8, 3)
    if m_size <= 2048:
        return (64, 128, 64, 8, 4, 3)
    return (128, 256, 64, 8, 8, 4)


def gemma4_26b_a4b_complete_expert_forward(
    hidden_states: torch.Tensor,
    gate_up_weight: torch.Tensor,
    down_weight: torch.Tensor,
    topk_weights: torch.Tensor,
    topk_ids: torch.Tensor,
) -> torch.Tensor:
    """Run the fixed expert arithmetic with the shared contiguous frontend."""

    _validate_complete_expert_forward(
        hidden_states,
        gate_up_weight,
        down_weight,
        topk_weights,
        topk_ids,
    )
    m = hidden_states.shape[0]
    if not m:
        return torch.empty_like(hidden_states)
    if _HAS_QUACK_SM100 and (m >= 2048 or (m >= 1024 and not is_sm103(hidden_states.device))):
        return _quack_sm100_forward(
            hidden_states,
            gate_up_weight,
            down_weight,
            topk_weights,
            topk_ids,
        )
    block_m, block_n, block_k, group_m, num_warps, num_stages = _native_expert_config(m)
    sorted_token_ids, expert_ids, num_tokens_post_padded = (
        gemma4_prepare_expert_assignment_for_block(topk_ids, block_m)
    )
    return _complete_expert_forward_native_tiled_impl(
        hidden_states,
        gate_up_weight,
        down_weight,
        topk_weights,
        topk_ids,
        sorted_token_ids,
        expert_ids,
        num_tokens_post_padded,
        block_m=block_m,
        block_n=block_n,
        block_k=block_k,
        group_m=group_m,
        num_warps=num_warps,
        num_stages=num_stages,
    )


def _gemma4_fast_weighted_sum8(
    routed_output: torch.Tensor,
    topk_weights: torch.Tensor,
    topk_ids: torch.Tensor,
) -> torch.Tensor:
    m, _, h = routed_output.shape
    out = torch.empty((m, h), dtype=routed_output.dtype, device=routed_output.device)
    if not m:
        return out
    block_h = 256 if m <= 64 else 1024
    _fast_wsum_k8_kernel[(m, triton.cdiv(h, block_h))](
        routed_output,
        topk_weights,
        topk_ids,
        out,
        H=h,
        NUM_EXPERTS=GEMMA4_26B_MOE_NUM_EXPERTS,
        EXPERT_OFFSET=0,
        BLOCK_H=block_h,
        num_warps=4,
        enable_fp_fusion=False,
    )
    return out


@triton.jit
def _wcomb_k8_1d_ef_kernel(
    Sorted,
    Inverse,
    Weights,
    Output,
    H: tl.constexpr,
    BLOCK_H: tl.constexpr,
):
    """Streaming evict-first variant of _wcomb_k8_1d_kernel (exact guards & 0-ULP tree)."""
    token = tl.program_id(0).to(tl.int64)
    inv_base = token * 8
    i0 = tl.load(Inverse + inv_base + 0).to(tl.int64)
    i1 = tl.load(Inverse + inv_base + 1).to(tl.int64)
    i2 = tl.load(Inverse + inv_base + 2).to(tl.int64)
    i3 = tl.load(Inverse + inv_base + 3).to(tl.int64)
    i4 = tl.load(Inverse + inv_base + 4).to(tl.int64)
    i5 = tl.load(Inverse + inv_base + 5).to(tl.int64)
    i6 = tl.load(Inverse + inv_base + 6).to(tl.int64)
    i7 = tl.load(Inverse + inv_base + 7).to(tl.int64)
    w0 = tl.load(Weights + inv_base + 0).to(tl.float32)
    w1 = tl.load(Weights + inv_base + 1).to(tl.float32)
    w2 = tl.load(Weights + inv_base + 2).to(tl.float32)
    w3 = tl.load(Weights + inv_base + 3).to(tl.float32)
    w4 = tl.load(Weights + inv_base + 4).to(tl.float32)
    w5 = tl.load(Weights + inv_base + 5).to(tl.float32)
    w6 = tl.load(Weights + inv_base + 6).to(tl.float32)
    w7 = tl.load(Weights + inv_base + 7).to(tl.float32)
    z0 = tl.zeros_like(i0)
    r0 = tl.where(i0 >= 0, i0, z0) * H
    r1 = tl.where(i1 >= 0, i1, z0) * H
    r2 = tl.where(i2 >= 0, i2, z0) * H
    r3 = tl.where(i3 >= 0, i3, z0) * H
    r4 = tl.where(i4 >= 0, i4, z0) * H
    r5 = tl.where(i5 >= 0, i5, z0) * H
    r6 = tl.where(i6 >= 0, i6, z0) * H
    r7 = tl.where(i7 >= 0, i7, z0) * H
    for h_tile in tl.static_range(triton.cdiv(H, BLOCK_H)):
        col = h_tile * BLOCK_H + tl.arange(0, BLOCK_H)
        mask = col < H
        col64 = col.to(tl.int64)
        v0 = tl.load(Sorted + r0 + col64, mask=mask & (i0 >= 0), other=0.0, eviction_policy="evict_first").to(tl.float32) * w0
        v4 = tl.load(Sorted + r4 + col64, mask=mask & (i4 >= 0), other=0.0, eviction_policy="evict_first").to(tl.float32) * w4
        v1 = tl.load(Sorted + r1 + col64, mask=mask & (i1 >= 0), other=0.0, eviction_policy="evict_first").to(tl.float32) * w1
        v5 = tl.load(Sorted + r5 + col64, mask=mask & (i5 >= 0), other=0.0, eviction_policy="evict_first").to(tl.float32) * w5
        v2 = tl.load(Sorted + r2 + col64, mask=mask & (i2 >= 0), other=0.0, eviction_policy="evict_first").to(tl.float32) * w2
        v6 = tl.load(Sorted + r6 + col64, mask=mask & (i6 >= 0), other=0.0, eviction_policy="evict_first").to(tl.float32) * w6
        v3 = tl.load(Sorted + r3 + col64, mask=mask & (i3 >= 0), other=0.0, eviction_policy="evict_first").to(tl.float32) * w3
        v7 = tl.load(Sorted + r7 + col64, mask=mask & (i7 >= 0), other=0.0, eviction_policy="evict_first").to(tl.float32) * w7
        total = (((v0 + v4) + (v1 + v5)) + (v2 + v6)) + (v3 + v7)
        total = tl.where(total == 0, 0.0, total)
        tl.store(Output + token * H + col64, total.to(tl.bfloat16), mask=mask, eviction_policy="evict_first")


def _quack_sm100_config(op: str, m: int, *, store_preact: bool = False, on_sm103: bool = False):
    if op == "w13":
        if m <= 2048:
            return _QuackGemmConfig(
                tile_m=128, tile_n=256, pingpong=False, is_dynamic_persistent=True,
                cluster_m=1, cluster_n=1, max_swizzle_size=8, device_capacity=10,
                use_tma_gather=True,
            )
        if m <= 4096:
            return _QuackGemmConfig(
                tile_m=256, tile_n=(192 if on_sm103 else 256), pingpong=False, is_dynamic_persistent=True,
                cluster_m=2, cluster_n=1, max_swizzle_size=8, device_capacity=10,
                use_tma_gather=True,
            )
        if m <= 8192:
            return _QuackGemmConfig(
                tile_m=256, tile_n=256, pingpong=bool(on_sm103), is_dynamic_persistent=True,
                cluster_m=2, cluster_n=1, max_swizzle_size=(8 if on_sm103 else 16), device_capacity=10,
                use_tma_gather=True,
            )
        return _QuackGemmConfig(
            tile_m=256, tile_n=256, pingpong=False, is_dynamic_persistent=True,
            cluster_m=2, cluster_n=1, max_swizzle_size=8, device_capacity=10,
            use_tma_gather=True,
        )
    if m <= 2048:
        return _QuackGemmConfig(
            tile_m=128, tile_n=128, pingpong=False, is_dynamic_persistent=True,
            cluster_m=1, cluster_n=1, max_swizzle_size=8, device_capacity=10,
        )
    if m <= 4096:
        return _QuackGemmConfig(
            tile_m=256, tile_n=256, pingpong=False, is_dynamic_persistent=True,
            cluster_m=2, cluster_n=1, max_swizzle_size=8, device_capacity=10,
        )
    if m <= 8192:
        return _QuackGemmConfig(
            tile_m=256, tile_n=256, pingpong=False, is_dynamic_persistent=False,
            cluster_m=2, cluster_n=1, max_swizzle_size=16, device_capacity=10,
        )
    if m <= 16384:
        return _QuackGemmConfig(
            tile_m=256, tile_n=256, pingpong=False, is_dynamic_persistent=False,
            cluster_m=2, cluster_n=1, max_swizzle_size=4, device_capacity=10,
        )
    return _QuackGemmConfig(
        tile_m=256, tile_n=256, pingpong=False, is_dynamic_persistent=True,
        cluster_m=2, cluster_n=1, max_swizzle_size=8, device_capacity=10,
    )


def _quack_sm100_forward_impl(
    hidden_states: torch.Tensor,
    gate_up_weight: torch.Tensor,
    down_weight: torch.Tensor,
    topk_weights: torch.Tensor,
    topk_ids: torch.Tensor,
    *,
    return_state: bool = False,
):
    m = hidden_states.shape[0]
    dev = hidden_states.device
    if not m:
        out_empty = torch.empty_like(hidden_states)
        if not return_state:
            return out_empty
        return out_empty, (
            hidden_states,
            gate_up_weight,
            down_weight,
            topk_weights,
            torch.empty(
                (0, 2 * GEMMA4_26B_MOE_INTERMEDIATE_SIZE),
                dtype=hidden_states.dtype, device=dev,
            ),
            torch.zeros((GEMMA4_26B_MOE_NUM_EXPERTS + 1,), dtype=torch.int32, device=dev),
            torch.empty((0,), dtype=torch.int32, device=dev),
            torch.empty((0,), dtype=torch.int32, device=dev),
            torch.empty((0,), dtype=torch.int32, device=dev),
            torch.empty((0,), dtype=topk_weights.dtype, device=dev),
        )
    tpb = 64 if m <= 2048 else 128
    n_tiles = triton.cdiv(m, tpb)
    total_routes = m * GEMMA4_26B_MOE_TOP_K
    tile_counts = torch.empty((n_tiles, GEMMA4_26B_MOE_NUM_EXPERTS), dtype=torch.int32, device=dev)
    cu = torch.empty((GEMMA4_26B_MOE_NUM_EXPERTS + 1,), dtype=torch.int32, device=dev)
    rows = torch.empty((total_routes,), dtype=torch.int32, device=dev)
    inverse = torch.empty((total_routes,), dtype=torch.int32, device=dev)
    order = torch.empty((total_routes,), dtype=torch.int32, device=dev) if return_state else rows
    sorted_scores = (
        torch.empty((total_routes,), dtype=topk_weights.dtype, device=dev)
        if return_state else topk_weights
    )

    _patch_quack_sm100()
    sm100_sort_v2_hist_kernel[(n_tiles,)](
        topk_ids, tile_counts, m, GEMMA4_26B_MOE_NUM_EXPERTS, tpb,
        GEMMA4_26B_MOE_TOP_K, GEMMA4_26B_MOE_TOP_K, 256,
    )
    block_t = min(64, max(2, triton.next_power_of_2(n_tiles)))
    gemma4_sort_v2_scan_cu_kernel[(1,)](
        tile_counts, cu, n_tiles, GEMMA4_26B_MOE_NUM_EXPERTS,
        GEMMA4_26B_MOE_NUM_EXPERTS, block_t, num_warps=4,
    )
    sm100_sort_v2_scatter_kernel[(n_tiles,)](
        topk_ids, topk_weights, tile_counts, cu,
        order, rows, inverse, sorted_scores,
        m, GEMMA4_26B_MOE_NUM_EXPERTS, GEMMA4_26B_MOE_TOP_K, GEMMA4_26B_MOE_TOP_K, tpb,
        STORE_ORDER=return_state, STORE_SCORES=return_state,
    )
    del tile_counts

    fc1 = (
        torch.empty(
            (total_routes, 2 * GEMMA4_26B_MOE_INTERMEDIATE_SIZE),
            dtype=hidden_states.dtype, device=dev,
        )
        if return_state else None
    )
    postact = torch.empty(
        (total_routes, GEMMA4_26B_MOE_INTERMEDIATE_SIZE),
        dtype=hidden_states.dtype, device=dev,
    )
    sorted_out = torch.empty(
        (total_routes, GEMMA4_26B_MOE_HIDDEN_SIZE),
        dtype=hidden_states.dtype, device=dev,
    )
    out = torch.empty_like(hidden_states)

    on_sm103 = is_sm103(dev)
    _quack_gi.gemm_act(
        hidden_states, gate_up_weight.transpose(-2, -1),
        activation="geglu", preact_out=fc1, postact_out=postact, store_preact=return_state,
        cu_seqlens_m=cu, A_idx=rows, concat_layout=("B",),
        tuned=False, config=_quack_sm100_config("w13", m, store_preact=return_state, on_sm103=on_sm103),
    )
    _quack_gi.gemm_tuned.fn(
        postact, down_weight.transpose(-2, -1), sorted_out,
        cu_seqlens_m=cu, config=_quack_sm100_config("w2", m, on_sm103=on_sm103),
    )
    del postact
    wcomb_fn = _wcomb_k8_1d_ef_kernel if m >= 4096 else _wcomb_k8_1d_kernel
    wcomb_fn[(m,)](
        sorted_out, inverse, topk_weights, out,
        GEMMA4_26B_MOE_HIDDEN_SIZE, 1024, num_warps=4, enable_fp_fusion=False,
    )
    del sorted_out
    if not return_state:
        return out
    state = (
        hidden_states,
        gate_up_weight,
        down_weight,
        topk_weights,
        fc1,
        cu,
        rows,
        order,
        inverse,
        sorted_scores,
    )
    return out, state


def _quack_sm100_forward(
    hidden_states: torch.Tensor,
    gate_up_weight: torch.Tensor,
    down_weight: torch.Tensor,
    topk_weights: torch.Tensor,
    topk_ids: torch.Tensor,
) -> torch.Tensor:
    return _quack_sm100_forward_impl(
        hidden_states,
        gate_up_weight,
        down_weight,
        topk_weights,
        topk_ids,
        return_state=False,
    )


def gemma4_moe_forward_with_state(
    hidden_states: torch.Tensor,
    gate_up_weight: torch.Tensor,
    down_weight: torch.Tensor,
    topk_weights: torch.Tensor,
    topk_ids: torch.Tensor,
) -> tuple[torch.Tensor, tuple]:
    """Run unchunked SM100 MoE forward and materialize saved backward state."""
    _validate_complete_expert_forward(
        hidden_states,
        gate_up_weight,
        down_weight,
        topk_weights,
        topk_ids,
    )
    if not _HAS_QUACK_SM100:
        raise RuntimeError("Gemma 4 forward_with_state requires Quack SM100")
    with torch.cuda.device(hidden_states.device):
        return _quack_sm100_forward_impl(
            hidden_states,
            gate_up_weight,
            down_weight,
            topk_weights,
            topk_ids,
            return_state=True,
        )


def _launch_fused_w13_geglu(
    a: torch.Tensor,
    b: torch.Tensor,
    c: torch.Tensor,
    sorted_token_ids: torch.Tensor | None,
    expert_ids: torch.Tensor,
    num_tokens_post_padded: torch.Tensor,
    *,
    top_k: int,
    block_m: int,
    block_n: int,
    block_k: int,
    group_m: int,
    num_warps: int,
    num_stages: int,
    num_ctas: int | None = None,
) -> None:
    num_valid_tokens = a.shape[0] * top_k
    inter_dim = b.shape[1] // 2
    em = (
        sorted_token_ids.shape[0]
        if sorted_token_ids is not None
        else num_valid_tokens * block_m
    )
    if sorted_token_ids is not None and a.shape[0] < block_m:
        em = min(em, a.shape[0] * top_k * block_m)
    if (
        sorted_token_ids is not None
        and inter_dim % block_n == 0
        and b.shape[2] % block_k == 0
    ):
        persistent = num_ctas is not None
        grid = (
            (num_ctas,)
            if persistent
            else (triton.cdiv(em, block_m) * (inter_dim // block_n),)
        )
        fused_moe_w13_gated_fast_kernel[grid](
            a,
            b,
            c,
            sorted_token_ids,
            expert_ids,
            num_tokens_post_padded,
            inter_dim,
            b.shape[2],
            em,
            num_valid_tokens,
            a.stride(0),
            a.stride(1),
            b.stride(0),
            b.stride(2),
            b.stride(1),
            c.stride(1),
            c.stride(2),
            PERSISTENT=persistent,
            BLOCK_SIZE_M=block_m,
            BLOCK_SIZE_N=block_n,
            BLOCK_SIZE_K=block_k,
            GROUP_SIZE_M=group_m,
            top_k=top_k,
            compute_type=tl.bfloat16,
            NUM_EXPERTS=b.shape[0],
            ACTIVATION=W13_ACTIVATION_GEGLU,
            num_warps=num_warps,
            num_stages=num_stages,
            enable_fp_fusion=False,
        )
        return
    grid = (triton.cdiv(em, block_m) * triton.cdiv(inter_dim, block_n),)
    fused_moe_w13_geglu_kernel[grid](
        a,
        b,
        c,
        sorted_token_ids,
        expert_ids,
        num_tokens_post_padded,
        inter_dim,
        b.shape[2],
        em,
        num_valid_tokens,
        a.stride(0),
        a.stride(1),
        b.stride(0),
        b.stride(2),
        b.stride(1),
        c.stride(1),
        c.stride(2),
        naive_block_assignment=sorted_token_ids is None,
        BLOCK_SIZE_M=block_m,
        BLOCK_SIZE_N=block_n,
        BLOCK_SIZE_K=block_k,
        GROUP_SIZE_M=group_m,
        top_k=top_k,
        compute_type=tl.bfloat16,
        NUM_EXPERTS=b.shape[0],
        num_warps=num_warps,
        num_stages=num_stages,
        enable_fp_fusion=False,
    )


def _launch_w2_fast_gemm(
    a: torch.Tensor,
    b: torch.Tensor,
    c: torch.Tensor,
    topk_weights: torch.Tensor,
    sorted_token_ids: torch.Tensor | None,
    expert_ids: torch.Tensor,
    num_tokens_post_padded: torch.Tensor,
    *,
    mul_routed_weight: bool = True,
    block_m: int,
    block_n: int,
    block_k: int,
    group_m: int,
    num_warps: int,
    num_stages: int,
    num_ctas: int | None = None,
) -> None:
    if (
        sorted_token_ids is None
        or b.shape[1] % block_n != 0
        or b.shape[2] % block_k != 0
    ):
        _launch_configured_expert_gemm(
            a,
            b,
            c,
            topk_weights,
            sorted_token_ids,
            expert_ids,
            num_tokens_post_padded,
            mul_routed_weight=mul_routed_weight,
            top_k=1,
            block_m=block_m,
            block_n=block_n,
            block_k=block_k,
            group_m=group_m,
            num_warps=num_warps,
            num_stages=num_stages,
        )
        return
    num_valid_tokens = a.shape[0]
    em = sorted_token_ids.shape[0]
    if a.shape[0] < block_m:
        em = min(em, a.shape[0] * block_m)
    persistent = num_ctas is not None
    grid = (
        (num_ctas,)
        if persistent
        else (triton.cdiv(em, block_m) * (b.shape[1] // block_n),)
    )
    fused_moe_w2_fast_kernel[grid](
        a,
        b,
        c,
        topk_weights,
        sorted_token_ids,
        expert_ids,
        num_tokens_post_padded,
        b.shape[1],
        b.shape[2],
        em,
        num_valid_tokens,
        a.stride(0),
        a.stride(1),
        b.stride(0),
        b.stride(2),
        b.stride(1),
        c.stride(1),
        c.stride(2),
        PERSISTENT=persistent,
        BLOCK_SIZE_M=block_m,
        BLOCK_SIZE_N=block_n,
        BLOCK_SIZE_K=block_k,
        GROUP_SIZE_M=group_m,
        compute_type=tl.bfloat16,
        MUL_ROUTED_WEIGHT=mul_routed_weight,
        NUM_EXPERTS=b.shape[0],
        num_warps=num_warps,
        num_stages=num_stages,
        enable_fp_fusion=False,
    )


def _prefill_fused_forward(
    hidden_states: torch.Tensor,
    gate_up_weight: torch.Tensor,
    down_weight: torch.Tensor,
    topk_weights: torch.Tensor,
    topk_ids: torch.Tensor,
    sorted_token_ids: torch.Tensor,
    expert_ids: torch.Tensor,
    num_tokens_post_padded: torch.Tensor,
    *,
    block_m: int,
    block_n: int,
    group_m: int,
    num_warps: int,
    num_stages: int,
) -> torch.Tensor:
    m = hidden_states.shape[0]
    sms = max(1, sm_count(hidden_states.device))
    if block_m == 16:
        w13_cfg = dict(
            block_n=64, block_k=128, group_m=1, num_warps=4, num_stages=3,
            num_ctas=(2 * sms if m >= 48 else None),
        )
        w2_cfg = dict(
            block_n=(64 if m <= 32 else 128), block_k=64, group_m=1,
            num_warps=4, num_stages=4, num_ctas=None,
        )
    elif block_m == 64:
        if m <= 2048:
            w13_cfg = dict(
                block_n=64, block_k=64, group_m=8, num_warps=8, num_stages=3,
                num_ctas=(8 * sms if 256 <= m < 1024 else None),
            )
            w2_cfg = dict(block_n=128, block_k=64, group_m=8, num_warps=4, num_stages=3, num_ctas=None)
        else:
            w13_cfg = dict(block_n=64, block_k=64, group_m=8, num_warps=4, num_stages=3, num_ctas=None)
            w2_cfg = dict(block_n=128, block_k=64, group_m=8, num_warps=4, num_stages=3, num_ctas=None)
    elif block_m == 128:
        if m <= 16384:
            w13_cfg = dict(block_n=64, block_k=64, group_m=4, num_warps=8, num_stages=3, num_ctas=2 * sms)
            w2_cfg = dict(block_n=256, block_k=64, group_m=4, num_warps=8, num_stages=4, num_ctas=sms)
        else:
            w13_cfg = dict(block_n=64, block_k=64, group_m=4, num_warps=4, num_stages=3, num_ctas=2 * sms)
            w2_cfg = dict(block_n=256, block_k=64, group_m=8, num_warps=8, num_stages=4, num_ctas=sms)
    else:
        w13_cfg = dict(block_n=64, block_k=64, group_m=group_m, num_warps=num_warps, num_stages=num_stages, num_ctas=None)
        w2_cfg = dict(block_n=block_n, block_k=64, group_m=group_m, num_warps=num_warps, num_stages=num_stages, num_ctas=None)

    activated = torch.empty(
        (m, GEMMA4_26B_MOE_TOP_K, GEMMA4_26B_MOE_INTERMEDIATE_SIZE),
        dtype=torch.bfloat16,
        device=hidden_states.device,
    )
    _launch_fused_w13_geglu(
        hidden_states,
        gate_up_weight,
        activated,
        sorted_token_ids,
        expert_ids,
        num_tokens_post_padded,
        top_k=GEMMA4_26B_MOE_TOP_K,
        block_m=block_m,
        **w13_cfg,
    )
    routed_output = torch.empty(
        (m, GEMMA4_26B_MOE_TOP_K, GEMMA4_26B_MOE_HIDDEN_SIZE),
        dtype=torch.bfloat16,
        device=hidden_states.device,
    )
    _launch_w2_fast_gemm(
        activated.reshape(m * GEMMA4_26B_MOE_TOP_K, GEMMA4_26B_MOE_INTERMEDIATE_SIZE),
        down_weight,
        routed_output,
        topk_weights,
        sorted_token_ids,
        expert_ids,
        num_tokens_post_padded,
        mul_routed_weight=False,
        block_m=block_m,
        **w2_cfg,
    )
    return _gemma4_fast_weighted_sum8(routed_output, topk_weights, topk_ids)


def _complete_expert_forward_native_tiled_impl(
    hidden_states: torch.Tensor,
    gate_up_weight: torch.Tensor,
    down_weight: torch.Tensor,
    topk_weights: torch.Tensor,
    topk_ids: torch.Tensor,
    sorted_token_ids: torch.Tensor | None,
    expert_ids: torch.Tensor,
    num_tokens_post_padded: torch.Tensor,
    *,
    block_m: int,
    block_n: int,
    block_k: int,
    group_m: int,
    num_warps: int,
    num_stages: int,
) -> torch.Tensor:
    m = hidden_states.shape[0]
    if not m:
        return torch.empty_like(hidden_states)
    if _HAS_QUACK_SM100 and (m >= 2048 or (m >= 1024 and not is_sm103(hidden_states.device))):
        return _quack_sm100_forward(
            hidden_states,
            gate_up_weight,
            down_weight,
            topk_weights,
            topk_ids,
        )
    launch = dict(
        block_m=block_m,
        block_n=block_n,
        block_k=block_k,
        group_m=group_m,
        num_warps=num_warps,
        num_stages=num_stages,
    )
    if sorted_token_ids is not None and block_k == 64:
        return _prefill_fused_forward(
            hidden_states,
            gate_up_weight,
            down_weight,
            topk_weights,
            topk_ids,
            sorted_token_ids,
            expert_ids,
            num_tokens_post_padded,
            block_m=block_m,
            block_n=block_n,
            group_m=group_m,
            num_warps=num_warps,
            num_stages=num_stages,
        )
    activated = torch.empty(
        (m, GEMMA4_26B_MOE_TOP_K, GEMMA4_26B_MOE_INTERMEDIATE_SIZE),
        dtype=torch.bfloat16,
        device=hidden_states.device,
    )
    _launch_fused_w13_geglu(
        hidden_states,
        gate_up_weight,
        activated,
        sorted_token_ids,
        expert_ids,
        num_tokens_post_padded,
        top_k=GEMMA4_26B_MOE_TOP_K,
        block_m=block_m,
        block_n=min(64, block_n),
        block_k=block_k,
        group_m=group_m,
        num_warps=num_warps,
        num_stages=num_stages,
    )
    routed_output = torch.empty(
        (m, GEMMA4_26B_MOE_TOP_K, GEMMA4_26B_MOE_HIDDEN_SIZE),
        dtype=torch.bfloat16,
        device=hidden_states.device,
    )
    _launch_configured_expert_gemm(
        activated.reshape(
            m * GEMMA4_26B_MOE_TOP_K,
            GEMMA4_26B_MOE_INTERMEDIATE_SIZE,
        ),
        down_weight,
        routed_output,
        topk_weights,
        sorted_token_ids,
        expert_ids,
        num_tokens_post_padded,
        mul_routed_weight=False,
        top_k=1,
        **launch,
    )
    return _gemma4_fast_weighted_sum8(routed_output, topk_weights, topk_ids)


def gemma4_26b_a4b_complete_expert_forward_native_tiled(
    hidden_states: torch.Tensor,
    gate_up_weight: torch.Tensor,
    down_weight: torch.Tensor,
    topk_weights: torch.Tensor,
    topk_ids: torch.Tensor,
    sorted_token_ids: torch.Tensor | None,
    expert_ids: torch.Tensor,
    num_tokens_post_padded: torch.Tensor,
    *,
    block_m: int,
    block_n: int,
    block_k: int,
    group_m: int,
    num_warps: int,
    num_stages: int,
) -> torch.Tensor:
    """Use vLLM-style M-indexed expert tiles with exact visible pointwise ops.

    vLLM's fused GELU/multiply and expert-sum implementation differs from the
    qualified ATen path at rare BF16 values for large M.  The fused helpers preserve
    those BF16 edges and the ATen four-accumulator sum while retaining native
    tile/padding improvements.
    """
    _validate_complete_expert_forward(
        hidden_states,
        gate_up_weight,
        down_weight,
        topk_weights,
        topk_ids,
    )
    assignment_tensors = (expert_ids, num_tokens_post_padded)
    if sorted_token_ids is not None:
        assignment_tensors += (sorted_token_ids,)
    if any(t.dtype is not torch.int32 for t in assignment_tensors):
        raise RuntimeError("Gemma 4 native-tiled assignment requires INT32 buffers")
    if any(t.device != hidden_states.device for t in assignment_tensors):
        raise RuntimeError("Gemma 4 native-tiled assignment must share the input device")
    if any(not t.is_contiguous() for t in assignment_tensors):
        raise RuntimeError("Gemma 4 native-tiled assignment requires contiguous buffers")
    return _complete_expert_forward_native_tiled_impl(
        hidden_states,
        gate_up_weight,
        down_weight,
        topk_weights,
        topk_ids,
        sorted_token_ids,
        expert_ids,
        num_tokens_post_padded,
        block_m=block_m,
        block_n=block_n,
        block_k=block_k,
        group_m=group_m,
        num_warps=num_warps,
        num_stages=num_stages,
    )


def prepare_native_expert_assignment(
    topk_ids: torch.Tensor,
    block_m: int,
) -> tuple[torch.Tensor | None, torch.Tensor, torch.Tensor]:
    """Create E integer route-slot assignment at an explicit native tile height."""
    if block_m not in (16, 32, 64, 128):
        raise ValueError("unsupported Gemma native expert block_m")
    return gemma4_prepare_expert_assignment_for_block(topk_ids, block_m)


@torch.no_grad()
def gemma4_moe_native_schedule_forward(hidden, w13, w2, weights, ids):
    """No chunking or autograd; the training frontend owns those policies."""
    if hidden.ndim >= 1 and hidden.shape[0] >= 2048 and _HAS_QUACK_SM100:
        return gemma4_26b_a4b_complete_expert_forward(hidden, w13, w2, weights, ids)
    block_m, block_n, block_k, group_m, warps, stages = _native_expert_config(hidden.shape[0])
    assignment = prepare_native_expert_assignment(ids, block_m)
    return gemma4_26b_a4b_complete_expert_forward_native_tiled(
        hidden, w13, w2, weights, ids, *assignment,
        block_m=block_m, block_n=block_n, block_k=block_k,
        group_m=group_m, num_warps=warps, num_stages=stages,
    )


__all__ = [
    "GEMMA4_26B_MOE_BLOCK_SIZE_M",
    "GEMMA4_26B_MOE_BLOCK_SIZE_N",
    "GEMMA4_26B_MOE_BLOCK_SIZE_K",
    "GEMMA4_26B_MOE_GROUP_SIZE_M",
    "GEMMA4_26B_MOE_HIDDEN_SIZE",
    "GEMMA4_26B_MOE_INTERMEDIATE_SIZE",
    "GEMMA4_26B_MOE_NUM_EXPERTS",
    "GEMMA4_26B_MOE_SPLIT_K",
    "GEMMA4_26B_MOE_TOP_K",
    "gemma4_26b_a4b_complete_expert_forward",
    "gemma4_26b_a4b_complete_expert_forward_native_tiled",
    "gemma4_cast_expert_weights_bf16",
    "gemma4_moe_forward_with_state",
    "gemma4_moe_native_schedule_forward",
    "prepare_native_expert_assignment",
]
