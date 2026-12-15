# Copyright (c) 2026 ByteDance Ltd. and/or its affiliates
# SPDX-License-Identifier: MIT

"""Shared Gemma 4 26B-A4B deterministic routing arithmetic.

This module owns the device arithmetic shared by rollout and training.  Engine
frontends remain responsible for their physical tensor layout, output index
dtype, autograd, and lifecycle integration.

Qualified production scope is intentionally narrow: B200/SM100, TP=1, FP32
router logits with 128 experts and top-8 routing.  The PyTorch implementation
is a semantic reference for CPU tests; it is not an invariant production
provider.
"""

from __future__ import annotations

import torch
import triton
import triton.language as tl

from ...common.arch import is_sm100

GEMMA4_26B_NUM_EXPERTS = 128
GEMMA4_26B_TOP_K = 8


@triton.jit
def _gemma4_routing_kernel(
    gating_ptr,
    per_expert_scale_ptr,
    topk_weights_ptr,
    topk_ids_ptr,
    E: tl.constexpr,
    K: tl.constexpr,
    BLOCK_E: tl.constexpr,
):
    pid = tl.program_id(0).to(tl.int64)
    offs_e = tl.arange(0, BLOCK_E)
    valid = offs_e < E

    logits = tl.load(
        gating_ptr + pid * E + offs_e,
        mask=valid,
        other=-float("inf"),
    ).to(tl.float32)
    max_l = tl.max(logits, axis=0)

    # Map float32 bits to ascending-sortable keys, then use the expert id as
    # the deterministic tie-breaker.  This is the rollout-reference ordering.
    min32 = -2147483648
    logit_bits = logits.to(tl.int32, bitcast=True)
    sign_b = logit_bits >> 31
    key = tl.where(sign_b == 0, logit_bits ^ -1, logit_bits ^ min32)
    key = tl.where(valid, key, 0x7FFFFFFF)
    sk64 = key.to(tl.int64) & 0x00000000FFFFFFFF
    packed = (sk64 << 32) | offs_e.to(tl.int64)
    sorted_p = tl.sort(packed, descending=False)

    all_keys = ((sorted_p >> 32) & 0x00000000FFFFFFFF).to(tl.int32)
    all_ids = (sorted_p & 0x00000000FFFFFFFF).to(tl.int32)
    sign_k = all_keys >> 31
    all_bits = tl.where(sign_k < 0, all_keys ^ -1, all_keys ^ min32)
    all_logits = all_bits.to(tl.float32, bitcast=True)

    all_raw_exp = tl.math.exp2(
        (all_logits - max_l) * 1.4426950408889634
    )
    top_mask = offs_e < K
    renorm_raw = tl.sum(tl.where(top_mask, all_raw_exp, 0.0), axis=0)
    renorm_raw = tl.where(renorm_raw > 0.0, renorm_raw, 1.0)
    inv_renorm = 1.0 / renorm_raw

    all_scales = tl.load(
        per_expert_scale_ptr + all_ids.to(tl.int64),
        mask=top_mask,
        other=1.0,
    ).to(tl.float32)
    all_weights = (all_raw_exp * inv_renorm * all_scales).to(tl.float32)

    base_off = pid * K + offs_e
    tl.store(topk_ids_ptr + base_off, all_ids, mask=top_mask)
    tl.store(topk_weights_ptr + base_off, all_weights, mask=top_mask)


def _validate_target_inputs(
    router_logits: torch.Tensor,
    per_expert_scale: torch.Tensor,
) -> None:
    if router_logits.ndim != 2:
        raise ValueError("Gemma 4 router logits must be a 2D [tokens, experts] tensor")
    if router_logits.shape[1] != GEMMA4_26B_NUM_EXPERTS:
        raise ValueError(
            "Gemma 4 26B-A4B routing requires exactly 128 experts; "
            f"got {router_logits.shape[1]}"
        )
    if router_logits.dtype is not torch.float32:
        raise ValueError("Gemma 4 invariant routing requires FP32 router logits")
    if tuple(per_expert_scale.shape) != (GEMMA4_26B_NUM_EXPERTS,):
        raise ValueError("Gemma 4 per-expert scale must have shape [128]")
    if router_logits.device != per_expert_scale.device:
        raise ValueError("router logits and per-expert scale must share a device")


def gemma4_26b_a4b_routing_forward(
    router_logits: torch.Tensor,
    per_expert_scale: torch.Tensor,
    *,
    num_warps: int = 1,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Run the deterministic top-8 routing kernel used by rollout.

    Returns FP32 route weights and INT32 expert ids, both shaped ``[T, 8]``.
    The function is forward-only; training must add an autograd adapter in its
    operator layer without changing this forward arithmetic.
    """

    _validate_target_inputs(router_logits, per_expert_scale)
    if not router_logits.is_cuda:
        raise ValueError("Gemma 4 invariant routing supports only CUDA")
    if not is_sm100(router_logits.device):
        raise ValueError("Gemma 4 invariant routing supports only B200/SM100")

    logits = router_logits.contiguous()
    scales = per_expert_scale.contiguous()
    tokens = logits.shape[0]
    weights = torch.empty(
        tokens,
        GEMMA4_26B_TOP_K,
        dtype=torch.float32,
        device=logits.device,
    )
    ids = torch.empty(
        tokens,
        GEMMA4_26B_TOP_K,
        dtype=torch.int32,
        device=logits.device,
    )
    if tokens == 0:
        return weights, ids

    from ...common.moe.sm100_routing import (
        can_use_sm100_gemma4_routing,
        sm100_gemma4_routing_into,
    )

    if can_use_sm100_gemma4_routing(logits, scales, weights, ids):
        sm100_gemma4_routing_into(logits, scales, weights, ids)
    else:
        _gemma4_routing_kernel[(tokens,)](
            logits,
            scales,
            weights,
            ids,
            GEMMA4_26B_NUM_EXPERTS,
            GEMMA4_26B_TOP_K,
            triton.next_power_of_2(GEMMA4_26B_NUM_EXPERTS),
            num_warps=num_warps,
        )
    return weights, ids


def gemma4_26b_a4b_routing_reference(
    router_logits: torch.Tensor,
    per_expert_scale: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Semantic CPU/GPU reference with the same ordered top-k contract.

    This path is intended for operator contract tests.  It must not be used as
    evidence for kernel-level batch or P/D invariance.
    """

    _validate_target_inputs(router_logits, per_expert_scale)
    sorted_logits, sorted_ids = torch.sort(
        router_logits,
        dim=-1,
        descending=True,
        stable=True,
    )
    top_logits = sorted_logits[:, :GEMMA4_26B_TOP_K]
    top_ids = sorted_ids[:, :GEMMA4_26B_TOP_K]
    top_probabilities = torch.softmax(top_logits, dim=-1)
    weights = top_probabilities * per_expert_scale[top_ids].float()
    return weights.float(), top_ids.to(torch.int32)


__all__ = [
    "GEMMA4_26B_NUM_EXPERTS",
    "GEMMA4_26B_TOP_K",
    "gemma4_26b_a4b_routing_forward",
    "gemma4_26b_a4b_routing_reference",
]
