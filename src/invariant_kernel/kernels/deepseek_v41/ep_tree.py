# Copyright (c) 2026 ByteDance Ltd. and/or its affiliates
# SPDX-License-Identifier: MIT

"""Canonical TP/EP binary-tree reduction entrypoints for DeepSeek-V4.1 0-ULP RL parity.

Delegates all device execution to shared SM100 cores under ``kernels/common/``:
- FP8 & BF16 virtual K-tree row-parallel linear -> :mod:`invariant_kernel.kernels.common.ep_tree`
  (backed by ``kernels/common/fp8/tp_tree_cute.py`` and ``kernels/common/linear/tp_tree.py``).
- ``K=6`` routed MoE virtual-EP leaf combine -> :mod:`invariant_kernel.kernels.common.fp8.moe`
  (``sm100_fp8_combine_k6_ep_tree``, exact ``((p0+p1)+(p2+p3))+(p4+p5)`` per leaf + BF16 binary tree).
- Canonical BF16 binary-tree reduction -> :mod:`invariant_kernel.kernels.common.moe.ep_tree`.
"""

from __future__ import annotations

import torch

from invariant_kernel.kernels.common.arch import is_sm100
from invariant_kernel.kernels.common.ep_tree import (
    bf16_row_parallel_tree_forward,
    ensure_bf16_aligned16 as _ensure_bf16_aligned16,
    fp8_row_parallel_tree_forward,
)
from invariant_kernel.kernels.common.fp8.moe import sm100_fp8_combine_k6_ep_tree
from invariant_kernel.kernels.common.linear.tp_tree import (
    tp_row_parallel_linear_local_forward,
)
from invariant_kernel.kernels.common.moe.ep_tree import (
    SUPPORTED_TREE_LEAVES as SUPPORTED_DSV41_TREE_LEAVES,
    canonical_bf16_tree_reduce,
)
from invariant_kernel.kernels.common.moe.sm100_swiglu import (
    SUPPORTED_EP_TREE_LEAVES as SUPPORTED_DSV41_EP_TREE_LEAVES,
)


def dsv41_canonical_bf16_tree_reduce(leaves: list[torch.Tensor]) -> torch.Tensor:
    """Reduce ``1, 2, 4, or 8`` BF16 leaf tensors in canonical SymmP2P binary-tree order."""
    return canonical_bf16_tree_reduce(leaves)


def dsv41_fp8_row_parallel_tree_forward(
    x_2d: torch.Tensor,
    weight: torch.Tensor,
    *,
    tp_tree_leaves: int,
    use_ue8m0: bool = True,
) -> torch.Tensor:
    """Compute 0-ULP FP8 W8A8 row-parallel linear replaying ``tp_tree_leaves`` TP ranks."""
    return fp8_row_parallel_tree_forward(
        x_2d,
        weight,
        tp_tree_leaves=tp_tree_leaves,
        use_ue8m0=use_ue8m0,
        model_label="DeepSeek-V4.1",
    )


def dsv41_bf16_row_parallel_tree_forward(
    x_2d: torch.Tensor,
    weight: torch.Tensor,
    *,
    tp_tree_leaves: int,
    bf16_linear_fn=None,
    use_sm100_tp_tree: bool | None = None,
) -> torch.Tensor:
    """Compute 0-ULP BF16 row-parallel linear replaying ``tp_tree_leaves`` TP ranks."""
    return bf16_row_parallel_tree_forward(
        x_2d,
        weight,
        tp_tree_leaves=tp_tree_leaves,
        bf16_linear_fn=bf16_linear_fn,
        use_sm100_tp_tree=use_sm100_tp_tree,
        canonical_linear_attr="_is_canonical_dsv41_bf16_linear",
        canonical_linear_name="deepseek_v41_bf16_linear_forward",
        model_label="DeepSeek-V4.1",
        caller_name="dsv41_bf16_row_parallel_tree_forward",
        is_sm100_fn=is_sm100,
        ensure_aligned_fn=_ensure_bf16_aligned16,
        tp_local_forward_fn=tp_row_parallel_linear_local_forward,
    )


def dsv41_combine_k6_ep_tree(
    y_rows: torch.Tensor,
    inv_perm: torch.Tensor | None,
    topk_ids: torch.Tensor,
    topk_weights: torch.Tensor,
    out: torch.Tensor | None = None,
    *,
    num_experts: int,
    ep_tree_leaves: int = 8,
    shared_leaves: torch.Tensor | None = None,
    expert_offset: int = 0,
) -> torch.Tensor:
    """Combine ``K=6`` routed MoE outputs across ``ep_tree_leaves in (2, 4, 8)`` virtual EP leaves.

    Matches 8-rank vLLM P2P tree reduction (``TP=8 + EP=8``) at exact ``0-ULP`` on 1 GPU:
    within each virtual leaf, accumulates ``((p0+p1)+(p2+p3))+(p4+p5)`` in non-fused FP32,
    canonicalizes ``-0.0 -> +0.0``, rounds to BF16, optionally adds ``shared_leaves[leaf]``,
    and reduces leaves in canonical BF16 binary-tree order.
    """
    leaves = int(ep_tree_leaves)
    if leaves not in SUPPORTED_DSV41_EP_TREE_LEAVES:
        raise ValueError(
            f"dsv41_combine_k6_ep_tree requires ep_tree_leaves in {SUPPORTED_DSV41_EP_TREE_LEAVES}, got {leaves}"
        )
    return sm100_fp8_combine_k6_ep_tree(
        y_rows,
        inv_perm,
        topk_ids,
        topk_weights,
        out,
        num_experts=num_experts,
        ep_tree_leaves=leaves,
        shared_leaves=shared_leaves,
        expert_offset=expert_offset,
    )


__all__ = [
    "SUPPORTED_DSV41_EP_TREE_LEAVES",
    "SUPPORTED_DSV41_TREE_LEAVES",
    "dsv41_bf16_row_parallel_tree_forward",
    "dsv41_canonical_bf16_tree_reduce",
    "dsv41_combine_k6_ep_tree",
    "dsv41_fp8_row_parallel_tree_forward",
]
