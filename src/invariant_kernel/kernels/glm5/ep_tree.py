# Copyright (c) 2026 ByteDance Ltd. and/or its affiliates
# SPDX-License-Identifier: MIT

"""Canonical TP/EP binary-tree reduction entrypoints for GLM-5.3 0-ULP RL parity.

Delegates all device execution to shared SM100 cores under ``kernels/common/``:
- FP8 virtual K-tree row-parallel linear -> :mod:`invariant_kernel.kernels.common.fp8.tp_tree_cute`
  (zero BF16 partial HBM materialization and single-pass weight quantization).
- BF16 virtual K-tree row-parallel linear -> :mod:`invariant_kernel.kernels.common.linear.tp_tree`
  (bounded <= 40 MiB local leaf scratch).
- K=8 routed MoE virtual-EP leaf combine -> :mod:`invariant_kernel.kernels.common.moe.sm100_swiglu`.
- Canonical BF16 binary-tree reduction -> :mod:`invariant_kernel.kernels.common.dist_p2p`.
"""

from __future__ import annotations

import torch

from invariant_kernel.kernels.common.arch import is_sm100
from invariant_kernel.kernels.common.dist_p2p import canonical_bf16_tree_reduce
from invariant_kernel.kernels.common.fp8.linear import sm100_fp8_linear_forward
from invariant_kernel.kernels.common.fp8.quant import (
    FP8_BLOCK_SIZE,
    fp8_quantize_weight_128x128,
)
from invariant_kernel.kernels.common.fp8.tp_tree_cute import (
    sm100_fp8_tp_tree_cute_forward,
)
from invariant_kernel.kernels.common.linear.tp_tree import (
    tp_row_parallel_linear_local_forward,
)
from invariant_kernel.kernels.common.moe.sm100_swiglu import (
    SUPPORTED_EP_TREE_LEAVES as SUPPORTED_GLM5_EP_TREE_LEAVES,
    sm100_swiglu_moe_combine_slots,
)

SUPPORTED_GLM5_TREE_LEAVES: tuple[int, ...] = (1, 2, 4, 8)


def glm5_canonical_bf16_tree_reduce(leaves: list[torch.Tensor]) -> torch.Tensor:
    """Reduce ``1, 2, 4, or 8`` BF16 leaf tensors in canonical SymmP2P binary-tree order."""
    n = len(leaves)
    if n not in SUPPORTED_GLM5_TREE_LEAVES:
        raise ValueError(
            f"GLM-5.3 canonical BF16 tree reduce requires 1, 2, 4, or 8 leaves, got {n}"
        )
    if n == 1:
        return leaves[0]
    first = leaves[0]
    if first.is_cuda and first.dtype is torch.bfloat16 and first.ndim == 2:
        return canonical_bf16_tree_reduce(torch.stack(leaves, dim=0).contiguous())
    if n == 2:
        return leaves[0] + leaves[1]
    if n == 4:
        return (leaves[0] + leaves[1]) + (leaves[2] + leaves[3])
    lo = (leaves[0] + leaves[1]) + (leaves[2] + leaves[3])
    hi = (leaves[4] + leaves[5]) + (leaves[6] + leaves[7])
    return lo + hi


def glm5_fp8_row_parallel_tree_forward(
    x_2d: torch.Tensor,
    weight: torch.Tensor,
    *,
    tp_tree_leaves: int,
    use_ue8m0: bool = True,
) -> torch.Tensor:
    """Compute 0-ULP FP8 W8A8 row-parallel linear replaying ``tp_tree_leaves`` TP ranks."""
    leaves = int(tp_tree_leaves)
    if leaves not in SUPPORTED_GLM5_TREE_LEAVES:
        raise ValueError(
            f"GLM-5.3 tp_tree_leaves must be in {SUPPORTED_GLM5_TREE_LEAVES}, got {leaves}"
        )
    if not use_ue8m0:
        raise ValueError(
            "SM100 DeepGEMM FP8 W8A8 requires UE8M0 hardware scales (use_ue8m0=True); "
            "unpacked FP32 scales are unsupported on SM100"
        )
    if leaves == 1:
        w_q, w_s = fp8_quantize_weight_128x128(
            weight,
            use_ue8m0=use_ue8m0,
            round_bf16=True,
            transform_for_deepgemm=True,
        )
        return sm100_fp8_linear_forward(x_2d, w_q, w_s, use_ue8m0=use_ue8m0)

    m, k = int(x_2d.shape[0]), int(x_2d.shape[1])
    n = int(weight.shape[0])
    if k % leaves != 0 or (k // leaves) % FP8_BLOCK_SIZE != 0:
        raise ValueError(
            f"GLM-5.3 FP8 row-parallel tree requires K={k} divisible by "
            f"{leaves} * {FP8_BLOCK_SIZE}"
        )
    if n < 64 or (n % 64) != 0:
        raise ValueError(
            f"GLM-5.3 FP8 row-parallel tree requires N >= 64 and N % 64 == 0, got N={n}"
        )
    x_bf16 = (
        x_2d
        if (x_2d.dtype is torch.bfloat16 and x_2d.is_contiguous())
        else x_2d.to(torch.bfloat16).contiguous()
    )
    out_2d = torch.empty((m, n), dtype=torch.bfloat16, device=x_bf16.device)
    return sm100_fp8_tp_tree_cute_forward(x_bf16, weight, out_2d, tp_size=leaves)


def _ensure_bf16_aligned16(tensor: torch.Tensor) -> torch.Tensor:
    t = (
        tensor
        if (tensor.dtype is torch.bfloat16 and tensor.is_contiguous())
        else tensor.to(torch.bfloat16).contiguous()
    )
    if (t.data_ptr() & 15) != 0:
        t = t.clone(memory_format=torch.contiguous_format)
    return t


def glm5_bf16_row_parallel_tree_forward(
    x_2d: torch.Tensor,
    weight: torch.Tensor,
    *,
    tp_tree_leaves: int,
    bf16_linear_fn=None,
) -> torch.Tensor:
    """Compute 0-ULP BF16 row-parallel linear replaying ``tp_tree_leaves`` TP ranks."""
    leaves = int(tp_tree_leaves)
    if leaves not in SUPPORTED_GLM5_TREE_LEAVES:
        raise ValueError(
            f"GLM-5.3 tp_tree_leaves must be in {SUPPORTED_GLM5_TREE_LEAVES}, got {leaves}"
        )
    if leaves == 1:
        if bf16_linear_fn is not None:
            return bf16_linear_fn(x_2d, weight)
        x_bf16 = _ensure_bf16_aligned16(x_2d)
        w_bf16 = _ensure_bf16_aligned16(weight)
        return tp_row_parallel_linear_local_forward(x_bf16, w_bf16, num_leaves=2, tp_size=2)

    k = int(x_2d.shape[-1])
    n = int(weight.shape[0])
    if k % leaves != 0:
        raise ValueError(f"GLM-5.3 BF16 row-parallel tree requires K={k} divisible by {leaves}")
    k_leaf = k // leaves

    use_shared_tp_tree = (
        x_2d.is_cuda
        and weight.is_cuda
        and x_2d.device == weight.device
        and is_sm100(x_2d.device)
        and (k_leaf % 16) == 0
        and n > 0
        and (n % 8) == 0
        and (
            bf16_linear_fn is None
            or getattr(bf16_linear_fn, "__name__", "") == "glm5_bf16_linear_forward"
        )
    )
    if use_shared_tp_tree:
        x_bf16 = _ensure_bf16_aligned16(x_2d)
        w_bf16 = _ensure_bf16_aligned16(weight)
        return tp_row_parallel_linear_local_forward(
            x_bf16,
            w_bf16,
            num_leaves=leaves,
            tp_size=1,
        )

    if bf16_linear_fn is None:
        raise RuntimeError(
            "glm5_bf16_row_parallel_tree_forward requires SM100 CUDA tensors or bf16_linear_fn"
        )
    partials: list[torch.Tensor] = []
    for r in range(leaves):
        s = r * k_leaf
        e = s + k_leaf
        partials.append(bf16_linear_fn(x_2d[:, s:e].contiguous(), weight[:, s:e].contiguous()))
    return glm5_canonical_bf16_tree_reduce(partials)


def glm5_combine_k8_ep_tree(
    y_rows: torch.Tensor,
    inv_perm: torch.Tensor | None,
    topk_ids: torch.Tensor,
    topk_weights: torch.Tensor,
    out: torch.Tensor | None = None,
    *,
    num_experts: int,
    ep_tree_leaves: int,
) -> torch.Tensor:
    """Combine ``K=8`` routed MoE outputs across ``ep_tree_leaves in (2, 4, 8)`` virtual EP leaves."""
    leaves = int(ep_tree_leaves)
    if leaves not in (2, 4, 8):
        raise ValueError(
            f"glm5_combine_k8_ep_tree requires ep_tree_leaves in (2, 4, 8), got {leaves}"
        )
    top_k = int(topk_ids.shape[1])
    if top_k != 8:
        raise ValueError(f"glm5_combine_k8_ep_tree requires top_k=8, got {top_k}")
    if int(num_experts) % leaves != 0:
        raise ValueError(
            f"num_experts={num_experts} must be divisible by ep_tree_leaves={leaves}"
        )
    y_c = y_rows if y_rows.is_contiguous() else y_rows.contiguous()
    ids_c = (
        topk_ids
        if (topk_ids.dtype is torch.int32 and topk_ids.is_contiguous())
        else topk_ids.to(torch.int32).contiguous()
    )
    w_c = (
        topk_weights
        if (topk_weights.dtype is torch.float32 and topk_weights.is_contiguous())
        else topk_weights.to(torch.float32).contiguous()
    )
    inv_c = (
        (
            inv_perm
            if (inv_perm.dtype is torch.int32 and inv_perm.is_contiguous())
            else inv_perm.to(torch.int32).contiguous()
        )
        if inv_perm is not None
        else None
    )
    return sm100_swiglu_moe_combine_slots(
        y_c,
        w_c,
        ids_c,
        int(num_experts),
        expert_offset=0,
        inverse=inv_c,
        out=out,
        ep_tree_leaves=leaves,
    )


__all__ = [
    "SUPPORTED_GLM5_EP_TREE_LEAVES",
    "SUPPORTED_GLM5_TREE_LEAVES",
    "glm5_bf16_row_parallel_tree_forward",
    "glm5_canonical_bf16_tree_reduce",
    "glm5_combine_k8_ep_tree",
    "glm5_fp8_row_parallel_tree_forward",
]
