# Copyright (c) 2026 ByteDance Ltd. and/or its affiliates
# SPDX-License-Identifier: MIT

"""Shared canonical FP8 / BF16 row-parallel TP binary-tree wrappers.

Strictly acyclic ``kernels/common/`` core unifying the identical row-parallel
virtual K-tree wrappers previously cloned across ``kernels/deepseek_v41/ep_tree.py``
and ``kernels/glm5/ep_tree.py``:
  - :func:`fp8_row_parallel_tree_forward`: SM100 DeepGEMM / CuTe FP8 W8A8 virtual
    K-tree row-parallel linear replaying ``tp_tree_leaves in (1, 2, 4, 8)``.
  - :func:`bf16_row_parallel_tree_forward`: SM100 BF16 virtual K-tree row-parallel
    linear with canonical-linear fast-path detection and explicit
    ``use_sm100_tp_tree`` override (preventing silent 8-iter Python slice fallbacks).
  - :func:`ensure_bf16_aligned16`: 16-byte-aligned contiguous BF16 helper.
"""

from __future__ import annotations

from collections.abc import Callable
from typing import Any

import torch

from .arch import is_sm100
from .fp8.linear import sm100_fp8_linear_forward
from .fp8.quant import FP8_BLOCK_SIZE, fp8_quantize_weight_128x128
from .fp8.tp_tree_cute import sm100_fp8_tp_tree_cute_forward
from .linear.tp_tree import tp_row_parallel_linear_local_forward
from .moe.ep_tree import SUPPORTED_TREE_LEAVES, canonical_bf16_tree_reduce


def ensure_bf16_aligned16(tensor: torch.Tensor) -> torch.Tensor:
    """Return a 16-byte-aligned contiguous BF16 tensor."""
    t = (
        tensor
        if (tensor.dtype is torch.bfloat16 and tensor.is_contiguous())
        else tensor.to(torch.bfloat16).contiguous()
    )
    if (t.data_ptr() & 15) != 0:
        t = t.clone(memory_format=torch.contiguous_format)
    return t


def fp8_row_parallel_tree_forward(
    x_2d: torch.Tensor,
    weight: torch.Tensor,
    *,
    tp_tree_leaves: int,
    use_ue8m0: bool = True,
    model_label: str = "SM100",
) -> torch.Tensor:
    """Compute 0-ULP FP8 W8A8 row-parallel linear replaying ``tp_tree_leaves`` TP ranks."""
    leaves = int(tp_tree_leaves)
    if leaves not in SUPPORTED_TREE_LEAVES:
        raise ValueError(
            f"{model_label} tp_tree_leaves must be in {SUPPORTED_TREE_LEAVES}, got {leaves}"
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
            f"{model_label} FP8 row-parallel tree requires K={k} divisible by "
            f"{leaves} * {FP8_BLOCK_SIZE}"
        )
    if n < 64 or (n % 64) != 0:
        raise ValueError(
            f"{model_label} FP8 row-parallel tree requires N >= 64 and N % 64 == 0, got N={n}"
        )
    x_bf16 = (
        x_2d
        if (x_2d.dtype is torch.bfloat16 and x_2d.is_contiguous())
        else x_2d.to(torch.bfloat16).contiguous()
    )
    out_2d = torch.empty((m, n), dtype=torch.bfloat16, device=x_bf16.device)
    return sm100_fp8_tp_tree_cute_forward(x_bf16, weight, out_2d, tp_size=leaves)


def bf16_row_parallel_tree_forward(
    x_2d: torch.Tensor,
    weight: torch.Tensor,
    *,
    tp_tree_leaves: int,
    bf16_linear_fn: Callable[[torch.Tensor, torch.Tensor], torch.Tensor] | None = None,
    use_sm100_tp_tree: bool | None = None,
    canonical_linear_attr: str | None = None,
    canonical_linear_name: str | None = None,
    model_label: str = "SM100",
    caller_name: str = "bf16_row_parallel_tree_forward",
    is_sm100_fn: Callable[[Any], bool] | None = None,
    ensure_aligned_fn: Callable[[torch.Tensor], torch.Tensor] | None = None,
    tp_local_forward_fn: Callable[..., torch.Tensor] | None = None,
) -> torch.Tensor:
    """Compute 0-ULP BF16 row-parallel linear replaying ``tp_tree_leaves`` TP ranks."""
    leaves = int(tp_tree_leaves)
    if leaves not in SUPPORTED_TREE_LEAVES:
        raise ValueError(
            f"{model_label} tp_tree_leaves must be in {SUPPORTED_TREE_LEAVES}, got {leaves}"
        )

    align_fn = ensure_bf16_aligned16 if ensure_aligned_fn is None else ensure_aligned_fn
    local_fwd_fn = (
        tp_row_parallel_linear_local_forward
        if tp_local_forward_fn is None
        else tp_local_forward_fn
    )
    sm100_check = is_sm100 if is_sm100_fn is None else is_sm100_fn

    if leaves == 1:
        if bf16_linear_fn is not None:
            return bf16_linear_fn(x_2d, weight)
        x_bf16 = align_fn(x_2d)
        w_bf16 = align_fn(weight)
        return local_fwd_fn(x_bf16, w_bf16, num_leaves=2, tp_size=2)

    k = int(x_2d.shape[-1])
    n = int(weight.shape[0])
    if k % leaves != 0:
        raise ValueError(f"{model_label} BF16 row-parallel tree requires K={k} divisible by {leaves}")
    k_leaf = k // leaves

    if use_sm100_tp_tree is not None:
        allow_sm100_fast_path = bool(use_sm100_tp_tree)
    elif bf16_linear_fn is None:
        allow_sm100_fast_path = True
    else:
        has_attr = bool(
            canonical_linear_attr and getattr(bf16_linear_fn, canonical_linear_attr, False)
        )
        has_name = bool(
            canonical_linear_name and getattr(bf16_linear_fn, "__name__", "") == canonical_linear_name
        )
        allow_sm100_fast_path = has_attr or has_name

    use_shared_tp_tree = (
        x_2d.is_cuda
        and weight.is_cuda
        and x_2d.device == weight.device
        and sm100_check(x_2d.device)
        and (k_leaf % 16) == 0
        and n > 0
        and (n % 8) == 0
        and allow_sm100_fast_path
    )
    if use_shared_tp_tree:
        x_bf16 = align_fn(x_2d)
        w_bf16 = align_fn(weight)
        return local_fwd_fn(
            x_bf16,
            w_bf16,
            num_leaves=leaves,
            tp_size=1,
        )

    if bf16_linear_fn is None:
        raise RuntimeError(
            f"{caller_name} requires SM100 CUDA tensors or bf16_linear_fn"
        )
    partials: list[torch.Tensor] = []
    for r in range(leaves):
        s = r * k_leaf
        e = s + k_leaf
        partials.append(bf16_linear_fn(x_2d[:, s:e].contiguous(), weight[:, s:e].contiguous()))
    return canonical_bf16_tree_reduce(partials)


__all__ = [
    "SUPPORTED_TREE_LEAVES",
    "bf16_row_parallel_tree_forward",
    "ensure_bf16_aligned16",
    "fp8_row_parallel_tree_forward",
]
