# Copyright (c) 2026 ByteDance Ltd. and/or its affiliates
# SPDX-License-Identifier: MIT

"""Qwen3.8 SM100 FP8 W8A8 MoE composition (BF16 router/shared + DeepGEMM FP8 experts).

Reuses Qwen3.8's canonical BF16 router and shared-expert helpers from
:mod:`.moe_complete` while dispatching routed experts through SM100 FP8 W8A8
(:mod:`..common.fp8.moe`), preserving exact 0-ULP parity between single-GPU
``ep_tree_leaves in {4, 8}`` complete forward and simulated multi-rank rollout
leaves (including padded rows).
"""

from __future__ import annotations

from typing import Any

import torch

from ..common.arch import is_sm100
from ..common.fp8.moe import (
    fp8_moe_prepare_expert_weights,
    sm100_fp8_swiglu_moe_forward,
    sm100_fp8_swiglu_moe_forward_with_state,
)
from ..common.fp8.quant import dequant_fp8_weight_blocks as _dequant_fp8_weight_blocks
from ..common.moe.ep_all2all import ep_all2all_moe_forward
from ..common.moe.triton_sort import sm100_cast_expert_weights_bf16
from .moe import QWEN38_MOE_STRUCTURAL_MAX_TOKENS
from .moe_complete import (
    SUPPORTED_EP_SIZES,
    _compute_shared_ep_leaves,
    _compute_unsharded_shared,
    _empty,
    _infer_moe_geometry,
    _resolve_complete_ep_tree_leaves,
    _resolve_ep_geometry,
    _validate,
    _validate_padding_mask,
    qwen38_route,
)
from .spec import MoeGeometry


def _validate_fp8_local_inputs(
    x: torch.Tensor,
    router: torch.Tensor,
    w13_fp8: torch.Tensor,
    w13_scale: torch.Tensor,
    w2_fp8: torch.Tensor,
    w2_scale: torch.Tensor,
    gate: torch.Tensor,
    up: torch.Tensor,
    down: torch.Tensor,
    scalar_gate: torch.Tensor,
    *,
    local_experts: int,
    shared_inter: int,
    max_tokens: int | None,
    use_ue8m0: bool,
) -> MoeGeometry:
    if not use_ue8m0:
        raise ValueError(
            "SM100 DeepGEMM FP8 W8A8 MoE requires UE8M0 hardware scales (use_ue8m0=True); "
            "unpacked FP32 scales are unsupported on SM100"
        )
    moe_geom = _infer_moe_geometry(router)
    h = moe_geom.hidden_size
    inter = moe_geom.intermediate_size
    limit = QWEN38_MOE_STRUCTURAL_MAX_TOKENS if max_tokens is None else int(max_tokens)
    if (
        x.ndim != 2
        or x.shape[1] != h
        or not x.is_contiguous()
        or x.dtype != torch.bfloat16
        or not x.is_cuda
        or not is_sm100(x.device)
        or not 0 <= x.shape[0] <= limit <= QWEN38_MOE_STRUCTURAL_MAX_TOKENS
    ):
        raise ValueError("invalid Q38 FP8 MoE input/capacity")

    bf16_checks = (
        (router, (moe_geom.num_experts, h)),
        (gate, (shared_inter, h)),
        (up, (shared_inter, h)),
        (down, (h, shared_inter)),
        (scalar_gate, (1, h)),
    )
    if any(
        p.shape != shape
        or p.dtype != torch.bfloat16
        or p.device != x.device
        or not p.is_contiguous()
        for p, shape in bf16_checks
    ):
        raise ValueError("Q38 FP8 MoE requires canonical BF16 router and shared Parameters")

    if (
        w13_fp8.shape != (local_experts, 2 * inter, h)
        or w2_fp8.shape != (local_experts, h, inter)
        or w13_fp8.dtype is not torch.float8_e4m3fn
        or w2_fp8.dtype is not torch.float8_e4m3fn
        or w13_fp8.device != x.device
        or w2_fp8.device != x.device
        or not w13_fp8.is_contiguous()
        or not w2_fp8.is_contiguous()
    ):
        raise ValueError("Q38 FP8 MoE requires contiguous CUDA float8_e4m3fn routed weights")

    if (
        w13_scale.dtype is not torch.int32
        or w2_scale.dtype is not torch.int32
        or w13_scale.device != x.device
        or w2_scale.device != x.device
    ):
        raise ValueError("Q38 FP8 MoE requires CUDA int32 UE8M0 expert scale tensors")
    return moe_geom


def _validate_fp8_complete_inputs(
    x: torch.Tensor,
    router: torch.Tensor,
    w13: Any,
    w2: Any,
    gate: torch.Tensor,
    up: torch.Tensor,
    down: torch.Tensor,
    scalar_gate: torch.Tensor,
    *,
    max_tokens: int | None,
    ep_tree_leaves: int | None,
    use_ue8m0: bool,
) -> tuple[MoeGeometry, int]:
    moe_geom = _infer_moe_geometry(router)
    resolved_leaves = _resolve_complete_ep_tree_leaves(
        moe_geom, ep_tree_leaves, label="Q38 FP8 complete MoE"
    )
    if not use_ue8m0:
        raise ValueError(
            "SM100 DeepGEMM FP8 W8A8 MoE requires UE8M0 hardware scales (use_ue8m0=True); "
            "unpacked FP32 scales are unsupported on SM100"
        )
    if (
        isinstance(w13, torch.Tensor)
        and isinstance(w2, torch.Tensor)
        and w13.dtype is torch.bfloat16
        and w2.dtype is torch.bfloat16
    ):
        _validate(
            x,
            (router, w13, w2, gate, up, down, scalar_gate),
            max_tokens,
            local=False,
        )
        if not is_sm100(x.device):
            raise RuntimeError("Q38 FP8 complete MoE requires SM100 CUDA tensors")
        return moe_geom, resolved_leaves

    h = moe_geom.hidden_size
    inter = moe_geom.intermediate_size
    num_e = moe_geom.num_experts
    shared_i = moe_geom.shared_intermediate
    # Support FP32 weights or VeOmni duck-typed FP8ExpertWeight (qdata + scale) cleanly.
    for weight, expected_shape in (
        (w13, (num_e, 2 * inter, h)),
        (w2, (num_e, h, inter)),
    ):
        w_tensor = (
            weight.qdata
            if (hasattr(weight, "qdata") and hasattr(weight, "scale"))
            else weight
        )
        if not isinstance(w_tensor, torch.Tensor):
            raise TypeError(f"Unsupported Q38 FP8 expert weight type {type(weight)!r}")
        if tuple(w_tensor.shape) != expected_shape or w_tensor.device != x.device:
            raise ValueError(
                f"Q38 FP8 complete MoE expert weight must have shape {expected_shape} on {x.device}, "
                f"got shape={tuple(w_tensor.shape)} device={w_tensor.device}"
            )
    limit = QWEN38_MOE_STRUCTURAL_MAX_TOKENS if max_tokens is None else int(max_tokens)
    if (
        x.ndim != 2
        or x.shape[1] != h
        or not x.is_contiguous()
        or x.dtype != torch.bfloat16
        or not x.is_cuda
        or not is_sm100(x.device)
        or not 0 <= x.shape[0] <= limit <= QWEN38_MOE_STRUCTURAL_MAX_TOKENS
    ):
        raise ValueError("invalid Q38 FP8 MoE input/capacity")
    bf16_checks = (
        (router, (num_e, h)),
        (gate, (shared_i, h)),
        (up, (shared_i, h)),
        (down, (h, shared_i)),
        (scalar_gate, (1, h)),
    )
    if any(
        p.shape != shape
        or p.dtype != torch.bfloat16
        or p.device != x.device
        or not p.is_contiguous()
        for p, shape in bf16_checks
    ):
        raise ValueError("Q38 FP8 MoE requires canonical BF16 router and shared Parameters")
    return moe_geom, resolved_leaves


def qwen38_fp8_local_moe_forward(
    x: torch.Tensor,
    router: torch.Tensor,
    w13_fp8: torch.Tensor,
    w13_scale: torch.Tensor,
    w2_fp8: torch.Tensor,
    w2_scale: torch.Tensor,
    gate: torch.Tensor,
    up: torch.Tensor,
    down: torch.Tensor,
    scalar_gate: torch.Tensor,
    *,
    owner: int,
    ep_size: int | None = None,
    max_tokens: int | None = None,
    shared_expert_stream: torch.cuda.Stream | None = None,
    is_padding: torch.Tensor | None = None,
    use_ue8m0: bool = True,
    return_split_parts: bool = False,
) -> tuple[torch.Tensor, ...]:
    """Rank-local FP8 W8A8 rollout leaf for ``ep_size in {1, 2, 4, 8}``, before TP reduction."""
    resolved_ep, local_experts, shared_inter = _resolve_ep_geometry(w13_fp8, ep_size=ep_size)
    if owner not in range(resolved_ep):
        raise ValueError(f"Q38 FP8 MoE requires EP owner 0..{resolved_ep - 1}")
    moe_geom = _validate_fp8_local_inputs(
        x,
        router,
        w13_fp8,
        w13_scale,
        w2_fp8,
        w2_scale,
        gate,
        up,
        down,
        scalar_gate,
        local_experts=local_experts,
        shared_inter=shared_inter,
        max_tokens=max_tokens,
        use_ue8m0=use_ue8m0,
    )
    _validate_padding_mask(x, is_padding)
    if x.shape[0] == 0:
        if return_split_parts:
            out, logits, weights, ids = _empty(x, moe_geom)
            return out, torch.empty_like(x), logits, weights, ids
        return _empty(x, moe_geom)

    def shared_forward() -> torch.Tensor:
        return _compute_unsharded_shared(x, gate, up, down, scalar_gate)

    current = torch.cuda.current_stream(x.device)
    if shared_expert_stream is not None:
        if shared_expert_stream.device != x.device:
            raise ValueError("Q38 shared expert stream must match the input device")
        shared_expert_stream.wait_stream(current)
        for tensor in (x, gate, up, down, scalar_gate):
            tensor.record_stream(shared_expert_stream)
    try:
        if shared_expert_stream is not None:
            with torch.cuda.stream(shared_expert_stream):
                shared = shared_forward()
        logits, weights, ids = qwen38_route(x, router, is_padding=is_padding)
        routed = sm100_fp8_swiglu_moe_forward(
            x,
            w13_fp8,
            w13_scale,
            w2_fp8,
            w2_scale,
            weights,
            ids,
            use_ue8m0=use_ue8m0,
            expert_offset=owner * local_experts,
            ep_tree_leaves=0,
            num_total_experts=moe_geom.num_experts,
        )
    finally:
        if shared_expert_stream is not None:
            current.wait_stream(shared_expert_stream)
    if shared_expert_stream is None:
        shared = shared_forward()
    else:
        shared.record_stream(current)
    if return_split_parts:
        return routed, shared, logits, weights, ids
    return routed + shared, logits, weights, ids


def qwen38_fp8_ep_moe_forward(
    x: torch.Tensor,
    router: torch.Tensor,
    w13: torch.Tensor,
    w2: torch.Tensor,
    gate: torch.Tensor,
    up: torch.Tensor,
    down: torch.Tensor,
    scalar_gate: torch.Tensor,
    *,
    ep_group: Any = None,
    max_tokens: int | None = None,
    is_padding: torch.Tensor | None = None,
    use_symm_p2p: bool = True,
    use_ue8m0: bool = True,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """Topology-invariant EP All-to-All Q38/Q4 FP8 W8A8 MoE forward for ``ep_size in {1, 2, 4, 8}``."""
    import torch.distributed as dist

    if ep_group is not None:
        resolved_ep = int(dist.get_world_size(ep_group))
    else:
        resolved_ep = 1
    moe_geom = _infer_moe_geometry(router)
    _resolve_ep_geometry(w13, ep_size=resolved_ep)
    _validate(
        x,
        (router, w13, w2, gate, up, down, scalar_gate),
        max_tokens,
        local=True,
        ep_size=resolved_ep,
        shared_inter=moe_geom.shared_intermediate,
    )
    _validate_padding_mask(x, is_padding)
    if not use_ue8m0:
        raise ValueError(
            "SM100 DeepGEMM FP8 W8A8 MoE requires UE8M0 hardware scales (use_ue8m0=True); "
            "unpacked FP32 scales are unsupported on SM100"
        )
    if x.shape[0] == 0:
        return _empty(x, moe_geom)

    logits, weights, ids = qwen38_route(x, router, is_padding=is_padding)
    routed = ep_all2all_moe_forward(
        x,
        w13,
        w2,
        weights,
        ids,
        ep_group=ep_group,
        use_symm_p2p=use_symm_p2p,
        fp8_w8a8=True,
        fp8_use_ue8m0=use_ue8m0,
    )
    shared = _compute_unsharded_shared(x, gate, up, down, scalar_gate)
    return routed + shared, logits, weights, ids


def qwen38_fp8_complete_moe_forward(
    x: torch.Tensor,
    router: torch.Tensor,
    w13: Any,
    w2: Any,
    gate: torch.Tensor,
    up: torch.Tensor,
    down: torch.Tensor,
    scalar_gate: torch.Tensor,
    *,
    max_tokens: int | None = None,
    ep_tree_leaves: int | None = None,
    use_ue8m0: bool = True,
    is_padding: torch.Tensor | None = None,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """Full canonical HF/FSDP FP8 W8A8 forward: Q38 (512E/K10, default EP4) and Q4-35B (256E/K8, default EP1)."""
    moe_geom, resolved_leaves = _validate_fp8_complete_inputs(
        x,
        router,
        w13,
        w2,
        gate,
        up,
        down,
        scalar_gate,
        max_tokens=max_tokens,
        ep_tree_leaves=ep_tree_leaves,
        use_ue8m0=use_ue8m0,
    )
    _validate_padding_mask(x, is_padding)
    if x.shape[0] == 0:
        return _empty(x, moe_geom)
    logits, weights, ids = qwen38_route(x, router, is_padding=is_padding)
    (w13_fp8, w13_scale), (w2_fp8, w2_scale) = fp8_moe_prepare_expert_weights(
        w13, w2, use_ue8m0=use_ue8m0,
    )
    shared_leaves = (
        None
        if resolved_leaves == 0
        else _compute_shared_ep_leaves(x, gate, up, down, scalar_gate, ep_tree_leaves=resolved_leaves)
    )
    output = sm100_fp8_swiglu_moe_forward(
        x,
        w13_fp8,
        w13_scale,
        w2_fp8,
        w2_scale,
        weights,
        ids,
        use_ue8m0=use_ue8m0,
        expert_offset=0,
        ep_tree_leaves=resolved_leaves,
        shared_leaves=shared_leaves,
        num_total_experts=moe_geom.num_experts,
    )
    if resolved_leaves == 0:
        output = output + _compute_unsharded_shared(x, gate, up, down, scalar_gate)
    return output, logits, weights, ids


def qwen38_fp8_complete_moe_forward_with_state(
    x: torch.Tensor,
    router: torch.Tensor,
    w13: Any,
    w2: Any,
    gate: torch.Tensor,
    up: torch.Tensor,
    down: torch.Tensor,
    scalar_gate: torch.Tensor,
    *,
    max_tokens: int | None = None,
    ep_tree_leaves: int | None = None,
    use_ue8m0: bool = True,
    is_padding: torch.Tensor | None = None,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, list[Any]]:
    """Full canonical HF/FSDP FP8 W8A8 forward returning compact STE BF16 backward state."""
    moe_geom, resolved_leaves = _validate_fp8_complete_inputs(
        x,
        router,
        w13,
        w2,
        gate,
        up,
        down,
        scalar_gate,
        max_tokens=max_tokens,
        ep_tree_leaves=ep_tree_leaves,
        use_ue8m0=use_ue8m0,
    )
    _validate_padding_mask(x, is_padding)

    w13_is_tensor = isinstance(w13, torch.Tensor)
    w2_is_tensor = isinstance(w2, torch.Tensor)
    if w13_is_tensor and w2_is_tensor:
        w13_b, w2_b = sm100_cast_expert_weights_bf16(w13, w2)
    else:
        w13_b = (
            w13.to(torch.bfloat16)
            if w13_is_tensor
            else _dequant_fp8_weight_blocks(w13.qdata, w13.scale, dtype=torch.bfloat16)
        )
        w2_b = (
            w2.to(torch.bfloat16)
            if w2_is_tensor
            else _dequant_fp8_weight_blocks(w2.qdata, w2.scale, dtype=torch.bfloat16)
        )

    if x.shape[0] == 0:
        out, logits, weights, ids = _empty(x, moe_geom)
        empty_i32 = torch.empty((0,), dtype=torch.int32, device=x.device)
        empty_state: list[Any] = [
            x,
            w13_b,
            w2_b,
            weights,
            torch.empty(
                (0, 2 * moe_geom.intermediate_size),
                dtype=torch.bfloat16,
                device=x.device,
            ),
            torch.zeros((moe_geom.num_experts + 1,), dtype=torch.int32, device=x.device),
            empty_i32,
            empty_i32,
            empty_i32,
            torch.empty((0,), dtype=torch.float32, device=x.device),
            0,
        ]
        return out, logits, weights, ids, empty_state

    logits, weights, ids = qwen38_route(x, router, is_padding=is_padding)
    (w13_fp8, w13_scale), (w2_fp8, w2_scale) = fp8_moe_prepare_expert_weights(
        w13_b if w13_is_tensor else w13,
        w2_b if w2_is_tensor else w2,
        use_ue8m0=use_ue8m0,
    )
    shared_leaves = (
        None
        if resolved_leaves == 0
        else _compute_shared_ep_leaves(x, gate, up, down, scalar_gate, ep_tree_leaves=resolved_leaves)
    )
    output, routed_state = sm100_fp8_swiglu_moe_forward_with_state(
        x,
        w13_fp8,
        w13_scale,
        w2_fp8,
        w2_scale,
        weights,
        ids,
        use_ue8m0=use_ue8m0,
        expert_offset=0,
        ep_tree_leaves=resolved_leaves,
        shared_leaves=shared_leaves,
        w13_bf16=w13_b,
        w2_bf16=w2_b,
        num_total_experts=moe_geom.num_experts,
    )
    if resolved_leaves == 0:
        output = output + _compute_unsharded_shared(x, gate, up, down, scalar_gate)
    return output, logits, weights, ids, routed_state


__all__ = [
    "SUPPORTED_EP_SIZES",
    "qwen38_fp8_complete_moe_forward",
    "qwen38_fp8_complete_moe_forward_with_state",
    "qwen38_fp8_ep_moe_forward",
    "qwen38_fp8_local_moe_forward",
]
