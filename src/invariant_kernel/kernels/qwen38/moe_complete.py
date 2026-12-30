# Copyright (c) 2026 ByteDance Ltd. and/or its affiliates
# SPDX-License-Identifier: MIT

"""Complete canonical Q38 MoE: invariant router/shared + common CuTe experts.

Rollout owns one E128 leaf; training executes one 512-expert SM100 grouped
pass and fuses the rollout's 4-leaf BF16 EP4 reduction tree directly into the
combine kernel. No weight repacking, transformed replicas, native Linear
fallback, or model-global tensor scratch.
"""
from __future__ import annotations
from ..common.arch import is_sm100, is_sm103

import torch

from ..common.linear.sm100_core import run_deepgemm_nt_into, select_bucket_spec
from ..common.moe.ep_all2all import ep_all2all_moe_forward
from ..common.moe.sm100_swiglu import (
    QWEN38_COMPLETE_SM100_MOE,
    QWEN38_LOCAL_SM100_MOE,
    _patch_quack_sm100,
    sm100_cast_expert_weights_bf16,
    sm100_swiglu_moe_forward,
    sm100_swiglu_moe_forward_with_state,
)
from ..common.moe.sm100_swiglu_backward import sm100_swiglu_moe_backward_from_state
from ..common.moe.routing import ordered_topk
from ..common.linear.fixed_matmul import _fixed_matmul
from .linear import _load_deep_gemm, qwen38_bf16_linear_forward
from .linear_sm100 import (
    QWEN38_MOE_SHARED_SM100_DISPATCH as _QWEN38_MOE_SHARED_SM100_DISPATCH,
    QWEN4_FAMILY_MOE_SHARED_SM100_DISPATCH as _QWEN4_FAMILY_MOE_SHARED_SM100_DISPATCH,
    run_qwen38_n1_sm100_linear_into,
    run_qwen38_sm100_spec_into as run_sm100_spec_into,
)
from .moe import (
    QWEN38_MOE_STRUCTURAL_MAX_TOKENS,
    QWEN38_MOE_VIRTUAL_EP_SIZE,
    qwen38_split_silu_and_mul,
)
from .spec import (
    ALL_QWEN4_SPECS,
    MoeGeometry,
    QWEN38_FLASH_NEXT_SPEC,
)

SUPPORTED_EP_SIZES: tuple[int, ...] = (1, 2, 4, 8)
_MOE_GEOM_BY_ROUTER_SHAPE: dict[tuple[int, int], MoeGeometry] = {
    (s.moe.num_experts, s.moe.hidden_size): s.moe for s in ALL_QWEN4_SPECS
}
_MOE_GEOM_BY_W13_INNER: dict[tuple[int, int], MoeGeometry] = {
    (s.moe.w13_rows, s.moe.hidden_size): s.moe for s in ALL_QWEN4_SPECS
}
_SUPPORTED_MOE_LINEAR_SHAPES: frozenset[tuple[int, int]] = frozenset(
    {
        # Qwen3.8 (E=512, H=2560, I=640)
        (512, 2560),
        (1, 2560),
        (80, 2560),
        (160, 2560),
        (320, 2560),
        (640, 2560),
        (2560, 80),
        (2560, 160),
        (2560, 320),
        (2560, 640),
        # Qwen4-35B (E=256, H=2048, I=512)
        (256, 2048),
        (1, 2048),
        (64, 2048),
        (128, 2048),
        (512, 2048),
        (1024, 2048),
        (2048, 64),
        (2048, 128),
        (2048, 256),
        (2048, 512),
    }
)
_SUPPORTED_DOWN_STRIDES: frozenset[int] = frozenset(
    s.moe.shared_intermediate for s in ALL_QWEN4_SPECS
)


def _validate_padding_mask(x: torch.Tensor, is_padding: torch.Tensor | None) -> None:
    if is_padding is not None and (
        is_padding.shape != (x.shape[0],)
        or is_padding.dtype != torch.bool
        or is_padding.device != x.device
        or not is_padding.is_contiguous()
    ):
        raise ValueError("Q38 MoE padding mask must be a matching contiguous CUDA bool vector")


def _resolve_complete_ep_tree_leaves(
    moe_geom: MoeGeometry,
    ep_tree_leaves: int | None,
    *,
    label: str = "Q38 complete MoE",
) -> int:
    resolved = moe_geom.default_ep_tree_leaves if ep_tree_leaves is None else ep_tree_leaves
    if isinstance(resolved, bool) or resolved not in (0, 4, 8):
        raise ValueError(
            f"{label} requires ep_tree_leaves in (0, 4, 8), got {resolved!r}"
        )
    return resolved


def _compute_unsharded_shared(
    x: torch.Tensor,
    gate: torch.Tensor,
    up: torch.Tensor,
    down: torch.Tensor,
    scalar_gate: torch.Tensor,
) -> torch.Tensor:
    scalar = torch.sigmoid(qwen38_moe_linear(x, scalar_gate))
    return qwen38_shared_local(x, gate, up, down, scalar)


def _infer_moe_geometry(router: torch.Tensor) -> MoeGeometry:
    if router.ndim != 2:
        raise ValueError(f"Q38 MoE router weight must be 2D, got {tuple(router.shape)}")
    key = (int(router.shape[0]), int(router.shape[1]))
    geom = _MOE_GEOM_BY_ROUTER_SHAPE.get(key)
    if geom is None:
        raise ValueError(
            f"Unsupported Q38/Q4 MoE router shape {key}; expected one of {sorted(_MOE_GEOM_BY_ROUTER_SHAPE)}"
        )
    return geom


def _infer_moe_geometry_from_w13(w13: torch.Tensor) -> MoeGeometry:
    if w13.ndim != 3:
        raise ValueError(f"Q38 MoE w13 must be 3D, got {tuple(w13.shape)}")
    key = (int(w13.shape[1]), int(w13.shape[2]))
    geom = _MOE_GEOM_BY_W13_INNER.get(key)
    if geom is None:
        raise ValueError(
            f"Unsupported Q38/Q4 MoE w13 shape {tuple(w13.shape)}; expected inner dims in {sorted(_MOE_GEOM_BY_W13_INNER)}"
        )
    return geom

qwen38_routed_moe_forward = sm100_swiglu_moe_forward
qwen38_routed_moe_forward_with_state = sm100_swiglu_moe_forward_with_state
qwen38_routed_moe_backward_from_state = sm100_swiglu_moe_backward_from_state


def prepare_qwen38_complete_moe(device, max_tokens: int | None = None):
    dev = torch.device(device)
    if dev.type != "cuda":
        raise ValueError("Q38 MoE requires a CUDA device")
    limit = QWEN38_MOE_STRUCTURAL_MAX_TOKENS if max_tokens is None else int(max_tokens)
    if not 0 < limit <= QWEN38_MOE_STRUCTURAL_MAX_TOKENS:
        raise ValueError(f"Q38 MoE capacity must be in [1,{QWEN38_MOE_STRUCTURAL_MAX_TOKENS}]")
    if torch.cuda.is_available():
        torch.cuda.set_device(dev.index if dev.index is not None else torch.cuda.current_device())
    _patch_quack_sm100()
    if is_sm103(dev):
        import importlib.util as _iu

        if _iu.find_spec("quack") is None:
            raise RuntimeError("Q38 MoE on SM103 requires quack CuTe kernels")
    else:
        _load_deep_gemm()


def qwen38_moe_linear(x, weight, *, output: torch.Tensor | None = None):
    """Existing fixed-N/K GEMM; scalar uses the existing fixed tiled dot."""
    n, k = map(int, weight.shape)
    if (n, k) not in _SUPPORTED_MOE_LINEAR_SHAPES:
        raise ValueError(f"unsupported Q38 MoE projection {(n, k)}")
    if (
        x.ndim != 2
        or x.shape[1] != k
        or not x.is_contiguous()
        or weight.stride(1) != 1
        or (weight.stride(0) != k and weight.stride(0) not in _SUPPORTED_DOWN_STRIDES)
        or any(
            t.dtype != torch.bfloat16 or not t.is_cuda or t.device != x.device
            for t in (x, weight)
        )
    ):
        raise ValueError("Q38 MoE Linear requires BF16 and canonical aligned views")
    if output is None:
        output = torch.empty((x.shape[0], n), device=x.device, dtype=x.dtype)
    elif (
        output.shape != (x.shape[0], n)
        or output.dtype != x.dtype
        or output.device != x.device
        or not output.is_contiguous()
    ):
        raise ValueError("Q38 MoE Linear output must match contiguous [M, N] BF16")
    if n == 1:
        if x.shape[0] == 0:
            return output
        if is_sm100(x.device) and x.data_ptr() % 16 == 0 and weight.data_ptr() % 16 == 0:
            run_qwen38_n1_sm100_linear_into(x, weight, output)
            return output
        res = _fixed_matmul(x, weight, output_dtype=torch.bfloat16)
        output.copy_(res)
        return output
    if (n, k) == (512, 2560):
        return qwen38_bf16_linear_forward(x, weight, output=output)
    if (
        is_sm100(x.device)
        and weight.data_ptr() % 16 == 0
        and (weight.stride(0) * weight.element_size()) % 16 == 0
    ):
        spec = select_bucket_spec(x.shape[0], n, k, _QWEN4_FAMILY_MOE_SHARED_SM100_DISPATCH)
        run_sm100_spec_into(x, weight, output, spec=spec, load_deep_gemm_fn=_load_deep_gemm)
        return output
    run_deepgemm_nt_into(x, weight, output, load_deep_gemm_fn=_load_deep_gemm, compiled_dims="nk")
    return output


def qwen38_route(x, router_weight, *, is_padding=None):
    moe_geom = _infer_moe_geometry(router_weight)
    logits = qwen38_moe_linear(x, router_weight)
    weights, ids = ordered_topk(logits, moe_geom.top_k, is_padding=is_padding)
    return logits, weights, ids


def qwen38_shared_local(x, gate, up, down, scalar):
    activation = qwen38_split_silu_and_mul(qwen38_moe_linear(x, gate), qwen38_moe_linear(x, up))
    return qwen38_moe_linear(activation, down) * scalar


def _routed_from_routes(x, w13, w2, weights, ids, owner, runtime, *, local_experts: int | None = None):
    del runtime
    e_local = int(w13.shape[0]) if local_experts is None else int(local_experts)
    return sm100_swiglu_moe_forward(
        x,
        w13,
        w2,
        weights,
        ids,
        expert_offset=owner * e_local,
        ep_tree_leaves=0,
    )


def _resolve_ep_geometry(w13: torch.Tensor, ep_size: int | None = None) -> tuple[int, int, int]:
    moe_geom = _infer_moe_geometry_from_w13(w13)
    local_experts = int(w13.shape[0])
    if ep_size is None:
        if local_experts == 0 or moe_geom.num_experts % local_experts != 0:
            raise ValueError(
                f"Q38 MoE requires local_experts dividing {moe_geom.num_experts}, got {local_experts}"
            )
        resolved_ep = moe_geom.num_experts // local_experts
    else:
        resolved_ep = int(ep_size)
    if resolved_ep not in SUPPORTED_EP_SIZES:
        raise ValueError(f"Q38 MoE requires ep_size in {SUPPORTED_EP_SIZES}, got {resolved_ep}")
    expected_local = moe_geom.num_experts // resolved_ep
    if local_experts != expected_local:
        raise ValueError(
            f"Q38 MoE EP={resolved_ep} expects {expected_local} local experts, got {local_experts}"
        )
    shared_inter = moe_geom.shared_intermediate // resolved_ep
    return resolved_ep, local_experts, shared_inter


def _validate(
    x,
    params,
    max_tokens: int | None,
    *,
    local: bool,
    ep_size: int = 4,
    shared_inter: int | None = None,
) -> MoeGeometry:
    moe_geom = _infer_moe_geometry(params[0])
    if local:
        if ep_size not in SUPPORTED_EP_SIZES:
            raise ValueError(f"Q38 MoE requires ep_size in {SUPPORTED_EP_SIZES}, got {ep_size}")
        e = moe_geom.num_experts // ep_size
        i = moe_geom.shared_intermediate // ep_size if shared_inter is None else int(shared_inter)
    else:
        e, i = moe_geom.num_experts, moe_geom.shared_intermediate
    h = moe_geom.hidden_size
    inter = moe_geom.intermediate_size
    shapes = (
        (moe_geom.num_experts, h),
        (e, 2 * inter, h),
        (e, h, inter),
        (i, h),
        (i, h),
        (h, i),
        (1, h),
    )
    limit = QWEN38_MOE_STRUCTURAL_MAX_TOKENS if max_tokens is None else int(max_tokens)
    if (
        x.ndim != 2
        or x.shape[1] != h
        or not x.is_contiguous()
        or x.dtype != torch.bfloat16
        or not x.is_cuda
        or not 0 <= x.shape[0] <= limit <= QWEN38_MOE_STRUCTURAL_MAX_TOKENS
    ):
        raise ValueError("invalid Q38 MoE input/capacity")
    if any(
        p.shape != shape or p.dtype != torch.bfloat16 or p.device != x.device or not p.is_contiguous()
        for p, shape in zip(params, shapes, strict=True)
    ):
        raise ValueError("Q38 MoE requires canonical BF16 Parameters")
    return moe_geom


def qwen38_local_moe_forward(
    x,
    router,
    w13,
    w2,
    gate,
    up,
    down,
    scalar_gate,
    *,
    owner,
    ep_size: int | None = None,
    max_tokens: int | None = None,
    shared_expert_stream=None,
    is_padding=None,
    return_split_parts: bool = False,
):
    """Rank-local complete rollout leaf for ``ep_size in {1, 2, 4, 8}``, before TP reduction."""
    resolved_ep, local_experts, shared_inter = _resolve_ep_geometry(w13, ep_size=ep_size)
    if owner not in range(resolved_ep):
        raise ValueError(f"Q38 MoE requires EP owner 0..{resolved_ep - 1}")
    moe_geom = _validate(
        x,
        (router, w13, w2, gate, up, down, scalar_gate),
        max_tokens,
        local=True,
        ep_size=resolved_ep,
        shared_inter=shared_inter,
    )
    _validate_padding_mask(x, is_padding)
    if x.shape[0] == 0:
        if return_split_parts:
            out, logits, weights, ids = _empty(x, moe_geom)
            return out, torch.empty_like(x), logits, weights, ids
        return _empty(x, moe_geom)

    def shared_forward():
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
        routed = _routed_from_routes(
            x,
            w13,
            w2,
            weights,
            ids,
            owner,
            None,
            local_experts=local_experts,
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


def qwen38_ep_moe_forward(
    x,
    router,
    w13,
    w2,
    gate,
    up,
    down,
    scalar_gate,
    *,
    ep_group=None,
    max_tokens: int | None = None,
    is_padding=None,
    use_symm_p2p: bool = True,
):
    """Topology-invariant EP All-to-All Q38 MoE forward for ``ep_size in {1, 2, 4, 8}`` (0-ULP)."""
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
    )
    shared = _compute_unsharded_shared(x, gate, up, down, scalar_gate)
    return routed + shared, logits, weights, ids


def _empty(x, moe_geom: MoeGeometry | None = None):
    geom = QWEN38_FLASH_NEXT_SPEC.moe if moe_geom is None else moe_geom
    return (
        torch.empty_like(x),
        torch.empty((0, geom.num_experts), device=x.device, dtype=x.dtype),
        torch.empty((0, geom.top_k), device=x.device, dtype=torch.float32),
        torch.empty((0, geom.top_k), device=x.device, dtype=torch.int32),
    )


def _compute_shared_ep_leaves(
    x,
    gate,
    up,
    down,
    scalar_gate,
    *,
    ep_tree_leaves: int = QWEN38_MOE_VIRTUAL_EP_SIZE,
) -> torch.Tensor:
    if isinstance(ep_tree_leaves, bool) or ep_tree_leaves not in (4, 8):
        raise ValueError(
            f"Q38 shared EP leaves requires ep_tree_leaves in (4, 8), got {ep_tree_leaves!r}"
        )
    m = int(x.shape[0])
    hidden = int(x.shape[1])
    shared_inter = int(gate.shape[0])
    scalar = torch.sigmoid(qwen38_moe_linear(x, scalar_gate))
    leaf_inter = shared_inter // ep_tree_leaves
    shared_leaves = torch.empty(
        (ep_tree_leaves, m, hidden), device=x.device, dtype=x.dtype,
    )
    for ep_rank in range(ep_tree_leaves):
        ilo, ihi = ep_rank * leaf_inter, (ep_rank + 1) * leaf_inter
        activation = qwen38_split_silu_and_mul(
            qwen38_moe_linear(x, gate[ilo:ihi]),
            qwen38_moe_linear(x, up[ilo:ihi]),
        )
        leaf = qwen38_moe_linear(activation, down[:, ilo:ihi], output=shared_leaves[ep_rank])
        leaf.mul_(scalar)
    return shared_leaves


def qwen38_complete_moe_forward(
    x,
    router,
    w13,
    w2,
    gate,
    up,
    down,
    scalar_gate,
    *,
    max_tokens: int | None = None,
    ep_tree_leaves: int | None = None,
    is_padding=None,
):
    """Full canonical HF/FSDP forward; supports Q38 (512E/K10, default EP4) and Q4-35B (256E/K8, default EP1)."""
    moe_geom = _validate(x, (router, w13, w2, gate, up, down, scalar_gate), max_tokens, local=False)
    resolved_leaves = _resolve_complete_ep_tree_leaves(moe_geom, ep_tree_leaves)
    _validate_padding_mask(x, is_padding)
    if x.shape[0] == 0:
        return _empty(x, moe_geom)
    logits, weights, ids = qwen38_route(x, router, is_padding=is_padding)
    shared_leaves = (
        None
        if resolved_leaves == 0
        else _compute_shared_ep_leaves(x, gate, up, down, scalar_gate, ep_tree_leaves=resolved_leaves)
    )
    output = sm100_swiglu_moe_forward(
        x, w13, w2, weights, ids, ep_tree_leaves=resolved_leaves, shared_leaves=shared_leaves,
    )
    if resolved_leaves == 0:
        output = output + _compute_unsharded_shared(x, gate, up, down, scalar_gate)
    return output, logits, weights, ids


def qwen38_complete_moe_forward_with_state(
    x,
    router,
    w13,
    w2,
    gate,
    up,
    down,
    scalar_gate,
    *,
    max_tokens: int | None = None,
    ep_tree_leaves: int | None = None,
    is_padding=None,
):
    """Full canonical HF/FSDP forward returning routed backward state."""
    moe_geom = _validate(x, (router, w13, w2, gate, up, down, scalar_gate), max_tokens, local=False)
    resolved_leaves = _resolve_complete_ep_tree_leaves(moe_geom, ep_tree_leaves)
    _validate_padding_mask(x, is_padding)
    if x.shape[0] == 0:
        out, logits, weights, ids = _empty(x, moe_geom)
        _, state = sm100_swiglu_moe_forward_with_state(
            x, w13, w2, weights, ids, ep_tree_leaves=resolved_leaves,
        )
        return out, logits, weights, ids, state
    logits, weights, ids = qwen38_route(x, router, is_padding=is_padding)
    shared_leaves = (
        None
        if resolved_leaves == 0
        else _compute_shared_ep_leaves(x, gate, up, down, scalar_gate, ep_tree_leaves=resolved_leaves)
    )
    output, routed_state = sm100_swiglu_moe_forward_with_state(
        x, w13, w2, weights, ids, ep_tree_leaves=resolved_leaves, shared_leaves=shared_leaves,
    )
    if resolved_leaves == 0:
        output = output + _compute_unsharded_shared(x, gate, up, down, scalar_gate)
    return output, logits, weights, ids, routed_state


__all__ = [
    "QWEN38_COMPLETE_SM100_MOE",
    "QWEN38_LOCAL_SM100_MOE",
    "SUPPORTED_EP_SIZES",
    "prepare_qwen38_complete_moe",
    "qwen38_complete_moe_forward",
    "qwen38_complete_moe_forward_with_state",
    "qwen38_ep_moe_forward",
    "qwen38_local_moe_forward",
    "qwen38_moe_linear",
    "qwen38_route",
    "qwen38_routed_moe_backward_from_state",
    "qwen38_routed_moe_forward",
    "qwen38_routed_moe_forward_with_state",
    "qwen38_shared_local",
    "sm100_cast_expert_weights_bf16",
    "sm100_swiglu_moe_backward_from_state",
    "sm100_swiglu_moe_forward",
    "sm100_swiglu_moe_forward_with_state",
]
