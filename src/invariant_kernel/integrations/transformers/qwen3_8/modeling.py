# Copyright (c) 2026 ByteDance Ltd. and/or its affiliates
# SPDX-License-Identifier: MIT

"""Q38 invariant CuTe MoE forward with saved-state SM100 QuACK backward and EP All-to-All."""
from __future__ import annotations

from collections.abc import Callable
from types import MethodType
from typing import Any

import torch

from invariant_kernel.integrations.transformers.moe_ops import canonical_qwen_moe
from invariant_kernel.kernels.common.arch import is_sm100
from invariant_kernel.kernels.common.moe.shared_expert_vjp import (
    router_softmax_vjp_sm100,
    shared_expert_vjp_sm100,
)
from invariant_kernel.kernels.qwen38.moe import (
    QWEN38_MOE_NUM_EXPERTS,
    QWEN38_MOE_STRUCTURAL_MAX_TOKENS,
)
from invariant_kernel.kernels.qwen38.spec import (
    QWEN38_FLASH_NEXT_SPEC,
    Qwen4ModelSpec,
    resolve_qwen4_spec,
    resolve_qwen4_spec_from_dims,
)
from .._moe_ep_base import (
    Fp32WeightCarrier as _Fp32WeightCarrier,
    ZeroUlpRouterBridge as _ZeroUlpRouterBridge,
    ZeroUlpSharedBridge as _ZeroUlpSharedBridge,
    compute_shared_expert_vjp as _compute_shared_expert_vjp,
    local_expert_bf16 as _local_expert_bf16,
    resolve_ep_state,
)
from ..moe_backward import dispatch_qwen_moe_vjp as qwen38_moe_vjp


def _non_aliased_view(out: torch.Tensor, ref: torch.Tensor) -> torch.Tensor:
    view = out.view_as(ref)
    if view.untyped_storage().data_ptr() == ref.untyped_storage().data_ptr():
        return view.clone()
    return view


def _kernel_ep_tree_leaves(ep_tree_leaves: int) -> int:
    # Single-leaf canonical combine (TP=1) normalizes 1 -> 0 for kernel dispatch.
    return 0 if ep_tree_leaves in (0, 1) else int(ep_tree_leaves)


def qwen38_complete_moe_forward(x, *parameters, max_tokens, ep_tree_leaves: int = 4):
    router = parameters[0]
    num_experts = int(router.shape[0])
    k_leaves = _kernel_ep_tree_leaves(ep_tree_leaves)
    if num_experts == 512 and k_leaves == 4:
        return canonical_qwen_moe(x, *parameters, 38, -1, max_tokens)
    if num_experts == 256 and k_leaves == 0:
        return canonical_qwen_moe(x, *parameters, 40, -1, max_tokens)
    from invariant_kernel.kernels.qwen38.moe_complete import (
        qwen38_complete_moe_forward as _qwen38_complete_moe_forward,
    )

    return _qwen38_complete_moe_forward(
        x, *parameters, max_tokens=max_tokens, ep_tree_leaves=k_leaves,
    )


def _qwen38_complete_moe_forward_with_state(x, *parameters, max_tokens, ep_tree_leaves: int = 4):
    from invariant_kernel.kernels.qwen38.moe_complete import (
        qwen38_complete_moe_forward_with_state,
    )

    return qwen38_complete_moe_forward_with_state(
        x, *parameters, max_tokens=max_tokens, ep_tree_leaves=_kernel_ep_tree_leaves(ep_tree_leaves),
    )


def qwen38_fp8_complete_moe_forward(
    x,
    *parameters,
    max_tokens,
    ep_tree_leaves: int = 4,
    use_ue8m0: bool = True,
):
    from invariant_kernel.kernels.qwen38.moe_fp8 import (
        qwen38_fp8_complete_moe_forward as _qwen38_fp8_complete_moe_forward,
    )

    return _qwen38_fp8_complete_moe_forward(
        x,
        *parameters,
        max_tokens=max_tokens,
        ep_tree_leaves=_kernel_ep_tree_leaves(ep_tree_leaves),
        use_ue8m0=use_ue8m0,
    )


def _qwen38_fp8_complete_moe_forward_with_state(
    x,
    *parameters,
    max_tokens,
    ep_tree_leaves: int = 4,
    use_ue8m0: bool = True,
):
    from invariant_kernel.kernels.qwen38.moe_fp8 import (
        qwen38_fp8_complete_moe_forward_with_state,
    )

    return qwen38_fp8_complete_moe_forward_with_state(
        x,
        *parameters,
        max_tokens=max_tokens,
        ep_tree_leaves=_kernel_ep_tree_leaves(ep_tree_leaves),
        use_ue8m0=use_ue8m0,
    )


_DEFAULT_QWEN38_COMPLETE_MOE_FORWARD = qwen38_complete_moe_forward
_DEFAULT_QWEN38_FP8_COMPLETE_MOE_FORWARD = qwen38_fp8_complete_moe_forward

_MOE_PARAMETER_NAMES = (
    "gate.weight",
    "experts.gate_up_proj",
    "experts.down_proj",
    "shared_expert.gate_proj.weight",
    "shared_expert.up_proj.weight",
    "shared_expert.down_proj.weight",
    "shared_expert_gate.weight",
)


def _moe_parameters(module):
    return (
        module.gate.weight,
        module.experts.gate_up_proj,
        module.experts.down_proj,
        module.shared_expert.gate_proj.weight,
        module.shared_expert.up_proj.weight,
        module.shared_expert.down_proj.weight,
        module.shared_expert_gate.weight,
    )


def _resolve_ep_state(module: torch.nn.Module) -> tuple[int, int, Any | None]:
    return resolve_ep_state(
        module,
        attr_name="_qwen38_ep_state_fn",
        num_experts=int(getattr(module, "_qwen38_num_experts", QWEN38_MOE_NUM_EXPERTS)),
        label="Q38",
    )


class _SharedOverlapCarrier:
    """Carry deferred shared-expert forward closure + single-node backward bundle across FSDP2 hooks."""

    __slots__ = (
        "shared_leaves_fn",
        "overlap_ctx",
        "bwd_vjp_fn",
        "bwd_overlap_ctx",
        "bwd_params",
    )

    def __init__(
        self,
        shared_leaves_fn: Any,
        overlap_ctx: Any,
        *,
        bwd_vjp_fn: Any | None = None,
        bwd_overlap_ctx: Any | None = None,
        bwd_params: tuple[torch.Tensor, ...] = (),
    ) -> None:
        self.shared_leaves_fn = shared_leaves_fn
        self.overlap_ctx = overlap_ctx
        self.bwd_vjp_fn = bwd_vjp_fn
        self.bwd_overlap_ctx = bwd_overlap_ctx
        self.bwd_params = bwd_params


_SHARED_OVERLAP_RESOURCES: dict[
    int,
    tuple[
        torch.cuda.Stream,
        torch.cuda.Event,
        torch.cuda.Event,
        torch.cuda.Event,
        torch.cuda.Event,
    ],
] = {}


def _get_shared_overlap_resources(
    device: torch.device,
) -> tuple[
    torch.cuda.Stream,
    torch.cuda.Event,
    torch.cuda.Event,
    torch.cuda.Event,
    torch.cuda.Event,
]:
    idx = int(device.index) if device.index is not None else int(torch.cuda.current_device())
    res = _SHARED_OVERLAP_RESOURCES.get(idx)
    if res is None:
        with torch.cuda.device(device):
            res = (
                torch.cuda.Stream(device=device),
                torch.cuda.Event(),
                torch.cuda.Event(),
                torch.cuda.Event(),
                torch.cuda.Event(),
            )
        _SHARED_OVERLAP_RESOURCES[idx] = res
    return res


def _record_stream_safe(tensor: torch.Tensor, stream: torch.cuda.Stream) -> None:
    local = tensor.to_local() if hasattr(tensor, "to_local") else tensor
    if local.is_cuda:
        local.record_stream(stream)


def _qwen38_ep_route_and_shared(
    x_flat: torch.Tensor,
    router_b: torch.Tensor,
    gate_b: torch.Tensor,
    up_b: torch.Tensor,
    down_b: torch.Tensor,
    scalar_b: torch.Tensor,
    *,
    ep_tree_leaves: int = 4,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    if x_flat.shape[0] == 0:
        top_k = 8 if int(router_b.shape[0]) == 256 else 10
        hidden_size = int(x_flat.shape[1])
        leaf_dim = max(1, int(ep_tree_leaves))
        return (
            torch.empty((0, top_k), device=x_flat.device, dtype=torch.float32),
            torch.empty((0, top_k), device=x_flat.device, dtype=torch.int32),
            torch.empty((leaf_dim, 0, hidden_size), device=x_flat.device, dtype=x_flat.dtype),
        )
    from invariant_kernel.kernels.qwen38.moe_complete import (
        _compute_shared_ep_leaves,
        qwen38_route,
    )

    _, weights, ids = qwen38_route(x_flat, router_b)
    shared_leaves = _compute_shared_ep_leaves(
        x_flat, gate_b, up_b, down_b, scalar_b, ep_tree_leaves=_kernel_ep_tree_leaves(ep_tree_leaves),
    )
    return weights, ids, shared_leaves


_DEFAULT_QWEN38_EP_ROUTE_AND_SHARED = _qwen38_ep_route_and_shared


def _qwen38_ep_all2all_forward(
    x_flat: torch.Tensor,
    w13_b: torch.Tensor,
    w2_b: torch.Tensor,
    topk_weights: torch.Tensor,
    topk_ids: torch.Tensor,
    *,
    ep_group: Any,
    shared_leaves: torch.Tensor | None,
    ep_tree_leaves: int = 4,
    shared_leaves_fn: Any | None = None,
    shared_overlap_ctx: Any | None = None,
    fp8_w8a8: bool = False,
    fp8_use_ue8m0: bool = True,
) -> torch.Tensor:
    from invariant_kernel.kernels.common.moe.ep_all2all import ep_all2all_moe_forward

    fp8_kw = (
        {"fp8_w8a8": True, "fp8_use_ue8m0": bool(fp8_use_ue8m0)}
        if fp8_w8a8
        else {}
    )
    return ep_all2all_moe_forward(
        x_flat,
        w13_b,
        w2_b,
        topk_weights,
        topk_ids,
        ep_group=ep_group,
        use_symm_p2p=True,
        ep_tree_leaves=ep_tree_leaves,
        shared_leaves=shared_leaves,
        shared_leaves_fn=shared_leaves_fn,
        shared_overlap_ctx=shared_overlap_ctx,
        **fp8_kw,
    )


_DEFAULT_QWEN38_EP_ALL2ALL_FORWARD = _qwen38_ep_all2all_forward


def _qwen38_ep_all2all_autograd(
    x_flat: torch.Tensor,
    w13_b: torch.Tensor,
    w2_b: torch.Tensor,
    topk_weights: torch.Tensor,
    topk_ids: torch.Tensor,
    *,
    ep_group: Any,
    shared_leaves: torch.Tensor | None,
    ep_tree_leaves: int = 4,
    shared_leaves_fn: Any | None = None,
    shared_overlap_ctx: Any | None = None,
    shared_bwd_vjp_fn: Any | None = None,
    shared_bwd_overlap_ctx: Any | None = None,
    shared_bwd_params: tuple[torch.Tensor, ...] = (),
    fp8_w8a8: bool = False,
    fp8_use_ue8m0: bool = True,
) -> torch.Tensor:
    from invariant_kernel.kernels.common.moe.ep_all2all import ep_all2all_moe

    fp8_kw = (
        {"fp8_w8a8": True, "fp8_use_ue8m0": bool(fp8_use_ue8m0)}
        if fp8_w8a8
        else {}
    )
    return ep_all2all_moe(
        x_flat,
        w13_b,
        w2_b,
        topk_weights,
        topk_ids,
        ep_group=ep_group,
        use_symm_p2p=True,
        ep_tree_leaves=ep_tree_leaves,
        shared_leaves=shared_leaves,
        shared_leaves_fn=shared_leaves_fn,
        shared_overlap_ctx=shared_overlap_ctx,
        shared_bwd_vjp_fn=shared_bwd_vjp_fn,
        shared_bwd_overlap_ctx=shared_bwd_overlap_ctx,
        shared_bwd_params=shared_bwd_params,
        **fp8_kw,
    )


_DEFAULT_QWEN38_EP_ALL2ALL_AUTOGRAD = _qwen38_ep_all2all_autograd


def _moe_experts_ep_forward(
    self,
    x_flat: torch.Tensor,
    topk_ids: torch.Tensor,
    topk_weights: torch.Tensor | _Fp32WeightCarrier,
    shared_leaves: torch.Tensor | _SharedOverlapCarrier | None = None,
    *,
    ep_group: Any | None = None,
    ep_tree_leaves: int | None = None,
) -> torch.Tensor:
    """FSDP2-native EP expert forward invoked via ``module.experts(...)``."""
    weights = topk_weights.tensor if isinstance(topk_weights, _Fp32WeightCarrier) else topk_weights
    if weights.dtype is not torch.float32:
        raise RuntimeError(
            f"Q38 EP experts require FP32 routing weights for 0-ULP combine, got {weights.dtype}"
        )
    ep_size, _, resolved_group = _resolve_ep_state(self)
    active_group = resolved_group if ep_group is None else ep_group
    if ep_size <= 1 or active_group is None:
        raise RuntimeError("Q38 EP experts forward requires active expert_parallel_size > 1")
    leaves = _kernel_ep_tree_leaves(
        int(getattr(self, "_qwen38_ep_tree_leaves", 4))
        if ep_tree_leaves is None
        else int(ep_tree_leaves)
    )
    if leaves > 0 and shared_leaves is None:
        raise RuntimeError(f"Q38 EP experts forward requires shared_leaves for 0-ULP EP{leaves} tree")

    if isinstance(shared_leaves, _SharedOverlapCarrier):
        shared_leaves_arg: torch.Tensor | None = None
        shared_leaves_fn = shared_leaves.shared_leaves_fn
        shared_overlap_ctx = shared_leaves.overlap_ctx
        shared_bwd_vjp_fn = shared_leaves.bwd_vjp_fn
        shared_bwd_overlap_ctx = shared_leaves.bwd_overlap_ctx
        shared_bwd_params = shared_leaves.bwd_params
    else:
        shared_leaves_arg = shared_leaves
        shared_leaves_fn = None
        shared_overlap_ctx = None
        shared_bwd_vjp_fn = None
        shared_bwd_overlap_ctx = None
        shared_bwd_params = ()

    w13_b = _local_expert_bf16(self.gate_up_proj)
    w2_b = _local_expert_bf16(self.down_proj)
    num_experts = int(getattr(self, "_qwen38_num_experts", QWEN38_MOE_NUM_EXPERTS))
    hidden_size = int(getattr(self, "_qwen38_hidden_size", 2560))
    inter_size = int(getattr(self, "_qwen38_intermediate_size", 640))
    expected_local = num_experts // ep_size
    if w13_b.shape != (expected_local, inter_size * 2, hidden_size) or w2_b.shape != (
        expected_local,
        hidden_size,
        inter_size,
    ):
        raise RuntimeError(
            f"Qwen4 EP={ep_size} experts expected local shapes "
            f"({expected_local}, {inter_size * 2}, {hidden_size}) and "
            f"({expected_local}, {hidden_size}, {inter_size}), "
            f"got {tuple(w13_b.shape)} and {tuple(w2_b.shape)}"
        )

    need_grad = torch.is_grad_enabled() and any(
        t.requires_grad for t in (x_flat, w13_b, w2_b, weights, *shared_bwd_params)
    )
    overlap_fwd_kw = (
        {"shared_leaves_fn": shared_leaves_fn, "shared_overlap_ctx": shared_overlap_ctx}
        if shared_leaves_fn is not None
        else {}
    )
    fp8_kw = (
        {
            "fp8_w8a8": True,
            "fp8_use_ue8m0": bool(getattr(self, "_qwen38_fp8_use_ue8m0", True)),
        }
        if bool(getattr(self, "_qwen38_fp8_w8a8", False))
        else {}
    )
    if need_grad:
        overlap_bwd_kw = (
            {
                "shared_bwd_vjp_fn": shared_bwd_vjp_fn,
                "shared_bwd_overlap_ctx": shared_bwd_overlap_ctx,
                "shared_bwd_params": shared_bwd_params,
            }
            if shared_bwd_vjp_fn is not None
            else {}
        )
        return _qwen38_ep_all2all_autograd(
            x_flat,
            w13_b,
            w2_b,
            weights,
            topk_ids,
            ep_group=active_group,
            shared_leaves=shared_leaves_arg,
            ep_tree_leaves=leaves,
            **overlap_fwd_kw,
            **overlap_bwd_kw,
            **fp8_kw,
        )
    return _qwen38_ep_all2all_forward(
        x_flat,
        w13_b,
        w2_b,
        weights,
        topk_ids,
        ep_group=active_group,
        shared_leaves=shared_leaves_arg,
        ep_tree_leaves=leaves,
        **overlap_fwd_kw,
        **fp8_kw,
    )


def _moe_ep_valid_forward(
    self,
    hidden_states: torch.Tensor,
    *,
    ep_size: int,
    ep_group: Any,
) -> torch.Tensor:
    del ep_size
    hidden_size = int(getattr(self, "_qwen38_hidden_size", hidden_states.shape[-1]))
    x_flat = hidden_states.reshape(-1, hidden_size).contiguous()
    if x_flat.shape[0] > self._qwen38_moe_max_tokens:
        raise ValueError(
            f"Q38 MoE token count {x_flat.shape[0]} exceeds max_tokens={self._qwen38_moe_max_tokens}"
        )
    ep_tree_leaves = int(getattr(self, "_qwen38_ep_tree_leaves", 4))
    k_leaves = _kernel_ep_tree_leaves(ep_tree_leaves)
    router = self.gate.weight
    gate = self.shared_expert.gate_proj.weight
    up = self.shared_expert.up_proj.weight
    down = self.shared_expert.down_proj.weight
    scalar = self.shared_expert_gate.weight

    grad_enabled = torch.is_grad_enabled()
    shared_needs_grad = grad_enabled and any(
        t.requires_grad for t in (x_flat, gate, up, down, scalar)
    )
    router_needs_grad = grad_enabled and (x_flat.requires_grad or router.requires_grad)

    if k_leaves == 0:
        # TP=1 / single-leaf direct combine (Qwen4-35B-A3B): route + unsharded shared expert,
        # invoke ep_all2all_moe with ep_tree_leaves=0 / shared_leaves=None, then routed + shared.
        from invariant_kernel.kernels.qwen38.moe_complete import (
            qwen38_moe_linear,
            qwen38_route,
            qwen38_shared_local,
        )

        with torch.no_grad():
            if x_flat.shape[0] == 0:
                top_k = int(getattr(self, "_qwen38_top_k", 8))
                weights_0ulp = torch.empty((0, top_k), device=x_flat.device, dtype=torch.float32)
                ids = torch.empty((0, top_k), device=x_flat.device, dtype=torch.int32)
                shared_0ulp = torch.empty_like(x_flat)
            else:
                _, weights_0ulp, ids = qwen38_route(
                    x_flat,
                    router if router.dtype is torch.bfloat16 else router.to(torch.bfloat16),
                )
                scalar_act = torch.sigmoid(
                    qwen38_moe_linear(
                        x_flat,
                        scalar if scalar.dtype is torch.bfloat16 else scalar.to(torch.bfloat16),
                    )
                )
                shared_0ulp = qwen38_shared_local(
                    x_flat,
                    gate if gate.dtype is torch.bfloat16 else gate.to(torch.bfloat16),
                    up if up.dtype is torch.bfloat16 else up.to(torch.bfloat16),
                    down if down.dtype is torch.bfloat16 else down.to(torch.bfloat16),
                    scalar_act,
                )

        weights_for_experts = (
            _ZeroUlpRouterBridge.apply(x_flat, router, ids, weights_0ulp)
            if router_needs_grad
            else weights_0ulp
        )
        routed_out = self.experts(
            x_flat,
            ids,
            _Fp32WeightCarrier(weights_for_experts),
            None,
            ep_group=ep_group,
            ep_tree_leaves=0,
        )
        combined_0ulp = routed_out + shared_0ulp
        if shared_needs_grad:
            out = _ZeroUlpSharedBridge.apply(combined_0ulp, x_flat, gate, up, down, scalar)
        else:
            out = combined_0ulp
        return _non_aliased_view(out, hidden_states)

    use_overlap = (
        x_flat.is_cuda
        and x_flat.shape[0] > 0
        and _qwen38_ep_route_and_shared is _DEFAULT_QWEN38_EP_ROUTE_AND_SHARED
        and _qwen38_ep_all2all_autograd is _DEFAULT_QWEN38_EP_ALL2ALL_AUTOGRAD
        and _qwen38_ep_all2all_forward is _DEFAULT_QWEN38_EP_ALL2ALL_FORWARD
    )

    if use_overlap:
        from invariant_kernel.kernels.qwen38.moe_complete import (
            _compute_shared_ep_leaves,
            qwen38_route,
        )

        with torch.no_grad():
            _, weights_0ulp, ids = qwen38_route(
                x_flat,
                router if router.dtype is torch.bfloat16 else router.to(torch.bfloat16),
            )
        sh_stream, fwd_start_ev, fwd_done_ev, bwd_start_ev, bwd_done_ev = (
            _get_shared_overlap_resources(x_flat.device)
        )
        for t in (x_flat, gate, up, down, scalar):
            _record_stream_safe(t, sh_stream)

        def _compute_shared_deferred() -> torch.Tensor:
            with torch.no_grad():
                return _compute_shared_ep_leaves(
                    x_flat,
                    gate if gate.dtype is torch.bfloat16 else gate.to(torch.bfloat16),
                    up if up.dtype is torch.bfloat16 else up.to(torch.bfloat16),
                    down if down.dtype is torch.bfloat16 else down.to(torch.bfloat16),
                    scalar if scalar.dtype is torch.bfloat16 else scalar.to(torch.bfloat16),
                    ep_tree_leaves=k_leaves,
                )

        shared_arg: torch.Tensor | _SharedOverlapCarrier = _SharedOverlapCarrier(
            _compute_shared_deferred,
            (sh_stream, fwd_start_ev, fwd_done_ev),
            bwd_vjp_fn=_compute_shared_expert_vjp if shared_needs_grad else None,
            bwd_overlap_ctx=(sh_stream, bwd_start_ev, bwd_done_ev) if shared_needs_grad else None,
            bwd_params=(gate, up, down, scalar) if shared_needs_grad else (),
        )
        fused_shared_bwd = shared_needs_grad
    else:
        with torch.no_grad():
            weights_0ulp, ids, shared_leaves = _qwen38_ep_route_and_shared(
                x_flat,
                router.to(torch.bfloat16),
                gate.to(torch.bfloat16),
                up.to(torch.bfloat16),
                down.to(torch.bfloat16),
                scalar.to(torch.bfloat16),
                ep_tree_leaves=ep_tree_leaves,
            )
        shared_arg = shared_leaves
        fused_shared_bwd = False

    weights_for_experts = (
        _ZeroUlpRouterBridge.apply(x_flat, router, ids, weights_0ulp)
        if router_needs_grad
        else weights_0ulp
    )

    # Always invoke self.experts(...) — even when x_flat.shape[0] == 0 — so
    # FSDP2 hooks fire natively on the separate ep_fsdp FSDPModule and peers
    # never deadlock on collective all-to-all.
    fused_out = self.experts(
        x_flat,
        ids,
        _Fp32WeightCarrier(weights_for_experts),
        shared_arg,
        ep_group=ep_group,
        ep_tree_leaves=ep_tree_leaves,
    )

    if shared_needs_grad and not fused_shared_bwd:
        out = _ZeroUlpSharedBridge.apply(fused_out, x_flat, gate, up, down, scalar)
    else:
        out = fused_out
    return _non_aliased_view(out, hidden_states)


def _qwen38_sm100_moe_vjp_from_state(saved, needs, grad_output, ids, routed_state):
    """Fast SM100 MoE VJP combining saved-state routed VJP with fused router/shared VJPs."""
    from invariant_kernel.kernels.common.moe.sm100_swiglu_backward import (
        sm100_swiglu_moe_backward_from_state,
    )

    if not any(needs):
        if isinstance(routed_state, list):
            for idx in range(len(routed_state)):
                routed_state[idx] = None
        return (None,) * len(saved)

    hidden_states, router, w13, w2, sgate, sup, sdown, sscalar = saved
    (
        need_x,
        need_router,
        need_w13,
        need_w2,
        need_sgate,
        need_sup,
        need_sdown,
        need_sscalar,
    ) = [bool(n) for n in needs]
    hidden_dim = int(hidden_states.shape[-1])
    x = hidden_states.reshape(-1, hidden_dim).contiguous()
    dy = grad_output.reshape(-1, hidden_dim)
    if dy.dtype is not torch.bfloat16 or not dy.is_contiguous():
        dy = dy.to(torch.bfloat16).contiguous()
    rows = int(x.shape[0])

    if rows == 0:
        if isinstance(routed_state, list):
            for idx in range(len(routed_state)):
                routed_state[idx] = None
        return tuple(
            torch.zeros_like(t) if n else None for t, n in zip(saved, needs, strict=True)
        )

    need_droute = need_x or need_router
    routed_dx, dw13, dw2, droute = sm100_swiglu_moe_backward_from_state(
        routed_state,
        dy,
        needs=(need_x, need_w13, need_w2, need_droute),
        dw_dtype=torch.bfloat16,
        droute_dtype=torch.float32,
        release_state=True,
    )

    dx: torch.Tensor | None = None
    if need_x and routed_dx is not None:
        dx = routed_dx if routed_dx.is_contiguous() else routed_dx.contiguous()

    d_sgate = d_sup = d_sdown = d_sscalar = None
    if need_x or need_sgate or need_sup or need_sdown or need_sscalar:
        dx, d_sgate, d_sup, d_sdown, d_sscalar = shared_expert_vjp_sm100(
            x,
            sgate,
            sup,
            sdown,
            sscalar,
            dy,
            need_x=need_x,
            need_gate=need_sgate,
            need_up=need_sup,
            need_down=need_sdown,
            need_scalar=need_sscalar,
            dx_accum=dx,
        )

    d_router = None
    if need_droute:
        dx, d_router = router_softmax_vjp_sm100(
            x,
            router,
            ids,
            droute,
            num_experts=int(router.shape[0]),
            top_k=int(ids.shape[1]),
            needs_x=need_x,
            needs_router=need_router,
            dx_accum=dx,
        )

    dx_out = (
        dx.reshape(hidden_states.shape).to(hidden_states.dtype)
        if (need_x and dx is not None)
        else None
    )
    dw13_out = dw13.to(w13.dtype) if (need_w13 and dw13 is not None) else None
    dw2_out = dw2.to(w2.dtype) if (need_w2 and dw2 is not None) else None
    return (dx_out, d_router, dw13_out, dw2_out, d_sgate, d_sup, d_sdown, d_sscalar)


class _CompleteMoE(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x, router, w13, w2, gate, up, down, scalar, module):
        parameters = (router, w13, w2, gate, up, down, scalar)
        hidden_size = int(getattr(module, "_qwen38_hidden_size", x.shape[-1]))
        x_flat = x.reshape(-1, hidden_size).contiguous()
        ep_tree_leaves = int(getattr(module, "_qwen38_ep_tree_leaves", 4))
        if getattr(module, "_qwen38_fp8_w8a8", False):
            use_ue8m0 = bool(getattr(module, "_qwen38_fp8_use_ue8m0", True))
            if (
                x_flat.is_cuda
                and qwen38_fp8_complete_moe_forward is _DEFAULT_QWEN38_FP8_COMPLETE_MOE_FORWARD
            ):
                from invariant_kernel.kernels.common.moe.sm100_swiglu import (
                    sm100_cast_expert_weights_bf16,
                )

                w13_b, w2_b = sm100_cast_expert_weights_bf16(w13, w2)
                out, _, _, ids, routed_state = _qwen38_fp8_complete_moe_forward_with_state(
                    x_flat,
                    router.to(torch.bfloat16),
                    w13_b,
                    w2_b,
                    gate.to(torch.bfloat16),
                    up.to(torch.bfloat16),
                    down.to(torch.bfloat16),
                    scalar.to(torch.bfloat16),
                    max_tokens=module._qwen38_moe_max_tokens,
                    ep_tree_leaves=ep_tree_leaves,
                    use_ue8m0=use_ue8m0,
                )
                ctx.has_routed_state = True
                ctx.input_shape = x.shape
                ctx.input_dtype = x.dtype
                ctx.w13_dtype = w13.dtype
                ctx.w2_dtype = w2.dtype
                ctx.expert_offset = routed_state[10]
                ctx.save_for_backward(router, gate, up, down, scalar, ids, *routed_state[:10])
                del w13_b, w2_b, routed_state
                return _non_aliased_view(out, x)

            ctx.has_routed_state = False
            out, _, _, ids = qwen38_fp8_complete_moe_forward(
                x_flat,
                *(p.to(torch.bfloat16) for p in parameters),
                max_tokens=module._qwen38_moe_max_tokens,
                ep_tree_leaves=ep_tree_leaves,
                use_ue8m0=use_ue8m0,
            )
            ctx.save_for_backward(x, *parameters, ids)
            return _non_aliased_view(out, x)

        if x_flat.is_cuda and qwen38_complete_moe_forward is _DEFAULT_QWEN38_COMPLETE_MOE_FORWARD:
            from invariant_kernel.kernels.common.moe.sm100_swiglu import sm100_cast_expert_weights_bf16

            w13_b, w2_b = sm100_cast_expert_weights_bf16(w13, w2)
            out, _, _, ids, routed_state = _qwen38_complete_moe_forward_with_state(
                x_flat,
                router.to(torch.bfloat16),
                w13_b,
                w2_b,
                gate.to(torch.bfloat16),
                up.to(torch.bfloat16),
                down.to(torch.bfloat16),
                scalar.to(torch.bfloat16),
                max_tokens=module._qwen38_moe_max_tokens,
                ep_tree_leaves=ep_tree_leaves,
            )
            ctx.has_routed_state = True
            ctx.input_shape = x.shape
            ctx.input_dtype = x.dtype
            ctx.w13_dtype = w13.dtype
            ctx.w2_dtype = w2.dtype
            ctx.expert_offset = routed_state[10]
            ctx.save_for_backward(router, gate, up, down, scalar, ids, *routed_state[:10])
            del w13_b, w2_b, routed_state
            return _non_aliased_view(out, x)

        ctx.has_routed_state = False
        if ep_tree_leaves == 4:
            out, _, _, ids = qwen38_complete_moe_forward(
                x_flat,
                *(p.to(torch.bfloat16) for p in parameters),
                max_tokens=module._qwen38_moe_max_tokens,
            )
        else:
            out, _, _, ids = qwen38_complete_moe_forward(
                x_flat,
                *(p.to(torch.bfloat16) for p in parameters),
                max_tokens=module._qwen38_moe_max_tokens,
                ep_tree_leaves=ep_tree_leaves,
            )
        ctx.save_for_backward(x, *parameters, ids)
        return _non_aliased_view(out, x)

    @staticmethod
    def backward(ctx, grad):
        if getattr(ctx, "has_routed_state", False):
            router, gate, up, down, scalar, ids, *routed_prefix = ctx.saved_tensors
            routed_state = [*routed_prefix, ctx.expert_offset]
            saved = (
                routed_prefix[0].view(ctx.input_shape),
                router,
                routed_prefix[1],
                routed_prefix[2],
                gate,
                up,
                down,
                scalar,
            )
            hidden_dim = int(saved[0].shape[-1])
            if (
                saved[0].is_cuda
                and saved[0].dtype is torch.bfloat16
                and hidden_dim in (2048, 2560)
                and router.ndim == 2
                and router.shape[1] == hidden_dim
                and router.shape[0] in (256, 512)
                and gate.ndim == 2
                and gate.shape[1] == hidden_dim
                and up.shape == gate.shape
                and down.shape == (hidden_dim, gate.shape[0])
                and scalar.shape == (1, hidden_dim)
                and ids.ndim == 2
                and ids.shape[1] in (8, 10)
                and is_sm100(saved[0].device)
            ):
                gradients = _qwen38_sm100_moe_vjp_from_state(
                    saved, ctx.needs_input_grad[:-1], grad, ids, routed_state
                )
            else:
                gradients = qwen38_moe_vjp(
                    saved, ctx.needs_input_grad[:-1], grad, ids, routed_state=routed_state,
                )
            dx, d_router, dw13, dw2, *d_shared = gradients
            if dx is not None and dx.dtype is not ctx.input_dtype:
                dx = dx.to(ctx.input_dtype)
            if dw13 is not None and dw13.dtype is not ctx.w13_dtype:
                dw13 = dw13.to(ctx.w13_dtype)
            if dw2 is not None and dw2.dtype is not ctx.w2_dtype:
                dw2 = dw2.to(ctx.w2_dtype)
            values = (dx, d_router, dw13, dw2, *d_shared)
        else:
            *saved, ids = ctx.saved_tensors
            values = qwen38_moe_vjp(saved, ctx.needs_input_grad[:-1], grad, ids)
        return (*values, None)


def _moe_valid_forward(self, hidden_states):
    ep_size, _, ep_group = _resolve_ep_state(self)
    if ep_size > 1:
        return _moe_ep_valid_forward(self, hidden_states, ep_size=ep_size, ep_group=ep_group)
    params = _moe_parameters(self)
    if torch.is_grad_enabled() and any(p.requires_grad for p in (hidden_states, *params)):
        return _CompleteMoE.apply(hidden_states, *params, self)
    hidden_size = int(getattr(self, "_qwen38_hidden_size", hidden_states.shape[-1]))
    x_flat = hidden_states.reshape(-1, hidden_size).contiguous()
    if x_flat.is_cuda:
        from invariant_kernel.kernels.common.moe.sm100_swiglu import sm100_cast_expert_weights_bf16

        w13_b, w2_b = sm100_cast_expert_weights_bf16(params[1], params[2])
        wire_params = (
            params[0].to(torch.bfloat16),
            w13_b,
            w2_b,
            *(p.to(torch.bfloat16) for p in params[3:]),
        )
    else:
        wire_params = tuple(p.to(torch.bfloat16) for p in params)
    ep_tree_leaves = int(getattr(self, "_qwen38_ep_tree_leaves", 4))
    if getattr(self, "_qwen38_fp8_w8a8", False):
        out, *_ = qwen38_fp8_complete_moe_forward(
            x_flat,
            *wire_params,
            max_tokens=self._qwen38_moe_max_tokens,
            ep_tree_leaves=ep_tree_leaves,
            use_ue8m0=bool(getattr(self, "_qwen38_fp8_use_ue8m0", True)),
        )
    elif ep_tree_leaves == 4:
        out, *_ = qwen38_complete_moe_forward(
            x_flat,
            *wire_params,
            max_tokens=self._qwen38_moe_max_tokens,
        )
    else:
        out, *_ = qwen38_complete_moe_forward(
            x_flat,
            *wire_params,
            max_tokens=self._qwen38_moe_max_tokens,
            ep_tree_leaves=ep_tree_leaves,
        )
    del wire_params
    return _non_aliased_view(out, hidden_states)


def _moe_forward(self, hidden_states):
    from .row_metadata import current_rows

    rows = current_rows()
    if rows is None:
        return _moe_valid_forward(self, hidden_states)
    return rows.scatter(_moe_valid_forward(self, rows.pack(hidden_states)))


def _resolve_moe_model_spec(
    model: torch.nn.Module,
    spec: Qwen4ModelSpec | None,
) -> Qwen4ModelSpec:
    if spec is not None:
        return spec
    try:
        return resolve_qwen4_spec(model)
    except ValueError:
        pass
    for module in model.modules():
        if module.__class__.__name__ == "Qwen4ExpTextSparseMoeBlock":
            gate = getattr(module, "gate", None)
            w = getattr(gate, "weight", None)
            if isinstance(w, torch.Tensor) and w.ndim == 2:
                try:
                    return resolve_qwen4_spec_from_dims(
                        int(w.shape[1]), num_experts=int(w.shape[0])
                    )
                except ValueError:
                    pass
    return QWEN38_FLASH_NEXT_SPEC


def _assert_qwen38_moe_instance(
    module,
    *,
    allow_ep_sharded: bool = False,
    spec: Qwen4ModelSpec | None = None,
):
    resolved_spec = _resolve_moe_model_spec(module, spec)
    moe = resolved_spec.moe
    parameters = dict(module.named_parameters())
    w13 = parameters.get("experts.gate_up_proj")
    if w13 is None or w13.ndim != 3:
        raise RuntimeError(
            f"{resolved_spec.display_name} MoE experts.gate_up_proj must have shape "
            f"({moe.num_experts}, {moe.w13_rows}, {moe.hidden_size})"
        )
    local_experts = int(w13.shape[0])
    if allow_ep_sharded:
        if local_experts <= 0 or moe.num_experts % local_experts != 0:
            raise RuntimeError(
                f"{resolved_spec.display_name} MoE experts.gate_up_proj dim-0 must divide "
                f"{moe.num_experts}, got {local_experts}"
            )
    elif local_experts != moe.num_experts:
        raise RuntimeError(
            f"{resolved_spec.display_name} MoE experts.gate_up_proj must have shape "
            f"({moe.num_experts}, {moe.w13_rows}, {moe.hidden_size})"
        )
    shapes = (
        (moe.num_experts, moe.hidden_size),
        (local_experts, moe.w13_rows, moe.hidden_size),
        (local_experts, moe.hidden_size, moe.intermediate_size),
        (moe.shared_intermediate, moe.hidden_size),
        (moe.shared_intermediate, moe.hidden_size),
        (moe.hidden_size, moe.shared_intermediate),
        (1, moe.hidden_size),
    )
    for name, shape in zip(_MOE_PARAMETER_NAMES, shapes, strict=True):
        value = parameters.get(name)
        if value is None or tuple(value.shape) != shape:
            raise RuntimeError(
                f"{resolved_spec.display_name} MoE {name} must have shape {shape}"
            )
    if int(module.gate.top_k) != moe.top_k or not bool(module.gate.norm_topk_prob):
        raise RuntimeError(
            f"{resolved_spec.display_name} MoE requires normalized ordered top-{moe.top_k}"
        )


def install_qwen38_moe_hf_forward(
    model,
    *,
    max_tokens: int | None = None,
    strict: bool = True,
    ep_state_fn: Callable[[], tuple[int, int, Any | None]] | None = None,
    ep_tree_leaves: int | None = None,
    fp8_w8a8: bool = False,
    fp8_use_ue8m0: bool = True,
    spec: Qwen4ModelSpec | None = None,
):
    """Bind before FSDP inventories Parameters; checkpoint keys stay unchanged."""
    resolved_spec = _resolve_moe_model_spec(model, spec)
    raw_leaves = (
        resolved_spec.moe.default_ep_tree_leaves
        if ep_tree_leaves is None
        else ep_tree_leaves
    )
    allowed_leaves = (4, 8) if (resolved_spec.slug == "qwen38" and strict) else (0, 4, 8)
    if isinstance(raw_leaves, bool) or raw_leaves not in allowed_leaves:
        raise ValueError(
            f"{resolved_spec.display_name} MoE requires ep_tree_leaves in {allowed_leaves}, "
            f"got {raw_leaves!r}"
        )
    resolved_leaves = int(raw_leaves)
    resolved_max_tokens = (
        QWEN38_MOE_STRUCTURAL_MAX_TOKENS if max_tokens is None else int(max_tokens)
    )
    if not 0 < resolved_max_tokens <= QWEN38_MOE_STRUCTURAL_MAX_TOKENS:
        raise ValueError(
            f"Q38 MoE capacity must be in [1,{QWEN38_MOE_STRUCTURAL_MAX_TOKENS}]"
        )
    moe = resolved_spec.moe
    count = 0
    for module in model.modules():
        if module.__class__.__name__ != "Qwen4ExpTextSparseMoeBlock":
            continue
        _assert_qwen38_moe_instance(
            module, allow_ep_sharded=ep_state_fn is not None, spec=resolved_spec
        )
        if not hasattr(module, "_qwen38_original_moe_forward"):
            module._qwen38_original_moe_forward = module.forward
        module.forward = MethodType(_moe_forward, module)
        module._qwen38_moe_max_tokens = resolved_max_tokens
        module._qwen38_ep_state_fn = ep_state_fn
        module._qwen38_ep_tree_leaves = resolved_leaves
        module._qwen38_num_experts = int(moe.num_experts)
        module._qwen38_top_k = int(moe.top_k)
        module._qwen38_hidden_size = int(moe.hidden_size)
        module._qwen38_intermediate_size = int(moe.intermediate_size)
        module._qwen38_fp8_w8a8 = bool(fp8_w8a8)
        module._qwen38_fp8_use_ue8m0 = bool(fp8_use_ue8m0)
        experts = getattr(module, "experts", None)
        if experts is not None:
            experts._qwen38_num_experts = int(moe.num_experts)
            experts._qwen38_top_k = int(moe.top_k)
            experts._qwen38_hidden_size = int(moe.hidden_size)
            experts._qwen38_intermediate_size = int(moe.intermediate_size)
            experts._qwen38_fp8_w8a8 = bool(fp8_w8a8)
            experts._qwen38_fp8_use_ue8m0 = bool(fp8_use_ue8m0)
            if ep_state_fn is not None:
                if not hasattr(experts, "_qwen38_original_experts_forward"):
                    experts._qwen38_original_experts_forward = experts.forward
                experts.forward = MethodType(_moe_experts_ep_forward, experts)
                experts._qwen38_ep_state_fn = ep_state_fn
                experts._qwen38_ep_tree_leaves = resolved_leaves
        count += 1
    if strict and count != resolved_spec.num_layers:
        raise RuntimeError(
            f"{resolved_spec.display_name} expected {resolved_spec.num_layers} MoE blocks, "
            f"found {count}"
        )
    summary: dict[str, Any] = dict(
        moe_blocks=count,
        forward_provider=(
            f"sm100_fp8_w8a8_complete_virtual_ep{resolved_leaves}"
            if fp8_w8a8
            else f"canonical_cute_complete_virtual_ep{resolved_leaves}"
        ),
        backward_provider="native_quack_saved_state",
        ep_all2all_bound=ep_state_fn is not None,
        ep_tree_leaves=resolved_leaves,
        admission="requires_engine_qualification",
    )
    if fp8_w8a8:
        summary["fp8_w8a8"] = True
        summary["fp8_use_ue8m0"] = bool(fp8_use_ue8m0)
    return summary


_QWEN38_ROPE_FP32_BUFFER_KEYS: tuple[str, ...] = ("inv_freq", "original_inv_freq")


def preserve_qwen38_fp32_state_across_module_to(model: torch.nn.Module) -> None:
    """Keep GDN ``A_log`` Parameters and RoPE ``inv_freq`` buffers in FP32 across ``_apply``."""
    for mod in model.modules():
        if "A_log" in mod._parameters and not getattr(mod, "_qwen38_a_log_to_guarded", False):
            orig_apply = mod._apply

            def _guarded_a_log_apply(self_mod, fn, recurse=True, *, _orig=orig_apply):
                a_log = self_mod._parameters.get("A_log")
                a_log_fp32 = isinstance(a_log, torch.nn.Parameter) and a_log.dtype is torch.float32
                if not a_log_fp32 or a_log.is_meta:
                    return _orig(fn, recurse=recurse)
                probe = fn(torch.empty(0, dtype=torch.float32, device=a_log.device))
                if probe.dtype is torch.float32:
                    # Device-only or FP32-preserving moves (e.g. FSDP2 CPU offload/reload)
                    # must pass straight through Module._apply so FSDP2 DTensors migrate
                    # their local shards cleanly without device/local storage skew.
                    return _orig(fn, recurse=recurse)
                self_mod._parameters["A_log"] = None
                try:
                    out = _orig(fn, recurse=recurse)
                finally:
                    if probe.device != a_log.device:
                        moved = a_log.to(device=probe.device, dtype=torch.float32)
                        torch.utils.swap_tensors(
                            a_log,
                            torch.nn.Parameter(moved, requires_grad=a_log.requires_grad),
                        )
                    self_mod._parameters["A_log"] = a_log
                return out

            mod._apply = MethodType(_guarded_a_log_apply, mod)
            mod._qwen38_a_log_to_guarded = True

        if any(k in mod._buffers for k in _QWEN38_ROPE_FP32_BUFFER_KEYS) and not getattr(
            mod, "_qwen38_rope_buf_to_guarded", False
        ):
            orig_buf_apply = mod._apply

            def _guarded_rope_buf_apply(self_mod, fn, recurse=True, *, _orig=orig_buf_apply):
                fp32_bufs = {
                    k: buf
                    for k in _QWEN38_ROPE_FP32_BUFFER_KEYS
                    if isinstance((buf := self_mod._buffers.get(k)), torch.Tensor)
                    and buf.dtype is torch.float32
                    and not buf.is_meta
                }
                if not fp32_bufs:
                    return _orig(fn, recurse=recurse)
                sample_buf = next(iter(fp32_bufs.values()))
                probe = fn(torch.empty(0, dtype=torch.float32, device=sample_buf.device))
                if probe.dtype is torch.float32:
                    return _orig(fn, recurse=recurse)
                for k in fp32_bufs:
                    self_mod._buffers[k] = None
                try:
                    out = _orig(fn, recurse=recurse)
                finally:
                    for k, buf in fp32_bufs.items():
                        self_mod._buffers[k] = buf.to(device=probe.device, dtype=torch.float32)
                return out

            mod._apply = MethodType(_guarded_rope_buf_apply, mod)
            mod._qwen38_rope_buf_to_guarded = True


__all__ = [
    "install_qwen38_moe_hf_forward",
    "preserve_qwen38_fp32_state_across_module_to",
]
