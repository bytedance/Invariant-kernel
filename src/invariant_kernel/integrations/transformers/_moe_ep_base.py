# Copyright (c) 2026 ByteDance Ltd. and/or its affiliates
# SPDX-License-Identifier: MIT

"""Shared FSDP2-native 0-ULP Expert Parallelism bridges for Qwen MoE models."""
from __future__ import annotations

from typing import Any

import torch
import torch.nn.functional as F

from invariant_kernel.kernels.common.moe.shared_expert_vjp import (
    router_softmax_vjp_sm100,
    shared_expert_vjp_sm100,
)


def resolve_ep_state(
    module: torch.nn.Module,
    *,
    attr_name: str,
    num_experts: int,
    label: str,
) -> tuple[int, int, Any | None]:
    """Resolve and validate active ``(ep_size, ep_rank, ep_group)`` for an MoE block."""
    ep_state_fn = getattr(module, attr_name, None)
    if ep_state_fn is None:
        return 1, 0, None
    ep_size, ep_rank, ep_group = ep_state_fn()
    ep_size = int(ep_size)
    if ep_size <= 1:
        return 1, 0, None
    ep_rank = int(ep_rank)
    if num_experts % ep_size != 0:
        raise RuntimeError(
            f"{label} EP requires ep_size dividing {num_experts}, got {ep_size}"
        )
    if not 0 <= ep_rank < ep_size or ep_group is None:
        raise RuntimeError(
            f"{label} EP={ep_size} requires valid ep_rank in [0, {ep_size}) and non-None ep_group"
        )
    return ep_size, ep_rank, ep_group


def local_expert_bf16(param: torch.Tensor) -> torch.Tensor:
    """Unwrap an optional DTensor local shard into a contiguous BF16 Tensor."""
    tensor = param.to_local() if hasattr(param, "to_local") else param
    if tensor.dtype is not torch.bfloat16:
        tensor = tensor.to(torch.bfloat16)
    if not tensor.is_contiguous():
        tensor = tensor.contiguous()
    return tensor


class Fp32WeightCarrier:
    """Carry FP32 routing weights across FSDP2 ``cast_forward_inputs=True`` untouched."""

    __slots__ = ("tensor",)

    def __init__(self, tensor: torch.Tensor) -> None:
        self.tensor = tensor


class ZeroUlpRouterBridge(torch.autograd.Function):
    """Preserve exact 0-ULP FP32 route weights in forward; recompute softmax VJP in backward."""

    @staticmethod
    def forward(ctx, x_flat, router, ids, weights_0ulp):
        ctx.save_for_backward(x_flat, router, ids)
        return weights_0ulp

    @staticmethod
    def backward(ctx, droute):
        needs_x = ctx.needs_input_grad[0]
        needs_r = ctx.needs_input_grad[1]
        if not (needs_x or needs_r):
            return (None, None, None, None)
        x_flat, router, ids = ctx.saved_tensors
        if x_flat.shape[0] == 0:
            return (
                torch.zeros_like(x_flat) if needs_x else None,
                torch.zeros_like(router) if needs_r else None,
                None,
                None,
            )
        if (
            x_flat.is_cuda
            and x_flat.dtype is torch.bfloat16
            and router.ndim == 2
            and router.shape[1] == x_flat.shape[1]
            and router.shape[0] in (256, 512)
            and ids.ndim == 2
            and ids.shape[1] in (8, 10)
        ):
            x_c = x_flat if x_flat.is_contiguous() else x_flat.contiguous()
            dx, dr = router_softmax_vjp_sm100(
                x_c,
                router,
                ids,
                droute,
                num_experts=int(router.shape[0]),
                top_k=int(ids.shape[1]),
                needs_x=needs_x,
                needs_router=needs_r,
            )
            return (dx, dr, None, None)

        with torch.enable_grad():
            x_req = x_flat.detach().requires_grad_(needs_x)
            r_req = router.detach().requires_grad_(needs_r)
            r_b = r_req if r_req.dtype is torch.bfloat16 else r_req.to(torch.bfloat16)
            logits = F.linear(x_req, r_b)
            probs = F.softmax(logits, dim=-1, dtype=torch.float32)
            valid = ids >= 0
            safe_ids = ids.clamp_min(0).to(torch.int64)
            selected = torch.where(
                valid,
                probs.gather(1, safe_ids),
                torch.zeros((), device=probs.device, dtype=probs.dtype),
            )
            denom = selected.sum(dim=-1, keepdim=True)
            pos = denom > 0
            weights = torch.where(
                pos,
                selected / torch.where(pos, denom, torch.ones_like(denom)),
                torch.zeros_like(selected),
            )
            inputs = []
            if needs_x:
                inputs.append(x_req)
            if needs_r:
                inputs.append(r_req)
            grads = torch.autograd.grad(weights, inputs, droute.to(torch.float32))
        idx = 0
        dx = grads[idx] if needs_x else None
        if needs_x:
            idx += 1
        dr = grads[idx] if needs_r else None
        return (dx, dr, None, None)


def compute_shared_expert_vjp(
    x_flat: torch.Tensor,
    gate: torch.Tensor,
    up: torch.Tensor,
    down: torch.Tensor,
    scalar: torch.Tensor,
    grad_out: torch.Tensor,
    needs_shared: tuple[bool, bool, bool, bool, bool],
) -> tuple[torch.Tensor | None, ...]:
    """Compute fused SM100 shared-expert VJP with eager fallback for CPU / non-canonical shapes."""
    tensors = (x_flat, gate, up, down, scalar)
    if x_flat.shape[0] == 0:
        return tuple(
            torch.zeros_like(t) if need else None
            for t, need in zip(tensors, needs_shared, strict=True)
        )
    hidden = int(x_flat.shape[1]) if x_flat.ndim == 2 else -1
    if (
        x_flat.is_cuda
        and x_flat.dtype is torch.bfloat16
        and hidden in (2048, 2560)
        and gate.ndim == 2
        and gate.shape[1] == hidden
        and up.shape == gate.shape
        and down.shape == (hidden, gate.shape[0])
        and scalar.shape == (1, hidden)
    ):
        need_x, need_gate, need_up, need_down, need_scalar = needs_shared
        x_c = x_flat if x_flat.is_contiguous() else x_flat.contiguous()
        return shared_expert_vjp_sm100(
            x_c,
            gate,
            up,
            down,
            scalar,
            grad_out,
            need_x=need_x,
            need_gate=need_gate,
            need_up=need_up,
            need_down=need_down,
            need_scalar=need_scalar,
        )

    with torch.enable_grad():
        req = tuple(
            t.detach().requires_grad_(need)
            for t, need in zip(tensors, needs_shared, strict=True)
        )
        x_req, gate_req, up_req, down_req, scalar_req = req
        gate_b = gate_req if gate_req.dtype is torch.bfloat16 else gate_req.to(torch.bfloat16)
        up_b = up_req if up_req.dtype is torch.bfloat16 else up_req.to(torch.bfloat16)
        down_b = down_req if down_req.dtype is torch.bfloat16 else down_req.to(torch.bfloat16)
        scalar_b = (
            scalar_req if scalar_req.dtype is torch.bfloat16 else scalar_req.to(torch.bfloat16)
        )
        shared_act = F.silu(F.linear(x_req, gate_b)) * F.linear(x_req, up_b)
        shared_out = F.linear(shared_act, down_b) * torch.sigmoid(F.linear(x_req, scalar_b))
        needed_inputs = [t for t, need in zip(req, needs_shared, strict=True) if need]
        grads = torch.autograd.grad(
            shared_out, needed_inputs, grad_out.to(shared_out.dtype)
        )
    grad_iter = iter(grads)
    return tuple(next(grad_iter) if need else None for need in needs_shared)


class ZeroUlpSharedBridge(torch.autograd.Function):
    """Preserve exact 0-ULP MoE output in forward; recompute shared-expert VJP in backward."""

    @staticmethod
    def forward(ctx, fused_out, x_flat, gate, up, down, scalar):
        ctx.save_for_backward(x_flat, gate, up, down, scalar)
        return fused_out

    @staticmethod
    def backward(ctx, grad_out):
        needs_fused = ctx.needs_input_grad[0]
        dfused = grad_out if needs_fused else None
        needs_shared = tuple(bool(v) for v in ctx.needs_input_grad[1:6])
        if not any(needs_shared):
            return (dfused, None, None, None, None, None)
        x_flat, gate, up, down, scalar = ctx.saved_tensors
        shared_grads = compute_shared_expert_vjp(
            x_flat, gate, up, down, scalar, grad_out, needs_shared
        )
        return (dfused, *shared_grads)


__all__ = [
    "Fp32WeightCarrier",
    "ZeroUlpRouterBridge",
    "ZeroUlpSharedBridge",
    "compute_shared_expert_vjp",
    "local_expert_bf16",
    "resolve_ep_state",
]
