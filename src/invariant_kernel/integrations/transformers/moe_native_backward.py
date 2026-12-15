# Copyright (c) 2026 ByteDance Ltd. and/or its affiliates
# SPDX-License-Identifier: Apache-2.0
#
# This file has been modified by ByteDance Ltd. and/or its affiliates on 2026-09-21.
#
# Original file was released under the Apache License 2.0, with the full
# license text available at https://www.apache.org/licenses/LICENSE-2.0.
#
# This modified file is released under the same license.

# Copyright 2025 Bytedance Ltd. and/or its affiliates.
# Native grouped VJP sequence adapted from VeOmni under Apache-2.0.
# https://www.apache.org/licenses/LICENSE-2.0
"""Q35/Q38 direct native MoE VJP; the invariant forward is unchanged.

When ``_CompleteMoE.forward`` supplies forward-saved ``routed_state`` (``fc1``,
sort indices, and BF16 wire weights), backward runs directly through
``sm100_swiglu_moe_backward_from_state`` with zero ``W13`` recomputation, zero
duplicate sort, and zero master-weight re-cast. Direct stateless callers retain
the ``sm100_swiglu_moe_backward`` path.
"""
from __future__ import annotations

import torch
import torch.nn.functional as F


def native_moe_vjp(saved, needs, grad_output, ids, *, routed_state=None):
    """Use saved actual routes, fused SM100 gather/dSwiGLU VJPs, and native small VJPs.

    Official Parameters are borrowed and cast locally, never replaced. When
    ``routed_state`` is provided by ``_CompleteMoE.forward``, backward reuses
    the forward-saved ``fc1``, sort metadata, and BF16 expert wire weights via
    ``sm100_swiglu_moe_backward_from_state``. Shared expert/router use ordinary
    PyTorch autograd.
    """
    from invariant_kernel.kernels.common.moe.sm100_swiglu import sm100_cast_expert_weights_bf16
    from invariant_kernel.kernels.common.moe.sm100_swiglu_backward import (
        sm100_swiglu_moe_backward,
        sm100_swiglu_moe_backward_from_state,
    )

    if not any(needs):
        return (None,) * len(saved)
    if not saved[0].is_cuda or saved[0].dtype != torch.bfloat16:
        raise ValueError("native Qwen MoE backward requires CUDA BF16 hidden states")
    x = saved[0].reshape(-1, saved[0].shape[-1]).contiguous()
    dy = grad_output.reshape_as(x).contiguous()

    # Keep native router/shared derivatives, including cast-back to FP32 master
    # Parameters. Their graph is small and requires the native shared primal.
    small_saved = (saved[0], saved[1], *saved[4:])
    small_needs = (needs[0], needs[1], *needs[4:])
    leaves = [t.detach().requires_grad_(n) for t, n in zip(small_saved, small_needs, strict=True)]
    router_x = saved[0].detach().requires_grad_(needs[0])
    with torch.enable_grad():
        sx = leaves[0].reshape_as(x)
        sr, sgate, sup, sdown, sscalar = [p.to(torch.bfloat16) for p in leaves[1:]]
        logits = F.linear(router_x.reshape_as(x), sr)
        probability = F.softmax(logits, dim=-1, dtype=torch.float32)
        weights = probability.gather(1, ids.long())
        weights = (weights / weights.sum(-1, keepdim=True)).to(logits.dtype)
        shared = F.linear(F.silu(F.linear(sx, sgate)) * F.linear(sx, sup), sdown)
        shared = shared * torch.sigmoid(F.linear(sx, sscalar))

    need_droute = bool(weights.requires_grad)
    routed_needs = (bool(needs[0]), bool(needs[2]), bool(needs[3]), need_droute)
    if routed_state is not None:
        routed_dx, dw13, dw2, droute = sm100_swiglu_moe_backward_from_state(
            routed_state,
            dy,
            needs=routed_needs,
            dw_dtype=torch.bfloat16,
            droute_dtype=weights.dtype,
            release_state=True,
        )
    else:
        w13, w2 = sm100_cast_expert_weights_bf16(saved[2], saved[3])
        routed_dx, dw13, dw2, droute = sm100_swiglu_moe_backward(
            x, w13, w2, weights.detach(), dy, ids,
            needs=routed_needs,
            dw13_dtype=torch.bfloat16,
            dw2_dtype=torch.bfloat16,
        )
        del w13, w2

    active = [t for t in leaves if t.requires_grad]
    if needs[0]:
        active.append(router_x)
    if active:
        outputs, upstream = [], []
        if need_droute:
            outputs.append(weights)
            upstream.append(droute.reshape_as(weights))
        if shared.requires_grad:
            outputs.append(shared)
            upstream.append(dy)
        small_grads = iter(torch.autograd.grad(outputs, active, upstream))
        small = [next(small_grads) if n else None for n in small_needs]
        router_dx = next(small_grads) if needs[0] else None
    else:
        small = [None] * len(leaves)
    if needs[0]:
        # Preserve native autograd's BF16 accumulation order: shared+routed,
        # then router. Combining router+shared first changes rounded dx.
        small[0] = (small[0] + routed_dx.view_as(saved[0])) + router_dx
    grads = (small[0], small[1], dw13, dw2, *small[2:])
    return tuple(g.to(t.dtype) if need else None
                 for g, t, need in zip(grads, saved, needs, strict=True))
