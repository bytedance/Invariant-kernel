# Copyright (c) 2026 ByteDance Ltd. and/or its affiliates
# SPDX-License-Identifier: MIT

"""Opt-in native expert tiles for bounded training chunks with at least 2K rows.

The smaller-chunk fallback, saved state and qualified gather backward keep
their existing semantics. This installer does not alter rollout dispatch.
"""
from __future__ import annotations

from types import MethodType

import torch

from invariant_kernel.kernels.gemma4.moe.moe import (
    gemma4_moe_native_schedule_forward,
)
from ._installation import modules_before_fsdp
from .gather_moe import _GatherExperts, _gather_experts_forward
from .invariant_moe import (
    _fixed_route_hf_reference, _is_target_experts, _load_shared_complete_expert_api,
)


NATIVE_SCHEDULE_MIN_TOKENS = 2048


class _NativeScheduleGatherExperts(_GatherExperts):
    @staticmethod
    def forward(ctx, hidden, w13, w2, weights, ids, allow_reference_on_cpu,
                token_chunk, direct_accumulation):
        if token_chunk <= 0:
            raise ValueError("MoE token chunk must be positive")
        ids = ids.to(torch.int32).contiguous()
        ctx.save_for_backward(hidden, w13, w2, weights, ids)
        ctx.allow_reference_on_cpu = allow_reference_on_cpu
        ctx.token_chunk = token_chunk
        ctx.direct_accumulation = direct_accumulation
        if hidden.is_cuda:
            operation = _load_shared_complete_expert_api()
        else:
            if not allow_reference_on_cpu:
                raise RuntimeError("Gemma bounded MoE requires CUDA; CPU reference is test-only")
            operation = _fixed_route_hf_reference
        if not hidden.shape[0]:
            return torch.empty_like(hidden)
        if hidden.shape[0] <= token_chunk:
            if hidden.is_cuda and hidden.shape[0] >= NATIVE_SCHEDULE_MIN_TOKENS:
                operation = gemma4_moe_native_schedule_forward
            return operation(hidden, w13, w2, weights, ids)
        output = torch.empty_like(hidden)
        for start in range(0, hidden.shape[0], token_chunk):
            rows = slice(start, min(start + token_chunk, hidden.shape[0]))
            chunk_operation = operation
            if hidden.is_cuda and rows.stop - rows.start >= NATIVE_SCHEDULE_MIN_TOKENS:
                chunk_operation = gemma4_moe_native_schedule_forward
            output[rows] = chunk_operation(hidden[rows], w13, w2, weights[rows], ids[rows])
        return output


def _native_schedule_experts_forward(self, hidden_states, topk_ids, topk_weights):
    return _NativeScheduleGatherExperts.apply(
        hidden_states, self.gate_up_proj, self.down_proj, topk_weights, topk_ids,
        self._gemma4_allow_reference_experts, self._gemma4_moe_token_chunk,
        self._gemma4_moe_direct_accumulation,
    )


def install_gemma4_native_schedule_moe(model):
    """Preflight every target before preserving the existing bounded policy."""
    modules = modules_before_fsdp(model, "install Gemma native-schedule MoE")
    targets = [m for m in modules if _is_target_experts(m)]
    pending = []
    for module in targets:
        method = getattr(module.forward, "__func__", None)
        installed = getattr(module, "_gemma4_native_schedule_moe_installed", False)
        chunk = getattr(module, "_gemma4_moe_token_chunk", None)
        if (not getattr(module, "_gemma4_invariant_experts_installed", False)
                or getattr(module, "_gemma4_gather_moe_installed", False) is not True
                or type(chunk) is not int or chunk <= 0
                or type(getattr(module, "_gemma4_moe_direct_accumulation", None)) is not bool
                or type(getattr(module, "_gemma4_allow_reference_experts", None)) is not bool):
            raise RuntimeError("install the bounded invariant gather Gemma experts before native schedule")
        if method is _native_schedule_experts_forward and installed is True:
            continue
        if method is not _gather_experts_forward or installed:
            raise RuntimeError("native schedule requires the exact gather Gemma expert forward")
        pending.append(module)
    for module in pending:
        module.forward = MethodType(_native_schedule_experts_forward, module)
        module._gemma4_native_schedule_moe_installed = True
        module._gemma4_experts_forward_backend = "triton_native_schedule_m_ge_2048"
    return {"installed": len(pending), "already_installed": len(targets) - len(pending)}


__all__ = ["install_gemma4_native_schedule_moe"]
