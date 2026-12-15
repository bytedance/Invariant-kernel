# Copyright (c) 2026 ByteDance Ltd. and/or its affiliates
# SPDX-License-Identifier: MIT

"""Fused SM100 attention glue (Q/K/V multi-linear + RMSNorm+RoPE + strided V-norm).

Preserves exact 0-ULP forward arithmetic, Parameter identities, checkpoint keys,
and module hooks. Falls back cleanly to the original HF attention forward when
KV caching, KV sharing, row-gathering, external RoPE overrides, non-SM100
devices, or submodule hooks are active.
"""

from __future__ import annotations

from types import MethodType
from typing import Any

import torch
from torch.nn.modules import module as module_api

from invariant_kernel.kernels.common.arch import is_sm100
from invariant_kernel.kernels.gemma4.rms_norm import gemma4_26b_a4b_rms_norm_forward
from invariant_kernel.kernels.gemma4.sft_glue import (
    gemma4_rms_norm_rope_bwd,
    gemma4_rms_norm_rope_fwd,
    gemma4_unweighted_rms_norm_bwd_strided,
)

from ..controlled_linear import can_fuse_multi_linears, run_fused_multi_linears
from ._installation import modules_before_fsdp
from .direct_rope import gemma4_direct_rope_route_is_active
from .invariant_linear import _invariant_projection_forward, _load_shared_linear_api
from .invariant_rms_norm import _invariant_rms_norm_forward
from .rms_norm_backward import _candidate_forward as _rms_bwd_candidate_forward

_HOOKS = ("_forward_pre_hooks", "_forward_hooks", "_backward_pre_hooks", "_backward_hooks")
_FSDP_MARKERS = ("_fsdp_param_group", "_fsdp_wrapped_module")


def _has_hooks_or_fsdp(module: torch.nn.Module) -> bool:
    if any(getattr(module, name, None) for name in _HOOKS):
        return True
    if any(hasattr(module, marker) for marker in _FSDP_MARKERS):
        return True
    return False


def _has_global_hooks() -> bool:
    return any(getattr(module_api, "_global" + name, None) for name in _HOOKS)


def _is_installed_norm(module: torch.nn.Module) -> bool:
    fn = getattr(module.forward, "__func__", None)
    return (
        getattr(module, "_gemma4_invariant_rms_norm_installed", False)
        and fn in (_invariant_rms_norm_forward, _rms_bwd_candidate_forward)
        and not _has_hooks_or_fsdp(module)
    )


class _FusedRMSNormRoPE(torch.autograd.Function):
    @staticmethod
    def forward(
        ctx: Any,
        x: torch.Tensor,
        weight: torch.Tensor,
        cos: torch.Tensor,
        sin: torch.Tensor,
        eps: float,
    ) -> torch.Tensor:
        need_bwd = any(ctx.needs_input_grad[:2])
        out, _, cache, inv, broadcast_batch = gemma4_rms_norm_rope_fwd(
            x, weight, cos, sin, eps=eps, save_for_bwd=need_bwd, emit_unweighted_v=False
        )
        if need_bwd:
            ctx.save_for_backward(x, weight, cache, inv)
            ctx.broadcast_batch = broadcast_batch
        return out

    @staticmethod
    def backward(ctx: Any, grad_output: torch.Tensor):
        x, weight, cache, inv = ctx.saved_tensors
        dx, dw = gemma4_rms_norm_rope_bwd(
            x,
            weight,
            cache,
            inv,
            grad_output,
            broadcast_batch=ctx.broadcast_batch,
            needs_dx=ctx.needs_input_grad[0],
            needs_dw=ctx.needs_input_grad[1],
        )
        return dx, dw, None, None, None


class _FusedKvEqNormRoPE(torch.autograd.Function):
    """Fuse Full-attention k_eq_v: ``k = rope(k_norm(kv))`` and ``v = v_norm(kv)``."""

    @staticmethod
    def forward(
        ctx: Any,
        kv: torch.Tensor,
        k_weight: torch.Tensor,
        cos: torch.Tensor,
        sin: torch.Tensor,
        eps: float,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        ctx.set_materialize_grads(False)
        need_bwd = any(ctx.needs_input_grad[:2])
        k_out, v_out, cache, inv, broadcast_batch = gemma4_rms_norm_rope_fwd(
            kv, k_weight, cos, sin, eps=eps, save_for_bwd=need_bwd, emit_unweighted_v=True
        )
        assert v_out is not None
        if need_bwd:
            ctx.save_for_backward(kv, k_weight, cache, inv)
            ctx.broadcast_batch = broadcast_batch
        return k_out, v_out

    @staticmethod
    def backward(ctx: Any, grad_k: torch.Tensor | None, grad_v: torch.Tensor | None):
        kv, k_weight, cache, inv = ctx.saved_tensors
        dx, dw = gemma4_rms_norm_rope_bwd(
            kv,
            k_weight,
            cache,
            inv,
            grad_k,
            grad_v=grad_v,
            broadcast_batch=ctx.broadcast_batch,
            needs_dx=ctx.needs_input_grad[0],
            needs_dw=ctx.needs_input_grad[1],
        )
        return dx, dw, None, None, None


class _StridedUnweightedRMSNorm(torch.autograd.Function):
    """Exact 0-ULP unweighted V-norm forward with zero-copy strided-grad backward."""

    @staticmethod
    def forward(ctx: Any, x: torch.Tensor, eps: float) -> torch.Tensor:
        out = gemma4_26b_a4b_rms_norm_forward(x, None, eps)
        ctx.save_for_backward(x)
        ctx.eps = float(eps)
        return out

    @staticmethod
    def backward(ctx: Any, grad_output: torch.Tensor):
        (x,) = ctx.saved_tensors
        if not ctx.needs_input_grad[0]:
            return None, None
        return gemma4_unweighted_rms_norm_bwd_strided(x, grad_output, ctx.eps), None


def _can_use_fused_attention(
    module: torch.nn.Module,
    hidden_states: torch.Tensor,
    position_embeddings: Any,
    past_key_values: Any,
    kwargs: dict[str, Any],
) -> bool:
    if (
        past_key_values is not None
        or getattr(module, "is_kv_shared_layer", False)
        or kwargs.get("_gemma4_rows") is not None
        or _has_global_hooks()
        or not gemma4_direct_rope_route_is_active()
    ):
        return False
    if (
        type(hidden_states) is not torch.Tensor
        or not hidden_states.is_cuda
        or hidden_states.dtype is not torch.bfloat16
        or hidden_states.ndim != 3
        or not is_sm100(hidden_states.device)
    ):
        return False
    if not isinstance(position_embeddings, (tuple, list)) or len(position_embeddings) != 2:
        return False
    cos, sin = position_embeddings
    head_dim = getattr(module, "head_dim", None)
    if head_dim not in (256, 512):
        return False
    if (
        type(cos) is not torch.Tensor
        or type(sin) is not torch.Tensor
        or cos.device != hidden_states.device
        or sin.device != hidden_states.device
        or cos.dtype is not torch.bfloat16
        or sin.dtype is not torch.bfloat16
        or cos.ndim != 3
        or cos.shape[0] not in (1, hidden_states.shape[0])
        or cos.shape[1] != hidden_states.shape[1]
        or cos.shape[2] != head_dim
        or sin.shape != cos.shape
    ):
        return False
    q_norm = getattr(module, "q_norm", None)
    k_norm = getattr(module, "k_norm", None)
    v_norm = getattr(module, "v_norm", None)
    if q_norm is None or k_norm is None or v_norm is None:
        return False
    if not (_is_installed_norm(q_norm) and _is_installed_norm(k_norm) and _is_installed_norm(v_norm)):
        return False
    if not getattr(q_norm, "with_scale", True) or not getattr(k_norm, "with_scale", True):
        return False
    if getattr(v_norm, "with_scale", True):
        return False
    if getattr(module, "v_proj", None) is None:
        if float(getattr(k_norm, "eps", 1e-6)) != float(getattr(v_norm, "eps", 1e-6)):
            return False
    return True


def _gemma4_fused_attention_forward(
    self: torch.nn.Module,
    hidden_states: torch.Tensor,
    position_embeddings: tuple[torch.Tensor, torch.Tensor],
    attention_mask: torch.Tensor | None,
    shared_kv_states: Any = None,
    past_key_values: Any | None = None,
    **kwargs: Any,
) -> tuple[torch.Tensor, torch.Tensor | None]:
    if not _can_use_fused_attention(self, hidden_states, position_embeddings, past_key_values, kwargs):
        return self._gemma4_before_fused_attn(
            hidden_states=hidden_states,
            position_embeddings=position_embeddings,
            attention_mask=attention_mask,
            shared_kv_states=shared_kv_states,
            past_key_values=past_key_values,
            **kwargs,
        )

    from transformers.modeling_utils import ALL_ATTENTION_FUNCTIONS
    from transformers.models.gemma4.modeling_gemma4 import eager_attention_forward

    input_shape = hidden_states.shape[:-1]
    hidden_shape = (*input_shape, -1, self.head_dim)
    cos, sin = position_embeddings
    shared_linear_forward, _, _ = _load_shared_linear_api()

    if self.v_proj is not None:
        linears = (self.q_proj, self.k_proj, self.v_proj)
        if can_fuse_multi_linears(
            linears,
            expected_forward_func=_invariant_projection_forward,
            required_attr="_gemma4_invariant_split_qkv_installed",
        ):
            q_raw, k_raw, v_raw = run_fused_multi_linears(
                hidden_states,
                linears,
                forward_fn=shared_linear_forward,
                expected_forward_func=_invariant_projection_forward,
                required_attr="_gemma4_invariant_split_qkv_installed",
            )
        else:
            q_raw = self.q_proj(hidden_states)
            k_raw = self.k_proj(hidden_states)
            v_raw = self.v_proj(hidden_states)

        q_view = q_raw.view(hidden_shape)
        k_view = k_raw.view(hidden_shape)
        v_view = v_raw.view(hidden_shape)

        q_eps = float(getattr(self.q_norm, "eps", 1e-6))
        k_eps = float(getattr(self.k_norm, "eps", 1e-6))
        v_eps = float(getattr(self.v_norm, "eps", 1e-6))

        if torch.is_grad_enabled() and any(
            t.requires_grad for t in (q_view, self.q_norm.weight)
        ):
            query_states = _FusedRMSNormRoPE.apply(q_view, self.q_norm.weight, cos, sin, q_eps)
        else:
            query_states = gemma4_rms_norm_rope_fwd(
                q_view, self.q_norm.weight, cos, sin, eps=q_eps, save_for_bwd=False
            )[0]
        query_states = query_states.transpose(1, 2)

        if torch.is_grad_enabled() and any(
            t.requires_grad for t in (k_view, self.k_norm.weight)
        ):
            key_states = _FusedRMSNormRoPE.apply(k_view, self.k_norm.weight, cos, sin, k_eps)
        else:
            key_states = gemma4_rms_norm_rope_fwd(
                k_view, self.k_norm.weight, cos, sin, eps=k_eps, save_for_bwd=False
            )[0]
        key_states = key_states.transpose(1, 2)

        if torch.is_grad_enabled() and v_view.requires_grad:
            value_states = _StridedUnweightedRMSNorm.apply(v_view, v_eps)
        else:
            value_states = gemma4_26b_a4b_rms_norm_forward(v_view, None, v_eps)
        value_states = value_states.transpose(1, 2)
    else:
        linears = (self.q_proj, self.k_proj)
        if can_fuse_multi_linears(
            linears,
            expected_forward_func=_invariant_projection_forward,
            required_attr="_gemma4_invariant_split_qkv_installed",
        ):
            q_raw, kv_raw = run_fused_multi_linears(
                hidden_states,
                linears,
                forward_fn=shared_linear_forward,
                expected_forward_func=_invariant_projection_forward,
                required_attr="_gemma4_invariant_split_qkv_installed",
            )
        else:
            q_raw = self.q_proj(hidden_states)
            kv_raw = self.k_proj(hidden_states)

        q_view = q_raw.view(hidden_shape)
        kv_view = kv_raw.view(hidden_shape)
        q_eps = float(getattr(self.q_norm, "eps", 1e-6))
        k_eps = float(getattr(self.k_norm, "eps", 1e-6))

        if torch.is_grad_enabled() and any(
            t.requires_grad for t in (q_view, self.q_norm.weight)
        ):
            query_states = _FusedRMSNormRoPE.apply(q_view, self.q_norm.weight, cos, sin, q_eps)
        else:
            query_states = gemma4_rms_norm_rope_fwd(
                q_view, self.q_norm.weight, cos, sin, eps=q_eps, save_for_bwd=False
            )[0]
        query_states = query_states.transpose(1, 2)

        if torch.is_grad_enabled() and any(
            t.requires_grad for t in (kv_view, self.k_norm.weight)
        ):
            key_states, value_states = _FusedKvEqNormRoPE.apply(
                kv_view, self.k_norm.weight, cos, sin, k_eps
            )
        else:
            key_states, value_states, _, _, _ = gemma4_rms_norm_rope_fwd(
                kv_view,
                self.k_norm.weight,
                cos,
                sin,
                eps=k_eps,
                save_for_bwd=False,
                emit_unweighted_v=True,
            )
        key_states = key_states.transpose(1, 2)
        value_states = value_states.transpose(1, 2)

    if getattr(self, "store_full_length_kv", False) and shared_kv_states is not None:
        shared_kv_states[self.layer_type] = (key_states, value_states)

    attention_interface = ALL_ATTENTION_FUNCTIONS.get_interface(
        self.config._attn_implementation, eager_attention_forward
    )
    attn_output, attn_weights = attention_interface(
        self,
        query_states,
        key_states,
        value_states,
        attention_mask,
        dropout=self.attention_dropout if self.training else 0.0,
        scaling=self.scaling,
        sliding_window=self.sliding_window,
        **kwargs,
    )
    attn_output = attn_output.reshape(*input_shape, -1).contiguous()
    attn_output = self.o_proj(attn_output)
    return attn_output, attn_weights


def install_gemma4_fused_attention_glue(model: torch.nn.Module) -> dict[str, int]:
    """Bind fused attention glue before FSDP without changing Parameters."""
    modules = modules_before_fsdp(model, "install Gemma fused attention glue")
    targets = [
        module
        for module in modules
        if type(module).__name__ == "Gemma4TextAttention"
        and getattr(module, "head_dim", None) in (256, 512)
    ]
    installed = 0
    already_installed = 0
    for module in targets:
        if getattr(module.forward, "__func__", None) is _gemma4_fused_attention_forward:
            already_installed += 1
            continue
        module._gemma4_before_fused_attn = module.forward
        module.forward = MethodType(_gemma4_fused_attention_forward, module)
        module._gemma4_fused_attention_glue_installed = True
        installed += 1
    return {"installed": installed, "already_installed": already_installed}


__all__ = [
    "install_gemma4_fused_attention_glue",
]
