# Copyright (c) 2026 ByteDance Ltd. and/or its affiliates
# SPDX-License-Identifier: MIT

from __future__ import annotations

from types import MethodType
from typing import Any

import torch
from torch.nn.modules import module as module_api

from invariant_kernel.integrations.transformers._gradient_checkpointing import (
    call_with_gradient_checkpointing,
)
from invariant_kernel.kernels.common.arch import is_sm100
from invariant_kernel.kernels.gemma4.sft_glue import (
    GEMMA4_GLUE_HIDDEN_SIZE,
    gemma4_moe_tail_bwd,
    gemma4_moe_tail_fwd,
    gemma4_post_attention_region_bwd,
    gemma4_post_attention_region_fwd,
)

GEMMA4_DECODER_OPERATOR_GRAPH_VERSION = 1
GEMMA4_DECODER_OPERATOR_GRAPH = (
    "input_rms_norm",
    "self_attention",
    "post_attention_rms_norm",
    "attention_residual_add",
    "pre_feedforward_rms_norm",
    "dense_mlp",
    "optional_complete_moe",
    "post_feedforward_rms_norm",
    "feedforward_residual_add",
    "optional_per_layer_input",
    "layer_scalar",
)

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


def _layer_fsdp_casts_output_to_bf16(layer: torch.nn.Module) -> bool:
    """Return True when FSDP2's post-forward hook casts this layer's output to BF16."""
    get_state = getattr(layer, "_get_fsdp_state", None)
    if not callable(get_state):
        return False
    state = get_state()
    mp_policy = getattr(state, "_mp_policy", None)
    if mp_policy is None:
        pg = getattr(state, "_fsdp_param_group", None)
        mp_policy = getattr(pg, "mp_policy", None)
    return getattr(mp_policy, "output_dtype", None) is torch.bfloat16


def _is_installed_weighted_norm(module: torch.nn.Module | None) -> bool:
    if module is None:
        return False
    from .invariant_rms_norm import _invariant_rms_norm_forward
    from .rms_norm_backward import _candidate_forward as _rms_bwd_candidate_forward

    fn = getattr(module.forward, "__func__", None)
    return (
        getattr(module, "_gemma4_invariant_rms_norm_installed", False)
        and fn in (_invariant_rms_norm_forward, _rms_bwd_candidate_forward)
        and getattr(module, "with_scale", True)
        and isinstance(getattr(module, "weight", None), torch.Tensor)
        and not _has_hooks_or_fsdp(module)
    )


def _is_installed_unweighted_norm(module: torch.nn.Module | None) -> bool:
    if module is None:
        return False
    from .invariant_rms_norm import _invariant_rms_norm_forward
    from .rms_norm_backward import _candidate_forward as _rms_bwd_candidate_forward

    fn = getattr(module.forward, "__func__", None)
    return (
        getattr(module, "_gemma4_invariant_rms_norm_installed", False)
        and fn in (_invariant_rms_norm_forward, _rms_bwd_candidate_forward)
        and not getattr(module, "with_scale", True)
        and not _has_hooks_or_fsdp(module)
    )


class _FusedPostAttentionRegion(torch.autograd.Function):
    @staticmethod
    def forward(
        ctx: Any,
        attn_out: torch.Tensor,
        residual: torch.Tensor,
        w_post_attn: torch.Tensor,
        w_pre_ffn: torch.Tensor,
        w_router_scale: torch.Tensor,
        w_pre_ffn_2: torch.Tensor,
        root_size_bf16: torch.Tensor,
        eps_post_attn: float,
        eps_pre_ffn: float,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        ctx.set_materialize_grads(False)
        need_bwd = any(ctx.needs_input_grad[:6])
        rb, dense_in, router_in, expert_in, inv0, inv1 = gemma4_post_attention_region_fwd(
            attn_out,
            residual,
            w_post_attn,
            w_pre_ffn,
            w_router_scale,
            w_pre_ffn_2,
            root_size_bf16,
            eps_post_attn=eps_post_attn,
            eps_pre_ffn=eps_pre_ffn,
            save_inv=need_bwd,
        )
        if need_bwd:
            ctx.save_for_backward(
                attn_out,
                rb,
                w_post_attn,
                w_pre_ffn,
                w_router_scale,
                w_pre_ffn_2,
                root_size_bf16,
                inv0,
                inv1,
            )
        return rb, dense_in, router_in, expert_in

    @staticmethod
    def backward(
        ctx: Any,
        grad_rb: torch.Tensor | None,
        grad_dense_in: torch.Tensor | None,
        grad_router_in: torch.Tensor | None,
        grad_expert_in: torch.Tensor | None,
    ):
        (
            attn_out,
            rb,
            w_post_attn,
            w_pre_ffn,
            w_router_scale,
            w_pre_ffn_2,
            root_size_bf16,
            inv0,
            inv1,
        ) = ctx.saved_tensors
        grads = gemma4_post_attention_region_bwd(
            attn_out,
            rb,
            w_post_attn,
            w_pre_ffn,
            w_router_scale,
            w_pre_ffn_2,
            root_size_bf16,
            inv0,
            inv1,
            grad_rb,
            grad_dense_in,
            grad_router_in,
            grad_expert_in,
            tuple(ctx.needs_input_grad[:6]),
        )
        return (*grads, None, None, None)


class _FusedMoETail(torch.autograd.Function):
    @staticmethod
    def forward(
        ctx: Any,
        dense_out: torch.Tensor,
        expert_out: torch.Tensor,
        residual: torch.Tensor,
        w_dense: torch.Tensor,
        w_moe: torch.Tensor,
        w_final: torch.Tensor,
        layer_scalar: torch.Tensor,
        eps_dense: float,
        eps_moe: float,
        eps_final: float,
    ) -> torch.Tensor:
        need_bwd = any(ctx.needs_input_grad[:7])
        out, inv_x, inv_z, inv_c = gemma4_moe_tail_fwd(
            dense_out,
            expert_out,
            residual,
            w_dense,
            w_moe,
            w_final,
            layer_scalar,
            eps_dense=eps_dense,
            eps_moe=eps_moe,
            eps_final=eps_final,
            save_inv=need_bwd,
        )
        if need_bwd:
            ctx.save_for_backward(
                dense_out,
                expert_out,
                residual,
                w_dense,
                w_moe,
                w_final,
                layer_scalar,
                inv_x,
                inv_z,
                inv_c,
            )
        return out

    @staticmethod
    def backward(ctx: Any, grad_out: torch.Tensor):
        (
            dense_out,
            expert_out,
            residual,
            w_dense,
            w_moe,
            w_final,
            layer_scalar,
            inv_x,
            inv_z,
            inv_c,
        ) = ctx.saved_tensors
        grads = gemma4_moe_tail_bwd(
            dense_out,
            expert_out,
            residual,
            w_dense,
            w_moe,
            w_final,
            layer_scalar,
            inv_x,
            inv_z,
            inv_c,
            grad_out,
            tuple(ctx.needs_input_grad[:7]),
        )
        return (*grads, None, None, None)


def _can_use_fused_post_attn_region(
    layer: torch.nn.Module,
    hidden_states: torch.Tensor,
    residual: torch.Tensor,
) -> bool:
    if (
        not getattr(layer, "enable_moe_block", False)
        or getattr(layer, "moe", None) is not None
        or _has_global_hooks()
        or type(hidden_states) is not torch.Tensor
        or type(residual) is not torch.Tensor
        or not hidden_states.is_cuda
        or not residual.is_cuda
        or hidden_states.dtype is not torch.bfloat16
        or residual.dtype is not torch.bfloat16
        or hidden_states.device != residual.device
        or hidden_states.shape != residual.shape
        or hidden_states.shape[-1] != GEMMA4_GLUE_HIDDEN_SIZE
        or not is_sm100(hidden_states.device)
    ):
        return False

    post_ln = getattr(layer, "post_attention_layernorm", None)
    pre_ln_1 = getattr(layer, "pre_feedforward_layernorm", None)
    pre_ln_2 = getattr(layer, "pre_feedforward_layernorm_2", None)
    router = getattr(layer, "router", None)
    if (
        not _is_installed_weighted_norm(post_ln)
        or not _is_installed_weighted_norm(pre_ln_1)
        or not _is_installed_weighted_norm(pre_ln_2)
        or router is None
        or _has_hooks_or_fsdp(router)
    ):
        return False

    from .invariant_router import _invariant_router_forward
    from .stable_router_install import _stable_router_forward

    router_fn = getattr(router.forward, "__func__", None)
    if router_fn not in (_invariant_router_forward, _stable_router_forward):
        return False
    router_norm = getattr(router, "norm", None)
    router_proj = getattr(router, "proj", None)
    router_scale = getattr(router, "scale", None)
    root_size = getattr(router, "_gemma4_root_size_bf16", None)
    if (
        not _is_installed_unweighted_norm(router_norm)
        or router_proj is None
        or _has_hooks_or_fsdp(router_proj)
        or not isinstance(router_scale, torch.Tensor)
        or not isinstance(root_size, torch.Tensor)
        or router_scale.dtype is not torch.bfloat16
        or root_size.dtype is not torch.bfloat16
        or router_scale.device != hidden_states.device
        or root_size.device != hidden_states.device
    ):
        return False

    eps_1 = float(getattr(pre_ln_1, "eps", 1e-6))
    eps_r = float(getattr(router_norm, "eps", 1e-6))
    eps_2 = float(getattr(pre_ln_2, "eps", 1e-6))
    if not (eps_1 == eps_r == eps_2):
        return False

    return all(
        w.device == hidden_states.device
        and w.shape == (GEMMA4_GLUE_HIDDEN_SIZE,)
        and w.dtype in (torch.bfloat16, torch.float32)
        for w in (post_ln.weight, pre_ln_1.weight, pre_ln_2.weight, router_scale)
    )


def _can_use_fused_moe_tail(
    layer: torch.nn.Module,
    dense_out: torch.Tensor,
    expert_out: torch.Tensor,
    residual: torch.Tensor,
) -> bool:
    if (
        not getattr(layer, "enable_moe_block", False)
        or getattr(layer, "hidden_size_per_layer_input", 0)
        or _has_global_hooks()
        or type(dense_out) is not torch.Tensor
        or type(expert_out) is not torch.Tensor
        or type(residual) is not torch.Tensor
        or not dense_out.is_cuda
        or dense_out.dtype is not torch.bfloat16
        or expert_out.dtype is not torch.bfloat16
        or residual.dtype is not torch.bfloat16
        or dense_out.device != residual.device
        or expert_out.device != residual.device
        or dense_out.shape != residual.shape
        or expert_out.numel() != dense_out.numel()
        or dense_out.shape[-1] != GEMMA4_GLUE_HIDDEN_SIZE
        or not is_sm100(dense_out.device)
    ):
        return False

    ln_1 = getattr(layer, "post_feedforward_layernorm_1", None)
    ln_2 = getattr(layer, "post_feedforward_layernorm_2", None)
    ln_f = getattr(layer, "post_feedforward_layernorm", None)
    scalar = getattr(layer, "layer_scalar", None)
    if not isinstance(scalar, torch.Tensor):
        return False
    scalar_dtype_ok = scalar.dtype is torch.bfloat16 or (
        scalar.dtype is torch.float32 and _layer_fsdp_casts_output_to_bf16(layer)
    )
    if (
        not _is_installed_weighted_norm(ln_1)
        or not _is_installed_weighted_norm(ln_2)
        or not _is_installed_weighted_norm(ln_f)
        or scalar.numel() != 1
        or scalar.device != residual.device
        or not scalar_dtype_ok
    ):
        return False

    return all(
        w.device == residual.device
        and w.shape == (GEMMA4_GLUE_HIDDEN_SIZE,)
        and w.dtype in (torch.bfloat16, torch.float32)
        for w in (ln_1.weight, ln_2.weight, ln_f.weight)
    )


def _run_router_from_scaled_input(
    router: torch.nn.Module,
    router_scaled_in: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Run router projection + ordered top-k directly from pre-scaled BF16 input.

    Skips the unused full-128 softmax (discarded by the decoder layer) and
    keeps int32 expert indices directly for the invariant experts operator.
    """
    from .invariant_router import _ForwardFp32RouterProjection, _InvariantRouteWeights

    router_logits = _ForwardFp32RouterProjection.apply(
        router_scaled_in,
        router.proj.weight,
    )
    if getattr(router, "_gemma4_stable_router_gradient_installed", False):
        from .stable_router_gradient import _StableInvariantRouteWeights

        route_op = _StableInvariantRouteWeights
    else:
        route_op = _InvariantRouteWeights

    return route_op.apply(
        router_logits,
        router.per_expert_scale,
        router._gemma4_allow_reference_routing,
    )


def _run_complete_moe(
    layer: torch.nn.Module,
    *,
    router_input: torch.Tensor,
    expert_input: torch.Tensor,
) -> torch.Tensor:
    # The optimized training layer will expose vLLM's router-logits + complete
    # MoE ABI. Until then this is an arithmetic-preserving HF fallback.
    complete_moe = getattr(layer, "moe", None)
    if complete_moe is not None:
        router_logits = layer.router(router_input)
        return complete_moe(expert_input, router_logits)

    _, top_k_weights, top_k_index = layer.router(router_input)
    return layer.experts(expert_input, top_k_index, top_k_weights)


def _gemma4_training_decoder_layer_forward(
    layer: torch.nn.Module,
    hidden_states: torch.Tensor,
    per_layer_input: torch.Tensor | None = None,
    shared_kv_states: dict[str, tuple[torch.Tensor, torch.Tensor]] | None = None,
    position_embeddings: torch.Tensor | None = None,
    attention_mask: torch.Tensor | None = None,
    position_ids: torch.LongTensor | None = None,
    past_key_values: Any | None = None,
    **kwargs: Any,
) -> torch.Tensor:
    """Run the HF checkpoint contract in the vLLM Gemma 4 operator order."""
    rows = kwargs.get("_gemma4_rows")
    residual = rows.gather(hidden_states) if rows is not None else hidden_states

    hidden_states = layer.input_layernorm(residual)
    if rows is not None:
        hidden_states = rows.scatter(hidden_states)
    hidden_states, _ = layer.self_attn(
        hidden_states=hidden_states,
        position_embeddings=position_embeddings,
        attention_mask=attention_mask,
        shared_kv_states=shared_kv_states,
        position_ids=position_ids,
        past_key_values=past_key_values,
        **kwargs,
    )
    if rows is not None:
        hidden_states = rows.gather(hidden_states)

    if _can_use_fused_post_attn_region(layer, hidden_states, residual):
        eps_post = float(getattr(layer.post_attention_layernorm, "eps", 1e-6))
        eps_pre = float(getattr(layer.pre_feedforward_layernorm, "eps", 1e-6))
        if torch.is_grad_enabled() and any(
            t.requires_grad
            for t in (
                hidden_states,
                residual,
                layer.post_attention_layernorm.weight,
                layer.pre_feedforward_layernorm.weight,
                layer.router.scale,
                layer.pre_feedforward_layernorm_2.weight,
            )
        ):
            residual, dense_in, router_scaled_in, expert_in = _FusedPostAttentionRegion.apply(
                hidden_states,
                residual,
                layer.post_attention_layernorm.weight,
                layer.pre_feedforward_layernorm.weight,
                layer.router.scale,
                layer.pre_feedforward_layernorm_2.weight,
                layer.router._gemma4_root_size_bf16,
                eps_post,
                eps_pre,
            )
        else:
            residual, dense_in, router_scaled_in, expert_in, _, _ = gemma4_post_attention_region_fwd(
                hidden_states,
                residual,
                layer.post_attention_layernorm.weight,
                layer.pre_feedforward_layernorm.weight,
                layer.router.scale,
                layer.pre_feedforward_layernorm_2.weight,
                layer.router._gemma4_root_size_bf16,
                eps_post_attn=eps_post,
                eps_pre_ffn=eps_pre,
                save_inv=False,
            )
        dense_out = layer.mlp(dense_in)
        top_k_weights, top_k_index = _run_router_from_scaled_input(layer.router, router_scaled_in)
        expert_out = layer.experts(expert_in, top_k_index, top_k_weights)
        if expert_out.dtype is not residual.dtype:
            expert_out = expert_out.to(dtype=residual.dtype)
        if _can_use_fused_moe_tail(layer, dense_out, expert_out, residual):
            eps_d = float(getattr(layer.post_feedforward_layernorm_1, "eps", 1e-6))
            eps_m = float(getattr(layer.post_feedforward_layernorm_2, "eps", 1e-6))
            eps_f = float(getattr(layer.post_feedforward_layernorm, "eps", 1e-6))
            if torch.is_grad_enabled() and any(
                t.requires_grad
                for t in (
                    dense_out,
                    expert_out,
                    residual,
                    layer.post_feedforward_layernorm_1.weight,
                    layer.post_feedforward_layernorm_2.weight,
                    layer.post_feedforward_layernorm.weight,
                    layer.layer_scalar,
                )
            ):
                hidden_states = _FusedMoETail.apply(
                    dense_out,
                    expert_out,
                    residual,
                    layer.post_feedforward_layernorm_1.weight,
                    layer.post_feedforward_layernorm_2.weight,
                    layer.post_feedforward_layernorm.weight,
                    layer.layer_scalar,
                    eps_d,
                    eps_m,
                    eps_f,
                )
            else:
                hidden_states = gemma4_moe_tail_fwd(
                    dense_out,
                    expert_out,
                    residual,
                    layer.post_feedforward_layernorm_1.weight,
                    layer.post_feedforward_layernorm_2.weight,
                    layer.post_feedforward_layernorm.weight,
                    layer.layer_scalar,
                    eps_dense=eps_d,
                    eps_moe=eps_m,
                    eps_final=eps_f,
                    save_inv=False,
                )[0]
            return rows.scatter(hidden_states) if rows is not None else hidden_states

        dense_hidden_states = layer.post_feedforward_layernorm_1(dense_out)
        expert_hidden_states = expert_out.reshape(residual.shape)
        expert_hidden_states = layer.post_feedforward_layernorm_2(expert_hidden_states)
        hidden_states = dense_hidden_states + expert_hidden_states
        hidden_states = layer.post_feedforward_layernorm(hidden_states)
        hidden_states = residual + hidden_states
    else:
        hidden_states = layer.post_attention_layernorm(hidden_states)
        hidden_states = residual + hidden_states

        residual = hidden_states
        hidden_states = layer.pre_feedforward_layernorm(hidden_states)
        hidden_states = layer.mlp(hidden_states)

        if layer.enable_moe_block:
            router_input = residual.reshape(-1, residual.shape[-1])
            expert_input = layer.pre_feedforward_layernorm_2(router_input)
            expert_hidden_states = _run_complete_moe(
                layer,
                router_input=router_input,
                expert_input=expert_input,
            )
            if expert_hidden_states.dtype is not residual.dtype:
                expert_hidden_states = expert_hidden_states.to(dtype=residual.dtype)
            if _can_use_fused_moe_tail(layer, hidden_states, expert_hidden_states, residual):
                eps_d = float(getattr(layer.post_feedforward_layernorm_1, "eps", 1e-6))
                eps_m = float(getattr(layer.post_feedforward_layernorm_2, "eps", 1e-6))
                eps_f = float(getattr(layer.post_feedforward_layernorm, "eps", 1e-6))
                hidden_states = _FusedMoETail.apply(
                    hidden_states,
                    expert_hidden_states,
                    residual,
                    layer.post_feedforward_layernorm_1.weight,
                    layer.post_feedforward_layernorm_2.weight,
                    layer.post_feedforward_layernorm.weight,
                    layer.layer_scalar,
                    eps_d,
                    eps_m,
                    eps_f,
                )
                return rows.scatter(hidden_states) if rows is not None else hidden_states
            dense_hidden_states = layer.post_feedforward_layernorm_1(hidden_states)
            expert_hidden_states = expert_hidden_states.reshape(residual.shape)
            expert_hidden_states = layer.post_feedforward_layernorm_2(expert_hidden_states)
            hidden_states = dense_hidden_states + expert_hidden_states

        hidden_states = layer.post_feedforward_layernorm(hidden_states)
        hidden_states = residual + hidden_states

    if layer.hidden_size_per_layer_input:
        if rows is not None:
            raise RuntimeError("Gemma4 valid-row training does not support PLE")
        residual = hidden_states
        hidden_states = layer.per_layer_input_gate(hidden_states)
        hidden_states = layer.act_fn(hidden_states)
        hidden_states = hidden_states * per_layer_input
        hidden_states = layer.per_layer_projection(hidden_states)
        hidden_states = layer.post_per_layer_input_norm(hidden_states)
        hidden_states = residual + hidden_states

    hidden_states = hidden_states * layer.layer_scalar
    return rows.scatter(hidden_states) if rows is not None else hidden_states


def _gemma4_training_decoder_layer_with_rows(layer, *args, **kwargs):
    from .row_metadata import _ACTIVE_ROWS

    # Bind row metadata inside the checkpointed callable so both Pass 1 and
    # backward recomputation observe the active rows.
    token = _ACTIVE_ROWS.set(kwargs.get("_gemma4_rows"))
    try:
        return _gemma4_training_decoder_layer_forward(layer, *args, **kwargs)
    finally:
        _ACTIVE_ROWS.reset(token)


def gemma4_training_decoder_layer_forward(layer, *args, **kwargs):
    return call_with_gradient_checkpointing(
        layer, _gemma4_training_decoder_layer_with_rows, *args, **kwargs
    )


def install_gemma4_training_operator_graph(
    model: torch.nn.Module,
) -> dict[str, int]:
    """Install the canonical layer runner without changing Parameters or names."""
    installed = 0
    already_installed = 0
    for layer in model.modules():
        if layer.__class__.__name__ != "Gemma4TextDecoderLayer":
            continue
        if getattr(layer, "_gemma4_training_operator_graph_installed", False):
            already_installed += 1
            continue
        layer.forward = MethodType(gemma4_training_decoder_layer_forward, layer)
        layer._gemma4_training_operator_graph_installed = True
        layer.operator_graph_version = GEMMA4_DECODER_OPERATOR_GRAPH_VERSION
        layer.operator_graph = GEMMA4_DECODER_OPERATOR_GRAPH
        layer.operator_graph_backend = "hf_fallback"
        installed += 1

    return {
        "installed_decoder_layers": installed,
        "already_installed_decoder_layers": already_installed,
    }
