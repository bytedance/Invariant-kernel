# Copyright (c) 2026 ByteDance Ltd. and/or its affiliates
# SPDX-License-Identifier: MIT

"""Compile-visible vLLM custom operators for GLM-5.3 0-ULP arithmetic.

Keeps every qualified GLM-5.3 device kernel opaque to Inductor under
``VLLM_COMPILE (mode=3)`` while letting Inductor fuse residual/shape glue and
allowing vLLM's ``FULL_AND_PIECEWISE`` CUDA Graph runner to capture decode and
piecewise prefill subgraphs around the two stateful KV-cache splitting ops:

* ``vllm::glm5_invariant_indexer`` — writes paged BF16 indexer keys and computes
  canonical ascending Top-K key indices into ``topk_out``.
* ``vllm::glm5_invariant_sparse_mla`` — writes paged BF16 MLA compressed latents
  and runs absorbed Sparse MLA into ``output``.
"""

from __future__ import annotations

from typing import Any

import torch
import torch.nn.functional as F

from vllm.forward_context import get_forward_context
from vllm.utils.torch_utils import (
    LayerNameType,
    _resolve_layer_name,
    direct_register_custom_op,
)

from ..moe_streams import run_on_aux_stream

_DEEP_GEMM_CACHE: Any = None


def _get_deep_gemm() -> Any:
    global _DEEP_GEMM_CACHE
    if _DEEP_GEMM_CACHE is None:
        from invariant_kernel.kernels.common.linear.deep_gemm_loader import (
            load_deep_gemm,
        )

        _DEEP_GEMM_CACHE = load_deep_gemm()
    return _DEEP_GEMM_CACHE


def _glm5_invariant_rms_norm_impl(
    hidden_states: torch.Tensor,
    weight: torch.Tensor,
    eps: float,
) -> torch.Tensor:
    if hidden_states.numel() == 0:
        return torch.empty_like(hidden_states)
    if not hidden_states.is_cuda:
        x_f32 = hidden_states.to(torch.float32)
        var = x_f32.pow(2).mean(dim=-1, keepdim=True)
        out = x_f32 * torch.rsqrt(var + float(eps)) * weight.to(torch.float32)
        return out.to(hidden_states.dtype)

    from invariant_kernel.kernels.common.rms_norm import sm100_rms_norm_forward

    w = weight if weight.is_contiguous() else weight.contiguous()
    return sm100_rms_norm_forward(
        hidden_states,
        w,
        float(eps),
        zero_centered=False,
        use_rsqrt=True,
        use_gemma_sum=True,
    )


def _glm5_invariant_rms_norm_fake(
    hidden_states: torch.Tensor,
    weight: torch.Tensor,
    eps: float,
) -> torch.Tensor:
    del weight, eps
    return torch.empty_like(hidden_states)


def _glm5_invariant_add_rms_norm_impl(
    hidden_states: torch.Tensor,
    residual: torch.Tensor,
    weight: torch.Tensor,
    eps: float,
) -> tuple[torch.Tensor, torch.Tensor]:
    if hidden_states.numel() == 0:
        return torch.empty_like(hidden_states), torch.empty_like(hidden_states)
    if not hidden_states.is_cuda:
        added = (residual + hidden_states).to(hidden_states.dtype)
        x_f32 = added.to(torch.float32)
        var = x_f32.pow(2).mean(dim=-1, keepdim=True)
        out = x_f32 * torch.rsqrt(var + float(eps)) * weight.to(torch.float32)
        return out.to(hidden_states.dtype), added

    from invariant_kernel.kernels.common.rms_norm import (
        sm100_fused_add_rms_norm_forward,
    )

    w = weight if weight.is_contiguous() else weight.contiguous()
    return sm100_fused_add_rms_norm_forward(
        hidden_states,
        residual,
        w,
        float(eps),
        zero_centered=False,
        use_rsqrt=True,
        use_gemma_sum=True,
    )


def _glm5_invariant_add_rms_norm_fake(
    hidden_states: torch.Tensor,
    residual: torch.Tensor,
    weight: torch.Tensor,
    eps: float,
) -> tuple[torch.Tensor, torch.Tensor]:
    del residual, weight, eps
    return torch.empty_like(hidden_states), torch.empty_like(hidden_states)


def _glm5_invariant_tp_all_reduce_impl(
    hidden_states: torch.Tensor,
    tp_size: int,
) -> torch.Tensor:
    from ..symm_p2p import model_tp_all_reduce_symm

    return model_tp_all_reduce_symm(
        hidden_states, int(tp_size), model_label="GLM-5.3"
    )


def _glm5_invariant_tp_all_reduce_fake(
    hidden_states: torch.Tensor,
    tp_size: int,
) -> torch.Tensor:
    del tp_size
    return torch.empty_like(hidden_states)


def _glm5_invariant_bf16_linear_impl(
    hidden_states: torch.Tensor,
    weight: torch.Tensor,
) -> torch.Tensor:
    out_shape = (*hidden_states.shape[:-1], int(weight.shape[0]))
    if hidden_states.numel() == 0:
        return hidden_states.new_empty(out_shape)
    if not hidden_states.is_cuda:
        return F.linear(
            hidden_states.to(torch.float32), weight.to(torch.float32)
        ).to(hidden_states.dtype)

    x_2d = hidden_states.reshape(-1, int(hidden_states.shape[-1]))
    if not x_2d.is_contiguous():
        x_2d = x_2d.contiguous()
    w_2d = weight if weight.is_contiguous() else weight.contiguous()
    out_2d = x_2d.new_empty((int(x_2d.shape[0]), int(w_2d.shape[0])), dtype=torch.bfloat16)
    from invariant_kernel.kernels.common.arch import is_sm103

    if is_sm103(x_2d.device):
        from invariant_kernel.kernels.common.linear.sm100_core import run_deepgemm_nt_into

        run_deepgemm_nt_into(
            x_2d,
            w_2d,
            out_2d,
            load_deep_gemm_fn=_get_deep_gemm,
            compiled_dims="nk",
        )
    else:
        dg = _get_deep_gemm()
        dg.bf16_gemm_nt(x_2d, w_2d, out_2d, compiled_dims="nk")
    return out_2d.view(out_shape)


def _glm5_invariant_bf16_linear_fake(
    hidden_states: torch.Tensor,
    weight: torch.Tensor,
) -> torch.Tensor:
    return hidden_states.new_empty(
        (*hidden_states.shape[:-1], weight.shape[0]),
        dtype=torch.bfloat16,
    )


def _glm5_invariant_fp8_linear_impl(
    hidden_states: torch.Tensor,
    w_fp8: torch.Tensor,
    w_scale: torch.Tensor,
    use_ue8m0: bool,
) -> torch.Tensor:
    out_shape = (*hidden_states.shape[:-1], int(w_fp8.shape[0]))
    if hidden_states.numel() == 0:
        return hidden_states.new_empty(out_shape, dtype=torch.bfloat16)

    from invariant_kernel.kernels.common.fp8.linear import sm100_fp8_linear_forward

    x_2d = hidden_states.reshape(-1, int(hidden_states.shape[-1]))
    if not x_2d.is_contiguous():
        x_2d = x_2d.contiguous()
    out_2d = sm100_fp8_linear_forward(
        x_2d,
        w_fp8,
        w_scale,
        use_ue8m0=bool(use_ue8m0),
    )
    return out_2d.view(out_shape)


def _glm5_invariant_fp8_linear_fake(
    hidden_states: torch.Tensor,
    w_fp8: torch.Tensor,
    w_scale: torch.Tensor,
    use_ue8m0: bool,
) -> torch.Tensor:
    del w_scale, use_ue8m0
    return hidden_states.new_empty(
        (*hidden_states.shape[:-1], w_fp8.shape[0]),
        dtype=torch.bfloat16,
    )


def _glm5_invariant_silu_mul_impl(
    gate: torch.Tensor,
    up: torch.Tensor,
) -> torch.Tensor:
    if gate.numel() == 0:
        return torch.empty_like(gate)
    if not gate.is_cuda:
        return (F.silu(gate.to(torch.float32)) * up.to(torch.float32)).to(gate.dtype)

    from invariant_kernel.kernels.common.moe.pointwise import bf16_silu_mul

    return bf16_silu_mul(gate, up)


def _glm5_invariant_silu_mul_fake(
    gate: torch.Tensor,
    up: torch.Tensor,
) -> torch.Tensor:
    del up
    return torch.empty_like(gate)


def _glm5_invariant_layernorm_fp32_impl(
    x: torch.Tensor,
    weight: torch.Tensor,
    bias: torch.Tensor,
    eps: float,
) -> torch.Tensor:
    if x.numel() == 0:
        return torch.empty_like(x, dtype=torch.bfloat16)
    if not x.is_cuda:
        return F.layer_norm(
            x.to(torch.float32),
            (int(x.shape[-1]),),
            weight.to(torch.float32),
            bias.to(torch.float32),
            float(eps),
        ).to(torch.bfloat16)

    from invariant_kernel.kernels.glm5.router_rope import glm5_layernorm_fp32

    return glm5_layernorm_fp32(
        x,
        weight,
        bias,
        eps=float(eps),
        output_dtype=torch.bfloat16,
    )


def _glm5_invariant_interleaved_rope_impl(
    x: torch.Tensor,
    positions: torch.Tensor,
    cos_sin_cache: torch.Tensor,
) -> torch.Tensor:
    if x.numel() == 0:
        return torch.empty_like(x)
    if not x.is_cuda:
        was_2d = x.ndim == 2
        x_3d = x.unsqueeze(1) if was_2d else x
        half = int(x_3d.shape[-1]) // 2
        cs = cos_sin_cache.index_select(0, positions.to(torch.long))
        cos = cs[:, :half].unsqueeze(1)
        sin = cs[:, half:].unsqueeze(1)
        x_f32 = x_3d.to(torch.float32)
        even = x_f32[..., 0::2]
        odd = x_f32[..., 1::2]
        out = torch.empty_like(x_f32)
        out[..., 0::2] = even * cos - odd * sin
        out[..., 1::2] = even * sin + odd * cos
        out = out.to(x.dtype)
        return out.squeeze(1) if was_2d else out

    from invariant_kernel.kernels.glm5.router_rope import glm5_interleaved_rope

    return glm5_interleaved_rope(x, positions, cos_sin_cache)


def _glm5_invariant_weights_proj_impl(
    hidden_states: torch.Tensor,
    weight: torch.Tensor,
    scale: float,
) -> torch.Tensor:
    out_shape = (int(hidden_states.shape[0]), int(weight.shape[0]))
    if hidden_states.numel() == 0:
        return hidden_states.new_empty(out_shape, dtype=torch.float32)
    if not hidden_states.is_cuda:
        logits = F.linear(
            hidden_states.to(torch.float32), weight.to(torch.float32)
        )
        return logits * float(scale)

    from invariant_kernel.kernels.glm5.router_rope import glm5_router_logits

    return glm5_router_logits(hidden_states, weight) * float(scale)


def _glm5_invariant_mla_absorb_q_impl(
    q_nope: torch.Tensor,
    w_uk: torch.Tensor,
) -> torch.Tensor:
    if q_nope.numel() == 0:
        return q_nope.new_empty(
            (q_nope.shape[0], q_nope.shape[1], w_uk.shape[2])
        )
    if not q_nope.is_cuda:
        return torch.einsum("thd,hdr->thr", q_nope.float(), w_uk.float()).to(q_nope.dtype)

    from invariant_kernel.kernels.glm5.sparse_mla import glm5_mla_absorb_q

    return glm5_mla_absorb_q(q_nope, w_uk)


def _glm5_invariant_mla_project_v_impl(
    attn_out: torch.Tensor,
    w_uv: torch.Tensor,
) -> torch.Tensor:
    if attn_out.numel() == 0:
        return attn_out.new_empty(
            (attn_out.shape[0], attn_out.shape[1], w_uv.shape[2])
        )
    if not attn_out.is_cuda:
        return torch.einsum("thr,hrv->thv", attn_out.float(), w_uv.float()).to(attn_out.dtype)

    from invariant_kernel.kernels.glm5.sparse_mla import glm5_mla_project_v

    return glm5_mla_project_v(attn_out, w_uv)


def _glm5_invariant_mla_project_v_fake(
    attn_out: torch.Tensor,
    w_uv: torch.Tensor,
) -> torch.Tensor:
    return attn_out.new_empty(
        (attn_out.shape[0], attn_out.shape[1], w_uv.shape[2])
    )


def _run_fp8_swiglu_mlp_2d(
    x_2d: torch.Tensor,
    w_gu_fp8: torch.Tensor,
    w_gu_scale: torch.Tensor,
    w_down_fp8: torch.Tensor,
    w_down_scale: torch.Tensor,
    use_ue8m0: bool,
) -> torch.Tensor:
    from invariant_kernel.kernels.common.fp8.linear import sm100_fp8_linear_forward
    from invariant_kernel.kernels.common.moe.pointwise import bf16_silu_mul

    gu = sm100_fp8_linear_forward(
        x_2d,
        w_gu_fp8,
        w_gu_scale,
        use_ue8m0=bool(use_ue8m0),
    )
    m = int(gu.shape[0])
    inter = int(gu.shape[1]) // 2
    gu_t = gu.view(m, 2, inter).transpose(0, 1).contiguous()
    act = bf16_silu_mul(gu_t[0], gu_t[1])
    return sm100_fp8_linear_forward(
        act,
        w_down_fp8,
        w_down_scale,
        use_ue8m0=bool(use_ue8m0),
    )


def _run_bf16_swiglu_mlp_2d(
    x_2d: torch.Tensor,
    w_gate: torch.Tensor,
    w_up: torch.Tensor,
    w_down: torch.Tensor,
) -> torch.Tensor:
    from invariant_kernel.kernels.common.arch import is_sm103
    from invariant_kernel.kernels.common.moe.pointwise import bf16_silu_mul

    m = int(x_2d.shape[0])
    inter = int(w_gate.shape[0])
    out_dim = int(w_down.shape[0])
    w_g = w_gate if w_gate.is_contiguous() else w_gate.contiguous()
    w_u = w_up if w_up.is_contiguous() else w_up.contiguous()
    w_d = w_down if w_down.is_contiguous() else w_down.contiguous()
    gate = x_2d.new_empty((m, inter), dtype=torch.bfloat16)
    up = x_2d.new_empty((m, inter), dtype=torch.bfloat16)
    if is_sm103(x_2d.device):
        from invariant_kernel.kernels.common.linear.sm100_core import run_deepgemm_nt_into

        run_deepgemm_nt_into(x_2d, w_g, gate, load_deep_gemm_fn=_get_deep_gemm, compiled_dims="nk")
        run_deepgemm_nt_into(x_2d, w_u, up, load_deep_gemm_fn=_get_deep_gemm, compiled_dims="nk")
        act = bf16_silu_mul(gate, up)
        out = x_2d.new_empty((m, out_dim), dtype=torch.bfloat16)
        run_deepgemm_nt_into(act, w_d, out, load_deep_gemm_fn=_get_deep_gemm, compiled_dims="nk")
    else:
        dg = _get_deep_gemm()
        dg.bf16_gemm_nt(x_2d, w_g, gate, compiled_dims="nk")
        dg.bf16_gemm_nt(x_2d, w_u, up, compiled_dims="nk")
        act = bf16_silu_mul(gate, up)
        out = x_2d.new_empty((m, out_dim), dtype=torch.bfloat16)
        dg.bf16_gemm_nt(act, w_d, out, compiled_dims="nk")
    return out


def _glm5_invariant_fp8_swiglu_mlp_impl(
    hidden_states: torch.Tensor,
    w_gu_fp8: torch.Tensor,
    w_gu_scale: torch.Tensor,
    w_down_fp8: torch.Tensor,
    w_down_scale: torch.Tensor,
    use_ue8m0: bool,
) -> torch.Tensor:
    out_shape = (*hidden_states.shape[:-1], int(w_down_fp8.shape[0]))
    if hidden_states.numel() == 0:
        return hidden_states.new_empty(out_shape, dtype=torch.bfloat16)
    x_2d = hidden_states.reshape(-1, int(hidden_states.shape[-1]))
    if not x_2d.is_contiguous():
        x_2d = x_2d.contiguous()
    out_2d = _run_fp8_swiglu_mlp_2d(
        x_2d, w_gu_fp8, w_gu_scale, w_down_fp8, w_down_scale, bool(use_ue8m0)
    )
    return out_2d.view(out_shape)


def _glm5_invariant_fp8_swiglu_mlp_fake(
    hidden_states: torch.Tensor,
    w_gu_fp8: torch.Tensor,
    w_gu_scale: torch.Tensor,
    w_down_fp8: torch.Tensor,
    w_down_scale: torch.Tensor,
    use_ue8m0: bool,
) -> torch.Tensor:
    del w_gu_fp8, w_gu_scale, w_down_scale, use_ue8m0
    return hidden_states.new_empty(
        (*hidden_states.shape[:-1], w_down_fp8.shape[0]),
        dtype=torch.bfloat16,
    )


def _run_glm5_fp8_complete_moe_2d(
    x_2d: torch.Tensor,
    router_weight: torch.Tensor,
    e_score_correction_bias: torch.Tensor,
    w13_fp8: torch.Tensor,
    w13_scale: torch.Tensor,
    w2_fp8: torch.Tensor,
    w2_scale: torch.Tensor,
    shared_gu_fp8: torch.Tensor,
    shared_gu_scale: torch.Tensor,
    shared_down_fp8: torch.Tensor,
    shared_down_scale: torch.Tensor,
    top_k: int,
    n_group: int,
    topk_group: int,
    routed_scaling_factor: float,
    norm_topk_prob: bool,
    expert_offset: int,
    use_ue8m0: bool,
    *,
    clone_shared: bool = False,
) -> tuple[torch.Tensor, torch.Tensor]:
    from invariant_kernel.kernels.common.fp8.moe import sm100_fp8_swiglu_moe_forward
    from invariant_kernel.kernels.glm5.router_rope import glm5_topk_router

    def _run_routed() -> torch.Tensor:
        _, topk_weights, topk_ids = glm5_topk_router(
            x_2d,
            router_weight,
            e_score_correction_bias,
            n_group=int(n_group),
            topk_group=int(topk_group),
            top_k=int(top_k),
            norm_topk_prob=bool(norm_topk_prob),
            routed_scaling_factor=float(routed_scaling_factor),
        )
        return sm100_fp8_swiglu_moe_forward(
            x_2d,
            w13_fp8,
            w13_scale,
            w2_fp8,
            w2_scale,
            topk_weights,
            topk_ids,
            expert_offset=int(expert_offset),
            use_ue8m0=bool(use_ue8m0),
            num_total_experts=int(router_weight.shape[0]),
        )

    def _run_shared() -> torch.Tensor:
        return _run_fp8_swiglu_mlp_2d(
            x_2d,
            shared_gu_fp8,
            shared_gu_scale,
            shared_down_fp8,
            shared_down_scale,
            bool(use_ue8m0),
        )

    return run_on_aux_stream(
        x_2d,
        main_fn=_run_routed,
        aux_fn=_run_shared,
        aux_inputs=(
            x_2d,
            shared_gu_fp8,
            shared_gu_scale,
            shared_down_fp8,
            shared_down_scale,
        ),
        clone_aux_outputs=clone_shared,
    )


def _glm5_invariant_fp8_complete_moe_impl(
    hidden_states: torch.Tensor,
    router_weight: torch.Tensor,
    e_score_correction_bias: torch.Tensor,
    w13_fp8: torch.Tensor,
    w13_scale: torch.Tensor,
    w2_fp8: torch.Tensor,
    w2_scale: torch.Tensor,
    shared_gu_fp8: torch.Tensor,
    shared_gu_scale: torch.Tensor,
    shared_down_fp8: torch.Tensor,
    shared_down_scale: torch.Tensor,
    top_k: int,
    n_group: int,
    topk_group: int,
    routed_scaling_factor: float,
    norm_topk_prob: bool,
    expert_offset: int,
    use_ue8m0: bool,
) -> torch.Tensor:
    if hidden_states.numel() == 0:
        return torch.empty_like(hidden_states)
    orig_shape = hidden_states.shape
    x_2d = hidden_states.reshape(-1, int(orig_shape[-1]))
    if not x_2d.is_contiguous():
        x_2d = x_2d.contiguous()
    routed, shared = _run_glm5_fp8_complete_moe_2d(
        x_2d,
        router_weight,
        e_score_correction_bias,
        w13_fp8,
        w13_scale,
        w2_fp8,
        w2_scale,
        shared_gu_fp8,
        shared_gu_scale,
        shared_down_fp8,
        shared_down_scale,
        top_k,
        n_group,
        topk_group,
        routed_scaling_factor,
        norm_topk_prob,
        expert_offset,
        use_ue8m0,
    )
    routed.add_(shared)
    return routed.view(orig_shape)


def _glm5_invariant_fp8_complete_moe_fake(
    hidden_states: torch.Tensor,
    router_weight: torch.Tensor,
    e_score_correction_bias: torch.Tensor,
    w13_fp8: torch.Tensor,
    w13_scale: torch.Tensor,
    w2_fp8: torch.Tensor,
    w2_scale: torch.Tensor,
    shared_gu_fp8: torch.Tensor,
    shared_gu_scale: torch.Tensor,
    shared_down_fp8: torch.Tensor,
    shared_down_scale: torch.Tensor,
    top_k: int,
    n_group: int,
    topk_group: int,
    routed_scaling_factor: float,
    norm_topk_prob: bool,
    expert_offset: int,
    use_ue8m0: bool,
) -> torch.Tensor:
    del (
        router_weight,
        e_score_correction_bias,
        w13_fp8,
        w13_scale,
        w2_fp8,
        w2_scale,
        shared_gu_fp8,
        shared_gu_scale,
        shared_down_fp8,
        shared_down_scale,
        top_k,
        n_group,
        topk_group,
        routed_scaling_factor,
        norm_topk_prob,
        expert_offset,
        use_ue8m0,
    )
    return torch.empty_like(hidden_states)


def _glm5_invariant_fp8_complete_moe_parts_impl(
    hidden_states: torch.Tensor,
    router_weight: torch.Tensor,
    e_score_correction_bias: torch.Tensor,
    w13_fp8: torch.Tensor,
    w13_scale: torch.Tensor,
    w2_fp8: torch.Tensor,
    w2_scale: torch.Tensor,
    shared_gu_fp8: torch.Tensor,
    shared_gu_scale: torch.Tensor,
    shared_down_fp8: torch.Tensor,
    shared_down_scale: torch.Tensor,
    top_k: int,
    n_group: int,
    topk_group: int,
    routed_scaling_factor: float,
    norm_topk_prob: bool,
    expert_offset: int,
    use_ue8m0: bool,
) -> tuple[torch.Tensor, torch.Tensor]:
    if hidden_states.numel() == 0:
        return torch.empty_like(hidden_states), torch.empty_like(hidden_states)
    orig_shape = hidden_states.shape
    x_2d = hidden_states.reshape(-1, int(orig_shape[-1]))
    if not x_2d.is_contiguous():
        x_2d = x_2d.contiguous()
    routed, shared = _run_glm5_fp8_complete_moe_2d(
        x_2d,
        router_weight,
        e_score_correction_bias,
        w13_fp8,
        w13_scale,
        w2_fp8,
        w2_scale,
        shared_gu_fp8,
        shared_gu_scale,
        shared_down_fp8,
        shared_down_scale,
        top_k,
        n_group,
        topk_group,
        routed_scaling_factor,
        norm_topk_prob,
        expert_offset,
        use_ue8m0,
        clone_shared=True,
    )
    return routed.view(orig_shape), shared.view(orig_shape)


def _glm5_invariant_fp8_complete_moe_parts_fake(
    hidden_states: torch.Tensor,
    router_weight: torch.Tensor,
    e_score_correction_bias: torch.Tensor,
    w13_fp8: torch.Tensor,
    w13_scale: torch.Tensor,
    w2_fp8: torch.Tensor,
    w2_scale: torch.Tensor,
    shared_gu_fp8: torch.Tensor,
    shared_gu_scale: torch.Tensor,
    shared_down_fp8: torch.Tensor,
    shared_down_scale: torch.Tensor,
    top_k: int,
    n_group: int,
    topk_group: int,
    routed_scaling_factor: float,
    norm_topk_prob: bool,
    expert_offset: int,
    use_ue8m0: bool,
) -> tuple[torch.Tensor, torch.Tensor]:
    del (
        router_weight,
        e_score_correction_bias,
        w13_fp8,
        w13_scale,
        w2_fp8,
        w2_scale,
        shared_gu_fp8,
        shared_gu_scale,
        shared_down_fp8,
        shared_down_scale,
        top_k,
        n_group,
        topk_group,
        routed_scaling_factor,
        norm_topk_prob,
        expert_offset,
        use_ue8m0,
    )
    return torch.empty_like(hidden_states), torch.empty_like(hidden_states)


def _run_glm5_bf16_complete_moe_2d(
    x_2d: torch.Tensor,
    router_weight: torch.Tensor,
    e_score_correction_bias: torch.Tensor,
    gate_up_weight: torch.Tensor,
    down_weight: torch.Tensor,
    shared_gate_weight: torch.Tensor,
    shared_up_weight: torch.Tensor,
    shared_down_weight: torch.Tensor,
    top_k: int,
    n_group: int,
    topk_group: int,
    routed_scaling_factor: float,
    norm_topk_prob: bool,
    expert_offset: int,
    *,
    clone_shared: bool = False,
) -> tuple[torch.Tensor, torch.Tensor]:
    from invariant_kernel.kernels.common.moe.sm100_swiglu import (
        sm100_swiglu_moe_forward,
    )
    from invariant_kernel.kernels.glm5.router_rope import glm5_topk_router

    def _run_routed() -> torch.Tensor:
        _, topk_weights, topk_ids = glm5_topk_router(
            x_2d,
            router_weight,
            e_score_correction_bias,
            n_group=int(n_group),
            topk_group=int(topk_group),
            top_k=int(top_k),
            norm_topk_prob=bool(norm_topk_prob),
            routed_scaling_factor=float(routed_scaling_factor),
        )
        return sm100_swiglu_moe_forward(
            x_2d,
            gate_up_weight,
            down_weight,
            topk_weights,
            topk_ids,
            expert_offset=int(expert_offset),
        )

    def _run_shared() -> torch.Tensor:
        return _run_bf16_swiglu_mlp_2d(
            x_2d, shared_gate_weight, shared_up_weight, shared_down_weight
        )

    return run_on_aux_stream(
        x_2d,
        main_fn=_run_routed,
        aux_fn=_run_shared,
        aux_inputs=(x_2d, shared_gate_weight, shared_up_weight, shared_down_weight),
        clone_aux_outputs=clone_shared,
    )


def _glm5_invariant_bf16_complete_moe_impl(
    hidden_states: torch.Tensor,
    router_weight: torch.Tensor,
    e_score_correction_bias: torch.Tensor,
    gate_up_weight: torch.Tensor,
    down_weight: torch.Tensor,
    shared_gate_weight: torch.Tensor,
    shared_up_weight: torch.Tensor,
    shared_down_weight: torch.Tensor,
    top_k: int,
    n_group: int,
    topk_group: int,
    routed_scaling_factor: float,
    norm_topk_prob: bool,
    expert_offset: int,
) -> torch.Tensor:
    if hidden_states.numel() == 0:
        return torch.empty_like(hidden_states)
    orig_shape = hidden_states.shape
    x_2d = hidden_states.reshape(-1, int(orig_shape[-1]))
    if not x_2d.is_contiguous():
        x_2d = x_2d.contiguous()
    routed, shared = _run_glm5_bf16_complete_moe_2d(
        x_2d,
        router_weight,
        e_score_correction_bias,
        gate_up_weight,
        down_weight,
        shared_gate_weight,
        shared_up_weight,
        shared_down_weight,
        top_k,
        n_group,
        topk_group,
        routed_scaling_factor,
        norm_topk_prob,
        expert_offset,
    )
    routed.add_(shared)
    return routed.view(orig_shape)


def _glm5_invariant_bf16_complete_moe_fake(
    hidden_states: torch.Tensor,
    router_weight: torch.Tensor,
    e_score_correction_bias: torch.Tensor,
    gate_up_weight: torch.Tensor,
    down_weight: torch.Tensor,
    shared_gate_weight: torch.Tensor,
    shared_up_weight: torch.Tensor,
    shared_down_weight: torch.Tensor,
    top_k: int,
    n_group: int,
    topk_group: int,
    routed_scaling_factor: float,
    norm_topk_prob: bool,
    expert_offset: int,
) -> torch.Tensor:
    del (
        router_weight,
        e_score_correction_bias,
        gate_up_weight,
        down_weight,
        shared_gate_weight,
        shared_up_weight,
        shared_down_weight,
        top_k,
        n_group,
        topk_group,
        routed_scaling_factor,
        norm_topk_prob,
        expert_offset,
    )
    return torch.empty_like(hidden_states)


def _glm5_invariant_bf16_complete_moe_parts_impl(
    hidden_states: torch.Tensor,
    router_weight: torch.Tensor,
    e_score_correction_bias: torch.Tensor,
    gate_up_weight: torch.Tensor,
    down_weight: torch.Tensor,
    shared_gate_weight: torch.Tensor,
    shared_up_weight: torch.Tensor,
    shared_down_weight: torch.Tensor,
    top_k: int,
    n_group: int,
    topk_group: int,
    routed_scaling_factor: float,
    norm_topk_prob: bool,
    expert_offset: int,
) -> tuple[torch.Tensor, torch.Tensor]:
    if hidden_states.numel() == 0:
        return torch.empty_like(hidden_states), torch.empty_like(hidden_states)
    orig_shape = hidden_states.shape
    x_2d = hidden_states.reshape(-1, int(orig_shape[-1]))
    if not x_2d.is_contiguous():
        x_2d = x_2d.contiguous()
    routed, shared = _run_glm5_bf16_complete_moe_2d(
        x_2d,
        router_weight,
        e_score_correction_bias,
        gate_up_weight,
        down_weight,
        shared_gate_weight,
        shared_up_weight,
        shared_down_weight,
        top_k,
        n_group,
        topk_group,
        routed_scaling_factor,
        norm_topk_prob,
        expert_offset,
        clone_shared=True,
    )
    return routed.view(orig_shape), shared.view(orig_shape)


def _glm5_invariant_bf16_complete_moe_parts_fake(
    hidden_states: torch.Tensor,
    router_weight: torch.Tensor,
    e_score_correction_bias: torch.Tensor,
    gate_up_weight: torch.Tensor,
    down_weight: torch.Tensor,
    shared_gate_weight: torch.Tensor,
    shared_up_weight: torch.Tensor,
    shared_down_weight: torch.Tensor,
    top_k: int,
    n_group: int,
    topk_group: int,
    routed_scaling_factor: float,
    norm_topk_prob: bool,
    expert_offset: int,
) -> tuple[torch.Tensor, torch.Tensor]:
    del (
        router_weight,
        e_score_correction_bias,
        gate_up_weight,
        down_weight,
        shared_gate_weight,
        shared_up_weight,
        shared_down_weight,
        top_k,
        n_group,
        topk_group,
        routed_scaling_factor,
        norm_topk_prob,
        expert_offset,
    )
    return torch.empty_like(hidden_states), torch.empty_like(hidden_states)


def _run_glm5_attn_prep_core(
    hidden_states: torch.Tensor,
    positions: torch.Tensor,
    cos_sin_cache: torch.Tensor,
    *,
    fp8_w8a8: bool,
    q_a_w: torch.Tensor,
    q_a_s: torch.Tensor | None,
    q_a_ln_w: torch.Tensor,
    q_b_w: torch.Tensor,
    q_b_s: torch.Tensor | None,
    kv_a_w: torch.Tensor,
    kv_a_ln_w: torch.Tensor,
    w_uk: torch.Tensor,
    num_local_heads: int,
    qk_nope_head_dim: int,
    qk_rope_head_dim: int,
    kv_lora_rank: int,
    mla_norm_eps: float,
    use_ue8m0: bool,
    idx_wq_b: torch.Tensor | None = None,
    idx_wk: torch.Tensor | None = None,
    idx_k_norm_w: torch.Tensor | None = None,
    idx_k_norm_b: torch.Tensor | None = None,
    idx_weights_w: torch.Tensor | None = None,
    idx_n_heads: int = 0,
    idx_head_dim: int = 0,
    idx_k_norm_eps: float = 1e-6,
    idx_weights_scale: float = 1.0,
) -> tuple[torch.Tensor, ...]:
    """Run pre-MLA Q/KV/(optional Indexer) projections with 2-stream SM100 overlap."""
    m = int(hidden_states.shape[0])
    has_idx = idx_wq_b is not None
    qk_head_dim = int(qk_nope_head_dim) + int(qk_rope_head_dim)
    if m == 0:
        base = (
            hidden_states.new_empty((0, num_local_heads, kv_lora_rank), dtype=torch.bfloat16),
            hidden_states.new_empty((0, num_local_heads, qk_rope_head_dim), dtype=torch.bfloat16),
            hidden_states.new_empty((0, kv_lora_rank), dtype=torch.bfloat16),
            hidden_states.new_empty((0, qk_rope_head_dim), dtype=torch.bfloat16),
        )
        if not has_idx:
            return base
        return (
            *base,
            hidden_states.new_empty((0, idx_n_heads, idx_head_dim), dtype=torch.bfloat16),
            hidden_states.new_empty((0, idx_head_dim), dtype=torch.bfloat16),
            hidden_states.new_empty((0, idx_n_heads), dtype=torch.float32),
        )

    x_2d = hidden_states.reshape(m, int(hidden_states.shape[-1]))
    if not x_2d.is_contiguous():
        x_2d = x_2d.contiguous()

    def _run_aux_branch() -> tuple[torch.Tensor, ...]:
        if has_idx:
            assert (
                idx_wk is not None
                and idx_k_norm_w is not None
                and idx_k_norm_b is not None
                and idx_weights_w is not None
            )
            idx_weights = _glm5_invariant_weights_proj_impl(
                x_2d, idx_weights_w, idx_weights_scale
            )
        compressed_kv = _glm5_invariant_bf16_linear_impl(x_2d, kv_a_w)
        c_kv = _glm5_invariant_rms_norm_impl(
            compressed_kv[..., :kv_lora_rank], kv_a_ln_w, mla_norm_eps
        )
        k_pe = _glm5_invariant_interleaved_rope_impl(
            compressed_kv[..., kv_lora_rank:], positions, cos_sin_cache
        )
        if not has_idx:
            return c_kv, k_pe
        assert idx_wk is not None and idx_k_norm_w is not None and idx_k_norm_b is not None
        k_proj = _glm5_invariant_bf16_linear_impl(x_2d, idx_wk)
        idx_k = _glm5_invariant_layernorm_fp32_impl(
            k_proj, idx_k_norm_w, idx_k_norm_b, idx_k_norm_eps
        )
        k_rot = _glm5_invariant_interleaved_rope_impl(
            idx_k[..., :qk_rope_head_dim], positions, cos_sin_cache
        )
        idx_k[..., :qk_rope_head_dim].copy_(k_rot)
        return c_kv, k_pe, idx_k, idx_weights

    def _run_q_branch() -> tuple[torch.Tensor, ...]:
        if fp8_w8a8:
            assert q_a_s is not None and q_b_s is not None
            q_a = _glm5_invariant_fp8_linear_impl(x_2d, q_a_w, q_a_s, use_ue8m0)
        else:
            q_a = _glm5_invariant_bf16_linear_impl(x_2d, q_a_w)
        q_resid = _glm5_invariant_rms_norm_impl(q_a, q_a_ln_w, mla_norm_eps)
        if fp8_w8a8:
            assert q_b_s is not None
            q = _glm5_invariant_fp8_linear_impl(q_resid, q_b_w, q_b_s, use_ue8m0).view(
                m, num_local_heads, qk_head_dim
            )
        else:
            q = _glm5_invariant_bf16_linear_impl(q_resid, q_b_w).view(
                m, num_local_heads, qk_head_dim
            )
        q_pe = _glm5_invariant_interleaved_rope_impl(
            q[..., qk_nope_head_dim:], positions, cos_sin_cache
        )
        idx_q: torch.Tensor | None = None
        if has_idx:
            assert idx_wq_b is not None
            idx_q = _glm5_invariant_bf16_linear_impl(q_resid, idx_wq_b).view(
                m, idx_n_heads, idx_head_dim
            )
            iq_rot = _glm5_invariant_interleaved_rope_impl(
                idx_q[..., :qk_rope_head_dim], positions, cos_sin_cache
            )
            idx_q[..., :qk_rope_head_dim].copy_(iq_rot)
        q_nope_absorbed = _glm5_invariant_mla_absorb_q_impl(
            q[..., :qk_nope_head_dim], w_uk
        )
        if has_idx:
            assert idx_q is not None
            return q_nope_absorbed, q_pe, idx_q
        return q_nope_absorbed, q_pe

    aux_inputs: tuple[torch.Tensor, ...] = (
        x_2d,
        positions,
        cos_sin_cache,
        kv_a_w,
        kv_a_ln_w,
    )
    if has_idx:
        assert (
            idx_wk is not None
            and idx_k_norm_w is not None
            and idx_k_norm_b is not None
            and idx_weights_w is not None
        )
        aux_inputs = (
            *aux_inputs,
            idx_wk,
            idx_k_norm_w,
            idx_k_norm_b,
            idx_weights_w,
        )
    q_out, aux_out = run_on_aux_stream(
        x_2d,
        main_fn=_run_q_branch,
        aux_fn=_run_aux_branch,
        aux_inputs=aux_inputs,
        clone_aux_outputs=True,
    )

    if not has_idx:
        q_nope_absorbed, q_pe = q_out
        c_kv, k_pe = aux_out
        return q_nope_absorbed, q_pe, c_kv, k_pe
    q_nope_absorbed, q_pe, idx_q = q_out
    c_kv, k_pe, idx_k, idx_weights = aux_out
    return q_nope_absorbed, q_pe, c_kv, k_pe, idx_q, idx_k, idx_weights


def _glm5_invariant_fp8_attn_prep_full_impl(
    hidden_states: torch.Tensor,
    positions: torch.Tensor,
    cos_sin_cache: torch.Tensor,
    q_a_fp8: torch.Tensor,
    q_a_scale: torch.Tensor,
    q_a_ln_w: torch.Tensor,
    q_b_fp8: torch.Tensor,
    q_b_scale: torch.Tensor,
    kv_a_w: torch.Tensor,
    kv_a_ln_w: torch.Tensor,
    w_uk: torch.Tensor,
    idx_wq_b: torch.Tensor,
    idx_wk: torch.Tensor,
    idx_k_norm_w: torch.Tensor,
    idx_k_norm_b: torch.Tensor,
    idx_weights_w: torch.Tensor,
    num_local_heads: int,
    qk_nope_head_dim: int,
    qk_rope_head_dim: int,
    kv_lora_rank: int,
    mla_norm_eps: float,
    use_ue8m0: bool,
    idx_n_heads: int,
    idx_head_dim: int,
    idx_k_norm_eps: float,
    idx_weights_scale: float,
) -> tuple[
    torch.Tensor,
    torch.Tensor,
    torch.Tensor,
    torch.Tensor,
    torch.Tensor,
    torch.Tensor,
    torch.Tensor,
]:
    out = _run_glm5_attn_prep_core(
        hidden_states,
        positions,
        cos_sin_cache,
        fp8_w8a8=True,
        q_a_w=q_a_fp8,
        q_a_s=q_a_scale,
        q_a_ln_w=q_a_ln_w,
        q_b_w=q_b_fp8,
        q_b_s=q_b_scale,
        kv_a_w=kv_a_w,
        kv_a_ln_w=kv_a_ln_w,
        w_uk=w_uk,
        num_local_heads=int(num_local_heads),
        qk_nope_head_dim=int(qk_nope_head_dim),
        qk_rope_head_dim=int(qk_rope_head_dim),
        kv_lora_rank=int(kv_lora_rank),
        mla_norm_eps=float(mla_norm_eps),
        use_ue8m0=bool(use_ue8m0),
        idx_wq_b=idx_wq_b,
        idx_wk=idx_wk,
        idx_k_norm_w=idx_k_norm_w,
        idx_k_norm_b=idx_k_norm_b,
        idx_weights_w=idx_weights_w,
        idx_n_heads=int(idx_n_heads),
        idx_head_dim=int(idx_head_dim),
        idx_k_norm_eps=float(idx_k_norm_eps),
        idx_weights_scale=float(idx_weights_scale),
    )
    return out[0], out[1], out[2], out[3], out[4], out[5], out[6]


def _glm5_invariant_fp8_attn_prep_full_fake(
    hidden_states: torch.Tensor,
    positions: torch.Tensor,
    cos_sin_cache: torch.Tensor,
    q_a_fp8: torch.Tensor,
    q_a_scale: torch.Tensor,
    q_a_ln_w: torch.Tensor,
    q_b_fp8: torch.Tensor,
    q_b_scale: torch.Tensor,
    kv_a_w: torch.Tensor,
    kv_a_ln_w: torch.Tensor,
    w_uk: torch.Tensor,
    idx_wq_b: torch.Tensor,
    idx_wk: torch.Tensor,
    idx_k_norm_w: torch.Tensor,
    idx_k_norm_b: torch.Tensor,
    idx_weights_w: torch.Tensor,
    num_local_heads: int,
    qk_nope_head_dim: int,
    qk_rope_head_dim: int,
    kv_lora_rank: int,
    mla_norm_eps: float,
    use_ue8m0: bool,
    idx_n_heads: int,
    idx_head_dim: int,
    idx_k_norm_eps: float,
    idx_weights_scale: float,
) -> tuple[
    torch.Tensor,
    torch.Tensor,
    torch.Tensor,
    torch.Tensor,
    torch.Tensor,
    torch.Tensor,
    torch.Tensor,
]:
    del (
        positions,
        cos_sin_cache,
        q_a_fp8,
        q_a_scale,
        q_a_ln_w,
        q_b_fp8,
        q_b_scale,
        kv_a_w,
        kv_a_ln_w,
        w_uk,
        idx_wq_b,
        idx_wk,
        idx_k_norm_w,
        idx_k_norm_b,
        idx_weights_w,
        qk_nope_head_dim,
        mla_norm_eps,
        use_ue8m0,
        idx_k_norm_eps,
        idx_weights_scale,
    )
    m = hidden_states.shape[0]
    return (
        hidden_states.new_empty((m, num_local_heads, kv_lora_rank), dtype=torch.bfloat16),
        hidden_states.new_empty((m, num_local_heads, qk_rope_head_dim), dtype=torch.bfloat16),
        hidden_states.new_empty((m, kv_lora_rank), dtype=torch.bfloat16),
        hidden_states.new_empty((m, qk_rope_head_dim), dtype=torch.bfloat16),
        hidden_states.new_empty((m, idx_n_heads, idx_head_dim), dtype=torch.bfloat16),
        hidden_states.new_empty((m, idx_head_dim), dtype=torch.bfloat16),
        hidden_states.new_empty((m, idx_n_heads), dtype=torch.float32),
    )


def _glm5_invariant_fp8_attn_prep_shared_impl(
    hidden_states: torch.Tensor,
    positions: torch.Tensor,
    cos_sin_cache: torch.Tensor,
    q_a_fp8: torch.Tensor,
    q_a_scale: torch.Tensor,
    q_a_ln_w: torch.Tensor,
    q_b_fp8: torch.Tensor,
    q_b_scale: torch.Tensor,
    kv_a_w: torch.Tensor,
    kv_a_ln_w: torch.Tensor,
    w_uk: torch.Tensor,
    num_local_heads: int,
    qk_nope_head_dim: int,
    qk_rope_head_dim: int,
    kv_lora_rank: int,
    mla_norm_eps: float,
    use_ue8m0: bool,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    out = _run_glm5_attn_prep_core(
        hidden_states,
        positions,
        cos_sin_cache,
        fp8_w8a8=True,
        q_a_w=q_a_fp8,
        q_a_s=q_a_scale,
        q_a_ln_w=q_a_ln_w,
        q_b_w=q_b_fp8,
        q_b_s=q_b_scale,
        kv_a_w=kv_a_w,
        kv_a_ln_w=kv_a_ln_w,
        w_uk=w_uk,
        num_local_heads=int(num_local_heads),
        qk_nope_head_dim=int(qk_nope_head_dim),
        qk_rope_head_dim=int(qk_rope_head_dim),
        kv_lora_rank=int(kv_lora_rank),
        mla_norm_eps=float(mla_norm_eps),
        use_ue8m0=bool(use_ue8m0),
    )
    return out[0], out[1], out[2], out[3]


def _glm5_invariant_fp8_attn_prep_shared_fake(
    hidden_states: torch.Tensor,
    positions: torch.Tensor,
    cos_sin_cache: torch.Tensor,
    q_a_fp8: torch.Tensor,
    q_a_scale: torch.Tensor,
    q_a_ln_w: torch.Tensor,
    q_b_fp8: torch.Tensor,
    q_b_scale: torch.Tensor,
    kv_a_w: torch.Tensor,
    kv_a_ln_w: torch.Tensor,
    w_uk: torch.Tensor,
    num_local_heads: int,
    qk_nope_head_dim: int,
    qk_rope_head_dim: int,
    kv_lora_rank: int,
    mla_norm_eps: float,
    use_ue8m0: bool,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    del (
        positions,
        cos_sin_cache,
        q_a_fp8,
        q_a_scale,
        q_a_ln_w,
        q_b_fp8,
        q_b_scale,
        kv_a_w,
        kv_a_ln_w,
        w_uk,
        qk_nope_head_dim,
        mla_norm_eps,
        use_ue8m0,
    )
    m = hidden_states.shape[0]
    return (
        hidden_states.new_empty((m, num_local_heads, kv_lora_rank), dtype=torch.bfloat16),
        hidden_states.new_empty((m, num_local_heads, qk_rope_head_dim), dtype=torch.bfloat16),
        hidden_states.new_empty((m, kv_lora_rank), dtype=torch.bfloat16),
        hidden_states.new_empty((m, qk_rope_head_dim), dtype=torch.bfloat16),
    )


def _glm5_invariant_bf16_attn_prep_full_impl(
    hidden_states: torch.Tensor,
    positions: torch.Tensor,
    cos_sin_cache: torch.Tensor,
    q_a_w: torch.Tensor,
    q_a_ln_w: torch.Tensor,
    q_b_w: torch.Tensor,
    kv_a_w: torch.Tensor,
    kv_a_ln_w: torch.Tensor,
    w_uk: torch.Tensor,
    idx_wq_b: torch.Tensor,
    idx_wk: torch.Tensor,
    idx_k_norm_w: torch.Tensor,
    idx_k_norm_b: torch.Tensor,
    idx_weights_w: torch.Tensor,
    num_local_heads: int,
    qk_nope_head_dim: int,
    qk_rope_head_dim: int,
    kv_lora_rank: int,
    mla_norm_eps: float,
    idx_n_heads: int,
    idx_head_dim: int,
    idx_k_norm_eps: float,
    idx_weights_scale: float,
) -> tuple[
    torch.Tensor,
    torch.Tensor,
    torch.Tensor,
    torch.Tensor,
    torch.Tensor,
    torch.Tensor,
    torch.Tensor,
]:
    out = _run_glm5_attn_prep_core(
        hidden_states,
        positions,
        cos_sin_cache,
        fp8_w8a8=False,
        q_a_w=q_a_w,
        q_a_s=None,
        q_a_ln_w=q_a_ln_w,
        q_b_w=q_b_w,
        q_b_s=None,
        kv_a_w=kv_a_w,
        kv_a_ln_w=kv_a_ln_w,
        w_uk=w_uk,
        num_local_heads=int(num_local_heads),
        qk_nope_head_dim=int(qk_nope_head_dim),
        qk_rope_head_dim=int(qk_rope_head_dim),
        kv_lora_rank=int(kv_lora_rank),
        mla_norm_eps=float(mla_norm_eps),
        use_ue8m0=False,
        idx_wq_b=idx_wq_b,
        idx_wk=idx_wk,
        idx_k_norm_w=idx_k_norm_w,
        idx_k_norm_b=idx_k_norm_b,
        idx_weights_w=idx_weights_w,
        idx_n_heads=int(idx_n_heads),
        idx_head_dim=int(idx_head_dim),
        idx_k_norm_eps=float(idx_k_norm_eps),
        idx_weights_scale=float(idx_weights_scale),
    )
    return out[0], out[1], out[2], out[3], out[4], out[5], out[6]


def _glm5_invariant_bf16_attn_prep_full_fake(
    hidden_states: torch.Tensor,
    positions: torch.Tensor,
    cos_sin_cache: torch.Tensor,
    q_a_w: torch.Tensor,
    q_a_ln_w: torch.Tensor,
    q_b_w: torch.Tensor,
    kv_a_w: torch.Tensor,
    kv_a_ln_w: torch.Tensor,
    w_uk: torch.Tensor,
    idx_wq_b: torch.Tensor,
    idx_wk: torch.Tensor,
    idx_k_norm_w: torch.Tensor,
    idx_k_norm_b: torch.Tensor,
    idx_weights_w: torch.Tensor,
    num_local_heads: int,
    qk_nope_head_dim: int,
    qk_rope_head_dim: int,
    kv_lora_rank: int,
    mla_norm_eps: float,
    idx_n_heads: int,
    idx_head_dim: int,
    idx_k_norm_eps: float,
    idx_weights_scale: float,
) -> tuple[
    torch.Tensor,
    torch.Tensor,
    torch.Tensor,
    torch.Tensor,
    torch.Tensor,
    torch.Tensor,
    torch.Tensor,
]:
    del (
        positions,
        cos_sin_cache,
        q_a_w,
        q_a_ln_w,
        q_b_w,
        kv_a_w,
        kv_a_ln_w,
        w_uk,
        idx_wq_b,
        idx_wk,
        idx_k_norm_w,
        idx_k_norm_b,
        idx_weights_w,
        qk_nope_head_dim,
        mla_norm_eps,
        idx_k_norm_eps,
        idx_weights_scale,
    )
    m = hidden_states.shape[0]
    return (
        hidden_states.new_empty((m, num_local_heads, kv_lora_rank), dtype=torch.bfloat16),
        hidden_states.new_empty((m, num_local_heads, qk_rope_head_dim), dtype=torch.bfloat16),
        hidden_states.new_empty((m, kv_lora_rank), dtype=torch.bfloat16),
        hidden_states.new_empty((m, qk_rope_head_dim), dtype=torch.bfloat16),
        hidden_states.new_empty((m, idx_n_heads, idx_head_dim), dtype=torch.bfloat16),
        hidden_states.new_empty((m, idx_head_dim), dtype=torch.bfloat16),
        hidden_states.new_empty((m, idx_n_heads), dtype=torch.float32),
    )


def _glm5_invariant_bf16_attn_prep_shared_impl(
    hidden_states: torch.Tensor,
    positions: torch.Tensor,
    cos_sin_cache: torch.Tensor,
    q_a_w: torch.Tensor,
    q_a_ln_w: torch.Tensor,
    q_b_w: torch.Tensor,
    kv_a_w: torch.Tensor,
    kv_a_ln_w: torch.Tensor,
    w_uk: torch.Tensor,
    num_local_heads: int,
    qk_nope_head_dim: int,
    qk_rope_head_dim: int,
    kv_lora_rank: int,
    mla_norm_eps: float,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    out = _run_glm5_attn_prep_core(
        hidden_states,
        positions,
        cos_sin_cache,
        fp8_w8a8=False,
        q_a_w=q_a_w,
        q_a_s=None,
        q_a_ln_w=q_a_ln_w,
        q_b_w=q_b_w,
        q_b_s=None,
        kv_a_w=kv_a_w,
        kv_a_ln_w=kv_a_ln_w,
        w_uk=w_uk,
        num_local_heads=int(num_local_heads),
        qk_nope_head_dim=int(qk_nope_head_dim),
        qk_rope_head_dim=int(qk_rope_head_dim),
        kv_lora_rank=int(kv_lora_rank),
        mla_norm_eps=float(mla_norm_eps),
        use_ue8m0=False,
    )
    return out[0], out[1], out[2], out[3]


def _glm5_invariant_bf16_attn_prep_shared_fake(
    hidden_states: torch.Tensor,
    positions: torch.Tensor,
    cos_sin_cache: torch.Tensor,
    q_a_w: torch.Tensor,
    q_a_ln_w: torch.Tensor,
    q_b_w: torch.Tensor,
    kv_a_w: torch.Tensor,
    kv_a_ln_w: torch.Tensor,
    w_uk: torch.Tensor,
    num_local_heads: int,
    qk_nope_head_dim: int,
    qk_rope_head_dim: int,
    kv_lora_rank: int,
    mla_norm_eps: float,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    del (
        positions,
        cos_sin_cache,
        q_a_w,
        q_a_ln_w,
        q_b_w,
        kv_a_w,
        kv_a_ln_w,
        w_uk,
        qk_nope_head_dim,
        mla_norm_eps,
    )
    m = hidden_states.shape[0]
    return (
        hidden_states.new_empty((m, num_local_heads, kv_lora_rank), dtype=torch.bfloat16),
        hidden_states.new_empty((m, num_local_heads, qk_rope_head_dim), dtype=torch.bfloat16),
        hidden_states.new_empty((m, kv_lora_rank), dtype=torch.bfloat16),
        hidden_states.new_empty((m, qk_rope_head_dim), dtype=torch.bfloat16),
    )


def _glm5_invariant_indexer_impl(
    q: torch.Tensor,
    k: torch.Tensor,
    weights_fp32: torch.Tensor,
    topk_out: torch.Tensor,
    layer_name: LayerNameType,
) -> None:
    resolved_name = _resolve_layer_name(layer_name)
    forward_context = get_forward_context()
    attn_metadata_map = forward_context.attn_metadata
    if attn_metadata_map is None:
        topk_out.fill_(-1)
        return
    if isinstance(attn_metadata_map, dict):
        attn_metadata = attn_metadata_map[resolved_name]
    else:
        attn_metadata = attn_metadata_map
    slot_mapping_map = forward_context.slot_mapping
    slot_mapping = (
        slot_mapping_map[resolved_name]
        if isinstance(slot_mapping_map, dict) and resolved_name in slot_mapping_map
        else attn_metadata.slot_mapping
    )
    layer = forward_context.no_compile_layers[resolved_name]
    layer.run_indexer(q, k, weights_fp32, topk_out, attn_metadata, slot_mapping)


def _glm5_invariant_indexer_fake(
    q: torch.Tensor,
    k: torch.Tensor,
    weights_fp32: torch.Tensor,
    topk_out: torch.Tensor,
    layer_name: LayerNameType,
) -> None:
    del q, k, weights_fp32, topk_out, layer_name
    return None


def _glm5_invariant_sparse_mla_impl(
    q_nope: torch.Tensor,
    q_pe: torch.Tensor,
    c_kv: torch.Tensor,
    k_pe: torch.Tensor,
    topk_indices: torch.Tensor,
    output: torch.Tensor,
    layer_name: LayerNameType,
) -> None:
    resolved_name = _resolve_layer_name(layer_name)
    forward_context = get_forward_context()
    attn_metadata_map = forward_context.attn_metadata
    if attn_metadata_map is None:
        output.zero_()
        return
    if isinstance(attn_metadata_map, dict):
        attn_metadata = attn_metadata_map[resolved_name]
    else:
        attn_metadata = attn_metadata_map
    slot_mapping_map = forward_context.slot_mapping
    slot_mapping = (
        slot_mapping_map[resolved_name]
        if isinstance(slot_mapping_map, dict) and resolved_name in slot_mapping_map
        else attn_metadata.slot_mapping
    )
    layer = forward_context.no_compile_layers[resolved_name]
    layer.run_sparse_mla(
        q_nope, q_pe, c_kv, k_pe, topk_indices, output, attn_metadata, slot_mapping
    )


def _glm5_invariant_sparse_mla_fake(
    q_nope: torch.Tensor,
    q_pe: torch.Tensor,
    c_kv: torch.Tensor,
    k_pe: torch.Tensor,
    topk_indices: torch.Tensor,
    output: torch.Tensor,
    layer_name: LayerNameType,
) -> None:
    del q_nope, q_pe, c_kv, k_pe, topk_indices, output, layer_name
    return None


direct_register_custom_op(
    op_name="glm5_invariant_rms_norm",
    op_func=_glm5_invariant_rms_norm_impl,
    fake_impl=_glm5_invariant_rms_norm_fake,
)
direct_register_custom_op(
    op_name="glm5_invariant_add_rms_norm",
    op_func=_glm5_invariant_add_rms_norm_impl,
    fake_impl=_glm5_invariant_add_rms_norm_fake,
)
direct_register_custom_op(
    op_name="glm5_invariant_tp_all_reduce",
    op_func=_glm5_invariant_tp_all_reduce_impl,
    fake_impl=_glm5_invariant_tp_all_reduce_fake,
)
direct_register_custom_op(
    op_name="glm5_invariant_bf16_linear",
    op_func=_glm5_invariant_bf16_linear_impl,
    fake_impl=_glm5_invariant_bf16_linear_fake,
)
direct_register_custom_op(
    op_name="glm5_invariant_fp8_linear",
    op_func=_glm5_invariant_fp8_linear_impl,
    fake_impl=_glm5_invariant_fp8_linear_fake,
)
direct_register_custom_op(
    op_name="glm5_invariant_fp8_swiglu_mlp",
    op_func=_glm5_invariant_fp8_swiglu_mlp_impl,
    fake_impl=_glm5_invariant_fp8_swiglu_mlp_fake,
)
direct_register_custom_op(
    op_name="glm5_invariant_silu_mul",
    op_func=_glm5_invariant_silu_mul_impl,
    fake_impl=_glm5_invariant_silu_mul_fake,
)
direct_register_custom_op(
    op_name="glm5_invariant_mla_project_v",
    op_func=_glm5_invariant_mla_project_v_impl,
    fake_impl=_glm5_invariant_mla_project_v_fake,
)
direct_register_custom_op(
    op_name="glm5_invariant_fp8_complete_moe",
    op_func=_glm5_invariant_fp8_complete_moe_impl,
    fake_impl=_glm5_invariant_fp8_complete_moe_fake,
)
direct_register_custom_op(
    op_name="glm5_invariant_fp8_complete_moe_parts",
    op_func=_glm5_invariant_fp8_complete_moe_parts_impl,
    fake_impl=_glm5_invariant_fp8_complete_moe_parts_fake,
)
direct_register_custom_op(
    op_name="glm5_invariant_bf16_complete_moe",
    op_func=_glm5_invariant_bf16_complete_moe_impl,
    fake_impl=_glm5_invariant_bf16_complete_moe_fake,
)
direct_register_custom_op(
    op_name="glm5_invariant_bf16_complete_moe_parts",
    op_func=_glm5_invariant_bf16_complete_moe_parts_impl,
    fake_impl=_glm5_invariant_bf16_complete_moe_parts_fake,
)
direct_register_custom_op(
    op_name="glm5_invariant_fp8_attn_prep_full",
    op_func=_glm5_invariant_fp8_attn_prep_full_impl,
    fake_impl=_glm5_invariant_fp8_attn_prep_full_fake,
)
direct_register_custom_op(
    op_name="glm5_invariant_fp8_attn_prep_shared",
    op_func=_glm5_invariant_fp8_attn_prep_shared_impl,
    fake_impl=_glm5_invariant_fp8_attn_prep_shared_fake,
)
direct_register_custom_op(
    op_name="glm5_invariant_bf16_attn_prep_full",
    op_func=_glm5_invariant_bf16_attn_prep_full_impl,
    fake_impl=_glm5_invariant_bf16_attn_prep_full_fake,
)
direct_register_custom_op(
    op_name="glm5_invariant_bf16_attn_prep_shared",
    op_func=_glm5_invariant_bf16_attn_prep_shared_impl,
    fake_impl=_glm5_invariant_bf16_attn_prep_shared_fake,
)
direct_register_custom_op(
    op_name="glm5_invariant_indexer",
    op_func=_glm5_invariant_indexer_impl,
    mutates_args=["topk_out"],
    fake_impl=_glm5_invariant_indexer_fake,
)
direct_register_custom_op(
    op_name="glm5_invariant_sparse_mla",
    op_func=_glm5_invariant_sparse_mla_impl,
    mutates_args=["output"],
    fake_impl=_glm5_invariant_sparse_mla_fake,
)


def glm5_invariant_rms_norm(
    hidden_states: torch.Tensor,
    weight: torch.Tensor,
    eps: float,
) -> torch.Tensor:
    return torch.ops.vllm.glm5_invariant_rms_norm(hidden_states, weight, float(eps))


def glm5_invariant_add_rms_norm(
    hidden_states: torch.Tensor,
    residual: torch.Tensor,
    weight: torch.Tensor,
    eps: float,
) -> tuple[torch.Tensor, torch.Tensor]:
    return torch.ops.vllm.glm5_invariant_add_rms_norm(
        hidden_states, residual, weight, float(eps)
    )


def glm5_invariant_tp_all_reduce(
    hidden_states: torch.Tensor,
    tp_size: int,
) -> torch.Tensor:
    return torch.ops.vllm.glm5_invariant_tp_all_reduce(hidden_states, int(tp_size))


def glm5_invariant_bf16_linear(
    hidden_states: torch.Tensor,
    weight: torch.Tensor,
) -> torch.Tensor:
    return torch.ops.vllm.glm5_invariant_bf16_linear(hidden_states, weight)


def glm5_invariant_fp8_linear(
    hidden_states: torch.Tensor,
    w_fp8: torch.Tensor,
    w_scale: torch.Tensor,
    use_ue8m0: bool = True,
) -> torch.Tensor:
    return torch.ops.vllm.glm5_invariant_fp8_linear(
        hidden_states, w_fp8, w_scale, bool(use_ue8m0)
    )


def glm5_invariant_fp8_swiglu_mlp(
    hidden_states: torch.Tensor,
    w_gu_fp8: torch.Tensor,
    w_gu_scale: torch.Tensor,
    w_down_fp8: torch.Tensor,
    w_down_scale: torch.Tensor,
    use_ue8m0: bool = True,
) -> torch.Tensor:
    return torch.ops.vllm.glm5_invariant_fp8_swiglu_mlp(
        hidden_states, w_gu_fp8, w_gu_scale, w_down_fp8, w_down_scale, bool(use_ue8m0)
    )


def glm5_invariant_silu_mul(
    gate: torch.Tensor,
    up: torch.Tensor,
) -> torch.Tensor:
    return torch.ops.vllm.glm5_invariant_silu_mul(gate, up)


def glm5_invariant_mla_project_v(
    attn_out: torch.Tensor,
    w_uv: torch.Tensor,
) -> torch.Tensor:
    return torch.ops.vllm.glm5_invariant_mla_project_v(attn_out, w_uv)


def glm5_invariant_fp8_complete_moe(
    hidden_states: torch.Tensor,
    router_weight: torch.Tensor,
    e_score_correction_bias: torch.Tensor,
    w13_fp8: torch.Tensor,
    w13_scale: torch.Tensor,
    w2_fp8: torch.Tensor,
    w2_scale: torch.Tensor,
    shared_gu_fp8: torch.Tensor,
    shared_gu_scale: torch.Tensor,
    shared_down_fp8: torch.Tensor,
    shared_down_scale: torch.Tensor,
    *,
    top_k: int,
    n_group: int,
    topk_group: int,
    routed_scaling_factor: float,
    norm_topk_prob: bool,
    expert_offset: int = 0,
    use_ue8m0: bool = True,
) -> torch.Tensor:
    return torch.ops.vllm.glm5_invariant_fp8_complete_moe(
        hidden_states,
        router_weight,
        e_score_correction_bias,
        w13_fp8,
        w13_scale,
        w2_fp8,
        w2_scale,
        shared_gu_fp8,
        shared_gu_scale,
        shared_down_fp8,
        shared_down_scale,
        int(top_k),
        int(n_group),
        int(topk_group),
        float(routed_scaling_factor),
        bool(norm_topk_prob),
        int(expert_offset),
        bool(use_ue8m0),
    )


def glm5_invariant_fp8_complete_moe_parts(
    hidden_states: torch.Tensor,
    router_weight: torch.Tensor,
    e_score_correction_bias: torch.Tensor,
    w13_fp8: torch.Tensor,
    w13_scale: torch.Tensor,
    w2_fp8: torch.Tensor,
    w2_scale: torch.Tensor,
    shared_gu_fp8: torch.Tensor,
    shared_gu_scale: torch.Tensor,
    shared_down_fp8: torch.Tensor,
    shared_down_scale: torch.Tensor,
    *,
    top_k: int,
    n_group: int,
    topk_group: int,
    routed_scaling_factor: float,
    norm_topk_prob: bool,
    expert_offset: int = 0,
    use_ue8m0: bool = True,
) -> tuple[torch.Tensor, torch.Tensor]:
    return torch.ops.vllm.glm5_invariant_fp8_complete_moe_parts(
        hidden_states,
        router_weight,
        e_score_correction_bias,
        w13_fp8,
        w13_scale,
        w2_fp8,
        w2_scale,
        shared_gu_fp8,
        shared_gu_scale,
        shared_down_fp8,
        shared_down_scale,
        int(top_k),
        int(n_group),
        int(topk_group),
        float(routed_scaling_factor),
        bool(norm_topk_prob),
        int(expert_offset),
        bool(use_ue8m0),
    )


def glm5_invariant_bf16_complete_moe(
    hidden_states: torch.Tensor,
    router_weight: torch.Tensor,
    e_score_correction_bias: torch.Tensor,
    gate_up_weight: torch.Tensor,
    down_weight: torch.Tensor,
    shared_gate_weight: torch.Tensor,
    shared_up_weight: torch.Tensor,
    shared_down_weight: torch.Tensor,
    *,
    top_k: int,
    n_group: int,
    topk_group: int,
    routed_scaling_factor: float,
    norm_topk_prob: bool,
    expert_offset: int = 0,
) -> torch.Tensor:
    return torch.ops.vllm.glm5_invariant_bf16_complete_moe(
        hidden_states,
        router_weight,
        e_score_correction_bias,
        gate_up_weight,
        down_weight,
        shared_gate_weight,
        shared_up_weight,
        shared_down_weight,
        int(top_k),
        int(n_group),
        int(topk_group),
        float(routed_scaling_factor),
        bool(norm_topk_prob),
        int(expert_offset),
    )


def glm5_invariant_bf16_complete_moe_parts(
    hidden_states: torch.Tensor,
    router_weight: torch.Tensor,
    e_score_correction_bias: torch.Tensor,
    gate_up_weight: torch.Tensor,
    down_weight: torch.Tensor,
    shared_gate_weight: torch.Tensor,
    shared_up_weight: torch.Tensor,
    shared_down_weight: torch.Tensor,
    *,
    top_k: int,
    n_group: int,
    topk_group: int,
    routed_scaling_factor: float,
    norm_topk_prob: bool,
    expert_offset: int = 0,
) -> tuple[torch.Tensor, torch.Tensor]:
    return torch.ops.vllm.glm5_invariant_bf16_complete_moe_parts(
        hidden_states,
        router_weight,
        e_score_correction_bias,
        gate_up_weight,
        down_weight,
        shared_gate_weight,
        shared_up_weight,
        shared_down_weight,
        int(top_k),
        int(n_group),
        int(topk_group),
        float(routed_scaling_factor),
        bool(norm_topk_prob),
        int(expert_offset),
    )


def glm5_invariant_fp8_attn_prep_full(
    hidden_states: torch.Tensor,
    positions: torch.Tensor,
    cos_sin_cache: torch.Tensor,
    q_a_fp8: torch.Tensor,
    q_a_scale: torch.Tensor,
    q_a_ln_w: torch.Tensor,
    q_b_fp8: torch.Tensor,
    q_b_scale: torch.Tensor,
    kv_a_w: torch.Tensor,
    kv_a_ln_w: torch.Tensor,
    w_uk: torch.Tensor,
    idx_wq_b: torch.Tensor,
    idx_wk: torch.Tensor,
    idx_k_norm_w: torch.Tensor,
    idx_k_norm_b: torch.Tensor,
    idx_weights_w: torch.Tensor,
    *,
    num_local_heads: int,
    qk_nope_head_dim: int,
    qk_rope_head_dim: int,
    kv_lora_rank: int,
    mla_norm_eps: float,
    use_ue8m0: bool,
    idx_n_heads: int,
    idx_head_dim: int,
    idx_k_norm_eps: float,
    idx_weights_scale: float,
) -> tuple[
    torch.Tensor,
    torch.Tensor,
    torch.Tensor,
    torch.Tensor,
    torch.Tensor,
    torch.Tensor,
    torch.Tensor,
]:
    return torch.ops.vllm.glm5_invariant_fp8_attn_prep_full(
        hidden_states,
        positions,
        cos_sin_cache,
        q_a_fp8,
        q_a_scale,
        q_a_ln_w,
        q_b_fp8,
        q_b_scale,
        kv_a_w,
        kv_a_ln_w,
        w_uk,
        idx_wq_b,
        idx_wk,
        idx_k_norm_w,
        idx_k_norm_b,
        idx_weights_w,
        int(num_local_heads),
        int(qk_nope_head_dim),
        int(qk_rope_head_dim),
        int(kv_lora_rank),
        float(mla_norm_eps),
        bool(use_ue8m0),
        int(idx_n_heads),
        int(idx_head_dim),
        float(idx_k_norm_eps),
        float(idx_weights_scale),
    )


def glm5_invariant_fp8_attn_prep_shared(
    hidden_states: torch.Tensor,
    positions: torch.Tensor,
    cos_sin_cache: torch.Tensor,
    q_a_fp8: torch.Tensor,
    q_a_scale: torch.Tensor,
    q_a_ln_w: torch.Tensor,
    q_b_fp8: torch.Tensor,
    q_b_scale: torch.Tensor,
    kv_a_w: torch.Tensor,
    kv_a_ln_w: torch.Tensor,
    w_uk: torch.Tensor,
    *,
    num_local_heads: int,
    qk_nope_head_dim: int,
    qk_rope_head_dim: int,
    kv_lora_rank: int,
    mla_norm_eps: float,
    use_ue8m0: bool,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    return torch.ops.vllm.glm5_invariant_fp8_attn_prep_shared(
        hidden_states,
        positions,
        cos_sin_cache,
        q_a_fp8,
        q_a_scale,
        q_a_ln_w,
        q_b_fp8,
        q_b_scale,
        kv_a_w,
        kv_a_ln_w,
        w_uk,
        int(num_local_heads),
        int(qk_nope_head_dim),
        int(qk_rope_head_dim),
        int(kv_lora_rank),
        float(mla_norm_eps),
        bool(use_ue8m0),
    )


def glm5_invariant_bf16_attn_prep_full(
    hidden_states: torch.Tensor,
    positions: torch.Tensor,
    cos_sin_cache: torch.Tensor,
    q_a_w: torch.Tensor,
    q_a_ln_w: torch.Tensor,
    q_b_w: torch.Tensor,
    kv_a_w: torch.Tensor,
    kv_a_ln_w: torch.Tensor,
    w_uk: torch.Tensor,
    idx_wq_b: torch.Tensor,
    idx_wk: torch.Tensor,
    idx_k_norm_w: torch.Tensor,
    idx_k_norm_b: torch.Tensor,
    idx_weights_w: torch.Tensor,
    *,
    num_local_heads: int,
    qk_nope_head_dim: int,
    qk_rope_head_dim: int,
    kv_lora_rank: int,
    mla_norm_eps: float,
    idx_n_heads: int,
    idx_head_dim: int,
    idx_k_norm_eps: float,
    idx_weights_scale: float,
) -> tuple[
    torch.Tensor,
    torch.Tensor,
    torch.Tensor,
    torch.Tensor,
    torch.Tensor,
    torch.Tensor,
    torch.Tensor,
]:
    return torch.ops.vllm.glm5_invariant_bf16_attn_prep_full(
        hidden_states,
        positions,
        cos_sin_cache,
        q_a_w,
        q_a_ln_w,
        q_b_w,
        kv_a_w,
        kv_a_ln_w,
        w_uk,
        idx_wq_b,
        idx_wk,
        idx_k_norm_w,
        idx_k_norm_b,
        idx_weights_w,
        int(num_local_heads),
        int(qk_nope_head_dim),
        int(qk_rope_head_dim),
        int(kv_lora_rank),
        float(mla_norm_eps),
        int(idx_n_heads),
        int(idx_head_dim),
        float(idx_k_norm_eps),
        float(idx_weights_scale),
    )


def glm5_invariant_bf16_attn_prep_shared(
    hidden_states: torch.Tensor,
    positions: torch.Tensor,
    cos_sin_cache: torch.Tensor,
    q_a_w: torch.Tensor,
    q_a_ln_w: torch.Tensor,
    q_b_w: torch.Tensor,
    kv_a_w: torch.Tensor,
    kv_a_ln_w: torch.Tensor,
    w_uk: torch.Tensor,
    *,
    num_local_heads: int,
    qk_nope_head_dim: int,
    qk_rope_head_dim: int,
    kv_lora_rank: int,
    mla_norm_eps: float,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    return torch.ops.vllm.glm5_invariant_bf16_attn_prep_shared(
        hidden_states,
        positions,
        cos_sin_cache,
        q_a_w,
        q_a_ln_w,
        q_b_w,
        kv_a_w,
        kv_a_ln_w,
        w_uk,
        int(num_local_heads),
        int(qk_nope_head_dim),
        int(qk_rope_head_dim),
        int(kv_lora_rank),
        float(mla_norm_eps),
    )


def glm5_invariant_indexer(
    q: torch.Tensor,
    k: torch.Tensor,
    weights_fp32: torch.Tensor,
    top_k: int,
    layer_name: LayerNameType,
) -> torch.Tensor:
    topk_out = torch.empty(
        (q.shape[0], int(top_k)),
        dtype=torch.int32,
        device=q.device,
    )
    torch.ops.vllm.glm5_invariant_indexer(q, k, weights_fp32, topk_out, layer_name)
    return topk_out


def glm5_invariant_sparse_mla(
    q_nope: torch.Tensor,
    q_pe: torch.Tensor,
    c_kv: torch.Tensor,
    k_pe: torch.Tensor,
    topk_indices: torch.Tensor,
    layer_name: LayerNameType,
) -> torch.Tensor:
    output = torch.empty_like(q_nope)
    torch.ops.vllm.glm5_invariant_sparse_mla(
        q_nope, q_pe, c_kv, k_pe, topk_indices, output, layer_name
    )
    return output


__all__ = [
    "glm5_invariant_add_rms_norm",
    "glm5_invariant_bf16_attn_prep_full",
    "glm5_invariant_bf16_attn_prep_shared",
    "glm5_invariant_bf16_complete_moe",
    "glm5_invariant_bf16_complete_moe_parts",
    "glm5_invariant_bf16_linear",
    "glm5_invariant_fp8_attn_prep_full",
    "glm5_invariant_fp8_attn_prep_shared",
    "glm5_invariant_fp8_complete_moe",
    "glm5_invariant_fp8_complete_moe_parts",
    "glm5_invariant_fp8_linear",
    "glm5_invariant_fp8_swiglu_mlp",
    "glm5_invariant_indexer",
    "glm5_invariant_mla_project_v",
    "glm5_invariant_rms_norm",
    "glm5_invariant_silu_mul",
    "glm5_invariant_sparse_mla",
    "glm5_invariant_tp_all_reduce",
]
