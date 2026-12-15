# Copyright (c) 2026 ByteDance Ltd. and/or its affiliates
# SPDX-License-Identifier: MIT

"""Compile-visible vLLM boundaries for Qwen3.5 invariant arithmetic.

The device programs are already qualified shared kernels.  These operators
keep them opaque to Inductor while leaving the residual/model graph available
for fusion and CUDA-Graph capture.  Engine-owned attention and GDN state stay
behind the same layer-name indirection used by upstream vLLM custom ops.
"""

from __future__ import annotations

import torch

from vllm.forward_context import get_forward_context
from vllm.utils.torch_utils import LayerNameType, _resolve_layer_name
from vllm.utils.torch_utils import direct_register_custom_op


def qwen35_invariant_linear_impl(
    hidden_states: torch.Tensor,
    weight: torch.Tensor,
) -> torch.Tensor:
    from invariant_kernel.kernels.qwen35.linear import (
        qwen35_bf16_linear_forward,
    )

    return qwen35_bf16_linear_forward(hidden_states, weight)


def qwen35_invariant_linear_fake(
    hidden_states: torch.Tensor,
    weight: torch.Tensor,
) -> torch.Tensor:
    return hidden_states.new_empty((hidden_states.shape[0], weight.shape[0]))


def qwen35_invariant_fp8_linear_impl(
    hidden_states: torch.Tensor,
    w_fp8: torch.Tensor,
    w_scale: torch.Tensor,
    use_ue8m0: bool,
) -> torch.Tensor:
    from invariant_kernel.kernels.common.fp8.linear import (
        sm100_fp8_linear_forward,
    )

    return sm100_fp8_linear_forward(
        hidden_states,
        w_fp8,
        w_scale,
        use_ue8m0=bool(use_ue8m0),
    )


def qwen35_invariant_fp8_linear_fake(
    hidden_states: torch.Tensor,
    w_fp8: torch.Tensor,
    w_scale: torch.Tensor,
    use_ue8m0: bool,
) -> torch.Tensor:
    del w_scale, use_ue8m0
    return hidden_states.new_empty(
        (hidden_states.shape[0], w_fp8.shape[0]), dtype=torch.bfloat16
    )


def qwen35_invariant_norm_impl(
    hidden_states: torch.Tensor,
    weight: torch.Tensor,
    eps: float,
) -> torch.Tensor:
    from invariant_kernel.kernels.qwen35.norm_rope import (
        qwen35_zero_centered_rms_norm_forward,
    )

    return qwen35_zero_centered_rms_norm_forward(hidden_states, weight, eps)


def qwen35_invariant_norm_fake(
    hidden_states: torch.Tensor,
    weight: torch.Tensor,
    eps: float,
) -> torch.Tensor:
    del weight, eps
    return torch.empty_like(hidden_states)


def qwen35_invariant_add_norm_impl(
    hidden_states: torch.Tensor,
    residual: torch.Tensor,
    weight: torch.Tensor,
    eps: float,
) -> tuple[torch.Tensor, torch.Tensor]:
    from invariant_kernel.kernels.qwen35.norm_rope import (
        qwen35_fused_add_zero_centered_rms_norm_forward,
    )

    return qwen35_fused_add_zero_centered_rms_norm_forward(
        hidden_states, residual, weight, eps
    )


def qwen35_invariant_add_norm_fake(
    hidden_states: torch.Tensor,
    residual: torch.Tensor,
    weight: torch.Tensor,
    eps: float,
) -> tuple[torch.Tensor, torch.Tensor]:
    del residual, weight, eps
    return torch.empty_like(hidden_states), torch.empty_like(hidden_states)


def qwen35_invariant_moe_add_norm_impl(
    hidden_states: torch.Tensor,
    shared: torch.Tensor,
    residual: torch.Tensor,
    weight: torch.Tensor,
    eps: float,
) -> tuple[torch.Tensor, torch.Tensor]:
    from invariant_kernel.kernels.qwen35.norm_rope import (
        qwen35_fused_add_zero_centered_rms_norm_forward,
    )
    return qwen35_fused_add_zero_centered_rms_norm_forward(
        hidden_states, residual, weight, eps, extra=shared,
    )


def qwen35_invariant_moe_add_norm_fake(
    hidden_states: torch.Tensor,
    shared: torch.Tensor,
    residual: torch.Tensor,
    weight: torch.Tensor,
    eps: float,
) -> tuple[torch.Tensor, torch.Tensor]:
    return torch.empty_like(hidden_states), torch.empty_like(hidden_states)


def qwen35_invariant_gated_norm_impl(
    hidden_states: torch.Tensor,
    gate: torch.Tensor,
    weight: torch.Tensor,
    eps: float,
) -> torch.Tensor:
    from invariant_kernel.kernels.qwen35.norm_rope import (
        qwen35_gdn_gated_rms_norm_forward,
    )

    return qwen35_gdn_gated_rms_norm_forward(hidden_states, gate, weight, eps)


def qwen35_invariant_gated_norm_fake(
    hidden_states: torch.Tensor,
    gate: torch.Tensor,
    weight: torch.Tensor,
    eps: float,
) -> torch.Tensor:
    del gate, weight, eps
    return torch.empty_like(hidden_states)


def qwen35_invariant_rope_impl(
    query: torch.Tensor,
    key: torch.Tensor,
    cos: torch.Tensor,
    sin: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor]:
    from invariant_kernel.kernels.qwen35.norm_rope import (
        qwen35_text_rope_forward,
    )

    return qwen35_text_rope_forward(query, key, cos, sin)


def qwen35_invariant_rope_fake(
    query: torch.Tensor,
    key: torch.Tensor,
    cos: torch.Tensor,
    sin: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor]:
    del cos, sin
    return torch.empty_like(query), torch.empty_like(key)


def qwen35_invariant_cached_rope_impl(query: torch.Tensor, key: torch.Tensor,
                                    gate: torch.Tensor, positions: torch.Tensor,
                                    table: torch.Tensor, axes: torch.Tensor,
                                    columns: torch.Tensor
                                    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    from invariant_kernel.kernels.qwen35.norm_rope import qwen35_cached_rope_forward
    return qwen35_cached_rope_forward(query, key, gate, positions, table, axes, columns)


def qwen35_invariant_cached_rope_fake(query: torch.Tensor, key: torch.Tensor,
                                    gate: torch.Tensor, positions: torch.Tensor,
                                    table: torch.Tensor, axes: torch.Tensor,
                                    columns: torch.Tensor
                                    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    return tuple(torch.empty(t.shape, dtype=t.dtype, device=t.device) for t in (query, key, gate))


def qwen35_invariant_positioned_rope_impl(
    query: torch.Tensor,
    key: torch.Tensor,
    positions: torch.Tensor,
    inv_freq: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Preserve the eager FP32 frequency/trigonometric route under Inductor."""
    from invariant_kernel.kernels.qwen35.norm_rope import (
        qwen35_text_rope_forward,
    )

    positions = positions.to(device=inv_freq.device, dtype=torch.float32)
    if positions.ndim == 1:
        frequencies = torch.outer(positions, inv_freq.float())
    elif positions.ndim == 2 and positions.shape[0] == 3:
        all_frequencies = positions[:, :, None] * inv_freq.float()[None, None, :]
        # Official Qwen3.5 interleaved MRoPE sections are [11, 11, 10]:
        # T,H,W repeat across the 32 frequency lanes, ending in T,H.
        lane_source = torch.arange(
            inv_freq.numel(), device=inv_freq.device, dtype=torch.long
        ).remainder(3)
        frequencies = all_frequencies.permute(1, 2, 0).gather(
            2,
            lane_source.view(1, -1, 1).expand(positions.shape[1], -1, 1),
        ).squeeze(-1)
    else:
        raise RuntimeError(
            "Qwen3.5 positioned RoPE expects [tokens] or MRoPE [3,tokens] positions"
        )
    embedding = torch.cat((frequencies, frequencies), dim=-1)
    cos = embedding.cos().to(query.dtype)
    sin = embedding.sin().to(query.dtype)
    return qwen35_text_rope_forward(query, key, cos, sin)


def qwen35_invariant_positioned_rope_fake(
    query: torch.Tensor,
    key: torch.Tensor,
    positions: torch.Tensor,
    inv_freq: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor]:
    del positions, inv_freq
    return torch.empty_like(query), torch.empty_like(key)


def qwen35_invariant_moe_parts_impl(
    hidden_states: torch.Tensor,
    router_weight: torch.Tensor,
    expert_gate_up_weight: torch.Tensor,
    expert_down_weight: torch.Tensor,
    shared_gate_weight: torch.Tensor,
    shared_up_weight: torch.Tensor,
    shared_down_weight: torch.Tensor,
    shared_scalar_gate_weight: torch.Tensor,
    max_tokens: int,
) -> tuple[torch.Tensor, torch.Tensor]:
    from invariant_kernel.kernels.qwen35.moe_cute import (
        qwen35_canonical_moe_parts,
    )
    from invariant_kernel.integrations.vllm.moe_streams import (
        qwen35_shared_expert_stream,
    )

    routed, shared, _, _, _ = qwen35_canonical_moe_parts(
        hidden_states,
        router_weight,
        expert_gate_up_weight,
        expert_down_weight,
        shared_gate_weight,
        shared_up_weight,
        shared_down_weight,
        shared_scalar_gate_weight,
        max_tokens=max_tokens,
        shared_expert_stream=qwen35_shared_expert_stream(hidden_states),
    )
    return routed, shared


def qwen35_invariant_complete_moe_impl(
    hidden_states: torch.Tensor,
    router_weight: torch.Tensor,
    expert_gate_up_weight: torch.Tensor,
    expert_down_weight: torch.Tensor,
    shared_gate_weight: torch.Tensor,
    shared_up_weight: torch.Tensor,
    shared_down_weight: torch.Tensor,
    shared_scalar_gate_weight: torch.Tensor,
    max_tokens: int,
) -> torch.Tensor:
    from invariant_kernel.kernels.qwen35.moe import (
        qwen35_complete_moe_forward,
    )
    from invariant_kernel.integrations.vllm.moe_streams import (
        qwen35_shared_expert_stream,
    )

    output, _, _, _ = qwen35_complete_moe_forward(
        hidden_states,
        router_weight,
        expert_gate_up_weight,
        expert_down_weight,
        shared_gate_weight,
        shared_up_weight,
        shared_down_weight,
        shared_scalar_gate_weight,
        max_tokens=max_tokens,
        shared_expert_stream=qwen35_shared_expert_stream(hidden_states),
    )
    return output


def qwen35_invariant_moe_parts_fake(
    hidden_states: torch.Tensor,
    router_weight: torch.Tensor,
    expert_gate_up_weight: torch.Tensor,
    expert_down_weight: torch.Tensor,
    shared_gate_weight: torch.Tensor,
    shared_up_weight: torch.Tensor,
    shared_down_weight: torch.Tensor,
    shared_scalar_gate_weight: torch.Tensor,
    max_tokens: int,
) -> tuple[torch.Tensor, torch.Tensor]:
    return torch.empty_like(hidden_states), torch.empty_like(hidden_states)


def qwen35_invariant_fp8_moe_parts_packed_impl(
    hidden_states: torch.Tensor,
    router_weight: torch.Tensor,
    expert_w13_fp8: torch.Tensor,
    expert_w13_scale: torch.Tensor,
    expert_w2_fp8: torch.Tensor,
    expert_w2_scale: torch.Tensor,
    shared_gate_up_fp8: torch.Tensor,
    shared_gate_up_scale: torch.Tensor,
    shared_down_fp8: torch.Tensor,
    shared_down_scale: torch.Tensor,
    shared_scalar_gate_weight: torch.Tensor,
    use_ue8m0: bool,
) -> tuple[torch.Tensor, torch.Tensor]:
    from invariant_kernel.integrations.vllm.moe_streams import (
        qwen35_shared_expert_stream,
    )
    from invariant_kernel.kernels.qwen35.moe_fp8 import (
        qwen35_fp8_complete_moe_parts,
    )

    routed, shared, _ = qwen35_fp8_complete_moe_parts(
        hidden_states,
        router_weight,
        expert_w13_fp8,
        expert_w13_scale,
        expert_w2_fp8,
        expert_w2_scale,
        None,
        None,
        None,
        None,
        shared_down_fp8,
        shared_down_scale,
        shared_scalar_gate_weight,
        use_ue8m0=bool(use_ue8m0),
        shared_expert_stream=qwen35_shared_expert_stream(hidden_states),
        shared_gate_up_fp8=shared_gate_up_fp8,
        shared_gate_up_scale=shared_gate_up_scale,
    )
    return routed, shared


def qwen35_invariant_fp8_moe_parts_packed_fake(
    hidden_states: torch.Tensor,
    router_weight: torch.Tensor,
    expert_w13_fp8: torch.Tensor,
    expert_w13_scale: torch.Tensor,
    expert_w2_fp8: torch.Tensor,
    expert_w2_scale: torch.Tensor,
    shared_gate_up_fp8: torch.Tensor,
    shared_gate_up_scale: torch.Tensor,
    shared_down_fp8: torch.Tensor,
    shared_down_scale: torch.Tensor,
    shared_scalar_gate_weight: torch.Tensor,
    use_ue8m0: bool,
) -> tuple[torch.Tensor, torch.Tensor]:
    del (
        router_weight,
        expert_w13_fp8,
        expert_w13_scale,
        expert_w2_fp8,
        expert_w2_scale,
        shared_gate_up_fp8,
        shared_gate_up_scale,
        shared_down_fp8,
        shared_down_scale,
        shared_scalar_gate_weight,
        use_ue8m0,
    )
    return torch.empty_like(hidden_states), torch.empty_like(hidden_states)

def qwen35_invariant_complete_moe_fake(
    hidden_states: torch.Tensor,
    router_weight: torch.Tensor,
    expert_gate_up_weight: torch.Tensor,
    expert_down_weight: torch.Tensor,
    shared_gate_weight: torch.Tensor,
    shared_up_weight: torch.Tensor,
    shared_down_weight: torch.Tensor,
    shared_scalar_gate_weight: torch.Tensor,
    max_tokens: int,
) -> torch.Tensor:
    del (
        router_weight,
        expert_gate_up_weight,
        expert_down_weight,
        shared_gate_weight,
        shared_up_weight,
        shared_down_weight,
        shared_scalar_gate_weight,
        max_tokens,
    )
    return torch.empty_like(hidden_states)


def qwen35_gated_attention_core_impl(
    query: torch.Tensor,
    key: torch.Tensor,
    value: torch.Tensor,
    gate: torch.Tensor,
    output: torch.Tensor,
    layer_name: LayerNameType,
) -> None:
    """Use native cache/output ownership with an explicit contiguous gate input.

    The preceding RoPE region materializes gate in its final layout. Keeping
    gate and output explicit lets piecewise execution and full Graph capture
    consume current storage without a second persistent gate allocation.
    """
    encoded_layer_name = layer_name
    layer_name = _resolve_layer_name(encoded_layer_name)
    layer = get_forward_context().no_compile_layers[layer_name]
    if not gate.is_contiguous():
        raise ValueError("Qwen3.5 attention requires the prepared contiguous gate")
    layer._qwen35_gate = gate

    query = query.view(-1, layer.num_heads, layer.head_size)
    key = key.view(-1, layer.num_kv_heads, layer.head_size)
    value = value.view(-1, layer.num_kv_heads, layer.head_size_v)
    output_view = output.view(-1, layer.num_heads, layer.head_size_v)
    kv_cache_dummy_dep = None
    if (
        not layer.attn_backend.forward_includes_kv_cache_update
        and layer.kv_sharing_target_layer_name is None
    ):
        kv_cache_dummy_dep = torch.ops.vllm.unified_kv_cache_update(
            key, value, encoded_layer_name
        )
    torch.ops.vllm.unified_attention_with_output(
        query,
        key,
        value,
        output_view,
        encoded_layer_name,
        kv_cache_dummy_dep=kv_cache_dummy_dep,
    )


def qwen35_gated_attention_core_fake(
    query: torch.Tensor,
    key: torch.Tensor,
    value: torch.Tensor,
    gate: torch.Tensor,
    output: torch.Tensor,
    layer_name: LayerNameType,
) -> None:
    del query, key, value, gate, output, layer_name
    return None


direct_register_custom_op(
    op_name="qwen35_invariant_moe_parts",
    op_func=qwen35_invariant_moe_parts_impl,
    fake_impl=qwen35_invariant_moe_parts_fake,
    mutates_args=[],
)
direct_register_custom_op(
    op_name="qwen35_invariant_moe_add_norm",
    op_func=qwen35_invariant_moe_add_norm_impl,
    fake_impl=qwen35_invariant_moe_add_norm_fake,
    mutates_args=[],
)
direct_register_custom_op(
    op_name="qwen35_invariant_linear",
    op_func=qwen35_invariant_linear_impl,
    fake_impl=qwen35_invariant_linear_fake,
)

direct_register_custom_op(
    op_name="qwen35_invariant_norm",
    op_func=qwen35_invariant_norm_impl,
    fake_impl=qwen35_invariant_norm_fake,
)

direct_register_custom_op(
    op_name="qwen35_invariant_add_norm",
    op_func=qwen35_invariant_add_norm_impl,
    fake_impl=qwen35_invariant_add_norm_fake,
)

direct_register_custom_op(
    op_name="qwen35_invariant_gated_norm",
    op_func=qwen35_invariant_gated_norm_impl,
    fake_impl=qwen35_invariant_gated_norm_fake,
)

direct_register_custom_op(
    op_name="qwen35_invariant_rope",
    op_func=qwen35_invariant_rope_impl,
    fake_impl=qwen35_invariant_rope_fake,
)

direct_register_custom_op(
    op_name="qwen35_invariant_cached_rope",
    op_func=qwen35_invariant_cached_rope_impl,
    fake_impl=qwen35_invariant_cached_rope_fake,
)

direct_register_custom_op(
    op_name="qwen35_invariant_positioned_rope",
    op_func=qwen35_invariant_positioned_rope_impl,
    fake_impl=qwen35_invariant_positioned_rope_fake,
)

direct_register_custom_op(
    op_name="qwen35_invariant_complete_moe",
    op_func=qwen35_invariant_complete_moe_impl,
    fake_impl=qwen35_invariant_complete_moe_fake,
)

direct_register_custom_op(
    op_name="qwen35_invariant_fp8_linear",
    op_func=qwen35_invariant_fp8_linear_impl,
    fake_impl=qwen35_invariant_fp8_linear_fake,
)

direct_register_custom_op(
    op_name="qwen35_invariant_fp8_moe_parts_packed",
    op_func=qwen35_invariant_fp8_moe_parts_packed_impl,
    fake_impl=qwen35_invariant_fp8_moe_parts_packed_fake,
    mutates_args=[],
)

direct_register_custom_op(
    op_name="qwen35_gated_attention_core",
    op_func=qwen35_gated_attention_core_impl,
    mutates_args=["output"],
    fake_impl=qwen35_gated_attention_core_fake,
)

def qwen35_invariant_linear(
    hidden_states: torch.Tensor,
    weight: torch.Tensor,
) -> torch.Tensor:
    return torch.ops.vllm.qwen35_invariant_linear(hidden_states, weight)


def qwen35_invariant_fp8_linear(
    hidden_states: torch.Tensor,
    w_fp8: torch.Tensor,
    w_scale: torch.Tensor,
    use_ue8m0: bool = True,
) -> torch.Tensor:
    return torch.ops.vllm.qwen35_invariant_fp8_linear(
        hidden_states, w_fp8, w_scale, bool(use_ue8m0)
    )


def qwen35_invariant_norm(
    hidden_states: torch.Tensor,
    weight: torch.Tensor,
    eps: float,
) -> torch.Tensor:
    return torch.ops.vllm.qwen35_invariant_norm(hidden_states, weight, eps)


def qwen35_invariant_add_norm(
    hidden_states: torch.Tensor,
    residual: torch.Tensor,
    weight: torch.Tensor,
    eps: float,
) -> tuple[torch.Tensor, torch.Tensor]:
    return torch.ops.vllm.qwen35_invariant_add_norm(
        hidden_states, residual, weight, eps
    )


def qwen35_invariant_gated_norm(
    hidden_states: torch.Tensor,
    gate: torch.Tensor,
    weight: torch.Tensor,
    eps: float,
) -> torch.Tensor:
    return torch.ops.vllm.qwen35_invariant_gated_norm(
        hidden_states, gate, weight, eps
    )


def qwen35_invariant_cached_rope(query, key, gate, positions, table, axes, columns):
    return torch.ops.vllm.qwen35_invariant_cached_rope(
        query, key, gate, positions, table, axes, columns
    )


def qwen35_invariant_complete_moe(
    hidden_states: torch.Tensor,
    router_weight: torch.Tensor,
    expert_gate_up_weight: torch.Tensor,
    expert_down_weight: torch.Tensor,
    shared_gate_weight: torch.Tensor,
    shared_up_weight: torch.Tensor,
    shared_down_weight: torch.Tensor,
    shared_scalar_gate_weight: torch.Tensor,
    max_tokens: int,
) -> torch.Tensor:
    routed, shared = torch.ops.vllm.qwen35_invariant_moe_parts(
        hidden_states,
        router_weight,
        expert_gate_up_weight,
        expert_down_weight,
        shared_gate_weight,
        shared_up_weight,
        shared_down_weight,
        shared_scalar_gate_weight,
        max_tokens,
    )
    return routed + shared


def qwen35_invariant_fp8_complete_moe_packed(
    hidden_states: torch.Tensor,
    router_weight: torch.Tensor,
    expert_w13_fp8: torch.Tensor,
    expert_w13_scale: torch.Tensor,
    expert_w2_fp8: torch.Tensor,
    expert_w2_scale: torch.Tensor,
    shared_gate_up_fp8: torch.Tensor,
    shared_gate_up_scale: torch.Tensor,
    shared_down_fp8: torch.Tensor,
    shared_down_scale: torch.Tensor,
    shared_scalar_gate_weight: torch.Tensor,
    use_ue8m0: bool = True,
) -> torch.Tensor:
    routed, shared = torch.ops.vllm.qwen35_invariant_fp8_moe_parts_packed(
        hidden_states,
        router_weight,
        expert_w13_fp8,
        expert_w13_scale,
        expert_w2_fp8,
        expert_w2_scale,
        shared_gate_up_fp8,
        shared_gate_up_scale,
        shared_down_fp8,
        shared_down_scale,
        shared_scalar_gate_weight,
        bool(use_ue8m0),
    )
    return routed + shared


def qwen35_gated_attention_core(
    query: torch.Tensor,
    key: torch.Tensor,
    value: torch.Tensor,
    gate: torch.Tensor,
    layer_name: LayerNameType,
) -> torch.Tensor:
    output = torch.empty(
        (query.shape[0], query.shape[1] * value.shape[2]),
        dtype=query.dtype,
        device=query.device,
    )
    torch.ops.vllm.qwen35_gated_attention_core(
        query, key, value, gate, output, layer_name
    )
    return output


__all__ = [
    "qwen35_gated_attention_core",
    "qwen35_invariant_add_norm",
    "qwen35_invariant_complete_moe",
    "qwen35_invariant_gated_norm",
    "qwen35_invariant_linear",
    "qwen35_invariant_norm",
]
