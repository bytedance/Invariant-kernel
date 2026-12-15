# Copyright contributors to the vLLM project
# Copyright (c) 2026 ByteDance Ltd. and/or its affiliates
# SPDX-License-Identifier: Apache-2.0
#
# This file has been modified by ByteDance Ltd. and/or its affiliates on 2026-09-21.
#
# Original file was released under the Apache License 2.0, with the full
# license text available at https://www.apache.org/licenses/LICENSE-2.0.
#
# This modified file is released under the same license.

# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Invariant linear candidates for Gemma 4 26B-A4B on B200."""

from __future__ import annotations
from invariant_kernel.kernels.common.arch import is_sm100

import torch
import torch.nn.functional as F

from vllm.model_executor.layers.vocab_parallel_embedding import (
    UnquantizedEmbeddingMethod,
)
from vllm.model_executor.layers.fused_moe.moe_align_block_size import (
    moe_align_block_size,
)
from vllm.utils.torch_utils import direct_register_custom_op

# The tied head and the dense down projection used to call
# ``torch.nn.functional.linear``. cuBLAS chooses its kernel by shape, batch
# height included, and that choice is not a contract this repository controls,
# so both now run the shared DeepGEMM provider like every other linear.
_CONTROLLED_OUTPUT_SHAPES = {
    (2112, 2816): "dense_down",
    (2816, 262144): "tied_lm_head",
}
_route_stats: dict[str, int] = {}
_CACHED_DEEPGEMM_LINEAR_FWD = None
_CACHED_LINEAR_CANDIDATE_FN = None
_CACHED_ROUTER_FWD = None
_CACHED_COMPLETE_MOE_FWD = None
_CACHED_ROUTING_FWD = None
_CACHED_POST_ATTN_FWD = None
_CACHED_MOE_TAIL_FWD = None
_CACHED_RMS_NORM_PAIR = None


def _record_route(key: str) -> None:
    """Keep diagnostic state mutation out of Dynamo/Inductor regions."""
    if torch.compiler.is_compiling():
        return
    _route_stats[key] = _route_stats.get(key, 0) + 1


def _gemma4_native_style_moe_config(m_size: int) -> tuple[int, ...]:
    """Pinned vLLM tile table with a qualified B200 small-M decode schedule."""
    if m_size <= 96:
        return (16, 128, 64, 1, 4, 4)
    if m_size <= 128:
        return (64, 128, 64, 1, 4, 3)
    if m_size <= 512:
        return (64, 128, 64, 1, 8, 3)
    return (128, 128, 64, 1, 8, 3)


def get_gemma4_invariant_linear_stats(*, reset: bool = False) -> dict[str, int]:
    """Return observable eager/capture dispatch counts for integration tests."""
    stats = dict(_route_stats)
    if reset:
        _route_stats.clear()
    return stats


def gemma4_invariant_deepgemm_linear_impl(
    x: torch.Tensor, weight: torch.Tensor
) -> torch.Tensor:
    """Run the shared Gemma 4 BF16 linear candidate without repacking QKV."""
    global _CACHED_DEEPGEMM_LINEAR_FWD, _CACHED_LINEAR_CANDIDATE_FN
    if x.ndim != 2 or weight.ndim != 2:
        raise RuntimeError("Gemma 4 invariant linear requires 2D input and weight")
    if x.dtype is not torch.bfloat16 or weight.dtype is not torch.bfloat16:
        raise RuntimeError("Gemma 4 invariant linear requires BF16 input and weight")
    if not x.is_cuda or not is_sm100(x.device):
        raise RuntimeError("Gemma 4 invariant linear supports only B200/SM100")
    if x.device != weight.device or not x.is_contiguous() or not weight.is_contiguous():
        raise RuntimeError(
            "Gemma 4 invariant linear requires contiguous input and weight "
            "on one device"
        )
    if _CACHED_DEEPGEMM_LINEAR_FWD is None:
        from invariant_kernel.kernels.gemma4.linear import (
            gemma4_26b_a4b_deepgemm_linear_forward,
            gemma4_26b_a4b_linear_candidate_for_shape,
        )

        _CACHED_DEEPGEMM_LINEAR_FWD = gemma4_26b_a4b_deepgemm_linear_forward
        _CACHED_LINEAR_CANDIDATE_FN = gemma4_26b_a4b_linear_candidate_for_shape

    if weight.shape[1] != x.shape[1]:
        raise RuntimeError(
            "Gemma 4 invariant linear input/weight K dimensions must match"
        )
    shape = (x.shape[1], weight.shape[0])
    candidate_id, op_name = _CACHED_LINEAR_CANDIDATE_FN(shape)
    output = _CACHED_DEEPGEMM_LINEAR_FWD(x, weight)
    # The split-QKV candidate has a distinct ID from migrated providers.  This
    # prevents route counters/evidence ingestion from silently attributing new
    # split-shape results to the historical packed-QKV candidate.
    if not torch.compiler.is_compiling():
        key = f"{candidate_id}:{op_name}:m{x.shape[0]}"
        _record_route(key)
    return output


def gemma4_invariant_deepgemm_linear_fake(
    x: torch.Tensor, weight: torch.Tensor
) -> torch.Tensor:
    return x.new_empty((x.shape[0], weight.shape[0]))


def gemma4_invariant_router_linear_impl(
    x: torch.Tensor, weight: torch.Tensor
) -> torch.Tensor:
    """Run Gemma 4's BF16-to-FP32 router projection with fixed split-K."""
    global _CACHED_ROUTER_FWD
    if _CACHED_ROUTER_FWD is None:
        from invariant_kernel.kernels.gemma4.moe.router_projection import (
            gemma4_26b_a4b_router_projection_forward,
        )

        _CACHED_ROUTER_FWD = gemma4_26b_a4b_router_projection_forward

    if x.ndim != 2 or tuple(x.shape[1:]) != (2816,):
        raise RuntimeError(f"unexpected Gemma 4 router input shape: {tuple(x.shape)}")
    if tuple(weight.shape) != (128, 2816):
        raise RuntimeError(
            f"unexpected Gemma 4 router weight shape: {tuple(weight.shape)}"
        )
    if x.dtype is not torch.bfloat16 or weight.dtype is not torch.bfloat16:
        raise RuntimeError("Gemma 4 invariant router requires BF16 input and weight")
    if not x.is_cuda or not is_sm100(x.device):
        raise RuntimeError("Gemma 4 invariant router supports only B200/SM100")
    if x.device != weight.device or not x.is_contiguous() or not weight.is_contiguous():
        raise RuntimeError(
            "Gemma 4 invariant router requires contiguous input and weight "
            "on one device"
        )
    output = _CACHED_ROUTER_FWD(x, weight)
    if not torch.compiler.is_compiling():
        key = f"router_projection:m{x.shape[0]}"
        _record_route(key)
    return output


def gemma4_invariant_router_linear_fake(
    x: torch.Tensor, weight: torch.Tensor
) -> torch.Tensor:
    return x.new_empty((x.shape[0], weight.shape[0]), dtype=torch.float32)


def gemma4_invariant_output_linear_impl(
    x: torch.Tensor, weight: torch.Tensor
) -> torch.Tensor:
    """Run the tied head and dense down projection on the controlled provider."""
    global _CACHED_DEEPGEMM_LINEAR_FWD, _CACHED_LINEAR_CANDIDATE_FN
    if x.ndim != 2 or weight.ndim != 2:
        raise RuntimeError("Gemma 4 invariant native linear requires 2D tensors")
    if x.dtype is not torch.bfloat16 or weight.dtype is not torch.bfloat16:
        raise RuntimeError("Gemma 4 invariant native linear requires BF16 tensors")
    if not x.is_cuda or not is_sm100(x.device):
        raise RuntimeError(
            "Gemma 4 invariant native linear supports only B200/SM100"
        )
    if x.device != weight.device or not x.is_contiguous() or not weight.is_contiguous():
        raise RuntimeError(
            "Gemma 4 invariant native linear requires contiguous input and "
            "weight on one device"
        )
    shape = (x.shape[1], weight.shape[0])
    op_name = _CONTROLLED_OUTPUT_SHAPES.get(shape)
    if op_name is None or weight.shape[1] != x.shape[1]:
        raise RuntimeError(f"unsupported Gemma 4 controlled output shape: {shape}")
    if _CACHED_DEEPGEMM_LINEAR_FWD is None:
        from invariant_kernel.kernels.gemma4.linear import (
            gemma4_26b_a4b_deepgemm_linear_forward,
            gemma4_26b_a4b_linear_candidate_for_shape,
        )

        _CACHED_DEEPGEMM_LINEAR_FWD = gemma4_26b_a4b_deepgemm_linear_forward
        _CACHED_LINEAR_CANDIDATE_FN = gemma4_26b_a4b_linear_candidate_for_shape

    output = _CACHED_DEEPGEMM_LINEAR_FWD(x, weight)
    if not torch.compiler.is_compiling():
        key = f"{op_name}:m{x.shape[0]}"
        _record_route(key)
    return output


def gemma4_invariant_output_linear_fake(
    x: torch.Tensor, weight: torch.Tensor
) -> torch.Tensor:
    return x.new_empty((x.shape[0], weight.shape[0]))


def gemma4_invariant_complete_moe_impl(
    hidden_states: torch.Tensor,
    w13_weight: torch.Tensor,
    w2_weight: torch.Tensor,
    router_logits: torch.Tensor,
    per_expert_scale: torch.Tensor,
) -> torch.Tensor:
    """Compose shared routing and experts into the complete rollout MoE op."""
    global _CACHED_COMPLETE_MOE_FWD, _CACHED_ROUTING_FWD
    if _CACHED_COMPLETE_MOE_FWD is None:
        from invariant_kernel.kernels.gemma4.moe.moe import (
            gemma4_26b_a4b_complete_expert_forward_native_tiled,
        )
        from invariant_kernel.kernels.gemma4.moe.routing import (
            gemma4_26b_a4b_routing_forward,
        )

        _CACHED_COMPLETE_MOE_FWD = gemma4_26b_a4b_complete_expert_forward_native_tiled
        _CACHED_ROUTING_FWD = gemma4_26b_a4b_routing_forward

    topk_weights, topk_ids = _CACHED_ROUTING_FWD(
        router_logits,
        per_expert_scale,
    )
    block_m, block_n, block_k, group_m, num_warps, num_stages = (
        _gemma4_native_style_moe_config(hidden_states.shape[0])
    )
    if topk_ids.numel() * 4 <= 128:
        assignment = (
            None,
            topk_ids.view(-1),
            torch.full(
                (1,),
                topk_ids.numel() * block_m,
                dtype=torch.int32,
                device=topk_ids.device,
            ),
        )
    else:
        assignment = moe_align_block_size(topk_ids, block_m, 128)
    # Native M-indexed tiling owns the padding win.  Preserve the qualified
    # ATen GELU/multiply and sum because vLLM's fused pointwise path has rare
    # large-M BF16 differences and therefore fails the exact model contract.
    output = _CACHED_COMPLETE_MOE_FWD(
        hidden_states,
        w13_weight,
        w2_weight,
        topk_weights,
        topk_ids,
        *assignment,
        block_m=block_m,
        block_n=block_n,
        block_k=block_k,
        group_m=group_m,
        num_warps=num_warps,
        num_stages=num_stages,
    )
    if not torch.compiler.is_compiling():
        key = (
            "complete_moe_native_tiled_exact_pointwise:"
            f"bm{block_m}:bn{block_n}:bk{block_k}:m{hidden_states.shape[0]}"
        )
        _record_route(key)
    return output


def gemma4_invariant_complete_moe_fake(
    hidden_states: torch.Tensor,
    w13_weight: torch.Tensor,
    w2_weight: torch.Tensor,
    router_logits: torch.Tensor,
    per_expert_scale: torch.Tensor,
) -> torch.Tensor:
    del w13_weight, w2_weight, router_logits, per_expert_scale
    return torch.empty_like(hidden_states)


def gemma4_invariant_post_attention_region_impl(
    attention_output: torch.Tensor,
    residual: torch.Tensor,
    post_attention_weight: torch.Tensor,
    dense_weight: torch.Tensor,
    router_scale: torch.Tensor,
    expert_weight: torch.Tensor,
    root_size: torch.Tensor,
    eps: float,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """Exact complete region from attention output to the three FF inputs."""
    global _CACHED_POST_ATTN_FWD
    if _CACHED_POST_ATTN_FWD is None:
        from invariant_kernel.kernels.gemma4.rms_norm import (
            gemma4_26b_a4b_post_attention_region_forward,
        )

        _CACHED_POST_ATTN_FWD = gemma4_26b_a4b_post_attention_region_forward

    outputs = _CACHED_POST_ATTN_FWD(
        attention_output,
        residual,
        post_attention_weight,
        dense_weight,
        router_scale,
        expert_weight,
        root_size,
        eps,
    )
    if not torch.compiler.is_compiling():
        rows = attention_output.numel() // attention_output.shape[-1]
        key = f"post_attention_region:m{rows}"
        _record_route(key)
    return outputs


def gemma4_invariant_post_attention_region_fake(
    attention_output: torch.Tensor,
    residual: torch.Tensor,
    post_attention_weight: torch.Tensor,
    dense_weight: torch.Tensor,
    router_scale: torch.Tensor,
    expert_weight: torch.Tensor,
    root_size: torch.Tensor,
    eps: float,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    del (
        residual,
        post_attention_weight,
        dense_weight,
        router_scale,
        expert_weight,
        root_size,
        eps,
    )
    return tuple(torch.empty_like(attention_output) for _ in range(4))


def gemma4_invariant_moe_tail_impl(
    dense_hidden_states: torch.Tensor,
    dense_weight: torch.Tensor,
    moe_hidden_states: torch.Tensor,
    moe_weight: torch.Tensor,
    final_weight: torch.Tensor,
    residual: torch.Tensor,
    layer_scalar: torch.Tensor,
    dense_eps: float,
    moe_eps: float,
    final_eps: float,
) -> torch.Tensor:
    """Engine-only exact region for the complete Gemma 4 MoE tail."""
    global _CACHED_MOE_TAIL_FWD
    if _CACHED_MOE_TAIL_FWD is None:
        from invariant_kernel.kernels.gemma4.rms_norm import (
            gemma4_26b_a4b_moe_tail_forward,
        )

        _CACHED_MOE_TAIL_FWD = gemma4_26b_a4b_moe_tail_forward

    output = _CACHED_MOE_TAIL_FWD(
        dense_hidden_states,
        dense_weight,
        moe_hidden_states,
        moe_weight,
        final_weight,
        residual,
        layer_scalar,
        dense_eps,
        moe_eps,
        final_eps,
    )
    if not torch.compiler.is_compiling():
        rows = dense_hidden_states.numel() // dense_hidden_states.shape[-1]
        key = f"moe_tail:m{rows}"
        _record_route(key)
    return output


def gemma4_invariant_moe_tail_fake(
    dense_hidden_states: torch.Tensor,
    dense_weight: torch.Tensor,
    moe_hidden_states: torch.Tensor,
    moe_weight: torch.Tensor,
    final_weight: torch.Tensor,
    residual: torch.Tensor,
    layer_scalar: torch.Tensor,
    dense_eps: float,
    moe_eps: float,
    final_eps: float,
) -> torch.Tensor:
    del (
        dense_weight,
        moe_hidden_states,
        moe_weight,
        final_weight,
        residual,
        layer_scalar,
        dense_eps,
        moe_eps,
        final_eps,
    )
    return torch.empty_like(dense_hidden_states)


def gemma4_invariant_rms_norm_impl(
    x: torch.Tensor,
    weight: torch.Tensor | None,
    eps: float,
) -> torch.Tensor:
    """Keep the qualified invariant RMSNorm launch opaque to Inductor.

    vLLM's ``CustomOp`` dispatch is intentionally traceable, which exposes the
    user Triton launch as a higher-order op.  Inductor's post-grad pipeline can
    then rewrite and recompile that launch.  Registering this narrow operator
    boundary preserves the existing device arithmetic while allowing the
    surrounding residual graph to compile normally.
    """
    global _CACHED_RMS_NORM_PAIR
    if _CACHED_RMS_NORM_PAIR is None:
        from invariant_kernel.kernels.gemma4.rms_norm import (
            GEMMA4_26B_RMS_NORM_WIDTHS,
            gemma4_26b_a4b_rms_norm_forward,
        )

        _CACHED_RMS_NORM_PAIR = (GEMMA4_26B_RMS_NORM_WIDTHS, gemma4_26b_a4b_rms_norm_forward)
    widths, rms_norm_fwd = _CACHED_RMS_NORM_PAIR

    if x.shape[-1] in widths:
        output = rms_norm_fwd(x, weight, eps)
    else:
        # The same frontend serves the vision tower (width 1152). Its
        # existing vLLM arithmetic is outside this text-kernel optimization.
        from vllm.model_executor.determinism.batch_invariant import rms_norm_batch_invariant

        output = rms_norm_batch_invariant(x, weight, eps)
    if not isinstance(output, torch.Tensor):
        raise RuntimeError("unfused Gemma 4 RMSNorm must return one Tensor")
    return output


def gemma4_invariant_rms_norm_fake(
    x: torch.Tensor,
    weight: torch.Tensor | None,
    eps: float,
) -> torch.Tensor:
    del weight, eps
    return torch.empty_like(x)


def gemma4_invariant_rope_impl(
    query: torch.Tensor,
    key: torch.Tensor,
    positions: torch.Tensor,
    cos_sin_cache: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Keep the qualified Gemma 4 RoPE launch opaque to Inductor."""
    # Select by current physical Q/K work, never the KV-cache context length.
    # The coarse tile has a launch-cost regression at small M; both official
    # head layouts show a stable eager and graph benefit from M=4096 upward.
    if (query.ndim == key.ndim == 3 and query.shape[0] >= 4096
            and (query.shape[1], key.shape[1], query.shape[2])
            in ((16, 8, 256), (16, 2, 512))):
        from invariant_kernel.kernels.gemma4.rope.cached_pair import (
            gemma4_rope_cached_pair,
        )

        return gemma4_rope_cached_pair(query, key, positions, cos_sin_cache)
    from invariant_kernel.kernels.gemma4.rope.rope import gemma4_rope_forward

    return gemma4_rope_forward(query, key, positions, cos_sin_cache)


def gemma4_invariant_rope_fake(
    query: torch.Tensor,
    key: torch.Tensor,
    positions: torch.Tensor,
    cos_sin_cache: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor]:
    del positions, cos_sin_cache
    return torch.empty_like(query), torch.empty_like(key)


direct_register_custom_op(
    op_name="gemma4_invariant_deepgemm_linear",
    op_func=gemma4_invariant_deepgemm_linear_impl,
    fake_impl=gemma4_invariant_deepgemm_linear_fake,
)

direct_register_custom_op(
    op_name="gemma4_invariant_output_linear",
    op_func=gemma4_invariant_output_linear_impl,
    fake_impl=gemma4_invariant_output_linear_fake,
)

direct_register_custom_op(
    op_name="gemma4_invariant_router_linear",
    op_func=gemma4_invariant_router_linear_impl,
    fake_impl=gemma4_invariant_router_linear_fake,
)

direct_register_custom_op(
    op_name="gemma4_invariant_complete_moe",
    op_func=gemma4_invariant_complete_moe_impl,
    fake_impl=gemma4_invariant_complete_moe_fake,
)

direct_register_custom_op(
    op_name="gemma4_invariant_post_attention_region",
    op_func=gemma4_invariant_post_attention_region_impl,
    fake_impl=gemma4_invariant_post_attention_region_fake,
)

direct_register_custom_op(
    op_name="gemma4_invariant_moe_tail",
    op_func=gemma4_invariant_moe_tail_impl,
    fake_impl=gemma4_invariant_moe_tail_fake,
)

direct_register_custom_op(
    op_name="gemma4_invariant_rms_norm",
    op_func=gemma4_invariant_rms_norm_impl,
    fake_impl=gemma4_invariant_rms_norm_fake,
)

direct_register_custom_op(
    op_name="gemma4_invariant_rope",
    op_func=gemma4_invariant_rope_impl,
    fake_impl=gemma4_invariant_rope_fake,
)


def gemma4_invariant_deepgemm_linear(
    x: torch.Tensor, weight: torch.Tensor
) -> torch.Tensor:
    """Call the compile-visible Gemma 4 invariant DeepGEMM custom op."""
    return torch.ops.vllm.gemma4_invariant_deepgemm_linear(x, weight)


def gemma4_invariant_router_linear(
    x: torch.Tensor, weight: torch.Tensor
) -> torch.Tensor:
    """Call the compile-visible invariant Gemma 4 router projection."""
    return torch.ops.vllm.gemma4_invariant_router_linear(x, weight)


def gemma4_invariant_output_linear(
    x: torch.Tensor, weight: torch.Tensor
) -> torch.Tensor:
    """Call the compile-visible controlled Gemma 4 output linear."""
    return torch.ops.vllm.gemma4_invariant_output_linear(x, weight)


def gemma4_invariant_complete_moe(
    hidden_states: torch.Tensor,
    w13_weight: torch.Tensor,
    w2_weight: torch.Tensor,
    router_logits: torch.Tensor,
    per_expert_scale: torch.Tensor,
) -> torch.Tensor:
    """Call the compile-visible shared Gemma 4 complete-MoE operator."""
    return torch.ops.vllm.gemma4_invariant_complete_moe(
        hidden_states,
        w13_weight,
        w2_weight,
        router_logits,
        per_expert_scale,
    )


def gemma4_invariant_post_attention_region(
    attention_output: torch.Tensor,
    residual: torch.Tensor,
    post_attention_weight: torch.Tensor,
    dense_weight: torch.Tensor,
    router_scale: torch.Tensor,
    expert_weight: torch.Tensor,
    root_size: torch.Tensor,
    eps: float,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """Call the compile-visible exact post-attention complete region."""
    return torch.ops.vllm.gemma4_invariant_post_attention_region(
        attention_output,
        residual,
        post_attention_weight,
        dense_weight,
        router_scale,
        expert_weight,
        root_size,
        eps,
    )


def gemma4_invariant_moe_tail(
    dense_hidden_states: torch.Tensor,
    dense_weight: torch.Tensor,
    moe_hidden_states: torch.Tensor,
    moe_weight: torch.Tensor,
    final_weight: torch.Tensor,
    residual: torch.Tensor,
    layer_scalar: torch.Tensor,
    dense_eps: float,
    moe_eps: float,
    final_eps: float,
) -> torch.Tensor:
    """Call the compile-visible inference-only exact MoE-tail region."""
    return torch.ops.vllm.gemma4_invariant_moe_tail(
        dense_hidden_states,
        dense_weight,
        moe_hidden_states,
        moe_weight,
        final_weight,
        residual,
        layer_scalar,
        dense_eps,
        moe_eps,
        final_eps,
    )


def gemma4_invariant_rms_norm(
    x: torch.Tensor,
    weight: torch.Tensor | None,
    eps: float,
) -> torch.Tensor:
    """Call invariant RMSNorm through a compile-visible operator boundary."""
    return torch.ops.vllm.gemma4_invariant_rms_norm(x, weight, eps)


def gemma4_invariant_rope(
    query: torch.Tensor,
    key: torch.Tensor,
    positions: torch.Tensor,
    cos_sin_cache: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Call invariant RoPE through a compile-visible operator boundary."""
    return torch.ops.vllm.gemma4_invariant_rope(
        query,
        key,
        positions,
        cos_sin_cache,
    )


class Gemma4InvariantLMHeadMethod(UnquantizedEmbeddingMethod):
    """Route the tied Gemma 4 LM head to its migrated native callable."""

    def apply(
        self,
        layer: torch.nn.Module,
        x: torch.Tensor,
        bias: torch.Tensor | None = None,
    ) -> torch.Tensor:
        if bias is not None:
            raise RuntimeError("Gemma 4 invariant tied LM head does not use bias")
        return gemma4_invariant_output_linear(x, layer.weight)


__all__ = [
    "Gemma4InvariantLMHeadMethod",
    "gemma4_invariant_complete_moe",
    "gemma4_invariant_deepgemm_linear",
    "gemma4_invariant_moe_tail",
    "gemma4_invariant_output_linear",
    "gemma4_invariant_post_attention_region",
    "gemma4_invariant_rms_norm",
    "gemma4_invariant_rope",
    "gemma4_invariant_router_linear",
    "get_gemma4_invariant_linear_stats",
]
