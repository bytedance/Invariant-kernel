# Copyright (c) 2026 ByteDance Ltd. and/or its affiliates
# SPDX-License-Identifier: MIT

"""Tier-2 SM100 0-ULP model-specialized primitives for GLM-5.3 (Lightning Indexer, RoPE, NoAux-TC)."""

from __future__ import annotations

import torch

from invariant_kernel.kernels.common.arch import is_sm100
from invariant_kernel.kernels.glm5.indexer import (
    GLM5_INDEXER_DEFAULT_TOPK,
    glm5_indexer_scores_and_topk_contiguous,
    glm5_indexer_topk_paged,
)
from invariant_kernel.kernels.glm5.router_rope import (
    GLM5_MAX_POSITION_EMBEDDINGS,
    GLM5_N_GROUP,
    GLM5_ROPE_DIM,
    GLM5_ROPE_THETA,
    GLM5_ROUTED_SCALING_FACTOR,
    GLM5_TOP_K,
    GLM5_TOPK_GROUP,
    glm5_build_rope_cos_sin_cache,
    glm5_interleaved_rope,
    glm5_noaux_tc_routing,
    glm5_topk_router,
)
from invariant_kernel.ops._validation import _require_sm100_cuda


def lightning_indexer_topk_contiguous(
    q: torch.Tensor,
    k: torch.Tensor,
    weights_fp32: torch.Tensor,
    *,
    top_k: int = GLM5_INDEXER_DEFAULT_TOPK,
    sm_scale: float | None = None,
    cu_seqlens_q: torch.Tensor | None = None,
    cu_seqlens_k: torch.Tensor | None = None,
    q_positions: torch.Tensor | None = None,
    return_scores: bool = False,
) -> torch.Tensor | tuple[torch.Tensor, torch.Tensor]:
    """SM100 DSA Lightning Indexer (`H_idx=32, D_idx=128`) FP32 IndexShare + canonical Top-K.

    Computes ``sum_{h=0..31} weights_fp32[t, h] * ReLU(q[t, h] @ k[s].T * sm_scale)`` in fixed
    FP32 head order and selects canonical ``(score desc, index asc)`` Top-K indices (`-1` for
    causal/unpopulated slots), matching :func:`lightning_indexer_topk_paged` at `0-ULP`.
    Forward-only discrete index selector (`@torch.no_grad()`).

    Args:
        q: Indexer queries ``[T_q, 32, 128]`` in ``torch.bfloat16`` on SM100 CUDA.
        k: Indexer keys ``[T_kv, 128]`` (or ``[T_kv, 1, 128]``) in ``torch.bfloat16``.
        weights_fp32: Per-head IndexShare weights ``[T_q, 32]`` in ``torch.float32``.
        top_k: Number of selected KV positions per query (default ``2048``).
        sm_scale: Optional pre-ReLU dot scale (defaults to ``128**-0.5`` when ``None``).
        cu_seqlens_q: Optional cumulative query lengths ``[N + 1]`` in ``torch.int32``.
        cu_seqlens_k: Optional cumulative KV lengths ``[N + 1]`` in ``torch.int32``.
        q_positions: Optional explicit causal query positions ``[T_q]`` in ``torch.int32``.
        return_scores: When ``True``, returns ``(topk_indices, scores)`` instead of ``topk_indices``.

    Returns:
        ``topk_indices [T_q, top_k]`` ``torch.int32`` (or ``(topk_indices, scores)`` when
        ``return_scores=True``).
    """
    _require_sm100_cuda(q, "glm5.lightning_indexer_topk_contiguous")
    if torch.is_grad_enabled() and any(
        isinstance(t, torch.Tensor) and t.requires_grad for t in (q, k, weights_fp32)
    ):
        raise RuntimeError(
            "glm5.lightning_indexer_topk_contiguous is a forward-only discrete index selector"
        )
    scores, topk_indices = glm5_indexer_scores_and_topk_contiguous(
        q,
        k,
        weights_fp32,
        top_k=int(top_k),
        sm_scale=sm_scale,
        cu_seqlens_q=cu_seqlens_q,
        cu_seqlens_k=cu_seqlens_k,
        q_positions=q_positions,
        return_scores=bool(return_scores),
    )
    if return_scores:
        assert scores is not None
        return topk_indices, scores
    return topk_indices


def lightning_indexer_topk_paged(
    q: torch.Tensor,
    k_cache: torch.Tensor,
    weights_fp32: torch.Tensor,
    block_table: torch.Tensor,
    seq_lens: torch.Tensor,
    *,
    q_positions: torch.Tensor | None = None,
    top_k: int = GLM5_INDEXER_DEFAULT_TOPK,
    sm_scale: float | None = None,
    cu_seqlens_q: torch.Tensor | None = None,
    req_indices: torch.Tensor | None = None,
) -> torch.Tensor:
    """Paged-KV SM100 DSA Lightning Indexer Top-K (`0-ULP` vs :func:`lightning_indexer_topk_contiguous`).

    Forward-only rollout primitive.

    Args:
        q: Indexer queries ``[T_q, 32, 128]`` in ``torch.bfloat16`` on SM100 CUDA.
        k_cache: Paged indexer key cache ``[num_blocks, block_size, 128]`` BF16.
        weights_fp32: Per-head IndexShare weights ``[T_q, 32]`` in ``torch.float32``.
        block_table: Page table ``[B, max_blocks]`` in ``torch.int32``.
        seq_lens: Valid KV lengths ``[B]`` in ``torch.int32``.
        q_positions: Optional causal query positions ``[T_q]`` in ``torch.int32``.
        top_k: Number of selected KV positions per query (default ``2048``).
        sm_scale: Optional pre-ReLU dot scale.
        cu_seqlens_q: Optional cumulative query lengths ``[B + 1]`` in ``torch.int32``.
        req_indices: Optional explicit token->request mapping ``[T_q]`` in ``torch.int32``.

    Returns:
        Selected request-local KV indices ``[T_q, top_k]`` in ``torch.int32``.
    """
    _require_sm100_cuda(q, "glm5.lightning_indexer_topk_paged")
    if torch.is_grad_enabled() and any(
        isinstance(t, torch.Tensor) and t.requires_grad for t in (q, k_cache, weights_fp32)
    ):
        raise RuntimeError(
            "glm5.lightning_indexer_topk_paged is a forward-only paged index selector"
        )
    return glm5_indexer_topk_paged(
        q,
        k_cache,
        weights_fp32,
        block_table,
        seq_lens,
        q_positions=q_positions,
        top_k=int(top_k),
        sm_scale=sm_scale,
        cu_seqlens_q=cu_seqlens_q,
        req_indices=req_indices,
    )


def build_rope_cos_sin_cache(
    max_position_embeddings: int = GLM5_MAX_POSITION_EMBEDDINGS,
    rotary_dim: int = GLM5_ROPE_DIM,
    rope_theta: float = GLM5_ROPE_THETA,
    *,
    device: torch.device | str,
    dtype: torch.dtype = torch.float32,
) -> torch.Tensor:
    """Build interleaved ``[cos, sin]`` RoPE frequency table ``[max_pos, rotary_dim]`` on SM100."""
    dev = torch.device(device)
    if dev.type != "cuda" or not is_sm100(dev):
        raise RuntimeError(
            f"glm5.build_rope_cos_sin_cache requires an SM100 CUDA device, got {dev}"
        )
    return glm5_build_rope_cos_sin_cache(
        max_position_embeddings=int(max_position_embeddings),
        rotary_dim=int(rotary_dim),
        rope_theta=float(rope_theta),
        device=dev,
        dtype=dtype,
    )


def interleaved_qk_rope(
    x: torch.Tensor,
    positions: torch.Tensor,
    cos_sin_cache: torch.Tensor,
) -> torch.Tensor:
    """Autograd-enabled SM100 `0-ULP` interleaved Rotary Position Embedding (`[T, H, D]` or `[T, D]`).

    Rotates adjacent even/odd feature pairs ``(x[..., 2i], x[..., 2i+1])`` using ``cos_sin_cache``
    indexed by ``positions [T]``. Supports zero-copy non-contiguous head slices with unit trailing
    stride and autograd backward.
    """
    _require_sm100_cuda(x, "glm5.interleaved_qk_rope")
    return glm5_interleaved_rope(x, positions, cos_sin_cache)


def noaux_tc_topk_routing(
    router_logits: torch.Tensor,
    e_score_correction_bias: torch.Tensor | None = None,
    *,
    n_group: int = GLM5_N_GROUP,
    topk_group: int = GLM5_TOPK_GROUP,
    top_k: int = GLM5_TOP_K,
    norm_topk_prob: bool = True,
    routed_scaling_factor: float = GLM5_ROUTED_SCALING_FACTOR,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Deterministic SM100 NoAux-TC group-limited sigmoid Top-K routing (`0-ULP` `bs=1 == bs=N`).

    Computes ``s = sigmoid(router_logits)``, selects top ``topk_group`` expert groups using
    ``s + e_score_correction_bias``, picks top ``top_k`` experts with ``(score desc, id asc)``
    tie-breaking, and normalizes ``s`` over selected slots in fixed rank order (`* routed_scaling_factor`).
    Forward-only discrete selection on precomputed ``router_logits`` (use :func:`noaux_tc_topk_router`
    for fused FP32 router GEMM + differentiable routing).

    Args:
        router_logits: Router logits ``[T, E]`` in ``torch.float32`` or ``torch.bfloat16`` on SM100.
        e_score_correction_bias: Optional auxiliary-free bias vector ``[E]`` FP32/BF16.
        n_group: Total number of expert groups (default ``8``).
        topk_group: Number of selected groups per token (default ``4``).
        top_k: Total selected experts per token (default ``8``).
        norm_topk_prob: Normalize selected sigmoid weights by ``sum + 1e-20`` (default ``True``).
        routed_scaling_factor: Post-normalization multiplier (default ``2.5``).

    Returns:
        Tuple ``(topk_weights [T, top_k] float32, topk_ids [T, top_k] int32)``.
    """
    if torch.is_grad_enabled() and any(
        isinstance(t, torch.Tensor) and t.requires_grad
        for t in (router_logits, e_score_correction_bias)
    ):
        raise RuntimeError(
            "glm5.noaux_tc_topk_routing is a forward-only discrete routing primitive and "
            "rejects requires_grad=True inputs; pass .detach() explicitly for discrete "
            "selection or use glm5.noaux_tc_topk_router for differentiable training"
        )
    _require_sm100_cuda(router_logits, "glm5.noaux_tc_topk_routing")
    return glm5_noaux_tc_routing(
        router_logits,
        e_score_correction_bias,
        n_group=int(n_group),
        topk_group=int(topk_group),
        top_k=int(top_k),
        norm_topk_prob=bool(norm_topk_prob),
        routed_scaling_factor=float(routed_scaling_factor),
    )


def noaux_tc_topk_router(
    hidden_states: torch.Tensor,
    weight: torch.Tensor,
    e_score_correction_bias: torch.Tensor | None = None,
    *,
    n_group: int = GLM5_N_GROUP,
    topk_group: int = GLM5_TOPK_GROUP,
    top_k: int = GLM5_TOP_K,
    norm_topk_prob: bool = True,
    routed_scaling_factor: float = GLM5_ROUTED_SCALING_FACTOR,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Autograd-enabled SM100 FP32 router projection + NoAux-TC sigmoid Top-K routing.

    Args:
        hidden_states: Input activations ``[T, H]`` or ``[B, S, H]`` in ``torch.bfloat16`` on SM100.
        weight: Router weight ``[E, H]`` in ``torch.float32`` or ``torch.bfloat16``.
        e_score_correction_bias: Optional non-differentiable score bias ``[E]`` FP32.
        n_group: Total number of expert groups (default ``8``).
        topk_group: Number of selected groups per token (default ``4``).
        top_k: Total selected experts per token (default ``8``).
        norm_topk_prob: Normalize selected sigmoid weights (default ``True``).
        routed_scaling_factor: Post-normalization multiplier (default ``2.5``).

    Returns:
        Tuple ``(router_logits [T, E] float32, topk_weights [T, top_k] float32,
        topk_ids [T, top_k] int32)`` with autograd backward for ``hidden_states`` and ``weight``.
    """
    _require_sm100_cuda(hidden_states, "glm5.noaux_tc_topk_router")
    return glm5_topk_router(
        hidden_states,
        weight,
        e_score_correction_bias,
        n_group=int(n_group),
        topk_group=int(topk_group),
        top_k=int(top_k),
        norm_topk_prob=bool(norm_topk_prob),
        routed_scaling_factor=float(routed_scaling_factor),
    )


__all__ = [
    "build_rope_cos_sin_cache",
    "interleaved_qk_rope",
    "lightning_indexer_topk_contiguous",
    "lightning_indexer_topk_paged",
    "noaux_tc_topk_router",
    "noaux_tc_topk_routing",
]
