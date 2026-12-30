# Copyright (c) 2026 ByteDance Ltd. and/or its affiliates
# SPDX-License-Identifier: MIT

"""Hugging Face configuration, model hierarchy, and 0-ULP SM100 installer for DeepSeek-V4.1-Flash.

Provides:
1. Canonical ``PretrainedConfig`` hierarchy (:class:`DeepseekV41Config`,
   :class:`DeepseekV41TextConfig`, :class:`DeepseekV41VisionConfig`) matching
   ``deepseek-ai/DeepSeek-V4.1-Flash-1214`` and Tier-B sliced checkpoints.
2. Self-contained ``PreTrainedModel`` hierarchy (:class:`DeepseekV41ForCausalLM`,
   :class:`DeepseekV41Model`, :class:`DeepseekV41DecoderLayer`,
   :class:`DeepseekV41Attention`, :class:`DeepseekV41MoE`, :class:`DeepseekV41Engram`,
   :class:`DeepseekV41VisionTower`, :class:`DeepseekV41Aligner`) with exact official
   checkpoint parameter/buffer names and fused 3D routed experts
   (``layers.{i}.ffn.experts.{gate_up_proj,down_proj}``) compatible with FSDP2
   ``fp8_all_gather`` and ``ep_all2all``.
3. Complete 0-ULP SM100 operator installer (:func:`install_deepseek_v41_hf_forward`)
   wiring all four Stage-1 kernel packages (CSA2 Sparse MQA + grouped ``wo_a``,
   Two-Level Lightning Indexer + Softmax-Gated KV Compressor + toggleable ``kv_round``,
   Single-Pass mHC + frozen FP8 Engram + frozen 32L ViT / trainable Aligner,
   Dual Interleaved RoPE + VL-aware ``sqrtsoftplus`` Top-6 Router + Pure-FP8
   ``swiglu_limit=10.0`` MoE with canonical ``K=6`` EP-tree / ``TP=8`` binary tree),
   plus Pass-1 -> Pass-2 activation-checkpointing router & ``uint16`` indexer skip.

Acyclic boundary: imports strictly from ``invariant_kernel.kernels`` and sibling
``integrations.transformers`` modules — never ``veomni``, ``verl``, or ``vllm``.
"""

from __future__ import annotations

from collections.abc import Callable, Sequence
import contextlib
from functools import wraps
import json
import os
from pathlib import Path
import threading
from types import MethodType
from typing import Any
import weakref

import torch
import torch.distributed as dist
import torch.nn as nn
import torch.nn.functional as F
from transformers import PretrainedConfig, PreTrainedModel
from transformers.modeling_layers import GradientCheckpointingLayer
from transformers.modeling_outputs import BaseModelOutputWithPast, CausalLMOutputWithPast

from invariant_kernel.kernels.common.arch import is_sm100, is_sm103
from invariant_kernel.kernels.common.fp8.linear import (
    sm100_fp8_linear_autograd,
    sm100_fp8_linear_eligible,
    sm100_fp8_linear_forward,
    sm100_fp8_linear_forward_prequant,
)
from invariant_kernel.kernels.common.fp8.moe import (
    sm100_fp8_swiglu_moe_autograd,
)
from invariant_kernel.kernels.common.fp8.quant import (
    extract_fp8_weight_for_deepgemm as _extract_fp8_weight_pair,
    fp8_quantize_act_1x128,
    is_fp8_weight_carrier as _is_fp8_weight_wrapper,
)
from invariant_kernel.kernels.common.linear.deep_gemm_loader import (
    DEFAULT_DEEP_GEMM_VERSION,
    make_deep_gemm_loader,
)
from invariant_kernel.kernels.common.linear.fixed_matmul import _fixed_matmul
from invariant_kernel.kernels.common.linear.sm100_core import run_deepgemm_nt_into
from invariant_kernel.kernels.deepseek_v41.compressor import (
    dsv41_build_compressor_group_starts,
    dsv41_compressor_forward,
    round_compress_kv_fp4,
    round_index_act_fp4,
    round_window_kv_fp8,
)
from invariant_kernel.kernels.deepseek_v41.engram import (
    DSV41_ENGRAM_COMPRESSED_VOCAB_SIZE,
    DSV41_ENGRAM_HEAD_DIM,
    DSV41_ENGRAM_LAYER_IDS,
    DSV41_ENGRAM_MAX_NGRAM_SIZE,
    DSV41_ENGRAM_N_HEADS,
    DSV41_ENGRAM_NUM_EMBEDDINGS,
    DSV41_ENGRAM_PAD_ID,
    DSV41_ENGRAM_TOKENIZER_VOCAB_SIZE,
    DSV41_ENGRAM_VOCAB_SIZE,
    EngramLayout,
    build_compressed_token_map,
    compute_hash_multipliers,
    engram_fp8_sharded_lookup,
    engram_gate,
    engram_rolling_hash_packed,
)
from invariant_kernel.kernels.deepseek_v41.ep_tree import (
    dsv41_bf16_row_parallel_tree_forward,
    dsv41_canonical_bf16_tree_reduce,
    dsv41_combine_k6_ep_tree,
    dsv41_fp8_row_parallel_tree_forward,
)
from invariant_kernel.kernels.deepseek_v41.indexer import (
    Dsv41IndexerPass2Cache,
    dsv41_indexer_scores_and_topk_contiguous,
    dsv41_unpack_topk_indices_int32,
)
from invariant_kernel.kernels.deepseek_v41.mhc import (
    DSV41_HC_EPS,
    DSV41_HC_MULT,
    DSV41_HC_SINKHORN_ITERS,
    DSV41_NORM_EPS,
    expand_to_streams,
    make_identity_pre_mix,
    mhc_post_expand,
    mhc_post_expand_with_next_x,
    mhc_pre_collapse,
    mhc_sublayer_prepare,
)
from invariant_kernel.kernels.deepseek_v41.shared_swiglu import (
    dsv41_shared_clamped_swiglu_bwd,
    dsv41_shared_clamped_swiglu_quant_fwd,
)
from invariant_kernel.kernels.deepseek_v41.router_rope import (
    dsv41_active_checkpoint_frame,
    dsv41_apply_trailing_rope,
    dsv41_build_rope_cos_sin_cache,
    dsv41_lookup_checkpoint_router_topk,
    dsv41_router_logits,
    dsv41_store_checkpoint_router_topk,
    dsv41_topk_router,
)
from invariant_kernel.kernels.deepseek_v41.sparse_mqa import (
    dsv41_build_window_topk_idxs,
    dsv41_grouped_wo_a_bf16,
    dsv41_grouped_wo_a_fp8,
    dsv41_sparse_mqa_autograd,
)
from invariant_kernel.kernels.deepseek_v41.spec import (
    DSV41_BACKBONE_COMPRESS_RATIOS,
    DSV41_INDEX_SOURCE_LAYER_IDS,
    DSV41_KV_SOURCE_LAYER_IDS,
    DeepseekV41ModelSpec,
    is_deepseek_v41_config as _spec_is_deepseek_v41_config,
    resolve_deepseek_v41_spec,
)
from invariant_kernel.kernels.deepseek_v41.vision import (
    DeepseekV41VisionLayerWeights,
    DeepseekV41VisionWeights,
    assemble_dsv41_image_spans,
    build_dsv41_vit_metadata,
    dsv41_aligner_forward,
    dsv41_vision_backbone_encode,
)

from .._fp32_preserve import preserve_fp32_state_across_module_to
from .._moe_ep_base import Fp32WeightCarrier, local_expert_bf16, resolve_ep_state
from .._packed_row_metadata import (
    create_model_row_metadata_bundle,
    validate_right_padded_lengths,
)
from .._rms_norm_base import has_module_hooks as _has_module_hooks
from .._rms_norm_base import make_sm100_rms_norm_fns
from ..controlled_linear import controlled_linear

# ---------------------------------------------------------------------------
# Frozen DeepSeek-V4.1-Flash Constants & Row Metadata Bundle
# ---------------------------------------------------------------------------

DEEPSEEK_V41_VOCAB_SIZE: int = 129_280
DEEPSEEK_V41_HIDDEN_SIZE: int = 5_120
DEEPSEEK_V41_FULL_LAYERS: int = 40
DEEPSEEK_V41_FULL_ROUTED_EXPERTS: int = 384
DEEPSEEK_V41_TOP_K: int = 6
DEEPSEEK_V41_SWIGLU_LIMIT: float = 10.0
DEEPSEEK_V41_ROUTE_SCALE: float = 1.5
DEEPSEEK_V41_IMAGE_TOKEN_ID: int = 129_264

SUPPORTED_DEEPSEEK_V41_TP_TREE_LEAVES: tuple[int, ...] = (0, 1, 2, 4, 8)
SUPPORTED_DEEPSEEK_V41_EP_TREE_LEAVES: tuple[int, ...] = (0, 2, 4, 8)

_ROPE_INITIAL_CAP: int = 65_536
_ROPE_GROWTH_STEP: int = 8_192

_TOKEN_TYPE_IMAGE_START: int = 0
_TOKEN_TYPE_IMAGE: int = 1
_TOKEN_TYPE_IMAGE_NEW_LINE: int = 2
_TOKEN_TYPE_IMAGE_END: int = 3

(
    RowMetadata,
    ACTIVE_ROWS,
    current_rows,
    _dsv41_row_metadata_decoder_forward,
    prepare_rows,
    rows_for_layer,
    install_row_metadata,
) = create_model_row_metadata_bundle(
    model_slug="deepseek_v41",
    error_prefix="DeepSeek-V4.1",
    module_name=__name__,
    supports_compact_masks=False,
)

# ---------------------------------------------------------------------------
# FP32 & Frozen Parameter / Buffer Predicates (SSOT for HF / VeOmni / VeRL)
# ---------------------------------------------------------------------------

_DEEPSEEK_V41_FP32_PARAM_SUFFIXES: tuple[str, ...] = (
    ".attn_sink",
    ".hc_attn_base",
    ".hc_attn_fn",
    ".hc_attn_scale",
    ".hc_ffn_base",
    ".hc_ffn_fn",
    ".hc_ffn_scale",
    ".gate.weight",
    ".gate.bias",
    ".gate.bias_vl",
    ".e_score_correction_bias",
    ".e_score_correction_bias_vl",
)

_DEEPSEEK_V41_FP32_BUFFER_SUFFIXES: tuple[str, ...] = (
    ".gate.bias",
    ".gate.bias_vl",
    ".e_score_correction_bias",
    ".e_score_correction_bias_vl",
    ".inv_freq",
    ".original_inv_freq",
)


def _strip_wrapper_prefixes(name: str) -> str:
    cleaned = str(name)
    for prefix in ("_fsdp_wrapped_module.", "module."):
        while cleaned.startswith(prefix):
            cleaned = cleaned[len(prefix) :]
    return cleaned


def is_deepseek_v41_config(value: Any) -> bool:
    """Return True when ``value`` (or its ``text_config``) is DeepSeek-V4.1."""
    return _spec_is_deepseek_v41_config(value)


def is_deepseek_v41_fp32_param_name(name: str) -> bool:
    """Return True for DeepSeek-V4.1 FP32-contract Parameters (excluding frozen FP8 Engram)."""
    n = _strip_wrapper_prefixes(name)
    if ".engram.embed." in n or n.startswith("engram.embed."):
        return False
    return n.endswith(_DEEPSEEK_V41_FP32_PARAM_SUFFIXES)


def is_deepseek_v41_fp32_buffer_name(name: str) -> bool:
    """Return True for DeepSeek-V4.1 FP32-contract Buffers (router biases, RoPE ``inv_freq``)."""
    n = _strip_wrapper_prefixes(name)
    if ".engram.embed." in n or n.startswith("engram.embed."):
        return False
    return n.endswith(_DEEPSEEK_V41_FP32_BUFFER_SUFFIXES)


def is_deepseek_v41_fp32_state_name(name: str) -> bool:
    """Return True for DeepSeek-V4.1 tensors persisted/exported in FP32."""
    n = _strip_wrapper_prefixes(name)
    if ".engram.embed." in n or n.startswith("engram.embed."):
        return False
    if n.endswith(".gate.weight"):
        return False
    return is_deepseek_v41_fp32_param_name(n) or is_deepseek_v41_fp32_buffer_name(n)


def is_deepseek_v41_frozen_param_name(name: str) -> bool:
    """Return True for frozen 32L ViT backbone (``vision.*``) and frozen FP8 Engram tables.

    Excludes trainable ``aligner.*``, ``image_{start,newline,end}``, and
    ``engram.{wkv,q_weight,k_weight}`` so they remain trainable inside FSDP2 and
    exported on VeRL refit.
    """
    n = _strip_wrapper_prefixes(name)
    if ".engram.embed." in n or n.startswith("engram.embed."):
        return True
    parts = n.split(".")
    if "vision" in parts and "aligner" not in parts:
        return True
    return False


def deepseek_v41_fp32_parameters(model: nn.Module) -> list[nn.Parameter]:
    """Return all FP32-contract Parameters on a DeepSeek-V4.1 model."""
    return [p for name, p in model.named_parameters() if is_deepseek_v41_fp32_param_name(name)]


def ensure_meta_deepseek_v41_fp32_params(model: nn.Module) -> None:
    """Keep meta-initialized DeepSeek-V4.1 FP32 Parameters and Buffers in FP32."""
    with torch.no_grad():
        for p in deepseek_v41_fp32_parameters(model):
            if p.is_meta and p.dtype is not torch.float32:
                p.data = p.data.to(dtype=torch.float32)
        for name, buf in model.named_buffers():
            if is_deepseek_v41_fp32_buffer_name(name) and buf.is_meta and buf.dtype is not torch.float32:
                buf.data = buf.data.to(dtype=torch.float32)


def preserve_deepseek_v41_fp32_params(model: nn.Module) -> nn.Module:
    """Preserve DeepSeek-V4.1 FP32 contract state across ``model.to()``."""
    return preserve_fp32_state_across_module_to(
        model,
        is_param=is_deepseek_v41_fp32_param_name,
        is_buffer=is_deepseek_v41_fp32_buffer_name,
        guard_attr="_deepseek_v41_preserve_fp32_across_to",
    )


def deepseek_v41_text_model(model: nn.Module) -> nn.Module:
    """Return the ``DeepseekV41Model`` backbone owning ``layers``."""
    inner = getattr(model, "model", None)
    if isinstance(inner, nn.Module) and hasattr(inner, "layers"):
        return inner
    if hasattr(model, "layers"):
        return model
    raise RuntimeError("DeepSeek-V4.1 model requires a .model.layers or .layers backbone")


def deepseek_v41_vision_backbone(model: nn.Module) -> nn.Module | None:
    """Return the frozen 32L ViT backbone ``vision`` submodule (excluding ``aligner``)."""
    for container in (model, getattr(model, "model", None)):
        if isinstance(container, nn.Module):
            vis = getattr(container, "vision", None)
            if isinstance(vis, nn.Module):
                return vis
    return None


def deepseek_v41_aligner(model: nn.Module) -> nn.Module | None:
    """Return the trainable 2-layer ``aligner`` projector submodule if present."""
    for container in (model, getattr(model, "model", None)):
        if isinstance(container, nn.Module):
            aligner = getattr(container, "aligner", None)
            if isinstance(aligner, nn.Module):
                return aligner
    return None


def deepseek_v41_frozen_vit_backbone_modules(model: nn.Module) -> list[nn.Module]:
    """Return frozen 32L ViT backbone modules excluded from FSDP2."""
    vis = deepseek_v41_vision_backbone(model)
    return [vis] if vis is not None else []


def deepseek_v41_frozen_vit_backbone_parameters(model: nn.Module) -> list[nn.Parameter]:
    """Return frozen 32L ViT backbone parameters excluded from FSDP2."""
    vis = deepseek_v41_vision_backbone(model)
    return list(vis.parameters()) if vis is not None else []


def deepseek_v41_right_padded_lengths(
    attention_mask: torch.Tensor | None,
    batch: int,
    tokens: int,
) -> list[int]:
    """Validate canonical dense/right-padded 2D or 4D masks and return sequence lengths."""
    return validate_right_padded_lengths(
        attention_mask,
        batch,
        tokens,
        error_prefix="DeepSeek-V4.1",
    )


# ---------------------------------------------------------------------------
# Hugging Face PretrainedConfig Hierarchy
# ---------------------------------------------------------------------------


class DeepseekV41VisionConfig(PretrainedConfig):
    """Configuration for the frozen 32L 2D-RoPE ViT + trainable Aligner."""

    model_type = "deepseek_v41_vision"

    def __init__(
        self,
        num_hidden_layers: int = 32,
        hidden_size: int = 1024,
        num_attention_heads: int = 16,
        intermediate_size: int = 2816,
        patch_size: int = 14,
        rope_theta: float = 10000.0,
        rms_norm_eps: float = 1e-6,
        downsample_ratio: int = 3,
        max_image_tokens: int = 1024,
        min_pixels: int = 295936,
        max_wh_ratio: int | None = None,
        initializer_range: float = 0.02,
        **kwargs: Any,
    ) -> None:
        super().__init__(**kwargs)
        self.num_hidden_layers = int(num_hidden_layers)
        self.hidden_size = int(hidden_size)
        self.num_attention_heads = int(num_attention_heads)
        self.intermediate_size = int(intermediate_size)
        self.patch_size = int(patch_size)
        self.rope_theta = float(rope_theta)
        self.rms_norm_eps = float(rms_norm_eps)
        self.downsample_ratio = int(downsample_ratio)
        self.max_image_tokens = int(max_image_tokens)
        self.min_pixels = int(min_pixels)
        self.max_wh_ratio = max_wh_ratio
        self.initializer_range = float(initializer_range)


class DeepseekV41TextConfig(PretrainedConfig):
    """Configuration for the 40-layer DeepSeek-V4.1-Flash text/CSA2/mHC/Engram/MoE backbone."""

    model_type = "deepseek_v41_text"

    def __init__(
        self,
        vocab_size: int = DEEPSEEK_V41_VOCAB_SIZE,
        hidden_size: int = DEEPSEEK_V41_HIDDEN_SIZE,
        moe_intermediate_size: int = 2304,
        num_hidden_layers: int = DEEPSEEK_V41_FULL_LAYERS,
        num_attention_heads: int = 64,
        num_key_value_heads: int = 1,
        head_dim: int = 512,
        qk_rope_head_dim: int = 64,
        q_lora_rank: int = 1280,
        o_lora_rank: int = 1024,
        o_groups: int = 8,
        hidden_act: str = "silu",
        swiglu_limit: float = DEEPSEEK_V41_SWIGLU_LIMIT,
        rms_norm_eps: float = DSV41_NORM_EPS,
        attention_bias: bool = False,
        attention_dropout: float = 0.0,
        initializer_range: float = 0.02,
        use_cache: bool = False,
        tie_word_embeddings: bool = False,
        max_position_embeddings: int = 1048576,
        rope_theta: float = 10000.0,
        rope_scaling: dict[str, Any] | None = None,
        n_routed_experts: int = DEEPSEEK_V41_FULL_ROUTED_EXPERTS,
        n_shared_experts: int = 1,
        num_experts_per_tok: int = DEEPSEEK_V41_TOP_K,
        scoring_func: str = "sqrtsoftplus",
        topk_method: str = "noaux_tc",
        norm_topk_prob: bool = True,
        routed_scaling_factor: float = DEEPSEEK_V41_ROUTE_SCALE,
        gate_temp: float = 1.0,
        sliding_window: int = 128,
        compress_ratios: Sequence[int] | None = None,
        compress_rope_theta: float = 160000.0,
        kv_source_layer_ids: Sequence[int] | None = None,
        index_source_layer_ids: Sequence[int] | None = None,
        index_n_heads: int = 32,
        index_head_dim: int = 128,
        index_topk: int = 512,
        candidate_source_layer_id: int = 20,
        candidate_topk_blocks: int = 2048,
        candidate_block_size: int = 8,
        hc_mult: int = DSV41_HC_MULT,
        hc_sinkhorn_iters: int = DSV41_HC_SINKHORN_ITERS,
        hc_eps: float = DSV41_HC_EPS,
        engram_layer_ids: Sequence[int] = DSV41_ENGRAM_LAYER_IDS,
        engram_num_embeddings: Sequence[int] | None = None,
        engram_max_ngram_size: int = DSV41_ENGRAM_MAX_NGRAM_SIZE,
        engram_vocab_size: int = DSV41_ENGRAM_VOCAB_SIZE,
        engram_n_heads: int = DSV41_ENGRAM_N_HEADS,
        engram_head_dim: int = DSV41_ENGRAM_HEAD_DIM,
        engram_pad_token_id: int = DSV41_ENGRAM_PAD_ID,
        engram_compressed_vocab_size: int = DSV41_ENGRAM_COMPRESSED_VOCAB_SIZE,
        num_nextn_predict_layers: int = 0,
        dspark_block_size: int = 5,
        dspark_noise_token_id: int = 128799,
        dspark_target_layer_ids: Sequence[int] = (),
        dspark_markov_rank: int = 256,
        dspark_n_routed_experts: int = 128,
        dspark_num_experts_per_tok: int = 3,
        vision_enabled: bool = True,
        image_token_id: int = DEEPSEEK_V41_IMAGE_TOKEN_ID,
        bos_token_id: int = 0,
        eos_token_id: int = 1,
        pad_token_id: int = 2,
        **kwargs: Any,
    ) -> None:
        n_layers = int(num_hidden_layers)
        self.vocab_size = int(vocab_size)
        self.hidden_size = int(hidden_size)
        self.moe_intermediate_size = int(moe_intermediate_size)
        self.intermediate_size = int(moe_intermediate_size)
        self.num_hidden_layers = n_layers
        self.num_attention_heads = int(num_attention_heads)
        self.num_key_value_heads = int(num_key_value_heads)
        self.head_dim = int(head_dim)
        self.qk_rope_head_dim = int(qk_rope_head_dim)
        self.q_lora_rank = int(q_lora_rank)
        self.o_lora_rank = int(o_lora_rank)
        self.o_groups = int(o_groups)
        self.hidden_act = str(hidden_act)
        self.swiglu_limit = float(swiglu_limit)
        self.rms_norm_eps = float(rms_norm_eps)
        self.attention_bias = bool(attention_bias)
        self.attention_dropout = float(attention_dropout)
        self.initializer_range = float(initializer_range)
        self.use_cache = bool(use_cache)
        self.max_position_embeddings = int(max_position_embeddings)
        self.rope_theta = float(rope_theta)
        self.rope_scaling = (
            dict(rope_scaling)
            if rope_scaling is not None
            else {
                "rope_type": "yarn",
                "factor": 16,
                "beta_fast": 32,
                "beta_slow": 1,
                "original_max_position_embeddings": 65536,
            }
        )
        self.n_routed_experts = int(n_routed_experts)
        self.num_local_experts = int(n_routed_experts)
        self.n_shared_experts = int(n_shared_experts)
        self.num_experts_per_tok = int(num_experts_per_tok)
        self.scoring_func = str(scoring_func)
        self.topk_method = str(topk_method)
        self.norm_topk_prob = bool(norm_topk_prob)
        self.routed_scaling_factor = float(routed_scaling_factor)
        self.gate_temp = float(gate_temp)
        self.sliding_window = int(sliding_window)
        if compress_ratios is None:
            if n_layers == len(DSV41_BACKBONE_COMPRESS_RATIOS):
                self.compress_ratios = list(DSV41_BACKBONE_COMPRESS_RATIOS)
            else:
                self.compress_ratios = [0] * n_layers
        else:
            self.compress_ratios = [int(v) for v in compress_ratios]
        self.compress_rope_theta = float(compress_rope_theta)
        if kv_source_layer_ids is None:
            self.kv_source_layer_ids = [i for i in DSV41_KV_SOURCE_LAYER_IDS if i < n_layers]
        else:
            self.kv_source_layer_ids = [int(i) for i in kv_source_layer_ids]
        if index_source_layer_ids is None:
            self.index_source_layer_ids = [i for i in DSV41_INDEX_SOURCE_LAYER_IDS if i < n_layers]
        else:
            self.index_source_layer_ids = [int(i) for i in index_source_layer_ids]
        self.index_n_heads = int(index_n_heads)
        self.index_head_dim = int(index_head_dim)
        self.index_topk = int(index_topk)
        self.candidate_source_layer_id = int(candidate_source_layer_id)
        self.candidate_topk_blocks = int(candidate_topk_blocks)
        self.candidate_block_size = int(candidate_block_size)
        self.hc_mult = int(hc_mult)
        self.hc_sinkhorn_iters = int(hc_sinkhorn_iters)
        self.hc_eps = float(hc_eps)
        raw_engram_ids = [int(i) for i in engram_layer_ids]
        if engram_num_embeddings is None:
            raw_engram_nums = (
                [int(n) for n in DSV41_ENGRAM_NUM_EMBEDDINGS]
                if tuple(raw_engram_ids) == tuple(DSV41_ENGRAM_LAYER_IDS)
                else []
            )
        else:
            raw_engram_nums = [int(n) for n in engram_num_embeddings]
            if raw_engram_nums and len(raw_engram_nums) != len(raw_engram_ids):
                raise ValueError(
                    f"engram_num_embeddings length {len(raw_engram_nums)} != "
                    f"len(engram_layer_ids) {len(raw_engram_ids)}"
                )
        kept_engram_indices = [idx for idx, lid in enumerate(raw_engram_ids) if 0 <= lid < n_layers]
        self.engram_layer_ids = [raw_engram_ids[idx] for idx in kept_engram_indices]
        self.engram_num_embeddings = (
            [raw_engram_nums[idx] for idx in kept_engram_indices] if raw_engram_nums else []
        )
        self.engram_max_ngram_size = int(engram_max_ngram_size)
        self.engram_vocab_size = int(engram_vocab_size)
        self.engram_n_heads = int(engram_n_heads)
        self.engram_head_dim = int(engram_head_dim)
        self.engram_pad_token_id = int(engram_pad_token_id)
        self.engram_compressed_vocab_size = int(engram_compressed_vocab_size)
        self.num_nextn_predict_layers = int(num_nextn_predict_layers)
        self.dspark_block_size = int(dspark_block_size)
        self.dspark_noise_token_id = int(dspark_noise_token_id)
        self.dspark_target_layer_ids = [int(i) for i in dspark_target_layer_ids]
        self.dspark_markov_rank = int(dspark_markov_rank)
        self.dspark_n_routed_experts = int(dspark_n_routed_experts)
        self.dspark_num_experts_per_tok = int(dspark_num_experts_per_tok)
        self.vision_enabled = bool(vision_enabled)
        self.image_token_id = int(image_token_id)
        super().__init__(
            bos_token_id=bos_token_id,
            eos_token_id=eos_token_id,
            pad_token_id=pad_token_id,
            tie_word_embeddings=tie_word_embeddings,
            **kwargs,
        )


class DeepseekV41Config(PretrainedConfig):
    """Top-level DeepSeek-V4.1-Flash composite configuration (``model_type='deepseek_v41'``)."""

    model_type = "deepseek_v41"
    sub_configs = {
        "text_config": DeepseekV41TextConfig,
        "vision_config": DeepseekV41VisionConfig,
    }

    def __init__(
        self,
        text_config: dict[str, Any] | DeepseekV41TextConfig | None = None,
        vision_config: dict[str, Any] | DeepseekV41VisionConfig | None = None,
        bos_token_id: int = 0,
        eos_token_id: int = 1,
        pad_token_id: int = 2,
        image_token_id: int = DEEPSEEK_V41_IMAGE_TOKEN_ID,
        tie_word_embeddings: bool = False,
        **kwargs: Any,
    ) -> None:
        if isinstance(vision_config, dict):
            self.vision_config: DeepseekV41VisionConfig | None = DeepseekV41VisionConfig(**vision_config)
        elif isinstance(vision_config, DeepseekV41VisionConfig):
            self.vision_config = vision_config
        elif vision_config is None:
            self.vision_config = None
        else:
            self.vision_config = DeepseekV41VisionConfig(**dict(vision_config))

        has_vision = self.vision_config is not None and self.vision_config.num_hidden_layers > 0
        if isinstance(text_config, dict):
            tc_dict = dict(text_config)
            tc_dict.setdefault("vision_enabled", has_vision)
            tc_dict.setdefault("image_token_id", int(image_token_id))
            self.text_config = DeepseekV41TextConfig(**tc_dict)
        elif isinstance(text_config, DeepseekV41TextConfig):
            self.text_config = text_config
            self.text_config.vision_enabled = has_vision
        else:
            self.text_config = DeepseekV41TextConfig(
                vision_enabled=has_vision,
                image_token_id=int(image_token_id),
            )

        self.image_token_id = int(image_token_id)
        # Mirror key text_config attributes onto the top-level config for HF/VeRL/VeOmni callers.
        self.vocab_size = self.text_config.vocab_size
        self.hidden_size = self.text_config.hidden_size
        self.num_hidden_layers = self.text_config.num_hidden_layers
        self.num_attention_heads = self.text_config.num_attention_heads
        self.num_key_value_heads = self.text_config.num_key_value_heads
        self.head_dim = self.text_config.head_dim
        self.max_position_embeddings = self.text_config.max_position_embeddings
        self.n_routed_experts = self.text_config.n_routed_experts
        self.num_experts_per_tok = self.text_config.num_experts_per_tok
        self.moe_intermediate_size = self.text_config.moe_intermediate_size
        self.rms_norm_eps = self.text_config.rms_norm_eps
        self.use_cache = self.text_config.use_cache
        self.q_lora_rank = self.text_config.q_lora_rank
        self.o_lora_rank = self.text_config.o_lora_rank
        self.o_groups = self.text_config.o_groups
        self.qk_rope_head_dim = self.text_config.qk_rope_head_dim
        self.sliding_window = self.text_config.sliding_window
        self.index_topk = self.text_config.index_topk
        self.hc_mult = self.text_config.hc_mult
        self.engram_layer_ids = self.text_config.engram_layer_ids
        self.engram_num_embeddings = self.text_config.engram_num_embeddings
        self.compress_ratios = self.text_config.compress_ratios
        self.kv_source_layer_ids = self.text_config.kv_source_layer_ids
        self.index_source_layer_ids = self.text_config.index_source_layer_ids
        self.candidate_source_layer_id = self.text_config.candidate_source_layer_id

        super().__init__(
            bos_token_id=bos_token_id,
            eos_token_id=eos_token_id,
            pad_token_id=pad_token_id,
            tie_word_embeddings=tie_word_embeddings,
            **kwargs,
        )

    @classmethod
    def from_pretrained(
        cls,
        pretrained_model_name_or_path,
        cache_dir=None,
        force_download: bool = False,
        local_files_only: bool = False,
        token=None,
        revision: str = "main",
        **kwargs,
    ):
        result = super().from_pretrained(
            pretrained_model_name_or_path,
            cache_dir=cache_dir,
            force_download=force_download,
            local_files_only=local_files_only,
            token=token,
            revision=revision,
            **kwargs,
        )
        cfg = result[0] if isinstance(result, tuple) else result
        src_path = str(pretrained_model_name_or_path)
        if Path(src_path).is_dir():
            cfg._dsv41_source_path = src_path
            if not getattr(cfg, "_name_or_path", ""):
                cfg._name_or_path = src_path
        return result

    def get_text_config(self, decoder=None, encoder=None) -> DeepseekV41TextConfig:
        del decoder, encoder
        return self.text_config

    def to_spec(self) -> DeepseekV41ModelSpec:
        return resolve_deepseek_v41_spec(self)


# ---------------------------------------------------------------------------
# Frozen 0-ULP BF16 / FP8 Linear & RMSNorm Providers
# ---------------------------------------------------------------------------

_load_dsv41_deep_gemm = make_deep_gemm_loader(
    required_version=DEFAULT_DEEP_GEMM_VERSION,
    consumer_label="DeepSeek-V4.1",
    require_bf16_gemm_nt=True,
    track_sys_modules=True,
)
_CACHED_DG_MOD: Any = None
_CACHED_BF16_GEMM_NT: Any = None


def _get_bf16_gemm_nt():
    global _CACHED_DG_MOD, _CACHED_BF16_GEMM_NT
    if _CACHED_BF16_GEMM_NT is None:
        dg = _load_dsv41_deep_gemm()
        _CACHED_DG_MOD = dg
        _CACHED_BF16_GEMM_NT = dg.bf16_gemm_nt
    return _CACHED_BF16_GEMM_NT


def deepseek_v41_bf16_linear_into(
    x_2d: torch.Tensor,
    weight_2d: torch.Tensor,
    out_2d: torch.Tensor,
) -> torch.Tensor:
    """Write 0-ULP ``x_2d @ weight_2d.T`` into ``out_2d`` using ``deep_gemm.bf16_gemm_nt``."""
    m = int(x_2d.shape[0])
    if m == 0:
        return out_2d
    x_c = x_2d if (x_2d.dtype is torch.bfloat16 and x_2d.is_contiguous()) else x_2d.to(torch.bfloat16).contiguous()
    w_c = (
        weight_2d
        if (weight_2d.dtype is torch.bfloat16 and weight_2d.device == x_c.device and weight_2d.is_contiguous())
        else weight_2d.to(device=x_c.device, dtype=torch.bfloat16).contiguous()
    )
    n, k = int(w_c.shape[0]), int(w_c.shape[1])
    if n == 0:
        return out_2d
    if x_c.is_cuda and is_sm100(x_c.device) and (n >= 64) and (n % 64 == 0) and (k % 64 == 0) and out_2d.dtype is torch.bfloat16:
        if (x_c.data_ptr() & 15) != 0:
            x_c = x_c.clone(memory_format=torch.contiguous_format)
        if (w_c.data_ptr() & 15) != 0:
            w_c = w_c.clone(memory_format=torch.contiguous_format)
        if is_sm103(x_c.device):
            run_deepgemm_nt_into(
                x_c,
                w_c,
                out_2d,
                load_deep_gemm_fn=_load_dsv41_deep_gemm,
                compiled_dims="nk",
            )
        else:
            with torch.cuda.device(x_c.device):
                _get_bf16_gemm_nt()(x_c, w_c, out_2d, compiled_dims="nk")
        return out_2d
    if x_c.is_cuda and out_2d.dtype is torch.bfloat16:
        out_2d.copy_(_fixed_matmul(x_c, w_c.t()))
        return out_2d
    out_2d.copy_(F.linear(x_c.float(), w_c.float()).to(out_2d.dtype))
    return out_2d


def deepseek_v41_bf16_linear_forward(
    hidden_states: torch.Tensor,
    weight: torch.Tensor,
) -> torch.Tensor:
    """0-ULP SM100 BF16 linear ``hidden_states @ weight.T`` (``deep_gemm.bf16_gemm_nt``)."""
    orig_shape = hidden_states.shape
    k = int(hidden_states.shape[-1])
    n = int(weight.shape[0])
    x_2d = hidden_states.reshape(-1, k)
    m = int(x_2d.shape[0])
    out_dtype = hidden_states.dtype if hidden_states.dtype is torch.bfloat16 else torch.bfloat16
    out_2d = torch.empty((m, n), device=hidden_states.device, dtype=out_dtype)
    if m > 0:
        deepseek_v41_bf16_linear_into(x_2d, weight, out_2d)
    out = out_2d.reshape(*orig_shape[:-1], n)
    return out if out.dtype is hidden_states.dtype else out.to(hidden_states.dtype)


deepseek_v41_bf16_linear_forward._is_canonical_dsv41_bf16_linear = True  # type: ignore[attr-defined]


class _Dsv41RowParallelTreeLinearFn(torch.autograd.Function):
    """Canonical ``tp_tree_leaves`` binary-tree row-parallel linear with fast standard backward."""

    @staticmethod
    def forward(
        ctx: Any,
        hidden_states: torch.Tensor,
        weight: torch.Tensor,
        tp_tree_leaves: int,
        use_fp8: bool,
        use_ue8m0: bool,
        fp8_backward: bool,
    ) -> torch.Tensor:
        orig_shape = hidden_states.shape
        k = int(hidden_states.shape[-1])
        x_2d = hidden_states.reshape(-1, k).contiguous()
        if use_fp8 and x_2d.is_cuda and is_sm100(x_2d.device):
            out_2d = dsv41_fp8_row_parallel_tree_forward(
                x_2d,
                weight,
                tp_tree_leaves=int(tp_tree_leaves),
                use_ue8m0=bool(use_ue8m0),
            )
        else:
            out_2d = dsv41_bf16_row_parallel_tree_forward(
                x_2d,
                weight,
                tp_tree_leaves=int(tp_tree_leaves),
                bf16_linear_fn=deepseek_v41_bf16_linear_forward,
            )
        ctx.x_shape = orig_shape
        ctx.x_dtype = hidden_states.dtype
        ctx.w_dtype = weight.dtype
        ctx.use_fp8 = bool(use_fp8)
        ctx.use_ue8m0 = bool(use_ue8m0)
        ctx.fp8_backward = bool(fp8_backward)
        if ctx.needs_input_grad[0] or ctx.needs_input_grad[1]:
            ctx.save_for_backward(x_2d, weight)
        out = out_2d.reshape(*orig_shape[:-1], int(out_2d.shape[-1]))
        return out if out.dtype is hidden_states.dtype else out.to(hidden_states.dtype)

    @staticmethod
    def backward(ctx: Any, grad_output: torch.Tensor):
        need_x = bool(ctx.needs_input_grad[0])
        need_w = bool(ctx.needs_input_grad[1])
        if not (need_x or need_w):
            return None, None, None, None, None, None
        x_2d, weight = ctx.saved_tensors
        g_2d = grad_output.reshape(-1, int(grad_output.shape[-1])).contiguous()
        if ctx.use_fp8 and ctx.fp8_backward and g_2d.is_cuda and is_sm100(g_2d.device):
            from invariant_kernel.kernels.common.fp8.backward import sm100_fp8_linear_backward

            with torch.cuda.device(g_2d.device):
                dx_2d, dw = sm100_fp8_linear_backward(
                    g_2d.to(torch.bfloat16),
                    x_2d.to(torch.bfloat16),
                    weight,
                    need_x=need_x,
                    need_w=need_w,
                    x_dtype=ctx.x_dtype,
                    w_dtype=ctx.w_dtype,
                )
        else:
            w_bf16 = weight.to(torch.bfloat16).contiguous()
            x_bf16 = x_2d.to(torch.bfloat16)
            g_bf16 = g_2d.to(torch.bfloat16)
            dx_2d = torch.mm(g_bf16, w_bf16).to(ctx.x_dtype) if need_x else None
            dw = torch.mm(g_bf16.t(), x_bf16).to(ctx.w_dtype) if need_w else None
        dx = dx_2d.reshape(ctx.x_shape) if dx_2d is not None else None
        return dx, dw, None, None, None, None


def _dsv41_bf16_linear_mod_forward(self: nn.Linear, hidden_states: torch.Tensor) -> torch.Tensor:
    if self.bias is not None:
        raise RuntimeError("DeepSeek-V4.1 invariant backbone linear does not admit biases")
    tp_leaves = int(getattr(self, "_dsv41_tp_tree_leaves", 1))
    if tp_leaves > 1 and hidden_states.is_cuda:
        return _Dsv41RowParallelTreeLinearFn.apply(
            hidden_states, self.weight, tp_leaves, False, True, False
        )
    return controlled_linear(
        hidden_states,
        self.weight,
        deepseek_v41_bf16_linear_forward,
        allow_cpu_reference=not hidden_states.is_cuda,
    )


def _fp8_weight_eligible(weight: torch.Tensor) -> bool:
    """Return True iff 2D ``[out, in]`` weight satisfies SM100 DeepGEMM FP8 bounds."""
    return weight.ndim == 2 and sm100_fp8_linear_eligible(
        int(weight.shape[1]), int(weight.shape[0])
    )


def _dsv41_fp8_linear_mod_forward(self: nn.Linear, hidden_states: torch.Tensor) -> torch.Tensor:
    if self.bias is not None:
        raise RuntimeError("DeepSeek-V4.1 invariant FP8 linear does not admit biases")
    use_ue8m0 = bool(getattr(self, "_dsv41_fp8_use_ue8m0", True))
    fp8_bwd = bool(getattr(self, "_dsv41_fp8_backward", True))
    tp_leaves = int(getattr(self, "_dsv41_tp_tree_leaves", 1))
    if not (hidden_states.is_cuda and is_sm100(hidden_states.device) and _fp8_weight_eligible(self.weight)):
        return _dsv41_bf16_linear_mod_forward(self, hidden_states)
    if tp_leaves > 1:
        return _Dsv41RowParallelTreeLinearFn.apply(
            hidden_states, self.weight, tp_leaves, True, use_ue8m0, fp8_bwd
        )
    return sm100_fp8_linear_autograd(
        hidden_states,
        self.weight,
        use_ue8m0=use_ue8m0,
        fp8_backward=fp8_bwd,
    )


class _Dsv41FusedQaKvFp8Fn(torch.autograd.Function):
    """Single-quant SM100 FP8 forward & ``dx_accum`` backward for ``(wq_a(x), wkv(x))``.

    Eliminates duplicate ``fp8_quantize_act_1x128(x)`` in forward, shares a single
    ``fp8_quantize_col_128x1_transposed_packed(x)`` for both wgrads in backward, and
    fuses ``d_x = d_qa @ w_qa + d_kv @ w_kv`` via DeepGEMM hardware ``c=dx_accum``
    epilogue (eliminating PyTorch's ``AddBackward0`` fanout kernel on ``x``).
    """

    @staticmethod
    def forward(
        ctx: Any,
        x_2d: torch.Tensor,
        w_qa: torch.Tensor,
        w_kv: torch.Tensor,
        use_ue8m0: bool,
        fp8_backward: bool,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        m = int(x_2d.shape[0])
        if m == 0:
            qa_out = torch.empty((0, int(w_qa.shape[0])), device=x_2d.device, dtype=x_2d.dtype)
            kv_out = torch.empty((0, int(w_kv.shape[0])), device=x_2d.device, dtype=x_2d.dtype)
        else:
            x_fp8, x_scale = fp8_quantize_act_1x128(
                x_2d, use_ue8m0=bool(use_ue8m0), pack_ue8m0=True
            )
            wqa_fp8, wqa_scale = _extract_fp8_weight_pair(w_qa, use_ue8m0=bool(use_ue8m0))
            qa_out = sm100_fp8_linear_forward_prequant(x_fp8, x_scale, wqa_fp8, wqa_scale)
            del wqa_fp8, wqa_scale
            wkv_fp8, wkv_scale = _extract_fp8_weight_pair(w_kv, use_ue8m0=bool(use_ue8m0))
            kv_out = sm100_fp8_linear_forward_prequant(x_fp8, x_scale, wkv_fp8, wkv_scale)
            del x_fp8, x_scale, wkv_fp8, wkv_scale
            if qa_out.dtype is not x_2d.dtype:
                qa_out = qa_out.to(x_2d.dtype)
            if kv_out.dtype is not x_2d.dtype:
                kv_out = kv_out.to(x_2d.dtype)

        ctx.fp8_bwd = bool(fp8_backward)
        ctx.x_dtype = x_2d.dtype
        ctx.w_qa_dtype = w_qa.dtype
        ctx.w_kv_dtype = w_kv.dtype
        if any(ctx.needs_input_grad[:3]):
            ctx.save_for_backward(x_2d, w_qa, w_kv)
        return qa_out, kv_out

    @staticmethod
    def backward(ctx: Any, d_qa: torch.Tensor | None, d_kv: torch.Tensor | None):
        need_x, need_wqa, need_wkv = (bool(ctx.needs_input_grad[i]) for i in range(3))
        if not (need_x or need_wqa or need_wkv):
            return None, None, None, None, None
        x_2d, w_qa, w_kv = ctx.saved_tensors
        m, k_dim = int(x_2d.shape[0]), int(x_2d.shape[1])
        n_qa = int(w_qa.shape[0])
        n_kv = int(w_kv.shape[0])
        if m == 0:
            return (
                torch.zeros_like(x_2d, dtype=ctx.x_dtype) if need_x else None,
                torch.zeros((n_qa, k_dim), dtype=ctx.w_qa_dtype, device=x_2d.device) if need_wqa else None,
                torch.zeros((n_kv, k_dim), dtype=ctx.w_kv_dtype, device=x_2d.device) if need_wkv else None,
                None,
                None,
            )

        x_b = (
            x_2d
            if (x_2d.dtype is torch.bfloat16 and x_2d.is_contiguous())
            else x_2d.to(torch.bfloat16).contiguous()
        )
        d_qa_b = (
            None
            if d_qa is None
            else d_qa.reshape(m, n_qa).to(torch.bfloat16).contiguous()
        )
        d_kv_b = (
            None
            if d_kv is None
            else d_kv.reshape(m, n_kv).to(torch.bfloat16).contiguous()
        )

        dx: torch.Tensor | None = None
        dw_qa: torch.Tensor | None = None
        dw_kv: torch.Tensor | None = None

        if ctx.fp8_bwd:
            from invariant_kernel.kernels.common.fp8.backward import (
                fp8_quantize_col_128x1_transposed_packed,
                sm100_fp8_linear_backward,
            )

            with torch.cuda.device(x_2d.device) if x_2d.is_cuda else contextlib.nullcontext():
                prequant_x_t = (
                    fp8_quantize_col_128x1_transposed_packed(x_b, use_ue8m0=True)
                    if (
                        need_wqa
                        and need_wkv
                        and d_qa_b is not None
                        and d_kv_b is not None
                        and m > _SHARED_EXPERT_FP8_WGRAD_PREQUANT_MIN_M
                        and (m * min(n_qa, n_kv) * k_dim) >= _SHARED_EXPERT_FP8_WGRAD_PREQUANT_MIN_MACS
                    )
                    else None
                )
                if d_qa_b is not None and (need_x or need_wqa):
                    dx, dw_qa = sm100_fp8_linear_backward(
                        d_qa_b,
                        x_b,
                        w_qa,
                        need_x=need_x,
                        need_w=need_wqa,
                        x_dtype=ctx.x_dtype,
                        w_dtype=ctx.w_qa_dtype,
                        prequant_x_t=prequant_x_t,
                    )
                if d_kv_b is not None and (need_x or need_wkv):
                    dx, dw_kv = sm100_fp8_linear_backward(
                        d_kv_b,
                        x_b,
                        w_kv,
                        need_x=need_x,
                        need_w=need_wkv,
                        dx_accum=dx,
                        x_dtype=ctx.x_dtype,
                        w_dtype=ctx.w_kv_dtype,
                        prequant_x_t=prequant_x_t,
                    )
                del prequant_x_t
            return dx, dw_qa, dw_kv, None, None

        w_qa_b = w_qa if w_qa.dtype is torch.bfloat16 else w_qa.to(torch.bfloat16)
        w_kv_b = w_kv if w_kv.dtype is torch.bfloat16 else w_kv.to(torch.bfloat16)
        if d_qa_b is not None:
            if need_wqa:
                dw_qa = torch.mm(d_qa_b.t(), x_b).to(ctx.w_qa_dtype)
            if need_x:
                dx = torch.mm(d_qa_b, w_qa_b)
        if d_kv_b is not None:
            if need_wkv:
                dw_kv = torch.mm(d_kv_b.t(), x_b).to(ctx.w_kv_dtype)
            if need_x:
                if dx is not None and dx.dtype is torch.bfloat16 and dx.is_contiguous():
                    torch.addmm(dx, d_kv_b, w_kv_b, out=dx)
                else:
                    dx_kv = torch.mm(d_kv_b, w_kv_b)
                    dx = dx_kv if dx is None else (dx + dx_kv)
        if dx is not None and dx.dtype is not ctx.x_dtype:
            dx = dx.to(ctx.x_dtype)
        return dx, dw_qa, dw_kv, None, None


_Dsv41RMSNormFn, _Dsv41FusedAddRMSNormFn = make_sm100_rms_norm_fns(
    zero_centered=False,
    use_rsqrt=True,
    use_gemma_sum=True,
    error_prefix="DeepSeek-V4.1",
    required_widths=(128, 512, 1280, 5120),
)


def _dsv41_rms_norm_mod_forward(self: nn.Module, hidden_states: torch.Tensor) -> torch.Tensor:
    eps = float(getattr(self, "eps", getattr(self, "variance_epsilon", DSV41_NORM_EPS)))
    return _Dsv41RMSNormFn.apply(hidden_states, self.weight, eps)


# ---------------------------------------------------------------------------
# Dual RoPE Cache (CPU-FP32 inv_freq, SWA base theta vs Compressed YaRN theta)
# ---------------------------------------------------------------------------

_ROPE_CACHE_LOCK = threading.Lock()
_ROPE_CACHE: dict[tuple[torch.device, int, float, int, float, float, float, int], torch.Tensor] = {}


def _get_dsv41_rope_cache(
    device: torch.device,
    min_seqlen: int,
    *,
    rotary_dim: int,
    rope_theta: float,
    original_max_pos: int,
    rope_factor: float,
    beta_fast: float,
    beta_slow: float,
) -> torch.Tensor:
    cap = _ROPE_INITIAL_CAP
    if min_seqlen > cap:
        cap = ((int(min_seqlen) + _ROPE_GROWTH_STEP - 1) // _ROPE_GROWTH_STEP) * _ROPE_GROWTH_STEP
    key = (
        device,
        int(rotary_dim),
        float(rope_theta),
        int(original_max_pos),
        float(rope_factor),
        float(beta_fast),
        float(beta_slow),
        cap,
    )
    with _ROPE_CACHE_LOCK:
        cached = _ROPE_CACHE.get(key)
        if cached is not None:
            if cached.is_inference():
                with torch.inference_mode(False), torch.no_grad():
                    cached = cached.clone()
                    _ROPE_CACHE[key] = cached
            return cached
        with torch.inference_mode(False), torch.no_grad():
            table = dsv41_build_rope_cos_sin_cache(
                max_position_embeddings=cap,
                rotary_dim=int(rotary_dim),
                rope_theta=float(rope_theta),
                original_max_position_embeddings=int(original_max_pos),
                factor=float(rope_factor),
                beta_fast=float(beta_fast),
                beta_slow=float(beta_slow),
                device=device,
                dtype=torch.float32,
            )
        _ROPE_CACHE[key] = table
        return table


# ---------------------------------------------------------------------------
# Pass-1 -> Pass-2 Weak-Keyed Activation-Checkpointing Indexer Skip Cache
# ---------------------------------------------------------------------------

_CHECKPOINT_INDEXER_LOCK = threading.Lock()
_CHECKPOINT_INDEXER_CACHES: weakref.WeakKeyDictionary[Any, Dsv41IndexerPass2Cache] = (
    weakref.WeakKeyDictionary()
)


def _get_checkpoint_indexer_cache(frame: Any, *, create: bool) -> Dsv41IndexerPass2Cache | None:
    with _CHECKPOINT_INDEXER_LOCK:
        cache = _CHECKPOINT_INDEXER_CACHES.get(frame)
        if cache is None and create:
            cache = Dsv41IndexerPass2Cache()
            _CHECKPOINT_INDEXER_CACHES[frame] = cache
        return cache


# ---------------------------------------------------------------------------
# Pass-1 -> Pass-2 Weak-Keyed Activation-Checkpointing Engram Embed Cache
# ---------------------------------------------------------------------------
# Caches the frozen ``torch.no_grad()`` Engram embedding lookup output
# (``[T, n_hash_cols * head_dim]`` in ``h.dtype``) produced in Pass-1 forward so
# Pass-2 grad-ckpt recomputation skips the second 32-rank cross-node ``all_to_all``
# on L1 & L14 (2x fewer cross-node Engram collectives, 0-ULP identical). Entries
# are popped immediately on Pass-2 hit and weak-keyed by ``_CheckpointFrame`` so
# exceptions, eval mode, or abandoned forwards never leak memory.

_CHECKPOINT_ENGRAM_EMBED_LOCK = threading.Lock()
_CHECKPOINT_ENGRAM_EMBED_CACHE: weakref.WeakKeyDictionary[Any, dict[int, torch.Tensor]] = (
    weakref.WeakKeyDictionary()
)


def _store_checkpoint_engram_embed(frame: Any, mod_id: int, raw_embed: torch.Tensor) -> None:
    with _CHECKPOINT_ENGRAM_EMBED_LOCK:
        per_mod = _CHECKPOINT_ENGRAM_EMBED_CACHE.get(frame)
        if per_mod is None:
            per_mod = {}
            _CHECKPOINT_ENGRAM_EMBED_CACHE[frame] = per_mod
        per_mod[mod_id] = raw_embed


def _pop_checkpoint_engram_embed(frame: Any, mod_id: int) -> torch.Tensor | None:
    with _CHECKPOINT_ENGRAM_EMBED_LOCK:
        per_mod = _CHECKPOINT_ENGRAM_EMBED_CACHE.get(frame)
        if per_mod is None:
            return None
        cached = per_mod.pop(mod_id, None)
        if not per_mod:
            _CHECKPOINT_ENGRAM_EMBED_CACHE.pop(frame, None)
        return cached


def _dsv41_build_comp_global_topk(
    doc_local_topk: torch.Tensor,
    cu_seqlens_q: torch.Tensor,
    cu_seqlens_c: torch.Tensor,
    t_total: int,
) -> torch.Tensor:
    """Convert doc-local compressed KV top-k indices to global ``kv_all`` indices once per index-source."""
    comp_idxs_i32 = dsv41_unpack_topk_indices_int32(doc_local_topk)
    num_docs = int(cu_seqlens_q.shape[0]) - 1
    if num_docs <= 1:
        return torch.where(comp_idxs_i32 >= 0, comp_idxs_i32 + t_total, -1)
    doc_lens = (cu_seqlens_q[1:] - cu_seqlens_q[:-1]).to(torch.int64)
    doc_c_offsets = torch.repeat_interleave(
        cu_seqlens_c[:-1].to(torch.int32),
        doc_lens,
        output_size=t_total,
    )
    return torch.where(
        comp_idxs_i32 >= 0,
        comp_idxs_i32 + (t_total + doc_c_offsets.unsqueeze(-1)),
        -1,
    )


# ---------------------------------------------------------------------------
# Clamped SwiGLU Shared Expert (swiglu_limit=10.0) Forward & Exact Backward
# ---------------------------------------------------------------------------


_CLAMPED_SWIGLU_CHUNK_ROWS: int = 16_384
_SHARED_EXPERT_FP8_WGRAD_PREQUANT_MIN_M: int = 512
_SHARED_EXPERT_FP8_WGRAD_PREQUANT_MIN_MACS: int = 64_000_000_000


def _dsv41_clamped_swiglu_fwd_chunk(
    gate: torch.Tensor,
    up: torch.Tensor,
    swiglu_limit: float,
) -> torch.Tensor:
    g_f = gate.float()
    u_f = up.float()
    if swiglu_limit > 0.0:
        lim = float(swiglu_limit)
        g_f = g_f.clamp(max=lim)
        u_f = u_f.clamp(min=-lim, max=lim)
    return (F.silu(g_f) * u_f).to(gate.dtype)


def _dsv41_clamped_swiglu_fwd_ref(
    gate: torch.Tensor,
    up: torch.Tensor,
    swiglu_limit: float,
) -> torch.Tensor:
    if gate.ndim == 2 and int(gate.shape[0]) > _CLAMPED_SWIGLU_CHUNK_ROWS:
        m = int(gate.shape[0])
        out = torch.empty_like(gate)
        for start in range(0, m, _CLAMPED_SWIGLU_CHUNK_ROWS):
            end = min(start + _CLAMPED_SWIGLU_CHUNK_ROWS, m)
            out[start:end] = _dsv41_clamped_swiglu_fwd_chunk(
                gate[start:end], up[start:end], swiglu_limit
            )
        return out
    return _dsv41_clamped_swiglu_fwd_chunk(gate, up, swiglu_limit)


def _dsv41_clamped_swiglu_bwd_chunk(
    grad_act: torch.Tensor,
    gate: torch.Tensor,
    up: torch.Tensor,
    swiglu_limit: float,
) -> tuple[torch.Tensor, torch.Tensor]:
    ga = grad_act.float()
    g_raw = gate.float()
    u_raw = up.float()
    if swiglu_limit > 0.0:
        lim = float(swiglu_limit)
        g_c = g_raw.clamp(max=lim)
        u_c = u_raw.clamp(min=-lim, max=lim)
        g_mask = (g_raw <= lim).to(torch.float32)
        u_mask = ((u_raw >= -lim) & (u_raw <= lim)).to(torch.float32)
    else:
        g_c = g_raw
        u_c = u_raw
        g_mask = None
        u_mask = None
    sig = torch.sigmoid(g_c)
    silu_g = g_c * sig
    d_silu_g = sig * (1.0 + g_c * (1.0 - sig))
    d_gate = ga * u_c * d_silu_g
    d_up = ga * silu_g
    if g_mask is not None:
        d_gate = d_gate * g_mask
        d_up = d_up * u_mask
    return d_gate.to(gate.dtype), d_up.to(up.dtype)


def _dsv41_clamped_swiglu_bwd_ref(
    grad_act: torch.Tensor,
    gate: torch.Tensor,
    up: torch.Tensor,
    swiglu_limit: float,
) -> tuple[torch.Tensor, torch.Tensor]:
    if grad_act.ndim == 2 and int(grad_act.shape[0]) > _CLAMPED_SWIGLU_CHUNK_ROWS:
        m = int(grad_act.shape[0])
        d_gate = torch.empty_like(gate)
        d_up = torch.empty_like(up)
        for start in range(0, m, _CLAMPED_SWIGLU_CHUNK_ROWS):
            end = min(start + _CLAMPED_SWIGLU_CHUNK_ROWS, m)
            dg_c, du_c = _dsv41_clamped_swiglu_bwd_chunk(
                grad_act[start:end], gate[start:end], up[start:end], swiglu_limit
            )
            d_gate[start:end] = dg_c
            d_up[start:end] = du_c
        return d_gate, d_up
    return _dsv41_clamped_swiglu_bwd_chunk(grad_act, gate, up, swiglu_limit)


def _dsv41_shared_expert_fp8_bwd_eligible(x: torch.Tensor, h_dim: int, inter: int) -> bool:
    """Return True when shared-expert backward satisfies SM100 FP8 NN/NT bounds."""
    return bool(
        x.is_cuda
        and is_sm100(x.device)
        and h_dim >= 128
        and inter >= 128
        and (h_dim & 127) == 0
        and (inter & 127) == 0
    )


def _dsv41_shared_expert_fwd_core(
    x_2d: torch.Tensor,
    w1: torch.Tensor,
    w3: torch.Tensor,
    w2: torch.Tensor,
    *,
    swiglu_limit: float,
    use_fp8: bool,
    use_ue8m0: bool,
    save_intermediates: bool,
    down_tp_tree_leaves: int = 1,
) -> tuple[torch.Tensor, torch.Tensor | None, torch.Tensor | None, torch.Tensor | None]:
    m = int(x_2d.shape[0])
    out_dim = int(w2.shape[0])
    inter = int(w1.shape[0])
    dev = x_2d.device
    if m == 0:
        empty_out = torch.empty((0, out_dim), device=dev, dtype=torch.bfloat16)
        if save_intermediates:
            empty_i = torch.empty((0, inter), device=dev, dtype=torch.bfloat16)
            return empty_out, empty_i, empty_i, empty_i
        return empty_out, None, None, None

    if (
        use_fp8
        and x_2d.is_cuda
        and is_sm100(dev)
        and _fp8_weight_eligible(w1)
        and _fp8_weight_eligible(w3)
        and _fp8_weight_eligible(w2)
    ):
        x_fp8, x_scale = fp8_quantize_act_1x128(x_2d, use_ue8m0=use_ue8m0, pack_ue8m0=True)
        w1_fp8, w1_scale = _extract_fp8_weight_pair(w1, use_ue8m0=use_ue8m0)
        gate = sm100_fp8_linear_forward_prequant(x_fp8, x_scale, w1_fp8, w1_scale)
        del w1_fp8, w1_scale
        w3_fp8, w3_scale = _extract_fp8_weight_pair(w3, use_ue8m0=use_ue8m0)
        up = sm100_fp8_linear_forward_prequant(x_fp8, x_scale, w3_fp8, w3_scale)
        del x_fp8, x_scale, w3_fp8, w3_scale

        if down_tp_tree_leaves > 1 or not use_ue8m0:
            act = _dsv41_clamped_swiglu_fwd_ref(gate, up, swiglu_limit)
            if down_tp_tree_leaves > 1:
                out = dsv41_fp8_row_parallel_tree_forward(
                    act, w2, tp_tree_leaves=down_tp_tree_leaves, use_ue8m0=use_ue8m0
                )
            else:
                w2_fp8, w2_scale = _extract_fp8_weight_pair(w2, use_ue8m0=use_ue8m0)
                out = sm100_fp8_linear_forward(act, w2_fp8, w2_scale, use_ue8m0=use_ue8m0)
                del w2_fp8, w2_scale
        else:
            act_fp8, act_scale, act = dsv41_shared_clamped_swiglu_quant_fwd(
                gate,
                up,
                swiglu_limit=float(swiglu_limit),
                emit_bf16_act=bool(save_intermediates),
            )
            w2_fp8, w2_scale = _extract_fp8_weight_pair(w2, use_ue8m0=True)
            out = sm100_fp8_linear_forward_prequant(act_fp8, act_scale, w2_fp8, w2_scale)
            del act_fp8, act_scale, w2_fp8, w2_scale
        if not save_intermediates:
            del gate, up
            return out, None, None, None
        return out, gate, up, act

    gate = deepseek_v41_bf16_linear_forward(x_2d, w1)
    up = deepseek_v41_bf16_linear_forward(x_2d, w3)
    act = _dsv41_clamped_swiglu_fwd_ref(gate, up, swiglu_limit)
    if down_tp_tree_leaves > 1 and x_2d.is_cuda:
        out = dsv41_bf16_row_parallel_tree_forward(
            act, w2, tp_tree_leaves=down_tp_tree_leaves, bf16_linear_fn=deepseek_v41_bf16_linear_forward
        )
    else:
        out = deepseek_v41_bf16_linear_forward(act, w2)
    if save_intermediates:
        return out, gate, up, act
    return out, None, None, None


def _dsv41_shared_expert_bwd_core(
    grad_bf16: torch.Tensor,
    x_c: torch.Tensor,
    gate: torch.Tensor,
    up: torch.Tensor,
    act: torch.Tensor,
    w1: torch.Tensor,
    w3: torch.Tensor,
    w2: torch.Tensor,
    *,
    swiglu_limit: float,
    needs: tuple[bool, bool, bool, bool],
    x_dtype: torch.dtype,
    w1_dtype: torch.dtype,
    w3_dtype: torch.dtype,
    w2_dtype: torch.dtype,
    use_fp8: bool = False,
) -> tuple[torch.Tensor | None, torch.Tensor | None, torch.Tensor | None, torch.Tensor | None]:
    need_x, need_w1, need_w3, need_w2 = needs
    if not (need_x or need_w1 or need_w3 or need_w2):
        return None, None, None, None

    h_dim = int(x_c.shape[-1])
    inter = int(gate.shape[-1])
    m = int(x_c.shape[0])
    if use_fp8 and _dsv41_shared_expert_fp8_bwd_eligible(x_c, h_dim, inter):
        from invariant_kernel.kernels.common.fp8.backward import (
            fp8_quantize_col_128x1_transposed_packed,
            sm100_fp8_linear_backward,
        )

        x_b = x_c if (x_c.dtype is torch.bfloat16 and x_c.is_contiguous()) else x_c.to(torch.bfloat16).contiguous()
        g_b = (
            grad_bf16
            if (grad_bf16.dtype is torch.bfloat16 and grad_bf16.is_contiguous())
            else grad_bf16.to(torch.bfloat16).contiguous()
        )
        a_b = act if (act.dtype is torch.bfloat16 and act.is_contiguous()) else act.to(torch.bfloat16).contiguous()

        need_upper = need_x or need_w1 or need_w3
        d_act, dw2 = sm100_fp8_linear_backward(
            g_b,
            a_b,
            w2,
            need_x=need_upper,
            need_w=need_w2,
            x_dtype=torch.bfloat16,
            w_dtype=w2_dtype,
        )
        if not need_upper:
            return None, None, None, dw2
        assert d_act is not None

        d_gate, d_up = dsv41_shared_clamped_swiglu_bwd(
            d_act, gate, up, swiglu_limit=float(swiglu_limit)
        )
        del d_act
        d_gate_b = (
            d_gate
            if (d_gate.dtype is torch.bfloat16 and d_gate.is_contiguous())
            else d_gate.to(torch.bfloat16).contiguous()
        )
        d_up_b = (
            d_up
            if (d_up.dtype is torch.bfloat16 and d_up.is_contiguous())
            else d_up.to(torch.bfloat16).contiguous()
        )
        del d_gate, d_up

        prequant_x_t = (
            fp8_quantize_col_128x1_transposed_packed(x_b, use_ue8m0=True)
            if (
                need_w1
                and need_w3
                and m > _SHARED_EXPERT_FP8_WGRAD_PREQUANT_MIN_M
                and (m * inter * h_dim) >= _SHARED_EXPERT_FP8_WGRAD_PREQUANT_MIN_MACS
            )
            else None
        )
        dx, dw1 = sm100_fp8_linear_backward(
            d_gate_b,
            x_b,
            w1,
            need_x=need_x,
            need_w=need_w1,
            x_dtype=x_dtype,
            w_dtype=w1_dtype,
            prequant_x_t=prequant_x_t,
        )
        del d_gate_b
        dx, dw3 = sm100_fp8_linear_backward(
            d_up_b,
            x_b,
            w3,
            need_x=need_x,
            need_w=need_w3,
            dx_accum=dx,
            x_dtype=x_dtype,
            w_dtype=w3_dtype,
            prequant_x_t=prequant_x_t,
        )
        del d_up_b, prequant_x_t
        return dx, dw1, dw3, dw2

    x_b = x_c if x_c.dtype is torch.bfloat16 else x_c.to(torch.bfloat16)
    g_b = grad_bf16 if grad_bf16.dtype is torch.bfloat16 else grad_bf16.to(torch.bfloat16)
    a_b = act if act.dtype is torch.bfloat16 else act.to(torch.bfloat16)
    w2_b = w2 if w2.dtype is torch.bfloat16 else w2.to(torch.bfloat16)

    dw2 = torch.mm(g_b.t(), a_b).to(w2_dtype) if need_w2 else None
    if not (need_x or need_w1 or need_w3):
        return None, None, None, dw2

    d_act = torch.mm(g_b, w2_b)
    d_gate, d_up = dsv41_shared_clamped_swiglu_bwd(
        d_act, gate, up, swiglu_limit=float(swiglu_limit)
    )
    del d_act
    d_gate_b = d_gate.to(torch.bfloat16)
    d_up_b = d_up.to(torch.bfloat16)
    del d_gate, d_up

    dw1 = torch.mm(d_gate_b.t(), x_b).to(w1_dtype) if need_w1 else None
    dw3 = torch.mm(d_up_b.t(), x_b).to(w3_dtype) if need_w3 else None
    dx = None
    if need_x:
        w1_b = w1 if w1.dtype is torch.bfloat16 else w1.to(torch.bfloat16)
        w3_b = w3 if w3.dtype is torch.bfloat16 else w3.to(torch.bfloat16)
        dx = (torch.mm(d_gate_b, w1_b) + torch.mm(d_up_b, w3_b)).to(x_dtype)
    return dx, dw1, dw3, dw2


class _Dsv41SharedExpertFn(torch.autograd.Function):
    @staticmethod
    def forward(
        ctx: Any,
        x_2d: torch.Tensor,
        w1: torch.Tensor,
        w3: torch.Tensor,
        w2: torch.Tensor,
        swiglu_limit: float,
        use_fp8: bool,
        use_ue8m0: bool,
        down_tp_tree_leaves: int,
        fp8_backward: bool = True,
    ) -> torch.Tensor:
        save = any(ctx.needs_input_grad[:4])
        out, gate, up, act = _dsv41_shared_expert_fwd_core(
            x_2d,
            w1,
            w3,
            w2,
            swiglu_limit=float(swiglu_limit),
            use_fp8=bool(use_fp8),
            use_ue8m0=bool(use_ue8m0),
            save_intermediates=save,
            down_tp_tree_leaves=int(down_tp_tree_leaves),
        )
        ctx.swiglu_limit = float(swiglu_limit)
        ctx.use_fp8_bwd = bool(use_fp8 and fp8_backward)
        ctx.x_dtype = x_2d.dtype
        ctx.w1_dtype = w1.dtype
        ctx.w3_dtype = w3.dtype
        ctx.w2_dtype = w2.dtype
        if save:
            assert gate is not None and up is not None and act is not None
            ctx.save_for_backward(x_2d, gate, up, act, w1, w3, w2)
        return out if out.dtype is x_2d.dtype else out.to(x_2d.dtype)

    @staticmethod
    def backward(ctx: Any, grad_output: torch.Tensor):
        needs = tuple(bool(ctx.needs_input_grad[i]) for i in range(4))
        if not any(needs):
            return None, None, None, None, None, None, None, None, None
        x_2d, gate, up, act, w1, w3, w2 = ctx.saved_tensors
        g_2d = grad_output.reshape(-1, int(grad_output.shape[-1])).to(torch.bfloat16).contiguous()
        with torch.cuda.device(g_2d.device) if g_2d.is_cuda else contextlib.nullcontext():
            dx, dw1, dw3, dw2 = _dsv41_shared_expert_bwd_core(
                g_2d,
                x_2d,
                gate,
                up,
                act,
                w1,
                w3,
                w2,
                swiglu_limit=ctx.swiglu_limit,
                needs=needs,  # type: ignore[arg-type]
                x_dtype=ctx.x_dtype,
                w1_dtype=ctx.w1_dtype,
                w3_dtype=ctx.w3_dtype,
                w2_dtype=ctx.w2_dtype,
                use_fp8=ctx.use_fp8_bwd,
            )
        return dx, dw1, dw3, dw2, None, None, None, None, None


# ---------------------------------------------------------------------------
# Topology-Invariant EP All-to-All FP8 MoE (4-wave SymmP2P, K=6, swiglu_limit=10.0)
# ---------------------------------------------------------------------------

_SHARED_BWD_OVERLAP_LOCK = threading.Lock()
_SHARED_BWD_OVERLAP_CTX: dict[
    torch.device, tuple[torch.cuda.Stream, torch.cuda.Event, torch.cuda.Event]
] = {}


def _get_dsv41_shared_bwd_overlap_ctx(
    device: torch.device,
) -> tuple[torch.cuda.Stream, torch.cuda.Event, torch.cuda.Event]:
    with _SHARED_BWD_OVERLAP_LOCK:
        ctx = _SHARED_BWD_OVERLAP_CTX.get(device)
        if ctx is None:
            with torch.cuda.device(device):
                ctx = (
                    torch.cuda.Stream(device=device),
                    torch.cuda.Event(enable_timing=False),
                    torch.cuda.Event(enable_timing=False),
                )
            _SHARED_BWD_OVERLAP_CTX[device] = ctx
        return ctx


def _resolve_dsv41_wo_b_tp_tree_leaves(
    requested: int,
    in_features: int,
    out_features: int,
    *,
    use_fp8: bool,
) -> int:
    """Resolve canonical ``wo_b`` row-parallel leaf count matching Stage-2A vLLM.

    Stage-2A vLLM replays ``8 // tp_size`` local virtual leaves on top of physical
    ``tp_size in {1, 2, 4, 8}`` so total leaves = ``8`` whenever eligible
    (``in_features % 8 == 0``, plus ``(in_features // 8) % 128 == 0`` and
    ``out_features >= 64, out_features % 64 == 0`` under FP8 W8A8).
    """
    req = int(requested)
    if req > 0:
        return req
    if in_features > 0 and (in_features % 8) == 0:
        if (not use_fp8) or (
            ((in_features // 8) % 128) == 0
            and out_features >= 64
            and (out_features % 64) == 0
        ):
            return 8
    return 1


def _resolve_dsv41_ep_tree_leaves(requested: int, num_experts: int) -> int:
    """Resolve canonical DeepSeek-V4.1 ``K=6`` EP-tree leaf count (default 8 when divisible)."""
    req = int(requested)
    if req > 0:
        return req
    n_exp = int(num_experts)
    for cand in (8, 4, 2):
        if n_exp > 0 and (n_exp % cand) == 0:
            return cand
    return 0


def deepseek_v41_fp8_ep_all2all_moe(
    x: torch.Tensor,
    w13: torch.Tensor,
    w2: torch.Tensor,
    topk_weights: torch.Tensor,
    topk_ids: torch.Tensor,
    ep_group: dist.ProcessGroup | None,
    *,
    swiglu_limit: float = DEEPSEEK_V41_SWIGLU_LIMIT,
    use_ue8m0: bool = True,
    use_symm_p2p: bool = True,
    shared_w1: torch.Tensor | None = None,
    shared_w3: torch.Tensor | None = None,
    shared_w2: torch.Tensor | None = None,
    shared_use_fp8: bool = True,
    shared_fp8_backward: bool = True,
    ep_tree_leaves: int = 0,
    shared_down_tp_tree_leaves: int = 1,
) -> torch.Tensor:
    """Topology-invariant 0-ULP FP8 W8A8 EP All-to-All MoE for DeepSeek-V4.1 (K=6, swiglu_limit=10.0)."""
    from invariant_kernel.kernels.common.moe.ep_all2all import (
        ep_all2all_moe,
        ep_all2all_moe_forward,
    )

    if not x.is_cuda or not is_sm100(x.device):
        raise RuntimeError("DeepSeek-V4.1 FP8 EP All-to-All MoE requires SM100/B200 CUDA tensors")

    x_dtype = x.dtype
    x_c = x if (x.dtype is torch.bfloat16 and x.is_contiguous()) else x.to(torch.bfloat16).contiguous()
    w13_local = w13.to_local() if hasattr(w13, "to_local") else w13
    w2_local = w2.to_local() if hasattr(w2, "to_local") else w2
    w13_b = w13_local if _is_fp8_weight_wrapper(w13_local) else local_expert_bf16(w13)
    w2_b = w2_local if _is_fp8_weight_wrapper(w2_local) else local_expert_bf16(w2)
    w_f32 = (
        topk_weights
        if (topk_weights.dtype is torch.float32 and topk_weights.is_contiguous())
        else topk_weights.to(torch.float32).contiguous()
    )
    ids_i32 = (
        topk_ids
        if (topk_ids.dtype is torch.int32 and topk_ids.is_contiguous())
        else topk_ids.to(torch.int32).contiguous()
    )

    ep_world = (
        int(dist.get_world_size(ep_group))
        if (ep_group is not None and dist.is_available() and dist.is_initialized())
        else 1
    )
    leaves = _resolve_dsv41_ep_tree_leaves(int(ep_tree_leaves), ep_world * int(w13_b.shape[0]))
    combine_fn = None

    has_shared = shared_w1 is not None and shared_w3 is not None and shared_w2 is not None
    grad_inputs: tuple[torch.Tensor, ...] = (
        (x_c, w13_b, w2_b, w_f32, shared_w1, shared_w3, shared_w2)
        if has_shared
        else (x_c, w13_b, w2_b, w_f32)
    )
    need_grad = torch.is_grad_enabled() and any(t.requires_grad for t in grad_inputs)

    shared_mlp_fn = None
    shared_bwd_vjp_fn = None
    shared_bwd_overlap_ctx = None
    shared_bwd_params: tuple[torch.Tensor, ...] = ()
    lim = float(swiglu_limit)

    if has_shared:
        assert shared_w1 is not None and shared_w3 is not None and shared_w2 is not None
        s1_ref, s3_ref, s2_ref = shared_w1, shared_w3, shared_w2
        sh_fp8 = bool(shared_use_fp8)
        sh_fp8_bwd = bool(shared_use_fp8 and shared_fp8_backward)
        sh_ue8m0 = bool(use_ue8m0)
        sh_tp_leaves = int(shared_down_tp_tree_leaves)

        def _shared_mlp_fn():
            out_s, g_s, u_s, a_s = _dsv41_shared_expert_fwd_core(
                x_c.detach(),
                s1_ref.detach(),
                s3_ref.detach(),
                s2_ref.detach(),
                swiglu_limit=lim,
                use_fp8=sh_fp8,
                use_ue8m0=sh_ue8m0,
                save_intermediates=need_grad,
                down_tp_tree_leaves=sh_tp_leaves,
            )
            if need_grad:
                assert g_s is not None and u_s is not None and a_s is not None
                return out_s, (g_s, u_s, a_s)
            return out_s

        shared_mlp_fn = _shared_mlp_fn
        if need_grad:
            s1_dtype, s3_dtype, s2_dtype = s1_ref.dtype, s3_ref.dtype, s2_ref.dtype

            def _shared_bwd_vjp(
                x_sh: torch.Tensor,
                sw1: torch.Tensor,
                sw3: torch.Tensor,
                sw2: torch.Tensor,
                sh_gate: torch.Tensor,
                sh_up: torch.Tensor,
                sh_act: torch.Tensor,
                grad_out: torch.Tensor,
                needs_sh: tuple[bool, ...],
            ) -> tuple[torch.Tensor | None, ...]:
                g_bf16 = (
                    grad_out
                    if (grad_out.dtype is torch.bfloat16 and grad_out.is_contiguous())
                    else grad_out.to(torch.bfloat16).contiguous()
                )
                return _dsv41_shared_expert_bwd_core(
                    g_bf16,
                    x_sh,
                    sh_gate,
                    sh_up,
                    sh_act,
                    sw1,
                    sw3,
                    sw2,
                    swiglu_limit=lim,
                    needs=(
                        bool(needs_sh[0]),
                        bool(needs_sh[1]),
                        bool(needs_sh[2]),
                        bool(needs_sh[3]),
                    ),
                    x_dtype=torch.bfloat16,
                    w1_dtype=s1_dtype,
                    w3_dtype=s3_dtype,
                    w2_dtype=s2_dtype,
                    use_fp8=sh_fp8_bwd,
                )

            shared_bwd_vjp_fn = _shared_bwd_vjp
            shared_bwd_params = (s1_ref, s3_ref, s2_ref)
            shared_bwd_overlap_ctx = _get_dsv41_shared_bwd_overlap_ctx(x_c.device)

    if need_grad:
        out = ep_all2all_moe(
            x_c,
            w13_b,
            w2_b,
            w_f32,
            ids_i32,
            ep_group=ep_group,
            use_symm_p2p=bool(use_symm_p2p),
            ep_tree_leaves=leaves,
            shared_bwd_vjp_fn=shared_bwd_vjp_fn,
            shared_bwd_overlap_ctx=shared_bwd_overlap_ctx,
            shared_bwd_params=shared_bwd_params,
            fp8_w8a8=True,
            fp8_use_ue8m0=bool(use_ue8m0),
            fp8_backward=True,
            combine_fn=combine_fn,
            shared_mlp_fn=shared_mlp_fn,
            swiglu_limit=lim,
        )
    else:
        out = ep_all2all_moe_forward(
            x_c,
            w13_b,
            w2_b,
            w_f32,
            ids_i32,
            ep_group=ep_group,
            use_symm_p2p=bool(use_symm_p2p),
            ep_tree_leaves=leaves,
            fp8_w8a8=True,
            fp8_use_ue8m0=bool(use_ue8m0),
            combine_fn=combine_fn,
            shared_mlp_fn=shared_mlp_fn,
            swiglu_limit=lim,
        )
    return out if out.dtype is x_dtype else out.to(x_dtype)


def _reduce_slots_fp32_to_bf16(masked_slots: torch.Tensor) -> torch.Tensor:
    """Reduce ``[M, K, H]`` FP32 weighted slots to BF16 matching Stage-2A & SM100 combine at 0-ULP."""
    top_k = int(masked_slots.shape[1])
    if top_k == 6:
        s0 = masked_slots[:, 0, :]
        s1 = masked_slots[:, 1, :]
        s2 = masked_slots[:, 2, :]
        s3 = masked_slots[:, 3, :]
        s4 = masked_slots[:, 4, :]
        s5 = masked_slots[:, 5, :]
        acc = ((s0 + s1) + (s2 + s3)) + (s4 + s5)
    else:
        acc = masked_slots[:, 0, :]
        for k_idx in range(1, top_k):
            acc = acc + masked_slots[:, k_idx, :]
    return torch.where(acc == 0.0, torch.zeros_like(acc), acc).to(torch.bfloat16)


def _combine_k6_slots_ep_tree_ref(
    y_slots: torch.Tensor,
    topk_ids: torch.Tensor,
    topk_weights: torch.Tensor,
    *,
    num_local_experts: int,
    ep_tree_leaves: int,
    expert_offset: int,
) -> torch.Tensor:
    """Bit-exact canonical ``K=6`` virtual-EP leaf-tree combine matching Stage-2A vLLM."""
    m, top_k = int(topk_ids.shape[0]), int(topk_ids.shape[1])
    h = int(y_slots.shape[-1])
    if m == 0:
        return torch.empty((0, h), device=y_slots.device, dtype=torch.bfloat16)

    ids_i64 = topk_ids.to(device=y_slots.device, dtype=torch.int64)
    local_e = int(num_local_experts)
    offset = int(expert_offset)
    local_mask = (ids_i64 >= offset) & (ids_i64 < offset + local_e)
    y_3d = y_slots.reshape(m, top_k, h).to(torch.float32)
    w_3d = topk_weights.to(device=y_slots.device, dtype=torch.float32).unsqueeze(-1)
    zeros_slots = torch.zeros((m, top_k, h), device=y_slots.device, dtype=torch.float32)
    weighted_f32 = torch.where(local_mask.unsqueeze(-1), y_3d * w_3d, zeros_slots)

    leaves = int(ep_tree_leaves)
    if leaves in (2, 4, 8) and top_k == 6 and local_e >= leaves and (local_e % leaves) == 0:
        experts_per_leaf = local_e // leaves
        leaf_tensors: list[torch.Tensor] = []
        for leaf in range(leaves):
            lo = offset + leaf * experts_per_leaf
            hi = lo + experts_per_leaf
            leaf_mask = (ids_i64 >= lo) & (ids_i64 < hi)
            leaf_slots = torch.where(leaf_mask.unsqueeze(-1), weighted_f32, zeros_slots)
            leaf_tensors.append(_reduce_slots_fp32_to_bf16(leaf_slots))
        return dsv41_canonical_bf16_tree_reduce(leaf_tensors)

    return _reduce_slots_fp32_to_bf16(weighted_f32)


class _Dsv41CombineK6EpTreeFn(torch.autograd.Function):
    """Autograd-aware 0-ULP ``K=6`` canonical EP-tree combine (SM100 Triton + CPU exact ref)."""

    @staticmethod
    def forward(
        ctx: Any,
        y_slots: torch.Tensor,
        topk_ids: torch.Tensor,
        topk_weights: torch.Tensor,
        num_local_experts: int,
        ep_tree_leaves: int,
        expert_offset: int,
    ) -> torch.Tensor:
        m, top_k = int(topk_ids.shape[0]), int(topk_ids.shape[1])
        h = int(y_slots.shape[-1])
        local_e = int(num_local_experts)
        leaves = int(ep_tree_leaves)
        offset = int(expert_offset)
        y_dtype = y_slots.dtype
        w_dtype = topk_weights.dtype

        ctx.m = m
        ctx.top_k = top_k
        ctx.h = h
        ctx.num_local_experts = local_e
        ctx.expert_offset = offset
        ctx.y_dtype = y_dtype
        ctx.w_dtype = w_dtype
        if ctx.needs_input_grad[0] or ctx.needs_input_grad[2]:
            ctx.save_for_backward(y_slots, topk_ids, topk_weights)

        if m == 0:
            return torch.empty((0, h), device=y_slots.device, dtype=y_dtype)

        if (
            leaves in (2, 4, 8)
            and top_k == 6
            and local_e >= leaves
            and (local_e % leaves) == 0
            and y_slots.is_cuda
            and is_sm100(y_slots.device)
        ):
            y_bf16 = (
                y_slots
                if (y_slots.dtype is torch.bfloat16 and y_slots.is_contiguous())
                else y_slots.to(torch.bfloat16).contiguous()
            )
            out = dsv41_combine_k6_ep_tree(
                y_bf16,
                None,
                topk_ids.to(torch.int32).contiguous(),
                topk_weights.to(torch.float32).contiguous(),
                num_experts=local_e,
                ep_tree_leaves=leaves,
                expert_offset=offset,
            )
        else:
            out = _combine_k6_slots_ep_tree_ref(
                y_slots,
                topk_ids,
                topk_weights,
                num_local_experts=local_e,
                ep_tree_leaves=leaves,
                expert_offset=offset,
            )
        return out if out.dtype is y_dtype else out.to(y_dtype)

    @staticmethod
    def backward(ctx: Any, grad_output: torch.Tensor):
        need_y = bool(ctx.needs_input_grad[0])
        need_w = bool(ctx.needs_input_grad[2])
        if not (need_y or need_w):
            return None, None, None, None, None, None
        m, top_k, h = int(ctx.m), int(ctx.top_k), int(ctx.h)
        if m == 0:
            grad_y = (
                torch.empty((0, h), device=grad_output.device, dtype=ctx.y_dtype)
                if need_y
                else None
            )
            grad_w = (
                torch.empty((0, top_k), device=grad_output.device, dtype=ctx.w_dtype)
                if need_w
                else None
            )
            return grad_y, None, grad_w, None, None, None

        y_slots, topk_ids, topk_weights = ctx.saved_tensors
        g_f32 = grad_output.reshape(m, h).to(torch.float32)
        ids_i64 = topk_ids.to(device=g_f32.device, dtype=torch.int64)
        offset = int(ctx.expert_offset)
        local_mask = (ids_i64 >= offset) & (ids_i64 < offset + int(ctx.num_local_experts))

        grad_y: torch.Tensor | None = None
        if need_y:
            w_f32 = topk_weights.to(device=g_f32.device, dtype=torch.float32)
            w_masked = torch.where(local_mask, w_f32, torch.zeros_like(w_f32))
            grad_y = (
                (g_f32.unsqueeze(1) * w_masked.unsqueeze(-1))
                .reshape(m * top_k, h)
                .to(ctx.y_dtype)
            )

        grad_w: torch.Tensor | None = None
        if need_w:
            y_3d = y_slots.reshape(m, top_k, h).to(torch.float32)
            gw_f32 = (y_3d * g_f32.unsqueeze(1)).sum(dim=-1)
            grad_w = torch.where(local_mask, gw_f32, torch.zeros_like(gw_f32)).to(ctx.w_dtype)

        return grad_y, None, grad_w, None, None, None


class _Dsv41AllToAllSingleFn(torch.autograd.Function):
    """Differentiable byte-exact ``dist.all_to_all_single`` for BF16 EP token dispatch/combine."""

    @staticmethod
    def _run_a2a(
        inp: torch.Tensor,
        recv_splits: list[int],
        send_splits: list[int],
        group: dist.ProcessGroup,
    ) -> torch.Tensor:
        inp_c = inp if inp.is_contiguous() else inp.contiguous()
        out = torch.empty(
            (sum(recv_splits), *inp_c.shape[1:]),
            device=inp_c.device,
            dtype=inp_c.dtype,
        )
        # Gloo CPU backend lacks native bfloat16 all_to_all_single; transfer exact 16-bit payload as uint8.
        if (not inp_c.is_cuda) and inp_c.dtype is torch.bfloat16:
            dist.all_to_all_single(
                out.view(torch.uint8),
                inp_c.view(torch.uint8),
                output_split_sizes=recv_splits,
                input_split_sizes=send_splits,
                group=group,
            )
        else:
            dist.all_to_all_single(
                out,
                inp_c,
                output_split_sizes=recv_splits,
                input_split_sizes=send_splits,
                group=group,
            )
        return out

    @staticmethod
    def forward(
        ctx: Any,
        inp: torch.Tensor,
        recv_splits: list[int],
        send_splits: list[int],
        group: dist.ProcessGroup,
    ) -> torch.Tensor:
        ctx.send_splits = send_splits
        ctx.recv_splits = recv_splits
        ctx.group = group
        return _Dsv41AllToAllSingleFn._run_a2a(inp, recv_splits, send_splits, group)

    @staticmethod
    def backward(ctx: Any, grad_output: torch.Tensor):
        if not ctx.needs_input_grad[0]:
            return None, None, None, None
        grad_in = _Dsv41AllToAllSingleFn._run_a2a(
            grad_output, ctx.send_splits, ctx.recv_splits, ctx.group
        )
        return grad_in, None, None, None


def _dsv41_bf16_local_expert_slots(
    x_rows: torch.Tensor,
    row_local_ids: torch.Tensor,
    w13_b: torch.Tensor,
    w2_b: torch.Tensor,
    *,
    swiglu_limit: float,
    row_tok_div: int = 1,
) -> torch.Tensor:
    """Execute local BF16 routed experts using 0-ULP ``controlled_linear`` (zero raw ``F.linear``)."""
    n_slots = int(row_local_ids.shape[0])
    h = int(x_rows.shape[-1])
    local_e = int(w13_b.shape[0])
    inter = int(w2_b.shape[2])
    allow_cpu = not x_rows.is_cuda

    if n_slots == 0:
        # Preserve symmetric autograd dependency across EP ranks even on 0-token ranks.
        zero_anchor = (
            x_rows[:0, :0].sum() + w13_b[:0, :0, :0].sum() + w2_b[:0, :0, :0].sum()
        ).to(x_rows.dtype)
        return torch.empty((0, h), device=x_rows.device, dtype=x_rows.dtype) + zero_anchor

    pos_parts: list[torch.Tensor] = []
    y_parts: list[torch.Tensor] = []
    for local_idx in range(local_e):
        hit_mask = row_local_ids == local_idx
        pos = torch.nonzero(hit_mask, as_tuple=False).squeeze(-1)  # host-sync-ok: BF16 routed MoE per-expert dispatch (SM100 production uses FP8 ep_all2all_moe)
        if pos.numel() == 0:
            continue
        x_idx = pos // row_tok_div if row_tok_div > 1 else pos
        x_e = x_rows.index_select(0, x_idx)
        gu = controlled_linear(
            x_e,
            w13_b[local_idx],
            deepseek_v41_bf16_linear_forward,
            allow_cpu_reference=allow_cpu,
        )
        gate, up = gu.split((inter, inter), dim=-1)
        act = _dsv41_clamped_swiglu_fwd_ref(gate, up, swiglu_limit)
        y_e = controlled_linear(
            act,
            w2_b[local_idx],
            deepseek_v41_bf16_linear_forward,
            allow_cpu_reference=allow_cpu,
        )
        if y_e.dtype is not x_rows.dtype:
            y_e = y_e.to(x_rows.dtype)
        pos_parts.append(pos)
        y_parts.append(y_e)

    y_slots = torch.zeros((n_slots, h), device=x_rows.device, dtype=x_rows.dtype)
    if pos_parts:
        all_pos = torch.cat(pos_parts, dim=0)
        all_y = torch.cat(y_parts, dim=0)
        y_slots = y_slots.index_copy(0, all_pos, all_y)
    elif torch.is_grad_enabled() and (
        x_rows.requires_grad or w13_b.requires_grad or w2_b.requires_grad
    ):
        zero_anchor = (
            x_rows[:0, :0].sum() + w13_b[:0, :0, :0].sum() + w2_b[:0, :0, :0].sum()
        ).to(x_rows.dtype)
        y_slots = y_slots + zero_anchor
    return y_slots


def _dsv41_bf16_routed_moe_local(
    x_2d: torch.Tensor,
    w13: torch.Tensor,
    w2: torch.Tensor,
    topk_weights: torch.Tensor,
    topk_ids: torch.Tensor,
    *,
    swiglu_limit: float,
    expert_offset: int = 0,
    num_total_experts: int | None = None,
    ep_tree_leaves: int = 0,
) -> torch.Tensor:
    """Deterministic 0-ULP BF16 clamped-SwiGLU routed MoE with autograd-aware ``K=6`` EP-tree."""
    del num_total_experts
    m, h = int(x_2d.shape[0]), int(x_2d.shape[1])
    local_e = int(w13.shape[0])
    if m == 0:
        return torch.empty((0, h), device=x_2d.device, dtype=x_2d.dtype)

    w13_l = w13.to_local() if hasattr(w13, "to_local") else w13
    w2_l = w2.to_local() if hasattr(w2, "to_local") else w2
    w13_b = w13_l if w13_l.dtype is x_2d.dtype else w13_l.to(x_2d.dtype)
    w2_b = w2_l if w2_l.dtype is x_2d.dtype else w2_l.to(x_2d.dtype)

    top_k = int(topk_ids.shape[1])
    flat_local_ids = topk_ids.reshape(-1).to(device=x_2d.device, dtype=torch.int64) - int(expert_offset)
    y_slots = _dsv41_bf16_local_expert_slots(
        x_2d,
        flat_local_ids,
        w13_b,
        w2_b,
        swiglu_limit=float(swiglu_limit),
        row_tok_div=top_k,
    )
    return _Dsv41CombineK6EpTreeFn.apply(
        y_slots,
        topk_ids,
        topk_weights,
        local_e,
        int(ep_tree_leaves),
        int(expert_offset),
    )


def _dsv41_bf16_ep_all2all_moe(
    x_2d: torch.Tensor,
    w13: torch.Tensor,
    w2: torch.Tensor,
    topk_weights: torch.Tensor,
    topk_ids: torch.Tensor,
    ep_group: dist.ProcessGroup,
    *,
    swiglu_limit: float,
    num_total_experts: int,
    ep_tree_leaves: int = 0,
) -> torch.Tensor:
    """Topology-invariant 0-ULP BF16 EP All-to-All MoE matching 1-GPU & Stage-2A vLLM 8-leaf tree."""
    m = int(x_2d.shape[0])
    top_k = int(topk_ids.shape[1])
    ep_size = int(dist.get_world_size(ep_group))

    w13_l = w13.to_local() if hasattr(w13, "to_local") else w13
    w2_l = w2.to_local() if hasattr(w2, "to_local") else w2
    w13_b = w13_l if w13_l.dtype is x_2d.dtype else w13_l.to(x_2d.dtype)
    w2_b = w2_l if w2_l.dtype is x_2d.dtype else w2_l.to(x_2d.dtype)
    local_e = int(w13_b.shape[0])
    total_e = int(num_total_experts)
    if local_e * ep_size != total_e:
        raise RuntimeError(
            f"DeepSeek-V4.1 BF16 EP All-to-All requires local_e ({local_e}) * ep_size ({ep_size}) "
            f"== num_total_experts ({total_e})"
        )

    dev = x_2d.device
    flat_ids = topk_ids.reshape(-1).to(device=dev, dtype=torch.int64)
    dest_rank = flat_ids // local_e
    order = torch.argsort(dest_rank, stable=True)

    send_counts_t = torch.bincount(dest_rank, minlength=ep_size).to(device=dev, dtype=torch.int64)
    recv_counts_t = torch.empty_like(send_counts_t)
    dist.all_to_all_single(recv_counts_t, send_counts_t, group=ep_group)
    send_splits = [int(v) for v in send_counts_t.tolist()]
    recv_splits = [int(v) for v in recv_counts_t.tolist()]

    send_tok_idx = order // top_k
    send_x = x_2d.index_select(0, send_tok_idx).contiguous()
    send_local_e = (flat_ids.index_select(0, order) % local_e).to(torch.int32).contiguous()

    recv_x = _Dsv41AllToAllSingleFn.apply(send_x, recv_splits, send_splits, ep_group)
    recv_local_e = torch.empty((sum(recv_splits),), device=dev, dtype=torch.int32)
    dist.all_to_all_single(
        recv_local_e,
        send_local_e,
        output_split_sizes=recv_splits,
        input_split_sizes=send_splits,
        group=ep_group,
    )

    recv_y = _dsv41_bf16_local_expert_slots(
        recv_x,
        recv_local_e.to(torch.int64),
        w13_b,
        w2_b,
        swiglu_limit=float(swiglu_limit),
        row_tok_div=1,
    )
    returned_y = _Dsv41AllToAllSingleFn.apply(recv_y, send_splits, recv_splits, ep_group)

    if m > 0:
        inv_order = torch.empty_like(order)
        inv_order[order] = torch.arange(order.numel(), device=dev, dtype=order.dtype)
        y_slots = returned_y.index_select(0, inv_order)
    else:
        y_slots = returned_y

    return _Dsv41CombineK6EpTreeFn.apply(
        y_slots,
        topk_ids,
        topk_weights,
        total_e,
        int(ep_tree_leaves),
        0,
    )


# ---------------------------------------------------------------------------
# DeepSeek-V4.1 Module Hierarchy (Exact Official Checkpoint Parameter Layout)
# ---------------------------------------------------------------------------


class DeepseekV41RMSNorm(nn.Module):
    """Standard RMSNorm (``eps=1e-20`` on backbone/attention/compressor, ``1e-6`` on ViT)."""

    def __init__(self, hidden_size: int, eps: float = DSV41_NORM_EPS) -> None:
        super().__init__()
        self.hidden_size = int(hidden_size)
        self.eps = float(eps)
        self.variance_epsilon = float(eps)
        self.weight = nn.Parameter(torch.ones(self.hidden_size))

    def forward(self, hidden_states: torch.Tensor) -> torch.Tensor:
        orig_dtype = hidden_states.dtype
        xf = hidden_states.to(torch.float32)
        rstd = torch.rsqrt(xf.square().mean(dim=-1, keepdim=True) + self.eps)
        return (xf * rstd * self.weight.to(torch.float32)).to(orig_dtype)


class DeepseekV41ParallelEngramEmbedding(nn.Module):
    """Frozen FP8 (``1x32`` UE8M0) Engram hash table stored as persistent buffers.

    Stored as persistent ``float8_e4m3fn`` / ``float8_e8m0fnu`` buffers rather than
    trainable ``nn.Parameter`` objects so FSDP2 never wraps, casts, or all-gathers
    the ``188.8 GiB`` table and AdamW allocates zero state for it. Each rank owns
    strictly ``part_num_embeddings = ceil(num_embeddings / emb_world_size)`` rows
    (``23.6 GiB/GPU`` at ``emb=8``, ``5.9 GiB/GPU`` at ``emb=32``) with exact ``0-ULP``
    ``emb=1 == emb=2 == emb=8 == emb=32`` lookup parity.
    """

    def __init__(
        self,
        num_embeddings: int,
        head_dim: int = DSV41_ENGRAM_HEAD_DIM,
        *,
        block_size: int = 32,
        emb_rank: int = 0,
        emb_world_size: int = 1,
        emb_group: Any = None,
        sharded_mode: str = "all_to_all",
    ) -> None:
        super().__init__()
        self.num_embeddings = int(num_embeddings)
        self.head_dim = int(head_dim)
        self.block_size = int(block_size)
        if self.head_dim % self.block_size != 0:
            raise ValueError(f"head_dim={self.head_dim} must be divisible by block_size={self.block_size}")
        self.emb_rank = int(emb_rank)
        self.emb_world_size = int(emb_world_size)
        self.emb_group = emb_group
        self.sharded_mode = str(sharded_mode)
        self.part_num_embeddings = (self.num_embeddings + self.emb_world_size - 1) // self.emb_world_size
        self.vocab_start_idx = self.emb_rank * self.part_num_embeddings
        self.vocab_end_idx = min(self.vocab_start_idx + self.part_num_embeddings, self.num_embeddings)

        self.register_buffer(
            "weight",
            torch.zeros((self.part_num_embeddings, self.head_dim), dtype=torch.float8_e4m3fn),
            persistent=True,
        )
        self.register_buffer(
            "scale",
            torch.full(
                (self.part_num_embeddings, self.head_dim // self.block_size),
                127,
                dtype=torch.uint8,
            ).view(torch.float8_e8m0fnu),
            persistent=True,
        )

    def _apply(self, fn: Callable[[torch.Tensor], torch.Tensor], recurse: bool = True):
        # Preserve frozen FP8/UE8M0 dtypes across module.to(bfloat16) / module.float()
        # while still permitting device transfers and meta -> empty materialization.
        for key in ("weight", "scale"):
            buf = self._buffers.get(key)
            if buf is None:
                continue
            orig_dtype = buf.dtype
            probe = torch.empty((0,), device=buf.device, dtype=torch.float32)
            probe_after = fn(probe)
            if probe_after.device != buf.device or (buf.is_meta and not probe_after.is_meta):
                if buf.is_meta:
                    if key == "scale":
                        self._buffers[key] = torch.full(
                            buf.shape,
                            127,
                            device=probe_after.device,
                            dtype=torch.uint8,
                        ).view(torch.float8_e8m0fnu)
                    else:
                        self._buffers[key] = torch.zeros(
                            buf.shape,
                            device=probe_after.device,
                            dtype=orig_dtype,
                        )
                else:
                    self._buffers[key] = buf.to(device=probe_after.device)
        return self

    def reset_parameters(self) -> None:
        """Reset frozen Engram buffers to safe finite defaults (0.0 weight, 1.0 UE8M0 scale)."""
        if not self.weight.is_meta:
            self.weight.zero_()
        if not self.scale.is_meta:
            self.scale.view(torch.uint8).fill_(127)

    def configure_emb_parallel(
        self,
        *,
        emb_group: Any = None,
        emb_rank: int = 0,
        emb_world_size: int = 1,
        sharded_mode: str = "all_to_all",
        reallocate: bool = True,
    ) -> None:
        """Configure row-sharded ``emb_parallel`` rank/group before checkpoint load."""
        self.emb_group = emb_group
        self.emb_rank = int(emb_rank)
        self.emb_world_size = int(emb_world_size)
        self.sharded_mode = str(sharded_mode)
        self.part_num_embeddings = (self.num_embeddings + self.emb_world_size - 1) // self.emb_world_size
        self.vocab_start_idx = self.emb_rank * self.part_num_embeddings
        self.vocab_end_idx = min(self.vocab_start_idx + self.part_num_embeddings, self.num_embeddings)
        if reallocate and int(self.weight.shape[0]) != self.part_num_embeddings:
            dev = self.weight.device
            if dev.type == "meta":
                self._buffers["weight"] = torch.empty(
                    (self.part_num_embeddings, self.head_dim), device=dev, dtype=torch.float8_e4m3fn
                )
                self._buffers["scale"] = torch.empty(
                    (self.part_num_embeddings, self.head_dim // self.block_size),
                    device=dev,
                    dtype=torch.float8_e8m0fnu,
                )
            else:
                self._buffers["weight"] = torch.zeros(
                    (self.part_num_embeddings, self.head_dim), device=dev, dtype=torch.float8_e4m3fn
                )
                self._buffers["scale"] = torch.full(
                    (self.part_num_embeddings, self.head_dim // self.block_size),
                    127,
                    device=dev,
                    dtype=torch.uint8,
                ).view(torch.float8_e8m0fnu)

    def forward(self, indices: torch.Tensor) -> torch.Tensor:
        with torch.no_grad():
            if (
                (indices.is_cuda and self.weight.device != indices.device)
                or self.weight.is_inference()
                or self.scale.is_inference()
            ):
                target_dev = indices.device if indices.is_cuda else self.weight.device
                with torch.inference_mode(False), torch.no_grad():
                    w_t = self.weight.to(device=target_dev)
                    s_t = self.scale.to(device=target_dev)
                    self._buffers["weight"] = w_t.clone() if w_t.is_inference() else w_t
                    self._buffers["scale"] = s_t.clone() if s_t.is_inference() else s_t
            if self.emb_world_size > 1:
                return engram_fp8_sharded_lookup(
                    indices,
                    self.weight,
                    self.scale,
                    emb_group=self.emb_group,
                    num_embeddings=self.num_embeddings,
                    block_size=self.block_size,
                    mode=self.sharded_mode,
                    rank=self.emb_rank,
                    world_size=self.emb_world_size,
                )
            return engram_fp8_sharded_lookup(
                indices,
                self.weight,
                self.scale,
                emb_group=None,
                num_embeddings=self.num_embeddings,
                block_size=self.block_size,
                mode=self.sharded_mode,
                rank=0,
                world_size=1,
            )


class DeepseekV41Engram(nn.Module):
    """Engram n-gram lookup + trainable ``wkv`` + ``q_weight``/``k_weight`` gate."""

    def __init__(self, config: DeepseekV41TextConfig, layer_id: int, layout: EngramLayout) -> None:
        super().__init__()
        self.layer_id = int(layer_id)
        self.layer_hash_index = layout.layer_ids.index(self.layer_id)
        self.hidden_size = int(config.hidden_size)
        self.hc_mult = int(config.hc_mult)
        self.eps = float(config.rms_norm_eps)
        self.clamp_value = 1e-6

        self.embed = DeepseekV41ParallelEngramEmbedding(
            layout.num_embeddings[self.layer_hash_index],
            layout.head_dim,
        )
        in_dim = layout.n_hash_cols * layout.head_dim
        self.wkv = nn.Linear(in_dim, self.hidden_size * (self.hc_mult + 1), bias=False)
        self.q_weight = nn.Parameter(torch.ones(self.hc_mult, self.hidden_size))
        self.k_weight = nn.Parameter(torch.ones(self.hc_mult, self.hidden_size))

    def forward(
        self,
        h: torch.Tensor,
        hash_ids: torch.Tensor,
        token_mask: torch.Tensor | None = None,
    ) -> torch.Tensor:
        can_cache = not _has_module_hooks(self.embed)
        ckpt_mode, ckpt_frame = dsv41_active_checkpoint_frame() if can_cache else (0, None)
        raw_embed_typed: torch.Tensor | None = None
        if ckpt_mode == 2 and ckpt_frame is not None:
            cached = _pop_checkpoint_engram_embed(ckpt_frame, id(self))
            if (
                cached is not None
                and cached.dtype is h.dtype
                and cached.device == h.device
                and cached.shape[:-1] == hash_ids.shape[:-1]
            ):
                raw_embed_typed = cached

        if raw_embed_typed is None:
            raw_embed_typed = self.embed(hash_ids).flatten(-2).to(h.dtype)
            if ckpt_mode == 1 and ckpt_frame is not None:
                _store_checkpoint_engram_embed(ckpt_frame, id(self), raw_embed_typed.detach())

        kv = self.wkv(raw_embed_typed)
        key, value = kv.split((self.hc_mult * self.hidden_size, self.hidden_size), dim=-1)
        key = key.unflatten(-1, (self.hc_mult, self.hidden_size))
        return engram_gate(
            h,
            key,
            value,
            self.q_weight,
            self.k_weight,
            token_mask=token_mask,
            eps=self.eps,
            clamp_min=self.clamp_value,
        )


class DeepseekV41Compressor(nn.Module):
    """Softmax-gated KV compressor (``ratio=2`` on L2/8/14, ``ratio=1`` on L20)."""

    def __init__(self, config: DeepseekV41TextConfig, layer_id: int) -> None:
        super().__init__()
        self.layer_id = int(layer_id)
        self.compress_ratio = int(config.compress_ratios[layer_id])
        self.head_dim = int(config.head_dim)
        self.eps = float(config.rms_norm_eps)
        self.norm = DeepseekV41RMSNorm(self.head_dim, eps=self.eps)
        self.wkv = nn.Linear(int(config.hidden_size), self.head_dim, bias=False)
        if self.compress_ratio > 1:
            self.wgate: nn.Linear | None = nn.Linear(int(config.hidden_size), self.head_dim, bias=False)
        else:
            self.wgate = None

    def forward(
        self,
        x_2d: torch.Tensor,
        *,
        group_token_starts: torch.Tensor | None = None,
        cu_seqlens: torch.Tensor | None = None,
        position_ids: torch.Tensor | None = None,
    ) -> torch.Tensor:
        return dsv41_compressor_forward(
            x_2d,
            self.wkv.weight,
            None if self.wgate is None else self.wgate.weight,
            self.norm.weight,
            ratio=self.compress_ratio,
            eps=self.eps,
            cu_seqlens=cu_seqlens,
            position_ids=position_ids,
            group_token_starts=group_token_starts,
        )


class DeepseekV41Indexer(nn.Module):
    """Two-Level Lightning Indexer (``index_n_heads=32, D=128, top_k=512``)."""

    def __init__(self, config: DeepseekV41TextConfig, layer_id: int) -> None:
        super().__init__()
        self.layer_id = int(layer_id)
        self.owns_k = layer_id in config.kv_source_layer_ids
        self.compress_ratio = int(config.compress_ratios[layer_id])
        self.is_candidate_source = layer_id == int(config.candidate_source_layer_id)
        self.uses_candidates = (
            int(config.candidate_source_layer_id) >= 0
            and layer_id > int(config.candidate_source_layer_id)
        )
        self.candidate_topk_blocks = int(config.candidate_topk_blocks)
        self.candidate_block_size = int(config.candidate_block_size)
        self.n_heads = int(config.index_n_heads)
        self.index_head_dim = int(config.index_head_dim)
        self.rope_head_dim = int(config.qk_rope_head_dim)
        self.index_topk = int(config.index_topk)
        self.softmax_scale = float((self.index_head_dim**-0.5) * (self.n_heads**-0.5))
        self.eps = float(config.rms_norm_eps)

        self.wq_b = nn.Linear(int(config.q_lora_rank), self.n_heads * self.index_head_dim, bias=False)
        self.weights_proj = nn.Linear(int(config.hidden_size), self.n_heads, bias=False)
        if self.owns_k:
            self.wk: nn.Linear | None = nn.Linear(int(config.head_dim), self.index_head_dim, bias=False)
            self.k_norm: DeepseekV41RMSNorm | None = DeepseekV41RMSNorm(self.index_head_dim, eps=self.eps)
        else:
            self.wk = None
            self.k_norm = None


_LAST_TOPK_ALL_LOCK = threading.Lock()
# 1-entry per-device cache for concatenated [win_topk, comp_global_topk] indices.
# Keeps at most ONE [T, 640] int32 buffer alive per device (~80 MiB @32K, ~160 MiB @65K),
# keys on both object identity and tensor ``_version`` (invalidating on in-place fills),
# bypasses during CUDA Graph capture / FakeTensor / functional-tensor tracing, and drops
# automatically via weakref.finalize when either input tensor is garbage-collected.
_LAST_TOPK_ALL_BY_DEV: dict[
    torch.device,
    tuple[int, weakref.ref[torch.Tensor], weakref.ref[torch.Tensor], int, int, torch.Tensor],
] = {}
_LAST_TOPK_ALL_GEN: int = 0


def _clear_last_topk_all_slot(dev: torch.device, gen: int) -> None:
    with _LAST_TOPK_ALL_LOCK:
        entry = _LAST_TOPK_ALL_BY_DEV.get(dev)
        if entry is not None and entry[0] == gen:
            _LAST_TOPK_ALL_BY_DEV.pop(dev, None)


def _get_or_build_dsv41_topk_all(
    win_topk: torch.Tensor,
    comp_global_topk: torch.Tensor,
) -> torch.Tensor:
    global _LAST_TOPK_ALL_GEN
    dev = comp_global_topk.device
    if (
        type(win_topk) is not torch.Tensor
        or type(comp_global_topk) is not torch.Tensor
        or win_topk.is_inference()
        or comp_global_topk.is_inference()
        or torch._is_functional_tensor(win_topk)
        or torch._is_functional_tensor(comp_global_topk)
        or (dev.type == "cuda" and torch.cuda.is_current_stream_capturing())
    ):
        return torch.cat((win_topk, comp_global_topk), dim=-1)

    try:
        comp_ver = int(comp_global_topk._version)
        win_ver = int(win_topk._version)
    except RuntimeError:
        return torch.cat((win_topk, comp_global_topk), dim=-1)
    with _LAST_TOPK_ALL_LOCK:
        entry = _LAST_TOPK_ALL_BY_DEV.get(dev)
        if entry is not None:
            _, comp_ref, win_ref, cached_comp_ver, cached_win_ver, cached = entry
            if (
                comp_ref() is comp_global_topk
                and win_ref() is win_topk
                and cached_comp_ver == comp_ver
                and cached_win_ver == win_ver
            ):
                return cached
    topk_all = torch.cat((win_topk, comp_global_topk), dim=-1)
    with _LAST_TOPK_ALL_LOCK:
        _LAST_TOPK_ALL_GEN += 1
        gen = _LAST_TOPK_ALL_GEN
        _LAST_TOPK_ALL_BY_DEV[dev] = (
            gen,
            weakref.ref(comp_global_topk),
            weakref.ref(win_topk),
            comp_ver,
            win_ver,
            topk_all,
        )
    weakref.finalize(comp_global_topk, _clear_last_topk_all_slot, dev, gen)
    weakref.finalize(win_topk, _clear_last_topk_all_slot, dev, gen)
    return topk_all


class DeepseekV41Attention(nn.Module):
    """CSA2 Dual-Source Sparse MQA + Grouped ``wo_a`` + Dual Interleaved RoPE."""

    def __init__(self, config: DeepseekV41TextConfig, layer_id: int) -> None:
        super().__init__()
        self.config = config
        self.layer_id = int(layer_id)
        self.hidden_size = int(config.hidden_size)
        self.num_heads = int(config.num_attention_heads)
        self.head_dim = int(config.head_dim)
        self.rope_head_dim = int(config.qk_rope_head_dim)
        self.q_lora_rank = int(config.q_lora_rank)
        self.o_lora_rank = int(config.o_lora_rank)
        self.o_groups = int(config.o_groups)
        self.o_in_features_per_group = (self.num_heads * self.head_dim) // self.o_groups
        self.window_size = int(config.sliding_window)
        self.compress_ratio = int(config.compress_ratios[layer_id])
        self.softmax_scale = float(self.head_dim**-0.5)
        self.eps = float(config.rms_norm_eps)

        self.is_kv_source = layer_id in config.kv_source_layer_ids
        self.is_index_source = layer_id in config.index_source_layer_ids

        # Official attn_sink initialized to -1e30 (disabled until checkpoint loaded).
        self.attn_sink = nn.Parameter(torch.full((self.num_heads,), -1.0e30, dtype=torch.float32))
        self.wq_a = nn.Linear(self.hidden_size, self.q_lora_rank, bias=False)
        self.q_norm = DeepseekV41RMSNorm(self.q_lora_rank, eps=self.eps)
        self.wq_b = nn.Linear(self.q_lora_rank, self.num_heads * self.head_dim, bias=False)
        self.wkv = nn.Linear(self.hidden_size, self.head_dim, bias=False)
        self.kv_norm = DeepseekV41RMSNorm(self.head_dim, eps=self.eps)
        self.wo_a = nn.Linear(
            self.o_in_features_per_group,
            self.o_groups * self.o_lora_rank,
            bias=False,
        )
        self.wo_b = nn.Linear(self.o_groups * self.o_lora_rank, self.hidden_size, bias=False)

        self.compressor: DeepseekV41Compressor | None = (
            DeepseekV41Compressor(config, layer_id) if self.is_kv_source else None
        )
        self.indexer: DeepseekV41Indexer | None = (
            DeepseekV41Indexer(config, layer_id) if self.is_index_source else None
        )

        # Runtime flags configured by install_deepseek_v41_hf_forward.
        self._dsv41_enable_kv_round: bool = False
        self._dsv41_fp8_w8a8: bool = False
        self._dsv41_fp8_use_ue8m0: bool = True
        self._dsv41_fp8_backward: bool = True
        self._dsv41_tp_tree_leaves: int = 1

    def _rope_cache(self, device: torch.device, max_pos_plus_one: int) -> torch.Tensor:
        if self.compress_ratio > 0:
            rs = self.config.rope_scaling or {}
            return _get_dsv41_rope_cache(
                device,
                max_pos_plus_one,
                rotary_dim=self.rope_head_dim,
                rope_theta=float(self.config.compress_rope_theta),
                original_max_pos=int(rs.get("original_max_position_embeddings", 65536)),
                rope_factor=float(rs.get("factor", 16.0)),
                beta_fast=float(rs.get("beta_fast", 32.0)),
                beta_slow=float(rs.get("beta_slow", 1.0)),
            )
        return _get_dsv41_rope_cache(
            device,
            max_pos_plus_one,
            rotary_dim=self.rope_head_dim,
            rope_theta=float(self.config.rope_theta),
            original_max_pos=0,
            rope_factor=1.0,
            beta_fast=32.0,
            beta_slow=1.0,
        )

    def _can_fuse_qa_kv_fp8(self, x_2d: torch.Tensor) -> bool:
        if not (
            self._dsv41_fp8_w8a8
            and getattr(self.wq_a, "_dsv41_fp8_w8a8", False)
            and getattr(self.wkv, "_dsv41_fp8_w8a8", False)
            and x_2d.is_cuda
            and is_sm100(x_2d.device)
        ):
            return False
        if (
            self.wq_a.bias is not None
            or self.wkv.bias is not None
            or self.wq_a._forward_hooks
            or self.wq_a._forward_pre_hooks
            or self.wq_a._backward_hooks
            or self.wq_a._backward_pre_hooks
            or self.wkv._forward_hooks
            or self.wkv._forward_pre_hooks
            or self.wkv._backward_hooks
            or self.wkv._backward_pre_hooks
        ):
            return False
        if (
            int(getattr(self.wq_a, "_dsv41_tp_tree_leaves", 1)) > 1
            or int(getattr(self.wkv, "_dsv41_tp_tree_leaves", 1)) > 1
        ):
            return False
        if not (
            _fp8_weight_eligible(self.wq_a.weight)
            and _fp8_weight_eligible(self.wkv.weight)
        ):
            return False
        if not self._dsv41_fp8_backward and (
            _is_fp8_weight_wrapper(self.wq_a.weight)
            or _is_fp8_weight_wrapper(self.wkv.weight)
        ):
            return False
        return True

    def forward(
        self,
        hidden_states: torch.Tensor,
        position_ids: torch.Tensor,
        *,
        cu_seqlens_q: torch.Tensor,
        max_seqlen_q: int,
        shared_compress_kv: torch.Tensor | None = None,
        shared_cu_seqlens_c: torch.Tensor | None = None,
        shared_index_k: torch.Tensor | None = None,
        shared_topk_idxs: torch.Tensor | None = None,
        shared_candidates: torch.Tensor | None = None,
        shared_win_topk: torch.Tensor | None = None,
        shared_comp_group_starts: torch.Tensor | None = None,
        shared_comp_cu_c: torch.Tensor | None = None,
    ) -> tuple[
        torch.Tensor,
        torch.Tensor | None,
        torch.Tensor | None,
        torch.Tensor | None,
        torch.Tensor | None,
        torch.Tensor | None,
    ]:
        orig_shape = hidden_states.shape
        t_total = int(hidden_states.numel() // self.hidden_size)
        device = hidden_states.device
        x_2d = hidden_states.reshape(t_total, self.hidden_size)
        pos_flat = position_ids.reshape(t_total).to(device=device, dtype=torch.int64)

        cos_sin = self._rope_cache(device, max(int(max_seqlen_q), t_total) + 1)
        enable_kv_round = bool(self._dsv41_enable_kv_round)

        if self._can_fuse_qa_kv_fp8(x_2d):
            qa_lin, kv_lin = _Dsv41FusedQaKvFp8Fn.apply(
                x_2d,
                self.wq_a.weight,
                self.wkv.weight,
                bool(self._dsv41_fp8_use_ue8m0),
                bool(self._dsv41_fp8_backward),
            )
            qr = self.q_norm(qa_lin)
            win_kv = self.kv_norm(kv_lin)
        else:
            qr = self.q_norm(self.wq_a(x_2d))
            win_kv = self.kv_norm(self.wkv(x_2d))

        q_2d = dsv41_apply_trailing_rope(
            self.wq_b(qr),
            pos_flat,
            cos_sin,
            inverse=False,
            inplace=True,
            head_dim=self.head_dim,
        )
        q = q_2d.reshape(t_total, self.num_heads, self.head_dim)

        win_kv = dsv41_apply_trailing_rope(win_kv, pos_flat, cos_sin, inverse=False, inplace=True)
        win_kv = round_window_kv_fp8(win_kv, enable_kv_round=enable_kv_round)
        if (
            shared_win_topk is not None
            and shared_win_topk.device == device
            and shared_win_topk.ndim == 2
            and int(shared_win_topk.shape[0]) == t_total
            and int(shared_win_topk.shape[1]) == self.window_size
        ):
            win_topk = shared_win_topk
        else:
            win_topk = dsv41_build_window_topk_idxs(
                pos_flat,
                window_size=self.window_size,
                ring_mode=False,
                doc_local=False,
            )

        out_compress_kv = shared_compress_kv
        out_cu_c = shared_cu_seqlens_c
        out_index_k = shared_index_k
        out_topk_idxs = shared_topk_idxs
        out_candidates = shared_candidates

        if self.compress_ratio > 0:
            ratio = self.compress_ratio
            latent: torch.Tensor | None = None
            comp_positions: torch.Tensor | None = None
            if self.is_kv_source:
                assert self.compressor is not None
                if (
                    shared_comp_group_starts is not None
                    and shared_comp_cu_c is not None
                    and shared_comp_group_starts.device == device
                    and shared_comp_cu_c.device == device
                ):
                    group_starts = shared_comp_group_starts
                    cu_c = shared_comp_cu_c
                else:
                    group_starts, cu_c = dsv41_build_compressor_group_starts(
                        t_total,
                        ratio=ratio,
                        device=device,
                        cu_seqlens=cu_seqlens_q,
                        position_ids=pos_flat,
                    )
                out_cu_c = cu_c
                t_c = int(group_starts.shape[0])
                if t_c > 0:
                    latent = self.compressor(x_2d, group_token_starts=group_starts)
                    comp_positions = pos_flat.index_select(0, group_starts.to(torch.int64))
                else:
                    latent = torch.empty((0, self.head_dim), device=device, dtype=x_2d.dtype)
                    comp_positions = torch.empty((0,), device=device, dtype=torch.int64)

            if self.is_index_source:
                assert self.indexer is not None
                assert out_cu_c is not None
                t_c_for_index = (
                    int(latent.shape[0])
                    if self.is_kv_source and latent is not None
                    else (0 if out_compress_kv is None else int(out_compress_kv.shape[0]))
                )
                ckpt_mode, ckpt_frame = dsv41_active_checkpoint_frame()
                reused_topk: torch.Tensor | None = None
                reused_cands: torch.Tensor | None = None
                if ckpt_mode == 2 and ckpt_frame is not None:
                    p2_cache = _get_checkpoint_indexer_cache(ckpt_frame, create=False)
                    if p2_cache is not None:
                        reused_topk = p2_cache.get_topk(self.layer_id)
                        if self.indexer.is_candidate_source:
                            reused_cands = p2_cache.get_candidates(self.layer_id)

                if reused_topk is not None:
                    out_topk_idxs = reused_topk
                    if self.indexer.is_candidate_source:
                        out_candidates = reused_cands
                else:
                    with torch.no_grad():
                        if self.indexer.owns_k:
                            assert self.indexer.wk is not None and self.indexer.k_norm is not None
                            assert latent is not None and comp_positions is not None
                            if int(latent.shape[0]) > 0:
                                idx_k = self.indexer.k_norm(self.indexer.wk(latent.detach()))
                                idx_k = dsv41_apply_trailing_rope(
                                    idx_k, comp_positions, cos_sin, inverse=False, inplace=True
                                )
                                idx_k = round_index_act_fp4(idx_k, enable_kv_round=enable_kv_round)
                            else:
                                idx_k = torch.empty(
                                    (0, self.indexer.index_head_dim), device=device, dtype=x_2d.dtype
                                )
                            out_index_k = idx_k

                        assert out_index_k is not None
                        idx_q = self.indexer.wq_b(qr.detach()).reshape(
                            t_total, self.indexer.n_heads, self.indexer.index_head_dim
                        )
                        idx_q = dsv41_apply_trailing_rope(
                            idx_q, pos_flat, cos_sin, inverse=False, inplace=True
                        )
                        idx_q = round_index_act_fp4(idx_q, enable_kv_round=enable_kv_round)
                        w_idx = self.indexer.weights_proj.weight
                        w_idx = (
                            w_idx
                            if w_idx.dtype is torch.bfloat16
                            else w_idx.to(torch.bfloat16)
                        )
                        idx_w = (
                            dsv41_router_logits(x_2d.detach(), w_idx)
                            * self.indexer.softmax_scale
                        )
                        max_k_doc = max(1, int(max_seqlen_q) // ratio)
                        # In FSDP2 training all indexer heads live locally on each rank and
                        # ``_launch_contig_score_slab`` already reduces in canonical 8-leaf
                        # binary-tree order matching vLLM TP={1,2,4,8} at 0-ULP; pass tp_size=None.
                        # Emit int32 directly and hoist global-offset conversion once here so
                        # consumer layers and Pass-2 recomputes skip redundant unpack/repeat_interleave/where.
                        _, doc_local_topk, new_cands = dsv41_indexer_scores_and_topk_contiguous(
                            idx_q,
                            out_index_k,
                            idx_w,
                            top_k=self.indexer.index_topk,
                            compress_ratio=ratio,
                            cu_seqlens_q=cu_seqlens_q,
                            cu_seqlens_k=out_cu_c,
                            q_positions=pos_flat,
                            is_candidate_source=self.indexer.is_candidate_source,
                            candidate_topk_blocks=self.indexer.candidate_topk_blocks,
                            candidate_block_size=self.indexer.candidate_block_size,
                            candidate_blocks=shared_candidates if self.indexer.uses_candidates else None,
                            index_offset=0,
                            max_seqlen_k=max_k_doc,
                            pack_uint16=False,
                            tp_size=None,
                        )
                        comp_global_topk = (
                            _dsv41_build_comp_global_topk(
                                doc_local_topk, cu_seqlens_q, out_cu_c, t_total
                            )
                            if t_c_for_index > 0
                            else doc_local_topk
                        )
                        out_topk_idxs = comp_global_topk
                        if self.indexer.is_candidate_source:
                            out_candidates = new_cands
                        if ckpt_mode == 1 and ckpt_frame is not None:
                            p2_cache = _get_checkpoint_indexer_cache(ckpt_frame, create=True)
                            assert p2_cache is not None
                            max_blks = (max_k_doc + self.indexer.candidate_block_size - 1) // self.indexer.candidate_block_size
                            p2_cache.put(
                                self.layer_id,
                                comp_global_topk,
                                max_index_exclusive=None,
                                candidate_blocks=new_cands if self.indexer.is_candidate_source else None,
                                max_num_blocks=max_blks,
                            )

            if self.is_kv_source:
                assert latent is not None and comp_positions is not None
                if int(latent.shape[0]) > 0:
                    rot_latent = dsv41_apply_trailing_rope(
                        latent, comp_positions, cos_sin, inverse=False, inplace=True
                    )
                    out_compress_kv = round_compress_kv_fp4(
                        rot_latent, enable_kv_round=enable_kv_round
                    )
                else:
                    out_compress_kv = latent

            assert out_compress_kv is not None and out_cu_c is not None and out_topk_idxs is not None
            t_c_total = int(out_compress_kv.shape[0])
            if t_c_total > 0:
                kv_all = torch.cat((win_kv, out_compress_kv), dim=0)
                topk_all = _get_or_build_dsv41_topk_all(win_topk, out_topk_idxs)
            else:
                kv_all = win_kv
                topk_all = win_topk
        else:
            kv_all = win_kv
            topk_all = win_topk

        attn_out = dsv41_sparse_mqa_autograd(
            q,
            kv_all,
            self.attn_sink,
            topk_all,
            sm_scale=self.softmax_scale,
            apply_inv_rope_cos_sin=(pos_flat, cos_sin),
        )
        o_grouped = attn_out.reshape(t_total, self.o_groups, self.o_in_features_per_group)
        if self._dsv41_fp8_w8a8 and o_grouped.is_cuda and is_sm100(device):
            o_proj_a = dsv41_grouped_wo_a_fp8(
                o_grouped,
                self.wo_a.weight,
                n_groups=self.o_groups,
                use_ue8m0=bool(self._dsv41_fp8_use_ue8m0),
                fp8_backward=bool(self._dsv41_fp8_backward),
            )
        else:
            o_proj_a = dsv41_grouped_wo_a_bf16(
                o_grouped,
                self.wo_a.weight,
                n_groups=self.o_groups,
            )
        out = self.wo_b(o_proj_a.reshape(t_total, self.o_groups * self.o_lora_rank))
        return (
            out.reshape(orig_shape),
            out_compress_kv,
            out_cu_c,
            out_index_k,
            out_topk_idxs,
            out_candidates,
        )


class DeepseekV41Gate(nn.Module):
    """VL-aware ``sqrtsoftplus`` NoAux-TC Top-6 router with persistent FP32 biases."""

    def __init__(self, config: DeepseekV41TextConfig) -> None:
        super().__init__()
        self.hidden_size = int(config.hidden_size)
        self.n_routed_experts = int(config.n_routed_experts)
        self.top_k = int(config.num_experts_per_tok)
        self.norm_topk_prob = bool(config.norm_topk_prob)
        self.routed_scaling_factor = float(config.routed_scaling_factor)
        self.gate_temp = float(config.gate_temp)

        self.weight = nn.Parameter(torch.empty((self.n_routed_experts, self.hidden_size)))
        self.register_buffer(
            "bias", torch.zeros(self.n_routed_experts, dtype=torch.float32), persistent=True
        )
        if bool(getattr(config, "vision_enabled", True)):
            self.register_buffer(
                "bias_vl", torch.zeros(self.n_routed_experts, dtype=torch.float32), persistent=True
            )
        else:
            self.register_buffer("bias_vl", None, persistent=False)

    def forward(
        self,
        hidden_states: torch.Tensor,
        image_mask: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        x_2d = hidden_states.reshape(-1, self.hidden_size)
        mask_flat = None if image_mask is None else image_mask.reshape(-1)
        ckpt_mode, ckpt_frame = dsv41_active_checkpoint_frame()
        fixed_topk: torch.Tensor | None = None
        if ckpt_mode == 2 and ckpt_frame is not None:
            fixed_topk = dsv41_lookup_checkpoint_router_topk(ckpt_frame, id(self))

        # Official checkpoint, Stage-2A vLLM DeepseekV41InvariantRouter, and RL refit
        # all execute BF16 router forward (`Mode 0`), whereas FSDP2 `native_fp32_param_groups`
        # retains FP32 master weights for AdamW. Casting `self.weight` to BF16 preserves
        # differentiable FP32 master weights + AdamW state while matching vLLM at exact
        # 0-ULP across Step 1+ after lower FP32 mantissa bits populate.
        w_router = (
            self.weight
            if self.weight.dtype is torch.bfloat16
            else self.weight.to(torch.bfloat16)
        )
        logits, topk_weights, topk_ids = dsv41_topk_router(
            x_2d,
            w_router,
            self.bias,
            self.bias_vl,
            mask_flat,
            top_k=self.top_k,
            norm_topk_prob=self.norm_topk_prob,
            routed_scaling_factor=self.routed_scaling_factor,
            gate_temp=self.gate_temp,
            fixed_topk_indices=fixed_topk,
        )
        if ckpt_mode == 1 and ckpt_frame is not None:
            dsv41_store_checkpoint_router_topk(
                ckpt_frame, id(self), topk_ids, num_experts=self.n_routed_experts
            )
        return logits, topk_weights, topk_ids


class _Dsv41SharedExpertCarrier:
    """Opaque non-Tensor carrier passing shared expert weights into FSDP2-wrapped ``experts.forward``."""

    __slots__ = ("w1", "w3", "w2", "use_fp8", "fp8_backward", "down_tp_tree_leaves")

    def __init__(
        self,
        w1: torch.Tensor,
        w3: torch.Tensor,
        w2: torch.Tensor,
        *,
        use_fp8: bool,
        fp8_backward: bool = True,
        down_tp_tree_leaves: int,
    ) -> None:
        self.w1 = w1
        self.w3 = w3
        self.w2 = w2
        self.use_fp8 = bool(use_fp8)
        self.fp8_backward = bool(fp8_backward)
        self.down_tp_tree_leaves = int(down_tp_tree_leaves)


class DeepseekV41Experts(nn.Module):
    """Fused 3D routed expert weights matching FSDP2 ``fp8_all_gather`` & ``ep_all2all``."""

    def __init__(self, config: DeepseekV41TextConfig) -> None:
        super().__init__()
        self.num_experts = int(config.n_routed_experts)
        self.hidden_size = int(config.hidden_size)
        self.moe_intermediate_size = int(config.moe_intermediate_size)
        self.swiglu_limit = float(config.swiglu_limit)
        self.gate_up_proj = nn.Parameter(
            torch.empty((self.num_experts, 2 * self.moe_intermediate_size, self.hidden_size))
        )
        self.down_proj = nn.Parameter(
            torch.empty((self.num_experts, self.hidden_size, self.moe_intermediate_size))
        )
        self._dsv41_fp8_w8a8: bool = False
        self._dsv41_fp8_use_ue8m0: bool = True
        self._dsv41_fp8_backward: bool = True
        self._dsv41_ep_tree_leaves: int = 0
        self._dsv41_ep_state_fn: Callable[[], tuple[int, int, Any]] = resolve_ep_state

    def forward(
        self,
        hidden_states: torch.Tensor,
        topk_ids: torch.Tensor,
        topk_weights: torch.Tensor | Fp32WeightCarrier,
        *,
        shared_carrier: _Dsv41SharedExpertCarrier | None = None,
    ) -> torch.Tensor:
        """Execute routed experts inside FSDP2's ``FSDPDeepseekV41Experts`` unshard scope."""
        x_2d = hidden_states.reshape(-1, self.hidden_size)
        w_f32 = topk_weights.tensor if isinstance(topk_weights, Fp32WeightCarrier) else topk_weights
        ep_size, _ep_rank, ep_group = self._dsv41_ep_state_fn()

        w13 = self.gate_up_proj
        w2 = self.down_proj
        w13_local = w13.to_local() if hasattr(w13, "to_local") else w13
        local_experts = int(w13_local.shape[0])

        use_fp8_sm100 = (
            bool(self._dsv41_fp8_w8a8)
            and x_2d.is_cuda
            and is_sm100(x_2d.device)
            and (self.hidden_size % 128 == 0)
            and (self.moe_intermediate_size % 128 == 0)
        )
        leaves = _resolve_dsv41_ep_tree_leaves(
            int(self._dsv41_ep_tree_leaves), self.num_experts
        )

        if ep_size > 1 and local_experts < self.num_experts:
            if use_fp8_sm100:
                return deepseek_v41_fp8_ep_all2all_moe(
                    x_2d,
                    w13,
                    w2,
                    w_f32,
                    topk_ids,
                    ep_group,
                    swiglu_limit=self.swiglu_limit,
                    use_ue8m0=bool(self._dsv41_fp8_use_ue8m0),
                    use_symm_p2p=True,
                    shared_w1=None if shared_carrier is None else shared_carrier.w1,
                    shared_w3=None if shared_carrier is None else shared_carrier.w3,
                    shared_w2=None if shared_carrier is None else shared_carrier.w2,
                    shared_use_fp8=False if shared_carrier is None else shared_carrier.use_fp8,
                    shared_fp8_backward=(
                        False if shared_carrier is None else shared_carrier.fp8_backward
                    ),
                    ep_tree_leaves=leaves,
                    shared_down_tp_tree_leaves=(
                        1 if shared_carrier is None else shared_carrier.down_tp_tree_leaves
                    ),
                )

            if shared_carrier is not None:
                raise RuntimeError(
                    "DeepseekV41Experts received shared_carrier on non-FP8 EP path; "
                    "shared_experts would be dropped"
                )
            if ep_group is None or not (dist.is_available() and dist.is_initialized()):
                raise RuntimeError(
                    f"DeepseekV41Experts EP={ep_size} requires an initialized ep_group "
                    f"(local_experts={local_experts}, num_experts={self.num_experts})"
                )
            return _dsv41_bf16_ep_all2all_moe(
                x_2d,
                w13,
                w2,
                w_f32,
                topk_ids,
                ep_group,
                swiglu_limit=self.swiglu_limit,
                num_total_experts=self.num_experts,
                ep_tree_leaves=leaves,
            )

        if shared_carrier is not None:
            raise RuntimeError(
                "DeepseekV41Experts received shared_carrier on non-EP local path "
                f"(ep_size={ep_size}, local_experts={local_experts}, num_experts={self.num_experts})"
            )
        if use_fp8_sm100:
            w13_b = w13_local if _is_fp8_weight_wrapper(w13_local) else local_expert_bf16(w13)
            w2_local = w2.to_local() if hasattr(w2, "to_local") else w2
            w2_b = w2_local if _is_fp8_weight_wrapper(w2_local) else local_expert_bf16(w2)
            return sm100_fp8_swiglu_moe_autograd(
                x_2d.to(torch.bfloat16).contiguous(),
                w13_b,
                w2_b,
                w_f32.to(torch.float32).contiguous(),
                topk_ids.to(torch.int32).contiguous(),
                use_ue8m0=bool(self._dsv41_fp8_use_ue8m0),
                expert_offset=0,
                ep_tree_leaves=leaves,
                num_total_experts=self.num_experts,
                fp8_backward=bool(self._dsv41_fp8_backward),
                swiglu_limit=self.swiglu_limit,
            ).to(x_2d.dtype)

        return _dsv41_bf16_routed_moe_local(
            x_2d,
            w13,
            w2,
            w_f32,
            topk_ids,
            swiglu_limit=self.swiglu_limit,
            expert_offset=0,
            num_total_experts=self.num_experts,
            ep_tree_leaves=leaves,
        )


class DeepseekV41SharedExpert(nn.Module):
    """Clamped SwiGLU shared expert (``w1``, ``w3``, ``w2``, ``swiglu_limit=10.0``)."""

    def __init__(self, config: DeepseekV41TextConfig) -> None:
        super().__init__()
        self.hidden_size = int(config.hidden_size)
        self.moe_intermediate_size = int(config.moe_intermediate_size)
        self.swiglu_limit = float(config.swiglu_limit)
        self.w1 = nn.Linear(self.hidden_size, self.moe_intermediate_size, bias=False)
        self.w3 = nn.Linear(self.hidden_size, self.moe_intermediate_size, bias=False)
        self.w2 = nn.Linear(self.moe_intermediate_size, self.hidden_size, bias=False)
        self._dsv41_fp8_w8a8: bool = False
        self._dsv41_fp8_use_ue8m0: bool = True
        self._dsv41_fp8_backward: bool = True
        self._dsv41_tp_tree_leaves: int = 1

    def forward(self, hidden_states: torch.Tensor) -> torch.Tensor:
        orig_shape = hidden_states.shape
        x_2d = hidden_states.reshape(-1, self.hidden_size)
        out_2d = _Dsv41SharedExpertFn.apply(
            x_2d,
            self.w1.weight,
            self.w3.weight,
            self.w2.weight,
            self.swiglu_limit,
            bool(self._dsv41_fp8_w8a8),
            bool(self._dsv41_fp8_use_ue8m0),
            int(self._dsv41_tp_tree_leaves),
            bool(self._dsv41_fp8_backward),
        )
        return out_2d.reshape(orig_shape)


class DeepseekV41MoE(nn.Module):
    """DeepSeek-V4.1 MoE block: VL Top-6 router + 384 routed experts + 1 shared expert."""

    def __init__(self, config: DeepseekV41TextConfig, layer_id: int) -> None:
        super().__init__()
        self.layer_id = int(layer_id)
        self.hidden_size = int(config.hidden_size)
        self.num_experts = int(config.n_routed_experts)
        self.top_k = int(config.num_experts_per_tok)
        self.swiglu_limit = float(config.swiglu_limit)

        self.gate = DeepseekV41Gate(config)
        self.experts = DeepseekV41Experts(config)
        self.shared_experts = DeepseekV41SharedExpert(config)

        # Runtime dispatch config installed by install_deepseek_v41_hf_forward.
        self._dsv41_fp8_w8a8: bool = False
        self._dsv41_fp8_use_ue8m0: bool = True
        self._dsv41_fp8_backward: bool = True
        self._dsv41_ep_tree_leaves: int = 0
        self._dsv41_tp_tree_leaves: int = 1
        self._dsv41_ep_state_fn: Callable[[], tuple[int, int, Any]] = resolve_ep_state

    def forward(
        self,
        hidden_states: torch.Tensor,
        image_mask: torch.Tensor | None = None,
    ) -> torch.Tensor:
        orig_shape = hidden_states.shape
        x_2d = hidden_states.reshape(-1, self.hidden_size)
        _, topk_weights, topk_ids = self.gate(x_2d, image_mask=image_mask)

        ep_size, _, _ = self._dsv41_ep_state_fn()
        use_fp8_sm100 = (
            bool(self._dsv41_fp8_w8a8)
            and x_2d.is_cuda
            and is_sm100(x_2d.device)
            and (self.hidden_size % 128 == 0)
            and (int(self.experts.moe_intermediate_size) % 128 == 0)
        )

        # Call `self.experts(...)` through its module boundary so FSDP2's
        # `FSDPDeepseekV41Experts._pre_forward` unshards/prefetches expert weights
        # onto CUDA BF16/Fp8Weight (including under `enable_fsdp_offload=True`).
        w13_ref = self.experts.gate_up_proj
        local_experts = int(
            w13_ref.to_local().shape[0] if hasattr(w13_ref, "to_local") else w13_ref.shape[0]
        )
        if ep_size > 1 and local_experts < self.num_experts and use_fp8_sm100:
            carrier = _Dsv41SharedExpertCarrier(
                self.shared_experts.w1.weight,
                self.shared_experts.w3.weight,
                self.shared_experts.w2.weight,
                use_fp8=bool(self.shared_experts._dsv41_fp8_w8a8),
                fp8_backward=bool(self.shared_experts._dsv41_fp8_backward),
                down_tp_tree_leaves=int(self.shared_experts._dsv41_tp_tree_leaves),
            )
            out_2d = self.experts(
                x_2d,
                topk_ids,
                Fp32WeightCarrier(topk_weights),
                shared_carrier=carrier,
            )
            return out_2d.reshape(orig_shape)

        routed_out = self.experts(x_2d, topk_ids, Fp32WeightCarrier(topk_weights))
        shared_out = self.shared_experts(x_2d)
        return (routed_out + shared_out).reshape(orig_shape)


def _unwrap_dsv41_layer_fp32_pre_mix(
    _module: nn.Module,
    args: tuple[Any, ...],
    kwargs: dict[str, Any],
) -> tuple[tuple[Any, ...], dict[str, Any]]:
    """Unwrap ``Fp32WeightCarrier`` on ``pre_mix`` after FSDP2 ``cast_forward_inputs``."""
    if len(args) >= 2 and isinstance(args[1], Fp32WeightCarrier):
        args = (args[0], args[1].tensor, *args[2:])
    elif "pre_mix" in kwargs and isinstance(kwargs["pre_mix"], Fp32WeightCarrier):
        kwargs = dict(kwargs)
        kwargs["pre_mix"] = kwargs["pre_mix"].tensor
    return args, kwargs


class DeepseekV41DecoderLayer(GradientCheckpointingLayer):
    """Single-Pass mHC Decoder Layer with optional Engram, CSA2 Attention, and MoE FFN.

    Inherits :class:`~transformers.modeling_layers.GradientCheckpointingLayer` so
    ``PreTrainedModel.gradient_checkpointing_enable`` / ``activation_checkpointing_enable``
    arms ``self.gradient_checkpointing`` and ``self._gradient_checkpointing_func`` on every
    decoder layer (driving single-checkpoint Pass-1/Pass-2 execution across naked HF,
    ``install_row_metadata``, VeOmni ``install_veomni_row_metadata``, and FSDP2).
    """

    def __init__(
        self,
        config: DeepseekV41TextConfig,
        layer_id: int,
        engram_layout: EngramLayout | None = None,
    ) -> None:
        super().__init__()
        self.layer_id = int(layer_id)
        self.hidden_size = int(config.hidden_size)
        self.hc_mult = int(config.hc_mult)
        self.hc_sinkhorn_iters = int(config.hc_sinkhorn_iters)
        self.hc_eps = float(config.hc_eps)
        self.norm_eps = float(config.rms_norm_eps)

        self.attn_norm = DeepseekV41RMSNorm(self.hidden_size, eps=self.norm_eps)
        self.ffn_norm = DeepseekV41RMSNorm(self.hidden_size, eps=self.norm_eps)
        self.attn = DeepseekV41Attention(config, layer_id)
        self.ffn = DeepseekV41MoE(config, layer_id)
        self.engram: DeepseekV41Engram | None = (
            DeepseekV41Engram(config, layer_id, engram_layout)
            if (engram_layout is not None and layer_id in engram_layout.layer_ids)
            else None
        )

        mix_hc = (2 + self.hc_mult) * self.hc_mult
        hc_dim = self.hc_mult * self.hidden_size
        self.hc_attn_fn = nn.Parameter(torch.empty((mix_hc, hc_dim), dtype=torch.float32))
        self.hc_ffn_fn = nn.Parameter(torch.empty((mix_hc, hc_dim), dtype=torch.float32))
        self.hc_attn_base = nn.Parameter(torch.zeros((mix_hc,), dtype=torch.float32))
        self.hc_ffn_base = nn.Parameter(torch.zeros((mix_hc,), dtype=torch.float32))
        self.hc_attn_scale = nn.Parameter(torch.ones((3,), dtype=torch.float32))
        self.hc_ffn_scale = nn.Parameter(torch.ones((3,), dtype=torch.float32))
        # Preserve exact FP32 mHC ``pre_mix`` across FSDP2 ``cast_forward_inputs=True``:
        # FSDP2 registers ``_pre_forward`` with ``prepend=True``, so this non-prepended
        # pre-hook runs AFTER FSDP2 input casting and BEFORE activation checkpointing
        # so checkpoint receives raw FP32 ``pre_mix`` with full autograd flow.
        self.register_forward_pre_hook(
            _unwrap_dsv41_layer_fp32_pre_mix, prepend=False, with_kwargs=True
        )

    def forward(
        self,
        h: torch.Tensor,
        pre_mix: torch.Tensor,
        position_ids: torch.Tensor,
        cu_seqlens_q: torch.Tensor,
        max_seqlen_q: int,
        image_mask: torch.Tensor | None = None,
        engram_hash_ids: torch.Tensor | None = None,
        engram_mask: torch.Tensor | None = None,
        shared_compress_kv: torch.Tensor | None = None,
        shared_cu_seqlens_c: torch.Tensor | None = None,
        shared_index_k: torch.Tensor | None = None,
        shared_topk_idxs: torch.Tensor | None = None,
        shared_candidates: torch.Tensor | None = None,
        shared_win_topk: torch.Tensor | None = None,
        shared_comp_group_starts: torch.Tensor | None = None,
        shared_comp_cu_c: torch.Tensor | None = None,
    ) -> tuple[
        torch.Tensor,
        torch.Tensor,
        torch.Tensor | None,
        torch.Tensor | None,
        torch.Tensor | None,
        torch.Tensor | None,
        torch.Tensor | None,
    ]:
        if self.engram is not None and engram_hash_ids is not None:
            h = self.engram(h, engram_hash_ids, token_mask=engram_mask)

        # Attention sublayer wrapped in single-consumer mHC (zero AddBackward0 fanout on h).
        x, h_res, attn_pre, attn_post, attn_comb = mhc_sublayer_prepare(
            h,
            pre_mix,
            self.hc_attn_fn,
            self.hc_attn_scale,
            self.hc_attn_base,
            norm_eps=self.norm_eps,
            hc_mult=self.hc_mult,
            sinkhorn_iters=self.hc_sinkhorn_iters,
            hc_eps=self.hc_eps,
        )
        x = self.attn_norm(x)
        attn_kwargs: dict[str, Any] = dict(
            cu_seqlens_q=cu_seqlens_q,
            max_seqlen_q=max_seqlen_q,
            shared_compress_kv=shared_compress_kv,
            shared_cu_seqlens_c=shared_cu_seqlens_c,
            shared_index_k=shared_index_k,
            shared_topk_idxs=shared_topk_idxs,
            shared_candidates=shared_candidates,
        )
        if shared_win_topk is not None:
            attn_kwargs["shared_win_topk"] = shared_win_topk
        if shared_comp_group_starts is not None and shared_comp_cu_c is not None:
            attn_kwargs["shared_comp_group_starts"] = shared_comp_group_starts
            attn_kwargs["shared_comp_cu_c"] = shared_comp_cu_c
        (
            attn_out,
            out_compress_kv,
            out_cu_c,
            out_index_k,
            out_topk_idxs,
            out_candidates,
        ) = self.attn(
            x,
            position_ids,
            **attn_kwargs,
        )
        h, precomp_x_ffn = mhc_post_expand_with_next_x(
            attn_out, h_res, attn_post, attn_comb, attn_pre
        )

        # MoE FFN sublayer wrapped in single-consumer mHC (reuses 0-ULP precomputed x_ffn).
        x, h_res, ffn_pre, ffn_post, ffn_comb = mhc_sublayer_prepare(
            h,
            attn_pre,
            self.hc_ffn_fn,
            self.hc_ffn_scale,
            self.hc_ffn_base,
            norm_eps=self.norm_eps,
            hc_mult=self.hc_mult,
            sinkhorn_iters=self.hc_sinkhorn_iters,
            hc_eps=self.hc_eps,
            precomputed_x_collapsed=precomp_x_ffn,
        )
        x = self.ffn_norm(x)
        ffn_out = self.ffn(x, image_mask=image_mask)
        h = mhc_post_expand(ffn_out, h_res, ffn_post, ffn_comb)
        # Return only newly produced cross-layer KV/indexer tensors (None when passed
        # through unchanged from a prior layer) so FSDP2's ``RegisterPostBackwardFunction``
        # input view of ``shared_compress_kv`` is never returned back out of a consumer
        # layer as a view tensor (avoiding FSDP2 view-return warnings and spurious hook chaining).
        return (
            h,
            ffn_pre,
            None if out_compress_kv is shared_compress_kv else out_compress_kv,
            None if out_cu_c is shared_cu_seqlens_c else out_cu_c,
            None if out_index_k is shared_index_k else out_index_k,
            None if out_topk_idxs is shared_topk_idxs else out_topk_idxs,
            None if out_candidates is shared_candidates else out_candidates,
        )


# ---------------------------------------------------------------------------
# Frozen 32L 2D-RoPE ViT + Trainable Aligner (Exact Official Checkpoint Names)
# ---------------------------------------------------------------------------


class DeepseekV41VisionPatchEmbed(nn.Module):
    """Linear patch projection matching ``vision.patch_embed.proj.{weight,bias}``."""

    def __init__(self, config: DeepseekV41VisionConfig) -> None:
        super().__init__()
        patch_dim = 3 * int(config.patch_size) * int(config.patch_size)
        self.proj = nn.Linear(patch_dim, int(config.hidden_size), bias=True)


class DeepseekV41VisionAttention(nn.Module):
    """ViT self-attention weights matching ``vision.blocks.{i}.attn.{wqkv,wo}.{weight,bias}``."""

    def __init__(self, config: DeepseekV41VisionConfig) -> None:
        super().__init__()
        h = int(config.hidden_size)
        self.wqkv = nn.Linear(h, 3 * h, bias=True)
        self.wo = nn.Linear(h, h, bias=True)


class DeepseekV41VisionMLP(nn.Module):
    """ViT SwiGLU weights matching ``vision.blocks.{i}.mlp.{w1,w2}.weight``."""

    def __init__(self, config: DeepseekV41VisionConfig) -> None:
        super().__init__()
        h = int(config.hidden_size)
        inter = int(config.intermediate_size)
        self.w1 = nn.Linear(h, 2 * inter, bias=False)
        self.w2 = nn.Linear(inter, h, bias=False)


class DeepseekV41VisionBlock(nn.Module):
    """One ViT encoder block matching ``vision.blocks.{i}.*``."""

    def __init__(self, config: DeepseekV41VisionConfig) -> None:
        super().__init__()
        eps = float(getattr(config, "rms_norm_eps", 1e-6))
        h = int(config.hidden_size)
        self.norm1 = DeepseekV41RMSNorm(h, eps=eps)
        self.attn = DeepseekV41VisionAttention(config)
        self.norm2 = DeepseekV41RMSNorm(h, eps=eps)
        self.mlp = DeepseekV41VisionMLP(config)


class DeepseekV41VisionTower(nn.Module):
    """Frozen 32-layer 2D-RoPE ViT matching ``vision.{patch_embed,blocks,norm}.*``."""

    def __init__(self, config: DeepseekV41VisionConfig) -> None:
        super().__init__()
        self.config = config
        self.patch_embed = DeepseekV41VisionPatchEmbed(config)
        self.blocks = nn.ModuleList(
            [DeepseekV41VisionBlock(config) for _ in range(int(config.num_hidden_layers))]
        )
        self.norm = DeepseekV41RMSNorm(
            int(config.hidden_size), eps=float(getattr(config, "rms_norm_eps", 1e-6))
        )

    def extract_weights(self, aligner: DeepseekV41Aligner) -> DeepseekV41VisionWeights:
        """Assemble zero-copy :class:`DeepseekV41VisionWeights` referencing live Parameters."""
        layers = tuple(
            DeepseekV41VisionLayerWeights(
                norm1_weight=blk.norm1.weight,
                wqkv_weight=blk.attn.wqkv.weight,
                wqkv_bias=blk.attn.wqkv.bias,
                wo_weight=blk.attn.wo.weight,
                wo_bias=blk.attn.wo.bias,
                norm2_weight=blk.norm2.weight,
                w1_weight=blk.mlp.w1.weight,
                w2_weight=blk.mlp.w2.weight,
            )
            for blk in self.blocks
        )
        return DeepseekV41VisionWeights(
            patch_embed_weight=self.patch_embed.proj.weight,
            patch_embed_bias=self.patch_embed.proj.bias,
            layers=layers,
            norm_weight=self.norm.weight,
            aligner_w1_weight=aligner.w1.weight,
            aligner_w1_bias=aligner.w1.bias,
            aligner_w2_weight=aligner.w2.weight,
            aligner_w2_bias=aligner.w2.bias,
            rms_norm_eps=float(getattr(self.config, "rms_norm_eps", 1e-6)),
            rope_theta=float(self.config.rope_theta),
            downsample_ratio=int(self.config.downsample_ratio),
            hidden_size=int(self.config.hidden_size),
            intermediate_size=int(self.config.intermediate_size),
            patch_size=int(self.config.patch_size),
            num_heads=int(self.config.num_attention_heads),
            head_dim=int(self.config.hidden_size) // int(self.config.num_attention_heads),
        )


class DeepseekV41Aligner(nn.Module):
    """Trainable 3x3-unfold + 2-layer exact-erf GELU Aligner (``aligner.{w1,w2}.{weight,bias}``)."""

    def __init__(self, vision_config: DeepseekV41VisionConfig, text_hidden_size: int) -> None:
        super().__init__()
        self.downsample_ratio = int(vision_config.downsample_ratio)
        self.in_dim = int(vision_config.hidden_size) * self.downsample_ratio * self.downsample_ratio
        self.out_dim = int(text_hidden_size)
        self.w1 = nn.Linear(self.in_dim, self.out_dim, bias=True)
        self.w2 = nn.Linear(self.out_dim, self.out_dim, bias=True)

    def forward(
        self,
        patch_features: torch.Tensor,
        grids: Sequence[tuple[int, int]],
    ) -> torch.Tensor:
        return dsv41_aligner_forward(
            patch_features,
            grids,
            self.w1.weight,
            self.w1.bias,
            self.w2.weight,
            self.w2.bias,
            downsample_ratio=self.downsample_ratio,
        )


# ---------------------------------------------------------------------------
# PreTrainedModel, Backbone Model & CausalLM
# ---------------------------------------------------------------------------


def grids_from_image_grid_thw(
    image_grid_thw: torch.Tensor | Sequence[Sequence[int]],
) -> list[tuple[int, int]]:
    """Extract ``[(n_vit_h, n_vit_w), ...]`` from ``[N_img, 3]`` or ``[N_img, 2]`` grid metadata."""
    if isinstance(image_grid_thw, torch.Tensor):
        if image_grid_thw.ndim != 2 or int(image_grid_thw.shape[1]) not in (2, 3):
            raise ValueError(
                "Expected 2D image_grid_thw with 2 or 3 entries per image grid, "
                f"got shape {tuple(image_grid_thw.shape)}"
            )
        raw = image_grid_thw.detach().cpu().tolist()  # host-sync-ok: tiny [N_img, 2|3] image grid metadata
    else:
        raw = [list(g) for g in image_grid_thw]
    grids: list[tuple[int, int]] = []
    for row in raw:
        if len(row) == 3:
            _t, nh, nw = row
        elif len(row) == 2:
            nh, nw = row
        else:
            raise ValueError(f"Expected 2 or 3 entries per image grid, got {row!r}")
        grids.append((int(nh), int(nw)))
    return grids


def _grids_from_image_grid_thw(
    image_grid_thw: torch.Tensor | Sequence[Sequence[int]],
) -> list[tuple[int, int]]:
    return grids_from_image_grid_thw(image_grid_thw)


def _cu_seqlens_validated_against_rows(
    cu_seq_lens_q: torch.Tensor,
    rows_meta: Any,
) -> bool:
    """Return True iff ``cu_seq_lens_q`` is identical to or version-validated against ``rows_meta.cu_seqlens``."""
    rows_cu = getattr(rows_meta, "cu_seqlens", None)
    if rows_cu is None:
        return False
    if cu_seq_lens_q is rows_cu:
        return True
    validated = getattr(rows_meta, "_validated_cu_seqlens", None)
    if not validated:
        return False
    try:
        actual_ver: int | None = int(cu_seq_lens_q._version)
    except RuntimeError:
        actual_ver = None
    try:
        expected_ver: int | None = int(rows_cu._version)
    except RuntimeError:
        expected_ver = None
    return any(
        cu_seq_lens_q is prev_cu
        and actual_ver == prev_cu_ver
        and rows_cu is prev_exp
        and expected_ver == prev_exp_ver
        for prev_cu, prev_cu_ver, prev_exp, prev_exp_ver in validated
    )


def _resolve_engram_layout(text_cfg: DeepseekV41TextConfig) -> EngramLayout | None:
    layer_ids = tuple(int(i) for i in (text_cfg.engram_layer_ids or ()))
    if not layer_ids:
        return None
    n_heads = int(text_cfg.engram_n_heads)
    max_ng = int(text_cfg.engram_max_ngram_size)
    head_dim = int(text_cfg.engram_head_dim)
    engram_vocab = int(text_cfg.engram_vocab_size)
    if n_heads <= 0 or max_ng < 2 or head_dim <= 0:
        return None
    layout = EngramLayout.build(
        layer_ids=layer_ids,
        max_ngram_size=max_ng,
        n_heads=n_heads,
        vocab_size=engram_vocab,
        head_dim=head_dim,
    )
    declared = tuple(int(n) for n in (text_cfg.engram_num_embeddings or ()))
    if declared and declared != layout.num_embeddings:
        if len(declared) != len(layer_ids):
            raise ValueError(
                f"engram_num_embeddings length {len(declared)} != len(engram_layer_ids) {len(layer_ids)}"
            )
        for lid, dec, req in zip(layer_ids, declared, layout.num_embeddings):
            if dec < req:
                raise ValueError(
                    f"DeepSeek-V4.1 Engram layer {lid} engram_num_embeddings={dec} < "
                    f"prime-table capacity {req} (engram_vocab_size={engram_vocab})"
                )
        return EngramLayout(
            layer_ids=layer_ids,
            max_ngram_size=max_ng,
            n_heads=n_heads,
            head_dim=head_dim,
            primes=layout.primes,
            num_embeddings=declared,
        )
    return layout


def _peek_deepseek_v41_checkpoint_keys(
    path_str: str,
    *,
    cache_dir: str | os.PathLike[str] | None = None,
    revision: str | None = None,
) -> list[str]:
    """Read safetensors tensor key names from a local or cached checkpoint without loading weights."""
    raw_path = Path(path_str)
    local_dir = raw_path if raw_path.is_dir() else None

    def _resolve_file(fname: str) -> Path | None:
        if local_dir is not None:
            cand = local_dir / fname
            return cand if cand.is_file() else None
        try:
            from transformers.utils.hub import cached_file
        except ImportError:
            return None
        ck: dict[str, Any] = {"local_files_only": True}
        if cache_dir is not None:
            ck["cache_dir"] = cache_dir
        if revision is not None:
            ck["revision"] = revision
        try:
            resolved = cached_file(path_str, fname, **ck)
        except Exception:  # noqa: BLE001
            return None
        return Path(resolved) if resolved is not None else None

    idx_path = _resolve_file("model.safetensors.index.json")
    if idx_path is not None:
        try:
            data = json.loads(idx_path.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError):
            return []
        wmap = data.get("weight_map") if isinstance(data, dict) else None
        return [str(k) for k in wmap.keys()] if isinstance(wmap, dict) else []

    single = (
        raw_path
        if (raw_path.is_file() and raw_path.suffix == ".safetensors")
        else _resolve_file("model.safetensors")
    )
    shard_paths: list[Path] = []
    if single is not None:
        shard_paths = [single]
    elif local_dir is not None:
        shard_paths = sorted(local_dir.glob("*.safetensors"))
    if not shard_paths:
        return []
    try:
        from safetensors import safe_open
    except ImportError:
        return []
    keys: list[str] = []
    for sp in shard_paths:
        try:
            with safe_open(sp, framework="pt", device="cpu") as handle:
                keys.extend(str(k) for k in handle.keys())
        except Exception:  # noqa: BLE001
            continue
    return keys


class DeepseekV41PreTrainedModel(PreTrainedModel):
    config_class = DeepseekV41Config
    base_model_prefix = "model"
    supports_gradient_checkpointing = True
    _no_split_modules = ["DeepseekV41DecoderLayer", "DeepseekV41VisionBlock"]
    _keep_in_fp32_modules_strict = [
        "attn_sink",
        "hc_attn_fn",
        "hc_attn_base",
        "hc_attn_scale",
        "hc_ffn_fn",
        "hc_ffn_base",
        "hc_ffn_scale",
        "gate",
    ]

    @classmethod
    def from_pretrained(
        cls,
        pretrained_model_name_or_path: str | os.PathLike[str] | None,
        *model_args: Any,
        **kwargs: Any,
    ) -> Any:
        if pretrained_model_name_or_path is not None and kwargs.get("state_dict") is None:
            from invariant_kernel.kernels.deepseek_v41.spec import (
                find_unconverted_deepseek_v41_checkpoint_keys,
            )

            ckpt_keys = _peek_deepseek_v41_checkpoint_keys(
                os.fspath(pretrained_model_name_or_path),
                cache_dir=kwargs.get("cache_dir"),
                revision=kwargs.get("revision"),
            )
            unconverted = find_unconverted_deepseek_v41_checkpoint_keys(ckpt_keys)
            if unconverted:
                sample = ", ".join(unconverted[:4])
                raise ValueError(
                    f"{cls.__name__}.from_pretrained cannot directly load an unconverted "
                    f"official DeepSeek-V4.1 checkpoint (found {sample}). Load via "
                    "invariant_kernel.transformers.AutoInvariantModelForCausalLM.from_pretrained(...) "
                    "or VeOmni (DeepseekV41CheckpointTensorConverter) to convert per-expert "
                    "w1/w2/w3 and quantized weights into fused experts.gate_up_proj / "
                    "experts.down_proj parameters, or pass a pre-converted HF checkpoint."
                )
        return super().from_pretrained(pretrained_model_name_or_path, *model_args, **kwargs)

    def _init_weights(self, module: nn.Module) -> None:
        tcfg = self.config.get_text_config() if hasattr(self.config, "get_text_config") else self.config
        std = float(getattr(tcfg, "initializer_range", 0.02))
        if isinstance(module, nn.Linear):
            module.weight.data.normal_(mean=0.0, std=std)
            if module.bias is not None:
                module.bias.data.zero_()
        elif isinstance(module, nn.Embedding):
            module.weight.data.normal_(mean=0.0, std=std)
        elif isinstance(module, DeepseekV41RMSNorm):
            module.weight.data.fill_(1.0)
        elif isinstance(module, DeepseekV41Experts):
            module.gate_up_proj.data.normal_(mean=0.0, std=std)
            module.down_proj.data.normal_(mean=0.0, std=std)
        elif isinstance(module, DeepseekV41Gate):
            module.weight.data.normal_(mean=0.0, std=std)
            module.bias.data.zero_()
            if module.bias_vl is not None:
                module.bias_vl.data.zero_()
        elif isinstance(module, DeepseekV41DecoderLayer):
            module.hc_attn_fn.data.normal_(mean=0.0, std=std)
            module.hc_ffn_fn.data.normal_(mean=0.0, std=std)
            module.hc_attn_base.data.zero_()
            module.hc_ffn_base.data.zero_()
            module.hc_attn_scale.data.fill_(1.0)
            module.hc_ffn_scale.data.fill_(1.0)
        elif isinstance(module, DeepseekV41Attention):
            module.attn_sink.data.fill_(-1.0e30)
        elif isinstance(module, DeepseekV41ParallelEngramEmbedding):
            module.reset_parameters()


class DeepseekV41Model(DeepseekV41PreTrainedModel):
    """DeepSeek-V4.1-Flash multimodal backbone (Embed + ViT/Aligner + 40L mHC/CSA2/MoE/Engram)."""

    def __init__(self, config: DeepseekV41Config) -> None:
        super().__init__(config)
        text_cfg = config.get_text_config()
        self.text_config = text_cfg
        self.vision_config = config.vision_config
        self.vocab_size = int(text_cfg.vocab_size)
        self.hidden_size = int(text_cfg.hidden_size)
        self.hc_mult = int(text_cfg.hc_mult)
        self.image_token_id = int(getattr(config, "image_token_id", DEEPSEEK_V41_IMAGE_TOKEN_ID))
        self.engram_layout = _resolve_engram_layout(text_cfg)

        self.embed = nn.Embedding(self.vocab_size, self.hidden_size)
        self.layers = nn.ModuleList(
            [
                DeepseekV41DecoderLayer(text_cfg, i, engram_layout=self.engram_layout)
                for i in range(int(text_cfg.num_hidden_layers))
            ]
        )
        self.norm = DeepseekV41RMSNorm(self.hidden_size, eps=float(text_cfg.rms_norm_eps))

        if self.vision_config is not None and int(self.vision_config.num_hidden_layers) > 0:
            self.vision: DeepseekV41VisionTower | None = DeepseekV41VisionTower(self.vision_config)
            self.aligner: DeepseekV41Aligner | None = DeepseekV41Aligner(
                self.vision_config, self.hidden_size
            )
            self.image_start: nn.Parameter | None = nn.Parameter(torch.zeros(self.hidden_size))
            self.image_newline: nn.Parameter | None = nn.Parameter(torch.zeros(self.hidden_size))
            self.image_end: nn.Parameter | None = nn.Parameter(torch.zeros(self.hidden_size))
        else:
            self.vision = None
            self.aligner = None
            self.register_parameter("image_start", None)
            self.register_parameter("image_newline", None)
            self.register_parameter("image_end", None)

        # Engram rolling-hash tables (non-persistent buffers rebuilt from tokenizer / layout).
        if self.engram_layout is not None:
            comp_vocab = max(1, int(text_cfg.engram_compressed_vocab_size))
            self.engram_pad_id = int(text_cfg.engram_pad_token_id)
            self.register_buffer(
                "_engram_token_map",
                torch.arange(self.vocab_size, dtype=torch.int64) % comp_vocab,
                persistent=False,
            )
            self.register_buffer(
                "_engram_multipliers",
                compute_hash_multipliers(
                    self.engram_layout.layer_ids,
                    self.engram_layout.max_ngram_size,
                    comp_vocab,
                ),
                persistent=False,
            )
            self.register_buffer(
                "_engram_primes",
                self.engram_layout.primes_tensor(),
                persistent=False,
            )
            self.register_buffer(
                "_engram_offsets",
                self.engram_layout.offsets_tensor(),
                persistent=False,
            )
            self._engram_tokenizer_loaded: bool = False
        else:
            self.engram_pad_id = DSV41_ENGRAM_PAD_ID
            self._engram_tokenizer_loaded = True

        self._deepseek_v41_projector_text_guard_installed: bool = True
        self.gradient_checkpointing = False
        self.post_init()

    def get_input_embeddings(self) -> nn.Module:
        return self.embed

    def set_input_embeddings(self, value: nn.Module) -> None:
        self.embed = value  # type: ignore[assignment]

    def _ensure_engram_hash_buffers(self, device: torch.device) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        assert self.engram_layout is not None
        with torch.inference_mode(False), torch.no_grad():
            if not self._engram_tokenizer_loaded:
                model_dir = str(
                    getattr(self.config, "_dsv41_source_path", "")
                    or getattr(self.config, "_name_or_path", "")
                    or ""
                )
                tok_file = Path(model_dir) / "tokenizer.json" if model_dir else None
                if tok_file is not None and tok_file.is_file():
                    attach_deepseek_v41_engram_token_map(self, tok_file)
                elif int(self.vocab_size) == DSV41_ENGRAM_TOKENIZER_VOCAB_SIZE:
                    raise FileNotFoundError(
                        "DeepSeek-V4.1 real-vocab Engram requires tokenizer.json to build the "
                        f"compressed token map (checked {tok_file!r}); call "
                        "attach_deepseek_v41_engram_token_map(model, tokenizer_or_path) explicitly."
                    )
                else:
                    self._engram_tokenizer_loaded = True
            if (
                self._engram_token_map.device != device
                or self._engram_token_map.is_meta
                or self._engram_token_map.is_inference()
            ):
                comp_vocab = max(1, int(self.text_config.engram_compressed_vocab_size))
                if self._engram_token_map.is_meta:
                    self._buffers["_engram_token_map"] = (
                        torch.arange(self.vocab_size, device=device, dtype=torch.int64) % comp_vocab
                    )
                else:
                    tmap = self._engram_token_map.to(device=device)
                    self._buffers["_engram_token_map"] = tmap.clone() if tmap.is_inference() else tmap
            if (
                self._engram_multipliers.device != device
                or self._engram_multipliers.is_meta
                or self._engram_multipliers.is_inference()
            ):
                if self._engram_multipliers.is_meta:
                    comp_vocab = max(1, int(self.text_config.engram_compressed_vocab_size))
                    self._buffers["_engram_multipliers"] = compute_hash_multipliers(
                        self.engram_layout.layer_ids,
                        self.engram_layout.max_ngram_size,
                        comp_vocab,
                    ).to(device=device)
                else:
                    mult = self._engram_multipliers.to(device=device)
                    self._buffers["_engram_multipliers"] = mult.clone() if mult.is_inference() else mult
            if (
                self._engram_primes.device != device
                or self._engram_primes.is_meta
                or self._engram_primes.is_inference()
            ):
                self._buffers["_engram_primes"] = self.engram_layout.primes_tensor(device=device)
            if (
                self._engram_offsets.device != device
                or self._engram_offsets.is_meta
                or self._engram_offsets.is_inference()
            ):
                self._buffers["_engram_offsets"] = self.engram_layout.offsets_tensor(device=device)
        return (
            self._engram_token_map,
            self._engram_multipliers,
            self._engram_primes,
            self._engram_offsets,
        )

    def _merge_vision_and_aligner(
        self,
        h: torch.Tensor,
        *,
        input_ids: torch.Tensor | None,
        pixel_values: torch.Tensor | None,
        image_grid_thw: torch.Tensor | None,
        token_types: torch.Tensor | None,
        image_grids_cpu: Sequence[Sequence[int]] | None = None,
    ) -> torch.Tensor:
        if self.vision is None or self.aligner is None:
            return h
        has_images = pixel_values is not None and int(pixel_values.shape[0]) > 0
        if has_images:
            assert pixel_values is not None and (image_grid_thw is not None or image_grids_cpu is not None)
            assert (
                self.image_start is not None
                and self.image_newline is not None
                and self.image_end is not None
            )
            grids = (
                grids_from_image_grid_thw(image_grids_cpu)
                if image_grids_cpu is not None
                else _grids_from_image_grid_thw(image_grid_thw)  # type: ignore[arg-type]
            )
            patches_2d = (
                pixel_values.reshape(int(pixel_values.shape[0]), -1)
                .to(device=h.device, dtype=torch.bfloat16)
                .contiguous()
            )
            meta = build_dsv41_vit_metadata(
                grids,
                device=h.device,
                rope_dim=int(self.vision_config.hidden_size) // int(self.vision_config.num_attention_heads) // 2,
                rope_theta=float(self.vision_config.rope_theta),
                downsample_ratio=int(self.vision_config.downsample_ratio),
            )
            vit_weights = self.vision.extract_weights(self.aligner)
            with torch.no_grad():
                patch_features = dsv41_vision_backbone_encode(patches_2d, meta, vit_weights)
            image_embeds = self.aligner(patch_features, meta.grids).to(h.dtype)

            if token_types is not None:
                tt = token_types.to(device=h.device, dtype=torch.long)
                if tt.ndim == 1 and h.ndim == 3:
                    tt = tt.unsqueeze(0)
                h = torch.where(
                    (tt == _TOKEN_TYPE_IMAGE_START).unsqueeze(-1),
                    self.image_start.to(device=h.device, dtype=h.dtype),
                    h,
                )
                h = torch.where(
                    (tt == _TOKEN_TYPE_IMAGE_NEW_LINE).unsqueeze(-1),
                    self.image_newline.to(device=h.device, dtype=h.dtype),
                    h,
                )
                h = torch.where(
                    (tt == _TOKEN_TYPE_IMAGE_END).unsqueeze(-1),
                    self.image_end.to(device=h.device, dtype=h.dtype),
                    h,
                )
                img_slot_mask = (tt == _TOKEN_TYPE_IMAGE).unsqueeze(-1).expand_as(h)
                h = h.masked_scatter(img_slot_mask, image_embeds)
            elif input_ids is not None:
                spans = assemble_dsv41_image_spans(
                    image_embeds,
                    meta.grids,
                    self.image_start.to(device=h.device, dtype=h.dtype),
                    self.image_newline.to(device=h.device, dtype=h.dtype),
                    self.image_end.to(device=h.device, dtype=h.dtype),
                    downsample_ratio=int(self.vision_config.downsample_ratio),
                )
                img_mask = (input_ids.to(device=h.device) == self.image_token_id).unsqueeze(-1).expand_as(h)
                h = h.masked_scatter(img_mask, spans)
            return h

        # Text-only microbatch under FSDP2 with trainable aligner: run a 1-token zero-weighted
        # dummy touch inside root unshard scope so FSDP2 ReduceScatter stays symmetric across
        # mixed text-only vs multimodal ranks while contributing exact 0.0 (0-ULP).
        if torch.is_grad_enabled() and any(p.requires_grad for p in self.aligner.parameters()):
            r = int(self.vision_config.downsample_ratio)
            zero_patches = torch.zeros(
                (r * r, int(self.vision_config.hidden_size)),
                device=h.device,
                dtype=h.dtype,
            )
            dummy_al = self.aligner(zero_patches, [(r, r)])
            dummy_sum = dummy_al.float().sum() * 0.0
            for delim in (self.image_start, self.image_newline, self.image_end):
                if delim is not None and delim.requires_grad:
                    dummy_sum = dummy_sum + delim.float().sum() * 0.0
            h = h + dummy_sum.to(h.dtype)
        return h

    def forward(
        self,
        input_ids: torch.LongTensor | None = None,
        attention_mask: torch.Tensor | None = None,
        position_ids: torch.LongTensor | None = None,
        past_key_values: Any = None,
        inputs_embeds: torch.Tensor | None = None,
        pixel_values: torch.Tensor | None = None,
        image_grid_thw: torch.LongTensor | None = None,
        token_types: torch.LongTensor | None = None,
        image_mask: torch.BoolTensor | None = None,
        cu_seq_lens_q: torch.Tensor | None = None,
        cu_seq_lens_k: torch.Tensor | None = None,
        max_length_q: int | None = None,
        max_length_k: int | None = None,
        use_cache: bool | None = None,
        output_hidden_states: bool | None = None,
        return_dict: bool | None = None,
        **kwargs: Any,
    ) -> BaseModelOutputWithPast | tuple[Any, ...]:
        del past_key_values, cu_seq_lens_k, max_length_k, use_cache
        rows_meta = kwargs.pop("_deepseek_v41_rows", None)
        image_grids_cpu = kwargs.pop("_deepseek_v41_image_grids", None)
        packed_lengths_cpu: Sequence[int] | None = kwargs.pop("_deepseek_v41_packed_lengths", None)
        if rows_meta is None:
            rows_meta = current_rows()

        if (input_ids is None) == (inputs_embeds is None):
            raise ValueError("DeepseekV41Model requires exactly one of input_ids or inputs_embeds")

        if inputs_embeds is not None:
            h = inputs_embeds
            bsz, seqlen = int(h.shape[0]), int(h.shape[1])
            device = h.device
        else:
            assert input_ids is not None
            if input_ids.ndim == 1:
                input_ids = input_ids.unsqueeze(0)
            bsz, seqlen = int(input_ids.shape[0]), int(input_ids.shape[1])
            device = input_ids.device
            h = self.embed(input_ids)

        # Resolve image_mask / engram_mask with exact official semantics (TEXT=-1, image>=0).
        # Also handle callers passing multimodal `input_ids` (sentinel 129264) without `token_types`
        # so Engram masks image spans (`DEAD=-1`) and DeepseekV41Gate uses `bias_vl` matching Stage-2A vLLM.
        if image_mask is None:
            if token_types is not None:
                image_mask = token_types.to(device=device) >= 0
            elif input_ids is not None:
                image_mask = input_ids.to(device=device) == self.image_token_id
        if image_mask is not None:
            image_mask = image_mask.to(device=device, dtype=torch.bool)
            if image_mask.ndim == 1:
                image_mask = image_mask.unsqueeze(0)
        engram_mask = None if image_mask is None else ~image_mask

        # Resolve position_ids & packed cu_seqlens_q.
        if position_ids is None:
            position_ids = torch.arange(seqlen, device=device, dtype=torch.long).unsqueeze(0).expand(bsz, -1)
        else:
            position_ids = position_ids.to(device=device, dtype=torch.long)
            if position_ids.ndim == 1:
                position_ids = position_ids.unsqueeze(0)

        dense_valid_indices: torch.Tensor | None = None
        if cu_seq_lens_q is not None:
            cu_q = cu_seq_lens_q.to(device=device, dtype=torch.int32).contiguous()
            resolved_max_q = int(max_length_q) if max_length_q is not None else seqlen
            if (
                packed_lengths_cpu is None
                and rows_meta is not None
                and _cu_seqlens_validated_against_rows(cu_seq_lens_q, rows_meta)
            ):
                rows_lengths = getattr(rows_meta, "lengths", None)
                if rows_lengths is not None:
                    packed_lengths_cpu = tuple(int(length) for length in rows_lengths)
        elif rows_meta is not None and getattr(rows_meta, "cu_seqlens", None) is not None:
            cu_q = rows_meta.cu_seqlens.to(device=device, dtype=torch.int32).contiguous()
            rows_lengths = getattr(rows_meta, "lengths", None)
            if rows_lengths is not None:
                resolved_max_q = max((int(length) for length in rows_lengths), default=0)
                if packed_lengths_cpu is None:
                    packed_lengths_cpu = tuple(int(length) for length in rows_lengths)
            else:
                resolved_max_q = int(getattr(rows_meta, "max_seqlen", seqlen))
            rows_indices = getattr(rows_meta, "indices", None)
            if rows_indices is not None and int(rows_indices.numel()) < bsz * seqlen:
                dense_valid_indices = rows_indices.to(device=device, dtype=torch.long)
        elif bsz > 1:
            cu_q = torch.arange(0, (bsz + 1) * seqlen, seqlen, device=device, dtype=torch.int32)
            resolved_max_q = seqlen
            if packed_lengths_cpu is None:
                packed_lengths_cpu = tuple([seqlen] * bsz)
        else:
            cu_q = torch.tensor([0, seqlen], device=device, dtype=torch.int32)
            resolved_max_q = seqlen
            if packed_lengths_cpu is None:
                packed_lengths_cpu = (seqlen,)

        # Handle right-padded dense [B, S] attention_mask by gathering valid tokens if needed.
        if (
            attention_mask is not None
            and isinstance(attention_mask, torch.Tensor)
            and attention_mask.ndim == 2
            and cu_seq_lens_q is None
            and rows_meta is None
        ):
            lengths_list = deepseek_v41_right_padded_lengths(attention_mask, bsz, seqlen)
            if lengths_list and min(lengths_list) < seqlen:
                offsets = [0]
                for length in lengths_list:
                    offsets.append(offsets[-1] + int(length))
                cu_q = torch.tensor(offsets, device=device, dtype=torch.int32)
                resolved_max_q = max(int(length) for length in lengths_list)
                packed_lengths_cpu = tuple(int(length) for length in lengths_list)
                dense_valid_indices = torch.tensor(
                    [
                        row * seqlen + col
                        for row, length in enumerate(lengths_list)
                        for col in range(int(length))
                    ],
                    device=device,
                    dtype=torch.long,
                )

        # Compute Engram rolling hashes BEFORE overwriting image slots in h.
        engram_hashes: torch.Tensor | None = None
        if self.engram_layout is not None and input_ids is not None:
            tmap, mult, primes, offsets = self._ensure_engram_hash_buffers(device)
            with torch.no_grad():
                if dense_valid_indices is not None:
                    ids_valid = input_ids.reshape(-1).index_select(0, dense_valid_indices)
                    pos_valid = position_ids.reshape(-1).index_select(0, dense_valid_indices)
                    em_valid = (
                        None
                        if engram_mask is None
                        else engram_mask.reshape(-1).index_select(0, dense_valid_indices)
                    )
                    engram_hashes = engram_rolling_hash_packed(
                        ids_valid,
                        tmap,
                        mult,
                        primes,
                        offsets,
                        self.engram_pad_id,
                        token_mask=em_valid,
                        position_ids=pos_valid,
                    )
                else:
                    engram_hashes = engram_rolling_hash_packed(
                        input_ids,
                        tmap,
                        mult,
                        primes,
                        offsets,
                        self.engram_pad_id,
                        token_mask=engram_mask,
                        position_ids=position_ids,
                    )

        h = self._merge_vision_and_aligner(
            h,
            input_ids=input_ids,
            pixel_values=pixel_values,
            image_grid_thw=image_grid_thw,
            token_types=token_types,
            image_grids_cpu=image_grids_cpu,
        )

        # Flatten to packed valid tokens when dense padding was stripped.
        if dense_valid_indices is not None:
            h_work = h.reshape(-1, self.hidden_size).index_select(0, dense_valid_indices)
            pos_work = position_ids.reshape(-1).index_select(0, dense_valid_indices)
            img_mask_work = (
                None if image_mask is None else image_mask.reshape(-1).index_select(0, dense_valid_indices)
            )
            eng_mask_work = (
                None if engram_mask is None else engram_mask.reshape(-1).index_select(0, dense_valid_indices)
            )
        else:
            h_work = h.reshape(bsz * seqlen, self.hidden_size)
            pos_work = position_ids.reshape(bsz * seqlen)
            img_mask_work = None if image_mask is None else image_mask.reshape(bsz * seqlen)
            eng_mask_work = None if engram_mask is None else engram_mask.reshape(bsz * seqlen)
            if engram_hashes is not None:
                engram_hashes = engram_hashes.reshape(bsz * seqlen, self.engram_layout.n_layers, -1)

        # Expand to hc_mult=4 parallel residual streams.
        stream_h = expand_to_streams(h_work, hc_mult=self.hc_mult)
        pre_mix = make_identity_pre_mix(h_work, hc_mult=self.hc_mult)

        # Hoist window top-k index construction and packed compressor group plans once per
        # forward (shared across all 40 layers and preserved by GradientCheckpointingLayer
        # across Pass-2 recompute: eliminates 4x FWD + 4x BWD compressor.py `.item()` syncs).
        with torch.no_grad():
            shared_win_topk = dsv41_build_window_topk_idxs(
                pos_work.to(device=device, dtype=torch.int64),
                window_size=int(self.text_config.sliding_window),
                ring_mode=False,
                doc_local=False,
            )
            shared_comp_plans: dict[int, tuple[torch.Tensor, torch.Tensor]] = {}
            if packed_lengths_cpu is not None:
                t_work = int(pos_work.shape[0])
                if (
                    len(packed_lengths_cpu) + 1 == int(cu_q.numel())
                    and sum(int(x) for x in packed_lengths_cpu) == t_work
                ):
                    distinct_ratios = sorted(
                        {
                            int(getattr(layer.attn, "compress_ratio", 0))
                            for layer in self.layers
                            if getattr(layer.attn, "is_kv_source", False)
                            and int(getattr(layer.attn, "compress_ratio", 0)) > 0
                        }
                    )
                    for comp_r in distinct_ratios:
                        shared_comp_plans[comp_r] = dsv41_build_compressor_group_starts(
                            t_work,
                            ratio=comp_r,
                            device=device,
                            packed_lengths=packed_lengths_cpu,
                        )

        shared_compress_kv: torch.Tensor | None = None
        shared_cu_c: torch.Tensor | None = None
        shared_index_k: torch.Tensor | None = None
        shared_topk_idxs: torch.Tensor | None = None
        shared_candidates: torch.Tensor | None = None

        all_hidden_states: tuple[torch.Tensor, ...] | None = () if output_hidden_states else None
        for layer in self.layers:
            if all_hidden_states is not None:
                all_hidden_states = all_hidden_states + (mhc_pre_collapse(stream_h, pre_mix),)
            layer_hashes = (
                engram_hashes[:, layer.engram.layer_hash_index, :]
                if (layer.engram is not None and engram_hashes is not None)
                else None
            )
            layer_comp_plan = (
                shared_comp_plans.get(int(layer.attn.compress_ratio))
                if getattr(layer.attn, "is_kv_source", False)
                else None
            )
            (
                stream_h,
                pre_mix,
                new_compress_kv,
                new_cu_c,
                new_index_k,
                new_topk_idxs,
                new_candidates,
            ) = layer(
                stream_h,
                Fp32WeightCarrier(pre_mix),
                pos_work,
                cu_q,
                resolved_max_q,
                image_mask=img_mask_work,
                engram_hash_ids=layer_hashes,
                engram_mask=eng_mask_work,
                shared_compress_kv=shared_compress_kv,
                shared_cu_seqlens_c=shared_cu_c,
                shared_index_k=shared_index_k,
                shared_topk_idxs=shared_topk_idxs,
                shared_candidates=shared_candidates,
                shared_win_topk=shared_win_topk,
                shared_comp_group_starts=(None if layer_comp_plan is None else layer_comp_plan[0]),
                shared_comp_cu_c=(None if layer_comp_plan is None else layer_comp_plan[1]),
            )
            if new_compress_kv is not None:
                shared_compress_kv = new_compress_kv
            if new_cu_c is not None:
                shared_cu_c = new_cu_c
            if new_index_k is not None:
                shared_index_k = new_index_k
            if new_topk_idxs is not None:
                shared_topk_idxs = new_topk_idxs
            if new_candidates is not None:
                shared_candidates = new_candidates

        collapsed = mhc_pre_collapse(stream_h, pre_mix)
        normed = self.norm(collapsed)
        if dense_valid_indices is not None:
            out_h = torch.zeros((bsz * seqlen, self.hidden_size), device=device, dtype=normed.dtype)
            out_h = out_h.index_copy(0, dense_valid_indices, normed)
            out_h = out_h.reshape(bsz, seqlen, self.hidden_size)
        else:
            out_h = normed.reshape(bsz, seqlen, self.hidden_size)

        if all_hidden_states is not None:
            all_hidden_states = all_hidden_states + (out_h,)

        if return_dict is False:
            return (out_h, None, all_hidden_states)
        return BaseModelOutputWithPast(
            last_hidden_state=out_h,
            past_key_values=None,
            hidden_states=all_hidden_states,
            attentions=None,
        )


class DeepseekV41ForCausalLM(DeepseekV41PreTrainedModel):
    """DeepSeek-V4.1-Flash causal LM wrapper with bounded-memory chunked LM-head scoring."""

    _tied_weights_keys: list[str] = []

    def __init__(self, config: DeepseekV41Config) -> None:
        super().__init__(config)
        text_cfg = config.get_text_config()
        self.model = DeepseekV41Model(config)
        self.vocab_size = int(text_cfg.vocab_size)
        self.lm_head = nn.Linear(int(text_cfg.hidden_size), self.vocab_size, bias=False)
        self.post_init()

    def get_input_embeddings(self) -> nn.Module:
        return self.model.embed

    def set_input_embeddings(self, value: nn.Module) -> None:
        self.model.embed = value  # type: ignore[assignment]

    def get_output_embeddings(self) -> nn.Module:
        return self.lm_head

    def set_output_embeddings(self, new_embeddings: nn.Module) -> None:
        self.lm_head = new_embeddings  # type: ignore[assignment]

    def forward(
        self,
        input_ids: torch.LongTensor | None = None,
        attention_mask: torch.Tensor | None = None,
        position_ids: torch.LongTensor | None = None,
        past_key_values: Any = None,
        inputs_embeds: torch.Tensor | None = None,
        labels: torch.LongTensor | None = None,
        pixel_values: torch.Tensor | None = None,
        image_grid_thw: torch.LongTensor | None = None,
        token_types: torch.LongTensor | None = None,
        image_mask: torch.BoolTensor | None = None,
        use_cache: bool | None = None,
        output_hidden_states: bool | None = None,
        return_dict: bool | None = None,
        logits_to_keep: int | torch.Tensor = 0,
        **kwargs: Any,
    ) -> CausalLMOutputWithPast | tuple[Any, ...]:
        outputs = self.model(
            input_ids=input_ids,
            attention_mask=attention_mask,
            position_ids=position_ids,
            past_key_values=past_key_values,
            inputs_embeds=inputs_embeds,
            pixel_values=pixel_values,
            image_grid_thw=image_grid_thw,
            token_types=token_types,
            image_mask=image_mask,
            use_cache=use_cache,
            output_hidden_states=output_hidden_states,
            return_dict=True,
            **kwargs,
        )
        hidden_states = outputs.last_hidden_state
        if isinstance(logits_to_keep, int):
            slice_indices: slice | torch.Tensor = (
                slice(-logits_to_keep, None) if logits_to_keep > 0 else slice(None)
            )
        else:
            slice_indices = logits_to_keep
        logits = self.lm_head(hidden_states[:, slice_indices, :])

        loss = None
        if labels is not None:
            shift_logits = logits[..., :-1, :].float().contiguous()
            shift_labels = labels[..., 1:].to(device=shift_logits.device, dtype=torch.long).contiguous()
            loss = F.cross_entropy(
                shift_logits.reshape(-1, int(shift_logits.shape[-1])),
                shift_labels.reshape(-1),
                ignore_index=-100,
            )

        if return_dict is False:
            out_t = (logits,) + (outputs.hidden_states,)
            return (loss,) + out_t if loss is not None else out_t
        return CausalLMOutputWithPast(
            loss=loss,
            logits=logits,
            past_key_values=None,
            hidden_states=outputs.hidden_states,
            attentions=None,
        )


# ---------------------------------------------------------------------------
# Engram Parallel & Tokenizer Map Helpers
# ---------------------------------------------------------------------------

_TOKEN_MAP_CACHE_LOCK = threading.Lock()
_TOKEN_MAP_CACHE: dict[str, tuple[list[int], int]] = {}


def attach_deepseek_v41_engram_token_map(
    model: nn.Module,
    tokenizer_or_path: Any,
) -> tuple[int, int]:
    """Build and install the exact compressed Engram token map & multipliers on ``model``."""
    text = deepseek_v41_text_model(model)
    layout = getattr(text, "engram_layout", None)
    if layout is None:
        return 0, 0

    if isinstance(tokenizer_or_path, (str, Path)):
        tok_path = Path(tokenizer_or_path)
        if tok_path.is_dir():
            tok_path = tok_path / "tokenizer.json"
        if not tok_path.is_file():
            raise FileNotFoundError(
                f"DeepSeek-V4.1 Engram tokenizer file not found: {tok_path}"
            )
        key = str(tok_path.resolve())
        with _TOKEN_MAP_CACHE_LOCK:
            cached = _TOKEN_MAP_CACHE.get(key)
        if cached is None:
            from tokenizers import Tokenizer

            tok = Tokenizer.from_file(key)
            cached = build_compressed_token_map(tok)
            with _TOKEN_MAP_CACHE_LOCK:
                _TOKEN_MAP_CACHE[key] = cached
        tmap_list, comp_vocab = cached
    else:
        tmap_list, comp_vocab = build_compressed_token_map(tokenizer_or_path)

    expected_comp = int(text.text_config.engram_compressed_vocab_size)
    if (
        int(text.vocab_size) == DSV41_ENGRAM_TOKENIZER_VOCAB_SIZE
        and int(comp_vocab) != expected_comp
    ):
        raise RuntimeError(
            f"DeepSeek-V4.1 Engram tokenizer compressed vocab mismatch: "
            f"got {comp_vocab}, expected {expected_comp}"
        )

    dev = text._engram_token_map.device
    if dev.type == "meta":
        dev = torch.device("cpu")
    with torch.inference_mode(False), torch.no_grad():
        text._buffers["_engram_token_map"] = torch.tensor(tmap_list, dtype=torch.int64, device=dev)
        text._buffers["_engram_multipliers"] = compute_hash_multipliers(
            layout.layer_ids, layout.max_ngram_size, comp_vocab
        ).to(device=dev)
    raw_pad_id = int(text.text_config.engram_pad_token_id)
    text.engram_pad_id = (
        int(tmap_list[raw_pad_id]) if 0 <= raw_pad_id < len(tmap_list) else raw_pad_id
    )
    text._engram_tokenizer_loaded = True
    return len(tmap_list), int(comp_vocab)


def configure_deepseek_v41_engram_parallel(
    model: nn.Module,
    *,
    emb_group: Any = None,
    emb_rank: int = 0,
    emb_world_size: int = 1,
    sharded_mode: str = "all_reduce",
    reallocate: bool = True,
) -> int:
    """Configure row-sharded frozen FP8 Engram tables across ``emb_parallel``."""
    configured = 0
    for mod in model.modules():
        if isinstance(mod, DeepseekV41ParallelEngramEmbedding):
            mod.configure_emb_parallel(
                emb_group=emb_group,
                emb_rank=emb_rank,
                emb_world_size=emb_world_size,
                sharded_mode=sharded_mode,
                reallocate=reallocate,
            )
            configured += 1
    return configured


# ---------------------------------------------------------------------------
# Complete 0-ULP SM100 Operator Installer (HF / Standalone / VeOmni Base)
# ---------------------------------------------------------------------------


def install_deepseek_v41_hf_forward(
    model: nn.Module,
    *,
    strict: bool = False,
    fp8_w8a8: bool = False,
    fp8_backward: bool | None = None,
    fp8_use_ue8m0: bool = True,
    enable_kv_round: bool = False,
    ep_state_fn: Callable[[], tuple[int, int, Any]] | None = None,
    install_hf_row_metadata: bool = True,
    install_output_hooks: bool = True,
    tp_tree_leaves: int = 0,
    ep_tree_leaves: int = 0,
    train_vision_projector: bool = True,
) -> dict[str, Any]:
    """Bind all 0-ULP SM100 DeepSeek-V4.1 operators onto ``model`` in-place.

    Does not replace any ``nn.Parameter`` or mutate checkpoint keys.
    """
    tp_leaves = int(tp_tree_leaves)
    ep_leaves = int(ep_tree_leaves)
    if tp_leaves not in SUPPORTED_DEEPSEEK_V41_TP_TREE_LEAVES:
        raise ValueError(
            f"Unsupported tp_tree_leaves={tp_leaves}; expected one of {SUPPORTED_DEEPSEEK_V41_TP_TREE_LEAVES}"
        )
    if ep_leaves not in SUPPORTED_DEEPSEEK_V41_EP_TREE_LEAVES:
        raise ValueError(
            f"Unsupported ep_tree_leaves={ep_leaves}; expected one of {SUPPORTED_DEEPSEEK_V41_EP_TREE_LEAVES}"
        )

    resolved_fp8_bwd = bool(fp8_w8a8) if fp8_backward is None else bool(fp8_backward)
    resolved_ep_fn = resolve_ep_state if ep_state_fn is None else ep_state_fn

    text = deepseek_v41_text_model(model)
    layers = list(getattr(text, "layers", ()))
    if strict and len(layers) != DEEPSEEK_V41_FULL_LAYERS:
        raise RuntimeError(
            f"DeepSeek-V4.1 strict census expected {DEEPSEEK_V41_FULL_LAYERS} layers, got {len(layers)}"
        )

    counts: dict[str, int] = {
        "layers": len(layers),
        "rms_norms": 0,
        "bf16_linears": 0,
        "fp8_linears": 0,
        "attentions": 0,
        "compressors": 0,
        "indexers": 0,
        "moes": 0,
        "engrams": 0,
        "vision_blocks": 0,
        "aligners": 0,
    }

    def _bind_norm(norm_mod: nn.Module | None) -> None:
        if norm_mod is None:
            return
        norm_mod.forward = MethodType(_dsv41_rms_norm_mod_forward, norm_mod)
        norm_mod._deepseek_v41_invariant_norm = True
        counts["rms_norms"] += 1

    def _bind_linear(
        lin: nn.Linear | None,
        *,
        allow_fp8: bool,
        row_parallel_tp_leaves: int = 1,
    ) -> None:
        if lin is None:
            return
        use_fp8_here = bool(fp8_w8a8 and allow_fp8 and _fp8_weight_eligible(lin.weight))
        lin._dsv41_fp8_w8a8 = use_fp8_here
        lin._dsv41_fp8_use_ue8m0 = bool(fp8_use_ue8m0)
        lin._dsv41_fp8_backward = resolved_fp8_bwd
        lin._dsv41_tp_tree_leaves = int(row_parallel_tp_leaves)
        if use_fp8_here:
            lin.forward = MethodType(_dsv41_fp8_linear_mod_forward, lin)
            counts["fp8_linears"] += 1
        else:
            lin.forward = MethodType(_dsv41_bf16_linear_mod_forward, lin)
            counts["bf16_linears"] += 1

    _bind_norm(getattr(text, "norm", None))
    for layer in layers:
        _bind_norm(getattr(layer, "attn_norm", None))
        _bind_norm(getattr(layer, "ffn_norm", None))

        attn: DeepseekV41Attention | None = getattr(layer, "attn", None)
        if attn is not None:
            counts["attentions"] += 1
            wo_b_fp8 = bool(fp8_w8a8 and _fp8_weight_eligible(attn.wo_b.weight))
            wo_b_leaves = _resolve_dsv41_wo_b_tp_tree_leaves(
                tp_leaves,
                int(attn.wo_b.in_features),
                int(attn.wo_b.out_features),
                use_fp8=wo_b_fp8,
            )
            attn._dsv41_enable_kv_round = bool(enable_kv_round)
            attn._dsv41_fp8_w8a8 = bool(fp8_w8a8)
            attn._dsv41_fp8_use_ue8m0 = bool(fp8_use_ue8m0)
            attn._dsv41_fp8_backward = resolved_fp8_bwd
            attn._dsv41_tp_tree_leaves = wo_b_leaves
            _bind_norm(attn.q_norm)
            _bind_norm(attn.kv_norm)
            _bind_linear(attn.wq_a, allow_fp8=True)
            _bind_linear(attn.wq_b, allow_fp8=True)
            _bind_linear(attn.wkv, allow_fp8=True)
            _bind_linear(attn.wo_b, allow_fp8=True, row_parallel_tp_leaves=wo_b_leaves)
            if attn.compressor is not None:
                counts["compressors"] += 1
            if attn.indexer is not None:
                counts["indexers"] += 1
                _bind_linear(attn.indexer.wq_b, allow_fp8=True)
                if attn.indexer.wk is not None:
                    _bind_linear(attn.indexer.wk, allow_fp8=False)
                if attn.indexer.k_norm is not None:
                    _bind_norm(attn.indexer.k_norm)

        moe: DeepseekV41MoE | None = getattr(layer, "ffn", None)
        if moe is not None:
            counts["moes"] += 1
            moe._dsv41_fp8_w8a8 = bool(fp8_w8a8)
            moe._dsv41_fp8_use_ue8m0 = bool(fp8_use_ue8m0)
            moe._dsv41_fp8_backward = resolved_fp8_bwd
            moe._dsv41_ep_tree_leaves = ep_leaves
            moe._dsv41_tp_tree_leaves = tp_leaves
            moe._dsv41_ep_state_fn = resolved_ep_fn
            moe.experts._dsv41_fp8_w8a8 = bool(fp8_w8a8)
            moe.experts._dsv41_fp8_use_ue8m0 = bool(fp8_use_ue8m0)
            moe.experts._dsv41_fp8_backward = resolved_fp8_bwd
            moe.experts._dsv41_ep_tree_leaves = ep_leaves
            moe.experts._dsv41_ep_state_fn = resolved_ep_fn
            moe.shared_experts._dsv41_fp8_w8a8 = bool(fp8_w8a8)
            moe.shared_experts._dsv41_fp8_use_ue8m0 = bool(fp8_use_ue8m0)
            moe.shared_experts._dsv41_fp8_backward = resolved_fp8_bwd
            # vLLM DeepseekV41InvariantSharedExpert replicates I=2304 across TP ranks
            # (zero TP AllReduce, 0-ULP across TP=1..8), so down_tp_tree_leaves stays 1.
            moe.shared_experts._dsv41_tp_tree_leaves = 1

        eng: DeepseekV41Engram | None = getattr(layer, "engram", None)
        if eng is not None:
            counts["engrams"] += 1
            _bind_linear(eng.wkv, allow_fp8=True)

    vis = deepseek_v41_vision_backbone(model)
    if vis is not None:
        counts["vision_blocks"] = len(getattr(vis, "blocks", ()))
        vis.requires_grad_(False)
        vis.eval()

    aligner = deepseek_v41_aligner(model)
    if aligner is not None:
        counts["aligners"] = 1
        aligner.requires_grad_(bool(train_vision_projector))
        if train_vision_projector:
            aligner.train()
        else:
            aligner.eval()
        for delim_name in ("image_start", "image_newline", "image_end"):
            p = getattr(text, delim_name, None)
            if isinstance(p, nn.Parameter):
                p.requires_grad_(bool(train_vision_projector))

    if getattr(text, "engram_layout", None) is not None and not getattr(
        text, "_engram_tokenizer_loaded", False
    ):
        cfg_obj = getattr(model, "config", None)
        src_dir = str(
            getattr(cfg_obj, "_dsv41_source_path", "")
            or getattr(cfg_obj, "_name_or_path", "")
            or ""
        )
        tok_file = Path(src_dir) / "tokenizer.json" if src_dir else None
        if tok_file is not None and tok_file.is_file():
            attach_deepseek_v41_engram_token_map(model, tok_file)

    if install_hf_row_metadata:
        install_row_metadata(text, validator=deepseek_v41_right_padded_lengths)

    if install_output_hooks and hasattr(model, "lm_head"):
        from .chunked_output import install_chunked_output

        install_chunked_output(model)

    preserve_deepseek_v41_fp32_params(model)
    model._deepseek_v41_invariant_installed = True
    model._deepseek_v41_fp8_w8a8 = bool(fp8_w8a8)
    model._deepseek_v41_enable_kv_round = bool(enable_kv_round)
    model._deepseek_v41_tp_tree_leaves = tp_leaves
    model._deepseek_v41_ep_tree_leaves = ep_leaves
    model._deepseek_v41_operator_census = dict(counts)
    return counts


__all__ = [
    "ACTIVE_ROWS",
    "DEEPSEEK_V41_FULL_LAYERS",
    "DEEPSEEK_V41_FULL_ROUTED_EXPERTS",
    "DEEPSEEK_V41_HIDDEN_SIZE",
    "DEEPSEEK_V41_IMAGE_TOKEN_ID",
    "DEEPSEEK_V41_ROUTE_SCALE",
    "DEEPSEEK_V41_SWIGLU_LIMIT",
    "DEEPSEEK_V41_TOP_K",
    "DEEPSEEK_V41_VOCAB_SIZE",
    "DeepseekV41Aligner",
    "DeepseekV41Attention",
    "DeepseekV41Compressor",
    "DeepseekV41Config",
    "DeepseekV41DecoderLayer",
    "DeepseekV41Engram",
    "DeepseekV41Experts",
    "DeepseekV41ForCausalLM",
    "DeepseekV41Gate",
    "DeepseekV41Indexer",
    "DeepseekV41MoE",
    "DeepseekV41Model",
    "DeepseekV41ParallelEngramEmbedding",
    "DeepseekV41PreTrainedModel",
    "DeepseekV41RMSNorm",
    "DeepseekV41SharedExpert",
    "DeepseekV41TextConfig",
    "DeepseekV41VisionAttention",
    "DeepseekV41VisionBlock",
    "DeepseekV41VisionConfig",
    "DeepseekV41VisionMLP",
    "DeepseekV41VisionPatchEmbed",
    "DeepseekV41VisionTower",
    "RowMetadata",
    "SUPPORTED_DEEPSEEK_V41_EP_TREE_LEAVES",
    "SUPPORTED_DEEPSEEK_V41_TP_TREE_LEAVES",
    "attach_deepseek_v41_engram_token_map",
    "configure_deepseek_v41_engram_parallel",
    "current_rows",
    "deepseek_v41_aligner",
    "deepseek_v41_bf16_linear_forward",
    "deepseek_v41_bf16_linear_into",
    "deepseek_v41_fp32_parameters",
    "deepseek_v41_fp8_ep_all2all_moe",
    "deepseek_v41_frozen_vit_backbone_modules",
    "deepseek_v41_frozen_vit_backbone_parameters",
    "deepseek_v41_right_padded_lengths",
    "deepseek_v41_text_model",
    "deepseek_v41_vision_backbone",
    "ensure_meta_deepseek_v41_fp32_params",
    "install_deepseek_v41_hf_forward",
    "install_row_metadata",
    "is_deepseek_v41_config",
    "is_deepseek_v41_fp32_buffer_name",
    "is_deepseek_v41_fp32_param_name",
    "is_deepseek_v41_fp32_state_name",
    "is_deepseek_v41_frozen_param_name",
    "prepare_rows",
    "preserve_deepseek_v41_fp32_params",
    "rows_for_layer",
]
