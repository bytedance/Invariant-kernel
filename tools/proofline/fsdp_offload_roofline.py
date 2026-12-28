#!/usr/bin/env python3
# Copyright (c) 2026 ByteDance Ltd. and/or its affiliates
# SPDX-License-Identifier: MIT
"""General parameterized FSDP2 + CPU-offload training system roofline model.

Models per-step wall time, achieved MFU, GPU HBM capacity, host RAM footprint
(including power-of-two ``CachingHostAllocator`` pinned rounding for non-power-of-2
hidden dimensions), and three closed-form token inflection points across arbitrary
dense/MoE LLMs and multi-GPU cluster topologies.

Pure Python standard library (zero runtime dependency on ``torch`` or CUDA) so the
CLI and importable helpers run in milliseconds on any CPU host.
"""

from __future__ import annotations

import argparse
from dataclasses import dataclass, replace
import json
import math
from pathlib import Path
import sys
from typing import Any, Literal, Sequence

OffloadMode = Literal[
    "none",
    "swap_adamw",
    "fsdp_offload_stock",
    "fsdp_offload_async_acc",
    "fsdp_offload_fast_opt",
]

OFFLOAD_MODES: tuple[OffloadMode, ...] = (
    "none",
    "swap_adamw",
    "fsdp_offload_stock",
    "fsdp_offload_async_acc",
    "fsdp_offload_fast_opt",
)

# Active planning offload regimes (bit-exact async grad_acc + CPU fused AdamW + MKL clip).
ACTIVE_PLANNING_OFFLOAD_MODES: tuple[OffloadMode, ...] = (
    "none",
    "swap_adamw",
    "fsdp_offload_fast_opt",
)

HARD_OOM_FACTOR: float = 1.15
TIGHT_CAPACITY_FACTOR: float = 0.90

GIB: float = float(1024**3)
GB: float = 1.0e9
PINNED_NON_POW2_ROUNDING_FACTOR: float = 4.0 / 3.0
DEFAULT_GRAD_CKPT_COMPUTE_MULT: float = 4.0 / 3.0


def _is_non_pow2(value: int) -> bool:
    return value > 0 and (value & (value - 1)) != 0


def _causal_sparse_pairs_per_token(seq_len: int, window_or_topk: int | None) -> float:
    """Exact mean causal attended KV pairs per query token for a sequence of length ``seq_len``.

    Matches ``_estimate_glm5_flops`` (``integrations/veomni/glm5.py``, registered into VeRL's flops counter):
    - Dense causal (``k is None`` or ``seq_len <= k``): ``(S^2 / 2) / S = S / 2``.
    - Sparse top-k / sliding window (``seq_len > k``): ``k * (S - k / 2) / S``.
    """
    s = float(seq_len)
    if window_or_topk is None or window_or_topk <= 0 or seq_len <= window_or_topk:
        return s / 2.0
    k = float(window_or_topk)
    return k * (s - k / 2.0) / s


@dataclass(frozen=True)
class ModelProfile:
    """Architecture and activation-memory profile for any dense or MoE LLM."""

    name: str
    total_params: float
    active_trainable_params: float
    active_fwd_only_params: float = 0.0
    num_layers: int = 1
    hidden_size: int = 4096
    num_attention_heads: int = 32
    q_head_dim: int = 128
    v_head_dim: int = 128
    sparse_topk: int | None = None
    indexer_full_layers: int = 0
    index_n_heads: int = 0
    index_head_dim: int = 0
    grad_ckpt_compute_mult: float = DEFAULT_GRAD_CKPT_COMPUTE_MULT
    hbm_base_gib: float | None = None
    hbm_gib_per_1k_tok: float | None = None
    hbm_resv_overhead_gib: float = 13.0
    non_pow2_hidden: bool | None = None
    # Optional hybrid-attention & long-context workspace extensions.
    attn_layers: int | None = None
    swa_layers: int = 0
    sliding_window: int | None = None
    global_head_dim: int | None = None
    hbm_gib_per_1k_seq: float | None = None
    # Optional MoE & KV-cache geometry for multi-dimensional parallelism & inference planning.
    num_experts: int = 0
    top_k_experts: int = 0
    num_moe_layers: int = 0
    moe_expert_params: float | None = None
    num_kv_heads: int | None = None
    kv_lora_rank: int | None = None
    qk_rope_head_dim: int = 0
    # Optional AttnRes, frozen vision, mixed MXFP8, and paged short-conv extensions (e.g. Inkling-2).
    attn_res_blocks: int = 0
    frozen_vision_params: float = 0.0
    replicated_inference_params: float = 0.0
    moe_quant_bytes_per_param: float | None = None
    sconv_kernel_size: int = 0
    # Optional mHC multi-stream residual & frozen emb_parallel Engram tables (e.g. DeepSeek-V4.1).
    hc_mult: int = 1
    frozen_sharded_engram_gib: float = 0.0

    def __post_init__(self) -> None:
        if self.total_params <= 0:
            raise ValueError(f"total_params must be > 0, got {self.total_params}")
        if self.active_trainable_params <= 0:
            raise ValueError(
                f"active_trainable_params must be > 0, got {self.active_trainable_params}"
            )
        if self.active_fwd_only_params < 0:
            raise ValueError(
                f"active_fwd_only_params must be >= 0, got {self.active_fwd_only_params}"
            )
        if self.num_layers <= 0 or self.hidden_size <= 0:
            raise ValueError(
                f"num_layers and hidden_size must be > 0, got ({self.num_layers}, {self.hidden_size})"
            )
        if self.num_attention_heads <= 0 or self.q_head_dim <= 0 or self.v_head_dim <= 0:
            raise ValueError("Attention head count and head dims must be > 0")
        if self.grad_ckpt_compute_mult <= 0:
            raise ValueError(
                f"grad_ckpt_compute_mult must be > 0, got {self.grad_ckpt_compute_mult}"
            )
        if self.hc_mult <= 0:
            raise ValueError(f"hc_mult must be >= 1, got {self.hc_mult}")
        if self.frozen_sharded_engram_gib < 0.0:
            raise ValueError(
                f"frozen_sharded_engram_gib must be >= 0, got {self.frozen_sharded_engram_gib}"
            )

        if self.non_pow2_hidden is None:
            object.__setattr__(self, "non_pow2_hidden", _is_non_pow2(int(self.hidden_size)))

        if self.attn_layers is None:
            object.__setattr__(self, "attn_layers", int(self.num_layers))

        if self.hbm_base_gib is None:
            # Auto-estimate static active-layer FSDP unsharded weight/grad + NCCL/cuBLAS
            # workspace floor (calibrated to 37.0 GiB on 744B GLM-5.3 FP32 reduce_dtype).
            est_base = max(6.0, min(48.0, 6.0 + 0.0417 * (self.total_params / 1.0e9)))
            object.__setattr__(self, "hbm_base_gib", round(est_base, 2))

        if self.hbm_gib_per_1k_tok is None:
            # First-principles activation slope under gradient checkpointing:
            # (L * hc_mult + attn_res_blocks) * H * 2B (BF16 multi-stream mHC / layer inputs +
            # deduplicated AttnRes block tuple) + sparse indexer int32 topk indices (if any) +
            # 1-layer recompute & chunked-logits overhead.
            ckpt_hidden_gib = (
                (self.num_layers * self.hc_mult + self.attn_res_blocks)
                * self.hidden_size
                * 2.0
                * 1000.0
                / GIB
            )
            indexer_topk_gib = (
                self.indexer_full_layers * int(self.sparse_topk) * 4.0 * 1000.0 / GIB
                if self.indexer_full_layers > 0 and self.sparse_topk
                else 0.0
            )
            if indexer_topk_gib > 0.0 and self.hc_mult == 1:
                est_slope = ckpt_hidden_gib + indexer_topk_gib
            else:
                est_slope = ckpt_hidden_gib * 1.15 + indexer_topk_gib
            if self.grad_ckpt_compute_mult <= 1.05:
                # Without activation checkpointing, intermediate activations grow ~4x.
                est_slope *= 4.0
            object.__setattr__(self, "hbm_gib_per_1k_tok", round(est_slope, 4))

        if self.hbm_gib_per_1k_seq is None:
            # FlashAttention-style dense/SWA backward uses O(1) workspace in seq_len;
            # sparse DSA / IndexShare cuDNN backward + long-context buffers add ~0.75 GiB/1K seq
            # scaled by attention head volume relative to GLM-5.3 (64 heads * 512 q+v dim).
            if self.indexer_full_layers > 0 and self.sparse_topk:
                attn_vol_ratio = (
                    self.num_attention_heads * (self.q_head_dim + self.v_head_dim)
                ) / (64.0 * 512.0)
                est_seq = round(0.75 * attn_vol_ratio, 4)
            else:
                est_seq = 0.0
            object.__setattr__(self, "hbm_gib_per_1k_seq", est_seq)

        if self.moe_expert_params is None:
            if self.num_experts > 0:
                est_moe = max(0.0, float(self.total_params) - float(self.active_trainable_params))
            else:
                est_moe = 0.0
            object.__setattr__(self, "moe_expert_params", est_moe)

        if self.num_kv_heads is None:
            object.__setattr__(self, "num_kv_heads", int(self.num_attention_heads))

    @property
    def active_total_params(self) -> float:
        return self.active_trainable_params + self.active_fwd_only_params

    @classmethod
    def from_hf_config(
        cls,
        cfg_dict: dict[str, Any],
        *,
        name: str | None = None,
    ) -> ModelProfile:
        """Build a ``ModelProfile`` from a Hugging Face ``config.json`` dictionary.

        Supports ``glm_moe_dsa``, ``deepseek_v3``, ``qwen3_5_moe`` (including nested
        ``text_config``), ``qwen3_moe``, ``gemma4`` (including nested ``text_config``),
        and generic dense or MoE transformer configs.
        """
        text_cfg = cfg_dict.get("text_config")
        cfg: dict[str, Any] = text_cfg if isinstance(text_cfg, dict) else cfg_dict

        model_type = str(cfg.get("model_type") or cfg_dict.get("model_type") or "generic").lower()
        arch_list = cfg_dict.get("architectures") or cfg.get("architectures") or []
        inferred_name = name or (str(arch_list[0]) if arch_list else model_type)

        hidden_size = int(cfg["hidden_size"])
        vocab_size = int(cfg.get("vocab_size", 151936))
        num_layers = int(cfg["num_hidden_layers"])
        num_attention_heads = int(cfg["num_attention_heads"])
        num_kv_heads = int(cfg.get("num_key_value_heads") or num_attention_heads)
        tie_word_embeddings = bool(
            cfg.get("tie_word_embeddings", cfg_dict.get("tie_word_embeddings", False))
        )
        embed_mult = 1 if tie_word_embeddings else 2

        # --- Branch 0: DeepSeek-V4.1 CSA2 + mHC + Engram architectures ---
        is_deepseek_v41 = model_type in {"deepseek_v41", "deepseek_v41_text"} or (
            "hc_mult" in cfg and "engram_layer_ids" in cfg and "compress_ratios" in cfg
        )
        if is_deepseek_v41:
            return cls._from_deepseek_v41_config(
                cfg_dict=cfg_dict,
                cfg=cfg,
                name=inferred_name,
                hidden_size=hidden_size,
                vocab_size=vocab_size,
                num_layers=num_layers,
                num_attention_heads=num_attention_heads,
                embed_mult=embed_mult,
            )

        # --- Branch 1: MLA architectures (glm_moe_dsa, deepseek_v3) ---
        is_mla = (
            model_type in {"glm_moe_dsa", "deepseek_v3", "deepseek_v2"}
            or ("kv_lora_rank" in cfg and "qk_nope_head_dim" in cfg)
        )
        if is_mla:
            return cls._from_mla_config(
                cfg=cfg,
                name=inferred_name,
                hidden_size=hidden_size,
                vocab_size=vocab_size,
                num_layers=num_layers,
                num_attention_heads=num_attention_heads,
                embed_mult=embed_mult,
            )

        # --- Branch 2: Standard / Hybrid GQA + GDN / SWA + Dense/MoE ---
        head_dim = int(cfg.get("head_dim") or (hidden_size // num_attention_heads))
        swa_head_dim = int(cfg.get("swa_head_dim") or head_dim)
        global_head_dim_raw = cfg.get("global_head_dim")
        global_head_dim = int(global_head_dim_raw) if global_head_dim_raw else None
        sliding_window_raw = (
            cfg.get("sliding_window")
            if cfg.get("sliding_window") is not None
            else cfg.get("sliding_window_size")
        )
        sliding_window = int(sliding_window_raw) if sliding_window_raw else None

        layer_types = cfg.get("layer_types")
        local_layer_ids_raw = cfg.get("local_layer_ids")
        local_layer_id_set: set[int] = set()
        if isinstance(layer_types, list) and len(layer_types) == num_layers:
            num_full_attn = sum(
                1 for lt in layer_types if lt in {"full_attention", "indexed_attention", "qwen_sparse_attention"}
            )
            num_swa = sum(1 for lt in layer_types if lt == "sliding_attention")
            num_linear_attn = sum(1 for lt in layer_types if lt == "linear_attention")
            # Fallback if unknown strings appear.
            if num_full_attn + num_swa + num_linear_attn == 0:
                num_full_attn = num_layers
        elif isinstance(local_layer_ids_raw, list):
            local_layer_id_set = {
                int(i) for i in local_layer_ids_raw if 0 <= int(i) < num_layers
            }
            num_swa = len(local_layer_id_set)
            num_full_attn = num_layers - num_swa
            num_linear_attn = 0
        else:
            num_full_attn = num_layers
            num_swa = 0
            num_linear_attn = 0

        # Attention projection linear params.
        is_qwen35 = "qwen3_5" in model_type or (num_linear_attn > 0 and "linear_value_head_dim" in cfg)
        is_inkling2 = "inkling2" in model_type or (
            "d_rel" in cfg and "sconv_kernel_size" in cfg
        )
        q_mult = 2 if is_qwen35 else 1  # Qwen3.5 uses gated Q projection (2x width).

        eff_global_dim = global_head_dim or head_dim
        full_kv_heads = int(cfg.get("num_global_key_value_heads") or num_kv_heads)
        swa_q_heads = int(cfg.get("swa_num_attention_heads") or num_attention_heads)
        swa_kv_heads = int(cfg.get("swa_num_key_value_heads") or num_kv_heads)
        full_attn_linear_N = hidden_size * (
            q_mult * num_attention_heads * eff_global_dim
            + 2 * full_kv_heads * eff_global_dim
            + num_attention_heads * eff_global_dim
        )
        swa_attn_linear_N = hidden_size * (
            q_mult * swa_q_heads * swa_head_dim
            + 2 * swa_kv_heads * swa_head_dim
            + swa_q_heads * swa_head_dim
        )

        # GDN linear attention projection params (Qwen3.5 / Qwen3.8).
        lin_k_heads = int(cfg.get("linear_num_key_heads") or num_attention_heads)
        lin_v_heads = int(cfg.get("linear_num_value_heads") or (2 * num_attention_heads))
        lin_k_dim = int(cfg.get("linear_key_head_dim") or 128)
        lin_v_dim = int(cfg.get("linear_value_head_dim") or 128)
        gdn_linear_N = hidden_size * (
            2 * lin_k_heads * lin_k_dim + 3 * lin_v_heads * lin_v_dim + 2 * lin_v_heads
        )

        attn_total_N = (
            num_full_attn * full_attn_linear_N
            + num_swa * swa_attn_linear_N
            + num_linear_attn * gdn_linear_N
        )

        # Inkling-2 extra attention, hybrid short-conv, RMSNorm, and Block AttnRes parameters.
        sconv_kernel_size = int(cfg.get("sconv_kernel_size") or 0)
        attn_res_block_size = int(cfg.get("n_layers_per_attn_res_block") or 0)
        attn_res_blocks = (num_layers // attn_res_block_size) if attn_res_block_size > 0 else 0
        replicated_extra_N = 0
        if is_inkling2:
            d_rel = int(cfg.get("d_rel") or 0)
            rel_extent = int(cfg.get("rel_extent") or 0)
            # gate_attn + wr_du + attn_sink_proj + rel_logits_proj + q/r L2-clip scales
            full_extra = (
                hidden_size * (num_attention_heads * eff_global_dim + num_attention_heads * d_rel + num_attention_heads)
                + d_rel * rel_extent
                + num_attention_heads * (eff_global_dim + d_rel)
            )
            swa_extra = (
                hidden_size * (swa_q_heads * swa_head_dim + swa_q_heads * d_rel + swa_q_heads)
                + d_rel * rel_extent
                + swa_q_heads * (swa_head_dim + d_rel)
            )
            # ShortConvs: local layers use static k/v sconv; full layers use dynamic (static_w + weight_proj).
            sconv_local_N = (
                2 * swa_kv_heads * swa_head_dim * sconv_kernel_size
                + 2 * hidden_size * sconv_kernel_size
            )
            sconv_full_N = (
                2 * (full_kv_heads * eff_global_dim * sconv_kernel_size + full_kv_heads * sconv_kernel_size * hidden_size)
                + 2 * hidden_size * sconv_kernel_size
            )
            # Norms: local (attn_norm + mlp_norm), full (q/k/v_input_norm + mlp_norm), embed_norm + final_norm.
            norms_N = num_swa * 2 * hidden_size + num_full_attn * 4 * hidden_size + 2 * hidden_size
            # Block AttnRes queries: layer 0 has no attn_query; full layers have 3 attn queries; all layers have 1 mlp_query + 1 output_query.
            if num_layers > 0:
                layer0_is_local = (0 in local_layer_id_set) if local_layer_id_set else (num_swa > 0)
                if layer0_is_local:
                    attn_res_q_N = (max(0, num_swa - 1) + 3 * num_full_attn + num_layers + 1) * hidden_size
                else:
                    attn_res_q_N = (num_swa + 3 * max(0, num_full_attn - 1) + num_layers + 1) * hidden_size
            else:
                attn_res_q_N = 0
            attn_total_N += (
                num_full_attn * (full_extra + sconv_full_N)
                + num_swa * (swa_extra + sconv_local_N)
                + norms_N
                + attn_res_q_N
            )
            replicated_extra_N = (
                num_layers * (2 * hidden_size * sconv_kernel_size + d_rel * rel_extent)
                + norms_N
                + attn_res_q_N
            )

        # MLP / MoE parameters.
        dense_inter = int(cfg.get("intermediate_size") or 0)
        moe_inter = int(cfg.get("moe_intermediate_size") or 0)
        shared_inter = int(cfg.get("shared_expert_intermediate_size") or 0)
        n_shared = int(cfg.get("n_shared_experts") or (1 if shared_inter > 0 else 0))

        num_experts_raw = (
            cfg.get("num_experts")
            if cfg.get("num_experts") is not None
            else cfg.get("n_routed_experts")
            if cfg.get("n_routed_experts") is not None
            else cfg.get("num_local_experts", 0)
        )
        num_experts = int(num_experts_raw or 0)
        top_k_raw = (
            cfg.get("num_experts_per_tok")
            if cfg.get("num_experts_per_tok") is not None
            else cfg.get("top_k_experts", 0)
        )
        top_k_experts = int(top_k_raw or 0)
        enable_moe_block = cfg.get("enable_moe_block")
        has_parallel_dense_and_moe = bool(
            (enable_moe_block is True or "gemma4" in model_type)
            and num_experts > 0
            and dense_inter > 0
        )

        mlp_only_layers = set(int(i) for i in (cfg.get("mlp_only_layers") or ()))
        first_k_dense = int(cfg.get("first_k_dense_replace") or 0)
        decoder_sparse_step = int(cfg.get("decoder_sparse_step") or 1)

        active_mlp_total = 0
        all_mlp_total = 0
        moe_expert_total = 0
        num_moe_layers = 0
        eff_moe_inter = moe_inter or dense_inter
        for layer_idx in range(num_layers):
            if has_parallel_dense_and_moe:
                dense_part = 3 * hidden_size * dense_inter
                gate_part = hidden_size * num_experts
                routed_all = 3 * hidden_size * eff_moe_inter * num_experts
                active_mlp_total += dense_part + gate_part + 3 * hidden_size * eff_moe_inter * top_k_experts
                all_mlp_total += dense_part + gate_part + routed_all
                moe_expert_total += routed_all
                num_moe_layers += 1
            elif (
                num_experts > 0
                and layer_idx >= first_k_dense
                and layer_idx not in mlp_only_layers
                and (layer_idx + 1) % max(1, decoder_sparse_step) == 0
            ):
                gate_part = hidden_size * num_experts
                shared_part = 3 * hidden_size * (shared_inter or eff_moe_inter) * n_shared
                routed_all = 3 * hidden_size * eff_moe_inter * num_experts
                active_mlp_total += gate_part + shared_part + 3 * hidden_size * eff_moe_inter * top_k_experts
                all_mlp_total += gate_part + shared_part + routed_all
                moe_expert_total += routed_all
                num_moe_layers += 1
            else:
                dense_part = 3 * hidden_size * dense_inter
                active_mlp_total += dense_part
                all_mlp_total += dense_part

        if is_inkling2 and num_moe_layers > 0:
            router_bias_N = (num_moe_layers * num_experts) if cfg.get("use_gate_bias", False) else 0
            active_mlp_total += router_bias_N
            all_mlp_total += router_bias_N
            replicated_extra_N += num_moe_layers * hidden_size * num_experts + router_bias_N

        # Frozen vision tower params (e.g. Inkling-2 Perception Encoder ViT: replicated BF16 in rollout, zero grad/opt).
        frozen_vision_N = 0
        vision_cfg = cfg_dict.get("vision_config")
        if is_inkling2 and isinstance(vision_cfg, dict):
            hv = int(vision_cfg.get("hidden_size") or 0)
            lv = int(vision_cfg.get("num_hidden_layers") or 0)
            patch = int(vision_cfg.get("native_patch_size") or 0)
            merge = int(vision_cfg.get("adapter_merge_size") or 2)
            proj_h = int(vision_cfg.get("projection_hidden_dim") or 0)
            grid = int(vision_cfg.get("posemb_grid_size") or 0)
            mlp_h = int(round(hv * float(vision_cfg.get("mlp_ratio") or 4.0)))
            if hv > 0 and lv > 0:
                frozen_vision_N = (
                    hv * patch * patch * 3
                    + grid * grid * hv
                    + 4 * hv
                    + lv * (4 * hv * hv + 2 * mlp_h * hv + 11 * hv + mlp_h)
                    + proj_h * (merge * merge * hv)
                    + hidden_size * proj_h
                )

        # Mixed MXFP8 (e.g. E4M3 + 1/32 UE8M0 = 1.03125 B/param on MoE experts only, BF16 dense+ViT).
        moe_quant_bytes_per_param: float | None = None
        quant_cfg = cfg_dict.get("quantization_config") or cfg.get("quantization_config")
        if isinstance(quant_cfg, dict) and num_experts > 0:
            q_method = str(quant_cfg.get("quant_method") or "").lower()
            scale_fmt = str(quant_cfg.get("scale_fmt") or "").lower()
            wb = quant_cfg.get("weight_block_size")
            group_k = int(wb[-1]) if isinstance(wb, list) and wb and int(wb[-1]) > 0 else 0
            if q_method == "fp8" and scale_fmt == "ue8m0" and group_k > 0:
                moe_quant_bytes_per_param = 1.0 + (1.0 / float(group_k))

        embed_lm_N = embed_mult * vocab_size * hidden_size
        active_trainable_N = attn_total_N + active_mlp_total + embed_lm_N
        total_N = attn_total_N + all_mlp_total + embed_lm_N

        # Optional sparse indexer (e.g. Qwen3.8 QSA).
        index_n_heads = int(cfg.get("index_n_heads") or cfg.get("indexer_n_heads") or 0)
        index_head_dim = int(cfg.get("index_head_dim") or cfg.get("indexer_head_dim") or 0)
        sparse_topk_raw = (
            cfg.get("index_topk")
            or cfg.get("sparse_topk")
            or cfg.get("indexer_budget")
        )
        sparse_topk = int(sparse_topk_raw) if sparse_topk_raw else None
        indexer_full_layers = num_full_attn if (index_n_heads > 0 and index_head_dim > 0) else 0

        return cls(
            name=inferred_name,
            total_params=float(total_N),
            active_trainable_params=float(active_trainable_N),
            active_fwd_only_params=0.0,
            num_layers=num_layers,
            hidden_size=hidden_size,
            num_attention_heads=num_attention_heads,
            q_head_dim=swa_head_dim if num_swa > 0 else head_dim,
            v_head_dim=swa_head_dim if num_swa > 0 else head_dim,
            sparse_topk=sparse_topk,
            indexer_full_layers=indexer_full_layers,
            index_n_heads=index_n_heads,
            index_head_dim=index_head_dim,
            attn_layers=num_full_attn,
            swa_layers=num_swa,
            sliding_window=sliding_window,
            global_head_dim=eff_global_dim if num_swa > 0 else None,
            num_experts=num_experts,
            top_k_experts=top_k_experts,
            num_moe_layers=num_moe_layers,
            moe_expert_params=float(moe_expert_total),
            num_kv_heads=num_kv_heads,
            attn_res_blocks=attn_res_blocks,
            frozen_vision_params=float(frozen_vision_N),
            replicated_inference_params=float(replicated_extra_N),
            moe_quant_bytes_per_param=moe_quant_bytes_per_param,
            sconv_kernel_size=sconv_kernel_size,
        )

    @classmethod
    def _from_deepseek_v41_config(
        cls,
        *,
        cfg_dict: dict[str, Any],
        cfg: dict[str, Any],
        name: str,
        hidden_size: int,
        vocab_size: int,
        num_layers: int,
        num_attention_heads: int,
        embed_mult: int,
    ) -> ModelProfile:
        """Exact DeepSeek-V4.1 CSA2 Sparse MQA + mHC + frozen Engram + ViT parameter & HBM profile."""
        head_dim = int(cfg.get("head_dim") or 512)
        q_lora = int(cfg.get("q_lora_rank") or 1280)
        o_lora = int(cfg.get("o_lora_rank") or 1024)
        o_groups = max(1, int(cfg.get("o_groups") or 8))
        moe_inter = int(cfg.get("moe_intermediate_size") or 2304)
        n_routed = int(cfg.get("n_routed_experts") or 384)
        top_k = int(cfg.get("num_experts_per_tok") or 6)
        n_shared = int(cfg.get("n_shared_experts") or 1)
        hc_mult = max(1, int(cfg.get("hc_mult") or 4))
        sliding_window = int(cfg.get("sliding_window") or 128)
        idx_heads = int(cfg.get("index_n_heads") or 32)
        idx_dim = int(cfg.get("index_head_dim") or 128)
        idx_topk = int(cfg.get("index_topk") or 512)
        num_kv_heads = int(cfg.get("num_key_value_heads") or 1)

        raw_cr = [int(r) for r in (cfg.get("compress_ratios") or ())][:num_layers]
        if len(raw_cr) < num_layers:
            raw_cr.extend([0] * (num_layers - len(raw_cr)))
        kv_sources = [
            int(i) for i in (cfg.get("kv_source_layer_ids") or ()) if 0 <= int(i) < num_layers
        ]
        idx_sources = [
            int(i) for i in (cfg.get("index_source_layer_ids") or ()) if 0 <= int(i) < num_layers
        ]
        engram_ids = [int(i) for i in (cfg.get("engram_layer_ids") or ())]
        engram_nes = [int(n) for n in (cfg.get("engram_num_embeddings") or ())]
        engram_pairs = [
            (lid, ne) for lid, ne in zip(engram_ids, engram_nes) if 0 <= lid < num_layers
        ]
        engram_n_heads = int(cfg.get("engram_n_heads") or 8)
        engram_head_dim = int(cfg.get("engram_head_dim") or 256)
        engram_max_ngram = int(cfg.get("engram_max_ngram_size") or 4)

        attn_linear_n = (
            hidden_size * q_lora
            + q_lora * num_attention_heads * head_dim
            + hidden_size * head_dim
            + o_groups * o_lora * (num_attention_heads // o_groups) * head_dim
            + hidden_size * o_groups * o_lora
        )
        gate_n = hidden_size * n_routed
        shared_n = 3 * hidden_size * moe_inter * n_shared
        routed_active_n = 3 * hidden_size * moe_inter * top_k
        routed_all_n = 3 * hidden_size * moe_inter * n_routed
        mhc_n = 2 * 24 * (hc_mult * hidden_size)
        comp_n = sum(hidden_size * head_dim * (2 if raw_cr[lid] > 1 else 1) for lid in kv_sources)
        idx_n = len(idx_sources) * (
            q_lora * idx_heads * idx_dim + hidden_size * idx_heads
        ) + len(kv_sources) * (idx_dim * head_dim)
        engram_wkv_n = (
            len(engram_pairs)
            * max(1, engram_max_ngram - 1)
            * engram_n_heads
            * engram_head_dim
            * (hc_mult + 1)
            * hidden_size
        )
        head_n = embed_mult * vocab_size * hidden_size

        frozen_vision_n = 0
        aligner_n = 0
        vision_cfg = cfg_dict.get("vision_config")
        if isinstance(vision_cfg, dict):
            hv = int(vision_cfg.get("hidden_size") or 0)
            lv = int(vision_cfg.get("num_hidden_layers") or 0)
            iv = int(vision_cfg.get("intermediate_size") or 0)
            ps = int(vision_cfg.get("patch_size") or 14)
            ds = int(vision_cfg.get("downsample_ratio") or 3)
            if hv > 0 and lv > 0:
                frozen_vision_n = hv * ps * ps * 3 + lv * (4 * hv * hv + 3 * hv * iv + 2 * hv) + hv
                aligner_n = (ds * ds * hv) * hidden_size + hidden_size * hidden_size + 3 * hidden_size

        active_trainable_n = (
            num_layers * (attn_linear_n + gate_n + shared_n + routed_active_n + mhc_n)
            + comp_n
            + idx_n
            + engram_wkv_n
            + head_n
        )
        total_trainable_n = (
            num_layers * (attn_linear_n + gate_n + shared_n + routed_all_n + mhc_n)
            + comp_n
            + idx_n
            + engram_wkv_n
            + head_n
            + aligner_n
        )
        moe_expert_total_n = num_layers * routed_all_n
        replicated_extra_n = num_layers * (gate_n + mhc_n) + aligner_n

        # Frozen 1x32 UE8M0 FP8 Engram tables (256B weight + 8B scale = 264 B/row) sharded across emb_parallel.
        engram_bytes = sum(ne * (engram_head_dim + engram_head_dim // 32) for _, ne in engram_pairs)
        frozen_sharded_engram_gib = float(engram_bytes) / GIB

        moe_quant_bytes_per_param: float | None = None
        quant_cfg = cfg_dict.get("quantization_config") or cfg.get("quantization_config")
        if isinstance(quant_cfg, dict) and n_routed > 0:
            q_method = str(quant_cfg.get("quant_method") or "").lower()
            scale_fmt = str(quant_cfg.get("scale_fmt") or "").lower()
            wb = quant_cfg.get("weight_block_size")
            group_k = int(wb[-1]) if isinstance(wb, list) and wb and int(wb[-1]) > 0 else 0
            if q_method == "fp8" and scale_fmt == "ue8m0" and group_k > 0:
                moe_quant_bytes_per_param = 1.0 + (1.0 / float(group_k))

        num_sparse_attn = sum(1 for r in raw_cr if r > 0)
        seq_ws_gib = round(0.15 * (float(num_layers) / 40.0), 4)

        return cls(
            name=name,
            total_params=float(total_trainable_n),
            active_trainable_params=float(active_trainable_n),
            active_fwd_only_params=0.0,
            num_layers=num_layers,
            hidden_size=hidden_size,
            num_attention_heads=num_attention_heads,
            q_head_dim=head_dim,
            v_head_dim=head_dim,
            sparse_topk=idx_topk,
            indexer_full_layers=len(idx_sources),
            index_n_heads=idx_heads,
            index_head_dim=idx_dim,
            attn_layers=num_sparse_attn,
            swa_layers=num_layers,
            sliding_window=sliding_window,
            global_head_dim=head_dim,
            hbm_gib_per_1k_seq=seq_ws_gib,
            num_experts=n_routed,
            top_k_experts=top_k,
            num_moe_layers=num_layers,
            moe_expert_params=float(moe_expert_total_n),
            num_kv_heads=num_kv_heads,
            qk_rope_head_dim=int(cfg.get("qk_rope_head_dim") or 64),
            frozen_vision_params=float(frozen_vision_n),
            replicated_inference_params=float(replicated_extra_n),
            moe_quant_bytes_per_param=moe_quant_bytes_per_param,
            hc_mult=hc_mult,
            frozen_sharded_engram_gib=round(frozen_sharded_engram_gib, 3),
        )

    @classmethod
    def _from_mla_config(
        cls,
        *,
        cfg: dict[str, Any],
        name: str,
        hidden_size: int,
        vocab_size: int,
        num_layers: int,
        num_attention_heads: int,
        embed_mult: int,
    ) -> ModelProfile:
        """Exact MLA + Sparse DSA IndexShare parameter counter (matches ``_estimate_glm5_flops``)."""
        intermediate_size = int(cfg.get("intermediate_size") or 0)
        moe_intermediate_size = int(cfg.get("moe_intermediate_size") or 0)

        n_routed_raw = cfg.get("n_routed_experts")
        if n_routed_raw is None:
            n_routed_raw = cfg.get("num_local_experts", cfg.get("num_experts", 0))
        n_routed = int(n_routed_raw or 0)
        n_shared = int(cfg.get("n_shared_experts") or 0)
        num_experts_per_tok = int(cfg.get("num_experts_per_tok") or 0)

        mlp_layer_types = cfg.get("mlp_layer_types")
        if isinstance(mlp_layer_types, list) and mlp_layer_types:
            num_dense = sum(1 for lt in mlp_layer_types if lt == "dense")
        else:
            num_dense = int(cfg.get("first_k_dense_replace") or 0)
        num_dense = min(max(num_dense, 0), num_layers)
        num_moe = num_layers - num_dense

        dense_mlp_N = 3 * hidden_size * intermediate_size
        moe_gate_N = hidden_size * n_routed
        active_moe_mlp_N = moe_gate_N + 3 * hidden_size * moe_intermediate_size * (
            num_experts_per_tok + n_shared
        )
        total_moe_mlp_N = moe_gate_N + 3 * hidden_size * moe_intermediate_size * (
            n_routed + n_shared
        )

        q_lora_rank = cfg.get("q_lora_rank")
        kv_lora_rank = int(cfg["kv_lora_rank"])
        qk_nope_head_dim = int(cfg["qk_nope_head_dim"])
        qk_rope_head_dim = int(cfg["qk_rope_head_dim"])
        v_head_dim = int(cfg["v_head_dim"])
        q_head_dim = qk_nope_head_dim + qk_rope_head_dim

        attn_linear_N = 0
        if q_lora_rank is None:
            attn_linear_N += hidden_size * num_attention_heads * q_head_dim
        else:
            q_lora = int(q_lora_rank)
            attn_linear_N += hidden_size * q_lora + q_lora * num_attention_heads * q_head_dim
        attn_linear_N += hidden_size * (kv_lora_rank + qk_rope_head_dim)
        attn_linear_N += num_attention_heads * (qk_nope_head_dim + v_head_dim) * kv_lora_rank
        attn_linear_N += num_attention_heads * v_head_dim * hidden_size

        # Match VeRL _estimate_deepseek_v3_flops / _estimate_glm5_flops: 2 * V * H.
        embed_lm_N = embed_mult * vocab_size * hidden_size

        trainable_N = (
            (dense_mlp_N + attn_linear_N) * num_dense
            + (active_moe_mlp_N + attn_linear_N) * num_moe
            + embed_lm_N
        )

        indexer_types = cfg.get("indexer_types")
        if isinstance(indexer_types, list) and indexer_types:
            num_full_indexer = sum(1 for it in indexer_types if it == "full")
        else:
            num_full_indexer = num_layers
        index_n_heads = int(cfg.get("index_n_heads") or 0)
        index_head_dim = int(cfg.get("index_head_dim") or 0)
        if num_full_indexer > 0 and index_n_heads > 0 and index_head_dim > 0:
            indexer_q_in = int(q_lora_rank) if q_lora_rank is not None else hidden_size
            indexer_N = num_full_indexer * (
                indexer_q_in * index_n_heads * index_head_dim
                + hidden_size * index_head_dim
                + hidden_size * index_n_heads
            )
        else:
            num_full_indexer = 0
            indexer_N = 0

        total_N = (
            (dense_mlp_N + attn_linear_N) * num_dense
            + (total_moe_mlp_N + attn_linear_N) * num_moe
            + embed_lm_N
            + indexer_N
        )

        raw_topk = cfg.get("index_topk")
        sparse_topk = int(raw_topk) if raw_topk is not None else None

        routed_moe_total_N = num_moe * 3 * hidden_size * moe_intermediate_size * n_routed

        return cls(
            name=name,
            total_params=float(total_N),
            active_trainable_params=float(trainable_N),
            active_fwd_only_params=float(indexer_N),
            num_layers=num_layers,
            hidden_size=hidden_size,
            num_attention_heads=num_attention_heads,
            q_head_dim=q_head_dim,
            v_head_dim=v_head_dim,
            sparse_topk=sparse_topk,
            indexer_full_layers=num_full_indexer,
            index_n_heads=index_n_heads,
            index_head_dim=index_head_dim,
            num_experts=n_routed,
            top_k_experts=num_experts_per_tok,
            num_moe_layers=num_moe,
            moe_expert_params=float(routed_moe_total_N),
            num_kv_heads=num_attention_heads,
            kv_lora_rank=kv_lora_rank,
            qk_rope_head_dim=qk_rope_head_dim,
        )

    @classmethod
    def from_config_json(cls, path: str | Path, *, name: str | None = None) -> ModelProfile:
        cfg_path = Path(path)
        with cfg_path.open("r", encoding="utf-8") as fh:
            cfg_dict = json.load(fh)
        return cls.from_hf_config(cfg_dict, name=name or cfg_path.parent.name)


MODEL_PRESETS: dict[str, ModelProfile] = {
    # GLM-5.3 744B (GlmMoeDsaForCausalLM, 78L = 3 dense + 75 MoE, E=256/K=8, 21 full DSA indexers).
    # HBM calibrated across 32xB200 Run v3 (3.5K seq) & RL v1/v2 (17.2K seq):
    # static FSDP active-layer floor 37.0 GiB + 0.75 GiB/1K seq workspace (~49.9 GiB at 17.2K seq)
    # + 1.02 GiB/1K micro-batch tokens.
    "glm5_744b": ModelProfile(
        name="glm5_744b",
        total_params=744.0e9,
        active_trainable_params=41_052_536_832.0,
        active_fwd_only_params=196_804_608.0,
        num_layers=78,
        hidden_size=6144,
        num_attention_heads=64,
        q_head_dim=256,
        v_head_dim=256,
        sparse_topk=2048,
        indexer_full_layers=21,
        index_n_heads=32,
        index_head_dim=128,
        grad_ckpt_compute_mult=DEFAULT_GRAD_CKPT_COMPUTE_MULT,
        hbm_base_gib=37.0,
        hbm_gib_per_1k_tok=1.02,
        hbm_resv_overhead_gib=13.0,
        hbm_gib_per_1k_seq=0.75,
        num_experts=256,
        top_k_experts=8,
        num_moe_layers=75,
        moe_expert_params=75.0 * 3.0 * 6144.0 * 2048.0 * 256.0,
        num_kv_heads=64,
        kv_lora_rank=512,
        qk_rope_head_dim=64,
    ),
    # Qwen3.5-35B-A3B (40L = 10 full attention + 30 GDN, E=256/K=8, H=2048 pow2).
    "qwen35_35b": ModelProfile(
        name="qwen35_35b",
        total_params=35.0e9,
        active_trainable_params=3.0e9,
        active_fwd_only_params=0.0,
        num_layers=40,
        hidden_size=2048,
        num_attention_heads=16,
        q_head_dim=256,
        v_head_dim=256,
        attn_layers=10,
        num_experts=256,
        top_k_experts=8,
        num_moe_layers=40,
        moe_expert_params=40.0 * 3.0 * 2048.0 * 512.0 * 256.0,
        num_kv_heads=2,
    ),
    # Qwen3.5-122B-A10B (48L = 12 full attention + 36 GDN, H=3072 non-pow2).
    "qwen35_122b": ModelProfile(
        name="qwen35_122b",
        total_params=122.1e9,
        active_trainable_params=10.5e9,
        active_fwd_only_params=0.0,
        num_layers=48,
        hidden_size=3072,
        num_attention_heads=32,
        q_head_dim=256,
        v_head_dim=256,
        attn_layers=12,
        num_experts=256,
        top_k_experts=8,
        num_moe_layers=48,
        num_kv_heads=2,
    ),
    # Qwen4-35B-A3B (35.04B trainable text + 0.45B ViT + 20.48B CPU-offloaded PLE,
    # 40L = 10 QSA + 30 GDN, E=256/K=8, H=2048 pow2, 16Q/2KV D=256, QSA budget=2048).
    "qwen4_35b": ModelProfile(
        name="qwen4_35b",
        total_params=35.0376e9,
        active_trainable_params=3.3096e9,
        active_fwd_only_params=0.0131e9,
        num_layers=40,
        hidden_size=2048,
        num_attention_heads=16,
        q_head_dim=256,
        v_head_dim=256,
        sparse_topk=2048,
        indexer_full_layers=10,
        index_n_heads=4,
        index_head_dim=128,
        attn_layers=10,
        num_experts=256,
        top_k_experts=8,
        num_moe_layers=40,
        moe_expert_params=40.0 * 3.0 * 2048.0 * 512.0 * 256.0,
        num_kv_heads=2,
    ),
    # Qwen3.8-Flash-Next (180B total / 6.67B active, 48L = 12 QSA + 36 GDN, E=512/K=10, H=2560 non-pow2).
    "qwen38_flash_next": ModelProfile(
        name="qwen38_flash_next",
        total_params=180.0e9,
        active_trainable_params=6.6703e9,
        active_fwd_only_params=0.0,
        num_layers=48,
        hidden_size=2560,
        num_attention_heads=24,
        q_head_dim=256,
        v_head_dim=256,
        sparse_topk=2048,
        indexer_full_layers=12,
        index_n_heads=4,
        index_head_dim=128,
        attn_layers=12,
        num_experts=512,
        top_k_experts=10,
        num_moe_layers=48,
        num_kv_heads=2,
    ),
    # Gemma-4-26B-A4B (30L = 5 global D=512 + 25 SWA W=1024 D=256, H=2816 non-pow2).
    "gemma4_26b": ModelProfile(
        name="gemma4_26b",
        total_params=26.0e9,
        active_trainable_params=4.0e9,
        active_fwd_only_params=0.0,
        num_layers=30,
        hidden_size=2816,
        num_attention_heads=16,
        q_head_dim=256,
        v_head_dim=256,
        attn_layers=5,
        swa_layers=25,
        sliding_window=1024,
        global_head_dim=512,
        num_experts=128,
        top_k_experts=8,
        num_moe_layers=30,
        num_kv_heads=8,
    ),
    # DeepSeek-V4.1-Flash-1214 Full-40L (551.95B trainable + 188.83 GiB frozen FP8 Engram +
    # 411.7M frozen 32L ViT + 73.4M trainable Aligner; 40L CSA2 MQA D=512, E=384/K=6,
    # hc_mult=4 4-stream mHC checkpoint boundary -> 1.77 GiB/1K tok, 110.0 GFLOPs/tok @4K).
    "deepseek_v41": ModelProfile(
        name="deepseek_v41",
        total_params=551_953_637_376.0,
        active_trainable_params=16_791_896_064.0,
        active_fwd_only_params=0.0,
        num_layers=40,
        hidden_size=5120,
        num_attention_heads=64,
        q_head_dim=512,
        v_head_dim=512,
        sparse_topk=512,
        indexer_full_layers=8,
        index_n_heads=32,
        index_head_dim=128,
        attn_layers=38,
        swa_layers=40,
        sliding_window=128,
        global_head_dim=512,
        hbm_gib_per_1k_seq=0.15,
        num_experts=384,
        top_k_experts=6,
        num_moe_layers=40,
        moe_expert_params=543_581_798_400.0,
        num_kv_heads=1,
        qk_rope_head_dim=64,
        frozen_vision_params=411_683_840.0,
        replicated_inference_params=161_736_704.0,
        moe_quant_bytes_per_param=1.0 + 1.0 / 32.0,
        hc_mult=4,
        frozen_sharded_engram_gib=188.833,
    ),
    # DeepSeek-V4.1-Flash Tier-B 6L (84.09B trainable + 94.42 GiB frozen FP8 Engram L1 +
    # 411.7M frozen 32L ViT + 73.4M trainable Aligner; 1x8 B200 Stage-3A/4 shallow preset).
    "deepseek_v41_tierb_6l": ModelProfile(
        name="deepseek_v41_tierb_6l",
        total_params=84_092_430_336.0,
        active_trainable_params=3_756_005_376.0,
        active_fwd_only_params=0.0,
        num_layers=6,
        hidden_size=5120,
        num_attention_heads=64,
        q_head_dim=512,
        v_head_dim=512,
        sparse_topk=512,
        indexer_full_layers=1,
        index_n_heads=32,
        index_head_dim=128,
        attn_layers=4,
        swa_layers=6,
        sliding_window=128,
        global_head_dim=512,
        hbm_gib_per_1k_seq=0.0225,
        num_experts=384,
        top_k_experts=6,
        num_moe_layers=6,
        moe_expert_params=81_537_269_760.0,
        num_kv_heads=1,
        qk_rope_head_dim=64,
        frozen_vision_params=411_683_840.0,
        replicated_inference_params=86_664_192.0,
        moe_quant_bytes_per_param=1.0 + 1.0 / 32.0,
        hc_mult=4,
        frozen_sharded_engram_gib=94.415,
    ),
}


@dataclass(frozen=True)
class HardwareProfile:
    """Cluster node & CPU-offload bandwidth specification for any GPU platform."""

    name: str
    peak_bf16_tflops: float = 2250.0
    hbm_gib: float = 178.35
    hbm_bw_gbs: float = 8000.0
    pcie_eff_gbs_per_gpu: float = 35.0
    host_ram_gib_per_node: float = 3900.0
    gpus_per_node: int = 8
    eff_gpu_mfu_floor: float = 0.171
    # Calibrated CPU-offload physical bandwidth constants (per GPU, decimal GB/s).
    # - sync_acc_eff_gbs_per_gpu: 93.0 GB / 167.7s = 0.5546 GB/s grad-bytes/s (PyTorch FSDP2 sync D2H + CPU +=)
    # - async_acc_eff_gbs_per_gpu: 93.0 GB / 12.0s = 7.75 GB/s residual tail for pipelined async D2H + CPU +=
    # - cpu_clip_eff_gbs_per_gpu: 93.0 GB / 22.0s = 4.227 GB/s CPU clip_grad_norm grad read
    # - cpu_opt_stock_eff_gbs_per_gpu: 651.0 GB / 57.0s = 11.421 GB/s stock CPU AdamW(foreach=False) traffic
    # - cpu_opt_fast_eff_gbs_per_gpu: 651.0 GB / 18.0s = 36.167 GB/s fused AVX-512 / GPU-streamed AdamW traffic
    # - lazy_pf_eff_gbs_per_gpu: 186.0 GB / 254.0s = 0.7323 GB/s step-1 stock single-thread lazy page-fault rate
    # - lazy_pf_fast_eff_gbs_per_gpu: 186.0 GB / 80.5s = 2.3106 GB/s step-1 multi-thread fused AdamW page-fault rate
    #   (calibrated on 32xB200 GLM-5.3 RL v3 s1 339.16s & RL v4 s1 337.97s, 3.15x faster than stock).
    sync_acc_eff_gbs_per_gpu: float = 93.0 / 167.7
    async_acc_eff_gbs_per_gpu: float = 93.0 / 12.0
    cpu_clip_eff_gbs_per_gpu: float = 93.0 / 22.0
    cpu_opt_stock_eff_gbs_per_gpu: float = 651.0 / 57.0
    cpu_opt_fast_eff_gbs_per_gpu: float = 651.0 / 18.0
    lazy_pf_eff_gbs_per_gpu: float = 186.0 / 254.0
    lazy_pf_fast_eff_gbs_per_gpu: float = 186.0 / 80.5
    host_os_overhead_gib_per_gpu: float = 68.0
    # Collective / P2P link bandwidths per GPU (decimal GB/s, unidirectional effective).
    nvlink_uni_eff_gbs: float = 450.0
    ib_uni_eff_gbs: float = 40.0
    ep_intra_eff_gbs: float = 400.0
    ep_cross_eff_gbs: float = 35.0
    tp_p2p_floor_us: float = 18.0

    def __post_init__(self) -> None:
        for field_name in (
            "peak_bf16_tflops",
            "hbm_gib",
            "hbm_bw_gbs",
            "pcie_eff_gbs_per_gpu",
            "host_ram_gib_per_node",
            "eff_gpu_mfu_floor",
            "sync_acc_eff_gbs_per_gpu",
            "async_acc_eff_gbs_per_gpu",
            "cpu_clip_eff_gbs_per_gpu",
            "cpu_opt_stock_eff_gbs_per_gpu",
            "cpu_opt_fast_eff_gbs_per_gpu",
            "lazy_pf_eff_gbs_per_gpu",
            "lazy_pf_fast_eff_gbs_per_gpu",
            "nvlink_uni_eff_gbs",
            "ib_uni_eff_gbs",
            "ep_intra_eff_gbs",
            "ep_cross_eff_gbs",
            "tp_p2p_floor_us",
        ):
            val = getattr(self, field_name)
            if val <= 0:
                raise ValueError(f"{field_name} must be > 0, got {val}")
        if self.gpus_per_node <= 0:
            raise ValueError(f"gpus_per_node must be > 0, got {self.gpus_per_node}")


HARDWARE_PRESETS: dict[str, HardwareProfile] = {
    "b200_8gpu_node": HardwareProfile(
        name="b200_8gpu_node",
        peak_bf16_tflops=2250.0,
        hbm_gib=178.35,
        hbm_bw_gbs=8000.0,
        pcie_eff_gbs_per_gpu=35.0,
        host_ram_gib_per_node=3900.0,
        gpus_per_node=8,
        eff_gpu_mfu_floor=0.171,
        sync_acc_eff_gbs_per_gpu=93.0 / 167.7,
        async_acc_eff_gbs_per_gpu=93.0 / 12.0,
        cpu_clip_eff_gbs_per_gpu=93.0 / 22.0,
        cpu_opt_stock_eff_gbs_per_gpu=651.0 / 57.0,
        cpu_opt_fast_eff_gbs_per_gpu=651.0 / 18.0,
        lazy_pf_eff_gbs_per_gpu=186.0 / 254.0,
        lazy_pf_fast_eff_gbs_per_gpu=186.0 / 80.5,
        host_os_overhead_gib_per_gpu=68.0,
    ),
    "h100_8gpu_node": HardwareProfile(
        name="h100_8gpu_node",
        peak_bf16_tflops=989.5,
        hbm_gib=79.6,
        hbm_bw_gbs=3350.0,
        pcie_eff_gbs_per_gpu=32.0,
        host_ram_gib_per_node=2048.0,
        gpus_per_node=8,
        eff_gpu_mfu_floor=0.20,
        sync_acc_eff_gbs_per_gpu=0.45,
        async_acc_eff_gbs_per_gpu=6.5,
        cpu_clip_eff_gbs_per_gpu=3.5,
        cpu_opt_stock_eff_gbs_per_gpu=9.5,
        cpu_opt_fast_eff_gbs_per_gpu=30.0,
        lazy_pf_eff_gbs_per_gpu=0.60,
        host_os_overhead_gib_per_gpu=32.0,
        nvlink_uni_eff_gbs=300.0,
        ib_uni_eff_gbs=35.0,
        ep_intra_eff_gbs=260.0,
        ep_cross_eff_gbs=30.0,
        tp_p2p_floor_us=22.0,
    ),
    "h200_8gpu_node": HardwareProfile(
        name="h200_8gpu_node",
        peak_bf16_tflops=989.5,
        hbm_gib=140.8,
        hbm_bw_gbs=4800.0,
        pcie_eff_gbs_per_gpu=35.0,
        host_ram_gib_per_node=2048.0,
        gpus_per_node=8,
        eff_gpu_mfu_floor=0.20,
        sync_acc_eff_gbs_per_gpu=0.50,
        async_acc_eff_gbs_per_gpu=7.0,
        cpu_clip_eff_gbs_per_gpu=4.0,
        cpu_opt_stock_eff_gbs_per_gpu=10.5,
        cpu_opt_fast_eff_gbs_per_gpu=32.0,
        lazy_pf_eff_gbs_per_gpu=0.68,
        host_os_overhead_gib_per_gpu=40.0,
        nvlink_uni_eff_gbs=300.0,
        ib_uni_eff_gbs=35.0,
        ep_intra_eff_gbs=260.0,
        ep_cross_eff_gbs=30.0,
        tp_p2p_floor_us=22.0,
    ),
    "gb200_4gpu_node": HardwareProfile(
        name="gb200_4gpu_node",
        peak_bf16_tflops=2250.0,
        hbm_gib=186.0,
        hbm_bw_gbs=8000.0,
        pcie_eff_gbs_per_gpu=180.0,
        host_ram_gib_per_node=960.0,
        gpus_per_node=4,
        eff_gpu_mfu_floor=0.185,
        sync_acc_eff_gbs_per_gpu=2.5,
        async_acc_eff_gbs_per_gpu=35.0,
        cpu_clip_eff_gbs_per_gpu=18.0,
        cpu_opt_stock_eff_gbs_per_gpu=45.0,
        cpu_opt_fast_eff_gbs_per_gpu=120.0,
        lazy_pf_eff_gbs_per_gpu=2.2,
        host_os_overhead_gib_per_gpu=24.0,
        nvlink_uni_eff_gbs=450.0,
        ib_uni_eff_gbs=400.0,
        ep_intra_eff_gbs=400.0,
        ep_cross_eff_gbs=350.0,
        tp_p2p_floor_us=18.0,
    ),
}


def flops_per_token(profile: ModelProfile, seq_len: int) -> float:
    """Compute exact training model FLOPs per token (fwd + bwd, standard 6N convention).

    Matches ``_estimate_glm5_flops`` for Sparse MLA + IndexShare + MoE:
    - Trainable linear projections (fwd + bwd): ``6 * active_trainable_params``.
    - Forward-only ``@torch.no_grad()`` indexer linear projections: ``2 * active_fwd_only_params``.
    - Core attention across ``attn_layers`` (sparse top-k or dense causal):
      ``6 * sparse_pairs_per_tok(S, sparse_topk) * H_attn * (q_dim + v_dim) * attn_layers``.
    - Optional sliding-window attention layers (e.g. Gemma4):
      ``6 * sparse_pairs_per_tok(S, sliding_window) * H_attn * (q_dim + v_dim) * swa_layers``
      (with ``global_head_dim`` applied to ``attn_layers`` when set).
    - Forward-only DSA indexer causal score dot-products across ``indexer_full_layers``:
      ``2 * (S / 2) * index_n_heads * index_head_dim * indexer_full_layers``.
    """
    if seq_len <= 0:
        raise ValueError(f"seq_len must be > 0, got {seq_len}")

    linear_flops = 6.0 * profile.active_trainable_params + 2.0 * profile.active_fwd_only_params

    n_attn = int(profile.attn_layers if profile.attn_layers is not None else profile.num_layers)
    if profile.swa_layers > 0 and profile.global_head_dim is not None:
        global_qv = 2.0 * float(profile.global_head_dim)
        global_pairs = _causal_sparse_pairs_per_token(seq_len, profile.sparse_topk)
        attn_core_flops = 6.0 * global_pairs * profile.num_attention_heads * global_qv * n_attn
        swa_pairs = _causal_sparse_pairs_per_token(seq_len, profile.sliding_window)
        attn_core_flops += (
            6.0
            * swa_pairs
            * profile.num_attention_heads
            * float(profile.q_head_dim + profile.v_head_dim)
            * profile.swa_layers
        )
    else:
        sparse_pairs = _causal_sparse_pairs_per_token(seq_len, profile.sparse_topk)
        attn_core_flops = (
            6.0
            * sparse_pairs
            * profile.num_attention_heads
            * float(profile.q_head_dim + profile.v_head_dim)
            * n_attn
        )

    indexer_score_flops = (
        2.0
        * (float(seq_len) / 2.0)
        * profile.index_n_heads
        * profile.index_head_dim
        * profile.indexer_full_layers
    )
    return float(linear_flops + attn_core_flops + indexer_score_flops)


@dataclass(frozen=True)
class RooflinePrediction:
    """Closed-form step-time, memory feasibility, and inflection-point prediction."""

    model_name: str
    hw_name: str
    offload_mode: OffloadMode
    n_gpus: int
    t_gpu: int
    m_mini: int
    t_mb_cap: int
    seq_len: int
    grad_dtype_bytes: int
    master_dtype_bytes: int
    first_step: bool
    # Micro-batch schedule & FLOPs
    k_mb: int
    t_mb: float
    flops_per_tok: float
    # Per-GPU tensor footprints (GiB)
    bf16_weight_gib: float
    master_gib: float
    grad_gib: float
    opt_state_gib: float
    # Wall-time decomposition (seconds)
    t_gpu_fb: float
    t_sync_acc: float
    t_cpu_opt: float
    t_lazy_pf: float
    t_total: float
    # Utilization & throughput
    mfu_pct: float
    tok_per_s_per_gpu: float
    gpu_duty_cycle_pct: float
    # HBM & Host RAM feasibility
    static_hbm_gib: float
    peak_alloc_gib: float
    peak_resv_gib: float
    hbm_fits: bool
    host_ram_est_gib_per_node: float
    host_ram_fits: bool
    pinned_rounding_overhead_gib_per_node: float
    # 3 Roofline Token Inflection Points
    t_mb_pcie_inflection: int
    t_opt_50pct_inflection: int
    t_mb_max_hbm: int
    k_equals_1_feasible: bool
    # Diagnostics
    dominant_bottleneck: str
    warnings: tuple[str, ...]

    def to_dict(self) -> dict[str, Any]:
        return {
            "model_name": self.model_name,
            "hw_name": self.hw_name,
            "offload_mode": self.offload_mode,
            "n_gpus": self.n_gpus,
            "t_gpu": self.t_gpu,
            "m_mini": self.m_mini,
            "t_mb_cap": self.t_mb_cap,
            "seq_len": self.seq_len,
            "grad_dtype_bytes": self.grad_dtype_bytes,
            "master_dtype_bytes": self.master_dtype_bytes,
            "first_step": self.first_step,
            "k_mb": self.k_mb,
            "t_mb": round(self.t_mb, 2),
            "flops_per_tok": self.flops_per_tok,
            "gflops_per_tok": round(self.flops_per_tok / 1.0e9, 4),
            "bf16_weight_gib": round(self.bf16_weight_gib, 3),
            "master_gib": round(self.master_gib, 3),
            "grad_gib": round(self.grad_gib, 3),
            "opt_state_gib": round(self.opt_state_gib, 3),
            "t_gpu_fb": round(self.t_gpu_fb, 3),
            "t_sync_acc": round(self.t_sync_acc, 3),
            "t_cpu_opt": round(self.t_cpu_opt, 3),
            "t_lazy_pf": round(self.t_lazy_pf, 3),
            "t_total": round(self.t_total, 3),
            "mfu_pct": round(self.mfu_pct, 3),
            "tok_per_s_per_gpu": round(self.tok_per_s_per_gpu, 2),
            "gpu_duty_cycle_pct": round(self.gpu_duty_cycle_pct, 2),
            "static_hbm_gib": round(self.static_hbm_gib, 3),
            "peak_alloc_gib": round(self.peak_alloc_gib, 3),
            "peak_resv_gib": round(self.peak_resv_gib, 3),
            "hbm_fits": self.hbm_fits,
            "host_ram_est_gib_per_node": round(self.host_ram_est_gib_per_node, 2),
            "host_ram_fits": self.host_ram_fits,
            "pinned_rounding_overhead_gib_per_node": round(
                self.pinned_rounding_overhead_gib_per_node, 2
            ),
            "t_mb_pcie_inflection": self.t_mb_pcie_inflection,
            "t_opt_50pct_inflection": self.t_opt_50pct_inflection,
            "t_mb_max_hbm": self.t_mb_max_hbm,
            "k_equals_1_feasible": self.k_equals_1_feasible,
            "dominant_bottleneck": self.dominant_bottleneck,
            "warnings": list(self.warnings),
        }


def predict_sft_step(
    model: ModelProfile,
    hw: HardwareProfile,
    n_gpus: int,
    t_gpu: int,
    m_mini: int,
    t_mb_cap: int,
    seq_len: int,
    offload_mode: OffloadMode = "fsdp_offload_stock",
    grad_dtype_bytes: int = 4,
    master_dtype_bytes: int = 4,
    first_step: bool = False,
) -> RooflinePrediction:
    """Predict wall time, MFU, HBM/host-RAM feasibility, and inflection points for one step."""
    if offload_mode not in OFFLOAD_MODES:
        raise ValueError(f"Unsupported offload_mode {offload_mode!r}; expected one of {OFFLOAD_MODES}")
    if n_gpus <= 0 or t_gpu <= 0 or m_mini <= 0 or t_mb_cap <= 0 or seq_len <= 0:
        raise ValueError("n_gpus, t_gpu, m_mini, t_mb_cap, and seq_len must all be > 0")
    if grad_dtype_bytes not in (2, 4) or master_dtype_bytes not in (2, 4):
        raise ValueError("grad_dtype_bytes and master_dtype_bytes must be 2 (BF16) or 4 (FP32)")

    t_mini = float(t_gpu) / float(m_mini)
    k_mb = max(1, int(math.ceil(t_mini / float(t_mb_cap))))
    t_mb = t_mini / float(k_mb)

    # Per-GPU sharded parameter bytes (decimal GB for bandwidth, binary GiB for capacity).
    p_gpu = model.total_params / float(n_gpus)
    bf16_bytes = p_gpu * 2.0
    master_bytes = p_gpu * float(master_dtype_bytes)
    grad_bytes = p_gpu * float(grad_dtype_bytes)
    # Optimizer state: FP32 AdamW holds (m, v) = 8 B/param; BF16 AnyPrecisionAdamW holds (m, v, comp) = 6 B/param.
    opt_state_bytes_per_param = 8.0 if master_dtype_bytes == 4 else 6.0
    opt_state_bytes = p_gpu * opt_state_bytes_per_param

    bf16_weight_gib = bf16_bytes / GIB
    master_gib = master_bytes / GIB
    grad_gib = grad_bytes / GIB
    opt_state_gib = opt_state_bytes / GIB

    bf16_gb = bf16_bytes / GB
    master_gb = master_bytes / GB
    grad_gb = grad_bytes / GB
    opt_state_gb = opt_state_bytes / GB

    # Exact FLOPs per token and pure-GPU forward + backward compute rate.
    f_per_tok = flops_per_token(model, seq_len)
    f_tflops_per_tok = f_per_tok / 1.0e12
    ckpt_scale = model.grad_ckpt_compute_mult / DEFAULT_GRAD_CKPT_COMPUTE_MULT
    t_compute_per_tok = (
        f_tflops_per_tok / (hw.peak_bf16_tflops * hw.eff_gpu_mfu_floor)
    ) * ckpt_scale

    # Async PCIe transfer time per micro-batch under FSDP CPU offload:
    # 2x BF16 weight H2D (forward + backward recompute/reshard) + 1x sharded grad D2H.
    pcie_mb_gb = 2.0 * bf16_gb + grad_gb
    t_pcie_mb = pcie_mb_gb / hw.pcie_eff_gbs_per_gpu

    t_compute_mb = t_mb * t_compute_per_tok
    if offload_mode.startswith("fsdp_offload"):
        t_gpu_fb = float(m_mini * k_mb) * max(t_compute_mb, t_pcie_mb)
    else:
        t_gpu_fb = float(m_mini * k_mb) * t_compute_mb

    # AdamW memory traffic per optimizer step: read+write master (2x), read grad (1x), read+write states (2x).
    adam_traffic_gb = 2.0 * master_gb + grad_gb + 2.0 * opt_state_gb

    if offload_mode == "none":
        t_sync_acc = 0.0
        t_opt_single = (grad_gb + adam_traffic_gb) / hw.hbm_bw_gbs
        t_cpu_opt = float(m_mini) * t_opt_single
        t_lazy_pf = 0.0
    elif offload_mode == "swap_adamw":
        # Grads accumulate on HBM; full-duplex PCIe streams (m, v) through GPU fused AdamW.
        t_sync_acc = 0.0
        t_opt_single = (opt_state_gb / hw.pcie_eff_gbs_per_gpu) + (grad_gb / hw.hbm_bw_gbs)
        t_cpu_opt = float(m_mini) * t_opt_single
        t_lazy_pf = 0.0
    elif offload_mode == "fsdp_offload_stock":
        t_sync_acc = float(m_mini * (k_mb - 1)) * (grad_gb / hw.sync_acc_eff_gbs_per_gpu)
        t_opt_single = (grad_gb / hw.cpu_clip_eff_gbs_per_gpu) + (
            adam_traffic_gb / hw.cpu_opt_stock_eff_gbs_per_gpu
        )
        t_cpu_opt = float(m_mini) * t_opt_single
        t_lazy_pf = (opt_state_gb / hw.lazy_pf_eff_gbs_per_gpu) if first_step else 0.0
    elif offload_mode == "fsdp_offload_async_acc":
        t_sync_acc = float(m_mini * (k_mb - 1)) * (grad_gb / hw.async_acc_eff_gbs_per_gpu)
        t_opt_single = (grad_gb / hw.cpu_clip_eff_gbs_per_gpu) + (
            adam_traffic_gb / hw.cpu_opt_stock_eff_gbs_per_gpu
        )
        t_cpu_opt = float(m_mini) * t_opt_single
        t_lazy_pf = (opt_state_gb / hw.lazy_pf_eff_gbs_per_gpu) if first_step else 0.0
    else:  # "fsdp_offload_fast_opt"
        # Combines pipelined async grad accumulation + fused AVX-512 / multi-thread CPU AdamW.
        t_sync_acc = float(m_mini * (k_mb - 1)) * (grad_gb / hw.async_acc_eff_gbs_per_gpu)
        t_opt_single = adam_traffic_gb / hw.cpu_opt_fast_eff_gbs_per_gpu
        t_cpu_opt = float(m_mini) * t_opt_single
        t_lazy_pf = (opt_state_gb / hw.lazy_pf_fast_eff_gbs_per_gpu) if first_step else 0.0

    t_total = t_gpu_fb + t_sync_acc + t_cpu_opt + t_lazy_pf
    mfu_pct = ((float(t_gpu) * f_tflops_per_tok / t_total) / hw.peak_bf16_tflops) * 100.0
    tok_per_s_per_gpu = float(t_gpu) / t_total
    gpu_duty_cycle_pct = (t_gpu_fb / t_total) * 100.0

    # --- HBM Feasibility ---
    frozen_gpu_gib = (
        float(model.frozen_sharded_engram_gib) / float(n_gpus)
        + (float(model.frozen_vision_params) * 2.0) / GIB
    )
    if offload_mode == "none":
        static_hbm_gib = master_gib + grad_gib + opt_state_gib + frozen_gpu_gib
    elif offload_mode == "swap_adamw":
        static_hbm_gib = master_gib + grad_gib + frozen_gpu_gib
    else:
        static_hbm_gib = frozen_gpu_gib

    assert model.hbm_base_gib is not None
    assert model.hbm_gib_per_1k_tok is not None
    assert model.hbm_gib_per_1k_seq is not None

    # Active-layer FSDP reduce-scatter buffers scale down when reduce_dtype is BF16 vs FP32.
    eff_hbm_base_gib = model.hbm_base_gib * (0.6 if grad_dtype_bytes == 2 else 1.0)
    seq_workspace_gib = model.hbm_gib_per_1k_seq * (float(seq_len) / 1000.0)
    act_hbm_gib = model.hbm_gib_per_1k_tok * (t_mb / 1000.0)
    peak_alloc_gib = static_hbm_gib + eff_hbm_base_gib + seq_workspace_gib + act_hbm_gib
    peak_resv_gib = peak_alloc_gib + model.hbm_resv_overhead_gib
    hbm_fits = peak_resv_gib <= hw.hbm_gib

    # --- Host RAM Feasibility (per node, including 4/3x CachingHostAllocator pinned rounding) ---
    local_gpus = min(n_gpus, hw.gpus_per_node)
    pinned_mult = PINNED_NON_POW2_ROUNDING_FACTOR if model.non_pow2_hidden else 1.0
    if offload_mode == "none":
        pinned_raw_per_gpu = 0.0
        pageable_per_gpu = 0.0
    elif offload_mode == "swap_adamw":
        pinned_raw_per_gpu = opt_state_gib
        pageable_per_gpu = 0.0
    else:
        # FSDP2 CPUOffloadPolicy pins sharded params & grads; CPU AdamW m/v live in pageable RAM.
        pinned_raw_per_gpu = master_gib + grad_gib
        pageable_per_gpu = opt_state_gib

    pinned_rounding_overhead_gib_per_node = (
        float(local_gpus) * pinned_raw_per_gpu * (pinned_mult - 1.0)
    )
    host_ram_est_gib_per_node = float(local_gpus) * (
        pinned_raw_per_gpu * pinned_mult + pageable_per_gpu + hw.host_os_overhead_gib_per_gpu
    )
    host_ram_fits = host_ram_est_gib_per_node <= hw.host_ram_gib_per_node

    # --- 3 Roofline Token Inflection Points ---
    t_mb_pcie_inflection = max(1, int(math.ceil(t_pcie_mb / t_compute_per_tok)))
    t_opt_50pct_inflection = max(1, int(math.ceil(t_opt_single / t_compute_per_tok)))

    avail_act_gib = (
        hw.hbm_gib
        - model.hbm_resv_overhead_gib
        - static_hbm_gib
        - eff_hbm_base_gib
        - seq_workspace_gib
    )
    if avail_act_gib <= 0.0:
        t_mb_max_hbm = 0
    else:
        t_mb_max_hbm = int(math.floor((avail_act_gib / model.hbm_gib_per_1k_tok) * 1000.0))
    k_equals_1_feasible = t_mb_max_hbm > 0 and t_mini <= float(t_mb_max_hbm)

    # --- Dominant Bottleneck & Warnings ---
    components = {
        "gpu_compute": t_gpu_fb,
        "sync_grad_acc": t_sync_acc,
        "cpu_optimizer": t_cpu_opt,
        "step1_lazy_page_fault": t_lazy_pf,
    }
    dominant_bottleneck = max(components.items(), key=lambda item: item[1])[0]

    warnings: list[str] = []
    if not hbm_fits:
        warnings.append(
            f"HBM OOM: peak_resv={peak_resv_gib:.1f} GiB > {hw.hbm_gib:.1f} GiB "
            f"(static={static_hbm_gib:.1f} GiB, t_mb_max_hbm={t_mb_max_hbm})"
        )
    if not host_ram_fits:
        warnings.append(
            f"Host RAM OOM: est={host_ram_est_gib_per_node:.1f} GiB/node > "
            f"{hw.host_ram_gib_per_node:.1f} GiB/node"
        )
    if model.non_pow2_hidden and pinned_raw_per_gpu > 0.0:
        warnings.append(
            f"non-pow2 hidden_size={model.hidden_size} triggers 4/3x CachingHostAllocator "
            f"pinned rounding (+{pinned_rounding_overhead_gib_per_node:.1f} GiB/node)"
        )
    if offload_mode == "fsdp_offload_stock" and k_mb > 1:
        warnings.append(
            f"K={k_mb} triggers {m_mini * (k_mb - 1)}x synchronous FSDP2 CPU grad-acc stalls "
            f"({t_sync_acc:.1f}s = {100.0 * t_sync_acc / t_total:.1f}% of step)"
        )
    if offload_mode.startswith("fsdp_offload") and t_mb < float(t_mb_pcie_inflection):
        warnings.append(
            f"PCIe-bound micro-batch: t_mb={t_mb:.0f} < t_mb_pcie_inflection={t_mb_pcie_inflection}"
        )

    return RooflinePrediction(
        model_name=model.name,
        hw_name=hw.name,
        offload_mode=offload_mode,
        n_gpus=n_gpus,
        t_gpu=t_gpu,
        m_mini=m_mini,
        t_mb_cap=t_mb_cap,
        seq_len=seq_len,
        grad_dtype_bytes=grad_dtype_bytes,
        master_dtype_bytes=master_dtype_bytes,
        first_step=first_step,
        k_mb=k_mb,
        t_mb=t_mb,
        flops_per_tok=f_per_tok,
        bf16_weight_gib=bf16_weight_gib,
        master_gib=master_gib,
        grad_gib=grad_gib,
        opt_state_gib=opt_state_gib,
        t_gpu_fb=t_gpu_fb,
        t_sync_acc=t_sync_acc,
        t_cpu_opt=t_cpu_opt,
        t_lazy_pf=t_lazy_pf,
        t_total=t_total,
        mfu_pct=mfu_pct,
        tok_per_s_per_gpu=tok_per_s_per_gpu,
        gpu_duty_cycle_pct=gpu_duty_cycle_pct,
        static_hbm_gib=static_hbm_gib,
        peak_alloc_gib=peak_alloc_gib,
        peak_resv_gib=peak_resv_gib,
        hbm_fits=hbm_fits,
        host_ram_est_gib_per_node=host_ram_est_gib_per_node,
        host_ram_fits=host_ram_fits,
        pinned_rounding_overhead_gib_per_node=pinned_rounding_overhead_gib_per_node,
        t_mb_pcie_inflection=t_mb_pcie_inflection,
        t_opt_50pct_inflection=t_opt_50pct_inflection,
        t_mb_max_hbm=t_mb_max_hbm,
        k_equals_1_feasible=k_equals_1_feasible,
        dominant_bottleneck=dominant_bottleneck,
        warnings=tuple(warnings),
    )


@dataclass(frozen=True)
class ValidationPoint:
    """Measured 32xB200 744B GLM-5.3 ground-truth calibration & validation record."""

    label: str
    n_gpus: int
    t_gpu: int
    m_mini: int
    t_mb_cap: int
    seq_len: int
    first_step: bool
    steady_state: bool
    measured_update_actor_s: float
    measured_peak_alloc_gib: float
    measured_peak_resv_gib: float
    measured_host_ram_gib: float


# Ground-truth measurements from 4-node 32xB200 GLM-5.3 744B FP8 W8A8 0-ULP RL
# (Run v3: experiments/2026-12-02_glm53_onboarding_and_rl/metrics.json;
#  RL v1 / RL v2: 32K DAPO 50-step runs with ppo_max_token_len_per_gpu=49152 and 69632).
VALIDATION_POINTS: tuple[ValidationPoint, ...] = (
    ValidationPoint(
        label="Run v3 s1",
        n_gpus=32,
        t_gpu=28208,
        m_mini=1,
        t_mb_cap=32768,
        seq_len=3526,
        first_step=True,
        steady_state=False,
        measured_update_actor_s=323.52,
        measured_peak_alloc_gib=64.70,
        measured_peak_resv_gib=74.75,
        measured_host_ram_gib=3813.1,
    ),
    ValidationPoint(
        label="Run v3 s2",
        n_gpus=32,
        t_gpu=30434,
        m_mini=1,
        t_mb_cap=32768,
        seq_len=3805,
        first_step=False,
        steady_state=True,
        measured_update_actor_s=98.69,
        measured_peak_alloc_gib=69.56,
        measured_peak_resv_gib=79.73,
        measured_host_ram_gib=3815.6,
    ),
    ValidationPoint(
        label="Run v3 s3",
        n_gpus=32,
        t_gpu=25963,
        m_mini=1,
        t_mb_cap=32768,
        seq_len=3246,
        first_step=False,
        steady_state=True,
        measured_update_actor_s=97.06,
        measured_peak_alloc_gib=69.56,
        measured_peak_resv_gib=79.73,
        measured_host_ram_gib=3817.2,
    ),
    ValidationPoint(
        label="RL v1 s1",
        n_gpus=32,
        t_gpu=276590,
        m_mini=2,
        t_mb_cap=49152,
        seq_len=17287,
        first_step=True,
        steady_state=False,
        measured_update_actor_s=1281.50,
        measured_peak_alloc_gib=100.18,
        measured_peak_resv_gib=119.71,
        measured_host_ram_gib=3790.5,
    ),
    ValidationPoint(
        label="RL v2 s1",
        n_gpus=32,
        t_gpu=275050,
        m_mini=2,
        t_mb_cap=69632,
        seq_len=17191,
        first_step=True,
        steady_state=False,
        measured_update_actor_s=946.05,
        measured_peak_alloc_gib=118.00,
        measured_peak_resv_gib=130.69,
        measured_host_ram_gib=3793.4,
    ),
)

# Pre-release live 32xB200 GLM-5.3 744B 32K DAPO RL measurements
# under fsdp_offload_fast_opt (async grad_acc + fused CPU AdamW + MKL clip_grad_norm).
FAST_OPT_VALIDATION_POINTS: tuple[ValidationPoint, ...] = (
    ValidationPoint(
        label="RL v3 s1 (fast_opt)",
        n_gpus=32,
        t_gpu=275938,
        m_mini=2,
        t_mb_cap=69632,
        seq_len=17136,
        first_step=True,
        steady_state=False,
        measured_update_actor_s=339.16,
        measured_peak_alloc_gib=120.50,
        measured_peak_resv_gib=134.90,
        measured_host_ram_gib=3803.5,
    ),
    ValidationPoint(
        label="RL v3 s2 (fast_opt)",
        n_gpus=32,
        t_gpu=214375,
        m_mini=2,
        t_mb_cap=69632,
        seq_len=13281,
        first_step=False,
        steady_state=True,
        measured_update_actor_s=216.06,
        measured_peak_alloc_gib=150.64,
        measured_peak_resv_gib=167.89,
        measured_host_ram_gib=3810.0,
    ),
    ValidationPoint(
        label="RL v4 s1 (fast_opt)",
        n_gpus=32,
        t_gpu=272894,
        m_mini=2,
        t_mb_cap=69632,
        seq_len=16951,
        first_step=True,
        steady_state=False,
        measured_update_actor_s=337.97,
        measured_peak_alloc_gib=93.22,
        measured_peak_resv_gib=165.60,
        measured_host_ram_gib=3805.2,
    ),
)


def run_validation(
    *,
    model: ModelProfile | None = None,
    hw: HardwareProfile | None = None,
) -> dict[str, Any]:
    """Validate the closed-form roofline against measured 744B GLM-5.3 stock & fast_opt RL points."""
    mdl = model or MODEL_PRESETS["glm5_744b"]
    hardware = hw or HARDWARE_PRESETS["b200_8gpu_node"]

    rows: list[dict[str, Any]] = []
    fast_opt_rows: list[dict[str, Any]] = []
    steady_errs: list[float] = []
    v1_v2_errs: list[float] = []
    v3_s1_errs: list[float] = []
    hbm_errs: list[float] = []
    fast_opt_errs: list[float] = []

    for pt in VALIDATION_POINTS:
        pred = predict_sft_step(
            model=mdl,
            hw=hardware,
            n_gpus=pt.n_gpus,
            t_gpu=pt.t_gpu,
            m_mini=pt.m_mini,
            t_mb_cap=pt.t_mb_cap,
            seq_len=pt.seq_len,
            offload_mode="fsdp_offload_stock",
            grad_dtype_bytes=4,
            master_dtype_bytes=4,
            first_step=pt.first_step,
        )
        rel_err_pct = (
            (pred.t_total - pt.measured_update_actor_s) / pt.measured_update_actor_s * 100.0
        )
        hbm_err_gib = pred.peak_alloc_gib - pt.measured_peak_alloc_gib

        if pt.steady_state:
            steady_errs.append(abs(rel_err_pct))
        elif pt.label in {"RL v1 s1", "RL v2 s1"}:
            v1_v2_errs.append(abs(rel_err_pct))
        else:
            v3_s1_errs.append(abs(rel_err_pct))
        hbm_errs.append(abs(hbm_err_gib))

        rows.append(
            {
                "label": pt.label,
                "offload_mode": "fsdp_offload_stock",
                "m_mini": pt.m_mini,
                "k_mb": pred.k_mb,
                "t_gpu": pt.t_gpu,
                "t_mb": round(pred.t_mb, 1),
                "seq_len": pt.seq_len,
                "first_step": pt.first_step,
                "steady_state": pt.steady_state,
                "meas_s": pt.measured_update_actor_s,
                "pred_s": round(pred.t_total, 2),
                "time_err_pct": round(rel_err_pct, 2),
                "meas_alloc_gib": pt.measured_peak_alloc_gib,
                "pred_alloc_gib": round(pred.peak_alloc_gib, 2),
                "hbm_alloc_err_gib": round(hbm_err_gib, 2),
                "meas_resv_gib": pt.measured_peak_resv_gib,
                "pred_resv_gib": round(pred.peak_resv_gib, 2),
                "meas_host_gib": pt.measured_host_ram_gib,
                "pred_host_gib": round(pred.host_ram_est_gib_per_node, 1),
                "mfu_pct": round(pred.mfu_pct, 2),
            }
        )

    for pt in FAST_OPT_VALIDATION_POINTS:
        pred = predict_sft_step(
            model=mdl,
            hw=hardware,
            n_gpus=pt.n_gpus,
            t_gpu=pt.t_gpu,
            m_mini=pt.m_mini,
            t_mb_cap=pt.t_mb_cap,
            seq_len=pt.seq_len,
            offload_mode="fsdp_offload_fast_opt",
            grad_dtype_bytes=4,
            master_dtype_bytes=4,
            first_step=pt.first_step,
        )
        rel_err_pct = (
            (pred.t_total - pt.measured_update_actor_s) / pt.measured_update_actor_s * 100.0
        )
        hbm_err_gib = pred.peak_alloc_gib - pt.measured_peak_alloc_gib
        fast_opt_errs.append(abs(rel_err_pct))

        fast_opt_rows.append(
            {
                "label": pt.label,
                "offload_mode": "fsdp_offload_fast_opt",
                "m_mini": pt.m_mini,
                "k_mb": pred.k_mb,
                "t_gpu": pt.t_gpu,
                "t_mb": round(pred.t_mb, 1),
                "seq_len": pt.seq_len,
                "first_step": pt.first_step,
                "steady_state": pt.steady_state,
                "meas_s": pt.measured_update_actor_s,
                "pred_s": round(pred.t_total, 2),
                "time_err_pct": round(rel_err_pct, 2),
                "meas_alloc_gib": pt.measured_peak_alloc_gib,
                "pred_alloc_gib": round(pred.peak_alloc_gib, 2),
                "hbm_alloc_err_gib": round(hbm_err_gib, 2),
                "meas_resv_gib": pt.measured_peak_resv_gib,
                "pred_resv_gib": round(pred.peak_resv_gib, 2),
                "meas_host_gib": pt.measured_host_ram_gib,
                "pred_host_gib": round(pred.host_ram_est_gib_per_node, 1),
                "mfu_pct": round(pred.mfu_pct, 2),
            }
        )

    max_steady_err = max(steady_errs) if steady_errs else 0.0
    max_v1_v2_err = max(v1_v2_errs) if v1_v2_errs else 0.0
    max_v3_s1_err = max(v3_s1_errs) if v3_s1_errs else 0.0
    max_hbm_err = max(hbm_errs) if hbm_errs else 0.0
    max_fast_opt_err = max(fast_opt_errs) if fast_opt_errs else 0.0

    passed = (
        max_steady_err < 3.0
        and max_v1_v2_err < 2.0
        and max_v3_s1_err < 12.0
        and max_hbm_err < 5.0
        and max_fast_opt_err < 3.0
    )

    return {
        "model": mdl.name,
        "hardware": hardware.name,
        "points": rows,
        "fast_opt_points": fast_opt_rows,
        "summary": {
            "max_steady_state_rel_err_pct": round(max_steady_err, 2),
            "max_rl_v1_v2_rel_err_pct": round(max_v1_v2_err, 2),
            "max_run_v3_s1_rel_err_pct": round(max_v3_s1_err, 2),
            "max_hbm_alloc_err_gib": round(max_hbm_err, 2),
            "max_fast_opt_rel_err_pct": round(max_fast_opt_err, 2),
            "passed": passed,
        },
    }


def format_validation_table(report: dict[str, Any]) -> str:
    """Render the validation report as a readable Markdown table."""
    lines = [
        f"### FSDP2 + CPU-Offload Roofline Validation ({report['model']} on {report['hardware']})",
        "",
        "| Run | M | K | T_mb | Meas (s) | Pred (s) | Time Err | Meas HBM (GiB) | Pred HBM (GiB) | HBM Err | Pred MFU |",
        "| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
    ]
    for row in [*report["points"], *report.get("fast_opt_points", [])]:
        lines.append(
            f"| {row['label']} | {row['m_mini']} | {row['k_mb']} | {row['t_mb']:,.0f} "
            f"| {row['meas_s']:.2f} | {row['pred_s']:.2f} | {row['time_err_pct']:+.2f}% "
            f"| {row['meas_alloc_gib']:.2f} | {row['pred_alloc_gib']:.2f} | {row['hbm_alloc_err_gib']:+.2f} "
            f"| {row['mfu_pct']:.2f}% |"
        )
    s = report["summary"]
    status = "PASS" if s["passed"] else "FAIL"
    lines.extend(
        [
            "",
            f"- **Verdict:** {status}",
            f"- **Max steady-state time error (stock):** {s['max_steady_state_rel_err_pct']:.2f}% (target < 3%)",
            f"- **Max RL v1/v2 s1 time error (stock):** {s['max_rl_v1_v2_rel_err_pct']:.2f}% (target < 2%)",
            f"- **Run v3 s1 time error (stock):** {s['max_run_v3_s1_rel_err_pct']:.2f}% (target < 12%)",
            f"- **Max HBM alloc error (stock):** {s['max_hbm_alloc_err_gib']:.2f} GiB (target < 5 GiB)",
            f"- **Max fast_opt RL v3/v4 time error:** {s['max_fast_opt_rel_err_pct']:.2f}% (target < 3%)",
        ]
    )
    return "\n".join(lines)


def sweep_configs(
    *,
    model: ModelProfile,
    hw: HardwareProfile,
    n_gpus_list: Sequence[int],
    t_gpu: int,
    m_mini: int,
    t_mb_caps: Sequence[int],
    seq_len: int,
    offload_modes: Sequence[OffloadMode] = OFFLOAD_MODES,
    grad_dtype_bytes: int = 4,
    master_dtype_bytes: int = 4,
    first_step: bool = False,
    scale_t_gpu_with_gpus: bool = False,
    base_n_gpus: int | None = None,
) -> list[RooflinePrediction]:
    """Sweep across offload modes, GPU counts, and ``t_mb_cap`` settings."""
    ref_gpus = base_n_gpus or n_gpus_list[0]
    preds: list[RooflinePrediction] = []
    for ng in n_gpus_list:
        eff_t_gpu = max(1, int(round(t_gpu * (ref_gpus / float(ng))))) if scale_t_gpu_with_gpus else t_gpu
        for cap in t_mb_caps:
            for mode in offload_modes:
                preds.append(
                    predict_sft_step(
                        model=model,
                        hw=hw,
                        n_gpus=ng,
                        t_gpu=eff_t_gpu,
                        m_mini=m_mini,
                        t_mb_cap=cap,
                        seq_len=seq_len,
                        offload_mode=mode,
                        grad_dtype_bytes=grad_dtype_bytes,
                        master_dtype_bytes=master_dtype_bytes,
                        first_step=first_step,
                    )
                )
    return preds


def generate_recommendations(predictions: Sequence[RooflinePrediction]) -> list[str]:
    """Generate concise engineering recommendations from a set of sweep predictions."""
    if not predictions:
        return []
    recs: list[str] = []
    feasible = [p for p in predictions if p.hbm_fits and p.host_ram_fits]
    if feasible:
        best = min(feasible, key=lambda p: p.t_total)
        recs.append(
            f"Fastest feasible config: mode={best.offload_mode}, n_gpus={best.n_gpus}, "
            f"t_mb_cap={best.t_mb_cap} -> {best.t_total:.1f}s ({best.mfu_pct:.2f}% MFU, "
            f"K={best.k_mb}, peak_resv={best.peak_resv_gib:.1f} GiB, "
            f"host={best.host_ram_est_gib_per_node:.0f} GiB/node)."
        )
    else:
        recs.append(
            "No swept configuration fits both HBM and Host RAM; increase n_gpus, reduce t_mb_cap, "
            "or enable FSDP CPU offload."
        )

    stock_preds = [p for p in predictions if p.offload_mode == "fsdp_offload_stock"]
    if stock_preds:
        ref = stock_preds[0]
        if ref.k_mb > 1 and not ref.k_equals_1_feasible:
            recs.append(
                f"K=1 is HBM-infeasible for T_mini={ref.t_gpu / ref.m_mini:,.0f} "
                f"(t_mb_max_hbm={ref.t_mb_max_hbm:,}); raising t_mb_cap only helps when it reduces "
                f"K = ceil(T_mini / t_mb_cap). To eliminate the {ref.t_sync_acc:.1f}s sync grad-acc stall, "
                f"use fsdp_offload_async_acc / fsdp_offload_fast_opt or scale n_gpus for swap_adamw."
            )
        elif ref.k_mb > 1 and ref.k_equals_1_feasible:
            recs.append(
                f"K=1 IS HBM-feasible (T_mini={ref.t_gpu / ref.m_mini:,.0f} <= t_mb_max_hbm={ref.t_mb_max_hbm:,}): "
                f"raise t_mb_cap >= {int(math.ceil(ref.t_gpu / ref.m_mini))} to eliminate "
                f"{ref.t_sync_acc:.1f}s of synchronous FSDP2 CPU grad accumulation immediately."
            )

    infeasible_hbm = [p for p in predictions if not p.hbm_fits]
    if infeasible_hbm:
        modes_str = ", ".join(sorted({f"{p.offload_mode}@{p.n_gpus}g" for p in infeasible_hbm}))
        recs.append(f"HBM-infeasible configs skipped from recommendation: {modes_str}.")

    return recs


def format_prediction_markdown(pred: RooflinePrediction) -> str:
    """Render a single ``RooflinePrediction`` as readable Markdown."""
    lines = [
        f"### Roofline Prediction: `{pred.model_name}` on `{pred.hw_name}` (`{pred.offload_mode}`)",
        "",
        f"- **Geometry:** `n_gpus={pred.n_gpus}`, `t_gpu={pred.t_gpu:,}`, `m_mini={pred.m_mini}`, "
        f"`t_mb_cap={pred.t_mb_cap:,}` -> `K={pred.k_mb}`, `t_mb={pred.t_mb:,.0f}`, `seq_len={pred.seq_len:,}`",
        f"- **Model FLOPs:** `{pred.flops_per_tok / 1.0e9:.2f} GFLOPs/tok`",
        f"- **Step Time:** **`{pred.t_total:.2f}s`** (`gpu_fb={pred.t_gpu_fb:.2f}s`, "
        f"`sync_acc={pred.t_sync_acc:.2f}s`, `cpu_opt={pred.t_cpu_opt:.2f}s`, `lazy_pf={pred.t_lazy_pf:.2f}s`)",
        f"- **Throughput & Utilization:** `{pred.mfu_pct:.2f}% MFU`, `{pred.tok_per_s_per_gpu:,.1f} tok/s/GPU`, "
        f"`duty_cycle={pred.gpu_duty_cycle_pct:.1f}%`, dominant=`{pred.dominant_bottleneck}`",
        f"- **GPU HBM:** `static={pred.static_hbm_gib:.1f} GiB`, `alloc={pred.peak_alloc_gib:.1f} GiB`, "
        f"`resv={pred.peak_resv_gib:.1f} GiB`, `fits={pred.hbm_fits}`",
        f"- **Host RAM:** `{pred.host_ram_est_gib_per_node:.1f} GiB/node` "
        f"(pinned rounding `+{pred.pinned_rounding_overhead_gib_per_node:.1f} GiB/node`), `fits={pred.host_ram_fits}`",
        f"- **3 Roofline Inflection Points:** `t_mb_pcie_inflection={pred.t_mb_pcie_inflection:,}`, "
        f"`t_opt_50pct_inflection={pred.t_opt_50pct_inflection:,}`, `t_mb_max_hbm={pred.t_mb_max_hbm:,}`, "
        f"`k_equals_1_feasible={pred.k_equals_1_feasible}`",
    ]
    if pred.warnings:
        lines.append("- **Warnings:**")
        for w in pred.warnings:
            lines.append(f"  - {w}")
    return "\n".join(lines)


def format_sweep_markdown(predictions: Sequence[RooflinePrediction]) -> str:
    """Render a multi-configuration sweep comparison table + recommendations."""
    lines = [
        "### FSDP2 + CPU-Offload Roofline Sweep",
        "",
        "| Mode | GPUs | T_mb_cap | K | T_mb | Total (s) | FB (s) | Acc (s) | Opt (s) | MFU | Alloc / Resv (GiB) | HBM | Host (GiB) | RAM |",
        "| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | :---: | ---: | :---: |",
    ]
    for p in predictions:
        lines.append(
            f"| `{p.offload_mode}` | {p.n_gpus} | {p.t_mb_cap:,} | {p.k_mb} | {p.t_mb:,.0f} "
            f"| {p.t_total:.1f} | {p.t_gpu_fb:.1f} | {p.t_sync_acc:.1f} | {p.t_cpu_opt:.1f} "
            f"| {p.mfu_pct:.2f}% | {p.peak_alloc_gib:.1f} / {p.peak_resv_gib:.1f} "
            f"| {'OK' if p.hbm_fits else 'OOM'} | {p.host_ram_est_gib_per_node:.0f} "
            f"| {'OK' if p.host_ram_fits else 'OOM'} |"
        )
    recs = generate_recommendations(predictions)
    if recs:
        lines.extend(["", "#### Recommendations", ""])
        for rec in recs:
            lines.append(f"- {rec}")
    return "\n".join(lines)


# ---------------------------------------------------------------------------
# Multi-Dimensional Parallelism Pre-Flight Planner (FSDP x EP x TP x CP)
# & Stage 3A -> Stage 3B Calibration Bridge
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class TrainingPlanCandidate:
    """First-principles pre-flight capacity & communication-hiding knee analysis."""

    model_name: str
    hw_name: str
    n_gpus: int
    fsdp_size: int
    dp_replicate: int
    ep_size: int
    tp_size: int
    cp_size: int
    offload_mode: OffloadMode
    t_gpu: int
    m_mini: int
    t_mb_cap: int
    seq_len: int
    k_mb: int
    t_mb: float
    # Capacity & feasibility (2-tier: FEASIBLE / TIGHT / INFEASIBLE; never pruned on predicted MFU)
    status: Literal["FEASIBLE", "TIGHT", "INFEASIBLE"]
    static_hbm_gib: float
    peak_alloc_gib: float
    peak_resv_gib: float
    hbm_headroom_gib: float
    host_ram_est_gib_per_node: float
    host_ram_headroom_gib_per_node: float
    # Physical communication & offload hiding knees
    t_compute_mb: float
    t_fsdp_comm_mb: float
    t_mb_fsdp_comm_knee: int
    fsdp_comm_hide_ratio: float
    t_pcie_mb: float
    t_mb_pcie_inflection: int
    pcie_hide_ratio: float
    t_ep_a2a_mb: float
    ep_a2a_compute_ratio: float
    ep_regime: str
    t_opt_total: float
    opt_compute_ratio: float
    # Advisory time/MFU estimate (never used for hard pruning)
    t_total_est: float
    mfu_est_pct: float
    # Explicit diagnostic tags & refusal reasons
    tags: tuple[str, ...]
    infeasible_reasons: tuple[str, ...]

    def to_dict(self) -> dict[str, Any]:
        return {
            "model_name": self.model_name,
            "hw_name": self.hw_name,
            "n_gpus": self.n_gpus,
            "fsdp_size": self.fsdp_size,
            "dp_replicate": self.dp_replicate,
            "ep_size": self.ep_size,
            "tp_size": self.tp_size,
            "cp_size": self.cp_size,
            "offload_mode": self.offload_mode,
            "t_gpu": self.t_gpu,
            "m_mini": self.m_mini,
            "t_mb_cap": self.t_mb_cap,
            "seq_len": self.seq_len,
            "k_mb": self.k_mb,
            "t_mb": round(self.t_mb, 1),
            "status": self.status,
            "static_hbm_gib": round(self.static_hbm_gib, 2),
            "peak_alloc_gib": round(self.peak_alloc_gib, 2),
            "peak_resv_gib": round(self.peak_resv_gib, 2),
            "hbm_headroom_gib": round(self.hbm_headroom_gib, 2),
            "host_ram_est_gib_per_node": round(self.host_ram_est_gib_per_node, 1),
            "host_ram_headroom_gib_per_node": round(self.host_ram_headroom_gib_per_node, 1),
            "t_compute_mb": round(self.t_compute_mb, 3),
            "t_fsdp_comm_mb": round(self.t_fsdp_comm_mb, 3),
            "t_mb_fsdp_comm_knee": self.t_mb_fsdp_comm_knee,
            "fsdp_comm_hide_ratio": round(self.fsdp_comm_hide_ratio, 3),
            "t_pcie_mb": round(self.t_pcie_mb, 3),
            "t_mb_pcie_inflection": self.t_mb_pcie_inflection,
            "pcie_hide_ratio": round(self.pcie_hide_ratio, 3),
            "t_ep_a2a_mb": round(self.t_ep_a2a_mb, 3),
            "ep_a2a_compute_ratio": round(self.ep_a2a_compute_ratio, 3),
            "ep_regime": self.ep_regime,
            "t_opt_total": round(self.t_opt_total, 3),
            "opt_compute_ratio": round(self.opt_compute_ratio, 3),
            "t_total_est": round(self.t_total_est, 2),
            "mfu_est_pct": round(self.mfu_est_pct, 2),
            "tags": list(self.tags),
            "infeasible_reasons": list(self.infeasible_reasons),
        }


def is_legal_training_topology(
    *,
    model: ModelProfile,
    n_gpus: int,
    fsdp_size: int,
    ep_size: int,
    tp_size: int,
    cp_size: int,
) -> tuple[bool, str | None]:
    """Check exact structural divisibility constraints for ``(FSDP, EP, TP, CP)``."""
    if min(n_gpus, fsdp_size, ep_size, tp_size, cp_size) <= 0:
        return False, "all parallelism dimensions must be > 0"
    if n_gpus % (tp_size * cp_size) != 0:
        return False, f"n_gpus={n_gpus} not divisible by tp*cp={tp_size * cp_size}"
    dp_world = n_gpus // (tp_size * cp_size)
    if fsdp_size > dp_world or dp_world % fsdp_size != 0:
        return False, f"fsdp_size={fsdp_size} must divide dp_world={dp_world}"
    if tp_size > 1 and model.num_attention_heads % tp_size != 0:
        return False, f"num_attention_heads={model.num_attention_heads} not divisible by tp={tp_size}"
    if ep_size > 1:
        if model.num_experts <= 0:
            return False, "ep_size > 1 requested for a dense (non-MoE) model"
        if model.num_experts % ep_size != 0:
            return False, f"num_experts={model.num_experts} not divisible by ep={ep_size}"
        if n_gpus % ep_size != 0 or ep_size > n_gpus:
            return False, f"ep_size={ep_size} must divide n_gpus={n_gpus}"
    return True, None


def evaluate_training_plan_candidate(
    *,
    model: ModelProfile,
    hw: HardwareProfile,
    n_gpus: int,
    fsdp_size: int,
    ep_size: int,
    tp_size: int,
    cp_size: int,
    offload_mode: OffloadMode,
    t_gpu: int,
    m_mini: int,
    t_mb_cap: int,
    seq_len: int,
    grad_dtype_bytes: int = 4,
    master_dtype_bytes: int = 4,
    first_step: bool = False,
) -> TrainingPlanCandidate:
    """Evaluate capacities, FSDP/PCIe hiding knees, and EP/Opt ratios for one config."""
    legal, err = is_legal_training_topology(
        model=model,
        n_gpus=n_gpus,
        fsdp_size=fsdp_size,
        ep_size=ep_size,
        tp_size=tp_size,
        cp_size=cp_size,
    )
    if not legal:
        raise ValueError(f"Illegal training topology: {err}")

    dp_world = n_gpus // (tp_size * cp_size)
    dp_replicate = dp_world // fsdp_size

    t_mini = float(t_gpu) / float(m_mini)
    k_mb = max(1, int(math.ceil(t_mini / float(t_mb_cap))))
    t_mb = t_mini / float(k_mb)

    # Sharded per-GPU parameter count under (FSDP, EP, TP).
    p_moe = min(float(model.total_params), max(0.0, float(model.moe_expert_params or 0.0)))
    p_dense = max(0.0, float(model.total_params) - p_moe)
    dense_shard_denom = float(fsdp_size * tp_size)
    moe_shard_denom = float(max(ep_size, fsdp_size * tp_size))
    p_gpu = (p_dense / dense_shard_denom) + (p_moe / moe_shard_denom)

    bf16_bytes = p_gpu * 2.0
    master_bytes = p_gpu * float(master_dtype_bytes)
    grad_bytes = p_gpu * float(grad_dtype_bytes)
    opt_bytes_per_param = 8.0 if master_dtype_bytes == 4 else 6.0
    opt_state_bytes = p_gpu * opt_bytes_per_param

    master_gib = master_bytes / GIB
    grad_gib = grad_bytes / GIB
    opt_state_gib = opt_state_bytes / GIB

    bf16_gb = bf16_bytes / GB
    master_gb = master_bytes / GB
    grad_gb = grad_bytes / GB
    opt_state_gb = opt_state_bytes / GB

    # Pure-GPU micro-batch compute time (first-principles 6N FLOPs + grad_ckpt scale).
    f_per_tok = flops_per_token(model, seq_len)
    f_tflops_per_tok = f_per_tok / 1.0e12
    ckpt_scale = model.grad_ckpt_compute_mult / DEFAULT_GRAD_CKPT_COMPUTE_MULT
    t_compute_per_tok = (
        f_tflops_per_tok / (hw.peak_bf16_tflops * hw.eff_gpu_mfu_floor)
    ) * ckpt_scale
    # Each GPU processes t_mb tokens/step; under TP/CP, work per token is split across TP*CP
    # while effective local batch per GPU already equals t_mb (seq_len / cp_size for attention).
    t_compute_mb = t_mb * t_compute_per_tok

    # 1) FSDP AllGather (2x BF16 weights: fwd + grad_ckpt recompute) + ReduceScatter (1x grad).
    fsdp_ep_shard = max(1, (fsdp_size * tp_size) // max(1, ep_size))
    dense_comm_bytes = (
        (4.0 + float(grad_dtype_bytes))
        * (p_dense / float(tp_size))
        * ((fsdp_size - 1.0) / float(fsdp_size))
        if fsdp_size > 1
        else 0.0
    )
    moe_comm_bytes = (
        (4.0 + float(grad_dtype_bytes))
        * (p_moe / float(ep_size))
        * ((fsdp_ep_shard - 1.0) / float(fsdp_ep_shard))
        if fsdp_ep_shard > 1
        else 0.0
    )
    fsdp_bw_gbs = hw.nvlink_uni_eff_gbs if fsdp_size <= hw.gpus_per_node else hw.ib_uni_eff_gbs
    t_fsdp_comm_mb = (dense_comm_bytes + moe_comm_bytes) / (fsdp_bw_gbs * GB)
    t_mb_fsdp_comm_knee = (
        max(1, int(math.ceil(t_fsdp_comm_mb / t_compute_per_tok))) if t_fsdp_comm_mb > 0.0 else 0
    )
    fsdp_comm_hide_ratio = (
        t_compute_mb / t_fsdp_comm_mb if t_fsdp_comm_mb > 1.0e-12 else float("inf")
    )

    # 2) PCIe offload hiding knee (when FSDP CPU offload is enabled).
    if offload_mode.startswith("fsdp_offload"):
        pcie_mb_gb = 2.0 * bf16_gb + grad_gb
        t_pcie_mb = pcie_mb_gb / hw.pcie_eff_gbs_per_gpu
        t_mb_pcie_inflection = max(1, int(math.ceil(t_pcie_mb / t_compute_per_tok)))
        pcie_hide_ratio = t_compute_mb / t_pcie_mb if t_pcie_mb > 1.0e-12 else float("inf")
    else:
        t_pcie_mb = 0.0
        t_mb_pcie_inflection = 0
        pcie_hide_ratio = float("inf")

    # 3) EP All-to-All overhead (dispatch + combine across fwd + grad_ckpt recompute + bwd ≈ 4 passes).
    if ep_size > 1 and model.num_moe_layers > 0 and model.top_k_experts > 0:
        ep_regime = "intra-nvlink" if ep_size <= hw.gpus_per_node else "cross-node-ib"
        ep_bw_gbs = hw.ep_intra_eff_gbs if ep_size <= hw.gpus_per_node else hw.ep_cross_eff_gbs
        ep_rx_bytes = (
            float(model.num_moe_layers)
            * 4.0
            * ((ep_size - 1.0) / float(ep_size))
            * t_mb
            * float(model.top_k_experts)
            * float(model.hidden_size)
            * 2.0
        )
        t_ep_a2a_mb = ep_rx_bytes / (ep_bw_gbs * GB)
        ep_a2a_compute_ratio = t_ep_a2a_mb / max(t_compute_mb, 1.0e-12)
    else:
        ep_regime = "none"
        t_ep_a2a_mb = 0.0
        ep_a2a_compute_ratio = 0.0

    # 4) TP AllReduce overhead (2x per layer fwd + 2x bwd + 2x grad_ckpt = 6 passes).
    if tp_size > 1:
        tp_bw_gbs = hw.nvlink_uni_eff_gbs if tp_size <= hw.gpus_per_node else hw.ib_uni_eff_gbs
        tp_rx_bytes = (
            float(model.num_layers)
            * 6.0
            * ((tp_size - 1.0) / float(tp_size))
            * t_mb
            * float(model.hidden_size)
            * 2.0
        )
        t_tp_comm_mb = tp_rx_bytes / (tp_bw_gbs * GB)
    else:
        t_tp_comm_mb = 0.0

    # 5) Optimizer & grad-acc time (aligned with the async grad_acc + fast CPU opt).
    adam_traffic_gb = 2.0 * master_gb + grad_gb + 2.0 * opt_state_gb
    if offload_mode == "none":
        t_acc = 0.0
        t_opt_single = (grad_gb + adam_traffic_gb) / hw.hbm_bw_gbs
        t_lazy_pf = 0.0
    elif offload_mode == "swap_adamw":
        t_acc = 0.0
        t_opt_single = (opt_state_gb / hw.pcie_eff_gbs_per_gpu) + (grad_gb / hw.hbm_bw_gbs)
        t_lazy_pf = 0.0
    elif offload_mode == "fsdp_offload_stock":
        t_acc = float(m_mini * (k_mb - 1)) * (grad_gb / hw.sync_acc_eff_gbs_per_gpu)
        t_opt_single = (grad_gb / hw.cpu_clip_eff_gbs_per_gpu) + (
            adam_traffic_gb / hw.cpu_opt_stock_eff_gbs_per_gpu
        )
        t_lazy_pf = (opt_state_gb / hw.lazy_pf_eff_gbs_per_gpu) if first_step else 0.0
    elif offload_mode == "fsdp_offload_async_acc":
        t_acc = float(m_mini * (k_mb - 1)) * (grad_gb / hw.async_acc_eff_gbs_per_gpu)
        t_opt_single = (grad_gb / hw.cpu_clip_eff_gbs_per_gpu) + (
            adam_traffic_gb / hw.cpu_opt_stock_eff_gbs_per_gpu
        )
        t_lazy_pf = (opt_state_gb / hw.lazy_pf_eff_gbs_per_gpu) if first_step else 0.0
    else:  # fsdp_offload_fast_opt (default)
        t_acc = float(m_mini * (k_mb - 1)) * (grad_gb / hw.async_acc_eff_gbs_per_gpu)
        t_opt_single = adam_traffic_gb / hw.cpu_opt_fast_eff_gbs_per_gpu
        t_lazy_pf = (opt_state_gb / hw.lazy_pf_eff_gbs_per_gpu) if first_step else 0.0

    t_opt_total = float(m_mini) * t_opt_single
    t_mb_eff = max(t_compute_mb, t_fsdp_comm_mb, t_pcie_mb) + t_ep_a2a_mb + t_tp_comm_mb
    t_gpu_fb = float(m_mini * k_mb) * t_mb_eff
    t_total_est = t_gpu_fb + t_acc + t_opt_total + t_lazy_pf
    opt_compute_ratio = t_opt_total / max(float(m_mini * k_mb) * t_compute_mb, 1.0e-12)
    mfu_est_pct = ((float(t_gpu) * f_tflops_per_tok / t_total_est) / hw.peak_bf16_tflops) * 100.0

    # 6) HBM & Host-RAM feasibility.
    # Frozen emb_parallel Engram shards across dp_shard_size (= fsdp_size) and frozen ViT replicates in BF16.
    frozen_gpu_gib = (
        float(model.frozen_sharded_engram_gib) / float(max(1, fsdp_size))
        + (float(model.frozen_vision_params) * 2.0) / GIB
    )
    if offload_mode == "none":
        static_hbm_gib = master_gib + grad_gib + opt_state_gib + frozen_gpu_gib
    elif offload_mode == "swap_adamw":
        static_hbm_gib = master_gib + grad_gib + frozen_gpu_gib
    else:
        static_hbm_gib = frozen_gpu_gib

    assert model.hbm_base_gib is not None
    assert model.hbm_gib_per_1k_tok is not None
    assert model.hbm_gib_per_1k_seq is not None

    # Active-layer unsharded weight+grad floor shrinks when EP distributes local experts across ranks.
    moe_frac = p_moe / max(float(model.total_params), 1.0)
    ep_base_scale = (1.0 - moe_frac) + (moe_frac / float(max(1, ep_size)))
    eff_hbm_base_gib = (
        model.hbm_base_gib
        * (0.6 if grad_dtype_bytes == 2 else 1.0)
        * max(0.35, min(1.0, ep_base_scale * 1.15))
    )
    seq_workspace_gib = model.hbm_gib_per_1k_seq * (float(seq_len) / 1000.0) / float(cp_size)
    act_hbm_gib = model.hbm_gib_per_1k_tok * (t_mb / 1000.0) / float(tp_size * cp_size)
    peak_alloc_gib = static_hbm_gib + eff_hbm_base_gib + seq_workspace_gib + act_hbm_gib
    peak_resv_gib = peak_alloc_gib + model.hbm_resv_overhead_gib
    hbm_headroom_gib = hw.hbm_gib - peak_resv_gib

    local_gpus = min(n_gpus, hw.gpus_per_node)
    pinned_mult = PINNED_NON_POW2_ROUNDING_FACTOR if model.non_pow2_hidden else 1.0
    if offload_mode == "none":
        pinned_raw_per_gpu = 0.0
        pageable_per_gpu = 0.0
    elif offload_mode == "swap_adamw":
        pinned_raw_per_gpu = opt_state_gib
        pageable_per_gpu = 0.0
    else:
        pinned_raw_per_gpu = master_gib + grad_gib
        pageable_per_gpu = opt_state_gib
    host_ram_est_gib_per_node = float(local_gpus) * (
        pinned_raw_per_gpu * pinned_mult + pageable_per_gpu + hw.host_os_overhead_gib_per_gpu
    )
    host_ram_headroom_gib_per_node = hw.host_ram_gib_per_node - host_ram_est_gib_per_node

    # 7) 2-tier screening: ONLY hard-reject blatant capacity OOM (> 1.15x); annotate all knees softly.
    infeasible_reasons: list[str] = []
    tags: list[str] = []

    if peak_resv_gib > HARD_OOM_FACTOR * hw.hbm_gib:
        infeasible_reasons.append(
            f"HBM_OOM_GT_115PCT({peak_resv_gib:.1f}>{HARD_OOM_FACTOR * hw.hbm_gib:.1f}GiB)"
        )
    elif peak_resv_gib > TIGHT_CAPACITY_FACTOR * hw.hbm_gib:
        tags.append("TIGHT-HBM")

    if host_ram_est_gib_per_node > HARD_OOM_FACTOR * hw.host_ram_gib_per_node:
        infeasible_reasons.append(
            f"HOST_RAM_OOM_GT_115PCT({host_ram_est_gib_per_node:.0f}>{HARD_OOM_FACTOR * hw.host_ram_gib_per_node:.0f}GiB)"
        )
    elif host_ram_est_gib_per_node > TIGHT_CAPACITY_FACTOR * hw.host_ram_gib_per_node:
        tags.append("TIGHT-RAM")

    if t_fsdp_comm_mb > 0.0 and fsdp_comm_hide_ratio < 1.0:
        tags.append("FSDP-COMM-BOUND")
    if t_pcie_mb > 0.0 and pcie_hide_ratio < 1.0:
        tags.append("PCIE-BOUND")
    if ep_regime == "cross-node-ib":
        tags.append("CROSS-NODE-EP")
    if ep_a2a_compute_ratio > 0.25:
        tags.append("EP-A2A-HEAVY")
    if opt_compute_ratio > 0.35:
        tags.append("OPT-HEAVY")

    if infeasible_reasons:
        status: Literal["FEASIBLE", "TIGHT", "INFEASIBLE"] = "INFEASIBLE"
    elif "TIGHT-HBM" in tags or "TIGHT-RAM" in tags:
        status = "TIGHT"
    else:
        status = "FEASIBLE"

    if not tags and not infeasible_reasons:
        tags.append("OK")

    return TrainingPlanCandidate(
        model_name=model.name,
        hw_name=hw.name,
        n_gpus=n_gpus,
        fsdp_size=fsdp_size,
        dp_replicate=dp_replicate,
        ep_size=ep_size,
        tp_size=tp_size,
        cp_size=cp_size,
        offload_mode=offload_mode,
        t_gpu=t_gpu,
        m_mini=m_mini,
        t_mb_cap=t_mb_cap,
        seq_len=seq_len,
        k_mb=k_mb,
        t_mb=t_mb,
        status=status,
        static_hbm_gib=static_hbm_gib,
        peak_alloc_gib=peak_alloc_gib,
        peak_resv_gib=peak_resv_gib,
        hbm_headroom_gib=hbm_headroom_gib,
        host_ram_est_gib_per_node=host_ram_est_gib_per_node,
        host_ram_headroom_gib_per_node=host_ram_headroom_gib_per_node,
        t_compute_mb=t_compute_mb,
        t_fsdp_comm_mb=t_fsdp_comm_mb,
        t_mb_fsdp_comm_knee=t_mb_fsdp_comm_knee,
        fsdp_comm_hide_ratio=fsdp_comm_hide_ratio,
        t_pcie_mb=t_pcie_mb,
        t_mb_pcie_inflection=t_mb_pcie_inflection,
        pcie_hide_ratio=pcie_hide_ratio,
        t_ep_a2a_mb=t_ep_a2a_mb,
        ep_a2a_compute_ratio=ep_a2a_compute_ratio,
        ep_regime=ep_regime,
        t_opt_total=t_opt_total,
        opt_compute_ratio=opt_compute_ratio,
        t_total_est=t_total_est,
        mfu_est_pct=mfu_est_pct,
        tags=tuple(tags),
        infeasible_reasons=tuple(infeasible_reasons),
    )


def _default_powers_up_to(limit: int) -> list[int]:
    vals: list[int] = []
    cur = 1
    while cur <= limit:
        vals.append(cur)
        cur *= 2
    if limit not in vals and limit > 0:
        vals.append(limit)
    return vals


def plan_training_configs(
    *,
    model: ModelProfile,
    hw: HardwareProfile,
    n_gpus: int,
    t_gpu: int,
    m_mini: int,
    seq_len: int,
    t_mb_caps: Sequence[int],
    fsdp_sizes: Sequence[int] | None = None,
    ep_sizes: Sequence[int] | None = None,
    tp_sizes: Sequence[int] = (1,),
    cp_sizes: Sequence[int] = (1,),
    offload_modes: Sequence[OffloadMode] = ACTIVE_PLANNING_OFFLOAD_MODES,
    grad_dtype_bytes: int = 4,
    master_dtype_bytes: int = 4,
    first_step: bool = False,
) -> dict[str, Any]:
    """Screen & rank ``(FSDP, EP, TP, CP, offload, t_mb_cap)`` by physical knees.

    Only blatant physical capacity violations (``> 1.15x`` HBM or Host RAM) and
    illegal divisibility are hard-filtered. All remaining candidates stay visible,
    annotated with FSDP/PCIe hiding ratios, EP A2A regime, and optimizer ratios,
    and ranked from cleanest to most bottlenecked.
    """
    cand_fsdp = list(fsdp_sizes) if fsdp_sizes is not None else _default_powers_up_to(n_gpus)
    if ep_sizes is not None:
        cand_ep = list(ep_sizes)
    elif model.num_experts > 0:
        cand_ep = [
            e
            for e in _default_powers_up_to(min(n_gpus, model.num_experts))
            if model.num_experts % e == 0
        ]
    else:
        cand_ep = [1]

    candidates: list[TrainingPlanCandidate] = []
    skipped_illegal: list[dict[str, Any]] = []

    for tp in tp_sizes:
        for cp in cp_sizes:
            for fsdp in cand_fsdp:
                for ep in cand_ep:
                    legal, reason = is_legal_training_topology(
                        model=model,
                        n_gpus=n_gpus,
                        fsdp_size=fsdp,
                        ep_size=ep,
                        tp_size=tp,
                        cp_size=cp,
                    )
                    if not legal:
                        skipped_illegal.append(
                            {"fsdp": fsdp, "ep": ep, "tp": tp, "cp": cp, "reason": reason}
                        )
                        continue
                    for cap in t_mb_caps:
                        for mode in offload_modes:
                            candidates.append(
                                evaluate_training_plan_candidate(
                                    model=model,
                                    hw=hw,
                                    n_gpus=n_gpus,
                                    fsdp_size=fsdp,
                                    ep_size=ep,
                                    tp_size=tp,
                                    cp_size=cp,
                                    offload_mode=mode,
                                    t_gpu=t_gpu,
                                    m_mini=m_mini,
                                    t_mb_cap=cap,
                                    seq_len=seq_len,
                                    grad_dtype_bytes=grad_dtype_bytes,
                                    master_dtype_bytes=master_dtype_bytes,
                                    first_step=first_step,
                                )
                            )

    severe_tags = {"FSDP-COMM-BOUND", "PCIE-BOUND", "EP-A2A-HEAVY", "OPT-HEAVY", "TIGHT-HBM", "TIGHT-RAM"}

    def _rank_key(c: TrainingPlanCandidate) -> tuple[int, int, float]:
        status_rank = 0 if c.status == "FEASIBLE" else (1 if c.status == "TIGHT" else 2)
        n_severe = sum(1 for t in c.tags if t in severe_tags)
        return (status_rank, n_severe, c.t_total_est)

    feasible_or_tight = sorted(
        [c for c in candidates if c.status != "INFEASIBLE"], key=_rank_key
    )
    infeasible = sorted(
        [c for c in candidates if c.status == "INFEASIBLE"], key=lambda c: c.peak_resv_gib
    )
    return {
        "model": model.name,
        "hardware": hw.name,
        "n_gpus": n_gpus,
        "seq_len": seq_len,
        "t_gpu": t_gpu,
        "m_mini": m_mini,
        "feasible_or_tight": feasible_or_tight,
        "infeasible": infeasible,
        "skipped_illegal_count": len(skipped_illegal),
    }


def format_training_plan_markdown(plan: dict[str, Any], *, max_rows: int = 20) -> str:
    """Render ranked pre-flight training plan with physical hiding knees & soft tags."""
    feasible: list[TrainingPlanCandidate] = plan["feasible_or_tight"]
    infeasible: list[TrainingPlanCandidate] = plan["infeasible"]
    lines = [
        f"### Pre-Flight Training Roofline Plan (`{plan['model']}` on `{plan['hardware']}`, "
        f"`n_gpus={plan['n_gpus']}`, `seq={plan['seq_len']:,}`, `t_gpu={plan['t_gpu']:,}`, `M={plan['m_mini']}`)",
        "",
        "> **2-Tier Screening Policy:** Hard-filtered ONLY on illegal divisibility and blatant physical OOM "
        f"(> `{HARD_OOM_FACTOR:.2f}x` HBM / Host RAM). Never hard-pruned on predicted MFU; all feasible/tight "
        "candidates remain visible with communication/offload hiding knees.",
        "",
        "| Rank | Status | FSDP×EP×TP×CP | Offload | T_mb_cap (K) | FSDP Knee / Hide | PCIe Knee / Hide | EP A2A | Opt/Comp | HBM Resv (Headroom) | Host RAM | Est s (Adv MFU) | Tags |",
        "| ---: | :---: | --- | --- | ---: | --- | --- | --- | ---: | --- | ---: | --- | --- |",
    ]
    for idx, c in enumerate(feasible[:max_rows], start=1):
        fsdp_str = (
            f"{c.t_mb_fsdp_comm_knee:,} ({c.fsdp_comm_hide_ratio:.2f}x)"
            if c.t_mb_fsdp_comm_knee > 0
            else "n/a"
        )
        pcie_str = (
            f"{c.t_mb_pcie_inflection:,} ({c.pcie_hide_ratio:.2f}x)"
            if c.t_mb_pcie_inflection > 0
            else "n/a"
        )
        ep_str = f"{c.ep_regime} ({c.ep_a2a_compute_ratio:.2f}x)" if c.ep_size > 1 else "none"
        topo = f"{c.fsdp_size}×{c.ep_size}×{c.tp_size}×{c.cp_size}"
        lines.append(
            f"| {idx} | {c.status} | `{topo}` | `{c.offload_mode}` | {c.t_mb_cap:,} (K={c.k_mb}) "
            f"| {fsdp_str} | {pcie_str} | {ep_str} | {c.opt_compute_ratio:.2f}x "
            f"| {c.peak_resv_gib:.1f} ({c.hbm_headroom_gib:+.1f} GiB) | {c.host_ram_est_gib_per_node:.0f} GiB "
            f"| {c.t_total_est:.1f}s ({c.mfu_est_pct:.1f}%) | `{','.join(c.tags)}` |"
        )
    if not feasible:
        lines.append(
            "| — | NONE | — | — | — | — | — | — | — | — | — | — | All candidates hit >1.15x HBM/RAM OOM |"
        )
    lines.append("")
    lines.append(
        f"- **Summary:** `{len(feasible)}` feasible/tight candidates shown (top `{min(len(feasible), max_rows)}`), "
        f"`{len(infeasible)}` filtered for blatant >`{HARD_OOM_FACTOR:.2f}x` capacity OOM, "
        f"`{plan['skipped_illegal_count']}` illegal divisibility tuples skipped."
    )
    if infeasible:
        sample = "; ".join(
            f"{c.fsdp_size}×{c.ep_size}/{c.offload_mode}@{c.t_mb_cap}: {','.join(c.infeasible_reasons)}"
            for c in infeasible[:4]
        )
        lines.append(f"- **Filtered Capacity OOM Examples:** {sample}")
    return "\n".join(lines)


def calibrate_from_shallow_sft(
    *,
    full_model: ModelProfile,
    hw: HardwareProfile,
    shallow_layers: int,
    shallow_mfu_pct: float,
    shallow_alloc_gib: float | None = None,
    shallow_t_mb: int | None = None,
    shallow_base_gib: float | None = None,
) -> tuple[ModelProfile, HardwareProfile, dict[str, Any]]:
    """Calibrate full-model Roofline parameters from Stage 3A shallow-layer SFT measurements."""
    if shallow_layers <= 0:
        raise ValueError(f"shallow_layers must be > 0, got {shallow_layers}")
    if shallow_mfu_pct <= 0.0:
        raise ValueError(f"shallow_mfu_pct must be > 0, got {shallow_mfu_pct}")

    eff_floor = max(0.05, min(0.70, float(shallow_mfu_pct) / 100.0))
    cal_hw = replace(hw, eff_gpu_mfu_floor=round(eff_floor, 4))

    cal_model = full_model
    calibrated_slope: float | None = None
    if shallow_alloc_gib is not None and shallow_t_mb is not None and shallow_t_mb > 0:
        est_base = (
            shallow_base_gib
            if shallow_base_gib is not None
            else min(shallow_alloc_gib * 0.5, float(full_model.hbm_base_gib or 12.0))
        )
        act_gib = max(0.5, float(shallow_alloc_gib) - float(est_base))
        slope_per_layer = act_gib / (float(shallow_t_mb) / 1000.0) / float(shallow_layers)
        calibrated_slope = round(max(0.05, slope_per_layer * float(full_model.num_layers)), 4)
        cal_model = replace(full_model, hbm_gib_per_1k_tok=calibrated_slope)

    info = {
        "shallow_layers": shallow_layers,
        "full_layers": full_model.num_layers,
        "shallow_mfu_pct": round(float(shallow_mfu_pct), 2),
        "calibrated_eff_gpu_mfu_floor": cal_hw.eff_gpu_mfu_floor,
        "calibrated_hbm_gib_per_1k_tok": calibrated_slope or cal_model.hbm_gib_per_1k_tok,
    }
    return cal_model, cal_hw, info


def calibrate_from_shallow_sft_json(
    json_path: str | Path,
    *,
    full_model: ModelProfile,
    hw: HardwareProfile,
    shallow_layers: int | None = None,
) -> tuple[ModelProfile, HardwareProfile, dict[str, Any]]:
    """Load Stage 3A ``bench_veomni_train_standalone.py`` JSON and calibrate Stage 3B Roofline."""
    payload = json.loads(Path(json_path).read_text(encoding="utf-8"))
    raw_points = (
        payload.get("points")
        or payload.get("results")
        or payload.get("records")
        or (payload if isinstance(payload, list) else [])
    )
    ok_points = [
        pt
        for pt in raw_points
        if isinstance(pt, dict)
        and pt.get("status", "ok") == "ok"
        and isinstance(pt.get("mfu_effective_pct"), (int, float))
        and float(pt["mfu_effective_pct"]) > 0.0
    ]
    if not ok_points:
        raise ValueError(f"No valid 'ok' points with mfu_effective_pct found in {json_path}")

    best = max(ok_points, key=lambda pt: float(pt["mfu_effective_pct"]))
    inferred_layers = (
        shallow_layers
        or payload.get("num_hidden_layers")
        or (payload.get("model_config") or {}).get("num_hidden_layers")
        or best.get("num_layers")
        or full_model.num_layers
    )
    alloc_gib = best.get("peak_alloc_gib")
    t_mb = best.get("tokens_per_gpu") or best.get("t_mb")
    return calibrate_from_shallow_sft(
        full_model=full_model,
        hw=hw,
        shallow_layers=int(inferred_layers),
        shallow_mfu_pct=float(best["mfu_effective_pct"]),
        shallow_alloc_gib=float(alloc_gib) if isinstance(alloc_gib, (int, float)) else None,
        shallow_t_mb=int(t_mb) if isinstance(t_mb, (int, float)) else None,
    )


@dataclass(frozen=True)
class InferencePlanCandidate:
    """Stage 2 standalone / colocated-RL vLLM TP/EP memory-headroom and decode roofline candidate."""

    model_name: str
    hw_name: str
    tp_size: int
    weight_dtype_bytes: int
    kv_dtype_bytes: int
    batch_size: int
    seq_len: int
    gpu_memory_utilization: float
    status: Literal["FEASIBLE", "TIGHT", "INFEASIBLE"]
    weights_gib_per_gpu: float
    kv_cache_gib_per_gpu: float
    kv_headroom_gib_per_gpu: float
    decode_weight_read_ms: float
    decode_tp_p2p_ms: float
    tp_p2p_share_pct: float
    tags: tuple[str, ...]
    colocated_rl_actor_gib: float = 0.0
    colocated_wake_margin_gib: float = 0.0

    def to_dict(self) -> dict[str, Any]:
        return {
            "model_name": self.model_name,
            "hw_name": self.hw_name,
            "tp_size": self.tp_size,
            "weight_dtype_bytes": self.weight_dtype_bytes,
            "kv_dtype_bytes": self.kv_dtype_bytes,
            "batch_size": self.batch_size,
            "seq_len": self.seq_len,
            "gpu_memory_utilization": self.gpu_memory_utilization,
            "status": self.status,
            "weights_gib_per_gpu": round(self.weights_gib_per_gpu, 2),
            "kv_cache_gib_per_gpu": round(self.kv_cache_gib_per_gpu, 2),
            "kv_headroom_gib_per_gpu": round(self.kv_headroom_gib_per_gpu, 2),
            "colocated_rl_actor_gib": round(self.colocated_rl_actor_gib, 2),
            "colocated_wake_margin_gib": round(self.colocated_wake_margin_gib, 2),
            "decode_weight_read_ms": round(self.decode_weight_read_ms, 3),
            "decode_tp_p2p_ms": round(self.decode_tp_p2p_ms, 3),
            "tp_p2p_share_pct": round(self.tp_p2p_share_pct, 2),
            "tags": list(self.tags),
        }


def _expected_active_weight_params(model: ModelProfile, batch_size: int) -> float:
    """Expected total model parameters read from HBM during one decode step of size ``batch_size``.

    For MoE models with ``E`` routed experts and ``top_k = K``, uniform i.i.d. routing without
    replacement activates ``E_act(B) = E * (1 - (1 - K / E)^B)`` unique routed experts per layer,
    while all non-routed parameters (attention, dense layers, shared experts, embeddings, LM head)
    are read once per step. Dense models read ``total_params`` every decode step.
    """
    b = max(1, int(batch_size))
    if model.num_experts > 0 and model.top_k_experts > 0:
        moe_params = float(model.moe_expert_params)
        if moe_params <= 0.0:
            # Derive routed MoE pool when preset/config omitted explicit moe_expert_params.
            moe_params = max(0.0, float(model.total_params) - float(model.active_trainable_params))
        moe_params = min(float(model.total_params), moe_params)
        non_routed = max(0.0, float(model.total_params) - moe_params)
        p_miss = max(0.0, 1.0 - float(model.top_k_experts) / float(model.num_experts))
        active_frac = 1.0 - (p_miss**b)
        return non_routed + moe_params * active_frac
    return float(model.total_params)


def plan_inference_configs(
    *,
    model: ModelProfile,
    hw: HardwareProfile,
    tp_sizes: Sequence[int] = (1, 2, 4, 8),
    weight_dtype_bytes: int = 2,
    kv_dtype_bytes: int = 2,
    batch_size: int = 64,
    seq_len: int = 4096,
    gpu_memory_utilization: float = 0.88,
    runtime_overhead_gib: float = 10.0,
    colocated_rl_actor_gib: float = 0.0,
) -> list[InferencePlanCandidate]:
    """Screen Stage 2 vLLM ``TP`` choices by weight/KV headroom, colocated wake_up margin, & decode P2P."""
    usable_hbm = hw.hbm_gib * gpu_memory_utilization
    results: list[InferencePlanCandidate] = []
    for tp in tp_sizes:
        if tp <= 0 or (tp > 1 and model.num_attention_heads % tp != 0):
            continue
        if model.moe_quant_bytes_per_param is not None and weight_dtype_bytes == 1:
            # Mixed MXFP8 (e.g. 1.03125 B/param on MoE experts) + BF16 dense/replicated/frozen-ViT.
            p_moe = min(float(model.total_params), max(0.0, float(model.moe_expert_params or 0.0)))
            p_dense = max(0.0, float(model.total_params) - p_moe)
            p_rep = min(p_dense, max(0.0, float(model.replicated_inference_params)))
            p_sharded_dense = max(0.0, p_dense - p_rep)
            p_vit = max(0.0, float(model.frozen_vision_params))
            weights_gib = (
                (p_moe * float(model.moe_quant_bytes_per_param) / float(tp))
                + (p_sharded_dense * 2.0 / float(tp))
                + (p_rep + p_vit) * 2.0
            ) / GIB
        elif model.replicated_inference_params > 0.0 or model.frozen_vision_params > 0.0:
            p_rep = min(float(model.total_params), max(0.0, float(model.replicated_inference_params)))
            p_sharded = max(0.0, float(model.total_params) - p_rep)
            p_vit = max(0.0, float(model.frozen_vision_params))
            weights_gib = (
                ((p_sharded / float(tp)) + p_rep + p_vit) * float(weight_dtype_bytes)
            ) / GIB
        else:
            weights_gib = (model.total_params * float(weight_dtype_bytes) / float(tp)) / GIB
        if model.frozen_sharded_engram_gib > 0.0:
            weights_gib += float(model.frozen_sharded_engram_gib) / float(tp)

        # Per-token KV cache bytes across all attention layers (MLA compressed vs GQA + optional paged conv state).
        attn_layers = int(model.attn_layers or model.num_layers)
        if model.kv_lora_rank is not None:
            # MLA replicates compressed latent KV across TP ranks: (kv_lora_rank + qk_rope_head_dim) * dtype
            kv_bytes_per_tok = (
                attn_layers * (model.kv_lora_rank + model.qk_rope_head_dim) * kv_dtype_bytes
            )
            kv_per_gpu_bytes = float(batch_size * seq_len) * float(kv_bytes_per_tok)
        else:
            n_kv = int(model.num_kv_heads or model.num_attention_heads)
            kv_heads_per_rank = max(1, (n_kv + tp - 1) // tp)
            full_kv_dim = int(model.global_head_dim or model.q_head_dim)
            full_kv_per_tok = attn_layers * 2 * kv_heads_per_rank * full_kv_dim * kv_dtype_bytes
            swa_kv_per_tok = (
                model.swa_layers * 2 * kv_heads_per_rank * model.q_head_dim * kv_dtype_bytes
            )
            swa_len = min(seq_len, int(model.sliding_window or seq_len))
            kv_per_gpu_bytes = float(batch_size) * (
                float(seq_len) * float(full_kv_per_tok) + float(swa_len) * float(swa_kv_per_tok)
            )
            if model.sconv_kernel_size > 0:
                # InklingConvState paged short-conv cache (BF16, padded to next power of 2 along packed channels).
                hidden_per_head = (model.hidden_size + kv_heads_per_rank - 1) // kv_heads_per_rank
                raw_d_packed = 2 * model.q_head_dim + 2 * hidden_per_head
                d_packed = 1 << (raw_d_packed - 1).bit_length()
                conv_per_seq_bytes = (
                    model.num_layers * kv_heads_per_rank * d_packed * model.sconv_kernel_size * 2
                )
                kv_per_gpu_bytes += float(batch_size) * float(conv_per_seq_bytes)
        kv_gib = kv_per_gpu_bytes / GIB
        kv_headroom = usable_hbm - runtime_overhead_gib - weights_gib - kv_gib

        # Colocated RL wake_up margin: vLLM maps usable_hbm + ~3.0 GiB TP NCCL/CUDA context,
        # while a colocated FSDP2+EP WorkerDict retains colocated_rl_actor_gib (~5.0-5.5 GiB on B200).
        vllm_nccl_gib = 3.0 if tp > 1 else 0.0
        colocated_wake_margin = hw.hbm_gib - (usable_hbm + vllm_nccl_gib + float(colocated_rl_actor_gib))

        # Decode step lower bound: exact expected active MoE/dense weights + KV HBM read vs TP P2P floor.
        eff_hbm_gbs = hw.hbm_bw_gbs * 0.80
        if model.moe_quant_bytes_per_param is not None and weight_dtype_bytes == 1:
            p_moe = min(float(model.total_params), max(0.0, float(model.moe_expert_params or 0.0)))
            p_dense = max(0.0, float(model.total_params) - p_moe)
            p_rep = min(p_dense, max(0.0, float(model.replicated_inference_params)))
            p_sharded_dense = max(0.0, p_dense - p_rep)
            if model.num_experts > 0 and model.top_k_experts > 0:
                p_miss = max(0.0, 1.0 - float(model.top_k_experts) / float(model.num_experts))
                active_frac = 1.0 - (p_miss ** max(1, int(batch_size)))
            else:
                active_frac = 1.0
            active_w_bytes = (
                (p_moe * active_frac * float(model.moe_quant_bytes_per_param) / float(tp))
                + ((p_sharded_dense / float(tp)) + p_rep) * 2.0
            )
        else:
            active_w_bytes = (
                _expected_active_weight_params(model, batch_size)
                * float(weight_dtype_bytes)
                / float(tp)
            )
        decode_weight_ms = ((active_w_bytes + kv_per_gpu_bytes) / (eff_hbm_gbs * GB)) * 1.0e3
        # 2x SymmP2P AllReduce per layer (attn O-proj + MLP/MoE down-proj) when tp > 1.
        decode_tp_p2p_ms = (
            (float(model.num_layers) * 2.0 * hw.tp_p2p_floor_us) / 1.0e3 if tp > 1 else 0.0
        )
        p2p_share = (
            100.0 * decode_tp_p2p_ms / max(decode_weight_ms + decode_tp_p2p_ms, 1.0e-9)
            if tp > 1
            else 0.0
        )

        tags: list[str] = []
        if weights_gib + runtime_overhead_gib > usable_hbm or kv_headroom < -0.15 * usable_hbm:
            status: Literal["FEASIBLE", "TIGHT", "INFEASIBLE"] = "INFEASIBLE"
            tags.append("WEIGHT-OR-KV-OOM")
        elif kv_headroom < 15.0:
            status = "TIGHT"
            tags.append("TIGHT-KV")
        else:
            status = "FEASIBLE"

        if colocated_rl_actor_gib > 0.0:
            if colocated_wake_margin < 6.0:
                status = "INFEASIBLE"
                tags.append("COLOCATED-WAKEUP-OOM")
            elif colocated_wake_margin < 12.0:
                if status == "FEASIBLE":
                    status = "TIGHT"
                tags.append("TIGHT-COLOCATED-WAKEUP")

        if p2p_share > 25.0:
            tags.append("TP-P2P-HEAVY")
        if not tags:
            tags.append("OK")

        results.append(
            InferencePlanCandidate(
                model_name=model.name,
                hw_name=hw.name,
                tp_size=tp,
                weight_dtype_bytes=weight_dtype_bytes,
                kv_dtype_bytes=kv_dtype_bytes,
                batch_size=batch_size,
                seq_len=seq_len,
                gpu_memory_utilization=gpu_memory_utilization,
                status=status,
                weights_gib_per_gpu=weights_gib,
                kv_cache_gib_per_gpu=kv_gib,
                kv_headroom_gib_per_gpu=kv_headroom,
                decode_weight_read_ms=decode_weight_ms,
                decode_tp_p2p_ms=decode_tp_p2p_ms,
                tp_p2p_share_pct=p2p_share,
                tags=tuple(tags),
                colocated_rl_actor_gib=float(colocated_rl_actor_gib),
                colocated_wake_margin_gib=colocated_wake_margin,
            )
        )
    return results


def format_inference_plan_markdown(candidates: Sequence[InferencePlanCandidate]) -> str:
    """Render Stage 2 standalone / colocated-RL vLLM TP screening table."""
    if not candidates:
        return "### Pre-Flight Inference Roofline Plan\n\nNo legal TP candidates."
    ref = candidates[0]
    colocated_note = (
        f", `colocated_rl={ref.colocated_rl_actor_gib:.1f} GiB`"
        if ref.colocated_rl_actor_gib > 0.0
        else ""
    )
    lines = [
        f"### Pre-Flight Inference Roofline Plan (`{ref.model_name}` on `{ref.hw_name}`, "
        f"`bs={ref.batch_size}`, `seq={ref.seq_len:,}`, `w={ref.weight_dtype_bytes}B`, "
        f"`kv={ref.kv_dtype_bytes}B`, `gmu={ref.gpu_memory_utilization:.2f}`{colocated_note})",
        "",
        "| TP | Status | Weights/GPU | KV Cache/GPU | KV Headroom | Wake Margin | Decode Read | TP P2P Floor | P2P Share | Tags |",
        "| ---: | :---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | --- |",
    ]
    for c in candidates:
        lines.append(
            f"| {c.tp_size} | {c.status} | {c.weights_gib_per_gpu:.1f} GiB | {c.kv_cache_gib_per_gpu:.1f} GiB "
            f"| {c.kv_headroom_gib_per_gpu:+.1f} GiB | {c.colocated_wake_margin_gib:+.1f} GiB "
            f"| {c.decode_weight_read_ms:.2f} ms | {c.decode_tp_p2p_ms:.2f} ms "
            f"| {c.tp_p2p_share_pct:.1f}% | `{','.join(c.tags)}` |"
        )
    return "\n".join(lines)


def _parse_int_csv(raw: str) -> list[int]:
    vals = [int(part.strip()) for part in raw.split(",") if part.strip()]
    if not vals:
        raise ValueError(f"Expected comma-separated positive integers, got {raw!r}")
    return vals


def _parse_mode_csv(raw: str) -> list[OffloadMode]:
    modes: list[OffloadMode] = []
    for part in raw.split(","):
        token = part.strip()
        if not token:
            continue
        if token not in OFFLOAD_MODES:
            raise ValueError(f"Unknown offload mode {token!r}; expected one of {OFFLOAD_MODES}")
        modes.append(token)  # type: ignore[arg-type]
    if not modes:
        raise ValueError(f"No offload modes specified in {raw!r}")
    return modes


def _build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Parameterized multi-model FSDP2 + CPU-offload training roofline predictor."
    )
    parser.add_argument(
        "--validate",
        action="store_true",
        help="Validate against the 5 measured 32xB200 744B GLM-5.3 RL points.",
    )
    parser.add_argument(
        "--model",
        default="glm5_744b",
        choices=sorted(MODEL_PRESETS.keys()),
        help="Built-in model preset (ignored if --config-json is provided).",
    )
    parser.add_argument(
        "--config-json",
        type=str,
        default=None,
        help="Path to a Hugging Face config.json to auto-build a ModelProfile.",
    )
    parser.add_argument(
        "--hw",
        default="b200_8gpu_node",
        choices=sorted(HARDWARE_PRESETS.keys()),
        help="Built-in hardware cluster node preset.",
    )
    parser.add_argument("--n-gpus", type=int, default=32, help="Total FSDP world size.")
    parser.add_argument("--t-gpu", type=int, default=275050, help="Total tokens per GPU per step.")
    parser.add_argument("--m-mini", type=int, default=2, help="Optimizer steps / PPO mini-batches.")
    parser.add_argument(
        "--t-mb-cap",
        type=int,
        default=69632,
        help="Max tokens per GPU per micro-batch (ppo_max_token_len_per_gpu).",
    )
    parser.add_argument("--seq-len", type=int, default=17191, help="Mean sequence length (tokens).")
    parser.add_argument(
        "--offload-mode",
        default="fsdp_offload_stock",
        choices=list(OFFLOAD_MODES),
        help="Offload regime for single-point prediction.",
    )
    parser.add_argument(
        "--grad-dtype-bytes",
        type=int,
        default=4,
        choices=[2, 4],
        help="Gradient reduce/storage dtype bytes (2=BF16, 4=FP32).",
    )
    parser.add_argument(
        "--master-dtype-bytes",
        type=int,
        default=4,
        choices=[2, 4],
        help="Master parameter dtype bytes (2=BF16, 4=FP32).",
    )
    parser.add_argument(
        "--first-step",
        action="store_true",
        help="Include step-1 lazy CPU AdamW m/v page-fault overhead.",
    )
    parser.add_argument(
        "--sweep",
        action="store_true",
        help="Sweep across offload modes (and optional --sweep-n-gpus / --sweep-t-mb-caps).",
    )
    parser.add_argument(
        "--sweep-modes",
        type=str,
        default=",".join(OFFLOAD_MODES),
        help="Comma-separated offload modes for --sweep.",
    )
    parser.add_argument(
        "--sweep-n-gpus",
        type=str,
        default=None,
        help="Optional comma-separated GPU counts for --sweep (defaults to --n-gpus).",
    )
    parser.add_argument(
        "--sweep-t-mb-caps",
        type=str,
        default=None,
        help="Optional comma-separated t_mb_cap values for --sweep (defaults to --t-mb-cap).",
    )
    parser.add_argument(
        "--scale-t-gpu-with-gpus",
        action="store_true",
        help="Keep global batch tokens fixed when sweeping --sweep-n-gpus (scales t_gpu inversely).",
    )
    # Multi-dimensional pre-flight planner (--plan / --plan-inference) & Stage 3A calibration bridge.
    parser.add_argument(
        "--plan",
        action="store_true",
        help="Run 2-tier pre-flight FSDP x EP x TP x CP + offload + t_mb_cap knee screening.",
    )
    parser.add_argument(
        "--plan-fsdp-sizes",
        type=str,
        default=None,
        help="Optional comma-separated FSDP sizes for --plan (defaults to powers of 2 up to --n-gpus).",
    )
    parser.add_argument(
        "--plan-ep-sizes",
        type=str,
        default=None,
        help="Optional comma-separated EP sizes for --plan.",
    )
    parser.add_argument(
        "--plan-tp-sizes",
        type=str,
        default="1",
        help="Comma-separated TP sizes for --plan (default: 1).",
    )
    parser.add_argument(
        "--plan-cp-sizes",
        type=str,
        default="1",
        help="Comma-separated CP sizes for --plan (default: 1).",
    )
    parser.add_argument(
        "--plan-modes",
        type=str,
        default=",".join(ACTIVE_PLANNING_OFFLOAD_MODES),
        help="Comma-separated offload modes for --plan (defaults to the active modes).",
    )
    parser.add_argument(
        "--plan-t-mb-caps",
        type=str,
        default=None,
        help="Optional comma-separated t_mb_cap values for --plan (defaults to --t-mb-cap).",
    )
    parser.add_argument(
        "--calibrate-from-sft-json",
        type=str,
        default=None,
        help="Optional Stage 3A bench_veomni_train_standalone.py JSON to calibrate eff_gpu_mfu_floor & HBM slope.",
    )
    parser.add_argument(
        "--shallow-layers",
        type=int,
        default=None,
        help="Layer count of the Stage 3A shallow model (with --calibrate-from-sft-json or --shallow-mfu-pct).",
    )
    parser.add_argument(
        "--shallow-mfu-pct",
        type=float,
        default=None,
        help="Optional Stage 3A measured 6N MFU %% to calibrate full-model Roofline.",
    )
    parser.add_argument(
        "--plan-inference",
        action="store_true",
        help="Run Stage 2 standalone vLLM TP memory-headroom and decode P2P pre-flight screening.",
    )
    parser.add_argument(
        "--infer-tp-sizes",
        type=str,
        default="1,2,4,8",
        help="Comma-separated TP sizes for --plan-inference.",
    )
    parser.add_argument(
        "--infer-batch-size",
        type=int,
        default=64,
        help="Target decode batch size for --plan-inference.",
    )
    parser.add_argument(
        "--infer-weight-bytes",
        type=int,
        default=None,
        choices=[1, 2],
        help="Weight dtype bytes for --plan-inference (1=FP8/MXFP8, 2=BF16; default: auto from config quantization or 2).",
    )
    parser.add_argument(
        "--infer-kv-bytes",
        type=int,
        default=2,
        choices=[1, 2],
        help="KV cache dtype bytes for --plan-inference (1=FP8, 2=BF16).",
    )
    parser.add_argument(
        "--infer-gmu",
        type=float,
        default=0.88,
        help="vLLM gpu_memory_utilization target for --plan-inference.",
    )
    parser.add_argument(
        "--infer-colocated-rl-gib",
        type=float,
        default=0.0,
        help="Persistent HBM (GiB/GPU) held by a colocated RL actor (e.g. 5.5 for FSDP2+EP NCCL); flags tight/OOM wake_up margins.",
    )
    parser.add_argument(
        "--json",
        action="store_true",
        help="Emit machine-readable JSON output.",
    )
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    parser = _build_parser()
    args = parser.parse_args(argv)

    hw = HARDWARE_PRESETS[args.hw]
    if args.config_json is not None:
        model = ModelProfile.from_config_json(args.config_json)
    else:
        model = MODEL_PRESETS[args.model]

    cal_info: dict[str, Any] | None = None
    if args.calibrate_from_sft_json is not None:
        model, hw, cal_info = calibrate_from_shallow_sft_json(
            args.calibrate_from_sft_json,
            full_model=model,
            hw=hw,
            shallow_layers=args.shallow_layers,
        )
    elif args.shallow_mfu_pct is not None:
        model, hw, cal_info = calibrate_from_shallow_sft(
            full_model=model,
            hw=hw,
            shallow_layers=args.shallow_layers or model.num_layers,
            shallow_mfu_pct=args.shallow_mfu_pct,
        )

    if args.validate:
        report = run_validation()
        if args.json:
            print(json.dumps(report, indent=2))
        else:
            print(format_validation_table(report))
        return 0 if report["summary"]["passed"] else 1

    if args.plan_inference:
        eff_infer_weight_bytes = (
            args.infer_weight_bytes
            if args.infer_weight_bytes is not None
            else (1 if model.moe_quant_bytes_per_param is not None else 2)
        )
        infer_cands = plan_inference_configs(
            model=model,
            hw=hw,
            tp_sizes=_parse_int_csv(args.infer_tp_sizes),
            weight_dtype_bytes=eff_infer_weight_bytes,
            kv_dtype_bytes=args.infer_kv_bytes,
            batch_size=args.infer_batch_size,
            seq_len=args.seq_len,
            gpu_memory_utilization=args.infer_gmu,
            colocated_rl_actor_gib=args.infer_colocated_rl_gib,
        )
        if args.json:
            print(
                json.dumps(
                    {
                        "model": model.name,
                        "hardware": hw.name,
                        "candidates": [c.to_dict() for c in infer_cands],
                    },
                    indent=2,
                )
            )
        else:
            print(format_inference_plan_markdown(infer_cands))
        return 0

    if args.plan:
        plan = plan_training_configs(
            model=model,
            hw=hw,
            n_gpus=args.n_gpus,
            t_gpu=args.t_gpu,
            m_mini=args.m_mini,
            seq_len=args.seq_len,
            t_mb_caps=_parse_int_csv(args.plan_t_mb_caps) if args.plan_t_mb_caps else [args.t_mb_cap],
            fsdp_sizes=_parse_int_csv(args.plan_fsdp_sizes) if args.plan_fsdp_sizes else None,
            ep_sizes=_parse_int_csv(args.plan_ep_sizes) if args.plan_ep_sizes else None,
            tp_sizes=_parse_int_csv(args.plan_tp_sizes),
            cp_sizes=_parse_int_csv(args.plan_cp_sizes),
            offload_modes=_parse_mode_csv(args.plan_modes),
            grad_dtype_bytes=args.grad_dtype_bytes,
            master_dtype_bytes=args.master_dtype_bytes,
            first_step=args.first_step,
        )
        if args.json:
            print(
                json.dumps(
                    {
                        "model": plan["model"],
                        "hardware": plan["hardware"],
                        "calibration": cal_info,
                        "feasible_or_tight": [c.to_dict() for c in plan["feasible_or_tight"]],
                        "infeasible": [c.to_dict() for c in plan["infeasible"]],
                        "skipped_illegal_count": plan["skipped_illegal_count"],
                    },
                    indent=2,
                )
            )
        else:
            if cal_info is not None:
                print(
                    f"Calibrated from Stage 3A shallow SFT ({cal_info['shallow_layers']}L -> "
                    f"{cal_info['full_layers']}L): eff_gpu_mfu_floor={cal_info['calibrated_eff_gpu_mfu_floor']:.4f}, "
                    f"hbm_gib_per_1k_tok={cal_info['calibrated_hbm_gib_per_1k_tok']:.4f}\n"
                )
            print(format_training_plan_markdown(plan))
        return 0

    if args.sweep:
        n_gpus_list = _parse_int_csv(args.sweep_n_gpus) if args.sweep_n_gpus else [args.n_gpus]
        t_mb_caps = _parse_int_csv(args.sweep_t_mb_caps) if args.sweep_t_mb_caps else [args.t_mb_cap]
        modes = _parse_mode_csv(args.sweep_modes)
        preds = sweep_configs(
            model=model,
            hw=hw,
            n_gpus_list=n_gpus_list,
            t_gpu=args.t_gpu,
            m_mini=args.m_mini,
            t_mb_caps=t_mb_caps,
            seq_len=args.seq_len,
            offload_modes=modes,
            grad_dtype_bytes=args.grad_dtype_bytes,
            master_dtype_bytes=args.master_dtype_bytes,
            first_step=args.first_step,
            scale_t_gpu_with_gpus=args.scale_t_gpu_with_gpus,
            base_n_gpus=args.n_gpus,
        )
        recs = generate_recommendations(preds)
        if args.json:
            print(
                json.dumps(
                    {
                        "model": model.name,
                        "hardware": hw.name,
                        "predictions": [p.to_dict() for p in preds],
                        "recommendations": recs,
                    },
                    indent=2,
                )
            )
        else:
            print(format_sweep_markdown(preds))
        return 0

    pred = predict_sft_step(
        model=model,
        hw=hw,
        n_gpus=args.n_gpus,
        t_gpu=args.t_gpu,
        m_mini=args.m_mini,
        t_mb_cap=args.t_mb_cap,
        seq_len=args.seq_len,
        offload_mode=args.offload_mode,
        grad_dtype_bytes=args.grad_dtype_bytes,
        master_dtype_bytes=args.master_dtype_bytes,
        first_step=args.first_step,
    )
    if args.json:
        print(json.dumps(pred.to_dict(), indent=2))
    else:
        print(format_prediction_markdown(pred))
    return 0


if __name__ == "__main__":
    sys.exit(main())
