# Copyright (c) 2026 ByteDance Ltd. and/or its affiliates
# SPDX-License-Identifier: MIT

"""Frozen geometry and arithmetic specification for DeepSeek-V4.1-Flash.

Pure-stdlib module (Layer 1 leaf) so ``kernels/deepseek_v41/*`` and all four
upstream integration layers (``transformers``, ``vllm``, ``veomni``, ``verl``)
can resolve DeepSeek-V4.1-Flash geometry and frozen ``0-ULP`` constants with
zero circular imports and zero runtime framework dependencies.
"""

from __future__ import annotations

from collections.abc import Iterable
from dataclasses import dataclass
import math
import re
from typing import Any

DEEPSEEK_V41_FAMILY_MODEL_TYPES: frozenset[str] = frozenset(
    {
        "deepseek_v41",
        "deepseek_v41_llm",
        "deepseek_v41_text",
        "deepseek_v41_vision",
    }
)
DEEPSEEK_V41_FAMILY_ARCHITECTURES: frozenset[str] = frozenset(
    {
        "DeepseekV41ForConditionalGeneration",
        "DeepseekV41ForCausalLM",
        "DeepseekV41Llm",
    }
)

# ---------------------------------------------------------------------------
# Frozen 0-ULP CSA2 Sparse MQA & Grouped Output Projection constants
# ---------------------------------------------------------------------------

DSV41_MQA_NUM_HEADS: int = 64
DSV41_MQA_NUM_KV_HEADS: int = 1
DSV41_MQA_HEAD_DIM: int = 512
DSV41_MQA_ROPE_HEAD_DIM: int = 64
DSV41_MQA_NOPE_HEAD_DIM: int = DSV41_MQA_HEAD_DIM - DSV41_MQA_ROPE_HEAD_DIM
DSV41_MQA_SLIDING_WINDOW: int = 128
DSV41_MQA_INDEX_TOPK: int = 512
DSV41_MQA_DEFAULT_TOPK: int = DSV41_MQA_SLIDING_WINDOW + DSV41_MQA_INDEX_TOPK  # 640
DSV41_MQA_BLOCK_K: int = 64
DSV41_MQA_REGION_SIZE: int = 128  # 2 x BK=64: 1 region for SWA (128), 5 exact regions for CSA2 (640)
DSV41_MQA_SOFTMAX_SCALE: float = DSV41_MQA_HEAD_DIM**-0.5

DSV41_O_GROUPS: int = 8
DSV41_O_LORA_RANK: int = 1024
DSV41_O_IN_FEATURES_PER_GROUP: int = (
    DSV41_MQA_NUM_HEADS * DSV41_MQA_HEAD_DIM // DSV41_O_GROUPS
)  # 4096

DSV41_BACKBONE_COMPRESS_RATIOS: tuple[int, ...] = (0, 0) + (2,) * 18 + (1,) * 20
DSV41_KV_SOURCE_LAYER_IDS: tuple[int, ...] = (2, 8, 14, 20)
DSV41_INDEX_SOURCE_LAYER_IDS: tuple[int, ...] = (2, 8, 14, 20, 24, 28, 32, 36)
DSV41_ENGRAM_LAYER_IDS: tuple[int, ...] = (1, 14)
DSV41_ENGRAM_NUM_EMBEDDINGS: tuple[int, ...] = (384006168, 384016682)
DSV41_DSPARK_TARGET_LAYER_IDS: tuple[int, ...] = (37, 38, 39)


@dataclass(frozen=True)
class DeepseekV41ModelSpec:
    """Complete frozen geometry and arithmetic contract for DeepSeek-V4.1-Flash-1214."""

    # Identity
    slug: str = "deepseek_v41_flash"
    display_name: str = "DeepSeek-V4.1-Flash-1214"

    # Backbone dimensions
    vocab_size: int = 129280
    hidden_size: int = 5120
    moe_intermediate_size: int = 2304
    num_hidden_layers: int = 40
    num_attention_heads: int = 64
    num_key_value_heads: int = 1
    head_dim: int = 512
    qk_rope_head_dim: int = 64
    q_lora_rank: int = 1280
    o_lora_rank: int = 1024
    o_groups: int = 8
    swiglu_limit: float = 10.0
    rms_norm_eps: float = 1e-20

    # CSA2 sparse attention & two-level indexer schedule
    sliding_window: int = 128
    compress_ratios: tuple[int, ...] = DSV41_BACKBONE_COMPRESS_RATIOS
    kv_source_layer_ids: tuple[int, ...] = DSV41_KV_SOURCE_LAYER_IDS
    index_source_layer_ids: tuple[int, ...] = DSV41_INDEX_SOURCE_LAYER_IDS
    index_n_heads: int = 32
    index_head_dim: int = 128
    index_topk: int = 512
    candidate_source_layer_id: int = 20
    candidate_topk_blocks: int = 2048
    candidate_block_size: int = 8

    # Dual interleaved RoPE (SWA base theta vs compressed YaRN theta)
    rope_theta: float = 10000.0
    compress_rope_theta: float = 160000.0
    original_seq_len: int = 65536
    rope_factor: float = 16.0
    beta_fast: float = 32.0
    beta_slow: float = 1.0

    # MoE routing & experts
    n_routed_experts: int = 384
    n_shared_experts: int = 1
    num_experts_per_tok: int = 6
    routed_scaling_factor: float = 1.5
    scoring_func: str = "sqrtsoftplus"
    topk_method: str = "noaux_tc"
    norm_topk_prob: bool = True
    gate_temp: float = 1.0

    # Manifold-constrained Hyper-Connections (mHC)
    hc_mult: int = 4
    hc_sinkhorn_iters: int = 20
    hc_eps: float = 1e-6

    # Engram n-gram hash tables
    engram_layer_ids: tuple[int, ...] = DSV41_ENGRAM_LAYER_IDS
    engram_num_embeddings: tuple[int, ...] = DSV41_ENGRAM_NUM_EMBEDDINGS
    engram_max_ngram_size: int = 4
    engram_vocab_size: int = 16000000
    engram_n_heads: int = 8
    engram_head_dim: int = 256
    engram_compressed_vocab_size: int = 99092
    engram_pad_id: int = 2

    # Frozen 32L 2D-RoPE ViT + trainable Aligner
    vision_layers: int = 32
    vision_dim: int = 1024
    vision_heads: int = 16
    vision_inter: int = 2816
    patch_size: int = 14
    downsample_ratio: int = 3
    vision_rope_theta: float = 10000.0
    vision_max_n_token: int = 1024
    vision_min_pixels: int = 295936
    image_token_id: int = 129264

    # DSpark MTP draft metadata (excluded from backbone forward/training)
    num_nextn_predict_layers: int = 3
    dspark_block_size: int = 5
    dspark_noise_token_id: int = 128799
    dspark_target_layer_ids: tuple[int, ...] = DSV41_DSPARK_TARGET_LAYER_IDS
    dspark_markov_rank: int = 256
    dspark_n_routed_experts: int = 128
    dspark_n_activated_experts: int = 3

    # Frozen 0-ULP kernel schedule constants
    mqa_block_k: int = DSV41_MQA_BLOCK_K
    mqa_region_size: int = DSV41_MQA_REGION_SIZE
    default_rollout_tp: int = 8
    default_rollout_ep: int = 8

    def __post_init__(self) -> None:
        if self.num_hidden_layers <= 0:
            raise ValueError(f"num_hidden_layers must be positive, got {self.num_hidden_layers}")
        if len(self.compress_ratios) != self.num_hidden_layers:
            raise ValueError(
                f"compress_ratios length ({len(self.compress_ratios)}) must equal "
                f"num_hidden_layers ({self.num_hidden_layers})"
            )
        if self.num_attention_heads <= 0 or self.num_key_value_heads != 1:
            raise ValueError(
                f"CSA2 Sparse MQA requires num_attention_heads > 0 and num_key_value_heads == 1, "
                f"got ({self.num_attention_heads}, {self.num_key_value_heads})"
            )
        if self.num_attention_heads % self.o_groups != 0:
            raise ValueError(
                f"num_attention_heads={self.num_attention_heads} must be divisible by "
                f"o_groups={self.o_groups}"
            )
        if self.head_dim <= self.qk_rope_head_dim:
            raise ValueError(
                f"head_dim={self.head_dim} must exceed qk_rope_head_dim={self.qk_rope_head_dim}"
            )
        if self.mqa_region_size <= 0 or self.mqa_region_size % self.mqa_block_k != 0:
            raise ValueError(
                f"mqa_region_size={self.mqa_region_size} must be a positive multiple of "
                f"mqa_block_k={self.mqa_block_k}"
            )
        if self.sliding_window <= 0 or self.sliding_window % self.mqa_block_k != 0:
            raise ValueError(
                f"sliding_window={self.sliding_window} must be a positive multiple of "
                f"mqa_block_k={self.mqa_block_k}"
            )
        if len(self.engram_layer_ids) != len(self.engram_num_embeddings):
            raise ValueError(
                "engram_layer_ids and engram_num_embeddings must have matching lengths"
            )

    @property
    def qk_nope_head_dim(self) -> int:
        return self.head_dim - self.qk_rope_head_dim

    @property
    def softmax_scale(self) -> float:
        return float(self.head_dim**-0.5)

    @property
    def inv_softmax_scale(self) -> float:
        return float(math.sqrt(self.head_dim))

    @property
    def index_softmax_scale(self) -> float:
        return float((self.index_head_dim**-0.5) * (self.index_n_heads**-0.5))

    @property
    def o_in_features_per_group(self) -> int:
        return (self.num_attention_heads * self.head_dim) // self.o_groups

    @property
    def o_out_features(self) -> int:
        return self.o_groups * self.o_lora_rank

    @property
    def csa2_max_selected(self) -> int:
        return self.sliding_window + self.index_topk

    @property
    def hc_dim(self) -> int:
        return self.hc_mult * self.hidden_size

    @property
    def hc_mix_dim(self) -> int:
        return (2 + self.hc_mult) * self.hc_mult

    @property
    def engram_n_hash_cols(self) -> int:
        return (self.engram_max_ngram_size - 1) * self.engram_n_heads

    @property
    def vision_head_dim(self) -> int:
        return self.vision_dim // self.vision_heads

    @property
    def vision_aligner_in_dim(self) -> int:
        return self.vision_dim * self.downsample_ratio * self.downsample_ratio

    @property
    def compress_ratios_with_mtp(self) -> tuple[int, ...]:
        return self.compress_ratios + (0,) * self.num_nextn_predict_layers

    def compress_ratio_for_layer(self, layer_idx: int) -> int:
        idx = int(layer_idx)
        if 0 <= idx < self.num_hidden_layers:
            return self.compress_ratios[idx]
        if self.num_hidden_layers <= idx < self.num_hidden_layers + self.num_nextn_predict_layers:
            return 0
        raise IndexError(f"layer_idx={idx} out of range for {self.num_hidden_layers} backbone layers")

    def is_kv_source(self, layer_idx: int) -> bool:
        return int(layer_idx) in self.kv_source_layer_ids

    def is_index_source(self, layer_idx: int) -> bool:
        return int(layer_idx) in self.index_source_layer_ids

    def is_candidate_source(self, layer_idx: int) -> bool:
        return int(layer_idx) == self.candidate_source_layer_id

    def uses_candidates(self, layer_idx: int) -> bool:
        return 0 <= self.candidate_source_layer_id < int(layer_idx) < self.num_hidden_layers

    def is_engram_layer(self, layer_idx: int) -> bool:
        return int(layer_idx) in self.engram_layer_ids

    def local_heads(self, tp_size: int) -> int:
        if tp_size <= 0 or self.num_attention_heads % tp_size != 0:
            raise ValueError(
                f"num_attention_heads={self.num_attention_heads} not divisible by tp_size={tp_size}"
            )
        return self.num_attention_heads // tp_size

    def local_o_groups(self, tp_size: int) -> int:
        if tp_size <= 0 or self.o_groups % tp_size != 0:
            raise ValueError(f"o_groups={self.o_groups} not divisible by tp_size={tp_size}")
        return self.o_groups // tp_size


DEEPSEEK_V41_FLASH_SPEC = DeepseekV41ModelSpec()

ALL_DEEPSEEK_V41_SPECS: tuple[DeepseekV41ModelSpec, ...] = (DEEPSEEK_V41_FLASH_SPEC,)
DEEPSEEK_V41_SPECS_BY_SLUG: dict[str, DeepseekV41ModelSpec] = {
    spec.slug: spec for spec in ALL_DEEPSEEK_V41_SPECS
}


def _extract_cfg(value: Any) -> Any:
    return getattr(value, "config", value)


def _extract_text_cfg(value: Any) -> Any:
    cfg = _extract_cfg(value)
    if isinstance(cfg, dict):
        return cfg.get("text_config", cfg)
    return getattr(cfg, "text_config", cfg)


def _get_field(obj: Any, name: str, default: Any = None) -> Any:
    if isinstance(obj, dict):
        return obj.get(name, default)
    return getattr(obj, name, default)


def is_deepseek_v41_config(value: Any) -> bool:
    """Return True when ``value`` (or ``value.config``) belongs to DeepSeek-V4.1."""
    cfg = _extract_cfg(value)
    if cfg is None:
        return False
    model_type = _get_field(cfg, "model_type")
    if model_type in DEEPSEEK_V41_FAMILY_MODEL_TYPES:
        return True
    text_cfg = _extract_text_cfg(cfg)
    if text_cfg is not None and _get_field(text_cfg, "model_type") in DEEPSEEK_V41_FAMILY_MODEL_TYPES:
        return True
    archs = _get_field(cfg, "architectures") or ()
    return any(arch in DEEPSEEK_V41_FAMILY_ARCHITECTURES for arch in archs)


def resolve_deepseek_v41_spec(value: Any) -> DeepseekV41ModelSpec:
    """Resolve a :class:`DeepseekV41ModelSpec` from a model, config, or dict (fail-closed)."""
    if isinstance(value, DeepseekV41ModelSpec):
        return value
    cfg = _extract_cfg(value)
    if not is_deepseek_v41_config(cfg):
        raise ValueError(
            f"Config is not a DeepSeek-V4.1 config (model_type={_get_field(cfg, 'model_type')!r})"
        )
    text_cfg = _extract_text_cfg(cfg)
    hidden_size = _get_field(text_cfg, "hidden_size", _get_field(text_cfg, "dim"))
    if hidden_size is None:
        raise ValueError("DeepSeek-V4.1 config is missing hidden_size / dim")
    if int(hidden_size) != DEEPSEEK_V41_FLASH_SPEC.hidden_size:
        raise ValueError(f"Unsupported DeepSeek-V4.1 geometry: hidden_size={int(hidden_size)}")
    head_dim = _get_field(text_cfg, "head_dim")
    if head_dim is not None and int(head_dim) != DEEPSEEK_V41_FLASH_SPEC.head_dim:
        raise ValueError(f"Unsupported DeepSeek-V4.1 head_dim={int(head_dim)} (expected {DEEPSEEK_V41_FLASH_SPEC.head_dim})")
    n_kv = _get_field(text_cfg, "num_key_value_heads")
    if n_kv is not None and int(n_kv) != DEEPSEEK_V41_FLASH_SPEC.num_key_value_heads:
        raise ValueError(f"Unsupported DeepSeek-V4.1 num_key_value_heads={int(n_kv)} (expected 1)")
    o_groups = _get_field(text_cfg, "o_groups")
    if o_groups is not None and int(o_groups) != DEEPSEEK_V41_FLASH_SPEC.o_groups:
        raise ValueError(f"Unsupported DeepSeek-V4.1 o_groups={int(o_groups)} (expected {DEEPSEEK_V41_FLASH_SPEC.o_groups})")
    return DEEPSEEK_V41_FLASH_SPEC


_DSV41_UNCONVERTED_EXPERT_KEY_RE = re.compile(
    r"^(?:model\.)?layers\.(\d+)\.(?:ffn|mlp)\.experts\.(\d+)\."
    r"(w1|w2|w3|gate_proj|up_proj|down_proj)\.(weight|scale|weight_scale_inv)$"
)
_DSV41_ENGRAM_EMBED_KEY_RE = re.compile(
    r"^(?:model\.)?layers\.(\d+)\.engram\.embed\.(weight|scale)$"
)


def find_unconverted_deepseek_v41_checkpoint_keys(keys: Iterable[str]) -> list[str]:
    """Return checkpoint tensor names requiring official-DeepSeek-V4.1 -> HF conversion.

    Flags per-expert split MoE weights (``w1/w2/w3`` or ``gate_proj/up_proj/down_proj``),
    flat release keys missing the ``model.`` prefix (``embed.weight``, ``head.weight``,
    ``norm.weight``, ``layers.*``, ``vision.*``, ``aligner.*``, ``image_*``), ``.mlp.``
    layer naming, and non-Engram quantized ``.scale`` / ``.weight_scale_inv`` companions.
    """
    unconverted: list[str] = []
    for raw_k in keys:
        k = str(raw_k)
        if (
            _DSV41_UNCONVERTED_EXPERT_KEY_RE.match(k) is not None
            or k in (
                "head.weight",
                "embed.weight",
                "embed_tokens.weight",
                "norm.weight",
                "image_start",
                "image_newline",
                "image_end",
            )
            or k.startswith(("layers.", "vision.", "aligner."))
            or (".mlp." in k and "layers." in k)
            or (
                (k.endswith(".scale") or k.endswith(".weight_scale_inv"))
                and _DSV41_ENGRAM_EMBED_KEY_RE.match(k) is None
            )
        ):
            unconverted.append(k)
    return unconverted


__all__ = [
    "ALL_DEEPSEEK_V41_SPECS",
    "DEEPSEEK_V41_FAMILY_ARCHITECTURES",
    "DEEPSEEK_V41_FAMILY_MODEL_TYPES",
    "DEEPSEEK_V41_FLASH_SPEC",
    "DEEPSEEK_V41_SPECS_BY_SLUG",
    "DSV41_BACKBONE_COMPRESS_RATIOS",
    "DSV41_DSPARK_TARGET_LAYER_IDS",
    "DSV41_ENGRAM_LAYER_IDS",
    "DSV41_ENGRAM_NUM_EMBEDDINGS",
    "DSV41_INDEX_SOURCE_LAYER_IDS",
    "DSV41_KV_SOURCE_LAYER_IDS",
    "DSV41_MQA_BLOCK_K",
    "DSV41_MQA_DEFAULT_TOPK",
    "DSV41_MQA_HEAD_DIM",
    "DSV41_MQA_INDEX_TOPK",
    "DSV41_MQA_NOPE_HEAD_DIM",
    "DSV41_MQA_NUM_HEADS",
    "DSV41_MQA_NUM_KV_HEADS",
    "DSV41_MQA_REGION_SIZE",
    "DSV41_MQA_ROPE_HEAD_DIM",
    "DSV41_MQA_SLIDING_WINDOW",
    "DSV41_MQA_SOFTMAX_SCALE",
    "DSV41_O_GROUPS",
    "DSV41_O_IN_FEATURES_PER_GROUP",
    "DSV41_O_LORA_RANK",
    "DeepseekV41ModelSpec",
    "find_unconverted_deepseek_v41_checkpoint_keys",
    "is_deepseek_v41_config",
    "resolve_deepseek_v41_spec",
]
