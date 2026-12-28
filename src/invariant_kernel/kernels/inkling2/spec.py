# Copyright (c) 2026 ByteDance Ltd. and/or its affiliates
# SPDX-License-Identifier: MIT

"""Frozen geometry and arithmetic specification for the Inkling-2 model family.

Pure-stdlib module (Layer 1 leaf) so ``kernels/inkling2/*`` and all four upstream
integration layers (``transformers``, ``vllm``, ``veomni``, ``verl``) can resolve
Inkling-2 geometry and frozen ``0-ULP`` constants with zero circular imports and
zero runtime framework dependencies.
"""

from __future__ import annotations

from dataclasses import dataclass
import math
from typing import Any

INKLING2_FAMILY_MODEL_TYPES: frozenset[str] = frozenset(
    {"inkling2", "inkling2_text", "inkling2_vision"}
)
INKLING2_FAMILY_TEXT_MODEL_TYPES: frozenset[str] = frozenset({"inkling2_text"})
INKLING2_FAMILY_VISION_MODEL_TYPES: frozenset[str] = frozenset({"inkling2_vision"})
INKLING2_FAMILY_ARCHITECTURES: frozenset[str] = frozenset(
    {
        "Inkling2ForConditionalGeneration",
        "Inkling2ForCausalLM",
    }
)

# ---------------------------------------------------------------------------
# Frozen 0-ULP arithmetic and schedule constants (Inkling-2-Small)
# ---------------------------------------------------------------------------

# Text attention geometry & fixed-region P == D == F schedule
R_GLOBAL: int = 512
R_SWA: int = 256
KV_TILE: int = 64
D: int = 128
GQA: int = 6
D_REL: int = 16
REL_EXTENT: int = 1024
W_SWA: int = 1024

SOFTMAX_SCALE: float = 128.0**-0.5  # 0.08838834764831845 (IEEE754 FP32 0x3DB504F3)
INV_SOFTMAX_SCALE: float = 128.0**0.5  # 11.313708498984761
LOG2_E: float = 1.4426950408889634
LN2: float = 0.6931471805599453
LAZY_RESCALE_LOG2: float = -8.0

# Q/K/V/R prologue norms, L2 clipping, and full-layer position log scaling
C_QK: float = 22.627416997969522  # 16 * sqrt(2) == sqrt(512)
C_REL: float = 8.0
CLIP_EPS: float = 1.0e-6
RMS_NORM_EPS: float = 1.0e-6
LOG_SCALING_N_FLOOR: int = 8192
LOG_SCALING_ALPHA: float = 0.1

# Static & dynamic k=4 ShortConv
SCONV_KERNEL_SIZE: int = 4
SCONV_STATIC_SCALE: float = 5.0**-0.5  # 0.4472135954999579
SCONV_DYNAMIC_SCALE: float = 1.0 / 3.0  # 1 / sqrt(2 * 4 + 1)

# Block Attention Residuals
N_LAYERS_PER_ATTN_RES_BLOCK: int = 6
ATTN_RES_NORMALIZE_VALUES: bool = True

# MoE & Output Head
MLP_GATE_SOFTCAP: float = 4.0
MLP_UP_SOFTCAP: float = 25.0
ROUTE_SCALE: float = 8.0
FINAL_LOGIT_SOFTCAP: float = 30.0
UNPADDED_VOCAB_SIZE: int = 200058
VOCAB_SIZE: int = 201024
MXFP8_BLOCK_SIZE: tuple[int, int] = (1, 32)
MXFP8_SCALE_FMT: str = "ue8m0"


@dataclass(frozen=True)
class Inkling2AttentionGeometry:
    """Frozen Inkling-2 hybrid local-SWA / global-full text attention geometry."""

    num_query_heads: int = 48
    num_kv_heads: int = 8
    head_dim: int = D
    d_rel: int = D_REL
    rel_extent: int = REL_EXTENT
    sliding_window_size: int = W_SWA
    region_global: int = R_GLOBAL
    region_swa: int = R_SWA
    kv_tile: int = KV_TILE
    qk_l2_clip_threshold: float = C_QK
    rel_l2_clip_threshold: float = C_REL
    clip_eps: float = CLIP_EPS
    rms_norm_eps: float = RMS_NORM_EPS
    log_scaling_n_floor: int = LOG_SCALING_N_FLOOR
    log_scaling_alpha: float = LOG_SCALING_ALPHA
    use_value_norm_no_gamma: bool = True
    n_layers_per_full: int = N_LAYERS_PER_ATTN_RES_BLOCK

    def __post_init__(self) -> None:
        if self.num_query_heads <= 0 or self.num_kv_heads <= 0:
            raise ValueError("Attention head counts must be positive")
        if self.num_query_heads % self.num_kv_heads != 0:
            raise ValueError(
                f"num_query_heads={self.num_query_heads} must be divisible by "
                f"num_kv_heads={self.num_kv_heads}"
            )
        if self.region_global % self.kv_tile != 0 or self.region_swa % self.kv_tile != 0:
            raise ValueError("region_global and region_swa must be multiples of kv_tile")

    @property
    def group_size(self) -> int:
        return self.num_query_heads // self.num_kv_heads

    @property
    def softmax_scale(self) -> float:
        return float(self.head_dim**-0.5)

    @property
    def inv_softmax_scale(self) -> float:
        return float(math.sqrt(self.head_dim))

    @property
    def q_width(self) -> int:
        return self.num_query_heads * self.head_dim

    @property
    def kv_width(self) -> int:
        return self.num_kv_heads * self.head_dim

    @property
    def r_width(self) -> int:
        return self.num_query_heads * self.d_rel

    def is_full_layer(self, layer_idx: int) -> bool:
        return (int(layer_idx) % self.n_layers_per_full) == (self.n_layers_per_full - 1)

    def is_local_layer(self, layer_idx: int) -> bool:
        return not self.is_full_layer(layer_idx)

    def region_size_for_layer(self, layer_idx: int) -> int:
        return self.region_global if self.is_full_layer(layer_idx) else self.region_swa

    def sliding_window_for_layer(self, layer_idx: int) -> int | None:
        return None if self.is_full_layer(layer_idx) else self.sliding_window_size

    def local_heads(self, tp_size: int) -> tuple[int, int]:
        if tp_size <= 0 or self.num_query_heads % tp_size != 0 or self.num_kv_heads % tp_size != 0:
            raise ValueError(
                f"Inkling-2 attention heads ({self.num_query_heads}Q/{self.num_kv_heads}KV) "
                f"are not divisible by tp_size={tp_size}"
            )
        return (self.num_query_heads // tp_size, self.num_kv_heads // tp_size)


@dataclass(frozen=True)
class Inkling2ShortConvGeometry:
    """Frozen static (local/attn/mlp) and dynamic (full K/V) ShortConv geometry."""

    kernel_size: int = SCONV_KERNEL_SIZE
    static_scale: float = SCONV_STATIC_SCALE
    dynamic_scale: float = SCONV_DYNAMIC_SCALE


@dataclass(frozen=True)
class Inkling2AttnResGeometry:
    """Frozen Block Attention Residuals geometry."""

    n_layers_per_block: int = N_LAYERS_PER_ATTN_RES_BLOCK
    normalize_values: bool = ATTN_RES_NORMALIZE_VALUES

    def num_blocks_for_layers(self, num_layers: int) -> int:
        if num_layers <= 0:
            raise ValueError("num_layers must be positive")
        # 1 embedding block + ceil(num_layers / n_layers_per_block) decoder blocks
        return 1 + (num_layers + self.n_layers_per_block - 1) // self.n_layers_per_block


@dataclass(frozen=True)
class Inkling2MoeGeometry:
    """Frozen Inkling-2 MXFP8 MoE geometry."""

    hidden_size: int = 4608
    intermediate_size: int = 2304
    num_experts: int = 384
    top_k: int = 8
    num_shared_experts: int = 0
    gate_softcap: float = MLP_GATE_SOFTCAP
    up_softcap: float = MLP_UP_SOFTCAP
    route_scale: float = ROUTE_SCALE
    use_gate_bias: bool = True
    mxfp8_block_size: tuple[int, int] = MXFP8_BLOCK_SIZE
    mxfp8_scale_fmt: str = MXFP8_SCALE_FMT
    default_ep_tree_leaves: int = 8

    @property
    def w13_rows(self) -> int:
        return self.intermediate_size * 2


@dataclass(frozen=True)
class Inkling2VisionGeometry:
    """Frozen Perception Encoder ViT geometry (frozen in RL)."""

    depth: int = 23
    hidden_size: int = 1024
    intermediate_size: int = 4096
    num_heads: int = 16
    head_dim: int = 64
    native_patch_size: int = 20
    temporal_patch_size: int = 2
    adapter_merge_size: int = 2
    projection_hidden_dim: int = 4096
    out_hidden_size: int = 4608
    rope_theta: float = 10000.0
    frozen_in_rl: bool = True


@dataclass(frozen=True)
class Inkling2ModelSpec:
    """Complete frozen geometry & arithmetic contract for an Inkling-2 checkpoint."""

    slug: str
    display_name: str
    hidden_size: int
    num_layers: int
    attention: Inkling2AttentionGeometry
    sconv: Inkling2ShortConvGeometry
    attn_res: Inkling2AttnResGeometry
    moe: Inkling2MoeGeometry
    vision: Inkling2VisionGeometry
    unpadded_vocab_size: int = UNPADDED_VOCAB_SIZE
    vocab_size: int = VOCAB_SIZE
    final_logit_softcap: float = FINAL_LOGIT_SOFTCAP
    rms_norm_eps: float = RMS_NORM_EPS
    default_rollout_tp: int = 8
    default_rollout_ep: int = 8
    has_logits_mup_width_multiplier: bool = False

    @property
    def num_full_layers(self) -> int:
        return sum(1 for i in range(self.num_layers) if self.attention.is_full_layer(i))

    @property
    def num_local_layers(self) -> int:
        return self.num_layers - self.num_full_layers

    @property
    def local_layer_ids(self) -> tuple[int, ...]:
        return tuple(i for i in range(self.num_layers) if self.attention.is_local_layer(i))

    @property
    def full_layer_ids(self) -> tuple[int, ...]:
        return tuple(i for i in range(self.num_layers) if self.attention.is_full_layer(i))

    @property
    def expected_layer_types(self) -> tuple[str, ...]:
        return tuple(
            "full_attention" if self.attention.is_full_layer(i) else "hybrid_sliding"
            for i in range(self.num_layers)
        )


INKLING2_SMALL_SPEC = Inkling2ModelSpec(
    slug="inkling2_small",
    display_name="Inkling-2-Small-MXFP8",
    hidden_size=4608,
    num_layers=48,
    attention=Inkling2AttentionGeometry(),
    sconv=Inkling2ShortConvGeometry(),
    attn_res=Inkling2AttnResGeometry(),
    moe=Inkling2MoeGeometry(),
    vision=Inkling2VisionGeometry(),
    default_rollout_tp=8,
    default_rollout_ep=8,
)

INKLING2_TIER_B_6L_SPEC = Inkling2ModelSpec(
    slug="inkling2_small_6l",
    display_name="Inkling-2-Small-6L-TierB",
    hidden_size=4608,
    num_layers=6,
    attention=Inkling2AttentionGeometry(),
    sconv=Inkling2ShortConvGeometry(),
    attn_res=Inkling2AttnResGeometry(),
    moe=Inkling2MoeGeometry(),
    vision=Inkling2VisionGeometry(),
    default_rollout_tp=8,
    default_rollout_ep=8,
)

INKLING2_TIER_A_TINY_SPEC = Inkling2ModelSpec(
    slug="inkling2_tiny",
    display_name="Inkling-2-Tiny-TierA",
    hidden_size=512,
    num_layers=6,
    attention=Inkling2AttentionGeometry(
        num_query_heads=12,
        num_kv_heads=2,
        head_dim=D,
    ),
    sconv=Inkling2ShortConvGeometry(),
    attn_res=Inkling2AttnResGeometry(),
    moe=Inkling2MoeGeometry(
        hidden_size=512,
        intermediate_size=256,
        num_experts=16,
        top_k=8,
        default_ep_tree_leaves=1,
    ),
    vision=Inkling2VisionGeometry(
        depth=2,
        hidden_size=256,
        intermediate_size=512,
        num_heads=4,
        head_dim=64,
        projection_hidden_dim=512,
        out_hidden_size=512,
    ),
    default_rollout_tp=1,
    default_rollout_ep=1,
)

ALL_INKLING2_SPECS: tuple[Inkling2ModelSpec, ...] = (
    INKLING2_SMALL_SPEC,
    INKLING2_TIER_B_6L_SPEC,
    INKLING2_TIER_A_TINY_SPEC,
)
INKLING2_SPECS_BY_SLUG: dict[str, Inkling2ModelSpec] = {
    spec.slug: spec for spec in ALL_INKLING2_SPECS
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


def is_inkling2_config(value: Any) -> bool:
    """Return True when ``value`` (or ``value.config``) belongs to the Inkling-2 family."""
    cfg = _extract_cfg(value)
    if cfg is None:
        return False
    model_type = _get_field(cfg, "model_type")
    if model_type in INKLING2_FAMILY_MODEL_TYPES:
        return True
    text_cfg = _extract_text_cfg(cfg)
    if text_cfg is not None and _get_field(text_cfg, "model_type") in INKLING2_FAMILY_TEXT_MODEL_TYPES:
        return True
    archs = _get_field(cfg, "architectures") or ()
    return any(arch in INKLING2_FAMILY_ARCHITECTURES for arch in archs)


def resolve_inkling2_spec(value: Any) -> Inkling2ModelSpec:
    """Resolve an ``Inkling2ModelSpec`` from a model, HF config, or dict (fail-closed)."""
    if isinstance(value, Inkling2ModelSpec):
        return value
    cfg = _extract_cfg(value)
    if not is_inkling2_config(cfg):
        raise ValueError(
            f"Config is not an Inkling-2 config (model_type={_get_field(cfg, 'model_type')!r})"
        )
    text_cfg = _extract_text_cfg(cfg)
    hidden_size = _get_field(text_cfg, "hidden_size")
    if hidden_size is None:
        raise ValueError("Inkling-2 config is missing text_config.hidden_size")
    hidden_size = int(hidden_size)
    num_layers = int(_get_field(text_cfg, "num_hidden_layers", 48))
    if hidden_size == INKLING2_SMALL_SPEC.hidden_size:
        if num_layers == INKLING2_TIER_B_6L_SPEC.num_layers:
            return INKLING2_TIER_B_6L_SPEC
        return INKLING2_SMALL_SPEC
    if hidden_size == INKLING2_TIER_A_TINY_SPEC.hidden_size:
        return INKLING2_TIER_A_TINY_SPEC
    raise ValueError(
        f"Unsupported Inkling-2 geometry: hidden_size={hidden_size}, num_layers={num_layers}"
    )


__all__ = [
    "ALL_INKLING2_SPECS",
    "ATTN_RES_NORMALIZE_VALUES",
    "CLIP_EPS",
    "C_QK",
    "C_REL",
    "D",
    "D_REL",
    "FINAL_LOGIT_SOFTCAP",
    "GQA",
    "INKLING2_FAMILY_ARCHITECTURES",
    "INKLING2_FAMILY_MODEL_TYPES",
    "INKLING2_FAMILY_TEXT_MODEL_TYPES",
    "INKLING2_FAMILY_VISION_MODEL_TYPES",
    "INKLING2_SMALL_SPEC",
    "INKLING2_SPECS_BY_SLUG",
    "INKLING2_TIER_A_TINY_SPEC",
    "INKLING2_TIER_B_6L_SPEC",
    "INV_SOFTMAX_SCALE",
    "Inkling2AttentionGeometry",
    "Inkling2AttnResGeometry",
    "Inkling2ModelSpec",
    "Inkling2MoeGeometry",
    "Inkling2ShortConvGeometry",
    "Inkling2VisionGeometry",
    "KV_TILE",
    "LAZY_RESCALE_LOG2",
    "LN2",
    "LOG2_E",
    "LOG_SCALING_ALPHA",
    "LOG_SCALING_N_FLOOR",
    "MLP_GATE_SOFTCAP",
    "MLP_UP_SOFTCAP",
    "MXFP8_BLOCK_SIZE",
    "MXFP8_SCALE_FMT",
    "N_LAYERS_PER_ATTN_RES_BLOCK",
    "REL_EXTENT",
    "RMS_NORM_EPS",
    "ROUTE_SCALE",
    "R_GLOBAL",
    "R_SWA",
    "SCONV_DYNAMIC_SCALE",
    "SCONV_KERNEL_SIZE",
    "SCONV_STATIC_SCALE",
    "SOFTMAX_SCALE",
    "UNPADDED_VOCAB_SIZE",
    "VOCAB_SIZE",
    "W_SWA",
    "is_inkling2_config",
    "resolve_inkling2_spec",
]
