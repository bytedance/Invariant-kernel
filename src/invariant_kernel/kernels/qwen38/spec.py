# Copyright (c) 2026 ByteDance Ltd. and/or its affiliates
# SPDX-License-Identifier: MIT

"""Frozen geometry specifications shared by the Qwen4 family (Qwen3.8 & Qwen4-35B).

Pure-stdlib module (Layer 1 leaf) so ``kernels/qwen38/*`` and all four upstream
integration layers (``transformers``, ``vllm``, ``veomni``, ``verl``) can resolve
model geometry with zero circular imports and zero runtime framework dependencies.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

QWEN4_FAMILY_MODEL_TYPES: frozenset[str] = frozenset({"qwen4_exp", "qwen4_moe"})
QWEN4_FAMILY_TEXT_MODEL_TYPES: frozenset[str] = frozenset(
    {"qwen4_exp_text", "qwen4_moe_text"}
)
QWEN4_FAMILY_VISION_MODEL_TYPES: frozenset[str] = frozenset(
    {"qwen4_exp", "qwen4_exp_vision", "qwen4_moe_vision"}
)
QWEN4_FAMILY_ARCHITECTURES: frozenset[str] = frozenset(
    {
        "Qwen4ExpForCausalLM",
        "Qwen4ExpForConditionalGeneration",
        "Qwen4MoeForCausalLM",
        "Qwen4MoeForConditionalGeneration",
    }
)


@dataclass(frozen=True)
class QsaGeometry:
    """Frozen Qwen Sparse Attention (QSA) head & indexer geometry."""

    num_query_heads: int
    num_kv_heads: int
    head_dim: int = 256
    rotary_dim: int = 64
    index_heads: int = 4
    index_head_dim: int = 128
    compress_ratio: int = 4
    block_topk: int = 512
    token_topk: int = 2048
    mrope_section: tuple[int, int, int] = (11, 11, 10)

    @property
    def group_size(self) -> int:
        return self.num_query_heads // self.num_kv_heads

    @property
    def q_width(self) -> int:
        return self.num_query_heads * self.head_dim

    @property
    def q_gate_width(self) -> int:
        return self.num_query_heads * self.head_dim * 2

    @property
    def kv_width(self) -> int:
        return self.num_kv_heads * self.head_dim

    @property
    def index_q_width(self) -> int:
        return self.index_heads * self.index_head_dim

    def local_heads(self, tp_size: int) -> tuple[int, int]:
        if tp_size <= 0 or self.num_query_heads % tp_size != 0:
            raise ValueError(
                f"QSA num_query_heads={self.num_query_heads} is not divisible by tp_size={tp_size}"
            )
        local_q = self.num_query_heads // tp_size
        local_kv = max(1, self.num_kv_heads // tp_size)
        return (local_q, local_kv)


@dataclass(frozen=True)
class GrGeometry:
    """Frozen 4-stream Hyper-Connection Gated Residual (GR) geometry."""

    hc_count: int
    hidden_size: int
    low_rank: int

    @property
    def hyper_hidden_size(self) -> int:
        return self.hc_count * self.hidden_size

    @property
    def merged_down_width(self) -> int:
        return ((self.low_rank + self.hc_count + 15) // 16) * 16

    @property
    def virtual_splits(self) -> int:
        return self.hyper_hidden_size // 1024

    @property
    def rms_chunks(self) -> int:
        return self.hidden_size // 512

    @property
    def up_k_tiles(self) -> int:
        return self.low_rank // 64

    @property
    def up_n_tiles(self) -> int:
        return self.hidden_size // 128

    @property
    def linear_shapes(self) -> dict[tuple[int, int], str]:
        hyper = self.hyper_hidden_size
        return {
            (self.low_rank, hyper): "input_mix_weight_down",
            (hyper, self.low_rank): "input_mix_weight_up",
            (self.hc_count, hyper): "block_inject_weight",
            (self.merged_down_width, hyper): "rollout_merged_down_inject_padding",
        }


@dataclass(frozen=True)
class MoeGeometry:
    """Frozen routed + shared SwiGLU MoE geometry."""

    hidden_size: int
    intermediate_size: int
    num_experts: int
    top_k: int
    shared_intermediate: int
    default_ep_tree_leaves: int

    @property
    def w13_rows(self) -> int:
        return self.intermediate_size * 2


@dataclass(frozen=True)
class LinearGeometry:
    """Frozen projection and vocabulary geometry."""

    hidden_size: int
    attn_total_width: int
    vocab_size: int = 248320
    default_rollout_tp: int = 1


@dataclass(frozen=True)
class VisionGeometry:
    """Frozen 27-layer ViT geometry."""

    depth: int = 27
    hidden_size: int = 1152
    intermediate_size: int = 4304
    num_heads: int = 16
    patch_size: int = 16
    temporal_patch_size: int = 2
    spatial_merge_size: int = 2
    out_hidden_size: int = 2048


@dataclass(frozen=True)
class Qwen4ModelSpec:
    """Complete frozen geometry contract for a Qwen4-family checkpoint."""

    slug: str
    display_name: str
    qsa: QsaGeometry
    gr: GrGeometry
    moe: MoeGeometry
    linear: LinearGeometry
    vision: VisionGeometry
    num_layers: int
    num_gdn_layers: int
    num_qsa_layers: int
    gdn_key_heads: int = 16
    gdn_value_heads: int = 48
    gdn_head_dim: int = 128
    gdn_conv_kernel_dim: int = 4
    # 1-indexed HF config.json layer IDs: (2,) maps to 0-indexed decoder layer 1 (layers.1).
    ple_layer_ids: tuple[int, ...] = (2,)
    ple_conv_kernel_size: int = 4
    ngram_vocab_size_base: int = 20_000_000
    make_ngram_vocab_size_divisible_by: int = 128
    split_ngram_parts: int = 128
    default_rollout_tp: int = 4
    default_cpu_offload_gb: int = 32
    expected_layer_types: tuple[str, ...] = ()

    @property
    def hidden_size(self) -> int:
        return self.linear.hidden_size

    @property
    def expected_a_log_count(self) -> int:
        return self.num_gdn_layers

    @property
    def expected_a_log_scalars(self) -> int:
        return self.num_gdn_layers * self.gdn_value_heads

    @property
    def expected_gr_module_count(self) -> int:
        # 2 GR modules per decoder layer (attn + mlp) + 1 final mixer norm site
        return self.num_layers * 2

    @property
    def expected_gr_norm_count(self) -> int:
        return self.num_layers * 2 + 1

    @property
    def expected_gr_linear_count(self) -> int:
        # 3 linears per GR (down, up, inject) + 2 PLE dense linears (key_proj, value_proj)
        return self.num_layers * 2 * 3 + len(self.ple_layer_ids) * 2


def _make_layer_types(num_blocks: int) -> tuple[str, ...]:
    return (
        "linear_attention",
        "linear_attention",
        "linear_attention",
        "full_attention",
    ) * num_blocks


QWEN38_FLASH_NEXT_SPEC = Qwen4ModelSpec(
    slug="qwen38",
    display_name="Qwen3.8-Flash-Next",
    qsa=QsaGeometry(num_query_heads=24, num_kv_heads=2),
    gr=GrGeometry(hc_count=4, hidden_size=2560, low_rank=320),
    moe=MoeGeometry(
        hidden_size=2560,
        intermediate_size=640,
        num_experts=512,
        top_k=10,
        shared_intermediate=640,
        default_ep_tree_leaves=4,
    ),
    linear=LinearGeometry(
        hidden_size=2560,
        attn_total_width=6144,
        vocab_size=248320,
        default_rollout_tp=4,
    ),
    vision=VisionGeometry(out_hidden_size=2560),
    num_layers=48,
    num_gdn_layers=36,
    num_qsa_layers=12,
    gdn_key_heads=16,
    gdn_value_heads=48,
    # 1-indexed config.json ID: [2] -> 0-indexed model.layers.1 (verified by qwen38_verify_checkpoint.py).
    ple_layer_ids=(2,),
    ngram_vocab_size_base=20_000_000,
    make_ngram_vocab_size_divisible_by=128,
    split_ngram_parts=128,
    default_rollout_tp=4,
    default_cpu_offload_gb=32,
    expected_layer_types=_make_layer_types(12),
)

QWEN4_35B_A3B_SPEC = Qwen4ModelSpec(
    slug="qwen4_35b",
    display_name="Qwen4-35B-A3B",
    qsa=QsaGeometry(num_query_heads=16, num_kv_heads=2),
    gr=GrGeometry(hc_count=4, hidden_size=2048, low_rank=256),
    moe=MoeGeometry(
        hidden_size=2048,
        intermediate_size=512,
        num_experts=256,
        top_k=8,
        shared_intermediate=512,
        default_ep_tree_leaves=0,
    ),
    linear=LinearGeometry(
        hidden_size=2048,
        attn_total_width=4096,
        vocab_size=248320,
        default_rollout_tp=1,
    ),
    vision=VisionGeometry(out_hidden_size=2048),
    num_layers=40,
    num_gdn_layers=30,
    num_qsa_layers=10,
    gdn_key_heads=16,
    gdn_value_heads=32,
    ple_layer_ids=(2,),
    ngram_vocab_size_base=10_000_000,
    make_ngram_vocab_size_divisible_by=512,
    split_ngram_parts=128,
    default_rollout_tp=1,
    default_cpu_offload_gb=48,
    expected_layer_types=_make_layer_types(10),
)

ALL_QWEN4_SPECS: tuple[Qwen4ModelSpec, ...] = (
    QWEN38_FLASH_NEXT_SPEC,
    QWEN4_35B_A3B_SPEC,
)
QWEN4_SPECS_BY_SLUG: dict[str, Qwen4ModelSpec] = {
    spec.slug: spec for spec in ALL_QWEN4_SPECS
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


def is_qwen4_family_config(value: Any) -> bool:
    """Return True when ``value`` (or ``value.config``) belongs to the Qwen4 family."""
    cfg = _extract_cfg(value)
    if cfg is None:
        return False
    model_type = _get_field(cfg, "model_type")
    if model_type in QWEN4_FAMILY_MODEL_TYPES or model_type in QWEN4_FAMILY_TEXT_MODEL_TYPES:
        return True
    text_cfg = _extract_text_cfg(cfg)
    if text_cfg is not None and _get_field(text_cfg, "model_type") in QWEN4_FAMILY_TEXT_MODEL_TYPES:
        return True
    archs = _get_field(cfg, "architectures") or ()
    return any(arch in QWEN4_FAMILY_ARCHITECTURES for arch in archs)


def resolve_qwen4_spec_from_dims(
    hidden_size: int,
    *,
    num_experts: int | None = None,
    num_query_heads: int | None = None,
    num_layers: int | None = None,
) -> Qwen4ModelSpec:
    """Resolve the matching ``Qwen4ModelSpec`` from explicit geometry dimensions."""
    matches = []
    for spec in ALL_QWEN4_SPECS:
        if spec.hidden_size != int(hidden_size):
            continue
        if num_experts is not None and spec.moe.num_experts != int(num_experts):
            continue
        if num_query_heads is not None and spec.qsa.num_query_heads != int(num_query_heads):
            continue
        if num_layers is not None and spec.num_layers != int(num_layers):
            continue
        matches.append(spec)
    if len(matches) == 1:
        return matches[0]
    raise ValueError(
        "Unsupported Qwen4-family geometry: "
        f"hidden_size={hidden_size}, num_experts={num_experts}, "
        f"num_query_heads={num_query_heads}, num_layers={num_layers}"
    )


def resolve_qwen4_spec(value: Any) -> Qwen4ModelSpec:
    """Resolve ``Qwen4ModelSpec`` from a model, HF config, or dict (fail-closed)."""
    if isinstance(value, Qwen4ModelSpec):
        return value
    cfg = _extract_cfg(value)
    if not is_qwen4_family_config(cfg):
        raise ValueError(
            f"Config is not a Qwen4-family config (model_type={_get_field(cfg, 'model_type')!r})"
        )
    text_cfg = _extract_text_cfg(cfg)
    hidden_size = _get_field(text_cfg, "hidden_size")
    if hidden_size is None:
        raise ValueError("Qwen4-family config is missing text_config.hidden_size")
    num_experts = _get_field(text_cfg, "num_experts")
    num_q_heads = _get_field(text_cfg, "num_attention_heads")
    # Do not filter on num_layers so shallow/tiny checkpoints (e.g. 4L) still resolve
    # cleanly to their full-width family geometry.
    return resolve_qwen4_spec_from_dims(
        int(hidden_size),
        num_experts=int(num_experts) if num_experts is not None else None,
        num_query_heads=int(num_q_heads) if num_q_heads is not None else None,
    )


def _is_qwen4_variant_config(
    value: Any,
    spec: Qwen4ModelSpec,
    fallback_model_type: str,
) -> bool:
    if not is_qwen4_family_config(value):
        return False
    cfg = _extract_cfg(value)
    text_cfg = _extract_text_cfg(cfg)
    hidden_size = _get_field(text_cfg, "hidden_size")
    if hidden_size is not None:
        return int(hidden_size) == spec.hidden_size
    return _get_field(cfg, "model_type") == fallback_model_type


def is_qwen4_35b_config(value: Any) -> bool:
    """Return True when ``value`` is a Qwen4-35B-A3B config (including shallow/tiny variants)."""
    return _is_qwen4_variant_config(value, QWEN4_35B_A3B_SPEC, "qwen4_moe")


def is_qwen38_flash_next_config(value: Any) -> bool:
    """Return True when ``value`` is a Qwen3.8-Flash-Next config."""
    return _is_qwen4_variant_config(value, QWEN38_FLASH_NEXT_SPEC, "qwen4_exp")


__all__ = [
    "ALL_QWEN4_SPECS",
    "GrGeometry",
    "LinearGeometry",
    "MoeGeometry",
    "QWEN38_FLASH_NEXT_SPEC",
    "QWEN4_35B_A3B_SPEC",
    "QWEN4_FAMILY_ARCHITECTURES",
    "QWEN4_FAMILY_MODEL_TYPES",
    "QWEN4_FAMILY_TEXT_MODEL_TYPES",
    "QWEN4_FAMILY_VISION_MODEL_TYPES",
    "QWEN4_SPECS_BY_SLUG",
    "QsaGeometry",
    "Qwen4ModelSpec",
    "VisionGeometry",
    "is_qwen38_flash_next_config",
    "is_qwen4_35b_config",
    "is_qwen4_family_config",
    "resolve_qwen4_spec",
    "resolve_qwen4_spec_from_dims",
]
