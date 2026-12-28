# Copyright (c) 2026 ByteDance Ltd. and/or its affiliates
# SPDX-License-Identifier: MIT

"""VeOmni modeling registration, MXFP8 streaming dequantization, and EP support for Inkling-2.

Registers ``@MODELING_REGISTRY.register("inkling2")`` dynamically at runtime without
forking ``veomni``. Supports both ``native_veomni`` and ``invariant_veomni(_fp8)`` arms
against either:

- **Thinking Machines MXFP8 release checkpoints** (``thinkingmachines/Inkling-2-Small-MXFP8``:
  ``model.llm.*`` / ``model.visual.*`` keys, interleaved ``w13_weight`` + ``[1, 32]`` UE8M0
  ``w13_weight_scale``, ``w2_weight`` + ``w2_weight_scale``, padded ``unembed.weight``, and
  optional ``mtp.*`` keys skipped unread), OR
- **Canonical Hugging Face BF16 checkpoints** (``model.language_model.*`` /
  ``model.vision_tower.*`` / ``lm_head.weight`` / ``gate_up_proj`` / ``down_proj``).
"""

from __future__ import annotations

from collections.abc import Callable, Mapping
from dataclasses import dataclass
import importlib
import logging
import re
import sys
from typing import Any

import torch
import torch.nn as nn
import torch.nn.functional as F

from invariant_kernel.kernels.common.fp8.mxfp8 import (
    deinterleave_w13_weight as deinterleave_dim1,
    dequantize_mxfp8_to_bf16,
    dequantize_nvfp4_to_bf16,
    interleave_w13_weight as interleave_dim1,
    quantize_bf16_to_mxfp8,
    ue8m0_to_fp32,
)

logger = logging.getLogger(__name__)

INKLING2_MODEL_TYPE: str = "inkling2"
INKLING2_IMAGE_TOKEN_ID: int = 200054
INKLING2_VIDEO_TOKEN_ID: int = -1
INKLING2_MXFP8_GROUP_SIZE: int = 32
INKLING2_UE8M0_EXPONENT_BIAS: int = 127
INKLING2_DEFAULT_LOSS_CHUNK_SIZE: int = 2048
INKLING2_DEQUANT_EXPERT_CHUNK: int = 4

_LAYER_INDEX_RE = re.compile(r"(?:^|\.)layers\.(\d+)\.")
_ATTN_RES_ATTN_QUERY_RE = re.compile(r"attn_res\.attn_queries\.(\d+)$")
_ATTN_RES_MLP_QUERY_RE = re.compile(r"attn_res\.mlp_queries\.(\d+)$")
_HF_ATTN_INPUT_QUERY_RE = re.compile(r"layers\.(\d+)\.attention_input\.query$")
_HF_MLP_INPUT_QUERY_RE = re.compile(r"layers\.(\d+)\.mlp_input\.query$")

# Ordered regex rewrites mirroring transformers 5.25.1 conversion_mapping ("inkling2" +
# "inkling2_text"). Applied sequentially to raw Thinking Machines checkpoint keys.
_VISION_KEY_REWRITES: tuple[tuple[re.Pattern[str], str], ...] = (
    (re.compile(r"^model\.visual\."), "model.vision_tower."),
    (re.compile(r"vision_tower\.backbone\.embeddings\."), "vision_tower.embeddings."),
    (
        re.compile(r"vision_tower\.embeddings\.position_embedding$"),
        "vision_tower.embeddings.position_embedding.weight",
    ),
    (re.compile(r"vision_tower\.backbone\.ln_pre\."), "vision_tower.pre_layernorm."),
    (re.compile(r"vision_tower\.backbone\.layers\."), "vision_tower.layers."),
    (re.compile(r"vision_tower\.proj_in\."), "vision_tower.merger.linear_1."),
    (re.compile(r"vision_tower\.proj_out\."), "vision_tower.merger.linear_2."),
    (re.compile(r"(vision_tower\.layers\.\d+)\.ln_1\."), r"\1.layernorm_before."),
    (re.compile(r"(vision_tower\.layers\.\d+)\.ln_2\."), r"\1.layernorm_after."),
    (re.compile(r"(vision_tower\.layers\.\d+)\.mlp\.c_fc\."), r"\1.mlp.fc1."),
    (re.compile(r"(vision_tower\.layers\.\d+)\.mlp\.c_proj\."), r"\1.mlp.fc2."),
    (re.compile(r"(vision_tower\.layers\.\d+)\.ls_1\.gamma$"), r"\1.lambda_1"),
    (re.compile(r"(vision_tower\.layers\.\d+)\.ls_2\.gamma$"), r"\1.lambda_2"),
)

_TEXT_KEY_REWRITES: tuple[tuple[re.Pattern[str], str], ...] = (
    (re.compile(r"embed\.weight$"), "embed_tokens.weight"),
    (re.compile(r"embed_norm\."), "embed_tokens.embed_norm."),
    (re.compile(r"mlp\.experts\.w13_weight$"), "mlp.experts.gate_up_proj"),
    (re.compile(r"mlp\.experts\.w13_weight_scale$"), "mlp.experts.gate_up_proj_scale_inv"),
    (re.compile(r"mlp\.experts\.w2_weight$"), "mlp.experts.down_proj"),
    (re.compile(r"mlp\.experts\.w2_weight_scale$"), "mlp.experts.down_proj_scale_inv"),
    (re.compile(r"mlp\.gate\.bias$"), "mlp.gate.e_score_correction_bias"),
    (re.compile(r"\.attn\."), ".self_attn."),
    (re.compile(r"self_attn\.wq_du"), "self_attn.q_proj.linear"),
    (re.compile(r"self_attn\.wk_dv"), "self_attn.k_proj.linear"),
    (re.compile(r"self_attn\.wv_dv"), "self_attn.v_proj.linear"),
    (re.compile(r"self_attn\.k_sconv\."), "self_attn.k_proj.sconv."),
    (re.compile(r"self_attn\.v_sconv\."), "self_attn.v_proj.sconv."),
    (re.compile(r"self_attn\.rel_logits_proj\."), "self_attn.relative_position_bias."),
    (re.compile(r"self_attn\.wr_du"), "self_attn.relative_position_bias.linear"),
    (re.compile(r"self_attn\.q_l2_clip\."), "self_attn.q_proj.norm."),
    (re.compile(r"self_attn\.rel_l2_clip\."), "self_attn.relative_position_bias.norm."),
    (re.compile(r"self_attn\.wo_ud"), "self_attn.o_proj.linear"),
    (re.compile(r"self_attn\.gate_attn"), "self_attn.o_proj.gate_proj"),
    (re.compile(r"self_attn\.attn_sink_proj"), "self_attn.sink_proj"),
    (re.compile(r"attn_sconv\."), "post_attention_convolution."),
    (re.compile(r"mlp_sconv\."), "post_mlp_convolution."),
    (re.compile(r"(convolution|sconv)\.weight(?!_)"), r"\1.conv1d.weight"),
    (re.compile(r"(convolution|sconv)\.static_w$"), r"\1.static_weight"),
    (re.compile(r"(convolution|sconv)\.weight_proj$"), r"\1.weight_proj.weight"),
    (re.compile(r"mlp_norm"), "post_attention_layernorm"),
    (re.compile(r"attn_norm"), "input_layernorm"),
    (re.compile(r"(q|k|v)_input_norm"), r"\1_input_layernorm"),
    (re.compile(r"attn_res\.output_query$"), "final_input.query"),
)

# Reverse rewrites: canonical HF keys -> Thinking Machines raw release keys.
_REVERSE_VISION_REWRITES: tuple[tuple[re.Pattern[str], str], ...] = (
    (re.compile(r"(vision_tower\.layers\.\d+)\.lambda_2$"), r"\1.ls_2.gamma"),
    (re.compile(r"(vision_tower\.layers\.\d+)\.lambda_1$"), r"\1.ls_1.gamma"),
    (re.compile(r"(vision_tower\.layers\.\d+)\.mlp\.fc2\."), r"\1.mlp.c_proj."),
    (re.compile(r"(vision_tower\.layers\.\d+)\.mlp\.fc1\."), r"\1.mlp.c_fc."),
    (re.compile(r"(vision_tower\.layers\.\d+)\.layernorm_after\."), r"\1.ln_2."),
    (re.compile(r"(vision_tower\.layers\.\d+)\.layernorm_before\."), r"\1.ln_1."),
    (re.compile(r"vision_tower\.merger\.linear_2\."), "vision_tower.proj_out."),
    (re.compile(r"vision_tower\.merger\.linear_1\."), "vision_tower.proj_in."),
    (re.compile(r"vision_tower\.layers\."), "vision_tower.backbone.layers."),
    (re.compile(r"vision_tower\.pre_layernorm\."), "vision_tower.backbone.ln_pre."),
    (
        re.compile(r"vision_tower\.embeddings\.position_embedding\.weight$"),
        "vision_tower.embeddings.position_embedding",
    ),
    (re.compile(r"vision_tower\.embeddings\."), "vision_tower.backbone.embeddings."),
    (re.compile(r"^model\.vision_tower\."), "model.visual."),
)

_REVERSE_TEXT_REWRITES: tuple[tuple[re.Pattern[str], str], ...] = (
    (re.compile(r"final_input\.query$"), "attn_res.output_query"),
    (re.compile(r"(q|k|v)_input_layernorm"), r"\1_input_norm"),
    (re.compile(r"input_layernorm"), "attn_norm"),
    (re.compile(r"post_attention_layernorm"), "mlp_norm"),
    (re.compile(r"(convolution|sconv)\.weight_proj\.weight$"), r"\1.weight_proj"),
    (re.compile(r"(convolution|sconv)\.static_weight$"), r"\1.static_w"),
    (re.compile(r"(convolution|sconv)\.conv1d\.weight$"), r"\1.weight"),
    (re.compile(r"post_mlp_convolution\."), "mlp_sconv."),
    (re.compile(r"post_attention_convolution\."), "attn_sconv."),
    (re.compile(r"self_attn\.sink_proj"), "self_attn.attn_sink_proj"),
    (re.compile(r"self_attn\.o_proj\.gate_proj"), "self_attn.gate_attn"),
    (re.compile(r"self_attn\.o_proj\.linear"), "self_attn.wo_ud"),
    (re.compile(r"self_attn\.relative_position_bias\.norm\."), "self_attn.rel_l2_clip."),
    (re.compile(r"self_attn\.q_proj\.norm\."), "self_attn.q_l2_clip."),
    (re.compile(r"self_attn\.relative_position_bias\.linear"), "self_attn.wr_du"),
    (re.compile(r"self_attn\.relative_position_bias\."), "self_attn.rel_logits_proj."),
    (re.compile(r"self_attn\.v_proj\.sconv\."), "self_attn.v_sconv."),
    (re.compile(r"self_attn\.k_proj\.sconv\."), "self_attn.k_sconv."),
    (re.compile(r"self_attn\.v_proj\.linear"), "self_attn.wv_dv"),
    (re.compile(r"self_attn\.k_proj\.linear"), "self_attn.wk_dv"),
    (re.compile(r"self_attn\.q_proj\.linear"), "self_attn.wq_du"),
    (re.compile(r"\.self_attn\."), ".attn."),
    (re.compile(r"mlp\.gate\.e_score_correction_bias$"), "mlp.gate.bias"),
    (re.compile(r"mlp\.experts\.down_proj_scale_inv$"), "mlp.experts.w2_weight_scale"),
    (re.compile(r"mlp\.experts\.down_proj$"), "mlp.experts.w2_weight"),
    (re.compile(r"mlp\.experts\.gate_up_proj_scale_inv$"), "mlp.experts.w13_weight_scale"),
    (re.compile(r"mlp\.experts\.gate_up_proj$"), "mlp.experts.w13_weight"),
    (re.compile(r"embed_tokens\.embed_norm\."), "embed_norm."),
    (re.compile(r"embed_tokens\.weight$"), "embed.weight"),
)

_CACHED_VEOMNI_INKLING2_CLASSES: dict[str, type] | None = None


def is_inkling2_config(value: Any) -> bool:
    """Return True when ``value`` (or its ``text_config``) is an Inkling-2 config."""
    if value is None:
        return False
    model_type = getattr(value, "model_type", None)
    if model_type in ("inkling2", "inkling2_text"):
        return True
    text_cfg = getattr(value, "text_config", None)
    return getattr(text_cfg, "model_type", None) == "inkling2_text"


# ---------------------------------------------------------------------------
# Bit-Exact MXFP8 ([1, 32] UE8M0, bias=127) <-> BF16 Conversion
# (Canonical implementations live in ``invariant_kernel.kernels.inkling2.moe``
#  and are imported/re-exported above to avoid cross-stack duplication.)
# ---------------------------------------------------------------------------


# ---------------------------------------------------------------------------
# Exact Thinking Machines <-> Hugging Face Key Mapping
# ---------------------------------------------------------------------------


def is_inkling2_mtp_key(key: str) -> bool:
    """Return True iff ``key`` belongs to the auxiliary Multi-Token Prediction (MTP) head."""
    return key == "mtp" or key.startswith("mtp.") or ".mtp." in key


def convert_inkling2_checkpoint_key(
    raw_key: str,
    *,
    is_text_only_model: bool = False,
) -> str:
    """Map a Thinking Machines release key to its canonical Hugging Face / VeOmni FQN.

    Idempotent on already-canonical Hugging Face keys (``model.language_model.*``,
    ``model.vision_tower.*``, ``lm_head.weight``, ``layers.*``).
    """
    if is_inkling2_mtp_key(raw_key):
        return raw_key

    key = raw_key
    if key.startswith("model.llm.unembed."):
        return "lm_head." + key[len("model.llm.unembed.") :]

    if key.startswith("model.visual."):
        for pat, repl in _VISION_KEY_REWRITES:
            key = pat.sub(repl, key)
        return key

    if key.startswith("model.llm."):
        prefix = "model." if is_text_only_model else "model.language_model."
        suffix = key[len("model.llm.") :]
        match_attn_q = _ATTN_RES_ATTN_QUERY_RE.match(suffix)
        if match_attn_q is not None:
            layer_idx = int(match_attn_q.group(1)) + 1
            return f"{prefix}layers.{layer_idx}.attention_input.query"
        match_mlp_q = _ATTN_RES_MLP_QUERY_RE.match(suffix)
        if match_mlp_q is not None:
            layer_idx = int(match_mlp_q.group(1))
            return f"{prefix}layers.{layer_idx}.mlp_input.query"
        for pat, repl in _TEXT_KEY_REWRITES:
            suffix = pat.sub(repl, suffix)
        return prefix + suffix

    return key


def revert_inkling2_checkpoint_key(hf_key: str) -> str:
    """Map a canonical Hugging Face / VeOmni FQN back to Thinking Machines release naming."""
    if hf_key.startswith("lm_head."):
        return "model.llm.unembed." + hf_key[len("lm_head.") :]

    if hf_key.startswith("model.vision_tower."):
        key = hf_key
        for pat, repl in _REVERSE_VISION_REWRITES:
            key = pat.sub(repl, key)
        return key

    if hf_key.startswith("model.language_model."):
        suffix = hf_key[len("model.language_model.") :]
    elif hf_key.startswith("model."):
        suffix = hf_key[len("model.") :]
    else:
        return hf_key

    match_attn = _HF_ATTN_INPUT_QUERY_RE.match(suffix)
    if match_attn is not None:
        layer_idx = int(match_attn.group(1))
        if layer_idx < 1:
            raise ValueError(f"Unexpected layer-0 attention_input.query key: {hf_key}")
        return f"model.llm.attn_res.attn_queries.{layer_idx - 1}"

    match_mlp = _HF_MLP_INPUT_QUERY_RE.match(suffix)
    if match_mlp is not None:
        layer_idx = int(match_mlp.group(1))
        return f"model.llm.attn_res.mlp_queries.{layer_idx}"

    for pat, repl in _REVERSE_TEXT_REWRITES:
        suffix = pat.sub(repl, suffix)
    return "model.llm." + suffix


def _extract_layer_index(converted_key: str) -> int | None:
    """Extract text decoder layer index from a converted HF key, ignoring vision layers."""
    if "vision_tower" in converted_key or "visual" in converted_key:
        return None
    m = _LAYER_INDEX_RE.search(converted_key)
    return int(m.group(1)) if m is not None else None


# ---------------------------------------------------------------------------
# Runtime Checkpoint Tensor Converter & FQN Index Mapping
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class _ConvertedTensor:
    """Fallback ConvertedCheckpointTensor when veomni is not imported."""

    name: str
    tensor: torch.Tensor


def _make_converted_tensor(name: str, tensor: torch.Tensor) -> Any:
    try:
        from veomni.models.checkpoint.convert import ConvertedCheckpointTensor

        return ConvertedCheckpointTensor(name=name, tensor=tensor)
    except Exception:
        return _ConvertedTensor(name=name, tensor=tensor)


class Inkling2CheckpointTensorConverter:
    """VeOmni ``CheckpointTensorConverter`` for Inkling-2 MXFP8 and canonical HF checkpoints.

    Handles:
    1. Skipping ``mtp.*`` keys and truncated layers (``layer_idx >= num_hidden_layers``)
       unread via ``should_skip_without_loading``.
    2. Key renaming from Thinking Machines ``model.llm.*`` / ``model.visual.*`` into
       canonical HF/VeOmni names (and zero-copy pass-through for canonical HF checkpoints).
    3. Unpadding ``model.llm.unembed.weight`` ``[vocab_size, H]`` -> ``lm_head.weight``
       ``[unpadded_vocab_size, H]``.
    4. Pairing MXFP8 ``(w13_weight, w13_weight_scale)`` and ``(w2_weight, w2_weight_scale)``
       and dequantizing on the fly to BF16 (with ``Interleave(dim=1)`` deinterleaving for
       ``w13`` -> ``gate_up_proj``).
    5. Exposing ``fused_mxfp8_expert_target`` and ``resolve_direct_target`` streaming hooks
       so :mod:`invariant_kernel.integrations.veomni.fast_stream_load` reads ONLY each
       rank's local FSDP x EP slice directly from disk (both ``Shard(0)`` and ``Shard(1)``).
    """

    model_name: str = "Inkling2"

    def __init__(
        self,
        *,
        num_hidden_layers: int,
        unpadded_vocab_size: int,
        is_text_only_model: bool = False,
        out_dtype: torch.dtype = torch.bfloat16,
    ) -> None:
        self.num_hidden_layers = int(num_hidden_layers)
        self.unpadded_vocab_size = int(unpadded_vocab_size)
        self.is_text_only_model = bool(is_text_only_model)
        self.out_dtype = out_dtype

        # Pending MXFP8 (weight or scale) tensors keyed by target HF parameter FQN.
        self._pending_mxfp8: dict[str, dict[str, torch.Tensor]] = {}
        self._pending_deinterleave: dict[str, bool] = {}
        self._skipped_count: int = 0

    def _map_key(self, name: str) -> str:
        return convert_inkling2_checkpoint_key(
            name, is_text_only_model=self.is_text_only_model
        )

    def should_skip_without_loading(self, name: str) -> bool:
        if is_inkling2_mtp_key(name):
            return True
        if self.is_text_only_model and (
            name.startswith("model.visual.") or name.startswith("model.vision_tower.")
        ):
            return True
        mapped = self._map_key(name)
        layer_idx = _extract_layer_index(mapped)
        if layer_idx is not None and layer_idx >= self.num_hidden_layers:
            return True
        return False

    def record_skip_without_loading(self, name: str) -> None:
        del name
        self._skipped_count += 1

    def fused_mxfp8_expert_target(self, name: str) -> tuple[str, str, bool] | None:
        """Return ``(hf_target_fqn, role, deinterleave_dim1)`` for quantized 3D expert keys.

        Supports both 2-tensor MXFP8 (``weight`` + ``scale``) and 4-tensor NVFP4
        (``weight`` + ``scale`` + ``amax`` + ``outer_scale_denominator``).
        Returns ``None`` for non-expert keys or already-canonical BF16
        ``gate_up_proj`` / ``down_proj`` keys.
        """
        if self.should_skip_without_loading(name):
            return None
        if name.endswith(".mlp.experts.w13_weight"):
            return (self._map_key(name), "weight", True)
        if name.endswith(".mlp.experts.w13_weight_scale"):
            w_name = name[: -len("_scale")]
            return (self._map_key(w_name), "scale", True)
        if name.endswith(".mlp.experts.w13_weight_amax"):
            w_name = name[: -len("_amax")]
            return (self._map_key(w_name), "amax", True)
        if name.endswith(".mlp.experts.w13_weight_outer_scale_denominator"):
            w_name = name[: -len("_outer_scale_denominator")]
            return (self._map_key(w_name), "outer_scale_denominator", True)
        if name.endswith(".mlp.experts.w2_weight"):
            return (self._map_key(name), "weight", False)
        if name.endswith(".mlp.experts.w2_weight_scale"):
            w_name = name[: -len("_scale")]
            return (self._map_key(w_name), "scale", False)
        if name.endswith(".mlp.experts.w2_weight_amax"):
            w_name = name[: -len("_amax")]
            return (self._map_key(w_name), "amax", False)
        if name.endswith(".mlp.experts.w2_weight_outer_scale_denominator"):
            w_name = name[: -len("_outer_scale_denominator")]
            return (self._map_key(w_name), "outer_scale_denominator", False)
        if name.endswith(".mlp.experts.gate_up_proj_scale_inv"):
            return (name[: -len("_scale_inv")], "scale", False)
        if name.endswith(".mlp.experts.down_proj_scale_inv"):
            return (name[: -len("_scale_inv")], "scale", False)
        return None

    def resolve_direct_target(self, name: str) -> tuple[str, int | None] | None:
        """Return ``(dest_hf_fqn, max_dim0_or_None)`` for direct local-slice streaming.

        Allows :mod:`fast_stream_load` to stream renamed Thinking Machines dense parameters
        (including ``model.llm.unembed.weight`` unpadded to ``unpadded_vocab_size``) and
        buffers directly into local DTensor shards without full-tensor materialization.
        """
        if self.should_skip_without_loading(name):
            return None
        if self.fused_mxfp8_expert_target(name) is not None:
            return None
        mapped = self._map_key(name)
        if name == "model.llm.unembed.weight":
            return (mapped, self.unpadded_vocab_size)
        if mapped != name:
            return (mapped, None)
        return None

    def dequantize_mxfp8_slice(
        self,
        weight_fp8: torch.Tensor,
        scale_ue8m0: torch.Tensor | None,
        *,
        weight_amax: torch.Tensor | None = None,
        outer_scale_denominator: torch.Tensor | None = None,
        deinterleave_dim1: bool = False,
        compute_device: torch.device | str | None = None,
    ) -> torch.Tensor:
        """Dequantize a local MXFP8 or NVFP4 expert slice (or deinterleave raw BF16 fallback)."""
        if weight_fp8.dtype is torch.uint8:
            if scale_ue8m0 is None or weight_amax is None:
                raise RuntimeError(
                    "Inkling2CheckpointTensorConverter: NVFP4 uint8 expert weight requires "
                    "both float8_e4m3fn block scale and float32 amax tensors."
                )
            return dequantize_nvfp4_to_bf16(
                weight_fp8,
                scale_ue8m0,
                weight_amax,
                outer_scale_denominator,
                deinterleave_dim1=deinterleave_dim1,
                out_dtype=self.out_dtype,
                compute_device=compute_device,
            )
        if scale_ue8m0 is None:
            if weight_fp8.dtype is torch.float8_e4m3fn:
                raise RuntimeError(
                    "Inkling2CheckpointTensorConverter: float8_e4m3fn expert weight is missing its UE8M0 scale tensor."
                )
            out = weight_fp8.to(self.out_dtype)
            return deinterleave_dim1_fn(out) if deinterleave_dim1 else out
        return dequantize_mxfp8_to_bf16(
            weight_fp8,
            scale_ue8m0,
            deinterleave_dim1=deinterleave_dim1,
            out_dtype=self.out_dtype,
            compute_device=compute_device,
        )

    def can_handle(self, name: str) -> bool:
        if self.should_skip_without_loading(name):
            return True
        if self.fused_mxfp8_expert_target(name) is not None:
            return True
        if name == "model.llm.unembed.weight":
            return True
        return self._map_key(name) != name

    def convert(self, name: str, tensor: torch.Tensor) -> Any | None:
        if self.should_skip_without_loading(name):
            self.record_skip_without_loading(name)
            return None

        expert_info = self.fused_mxfp8_expert_target(name)
        if expert_info is not None:
            target_fqn, role, should_deinterleave = expert_info
            # Support raw-keyed BF16 checkpoints that have no *_scale companion tensor.
            if role == "weight" and tensor.dtype not in (torch.float8_e4m3fn, torch.uint8):
                out = tensor.to(self.out_dtype)
                if should_deinterleave:
                    out = deinterleave_dim1(out)
                return _make_converted_tensor(target_fqn, out)

            pair = self._pending_mxfp8.setdefault(target_fqn, {})
            pair[role] = tensor
            self._pending_deinterleave[target_fqn] = should_deinterleave
            if "weight" in pair and "scale" in pair:
                w_dt = pair["weight"].dtype
                if w_dt is torch.float8_e4m3fn:
                    w = pair.pop("weight")
                    s = pair.pop("scale")
                    del self._pending_mxfp8[target_fqn]
                    do_deinterleave = self._pending_deinterleave.pop(target_fqn)
                    bf16 = dequantize_mxfp8_to_bf16(
                        w,
                        s,
                        deinterleave_dim1=do_deinterleave,
                        out_dtype=self.out_dtype,
                    )
                    return _make_converted_tensor(target_fqn, bf16)
                if w_dt is torch.uint8 and "amax" in pair and "outer_scale_denominator" in pair:
                    w = pair.pop("weight")
                    s = pair.pop("scale")
                    amax = pair.pop("amax")
                    denom = pair.pop("outer_scale_denominator")
                    del self._pending_mxfp8[target_fqn]
                    do_deinterleave = self._pending_deinterleave.pop(target_fqn)
                    bf16 = dequantize_nvfp4_to_bf16(
                        w,
                        s,
                        amax,
                        denom,
                        deinterleave_dim1=do_deinterleave,
                        out_dtype=self.out_dtype,
                    )
                    return _make_converted_tensor(target_fqn, bf16)
            return None

        mapped = self._map_key(name)
        if name == "model.llm.unembed.weight" and tensor.shape[0] > self.unpadded_vocab_size:
            tensor = tensor[: self.unpadded_vocab_size].contiguous()
        return _make_converted_tensor(mapped, tensor)

    def finalize(self) -> list[Any]:
        if self._pending_mxfp8:
            dangling = {k: sorted(v.keys()) for k, v in self._pending_mxfp8.items()}
            self._pending_mxfp8.clear()
            self._pending_deinterleave.clear()
            raise RuntimeError(
                f"Inkling2CheckpointTensorConverter: incomplete MXFP8 expert weight/scale pairs: {dangling}"
            )
        return []


# Internal alias avoiding parameter shadowing in dequantize_mxfp8_slice.
deinterleave_dim1_fn = deinterleave_dim1


def create_inkling2_checkpoint_tensor_converter(model: nn.Module) -> Inkling2CheckpointTensorConverter:
    """Factory registered on VeOmni Inkling-2 model classes via ``_create_checkpoint_tensor_converter``."""
    cfg = getattr(model, "config", None)
    text_cfg = cfg.get_text_config() if cfg is not None and hasattr(cfg, "get_text_config") else cfg
    num_hidden_layers = int(getattr(text_cfg, "num_hidden_layers", 48))
    unpadded_vocab = int(
        getattr(text_cfg, "unpadded_vocab_size", getattr(text_cfg, "vocab_size", 200058))
    )
    has_vision = hasattr(getattr(model, "model", model), "vision_tower")
    return Inkling2CheckpointTensorConverter(
        num_hidden_layers=num_hidden_layers,
        unpadded_vocab_size=unpadded_vocab,
        is_text_only_model=not has_vision,
    )


def convert_inkling2_fqn_to_index_mapping(
    fqn_to_index_mapping: Mapping[str, int],
    *,
    model: nn.Module | None = None,
) -> dict[str, int]:
    """Rewrite a raw Thinking Machines or HF safetensors shard index to live VeOmni FQNs.

    Drops ``mtp.*``, MXFP8 ``*_weight_scale`` / ``*_scale_inv`` companion keys, and any
    layer indices ``>= model.config.get_text_config().num_hidden_layers``.
    """
    num_layers: int | None = None
    is_text_only = False
    if model is not None:
        cfg = getattr(model, "config", None)
        text_cfg = cfg.get_text_config() if cfg is not None and hasattr(cfg, "get_text_config") else cfg
        if text_cfg is not None and hasattr(text_cfg, "num_hidden_layers"):
            num_layers = int(text_cfg.num_hidden_layers)
        is_text_only = not hasattr(getattr(model, "model", model), "vision_tower")

    out: dict[str, int] = {}
    for raw_key, shard_idx in fqn_to_index_mapping.items():
        if is_inkling2_mtp_key(raw_key):
            continue
        if raw_key.endswith(
            ("_weight_scale", "_scale_inv", "_weight_amax", "_weight_outer_scale_denominator")
        ):
            continue
        if is_text_only and (
            raw_key.startswith("model.visual.") or raw_key.startswith("model.vision_tower.")
        ):
            continue
        hf_key = convert_inkling2_checkpoint_key(raw_key, is_text_only_model=is_text_only)
        if num_layers is not None:
            layer_idx = _extract_layer_index(hf_key)
            if layer_idx is not None and layer_idx >= num_layers:
                continue
        out[hf_key] = int(shard_idx)
    return out


# ---------------------------------------------------------------------------
# Parallel Plan & Vision Freezing
# ---------------------------------------------------------------------------


def get_inkling2_parallel_plan(prefix: str = "model.language_model.") -> Any:
    """Build a VeOmni ``ParallelPlan`` sharding Inkling-2 3D routed experts on ``Shard(0)``."""
    from torch.distributed.tensor import Shard
    from veomni.distributed.parallel_plan import ParallelPlan

    norm_prefix = prefix if (not prefix or prefix.endswith(".")) else f"{prefix}."
    ep_plan = {
        f"{norm_prefix}layers.*.mlp.experts.gate_up_proj": Shard(0),
        f"{norm_prefix}layers.*.mlp.experts.down_proj": Shard(0),
    }
    return ParallelPlan(extra_parallel_plan={"ep": ep_plan})


def freeze_inkling2_vision_tower(
    module: nn.Module,
    *,
    train_vision_projector: bool = False,
) -> dict[str, int]:
    """Freeze Inkling-2 ViT backbone symmetrically, optionally keeping ``merger`` trainable.

    When ``train_vision_projector=False`` (default for RL/inference), the entire
    ``vision_tower`` (23L ViT backbone + 2-layer ``merger``) is frozen.
    When ``train_vision_projector=True`` (multimodal SFT), the 23L ViT backbone
    remains frozen in ``.eval()`` while ``vision_tower.merger`` stays trainable.
    """
    inner = getattr(module, "model", module)
    vision = getattr(inner, "vision_tower", None)
    if vision is None:
        vision = getattr(module, "vision_tower", None)
    if vision is None or not hasattr(vision, "requires_grad_"):
        return {}
    vision.requires_grad_(False)
    vision.eval()
    projector_trainable_params = 0
    if train_vision_projector:
        merger = getattr(vision, "merger", None)
        if merger is None or not hasattr(merger, "requires_grad_"):
            raise RuntimeError(
                "freeze_inkling2_vision_tower(train_vision_projector=True) requires vision_tower.merger"
            )
        merger.requires_grad_(True)
        merger.train()
        projector_trainable_params = sum(
            p.numel() for p in merger.parameters() if p.requires_grad
        )
    return {
        "frozen_vision_tower_parameters": sum(
            p.numel() for p in vision.parameters() if not p.requires_grad
        ),
        "trainable_vision_tower_parameters": sum(
            p.numel() for p in vision.parameters() if p.requires_grad
        ),
        "trainable_vision_projector_parameters": projector_trainable_params,
    }


# ---------------------------------------------------------------------------
# EP-Aware Softcapped SwiGLU Experts & Chunked Softcapped LM-Head Loss
# ---------------------------------------------------------------------------


class _Inkling2SoftcappedExpertsEP:
    """Local Inkling-2 softcapped SwiGLU expert loop on EP-dispatched tokens."""

    @staticmethod
    def apply(
        permute_tokens: torch.Tensor,
        cumsum: torch.Tensor,
        gate_up_proj: torch.Tensor,
        down_proj: torch.Tensor,
        act_fn: Callable[[torch.Tensor, torch.Tensor], torch.Tensor],
    ) -> torch.Tensor:
        num_local = int(gate_up_proj.shape[0])
        ends = cumsum.to(dtype=torch.long)
        starts = permute_tokens.new_zeros(num_local, dtype=torch.long)
        if num_local > 1:
            starts[1:] = ends[:-1]
        pieces: list[torch.Tensor] = []
        for expert_idx in range(num_local):
            start = int(starts[expert_idx])
            end = int(ends[expert_idx])
            if end == start:
                continue
            current_state = permute_tokens[start:end]
            gate, up = F.linear(current_state, gate_up_proj[expert_idx]).chunk(2, dim=-1)
            activated = act_fn(gate, up)
            expert_out = F.linear(activated, down_proj[expert_idx])
            pieces.append(expert_out.to(permute_tokens.dtype))
        if pieces:
            output = torch.cat(pieces, dim=0)
        else:
            output = permute_tokens.new_empty((0, permute_tokens.shape[-1]))
        # Preserve autograd connectivity for empty EP ranks so all-to-all backward runs everywhere.
        return output + permute_tokens * 0


def inkling2_ep_experts_forward(
    experts_mod: nn.Module,
    hidden_states: torch.Tensor,
    top_k_index: torch.Tensor,
    top_k_weights: torch.Tensor,
) -> torch.Tensor:
    """EP-aware forward for ``Inkling2Experts`` preserving exact softcapped SwiGLU math."""
    local_experts = int(experts_mod.gate_up_proj.shape[0])
    num_experts = int(experts_mod.num_experts)
    if local_experts == num_experts:
        return experts_mod._hf_original_forward(hidden_states, top_k_index, top_k_weights)

    from veomni.distributed.moe import dispatch_to_ep_class
    from veomni.distributed.parallel_state import get_parallel_state

    state = get_parallel_state()
    if not state.ep_enabled or local_experts != num_experts // state.ep_size:
        raise ValueError(
            f"Inkling2Experts received sharded weights (local={local_experts}, global={num_experts}) "
            "without matching VeOmni EP state."
        )
    return dispatch_to_ep_class(
        _Inkling2SoftcappedExpertsEP,
        num_experts,
        top_k_weights,
        top_k_index,
        hidden_states,
        experts_mod.gate_up_proj,
        experts_mod.down_proj,
        experts_mod.act_fn,
    )


def _resolve_inkling2_softcap(softcap: float | None) -> float | None:
    if softcap is None:
        return None
    val = float(softcap)
    return val if val > 0.0 else None


def _score_inkling2_with_unsharded_weight(
    flat_hidden: torch.Tensor,
    weight: torch.Tensor,
    bias: torch.Tensor | None,
    request: Any,
    *,
    softcap: float | None,
) -> dict[str, torch.Tensor]:
    """Run bounded-memory softcapped scoring via ``inkling2/chunked_output.py``.

    On SM100 CUDA with unpadded ``V = 200,058`` BF16 logits and no bias or
    entropy request, routes directly into ``_Inkling2FusedSelectedHead``
    (``sm100_selected`` softcap + custom VJP, zero vocab-sized saved tensors).
    Otherwise routes through ``score_chunked_lm_head_rows`` with
    ``torch.utils.checkpoint`` so forward retains zero ``[chunk, V]`` logits
    while preserving exact PyTorch ``F.linear(...).float()`` parity on CPU and
    ``native_veomni``.
    """
    from invariant_kernel.integrations.transformers.inkling2.chunked_output import (
        INKLING2_VOCAB_SIZE,
        score_hidden_rows,
    )
    from invariant_kernel.kernels.common.arch import is_sm100

    cap = _resolve_inkling2_softcap(softcap)
    hidden_dim = int(flat_hidden.shape[-1])
    if (
        bias is None
        and not request.calculate_entropy
        and not request.calculate_sum_pi_squared
        and flat_hidden.is_cuda
        and flat_hidden.dtype is torch.bfloat16
        and hidden_dim >= 64
        and hidden_dim % 64 == 0
        and weight.ndim == 2
        and weight.shape == (INKLING2_VOCAB_SIZE, hidden_dim)
        and weight.dtype in (torch.bfloat16, torch.float32)
        and weight.device == flat_hidden.device
        and is_sm100(flat_hidden.device)
    ):
        return score_hidden_rows(flat_hidden, weight, request, softcap=cap)

    def _native_linear_fp32(h: torch.Tensor, w: torch.Tensor) -> torch.Tensor:
        return F.linear(h, w, bias).float()

    return score_hidden_rows(
        flat_hidden,
        weight,
        request,
        softcap=cap,
        linear=_native_linear_fp32,
    )


def _veomni_inkling2_head_forward(
    self: nn.Module,
    hidden_states: torch.Tensor,
    **kwargs: Any,
) -> Any:
    """Cloudpickle-safe single-crossing FSDP2 LM-head forward for bounded-memory CE/logprobs."""
    scoring = kwargs.pop("_veomni_inkling2_scoring", None)
    if scoring is None:
        return self._veomni_inkling2_dense_head_forward(hidden_states, **kwargs)
    req, softcap = scoring
    return _score_inkling2_with_unsharded_weight(
        hidden_states,
        self.weight,
        getattr(self, "bias", None),
        req,
        softcap=softcap,
    )


def _install_veomni_inkling2_head_scoring_hook(model: nn.Module) -> None:
    """Install single-crossing FSDP2-safe chunked scoring hook on ``model.lm_head``."""
    from types import MethodType

    head = getattr(model, "lm_head", None)
    if head is None or getattr(head, "_veomni_inkling2_chunked_head_installed", False):
        return
    if getattr(head.forward, "__func__", None) is not _veomni_inkling2_head_forward:
        head._veomni_inkling2_dense_head_forward = head.forward
        head.forward = MethodType(_veomni_inkling2_head_forward, head)
    head._veomni_inkling2_chunked_head_installed = True


def _score_flat_hidden_with_lm_head(
    flat_hidden: torch.Tensor,
    lm_head: nn.Linear,
    request: Any,
    *,
    softcap: float,
) -> dict[str, torch.Tensor]:
    """Score valid hidden rows through ``lm_head`` crossing FSDP2 at most once."""
    req_cap = _resolve_inkling2_softcap(softcap)
    if hasattr(lm_head, "_inkling2_dense_head_forward"):
        prev_cap = getattr(lm_head, "_inkling2_output_softcap", None)
        if prev_cap == req_cap:
            return lm_head(flat_hidden, _inkling2_scoring=request)
        lm_head._inkling2_output_softcap = req_cap
        try:
            return lm_head(flat_hidden, _inkling2_scoring=request)
        finally:
            lm_head._inkling2_output_softcap = prev_cap
    if hasattr(lm_head, "_veomni_inkling2_dense_head_forward"):
        return lm_head(flat_hidden, _veomni_inkling2_scoring=(request, req_cap))
    return _score_inkling2_with_unsharded_weight(
        flat_hidden,
        lm_head.weight,
        getattr(lm_head, "bias", None),
        request,
        softcap=req_cap,
    )


def _chunked_softcapped_ce_loss(
    hidden_states: torch.Tensor,
    lm_head: nn.Linear,
    softcap: float,
    *,
    labels: torch.Tensor | None = None,
    shift_labels: torch.Tensor | None = None,
    ignore_index: int = -100,
    num_items_in_batch: torch.Tensor | int | None = None,
    loss_reduction_group: Any | None = None,
    chunk_size: int = INKLING2_DEFAULT_LOSS_CHUNK_SIZE,
) -> torch.Tensor:
    """Bounded-memory chunked FP32 softcapped CE via ``inkling2/chunked_output.py`` (no ``[T, V]`` saved)."""
    from invariant_kernel.integrations.transformers.inkling2.chunked_output import (
        ScoringRequest,
    )

    from ._common import compute_veomni_chunked_ce_loss

    def _score_valid(
        flat_hidden: torch.Tensor,
        valid_indices: torch.Tensor,
        valid_labels: torch.Tensor,
    ) -> torch.Tensor:
        req = ScoringRequest(
            indices=valid_indices,
            labels=valid_labels,
            temperatures=1.0,
            calculate_entropy=False,
            chunk_size=int(chunk_size),
            temperature_is_one=True,
        )
        return _score_flat_hidden_with_lm_head(
            flat_hidden, lm_head, req, softcap=softcap
        )["log_probs"]

    return compute_veomni_chunked_ce_loss(
        hidden_states,
        _score_valid,
        labels=labels,
        shift_labels=shift_labels,
        ignore_index=ignore_index,
        num_items_in_batch=num_items_in_batch,
        loss_reduction_group=loss_reduction_group,
        error_prefix="Inkling-2",
    )


def _chunked_softcapped_log_probs(
    hidden_states: torch.Tensor,
    lm_head: nn.Linear,
    softcap: float,
    *,
    labels: torch.Tensor | None = None,
    shift_labels: torch.Tensor | None = None,
    ignore_index: int = -100,
    compute_entropy: bool = True,
    sp_enabled: bool | None = None,
    chunk_size: int = INKLING2_DEFAULT_LOSS_CHUNK_SIZE,
) -> tuple[torch.Tensor, torch.Tensor | None]:
    """Compute bounded-memory softcapped ``log_probs`` (and optional ``entropy``) via ``chunked_output``."""
    from invariant_kernel.integrations.transformers.inkling2.chunked_output import (
        ScoringRequest,
    )

    from ._common import compute_veomni_chunked_log_probs

    def _score_valid(
        flat_hidden: torch.Tensor,
        valid_indices: torch.Tensor,
        valid_labels: torch.Tensor,
        calc_entropy: bool,
    ) -> dict[str, torch.Tensor]:
        req = ScoringRequest(
            indices=valid_indices,
            labels=valid_labels,
            temperatures=1.0,
            calculate_entropy=bool(calc_entropy),
            chunk_size=int(chunk_size),
            temperature_is_one=True,
        )
        return _score_flat_hidden_with_lm_head(flat_hidden, lm_head, req, softcap=softcap)

    return compute_veomni_chunked_log_probs(
        hidden_states,
        _score_valid,
        labels=labels,
        shift_labels=shift_labels,
        ignore_index=ignore_index,
        compute_entropy=compute_entropy,
        sp_enabled=sp_enabled,
        error_prefix="Inkling-2",
    )


# ---------------------------------------------------------------------------
# VeOmni Subclass Factory & Dynamic MODELING_REGISTRY Registration
# ---------------------------------------------------------------------------


def _normalize_vision_attn_impl(attn_impl: str | None) -> str:
    if not attn_impl:
        return "sdpa"
    val = str(attn_impl).strip().lower()
    if val.startswith("veomni_"):
        val = val[len("veomni_") :]
    if val in ("eager", "sdpa", "flash_attention_2", "flash_attention_3"):
        return val
    return "sdpa"


def _set_config_attn_impl(cfg: Any, attn_impl: str) -> None:
    if cfg is None:
        return
    ops_impl = getattr(cfg, "ops_implementation", None)
    if isinstance(ops_impl, dict):
        ops_impl["attn_implementation"] = attn_impl
    try:
        cfg._attn_implementation = attn_impl
    except Exception:
        pass


def _coerce_inkling2_config_for_init(config: Any, kwargs: dict[str, Any]) -> str:
    """Coerce text ``attn_implementation`` to ``eager`` and return preserved vision attn impl."""
    requested = kwargs.pop("attn_implementation", None)
    vision_cfg = getattr(config, "vision_config", None)
    vision_requested = requested or (
        getattr(vision_cfg, "_attn_implementation", None)
        if vision_cfg is not None
        else getattr(config, "_attn_implementation", None)
    )
    vision_attn = _normalize_vision_attn_impl(vision_requested)

    _set_config_attn_impl(config, "eager")
    text_cfg = getattr(config, "text_config", None)
    if text_cfg is not None:
        _set_config_attn_impl(text_cfg, "eager")
    if vision_cfg is not None:
        _set_config_attn_impl(vision_cfg, "eager")
    return vision_attn


def _patch_inkling2_runtime_submodules(model: nn.Module) -> None:
    """Install EP-aware experts forward and autocast-safe FP32 router forward on an Inkling-2 instance."""
    from types import MethodType

    try:
        from transformers.models.inkling2.modeling_inkling2 import (
            Inkling2Experts,
            Inkling2TopKRouter,
        )
    except ImportError as exc:
        raise RuntimeError(
            "Inkling-2 requires transformers>=5.25.1 with transformers.models.inkling2"
        ) from exc

    for mod in model.modules():
        if isinstance(mod, Inkling2Experts) and not getattr(mod, "_veomni_ep_forward_installed", False):
            mod._hf_original_forward = mod.forward
            mod.forward = MethodType(inkling2_ep_experts_forward, mod)
            mod._veomni_ep_forward_installed = True
        elif isinstance(mod, Inkling2TopKRouter) and not getattr(
            mod, "_veomni_fp32_router_patched", False
        ):
            def _fp32_router_forward(self, hidden_states: torch.Tensor):
                with torch.autocast(device_type=hidden_states.device.type, enabled=False):
                    flat = hidden_states.float().reshape(-1, self.hidden_dim)
                    logits = F.linear(flat, self.weight.float())
                    scores = self.score_fn(logits)
                    bias = self.e_score_correction_bias.to(device=scores.device, dtype=torch.float32)
                    indices = torch.topk(scores + bias, self.top_k, dim=-1, sorted=False).indices
                    weights = scores.gather(1, indices)
                    weights = weights / (weights.sum(dim=-1, keepdim=True) + 1e-20)
                    return logits, weights * self.routed_scaling_factor, indices

            mod.forward = MethodType(_fp32_router_forward, mod)
            mod._veomni_fp32_router_patched = True

    _install_veomni_inkling2_head_scoring_hook(model)


def _build_veomni_inkling2_classes() -> dict[str, type]:
    """Lazily construct VeOmni-compatible subclasses of upstream ``transformers.models.inkling2``."""
    global _CACHED_VEOMNI_INKLING2_CLASSES
    if _CACHED_VEOMNI_INKLING2_CLASSES is not None:
        return _CACHED_VEOMNI_INKLING2_CLASSES

    try:
        from transformers.models.inkling2.modeling_inkling2 import (
            Inkling2BlockAttentionResidual,
            Inkling2CausalLMOutputWithPast,
            Inkling2ForCausalLM,
            Inkling2ForConditionalGeneration,
            Inkling2Model,
            Inkling2ShortConvolution,
            Inkling2TextModel,
            Inkling2TopKRouter,
        )
    except ImportError as exc:
        raise RuntimeError(
            "Inkling-2 requires transformers>=5.25.1 with transformers.models.inkling2"
        ) from exc

    _mp_ignored: tuple[type[nn.Module], ...] = (
        Inkling2BlockAttentionResidual,
        Inkling2TopKRouter,
        Inkling2ShortConvolution,
    )

    class _VeOmniInkling2Mixin:
        _create_checkpoint_tensor_converter = staticmethod(create_inkling2_checkpoint_tensor_converter)
        _convert_fqn_to_index_mapping = staticmethod(convert_inkling2_fqn_to_index_mapping)

        @classmethod
        def _from_config(cls, config, **kwargs):
            vision_attn = _coerce_inkling2_config_for_init(config, kwargs)
            kwargs["attn_implementation"] = "eager"
            model = super()._from_config(config, **kwargs)
            inner = getattr(model, "model", model)
            vision_tower = getattr(inner, "vision_tower", None)
            if vision_tower is not None:
                _set_config_attn_impl(vision_tower.config, vision_attn)
                if getattr(model.config, "vision_config", None) is not None:
                    _set_config_attn_impl(model.config.vision_config, vision_attn)
            _patch_inkling2_runtime_submodules(model)
            return model

        def get_ignore_modules_in_mixed_precision(self) -> tuple[type[nn.Module], ...]:
            return _mp_ignored

    def _lm_head_forward_with_chunked_loss(
        self,
        backbone_outputs: Any,
        *,
        labels: torch.Tensor | None,
        shift_labels: torch.Tensor | None,
        logits_to_keep: int | torch.Tensor,
        return_log_probs: bool,
        kwargs: dict[str, Any],
    ) -> Any:
        try:
            from transformers.modeling_utils import slice_logits_to_keep
        except ImportError:
            def slice_logits_to_keep(tensor: torch.Tensor, keep: int | torch.Tensor) -> torch.Tensor:
                if isinstance(keep, int):
                    return tensor[:, -keep:, :] if keep > 0 else tensor
                return tensor[:, keep, :]

        # Match upstream VeOmni CausalLM semantics: do NOT truncate hidden_states by
        # logits_to_keep on return_log_probs or labels/shift_labels loss paths.
        hidden_states = backbone_outputs.last_hidden_state
        softcap = float(getattr(self.logit_softcap, "softcap", 0.0) or 0.0)
        ignore_index = int(kwargs.get("ignore_index", -100))

        if return_log_probs:
            log_probs, entropy = _chunked_softcapped_log_probs(
                hidden_states,
                self.lm_head,
                softcap,
                labels=labels,
                shift_labels=shift_labels,
                ignore_index=ignore_index,
                compute_entropy=bool(kwargs.get("compute_entropy", True)),
            )
            try:
                from veomni.utils.model_outputs import FusedLinearAuxOutput

                aux = FusedLinearAuxOutput(log_probs=log_probs, entropy=entropy)
            except Exception:
                aux = {"log_probs": log_probs, "entropy": entropy}
            out = Inkling2CausalLMOutputWithPast(
                loss=None,
                logits=None,
                cache=backbone_outputs.cache,
                hidden_states=backbone_outputs.hidden_states,
                attentions=backbone_outputs.attentions,
                image_outputs=getattr(backbone_outputs, "image_outputs", None),
                video_outputs=getattr(backbone_outputs, "video_outputs", None),
                router_logits=getattr(backbone_outputs, "router_logits", None),
            )
            out.fused_linear_aux = aux
            return out

        if labels is not None or shift_labels is not None:
            loss = _chunked_softcapped_ce_loss(
                hidden_states,
                self.lm_head,
                softcap,
                labels=labels,
                shift_labels=shift_labels,
                ignore_index=ignore_index,
                num_items_in_batch=kwargs.get("num_items_in_batch"),
                loss_reduction_group=kwargs.get("loss_reduction_group"),
            )
            out = Inkling2CausalLMOutputWithPast(
                loss=loss,
                logits=None,
                cache=backbone_outputs.cache,
                hidden_states=backbone_outputs.hidden_states,
                attentions=backbone_outputs.attentions,
                image_outputs=getattr(backbone_outputs, "image_outputs", None),
                video_outputs=getattr(backbone_outputs, "video_outputs", None),
                router_logits=getattr(backbone_outputs, "router_logits", None),
            )
            out.fused_linear_aux = None
            return out

        hidden_states = slice_logits_to_keep(hidden_states, logits_to_keep)
        logits = self.lm_head(hidden_states).float()
        logits = self.logit_softcap(logits)
        out = Inkling2CausalLMOutputWithPast(
            loss=None,
            logits=logits,
            cache=backbone_outputs.cache,
            hidden_states=backbone_outputs.hidden_states,
            attentions=backbone_outputs.attentions,
            image_outputs=getattr(backbone_outputs, "image_outputs", None),
            video_outputs=getattr(backbone_outputs, "video_outputs", None),
            router_logits=getattr(backbone_outputs, "router_logits", None),
        )
        out.fused_linear_aux = None
        return out

    class VeOmniInkling2ForConditionalGeneration(_VeOmniInkling2Mixin, Inkling2ForConditionalGeneration):
        def __init__(self, config):
            super().__init__(config)
            _install_veomni_inkling2_head_scoring_hook(self)

        def get_parallel_plan(self):
            return get_inkling2_parallel_plan("model.language_model.")

        def forward(
            self,
            input_ids: torch.LongTensor | None = None,
            pixel_values: torch.Tensor | None = None,
            image_grid_thw: torch.LongTensor | None = None,
            attention_mask: torch.Tensor | None = None,
            position_ids: torch.LongTensor | None = None,
            cache: Any = None,
            inputs_embeds: torch.Tensor | None = None,
            labels: torch.LongTensor | None = None,
            use_cache: bool | None = None,
            logits_to_keep: int | torch.Tensor = 0,
            mm_encoder_outputs: Any = None,
            **kwargs: Any,
        ):
            shift_labels = kwargs.pop("shift_labels", None)
            return_log_probs = bool(kwargs.pop("return_log_probs", False))
            if labels is None and shift_labels is None and not return_log_probs:
                return super().forward(
                    input_ids=input_ids,
                    pixel_values=pixel_values,
                    image_grid_thw=image_grid_thw,
                    attention_mask=attention_mask,
                    position_ids=position_ids,
                    cache=cache,
                    inputs_embeds=inputs_embeds,
                    labels=None,
                    use_cache=use_cache,
                    logits_to_keep=logits_to_keep,
                    mm_encoder_outputs=mm_encoder_outputs,
                    **kwargs,
                )
            backbone_kwargs = {
                k: v
                for k, v in kwargs.items()
                if k not in ("num_items_in_batch", "ignore_index", "loss_reduction_group", "compute_entropy")
            }
            outputs = self.model(
                input_ids=input_ids,
                pixel_values=pixel_values,
                image_grid_thw=image_grid_thw,
                attention_mask=attention_mask,
                position_ids=position_ids,
                cache=cache,
                inputs_embeds=inputs_embeds,
                use_cache=use_cache,
                mm_encoder_outputs=mm_encoder_outputs,
                **backbone_kwargs,
            )
            return _lm_head_forward_with_chunked_loss(
                self,
                outputs,
                labels=labels,
                shift_labels=shift_labels,
                logits_to_keep=logits_to_keep,
                return_log_probs=return_log_probs,
                kwargs=kwargs,
            )

    class VeOmniInkling2ForCausalLM(_VeOmniInkling2Mixin, Inkling2ForCausalLM):
        def __init__(self, config):
            super().__init__(config)
            _install_veomni_inkling2_head_scoring_hook(self)

        def get_parallel_plan(self):
            return get_inkling2_parallel_plan("model.")

        def forward(
            self,
            input_ids: torch.LongTensor | None = None,
            attention_mask: torch.Tensor | None = None,
            position_ids: torch.LongTensor | None = None,
            cache: Any = None,
            inputs_embeds: torch.Tensor | None = None,
            labels: torch.LongTensor | None = None,
            use_cache: bool | None = None,
            logits_to_keep: int | torch.Tensor = 0,
            **kwargs: Any,
        ):
            shift_labels = kwargs.pop("shift_labels", None)
            return_log_probs = bool(kwargs.pop("return_log_probs", False))
            if labels is None and shift_labels is None and not return_log_probs:
                return super().forward(
                    input_ids=input_ids,
                    attention_mask=attention_mask,
                    position_ids=position_ids,
                    cache=cache,
                    inputs_embeds=inputs_embeds,
                    labels=None,
                    use_cache=use_cache,
                    logits_to_keep=logits_to_keep,
                    **kwargs,
                )
            backbone_kwargs = {
                k: v
                for k, v in kwargs.items()
                if k not in ("num_items_in_batch", "ignore_index", "loss_reduction_group", "compute_entropy")
            }
            outputs = self.model(
                input_ids=input_ids,
                attention_mask=attention_mask,
                position_ids=position_ids,
                cache=cache,
                inputs_embeds=inputs_embeds,
                use_cache=use_cache,
                **backbone_kwargs,
            )
            return _lm_head_forward_with_chunked_loss(
                self,
                outputs,
                labels=labels,
                shift_labels=shift_labels,
                logits_to_keep=logits_to_keep,
                return_log_probs=return_log_probs,
                kwargs=kwargs,
            )

    class VeOmniInkling2Model(_VeOmniInkling2Mixin, Inkling2Model):
        def get_parallel_plan(self):
            return get_inkling2_parallel_plan("language_model.")

    class VeOmniInkling2TextModel(_VeOmniInkling2Mixin, Inkling2TextModel):
        def get_parallel_plan(self):
            return get_inkling2_parallel_plan("")

    _CACHED_VEOMNI_INKLING2_CLASSES = {
        "Inkling2ForConditionalGeneration": VeOmniInkling2ForConditionalGeneration,
        "Inkling2ForCausalLM": VeOmniInkling2ForCausalLM,
        "Inkling2Model": VeOmniInkling2Model,
        "Inkling2TextModel": VeOmniInkling2TextModel,
    }
    return _CACHED_VEOMNI_INKLING2_CLASSES


def resolve_veomni_inkling2_model_class(architecture: str | None) -> type:
    """Resolve architecture string to the corresponding VeOmni Inkling-2 subclass."""
    classes = _build_veomni_inkling2_classes()
    arch = str(architecture or "")
    if "ForCausalLM" in arch:
        return classes["Inkling2ForCausalLM"]
    if "TextModel" in arch:
        return classes["Inkling2TextModel"]
    if "ForConditionalGeneration" in arch:
        return classes["Inkling2ForConditionalGeneration"]
    if "Model" in arch:
        return classes["Inkling2Model"]
    return classes["Inkling2ForConditionalGeneration"]


_CALLING_VEOMNI_VERL_COMPAT: bool = False


def register_inkling2_veomni_modeling() -> dict[str, bool]:
    """Idempotently register ``inkling2`` and ``inkling2_text`` into VeOmni and VeRL.

    Safe to call in environments without ``veomni`` or ``transformers.models.inkling2``
    (reports ``registered=False`` without raising). Ensures
    :func:`install_veomni_verl_compat` runs before touching ``verl.workers.engine``
    so VeOmni's ``checkpoint_tensor_loading`` alias is active and ``VL_TYPE2INDEX``
    registers cleanly without missing-module warnings.
    """
    global _CALLING_VEOMNI_VERL_COMPAT
    status = {
        "veomni_registry_inkling2": False,
        "veomni_registry_inkling2_text": False,
        "verl_vl_type_registered": False,
    }

    try:
        from veomni.models.registry import MODELING_REGISTRY
    except Exception:
        return status

    if (
        not _CALLING_VEOMNI_VERL_COMPAT
        and "veomni.models.checkpoint_tensor_loading" not in sys.modules
    ):
        _CALLING_VEOMNI_VERL_COMPAT = True
        try:
            from .compat import install_veomni_verl_compat

            install_veomni_verl_compat()
        except Exception:
            pass
        finally:
            _CALLING_VEOMNI_VERL_COMPAT = False

    existing = set(MODELING_REGISTRY.valid_keys())
    if "inkling2" not in existing:
        MODELING_REGISTRY.register("inkling2")(resolve_veomni_inkling2_model_class)
        status["veomni_registry_inkling2"] = True
    else:
        status["veomni_registry_inkling2"] = True

    if "inkling2_text" not in existing:
        MODELING_REGISTRY.register("inkling2_text")(resolve_veomni_inkling2_model_class)
        status["veomni_registry_inkling2_text"] = True
    else:
        status["veomni_registry_inkling2_text"] = True

    try:
        from verl.workers.engine.veomni import utils as verl_veomni_utils

        vl_map = getattr(verl_veomni_utils, "VL_TYPE2INDEX", None)
        if isinstance(vl_map, dict):
            vl_map.setdefault(
                INKLING2_MODEL_TYPE,
                {
                    "IMAGE_INPUT_INDEX": INKLING2_IMAGE_TOKEN_ID,
                    "VIDEO_INPUT_INDEX": INKLING2_VIDEO_TOKEN_ID,
                },
            )
            status["verl_vl_type_registered"] = INKLING2_MODEL_TYPE in vl_map
    except Exception:
        pass

    return status


__all__ = [
    "INKLING2_DEFAULT_LOSS_CHUNK_SIZE",
    "INKLING2_DEQUANT_EXPERT_CHUNK",
    "INKLING2_IMAGE_TOKEN_ID",
    "INKLING2_MODEL_TYPE",
    "INKLING2_MXFP8_GROUP_SIZE",
    "INKLING2_UE8M0_EXPONENT_BIAS",
    "INKLING2_VIDEO_TOKEN_ID",
    "Inkling2CheckpointTensorConverter",
    "convert_inkling2_checkpoint_key",
    "convert_inkling2_fqn_to_index_mapping",
    "create_inkling2_checkpoint_tensor_converter",
    "deinterleave_dim1",
    "dequantize_mxfp8_to_bf16",
    "freeze_inkling2_vision_tower",
    "get_inkling2_parallel_plan",
    "inkling2_ep_experts_forward",
    "interleave_dim1",
    "is_inkling2_config",
    "is_inkling2_mtp_key",
    "quantize_bf16_to_mxfp8",
    "register_inkling2_veomni_modeling",
    "resolve_veomni_inkling2_model_class",
    "revert_inkling2_checkpoint_key",
    "ue8m0_to_fp32",
]
