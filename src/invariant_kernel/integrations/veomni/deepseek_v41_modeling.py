# Copyright (c) 2026 ByteDance Ltd. and/or its affiliates
# SPDX-License-Identifier: MIT

"""VeOmni modeling registration, blockwise FP8/MXFP4 streaming dequantization, and EP/emb_parallel support for DeepSeek-V4.1-Flash.

Registers ``@MODELING_REGISTRY.register("deepseek_v41")`` (and ``"deepseek_v41_text"``),
``MODEL_CONFIG_REGISTRY``, Hugging Face ``AutoConfig``, and VeRL ``VL_TYPE2INDEX``
dynamically at runtime without forking ``veomni`` or ``transformers``.

Supports both:
- **Official DeepSeek-V4.1-Flash quantized checkpoints** (``32x32`` UE8M0 FP8 dense
  projections, ``1x32`` UE8M0 packed E2M1 MXFP4 per-expert ``w1/w2/w3`` weights,
  ``1x32`` UE8M0 frozen FP8 Engram tables sliced per rank via ``safe_open.get_slice``,
  ``mtp.*`` draft keys skipped unread, and automatic truncation for Tier-B / tiny models), AND
- **Canonical BF16 Hugging Face checkpoints** (both per-expert split and already-fused
  3D ``gate_up_proj`` / ``down_proj`` layouts).
"""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass
import json
import logging
import os
from pathlib import Path
import re
import sys
from typing import Any

import torch
import torch.nn as nn
import torch.nn.functional as F

from invariant_kernel.integrations.transformers.deepseek_v41.chunked_output import (
    ScoringRequest,
    score_hidden_rows,
)
from invariant_kernel.integrations.transformers.deepseek_v41.modeling import (
    DEEPSEEK_V41_IMAGE_TOKEN_ID,
    DeepseekV41Config,
    DeepseekV41ForCausalLM,
    DeepseekV41Gate,
    DeepseekV41Model,
    DeepseekV41ParallelEngramEmbedding,
    DeepseekV41TextConfig,
    DeepseekV41VisionConfig,
    is_deepseek_v41_config,
)

logger = logging.getLogger(__name__)

DEEPSEEK_V41_MODEL_TYPE: str = "deepseek_v41"
DEEPSEEK_V41_TEXT_MODEL_TYPE: str = "deepseek_v41_text"
DEEPSEEK_V41_VIDEO_TOKEN_ID: int = -1
DEEPSEEK_V41_DEFAULT_LOSS_CHUNK_SIZE: int = 2048
DEEPSEEK_V41_QUANT_BLOCK_SIZE: int = 32

# E2M1 FP4 decode table in 4-bit unsigned nibble order (0..15): exact match to
# VeOmni's ``deepseek_v4/checkpoint_tensor_converter.py::_FP4_E2M1_VALUES``.
DSV41_FP4_E2M1_VALUES: tuple[float, ...] = (
    0.0,
    0.5,
    1.0,
    1.5,
    2.0,
    3.0,
    4.0,
    6.0,
    -0.0,
    -0.5,
    -1.0,
    -1.5,
    -2.0,
    -3.0,
    -4.0,
    -6.0,
)
_FP4_MIDPOINTS: tuple[float, ...] = (0.25, 0.75, 1.25, 1.75, 2.5, 3.5, 5.0)
_FP8_E4M3_MAX: float = 448.0
_FP4_E2M1_MAX: float = 6.0
_MIN_AMAX: float = 1e-4

_FLOAT8_DTYPES: tuple[torch.dtype, ...] = tuple(
    dt
    for dt in (
        getattr(torch, name, None)
        for name in (
            "float8_e4m3fn",
            "float8_e5m2",
            "float8_e4m3fnuz",
            "float8_e5m2fnuz",
            "float8_e8m0fnu",
        )
    )
    if dt is not None
)
_QUANTIZED_WEIGHT_DTYPES: tuple[torch.dtype, ...] = _FLOAT8_DTYPES + (torch.int8, torch.uint8)

_LAYER_INDEX_RE = re.compile(r"^(?:model\.)?layers\.(\d+)\.")
_EXPERT_KEY_RE = re.compile(
    r"^(model\.)?layers\.(\d+)\.(?:ffn|mlp)\.experts\.(\d+)\.(w1|w2|w3|gate_proj|up_proj|down_proj)\.(weight|scale|weight_scale_inv)$"
)
_ENGRAM_EMBED_KEY_RE = re.compile(r"^(?:model\.)?layers\.(\d+)\.engram\.embed\.(weight|scale)$")
_QUANTIZABLE_DENSE_WEIGHT_RE = re.compile(
    r"^(?:model\.)?layers\.(\d+)\.(?:"
    r"attn\.(?:wq_a|wq_b|wkv|wo_a|wo_b)|"
    r"attn\.indexer\.wq_b|"
    r"(?:ffn|mlp)\.shared_experts\.w[123]|"
    r"engram\.wkv"
    r")\.(weight|scale|weight_scale_inv)$"
)

_PROJ_TO_CANONICAL: dict[str, str] = {
    "w1": "gate_proj",
    "w2": "down_proj",
    "w3": "up_proj",
    "gate_proj": "gate_proj",
    "down_proj": "down_proj",
    "up_proj": "up_proj",
}

_CACHED_VEOMNI_DEEPSEEK_V41_CLASSES: dict[str, type] | None = None
_CALLING_VEOMNI_VERL_COMPAT: bool = False


# ---------------------------------------------------------------------------
# Bit-Exact Blockwise FP8 (32x32) & Packed MXFP4 (1x32) Dequant / Quant
# ---------------------------------------------------------------------------


def dequantize_dsv41_fp8_blockwise(
    weight: torch.Tensor,
    scale: torch.Tensor,
    *,
    out_dtype: torch.dtype = torch.bfloat16,
    compute_device: torch.device | str | None = None,
) -> torch.Tensor:
    """Dequantize 2D FP8 ``[out, in]`` + ``[out/bo, in/bi]`` UE8M0 block scale -> ``out_dtype``.

    Exact match to VeOmni's ``deepseek_v41.checkpoint_tensor_converter.dequant_fp8_blockwise``
    (supports ``(32, 32)``, ``(1, 32)``, ``(128, 128)``, and scalar scales).
    """
    from invariant_kernel.kernels.common.fp8.mxfp8 import (
        dequantize_fp8_2d_blockwise_to_bf16,
    )

    if weight.ndim != 2:
        raise ValueError(f"Expected 2D FP8 weight, got shape={tuple(weight.shape)}")
    if scale.numel() != 1:
        if scale.ndim != 2:
            raise ValueError(
                f"Expected 2D or scalar FP8 scale, got weight={tuple(weight.shape)}, scale={tuple(scale.shape)}"
            )
        if weight.shape[0] % scale.shape[0] != 0 or weight.shape[1] % scale.shape[1] != 0:
            raise ValueError(
                f"Weight shape {tuple(weight.shape)} not divisible by scale shape {tuple(scale.shape)}"
            )
        out_block = int(weight.shape[0]) // int(scale.shape[0])
        in_block = int(weight.shape[1]) // int(scale.shape[1])
        if in_block not in (32, 128) or out_block not in (1, 32, 128):
            raise ValueError(
                f"Unsupported DeepSeek-V4.1 FP8 block {(out_block, in_block)} "
                f"(weight={tuple(weight.shape)}, scale={tuple(scale.shape)})"
            )
    return dequantize_fp8_2d_blockwise_to_bf16(
        weight,
        scale,
        out_dtype=out_dtype,
        compute_device=compute_device,
        return_on_compute_device=False,
    )


def dequantize_dsv41_mxfp4_blockwise(
    packed: torch.Tensor,
    scale: torch.Tensor,
    *,
    out_dtype: torch.dtype = torch.bfloat16,
    compute_device: torch.device | str | None = None,
) -> torch.Tensor:
    """Dequantize packed 2D E2M1 MXFP4 ``[out, in/2]`` (int8/uint8, low nibble first) + ``[out, in/32]`` UE8M0 -> ``out_dtype``.

    Exact match to VeOmni's ``deepseek_v41.checkpoint_tensor_converter.dequant_fp4_blockwise``.
    """
    from invariant_kernel.kernels.common.fp8.mxfp8 import (
        dequantize_mxfp4_1x32_to_bf16,
    )

    if packed.ndim != 2:
        raise ValueError(f"Expected 2D packed MXFP4 weight, got shape={tuple(packed.shape)}")
    out_dim = int(packed.shape[0])
    in_dim = int(packed.shape[1]) * 2
    if scale.ndim != 2 or int(scale.shape[0]) != out_dim or in_dim % int(scale.shape[1]) != 0:
        raise ValueError(
            f"MXFP4 scale {tuple(scale.shape)} incompatible with unpacked shape {(out_dim, in_dim)}"
        )
    block_cols = in_dim // int(scale.shape[1])
    return dequantize_mxfp4_1x32_to_bf16(
        packed,
        scale,
        block_size=block_cols,
        out_dtype=out_dtype,
        compute_device=compute_device,
        return_on_compute_device=False,
    )


def _ue8m0_scale_and_inv(amax: torch.Tensor, element_max: float) -> tuple[torch.Tensor, torch.Tensor]:
    exp = torch.ceil(torch.log2(amax.clamp_min(_MIN_AMAX) / element_max)).to(torch.int32)
    scale = ((exp + 127).clamp(0, 254) * (1 << 23)).view(torch.float32)
    inv_scale = ((127 - exp).clamp(1, 254) * (1 << 23)).view(torch.float32)
    return scale, inv_scale


def quantize_dsv41_fp8_blockwise(
    weight: torch.Tensor,
    block: tuple[int, int] = (32, 32),
) -> tuple[torch.Tensor, torch.Tensor]:
    """Quantize 2D ``[out, in]`` weight to ``(float8_e4m3fn, float8_e8m0fnu)`` blocks."""
    if weight.ndim != 2:
        raise ValueError(f"Expected 2D weight, got {tuple(weight.shape)}")
    bo, bi = int(block[0]), int(block[1])
    if weight.shape[0] % bo != 0 or weight.shape[1] % bi != 0:
        raise ValueError(f"Weight {tuple(weight.shape)} not divisible by block {(bo, bi)}")
    blocked = weight.float().unflatten(0, (-1, bo)).unflatten(-1, (-1, bi))
    scale, inv_scale = _ue8m0_scale_and_inv(blocked.abs().amax(dim=(1, 3)), _FP8_E4M3_MAX)
    vals = (blocked * inv_scale[:, None, :, None]).clamp(-_FP8_E4M3_MAX, _FP8_E4M3_MAX)
    q = vals.flatten(2, 3).flatten(0, 1).to(torch.float8_e4m3fn)
    return q, scale.to(torch.float8_e8m0fnu)


def quantize_dsv41_mxfp4_blockwise(
    weight: torch.Tensor,
    block: int = 32,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Quantize 2D ``[out, in]`` weight to packed E2M1 MXFP4 ``(int8 [out, in/2], ue8m0 [out, in/block])``."""
    if weight.ndim != 2:
        raise ValueError(f"Expected 2D weight, got {tuple(weight.shape)}")
    if weight.shape[1] % block != 0 or block % 2 != 0:
        raise ValueError(f"Weight {tuple(weight.shape)} not divisible by MXFP4 block={block}")
    blocked = weight.float().unflatten(-1, (-1, block))
    scale, inv_scale = _ue8m0_scale_and_inv(blocked.abs().amax(dim=-1), _FP4_E2M1_MAX)
    values = (blocked * inv_scale[..., None]).flatten(1)
    abs_vals = values.abs()
    midpoints = torch.tensor(_FP4_MIDPOINTS, dtype=torch.float32, device=weight.device)
    codes = torch.bucketize(abs_vals, midpoints).to(torch.uint8)
    odd_ties = (abs_vals == 0.75) | (abs_vals == 1.75) | (abs_vals == 3.5)
    codes = codes + odd_ties.to(torch.uint8)
    codes = codes | (torch.signbit(values).to(torch.uint8) << 3)
    packed = codes[:, 0::2] | (codes[:, 1::2] << 4)
    return packed.view(torch.int8), scale.to(torch.float8_e8m0fnu)


# ---------------------------------------------------------------------------
# Exact DeepSeek-V4.1 Release <-> Live Model Key Mapping
# ---------------------------------------------------------------------------


def is_deepseek_v41_mtp_key(key: str) -> bool:
    """Return True iff ``key`` belongs to the auxiliary DSpark/MTP draft head."""
    cleaned = key.removeprefix("model.")
    return cleaned == "mtp" or cleaned.startswith("mtp.") or ".mtp." in key


def convert_deepseek_v41_checkpoint_key(
    raw_key: str,
    *,
    target_model_prefix: str = "model.",
) -> str:
    """Map an official DeepSeek-V4.1-Flash checkpoint key to its live VeOmni/HF FQN.

    Idempotent on already-converted keys (``model.*``, ``lm_head.weight``).
    Maps flat release keys:
    - ``head.weight`` -> ``lm_head.weight`` (when ``target_model_prefix == "model."``)
    - ``embed.weight`` -> ``{prefix}embed.weight``
    - ``norm.weight`` -> ``{prefix}norm.weight``
    - ``layers.{i}.*`` -> ``{prefix}layers.{i}.*`` (normalizing ``.mlp.`` -> ``.ffn.``)
    - ``vision.*`` / ``aligner.*`` / ``image_{start,newline,end}`` -> ``{prefix}...``
    """
    if is_deepseek_v41_mtp_key(raw_key):
        return raw_key

    key = raw_key
    if key in ("head.weight", "lm_head.weight"):
        return "lm_head.weight" if target_model_prefix else "head.weight"
    if key.startswith("lm_head."):
        return key

    stripped = key.removeprefix("model.")
    if stripped == "embed_tokens.weight":
        stripped = "embed.weight"
    if ".mlp." in stripped and stripped.startswith("layers."):
        stripped = stripped.replace(".mlp.", ".ffn.", 1)

    if stripped.startswith(
        ("embed.", "norm.", "layers.", "vision.", "aligner.")
    ) or stripped in ("image_start", "image_newline", "image_end"):
        return f"{target_model_prefix}{stripped}"

    return key


def revert_deepseek_v41_checkpoint_key(hf_key: str) -> str:
    """Map a live VeOmni/HF DeepSeek-V4.1 FQN back to flat release checkpoint naming."""
    cleaned = hf_key
    for prefix in ("_fsdp_wrapped_module.", "module."):
        while cleaned.startswith(prefix):
            cleaned = cleaned[len(prefix) :]
    if cleaned == "lm_head.weight":
        return "head.weight"
    if cleaned.startswith("model."):
        return cleaned[len("model.") :]
    return cleaned


def _extract_text_layer_index(key: str) -> int | None:
    if ".vision." in key or key.startswith("vision."):
        return None
    m = _LAYER_INDEX_RE.match(key)
    return int(m.group(1)) if m is not None else None


def _weight_name_from_scale_name(name: str) -> str | None:
    if name.endswith(".scale"):
        return name[: -len(".scale")] + ".weight"
    if name.endswith(".weight_scale_inv"):
        return name[: -len(".weight_scale_inv")] + ".weight"
    return None


def _is_engram_embed_key(name: str) -> bool:
    return _ENGRAM_EMBED_KEY_RE.match(name) is not None


# ---------------------------------------------------------------------------
# Runtime Checkpoint Tensor Converter & Zero-OOM Engram / EP Stream Loader
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class _ConvertedTensor:
    name: str
    tensor: torch.Tensor


def _make_converted_tensor(name: str, tensor: torch.Tensor) -> Any:
    try:
        from veomni.models.checkpoint.convert import ConvertedCheckpointTensor

        return ConvertedCheckpointTensor(name=name, tensor=tensor)
    except Exception:
        return _ConvertedTensor(name=name, tensor=tensor)


def _resolve_safetensors_key_map(weights_dir: str | None) -> tuple[dict[str, str], dict[str, str]]:
    """Resolve ``(key -> filename, filename -> full_path)`` for a safetensors directory, or ``({}, {})``."""
    if not weights_dir or not os.path.isdir(weights_dir):
        return {}, {}
    index_path = os.path.join(weights_dir, "model.safetensors.index.json")
    if os.path.isfile(index_path):
        with open(index_path, encoding="utf-8") as f:
            weight_map = json.load(f).get("weight_map", {})
        file_to_path = {
            fname: os.path.join(weights_dir, fname) for fname in set(weight_map.values())
        }
        return dict(weight_map), file_to_path
    single_path = os.path.join(weights_dir, "model.safetensors")
    if os.path.isfile(single_path):
        from safetensors import safe_open

        with safe_open(single_path, framework="pt", device="cpu") as f:
            key_to_file = {k: "model.safetensors" for k in f.keys()}
        return key_to_file, {"model.safetensors": single_path}
    return {}, {}


def _slice_and_pad_engram_rows(
    tensor: torch.Tensor,
    *,
    vocab_start: int,
    vocab_end: int,
    part_num_embeddings: int,
    is_scale: bool,
) -> torch.Tensor:
    """Slice ``[vocab_start:vocab_end]`` and pad trailing rows to ``part_num_embeddings`` if needed."""
    total_rows = int(tensor.shape[0])
    if total_rows == part_num_embeddings and vocab_start == 0 and vocab_end == part_num_embeddings:
        return tensor.contiguous()
    if total_rows < vocab_end:
        raise ValueError(
            f"Engram checkpoint table dim0={total_rows} smaller than requested vocab_end={vocab_end}"
        )
    sliced = tensor[vocab_start:vocab_end].contiguous()
    if int(sliced.shape[0]) == part_num_embeddings:
        return sliced
    pad_rows = part_num_embeddings - int(sliced.shape[0])
    if pad_rows < 0:
        raise ValueError(
            f"Engram slice rows {sliced.shape[0]} exceeds part_num_embeddings={part_num_embeddings}"
        )
    if is_scale:
        pad = torch.full(
            (pad_rows, *sliced.shape[1:]),
            127,
            dtype=torch.uint8,
            device=sliced.device,
        ).view(sliced.dtype)
    else:
        pad = torch.zeros((pad_rows, *sliced.shape[1:]), dtype=sliced.dtype, device=sliced.device)
    return torch.cat([sliced, pad], dim=0).contiguous()


def _read_engram_slice_from_file(
    shard_path: str,
    raw_key: str,
    *,
    vocab_start: int,
    vocab_end: int,
    part_num_embeddings: int,
    is_scale: bool,
) -> torch.Tensor:
    """Read ONLY ``[vocab_start:vocab_end]`` of a frozen FP8 Engram table directly from disk."""
    from safetensors import safe_open

    with safe_open(shard_path, framework="pt", device="cpu") as f:
        sl = f.get_slice(raw_key)
        real_shape = tuple(int(s) for s in sl.get_shape())
        if not real_shape or real_shape[0] < vocab_end:
            raise RuntimeError(
                f"Engram shard '{raw_key}' has shape {real_shape}, cannot slice [{vocab_start}:{vocab_end}]"
            )
        sliced = sl[vocab_start:vocab_end].contiguous()
    if int(sliced.shape[0]) == part_num_embeddings:
        return sliced
    pad_rows = part_num_embeddings - int(sliced.shape[0])
    if is_scale:
        pad = torch.full(
            (pad_rows, *sliced.shape[1:]), 127, dtype=torch.uint8
        ).view(sliced.dtype)
    else:
        pad = torch.zeros((pad_rows, *sliced.shape[1:]), dtype=sliced.dtype)
    return torch.cat([sliced, pad], dim=0).contiguous()


class DeepseekV41CheckpointTensorConverter:
    """VeOmni ``CheckpointTensorConverter`` for DeepSeek-V4.1-Flash checkpoints.

    Handles:
    1. Skipping ``mtp.*`` draft weights and truncated layers (``layer_idx >= num_hidden_layers``)
       without reading them from disk.
    2. Direct local-slice streaming (``resolve_direct_target``) for unquantized dense parameters
       and non-Engram buffers (``embed.weight``, ``head.weight -> lm_head.weight``, ``norm.weight``,
       ``vision.*``, ``aligner.*``, ``hc_*``, ``compressor.*``, ``indexer.{wk,k_norm,weights_proj}``,
       ``gate.*``, ``engram.{q_weight,k_weight}``).
    3. On-the-fly ``32x32`` UE8M0 FP8 -> BF16 dequantization for quantized dense projections
       (``wq_a``, ``wq_b``, ``wkv``, ``wo_a``, ``wo_b``, ``indexer.wq_b``, ``shared_experts.w1/2/3``,
       ``engram.wkv``), with clean pass-through when already BF16.
    4. FSDP x EP per-expert local streaming (``fused_expert_target`` + ``for_expert_range``)
       reading ONLY this rank's local routed experts, dequantizing ``1x32`` packed MXFP4 -> BF16
       (or passing BF16 directly), and stacking ``gate_up_proj [E_local, 2*I, H]`` &
       ``down_proj [E_local, H, I]``.
    5. Zero-OOM ``emb_parallel`` Engram loading: when ``weights_dir`` is available on disk,
       skips full-table reads of ``layers.*.engram.embed.{weight,scale}`` during shard scanning
       and loads ONLY each rank's ``[vocab_start:vocab_end]`` slice via ``safe_open.get_slice()``
       in ``finalize()`` (and slices in memory when converting non-file-backed tensors).
    """

    model_name: str = "DeepseekV41"

    def __init__(
        self,
        *,
        num_hidden_layers: int,
        num_experts: int,
        expert_offset: int = 0,
        target_model_prefix: str = "model.",
        out_dtype: torch.dtype = torch.bfloat16,
        engram_slices: Mapping[str, tuple[int, int, int]] | None = None,
        weights_dir: str | None = None,
        compute_device: torch.device | str | None = None,
    ) -> None:
        self.num_hidden_layers = int(num_hidden_layers)
        self.num_experts = int(num_experts)
        self.expert_offset = int(expert_offset)
        self.target_model_prefix = str(target_model_prefix)
        self.out_dtype = out_dtype
        self.engram_slices: dict[str, tuple[int, int, int]] = dict(engram_slices or {})
        self.weights_dir: str | None = str(weights_dir) if weights_dir else None
        self.compute_device = compute_device

        self._key_to_file, self._file_to_path = _resolve_safetensors_key_map(self.weights_dir)
        self._has_scale_keys: bool = any(
            (k.endswith(".scale") or k.endswith(".weight_scale_inv"))
            and not _is_engram_embed_key(k)
            for k in self._key_to_file
        )

        # Pending (weight, scale) pairs keyed by converted weight FQN.
        self._scaled_pairs: dict[str, dict[str, Any]] = {}
        # Per-expert local stacking buffers: {(layer_prefix, proj_name): {local_e: tensor}}
        self._expert_buffer: dict[tuple[str, str], dict[int, torch.Tensor]] = {}
        # Gate/up merge buffer: {layer_prefix: {"gate_proj": stacked, "up_proj": stacked}}
        self._stacked_buffer: dict[str, dict[str, torch.Tensor]] = {}
        # Deferred Engram embed slices to read via safe_open.get_slice in finalize():
        # {dest_fqn: raw_key}
        self._deferred_engram: dict[str, str] = {}
        self._skipped_count: int = 0

    def _map_key(self, name: str) -> str:
        return convert_deepseek_v41_checkpoint_key(
            name, target_model_prefix=self.target_model_prefix
        )

    def _can_defer_engram_slice(self, raw_key: str) -> bool:
        if not self._key_to_file or not _is_engram_embed_key(raw_key):
            return False
        dest = self._map_key(raw_key)
        if dest not in self.engram_slices:
            return False
        return raw_key in self._key_to_file

    def should_skip_without_loading(self, name: str) -> bool:
        if is_deepseek_v41_mtp_key(name):
            return True
        mapped = self._map_key(name)
        layer_idx = _extract_text_layer_index(mapped)
        if layer_idx is not None and layer_idx >= self.num_hidden_layers:
            return True
        if self._can_defer_engram_slice(name):
            return True
        return False

    def record_skip_without_loading(self, name: str) -> None:
        if self._can_defer_engram_slice(name):
            dest = self._map_key(name)
            self._deferred_engram[dest] = name
        self._skipped_count += 1

    def fused_expert_target(self, name: str) -> tuple[str, int] | None:
        """Map a per-expert weight or scale key to ``(fused_param_fqn, global_expert_id)``."""
        if is_deepseek_v41_mtp_key(name):
            return None
        mapped = self._map_key(name)
        layer_idx = _extract_text_layer_index(mapped)
        if layer_idx is not None and layer_idx >= self.num_hidden_layers:
            return None
        m = _EXPERT_KEY_RE.match(mapped)
        if m is None:
            return None
        prefix_opt, layer_str, expert_str, proj_raw, _leaf = m.groups()
        prefix = prefix_opt or ""
        canonical = _PROJ_TO_CANONICAL[proj_raw]
        fused_name = "down_proj" if canonical == "down_proj" else "gate_up_proj"
        return (f"{prefix}layers.{layer_str}.ffn.experts.{fused_name}", int(expert_str))

    def for_expert_range(self, start: int, num_local: int) -> DeepseekV41CheckpointTensorConverter:
        """Return a rank-local per-expert converter for ``[start, start + num_local)``."""
        if start < 0 or num_local <= 0 or start + num_local > self.num_experts:
            raise ValueError(
                f"Expert range [{start}, {start + num_local}) outside [0, {self.num_experts})"
            )
        return DeepseekV41CheckpointTensorConverter(
            num_hidden_layers=self.num_hidden_layers,
            num_experts=num_local,
            expert_offset=self.expert_offset + start,
            target_model_prefix=self.target_model_prefix,
            out_dtype=self.out_dtype,
            engram_slices=None,
            weights_dir=None,
            compute_device=self.compute_device,
        )

    def _is_quantizable_dense_key(self, name: str) -> bool:
        m = _QUANTIZABLE_DENSE_WEIGHT_RE.match(name)
        if m is None:
            return False
        leaf = m.group(2)
        if leaf in ("scale", "weight_scale_inv"):
            return True
        if self._key_to_file:
            return self._has_scale_keys
        return True

    def resolve_direct_target(self, name: str) -> tuple[str, int | None] | None:
        """Return ``(dest_hf_fqn, None)`` for unquantized dense params & non-Engram buffers."""
        if self.should_skip_without_loading(name):
            return None
        if self.fused_expert_target(name) is not None:
            return None
        if _is_engram_embed_key(name):
            return None
        if self._is_quantizable_dense_key(name):
            return None
        mapped = self._map_key(name)
        if mapped.endswith((".scale", ".weight_scale_inv")):
            return None
        if mapped != name:
            return (mapped, None)
        return None

    def can_handle(self, name: str) -> bool:
        if self.should_skip_without_loading(name):
            return True
        if self.fused_expert_target(name) is not None:
            return True
        if _is_engram_embed_key(name):
            return True
        if self._is_quantizable_dense_key(name):
            return True
        mapped = self._map_key(name)
        if mapped.endswith((".scale", ".weight_scale_inv")):
            return True
        return mapped != name

    def _resolve_compute_device(self) -> torch.device | None:
        if self.compute_device is not None:
            return torch.device(self.compute_device)
        if torch.cuda.is_available() and torch.cuda.is_initialized():
            return torch.device("cuda", torch.cuda.current_device())
        return None

    def convert(self, name: str, tensor: torch.Tensor) -> Any | None:
        if is_deepseek_v41_mtp_key(name):
            self.record_skip_without_loading(name)
            return None

        mapped = self._map_key(name)
        layer_idx = _extract_text_layer_index(mapped)
        if layer_idx is not None and layer_idx >= self.num_hidden_layers:
            self.record_skip_without_loading(name)
            return None

        # Frozen FP8 Engram tables (non-deferred / in-memory conversion path).
        if _is_engram_embed_key(mapped):
            is_scale = mapped.endswith(".scale")
            slice_spec = self.engram_slices.get(mapped)
            if slice_spec is not None:
                vs, ve, part_n = slice_spec
                tensor = _slice_and_pad_engram_rows(
                    tensor,
                    vocab_start=vs,
                    vocab_end=ve,
                    part_num_embeddings=part_n,
                    is_scale=is_scale,
                )
            return _make_converted_tensor(mapped, tensor)

        # Scale companion for FP8 dense or MXFP4 per-expert weights.
        weight_for_scale = _weight_name_from_scale_name(mapped)
        if weight_for_scale is not None:
            return self._buffer_scaled_part(weight_for_scale, "scale", tensor, is_expert_fp4=False)

        # Quantized weight (FP8 dense or packed int8/uint8 MXFP4 expert).
        if mapped.endswith(".weight") and tensor.dtype in _QUANTIZED_WEIGHT_DTYPES:
            is_expert_fp4 = (
                tensor.dtype in (torch.int8, torch.uint8)
                and _EXPERT_KEY_RE.match(mapped) is not None
            )
            return self._buffer_scaled_part(mapped, "weight", tensor, is_expert_fp4=is_expert_fp4)

        return self._emit_or_stack_weight(mapped, tensor)

    def _buffer_scaled_part(
        self,
        weight_fqn: str,
        role: str,
        tensor: torch.Tensor,
        *,
        is_expert_fp4: bool,
    ) -> Any | None:
        entry = self._scaled_pairs.setdefault(weight_fqn, {})
        entry[role] = tensor
        if role == "weight":
            entry["is_expert_fp4"] = bool(is_expert_fp4)
        if "weight" not in entry or "scale" not in entry:
            return None

        w = entry["weight"]
        s = entry["scale"]
        fp4_flag = bool(entry.get("is_expert_fp4", False))
        del self._scaled_pairs[weight_fqn]

        dev = self._resolve_compute_device()
        if fp4_flag:
            deq = dequantize_dsv41_mxfp4_blockwise(
                w, s, out_dtype=self.out_dtype, compute_device=dev
            )
        else:
            deq = dequantize_dsv41_fp8_blockwise(
                w, s, out_dtype=self.out_dtype, compute_device=dev
            )
        return self._emit_or_stack_weight(weight_fqn, deq)

    def _emit_or_stack_weight(self, mapped_name: str, tensor: torch.Tensor) -> Any | None:
        m = _EXPERT_KEY_RE.match(mapped_name)
        if m is None:
            return _make_converted_tensor(mapped_name, tensor)

        prefix_opt, layer_str, expert_str, proj_raw, _leaf = m.groups()
        prefix = prefix_opt or ""
        layer_prefix = f"{prefix}layers.{layer_str}.ffn"
        proj_name = _PROJ_TO_CANONICAL[proj_raw]
        global_e = int(expert_str)
        local_e = global_e - self.expert_offset
        if not (0 <= local_e < self.num_experts):
            raise ValueError(
                f"{mapped_name}: expert {global_e} outside local range "
                f"[{self.expert_offset}, {self.expert_offset + self.num_experts})"
            )

        buf_key = (layer_prefix, proj_name)
        bucket = self._expert_buffer.setdefault(buf_key, {})
        bucket[local_e] = tensor.to(self.out_dtype) if tensor.dtype != self.out_dtype else tensor
        if len(bucket) < self.num_experts:
            return None

        stacked = torch.stack([bucket[i] for i in range(self.num_experts)], dim=0)
        del self._expert_buffer[buf_key]

        if proj_name == "down_proj":
            return _make_converted_tensor(f"{layer_prefix}.experts.down_proj", stacked)

        layer_stack = self._stacked_buffer.setdefault(layer_prefix, {})
        layer_stack[proj_name] = stacked
        if "gate_proj" in layer_stack and "up_proj" in layer_stack:
            gate = layer_stack.pop("gate_proj")
            up = layer_stack.pop("up_proj")
            if not layer_stack:
                del self._stacked_buffer[layer_prefix]
            merged = torch.cat([gate, up], dim=1)  # [E_local, 2*I, H]
            return _make_converted_tensor(f"{layer_prefix}.experts.gate_up_proj", merged)
        return None

    def finalize(self) -> list[Any]:
        errors: list[str] = []
        if self._expert_buffer:
            unflushed = {k: len(v) for k, v in self._expert_buffer.items()}
            errors.append(
                f"unflushed per-expert buffers (expected {self.num_experts}): {unflushed}"
            )
        if self._stacked_buffer:
            unflushed = {k: sorted(v.keys()) for k, v in self._stacked_buffer.items()}
            errors.append(f"unflushed gate/up expert buffers: {unflushed}")
        if self._scaled_pairs:
            dangling = {k: sorted(v.keys()) for k, v in self._scaled_pairs.items()}
            errors.append(f"incomplete quantized weight/scale pairs: {dangling}")
        if errors:
            self._expert_buffer.clear()
            self._stacked_buffer.clear()
            self._scaled_pairs.clear()
            raise RuntimeError(
                "DeepseekV41CheckpointTensorConverter: incomplete checkpoint detected. "
                + "; ".join(errors)
            )

        out: list[Any] = []
        if self._deferred_engram:
            for dest_fqn, raw_key in sorted(self._deferred_engram.items()):
                fname = self._key_to_file[raw_key]
                shard_path = self._file_to_path[fname]
                vs, ve, part_n = self.engram_slices[dest_fqn]
                sliced = _read_engram_slice_from_file(
                    shard_path,
                    raw_key,
                    vocab_start=vs,
                    vocab_end=ve,
                    part_num_embeddings=part_n,
                    is_scale=dest_fqn.endswith(".scale"),
                )
                out.append(_make_converted_tensor(dest_fqn, sliced))
            self._deferred_engram.clear()
        return out


def _collect_engram_slices(model: nn.Module) -> dict[str, tuple[int, int, int]]:
    """Inspect all ``DeepseekV41ParallelEngramEmbedding`` buffers on ``model``."""
    slices: dict[str, tuple[int, int, int]] = {}
    for mod_name, mod in model.named_modules():
        if isinstance(mod, DeepseekV41ParallelEngramEmbedding):
            prefix = f"{mod_name}." if mod_name else ""
            spec = (int(mod.vocab_start_idx), int(mod.vocab_end_idx), int(mod.part_num_embeddings))
            slices[f"{prefix}weight"] = spec
            slices[f"{prefix}scale"] = spec
    return slices


def create_deepseek_v41_checkpoint_tensor_converter(
    model: nn.Module,
) -> DeepseekV41CheckpointTensorConverter:
    """Factory bound to ``_create_checkpoint_tensor_converter`` on VeOmni DeepSeek-V4.1 classes."""
    cfg = getattr(model, "config", None)
    tcfg = cfg.get_text_config() if cfg is not None and hasattr(cfg, "get_text_config") else cfg
    num_hidden_layers = int(getattr(tcfg, "num_hidden_layers", 40))
    num_experts = int(getattr(tcfg, "n_routed_experts", getattr(tcfg, "num_local_experts", 384)))
    has_outer_model = hasattr(model, "model") and hasattr(model, "lm_head")
    target_prefix = "model." if has_outer_model else ""
    weights_dir = (
        getattr(cfg, "_dsv41_source_path", None) or getattr(cfg, "_name_or_path", None)
        if cfg is not None
        else None
    )
    if weights_dir and not os.path.isdir(str(weights_dir)):
        weights_dir = None
    return DeepseekV41CheckpointTensorConverter(
        num_hidden_layers=num_hidden_layers,
        num_experts=num_experts,
        target_model_prefix=target_prefix,
        engram_slices=_collect_engram_slices(model),
        weights_dir=weights_dir,
    )


def convert_deepseek_v41_fqn_to_index_mapping(
    fqn_to_index_mapping: Mapping[str, int],
    *,
    model: nn.Module | None = None,
) -> dict[str, int]:
    """Rewrite a DeepSeek-V4.1 safetensors index mapping to live VeOmni FQNs."""
    num_layers: int | None = None
    target_prefix = "model."
    if model is not None:
        cfg = getattr(model, "config", None)
        tcfg = cfg.get_text_config() if cfg is not None and hasattr(cfg, "get_text_config") else cfg
        if tcfg is not None and hasattr(tcfg, "num_hidden_layers"):
            num_layers = int(tcfg.num_hidden_layers)
        if not (hasattr(model, "model") and hasattr(model, "lm_head")):
            target_prefix = ""

    out: dict[str, int] = {}
    for raw_key, shard_idx in fqn_to_index_mapping.items():
        if is_deepseek_v41_mtp_key(raw_key):
            continue
        hf_key = convert_deepseek_v41_checkpoint_key(raw_key, target_model_prefix=target_prefix)
        if num_layers is not None:
            layer_idx = _extract_text_layer_index(hf_key)
            if layer_idx is not None and layer_idx >= num_layers:
                continue
        # Keep engram.embed.scale (live persistent buffer), drop quant weight scales.
        if hf_key.endswith((".scale", ".weight_scale_inv")) and not _is_engram_embed_key(hf_key):
            continue
        m = _EXPERT_KEY_RE.match(hf_key)
        if m is not None:
            prefix_opt, layer_str, _exp_str, proj_raw, _leaf = m.groups()
            prefix = prefix_opt or ""
            fused = "down_proj" if _PROJ_TO_CANONICAL[proj_raw] == "down_proj" else "gate_up_proj"
            out[f"{prefix}layers.{layer_str}.ffn.experts.{fused}"] = int(shard_idx)
            continue
        out[hf_key] = int(shard_idx)
    return out


@torch.no_grad()
def load_deepseek_v41_engram_shards(
    model: nn.Module,
    weights_path: str | Path,
    *,
    device: torch.device | str | None = None,
) -> dict[str, tuple[int, int]]:
    """Directly load each rank's ``[vocab_start:vocab_end]`` FP8 Engram slice from safetensors."""
    key_to_file, file_to_path = _resolve_safetensors_key_map(str(weights_path))
    if not key_to_file:
        raise ValueError(f"No safetensors checkpoint found under {weights_path!r}")

    loaded: dict[str, tuple[int, int]] = {}
    for mod_name, mod in model.named_modules():
        if not isinstance(mod, DeepseekV41ParallelEngramEmbedding):
            continue
        vs, ve, part_n = int(mod.vocab_start_idx), int(mod.vocab_end_idx), int(mod.part_num_embeddings)
        for leaf in ("weight", "scale"):
            fqn = f"{mod_name}.{leaf}" if mod_name else leaf
            raw_candidates = (revert_deepseek_v41_checkpoint_key(fqn), fqn)
            raw_key = next((k for k in raw_candidates if k in key_to_file), None)
            if raw_key is None:
                continue
            shard_path = file_to_path[key_to_file[raw_key]]
            sliced = _read_engram_slice_from_file(
                shard_path,
                raw_key,
                vocab_start=vs,
                vocab_end=ve,
                part_num_embeddings=part_n,
                is_scale=(leaf == "scale"),
            )
            dst_dev = torch.device(device) if device is not None else mod._buffers[leaf].device
            if dst_dev.type == "meta":
                dst_dev = torch.device("cpu")
            mod._buffers[leaf] = sliced.to(device=dst_dev)
            loaded[fqn] = (vs, ve)
    return loaded


# ---------------------------------------------------------------------------
# Parallel Plan, emb_parallel Wiring, & Vision/Engram Freezing
# ---------------------------------------------------------------------------


def get_deepseek_v41_parallel_plan(prefix: str = "model.") -> Any:
    """Build a VeOmni ``ParallelPlan`` sharding DeepSeek-V4.1 3D routed experts on ``Shard(0)``."""
    from torch.distributed.tensor import Shard
    from veomni.distributed.parallel_plan import ParallelPlan

    norm_prefix = prefix if (not prefix or prefix.endswith(".")) else f"{prefix}."
    ep_plan = {
        f"{norm_prefix}layers.*.ffn.experts.gate_up_proj": Shard(0),
        f"{norm_prefix}layers.*.ffn.experts.down_proj": Shard(0),
    }
    return ParallelPlan(extra_parallel_plan={"ep": ep_plan})


def resolve_veomni_emb_parallel_state() -> tuple[int, int, Any | None]:
    """Resolve VeOmni ``emb_parallel`` group ``(world_size, rank, group)`` for Engram sharding.

    Uses ``dp_shard_group`` (FSDP shard axis) when initialized so 32-GPU FSDP32 x EP8
    automatically shards the ``188.8 GiB`` frozen FP8 Engram tables 32-way (``5.9 GiB/GPU``),
    8-GPU FSDP8 x EP8 shards 8-way (``11.8 GiB/GPU`` on Tier-B), and 2-GPU FSDP2 x EP2
    shards 2-way with exact ``0-ULP`` ``mode="all_to_all"`` parity across arbitrary per-rank
    batches. Falls back to ``ep_group`` or ``WORLD`` when ``dp_shard_group`` is absent.
    """
    try:
        from veomni.distributed import parallel_state

        if parallel_state.is_parallel_state_initialized():
            ps = parallel_state.get_parallel_state()
            if ps is not None:
                dp_shard_size = int(getattr(ps, "dp_shard_size", 1) or 1)
                dp_shard_group = getattr(ps, "dp_shard_group", None)
                if dp_shard_size > 1 and dp_shard_group is not None:
                    dp_shard_rank = int(getattr(ps, "dp_shard_rank", torch.distributed.get_rank(dp_shard_group)))
                    return dp_shard_size, dp_shard_rank, dp_shard_group
                if getattr(ps, "ep_enabled", False) and int(getattr(ps, "ep_size", 1) or 1) > 1:
                    return int(ps.ep_size), int(ps.ep_rank), ps.ep_group
    except Exception:
        pass
    if torch.distributed.is_available() and torch.distributed.is_initialized():
        ws = torch.distributed.get_world_size()
        if ws > 1:
            return ws, torch.distributed.get_rank(), None
    return 1, 0, None


def configure_deepseek_v41_emb_parallel(
    model: nn.Module,
    *,
    emb_group: Any = None,
    emb_rank: int | None = None,
    emb_world_size: int | None = None,
    sharded_mode: str = "all_to_all",
) -> dict[str, int]:
    """Configure all ``DeepseekV41ParallelEngramEmbedding`` tables on ``model`` for sharded lookup."""
    if emb_world_size is None or emb_rank is None:
        ws, rk, grp = resolve_veomni_emb_parallel_state()
        if emb_world_size is None:
            emb_world_size = ws
        if emb_rank is None:
            emb_rank = rk
        if emb_group is None:
            emb_group = grp

    configured = 0
    for mod in model.modules():
        if isinstance(mod, DeepseekV41ParallelEngramEmbedding):
            mod.configure_emb_parallel(
                emb_group=emb_group,
                emb_rank=int(emb_rank),
                emb_world_size=int(emb_world_size),
                sharded_mode=sharded_mode,
                reallocate=True,
            )
            configured += 1
    return {
        "engram_tables_configured": configured,
        "emb_world_size": int(emb_world_size),
        "emb_rank": int(emb_rank),
    }


def relocate_deepseek_v41_engram_buffers_to_device(
    model: nn.Module,
    device: torch.device | str,
) -> int:
    """Move frozen FP8 Engram buffers to ``device`` while preserving ``float8_e4m3fn`` / ``float8_e8m0fnu``."""
    dst = torch.device(device)
    moved = 0
    for mod in model.modules():
        if isinstance(mod, DeepseekV41ParallelEngramEmbedding):
            for key in ("weight", "scale"):
                buf = mod._buffers.get(key)
                if buf is not None and not buf.is_meta and buf.device != dst:
                    mod._buffers[key] = buf.to(device=dst)
                    moved += 1
    return moved


def freeze_deepseek_v41_vision_and_engram(
    module: nn.Module,
    *,
    train_vision_projector: bool = True,
) -> dict[str, int]:
    """Freeze 32L ViT backbone (``vision.*``) symmetrically; keep ``aligner`` + delimiters trainable when requested.

    Frozen FP8 Engram tables (``*.engram.embed.*``) are persistent buffers (already outside
    ``named_parameters()``), while trainable Engram projections (``wkv``, ``q_weight``,
    ``k_weight``) remain trainable.
    """
    inner = getattr(module, "model", module)
    vision = getattr(inner, "vision", None)
    if vision is None:
        vision = getattr(module, "vision", None)
    aligner = getattr(inner, "aligner", None)
    if aligner is None:
        aligner = getattr(module, "aligner", None)

    frozen_vit = 0
    if vision is not None and hasattr(vision, "requires_grad_"):
        vision.requires_grad_(False)
        vision.eval()
        frozen_vit = sum(int(p.numel()) for p in vision.parameters())

    trainable_aligner = 0
    if aligner is not None and hasattr(aligner, "requires_grad_"):
        aligner.requires_grad_(bool(train_vision_projector))
        if train_vision_projector:
            aligner.train()
            trainable_aligner += sum(int(p.numel()) for p in aligner.parameters())
        else:
            aligner.eval()

    for delim_name in ("image_start", "image_newline", "image_end"):
        param = getattr(inner, delim_name, None)
        if isinstance(param, nn.Parameter):
            param.requires_grad_(bool(train_vision_projector))
            if train_vision_projector:
                trainable_aligner += int(param.numel())

    engram_buf_elems = 0
    for mod in module.modules():
        if isinstance(mod, DeepseekV41ParallelEngramEmbedding):
            engram_buf_elems += int(mod.weight.numel()) + int(mod.scale.numel())

    return {
        "frozen_vision_backbone_parameters": frozen_vit,
        "trainable_vision_projector_parameters": trainable_aligner,
        "frozen_engram_buffer_elements": engram_buf_elems,
    }


# ---------------------------------------------------------------------------
# Chunked FP32 LM-Head Loss & Log-Probs (Bounded Memory for V=129280)
# ---------------------------------------------------------------------------


def _veomni_deepseek_v41_head_forward(
    self: nn.Module,
    hidden_states: torch.Tensor,
    **kwargs: Any,
) -> Any:
    """Cloudpickle-safe single-crossing FSDP2 LM-head forward for bounded-memory CE/logprobs."""
    req = kwargs.pop("_veomni_deepseek_v41_scoring", None)
    if req is None:
        return self._veomni_deepseek_v41_dense_head_forward(hidden_states, **kwargs)
    return score_hidden_rows(hidden_states, self.weight, req)


def _install_veomni_deepseek_v41_head_scoring_hook(model: nn.Module) -> None:
    """Install single-crossing FSDP2-safe chunked scoring hook on ``model.lm_head``."""
    from types import MethodType

    head = getattr(model, "lm_head", None)
    if head is None or getattr(head, "_veomni_deepseek_v41_chunked_head_installed", False):
        return
    if getattr(head.forward, "__func__", None) is not _veomni_deepseek_v41_head_forward:
        head._veomni_deepseek_v41_dense_head_forward = head.forward
        head.forward = MethodType(_veomni_deepseek_v41_head_forward, head)
    head._veomni_deepseek_v41_chunked_head_installed = True


def _resolve_deepseek_temp_for_rows(
    temperature: torch.Tensor | float | None,
    valid_indices: torch.Tensor,
    n_hidden_rows: int,
) -> torch.Tensor | float | None:
    if temperature is None or not isinstance(temperature, torch.Tensor):
        return temperature
    n_valid = int(valid_indices.numel())
    flat_t = temperature.reshape(-1)
    if n_hidden_rows == 0 and flat_t.numel() == 0:
        return 1.0
    if flat_t.numel() == 1:
        return flat_t.expand(n_valid).contiguous() if n_valid > 0 else flat_t[:0]
    if flat_t.numel() == n_valid:
        return flat_t
    if flat_t.numel() == n_hidden_rows:
        return flat_t.index_select(0, valid_indices)
    raise ValueError(
        f"DeepSeek-V4.1 temperature tensor has {flat_t.numel()} elements; "
        f"expected 1, n_valid ({n_valid}), or n_hidden_rows ({n_hidden_rows})"
    )


def _score_flat_hidden_with_lm_head(
    flat_hidden: torch.Tensor,
    lm_head: nn.Linear,
    request: ScoringRequest,
) -> dict[str, torch.Tensor]:
    """Score selected hidden rows through ``lm_head`` via bounded-memory SM100 chunked output."""
    if hasattr(lm_head, "_deepseek_v41_dense_head_forward"):
        # Cross the FSDP2-wrapped `lm_head` module boundary so FSDP2 unshards/reshards cleanly.
        return lm_head(flat_hidden, _deepseek_v41_scoring=request)
    if hasattr(lm_head, "_veomni_deepseek_v41_dense_head_forward"):
        return lm_head(flat_hidden, _veomni_deepseek_v41_scoring=request)
    return score_hidden_rows(flat_hidden, lm_head.weight, request)


def _chunked_ce_loss(
    hidden_states: torch.Tensor,
    lm_head: nn.Linear,
    *,
    labels: torch.Tensor | None = None,
    shift_labels: torch.Tensor | None = None,
    ignore_index: int = -100,
    num_items_in_batch: torch.Tensor | int | None = None,
    loss_reduction_group: Any | None = None,
    temperature: torch.Tensor | float | None = None,
    chunk_size: int = DEEPSEEK_V41_DEFAULT_LOSS_CHUNK_SIZE,
) -> torch.Tensor:
    """Bounded-memory 0-ULP chunked FP32 cross-entropy via ``score_hidden_rows`` (no full logits retained)."""
    from ._common import compute_veomni_chunked_ce_loss

    n_total_rows = int(hidden_states.reshape(-1, hidden_states.shape[-1]).shape[0])

    def _score_valid(
        flat_hidden: torch.Tensor,
        valid_indices: torch.Tensor,
        valid_labels: torch.Tensor,
    ) -> torch.Tensor:
        req = ScoringRequest(
            indices=valid_indices,
            labels=valid_labels,
            temperatures=_resolve_deepseek_temp_for_rows(
                temperature, valid_indices, n_total_rows
            ),
            calculate_entropy=False,
            chunk_size=int(chunk_size),
        )
        return _score_flat_hidden_with_lm_head(flat_hidden, lm_head, req)["log_probs"]

    return compute_veomni_chunked_ce_loss(
        hidden_states,
        _score_valid,
        labels=labels,
        shift_labels=shift_labels,
        ignore_index=ignore_index,
        num_items_in_batch=num_items_in_batch,
        loss_reduction_group=loss_reduction_group,
        error_prefix="DeepSeek-V4.1",
    )


def _chunked_log_probs(
    hidden_states: torch.Tensor,
    lm_head: nn.Linear,
    *,
    labels: torch.Tensor | None = None,
    shift_labels: torch.Tensor | None = None,
    ignore_index: int = -100,
    compute_entropy: bool = True,
    temperature: torch.Tensor | float | None = None,
    sp_enabled: bool | None = None,
    chunk_size: int = DEEPSEEK_V41_DEFAULT_LOSS_CHUNK_SIZE,
) -> tuple[torch.Tensor, torch.Tensor | None]:
    """Compute bounded-memory 0-ULP per-token ``log_probs`` (and optional ``entropy``) via ``score_hidden_rows``."""
    from ._common import compute_veomni_chunked_log_probs

    n_total_rows = int(hidden_states.reshape(-1, hidden_states.shape[-1]).shape[0])

    def _score_valid(
        flat_hidden: torch.Tensor,
        valid_indices: torch.Tensor,
        valid_labels: torch.Tensor,
        calc_entropy: bool,
    ) -> dict[str, torch.Tensor]:
        req = ScoringRequest(
            indices=valid_indices,
            labels=valid_labels,
            temperatures=_resolve_deepseek_temp_for_rows(
                temperature, valid_indices, n_total_rows
            ),
            calculate_entropy=bool(calc_entropy),
            chunk_size=int(chunk_size),
        )
        return _score_flat_hidden_with_lm_head(flat_hidden, lm_head, req)

    return compute_veomni_chunked_log_probs(
        hidden_states,
        _score_valid,
        labels=labels,
        shift_labels=shift_labels,
        ignore_index=ignore_index,
        compute_entropy=compute_entropy,
        sp_enabled=sp_enabled,
        error_prefix="DeepSeek-V4.1",
    )


# ---------------------------------------------------------------------------
# VeOmni Subclass Factory & Dynamic Registry Registration
# ---------------------------------------------------------------------------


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


def _build_veomni_deepseek_v41_classes() -> dict[str, type]:
    """Lazily construct VeOmni-compatible subclasses of ``DeepseekV41ForCausalLM`` / ``DeepseekV41Model``."""
    global _CACHED_VEOMNI_DEEPSEEK_V41_CLASSES
    if _CACHED_VEOMNI_DEEPSEEK_V41_CLASSES is not None:
        return _CACHED_VEOMNI_DEEPSEEK_V41_CLASSES

    _mp_ignored: tuple[type[nn.Module], ...] = (DeepseekV41Gate,)

    class _VeOmniDeepseekV41Mixin:
        _create_checkpoint_tensor_converter = staticmethod(
            create_deepseek_v41_checkpoint_tensor_converter
        )
        _convert_fqn_to_index_mapping = staticmethod(
            convert_deepseek_v41_fqn_to_index_mapping
        )

        @classmethod
        def _from_config(cls, config, **kwargs):
            kwargs.pop("attn_implementation", None)
            _set_config_attn_impl(config, "eager")
            tcfg = getattr(config, "text_config", None)
            if tcfg is not None:
                _set_config_attn_impl(tcfg, "eager")
            model = super()._from_config(config, **kwargs)
            configure_deepseek_v41_emb_parallel(model, sharded_mode="all_to_all")
            _install_veomni_deepseek_v41_head_scoring_hook(model)
            return model

        def get_ignore_modules_in_mixed_precision(self) -> tuple[type[nn.Module], ...]:
            return _mp_ignored

    class VeOmniDeepseekV41ForCausalLM(_VeOmniDeepseekV41Mixin, DeepseekV41ForCausalLM):
        def __init__(self, config):
            super().__init__(config)
            _install_veomni_deepseek_v41_head_scoring_hook(self)

        def get_parallel_plan(self):
            return get_deepseek_v41_parallel_plan("model.")

        def forward(
            self,
            input_ids: torch.LongTensor | None = None,
            attention_mask: torch.Tensor | None = None,
            position_ids: torch.LongTensor | None = None,
            inputs_embeds: torch.Tensor | None = None,
            labels: torch.LongTensor | None = None,
            pixel_values: torch.Tensor | None = None,
            image_grid_thw: torch.LongTensor | None = None,
            token_types: torch.LongTensor | None = None,
            image_mask: torch.Tensor | None = None,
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
                    inputs_embeds=inputs_embeds,
                    labels=None,
                    pixel_values=pixel_values,
                    image_grid_thw=image_grid_thw,
                    token_types=token_types,
                    image_mask=image_mask,
                    use_cache=use_cache,
                    logits_to_keep=logits_to_keep,
                    **kwargs,
                )

            backbone_kwargs = {
                k: v
                for k, v in kwargs.items()
                if k
                not in (
                    "num_items_in_batch",
                    "ignore_index",
                    "loss_reduction_group",
                    "temperature",
                    "compute_entropy",
                )
            }
            outputs = self.model(
                input_ids=input_ids,
                attention_mask=attention_mask,
                position_ids=position_ids,
                inputs_embeds=inputs_embeds,
                pixel_values=pixel_values,
                image_grid_thw=image_grid_thw,
                token_types=token_types,
                image_mask=image_mask,
                use_cache=use_cache,
                **backbone_kwargs,
            )
            # Match upstream VeOmni CausalLM semantics: do NOT truncate hidden_states by
            # logits_to_keep on return_log_probs or labels/shift_labels loss paths.
            hidden_states = outputs.last_hidden_state

            ignore_index = int(kwargs.get("ignore_index", -100))
            temperature = kwargs.get("temperature")

            if return_log_probs:
                log_probs, entropy = _chunked_log_probs(
                    hidden_states,
                    self.lm_head,
                    labels=labels,
                    shift_labels=shift_labels,
                    ignore_index=ignore_index,
                    compute_entropy=bool(kwargs.get("compute_entropy", True)),
                    temperature=temperature,
                )
                try:
                    from veomni.utils.model_outputs import (
                        CausalLMOutputWithLogProbs,
                        FusedLinearAuxOutput,
                    )

                    return CausalLMOutputWithLogProbs(
                        loss=None,
                        logits=None,
                        fused_linear_aux=FusedLinearAuxOutput(
                            log_probs=log_probs, entropy=entropy
                        ),
                        past_key_values=getattr(outputs, "past_key_values", None),
                        hidden_states=getattr(outputs, "hidden_states", None),
                        attentions=getattr(outputs, "attentions", None),
                    )
                except Exception:
                    from transformers.modeling_outputs import CausalLMOutputWithPast

                    out = CausalLMOutputWithPast(
                        loss=None,
                        logits=None,
                        past_key_values=getattr(outputs, "past_key_values", None),
                        hidden_states=getattr(outputs, "hidden_states", None),
                        attentions=getattr(outputs, "attentions", None),
                    )
                    out.fused_linear_aux = {"log_probs": log_probs, "entropy": entropy}
                    return out

            loss = _chunked_ce_loss(
                hidden_states,
                self.lm_head,
                labels=labels,
                shift_labels=shift_labels,
                ignore_index=ignore_index,
                num_items_in_batch=kwargs.get("num_items_in_batch"),
                loss_reduction_group=kwargs.get("loss_reduction_group"),
                temperature=temperature,
            )
            try:
                from veomni.utils.model_outputs import CausalLMOutputWithLogProbs

                return CausalLMOutputWithLogProbs(
                    loss=loss,
                    logits=None,
                    fused_linear_aux=None,
                    past_key_values=getattr(outputs, "past_key_values", None),
                    hidden_states=getattr(outputs, "hidden_states", None),
                    attentions=getattr(outputs, "attentions", None),
                )
            except Exception:
                from transformers.modeling_outputs import CausalLMOutputWithPast

                out = CausalLMOutputWithPast(
                    loss=loss,
                    logits=None,
                    past_key_values=getattr(outputs, "past_key_values", None),
                    hidden_states=getattr(outputs, "hidden_states", None),
                    attentions=getattr(outputs, "attentions", None),
                )
                out.fused_linear_aux = None
                return out

    class VeOmniDeepseekV41Model(_VeOmniDeepseekV41Mixin, DeepseekV41Model):
        def get_parallel_plan(self):
            return get_deepseek_v41_parallel_plan("")

    _CACHED_VEOMNI_DEEPSEEK_V41_CLASSES = {
        "DeepseekV41ForCausalLM": VeOmniDeepseekV41ForCausalLM,
        "DeepseekV41Model": VeOmniDeepseekV41Model,
    }
    return _CACHED_VEOMNI_DEEPSEEK_V41_CLASSES


def resolve_veomni_deepseek_v41_model_class(architecture: str | None) -> type:
    """Resolve architecture string to the corresponding VeOmni DeepSeek-V4.1 subclass."""
    classes = _build_veomni_deepseek_v41_classes()
    arch = str(architecture or "")
    if "ForCausalLM" in arch or "ForConditionalGeneration" in arch:
        return classes["DeepseekV41ForCausalLM"]
    if "Model" in arch:
        return classes["DeepseekV41Model"]
    return classes["DeepseekV41ForCausalLM"]


def _register_hf_auto_config() -> bool:
    """Idempotently register ``deepseek_v41{,_text,_vision}`` in ``transformers.AutoConfig``."""
    try:
        from transformers import AutoConfig
    except Exception:
        return False

    registered = True
    for model_type, cfg_cls in (
        ("deepseek_v41", DeepseekV41Config),
        ("deepseek_v41_text", DeepseekV41TextConfig),
        ("deepseek_v41_vision", DeepseekV41VisionConfig),
    ):
        try:
            AutoConfig.register(model_type, cfg_cls, exist_ok=True)
        except TypeError:
            try:
                AutoConfig.register(model_type, cfg_cls)
            except ValueError:
                pass
        except Exception:
            registered = False
    return registered


def register_deepseek_v41_veomni_modeling() -> dict[str, bool]:
    """Idempotently register ``deepseek_v41`` across HF, VeOmni, and VeRL registries."""
    global _CALLING_VEOMNI_VERL_COMPAT
    status = {
        "hf_autoconfig_registered": _register_hf_auto_config(),
        "veomni_config_registry_deepseek_v41": False,
        "veomni_registry_deepseek_v41": False,
        "veomni_registry_deepseek_v41_text": False,
        "verl_vl_type_registered": False,
    }

    try:
        from veomni.models.registry import MODEL_CONFIG_REGISTRY, MODELING_REGISTRY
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

    existing_cfg = set(MODEL_CONFIG_REGISTRY.valid_keys())
    if DEEPSEEK_V41_MODEL_TYPE not in existing_cfg:
        MODEL_CONFIG_REGISTRY.register(DEEPSEEK_V41_MODEL_TYPE)(lambda: DeepseekV41Config)
    if DEEPSEEK_V41_TEXT_MODEL_TYPE not in existing_cfg:
        MODEL_CONFIG_REGISTRY.register(DEEPSEEK_V41_TEXT_MODEL_TYPE)(lambda: DeepseekV41TextConfig)
    status["veomni_config_registry_deepseek_v41"] = (
        DEEPSEEK_V41_MODEL_TYPE in set(MODEL_CONFIG_REGISTRY.valid_keys())
    )

    existing_mod = set(MODELING_REGISTRY.valid_keys())
    if DEEPSEEK_V41_MODEL_TYPE not in existing_mod:
        MODELING_REGISTRY.register(DEEPSEEK_V41_MODEL_TYPE)(resolve_veomni_deepseek_v41_model_class)
    if DEEPSEEK_V41_TEXT_MODEL_TYPE not in existing_mod:
        MODELING_REGISTRY.register(DEEPSEEK_V41_TEXT_MODEL_TYPE)(
            resolve_veomni_deepseek_v41_model_class
        )
    valid_mod = set(MODELING_REGISTRY.valid_keys())
    status["veomni_registry_deepseek_v41"] = DEEPSEEK_V41_MODEL_TYPE in valid_mod
    status["veomni_registry_deepseek_v41_text"] = DEEPSEEK_V41_TEXT_MODEL_TYPE in valid_mod

    try:
        from verl.workers.engine.veomni import utils as verl_veomni_utils

        vl_map = getattr(verl_veomni_utils, "VL_TYPE2INDEX", None)
        if isinstance(vl_map, dict):
            vl_map.setdefault(
                DEEPSEEK_V41_MODEL_TYPE,
                {
                    "IMAGE_INPUT_INDEX": DEEPSEEK_V41_IMAGE_TOKEN_ID,
                    "VIDEO_INPUT_INDEX": DEEPSEEK_V41_VIDEO_TOKEN_ID,
                },
            )
            status["verl_vl_type_registered"] = DEEPSEEK_V41_MODEL_TYPE in vl_map
    except Exception:
        pass

    return status


__all__ = [
    "DEEPSEEK_V41_DEFAULT_LOSS_CHUNK_SIZE",
    "DEEPSEEK_V41_IMAGE_TOKEN_ID",
    "DEEPSEEK_V41_MODEL_TYPE",
    "DEEPSEEK_V41_QUANT_BLOCK_SIZE",
    "DEEPSEEK_V41_TEXT_MODEL_TYPE",
    "DEEPSEEK_V41_VIDEO_TOKEN_ID",
    "DSV41_FP4_E2M1_VALUES",
    "DeepseekV41CheckpointTensorConverter",
    "configure_deepseek_v41_emb_parallel",
    "convert_deepseek_v41_checkpoint_key",
    "convert_deepseek_v41_fqn_to_index_mapping",
    "create_deepseek_v41_checkpoint_tensor_converter",
    "dequantize_dsv41_fp8_blockwise",
    "dequantize_dsv41_mxfp4_blockwise",
    "freeze_deepseek_v41_vision_and_engram",
    "get_deepseek_v41_parallel_plan",
    "is_deepseek_v41_config",
    "is_deepseek_v41_mtp_key",
    "load_deepseek_v41_engram_shards",
    "quantize_dsv41_fp8_blockwise",
    "quantize_dsv41_mxfp4_blockwise",
    "register_deepseek_v41_veomni_modeling",
    "relocate_deepseek_v41_engram_buffers_to_device",
    "resolve_veomni_deepseek_v41_model_class",
    "resolve_veomni_emb_parallel_state",
    "revert_deepseek_v41_checkpoint_key",
]
