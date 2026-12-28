# Copyright (c) 2026 ByteDance Ltd. and/or its affiliates
# SPDX-License-Identifier: MIT

"""Frozen Perception Encoder ViT (0-ULP Rollout == Training) and multimodal processor for Inkling-2.

Eliminates ALL FOUR HF-vs-vLLM 0-ULP traps documented in the Inkling-2 spec:
1. **Direct pixel normalization**: ``bf16((v - 127.5) / 127.5) == bf16(2*(v/255) - 1)``
   (never vLLM's stock CLIP->BF16->un-CLIP round-trip in ``gather_patches``).
2. **Canonical ``2x2`` spatial-merge token ordering** before Layer 0 so
   bidirectional multi-head self-attention sums identical KV sequences in vLLM
   and HF/VeOmni.
3. **Frozen FP32 2D axial pairwise RoPE ``inv_freq``**
   (``1.0 / (10000.0 ** (arange(0, 32, 2, fp32) / 32))``).
4. **Deterministic operators** (LayerNorm, SM100 fixed-order BF16 Linear,
   per-image varlen bidirectional attention, exact ``erf`` GELU, LayerScale
   residual add, and bias-free ``2x2`` merger ``4096 -> 4096 -> 4608``
   bypassing ``embed_norm``), executed via ``kernels/inkling2/vision.py``.

All ViT weights are BF16, replicated across TP ranks, frozen in RL, and
snapshotted to CPU for lossless in-place restoration across ``sleep(level=2)``
/ ``wake_up()`` cycles.
"""

from __future__ import annotations

from collections import Counter
from collections.abc import Iterable, Mapping, Sequence
from functools import cached_property
import io
import math
from typing import Any

import numpy as np
from PIL import Image
import torch
from torch import nn
from transformers.feature_extraction_utils import BatchFeature

from vllm.config.multimodal import MultiModalDummyOptions
from vllm.inputs import MultiModalDataDict
from vllm.multimodal.inputs import MultiModalFieldConfig, MultiModalKwargsItems
from vllm.multimodal.media import MediaWithBytes
from vllm.multimodal.parse import (
    ImageProcessorItems,
    MultiModalDataItems,
    MultiModalDataParser,
)
from vllm.multimodal.processing import (
    BaseDummyInputsBuilder,
    BaseMultiModalProcessor,
    BaseProcessingInfo,
    ProcessorInputs,
    PromptReplacement,
    PromptUpdate,
    PromptUpdateDetails,
)

from .config import _cfg_get

# Prompt marker & image placeholder token IDs matching Inkling-2 tokenizer & HF processor.
IMAGE_MARKER_ID: int = 200005
IMAGE_PLACEHOLDER: str = "<|content_image|>"
IMAGE_PAD_ID: int = 200054

NATIVE_PATCH_SIZE: int = 20
ADAPTER_MERGE_SIZE: int = 2
MERGED_CELL_SIZE: int = NATIVE_PATCH_SIZE * ADAPTER_MERGE_SIZE  # 40 px
MAX_DUMMY_IMAGE_SIDE: int = 2048
VIT_ROPE_THETA: float = 10000.0


def _composite_on_checkerboard(rgba: np.ndarray) -> np.ndarray:
    rgba_u16 = rgba.astype(np.uint16)
    height, width, _ = rgba_u16.shape
    y, x = np.ogrid[:height, :width]
    background = np.where((x // 8 + y // 8) % 2 == 0, 204, 153).astype(np.uint16)
    alpha = rgba_u16[:, :, 3:4]
    blended = rgba_u16[:, :, :3] * alpha + background[:, :, None] * (255 - alpha) + 127
    return (blended // 255).astype(np.uint8)


def _pil_to_rgb(image: Image.Image) -> np.ndarray:
    if not getattr(image, "has_transparency_data", False):
        return np.array(image.convert("RGB"), dtype=np.uint8)
    return _composite_on_checkerboard(np.array(image.convert("RGBA")))


def decode_inkling2_image(image: Any) -> np.ndarray:
    """Decode PIL/bytes/ndarray image to HWC uint8 RGB."""
    if isinstance(image, MediaWithBytes):
        image = image.original_bytes
    if isinstance(image, (bytes, bytearray, memoryview)):
        data = bytes(image)
        if data.startswith(b"\xff\xd8") and not data.endswith(b"\xff\xd9"):
            data += b"\xff\xd9"
        with Image.open(io.BytesIO(data)) as pil:
            pil.load()
            return _pil_to_rgb(pil)
    if isinstance(image, np.ndarray):
        image = Image.fromarray(image)
    return _pil_to_rgb(image)


class Inkling2InvariantImageProcessor:
    """Pads each image to a 40-pixel grid and emits raw BF16 ``[N, 40, 40, 3]`` cells.

    Padding pixels are encoded as ``-1`` (normalized to ``0.0`` by
    ``kernels/inkling2/vision.py``), and active RGB pixels ``[0..255]`` are
    normalized directly via ``bf16((v - 127.5) / 127.5)`` with zero CLIP round-trip.
    """

    def __init__(self, cell_size: int = MERGED_CELL_SIZE) -> None:
        self.cell_size = int(cell_size)

    def get_grid(self, width: int, height: int) -> tuple[int, int]:
        return math.ceil(height / self.cell_size), math.ceil(width / self.cell_size)

    def preprocess(self, images: Sequence[Any]) -> dict[str, torch.Tensor]:
        decoded = [torch.from_numpy(decode_inkling2_image(img)) for img in images]
        grids = [self.get_grid(int(px.shape[1]), int(px.shape[0])) for px in decoded]
        total_cells = sum(r * c for r, c in grids)
        out = torch.empty(
            (total_cells, self.cell_size, self.cell_size, 3),
            dtype=torch.bfloat16,
        )
        start = 0
        for px, (rows, cols) in zip(decoded, grids):
            height, width, _ = px.shape
            if (height, width) != (rows * self.cell_size, cols * self.cell_size):
                padded = px.new_full(
                    (rows * self.cell_size, cols * self.cell_size, 3),
                    -1,
                    dtype=torch.bfloat16,
                )
                padded[:height, :width] = px
                px = padded
            cells = px.view(rows, self.cell_size, cols, self.cell_size, 3)
            out[start : start + rows * cols].view(
                rows, cols, self.cell_size, self.cell_size, 3
            ).copy_(cells.permute(0, 2, 1, 3, 4))
            start += rows * cols
        return {
            "vision_pixels": out,
            "vision_grid_thw": torch.tensor(
                [[1, rows, cols] for rows, cols in grids], dtype=torch.int64
            ),
        }


class Inkling2InvariantMultiModalDataParser(MultiModalDataParser):
    """Preserves PIL transparency modes so alpha reaches checkerboard compositing."""

    def _parse_image_data(self, data: Any) -> Any:
        if isinstance(data, Image.Image):
            return ImageProcessorItems([data])
        if (
            isinstance(data, Sequence)
            and data
            and all(isinstance(item, Image.Image) for item in data)
        ):
            return ImageProcessorItems(list(data))
        return super()._parse_image_data(data)


class Inkling2InvariantProcessingInfo(BaseProcessingInfo):
    @cached_property
    def image_processor(self) -> Inkling2InvariantImageProcessor:
        return Inkling2InvariantImageProcessor()

    def get_data_parser(self) -> MultiModalDataParser:
        return Inkling2InvariantMultiModalDataParser(
            expected_hidden_size=self._get_expected_hidden_size(),
            allow_missing_mm_embeddings=self.allow_missing_mm_embeddings,
        )

    def get_supported_mm_limits(self) -> Mapping[str, int | None]:
        return {"image": None}

    def get_supported_mm_processor_kwargs(self) -> dict[str, set[str]]:
        return {}


class Inkling2InvariantDummyInputsBuilder(
    BaseDummyInputsBuilder[Inkling2InvariantProcessingInfo]
):
    def get_dummy_text(self, mm_counts: Mapping[str, int]) -> str:
        return IMAGE_PLACEHOLDER * mm_counts.get("image", 0)

    def get_dummy_mm_data(
        self,
        seq_len: int,
        mm_counts: Mapping[str, int],
        mm_options: MultiModalDummyOptions,
    ) -> MultiModalDataDict:
        side = min(MAX_DUMMY_IMAGE_SIDE, MERGED_CELL_SIZE * max(1, math.isqrt(seq_len)))
        return {
            "image": self._get_dummy_images(
                width=side,
                height=side,
                num_images=mm_counts.get("image", 0),
                overrides=mm_options.get("image"),
            )
        }


class Inkling2InvariantMultiModalProcessor(
    BaseMultiModalProcessor[Inkling2InvariantProcessingInfo]
):
    """Expands Inkling-2 image placeholders without duplicating ``IMAGE_PAD_ID`` (200054).

    Supports all four valid Inkling-2 prompt token forms identically:
    1. Pre-expanded HF/VeRL ``TokensPrompt``: ``[200005] + [200054] * N``
    2. Unexpanded HF chat template: ``[200005, 200054]`` (``<|content_image|><|unused_200054|>``)
    3. Legacy vLLM marker / dummy prompt: ``[200005]`` (``<|content_image|>``)
    4. Bare HF ``image_token`` (expanded or single): ``[200054] * N`` or ``[200054]``
    """

    requires_tokenizer = False

    def get_dummy_inputs(
        self,
        seq_len: int,
        mm_counts: Mapping[str, int],
        mm_options: MultiModalDummyOptions,
    ) -> ProcessorInputs:
        mm_data = self.dummy_inputs.get_dummy_mm_data(seq_len, mm_counts, mm_options)
        return ProcessorInputs(
            prompt=[IMAGE_MARKER_ID] * mm_counts.get("image", 0),
            mm_data_items=self.info.parse_mm_data(mm_data, validate=False),
        )

    def _apply_hf_processor_main(
        self,
        mm_items: MultiModalDataItems,
        hf_kwargs: Mapping[str, object],
    ) -> BatchFeature:
        hf_data, hf_kwargs, passthrough_data = self._get_hf_mm_inputs(
            mm_items, hf_kwargs
        )
        images = mm_items.get("image")
        processed = None
        if isinstance(images, ImageProcessorItems) and images.get_count():
            processed = BatchFeature(self.info.image_processor.preprocess(images.data))
        return self._finalize_hf_mm_data(
            hf_data, hf_kwargs, passthrough_data, processed
        )

    def _get_mm_fields_config(
        self,
        hf_inputs: BatchFeature,
        hf_processor_mm_kwargs: Mapping[str, object],
    ) -> Mapping[str, MultiModalFieldConfig]:
        del hf_processor_mm_kwargs
        grid_thw = hf_inputs.get("vision_grid_thw", torch.empty((0, 3)))
        return dict(
            vision_pixels=MultiModalFieldConfig.flat_from_sizes(
                "image", grid_thw.prod(-1)
            ),
            vision_grid_thw=MultiModalFieldConfig.batched("image", keep_on_cpu=True),
        )

    def _apply_prompt_updates(
        self,
        token_ids: list[int],
        mm_prompt_updates: Mapping[str, Any],
    ):
        # VeRL's AgentLoop passes HF-expanded prompt_token_ids ([200005, 200054 * N])
        # directly to vLLM without deduplicating Inkling-2's IMAGE_PAD_ID. Collapse
        # consecutive IMAGE_PAD_ID runs back to a single token before matching so
        # [200005, 200054] is cleanly replaced by [200005] + [200054] * N.
        if "image" in mm_prompt_updates and IMAGE_PAD_ID in token_ids:
            collapsed: list[int] = []
            prev_is_pad = False
            for tok in token_ids:
                is_pad = tok == IMAGE_PAD_ID
                if is_pad and prev_is_pad:
                    continue
                collapsed.append(tok)
                prev_is_pad = is_pad
            token_ids = collapsed
        return super()._apply_prompt_updates(token_ids, mm_prompt_updates)

    def _get_prompt_updates(
        self,
        mm_items: MultiModalDataItems,
        hf_processor_mm_kwargs: Mapping[str, object],
        out_mm_kwargs: MultiModalKwargsItems,
    ) -> Sequence[PromptUpdate]:
        del mm_items, hf_processor_mm_kwargs
        out_items = out_mm_kwargs.get("image", [])

        def _num_tokens(item_idx: int) -> int:
            item = out_items[item_idx]
            assert item is not None
            grid_thw = item["vision_grid_thw"].data
            assert isinstance(grid_thw, torch.Tensor)
            return int(grid_thw.prod())

        def replacement_with_marker(item_idx: int) -> PromptUpdateDetails:
            return PromptUpdateDetails.select_token_id(
                [IMAGE_MARKER_ID] + [IMAGE_PAD_ID] * _num_tokens(item_idx),
                IMAGE_PAD_ID,
            )

        def replacement_pad_only(item_idx: int) -> PromptUpdateDetails:
            return PromptUpdateDetails.select_token_id(
                [IMAGE_PAD_ID] * _num_tokens(item_idx),
                IMAGE_PAD_ID,
            )

        return [
            PromptReplacement(
                modality="image",
                target=[IMAGE_MARKER_ID, IMAGE_PAD_ID],
                replacement=replacement_with_marker,
            ),
            PromptReplacement(
                modality="image",
                target=[IMAGE_MARKER_ID],
                replacement=replacement_with_marker,
            ),
            PromptReplacement(
                modality="image",
                target=[IMAGE_PAD_ID],
                replacement=replacement_pad_only,
            ),
        ]


# ---------------------------------------------------------------------------
# Frozen Perception Encoder ViT Module (matching kernels/inkling2/vision.py)
# ---------------------------------------------------------------------------


def _make_frozen_linear(
    in_features: int, out_features: int, *, bias: bool = True
) -> nn.Linear:
    layer = nn.Linear(in_features, out_features, bias=bias, dtype=torch.bfloat16)
    layer.weight.requires_grad_(False)
    if layer.bias is not None:
        layer.bias.requires_grad_(False)
    return layer


def _make_frozen_layernorm(width: int, eps: float) -> nn.LayerNorm:
    ln = nn.LayerNorm(width, eps=float(eps), dtype=torch.bfloat16)
    ln.weight.requires_grad_(False)
    ln.bias.requires_grad_(False)
    return ln


class _Inkling2VisionAttentionModule(nn.Module):
    def __init__(self, width: int, num_heads: int) -> None:
        super().__init__()
        self.num_heads = int(num_heads)
        self.head_dim = int(width) // self.num_heads
        self.qkv_proj = _make_frozen_linear(width, 3 * width, bias=True)
        self.out_proj = _make_frozen_linear(width, width, bias=True)


class _Inkling2VisionMLPModule(nn.Module):
    def __init__(self, width: int, intermediate_size: int) -> None:
        super().__init__()
        self.c_fc = _make_frozen_linear(width, intermediate_size, bias=True)
        self.c_proj = _make_frozen_linear(intermediate_size, width, bias=True)


class _Inkling2VisionLayerScaleModule(nn.Module):
    def __init__(self, width: int) -> None:
        super().__init__()
        self.gamma = nn.Parameter(
            torch.ones(width, dtype=torch.bfloat16), requires_grad=False
        )


class _Inkling2VisionLayerModule(nn.Module):
    def __init__(
        self, width: int, num_heads: int, intermediate_size: int, eps: float
    ) -> None:
        super().__init__()
        self.ln_1 = _make_frozen_layernorm(width, eps)
        self.self_attn = _Inkling2VisionAttentionModule(width, num_heads)
        self.ln_2 = _make_frozen_layernorm(width, eps)
        self.mlp = _Inkling2VisionMLPModule(width, intermediate_size)
        self.ls_1 = _Inkling2VisionLayerScaleModule(width)
        self.ls_2 = _Inkling2VisionLayerScaleModule(width)


class _Inkling2VisionEmbeddingsModule(nn.Module):
    def __init__(self, width: int, patch_size: int, posemb_grid_size: int) -> None:
        super().__init__()
        self.patch_embedding = _make_frozen_linear(
            3 * patch_size * patch_size, width, bias=False
        )
        self.position_embedding = nn.Parameter(
            torch.zeros((posemb_grid_size * posemb_grid_size, width), dtype=torch.bfloat16),
            requires_grad=False,
        )
        self.class_embedding = nn.Parameter(
            torch.zeros((width,), dtype=torch.bfloat16), requires_grad=False
        )
        self.cls_position_embedding = nn.Parameter(
            torch.zeros((width,), dtype=torch.bfloat16), requires_grad=False
        )


class _Inkling2VisionBackboneModule(nn.Module):
    def __init__(
        self,
        *,
        width: int,
        num_layers: int,
        num_heads: int,
        intermediate_size: int,
        patch_size: int,
        posemb_grid_size: int,
        eps: float,
    ) -> None:
        super().__init__()
        self.embeddings = _Inkling2VisionEmbeddingsModule(
            width, patch_size, posemb_grid_size
        )
        self.ln_pre = _make_frozen_layernorm(width, eps)
        self.layers = nn.ModuleList(
            _Inkling2VisionLayerModule(width, num_heads, intermediate_size, eps)
            for _ in range(num_layers)
        )


class Inkling2InvariantVisionEncoder(nn.Module):
    """Frozen Perception Encoder ViT invoking ``kernels/inkling2/vision.py`` (0-ULP).

    Module attribute structure mirrors ``extract_inkling2_vit_weights_from_vllm_module``
    in ``kernels/inkling2/vision.py`` for zero-copy weight extraction, and holds a
    CPU snapshot of its frozen weights so ``sleep(level=2)`` / ``wake_up()``
    restores them losslessly in place without re-publication from the trainer.
    """

    def __init__(self, vision_config: Any, text_hidden_size: int) -> None:
        super().__init__()
        self.hidden_size = int(_cfg_get(vision_config, "hidden_size", 1024))
        self.num_hidden_layers = int(_cfg_get(vision_config, "num_hidden_layers", 23))
        self.num_heads = int(_cfg_get(vision_config, "num_attention_heads", 16))
        self.patch_size = int(
            _cfg_get(
                vision_config,
                "native_patch_size",
                _cfg_get(vision_config, "patch_size", NATIVE_PATCH_SIZE),
            )
        )
        self.merge_size = int(
            _cfg_get(
                vision_config,
                "adapter_merge_size",
                _cfg_get(vision_config, "spatial_merge_size", ADAPTER_MERGE_SIZE),
            )
        )
        self.posemb_grid_size = int(_cfg_get(vision_config, "posemb_grid_size", 32))
        self.layer_norm_eps = float(_cfg_get(vision_config, "layer_norm_eps", 1e-5))
        mlp_ratio = float(_cfg_get(vision_config, "mlp_ratio", 4.0))
        intermediate = _cfg_get(vision_config, "intermediate_size")
        self.intermediate_size = (
            int(intermediate)
            if intermediate is not None
            else int(self.hidden_size * mlp_ratio)
        )
        self.projection_hidden_dim = int(
            _cfg_get(vision_config, "projection_hidden_dim", 4096)
        )
        self.projector_bias = bool(_cfg_get(vision_config, "projector_bias", False))
        self.text_hidden_size = int(text_hidden_size)

        self.backbone = _Inkling2VisionBackboneModule(
            width=self.hidden_size,
            num_layers=self.num_hidden_layers,
            num_heads=self.num_heads,
            intermediate_size=self.intermediate_size,
            patch_size=self.patch_size,
            posemb_grid_size=self.posemb_grid_size,
            eps=self.layer_norm_eps,
        )
        self.proj_in = _make_frozen_linear(
            (self.merge_size**2) * self.hidden_size,
            self.projection_hidden_dim,
            bias=self.projector_bias,
        )
        self.proj_out = _make_frozen_linear(
            self.projection_hidden_dim,
            self.text_hidden_size,
            bias=self.projector_bias,
        )
        self._frozen_cpu_backup: dict[str, torch.Tensor] = {}

    @torch.no_grad()
    def snapshot_frozen_weights_to_cpu(self, *, force: bool = False) -> int:
        """Cache frozen ViT parameters on CPU so ``sleep(level=2)`` never loses them."""
        if self._frozen_cpu_backup and not force:
            return len(self._frozen_cpu_backup)
        backup: dict[str, torch.Tensor] = {}
        for name, param in self.named_parameters():
            if not param.is_meta:
                backup[name] = param.detach().to(device="cpu", dtype=param.dtype).clone()
        self._frozen_cpu_backup = backup
        return len(backup)

    @torch.no_grad()
    def restore_frozen_weights_from_cpu(self) -> int:
        """Restore frozen ViT parameters in-place into fixed GPU addresses after ``wake_up()``."""
        if not self._frozen_cpu_backup:
            return 0
        restored = 0
        params = dict(self.named_parameters())
        for name, cpu_tensor in self._frozen_cpu_backup.items():
            param = params.get(name)
            if param is None or param.is_meta:
                continue
            param.data.copy_(cpu_tensor.to(device=param.device, dtype=param.dtype))
            restored += 1
        return restored

    @staticmethod
    def _normalize_hf_vision_key(name: str) -> str:
        """Map HF ``vision_tower.*`` relative keys onto checkpoint/vLLM ``visual.*`` keys."""
        if name == "embeddings.position_embedding.weight":
            return "backbone.embeddings.position_embedding"
        if name.startswith("embeddings."):
            return f"backbone.{name}"
        if name.startswith("pre_layernorm."):
            return name.replace("pre_layernorm.", "backbone.ln_pre.", 1)
        if name.startswith("layers."):
            out = f"backbone.{name}"
            out = out.replace(".layernorm_before.", ".ln_1.")
            out = out.replace(".layernorm_after.", ".ln_2.")
            out = out.replace(".mlp.fc1.", ".mlp.c_fc.")
            out = out.replace(".mlp.fc2.", ".mlp.c_proj.")
            if out.endswith(".lambda_1"):
                out = out[: -len(".lambda_1")] + ".ls_1.gamma"
            elif out.endswith(".lambda_2"):
                out = out[: -len(".lambda_2")] + ".ls_2.gamma"
            return out
        if name.startswith("merger.linear_1."):
            return name.replace("merger.linear_1.", "proj_in.", 1)
        if name.startswith("merger.linear_2."):
            return name.replace("merger.linear_2.", "proj_out.", 1)
        return name

    @torch.no_grad()
    def load_weights(self, weights: Iterable[tuple[str, torch.Tensor]]) -> set[str]:
        """Load ``model.visual.*`` or ``model.vision_tower.*`` tensors (prefix stripped)."""
        params = dict(self.named_parameters())
        loaded: set[str] = set()
        qkv_shards: Counter[str] = Counter()
        for raw_name, tensor in weights:
            name = self._normalize_hf_vision_key(raw_name)
            for shard_idx, proj in enumerate(("q_proj", "k_proj", "v_proj")):
                if f".self_attn.{proj}." in name:
                    fused_name = name.replace(proj, "qkv_proj")
                    if fused_name not in params:
                        raise ValueError(f"Unexpected vision checkpoint tensor: {raw_name!r}")
                    param = params[fused_name]
                    chunk = int(param.shape[0]) // 3
                    if not param.is_meta:
                        param.data[shard_idx * chunk : (shard_idx + 1) * chunk].copy_(
                            tensor.to(device=param.device, dtype=param.dtype)
                        )
                    qkv_shards[fused_name] += 1
                    break
            else:
                if name not in params:
                    raise ValueError(f"Unexpected vision checkpoint tensor: {raw_name!r}")
                param = params[name]
                if not param.is_meta:
                    param.data.copy_(tensor.to(device=param.device, dtype=param.dtype))
                loaded.add(name)

        loaded |= {name for name, count in qkv_shards.items() if count == 3}
        # Refresh frozen CPU backup whenever visual weights are loaded.
        if loaded:
            self.snapshot_frozen_weights_to_cpu(force=True)
        return loaded

    @torch.no_grad()
    def forward(
        self,
        pixels: torch.Tensor,
        grid_thw: torch.Tensor,
        *,
        pixels_are_raw: bool = True,
    ) -> torch.Tensor:
        """Encode image patches via unified 0-ULP ``kernels/inkling2/vision.py``."""
        out = inkling2_vit_forward_from_vllm_module(
            self,
            pixels,
            grid_thw,
            pixels_are_raw=pixels_are_raw,
        )
        assert isinstance(out, torch.Tensor)
        return out


def extract_inkling2_vit_weights_from_vllm_module(
    vision_encoder: torch.nn.Module,
):
    """Extract zero-copy :class:`Inkling2VisionWeights` from vLLM ``Inkling2VisionEncoder``."""
    from invariant_kernel.kernels.inkling2.vision import (
        INKLING2_VIT_MERGE_SIZE,
        INKLING2_VIT_ROPE_THETA,
        Inkling2VisionLayerWeights,
        Inkling2VisionWeights,
    )

    backbone = vision_encoder.backbone
    embeddings = backbone.embeddings
    pos_emb_obj = embeddings.position_embedding
    pos_emb = pos_emb_obj.weight if hasattr(pos_emb_obj, "weight") else pos_emb_obj

    ln_pre = backbone.ln_pre
    hidden_size = int(embeddings.patch_embedding.weight.shape[0])
    patch_dim = int(embeddings.patch_embedding.weight.shape[1])
    patch_size = int(getattr(vision_encoder, "patch_size", math.isqrt(patch_dim // 3)))
    merge_size = int(getattr(vision_encoder, "merge_size", INKLING2_VIT_MERGE_SIZE))
    posemb_grid_size = int(
        getattr(vision_encoder, "posemb_grid_size", math.isqrt(int(pos_emb.shape[0])))
    )
    first_attn = backbone.layers[0].self_attn
    num_heads = int(first_attn.num_heads)
    head_dim = int(getattr(first_attn, "head_dim", hidden_size // num_heads))
    eps = float(ln_pre.eps)

    layer_weights: list[Inkling2VisionLayerWeights] = []
    for layer in backbone.layers:
        attn = layer.self_attn
        mlp = layer.mlp
        if hasattr(attn, "qkv_proj"):
            qkv_kwargs: dict[str, torch.Tensor | None] = {
                "qkv_weight": attn.qkv_proj.weight,
                "qkv_bias": attn.qkv_proj.bias,
            }
        else:
            qkv_kwargs = {
                "q_weight": attn.q_proj.weight,
                "q_bias": attn.q_proj.bias,
                "k_weight": attn.k_proj.weight,
                "k_bias": attn.k_proj.bias,
                "v_weight": attn.v_proj.weight,
                "v_bias": attn.v_proj.bias,
            }
        layer_weights.append(
            Inkling2VisionLayerWeights(
                ln_1_weight=layer.ln_1.weight,
                ln_1_bias=layer.ln_1.bias,
                ln_2_weight=layer.ln_2.weight,
                ln_2_bias=layer.ln_2.bias,
                out_weight=attn.out_proj.weight,
                out_bias=attn.out_proj.bias,
                ls_1_gamma=layer.ls_1.gamma,
                fc1_weight=mlp.c_fc.weight,
                fc1_bias=mlp.c_fc.bias,
                fc2_weight=mlp.c_proj.weight,
                fc2_bias=mlp.c_proj.bias,
                ls_2_gamma=layer.ls_2.gamma,
                **qkv_kwargs,
            )
        )

    return Inkling2VisionWeights(
        patch_embed_weight=embeddings.patch_embedding.weight,
        position_embedding=pos_emb,
        class_embedding=embeddings.class_embedding,
        cls_position_embedding=embeddings.cls_position_embedding,
        ln_pre_weight=ln_pre.weight,
        ln_pre_bias=ln_pre.bias,
        layers=tuple(layer_weights),
        proj_in_weight=vision_encoder.proj_in.weight,
        proj_in_bias=vision_encoder.proj_in.bias,
        proj_out_weight=vision_encoder.proj_out.weight,
        proj_out_bias=vision_encoder.proj_out.bias,
        hidden_size=hidden_size,
        num_heads=num_heads,
        head_dim=head_dim,
        patch_size=patch_size,
        merge_size=merge_size,
        posemb_grid_size=posemb_grid_size,
        layer_norm_eps=eps,
        rope_theta=INKLING2_VIT_ROPE_THETA,
    )


def inkling2_vit_forward_from_vllm_module(
    vision_encoder: torch.nn.Module,
    pixels: torch.Tensor,
    grid_thw: torch.Tensor | Sequence[Sequence[int]],
    *,
    pixels_are_raw: bool = True,
    metadata: Any | None = None,
    return_last_hidden_state: bool = False,
) -> torch.Tensor | tuple[torch.Tensor, torch.Tensor]:
    """Zero-copy unified 0-ULP ViT forward directly over a vLLM ``Inkling2VisionEncoder``."""
    from invariant_kernel.kernels.inkling2.vision import inkling2_vision_forward

    weights = extract_inkling2_vit_weights_from_vllm_module(vision_encoder)
    return inkling2_vision_forward(
        pixels,
        grid_thw,
        weights,
        pixels_are_raw=pixels_are_raw,
        metadata=metadata,
        return_last_hidden_state=return_last_hidden_state,
    )


__all__ = [
    "ADAPTER_MERGE_SIZE",
    "IMAGE_MARKER_ID",
    "IMAGE_PAD_ID",
    "IMAGE_PLACEHOLDER",
    "Inkling2InvariantDummyInputsBuilder",
    "Inkling2InvariantImageProcessor",
    "Inkling2InvariantMultiModalDataParser",
    "Inkling2InvariantMultiModalProcessor",
    "Inkling2InvariantProcessingInfo",
    "Inkling2InvariantVisionEncoder",
    "MAX_DUMMY_IMAGE_SIDE",
    "MERGED_CELL_SIZE",
    "NATIVE_PATCH_SIZE",
    "VIT_ROPE_THETA",
    "decode_inkling2_image",
    "extract_inkling2_vit_weights_from_vllm_module",
    "inkling2_vit_forward_from_vllm_module",
]
