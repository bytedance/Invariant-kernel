# Copyright (c) 2026 ByteDance Ltd. and/or its affiliates
# SPDX-License-Identifier: MIT

"""Construction-time multimodal contract for native vLLM Gemma 4."""

from __future__ import annotations

import torch
from vllm.utils.gpu_sync_debug import gpu_sync_allowed
from vllm.model_executor.models.gemma4_mm import (
    Gemma4ForConditionalGeneration as _NativeGemma4ForConditionalGeneration,
)
from vllm.multimodal import MULTIMODAL_REGISTRY

from .modeling import (
    Gemma4DummyInputsBuilder as _InvariantGemma4DummyInputsBuilder,
    Gemma4ForConditionalGeneration as _InvariantGemma4ForConditionalGeneration,
    Gemma4MultiModalProcessor as _InvariantGemma4MultiModalProcessor,
    Gemma4ProcessingInfo as _InvariantGemma4ProcessingInfo,
)
from ..operators import Gemma4InvariantLMHeadMethod


def _batched_video_input(self, video_input):
    """Encode, pool and project frame batches, then restore native video grouping."""
    from invariant_kernel.integrations.transformers.gemma4.gemma4_vision import (
        VISION_FRAME_CHUNK,
    )

    pixels = video_input["pixel_values_videos"]
    positions = video_input["pixel_position_ids_videos"]
    counts = video_input["video_frame_counts"]
    with gpu_sync_allowed():
        counts = counts.tolist() if isinstance(counts, torch.Tensor) else list(counts)
    if (pixels.ndim != 3 or positions.shape != (*pixels.shape[:2], 2)
            or not counts or any(type(n) is not int or n <= 0 for n in counts)
            or sum(counts) != len(pixels)):
        raise ValueError("Gemma4 video frame counts must match pixels and positions")
    pooling_k2 = self.config.vision_config.pooling_kernel_size ** 2
    with gpu_sync_allowed():
        lengths = ((positions != -1).all(-1).sum(-1) // pooling_k2).tolist()
    projected = []
    # Native tower.forward already batches the pooler and removes padding in
    # frame order. Preserve its FP32 standardization before the BF16 projector.
    with torch.autocast(device_type=pixels.device.type, enabled=False):
        for start in range(0, len(pixels), VISION_FRAME_CHUNK):
            with gpu_sync_allowed():
                hidden = self.vision_tower(
                    pixel_values=pixels[start:start+VISION_FRAME_CHUNK],
                    pixel_position_ids=positions[start:start+VISION_FRAME_CHUNK],
                ).last_hidden_state
            projected.append(self.embed_vision(inputs_embeds=hidden.unsqueeze(0)).squeeze(0))
    flat = torch.cat(projected)
    video_lengths = []
    offset = 0
    for count in counts:
        video_lengths.append(sum(lengths[offset:offset+count]))
        offset += count
    if sum(video_lengths) != flat.shape[0]:
        raise RuntimeError("Gemma4 video pooler output does not match frame token counts")
    return list(flat.split(video_lengths))


@MULTIMODAL_REGISTRY.register_processor(
    _InvariantGemma4MultiModalProcessor,
    info=_InvariantGemma4ProcessingInfo,
    dummy_inputs=_InvariantGemma4DummyInputsBuilder,
)
class NativeGemma4InvariantMultimodal(
    _NativeGemma4ForConditionalGeneration,
):
    """Native lifecycle with the qualified pixel and image topology contract."""

    def __init__(self, *args, **kwargs) -> None:
        super().__init__(*args, **kwargs)
        self.language_model.lm_head.quant_method = Gemma4InvariantLMHeadMethod()
        from invariant_kernel.integrations.transformers.gemma4.gemma4_vision import (
            install_vision_attention,
        )

        install_vision_attention(self.vision_tower)
        from invariant_kernel.integrations.transformers.gemma4.gemma4_vision_rms import (
            install_gemma4_inference_vllm_vision_rms,
        )

        install_gemma4_inference_vllm_vision_rms(self)
        from invariant_kernel.integrations.transformers.gemma4.invariant_vision import (
            restore_gemma4_vision_rotary_fp32_buffers,
        )

        restore_gemma4_vision_rotary_fp32_buffers(self.vision_tower)

    # The processor preserves pixel_values in FP32 through image normalization.
    # This method keeps every image encoder/projector M dimension equal to B=1.
    # Both are request-preparation operations; text-token forward stays native.
    _process_image_input = (
        _InvariantGemma4ForConditionalGeneration._process_image_input
    )
    _process_video_input = _batched_video_input


def register_native_gemma4_mm_provider() -> None:
    """Register the multimodal provider before model and processor creation."""

    # MultiModalRegistry resolves the architecture class before PluggableLayer
    # redirects construction to the OOT subclass.  Publish the qualified
    # processor factory on that lookup class as part of registration.
    processor_factory = NativeGemma4InvariantMultimodal.__dict__.get(
        "_processor_factory"
    )
    if processor_factory is None:
        raise RuntimeError("invariant Gemma 4 multimodal processor is not registered")
    if not hasattr(_NativeGemma4ForConditionalGeneration, "register_oot"):
        raise RuntimeError(
            "native Gemma4ForConditionalGeneration lacks register_oot; apply patches/vllm/0001-Add-Gemma4-plugin-compatibility-seams.patch"
        )
    _NativeGemma4ForConditionalGeneration._processor_factory = processor_factory
    _NativeGemma4ForConditionalGeneration.register_oot(
        NativeGemma4InvariantMultimodal
    )


__all__ = [
    "NativeGemma4InvariantMultimodal",
    "register_native_gemma4_mm_provider",
]
