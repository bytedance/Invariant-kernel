# Copyright (c) 2026 ByteDance Ltd. and/or its affiliates
# SPDX-License-Identifier: MIT

from __future__ import annotations

import dataclasses
import inspect
import json
from pathlib import Path
from typing import Any

import torch

try:
    from safetensors import safe_open
except ImportError:  # pragma: no cover - optional in bare-CPU contract environments
    safe_open = None

from invariant_kernel.integrations.transformers.gemma4.invariant_vision import (
    _accepts_num_frames_per_video,
)
from invariant_kernel.integrations.transformers.gemma4.lm_objective import (
    SparseTargetLogpModelOutput,
    compute_sparse_target_logps,
)

from invariant_kernel.integrations.transformers.gemma4.sft_objective import (
    SFT_PER_SAMPLE,
    SFT_PER_SAMPLE_LOSS_BACKEND_DEFAULT,
    SFT_PER_TOKEN,
    SparseSFTLossWithStats,
    attach_sparse_sft_loss_stats,
    compute_sparse_sft_loss_from_hidden_states,
    split_sparse_sft_loss_result,
    validate_sft_loss_mode,
    validate_sft_per_sample_loss_backend,
)

try:
    from transformers.cache_utils import Cache
    from transformers.models.gemma4.modeling_gemma4 import (
        Gemma4CausalLMOutputWithPast,
        Gemma4ForConditionalGeneration,
        Gemma4Model,
        Gemma4ModelOutputWithPast,
        create_masks_for_generate,
        torch_compilable_check,
    )
    from transformers.utils.generic import can_return_tuple
    from transformers.utils.hub import cached_file
except ImportError:
    Cache = None
    Gemma4CausalLMOutputWithPast = None
    Gemma4ForConditionalGeneration = None
    Gemma4Model = None
    Gemma4ModelOutputWithPast = None
    can_return_tuple = None
    cached_file = None
    create_masks_for_generate = None
    torch_compilable_check = None


class Gemma4SparseSFTMixin:
    """Shared SFT loss controls for Gemma4-compatible model wrappers."""

    def _init_sparse_sft_state(self) -> None:
        self.use_sparse_training_loss = True
        self.use_global_token_weighted_loss = False
        self.sft_loss_mode = SFT_PER_TOKEN
        self.sft_per_sample_loss_backend = SFT_PER_SAMPLE_LOSS_BACKEND_DEFAULT
        self.accepts_loss_kwargs = False

    def set_sparse_training_loss(self, enabled: bool = True) -> None:
        self.use_sparse_training_loss = bool(enabled)

    def set_global_token_weighted_loss(self, enabled: bool = True) -> None:
        self.use_global_token_weighted_loss = bool(enabled)
        self.accepts_loss_kwargs = enabled or self.sft_loss_mode == SFT_PER_SAMPLE

    def set_sft_loss_mode(self, loss_mode: str) -> None:
        self.sft_loss_mode = validate_sft_loss_mode(loss_mode)
        self.accepts_loss_kwargs = (
            self.use_global_token_weighted_loss
            or self.sft_loss_mode == SFT_PER_SAMPLE
        )

    def set_sft_per_sample_loss_backend(self, backend: str) -> None:
        self.sft_per_sample_loss_backend = validate_sft_per_sample_loss_backend(backend)

    def _final_logit_softcapping(self) -> float | None:
        config = getattr(self, "config", None)
        text_config = config.get_text_config() if hasattr(config, "get_text_config") else config
        value = getattr(text_config, "final_logit_softcapping", None)
        return None if value is None else float(value)

    def _compute_sparse_sft_loss(
        self,
        *,
        hidden_states: torch.Tensor,
        labels: torch.Tensor,
        attention_mask: torch.Tensor | None,
        position_ids: torch.Tensor | None,
        sft_token_sample_ids: torch.Tensor | None,
        sft_num_samples: torch.Tensor | int | None,
        sft_sample_token_counts: torch.Tensor | None,
        num_items_in_batch: torch.Tensor | int | float | None,
        return_per_sample_stats: bool = False,
    ) -> torch.Tensor | SparseSFTLossWithStats:
        return compute_sparse_sft_loss_from_hidden_states(
            loss_mode=self.sft_loss_mode,
            per_sample_backend=self.sft_per_sample_loss_backend,
            use_global_token_weighted_loss=self.use_global_token_weighted_loss,
            lm_head=self.lm_head,
            hidden_states=hidden_states,
            labels=labels,
            attention_mask=attention_mask,
            position_ids=position_ids,
            sft_token_sample_ids=sft_token_sample_ids,
            sft_num_samples=sft_num_samples,
            sft_sample_token_counts=sft_sample_token_counts,
            trainer_loss_denominator=num_items_in_batch,
            final_logit_softcapping=self._final_logit_softcapping(),
            return_per_sample_stats=return_per_sample_stats,
        )


class DummyMediaZeroDependencyMixin:
    dummy_vision_enabled: bool = True
    dummy_vision_only_training: bool = True
    dummy_vision_mode: str = "missing_branch"
    dummy_video_num_frames: int = 1

    def _should_add_dummy_vision(self) -> bool:
        if not self.dummy_vision_enabled:
            return False
        if self.dummy_vision_only_training and not self.training:
            return False
        if self.vision_tower is None or self.embed_vision is None:
            return False
        return True

    @staticmethod
    def _has_real_visual_tensor(value: torch.Tensor | None) -> bool:
        return (
            value is not None
            and isinstance(value, torch.Tensor)
            and value.numel() > 0
            and value.shape[0] > 0
        )

    @staticmethod
    def _has_real_audio_tensor(
        input_features: torch.Tensor | None,
        input_features_mask: torch.Tensor | None,
    ) -> bool:
        return (
            input_features is not None
            and input_features_mask is not None
            and isinstance(input_features, torch.Tensor)
            and isinstance(input_features_mask, torch.Tensor)
            and input_features.numel() > 0
            and input_features_mask.numel() > 0
            and input_features.shape[0] > 0
        )

    @staticmethod
    def _add_zero_dep(
        zero_dep: torch.Tensor | None,
        new_dep: torch.Tensor,
    ) -> torch.Tensor:
        return new_dep if zero_dep is None else zero_dep + new_dep

    @staticmethod
    def _coalesce_pooler_output(
        features: torch.Tensor | tuple[torch.Tensor, ...] | list[torch.Tensor],
    ) -> torch.Tensor:
        """Accept both legacy Tensor and transformers >= 5.19 tuple[Tensor, ...] pooler_output."""
        if isinstance(features, torch.Tensor):
            return features
        if isinstance(features, (tuple, list)):
            if not features:
                raise ValueError("Gemma4 pooler_output sequence must be non-empty")
            if len(features) == 1:
                return features[0]
            return torch.cat(features, dim=0)
        raise TypeError(
            "Gemma4 pooler_output must be a Tensor or sequence of Tensors, "
            f"got {type(features).__name__}"
        )

    def _make_dummy_visual_inputs(
        self,
        ref_tensor: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        vision_config = self.config.vision_config
        patch_size = int(vision_config.patch_size)
        pooling_kernel_size = int(vision_config.pooling_kernel_size)
        valid_patches = pooling_kernel_size * pooling_kernel_size
        patch_dim = 3 * patch_size * patch_size

        pixel_values = torch.zeros(
            1,
            valid_patches,
            patch_dim,
            device=ref_tensor.device,
            dtype=ref_tensor.dtype,
        )
        coords = [
            [x, y]
            for y in range(pooling_kernel_size)
            for x in range(pooling_kernel_size)
        ]
        position_ids = torch.tensor(
            coords,
            device=ref_tensor.device,
            dtype=torch.long,
        ).view(1, valid_patches, 2)
        return pixel_values, position_ids

    def _dummy_image_zero_dep(self, ref_tensor: torch.Tensor) -> torch.Tensor:
        pixel_values, image_position_ids = self._make_dummy_visual_inputs(ref_tensor)
        image_features = self._coalesce_pooler_output(
            self.get_image_features(
                pixel_values=pixel_values,
                image_position_ids=image_position_ids,
                return_dict=True,
            ).pooler_output
        )
        return image_features.sum() * 0.0

    def _video_features_requires_num_frames(self) -> bool:
        target = getattr(self, "_gemma4_original_get_video_features", self.get_video_features)
        return _accepts_num_frames_per_video(target)

    def _call_get_video_features(
        self,
        pixel_values_videos: torch.Tensor,
        video_position_ids: torch.Tensor | None = None,
        num_frames_per_video: torch.Tensor | None = None,
    ) -> Any:
        if self._video_features_requires_num_frames():
            if pixel_values_videos.ndim == 4:
                if num_frames_per_video is None:
                    num_frames_per_video = torch.full(
                        (int(pixel_values_videos.shape[0]),),
                        int(pixel_values_videos.shape[1]),
                        dtype=torch.long,
                        device=pixel_values_videos.device,
                    )
                pixel_values_videos = pixel_values_videos.flatten(0, 1)
                if video_position_ids is not None and video_position_ids.ndim == 4:
                    video_position_ids = video_position_ids.flatten(0, 1)
            elif num_frames_per_video is None:
                num_frames_per_video = torch.tensor(
                    [int(pixel_values_videos.shape[0])],
                    dtype=torch.long,
                    device=pixel_values_videos.device,
                )
            return self.get_video_features(
                pixel_values_videos=pixel_values_videos,
                video_position_ids=video_position_ids,
                num_frames_per_video=num_frames_per_video,
                return_dict=True,
            )
        return self.get_video_features(
            pixel_values_videos=pixel_values_videos,
            video_position_ids=video_position_ids,
            return_dict=True,
        )

    def _dummy_video_zero_dep(self, ref_tensor: torch.Tensor) -> torch.Tensor:
        pixel_values, image_position_ids = self._make_dummy_visual_inputs(ref_tensor)
        if self._video_features_requires_num_frames():
            pixel_values_videos = pixel_values.expand(
                self.dummy_video_num_frames,
                pixel_values.shape[1],
                pixel_values.shape[2],
            ).contiguous()
            video_position_ids = image_position_ids.expand(
                self.dummy_video_num_frames,
                image_position_ids.shape[1],
                image_position_ids.shape[2],
            ).contiguous()
            num_frames_per_video = torch.tensor(
                [self.dummy_video_num_frames],
                device=ref_tensor.device,
                dtype=torch.long,
            )
            video_output = self._call_get_video_features(
                pixel_values_videos=pixel_values_videos,
                video_position_ids=video_position_ids,
                num_frames_per_video=num_frames_per_video,
            )
        else:
            pixel_values_videos = (
                pixel_values.unsqueeze(0)
                .expand(
                    1,
                    self.dummy_video_num_frames,
                    pixel_values.shape[1],
                    pixel_values.shape[2],
                )
                .contiguous()
            )
            video_position_ids = (
                image_position_ids.unsqueeze(0)
                .expand(
                    1,
                    self.dummy_video_num_frames,
                    image_position_ids.shape[1],
                    image_position_ids.shape[2],
                )
                .contiguous()
            )
            video_output = self._call_get_video_features(
                pixel_values_videos=pixel_values_videos,
                video_position_ids=video_position_ids,
            )
        video_features = self._coalesce_pooler_output(video_output.pooler_output)
        return video_features.sum() * 0.0

    def _should_add_dummy_audio(self) -> bool:
        if not self.dummy_vision_enabled:
            return False
        if self.dummy_vision_only_training and not self.training:
            return False
        if self.audio_tower is None or self.embed_audio is None:
            return False
        return True

    def _dummy_audio_zero_dep(self, ref_tensor: torch.Tensor) -> torch.Tensor:
        audio_config = self.config.audio_config
        feature_size = int(
            getattr(audio_config, "feature_size", 0)
            or audio_config.subsampling_conv_channels[0]
        )
        input_features = torch.zeros(
            1,
            4,
            feature_size,
            device=ref_tensor.device,
            dtype=ref_tensor.dtype,
        )
        input_features_mask = torch.ones(
            1,
            4,
            device=ref_tensor.device,
            dtype=torch.bool,
        )
        audio_output = self.get_audio_features(
            input_features=input_features,
            input_features_mask=input_features_mask,
            return_dict=True,
        )
        return self._coalesce_pooler_output(audio_output.pooler_output).sum() * 0.0

    def _should_dummy_image(
        self,
        pixel_values: torch.Tensor | None,
        pixel_values_videos: torch.Tensor | None,
    ) -> bool:
        if not self._should_add_dummy_vision():
            return False
        has_image = self._has_real_visual_tensor(pixel_values)
        has_video = self._has_real_visual_tensor(pixel_values_videos)
        if self.dummy_vision_mode == "missing_branch":
            return not has_image
        if self.dummy_vision_mode == "missing_visual_only":
            return not has_image and not has_video
        raise ValueError(f"Unknown dummy_vision_mode: {self.dummy_vision_mode}")

    def _should_dummy_video(
        self,
        pixel_values: torch.Tensor | None,
        pixel_values_videos: torch.Tensor | None,
    ) -> bool:
        if not self._should_add_dummy_vision():
            return False
        has_video = self._has_real_visual_tensor(pixel_values_videos)
        if self.dummy_vision_mode == "missing_branch":
            return not has_video
        if self.dummy_vision_mode == "missing_visual_only":
            return False
        raise ValueError(f"Unknown dummy_vision_mode: {self.dummy_vision_mode}")

    def _should_dummy_audio(
        self,
        input_features: torch.Tensor | None,
        input_features_mask: torch.Tensor | None,
    ) -> bool:
        if not self._should_add_dummy_audio():
            return False
        has_audio = self._has_real_audio_tensor(input_features, input_features_mask)
        if self.dummy_vision_mode == "missing_branch":
            return not has_audio
        if self.dummy_vision_mode == "missing_visual_only":
            return False
        raise ValueError(f"Unknown dummy_vision_mode: {self.dummy_vision_mode}")


if Gemma4Model is not None:

    class Gemma4ModelWithDummyMediaZeroDependency(
        DummyMediaZeroDependencyMixin,
        Gemma4Model,
    ):
        @can_return_tuple
        def forward(
            self,
            input_ids: torch.LongTensor | None = None,
            pixel_values: torch.FloatTensor | None = None,
            pixel_values_videos: torch.FloatTensor | None = None,
            input_features: torch.FloatTensor | None = None,
            attention_mask: torch.Tensor | None = None,
            input_features_mask: torch.Tensor | None = None,
            position_ids: torch.LongTensor | None = None,
            past_key_values: Any | None = None,
            mm_token_type_ids: torch.LongTensor | None = None,
            inputs_embeds: torch.FloatTensor | None = None,
            use_cache: bool | None = None,
            image_position_ids: torch.LongTensor | None = None,
            video_position_ids: torch.LongTensor | None = None,
            num_frames_per_video: torch.LongTensor | None = None,
            per_layer_inputs: torch.Tensor | None = None,
            **kwargs: Any,
        ) -> Any:
            del mm_token_type_ids
            if past_key_values is None and "cache" in kwargs:
                past_key_values = kwargs.pop("cache")
            if (input_ids is None) ^ (inputs_embeds is not None):
                raise ValueError("You must specify exactly one of input_ids or inputs_embeds")
            if input_ids is not None and per_layer_inputs is not None:
                raise ValueError("You cannot specify per_layer_inputs if input_ids is provided")

            image_mask, video_mask, audio_mask = self.get_placeholder_mask(
                input_ids,
                inputs_embeds,
            )
            multimodal_mask = image_mask | video_mask | audio_mask

            llm_input_ids = None
            if inputs_embeds is None:
                llm_input_ids = input_ids.clone()
                llm_input_ids = torch.where(
                    multimodal_mask,
                    self.config.text_config.pad_token_id,
                    llm_input_ids,
                )
                inputs_embeds = self.get_input_embeddings()(llm_input_ids)

            if per_layer_inputs is None and self.config.get_text_config().hidden_size_per_layer_input:
                pad_input_ids = torch.full(
                    (1,),
                    self.config.text_config.pad_token_id,
                    device=inputs_embeds.device,
                    dtype=torch.long,
                )
                pad_embedding = self.language_model.embed_tokens(pad_input_ids).squeeze(0)
                multimodal_mask = multimodal_mask.to(inputs_embeds.device)
                llm_inputs_embeds = torch.where(
                    multimodal_mask[..., None],
                    pad_embedding.view(1, 1, -1),
                    inputs_embeds,
                )
                per_layer_inputs = self.language_model.get_per_layer_inputs(
                    llm_input_ids,
                    llm_inputs_embeds,
                )

            image_output = None
            video_output = None
            audio_output = None
            image_features = None
            video_features = None
            audio_features = None
            dummy_zero_dep = None

            if pixel_values is not None:
                image_output = self.get_image_features(
                    pixel_values,
                    image_position_ids,
                    return_dict=True,
                )
                image_features = self._coalesce_pooler_output(image_output.pooler_output)
                image_features = image_features.to(inputs_embeds.device, inputs_embeds.dtype)
                n_image_tokens = image_mask.sum()
                image_mask_expanded = (
                    image_mask.unsqueeze(-1).expand_as(inputs_embeds).to(inputs_embeds.device)
                )
                torch_compilable_check(
                    inputs_embeds[image_mask_expanded].numel() == image_features.numel(),
                    f"Image features and image tokens do not match, tokens: {n_image_tokens}, "
                    f"features: {image_features.shape[0]}",
                )
                inputs_embeds = inputs_embeds.masked_scatter(
                    image_mask_expanded,
                    image_features,
                )
            elif self._should_dummy_image(pixel_values, pixel_values_videos):
                dummy_zero_dep = self._add_zero_dep(
                    dummy_zero_dep,
                    self._dummy_image_zero_dep(inputs_embeds),
                )

            if pixel_values_videos is not None:
                video_output = self._call_get_video_features(
                    pixel_values_videos,
                    video_position_ids,
                    num_frames_per_video=num_frames_per_video,
                )
                video_features = self._coalesce_pooler_output(video_output.pooler_output)
                video_features = video_features.to(inputs_embeds.device, inputs_embeds.dtype)
                n_video_tokens = video_mask.sum()
                video_mask_expanded = (
                    video_mask.unsqueeze(-1).expand_as(inputs_embeds).to(inputs_embeds.device)
                )
                torch_compilable_check(
                    inputs_embeds[video_mask_expanded].numel() == video_features.numel(),
                    f"Video features and video tokens do not match, tokens: {n_video_tokens}, "
                    f"features: {video_features.shape[0]}",
                )
                inputs_embeds = inputs_embeds.masked_scatter(
                    video_mask_expanded,
                    video_features,
                )
            elif self._should_dummy_video(pixel_values, pixel_values_videos):
                dummy_zero_dep = self._add_zero_dep(
                    dummy_zero_dep,
                    self._dummy_video_zero_dep(inputs_embeds),
                )

            if input_features is not None and input_features_mask is not None:
                audio_output = self.get_audio_features(
                    input_features,
                    input_features_mask,
                    return_dict=True,
                )
                audio_features = self._coalesce_pooler_output(audio_output.pooler_output)
                audio_features = audio_features[
                    audio_output.attention_mask.to(audio_features.device)
                ]
                n_audio_tokens = audio_mask.sum()
                audio_mask_expanded = (
                    audio_mask.unsqueeze(-1).expand_as(inputs_embeds).to(inputs_embeds.device)
                )
                torch_compilable_check(
                    inputs_embeds[audio_mask_expanded].numel() == audio_features.numel(),
                    f"Audio features and audio tokens do not match, tokens: {n_audio_tokens}, "
                    f"features: {audio_features.shape[0] * audio_features.shape[1]}",
                )
                inputs_embeds = inputs_embeds.masked_scatter(
                    audio_mask_expanded,
                    audio_features.to(inputs_embeds.device, inputs_embeds.dtype),
                )
            elif self._should_dummy_audio(input_features, input_features_mask):
                dummy_zero_dep = self._add_zero_dep(
                    dummy_zero_dep,
                    self._dummy_audio_zero_dep(inputs_embeds),
                )

            if dummy_zero_dep is not None:
                inputs_embeds = inputs_embeds + dummy_zero_dep.to(
                    device=inputs_embeds.device,
                    dtype=inputs_embeds.dtype,
                )

            if position_ids is None:
                past_seen_tokens = (
                    past_key_values.get_seq_length()
                    if past_key_values is not None
                    else 0
                )
                position_ids = torch.arange(inputs_embeds.shape[1], device=inputs_embeds.device)
                position_ids = (position_ids + past_seen_tokens).unsqueeze(0)

            if not isinstance(causal_mask_mapping := attention_mask, dict):
                mask_kwargs = {
                    "config": self.config.get_text_config(),
                    "inputs_embeds": inputs_embeds,
                    "attention_mask": attention_mask,
                    "position_ids": position_ids,
                }
                mask_params = inspect.signature(create_masks_for_generate).parameters
                if "cache" in mask_params:
                    mask_kwargs["cache"] = past_key_values
                else:
                    mask_kwargs["past_key_values"] = past_key_values
                causal_mask_mapping = create_masks_for_generate(**mask_kwargs)

            lm_fn = getattr(self.language_model, "forward", self.language_model)
            lm_params = inspect.signature(lm_fn).parameters
            lm_cache_kwargs = (
                {"cache": past_key_values}
                if "cache" in lm_params
                else {"past_key_values": past_key_values}
            )
            outputs = self.language_model(
                per_layer_inputs=per_layer_inputs,
                attention_mask=causal_mask_mapping,
                position_ids=position_ids,
                inputs_embeds=inputs_embeds,
                use_cache=use_cache,
                return_dict=True,
                **lm_cache_kwargs,
                **kwargs,
            )

            out_fields = {f.name for f in dataclasses.fields(Gemma4ModelOutputWithPast)}
            out_kwargs: dict[str, Any] = {
                "last_hidden_state": outputs.last_hidden_state,
                "hidden_states": outputs.hidden_states,
                "attentions": outputs.attentions,
                "shared_kv_states": outputs.shared_kv_states,
            }
            cache_val = getattr(outputs, "past_key_values", getattr(outputs, "cache", None))
            if "past_key_values" in out_fields:
                out_kwargs["past_key_values"] = cache_val
            elif "cache" in out_fields:
                out_kwargs["cache"] = cache_val
            if "image_hidden_states" in out_fields:
                out_kwargs["image_hidden_states"] = (
                    image_features if pixel_values is not None else None
                )
            elif "image_outputs" in out_fields:
                out_kwargs["image_outputs"] = (
                    image_output if pixel_values is not None else None
                )
            if "video_outputs" in out_fields:
                out_kwargs["video_outputs"] = (
                    video_output if pixel_values_videos is not None else None
                )
            if "audio_hidden_states" in out_fields:
                out_kwargs["audio_hidden_states"] = (
                    audio_features if input_features is not None else None
                )
            elif "audio_outputs" in out_fields:
                out_kwargs["audio_outputs"] = (
                    audio_output if input_features is not None else None
                )
            return Gemma4ModelOutputWithPast(**out_kwargs)

else:
    Gemma4ModelWithDummyMediaZeroDependency = None


if Gemma4ForConditionalGeneration is not None:

    class Gemma4ForConditionalGenerationWithSparseSFTLoss(
        Gemma4SparseSFTMixin,
        Gemma4ForConditionalGeneration,
    ):
        """Gemma4 HF subclass with sparse SFT loss controls.

        This class wires the SFT objective surface plus Gemma4 reference
        dummy-media and ZeRO/FSDP loading compatibility fixes.
        """

        def __init__(self, config: Any) -> None:
            super().__init__(config)
            if Gemma4ModelWithDummyMediaZeroDependency is not None:
                self.model = Gemma4ModelWithDummyMediaZeroDependency(config)
                self.tie_weights()
                base_unexpected = set(
                    getattr(self, "_keys_to_ignore_on_load_unexpected", set()) or set()
                )
                model_unexpected = {
                    f"model.{name}"
                    for name in getattr(self.model, "_keys_to_ignore_on_load_unexpected", [])
                }
                self._keys_to_ignore_on_load_unexpected = base_unexpected | model_unexpected
            self._init_sparse_sft_state()

        def set_dummy_vision(
            self,
            enabled: bool = True,
            mode: str = "missing_branch",
            only_training: bool = True,
            dummy_video_num_frames: int = 1,
        ) -> None:
            self.model.dummy_vision_enabled = enabled
            self.model.dummy_vision_mode = mode
            self.model.dummy_vision_only_training = only_training
            self.model.dummy_video_num_frames = dummy_video_num_frames

        def forward(
            self,
            input_ids: torch.Tensor | None = None,
            pixel_values: torch.Tensor | None = None,
            pixel_values_videos: torch.Tensor | None = None,
            input_features: torch.Tensor | None = None,
            attention_mask: torch.Tensor | None = None,
            input_features_mask: torch.Tensor | None = None,
            position_ids: torch.Tensor | None = None,
            image_position_ids: torch.Tensor | None = None,
            video_position_ids: torch.Tensor | None = None,
            past_key_values: Any | None = None,
            mm_token_type_ids: torch.Tensor | None = None,
            inputs_embeds: torch.Tensor | None = None,
            labels: torch.Tensor | None = None,
            use_cache: bool | None = None,
            logits_to_keep: int | torch.Tensor = 0,
            sft_token_sample_ids: torch.Tensor | None = None,
            sft_num_samples: torch.Tensor | int | None = None,
            sft_sample_token_counts: torch.Tensor | None = None,
            sft_sample_dataset_ids: torch.Tensor | None = None,
            sft_step_total_samples: torch.Tensor | None = None,
            return_response_logps: bool = False,
            logp_reduction: str = "sum",
            **kwargs: Any,
        ) -> Any:
            del mm_token_type_ids, sft_step_total_samples
            if past_key_values is None and "cache" in kwargs:
                past_key_values = kwargs.pop("cache")
            num_items_in_batch = kwargs.pop("num_items_in_batch", None)
            if labels is None or (not self.use_sparse_training_loss and not return_response_logps):
                return super().forward(
                    input_ids=input_ids,
                    pixel_values=pixel_values,
                    pixel_values_videos=pixel_values_videos,
                    input_features=input_features,
                    labels=labels,
                    attention_mask=attention_mask,
                    input_features_mask=input_features_mask,
                    position_ids=position_ids,
                    image_position_ids=image_position_ids,
                    video_position_ids=video_position_ids,
                    past_key_values=past_key_values,
                    mm_token_type_ids=None,
                    inputs_embeds=inputs_embeds,
                    use_cache=use_cache,
                    logits_to_keep=logits_to_keep,
                    **kwargs,
                )

            outputs = self.model(
                input_ids=input_ids,
                pixel_values=pixel_values,
                pixel_values_videos=pixel_values_videos,
                input_features=input_features,
                attention_mask=attention_mask,
                input_features_mask=input_features_mask,
                position_ids=position_ids,
                image_position_ids=image_position_ids,
                video_position_ids=video_position_ids,
                past_key_values=past_key_values,
                mm_token_type_ids=None,
                inputs_embeds=inputs_embeds,
                use_cache=use_cache,
                return_dict=True,
                **kwargs,
            )
            hidden_states = getattr(outputs, "last_hidden_state", None)
            if hidden_states is None:
                raise RuntimeError("Gemma4 sparse SFT loss requires last_hidden_state from the base model")
            if return_response_logps:
                result = compute_sparse_target_logps(
                    self.lm_head,
                    hidden_states,
                    labels,
                    attention_mask=attention_mask,
                    final_logit_softcapping=self._final_logit_softcapping(),
                    reduction=logp_reduction,
                )
                return SparseTargetLogpModelOutput(
                    response_logps=result.logps,
                    response_token_counts=result.token_counts,
                )
            loss_result = self._compute_sparse_sft_loss(
                hidden_states=hidden_states,
                labels=labels,
                attention_mask=attention_mask,
                position_ids=position_ids,
                sft_token_sample_ids=sft_token_sample_ids,
                sft_num_samples=sft_num_samples,
                sft_sample_token_counts=sft_sample_token_counts,
                num_items_in_batch=num_items_in_batch,
                return_per_sample_stats=sft_sample_dataset_ids is not None,
            )
            loss, per_dataset_stats = split_sparse_sft_loss_result(
                loss_result,
                sft_sample_dataset_ids,
            )
            lm_out_fields = {f.name for f in dataclasses.fields(Gemma4CausalLMOutputWithPast)}
            lm_out_kwargs: dict[str, Any] = {
                "loss": loss,
                "logits": None,
                "hidden_states": outputs.hidden_states,
                "attentions": outputs.attentions,
                "shared_kv_states": getattr(outputs, "shared_kv_states", None),
            }
            if "cache" in lm_out_fields:
                lm_out_kwargs["cache"] = getattr(
                    outputs, "cache", getattr(outputs, "past_key_values", None)
                )
            elif "past_key_values" in lm_out_fields:
                lm_out_kwargs["past_key_values"] = getattr(
                    outputs, "past_key_values", getattr(outputs, "cache", None)
                )
            if "image_hidden_states" in lm_out_fields:
                lm_out_kwargs["image_hidden_states"] = getattr(
                    outputs, "image_hidden_states", None
                )
            elif "image_outputs" in lm_out_fields:
                lm_out_kwargs["image_outputs"] = getattr(outputs, "image_outputs", None)
            if "video_outputs" in lm_out_fields:
                lm_out_kwargs["video_outputs"] = getattr(outputs, "video_outputs", None)
            if "audio_hidden_states" in lm_out_fields:
                lm_out_kwargs["audio_hidden_states"] = getattr(
                    outputs, "audio_hidden_states", None
                )
            elif "audio_outputs" in lm_out_fields:
                lm_out_kwargs["audio_outputs"] = getattr(outputs, "audio_outputs", None)
            if "router_logits" in lm_out_fields:
                lm_out_kwargs["router_logits"] = getattr(outputs, "router_logits", None)
            output = Gemma4CausalLMOutputWithPast(**lm_out_kwargs)
            return attach_sparse_sft_loss_stats(output, per_dataset_stats)

else:
    Gemma4ForConditionalGenerationWithSparseSFTLoss = None


def _find_safetensors_index(
    model_name_or_path: str,
    *,
    cache_dir: str | Path | None = None,
    revision: str | None = None,
) -> Path | None:
    local_path = Path(model_name_or_path)
    if local_path.is_dir():
        index_path = local_path / "model.safetensors.index.json"
        return index_path if index_path.exists() else None
    if cached_file is None:
        return None
    cache_kwargs: dict[str, Any] = {"local_files_only": True}
    if cache_dir is not None:
        cache_kwargs["cache_dir"] = cache_dir
    if revision is not None:
        cache_kwargs["revision"] = revision
    try:
        resolved = cached_file(
            model_name_or_path,
            "model.safetensors.index.json",
            **cache_kwargs,
        )
    except Exception:
        return None
    return Path(resolved) if resolved is not None else None


def _find_single_safetensors_file(
    model_name_or_path: str,
    *,
    cache_dir: str | Path | None = None,
    revision: str | None = None,
) -> Path | None:
    local_path = Path(model_name_or_path)
    if local_path.is_dir():
        tensor_path = local_path / "model.safetensors"
        return tensor_path if tensor_path.exists() else None
    if cached_file is None:
        return None
    cache_kwargs: dict[str, Any] = {"local_files_only": True}
    if cache_dir is not None:
        cache_kwargs["cache_dir"] = cache_dir
    if revision is not None:
        cache_kwargs["revision"] = revision
    try:
        resolved = cached_file(
            model_name_or_path,
            "model.safetensors",
            **cache_kwargs,
        )
    except Exception:
        return None
    return Path(resolved) if resolved is not None else None


def restore_gemma4_checkpoint_buffers(
    model: torch.nn.Module,
    model_name_or_path: str,
    cache_dir: str | Path | None = None,
    revision: str | None = None,
    *,
    strict: bool = False,
) -> list[str]:
    if not isinstance(model, Gemma4SparseSFTMixin):
        return []

    named_buffers = dict(model.named_buffers())
    if not named_buffers:
        return []

    file_to_buffer_names: dict[Path, list[str]] = {}
    index_path = _find_safetensors_index(
        model_name_or_path,
        cache_dir=cache_dir,
        revision=revision,
    )
    if index_path is not None:
        weight_map = json.loads(index_path.read_text(encoding="utf-8")).get("weight_map", {})
        for name, filename in weight_map.items():
            if name in named_buffers:
                file_to_buffer_names.setdefault(index_path.parent / filename, []).append(name)
    else:
        tensor_path = _find_single_safetensors_file(
            model_name_or_path,
            cache_dir=cache_dir,
            revision=revision,
        )
        if tensor_path is None:
            if strict:
                raise RuntimeError(
                    f"Gemma 4 strict checkpoint load could not locate safetensors files for "
                    f"{model_name_or_path!r} (cache_dir={cache_dir!r}, revision={revision!r}) "
                    "to restore checkpoint buffers."
                )
            return []
        if safe_open is None:
            raise ModuleNotFoundError("safetensors is required to load checkpoint buffers")
        with safe_open(tensor_path, framework="pt", device="cpu") as handle:
            buffer_names = [name for name in handle.keys() if name in named_buffers]
        if buffer_names:
            file_to_buffer_names[tensor_path] = buffer_names

    loaded_buffers: list[str] = []
    for tensor_path, buffer_names in file_to_buffer_names.items():
        if safe_open is None:
            raise ModuleNotFoundError("safetensors is required to load checkpoint buffers")
        with safe_open(tensor_path, framework="pt", device="cpu") as handle:
            for name in buffer_names:
                checkpoint_tensor = handle.get_tensor(name)
                target_buffer = named_buffers[name]
                if tuple(checkpoint_tensor.shape) != tuple(target_buffer.shape):
                    raise ValueError(
                        f"Checkpoint buffer shape mismatch for {name}: "
                        f"checkpoint={tuple(checkpoint_tensor.shape)} "
                        f"model={tuple(target_buffer.shape)}"
                    )
                target_buffer.copy_(
                    checkpoint_tensor.to(
                        device=target_buffer.device,
                        dtype=target_buffer.dtype,
                    )
                )
                loaded_buffers.append(name)
    if strict and not loaded_buffers:
        raise RuntimeError(
            f"Gemma 4 strict checkpoint load restored zero safetensors buffers from "
            f"{model_name_or_path!r} (cache_dir={cache_dir!r}, revision={revision!r})."
        )
    return loaded_buffers


def patch_gemma4_liger_rms_norm(model: torch.nn.Module) -> dict[str, int | bool]:
    try:
        from liger_kernel.transformers.monkey_patch import _patch_rms_norm_module
    except ImportError:
        return {
            "patched_rms_norm": 0,
            "skipped_rms_norm": 0,
            "skipped_audio_rms_norm": 0,
            "liger_available": False,
            "liger_block_row_int64_safe": False,
        }

    from invariant_kernel.integrations.transformers.gemma4.liger_rms_norm import (
        install_gemma4_liger_rms_norm_int64_patch,
    )

    liger_block_row_int64_safe = install_gemma4_liger_rms_norm_int64_patch()

    patched_rms_norm = 0
    skipped_rms_norm = 0
    skipped_audio_rms_norm = 0
    for module_name, module in model.named_modules():
        if module.__class__.__name__ != "Gemma4RMSNorm":
            continue
        if "audio_tower" in module_name:
            skipped_audio_rms_norm += 1
            continue
        if not getattr(module, "with_scale", True) or not hasattr(module, "weight"):
            skipped_rms_norm += 1
            continue
        _patch_rms_norm_module(
            module,
            offset=0.0,
            eps=getattr(module, "eps", 1e-6),
            casting_mode="gemma",
            in_place=False,
        )
        patched_rms_norm += 1

    return {
        "patched_rms_norm": patched_rms_norm,
        "skipped_rms_norm": skipped_rms_norm,
        "skipped_audio_rms_norm": skipped_audio_rms_norm,
        "liger_available": True,
        "liger_block_row_int64_safe": liger_block_row_int64_safe,
    }


def _gemma4_prepared_moe_base(model: torch.nn.Module) -> tuple[str | None, int]:
    """Validate a uniformly installed successor before repeated preparation."""
    from .gather_moe import _gather_experts_forward
    from .invariant_moe import _is_target_experts
    from .native_schedule_moe import _native_schedule_experts_forward

    targets = [module for module in model.modules() if _is_target_experts(module)]
    methods = [getattr(module.forward, "__func__", None) for module in targets]
    for name, method in (("gather", _gather_experts_forward),
                         ("native_schedule", _native_schedule_experts_forward)):
        if method not in methods:
            continue
        if any(value is not method for value in methods):
            raise RuntimeError("Gemma aggregate preparation found mixed bounded expert bindings")
        for module in targets:
            if (type(getattr(module, "_gemma4_moe_token_chunk", None)) is not int
                    or module._gemma4_moe_token_chunk != 16384
                    or getattr(module, "_gemma4_moe_direct_accumulation", None) is not True):
                raise RuntimeError("Gemma aggregate MoE chunk policy changed")
            if (getattr(module, "_gemma4_invariant_experts_installed", None) is not True
                    or getattr(module, "_gemma4_gather_moe_installed", None) is not True
                    or type(getattr(module, "_gemma4_allow_reference_experts", None)) is not bool
                    or getattr(module, "_gemma4_native_schedule_moe_installed", False)
                    is not (name == "native_schedule")):
                raise RuntimeError("Gemma aggregate MoE binding flags changed")
        return name, len(targets)
    return None, len(targets)


def _install_gemma4_bounded_moe_base(model: torch.nn.Module) -> dict[str, int]:
    from .memory_efficient_moe import install_gemma4_memory_efficient_moe

    kind, count = _gemma4_prepared_moe_base(model)
    if kind is not None:
        return {"installed": 0, "already_installed": count}
    return install_gemma4_memory_efficient_moe(model, token_chunk=16384, direct_accumulation=True)


def _install_gemma4_gather_moe_base(model: torch.nn.Module) -> dict[str, int]:
    from .gather_moe import install_gemma4_gather_moe

    kind, count = _gemma4_prepared_moe_base(model)
    if kind == "native_schedule":
        return {"installed": 0, "already_installed": count}
    return install_gemma4_gather_moe(model)


def _install_gemma4_training_optimizations(model: torch.nn.Module) -> dict[str, Any]:
    """Compose existing opt-in installers; retain the extracted model owner."""
    from .rms_norm_backward import install_gemma4_rms_norm_backward
    from .fused_swa import install_gemma4_fused_swa
    from .fused_mlp_activation import install_gemma4_fused_mlp_activation
    from .native_schedule_moe import install_gemma4_native_schedule_moe, NATIVE_SCHEDULE_MIN_TOKENS
    from .fused_head import install_gemma4_fused_head
    from .direct_rope import install_gemma4_direct_rope
    from .fused_attention_glue import install_gemma4_fused_attention_glue

    dense = model._gemma4_controlled_dense_mlp_patch_stats
    projections = dense["installed_dense_mlp_projections"] + dense["already_installed_dense_mlp_projections"]
    expected = {
        "rms_backward": model._gemma4_invariant_rms_norm_patch_stats["target_rms_norms"],
        "swa": 1,
        "gelu": projections // 3,
        "moe": model._gemma4_invariant_experts_patch_stats["target_experts"],
        "head": 1,
    }
    if projections % 3 or any(count <= 0 for count in expected.values()):
        raise RuntimeError("Gemma training optimizations require complete invariant norms, MLPs and experts")
    identities = {name: id(value) for name, value in model.named_parameters(remove_duplicate=False)}
    state_keys = tuple(model.state_dict())
    stats = {
        "enabled": True,
        "scope": "configured operator bindings; execution remains subject to each provider's guards",
        "swa_scope": "process-wide; use separate processes for current/candidate comparisons",
        "swa_backward_policy": "inherited; CuTe remains a separate opt-in",
        "rope_scope": "process-wide; original invariant fallback and FP32 rotary-buffer guards retained",
        "moe_token_chunk": 16384,
        "moe_direct_accumulation": True,
        "moe_native_min_tokens": NATIVE_SCHEDULE_MIN_TOKENS,
        "whole_mlp_remat": False,
        "router_gradient_policy": "inherited_bf16_scatter; stable accumulation is a separate opt-in",
        "rms_backward": install_gemma4_rms_norm_backward(model),
        "swa": install_gemma4_fused_swa(),
        "gelu": install_gemma4_fused_mlp_activation(model),
        "moe": _install_gemma4_bounded_moe_base(model),
        "head": install_gemma4_fused_head(model),
        "rope": install_gemma4_direct_rope(model, strict=True),
        "attention_glue": install_gemma4_fused_attention_glue(model),
        "moe_gather": _install_gemma4_gather_moe_base(model),
        "moe_native_schedule": install_gemma4_native_schedule_moe(model),
    }
    for name, count in expected.items():
        installed = stats[name]
        if installed["installed"] + installed["already_installed"] != count:
            raise RuntimeError(f"incomplete Gemma training optimization {name}: {installed}; expected {count}")
    rope = stats["rope"]
    if (rope["installed_direct_rope_callable"] + rope["already_installed_direct_rope_callable"] != 1
            or rope["target_text_rotaries"] != 1 or rope["direct_rope_route_active"] != 1):
        raise RuntimeError(f"incomplete Gemma direct RoPE binding: {rope}")
    for name, count in (("moe_gather", expected["moe"]),
                        ("moe_native_schedule", expected["moe"])):
        if stats[name]["installed"] + stats[name]["already_installed"] != count:
            raise RuntimeError(f"incomplete Gemma {name} binding: {stats[name]}")
    if (identities != {name: id(value) for name, value in model.named_parameters(remove_duplicate=False)}
            or state_keys != tuple(model.state_dict())):
        raise RuntimeError("Gemma training optimizations changed Parameter identity or checkpoint keys")
    from .invariant_router import _invariant_router_forward, _is_target_router
    routers = [module for module in model.modules() if _is_target_router(module)]
    if (len(routers) != model._gemma4_invariant_router_patch_stats["target_routers"]
            or any(getattr(module.forward, "__func__", None) is not _invariant_router_forward
                   or getattr(module, "_gemma4_stable_router_gradient_installed", False) for module in routers)):
        raise RuntimeError("aggregate Gemma training requires the inherited router backward")
    model._gemma4_training_optimization_stats = stats
    return stats


def _validate_gemma4_shallow_config(config: Any) -> None:
    """Validate per-layer Gemma 4 26B-A4B invariants while allowing non-30L layer counts."""
    getter = getattr(config, "get_text_config", None)
    text_cfg = getter() if callable(getter) else getattr(config, "text_config", config)
    expected = {
        "hidden_size": 2816,
        "num_attention_heads": 16,
        "num_experts": 128,
        "top_k_experts": 8,
        "sliding_window": 1024,
        "hidden_size_per_layer_input": 0,
        "num_kv_shared_layers": 0,
        "attention_k_eq_v": True,
        "attention_bias": False,
    }
    mismatches = [
        f"{name}={getattr(text_cfg, name, None)!r}, expected {value!r}"
        for name, value in expected.items()
        if getattr(
            text_cfg,
            name,
            0 if name in {"hidden_size_per_layer_input", "num_kv_shared_layers"} else None,
        )
        != value
    ]
    num_layers = int(getattr(text_cfg, "num_hidden_layers", 0) or 0)
    if num_layers < 1:
        mismatches.append(f"num_hidden_layers={num_layers!r}, expected >= 1")
    layer_types = tuple(getattr(text_cfg, "layer_types", ()) or ())
    if len(layer_types) != num_layers or not set(layer_types).issubset(
        {"sliding_attention", "full_attention"}
    ):
        mismatches.append(
            f"layer_types must have length {num_layers} with entries in "
            "{'sliding_attention', 'full_attention'}"
        )
    if mismatches:
        raise RuntimeError(
            "Unsupported Gemma 4 configuration:\n- " + "\n- ".join(mismatches)
        )


def prepare_gemma4_model_for_training(
    model: torch.nn.Module,
    *,
    require_invariant_router: bool = False,
    require_invariant_rms_norm: bool = False,
    require_invariant_output_projection: bool = False,
    require_invariant_rope: bool = False,
    require_invariant_logprobs: bool = False,
    require_invariant_moe: bool = False,
    require_invariant_vision: bool = False,
    enable_training_optimizations: bool = False,
    strict_census: bool = True,
) -> torch.nn.Module:
    """Prepare the existing HF patch, optionally enabling the qualified operators.

    Select optimizations before FSDP/optimizer construction. They preserve
    existing scoring-row semantics and never enable whole-MLP rematerialization.
    Causal SWA forward and direct RoPE are process-wide: optimized and current models run in
    separate processes. Set ``strict_census=False`` for shallow/non-30L models to skip
    full-depth 30L/27L layer-count census assertions while retaining all core operator
    replacements and per-layer geometry checks. This option does not itself grant model/RL
    admission.
    """
    from invariant_kernel.models.gemma4_26b_a4b import validate_config

    if type(enable_training_optimizations) is not bool:
        raise TypeError("enable_training_optimizations must be a bool")
    if type(strict_census) is not bool:
        raise TypeError("strict_census must be a bool")
    # A separately selected router VJP cannot silently enter either aggregate arm.
    # Fail before any prerequisite/optimization installer mutates the model.
    from .invariant_router import _is_target_router
    from .stable_router_install import _stable_router_forward
    for module in model.modules():
        if _is_target_router(module) and (
                getattr(module.forward, "__func__", None) is _stable_router_forward
                or getattr(module, "_gemma4_stable_router_gradient_installed", False)):
            raise RuntimeError("stable Gemma router gradients are a separate opt-in; use a fresh model for aggregate preparation")
    from .cute_swa_backward import validate_gemma4_cute_swa_backward
    validate_gemma4_cute_swa_backward(model, enabled=False)
    if enable_training_optimizations:
        from ._installation import modules_before_fsdp
        if not isinstance(model, Gemma4SparseSFTMixin):
            raise TypeError("Gemma training optimizations require the existing sparse HF training wrapper")
        for module in modules_before_fsdp(model, "enable Gemma training optimizations"):
            if hasattr(module, "_gemma4_before_mlp_remat"):
                raise RuntimeError("Gemma training optimizations do not include whole-MLP rematerialization")
    else:
        import sys
        swa = sys.modules.get("invariant_kernel.integrations.transformers.gemma4.fused_swa")
        rope = sys.modules.get("invariant_kernel.integrations.transformers.gemma4.direct_rope")
        if (getattr(model, "_gemma4_training_optimization_stats", {}).get("enabled")
                or (swa is not None and swa.invariant_attention._load_shared_attention_api
                    is swa._fused_shared_attention_api)
                or (rope is not None and rope.gemma4_direct_rope_is_selected())):
            raise RuntimeError("Gemma optimized SWA/RoPE is process-wide; use a fresh process for the current route")
    if strict_census:
        validate_config(model.config)
    else:
        _validate_gemma4_shallow_config(model.config)
    # A previous successful preparation already installed the prerequisites.
    # Do not reapply the legacy Liger step over their bound RMS methods.
    if enable_training_optimizations and hasattr(model, "_gemma4_invariant_experts_patch_stats"):
        _install_gemma4_training_optimizations(model)
        return model
    if isinstance(model, Gemma4SparseSFTMixin):
        from invariant_kernel.integrations.transformers.gemma4.invariant_linear import (
            install_gemma4_controlled_dense_mlp,
            install_gemma4_invariant_output_projections,
            install_gemma4_invariant_split_qkv_projections,
        )
        from invariant_kernel.integrations.transformers.gemma4.invariant_logprob import (
            install_gemma4_invariant_logprobs,
        )
        from invariant_kernel.integrations.transformers.gemma4.invariant_moe import (
            install_gemma4_invariant_experts,
        )
        from invariant_kernel.integrations.transformers.gemma4.invariant_rms_norm import (
            install_gemma4_invariant_rms_norms,
        )
        from invariant_kernel.integrations.transformers.gemma4.invariant_rope import install_gemma4_invariant_rope
        from invariant_kernel.integrations.transformers.gemma4.invariant_router import (
            install_gemma4_invariant_routers,
        )
        from invariant_kernel.integrations.transformers.gemma4.invariant_vision import (
            _gemma4_core,
            install_gemma4_vllm_vision_frontend,
        )
        from invariant_kernel.integrations.transformers.gemma4.operator_graph import (
            install_gemma4_training_operator_graph,
        )

        model.accepts_loss_kwargs = bool(
            model.use_global_token_weighted_loss
            or model.sft_loss_mode == SFT_PER_SAMPLE
        )
        model._gemma4_operator_graph_patch_stats = (
            install_gemma4_training_operator_graph(model)
        )
        model._gemma4_invariant_router_patch_stats = (
            install_gemma4_invariant_routers(
                model,
                strict=require_invariant_router,
            )
        )
        model._gemma4_liger_rms_norm_patch_stats = patch_gemma4_liger_rms_norm(model)
        model._gemma4_invariant_rms_norm_patch_stats = (
            install_gemma4_invariant_rms_norms(
                model,
                strict=require_invariant_rms_norm,
            )
        )
        vision_stats = install_gemma4_vllm_vision_frontend(
            model,
            strict=require_invariant_vision and strict_census,
        )
        if require_invariant_vision and not strict_census:
            if _gemma4_core(model) is None:
                raise RuntimeError("Gemma 4 invariant vision route found no vision tower")
            if not vision_stats.get("vllm_provider_available"):
                raise RuntimeError(
                    "Gemma 4 invariant vision requires the revision-pinned patched "
                    "vLLM batch-invariant operator package"
                )
        model._gemma4_invariant_vision_patch_stats = vision_stats
        model._gemma4_invariant_o_proj_patch_stats = (
            install_gemma4_invariant_output_projections(
                model,
                strict=require_invariant_output_projection,
            )
        )
        split_qkv_stats = install_gemma4_invariant_split_qkv_projections(
            model,
            strict=require_invariant_output_projection and strict_census,
        )
        if require_invariant_output_projection and not strict_census:
            n_split_targets = int(split_qkv_stats.get("target_split_qkv_projections", 0))
            if n_split_targets > 0:
                if not split_qkv_stats.get("shared_provider_available"):
                    raise RuntimeError(
                        "Gemma 4 invariant split QKV requires the bundled shared "
                        "linear provider"
                    )
                if not split_qkv_stats.get("deep_gemm_runtime_available"):
                    raise RuntimeError(
                        "Gemma 4 invariant split QKV requires the exact shared "
                        "DeepGEMM runtime"
                    )
                n_split_covered = int(
                    split_qkv_stats.get("installed_split_qkv_projections", 0)
                ) + int(split_qkv_stats.get("already_installed_split_qkv_projections", 0))
                if n_split_covered != n_split_targets:
                    raise RuntimeError(
                        "Gemma 4 invariant split QKV failed to install on every target "
                        f"projection ({n_split_covered}/{n_split_targets})"
                    )
        model._gemma4_invariant_split_qkv_patch_stats = split_qkv_stats
        # The dense MLP was the last forward region still calling cuBLAS.
        model._gemma4_controlled_dense_mlp_patch_stats = (
            install_gemma4_controlled_dense_mlp(model)
        )
        model._gemma4_invariant_rope_patch_stats = install_gemma4_invariant_rope(
            model,
            strict=require_invariant_rope,
        )
        model._gemma4_invariant_logprob_patch_stats = install_gemma4_invariant_logprobs(
            strict=require_invariant_logprobs,
        )
        model._gemma4_invariant_experts_patch_stats = (
            install_gemma4_invariant_experts(
                model,
                strict=require_invariant_moe,
            )
        )
        if enable_training_optimizations:
            _install_gemma4_training_optimizations(model)
    return model
