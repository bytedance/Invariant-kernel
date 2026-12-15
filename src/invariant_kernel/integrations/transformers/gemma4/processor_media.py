# Copyright (c) 2026 ByteDance Ltd. and/or its affiliates
# SPDX-License-Identifier: MIT

from __future__ import annotations

import math
from types import MethodType
from typing import Any

import torch


def patch_video_processor_to_dict_for_bound_methods(video_processor: Any) -> None:
    if video_processor is None or getattr(video_processor, "_gemma4_to_dict_callable_filter_patch", False):
        return

    original_to_dict = getattr(video_processor, "to_dict", None)
    if not callable(original_to_dict):
        return

    def to_dict_without_bound_methods(self):
        output = dict(original_to_dict())
        for key, value in list(output.items()):
            if callable(value):
                output.pop(key)
        return output

    video_processor.to_dict = MethodType(to_dict_without_bound_methods, video_processor)
    video_processor._gemma4_to_dict_callable_filter_patch = True


def patch_video_processor_for_variable_frames(video_processor: Any) -> None:
    if video_processor is None or getattr(video_processor, "_gemma4_variable_frame_patch", False):
        return

    from transformers import BatchFeature
    from transformers.models.gemma4 import video_processing_gemma4

    def sample_frames_clamped(self, metadata: Any, num_frames: int | None = None, fps: float | None = None, **kwargs):
        del kwargs
        if fps is not None and num_frames is not None:
            raise ValueError("`num_frames` and `fps` are mutually exclusive arguments, please use only one")

        num_frames = num_frames if num_frames is not None else self.num_frames
        fps = fps if fps is not None else getattr(self, "fps", None)
        total_num_frames = int(metadata.total_num_frames)
        sampled_by_fps = False

        if num_frames is None and fps is not None:
            if metadata is None or metadata.fps is None:
                raise ValueError("Asked to sample `fps` frames per second but no video metadata was provided.")
            sampled_by_fps = True
            num_frames = math.ceil(total_num_frames / metadata.fps * fps)

        if num_frames is None:
            return torch.arange(0, total_num_frames).int()

        min_num_frames = 2 if sampled_by_fps and total_num_frames >= 2 else 1
        num_frames = max(1, min(int(num_frames), total_num_frames))
        num_frames = max(min_num_frames, num_frames)
        indices = torch.linspace(0, total_num_frames - 1, steps=num_frames).long()
        indices = indices.clamp_(0, total_num_frames - 1)
        return indices.int()

    def _preprocess_with_variable_frames(
        self,
        videos: list[torch.Tensor],
        do_resize: bool,
        resample: Any,
        do_rescale: bool,
        rescale_factor: float,
        do_normalize: bool,
        image_mean: Any,
        image_std: Any,
        return_tensors: Any,
        patch_size: int | None = None,
        max_soft_tokens: int | None = None,
        pooling_kernel_size: int | None = None,
        **kwargs,
    ) -> BatchFeature:
        del kwargs
        if max_soft_tokens not in video_processing_gemma4._SUPPORTED_SOFT_TOKENS:
            raise ValueError(
                f"`max_soft_tokens` must be one of {video_processing_gemma4._SUPPORTED_SOFT_TOKENS}, "
                f"got {max_soft_tokens}."
            )

        # vLLM processes the same RGB frames with Gemma's image processor.
        # The official video mean/std are identity, but fusing that operation
        # with rescaling rounds differently from the image multiply. Preserve
        # the image arithmetic, and reject a different normalization contract.
        if do_normalize:
            if any(value != 0 for value in image_mean) or any(value != 1 for value in image_std):
                raise ValueError('Invariant Gemma4 video requires identity image normalization')
            do_normalize = False

        max_patches = max_soft_tokens * pooling_kernel_size**2
        pixel_values = []
        position_ids = []
        num_soft_tokens_per_video = []

        for video in videos:
            if do_resize:
                video = self.aspect_ratio_preserving_resize(
                    video=video,
                    patch_size=patch_size,
                    max_patches=max_patches,
                    pooling_kernel_size=pooling_kernel_size,
                    resample=resample,
                )

            video = self.rescale_and_normalize(
                video,
                do_rescale,
                rescale_factor,
                do_normalize,
                image_mean,
                image_std,
            )

            num_frames = video.shape[0]
            patch_height = video.shape[-2] // patch_size
            patch_width = video.shape[-1] // patch_size
            patches = video_processing_gemma4.convert_video_to_patches(video, patch_size)
            num_soft_tokens_per_video.append(patches.shape[1] // pooling_kernel_size**2)

            device = video.device
            patch_grid = torch.meshgrid(
                torch.arange(patch_width, device=device),
                torch.arange(patch_height, device=device),
                indexing="xy",
            )
            stacked_grid = torch.stack(patch_grid, dim=-1)
            real_positions = stacked_grid.reshape(patches.shape[1], 2)
            real_positions = real_positions[None, ...].repeat(num_frames, 1, 1)

            patches, positions = video_processing_gemma4.pad_to_max_patches(
                patches,
                real_positions,
                max_patches,
            )
            pixel_values.append(patches)
            position_ids.append(positions)

        data = {
            "pixel_values_videos": torch.cat(pixel_values, dim=0).unsqueeze(0),
            "video_position_ids": torch.cat(position_ids, dim=0).unsqueeze(0),
            "num_soft_tokens_per_video": num_soft_tokens_per_video,
        }
        return BatchFeature(data=data, tensor_type=return_tensors)

    video_processor._preprocess = MethodType(_preprocess_with_variable_frames, video_processor)
    video_processor.sample_frames = MethodType(sample_frames_clamped, video_processor)
    video_processor._gemma4_variable_frame_patch = True
    patch_video_processor_to_dict_for_bound_methods(video_processor)
