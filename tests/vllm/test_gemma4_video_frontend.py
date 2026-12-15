# Copyright (c) 2026 ByteDance Ltd. and/or its affiliates
# SPDX-License-Identifier: MIT

from contextlib import nullcontext
from types import SimpleNamespace

import numpy as np
import pytest
import torch


def test_video_pixels_match_image_route_with_variable_frame_counts():
    from transformers.models.gemma4.image_processing_gemma4 import Gemma4ImageProcessor
    from transformers.models.gemma4.video_processing_gemma4 import Gemma4VideoProcessor
    from invariant_kernel.integrations.transformers.gemma4.processor_media import patch_video_processor_for_variable_frames

    rng = np.random.default_rng(23)
    clips = [rng.integers(0, 256, (count, 72, 96, 3), dtype=np.uint8) for count in (2, 3)]
    images = Gemma4ImageProcessor()(images=[frame for clip in clips for frame in clip],
                                    max_soft_tokens=70, return_tensors='pt')
    processor = Gemma4VideoProcessor()
    patch_video_processor_for_variable_frames(processor)
    videos = processor(videos=clips, do_sample_frames=False, return_tensors='pt')
    assert torch.equal(videos['pixel_values_videos'].flatten(0, 1).view(torch.int32),
                       images['pixel_values'].view(torch.int32))
    assert torch.equal(videos['video_position_ids'].flatten(0, 1), images['image_position_ids'])
    assert len(videos['num_soft_tokens_per_video']) == 2
    with pytest.raises(ValueError, match='identity image normalization'):
        processor(videos=clips, do_sample_frames=False, image_mean=[0.5]*3, return_tensors='pt')


def test_hf_video_preserves_frame_order_and_projector_gradients(monkeypatch):
    from invariant_kernel.integrations.transformers.gemma4 import invariant_vision

    monkeypatch.setattr(invariant_vision, '_scoped_vllm_vision_dispatch', nullcontext)
    weight = torch.tensor(2., requires_grad=True)
    calls = []

    def original(pixels, positions, **kwargs):
        assert pixels.shape[0] == positions.shape[0] == 1
        assert pixels.shape[1] == positions.shape[1] <= 64
        calls.append(pixels)
        hidden = pixels.flatten(0, 1)
        return SimpleNamespace(last_hidden_state=hidden, pooler_output=hidden.sum(1)*weight,
                               hidden_states=(hidden,), attentions=None)

    owner = SimpleNamespace(_gemma4_original_get_video_features=original, vision_tower=torch.nn.Module())
    pixels = torch.arange(1320, dtype=torch.float32).reshape(2, 33, 4, 5)
    positions = torch.zeros(2, 33, 4, 2, dtype=torch.int64)
    out = invariant_vision._scoped_get_video_features(owner, pixels, positions)
    assert [x.shape[1] for x in calls] == [64, 2]
    assert torch.equal(out.last_hidden_state, pixels.flatten(0, 1))
    assert torch.equal(out.pooler_output, pixels.flatten(0, 1).sum(1)*weight)
    assert torch.equal(out.hidden_states[0], pixels.flatten(0, 1))
    out.pooler_output.sum().backward()
    assert weight.grad == pixels.sum()
    with pytest.raises(ValueError, match='matching'):
        invariant_vision._scoped_get_video_features(owner, pixels, positions[:, :2])


def test_vllm_video_batches_pooling_and_restores_ragged_grouping(monkeypatch):
    monkeypatch.setenv('VLLM_BATCH_INVARIANT', '1')
    from invariant_kernel.integrations.vllm.gemma4.mm_provider import NativeGemma4InvariantMultimodal

    calls = []
    frames = [torch.full((i+1, 4), i, dtype=torch.float32) for i in range(5)]
    def tower(**kwargs):
        calls.append(kwargs)
        return SimpleNamespace(last_hidden_state=torch.cat(frames))
    def projector(inputs_embeds):
        return inputs_embeds * 2
    owner = SimpleNamespace(vision_tower=tower, embed_vision=projector,
                            config=SimpleNamespace(vision_config=SimpleNamespace(pooling_kernel_size=3)))
    positions = torch.full((5, 45, 2), -1, dtype=torch.int64)
    for i in range(5):
        positions[i, :9*(i+1)] = 0
    data = {'pixel_values_videos': torch.zeros(5, 45, 8),
            'pixel_position_ids_videos': positions, 'video_frame_counts': [2, 3]}
    out = NativeGemma4InvariantMultimodal._process_video_input(owner, data)
    assert len(calls) == 1
    assert torch.equal(calls[0]['pixel_values'], data['pixel_values_videos'])
    assert torch.equal(out[0], torch.cat(frames[:2])*2)
    assert torch.equal(out[1], torch.cat(frames[2:])*2)
    with pytest.raises(ValueError, match='frame counts'):
        NativeGemma4InvariantMultimodal._process_video_input(owner, dict(data, video_frame_counts=[2, 2]))
