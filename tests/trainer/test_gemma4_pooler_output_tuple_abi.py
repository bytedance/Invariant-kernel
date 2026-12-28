# Copyright (c) 2026 ByteDance Ltd. and/or its affiliates
# SPDX-License-Identifier: MIT
"""Unit tests for Gemma 4 transformers >= 5.19 tuple[Tensor, ...] pooler_output ABI."""

from __future__ import annotations

from types import SimpleNamespace

import pytest
import torch

from invariant_kernel.integrations.transformers.gemma4.modeling import (
    DummyMediaZeroDependencyMixin,
    Gemma4ModelWithDummyMediaZeroDependency,
)


class _DummyVisionOwner(DummyMediaZeroDependencyMixin, torch.nn.Module):
    def __init__(self, *, return_tuple: bool) -> None:
        super().__init__()
        self.return_tuple = return_tuple
        self.vision_weight = torch.nn.Parameter(torch.ones(4, 6))
        self.audio_weight = torch.nn.Parameter(torch.ones(4, 6))
        self.vision_tower = torch.nn.Identity()
        self.embed_vision = torch.nn.Identity()
        self.audio_tower = torch.nn.Identity()
        self.embed_audio = torch.nn.Identity()
        self.config = SimpleNamespace(
            vision_config=SimpleNamespace(patch_size=2, pooling_kernel_size=2),
            audio_config=SimpleNamespace(feature_size=4, subsampling_conv_channels=[4]),
        )

    def get_image_features(self, pixel_values, image_position_ids=None, return_dict=True):
        del image_position_ids, return_dict
        base = pixel_values.new_ones((3, 4)) @ self.vision_weight
        pooler = torch.split(base, [1, 2], dim=0) if self.return_tuple else base
        return SimpleNamespace(pooler_output=pooler)

    def get_video_features(self, pixel_values_videos, video_position_ids=None, return_dict=True):
        del video_position_ids, return_dict
        base = pixel_values_videos.new_ones((4, 4)) @ self.vision_weight
        pooler = torch.split(base, [2, 2], dim=0) if self.return_tuple else base
        return SimpleNamespace(pooler_output=pooler)

    def get_audio_features(self, input_features, input_features_mask=None, return_dict=True):
        del input_features_mask, return_dict
        base = input_features.new_ones((2, 4)) @ self.audio_weight
        pooler = torch.split(base, [1, 1], dim=0) if self.return_tuple else base
        return SimpleNamespace(pooler_output=pooler)


@pytest.mark.parametrize("return_tuple", [True, False])
def test_dummy_media_zero_dep_handles_tuple_and_tensor_pooler_output(
    return_tuple: bool,
) -> None:
    owner = _DummyVisionOwner(return_tuple=return_tuple)
    ref = torch.zeros(1, 2, 6, dtype=torch.float32)

    img_dep = owner._dummy_image_zero_dep(ref)
    vid_dep = owner._dummy_video_zero_dep(ref)
    aud_dep = owner._dummy_audio_zero_dep(ref)

    for dep in (img_dep, vid_dep, aud_dep):
        assert dep.ndim == 0
        assert float(dep.item()) == 0.0
        assert dep.requires_grad

    (img_dep + vid_dep + aud_dep).backward()
    assert owner.vision_weight.grad is not None
    assert owner.audio_weight.grad is not None
    assert torch.equal(owner.vision_weight.grad, torch.zeros_like(owner.vision_weight))
    assert torch.equal(owner.audio_weight.grad, torch.zeros_like(owner.audio_weight))


def test_coalesce_pooler_output_rejects_empty_and_invalid_types() -> None:
    single = torch.randn(2, 4)
    assert DummyMediaZeroDependencyMixin._coalesce_pooler_output(single) is single
    assert DummyMediaZeroDependencyMixin._coalesce_pooler_output((single,)) is single
    a, b = torch.randn(2, 4), torch.randn(3, 4)
    assert torch.equal(
        DummyMediaZeroDependencyMixin._coalesce_pooler_output((a, b)),
        torch.cat((a, b), dim=0),
    )
    with pytest.raises(ValueError, match="non-empty"):
        DummyMediaZeroDependencyMixin._coalesce_pooler_output(())
    with pytest.raises(TypeError, match="Tensor or sequence"):
        DummyMediaZeroDependencyMixin._coalesce_pooler_output("bad")  # type: ignore[arg-type]


@pytest.mark.parametrize("return_tuple", [True, False])
def test_gemma4_model_forward_handles_tuple_and_tensor_pooler_output(
    monkeypatch: pytest.MonkeyPatch,
    return_tuple: bool,
) -> None:
    if Gemma4ModelWithDummyMediaZeroDependency is None:
        pytest.skip("transformers Gemma4Model unavailable")

    from invariant_kernel.integrations.transformers.gemma4 import modeling

    class _StubGemma4Model(Gemma4ModelWithDummyMediaZeroDependency):
        def __init__(self) -> None:
            torch.nn.Module.__init__(self)
            self.hidden_size = 8
            self.pad_token_id = 0
            self.image_token_id = 98
            self.video_token_id = 99
            self.embed_tokens = torch.nn.Embedding(128, self.hidden_size)
            self.vision_proj = torch.nn.Linear(4, self.hidden_size, bias=False)
            self.vision_tower = torch.nn.Identity()
            self.embed_vision = self.vision_proj
            self.audio_tower = None
            self.embed_audio = None
            text_cfg = SimpleNamespace(
                pad_token_id=self.pad_token_id,
                hidden_size_per_layer_input=0,
            )
            self.config = SimpleNamespace(
                return_dict=True,
                text_config=text_cfg,
                vision_config=SimpleNamespace(patch_size=2, pooling_kernel_size=2),
                get_text_config=lambda: text_cfg,
            )
            self.captured_embeds: torch.Tensor | None = None

        def get_input_embeddings(self):
            return self.embed_tokens

        def get_placeholder_mask(self, input_ids, inputs_embeds=None):
            del inputs_embeds
            image_mask = input_ids.eq(self.image_token_id)
            video_mask = input_ids.eq(self.video_token_id)
            audio_mask = torch.zeros_like(image_mask)
            return image_mask, video_mask, audio_mask

        def get_image_features(self, pixel_values, image_position_ids=None, return_dict=True):
            del image_position_ids, return_dict
            n_tokens = pixel_values.shape[0]
            raw = torch.arange(n_tokens * 4, dtype=torch.float32).reshape(n_tokens, 4)
            proj = self.vision_proj(raw)
            pooler = torch.split(proj, [1, n_tokens - 1], dim=0) if (return_tuple and n_tokens > 1) else ((proj,) if return_tuple else proj)
            return SimpleNamespace(pooler_output=pooler)

        def get_video_features(self, pixel_values_videos, video_position_ids=None, return_dict=True):
            del video_position_ids, return_dict
            n_tokens = pixel_values_videos.shape[0]
            raw = torch.arange(n_tokens * 4, dtype=torch.float32).reshape(n_tokens, 4) + 10.0
            proj = self.vision_proj(raw)
            pooler = torch.split(proj, [1, n_tokens - 1], dim=0) if (return_tuple and n_tokens > 1) else ((proj,) if return_tuple else proj)
            return SimpleNamespace(pooler_output=pooler)

        def language_model(self, *, inputs_embeds, **kwargs):
            del kwargs
            self.captured_embeds = inputs_embeds
            return SimpleNamespace(
                last_hidden_state=inputs_embeds,
                past_key_values=None,
                hidden_states=None,
                attentions=None,
                shared_kv_states=None,
            )

    monkeypatch.setattr(modeling, "create_masks_for_generate", lambda **kw: {"full_attention": None})

    model = _StubGemma4Model()
    model.train()

    # Case 1: real image + video features (tuple[Tensor, ...] from torch.split)
    input_ids = torch.tensor([[5, 98, 98, 98, 6, 99, 99, 7]], dtype=torch.long)
    pixel_values = torch.zeros(3, 4, 12, dtype=torch.float32)
    pixel_values_videos = torch.zeros(2, 1, 4, 12, dtype=torch.float32)
    out = model(
        input_ids=input_ids,
        pixel_values=pixel_values,
        pixel_values_videos=pixel_values_videos,
    )
    if hasattr(out, "image_outputs"):
        assert out.image_outputs is not None
        coalesced_img = DummyMediaZeroDependencyMixin._coalesce_pooler_output(
            out.image_outputs.pooler_output
        )
        assert isinstance(coalesced_img, torch.Tensor)
        assert tuple(coalesced_img.shape) == (3, 8)
    else:
        assert isinstance(out.image_hidden_states, torch.Tensor)
        assert tuple(out.image_hidden_states.shape) == (3, 8)
    expected_img = model.vision_proj(torch.arange(12, dtype=torch.float32).reshape(3, 4))
    expected_vid = model.vision_proj(torch.arange(8, dtype=torch.float32).reshape(2, 4) + 10.0)
    assert torch.equal(model.captured_embeds[0, 1:4], expected_img)
    assert torch.equal(model.captured_embeds[0, 5:7], expected_vid)

    # Case 2: text-only training step triggers dummy image + video zero-dep with tuple pooler_output
    model.zero_grad(set_to_none=True)
    text_only_ids = torch.tensor([[5, 6, 7, 8]], dtype=torch.long)
    out_text = model(input_ids=text_only_ids)
    if hasattr(out_text, "image_outputs"):
        assert out_text.image_outputs is None
    else:
        assert out_text.image_hidden_states is None
    assert torch.equal(out_text.last_hidden_state, model.embed_tokens(text_only_ids))
    out_text.last_hidden_state.sum().backward()
    assert model.vision_proj.weight.grad is not None
    assert torch.equal(
        model.vision_proj.weight.grad,
        torch.zeros_like(model.vision_proj.weight),
    )
