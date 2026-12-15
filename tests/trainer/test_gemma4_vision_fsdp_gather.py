# Copyright (c) 2026 ByteDance Ltd. and/or its affiliates
# SPDX-License-Identifier: MIT

"""One Gemma image-feature call must cost the same FSDP collectives for any image count.

The invariant frontend runs the vision tower once per image, and Transformers
wraps ``Gemma4VisionPatchEmbedder`` (and each encoder layer) as its own FSDP
unit. Resharding after every image made the all-gather count follow the
image count, so ranks whose micro-batches held different image counts paired
all-gathers of unrelated parameters (dynamic batch size, knob-stress g05).
"""
from contextlib import nullcontext
from types import MethodType, SimpleNamespace

import pytest
import torch

pytest.importorskip("torch.distributed.fsdp")


class _Tower(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.patch_embedder = torch.nn.Linear(4, 4)
        self.encoder = torch.nn.Module()
        self.encoder.layers = torch.nn.ModuleList(torch.nn.Linear(4, 4) for _ in range(2))

    def forward(self, pixels):
        hidden = self.patch_embedder(pixels)
        for layer in self.encoder.layers:
            hidden = layer(hidden)
        return hidden


class _Core(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.vision_tower = _Tower()
        self.embed_vision = torch.nn.Linear(4, 4)

    def get_image_features(self, pixel_values, image_position_ids=None, **kwargs):
        hidden = self.vision_tower(pixel_values)
        return SimpleNamespace(last_hidden_state=hidden, pooler_output=self.embed_vision(hidden).flatten(0, 1))

    def forward(self, pixel_values):
        return self.get_image_features(pixel_values).pooler_output


@pytest.fixture
def core(tmp_path, monkeypatch):
    import torch.distributed as dist
    from torch.distributed.device_mesh import init_device_mesh
    from torch.distributed.fsdp import fully_shard
    from torch.distributed.fsdp._fully_shard import _fsdp_param_group
    from invariant_kernel.integrations.transformers.gemma4 import invariant_vision

    dist.init_process_group("gloo", init_method=f"file://{tmp_path}/pg", rank=0, world_size=1)
    mesh = init_device_mesh("cpu", (1,))
    torch.manual_seed(0)
    model = _Core()
    reference = _Core()
    reference.load_state_dict(model.state_dict())
    for module in (model.vision_tower.patch_embedder, *model.vision_tower.encoder.layers):
        fully_shard(module, mesh=mesh)
    fully_shard(model, mesh=mesh)
    model._gemma4_original_get_image_features = model.get_image_features
    model.get_image_features = MethodType(invariant_vision._scoped_get_image_features, model)
    monkeypatch.setattr(invariant_vision, "_scoped_vllm_vision_dispatch", nullcontext)
    gathers = []
    original = _fsdp_param_group.FSDPParamGroup.unshard

    def counted(self, *args, **kwargs):
        # A group that is neither gathered nor pending all-gathers here on any
        # world size; world size 1 only skips the collective itself.
        if self._all_gather_result is None and not self.is_unsharded:
            gathers.append(self)
        return original(self, *args, **kwargs)

    monkeypatch.setattr(_fsdp_param_group.FSDPParamGroup, "unshard", counted)
    model.gathers, model.reference = gathers, reference
    try:
        yield model
    finally:
        dist.destroy_process_group()


def _gathers_per_call(model, images):
    with torch.no_grad():
        model(torch.randn(1, 2, 4))  # root lazy init and first root gather
        model.gathers.clear()
        model(torch.randn(images, 2, 4))
    return len(model.gathers)


def _unsharded(module):
    return any(group.is_unsharded for group in module._get_fsdp_state()._fsdp_param_groups)


def test_feature_call_gathers_each_vision_unit_once_for_any_image_count(core):
    assert len({_gathers_per_call(core, images) for images in (1, 3, 5)}) == 1
    tower = core.vision_tower
    assert not any(_unsharded(m) for m in (tower.patch_embedder, *tower.encoder.layers))


def test_per_image_arithmetic_is_unchanged(core):
    pixels = torch.randn(3, 2, 4)
    with torch.no_grad():
        expected = torch.cat([core.reference(pixels[i:i + 1]) for i in range(3)])
        assert torch.equal(core(pixels).view(torch.int32), expected.view(torch.int32))


def test_units_pinned_by_an_enclosing_scope_stay_gathered(core):
    pinned = core.vision_tower.encoder.layers[0]
    pinned.set_reshard_after_forward(False, recurse=False)
    _gathers_per_call(core, 3)
    assert _unsharded(pinned)
    assert not _unsharded(core.vision_tower.patch_embedder)


def test_negative_control_per_image_resharding_follows_the_image_count(core, monkeypatch):
    from invariant_kernel.integrations.transformers.gemma4 import invariant_vision

    monkeypatch.setattr(invariant_vision, "_one_vision_gather", lambda tower: nullcontext())
    assert _gathers_per_call(core, 1) != _gathers_per_call(core, 5)
