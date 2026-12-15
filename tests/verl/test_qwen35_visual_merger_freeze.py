# Copyright (c) 2026 ByteDance Ltd. and/or its affiliates
# SPDX-License-Identifier: MIT

"""CPU tests for Qwen3.5 visual merger unfreeze symmetry and vision linear backward."""

from __future__ import annotations

import sys
import types
from types import SimpleNamespace

import pytest
import torch
import torch.nn as nn
import torch.nn.functional as F

from invariant_kernel.integrations.transformers.qwen3_5.invariant_vision import (
    _VllmVisionLinear,
)
from invariant_kernel.integrations.veomni import _common as veomni_common
from invariant_kernel.integrations.veomni import qwen3_5 as veomni_q35
from invariant_kernel.integrations.veomni import verl_default


def _numel(module: nn.Module) -> int:
    return sum(p.numel() for p in module.parameters())


class _MockVisionMerger(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.norm = nn.LayerNorm(8)
        self.linear_fc1 = nn.Linear(8, 16)
        self.linear_fc2 = nn.Linear(16, 12)


class _MockVisionTower(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.patch_embed = nn.Linear(6, 8)
        self.pos_embed = nn.Embedding(16, 8)
        self.blocks = nn.ModuleList([nn.Linear(8, 8), nn.Linear(8, 8)])
        self.merger = _MockVisionMerger()


class _MockVisualVLM(nn.Module):
    def __init__(self, config: SimpleNamespace | None) -> None:
        super().__init__()
        self.config = config
        self.model = nn.Module()
        self.model.visual = _MockVisionTower()
        self.model.language_model = nn.Linear(12, 12)


class _MockVisionTowerVLM(nn.Module):
    def __init__(self, config: SimpleNamespace | None) -> None:
        super().__init__()
        self.config = config
        self.model = nn.Module()
        self.model.vision_tower = _MockVisionTower()
        self.model.language_model = nn.Linear(12, 12)


def test_freeze_visual_encoder_keep_merger_actor_and_ref() -> None:
    actor = _MockVisualVLM(SimpleNamespace(model_type="qwen3_5_moe"))
    visual = actor.model.visual
    expected_encoder = (
        _numel(visual.patch_embed) + _numel(visual.pos_embed) + _numel(visual.blocks)
    )
    expected_merger = _numel(visual.merger)
    expected_total_visual = _numel(visual)
    assert expected_encoder + expected_merger == expected_total_visual

    audit_actor = veomni_common.freeze_visual_encoder_keep_merger(actor, is_ref=False)
    assert audit_actor == {
        "frozen_visual_parameters": expected_encoder,
        "trainable_visual_merger_parameters": expected_merger,
    }
    assert all(not p.requires_grad for p in visual.patch_embed.parameters())
    assert all(not p.requires_grad for p in visual.pos_embed.parameters())
    assert all(not p.requires_grad for p in visual.blocks.parameters())
    assert all(p.requires_grad for p in visual.merger.parameters())
    assert all(p.requires_grad for p in actor.model.language_model.parameters())

    ref = _MockVisualVLM(SimpleNamespace(model_type="qwen3_5_moe"))
    audit_ref = veomni_common.freeze_visual_encoder_keep_merger(ref, is_ref=True)
    assert audit_ref == {
        "frozen_visual_parameters": expected_total_visual,
        "trainable_visual_merger_parameters": 0,
    }
    assert all(not p.requires_grad for p in ref.model.visual.parameters())
    assert all(not p.requires_grad for p in ref.model.visual.merger.parameters())

    # Text-only module without visual returns empty audit.
    text_only = nn.Module()
    text_only.model = nn.Module()
    text_only.model.language_model = nn.Linear(8, 8)
    assert veomni_common.freeze_visual_encoder_keep_merger(text_only, is_ref=False) == {}


def test_freeze_qwen35_before_forward_sets_attributes_and_returns_audit() -> None:
    actor = _MockVisualVLM(SimpleNamespace(model_type="qwen3_5_moe"))
    visual = actor.model.visual
    expected_encoder = (
        _numel(visual.patch_embed) + _numel(visual.pos_embed) + _numel(visual.blocks)
    )
    expected_merger = _numel(visual.merger)

    audit_actor = veomni_q35._freeze_qwen35_before_forward(actor, is_ref=False)
    assert audit_actor == {
        "frozen_visual_parameters": expected_encoder,
        "trainable_visual_merger_parameters": expected_merger,
    }
    assert actor._qwen35_verl_frozen_visual_parameters == expected_encoder
    assert actor._qwen35_verl_trainable_visual_merger_parameters == expected_merger
    assert all(not p.requires_grad for p in visual.patch_embed.parameters())
    assert all(not p.requires_grad for p in visual.pos_embed.parameters())
    assert all(not p.requires_grad for p in visual.blocks.parameters())
    assert all(p.requires_grad for p in visual.merger.parameters())

    ref = _MockVisualVLM(SimpleNamespace(model_type="qwen3_5_moe"))
    expected_total = _numel(ref.model.visual)
    audit_ref = veomni_q35._freeze_qwen35_before_forward(ref, is_ref=True)
    assert audit_ref == {
        "frozen_visual_parameters": expected_total,
        "trainable_visual_merger_parameters": 0,
    }
    assert ref._qwen35_verl_frozen_visual_parameters == expected_total
    assert ref._qwen35_verl_trainable_visual_merger_parameters == 0
    assert all(not p.requires_grad for p in ref.model.visual.parameters())


def test_verl_default_freeze_vision_submodules_symmetry_and_isolation() -> None:
    # Qwen3.5: freezes encoder and keeps visual.merger trainable symmetrically with invariant_veomni.
    q35_default = _MockVisualVLM(SimpleNamespace(model_type="qwen3_5_moe"))
    q35_invariant = _MockVisualVLM(SimpleNamespace(model_type="qwen3_5_moe"))

    frozen_q35 = verl_default._freeze_vision_submodules(q35_default)
    veomni_q35._freeze_qwen35_before_forward(q35_invariant, is_ref=False)

    assert frozen_q35 == ["visual_encoder"]
    default_grad_flags = {
        name: param.requires_grad for name, param in q35_default.named_parameters()
    }
    invariant_grad_flags = {
        name: param.requires_grad for name, param in q35_invariant.named_parameters()
    }
    assert default_grad_flags == invariant_grad_flags
    assert all(not p.requires_grad for p in q35_default.model.visual.patch_embed.parameters())
    assert all(not p.requires_grad for p in q35_default.model.visual.pos_embed.parameters())
    assert all(not p.requires_grad for p in q35_default.model.visual.blocks.parameters())
    assert all(p.requires_grad for p in q35_default.model.visual.merger.parameters())
    assert all(p.requires_grad for p in q35_default.model.language_model.parameters())

    # Qwen3.5 text-only model without visual tower returns empty list.
    q35_text_only = nn.Module()
    q35_text_only.config = SimpleNamespace(model_type="qwen3_5_moe_text")
    q35_text_only.language_model = nn.Linear(8, 8)
    assert verl_default._freeze_vision_submodules(q35_text_only) == []

    # Qwen3.8: preserves full vision freeze including visual.merger.
    q38 = _MockVisualVLM(SimpleNamespace(model_type="qwen4_exp"))
    frozen_q38 = verl_default._freeze_vision_submodules(q38)
    assert frozen_q38 == ["model.visual"]
    assert all(not p.requires_grad for p in q38.model.visual.parameters())
    assert all(not p.requires_grad for p in q38.model.visual.merger.parameters())
    assert all(p.requires_grad for p in q38.model.language_model.parameters())

    # Gemma 4: preserves full vision_tower freeze unchanged.
    gemma4 = _MockVisionTowerVLM(SimpleNamespace(model_type="gemma4"))
    frozen_gemma4 = verl_default._freeze_vision_submodules(gemma4)
    assert frozen_gemma4 == ["model.vision_tower"]
    assert all(not p.requires_grad for p in gemma4.model.vision_tower.parameters())
    assert all(not p.requires_grad for p in gemma4.model.vision_tower.merger.parameters())
    assert all(p.requires_grad for p in gemma4.model.language_model.parameters())


@pytest.mark.parametrize("grad_dtype", [torch.bfloat16, torch.float32])
@pytest.mark.parametrize("with_bias", [True, False])
def test_vllm_vision_linear_backward_handles_bf16_and_fp32_grad_output_cpu(
    monkeypatch: pytest.MonkeyPatch,
    grad_dtype: torch.dtype,
    with_bias: bool,
) -> None:
    fake_bi = types.ModuleType("vllm.model_executor.determinism.batch_invariant")
    fake_bi.linear_batch_invariant = lambda x, w, b: F.linear(x, w, b)
    for mod_name in (
        "vllm",
        "vllm.model_executor",
        "vllm.model_executor.determinism",
    ):
        if mod_name not in sys.modules:
            monkeypatch.setitem(sys.modules, mod_name, types.ModuleType(mod_name))
    monkeypatch.setitem(
        sys.modules,
        "vllm.model_executor.determinism.batch_invariant",
        fake_bi,
    )
    monkeypatch.setattr(
        sys.modules["vllm.model_executor.determinism"],
        "batch_invariant",
        fake_bi,
        raising=False,
    )

    torch.manual_seed(42)
    x = torch.randn(2, 3, 8, dtype=torch.bfloat16, requires_grad=True)
    weight = torch.randn(12, 8, dtype=torch.bfloat16, requires_grad=True)
    bias = torch.randn(12, dtype=torch.bfloat16, requires_grad=True) if with_bias else None

    out = _VllmVisionLinear.apply(x, weight, bias)
    grad_output = torch.randn_like(out, dtype=grad_dtype)
    out.backward(grad_output)

    # Exact reference matching backward's cast to (x.device, x.dtype) before torch.mm.
    grad_cast = grad_output.reshape(-1, 12).to(device=x.device, dtype=x.dtype).contiguous()
    x_flat = x.detach().reshape(-1, 8).contiguous()
    w_cast = weight.detach().to(device=x.device, dtype=x.dtype).contiguous()
    expected_dx = torch.mm(grad_cast, w_cast).view(x.shape)
    expected_dw = torch.mm(grad_cast.transpose(0, 1), x_flat).to(weight.dtype)

    assert x.grad is not None and torch.isfinite(x.grad).all()
    assert weight.grad is not None and torch.isfinite(weight.grad).all()
    assert torch.equal(x.grad, expected_dx)
    assert torch.equal(weight.grad, expected_dw)
    if with_bias:
        assert bias is not None and bias.grad is not None and torch.isfinite(bias.grad).all()
        assert torch.equal(bias.grad, grad_cast.sum(0).to(bias.dtype))


def test_multimodal_text_only_guard_runs_original_forward_when_merger_trainable() -> None:
    calls: list[str] = []

    class _FakeLanguageModel(nn.Module):
        def forward(self, **kwargs):
            del kwargs
            calls.append("language_only_bypass")
            return {"last_hidden_state": torch.zeros(1, 4, 12)}

    class _FakeInner(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.visual = _MockVisionTower()
            self.language_model = _FakeLanguageModel()
            self.embed = nn.Embedding(32, 12)
            self.config = SimpleNamespace(text_config=SimpleNamespace(ple_layer_ids=None))

        def get_input_embeddings(self):
            return self.embed

        def forward(self, **kwargs):
            del kwargs
            calls.append("original_multimodal_with_dummy_vit")
            return {"last_hidden_state": torch.ones(1, 4, 12)}

    class _FakeRoot(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.model = _FakeInner()

    spec = veomni_common.VeOmniModelSpec(
        model_label="Qwen3.5Test",
        attr_prefix="_q35test",
        candidate_name="test",
        log_prefix="TEST",
        selected_logprob_provider="test",
        is_target_config=lambda _c: True,
        text_model_fn=lambda m: m.model.language_model,
        active_rows_var=None,
        prepare_rows_fn=lambda *a, **kw: None,
        row_validator=lambda *a, **kw: None,
        install_forward_fn=lambda *a, **kw: {},
        wrap_text_only_output_fn=lambda _s, out: out,
        num_experts=8,
        expected_a_log_count=0,
        expected_a_log_scalars=0,
        rows_kwarg="_rows",
        publication_patch_attr="_pub",
    )

    root = _FakeRoot()
    veomni_common.install_veomni_multimodal_text_only_guard(root, spec)
    input_ids = torch.zeros((1, 4), dtype=torch.long)

    # Actor freeze: encoder frozen, merger trainable -> visual_trainable=True -> runs original forward.
    veomni_common.freeze_visual_encoder_keep_merger(root, is_ref=False)
    out_actor = root.model(input_ids=input_ids)
    assert calls == ["original_multimodal_with_dummy_vit"]
    assert torch.equal(out_actor["last_hidden_state"], torch.ones(1, 4, 12))

    # Ref freeze: entire visual frozen -> visual_trainable=False -> bypasses dummy ViT on text-only.
    calls.clear()
    veomni_common.freeze_visual_encoder_keep_merger(root, is_ref=True)
    out_ref = root.model(input_ids=input_ids)
    assert calls == ["language_only_bypass"]
    assert torch.equal(out_ref["last_hidden_state"], torch.zeros(1, 4, 12))
