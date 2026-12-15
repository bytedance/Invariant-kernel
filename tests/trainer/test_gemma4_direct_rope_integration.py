# Copyright (c) 2026 ByteDance Ltd. and/or its affiliates
# SPDX-License-Identifier: MIT

"""CPU hook/selection tests; real GPU/FSDP qualification is separate."""
from types import SimpleNamespace

import pytest
import torch

from invariant_kernel.integrations.transformers.gemma4 import direct_rope


@pytest.fixture
def hf_hook(monkeypatch):
    from transformers.models.gemma4 import modeling_gemma4
    monkeypatch.setattr(direct_rope, "_DIRECT_ROPE_SELECTED", False)
    original = modeling_gemma4.apply_rotary_pos_emb
    monkeypatch.setattr(modeling_gemma4, "apply_rotary_pos_emb", original)
    monkeypatch.setattr(direct_rope.invariant_rope, "_ORIGINAL_APPLY_ROTARY", original)
    monkeypatch.setattr(direct_rope, "_load_direct_rope_api", lambda: lambda *args: None)
    monkeypatch.setattr(direct_rope.invariant_rope, "_load_shared_rope_api", lambda: lambda *args: None)
    return modeling_gemma4


def test_explicit_process_selection_is_idempotent_and_preserves_parameters(hf_hook):
    model = torch.nn.Linear(3, 4)
    identities = {name: id(value) for name, value in model.named_parameters()}
    keys = tuple(model.state_dict())
    first = direct_rope.install_gemma4_direct_rope(model)
    assert first["installed_direct_rope_callable"] == 1
    assert first["direct_rope_process_wide"] == 1
    assert first["direct_rope_route_active"] == 1
    second = direct_rope.install_gemma4_direct_rope(model)
    assert second["already_installed_direct_rope_callable"] == 1
    assert second["installed_direct_rope_callable"] == 0
    assert direct_rope.gemma4_direct_rope_is_selected()
    assert direct_rope.gemma4_direct_rope_route_is_active()
    assert identities == {name: id(value) for name, value in model.named_parameters()}
    assert keys == tuple(model.state_dict())


def test_external_overwrite_does_not_erase_process_selection(hf_hook):
    direct_rope.install_gemma4_direct_rope()
    hf_hook.apply_rotary_pos_emb = lambda *args, **kwargs: None
    assert direct_rope.gemma4_direct_rope_is_selected()
    assert not direct_rope.gemma4_direct_rope_route_is_active()


def test_missing_explicit_provider_fails_closed_even_without_strict_counts(hf_hook, monkeypatch):
    def unavailable():
        raise ImportError("test missing provider")
    monkeypatch.setattr(direct_rope, "_load_direct_rope_api", unavailable)
    before = hf_hook.apply_rotary_pos_emb
    with pytest.raises(RuntimeError, match="explicitly requested"):
        direct_rope.install_gemma4_direct_rope(strict=False)
    assert hf_hook.apply_rotary_pos_emb is before
    assert not direct_rope.gemma4_direct_rope_is_selected()


def test_cpu_route_falls_back_to_retained_invariant_hook(hf_hook, monkeypatch):
    records = []
    sentinel = object()
    def fallback(*args, **kwargs):
        records.append((args, kwargs))
        return sentinel
    monkeypatch.setattr(direct_rope.invariant_rope, "_gemma4_invariant_apply_rotary_pos_emb", fallback)
    direct_rope.install_gemma4_direct_rope()
    x = torch.empty(1, 3, 16, 256, dtype=torch.bfloat16)
    cos = torch.empty(1, 3, 256, dtype=torch.bfloat16)
    assert hf_hook.apply_rotary_pos_emb(x, cos, cos, unsqueeze_dim=2) is sentinel
    assert records == [((x, cos, cos), {"unsqueeze_dim": 2})]


def test_selected_route_calls_direct_provider_with_default_layout(hf_hook, monkeypatch):
    records = []
    sentinel = object()
    def provider(*args, **kwargs):
        records.append((args, kwargs))
        return sentinel
    monkeypatch.setattr(direct_rope, "_load_direct_rope_api", lambda: provider)
    monkeypatch.setattr(direct_rope, "_supports_direct", lambda *args: True)
    direct_rope.install_gemma4_direct_rope()
    x, cos, sin = object(), object(), object()
    assert hf_hook.apply_rotary_pos_emb(x, cos, sin, unsqueeze_dim=2) is sentinel
    assert records == [((x, cos, sin), {})]


def test_strict_real_graph_count_remains_enforced(hf_hook):
    with pytest.raises(RuntimeError, match="text-RoPE graph mismatch"):
        direct_rope.install_gemma4_direct_rope(torch.nn.Module(), strict=True)
    assert not direct_rope.gemma4_direct_rope_is_selected()


@pytest.mark.parametrize("dim,heads", [(256, 16), (256, 8), (512, 16), (512, 2)])
def test_cpu_legal_text_shapes_do_not_execute_cuda_provider(dim, heads):
    x = torch.empty(1, 2, heads, dim, dtype=torch.bfloat16)
    cos = torch.empty(1, 2, dim, dtype=torch.bfloat16)
    assert not direct_rope._supports_direct(x, cos, cos, 2)
