# Copyright (c) 2026 ByteDance Ltd. and/or its affiliates
# SPDX-License-Identifier: MIT

from __future__ import annotations

import torch

from invariant_kernel.integrations.transformers.gemma4 import invariant_linear


class _Projection(torch.nn.Module):
    def __init__(self, output_features: int) -> None:
        super().__init__()
        self.weight = torch.nn.Parameter(
            torch.empty((output_features, 2816), device="meta", dtype=torch.bfloat16)
        )

    def forward(self, hidden_states: torch.Tensor) -> torch.Tensor:
        raise AssertionError("unpatched projection")


class _Attention(torch.nn.Module):
    def __init__(self, *, sliding: bool) -> None:
        super().__init__()
        self.q_proj = _Projection(4096 if sliding else 8192)
        self.k_proj = _Projection(2048 if sliding else 1024)
        if sliding:
            self.v_proj = _Projection(2048)


class _Layer(torch.nn.Module):
    def __init__(self, *, sliding: bool) -> None:
        super().__init__()
        self.self_attn = _Attention(sliding=sliding)


class _Model(torch.nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.layers = torch.nn.ModuleList(
            [_Layer(sliding=index % 6 != 5) for index in range(30)]
        )


def test_split_qkv_installer_keeps_official_parameter_topology(monkeypatch) -> None:
    model = _Model()
    before = dict(model.named_parameters())
    monkeypatch.setattr(
        invariant_linear,
        "_load_shared_linear_api",
        lambda: (None, None, lambda: {"available": True}),
    )

    stats = invariant_linear.install_gemma4_invariant_split_qkv_projections(
        model,
        strict=True,
    )

    assert stats == {
        "installed_split_qkv_projections": 85,
        "already_installed_split_qkv_projections": 0,
        "target_split_qkv_projections": 85,
        "target_q_projections": 30,
        "target_k_projections": 30,
        "target_v_projections": 25,
        "shared_provider_available": 1,
        "deep_gemm_runtime_available": 1,
    }
    after = dict(model.named_parameters())
    assert after.keys() == before.keys()
    assert all(after[name] is parameter for name, parameter in before.items())
    assert not hasattr(model.layers[5].self_attn, "v_proj")
    assert model.layers[5].self_attn.k_proj._gemma4_invariant_split_qkv_installed
    assert model.layers[0].self_attn.v_proj._gemma4_invariant_split_qkv_installed


def test_split_qkv_installer_is_idempotent(monkeypatch) -> None:
    model = _Model()
    monkeypatch.setattr(
        invariant_linear,
        "_load_shared_linear_api",
        lambda: (None, None, lambda: {"available": True}),
    )
    invariant_linear.install_gemma4_invariant_split_qkv_projections(model)

    stats = invariant_linear.install_gemma4_invariant_split_qkv_projections(model)

    assert stats["installed_split_qkv_projections"] == 0
    assert stats["already_installed_split_qkv_projections"] == 85
    assert stats["target_split_qkv_projections"] == 85


def test_global_raw_k_branches_accumulate_into_one_projection(monkeypatch) -> None:
    monkeypatch.setattr(
        invariant_linear,
        "_load_shared_linear_api",
        lambda: (
            None,
            lambda hidden_states, weight: torch.nn.functional.linear(
                hidden_states, weight
            ),
            lambda: {"available": True},
        ),
    )
    torch.manual_seed(7)
    hidden = torch.randn(3, 4, requires_grad=True)
    weight = torch.randn(2, 4, requires_grad=True)
    raw_k = invariant_linear._InvariantLinear.apply(hidden, weight, True)
    raw_v = raw_k.clone()
    (raw_k.square().sum() + (raw_v * 3).sum()).backward()

    reference_hidden = hidden.detach().clone().requires_grad_(True)
    reference_weight = weight.detach().clone().requires_grad_(True)
    reference_k = torch.nn.functional.linear(reference_hidden, reference_weight)
    (reference_k.square().sum() + (reference_k.clone() * 3).sum()).backward()

    torch.testing.assert_close(hidden.grad, reference_hidden.grad)
    torch.testing.assert_close(weight.grad, reference_weight.grad)
