# Copyright (c) 2026 ByteDance Ltd. and/or its affiliates
# SPDX-License-Identifier: MIT

"""No model forward path may depend on cuBLAS kernel selection.

A GEMM's MMA atom is invariant to M and N, so a linear is batch-invariant
unless the atom's K changes or a CTA-level split-K is chosen. cuBLAS may pick
split-K by shape, and that choice is not a contract this repository controls,
so every forward linear routes to DeepGEMM or to a vendored fixed-tile kernel.
These cases pin the routing decisions on CPU; the bitwise equality of the
providers themselves is GPU evidence recorded separately.
"""
import torch
import pytest


def _forbid_cublas(monkeypatch, module, attribute='linear'):
    def forbidden(*args, **kwargs):
        raise AssertionError('forward path reached torch.nn.functional.linear')
    monkeypatch.setattr(module, attribute, forbidden)


def test_rollout_output_shapes_resolve_to_a_controlled_candidate():
    from invariant_kernel.kernels.gemma4.linear import (
        GEMMA4_26B_CONTROLLED_LINEAR_CANDIDATE_ID,
        GEMMA4_26B_CONTROLLED_LINEAR_SHAPES,
        GEMMA4_26B_DEEP_GEMM_LINEAR_SHAPES,
        gemma4_26b_a4b_linear_candidate_for_shape,
    )
    assert GEMMA4_26B_CONTROLLED_LINEAR_SHAPES[(2816, 262144)] == 'tied_lm_head'
    assert GEMMA4_26B_CONTROLLED_LINEAR_SHAPES[(2112, 2816)] == 'dense_down'
    assert GEMMA4_26B_CONTROLLED_LINEAR_SHAPES[(2816, 2112)] == 'dense_gate_or_up'
    for shape, name in GEMMA4_26B_CONTROLLED_LINEAR_SHAPES.items():
        candidate, op = gemma4_26b_a4b_linear_candidate_for_shape(shape)
        assert op == name
        # A new provider for these shapes is its own candidate; it must not
        # inherit the migrated or split-QKV evidence rows.
        assert candidate == GEMMA4_26B_CONTROLLED_LINEAR_CANDIDATE_ID
        assert shape in GEMMA4_26B_DEEP_GEMM_LINEAR_SHAPES


def test_rollout_head_method_uses_the_controlled_op():
    import inspect
    from invariant_kernel.integrations.vllm import operators
    source = inspect.getsource(operators.Gemma4InvariantLMHeadMethod.apply)
    assert 'gemma4_invariant_output_linear' in source
    impl = inspect.getsource(operators.gemma4_invariant_output_linear_impl)
    assert 'deepgemm_linear_forward' in impl
    assert 'F.linear' not in impl


@pytest.mark.parametrize('package', ['gemma4', 'qwen3_5', 'qwen3_8'])
def test_scoring_heads_pass_an_explicit_provider(package, monkeypatch):
    import importlib
    chunked = importlib.import_module(
        f'invariant_kernel.integrations.transformers.{package}.chunked_output')
    captured = {}

    def capture(hidden, weight, request, *, linear=None, **kwargs):
        captured['linear'] = linear
        return {'log_probs': hidden.sum(-1)}

    monkeypatch.setattr(chunked, 'score_hidden_rows', capture)
    head = torch.nn.Linear(4, 6, bias=False)
    head._gemma4_output_softcap = None
    forward = getattr(chunked, '_head_forward')
    forward(head, torch.zeros(2, 4), **{f'_{package.replace("_", "")}_scoring'
                                        if package != 'gemma4' else '_gemma4_scoring': object()})
    assert captured['linear'] is not None, 'the head must not fall back to torch linear'
    assert captured['linear'] is not torch.nn.functional.linear


def test_gemma_dense_mlp_installer_targets_the_three_projections():
    from invariant_kernel.integrations.transformers.gemma4.invariant_linear import (
        GEMMA4_TARGET_DENSE_MLP_SHAPES,
        _is_target_dense_mlp,
        install_gemma4_controlled_dense_mlp,
    )
    assert set(GEMMA4_TARGET_DENSE_MLP_SHAPES) == {'gate_proj', 'up_proj', 'down_proj'}

    class Mlp(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.gate_proj = torch.nn.Linear(2816, 2112, bias=False)
            self.up_proj = torch.nn.Linear(2816, 2112, bias=False)
            self.down_proj = torch.nn.Linear(2112, 2816, bias=False)

    class Model(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.mlp = Mlp()
            self.vision_tower = torch.nn.Module()
            self.vision_tower.mlp = Mlp()

    model = Model()
    assert _is_target_dense_mlp('mlp.gate_proj', model.mlp.gate_proj)
    # The vision tower has its own installed provider and must be left alone.
    assert not _is_target_dense_mlp('vision_tower.mlp.gate_proj', model.vision_tower.mlp.gate_proj)
    stats = install_gemma4_controlled_dense_mlp(model)
    assert stats['installed_dense_mlp_projections'] == 3
    assert install_gemma4_controlled_dense_mlp(model)['already_installed_dense_mlp_projections'] == 3
    assert model.mlp.gate_proj._gemma4_controlled_dense_mlp
    assert not getattr(model.vision_tower.mlp.gate_proj, '_gemma4_controlled_dense_mlp', False)
