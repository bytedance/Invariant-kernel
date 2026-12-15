# Copyright (c) 2026 ByteDance Ltd. and/or its affiliates
# SPDX-License-Identifier: MIT

"""Plumbing/lifecycle tests for the opt-in bounded expert candidate.

CPU cases do not qualify device arithmetic. GPU qualification records full
forward exactness and separately bounded gradient fidelity.
"""
from types import MethodType

import pytest
import torch
from torch.utils.checkpoint import checkpoint

from invariant_kernel.integrations.transformers.gemma4 import memory_efficient_moe as candidate
from invariant_kernel.integrations.transformers.gemma4.invariant_moe import _fixed_route_hf_reference


def values(tokens=9, needs=(True,) * 4):
    generator = torch.Generator().manual_seed(730)
    shapes = [(tokens, 8), (8, 12, 8), (8, 8, 6), (tokens, 2)]
    tensors = [(torch.randn(shape, generator=generator) * .2).requires_grad_(need)
               for shape, need in zip(shapes, needs, strict=True)]
    # Repeated skewed expert 0 and empty experts are intentional. Never reroute.
    ids = torch.stack((torch.zeros(tokens), torch.arange(tokens) % 3 + 1), dim=1).int()
    return tensors, ids


@pytest.mark.parametrize("bits", range(1, 16))
@pytest.mark.parametrize("chunk", (1, 4, 16))
def test_all_gradient_subsets_chunk_tail_empty_experts_and_saved_immutability(bits, chunk, monkeypatch):
    needs = tuple(bool(bits & (1 << i)) for i in range(4))
    tensors, ids = values(needs=needs)
    saved = [t.detach().clone() for t in tensors] + [ids.clone()]
    grad = torch.randn_like(tensors[0])
    before_grad = grad.clone()
    expected_output = _fixed_route_hf_reference(*tensors, ids)
    expected = torch.autograd.grad(expected_output, [t for t in tensors if t.requires_grad], grad)
    def forbidden(*args, **kwargs):
        raise AssertionError("backward must not reroute")
    monkeypatch.setattr(torch, "topk", forbidden)
    output = candidate._MemoryEfficientExperts.apply(*tensors, ids, True, chunk, False)
    actual = torch.autograd.grad(output, [t for t in tensors if t.requires_grad], grad)
    torch.testing.assert_close(output, expected_output, atol=2e-7, rtol=2e-6)
    for got, want in zip(actual, expected, strict=True):
        torch.testing.assert_close(got, want, atol=2e-7, rtol=2e-6)
    for got, want in zip([*tensors, ids], saved, strict=True):
        assert torch.equal(got, want)
    assert torch.equal(grad, before_grad)
    if needs[1]:
        assert torch.count_nonzero(actual[list(i for i, n in enumerate(needs) if n).index(1)][7]) == 0


@pytest.mark.parametrize("reentrant", (False, True))
def test_checkpoint_recompute_and_retained_backward(reentrant):
    tensors, ids = values()
    def forward(*args):
        return candidate._MemoryEfficientExperts.apply(*args, ids, True, 4, False)
    output = checkpoint(forward, *tensors, use_reentrant=reentrant)
    output.sum().backward(retain_graph=True)
    first = [t.grad.clone() for t in tensors]
    for tensor in tensors:
        tensor.grad = None
    output.sum().backward()
    for tensor, want in zip(tensors, first, strict=True):
        assert torch.equal(tensor.grad, want)


def test_empty_and_no_gradient_have_no_provider_call(monkeypatch):
    tensors, ids = values(tokens=0)
    def forbidden(*args, **kwargs):
        raise AssertionError("empty work must not call a provider")
    monkeypatch.setattr(candidate, "_fixed_route_hf_reference", forbidden)
    output = candidate._MemoryEfficientExperts.apply(*tensors, ids, True, 4, False)
    grads = torch.autograd.grad(output.sum(), tensors)
    assert output.shape == tensors[0].shape
    assert all(torch.equal(g, torch.zeros_like(t)) for g, t in zip(grads, tensors, strict=True))
    assert candidate.fixed_route_backward(tensors, (False,) * 4, output, ids) == (None,) * 4


def test_cpu_reference_is_explicit_and_bad_chunk_is_rejected():
    tensors, ids = values()
    with pytest.raises(RuntimeError, match="CPU reference is test-only"):
        candidate._MemoryEfficientExperts.apply(*tensors, ids, False, 4, False)
    for chunk in (0, -1):
        with pytest.raises(ValueError, match="positive"):
            candidate.fixed_route_backward(tensors, (True,) * 4, tensors[0], ids, token_chunk=chunk)


class FakeExperts(torch.nn.Module):
    def __init__(self, installed=True):
        super().__init__()
        self.gate_up_proj = torch.nn.Parameter(torch.ones(2, 4, 3))
        self.down_proj = torch.nn.Parameter(torch.ones(2, 3, 2))
        self._gemma4_invariant_experts_installed = installed
        self._gemma4_allow_reference_experts = True
        if installed:
            self.forward = MethodType(candidate._invariant_experts_forward, self)


def test_install_atomic_idempotent_keeps_parameters_state_and_hooks(monkeypatch):
    monkeypatch.setattr(candidate, "_is_target_experts", lambda module: isinstance(module, FakeExperts))
    model = torch.nn.Sequential(FakeExperts(), FakeExperts(installed=False))
    original = model[0].forward
    with pytest.raises(RuntimeError, match="install invariant"):
        candidate.install_gemma4_memory_efficient_moe(model)
    assert model[0].forward == original
    model[1].forward = MethodType(candidate._invariant_experts_forward, model[1])
    model[1]._gemma4_invariant_experts_installed = True
    identities = {name: id(parameter) for name, parameter in model.named_parameters()}
    keys = tuple(model.state_dict())
    hook = model[0].register_forward_hook(lambda *args: None)
    assert candidate.install_gemma4_memory_efficient_moe(model) == {"installed": 2, "already_installed": 0}
    assert candidate.install_gemma4_memory_efficient_moe(model) == {"installed": 0, "already_installed": 2}
    assert identities == {name: id(parameter) for name, parameter in model.named_parameters()}
    assert keys == tuple(model.state_dict())
    assert hook.id in model[0]._forward_hooks
    with pytest.raises(RuntimeError, match="different settings"):
        candidate.install_gemma4_memory_efficient_moe(model, token_chunk=8)
    for invalid in (0, -1, True, 3.0):
        with pytest.raises(ValueError, match="positive integer"):
            candidate.install_gemma4_memory_efficient_moe(model, token_chunk=invalid)


def test_route_negative_control_changes_forward_and_is_detected():
    tensors, ids = values()
    expected = candidate._MemoryEfficientExperts.apply(*tensors, ids, True, 4, False)
    wrong = ids.clone()
    wrong[:, 0] = 7
    divergent = candidate._MemoryEfficientExperts.apply(*tensors, wrong, True, 4, False)
    assert not torch.equal(expected, divergent)
    assert (expected - divergent).abs().max() > 1e-3
