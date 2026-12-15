# Copyright (c) 2026 ByteDance Ltd. and/or its affiliates
# SPDX-License-Identifier: MIT
"""CPU-only installation/state checks; these do not qualify device arithmetic."""
from types import MethodType

import pytest
import torch

from invariant_kernel.integrations.transformers.gemma4 import gather_moe as gather
from invariant_kernel.integrations.transformers.gemma4 import memory_efficient_moe as bounded
from invariant_kernel.integrations.transformers.gemma4 import invariant_router as router
from invariant_kernel.integrations.transformers.gemma4 import stable_router_install as stable


class Experts(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.gate_up_proj = torch.nn.Parameter(torch.randn(4, 12, 8) * .1)
        self.down_proj = torch.nn.Parameter(torch.randn(4, 8, 6) * .1)
        self._gemma4_invariant_experts_installed = True
        self._gemma4_allow_reference_experts = True
        self._gemma4_moe_token_chunk = 4
        self._gemma4_moe_direct_accumulation = False
        self.forward = MethodType(bounded._candidate_forward, self)


class Router(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.norm = torch.nn.Identity()
        self.scale = torch.nn.Parameter(torch.ones(8, dtype=torch.bfloat16))
        self.per_expert_scale = torch.nn.Parameter(torch.ones(128, dtype=torch.bfloat16))
        self.proj = torch.nn.Linear(8, 128, bias=False, dtype=torch.bfloat16)
        self.register_buffer('_gemma4_root_size_bf16', torch.tensor(.25, dtype=torch.bfloat16), persistent=False)
        self._gemma4_invariant_router_installed = True
        self._gemma4_allow_reference_routing = True
        self.forward = MethodType(router._invariant_router_forward, self)


@pytest.fixture(params=('gather', 'router'))
def family(request, monkeypatch):
    if request.param == 'gather':
        monkeypatch.setattr(gather, '_is_target_experts', lambda x: isinstance(x, Experts))
        return Experts, gather.install_gemma4_gather_moe, '_gemma4_gather_moe_installed'
    monkeypatch.setattr(stable, '_is_target_router', lambda x: isinstance(x, Router))
    return Router, stable.install_gemma4_stable_router_gradients, '_gemma4_stable_router_gradient_installed'


def test_atomic_preflight_idempotence_and_state_identity(family):
    cls, install, flag = family
    model = torch.nn.ModuleList([cls(), cls()])
    original = model[0].forward
    model[1].forward = lambda *args: None
    with pytest.raises(RuntimeError, match='exact'):
        install(model)
    assert model[0].forward == original
    assert not hasattr(model[0], flag)
    model[1] = cls()
    ids = {name: id(p) for name, p in model.named_parameters()}
    buffers = {name: (id(b), b.clone()) for name, b in model.named_buffers()}
    state = {name: p.clone() for name, p in model.state_dict().items()}
    handles = [m.register_forward_hook(lambda *args: None) for m in model]
    assert install(model) == {'installed': 2, 'already_installed': 0}
    assert install(model) == {'installed': 0, 'already_installed': 2}
    assert ids == {name: id(p) for name, p in model.named_parameters()}
    assert set(state) == set(model.state_dict())
    assert all(torch.equal(value, model.state_dict()[name]) for name, value in state.items())
    assert all(id(b) == buffers[name][0] and torch.equal(b, buffers[name][1])
               for name, b in model.named_buffers())
    assert all(handle.id in module._forward_hooks for handle, module in zip(handles, model))
    # A stale installed marker must never mask a changed execution route.
    model[1].forward = lambda *args: None
    with pytest.raises(RuntimeError, match='exact'):
        install(model)


@pytest.mark.parametrize('location', ('root', 'target', 'unrelated'))
@pytest.mark.parametrize('marker', ('_fsdp_param_group', '_fsdp_wrapped_module'))
def test_reject_any_fsdp_before_mutating(family, location, marker):
    cls, install, flag = family
    model = torch.nn.ModuleList([cls(), torch.nn.Identity()])
    destination = {'root': model, 'target': model[0], 'unrelated': model[1]}[location]
    setattr(destination, marker, None)
    old = model[0].forward
    with pytest.raises(RuntimeError, match='before FSDP'):
        install(model)
    assert model[0].forward == old and not hasattr(model[0], flag)


def test_flag_cannot_spoof_already_installed(family):
    cls, install, flag = family
    model = cls()
    setattr(model, flag, True)
    with pytest.raises(RuntimeError, match='exact'):
        install(model)


def test_actual_fsdp2_mixin_type_is_rejected_without_private_marker(family):
    from torch.distributed.fsdp import FSDPModule
    cls, install, flag = family
    model = torch.nn.ModuleList([cls()])
    # CPU representation of fully_shard's dynamic class, not a device test.
    model.__class__ = type('FSDPModuleList', (FSDPModule, torch.nn.ModuleList), {})
    assert not hasattr(model, '_fsdp_param_group')
    old = model[0].forward
    with pytest.raises(RuntimeError, match='before FSDP'):
        install(model)
    assert model[0].forward == old and not hasattr(model[0], flag)


@pytest.mark.parametrize('field,value', [('_gemma4_moe_token_chunk', 0),
                                        ('_gemma4_moe_token_chunk', True),
                                        ('_gemma4_moe_direct_accumulation', 1),
                                        ('_gemma4_invariant_experts_installed', False)])
def test_invalid_bounded_settings_are_rejected_atomically(monkeypatch, field, value):
    monkeypatch.setattr(gather, '_is_target_experts', lambda x: isinstance(x, Experts))
    model = torch.nn.ModuleList([Experts(), Experts()])
    setattr(model[1], field, value)
    old = model[0].forward
    with pytest.raises(RuntimeError, match='bounded invariant'):
        gather.install_gemma4_gather_moe(model)
    assert model[0].forward == old


def test_gather_real_module_hooks_and_existing_chunk_policy(monkeypatch):
    monkeypatch.setattr(gather, '_is_target_experts', lambda x: isinstance(x, Experts))
    calls = []
    def cpu_plumbing_reference(saved, needs, grad, ids, *, token_chunk, direct_accumulation):
        calls.append((token_chunk, direct_accumulation))
        return bounded.fixed_route_backward(saved, needs, grad, ids, token_chunk=token_chunk,
                                            direct_accumulation=direct_accumulation,
                                            allow_reference_on_cpu=True)
    monkeypatch.setattr(gather, 'gemma4_moe_gather_backward', cpu_plumbing_reference)
    model = Experts()
    hidden = torch.randn(9, 8, requires_grad=True)
    weights = torch.rand(9, 2, requires_grad=True)
    ids = torch.stack([torch.arange(9) % 4, (torch.arange(9) + 1) % 4], 1).int()
    before = model(hidden, ids, weights)
    expected = torch.autograd.grad(before.sum(), [hidden, weights, *model.parameters()])
    counts = {'forward': 0, 'backward': 0, 'parameters': 0}
    def hit(name):
        def hook(*args):
            counts[name] += 1
        return hook
    model.register_forward_hook(hit('forward'))
    model.register_full_backward_hook(hit('backward'))
    for p in model.parameters():
        p.register_hook(hit('parameters'))
    gather.install_gemma4_gather_moe(model)
    output = model(hidden, ids, weights)
    actual = torch.autograd.grad(output.sum(), [hidden, weights, *model.parameters()])
    assert torch.equal(before, output)
    assert all(torch.equal(a, b) for a, b in zip(actual, expected))
    assert calls == [(4, False)] and counts == {'forward': 1, 'backward': 1, 'parameters': 2}


def test_router_forward_all_outputs_and_real_hooks(monkeypatch):
    monkeypatch.setattr(stable, '_is_target_router', lambda x: isinstance(x, Router))
    model = Router()
    hidden = torch.randn(7, 8, dtype=torch.bfloat16, requires_grad=True)
    expected = model(hidden)
    expected_grad = torch.autograd.grad(expected[0].sum() + expected[1].square().sum(),
                                       [hidden, *model.parameters()])
    calls = []
    model.register_forward_hook(lambda *args: calls.append('forward'))
    model.register_full_backward_hook(lambda *args: calls.append('backward'))
    for p in model.parameters():
        p.register_hook(lambda grad: calls.append('parameter'))
    stable.install_gemma4_stable_router_gradients(model)
    actual = model(hidden)
    grads = torch.autograd.grad(actual[0].sum() + actual[1].square().sum(), [hidden, *model.parameters()])
    assert all(torch.equal(a, b) for a, b in zip(actual, expected))
    assert actual[2].dtype == torch.int64
    assert all(torch.isfinite(g).all() for g in grads)
    # CPU scatter accumulation and the FP64 reference agree at this small fixture.
    assert all(torch.equal(a, b) for a, b in zip(grads, expected_grad))
    assert calls.count('forward') == 1 and calls.count('backward') == 1
    assert calls.count('parameter') == 3


def test_empty_inventory_does_not_modify_model():
    model = torch.nn.Linear(2, 2)
    assert gather.install_gemma4_gather_moe(model) == {'installed': 0, 'already_installed': 0}
    assert stable.install_gemma4_stable_router_gradients(model) == {'installed': 0, 'already_installed': 0}
