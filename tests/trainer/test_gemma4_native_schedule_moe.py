# Copyright (c) 2026 ByteDance Ltd. and/or its affiliates
# SPDX-License-Identifier: MIT
"""CPU adapter/state guards; actual threshold arithmetic needs installed CUDA gates."""
from types import MethodType

import pytest
import torch

from invariant_kernel.integrations.transformers.gemma4 import gather_moe as gather
from invariant_kernel.integrations.transformers.gemma4 import memory_efficient_moe as bounded
from invariant_kernel.integrations.transformers.gemma4 import native_schedule_moe as native


class Experts(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.gate_up_proj = torch.nn.Parameter(torch.randn(4, 12, 8) * .1)
        self.down_proj = torch.nn.Parameter(torch.randn(4, 8, 6) * .1)
        self._gemma4_invariant_experts_installed = True
        self._gemma4_gather_moe_installed = True
        self._gemma4_allow_reference_experts = True
        self._gemma4_moe_token_chunk = 4
        self._gemma4_moe_direct_accumulation = False
        self._gemma4_experts_backward_backend = 'bounded_quack_gather_dx_fixed_route_vjp'
        self.forward = MethodType(gather._gather_experts_forward, self)


@pytest.fixture(autouse=True)
def target_fixture(monkeypatch):
    monkeypatch.setattr(native, '_is_target_experts', lambda m: isinstance(m, Experts))


def test_forward_delta_inherits_exact_qualified_backward():
    assert native._NativeScheduleGatherExperts.backward is gather._GatherExperts.backward
    assert native.NATIVE_SCHEDULE_MIN_TOKENS == 2048


def test_atomic_preflight_idempotence_identity_and_hooks():
    model = torch.nn.ModuleList([Experts(), Experts()])
    old = model[0].forward
    model[1].forward = lambda *args: None
    with pytest.raises(RuntimeError, match='exact gather'):
        native.install_gemma4_native_schedule_moe(model)
    assert model[0].forward == old
    assert not hasattr(model[0], '_gemma4_native_schedule_moe_installed')
    model[1] = Experts()
    parameters = {name: id(p) for name, p in model.named_parameters()}
    state = {name: p.clone() for name, p in model.state_dict().items()}
    handles = [m.register_forward_hook(lambda *args: None) for m in model]
    assert native.install_gemma4_native_schedule_moe(model) == {'installed': 2, 'already_installed': 0}
    assert native.install_gemma4_native_schedule_moe(model) == {'installed': 0, 'already_installed': 2}
    assert parameters == {name: id(p) for name, p in model.named_parameters()}
    assert set(state) == set(model.state_dict())
    assert all(torch.equal(value, model.state_dict()[name]) for name, value in state.items())
    assert all(handle.id in module._forward_hooks for handle, module in zip(handles, model))
    assert all(m._gemma4_moe_token_chunk == 4 and not m._gemma4_moe_direct_accumulation
               and m._gemma4_experts_backward_backend == 'bounded_quack_gather_dx_fixed_route_vjp'
               for m in model)


@pytest.mark.parametrize('where', ('root', 'target', 'unrelated'))
@pytest.mark.parametrize('marker', ('_fsdp_param_group', '_fsdp_wrapped_module'))
def test_no_fsdp_tree_mutation(where, marker):
    model = torch.nn.ModuleList([Experts(), torch.nn.Identity()])
    setattr({'root': model, 'target': model[0], 'unrelated': model[1]}[where], marker, None)
    old = model[0].forward
    with pytest.raises(RuntimeError, match='before FSDP'):
        native.install_gemma4_native_schedule_moe(model)
    assert model[0].forward == old


def test_actual_fsdp_mixin_without_private_marker_rejected():
    from torch.distributed.fsdp import FSDPModule
    model = torch.nn.ModuleList([Experts()])
    model.__class__ = type('FSDPModuleList', (FSDPModule, torch.nn.ModuleList), {})
    with pytest.raises(RuntimeError, match='before FSDP'):
        native.install_gemma4_native_schedule_moe(model)


@pytest.mark.parametrize('field,value', [('_gemma4_moe_token_chunk', 0),
                                        ('_gemma4_moe_token_chunk', True),
                                        ('_gemma4_moe_direct_accumulation', 1),
                                        ('_gemma4_allow_reference_experts', 1),
                                        ('_gemma4_invariant_experts_installed', False),
                                        ('_gemma4_gather_moe_installed', False)])
def test_invalid_saved_policy_rejected_atomically(field, value):
    model = torch.nn.ModuleList([Experts(), Experts()])
    setattr(model[1], field, value)
    old = model[0].forward
    with pytest.raises(RuntimeError, match='bounded invariant gather'):
        native.install_gemma4_native_schedule_moe(model)
    assert model[0].forward == old


def test_flag_and_method_must_agree():
    model = Experts()
    model._gemma4_native_schedule_moe_installed = True
    with pytest.raises(RuntimeError, match='exact gather'):
        native.install_gemma4_native_schedule_moe(model)
    model._gemma4_native_schedule_moe_installed = False
    native.install_gemma4_native_schedule_moe(model)
    model.forward = MethodType(gather._gather_experts_forward, model)
    with pytest.raises(RuntimeError, match='exact gather'):
        native.install_gemma4_native_schedule_moe(model)


@pytest.mark.parametrize('tokens', (0, 3, 4, 5, 9))
def test_cpu_fallback_saved_state_and_gradients(monkeypatch, tokens):
    calls = []
    def cpu_vjp(saved, needs, grad, ids, *, token_chunk, direct_accumulation):
        calls.append((token_chunk, direct_accumulation))
        return bounded.fixed_route_backward(saved, needs, grad, ids, token_chunk=token_chunk,
                                            direct_accumulation=direct_accumulation,
                                            allow_reference_on_cpu=True)
    monkeypatch.setattr(gather, 'gemma4_moe_gather_backward', cpu_vjp)
    monkeypatch.setattr(native, 'gemma4_moe_native_schedule_forward',
                        lambda *args: pytest.fail('CPU reference entered CUDA schedule'))
    model = Experts()
    hidden = torch.randn(tokens, 8, requires_grad=True)
    weights = torch.rand(tokens, 2, requires_grad=True)
    ids = torch.stack([torch.arange(tokens) % 4, (torch.arange(tokens) + 1) % 4], 1)
    expected = model(hidden, ids, weights)
    before_saved = expected.grad_fn.saved_tensors
    before_grads = torch.autograd.grad(expected.sum(), (hidden, *model.parameters(), weights))
    native.install_gemma4_native_schedule_moe(model)
    hits = []
    model.register_forward_hook(lambda *args: hits.append('forward'))
    model.register_full_backward_hook(lambda *args: hits.append('backward'))
    for p in model.parameters():
        p.register_hook(lambda grad: hits.append('parameter'))
    # Full backward hooks add a view node, so inspect the custom saved state
    # directly once before the real hooked module invocation.
    saved_output = native._NativeScheduleGatherExperts.apply(
        hidden, model.gate_up_proj, model.down_proj, weights, ids, True, 4, False)
    after_saved = saved_output.grad_fn.saved_tensors
    assert len(before_saved) == len(after_saved) == 5
    assert all(a.shape == b.shape and a.dtype == b.dtype and a.stride() == b.stride()
               and torch.equal(a, b) for a, b in zip(before_saved, after_saved))
    assert all(a.data_ptr() == b.data_ptr() for a, b in zip(before_saved[:4], after_saved[:4]))
    assert after_saved[4].dtype == torch.int32
    del saved_output
    actual = model(hidden, ids, weights)
    gradients = torch.autograd.grad(actual.sum(), (hidden, *model.parameters(), weights))
    assert torch.equal(actual, expected)
    assert all(torch.equal(a, b) for a, b in zip(gradients, before_grads))
    assert calls == [(4, False), (4, False)]
    assert hits.count('forward') == hits.count('backward') == 1 and hits.count('parameter') == 2


def test_empty_target_inventory_is_noop():
    assert native.install_gemma4_native_schedule_moe(torch.nn.Linear(2, 2)) == {
        'installed': 0, 'already_installed': 0}
