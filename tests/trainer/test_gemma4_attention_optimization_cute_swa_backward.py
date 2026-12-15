# Copyright (c) 2026 ByteDance Ltd. and/or its affiliates
# SPDX-License-Identifier: MIT
"""CPU contract tests; numerical/CUDA qualification is a separate installed gate."""
from types import SimpleNamespace
import sys

import pytest
import torch

from invariant_kernel.integrations.transformers.gemma4 import cute_swa_backward as candidate


class Context:
    def __init__(self, **changes):
        self.__dict__.update(
            causal=True,
            slide_size=1024,
            scale=1.0,
            softmax_exp2=True,
            sequence_length=1024,
            output_layout_bnhd=True,
        )
        self.__dict__.update(changes)
        self.unpacks = 0
        self.values = tuple(object() for _ in range(5))

    @property
    def saved_tensors(self):
        self.unpacks += 1
        if self.unpacks > 1:
            raise AssertionError("checkpoint tensors unpacked twice")
        return self.values


class Gradient:
    is_cuda = True
    dtype = torch.bfloat16
    ndim = 4
    shape = (1, 1024, 16, 256)


@pytest.mark.parametrize("field,value", [
    ("causal", False),
    ("slide_size", 0),
    ("scale", 0.5),
    ("softmax_exp2", False),
    ("sequence_length", 1),
    ("sequence_length", 15),
    ("output_layout_bnhd", False),
])
def test_fallback_scalar_selection_never_unpacks(monkeypatch, field, value):
    monkeypatch.setattr(candidate, "torch", SimpleNamespace(Tensor=Gradient, bfloat16=torch.bfloat16))
    ctx = Context(**{field: value})
    assert not candidate._eligible(ctx, Gradient())
    assert ctx.unpacks == 0


@pytest.mark.parametrize("field,value", [
    ("is_cuda", False), ("dtype", torch.float32), ("ndim", 3),
    ("shape", (1, 17, 16, 512)), ("shape", (1, 18, 16, 256)),
])
def test_fallback_tensor_metadata_never_unpacks(monkeypatch, field, value):
    monkeypatch.setattr(candidate, "torch", SimpleNamespace(Tensor=Gradient, bfloat16=torch.bfloat16))
    ctx, grad = Context(), Gradient()
    setattr(grad, field, value)
    assert not candidate._eligible(ctx, grad)
    assert ctx.unpacks == 0


def test_selected_and_fallback_each_unpack_once(monkeypatch):
    ctx, gradient = Context(), torch.empty(1, 17, 16, 256)
    calls = []
    def kernel(*args):
        calls.append(args)
        return ("dq", "dk", "dv")
    monkeypatch.setitem(sys.modules, "invariant_kernel.kernels.gemma4.swa.backward_cute",
                        SimpleNamespace(gemma4_swa_backward_cute=kernel))
    monkeypatch.setattr(candidate, "_eligible", lambda *args: True)
    assert candidate._cute_swa_backward(ctx, gradient) == ("dq", "dk", "dv", None, None)
    assert ctx.unpacks == 1 and calls[0][:5] == ctx.values
    assert calls[0][5].shape == (1, 16, 17, 256)
    assert calls[0][5].data_ptr() == gradient.data_ptr()
    fallback_ctx = Context()
    def old(ctx, grad):
        assert ctx.unpacks == 0 and grad is gradient
        values = ctx.saved_tensors
        return values
    monkeypatch.setattr(candidate, "_eligible", lambda *args: False)
    monkeypatch.setattr(candidate, "_original_backward", old)
    assert candidate._cute_swa_backward(fallback_ctx, gradient) == fallback_ctx.values
    assert fallback_ctx.unpacks == 1


def test_installer_idempotent_keeps_forward_and_parameters(monkeypatch):
    owner = candidate.invariant_attention._InvariantFrontierAttention
    monkeypatch.setattr(owner, "backward", staticmethod(candidate._original_backward))
    model = torch.nn.Linear(4, 3)
    identities = {name: id(value) for name, value in model.named_parameters()}
    keys = tuple(model.state_dict())
    assert candidate.install_gemma4_cute_swa_backward(model) == {"installed": 1, "already_installed": 0}
    assert candidate.install_gemma4_cute_swa_backward(model) == {"installed": 0, "already_installed": 1}
    assert owner.forward is candidate._original_forward
    assert owner.backward is candidate._cute_swa_backward
    assert identities == {name: id(value) for name, value in model.named_parameters()}
    assert keys == tuple(model.state_dict())


@pytest.mark.parametrize("field", ["forward", "backward"])
def test_external_override_rejected_atomically(monkeypatch, field):
    owner = candidate.invariant_attention._InvariantFrontierAttention
    external = lambda *args: None
    monkeypatch.setattr(owner, field, staticmethod(external))
    with pytest.raises(RuntimeError, match="incompatible override"):
        candidate.install_gemma4_cute_swa_backward()
    assert getattr(owner, field) is external


@pytest.mark.parametrize("field", ["_fsdp_param_group", "_fsdp_wrapped_module"])
def test_fsdp_guard_is_atomic(monkeypatch, field):
    owner = candidate.invariant_attention._InvariantFrontierAttention
    monkeypatch.setattr(owner, "backward", staticmethod(candidate._original_backward))
    model = torch.nn.Sequential(torch.nn.Linear(2, 2))
    setattr(model[0], field, None)
    with pytest.raises(RuntimeError, match="before FSDP"):
        candidate.install_gemma4_cute_swa_backward(model)
    assert owner.backward is candidate._original_backward


@pytest.mark.parametrize("length", [16, 17, 1023, 1024, 1025, 2048, 262144])
def test_eligible_contract_accepts_without_reading_saved_tensors(monkeypatch, length):
    monkeypatch.setattr(candidate, "torch", SimpleNamespace(Tensor=Gradient, bfloat16=torch.bfloat16))
    ctx = Context(sequence_length=length)
    gradient=Gradient();gradient.shape=(1,length,16,256)
    assert candidate._eligible(ctx, gradient)
    assert ctx.unpacks == 0


@pytest.mark.parametrize("field", ["forward", "backward"])
@pytest.mark.parametrize("enabled", [False, True])
def test_preimport_foreign_capture_is_rejected(monkeypatch, field, enabled):
    import importlib.util
    owner = candidate.invariant_attention._InvariantFrontierAttention
    original = getattr(owner, field)
    def foreign(*args):
        raise AssertionError("foreign method must never execute")
    # Even copied names do not establish source ownership.
    foreign.__module__ = original.__module__
    foreign.__qualname__ = original.__qualname__
    monkeypatch.setattr(owner, field, staticmethod(foreign))
    spec = importlib.util.spec_from_file_location(
        candidate.__package__ + ".cute_swa_import_order_probe", candidate.__file__)
    fresh = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(fresh)
    before = (owner.forward, owner.backward)
    with pytest.raises(RuntimeError, match="before import"):
        fresh.validate_gemma4_cute_swa_backward(enabled=enabled)
    with pytest.raises(RuntimeError, match="before import"):
        fresh.install_gemma4_cute_swa_backward()
    assert (owner.forward, owner.backward) == before


@pytest.mark.parametrize("enabled", [False, True])
def test_preflight_is_mutation_free(monkeypatch, enabled):
    owner = candidate.invariant_attention._InvariantFrontierAttention
    monkeypatch.setattr(owner, "backward", staticmethod(candidate._original_backward))
    model = torch.nn.Linear(4, 3)
    state = {k: v.clone() for k, v in model.state_dict().items()}
    methods = (owner.forward, owner.backward)
    candidate.validate_gemma4_cute_swa_backward(model, enabled=enabled)
    assert (owner.forward, owner.backward) == methods
    assert all(torch.equal(v, model.state_dict()[k]) for k, v in state.items())


def test_disabled_selection_rejects_existing_cute_route(monkeypatch):
    owner = candidate.invariant_attention._InvariantFrontierAttention
    monkeypatch.setattr(owner, "backward", staticmethod(candidate._cute_swa_backward))
    with pytest.raises(RuntimeError, match="fresh process"):
        candidate.validate_gemma4_cute_swa_backward(enabled=False)
    assert owner.backward is candidate._cute_swa_backward
    candidate.validate_gemma4_cute_swa_backward(enabled=True)


@pytest.mark.parametrize("enabled", [None, 0, 1, "true"])
def test_selection_requires_actual_bool(enabled):
    with pytest.raises(TypeError, match="must be a bool"):
        candidate.validate_gemma4_cute_swa_backward(enabled=enabled)
