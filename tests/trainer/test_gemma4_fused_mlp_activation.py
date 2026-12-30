# Copyright (c) 2026 ByteDance Ltd. and/or its affiliates
# SPDX-License-Identifier: MIT

from functools import partial
from types import SimpleNamespace

import pytest
import torch
import torch.nn.functional as F
from torch.utils.checkpoint import checkpoint

from invariant_kernel.integrations.transformers.gemma4 import fused_mlp_activation as fusion
from invariant_kernel.integrations.transformers.gemma4.invariant_linear import install_gemma4_controlled_dense_mlp


class GELUTanh(torch.nn.Module):
    __module__ = "transformers.activations"

    def __init__(self):
        super().__init__()
        self.act = partial(F.gelu, approximate="tanh")

    def forward(self, x):
        return self.act(x)


class Gemma4TextMLP(torch.nn.Module):
    __module__ = "transformers.models.gemma4.modeling_gemma4"

    def __init__(self):
        super().__init__()
        self.hidden_size = 2816
        self.config = SimpleNamespace(hidden_activation="gelu_pytorch_tanh")
        self.act_fn = GELUTanh()
        self.gate_proj = torch.nn.Linear(2816, 2112, bias=False, device="meta")
        self.up_proj = torch.nn.Linear(2816, 2112, bias=False, device="meta")
        self.down_proj = torch.nn.Linear(2112, 2816, bias=False, device="meta")

    def forward(self, x):
        return self.down_proj(self.act_fn(self.gate_proj(x)) * self.up_proj(x))


def model():
    root = torch.nn.Module()
    root.mlp = Gemma4TextMLP()
    return root


def test_installation_is_atomic_preserves_parameter_state_and_cpu_fallback(monkeypatch):
    root = model()
    root.other = model()
    with pytest.raises(RuntimeError, match="controlled"):
        fusion.install_gemma4_fused_mlp_activation(root)
    install_gemma4_controlled_dense_mlp(root)
    original = root.mlp.forward
    root.other.mlp.act_fn.act = torch.sin
    with pytest.raises(RuntimeError):
        fusion.install_gemma4_fused_mlp_activation(root)
    assert root.mlp.forward == original
    root.other.mlp.act_fn.act = partial(F.gelu, approximate="tanh")
    before, keys = dict(root.named_parameters()), tuple(root.state_dict())
    assert fusion.install_gemma4_fused_mlp_activation(root) == {"installed": 2, "already_installed": 0}
    assert fusion.install_gemma4_fused_mlp_activation(root) == {"installed": 0, "already_installed": 2}
    assert all(before[name] is value for name, value in root.named_parameters())
    assert keys == tuple(root.state_dict())
    marker = object()
    monkeypatch.setattr(root.mlp, "_gemma4_before_fused_activation", lambda x: marker)
    assert root.mlp(torch.empty(0, 2816)) is marker
    assert not hasattr(root.mlp, "_gemma4_before_mlp_remat")


def test_projection_and_mlp_hooks_remain_supported_but_activation_hooks_fall_back():
    root = model()
    install_gemma4_controlled_dense_mlp(root)
    handles = [root.mlp.register_forward_pre_hook(lambda *args: None),
               root.mlp.gate_proj.register_forward_pre_hook(lambda *args: None)]
    try:
        assert fusion._supported_module(root.mlp)
        fusion.install_gemma4_fused_mlp_activation(root)
        activation_hook = root.mlp.act_fn.register_forward_hook(lambda *args: None)
        try:
            assert not fusion._supported_module(root.mlp)
        finally:
            activation_hook.remove()
        assert fusion._supported_module(root.mlp)
    finally:
        for handle in handles:
            handle.remove()


@pytest.mark.parametrize("needs", [(True, True), (True, False), (False, True)])
def test_gated_gelu_cpu_fallback_checkpoint_retained_graph_and_empty(needs):
    from invariant_kernel.kernels.gemma4.gated_gelu import gemma4_gated_gelu
    torch.manual_seed(13)
    for rows in (0, 1, 17):
        gate = torch.randn(rows, 7, dtype=torch.float64, requires_grad=needs[0])
        up = torch.randn(rows, 7, dtype=torch.float64, requires_grad=needs[1])
        operands = tuple(x for x in (gate, up) if x.requires_grad)
        original = (gate.detach().clone(), up.detach().clone())
        expected = F.gelu(gate, approximate="tanh") * up
        grad = torch.randn_like(expected)
        refs = torch.autograd.grad(expected, operands, grad)
        for reentrant in (False, True):
            for tensor in operands:
                tensor.grad = None
            actual = checkpoint(gemma4_gated_gelu, gate, up, use_reentrant=reentrant)
            assert torch.equal(actual, expected)
            actual.backward(grad, retain_graph=True)
            for tensor, reference in zip(operands, refs):
                torch.testing.assert_close(tensor.grad, reference, atol=0, rtol=0)
            for tensor in operands:
                tensor.grad = None
            actual.backward(grad)
            for tensor, reference in zip(operands, refs):
                torch.testing.assert_close(tensor.grad, reference, atol=0, rtol=0)
        assert torch.equal(gate, original[0]) and torch.equal(up, original[1])


@pytest.mark.skipif(not torch.cuda.is_available(), reason="requires assigned B200")
@pytest.mark.parametrize("needs", [(True, True), (True, False), (False, True)])
def test_gpu_gated_gelu_tail_layout_frozen_gradient_and_negative_control(needs):
    if torch.cuda.get_device_capability() not in ((10, 0), (10, 3)):
        pytest.skip("requires B200")
    from invariant_kernel.kernels.gemma4.gated_gelu import gemma4_gated_gelu

    torch.manual_seed(31)
    for length in (0, 1, 31, 1023, 1024, 1025, 2112, 2113):
        gate = torch.randn(length, device="cuda", dtype=torch.bfloat16).requires_grad_(needs[0])
        up = torch.randn(length, device="cuda", dtype=torch.bfloat16).requires_grad_(needs[1])
        original = (gate.clone(), up.clone())
        grad = (torch.randn_like(gate) * .1).contiguous()
        grad_original = grad.clone()
        expected = F.gelu(gate, approximate="tanh") * up
        actual = gemma4_gated_gelu(gate, up)
        assert torch.equal(actual.view(torch.uint8), expected.view(torch.uint8))
        operands = tuple(value for value in (gate, up) if value.requires_grad)
        refs = torch.autograd.grad(expected, operands, grad)
        for retain in (True, False):
            found = torch.autograd.grad(actual, operands, grad, retain_graph=retain)
            for a, b in zip(found, refs):
                assert a.dtype == b.dtype and a.shape == b.shape
                assert torch.isfinite(a).all() and torch.isfinite(b).all()
                if a.numel():
                    assert (a.float()-b.float()).abs().mean() <= 1e-4
                    if torch.count_nonzero(a) and torch.count_nonzero(b):
                        assert F.cosine_similarity(a.double(), b.double(), dim=0, eps=0) >= .99999
                    else:
                        assert torch.equal(a, b)
        assert torch.equal(gate, original[0]) and torch.equal(up, original[1])
        assert torch.equal(grad, grad_original)
    # Saturation, zero gradients and the materialized BF16 activation boundary.
    gate = torch.linspace(-8, 8, 4097, device="cuda", dtype=torch.bfloat16).requires_grad_()
    up = torch.linspace(-2, 2, 4097, device="cuda", dtype=torch.bfloat16).requires_grad_()
    expected = F.gelu(gate, approximate="tanh") * up
    actual = gemma4_gated_gelu(gate, up)
    assert torch.equal(actual.view(torch.uint8), expected.view(torch.uint8))
    wrong = (F.gelu(gate.float(), approximate="tanh") * up.float()).to(gate.dtype)
    assert not torch.equal(wrong.view(torch.uint8), expected.view(torch.uint8))
    zeros = torch.autograd.grad(actual, (gate, up), torch.zeros_like(actual))
    assert all(not torch.count_nonzero(value) for value in zeros)
    # Unsupported strides retain native semantics and still produce all grads.
    sliced_gate, sliced_up = gate[::2], up[::2]
    fallback = gemma4_gated_gelu(sliced_gate, sliced_up)
    torch.testing.assert_close(fallback, F.gelu(sliced_gate, approximate="tanh") * sliced_up, atol=0, rtol=0)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="requires assigned B200")
def test_real_hf_gelu_fusion_projection_hooks_checkpoint_and_state_roundtrip():
    if torch.cuda.get_device_capability() not in ((10, 0), (10, 3)):
        pytest.skip("requires B200")
    pytest.importorskip("deep_gemm")
    from transformers.models.gemma4.modeling_gemma4 import Gemma4TextMLP as HFMLP
    from transformers.models.gemma4.configuration_gemma4 import Gemma4TextConfig

    torch.manual_seed(19)
    root = torch.nn.Module()
    config = Gemma4TextConfig(hidden_size=2816, intermediate_size=2112,
                             hidden_activation="gelu_pytorch_tanh", use_double_wide_mlp=False)
    root.mlp = HFMLP(config, 0).to(device="cuda", dtype=torch.bfloat16)
    install_gemma4_controlled_dense_mlp(root)
    x = torch.randn(2, 17, 2816, device="cuda", dtype=torch.bfloat16, requires_grad=True)
    dy = torch.randn_like(x)
    operands = (x, *root.parameters())
    expected = root.mlp(x)
    refs = torch.autograd.grad(expected, operands, dy)
    before = dict(root.named_parameters())
    state = {key: value.clone() for key, value in root.state_dict().items()}
    fusion.install_gemma4_fused_mlp_activation(root)
    assert fusion._supported_module(root.mlp)
    calls = []
    handles = [module.register_forward_pre_hook(lambda _m, _a, name=name: calls.append(name))
               for name, module in (("gate", root.mlp.gate_proj), ("up", root.mlp.up_proj),
                                    ("down", root.mlp.down_proj))]
    try:
        for reentrant in (None, False, True):
            calls.clear()
            for value in operands:
                value.grad = None
            out = root.mlp(x) if reentrant is None else checkpoint(root.mlp, x, use_reentrant=reentrant)
            assert torch.equal(out.view(torch.uint8), expected.view(torch.uint8))
            out.backward(dy)
            for value, reference in zip(operands, refs):
                a, b = value.grad.float().flatten(), reference.float().flatten()
                assert torch.isfinite(a).all() and torch.isfinite(b).all()
                assert (a-b).abs().mean() <= 1e-4
                assert F.cosine_similarity(a, b, dim=0) >= .99999
            assert calls[:3] == ["gate", "up", "down"]
        root.load_state_dict(state)
        assert all(before[name] is value for name, value in root.named_parameters())
        assert all(torch.equal(state[name], value) for name, value in root.state_dict().items())
    finally:
        for handle in handles:
            handle.remove()
