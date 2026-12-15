# Copyright (c) 2026 ByteDance Ltd. and/or its affiliates
# SPDX-License-Identifier: MIT
"""CPU controls for checkpoint lifetime and the installed backward dispatch."""
from types import SimpleNamespace

import pytest
import torch
from torch.utils.checkpoint import checkpoint

from invariant_kernel.integrations.transformers.qwen3_8.qsa_config import (
    qsa_training_config, qsa_checkpoint_kwargs,
)
from invariant_kernel.integrations.transformers.qwen3_8.attention import _linear_vjp


def test_qsa_policy_independent_switches():
    assert qsa_training_config() == dict(backward='cute', selective_checkpoint=True, min_sequence=2048)
    assert qsa_training_config({}) == dict(backward='cute', selective_checkpoint=True, min_sequence=2048)
    assert callable(qsa_checkpoint_kwargs(qsa_training_config())['context_fn'])
    unselected = qsa_training_config(selective_checkpoint=False)
    assert unselected == dict(backward='cute', selective_checkpoint=False, min_sequence=2048)
    assert qsa_checkpoint_kwargs(unselected) == {'use_reentrant': False}


@pytest.mark.parametrize('options', [
    {'backward': 'automatic'},
    {'selective_checkpoint': 'true'},
    {'selective_checkpoint': 1},
    {'min_sequence': 0},
    {'min_sequence': -1},
    {'min_sequence': '1.5'},
    {'min_sequence': True},
])
def test_invalid_policy_fails_closed(options):
    with pytest.raises(ValueError):
        qsa_training_config(options)


@pytest.mark.parametrize('needs', [(True, True), (True, False), (False, True)])
def test_direct_projection_backward_has_no_primal_replay(needs):
    torch.manual_seed(38)
    x = torch.randn(2, 3, 7, requires_grad=True)
    w = torch.randn(5, 7, requires_grad=True)
    dy = torch.randn(2, 3, 5)
    expected = torch.autograd.grad(torch.nn.functional.linear(x, w), (x, w), dy)
    def forbidden(*args):
        raise AssertionError('projection primal replayed')
    ctx = SimpleNamespace(saved_tensors=(x.detach(), w.detach()), needs_input_grad=(*needs, False),
                          linear=SimpleNamespace(_qwen38_direct_backward=True), original_forward=forbidden)
    actual = _linear_vjp(ctx, dy)
    for need, a, e in zip(needs, actual, expected):
        if need:
            torch.testing.assert_close(a, e)
        else:
            assert a is None


def test_direct_projection_backward_handles_fp32_master_weight_with_bf16_input():
    torch.manual_seed(39)
    x = torch.randn(2, 3, 7, dtype=torch.bfloat16)
    w = torch.randn(5, 7, dtype=torch.float32)
    dy = torch.randn(2, 3, 5, dtype=torch.bfloat16)
    ctx = SimpleNamespace(
        saved_tensors=(x, w),
        needs_input_grad=(True, True, False),
        linear=SimpleNamespace(_qwen38_direct_backward=True),
        original_forward=lambda *a: None,
    )
    dx, dw, dlinear = _linear_vjp(ctx, dy)
    assert dx.dtype == torch.bfloat16
    assert dw.dtype == torch.float32
    assert dlinear is None


def _checkpoint_fixture(monkeypatch):
    from invariant_kernel.kernels.qwen38.qsa.backward import _forward_lse
    from invariant_kernel.integrations.transformers.qwen3_8.qsa_checkpoint import saved_qsa_core
    calls = []
    def core(q, *args):
        calls.append(tuple(q.shape))
        return q.sin(), q.sum(-1).float()
    monkeypatch.setattr(_forward_lse, 'attention_with_lse', core)
    class Body(torch.autograd.Function):
        @staticmethod
        def forward(ctx, x, sequence):
            metadata = torch.zeros(1, dtype=torch.int32)
            out, lse = saved_qsa_core(x, x, x, metadata, metadata, metadata, metadata, sequence)
            ctx.save_for_backward(out, lse)
            return out.clone()
        @staticmethod
        def backward(ctx, grad):
            out, lse = ctx.saved_tensors
            return grad * out, None  # Synthetic VJP tests cache lifetime, not QSA arithmetic.
    return calls, Body


@pytest.mark.parametrize('sequence,expected_calls', [(2047, 2), (2048, 1), (8192, 1)])
def test_selective_threshold_and_gradient(monkeypatch, sequence, expected_calls):
    from invariant_kernel.integrations.transformers.qwen3_8.qsa_checkpoint import checkpoint_context
    calls, body = _checkpoint_fixture(monkeypatch)
    x = torch.randn(2, 3, 4, requires_grad=True)
    y = checkpoint(lambda z: body.apply(z, sequence), x, use_reentrant=False, context_fn=checkpoint_context)
    torch.testing.assert_close(y, x.sin())
    y.sum().backward()
    torch.testing.assert_close(x.grad, x.detach().sin())
    assert len(calls) == expected_calls


def test_selective_overlapping_graphs_and_mutation(monkeypatch):
    from invariant_kernel.integrations.transformers.qwen3_8.qsa_checkpoint import checkpoint_context
    calls, body = _checkpoint_fixture(monkeypatch)
    x = torch.randn(2, 3, 4, requires_grad=True)
    z = torch.randn_like(x, requires_grad=True)
    a = checkpoint(lambda t: body.apply(t, 2048), x, use_reentrant=False, context_fn=checkpoint_context)
    b = checkpoint(lambda t: body.apply(t, 2048), z, use_reentrant=False, context_fn=checkpoint_context)
    b.sum().backward(); a.sum().backward()
    torch.testing.assert_close(x.grad, x.detach().sin())
    torch.testing.assert_close(z.grad, z.detach().sin())
    assert len(calls) == 2
    contexts = checkpoint_context()
    y = checkpoint(lambda t: body.apply(t, 2048), x, use_reentrant=False, context_fn=lambda: contexts)
    op = torch.ops.invariant_kernel.qwen38_saved_qsa_core.default
    contexts[0].storage[op][0][0].val.add_(1)
    with pytest.raises(RuntimeError, match='has been mutated'):
        y.sum().backward()


def test_composed_rl_defaults_enable_both_optimizations():
    from invariant_kernel.integrations.verl.qwen3_8.rl_contract import REQUIRED_ENV
    assert qsa_training_config(REQUIRED_ENV) == dict(backward='cute', selective_checkpoint=True, min_sequence=2048)


def test_worker_rejects_qsa_policy_drift(monkeypatch):
    from invariant_kernel.integrations.verl.qwen3_8 import rl_contract as c
    from invariant_kernel import runtime_validation
    for key, value in c.REQUIRED_ENV.items():
        monkeypatch.setenv(key, value)
    for key, value in getattr(c, 'QSA_DEFAULT_ENV', {}).items():
        monkeypatch.setenv(key, value)
    monkeypatch.delenv('NCCL_NET', raising=False)
    monkeypatch.delenv('NCCL_IB_DISABLE', raising=False)
    monkeypatch.setattr(c, 'read_bound_json', lambda *a: {'qsa_training': qsa_training_config(selective_checkpoint=False)})
    monkeypatch.setattr(runtime_validation, 'verify_runtime', lambda *a, **kw: {})
    with pytest.raises(RuntimeError, match='QSA policy differs'):
        c.verify_worker_contract('/fixture', contract_path='/fixture/contract.json', contract_sha256='0' * 64)


def test_native_hf_layer_checkpoint_short_bypass_and_gdn_isolation(monkeypatch):
    from functools import partial
    from transformers.modeling_layers import GradientCheckpointingLayer
    from invariant_kernel.integrations.transformers.qwen3_8.qsa_config import enable_qsa_gradient_checkpointing
    from invariant_kernel.integrations.transformers.qwen3_8 import qsa_checkpoint as sac
    calls, body = _checkpoint_fixture(monkeypatch)
    entered=[]
    original=sac.checkpoint_context
    def counted(**kw):
        entered.append(True)
        return original(**kw)
    monkeypatch.setattr(sac,'checkpoint_context',counted)
    class Layer(GradientCheckpointingLayer):
        def __init__(self, qsa):
            super().__init__()
            if qsa:
                self.self_attn=torch.nn.Identity()
                self.self_attn._qwen38_qsa_backward='cute'
        def forward(self, hidden_states):
            return body.apply(hidden_states,hidden_states.shape[1])
    class Model(torch.nn.Module):
        def __init__(self):
            super().__init__(); self.qsa=Layer(True); self.gdn=Layer(False)
        def gradient_checkpointing_enable(self,gradient_checkpointing_kwargs):
            for layer in (self.qsa,self.gdn):
                layer.gradient_checkpointing=True
                layer._gradient_checkpointing_func=partial(checkpoint,**gradient_checkpointing_kwargs)
    model=Model(); enable_qsa_gradient_checkpointing(model, selective_checkpoint=True, min_sequence=4)
    for seq, qsa, keywords in [(3,True,False),(4,True,False),(4,True,True),(4,False,False)]:
        calls.clear(); entered.clear()
        x=torch.randn(1,seq,4,requires_grad=True)
        layer=model.qsa if qsa else model.gdn
        y=layer(hidden_states=x) if keywords else layer(x)
        y.sum().backward()
        assert len(calls)==(1 if qsa and seq>=4 else 2)
        assert bool(entered)==(qsa and seq>=4)
        torch.testing.assert_close(x.grad,x.detach().sin())


def test_selective_checkpoint_ignores_asymmetric_non_qsa_ops_on_recompute(monkeypatch):
    from invariant_kernel.integrations.transformers.qwen3_8.qsa_checkpoint import checkpoint_context
    calls, body = _checkpoint_fixture(monkeypatch)
    x = torch.randn(2, 3, 4, requires_grad=True)
    pass_count = [0]

    def fn(z):
        pass_count[0] += 1
        out = body.apply(z, 2048)
        sizes = [2, 2] if pass_count[0] == 1 else [1, 1, 2]
        return torch.cat(torch.split_with_sizes(out, sizes, dim=-1), dim=-1)

    y = checkpoint(fn, x, use_reentrant=False, context_fn=checkpoint_context)
    torch.testing.assert_close(y, x.sin())
    y.sum().backward()
    torch.testing.assert_close(x.grad, x.detach().sin())
    assert pass_count[0] == 2
    assert len(calls) == 1
