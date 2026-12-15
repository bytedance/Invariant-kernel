# Copyright (c) 2026 ByteDance Ltd. and/or its affiliates
# SPDX-License-Identifier: MIT

"""Default-backward regression tests; CPU plumbing, not GPU admission."""
import inspect
from types import MethodType, SimpleNamespace

import pytest
import torch
import torch.nn.functional as F

from invariant_kernel.integrations.transformers.moe_backward import default_moe_vjp


@pytest.mark.parametrize('dtype', [torch.bfloat16, torch.float32])
@pytest.mark.parametrize('needs', [[True]*8, [False,True,False,True,False,True,False,True],
                                  [True]+[False]*7, [False]*8])
def test_default_vjp_matches_real_hf_block_and_never_reroutes(dtype, needs, monkeypatch):
    pytest.importorskip('transformers')
    from transformers.models.qwen3_5_moe.configuration_qwen3_5_moe import Qwen3_5MoeTextConfig
    from transformers.models.qwen3_5_moe.modeling_qwen3_5_moe import Qwen3_5MoeSparseMoeBlock
    from transformers.integrations import moe
    from invariant_kernel.integrations.transformers.qwen3_5.modeling import _MOE_PARAMETER_NAMES

    torch.manual_seed(713)
    shapes = [(3,8),(8,8),(8,16,8),(8,8,8),(8,8),(8,8),(8,8),(1,8)]
    values = [(torch.randn(s)*.2).to(dtype) for s in shapes]
    values[0] = values[0].bfloat16()
    values = [v.requires_grad_(n) for v,n in zip(values,needs,strict=True)]
    # Deliberately not the native top-k: backward must retain these IDs.
    ids = torch.tensor([[0,3],[6,4],[0,4]],dtype=torch.int32)
    config = Qwen3_5MoeTextConfig(hidden_size=8,num_experts=8,num_experts_per_tok=2,
                                moe_intermediate_size=8,shared_expert_intermediate_size=8)
    config._experts_implementation = 'grouped_mm'
    with torch.device('meta'):
        model = Qwen3_5MoeSparseMoeBlock(config)

    def fixed_router(self, x):
        logits = F.linear(x,self.weight)
        prob = F.softmax(logits,dtype=torch.float32,dim=-1).gather(1,ids.long())
        return logits,(prob/prob.sum(-1,keepdim=True)).to(logits.dtype),ids

    model.gate.forward = MethodType(fixed_router,model.gate)
    replacements = dict(zip(_MOE_PARAMETER_NAMES,[v.bfloat16() for v in values[1:]],strict=True))
    output = torch.func.functional_call(model,replacements,(values[0].unsqueeze(0),)).squeeze(0)
    upstream = torch.randn_like(output)
    active = [v for v in values if v.requires_grad]
    expected = iter(torch.autograd.grad(output,active,upstream)) if active else iter(())
    expected = [next(expected) if n else None for n in needs]

    calls = []
    native = moe.grouped_mm_experts_forward
    def counted(*args):
        calls.append(args[2].clone())
        return native(*args)
    monkeypatch.setattr(moe,'grouped_mm_experts_forward',counted)
    def forbidden(*args,**kwargs):
        raise AssertionError('backward rerouted through top-k')
    monkeypatch.setattr(torch,'topk',forbidden)
    actual = default_moe_vjp(values,needs,upstream,ids)
    assert len(calls) == int(bool(active))
    if calls:
        assert torch.equal(calls[0],ids)
    for got,want,value,need in zip(actual,expected,values,needs,strict=True):
        if not need:
            assert got is None
        else:
            assert got.dtype == value.dtype and torch.isfinite(got).all()
            torch.testing.assert_close(got,want,rtol=0,atol=0)
    if needs[2]:
        assert torch.count_nonzero(actual[2][7]) == 0


@pytest.mark.parametrize('family', [35,38])
def test_adapter_backward_delegates_to_default_with_invocation_ids(family,monkeypatch):
    from invariant_kernel.integrations.transformers import moe_backward
    if family == 35:
        from invariant_kernel.integrations.transformers.qwen3_5 import modeling
        entry = '_complete_moe_forward'
    else:
        from invariant_kernel.integrations.transformers.qwen3_8 import modeling
        entry = 'qwen38_complete_moe_forward'
    x = torch.zeros((1,2560),dtype=torch.bfloat16,requires_grad=True)
    params = [torch.ones(1,requires_grad=True) for _ in range(7)]
    ids = torch.tensor([[4,2]],dtype=torch.int32)
    def forward(x,*params,max_tokens):
        return x.clone(),torch.zeros(1,8),torch.ones(1,2),ids
    observed = []
    def backward(saved,needs,grad,saved_ids):
        observed.append(saved_ids.clone())
        return tuple(torch.ones_like(v) for v in saved)
    monkeypatch.setattr(modeling,entry,forward)
    monkeypatch.setattr(moe_backward,'default_moe_vjp',backward)
    if family == 38:
        monkeypatch.setattr(modeling,'qwen38_moe_vjp',backward)
    module = SimpleNamespace(_qwen35_moe_max_tokens=1,_qwen38_moe_max_tokens=1)
    output = modeling._CompleteMoE.apply(x,*params,module)
    setattr(module,f'_qwen{family}_last_route',(None,None,torch.zeros_like(ids)))
    output.sum().backward()
    assert torch.equal(observed[0],ids)
    assert all(torch.equal(v.grad,torch.ones_like(v)) for v in [x,*params])
    assert 'saved_route_vjp' not in inspect.getsource(modeling._CompleteMoE)


def test_no_custom_expert_schedule_or_router_derivative_in_backward():
    source = inspect.getsource(default_moe_vjp)
    assert 'grouped_mm_experts_forward(' in source
    assert 'torch.autograd.grad(' in source
    for forbidden in ('for expert', 'torch.where', 'scatter_', 'shared_partitions', 'topk('):
        assert forbidden not in source
