# Copyright (c) 2026 ByteDance Ltd. and/or its affiliates
# SPDX-License-Identifier: MIT

"""Dense residual / valid-row mapping and checkpoint ownership regressions."""
from types import SimpleNamespace

import pytest
import torch
from torch.utils.checkpoint import checkpoint

from invariant_kernel.integrations.transformers.gemma4.row_metadata import rows_from_layout, current_rows
from invariant_kernel.integrations.transformers.gemma4.operator_graph import gemma4_training_decoder_layer_forward
from invariant_kernel.integrations.transformers.gemma4.invariant_attention import compute_gemma4_invariant_sequence_layout


def rows(mask):
    mask=torch.tensor(mask)
    return rows_from_layout(compute_gemma4_invariant_sequence_layout(None,mask),mask)


def test_mapping_and_gradient_excludes_padding():
    mapping=rows([[1,1,0,0],[1,1,1,0]])
    assert mapping.indices.tolist()==[0,1,4,5,6]
    x=torch.randn(2,4,3,requires_grad=True)
    gathered=mapping.gather(x)
    assert torch.equal(gathered,torch.cat([x[0,:2],x[1,:3]]))
    actual=mapping.scatter(gathered)
    assert torch.equal(actual.reshape(-1,3)[[0,1,4,5,6]],x.reshape(-1,3)[[0,1,4,5,6]])
    assert torch.count_nonzero(actual.reshape(-1,3)[[2,3,7]])==0
    actual.sum().backward()
    assert torch.equal(x.grad[:,:,0],torch.tensor([[1,1,0,0],[1,1,1,0]]).float())
    assert rows([[1,1],[1,1]]) is None
    with pytest.raises(RuntimeError,match='different dense shape'):mapping.gather(torch.zeros(2,5,3))


@pytest.mark.parametrize('mask',[[[0,1]],[[1,0,1]],[[0,0]]])
def test_bad_masks_fail_closed(mask):
    with pytest.raises(RuntimeError):rows(mask)


class RowLinear(torch.nn.Module):
    def __init__(self):
        super().__init__();self.weight=torch.nn.Parameter(torch.randn(3,3));self.counts=[]
    def forward(self,x):
        self.counts.append(x.numel()//3)
        return (x.unsqueeze(-2)*self.weight).sum(-1)


class Attention(torch.nn.Module):
    def forward(self,hidden_states,**kwargs):
        # Token-local stand-in: this CPU test validates decoder mapping/replay,
        # not GPU attention arithmetic or mask fidelity.
        return hidden_states*.5,None


class Router(torch.nn.Module):
    def __init__(self):super().__init__();self.counts=[]
    def forward(self,x):
        self.counts.append(x.shape[0])
        return None,x.sigmoid(),torch.zeros(x.shape[0],dtype=torch.long)


class Experts(RowLinear):
    def forward(self,x,indices,weights):return super().forward(x)*weights


def layer():
    m=torch.nn.Module()
    for n in ['input_layernorm','post_attention_layernorm','pre_feedforward_layernorm',
              'post_feedforward_layernorm_1','pre_feedforward_layernorm_2',
              'post_feedforward_layernorm_2','post_feedforward_layernorm']:
        setattr(m,n,torch.nn.Identity())
    m.self_attn=Attention();m.mlp=RowLinear();m.router=Router();m.experts=Experts()
    m.enable_moe_block=True;m.hidden_size_per_layer_input=0;m.layer_scalar=torch.nn.Parameter(torch.ones(()))
    return m


def test_two_outstanding_forwards_recompute_own_rows_and_preserve_gradients():
    torch.manual_seed(9);m=layer();identities={n:id(p) for n,p in m.named_parameters()}
    a=rows([[1,1,0,0],[1,1,1,0]]);b=rows([[1,0,0,0],[1,1,0,0]])
    inputs=[torch.randn(2,4,3,requires_grad=True) for _ in range(2)]
    reference=[]
    for x,r in zip(inputs,[a,b]):reference.append(r.gather(gemma4_training_decoder_layer_forward(m,x)))
    expected=torch.autograd.grad(sum(v.sum() for v in reference),[*inputs,*m.parameters()])
    m.mlp.counts.clear();m.router.counts.clear();m.experts.counts.clear()
    actual=[]
    for x,r in zip(inputs,[a,b]):
        actual.append(r.gather(checkpoint(gemma4_training_decoder_layer_forward,m,x,
                                          _gemma4_rows=r,use_reentrant=False)))
    for lhs,rhs in zip(actual,reference):assert torch.equal(lhs,rhs)
    grads=torch.autograd.grad(sum(v.sum() for v in actual),[*inputs,*m.parameters()])
    for lhs,rhs in zip(grads,expected):torch.testing.assert_close(lhs,rhs,rtol=2e-6,atol=2e-6)
    assert set(m.mlp.counts)==set(m.router.counts)==set(m.experts.counts)=={3,5}
    assert current_rows() is None
    assert identities=={n:id(p) for n,p in m.named_parameters()}


def test_fp32_frozen_parameters_preserve_values():
    from invariant_kernel.integrations.verl.gemma4.patches.fsdp import _freeze_gemma4_vision_tower, _validate_fp32_storage
    m=torch.nn.Module();m.vision_tower=torch.nn.Linear(3,3);m.text=torch.nn.Linear(3,3)
    before=m.vision_tower.weight.detach().clone()
    _freeze_gemma4_vision_tower(m,fp32_storage=True);_validate_fp32_storage(m)
    assert not m.vision_tower.weight.requires_grad
    assert torch.equal(before,m.vision_tower.weight)
    assert all(p.dtype is torch.float32 for p in m.parameters())
    m.text.bfloat16()
    with pytest.raises(RuntimeError,match='non-FP32'):_validate_fp32_storage(m)


def test_projection_dispatch_receives_only_valid_rows(monkeypatch):
    from invariant_kernel.integrations.transformers.gemma4 import invariant_linear as linear
    from invariant_kernel.integrations.transformers.gemma4.row_metadata import _ACTIVE_ROWS
    counts=[]
    def reference(x,w):
        counts.append(x.shape[0])
        return (x[:,None,:]*w[None,:,:]).sum(-1)
    monkeypatch.setattr(linear,'_load_shared_linear_api',lambda:(None,reference,None))
    mapping=rows([[1,1,0,0],[1,1,1,0]])
    m=torch.nn.Linear(3,5,bias=False);m._gemma4_allow_reference_linear=True
    x=torch.randn(2,4,3,requires_grad=True)
    token=_ACTIVE_ROWS.set(mapping)
    try:actual=linear._invariant_projection_forward(m,x)
    finally:_ACTIVE_ROWS.reset(token)
    assert counts==[5]
    expected=reference(x.reshape(-1,3),m.weight).reshape(2,4,5)
    assert torch.equal(mapping.gather(actual),mapping.gather(expected))
    mapping.gather(actual).sum().backward()
    assert torch.count_nonzero(x.grad.reshape(-1,3)[[2,3,7]])==0
