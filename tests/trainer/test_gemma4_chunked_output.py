# Copyright (c) 2026 ByteDance Ltd. and/or its affiliates
# SPDX-License-Identifier: MIT

from types import SimpleNamespace

import pytest
import torch

from invariant_kernel.integrations.transformers.gemma4 import chunked_output as output
from invariant_kernel.integrations.transformers.gemma4 import invariant_logprob


@pytest.mark.parametrize("chunk", [1, 3, 16])
@pytest.mark.parametrize("softcap", [None, 30.0])
def test_scores_and_checkpoint_gradients_preserve_dense_semantics(monkeypatch, chunk, softcap):
    monkeypatch.setattr(invariant_logprob, "_ORIGINAL_LOGPROBS",
        lambda logits, labels, **kwargs: logits.log_softmax(-1).gather(-1, labels[:, None]).squeeze(-1))
    from verl.utils.torch_functional import entropy_from_logits, calculate_sum_pi_squared_from_logits
    torch.manual_seed(171)
    x=torch.randn(2,4,3,requires_grad=True);w=torch.randn(17,3,requires_grad=True)
    indices=torch.tensor([0,1,4,5,6]);labels=torch.tensor([0,16,8,3,15]);temp=torch.tensor([.7,.7,1.2,1.2,1.2])
    req=output.ScoringRequest(indices,labels,temp,True,True,chunk)
    linear=lambda x,w: (x[:,None,:]*w[None,:,:]).sum(-1)
    actual=output.score_hidden_rows(x,w,req,softcap=softcap,linear=linear)
    logits=linear(x.reshape(-1,3),w).index_select(0,indices)
    if softcap is not None:logits=torch.tanh(logits/softcap)*softcap
    logits=logits/temp[:,None]
    expected=dict(log_probs=logits.log_softmax(-1).gather(-1,labels[:,None]).squeeze(-1),
        entropy=entropy_from_logits(logits),sum_pi_squared=calculate_sum_pi_squared_from_logits(logits))
    for key in actual:torch.testing.assert_close(actual[key],expected[key],rtol=1e-6,atol=2e-6)
    actual_grad=torch.autograd.grad(sum(v.sum() for v in actual.values()),(x,w))
    expected_grad=torch.autograd.grad(sum(v.sum() for v in expected.values()),(x,w))
    for a,b in zip(actual_grad,expected_grad):torch.testing.assert_close(a,b,rtol=3e-5,atol=2e-6)
    assert torch.count_nonzero(actual_grad[0].reshape(-1,3)[[2,3,7]])==0


def test_head_hooks_tied_parameter_and_native_fallback(monkeypatch):
    class Body(torch.nn.Module):
        def __init__(self):
            super().__init__();self.embed_tokens=torch.nn.Embedding(17,3)
        def forward(self,inputs_embeds,**kwargs):return SimpleNamespace(last_hidden_state=inputs_embeds)
    class Model(torch.nn.Module):
        def __init__(self):
            super().__init__();self.model=Body();self.lm_head=torch.nn.Linear(3,17,bias=False)
            self.lm_head.weight=self.model.embed_tokens.weight
            self.config=SimpleNamespace(get_text_config=lambda:SimpleNamespace(final_logit_softcapping=30.0))
        def forward(self,inputs_embeds,**kwargs):return self.lm_head(inputs_embeds)
    model=Model();identities={n:id(p) for n,p in model.named_parameters()};x=torch.randn(2,4,3)
    expected=model(inputs_embeds=x).detach();seen=[]
    model.lm_head.register_forward_pre_hook(lambda *args:seen.append(True))
    monkeypatch.setattr(output,"score_hidden_rows",lambda hidden,weight,request,**kwargs:{"log_probs":hidden.sum(-1)})
    output.install_chunked_output(model);output.install_chunked_output(model)
    assert torch.equal(expected,model(inputs_embeds=x))
    assert "gemma4_scores" in model(inputs_embeds=x,_gemma4_scoring=object())
    assert len(seen)==2 and model.lm_head.weight is model.model.embed_tokens.weight
    assert identities=={n:id(p) for n,p in model.named_parameters()}


def test_real_verl_callbacks_preserve_labels_temperatures_and_nested_outputs(monkeypatch):
    from verl.workers.engine.fsdp.transformer_impl import FSDPEngineWithLMHead as Engine
    from invariant_kernel.integrations.verl.gemma4.patches.output import _patch_verl_gemma4_chunked_output
    monkeypatch.setattr(Engine,"prepare_model_inputs",Engine.prepare_model_inputs)
    monkeypatch.setattr(Engine,"prepare_model_outputs",Engine.prepare_model_outputs)
    _patch_verl_gemma4_chunked_output()
    class Micro(dict):batch_size=(2,)
    engine=SimpleNamespace(model_config=SimpleNamespace(hf_config=SimpleNamespace(model_type='gemma4')),use_ulysses_sp=False,pad_to_length=None)
    ids=torch.nested.nested_tensor([torch.tensor([1,2]),torch.tensor([3,4,5])],layout=torch.jagged)
    positions=torch.nested.nested_tensor([torch.arange(2),torch.arange(3)],layout=torch.jagged)
    micro=Micro(input_ids=ids,position_ids=positions,temperature=torch.tensor([.7,1.2]),use_remove_padding=False,calculate_entropy=True)
    inputs,args=Engine.prepare_model_inputs(engine,micro);request=inputs['_gemma4_scoring']
    assert request.indices.tolist()==[0,1,3,4,5]
    assert request.labels.tolist()==[2,3,4,5,1]
    assert request.temperatures.dtype==torch.int32
    assert torch.equal(request.temperatures.view(torch.float32),torch.tensor([.7,.7,1.2,1.2,1.2]))
    scores={'log_probs':torch.arange(5.),'entropy':torch.ones(5)}
    actual=Engine.prepare_model_outputs(engine,{'gemma4_scores':scores},args,micro,None)
    assert actual['log_probs'].offsets().tolist()==[0,2,5]
    assert torch.equal(actual['log_probs'].values(),scores['log_probs'])
    engine._gemma4_chunked_output = False
    inputs,_=Engine.prepare_model_inputs(engine,micro)
    assert '_gemma4_scoring' not in inputs


def test_gemma_root_preserves_fp32_scores_without_changing_decoder_policy(monkeypatch):
    from contextlib import nullcontext
    from torch.distributed.fsdp import MixedPrecisionPolicy
    from verl.utils import fsdp_utils
    from verl.workers.engine.fsdp import transformer_impl
    from invariant_kernel.integrations.verl.gemma4.patches.fsdp import _patch_verl_fsdp2_apply
    monkeypatch.setattr(transformer_impl, 'apply_fsdp2', fsdp_utils.apply_fsdp2)
    monkeypatch.setattr(transformer_impl, 'fsdp2_load_full_state_dict', transformer_impl.fsdp2_load_full_state_dict)
    calls=[]
    monkeypatch.setattr(fsdp_utils, 'fully_shard', lambda module, **kwargs: calls.append((module, kwargs)))
    monkeypatch.setattr(fsdp_utils, 'maybe_patch_fsdp_module', lambda module: nullcontext())
    class Decoder(torch.nn.Linear):pass
    model=torch.nn.Module();model.decoder=Decoder(3,3)
    model.config=SimpleNamespace(tie_word_embeddings=True)
    model._no_split_modules=['Decoder'];model._gemma4_chunked_output_installed=True
    _patch_verl_fsdp2_apply()
    policy=MixedPrecisionPolicy(param_dtype=torch.bfloat16,reduce_dtype=torch.float32,output_dtype=torch.bfloat16,cast_forward_inputs=False)
    transformer_impl.apply_fsdp2(model,{'mp_policy':policy,'reshard_after_forward':True},{})
    assert [module for module,_ in calls]==[model.decoder,model]
    child=calls[0][1]['mp_policy'];root=calls[1][1]['mp_policy']
    assert child.output_dtype is torch.bfloat16 and root.output_dtype is None
    assert child.param_dtype is root.param_dtype is torch.bfloat16
    assert child.reduce_dtype is root.reduce_dtype is torch.float32
    assert child.cast_forward_inputs is root.cast_forward_inputs is False
