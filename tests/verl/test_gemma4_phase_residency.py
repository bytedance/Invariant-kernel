# Copyright (c) 2026 ByteDance Ltd. and/or its affiliates
# SPDX-License-Identifier: MIT

"""Native phase handoff avoids redundant copies and preserves publication order."""
import asyncio
from types import SimpleNamespace as NS
import pytest


@pytest.fixture
def worker(monkeypatch):
    from invariant_kernel.integrations.verl.gemma4.patches import performance as p
    from verl.workers.engine.fsdp.transformer_impl import FSDPEngine
    from verl.workers.engine_workers import ActorRolloutRefWorker as W
    from verl.utils import tensordict_utils as tu
    events=[]
    def to(device,**flags):events.append((device,flags))
    engine=NS(to=to,is_param_offload_enabled=True,is_optimizer_offload_enabled=False)
    obj=NS(actor=NS(engine=engine),config=NS(rollout=NS(free_cache_engine=True,checkpoint_engine=NS(backend='naive'))))
    monkeypatch.setattr(p,'_gemma_engine',lambda e:True)
    monkeypatch.setattr(tu,'assign_non_tensor',lambda data,**kw:data.update(kw))
    monkeypatch.setattr(FSDPEngine,'forward_backward_batch',lambda *a,**k:None)
    def old(self,data):events.append(('old',data.copy()));return 'scores'
    def update(self,data):
        events.append(('update',data.copy()))
        if data.get('fail'):raise ValueError('update failed')
        return 'updated'
    async def publish(self,*a,**k):
        events.extend(['weights_wake','publish'])
        engine.to('cpu',model=True,optimizer=False,grad=False)
        events.extend(['empty_cache','kv_wake'])
    monkeypatch.setattr(W,'compute_log_prob',old)
    monkeypatch.setattr(W,'update_actor',update)
    monkeypatch.setattr(W,'update_weights',publish)
    p._patch_verl_gemma4_performance()
    return obj,W,events


def test_off_optimizer_keeps_actor_until_native_publication(worker):
    obj,W,events=worker
    assert W.compute_log_prob(obj,{})=='scores'
    assert obj._gemma4_actor_resident
    assert W.update_actor(obj,{})=='updated'
    asyncio.run(W.update_weights(obj))
    assert [e[0] if isinstance(e,tuple) else e for e in events]==['cuda','old','update','weights_wake','publish','cpu','empty_cache','kv_wake']
    assert events[1][1]['disable_auto_offload'] and events[2][1]['disable_auto_offload']
    assert not obj._gemma4_actor_resident
    assert all(not e[1]['optimizer'] for e in events if isinstance(e,tuple) and e[0] in ['cuda','cpu'])


def test_optimizer_on_preserves_original_behavior(worker):
    obj,W,events=worker;obj.actor.engine.is_optimizer_offload_enabled=True
    W.compute_log_prob(obj,{});W.update_actor(obj,{})
    assert events==[('old',{}),('update',{})]


def test_update_failure_releases_parameter_residency(worker):
    obj,W,events=worker;W.compute_log_prob(obj,{})
    with pytest.raises(ValueError,match='update failed'):W.update_actor(obj,{'fail':True})
    assert events[-1]==('cpu',dict(model=True,optimizer=False,grad=False))
    assert not obj._gemma4_actor_resident


@pytest.fixture
def scoped(monkeypatch):
    """Record which engine invocations enter the frozen vision capture scope."""
    from contextlib import contextmanager
    from invariant_kernel.integrations.transformers.gemma4 import vision_graph
    from invariant_kernel.integrations.verl.gemma4.patches import performance as p
    from verl.workers.engine.fsdp.transformer_impl import FSDPEngine
    calls=[]
    @contextmanager
    def scope(tower):
        calls.append(tower);yield
    monkeypatch.setattr(vision_graph,'vision_graph_scope',scope)
    monkeypatch.setattr(p,'_gemma_engine',lambda e:True)
    monkeypatch.setattr(FSDPEngine,'forward_backward_batch',
                        lambda self,data,loss_function,forward_only=False:('body',forward_only))
    p._patch_verl_gemma4_performance()
    tower=object()
    engine=NS(module=NS(model=NS(vision_tower=tower)))
    return FSDPEngine.forward_backward_batch,engine,tower,calls


@pytest.mark.parametrize('invoke',[
    lambda f,e:f(e,'data','loss',forward_only=True),
    lambda f,e:f(e,'data','loss',True),
])
def test_scoring_runs_inside_vision_capture(scoped,invoke):
    forward_backward,engine,tower,calls=scoped
    assert invoke(forward_backward,engine)==('body',True)
    assert calls==[tower]


@pytest.mark.parametrize('invoke',[
    lambda f,e:f(e,'data','loss',forward_only=False),
    lambda f,e:f(e,'data','loss'),
])
def test_training_keeps_native_vision_execution(scoped,invoke):
    """Backward reshards the frozen groups, so a capture cannot span it."""
    forward_backward,engine,tower,calls=scoped
    assert invoke(forward_backward,engine)==('body',False)
    assert calls==[]


def test_residency_detects_freed_materialization():
    import torch
    from invariant_kernel.integrations.transformers.gemma4.vision_graph import _materialized_residency
    encoder=torch.nn.Linear(4,4)
    encoder.register_buffer('scale',torch.ones(4))
    before=_materialized_residency(encoder)
    assert _materialized_residency(encoder)==before
    encoder.weight.untyped_storage().resize_(0)
    assert _materialized_residency(encoder)!=before
