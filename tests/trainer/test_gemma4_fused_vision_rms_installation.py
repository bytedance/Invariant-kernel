# Copyright (c) 2026 ByteDance Ltd. and/or its affiliates
# SPDX-License-Identifier: MIT
"""CPU installation/lifecycle smoke; numerical admission requires GPU evidence."""
import importlib.util
from pathlib import Path
from types import MethodType

import pytest
import torch
from transformers.models.gemma4.modeling_gemma4 import Gemma4RMSNorm
from invariant_kernel.integrations.transformers.gemma4.invariant_vision import _vllm_vision_rms_norm_forward

PATH=Path(__file__).resolve().parents[2]/"src/invariant_kernel/integrations/transformers/gemma4/gemma4_vision_rms.py"
spec=importlib.util.spec_from_file_location("isolated_vision_rms_adapter",PATH)
adapter=importlib.util.module_from_spec(spec);spec.loader.exec_module(adapter)


def fixture(target="hf"):
    core=torch.nn.Module();core.vision_tower=torch.nn.Module();core.vision_tower.encoder=torch.nn.Module()
    layers=core.vision_tower.encoder.layers=torch.nn.ModuleList()
    for _ in range(27):
        layer=torch.nn.Module();layer.self_attn=torch.nn.Module()
        for suffix in ("input_layernorm","post_attention_layernorm","pre_feedforward_layernorm","post_feedforward_layernorm"):
            setattr(layer,suffix,Gemma4RMSNorm(1152))
        for suffix in ("q_norm","k_norm","v_norm"):
            setattr(layer.self_attn,suffix,Gemma4RMSNorm(72,with_scale=suffix!="v_norm"))
        layers.append(layer)
    core.embed_vision=Gemma4RMSNorm(1152,with_scale=False)
    core.embed_vision.projector=torch.nn.Linear(1152,8)
    if target=="hf":
        core.vision_tower.requires_grad_(False)
        for module in core.vision_tower.modules():
            if type(module) is Gemma4RMSNorm:
                module.forward=MethodType(_vllm_vision_rms_norm_forward,module)
                module._gemma4_vllm_vision_rms_norm_installed=True
    return core


def state(model):
    return ({n:id(p) for n,p in model.named_parameters()},
            {n:p.requires_grad for n,p in model.named_parameters()},
            {n:t.detach().clone() for n,t in model.state_dict().items()},
            {n:tuple(m._forward_hooks) for n,m in model.named_modules()})


def assert_state(before,model):
    after=state(model)
    assert before[:2]==after[:2] and before[3]==after[3]
    assert before[2].keys()==after[2].keys()
    assert all(torch.equal(value,after[2][name]) for name,value in before[2].items())


@pytest.mark.parametrize("target",["hf","vllm"])
def test_install_repeat_preserves_parameters_keys_flags_hooks_and_projector(monkeypatch,target):
    core=fixture(target);norm=core.vision_tower.encoder.layers[0].input_layernorm
    events=[];handle=norm.register_forward_hook(lambda *_:events.append(True));before=state(core)
    projector=core.embed_vision.forward
    monkeypatch.setattr(adapter,"_vllm_invariant_enabled",lambda:True)
    from invariant_kernel.kernels.gemma4.vision import rms_fused as kernel
    monkeypatch.setattr(kernel,"gemma4_vision_rms_fused",lambda x,w,eps:x+1)
    install=adapter.install_gemma4_frozen_hf_vision_rms if target=="hf" else adapter.install_gemma4_inference_vllm_vision_rms
    assert install(core)==dict(target_norms=189,installed_norms=189,already_installed_norms=0)
    assert install(core)==dict(target_norms=189,installed_norms=0,already_installed_norms=189)
    if target=="hf":
        assert torch.is_grad_enabled()
        assert torch.equal(norm(torch.zeros(1,1152)),torch.ones(1,1152))
    else:
        with torch.no_grad():assert torch.equal(norm(torch.zeros(1,1152)),torch.ones(1,1152))
    assert events==[True] and core.embed_vision.forward==projector
    assert_state(before,core);handle.remove()


@pytest.mark.parametrize("kind",["missing","extra","width","scale","eps","provider","marker","trainable","fsdp","projector_identity","target_tag"])
def test_hf_preflight_fails_atomically(kind):
    core=fixture();norm=core.vision_tower.encoder.layers[-1].input_layernorm
    if kind=="missing":del core.vision_tower.encoder.layers[-1].input_layernorm
    elif kind=="extra":core.vision_tower.unqualified_norm=Gemma4RMSNorm(72)
    elif kind=="width":norm.weight=torch.nn.Parameter(torch.ones(72),requires_grad=False)
    elif kind=="scale":norm.with_scale=False
    elif kind=="eps":norm.eps=1e-5
    elif kind=="provider":norm.forward=MethodType(lambda self,x:x,norm)
    elif kind=="marker":norm._gemma4_vllm_vision_rms_norm_installed=False
    elif kind=="trainable":norm.weight.requires_grad_(True)
    elif kind=="fsdp":core._fsdp_param_group=object()
    elif kind=="projector_identity":norm._gemma4_vllm_identity_weight=torch.ones(1152)
    elif kind=="target_tag":norm.forward=MethodType(adapter._fused_hf_forward,norm)
    before={name:module.forward for name,module in core.vision_tower.named_modules()}
    with pytest.raises(RuntimeError):adapter.install_gemma4_frozen_hf_vision_rms(core)
    assert before=={name:module.forward for name,module in core.vision_tower.named_modules()}


def test_vllm_requires_invariant_provider_and_native_method(monkeypatch):
    core=fixture("vllm");monkeypatch.setattr(adapter,"_vllm_invariant_enabled",lambda:False)
    with pytest.raises(RuntimeError,match="active invariant mean"):adapter.install_gemma4_inference_vllm_vision_rms(core)
    monkeypatch.setattr(adapter,"_vllm_invariant_enabled",lambda:True)
    norm=core.vision_tower.encoder.layers[0].input_layernorm
    norm._norm=MethodType(lambda self,x:x,norm)
    with pytest.raises(RuntimeError,match="arithmetic differs"):adapter.install_gemma4_inference_vllm_vision_rms(core)


def test_vllm_grad_enabled_fails_even_without_tensor_dependencies(monkeypatch):
    core=fixture("vllm");monkeypatch.setattr(adapter,"_vllm_invariant_enabled",lambda:True)
    adapter.install_gemma4_inference_vllm_vision_rms(core)
    with pytest.raises(RuntimeError,match="inference/no-grad only"):
        core.vision_tower.encoder.layers[0].input_layernorm(torch.zeros(1,1152))


def test_hf_unfreeze_fails_after_install():
    core=fixture();adapter.install_gemma4_frozen_hf_vision_rms(core)
    norm=core.vision_tower.encoder.layers[0].input_layernorm;norm.weight.requires_grad_(True)
    with torch.no_grad(),pytest.raises(RuntimeError,match="frozen HF tower scales"):
        norm(torch.zeros(1,1152))


def test_hf_actual_dependency_reaches_kernel_guard(monkeypatch):
    core=fixture();adapter.install_gemma4_frozen_hf_vision_rms(core)
    from invariant_kernel.kernels.gemma4.vision import rms_fused as kernel
    def guarded(x,w,eps):
        if torch.is_grad_enabled() and x.requires_grad:raise ValueError("forward-only")
        return x
    monkeypatch.setattr(kernel,"gemma4_vision_rms_fused",guarded)
    with pytest.raises(ValueError,match="forward-only"):
        core.vision_tower.encoder.layers[0].self_attn.v_norm(torch.zeros(1,72,requires_grad=True))
