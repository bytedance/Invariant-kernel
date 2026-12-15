# Copyright (c) 2026 ByteDance Ltd. and/or its affiliates
# SPDX-License-Identifier: MIT
"""Frozen tower binding and worker ordering; GPU model gates remain separate."""
from types import MethodType, SimpleNamespace

import pytest
import torch

from _shared.loaders import load_test_module
from invariant_kernel.integrations.transformers.gemma4 import gemma4_vision_rms as adapter
from invariant_kernel.integrations.transformers.gemma4 import direct_rope, fused_swa, invariant_rope, modeling
from invariant_kernel.integrations.verl.gemma4.patches import fsdp

fixture = load_test_module("trainer/test_gemma4_fused_vision_rms_installation.py").fixture


class Gemma4TextExperts(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.num_experts, self.hidden_dim, self.intermediate_dim = 128, 2816, 704
        self.gate_up_proj = torch.nn.Parameter(torch.empty(128, 1408, 2816, device="meta"))
        self.down_proj = torch.nn.Parameter(torch.empty(128, 2816, 704, device="meta"))


class TrainingFixture(modeling.Gemma4SparseSFTMixin, torch.nn.Module):
    def __init__(self):
        super().__init__()
        from transformers.models.gemma4.configuration_gemma4 import Gemma4TextConfig
        from transformers.models.gemma4.modeling_gemma4 import Gemma4RMSNorm, Gemma4TextMLP, Gemma4TextRotaryEmbedding

        self.config = Gemma4TextConfig(
            hidden_size=2816, intermediate_size=2112, num_hidden_layers=30,
            num_attention_heads=16, num_experts=128, top_k_experts=8,
            sliding_window=1024, hidden_size_per_layer_input=0, num_kv_shared_layers=0,
            attention_k_eq_v=True, attention_bias=False, use_double_wide_mlp=False,
            hidden_activation="gelu_pytorch_tanh", final_logit_softcapping=30.0,
            layer_types=["full_attention" if (i + 1) % 6 == 0 else "sliding_attention" for i in range(30)],
        )
        self.model = torch.nn.Module()
        self.model.language_model = language = torch.nn.Module()
        language.layers = torch.nn.ModuleList([torch.nn.Module()])
        language.rotary_emb = Gemma4TextRotaryEmbedding(self.config)
        with torch.device("meta"):
            language.norm = Gemma4RMSNorm(2816)
            language.layers[0].mlp = Gemma4TextMLP(self.config, 0)
            language.embed_tokens = torch.nn.Embedding(262144, 2816)
            self.lm_head = torch.nn.Linear(2816, 262144, bias=False)
        language.layers[0].experts = Gemma4TextExperts()
        self.lm_head.weight = language.embed_tokens.weight
        self._init_sparse_sft_state()

    def set_dummy_vision(self, **kwargs):
        self.dummy_options = kwargs


@pytest.fixture(autouse=True)
def isolate_process_selection(monkeypatch):
    from transformers.models.gemma4 import modeling_gemma4
    from invariant_kernel.integrations.transformers.gemma4 import cute_swa_backward

    monkeypatch.setattr(direct_rope, "_DIRECT_ROPE_SELECTED", False)
    original = invariant_rope._ORIGINAL_APPLY_ROTARY or modeling_gemma4.apply_rotary_pos_emb
    monkeypatch.setattr(invariant_rope, "_ORIGINAL_APPLY_ROTARY", original)
    monkeypatch.setattr(modeling_gemma4, "apply_rotary_pos_emb", original)
    monkeypatch.setattr(
        fused_swa.invariant_attention,
        "_load_shared_attention_api",
        fused_swa._original_shared_attention_api,
    )
    monkeypatch.setattr(
        cute_swa_backward.invariant_attention._InvariantFrontierAttention,
        "forward",
        staticmethod(cute_swa_backward._original_forward),
    )
    monkeypatch.setattr(
        cute_swa_backward.invariant_attention._InvariantFrontierAttention,
        "backward",
        staticmethod(cute_swa_backward._original_backward),
    )
    monkeypatch.setattr(modeling, "patch_gemma4_liger_rms_norm", lambda model: {"liger_available": False})


def test_actual_tower_binding_survives_wrapper_and_preserves_projector():
    core=fixture();model=torch.nn.Module();model.model=core
    old=core.embed_vision.forward
    identities={n:id(p) for n,p in model.named_parameters()}
    adapter.install_gemma4_frozen_hf_vision_rms(model)
    fsdp._validate_gemma4_fused_frozen_vision(model)
    assert fsdp._gemma4_training_optimization_routes(model)['vision_fused']==189
    model._fsdp_param_group=object()
    fsdp._validate_gemma4_fused_frozen_vision(model)
    assert core.embed_vision.forward==old
    assert identities=={n:id(p) for n,p in model.named_parameters()}


@pytest.mark.parametrize('bad',['method','tag','unfreeze','projector'])
def test_changed_actual_binding_fails_without_reinstallation(bad):
    core=fixture();adapter.install_gemma4_frozen_hf_vision_rms(core)
    norm=core.vision_tower.encoder.layers[0].input_layernorm
    if bad=='method':norm.forward=MethodType(lambda self,x:x,norm)
    elif bad=='tag':norm._gemma4_fused_vision_rms_target='vllm'
    elif bad=='unfreeze':norm.weight.requires_grad_(True)
    else:core.embed_vision.forward=MethodType(adapter._fused_hf_forward,core.embed_vision)
    before={n:m.forward for n,m in core.named_modules()}
    with pytest.raises(RuntimeError):fsdp._validate_gemma4_fused_frozen_vision(core)
    assert before=={n:m.forward for n,m in core.named_modules()}


def test_worker_freezes_before_install_and_rechecks_on_repeated_configuration(monkeypatch):
    monkeypatch.setattr(modeling,'Gemma4ForConditionalGenerationWithSparseSFTLoss',TrainingFixture)
    monkeypatch.setattr(modeling,'restore_gemma4_checkpoint_buffers',lambda *a:None)
    model=TrainingFixture();events=[]
    original_prepare=modeling.prepare_gemma4_model_for_training
    def prepare(*a,**kw):
        events.append('prepare');return original_prepare(*a,**kw)
    def freeze(m,**kw):
        assert events==['prepare'];events.append('freeze');return 0,0
    def install(m):
        assert events==['prepare','freeze'];events.append('install')
        return dict(target_norms=189,installed_norms=189,already_installed_norms=0)
    def validate(m):events.append('validate')
    monkeypatch.setattr(modeling,'prepare_gemma4_model_for_training',prepare)
    monkeypatch.setattr(fsdp,'_freeze_gemma4_vision_tower',freeze)
    monkeypatch.setattr(adapter,'install_gemma4_frozen_hf_vision_rms',install)
    monkeypatch.setattr(fsdp,'_validate_gemma4_fused_frozen_vision',validate)
    fsdp._configure_zero_safe_gemma4_module(model,'unused',SimpleNamespace(strategy='fsdp2',freeze_vision_tower=True))
    assert events==['prepare','freeze','install','validate']
    fsdp._configure_zero_safe_gemma4_module(model,'unused',SimpleNamespace(freeze_vision_tower=True))
    assert events==['prepare','freeze','install','validate','validate']
    del model._gemma4_training_optimization_stats['vision_fused']
    with pytest.raises(RuntimeError,match='record is missing'):
        fsdp._configure_zero_safe_gemma4_module(model,'unused',SimpleNamespace(freeze_vision_tower=True))


def test_optimized_worker_rejects_trainable_vision_before_mutation(monkeypatch):
    monkeypatch.setattr(modeling,'Gemma4ForConditionalGenerationWithSparseSFTLoss',TrainingFixture)
    model=TrainingFixture();before=set(vars(model))
    with pytest.raises(RuntimeError,match='freeze_vision_tower=True'):
        fsdp._configure_zero_safe_gemma4_module(model,'unused',SimpleNamespace(freeze_vision_tower=False))
    assert set(vars(model))==before
