# Copyright (c) 2026 ByteDance Ltd. and/or its affiliates
# SPDX-License-Identifier: MIT

"""Engine-independent contracts for the shared complete-MoE adapters."""
from types import SimpleNamespace
from pathlib import Path
import sys

import pytest
import torch

def test_q38_rollout_borrows_current_parameters_and_reduces_once(monkeypatch):
    from invariant_kernel.integrations.vllm.qwen3_8 import moe_complete as module
    recorded = []
    reduced = []
    def op(*args):
        recorded.append(args)
        return args[0].clone()
    def reduce(value):
        reduced.append(value)
        return value+1
    monkeypatch.setattr(module,'qwen38_rollout_moe',op)
    padding = torch.tensor([False, True, False, False, True, True])
    monkeypatch.setitem(sys.modules, 'vllm', SimpleNamespace(
        envs=SimpleNamespace(VLLM_MOE_SKIP_PADDING=True)))
    monkeypatch.setitem(sys.modules, 'vllm.forward_context', SimpleNamespace(
        get_forward_context=lambda: SimpleNamespace(is_padding=padding),
        is_forward_context_available=lambda: True))
    monkeypatch.setitem(sys.modules,'vllm.distributed',SimpleNamespace(tensor_model_parallel_all_reduce=reduce))
    w13,w2,gate,shared,down,scalar = [torch.randn(2,2) for _ in range(6)]
    shared = torch.randn(320,2560)
    block = SimpleNamespace(experts=SimpleNamespace(routed_experts=SimpleNamespace(w13_weight=w13,w2_weight=w2)),
        gate=SimpleNamespace(weight=gate),shared_expert=SimpleNamespace(gate_up_proj=SimpleNamespace(weight=shared),
        down_proj=SimpleNamespace(weight=down)),shared_expert_gate=SimpleNamespace(weight=scalar),
        _canonical_moe_owner=2,_canonical_moe_max_tokens=65)
    x = torch.randn(5,2560)
    assert torch.equal(module._forward(block,x),x+1)
    assert len(reduced)==1
    args = recorded[-1]
    assert args[1] is gate and args[2] is w13 and args[3] is w2
    assert args[4].untyped_storage().data_ptr()==shared.untyped_storage().data_ptr()
    assert args[5].untyped_storage().data_ptr()==shared.untyped_storage().data_ptr()
    assert args[-3:-1]==(2,65)
    assert args[-1] is None
    block.gate.weight = torch.randn_like(gate)
    module._forward(block,x)
    assert recorded[-1][1] is block.gate.weight
    with pytest.raises(RuntimeError,match='sequence-parallel'):
        module._forward(block,x,already_sequence_parallel=True)


def test_q38_rollout_moe_custom_op_forwards_is_padding_zero_copy(monkeypatch):
    from invariant_kernel.integrations.vllm.qwen3_8 import moe_complete as module
    from invariant_kernel.kernels.qwen38 import moe_complete as kernel_mod

    captured = {}

    def fake_local_moe_forward(x, router, w13, w2, gate, up, down, scalar, **kwargs):
        captured["x"] = x
        captured["kwargs"] = kwargs
        return (x.clone(),)

    padding = torch.tensor([False, True, False, False, True, True])
    monkeypatch.setattr(module, "_prepare_native_workspace", lambda _device: None)
    monkeypatch.setattr(kernel_mod, "qwen38_local_moe_forward", fake_local_moe_forward)
    monkeypatch.setitem(
        sys.modules,
        "vllm",
        SimpleNamespace(
            envs=SimpleNamespace(
                VLLM_MOE_SKIP_PADDING=True,
                VLLM_DISABLE_SHARED_EXPERTS_STREAM=True,
                VLLM_SHARED_EXPERTS_STREAM_TOKEN_THRESHOLD=0,
            )
        ),
    )
    monkeypatch.setitem(
        sys.modules,
        "vllm.forward_context",
        SimpleNamespace(
            get_forward_context=lambda: SimpleNamespace(is_padding=padding),
            is_forward_context_available=lambda: True,
        ),
    )
    monkeypatch.setitem(
        sys.modules,
        "vllm.utils.torch_utils",
        SimpleNamespace(aux_stream=lambda: None),
    )

    x = torch.randn(5, 2560, dtype=torch.bfloat16)
    params = [
        torch.randn(s, dtype=torch.bfloat16)
        for s in (
            (512, 2560),
            (128, 1280, 2560),
            (128, 2560, 640),
            (160, 2560),
            (160, 2560),
            (2560, 160),
            (1, 2560),
        )
    ]
    out = module.qwen38_rollout_moe(x, *params, 2, 65, is_padding=None)
    assert torch.equal(out, x)
    forwarded_padding = captured["kwargs"]["is_padding"]
    assert forwarded_padding is not None
    assert torch.equal(forwarded_padding, padding[:5])
    assert forwarded_padding.data_ptr() == padding.data_ptr()
    assert captured["kwargs"]["owner"] == 2
    assert captured["kwargs"]["max_tokens"] == 65


def test_no_torch_linear_or_persistent_tensor_cache_in_forward():
    root = Path(__file__).resolve().parents[2]/'src/invariant_kernel'
    for name in ('kernels/qwen38/moe_complete.py','kernels/qwen35/moe_cute.py'):
        text = (root/name).read_text()
        assert 'F.linear(' not in text and 'functional.linear(' not in text
        assert '_RUNTIMES' not in text
        assert 'sm100_swiglu_moe_forward(' in text


def test_q38_complete_moe_uses_single_pass_512e_ep_tree_and_state_api():
    from invariant_kernel.kernels.qwen38 import moe_complete as q38c

    text = (Path(__file__).resolve().parents[2] / 'src/invariant_kernel/kernels/qwen38/moe_complete.py').read_text()
    assert 'torch.stack(routed)' not in text
    assert 'ep_tree_leaves=' in text
    assert 'ep4_tree' not in text
    assert callable(q38c.qwen38_complete_moe_forward_with_state)
    assert q38c.qwen38_routed_moe_forward is q38c.sm100_swiglu_moe_forward
    assert q38c.qwen38_routed_moe_forward_with_state is q38c.sm100_swiglu_moe_forward_with_state
    assert q38c.qwen38_routed_moe_backward_from_state is q38c.sm100_swiglu_moe_backward_from_state


@pytest.mark.parametrize('family,owner,h,e,i,shared,k',[(35,0,2048,256,512,512,8),
    (38,-1,2560,512,640,640,10),(38,2,2560,128,640,160,10)])
def test_opaque_fake_shape_dtype_contract(family,owner,h,e,i,shared,k):
    from invariant_kernel.integrations.transformers.moe_ops import canonical_qwen_moe
    with torch.device('meta'):
        x=torch.empty(5,h,dtype=torch.bfloat16)
        params=[torch.empty(s,dtype=x.dtype) for s in
                [(256 if family==35 else 512,h),(e,2*i,h),(e,h,i),
                 (shared,h),(shared,h),(h,shared),(1,h)]]
        out=canonical_qwen_moe(x,*params,family,owner,65)
    assert [tuple(t.shape) for t in out]==[(5,h),(5,256 if family==35 else 512),(5,k),(5,k)]
    assert out[1].dtype==(torch.float32 if family==35 else torch.bfloat16)
    assert out[2].dtype==torch.float32 and out[3].dtype==torch.int32


@pytest.mark.parametrize('field,value', [('tensor_parallel_size',3),('enable_expert_parallel',False),
    ('enable_eplb',True),('enable_dbo',True),('use_sequence_parallel_moe',True),
    ('data_parallel_size',2),('expert_placement_strategy','round_robin')])
def test_q38_rollout_rejects_wrong_topology_before_native_allocation(field,value):
    from invariant_kernel.integrations.vllm.qwen3_8 import moe_complete as module
    parallel=SimpleNamespace(tensor_parallel_size=4,enable_expert_parallel=True,data_parallel_size=1,
        enable_eplb=False,enable_dbo=False,use_sequence_parallel_moe=False,expert_placement_strategy='linear')
    setattr(parallel,field,value)
    config=SimpleNamespace(parallel_config=parallel,model_config=SimpleNamespace(hf_text_config=None),quant_config=None)
    with pytest.raises(RuntimeError):
        module._init(SimpleNamespace(),config)


def test_q38_rollout_opaque_fake_has_single_fresh_bf16_output():
    from invariant_kernel.integrations.vllm.qwen3_8.moe_complete import qwen38_rollout_moe
    with torch.device('meta'):
        x=torch.empty(205,2560,dtype=torch.bfloat16)
        params=[torch.empty(s,dtype=x.dtype) for s in
                [(512,2560),(128,1280,2560),(128,2560,640),
                 (160,2560),(160,2560),(2560,160),(1,2560)]]
        out=qwen38_rollout_moe(x,*params,3,512)
    assert out.shape==x.shape and out.dtype==x.dtype and out is not x
    with pytest.raises(ValueError,match='EP owner'):
        qwen38_rollout_moe(x,*params,4,512)
