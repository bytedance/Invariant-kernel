# Copyright (c) 2026 ByteDance Ltd. and/or its affiliates
# SPDX-License-Identifier: MIT

"""Construction-only tests; GPU FSDP2 multi-group lifecycle is tests/verl/test_e2e_tiny_model_lifecycle.py."""
import importlib
from types import SimpleNamespace

import pytest
import torch
from torch.distributed.fsdp import MixedPrecisionPolicy

from invariant_kernel.integrations.verl._common import (
    native_fp32_param_groups,
)


@pytest.mark.parametrize("forward_only,expected", [(False, "fp32"), (True, "bf16")])
def test_storage_default_follows_native_fsdp(forward_only, expected):
    pytest.importorskip("verl.utils.torch_dtypes")
    from invariant_kernel.integrations.verl.qwen3_5.patches.fsdp import _resolve_model_precision

    config = SimpleNamespace(model_dtype=None, forward_only=forward_only, mixed_precision=None)
    _resolve_model_precision(config)
    assert config.model_dtype == expected


@pytest.mark.parametrize("storage", ["bf16", "fp32"])
def test_explicit_storage_keeps_bf16_compute_contract(storage):
    pytest.importorskip("verl.utils.torch_dtypes")
    from invariant_kernel.integrations.verl.qwen3_5.patches.fsdp import _resolve_model_precision

    config = SimpleNamespace(model_dtype=storage, forward_only=False, mixed_precision=None)
    _resolve_model_precision(config)
    assert config.model_dtype == storage
    for policy, message in [({"param_dtype": "fp32"}, "BF16 forward"),
                            ({"reduce_dtype": "bf16"}, "FP32 gradient")]:
        config.mixed_precision = policy
        with pytest.raises(RuntimeError, match=message):
            _resolve_model_precision(config)


def test_factory_loads_fp32_master_values_without_bf16_round_trip(monkeypatch):
    from invariant_kernel.integrations.transformers.qwen3_5 import modeling
    from invariant_kernel.integrations.verl.qwen3_5.patches.fsdp import _Qwen35VeRLModelFactory

    def load(_path, **kwargs):
        assert kwargs["dtype"] is torch.float32
        model = torch.nn.Module()
        model.visual = torch.nn.Linear(2, 2, dtype=kwargs["dtype"])
        model.weight = torch.nn.Parameter(torch.tensor([.020001], dtype=kwargs["dtype"]))
        model.A_log = torch.nn.Parameter(torch.tensor([.123456789]))
        return model

    monkeypatch.setattr(modeling, "load_qwen35_hf_multimodal_forward_model", load)
    model = _Qwen35VeRLModelFactory.from_pretrained(
        "fixture", config=SimpleNamespace(model_type="qwen3_5_moe"), torch_dtype=torch.float32)
    assert all(p.dtype is torch.float32 for p in model.parameters())
    assert all(not p.requires_grad for p in model.visual.parameters())
    assert torch.equal(model.weight, torch.tensor([.020001]))
    assert not torch.equal(model.weight, model.weight.bfloat16().float())
    assert torch.equal(model.A_log, torch.tensor([.123456789]))


@pytest.mark.parametrize("device", ["cpu", "meta"])
def test_fp32_storage_keeps_vision_rotary_buffer_bf16(device):
    from invariant_kernel.integrations.verl.qwen3_5.patches.fsdp import (
        _restore_qwen35_compute_buffers,
    )

    model = torch.nn.Module()
    model.visual = torch.nn.Linear(2, 2, device=device, dtype=torch.bfloat16)
    cache = torch.tensor([.1234567, .987654], device=device, dtype=torch.bfloat16)
    model.visual.register_buffer("_qwen35_vllm_cos_sin_cache", cache, persistent=False)
    model.to(torch.float32)
    _restore_qwen35_compute_buffers(model)
    actual = model.visual._qwen35_vllm_cos_sin_cache
    assert model.visual.weight.dtype is torch.float32
    assert actual.dtype is torch.bfloat16 and actual.device.type == device
    assert "visual._qwen35_vllm_cos_sin_cache" not in model.state_dict()
    if device == "cpu":
        assert torch.equal(actual.view(torch.uint8), cache.view(torch.uint8))


def test_native_groups_keep_identity_precision_and_restore(monkeypatch):
    implementation = importlib.import_module(
        "torch.distributed.fsdp._fully_shard._fully_shard")
    calls = []

    def original(state, params, modules, mesh_info, post_forward_mesh_info,
                 device, shard_placement_fn, mp_policy, offload_policy,
                 reshard_after_forward=True):
        calls.append((params, mp_policy, mesh_info, offload_policy))

    monkeypatch.setattr(implementation, "_init_param_group", original, raising=False)
    a_log = torch.nn.Parameter(torch.ones(32))
    weight = torch.nn.Parameter(torch.ones(32, dtype=torch.bfloat16))
    policy = MixedPrecisionPolicy(param_dtype=torch.bfloat16, reduce_dtype=torch.float32)
    mesh, offload = object(), object()
    with native_fp32_param_groups(iter([a_log])):
        implementation._init_param_group(
            None, [a_log, weight], (), mesh, None, None, None, policy, offload)
    assert implementation._init_param_group is original
    assert calls[0][0][0] is weight and calls[0][1] is policy
    assert calls[1][0][0] is a_log
    assert calls[1][1].param_dtype is None
    assert calls[1][1].reduce_dtype is torch.float32
    assert all(call[2] is mesh and call[3] is offload for call in calls)

    # Even failed construction leaves unrelated FSDP/default users untouched.
    with pytest.raises(ValueError, match="construction failed"):
        with native_fp32_param_groups([a_log]):
            raise ValueError("construction failed")
    assert implementation._init_param_group is original


def test_native_groups_fail_closed_on_rounded_parameter_or_changed_abi(monkeypatch):
    with pytest.raises(ValueError, match="unrounded FP32"):
        with native_fp32_param_groups([torch.nn.Parameter(torch.ones(32).bfloat16())]):
            pass
    implementation = importlib.import_module(
        "torch.distributed.fsdp._fully_shard._fully_shard")
    monkeypatch.setattr(implementation, "_init_param_group", lambda changed_api: None, raising=False)
    with pytest.raises(RuntimeError, match="construction ABI"):
        with native_fp32_param_groups([torch.nn.Parameter(torch.ones(32))]):
            pass


def test_device_only_move_does_not_snapshot_fsdp_storage(monkeypatch):
    from invariant_kernel.integrations.transformers.qwen3_5.modeling import (
        preserve_qwen35_a_log_across_module_to,
    )

    model = torch.nn.Module()
    model.linear_attn = torch.nn.Module()
    model.linear_attn.A_log = torch.nn.Parameter(torch.tensor([.123456789]))
    parameter = model.linear_attn.A_log
    preserve_qwen35_a_log_across_module_to(model)

    def forbidden_clone(*args, **kwargs):
        raise AssertionError("device-only migration must stay native")

    with monkeypatch.context() as m:
        m.setattr(torch.Tensor, "clone", forbidden_clone)
        model.to("cpu")
    assert model.linear_attn.A_log is parameter
    assert parameter.dtype is torch.float32
