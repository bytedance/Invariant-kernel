# Copyright (c) 2026 ByteDance Ltd. and/or its affiliates
# SPDX-License-Identifier: MIT

"""Actual VeRL exporter / CPU DTensor regressions, not CUDA lifecycle gates."""
from types import SimpleNamespace

import pytest
import torch
import torch.distributed as dist
from torch.distributed.device_mesh import init_device_mesh
from torch.distributed.tensor import DTensor, Replicate, distribute_tensor

from invariant_kernel.integrations.verl.qwen3_5.patches.publication import (
    _patch_verl_qwen35_parameter_export,
)


@pytest.fixture
def runtime(tmp_path, monkeypatch):
    upstream = pytest.importorskip("verl.workers.engine.fsdp.transformer_impl")

    dist.init_process_group("gloo", init_method=f"file://{tmp_path}/pg", rank=0, world_size=1)
    mesh = init_device_mesh("cpu", (1,))
    monkeypatch.setattr(upstream, "fsdp_version", lambda _: 2)
    monkeypatch.setattr(upstream, "get_device_id", lambda: "cpu")
    monkeypatch.setattr(upstream, "log_gpu_memory_usage", lambda *a, **k: None)
    # Save/restore the class attribute even when installation replaces it.
    monkeypatch.setattr(upstream.FSDPEngine, "get_per_tensor_param",
                        upstream.FSDPEngine.get_per_tensor_param)
    try:
        yield upstream, mesh
    finally:
        dist.destroy_process_group()


def make_engine(mesh, upstream, count=30, dtype=torch.float32):
    from types import MethodType

    module = torch.nn.Module()
    module.config = SimpleNamespace(tie_word_embeddings=False)
    module._qwen35_native_fsdp_precision = True
    module.layers = torch.nn.ModuleList()
    for i in range(count):
        layer = torch.nn.Module()
        layer.A_log = torch.nn.Parameter(distribute_tensor(
            torch.full((32,), 1 + 2**-18 * (i + 1), dtype=dtype), mesh, [Replicate()]))
        module.layers.append(layer)
    module.weight = torch.nn.Parameter(distribute_tensor(
        torch.full((32,), 1 + 2**-18), mesh, [Replicate()]))
    eng = SimpleNamespace(
        module=module,
        model_config=SimpleNamespace(lora={}, hf_config=SimpleNamespace(model_type="qwen3_5_moe")),
        _uses_fsdp2_cpu_offload_policy=False,
        _is_offload_param=False,
        _qat_enabled=False,
        _rollout_weight_quantizer=None,
    )
    eng._get_per_tensor_param = MethodType(upstream.FSDPEngine._get_per_tensor_param, eng)
    return eng


def test_actual_exporter_preserves_only_a_log_and_leaves_state_native(runtime):
    upstream, mesh = runtime
    engine = make_engine(mesh, upstream)
    expected = {n: p.full_tensor().clone() for n, p in engine.module.state_dict().items()}
    ids = [id(p) for p in engine.module.parameters()]
    original_stream, _ = upstream.FSDPEngine.get_per_tensor_param(engine)
    original_values = dict(original_stream)
    _patch_verl_qwen35_parameter_export()
    installed = upstream.FSDPEngine.get_per_tensor_param
    _patch_verl_qwen35_parameter_export()
    assert installed is upstream.FSDPEngine.get_per_tensor_param
    for _ in range(2):
        stream, peft = installed(engine)
        assert not engine.module._state_dict_hooks  # Removed before lazy iteration.
        values = dict(stream)
        assert peft is None and set(values) == set(expected)
        for name, value in values.items():
            if name.endswith(".A_log"):
                assert value.dtype == torch.float32 and not isinstance(value, DTensor)
                assert torch.equal(value.view(torch.uint8), expected[name].view(torch.uint8))
            else:
                assert value.dtype == original_values[name].dtype
                assert torch.equal(value, original_values[name])
        assert ids == [id(p) for p in engine.module.parameters()]
        assert all(isinstance(p, DTensor) for p in engine.module.state_dict().values())


@pytest.mark.parametrize("count,dtype", [(29, torch.float32), (30, torch.bfloat16)])
def test_bad_inventory_fails_and_removes_hook(runtime, count, dtype):
    upstream, mesh = runtime
    engine = make_engine(mesh, upstream, count, dtype)
    _patch_verl_qwen35_parameter_export()
    with pytest.raises(RuntimeError, match="Qwen3.5 export"):
        upstream.FSDPEngine.get_per_tensor_param(engine)
    assert not engine.module._state_dict_hooks


def test_unrelated_model_uses_upstream(runtime):
    upstream, mesh = runtime
    engine = make_engine(mesh, upstream)
    engine.module._qwen35_native_fsdp_precision = False
    expected_stream, _ = upstream.FSDPEngine.get_per_tensor_param(engine)
    expected_values = dict(expected_stream)
    _patch_verl_qwen35_parameter_export()
    stream, _ = upstream.FSDPEngine.get_per_tensor_param(engine)
    values = dict(stream)
    assert set(values) == set(expected_values)
    assert all(
        values[k].dtype == expected_values[k].dtype and torch.equal(values[k], expected_values[k])
        for k in values
    )
    assert not engine.module._state_dict_hooks


@pytest.mark.parametrize("option", ["peft_config", "_qat_enabled"])
def test_unsupported_export_fails_closed(runtime, option):
    upstream, mesh = runtime
    engine = make_engine(mesh, upstream)
    setattr(engine.module if option == "peft_config" else engine, option, True)
    _patch_verl_qwen35_parameter_export()
    with pytest.raises(RuntimeError, match="LoRA or QAT"):
        upstream.FSDPEngine.get_per_tensor_param(engine)
    assert not engine.module._state_dict_hooks
