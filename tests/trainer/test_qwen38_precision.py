# Copyright (c) 2026 ByteDance Ltd. and/or its affiliates
# SPDX-License-Identifier: MIT

"""Q38 precision policy and frozen CPU table behavior; GPU evidence is separate."""
from types import SimpleNamespace
import pytest
import torch
from _shared.refs import tiny_qwen38_ple_model as tiny_model
from invariant_kernel.integrations.verl.qwen3_8.precision import resolve_storage_dtype, audit_storage
from invariant_kernel.integrations.verl.qwen3_8.fsdp import NG, freeze_parameters, install_cpu_table_lifecycle, published_parameters


@pytest.mark.parametrize('forward_only', [True, False])
def test_native_storage_defaults_fp32(forward_only):
    config = SimpleNamespace(model_dtype=None, forward_only=forward_only)
    assert resolve_storage_dtype(config) is torch.float32
    assert config.model_dtype == 'fp32'


@pytest.mark.parametrize('policy', [{'param_dtype': 'fp32'}, {'reduce_dtype': 'bf16'}])
def test_incompatible_compute_or_reduction_rejected(policy):
    with pytest.raises(RuntimeError):
        resolve_storage_dtype(SimpleNamespace(model_dtype='fp32', mixed_precision=policy))


def test_frozen_table_keeps_fp32_storage_but_returns_bf16_rows():
    model = tiny_model().float()
    freeze_parameters(model)
    table = model.get_parameter(NG)
    with torch.no_grad():
        table.copy_(torch.tensor([[.020001, .1234567], [1., 2.], [3., 4.]]))
    original = table.clone()
    install_cpu_table_lifecycle(model)
    model.to(dtype=torch.bfloat16)
    assert table.dtype is torch.float32 and table.device.type == 'cpu'
    lookup = model.get_submodule(NG.rsplit('.', 1)[0])
    assert torch.equal(lookup(torch.tensor([0, 2])), original[[0, 2]].bfloat16())
    assert torch.equal(table, original)
    assert NG not in model.state_dict()
    model.load_state_dict(model.state_dict())
    assert torch.equal(table, original)


def test_fp32_publication_preserves_existing_bf16_a_log_and_ordinary_boundary():
    model = tiny_model().float()
    layer = model.model.language_model.layers[0]
    layer.A_log = torch.nn.Parameter(torch.tensor([.123456789]))
    freeze_parameters(model)
    audit = audit_storage(model, torch.float32)
    assert audit['cpu_table_dtype'] == 'torch.float32'
    out = dict(published_parameters(model, 'cpu'))
    key = 'model.language_model.layers.0.A_log'
    assert out[key].dtype is torch.bfloat16
    assert torch.equal(out[key], layer.A_log.bfloat16())
    assert out['lm_head.weight'].dtype is torch.bfloat16
    assert all('.ple.' not in name and '.visual.' not in name for name in out)
