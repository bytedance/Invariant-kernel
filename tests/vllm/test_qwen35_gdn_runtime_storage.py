# Copyright (c) 2026 ByteDance Ltd. and/or its affiliates
# SPDX-License-Identifier: MIT

"""Derived GDN storage follows Module moves but is not sleep/checkpoint state."""
import pytest
import torch

pytest.importorskip("vllm")

from invariant_kernel.integrations.vllm.qwen3_5.modeling import _InvariantGDN


def test_derived_projection_move_and_republication():
    layer = _InvariantGDN.__new__(_InvariantGDN)
    torch.nn.Module.__init__(layer)
    names = ("in_proj_qkv", "in_proj_z", "in_proj_b", "in_proj_a")
    for index, name in enumerate(names):
        projection = torch.nn.Linear(3, index + 1, bias=False)
        setattr(layer, name, projection)
    layer._in_proj_qkvzba_weight = torch.empty(10, 3)
    layer.refresh_runtime_buffers()
    assert not dict(layer.named_buffers())
    assert set(layer.state_dict()) == {name + ".weight" for name in names}
    layer.to(dtype=torch.float64)
    assert layer._in_proj_qkvzba_weight.dtype == torch.float64
    address = layer._in_proj_qkvzba_weight.data_ptr()
    with torch.no_grad():
        layer.in_proj_b.weight.add_(1)
        layer._in_proj_qkvzba_weight.fill_(float("nan"))
    layer.refresh_runtime_buffers()
    assert layer._in_proj_qkvzba_weight.data_ptr() == address
    expected = torch.cat([getattr(layer, name).weight for name in names])
    assert torch.equal(layer._in_proj_qkvzba_weight, expected)
