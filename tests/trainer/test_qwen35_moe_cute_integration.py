# Copyright (c) 2026 ByteDance Ltd. and/or its affiliates
# SPDX-License-Identifier: MIT

from pathlib import Path
from types import SimpleNamespace
import ast
import inspect

import pytest
import torch

from invariant_kernel.integrations.transformers.moe_backward import (
    dispatch_qwen_moe_vjp,
    fixed_route_reference,
)

ROOT = Path(__file__).resolve().parents[2]


def fixture(dtype=torch.bfloat16):
    torch.manual_seed(192)
    shapes = [(2, 8), (3, 8), (3, 16, 8), (3, 8, 8),
              (8, 8), (8, 8), (8, 8), (1, 8)]
    values = [(torch.randn(s) * .2).to(dtype).requires_grad_() for s in shapes]
    values[0] = values[0].detach().bfloat16().requires_grad_()
    ids = torch.tensor([[2, 0], [1, 2]], dtype=torch.int32)
    weights = torch.tensor([[.3, .7], [.8, .2]])
    return values, weights, ids


def test_vjp_frozen_input_and_some_parameters():
    pytest.importorskip('transformers')
    values, weights, ids = fixture()
    needs = [False, True, False, True, False, True, False, True]
    got = dispatch_qwen_moe_vjp(values, needs, torch.ones_like(values[0]), ids)
    assert [g is not None for g in got] == needs


def test_autograd_saves_actual_routes_not_mutable_module_state(monkeypatch):
    pytest.importorskip('transformers')
    from invariant_kernel.integrations.transformers.qwen3_5 import modeling
    from invariant_kernel.integrations.transformers.qwen3_5.modeling import _CompleteMoE
    values, weights, ids = fixture()
    observed = []

    def forward(x, router, *parameters, max_tokens):
        observed.append((weights.clone(), ids.clone()))
        return (fixed_route_reference(x, *parameters, weights, ids),
                torch.zeros((2, 3)), weights, ids)

    monkeypatch.setattr(modeling, "_complete_moe_forward", forward)
    module = SimpleNamespace(_qwen35_moe_max_tokens=2)
    output = _CompleteMoE.apply(*values, module)
    module._qwen35_last_route = (None, torch.ones_like(weights), torch.zeros_like(ids))
    output.sum().backward()
    assert len(observed) == 1
    assert all(v.grad is not None and torch.isfinite(v.grad).all() for v in values)
    assert "original_forward" not in inspect.getsource(_CompleteMoE)


def test_one_common_compute_core_and_no_weight_transform_in_frontends():
    source = (ROOT / "src/invariant_kernel/kernels/qwen35/moe_cute.py").read_text()
    assert "sm100_swiglu_moe_forward(" in source
    assert "@triton.jit" not in source
    assert "bf16_mega_moe" not in source
    assert "interleave" not in source
    rollout = (ROOT / "src/invariant_kernel/integrations/vllm/qwen3_5/modeling.py").read_text()
    assert "experts.gate_up_proj.copy_" not in rollout
    assert "_mega_shared_gate_up_weight" not in rollout
    assert "qwen35_prepare_cute_runtime" in rollout
    assert "mark_weights_updated" in rollout
    ops = (ROOT / "src/invariant_kernel/integrations/vllm/qwen3_5/operators.py").read_text()
    assert "shared_gate_weight" in ops and "shared_up_weight" in ops
    assert "transformed_" not in ops


def test_runtime_reserves_one_backing_tensor():
    from invariant_kernel.kernels.qwen35.moe_cute import Qwen35CuteRuntime
    runtime = object.__new__(Qwen35CuteRuntime)
    runtime.storage = torch.empty(100, 512)
    assert runtime.activation(20).data_ptr() == runtime.storage.data_ptr()
    assert runtime.activation(65).data_ptr() == runtime.storage.data_ptr()
    with pytest.raises(ValueError, match="capacity"):
        runtime.activation(101)


def test_rollout_custom_op_body_and_fake_have_same_canonical_abi(monkeypatch):
    from invariant_kernel.kernels.qwen35 import moe as qwen35_moe
    path = ROOT / "src/invariant_kernel/integrations/vllm/qwen3_5/operators.py"
    tree = ast.parse(path.read_text())
    names = {"qwen35_invariant_complete_moe_impl", "qwen35_invariant_complete_moe_fake"}
    namespace = {"torch": torch}
    for node in tree.body:
        if isinstance(node, ast.FunctionDef) and node.name in names:
            exec(compile(ast.Module(body=[node], type_ignores=[]), str(path), "exec"), namespace)
    real = namespace["qwen35_invariant_complete_moe_impl"]
    fake = namespace["qwen35_invariant_complete_moe_fake"]
    assert inspect.signature(real) == inspect.signature(fake)
    params = [torch.randn(2, 3) for _ in range(8)]
    observed = []

    def kernel(*args, max_tokens, shared_expert_stream):
        assert shared_expert_stream is None  # CPU frontend contract fixture
        observed.append((args, max_tokens))
        return args[0], None, None, None

    monkeypatch.setattr(qwen35_moe, "qwen35_complete_moe_forward", kernel)
    assert real(*params, 65) is params[0]
    assert all(a is b for a, b in zip(observed[0][0], params, strict=True))
    assert observed[0][1] == 65
    assert fake(*params, 65).shape == params[0].shape


def test_rollout_refresh_changes_only_router_cache():
    path = ROOT / "src/invariant_kernel/integrations/vllm/qwen3_5/modeling.py"
    tree = ast.parse(path.read_text())
    cls = next(n for n in tree.body if isinstance(n, ast.ClassDef) and n.name == "_InvariantMoE")
    namespace = {"torch": torch}
    for node in cls.body:
        if isinstance(node, ast.FunctionDef) and node.name in {"refresh_runtime_buffers", "mark_weights_updated"}:
            exec(compile(ast.Module(body=[node], type_ignores=[]), str(path), "exec"), namespace)
    expert = torch.randn(3, 4)
    before = expert.clone()
    owner = SimpleNamespace(gate=SimpleNamespace(weight=torch.randn(3, 4).bfloat16()),
                            _router_weight_fp32=torch.empty(3, 4),
                            experts=SimpleNamespace(gate_up_proj=expert), _moe_runtime_ready=False)
    namespace["refresh_runtime_buffers"](owner)
    assert owner._moe_runtime_ready
    assert torch.equal(expert, before)
    assert "_router_weight_fp32" not in inspect.getsource(namespace["refresh_runtime_buffers"])
    namespace["mark_weights_updated"](owner)
    assert not owner._moe_runtime_ready
