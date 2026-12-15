# Copyright (c) 2026 ByteDance Ltd. and/or its affiliates
# SPDX-License-Identifier: MIT

"""CPU dispatch smoke only; real custom-op/graph coverage lives in the GPU gate."""
import ast
from pathlib import Path
import sys
import types

import pytest
import torch


@pytest.fixture
def dispatch(monkeypatch):
    path = Path(__file__).resolve().parents[2] / "src/invariant_kernel/integrations/vllm/operators.py"
    tree = ast.parse(path.read_text())
    function = next(node for node in tree.body if isinstance(node, ast.FunctionDef)
                    and node.name == "gemma4_invariant_rope_impl")
    namespace = {"torch": torch}
    exec(compile(ast.Module(body=[function], type_ignores=[]), str(path), "exec"), namespace)
    calls = []
    for module_name, function_name, route in (
        ("invariant_kernel.kernels.gemma4.rope.rope", "gemma4_rope_forward", "E"),
        ("invariant_kernel.kernels.gemma4.rope.cached_pair", "gemma4_rope_cached_pair", "coarse"),
    ):
        module = types.ModuleType(module_name)
        def invoke(*args, _route=route):
            calls.append((_route, args))
            return args[:2]
        setattr(module, function_name, invoke)
        monkeypatch.setitem(sys.modules, module_name, module)
    return namespace["gemma4_invariant_rope_impl"], calls


@pytest.mark.parametrize("heads,dim", [((16, 8), 256), ((16, 2), 512)])
@pytest.mark.parametrize("rows,route", [(1, "E"), (32, "E"), (4095, "E"), (4096, "coarse"), (4097, "coarse")])
def test_actual_rows_select_route_independent_of_context(dispatch, heads, dim, rows, route):
    function, calls = dispatch
    for context in (8192, 262144):
        q = torch.empty((rows, heads[0], dim), dtype=torch.bfloat16, device="meta")
        k = torch.empty((rows, heads[1], dim), dtype=torch.bfloat16, device="meta")
        positions = torch.empty(rows, dtype=torch.int64, device="meta")
        cache = torch.empty((context, dim), dtype=torch.bfloat16, device="meta")
        result = function(q, k, positions, cache)
        assert result[0] is q and result[1] is k
        assert calls[-1][0] == route and all(a is b for a, b in zip(calls[-1][1], (q, k, positions, cache)))


def test_other_head_layout_preserves_inherited_validation(dispatch):
    function, calls = dispatch
    q = torch.empty((8192, 16, 256), device="meta")
    k = torch.empty((8192, 2, 256), device="meta")
    function(q, k, torch.empty(8192, device="meta"), torch.empty((262144, 256), device="meta"))
    assert calls[-1][0] == "E"
