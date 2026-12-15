# Copyright (c) 2026 ByteDance Ltd. and/or its affiliates
# SPDX-License-Identifier: MIT
"""CPU causal route contracts for Gemma4FA4PagedAttention."""
import pytest
import torch

import invariant_kernel.integrations.vllm.backends.gemma4_fa4 as fa4_mod
from invariant_kernel.integrations.vllm.backends.gemma4_fa4 import Gemma4FA4PagedAttention


def test_causal_prefill_runs_single_row_and_varlen_multi_row(monkeypatch):
    monkeypatch.setattr(torch.cuda, "is_current_stream_capturing", lambda: False)
    ws = torch.empty((1024,), dtype=torch.uint8)
    frontend = Gemma4FA4PagedAttention(torch.device("cpu"), ws)

    # 1. Single prefill row uses the 1-launch dual-V persistent route (_run, uq=None).
    table1 = torch.tensor([[0, 1, 2]], dtype=torch.int32)
    frontend.plan((0, 17), (65,), table1, 32)
    row_calls = []
    varlen_calls = []

    def fake_run(q, k, v, out, row_table, uq, uk, capacity):
        row_calls.append((tuple(q.shape), tuple(row_table.shape), uq, uk.tolist(), capacity))
        return out, torch.zeros((q.shape[0], 16, q.shape[1]), dtype=torch.float32)

    def fake_varlen(q, k, v, cu_q, uk, tbl, out, lse):
        varlen_calls.append((tuple(q.shape), cu_q.tolist(), uk.tolist(), tuple(tbl.shape)))
        return out, lse

    monkeypatch.setattr(frontend, "_run", fake_run)
    monkeypatch.setattr(frontend, "_run_varlen", fake_varlen)
    q1 = torch.empty((17, 16, 512), dtype=torch.bfloat16)
    kv = torch.empty((6, 32, 2, 512), dtype=torch.bfloat16)
    out1 = torch.empty_like(q1)
    ret_out1, ret_lse1 = frontend.run(q1, kv, kv, output=out1)
    assert ret_out1 is out1
    assert ret_lse1.shape == (17, 16)
    assert row_calls == [((1, 17, 16, 512), (1, 3), None, [65], 96)]
    assert varlen_calls == []

    # 2. Multi-row prefill collapses all prefill requests into a single varlen launch.
    row_calls.clear()
    table2 = torch.tensor([[0, 1, 2], [3, 4, 5]], dtype=torch.int32)
    frontend.plan((0, 17, 49), (65, 32), table2, 32)
    q2 = torch.empty((49, 16, 512), dtype=torch.bfloat16)
    out2 = torch.empty_like(q2)
    ret_out2, ret_lse2 = frontend.run(q2, kv, kv, output=out2)
    assert ret_out2 is out2
    assert ret_lse2.shape == (49, 16)
    assert row_calls == []
    assert varlen_calls == [((49, 16, 512), [0, 17, 49], [65, 32], (2, 3))]

    # 3. Scattered mixed prefill + decode collapses prefills into 1 varlen launch and decodes into 1 decode launch.
    row_calls.clear()
    varlen_calls.clear()
    table3 = torch.tensor([[0, 1, 2], [3, 0, 0], [4, 5, 0], [2, 0, 0]], dtype=torch.int32)
    frontend.plan((0, 17, 18, 40, 41), (65, 32, 48, 30), table3, 32)
    q3 = torch.empty((41, 16, 512), dtype=torch.bfloat16)
    out3 = torch.empty_like(q3)
    ret_out3, ret_lse3 = frontend.run(q3, kv, kv, output=out3)
    assert ret_out3 is out3
    assert ret_lse3.shape == (41, 16)
    assert varlen_calls == [((39, 16, 512), [0, 17, 39], [65, 48], (2, 3))]
    assert row_calls == [((2, 1, 16, 512), (2, 1), None, [32, 30], 32)]


def test_causal_decode_batches_and_rebinds_seven_tensors(monkeypatch):
    monkeypatch.setattr(torch.cuda, "is_current_stream_capturing", lambda: False)
    created = []
    rebound = []

    class FakePlan:
        def __init__(self, q, k, v, *, output, config, page_table, seqused_q, seqused_k, **kwargs):
            created.append((q, k, v, output, page_table, seqused_q, seqused_k, kwargs["kv_capacity"]))
            self._b = q.shape[0]
            self._out = output

        def bind(self, *tensors):
            rebound.append(tensors)
            self._out = tensors[3]

        def run(self):
            return self._out, torch.ones((self._b, 16, 1), dtype=torch.float32)

    monkeypatch.setattr(fa4_mod, "Attention", FakePlan)
    ws = torch.empty((1024,), dtype=torch.uint8)
    frontend = Gemma4FA4PagedAttention(torch.device("cpu"), ws, graph_capacity=96)
    table = torch.tensor([[0, 1, 2], [3, 4, 5]], dtype=torch.int32)
    frontend.plan((0, 1, 2), (65, 33), table, 32)
    q = torch.empty((2, 16, 512), dtype=torch.bfloat16)
    kv = torch.empty((6, 32, 2, 512), dtype=torch.bfloat16)
    out = torch.empty_like(q)

    frontend.run(q, kv, kv, output=out)
    assert len(created) == 1 and len(rebound) == 0
    assert created[0][7] == 96

    frontend.run(q, kv, kv, output=out)
    assert len(created) == 1 and len(rebound) == 1
    assert len(rebound[0]) == 7
    assert rebound[0][4] is frontend.table
    assert rebound[0][5] is frontend.usedq
    assert rebound[0][6] is frontend.usedk


def test_graph_capacity_and_stream_capture_guards(monkeypatch):
    monkeypatch.setattr(torch.cuda, "is_current_stream_capturing", lambda: False)
    ws = torch.empty((1024,), dtype=torch.uint8)
    table = torch.tensor([[0, 1, 2]], dtype=torch.int32)
    graph_frontend = Gemma4FA4PagedAttention(torch.device("cpu"), ws, graph_capacity=96)
    with pytest.raises(ValueError, match="single-token decode only"):
        graph_frontend.plan((0, 17), (65,), table, 32)

    dyn_frontend = Gemma4FA4PagedAttention(torch.device("cpu"), ws)
    dyn_frontend.plan((0, 17), (65,), table, 32)
    monkeypatch.setattr(torch.cuda, "is_current_stream_capturing", lambda: True)
    q = torch.empty((17, 16, 512), dtype=torch.bfloat16)
    kv = torch.empty((3, 32, 2, 512), dtype=torch.bfloat16)
    with pytest.raises(RuntimeError, match="piecewise"):
        dyn_frontend.run(q, kv, kv, output=torch.empty_like(q))
