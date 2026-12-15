# Copyright (c) 2026 ByteDance Ltd. and/or its affiliates
# SPDX-License-Identifier: MIT

"""CPU checks for gate cast/VJP and demand-driven native attention backward."""
import torch
from invariant_kernel.integrations.transformers.qwen3_5.attention_backward import gated_attention_vjp


def test_gate_only_vjp_respects_bf16_cast_and_skips_native_attention():
    torch.manual_seed(17)
    gate = torch.randn(3, 16, 256, dtype=torch.bfloat16, requires_grad=True)
    ungated = torch.randn_like(gate)
    dy = torch.randn_like(gate)
    output = (ungated.float() * torch.sigmoid(gate.float()).bfloat16().float()).bfloat16()
    expected, = torch.autograd.grad(output, gate, dy)
    result = gated_attention_vjp(
        torch.empty_like(gate), torch.empty(3, 2, 256), torch.empty(3, 2, 256),
        gate.detach(), torch.tensor([0, 3], dtype=torch.int32), ungated,
        torch.empty(3, 16), dy, max_seqlen=3, needs=(False, False, False, True),
    )
    assert result[:3] == (None, None, None)
    torch.testing.assert_close(result[3], expected, rtol=0, atol=0)


def test_empty_backward_has_correct_shapes_without_native_dispatch():
    q = torch.empty(0, 16, 256, dtype=torch.bfloat16)
    k = torch.empty(0, 2, 256, dtype=torch.bfloat16)
    grads = gated_attention_vjp(q, k, k, q, torch.tensor([0, 0], dtype=torch.int32),
                               q, torch.empty(0, 16), q, max_seqlen=0)
    assert [x.shape for x in grads] == [q.shape, k.shape, k.shape, q.shape]
