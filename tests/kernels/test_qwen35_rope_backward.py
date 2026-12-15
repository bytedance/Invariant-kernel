# Copyright (c) 2026 ByteDance Ltd. and/or its affiliates
# SPDX-License-Identifier: MIT
"""Native RoPE VJP rounding, optional gradients and saved-tensor ownership."""
import pytest
import torch
from torch.utils.checkpoint import checkpoint

from invariant_kernel.integrations.transformers.qwen3_5.modeling import _TextRope, _reference_text_rope
from invariant_kernel.kernels.qwen35.rope_backward import qwen35_text_rope_vjp


@pytest.mark.skipif(not torch.cuda.is_available(), reason="B200 CUDA required")
@pytest.mark.parametrize("tokens", [1, 17, 257])
@pytest.mark.parametrize("kind", ["normal", "signed_zero", "wide"])
def test_input_vjp_matches_native_bytes(tokens, kind):
    torch.manual_seed(92)
    q = torch.randn(tokens, 16, 256, device="cuda", dtype=torch.bfloat16, requires_grad=True)
    k = torch.randn(tokens, 2, 256, device="cuda", dtype=torch.bfloat16, requires_grad=True)
    # Deliberately unequal halves catch an incorrect generic inverse rotation.
    c = torch.randn(tokens, 64, device="cuda", dtype=torch.bfloat16)
    s = torch.randn_like(c)
    dq, dk = torch.randn_like(q), torch.randn_like(k)
    if kind == "signed_zero":
        dq.zero_(); dk.zero_()
        dq[..., ::2] = -0.0; dk[..., ::2] = -0.0
    elif kind == "wide":
        dq *= torch.exp2(torch.randint(-12, 12, dq.shape, device="cuda").float())
    expected = torch.autograd.grad((_reference_text_rope(q, c, s), _reference_text_rope(k, c, s)),
                                   (q, k), (dq, dk))
    for needs in [(True, True), (True, False), (False, True), (False, False)]:
        actual = qwen35_text_rope_vjp(dq, dk, c, s, needs=needs)
        for a, b, need in zip(actual, expected, needs):
            assert (torch.equal(a.view(torch.int16), b.view(torch.int16)) if need else a is None)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="B200 CUDA required")
@pytest.mark.parametrize("frequency_grad", [False, True])
def test_adapter_saved_tensors_and_checkpoint(frequency_grad):
    torch.manual_seed(51)
    q = torch.randn(17, 16, 256, device="cuda", dtype=torch.bfloat16, requires_grad=True)
    k = torch.randn(17, 2, 256, device="cuda", dtype=torch.bfloat16, requires_grad=True)
    c = torch.randn(17, 64, device="cuda", dtype=torch.bfloat16, requires_grad=frequency_grad)
    s = torch.randn_like(c, requires_grad=frequency_grad)
    dq, dk = torch.randn_like(q), torch.randn_like(k)
    saved = []
    def pack(t):
        saved.append(t)
        return t
    with torch.autograd.graph.saved_tensors_hooks(pack, lambda t: t):
        outputs = _TextRope.apply(q, k, c, s)
    assert len(saved) == (4 if frequency_grad else 2)
    if not frequency_grad:
        assert saved[0] is c and saved[1] is s
    inputs = (q, k, c, s) if frequency_grad else (q, k)
    expected = torch.autograd.grad((_reference_text_rope(q, c, s), _reference_text_rope(k, c, s)),
                                   inputs, (dq, dk))
    actual = torch.autograd.grad(outputs, inputs, (dq, dk))
    replay = checkpoint(_TextRope.apply, q, k, c, s, use_reentrant=False)
    recomputed = torch.autograd.grad(replay, inputs, (dq, dk))
    for a, b, r in zip(actual, expected, recomputed):
        assert torch.equal(a.view(torch.int16), b.view(torch.int16))
        assert torch.equal(a.view(torch.int16), r.view(torch.int16))


@pytest.mark.skipif(not torch.cuda.is_available(), reason="B200 CUDA required")
def test_changed_input_graph_and_noncontiguous_gradient():
    q = torch.randn(17, 16, 512, device="cuda", dtype=torch.bfloat16)[..., ::2]
    k = torch.randn(17, 2, 512, device="cuda", dtype=torch.bfloat16)[..., ::2]
    c = torch.randn(17, 64, device="cuda", dtype=torch.bfloat16)
    s = torch.randn_like(c)
    qwen35_text_rope_vjp(q, k, c, s)
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        outputs = qwen35_text_rope_vjp(q, k, c, s)
    q.neg_(); k.mul_(0.5); c.add_(0.25); s.neg_()
    graph.replay()
    eager = qwen35_text_rope_vjp(q, k, c, s)
    for a, b in zip(outputs, eager):
        assert torch.equal(a.view(torch.int16), b.view(torch.int16))


def test_rejects_incompatible_head_geometry():
    with pytest.raises(ValueError, match=r"Q\[T,16,256\]"):
        qwen35_text_rope_vjp(torch.empty(1, 4, 256), torch.empty(1, 2, 256),
                             torch.empty(1, 64), torch.empty(1, 64))


@pytest.mark.skipif(not torch.cuda.is_available(), reason="B200 CUDA required")
def test_complete_adapter_fullgraph_and_changed_inputs():
    # This previously failed while lowering omitted None pointers in forward,
    # even though the standalone backward kernel compiled successfully.
    compiled = torch.compile(_TextRope.apply, fullgraph=True)
    q = torch.randn(17, 16, 256, device="cuda", dtype=torch.bfloat16, requires_grad=True)
    k = torch.randn(17, 2, 256, device="cuda", dtype=torch.bfloat16, requires_grad=True)
    c = torch.randn(17, 64, device="cuda", dtype=torch.bfloat16)
    s = torch.randn_like(c)
    dq, dk = torch.randn_like(q), torch.randn_like(k)
    for _ in range(2):
        eager = _TextRope.apply(q, k, c, s)
        actual = compiled(q, k, c, s)
        expected_grad = torch.autograd.grad(eager, (q, k), (dq, dk))
        actual_grad = torch.autograd.grad(actual, (q, k), (dq, dk))
        for left, right in zip((*eager, *expected_grad), (*actual, *actual_grad)):
            assert torch.equal(left.view(torch.int16), right.view(torch.int16))
        with torch.no_grad():
            q.mul_(0.5); k.neg_(); c.neg_(); s.add_(0.25); dq.neg_(); dk.mul_(0.5)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="B200 CUDA required")
@pytest.mark.parametrize("axes_count", [1, 3])
def test_cached_rope_still_matches_text_path_and_packs_gate(axes_count):
    from invariant_kernel.kernels.qwen35.norm_rope import (
        qwen35_cached_rope_forward, qwen35_text_rope_forward,
    )
    tokens = 17
    packed = torch.randn(tokens, 32, 256, device="cuda", dtype=torch.bfloat16)
    q, gate = packed[:, ::2], packed[:, 1::2]
    k = torch.randn(tokens, 4, 256, device="cuda", dtype=torch.bfloat16)[:, ::2]
    table = torch.randn(128, 64, device="cuda", dtype=torch.bfloat16)
    positions = torch.randint(128, (axes_count, tokens), device="cuda")
    if axes_count == 1:
        positions = positions[0]
    axes = torch.randint(axes_count, (128,), device="cuda")
    columns = torch.randint(64, (128,), device="cuda")
    def reference():
        p = positions.unsqueeze(0) if positions.ndim == 1 else positions
        rows = torch.arange(tokens, device="cuda")[:, None]
        cos = table[p[axes[:64], rows], columns[:64]]
        sin = table[p[axes[64:], rows], columns[64:]]
        return (*qwen35_text_rope_forward(q, k, cos, sin), gate.contiguous())
    def actual():
        return qwen35_cached_rope_forward(q, k, gate, positions, table, axes, columns)
    for left, right in zip(actual(), reference()):
        assert torch.equal(left.view(torch.int16), right.view(torch.int16))
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        outputs = actual()
    packed.neg_(); k.mul_(0.5); positions.copy_((positions + 3) % 128); table.mul_(0.25)
    graph.replay()
    for left, right in zip(outputs, reference()):
        assert torch.equal(left.view(torch.int16), right.view(torch.int16))
