# Copyright (c) 2026 ByteDance Ltd. and/or its affiliates
# SPDX-License-Identifier: MIT

"""SM100 GPU verification tests for C03 (QSA route compaction) and C04 (sigmoid gated RMSNorm)."""

from __future__ import annotations

import pytest
import torch

from invariant_kernel import ops
from invariant_kernel.kernels.common.arch import is_sm100
from invariant_kernel.kernels.qwen38.qsa.bwd_ops import qsa_prepare_routes_and_counts

pytestmark = pytest.mark.skipif(
    not (torch.cuda.is_available() and is_sm100(torch.device("cuda"))),
    reason="SM100/B200 CUDA required",
)


def test_c04_sigmoid_gated_rmsnorm_exact_counterexample_sm100() -> None:
    """C04: ops.rms_norm_gated(activation='sigmoid') matches FP32-through-store (0.80859375)."""
    device = torch.device("cuda")
    x = torch.ones((1, 128), dtype=torch.bfloat16, device=device)
    x[0, 0] = torch.tensor(1.109375, dtype=torch.bfloat16, device=device)
    w = torch.ones((128,), dtype=torch.bfloat16, device=device)
    g = torch.ones((1, 128), dtype=torch.bfloat16, device=device)

    out = ops.rms_norm_gated(x, g, w, eps=1e-6, activation="sigmoid")
    assert out[0, 0].item() == 0.80859375

    # Also verify FP32 weight preservation + backward consistency on sigmoid.
    x_req = x.clone().requires_grad_(True)
    g_req = g.clone().requires_grad_(True)
    w_f32 = torch.linspace(0.5, 1.5, 128, dtype=torch.float32, device=device, requires_grad=True)
    y = ops.rms_norm_gated(x_req, g_req, w_f32, eps=1e-6, activation="sigmoid")
    xf = x.float()
    inv = torch.rsqrt((xf * xf).sum(dim=-1, keepdim=True) / 128.0 + 1e-6)
    ref = (((xf * inv) * w_f32.detach()) * torch.sigmoid(g.float())).bfloat16()
    assert torch.equal(y.detach(), ref)
    (y * torch.linspace(-1.0, 1.0, 128, dtype=torch.bfloat16, device=device)).sum().backward()
    assert x_req.grad is not None and torch.isfinite(x_req.grad).all()
    assert g_req.grad is not None and torch.isfinite(g_req.grad).all()
    assert w_f32.grad is not None and torch.isfinite(w_f32.grad).all()


def test_c03_qsa_prepare_routes_compaction_triton_sm100() -> None:
    """C03: Triton qsa_prepare_routes_and_counts(..., compact=True) preserves tail valid routes."""
    device = torch.device("cuda")
    row0 = [-1] * 2048 + [0, -1, -1]
    row1 = [-1, 3, -1, -1, 7, -1] + [-1] * (2051 - 6)
    row1[2048] = 10
    row1[2049] = 11
    routes = torch.tensor([[row0, row1]], dtype=torch.int32, device=device)
    starts = torch.tensor([0, 100], dtype=torch.int64, device=device)
    token_to_req = torch.tensor([0, 1], dtype=torch.int32, device=device)

    bwd_routes, counts = qsa_prepare_routes_and_counts(
        routes,
        starts,
        token_to_req,
        translate=True,
        compute_counts=True,
        compact=True,
    )
    assert counts is not None
    assert counts.cpu().tolist() == [[1, 4]]
    assert bwd_routes[0, 0, 0].item() == 0
    assert bool((bwd_routes[0, 0, 1:] == -1).all())
    assert bwd_routes[0, 1, :4].cpu().tolist() == [103, 107, 110, 111]
    assert bool((bwd_routes[0, 1, 4:] == -1).all())

    # N02: Non-contiguous transposed routes must produce contiguous compacted output on CUDA.
    nc_routes = routes.transpose(1, 2).contiguous().transpose(1, 2)
    assert not nc_routes.is_contiguous()
    nc_bwd, nc_counts = qsa_prepare_routes_and_counts(
        nc_routes, starts, token_to_req, translate=True, compute_counts=True, compact=True
    )
    assert nc_bwd.is_contiguous()
    assert torch.equal(nc_bwd, bwd_routes)
    assert nc_counts is not None and torch.equal(nc_counts, counts)


def test_gemma4_gated_gelu_0ulp_parity_and_backward_sm100() -> None:
    """ops.gemma4.gated_gelu matches F.gelu(gate, approximate='tanh') * up at 0-ULP + backward."""
    device = torch.device("cuda")
    torch.manual_seed(0)
    gate = torch.randn((32, 2112), dtype=torch.bfloat16, device=device, requires_grad=True)
    up = torch.randn((32, 2112), dtype=torch.bfloat16, device=device, requires_grad=True)
    out = ops.gemma4.gated_gelu(gate, up)
    ref = torch.nn.functional.gelu(gate.detach(), approximate="tanh") * up.detach()
    assert torch.equal(out.detach(), ref)
    grad_out = torch.randn_like(out)
    out.backward(grad_out)
    assert gate.grad is not None and torch.isfinite(gate.grad).all()
    assert up.grad is not None and torch.isfinite(up.grad).all()


def test_chunked_selected_lm_head_softcap_0ulp_and_backward_sm100() -> None:
    """chunked_selected_lm_head(..., softcap=30.0) matches materialized softcap at 0-ULP + backward."""
    device = torch.device("cuda")
    torch.manual_seed(0)
    h = torch.randn((24, 128), dtype=torch.bfloat16, device=device, requires_grad=True)
    w = torch.randn((512, 128), dtype=torch.bfloat16, device=device, requires_grad=True)
    labels = torch.randint(0, 512, (24,), dtype=torch.int64, device=device)
    labels[3] = -100

    lp_chunk = ops.chunked_selected_lm_head(h, w, labels, chunk_size=8, softcap=30.0)
    logits_mat = torch.tanh(ops.bf16_linear(h.detach(), w.detach()) / 30.0) * 30.0
    lp_mat = ops.selected_logprobs(logits_mat, labels)
    assert torch.equal(lp_chunk.detach(), lp_mat)

    loss_chunk = torch.where(labels >= 0, -lp_chunk, 0.0).mean()
    loss_chunk.backward()
    assert h.grad is not None and torch.isfinite(h.grad).all()
    assert w.grad is not None and torch.isfinite(w.grad).all()

    # Cross-check gradients against eager FP32 autograd reference.
    h_ref = h.detach().float().requires_grad_(True)
    w_ref = w.detach().float().requires_grad_(True)
    logits_ref = torch.tanh((h_ref @ w_ref.t()) / 30.0) * 30.0
    loss_ref = torch.nn.functional.cross_entropy(logits_ref, labels, ignore_index=-100, reduction="sum") / 24.0
    loss_ref.backward()
    torch.testing.assert_close(h.grad.float(), h_ref.grad, rtol=2e-2, atol=2e-2)
    torch.testing.assert_close(w.grad.float(), w_ref.grad, rtol=2e-2, atol=2e-2)


def test_qsa_indexer_packed_and_dense_parity_sm100() -> None:
    """ops.qwen38.qsa_indexer matches direct pre_indexer + select_tokens at 0-ULP on SM100."""
    from invariant_kernel.kernels.qwen38.qsa.contiguous import (
        qwen38_qsa_contiguous_pre_indexer,
        qwen38_qsa_select_contiguous_tokens,
    )

    device = torch.device("cuda")
    torch.manual_seed(38)
    seq = 32
    pq = torch.randn((1, seq, 512), dtype=torch.bfloat16, device=device)
    rk = torch.randn((1, seq, 128), dtype=torch.bfloat16, device=device)
    angles = torch.linspace(0.0, 1.0, seq * 64, dtype=torch.float32, device=device).view(1, seq, 64)
    cos = torch.cos(angles).to(torch.bfloat16)
    sin = torch.sin(angles).to(torch.bfloat16)
    qw = torch.zeros((128,), dtype=torch.float32, device=device)
    kw = torch.zeros((128,), dtype=torch.float32, device=device)

    cu = torch.tensor([0, 13, 32], dtype=torch.int32, device=device)
    out_local = ops.qwen38.qsa_indexer(
        pq, rk, cos, sin, qw, kw, eps=1e-6, cu_seqlens=cu, max_seq_len=19, return_global_indices=False
    )
    out_packed_host = ops.qwen38.qsa_indexer(
        pq, rk, cos, sin, qw, kw, eps=1e-6, packed_seq_lens=[13, 19], return_global_indices=False
    )
    out_global = ops.qwen38.qsa_indexer(
        pq, rk, cos, sin, qw, kw, eps=1e-6, cu_seqlens=cu, max_seq_len=19, return_global_indices=True
    )
    assert torch.equal(out_local, out_packed_host)
    with pytest.raises(ValueError, match="max_seq_len"):
        ops.qwen38.qsa_indexer(pq, rk, cos, sin, qw, kw, eps=1e-6, cu_seqlens=cu, max_seq_len=8)

    seq_lens = torch.tensor([13, 19], dtype=torch.int32, device=device)
    iq, ck = qwen38_qsa_contiguous_pre_indexer(
        pq, rk, cos, sin, qw.bfloat16(), kw.bfloat16(), seq_lens, eps=1e-6, cu_seqlens=cu, max_seq_len=19
    )
    t2r = torch.cat((torch.zeros(13, dtype=torch.int32, device=device), torch.ones(19, dtype=torch.int32, device=device)))
    qpos = torch.cat((torch.arange(13, dtype=torch.int64, device=device), torch.arange(19, dtype=torch.int64, device=device)))
    ref = qwen38_qsa_select_contiguous_tokens(iq, ck, t2r, qpos, seq_lens).view(1, seq, 2051)
    assert torch.equal(out_local, ref)

    # Verify global offsets respect packed segment boundaries and causality.
    for q_idx in range(seq):
        seg_start = 0 if q_idx < 13 else 13
        valid = out_global[0, q_idx]
        valid = valid[valid >= 0]
        assert valid.numel() == (q_idx - seg_start + 1)
        assert bool(((valid >= seg_start) & (valid <= q_idx)).all())


def test_p0_c11_qsa_bounds_single_base_and_empty_backward_sm100() -> None:
    """P0-C11: Triton qsa_prepare_routes_and_counts enforces seq_len/kv_rows/req bounds & empty rows==0 backward works on SM100."""
    device = torch.device("cuda")
    # Exact Codex counterexample on Triton CUDA: req 0 has len=2, logical route 2 must be dropped (not leaked to phys 2!).
    routes = torch.tensor([[[0, 1, 2, -1], [0, 1, 2, 3]]], dtype=torch.int32, device=device)
    starts = torch.tensor([0, 2], dtype=torch.int64, device=device)
    lengths = torch.tensor([2, 2], dtype=torch.int32, device=device)
    token_to_req = torch.tensor([0, 1], dtype=torch.int32, device=device)
    bwd_routes, counts = qsa_prepare_routes_and_counts(
        routes,
        starts,
        token_to_req,
        translate=True,
        compute_counts=True,
        compact=True,
        sequence_lengths=lengths,
        kv_rows=4,
    )
    assert counts is not None and counts.cpu().tolist() == [[2, 2]]
    assert bwd_routes[0, 0].cpu().tolist() == [0, 1, -1, -1]
    assert bwd_routes[0, 1].cpu().tolist() == [2, 3, -1, -1]

    # Single nonzero-base request + kv_rows cap on Triton CUDA.
    bwd_s, cnt_s = qsa_prepare_routes_and_counts(
        torch.tensor([[[-1, 0, 1, 2]]], dtype=torch.int32, device=device),
        torch.tensor([5], dtype=torch.int64, device=device),
        torch.tensor([0], dtype=torch.int32, device=device),
        translate=True,
        compute_counts=True,
        compact=True,
        sequence_lengths=torch.tensor([3], dtype=torch.int32, device=device),
        kv_rows=7,
    )
    assert cnt_s is not None and cnt_s.cpu().tolist() == [[2]]
    assert bwd_s[0, 0].cpu().tolist() == [5, 6, -1, -1]

    # Empty rows==0 forward + backward on SM100 CUDA must succeed cleanly.
    q0 = torch.empty((0, 6, 256), dtype=torch.bfloat16, device=device, requires_grad=True)
    k0 = torch.empty((0, 1, 256), dtype=torch.bfloat16, device=device, requires_grad=True)
    v0 = torch.empty((0, 1, 256), dtype=torch.bfloat16, device=device, requires_grad=True)
    g0 = torch.empty((0, 6, 256), dtype=torch.bfloat16, device=device, requires_grad=True)
    idx0 = torch.empty((0, 2051), dtype=torch.int32, device=device)
    out0 = ops.qwen38.qsa_sparse_attention_contiguous(q0, k0, v0, idx0, gate=g0)
    assert out0.shape == (0, 6, 256)
    out0.sum().backward()
    assert q0.grad is not None and q0.grad.shape == (0, 6, 256)
    assert k0.grad is not None and k0.grad.shape == (0, 1, 256)
    assert v0.grad is not None and v0.grad.shape == (0, 1, 256)
    assert g0.grad is not None and g0.grad.shape == (0, 6, 256)




