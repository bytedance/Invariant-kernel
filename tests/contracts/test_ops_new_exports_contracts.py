# Copyright (c) 2026 ByteDance Ltd. and/or its affiliates
# SPDX-License-Identifier: MIT

"""CPU contract tests for public ops.gdn, ops.rope, and ops.qwen38 guards (C03, C04, C13)."""

from __future__ import annotations

import ast
import inspect
from pathlib import Path

import pytest
import torch

from invariant_kernel import ops
from invariant_kernel.kernels.common.rope_backward import launch_interleaved_rope_tables
from invariant_kernel.kernels.qwen35 import norm_rope
from invariant_kernel.kernels.qwen38.qsa.bwd_ops import qsa_prepare_routes_and_counts
from invariant_kernel.ops import qwen38 as ops_qwen38
from invariant_kernel.ops import rope as ops_rope

pytestmark = pytest.mark.contract


def test_c04_sigmoid_gated_rmsnorm_keeps_fp32_through_store_and_counterexample() -> None:
    """C04: Sigmoid gated RMSNorm stays FP32 through final BF16 store (matching layernorm_guard)."""
    # Exact Codex counterexample: 128-wide row with x[0]=1.109375, 127 ones, unit weight, gate=1.0, eps=1e-6.
    x = torch.ones(128, dtype=torch.bfloat16)
    x[0] = torch.tensor(1.109375, dtype=torch.bfloat16)
    w = torch.ones(128, dtype=torch.bfloat16)
    g = torch.ones(128, dtype=torch.bfloat16)
    eps = 1e-6

    xf = x.float()
    inv = torch.rsqrt((xf * xf).sum() / 128.0 + eps)
    fp32_store = (((xf * inv) * w.float()) * torch.sigmoid(g.float())).bfloat16()
    bf16_mid = ((((xf * inv).bfloat16().float() * w.float()).bfloat16().float()) * torch.sigmoid(g.float())).bfloat16()
    assert fp32_store[0].item() == 0.80859375
    assert bf16_mid[0].item() == 0.8125

    # AST guard: inside _qwen35_gdn_gated_norm_kernel, the `if IS_SIGMOID:` branch must NOT
    # cast intermediate normalized/scaled activations to tl.bfloat16 before multiplying by sigmoid.
    src = Path(inspect.getfile(norm_rope)).read_text(encoding="utf-8")
    tree = ast.parse(src)
    kernel_fn = next(
        node
        for node in tree.body
        if isinstance(node, ast.FunctionDef) and node.name == "_qwen35_gdn_gated_norm_kernel"
    )
    sigmoid_ifs = [
        node
        for node in ast.walk(kernel_fn)
        if isinstance(node, ast.If)
        and isinstance(node.test, ast.Name)
        and node.test.id == "IS_SIGMOID"
    ]
    assert len(sigmoid_ifs) == 1
    sigmoid_body_src = ast.unparse(sigmoid_ifs[0].body)
    assert "bfloat16" not in sigmoid_body_src
    assert "sigmoid" in sigmoid_body_src


def test_c03_qsa_prepare_routes_compacts_uncompacted_tail_routes_cpu() -> None:
    """C03: qsa_prepare_routes_and_counts(..., compact=True) compacts valid tail entries into prefix."""
    # Exact Qwen4 uncompacted query-0 pattern: [-1 * 2048, 0, -1, -1]
    row0 = [-1] * 2048 + [0, -1, -1]
    # Multi-segment sparse pattern with interleaved -1 padding
    row1 = [-1, 3, -1, -1, 7, -1] + [-1] * (2051 - 6)
    row1[2048] = 10
    row1[2049] = 11
    routes = torch.tensor([[row0, row1]], dtype=torch.int32)
    starts = torch.tensor([0, 100], dtype=torch.int64)
    token_to_req = torch.tensor([0, 1], dtype=torch.int32)

    bwd_routes, counts = qsa_prepare_routes_and_counts(
        routes,
        starts,
        token_to_req,
        translate=True,
        compute_counts=True,
        compact=True,
    )
    assert counts is not None
    assert counts.tolist() == [[1, 4]]
    assert bwd_routes[0, 0, 0].item() == 0
    assert bool((bwd_routes[0, 0, 1:] == -1).all())
    assert bwd_routes[0, 1, :4].tolist() == [103, 107, 110, 111]
    assert bool((bwd_routes[0, 1, 4:] == -1).all())

    # Untranslated compaction must preserve original tensor unmodified.
    bwd_routes_nt, counts_nt = qsa_prepare_routes_and_counts(
        routes,
        starts,
        token_to_req,
        translate=False,
        compute_counts=True,
        compact=True,
    )
    assert counts_nt is not None and counts_nt.tolist() == [[1, 4]]
    assert bwd_routes_nt[0, 1, :4].tolist() == [3, 7, 10, 11]
    assert routes[0, 0, 2048].item() == 0  # input never mutated in-place


def test_c03_ops_qwen38_always_compacts_backward_routes() -> None:
    """C03: _QsaSparseAttentionContigFn.forward must compact backward routes via compact=True."""
    src = Path(inspect.getfile(ops_qwen38)).read_text(encoding="utf-8")
    tree = ast.parse(src)
    fn_cls = next(
        node
        for node in tree.body
        if isinstance(node, ast.ClassDef) and node.name == "_QsaSparseAttentionContigFn"
    )
    fwd_fn = next(
        node
        for node in fn_cls.body
        if isinstance(node, ast.FunctionDef) and node.name == "forward"
    )
    calls = [
        node
        for node in ast.walk(fwd_fn)
        if isinstance(node, ast.Call)
        and isinstance(node.func, ast.Name)
        and node.func.id == "qsa_prepare_routes_and_counts"
    ]
    assert len(calls) == 1
    kw = {k.arg: k.value for k in calls[0].keywords}
    assert isinstance(kw.get("compact"), ast.Constant) and kw["compact"].value is True
    assert isinstance(kw.get("compute_counts"), ast.Constant) and kw["compute_counts"].value is True


def test_c13_rope_validates_logical_dims_zero_heads_and_empty_tokens(monkeypatch) -> None:
    """C13: RoPE ops/kernels guard 0-head div-by-zero, 0-token reshapes, and mismatched logical dims."""
    monkeypatch.setattr(ops_rope, "_require_sm100_cuda", lambda *_a, **_kw: None)
    monkeypatch.setattr(norm_rope, "_require_sm100_bf16", lambda *_a, **_kw: None)

    # 1. Zero-head inputs must not raise ZeroDivisionError.
    q_0h = torch.empty((2, 3, 0, 64), dtype=torch.bfloat16)
    k_0h = torch.empty((2, 3, 0, 64), dtype=torch.bfloat16)
    cos_23 = torch.ones((2, 3, 64), dtype=torch.bfloat16)
    sin_23 = torch.zeros((2, 3, 64), dtype=torch.bfloat16)
    qo, ko = ops.neox_qk_rope(q_0h, k_0h, cos_23, sin_23)
    assert qo.shape == q_0h.shape and ko.shape == k_0h.shape
    qo_i, ko_i = ops.interleaved_qk_rope_tables(q_0h, k_0h, cos_23, sin_23)
    assert qo_i.shape == q_0h.shape and ko_i.shape == k_0h.shape

    # 2. Zero-token inputs must not fail on cos.reshape(0, -1).
    q_0t = torch.empty((0, 4, 64), dtype=torch.bfloat16)
    k_0t = torch.empty((0, 2, 64), dtype=torch.bfloat16)
    cos_0t = torch.empty((0, 64), dtype=torch.bfloat16)
    sin_0t = torch.empty((0, 64), dtype=torch.bfloat16)
    qo0, ko0 = ops.neox_qk_rope(q_0t, k_0t, cos_0t, sin_0t)
    assert qo0.shape == q_0t.shape and ko0.shape == k_0t.shape
    qo0_i, ko0_i = ops.interleaved_qk_rope_tables(q_0t, k_0t, cos_0t, sin_0t)
    assert qo0_i.shape == q_0t.shape and ko0_i.shape == k_0t.shape
    out_b = launch_interleaved_rope_tables(q_0t, cos_0t, sin_0t)
    assert out_b.shape == q_0t.shape

    # 3. Mismatched logical cos/sin dimensions with identical raw numel must raise ValueError.
    q_24 = torch.zeros((2, 4, 4, 64), dtype=torch.bfloat16)
    k_24 = torch.zeros((2, 4, 2, 64), dtype=torch.bfloat16)
    cos_bad_lead = torch.ones((4, 2, 64), dtype=torch.bfloat16)
    sin_bad_lead = torch.zeros((4, 2, 64), dtype=torch.bfloat16)
    with pytest.raises(ValueError, match="cos/sin"):
        ops.neox_qk_rope(q_24, k_24, cos_bad_lead, sin_bad_lead)
    with pytest.raises(ValueError, match="cos/sin"):
        ops.interleaved_qk_rope_tables(q_24, k_24, cos_bad_lead, sin_bad_lead)

    cos_bad_width = torch.ones((1, 16, 32), dtype=torch.bfloat16)
    sin_bad_width = torch.zeros((1, 16, 32), dtype=torch.bfloat16)
    with pytest.raises(ValueError, match="cos/sin"):
        ops.neox_qk_rope(q_24, k_24, cos_bad_width, sin_bad_width, rotary_dim=64)
    with pytest.raises(ValueError, match="cos/sin"):
        ops.interleaved_qk_rope_tables(q_24, k_24, cos_bad_width, sin_bad_width)


def test_n02_qsa_prepare_routes_noncontiguous_input_and_zero_rows() -> None:
    """N02: Non-contiguous routes produce contiguous compacted outputs; rows==0 uses explicit width."""
    row0 = [-1, 4, -1, 9]
    row1 = [2, -1, 7, -1]
    # Transpose (1, 4, 2) -> (1, 2, 4) so last dim has stride != 1.
    raw = torch.tensor([[row0, row1]], dtype=torch.int32).transpose(1, 2).contiguous().transpose(1, 2)
    assert not raw.is_contiguous() and raw.stride(-1) != 1
    starts = torch.tensor([0, 10], dtype=torch.int64)
    token_to_req = torch.tensor([0, 1], dtype=torch.int32)
    bwd_routes, counts = qsa_prepare_routes_and_counts(
        raw, starts, token_to_req, translate=True, compute_counts=True, compact=True
    )
    assert bwd_routes.is_contiguous()
    assert counts is not None and counts.tolist() == [[2, 2]]
    assert bwd_routes[0, 0].tolist() == [4, 9, -1, -1]
    assert bwd_routes[0, 1].tolist() == [12, 17, -1, -1]

    # AST guard: _QsaSparseAttentionContigFn.forward must not use reshape(1, rows, -1).
    src = Path(inspect.getfile(ops_qwen38)).read_text(encoding="utf-8")
    assert "reshape(1, rows, -1)" not in src


def test_gemma4_and_moe_geglu_exports_and_validation() -> None:
    """Gemma 4 gated_gelu/geglu_moe and ops.moe activation='geglu' exports & fail-fast checks."""
    assert hasattr(ops.gemma4, "geglu_moe")
    assert hasattr(ops.gemma4, "gated_gelu")
    sig_swiglu = inspect.signature(ops.moe.swiglu_moe)
    sig_ep = inspect.signature(ops.moe.ep_all2all_swiglu_moe)
    assert sig_swiglu.parameters["activation"].default == "swiglu"
    assert sig_ep.parameters["activation"].default == "swiglu"

    x = torch.zeros((2, 16), dtype=torch.bfloat16)
    w13 = torch.zeros((2, 32, 16), dtype=torch.bfloat16)
    w2 = torch.zeros((2, 16, 16), dtype=torch.bfloat16)
    tw = torch.ones((2, 1), dtype=torch.float32)
    ids = torch.zeros((2, 1), dtype=torch.int32)
    with pytest.raises(ValueError, match="activation"):
        ops.moe.swiglu_moe(x, w13, w2, tw, ids, activation="invalid")
    with pytest.raises(ValueError, match="activation"):
        ops.moe.ep_all2all_swiglu_moe(x, w13, w2, tw, ids, activation="invalid")
    with pytest.raises(ValueError, match="fp8_w8a8"):
        ops.moe.ep_all2all_swiglu_moe(x, w13, w2, tw, ids, fp8_w8a8=True, activation="geglu")


def test_chunked_selected_lm_head_softcap_validation_and_vjp_cpu(monkeypatch) -> None:
    """chunked_selected_lm_head exposes softcap kwarg and rejects invalid values; CPU VJP matches."""
    from invariant_kernel.kernels.common.logprob.vocab_ops import (
        apply_softcap_bf16_inplace,
        apply_softcap_vjp_inplace,
    )
    from invariant_kernel.ops import logprob as ops_logprob

    sig = inspect.signature(ops.chunked_selected_lm_head)
    assert "softcap" in sig.parameters and sig.parameters["softcap"].default is None

    monkeypatch.setattr(ops_logprob, "_require_sm100_cuda", lambda *_a, **_kw: None)
    h = torch.zeros((2, 16), dtype=torch.bfloat16)
    w = torch.zeros((32, 16), dtype=torch.bfloat16)
    labels = torch.zeros((2,), dtype=torch.int64)
    for bad in (0.0, -30.0, float("nan"), float("inf"), True):
        with pytest.raises(ValueError, match="softcap"):
            ops.chunked_selected_lm_head(h, w, labels, softcap=bad)

    raw = torch.tensor([[-40.0, -1.5, 0.0, 2.25, 45.0]], dtype=torch.bfloat16)
    expected = torch.tanh(raw / 30.0) * 30.0
    buf = raw.clone()
    t_buf = torch.empty_like(buf)
    apply_softcap_bf16_inplace(buf, 30.0, tanh_out=t_buf)
    assert torch.equal(buf, expected)
    dz = torch.ones_like(raw)
    apply_softcap_vjp_inplace(dz, t_buf)
    ref_dz = (1.0 - t_buf.float().square()).to(torch.bfloat16)
    assert torch.equal(dz, ref_dz)


def test_sm100_swiglu_backward_unfused_geglu_handles_none_callbacks() -> None:
    """_unfused_fallback_vjp handles act='geglu' cleanly when act_fwd_fn/act_bwd_inplace_fn are None."""
    from invariant_kernel.kernels.common.moe import sm100_swiglu_backward as bwd_mod

    src = Path(inspect.getfile(bwd_mod)).read_text(encoding="utf-8")
    tree = ast.parse(src)
    fn = next(
        node
        for node in tree.body
        if isinstance(node, ast.FunctionDef) and node.name == "_unfused_fallback_vjp"
    )
    fn_src = ast.unparse(fn)
    assert "if act_fwd_fn is not None:" in fn_src
    assert "if act_bwd_inplace_fn is not None:" in fn_src
    assert "torch.ops.aten.gelu_backward" in fn_src

    # Verify ATen gelu_backward math matches autograd on CPU BF16/FP32.
    gate = torch.randn((4, 8), dtype=torch.bfloat16, requires_grad=True)
    up = torch.randn((4, 8), dtype=torch.bfloat16, requires_grad=True)
    dout = torch.randn((4, 8), dtype=torch.bfloat16)
    gelu_g = torch.ops.aten.gelu(gate.detach(), approximate="tanh")
    dgate = torch.ops.aten.gelu_backward(dout * up.detach(), gate.detach(), approximate="tanh")
    dup = gelu_g * dout
    (torch.nn.functional.gelu(gate, approximate="tanh") * up).backward(dout)
    assert gate.grad is not None and up.grad is not None
    assert torch.equal(dgate, gate.grad)
    assert torch.equal(dup, up.grad)


def test_qsa_indexer_export_validation_and_global_index_offset(monkeypatch) -> None:
    """ops.qwen38.qsa_indexer validates inputs, handles empty/packed/global offsets under no_grad."""
    assert hasattr(ops.qwen38, "qsa_indexer")
    sig = inspect.signature(ops.qwen38.qsa_indexer)
    assert list(sig.parameters.keys()) == [
        "projected_q",
        "raw_k",
        "cos",
        "sin",
        "q_norm_weight",
        "k_norm_weight",
        "eps",
        "cu_seqlens",
        "packed_seq_lens",
        "max_seq_len",
        "return_global_indices",
    ]
    assert sig.parameters["eps"].default == 1e-6
    assert sig.parameters["cu_seqlens"].default is None
    assert sig.parameters["packed_seq_lens"].default is None
    assert sig.parameters["max_seq_len"].default is None
    assert sig.parameters["return_global_indices"].default is False

    monkeypatch.setattr(ops_qwen38, "_require_sm100_cuda", lambda *_a, **_kw: None)

    pq = torch.zeros((2, 6, 512), dtype=torch.bfloat16)
    rk = torch.zeros((2, 6, 128), dtype=torch.bfloat16)
    cos = torch.ones((2, 6, 64), dtype=torch.float32)
    sin = torch.zeros((2, 6, 64), dtype=torch.float32)
    qw = torch.zeros((128,), dtype=torch.float32)
    kw = torch.zeros((128,), dtype=torch.float32)

    with pytest.raises(ValueError, match="projected_q"):
        ops.qwen38.qsa_indexer(pq.float(), rk, cos, sin, qw, kw)
    with pytest.raises(ValueError, match="raw_k"):
        ops.qwen38.qsa_indexer(pq, rk[..., :64], cos, sin, qw, kw)
    with pytest.raises(ValueError, match="cos"):
        ops.qwen38.qsa_indexer(pq, rk, cos[..., :32], sin, qw, kw)
    with pytest.raises(ValueError, match="q_norm_weight"):
        ops.qwen38.qsa_indexer(pq, rk, cos, sin, qw[:64], kw)
    with pytest.raises(ValueError, match="cu_seqlens"):
        ops.qwen38.qsa_indexer(pq, rk, cos, sin, qw, kw, cu_seqlens=torch.tensor([0], dtype=torch.int32))
    for bad_max in (-1, True):
        with pytest.raises(ValueError, match="max_seq_len"):
            ops.qwen38.qsa_indexer(pq, rk, cos, sin, qw, kw, max_seq_len=bad_max)

    # Empty fast path returns [B, S, 2051] int32.
    empty_out = ops.qwen38.qsa_indexer(
        torch.empty((1, 0, 512), dtype=torch.bfloat16),
        torch.empty((1, 0, 128), dtype=torch.bfloat16),
        torch.empty((1, 0, 64), dtype=torch.bfloat16),
        torch.empty((1, 0, 64), dtype=torch.bfloat16),
        qw,
        kw,
    )
    assert empty_out.shape == (1, 0, 2051) and empty_out.dtype is torch.int32

    calls: list[dict[str, object]] = []

    def _fake_pre(
        projected_q, raw_k, c, s, qnw, knw, seq_lens, *, eps, cu_seqlens=None, max_seq_len=None
    ):
        assert not torch.is_grad_enabled()
        assert c.dtype is torch.bfloat16 and s.dtype is torch.bfloat16
        assert qnw.dtype is torch.bfloat16 and knw.dtype is torch.bfloat16
        calls.append(
            {
                "pq_shape": tuple(projected_q.shape),
                "seq_lens": seq_lens.tolist(),
                "cu_seqlens": None if cu_seqlens is None else cu_seqlens.tolist(),
                "max_seq_len": max_seq_len,
            }
        )
        rows = projected_q.shape[0] * projected_q.shape[1]
        return torch.zeros((rows, 4, 128), dtype=torch.bfloat16), torch.zeros(
            (seq_lens.numel(), 1, 128), dtype=torch.bfloat16
        )

    def _fake_sel(index_q, compressed_k, token_to_req, query_positions, sequence_lengths):
        assert not torch.is_grad_enabled()
        rows = index_q.shape[0]
        out = torch.full((rows, 2051), -1, dtype=torch.int32)
        out[:, 0] = query_positions.to(torch.int32)
        return out

    monkeypatch.setattr(ops_qwen38, "qwen38_qsa_contiguous_pre_indexer", _fake_pre)
    monkeypatch.setattr(ops_qwen38, "qwen38_qsa_select_contiguous_tokens", _fake_sel)

    # 1. Dense multi-batch (cu_seqlens=None) with requires_grad=True inputs.
    pq_req = pq.clone().requires_grad_(True)
    dense = ops.qwen38.qsa_indexer(pq_req, rk, cos, sin, qw, kw, return_global_indices=True)
    assert dense.shape == (2, 6, 2051) and dense.dtype is torch.int32 and not dense.requires_grad
    assert dense[0, :, 0].tolist() == [0, 1, 2, 3, 4, 5]
    assert dense[1, :, 0].tolist() == [0, 1, 2, 3, 4, 5]
    assert bool((dense[..., 1:] == -1).all())
    assert calls[-1]["seq_lens"] == [6, 6] and calls[-1]["max_seq_len"] == 6

    # 2. Packed multi-batch (B=2, S=6, cu=[0, 3, 6, 10, 12]) with return_global_indices=True.
    cu = torch.tensor([0, 3, 6, 10, 12], dtype=torch.int64)
    packed_global = ops.qwen38.qsa_indexer(
        pq, rk, cos, sin, qw, kw, cu_seqlens=cu, max_seq_len=4, return_global_indices=True
    )
    assert calls[-1]["pq_shape"] == (1, 12, 512)
    assert calls[-1]["seq_lens"] == [3, 3, 4, 2]
    assert calls[-1]["max_seq_len"] == 4
    # Within-batch global offsets: batch 0 -> segs [0..3), [3..6); batch 1 -> segs [0..4), [4..6).
    assert packed_global[0, :, 0].tolist() == [0, 1, 2, 3, 4, 5]
    assert packed_global[1, :, 0].tolist() == [0, 1, 2, 3, 4, 5]
    assert bool((packed_global[..., 1:] == -1).all())

    # 3. Same packed batch with return_global_indices=False stays request-local.
    packed_local = ops.qwen38.qsa_indexer(
        pq, rk, cos, sin, qw, kw, cu_seqlens=cu, max_seq_len=4, return_global_indices=False
    )
    assert packed_local[0, :, 0].tolist() == [0, 1, 2, 0, 1, 2]
    assert packed_local[1, :, 0].tolist() == [0, 1, 2, 3, 0, 1]
    assert bool((packed_local[..., 1:] == -1).all())


def test_p0_c02_fp8_swiglu_moe_rejects_non_swiglu_activation() -> None:
    """P0-C02: Non-EP fp8_swiglu_moe fails closed on activation != 'swiglu' (never silent SwiGLU)."""
    x = torch.zeros((2, 128), dtype=torch.bfloat16)
    w13 = torch.zeros((2, 256, 128), dtype=torch.bfloat16)
    w2 = torch.zeros((2, 128, 128), dtype=torch.bfloat16)
    tw = torch.ones((2, 1), dtype=torch.float32)
    ids = torch.zeros((2, 1), dtype=torch.int32)
    for bad_act in ("geglu", "gelu", "invalid"):
        with pytest.raises(ValueError, match="activation"):
            ops.moe.fp8_swiglu_moe(x, w13, w2, tw, ids, activation=bad_act)


def test_p0_c11_qsa_backward_bounds_single_base_and_empty_rows(monkeypatch) -> None:
    """P0-C11: QSA route prep rejects r >= seq_len / bad req / phys >= kv_rows, translates single base > 0, and handles rows==0 backward."""
    # 1. Exact Codex counterexample: starts=[0, 2], lengths=[2, 2], req=0, logical route=2 must be rejected.
    routes = torch.tensor([[[0, 1, 2, -1], [0, 1, 2, 3]]], dtype=torch.int32)
    starts = torch.tensor([0, 2], dtype=torch.int64)
    lengths = torch.tensor([2, 2], dtype=torch.int32)
    token_to_req = torch.tensor([0, 1], dtype=torch.int32)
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
    assert counts is not None and counts.tolist() == [[2, 2]]
    assert bwd_routes[0, 0].tolist() == [0, 1, -1, -1]
    assert bwd_routes[0, 1].tolist() == [2, 3, -1, -1]

    # 2. Invalid request indices (-1, out-of-range 5) and phys >= kv_rows must be masked to -1.
    bad_req = torch.tensor([-1, 5], dtype=torch.int32)
    bwd_bad, cnt_bad = qsa_prepare_routes_and_counts(
        routes,
        starts,
        bad_req,
        translate=True,
        compute_counts=True,
        compact=True,
        sequence_lengths=lengths,
        kv_rows=4,
    )
    assert cnt_bad is not None and cnt_bad.tolist() == [[0, 0]]
    assert bool((bwd_bad == -1).all())

    # 3. Single nonzero-base request (starts=[5], lengths=[3], kv_rows=7): r=0->5, r=1->6, r=2->7 (>=kv_rows -> dropped!).
    r_single = torch.tensor([[[-1, 0, 1, 2]]], dtype=torch.int32)
    bwd_s, cnt_s = qsa_prepare_routes_and_counts(
        r_single,
        torch.tensor([5], dtype=torch.int64),
        torch.tensor([0], dtype=torch.int32),
        translate=True,
        compute_counts=True,
        compact=True,
        sequence_lengths=torch.tensor([3], dtype=torch.int32),
        kv_rows=7,
    )
    assert cnt_s is not None and cnt_s.tolist() == [[2]]
    assert bwd_s[0, 0].tolist() == [5, 6, -1, -1]

    # 4. Empty rows==0 backward in _QsaSparseAttentionContigFn must return zero-shape grads without calling qsa_backward.
    monkeypatch.setattr(ops_qwen38, "_require_sm100_cuda", lambda *_a, **_kw: None)

    def _boom(*_a, **_kw):
        raise AssertionError("qsa_backward must not be called for rows == 0")

    monkeypatch.setattr(ops_qwen38, "qsa_backward", _boom)
    monkeypatch.setattr(ops_qwen38, "qwen38_qsa_gate_vjp", _boom)
    monkeypatch.setattr(
        ops_qwen38,
        "qwen38_qsa_fixed_sparse_contiguous_attention",
        lambda q, k, v, *_a, **_kw: (
            torch.empty_like(q),
            torch.empty_like(q),
            torch.empty(q.shape[:2], dtype=torch.float32, device=q.device),
        ),
    )
    q0 = torch.empty((0, 6, 256), dtype=torch.bfloat16, requires_grad=True)
    k0 = torch.empty((0, 1, 256), dtype=torch.bfloat16, requires_grad=True)
    v0 = torch.empty((0, 1, 256), dtype=torch.bfloat16, requires_grad=True)
    g0 = torch.empty((0, 6 * 256), dtype=torch.bfloat16, requires_grad=True)
    idx0 = torch.empty((0, 2051), dtype=torch.int32)
    out0 = ops.qwen38.qsa_sparse_attention_contiguous(q0, k0, v0, idx0, gate=g0)
    assert out0.shape == (0, 6, 256)
    out0.sum().backward()
    assert q0.grad is not None and q0.grad.shape == (0, 6, 256)
    assert k0.grad is not None and k0.grad.shape == (0, 1, 256)
    assert v0.grad is not None and v0.grad.shape == (0, 1, 256)
    assert g0.grad is not None and g0.grad.shape == (0, 6 * 256)


def test_p0_c09_qsa_indexer_rejects_underestimated_max_seq_len_and_cross_batch_segments(
    monkeypatch,
) -> None:
    """P0-C09: qsa_indexer rejects underestimated max_seq_len and cross-batch packed_seq_lens."""
    monkeypatch.setattr(ops_qwen38, "_require_sm100_cuda", lambda *_a, **_kw: None)

    pq = torch.zeros((1, 8, 512), dtype=torch.bfloat16)
    rk = torch.zeros((1, 8, 128), dtype=torch.bfloat16)
    cos = torch.ones((1, 8, 64), dtype=torch.bfloat16)
    sin = torch.zeros((1, 8, 64), dtype=torch.bfloat16)
    qw = torch.zeros((128,), dtype=torch.bfloat16)
    kw = torch.zeros((128,), dtype=torch.bfloat16)

    # Exact Codex counterexample: cu_seqlens=[0, 8], max_seq_len=4 must raise before allocation.
    cu = torch.tensor([0, 8], dtype=torch.int32)
    with pytest.raises(ValueError, match="max_seq_len"):
        ops.qwen38.qsa_indexer(pq, rk, cos, sin, qw, kw, cu_seqlens=cu, max_seq_len=4)

    # Unpacked max_seq_len < seq must also raise.
    with pytest.raises(ValueError, match="max_seq_len"):
        ops.qwen38.qsa_indexer(pq, rk, cos, sin, qw, kw, max_seq_len=4)

    # packed_seq_lens with underestimated max_seq_len must raise.
    with pytest.raises(ValueError, match="max_seq_len"):
        ops.qwen38.qsa_indexer(pq, rk, cos, sin, qw, kw, packed_seq_lens=[3, 5], max_seq_len=4)

    # Cross-batch segment in packed_seq_lens or cu_seqlens must raise.
    pq2 = torch.zeros((2, 4, 512), dtype=torch.bfloat16)
    rk2 = torch.zeros((2, 4, 128), dtype=torch.bfloat16)
    cos2 = torch.ones((2, 4, 64), dtype=torch.bfloat16)
    sin2 = torch.zeros((2, 4, 64), dtype=torch.bfloat16)
    with pytest.raises(ValueError, match="cross the batch dimension"):
        ops.qwen38.qsa_indexer(pq2, rk2, cos2, sin2, qw, kw, packed_seq_lens=[8])
    with pytest.raises(ValueError, match="cross the batch dimension"):
        ops.qwen38.qsa_indexer(
            pq2, rk2, cos2, sin2, qw, kw, cu_seqlens=torch.tensor([0, 8], dtype=torch.int32)
        )






