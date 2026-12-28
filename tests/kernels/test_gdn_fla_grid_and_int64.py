# Copyright (c) 2026 ByteDance Ltd. and/or its affiliates
# SPDX-License-Identifier: MIT

"""CPU unit & contract tests for GDN FLA full-chain chunking, varlen fail-fast, and EP safety."""

from __future__ import annotations

import pytest
import torch


class _RecordingFakeNative:
    """Mock pinned external FLA native module verifying B_chunk * HV <= 65,535 on every call."""

    RCP_LN2 = 1.4426950408889634

    def __init__(self) -> None:
        self.calls: list[tuple[str, int, int]] = []  # (op_name, num_seqs_or_batch, value_heads)

    def _record(self, op: str, batch_or_seqs: int, hv: int) -> None:
        assert batch_or_seqs * hv <= 65_535, (
            f"{op} exceeded gridDim.y limit: {batch_or_seqs} * {hv} = {batch_or_seqs * hv} > 65,535"
        )
        self.calls.append((op, batch_or_seqs, hv))

    def prepare_chunk_indices(self, cu_seqlens: torch.Tensor, chunk_size: int) -> torch.Tensor:
        cu_list = torch.Tensor.tolist(cu_seqlens.detach().cpu())
        assert cu_list[0] == 0, f"rebased cu_seqlens must start at 0, got {cu_list[0]}"
        pairs: list[list[int]] = []
        for seq_idx in range(len(cu_list) - 1):
            seq_len = cu_list[seq_idx + 1] - cu_list[seq_idx]
            n_chunks = (seq_len + chunk_size - 1) // chunk_size
            for c in range(n_chunks):
                pairs.append([seq_idx, c])
        return torch.tensor(pairs, dtype=torch.int32, device=cu_seqlens.device)

    def l2norm_fwd(self, x: torch.Tensor):
        b, _t, h, _k = x.shape
        self._record("l2norm_fwd", int(b), int(h))
        rstd = torch.rsqrt((x.float() ** 2).sum(-1, keepdim=True) + 1e-6)
        return (x.float() * rstd).to(x.dtype), rstd

    def l2norm_bwd(self, x_norm: torch.Tensor, rstd: torch.Tensor, dx_norm: torch.Tensor):
        b, _t, h, _k = x_norm.shape
        self._record("l2norm_bwd", int(b), int(h))
        return (dx_norm.float() * rstd).to(x_norm.dtype)

    def fused_beta_sigmoid(self, b_in: torch.Tensor, scale: float = 1.0):
        batch, _t, hv = b_in.shape
        self._record("fused_beta_sigmoid", int(batch), int(hv))
        return torch.sigmoid(b_in.float() * scale).to(b_in.dtype)

    def fused_beta_sigmoid_bwd(self, b_in: torch.Tensor, db_f: torch.Tensor, scale: float = 1.0):
        batch, _t, hv = b_in.shape
        self._record("fused_beta_sigmoid_bwd", int(batch), int(hv))
        return (db_f.float() * scale * 0.5).to(b_in.dtype)

    def chunk_local_cumsum(self, g, chunk_size=64, scale=1.0, cu_seqlens=None, chunk_indices=None):
        batch, _t, hv = g.shape
        seqs = (int(cu_seqlens.shape[0]) - 1) if cu_seqlens is not None else int(batch)
        if cu_seqlens is not None:
            assert int(batch) == 1
            assert int(cu_seqlens[0].item()) == 0
            assert int(cu_seqlens[-1].item()) == int(g.shape[1])
        self._record("chunk_local_cumsum", seqs, int(hv))
        return g.float() * float(scale)

    def gdn_gate_chunk_cumsum(
        self, g, A_log, chunk_size=64, scale=1.0, dt_bias=None, cu_seqlens=None, chunk_indices=None
    ):
        batch, _t, hv = g.shape
        seqs = (int(cu_seqlens.shape[0]) - 1) if cu_seqlens is not None else int(batch)
        if cu_seqlens is not None:
            assert int(batch) == 1
            assert int(cu_seqlens[0].item()) == 0
            assert int(cu_seqlens[-1].item()) == int(g.shape[1])
        self._record("gdn_gate_chunk_cumsum", seqs, int(hv))
        return (g.float() + dt_bias.float() + A_log.float()) * float(scale)

    def chunk_gated_delta_rule_bwd(
        self,
        *,
        q,
        k,
        v,
        g,
        beta,
        A,
        scale,
        initial_state,
        do,
        dht,
        cu_seqlens,
        chunk_indices,
        chunk_size,
        use_gate_in_kernel=False,
        g_input=None,
        A_log=None,
        dt_bias=None,
    ):
        del A, dht, chunk_indices, chunk_size
        batch, _t, hv, _vdim = v.shape
        seqs = (int(cu_seqlens.shape[0]) - 1) if cu_seqlens is not None else int(batch)
        if cu_seqlens is not None:
            assert int(batch) == 1
            assert int(cu_seqlens[0].item()) == 0
            assert int(cu_seqlens[-1].item()) == int(v.shape[1])
        if initial_state is not None:
            assert int(initial_state.shape[0]) == seqs
        self._record("chunk_gated_delta_rule_bwd", seqs, int(hv))

        dq = q * 2.0 + float(scale)
        dk = k * 3.0
        dv = do * 0.5 + v * 0.25
        db = beta * 0.75
        dg = g * 0.125 if not use_gate_in_kernel else (g_input.float() * 0.125 + g * 0.0625)
        if use_gate_in_kernel:
            # Small per-chunk increments in BF16-scale magnitude so FP32 accumulation is verified.
            dA_log = (do.float().sum(dim=(0, 1, 3)) * 1e-3).to(A_log.dtype)
            ddt_bias = (g_input.float().sum(dim=(0, 1)) * 1e-3).to(dt_bias.dtype)
        else:
            dA_log = None
            ddt_bias = None
        return dq, dk, dv, db, dg, None, dA_log, ddt_bias


class _RecordingFakeKktSolve:
    def __init__(self, calls: list[tuple[str, int, int]]) -> None:
        self.calls = calls

    def __getitem__(self, grid):
        def _call(**kwargs):
            assert 0 < int(grid[1]) <= 65_535, f"kkt_solve gridDim.y={grid[1]} > 65,535"
            self.calls.append(("kkt_solve", int(grid[0]), int(grid[1])))
            del kwargs

        return _call


def _patch_fla_backward_env(monkeypatch: pytest.MonkeyPatch, fake_native: _RecordingFakeNative) -> None:
    from invariant_kernel.kernels.gdn import fla_backward, sm100_backward

    monkeypatch.setattr(sm100_backward, "sm100_gdn_eligible", lambda *_a, **_kw: False)
    monkeypatch.setattr(fla_backward, "get_fla_chunk_backward", lambda *_a, **_kw: None)
    monkeypatch.setattr(fla_backward, "_fla_native", fake_native)
    monkeypatch.setattr(fla_backward, "_fla_kkt_solve", _RecordingFakeKktSolve(fake_native.calls))


def test_fla_chunk_vjp_dense_chunks_full_native_chain_within_grid_y_limit(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """P1-C2: fla_chunk_vjp chunks dense batch * HV > 65,535 across every external native.* call."""
    from invariant_kernel.kernels.gdn import fla_backward

    fake = _RecordingFakeNative()
    _patch_fla_backward_env(monkeypatch, fake)

    batch, tokens, heads, value_heads, width = 2500, 2, 1, 64, 2
    g_gen = torch.Generator().manual_seed(11)
    q = torch.randn((batch, tokens, heads, width), generator=g_gen, dtype=torch.bfloat16)
    k = torch.randn((batch, tokens, heads, width), generator=g_gen, dtype=torch.bfloat16)
    v = torch.randn((batch, tokens, value_heads, width), generator=g_gen, dtype=torch.bfloat16)
    g = torch.randn((batch, tokens, value_heads), generator=g_gen, dtype=torch.float32)
    beta = torch.randn((batch, tokens, value_heads), generator=g_gen, dtype=torch.float32)
    do = torch.randn((batch, tokens, value_heads, width), generator=g_gen, dtype=torch.bfloat16)
    init_state = torch.randn((batch, value_heads, width, width), generator=g_gen, dtype=torch.float32)

    dq, dk, dv, dg, db = fla_backward.fla_chunk_vjp(
        q, k, v, g, beta, do, init_state, cu_seqlens=None, chunk_size=64
    )

    by_op: dict[str, list[tuple[int, int]]] = {}
    for op, n_seq, hv in fake.calls:
        by_op.setdefault(op, []).append((n_seq, hv))

    # ceil(2500 / (65535 // 64)) = ceil(2500 / 1023) = 3 chunks for every native stage.
    for op in ("chunk_local_cumsum", "kkt_solve", "chunk_gated_delta_rule_bwd"):
        assert len(by_op[op]) == 3, f"{op} expected 3 chunks, got {by_op[op]}"
    assert sum(n for n, _ in by_op["chunk_local_cumsum"]) == batch
    assert sum(n for n, _ in by_op["chunk_gated_delta_rule_bwd"]) == batch
    for op in ("chunk_local_cumsum", "chunk_gated_delta_rule_bwd"):
        assert all(n * hv <= 65_535 for n, hv in by_op[op])

    # Numerical exactness of stitched chunk outputs.
    assert torch.equal(dq, (q * 2.0 + (width ** -0.5)).to(q.dtype))
    assert torch.equal(dk, (k * 3.0).to(k.dtype))
    assert torch.equal(dv, (do * 0.5 + v * 0.25).to(v.dtype))
    assert torch.allclose(dg, g * fake.RCP_LN2 * 0.125)
    assert torch.equal(db, (beta * 0.75).to(beta.dtype))


def test_fla_chunk_vjp_varlen_chunks_packed_docs_within_grid_y_limit(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """P1-C2: fla_chunk_vjp chunks varlen num_seqs * HV > 65,535 with rebased cu_seqlens."""
    from invariant_kernel.kernels.gdn import fla_backward

    fake = _RecordingFakeNative()
    _patch_fla_backward_env(monkeypatch, fake)

    num_seqs, heads, value_heads, width = 2500, 1, 64, 2
    # Include a couple of zero-length docs to ensure empty-doc boundaries stay exact.
    lens = [1 if (i % 100 != 0) else 0 for i in range(num_seqs)]
    cu_vals = [0]
    for ln in lens:
        cu_vals.append(cu_vals[-1] + ln)
    total_tokens = cu_vals[-1]
    cu = torch.tensor(cu_vals, dtype=torch.int32)

    g_gen = torch.Generator().manual_seed(17)
    q = torch.randn((1, total_tokens, heads, width), generator=g_gen, dtype=torch.bfloat16)
    k = torch.randn((1, total_tokens, heads, width), generator=g_gen, dtype=torch.bfloat16)
    v = torch.randn((1, total_tokens, value_heads, width), generator=g_gen, dtype=torch.bfloat16)
    g = torch.randn((1, total_tokens, value_heads), generator=g_gen, dtype=torch.float32)
    beta = torch.randn((1, total_tokens, value_heads), generator=g_gen, dtype=torch.float32)
    do = torch.randn((1, total_tokens, value_heads, width), generator=g_gen, dtype=torch.bfloat16)

    dq, dk, dv, dg, db = fla_backward.fla_chunk_vjp(
        q, k, v, g, beta, do, initial_state=None, cu_seqlens=cu, chunk_size=64
    )

    by_op: dict[str, list[tuple[int, int]]] = {}
    for op, n_seq, hv in fake.calls:
        by_op.setdefault(op, []).append((n_seq, hv))

    for op in ("chunk_local_cumsum", "kkt_solve", "chunk_gated_delta_rule_bwd"):
        assert len(by_op[op]) == 3
    assert sum(n for n, _ in by_op["chunk_gated_delta_rule_bwd"]) == num_seqs
    assert torch.equal(dq, (q * 2.0 + (width ** -0.5)).to(q.dtype))
    assert torch.equal(dk, (k * 3.0).to(k.dtype))
    assert torch.equal(dv, (do * 0.5 + v * 0.25).to(v.dtype))
    assert torch.allclose(dg, g * fake.RCP_LN2 * 0.125)
    assert torch.equal(db, (beta * 0.75).to(beta.dtype))


def test_fla_native_core_vjp_chunks_dense_and_varlen_and_accumulates_fp32(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """P1-C2: fla_native_core_vjp chunks every native.* call and accumulates dA_log/ddt_bias in FP32."""
    from invariant_kernel.kernels.gdn import fla_backward

    # --- Dense batch * HV > 65,535 ---
    fake_dense = _RecordingFakeNative()
    _patch_fla_backward_env(monkeypatch, fake_dense)

    batch, tokens, heads, value_heads, width = 2500, 2, 1, 64, 2
    g_gen = torch.Generator().manual_seed(23)
    q = torch.randn((batch, tokens, heads, width), generator=g_gen, dtype=torch.bfloat16)
    k = torch.randn((batch, tokens, heads, width), generator=g_gen, dtype=torch.bfloat16)
    v = torch.randn((batch, tokens, value_heads, width), generator=g_gen, dtype=torch.bfloat16)
    a = torch.randn((batch, tokens, value_heads), generator=g_gen, dtype=torch.bfloat16)
    b = torch.randn((batch, tokens, value_heads), generator=g_gen, dtype=torch.bfloat16)
    # Use BF16 A_log/dt_bias with many slices to prove accumulation occurs in FP32, not BF16.
    A_log = torch.randn((value_heads,), generator=g_gen, dtype=torch.bfloat16)
    dt_bias = torch.randn((value_heads,), generator=g_gen, dtype=torch.bfloat16)
    do = torch.full((batch, tokens, value_heads, width), 0.25, dtype=torch.bfloat16)

    dq, dk, dv, da, db, dA_log, ddt_bias = fla_backward.fla_native_core_vjp(
        q, k, v, a, b, A_log, dt_bias, do, initial_state=None, cu_seqlens=None, chunk_size=64
    )

    by_op: dict[str, list[tuple[int, int]]] = {}
    for op, n_seq, hv in fake_dense.calls:
        by_op.setdefault(op, []).append((n_seq, hv))

    for op in (
        "gdn_gate_chunk_cumsum",
        "kkt_solve",
        "chunk_gated_delta_rule_bwd",
        "fused_beta_sigmoid",
        "fused_beta_sigmoid_bwd",
    ):
        assert len(by_op[op]) == 3, f"{op} expected 3 chunks, got {by_op[op]}"
    assert len(by_op["l2norm_fwd"]) == 6  # q + k x 3 chunks
    assert len(by_op["l2norm_bwd"]) == 6
    assert sum(n for n, _ in by_op["gdn_gate_chunk_cumsum"]) == batch
    assert sum(n for n, _ in by_op["chunk_gated_delta_rule_bwd"]) == batch
    assert dq.shape == q.shape and dk.shape == k.shape and dv.shape == v.shape
    assert da.shape == a.shape and db.shape == b.shape
    assert dA_log.shape == A_log.shape and dA_log.dtype == A_log.dtype
    assert ddt_bias.shape == dt_bias.shape and ddt_bias.dtype == dt_bias.dtype

    # Verify FP32 accumulation of per-chunk dA_log / ddt_bias matches reference sum across 3 chunks.
    ref_dA = torch.zeros(value_heads, dtype=torch.float32)
    ref_ddt = torch.zeros(value_heads, dtype=torch.float32)
    for b0 in range(0, batch, 1023):
        b1 = min(batch, b0 + 1023)
        ref_dA += (do[b0:b1].float().sum(dim=(0, 1, 3)) * 1e-3).to(A_log.dtype).float()
        ref_ddt += (a[b0:b1].float().sum(dim=(0, 1)) * 1e-3).to(dt_bias.dtype).float()
    assert torch.equal(dA_log, ref_dA.to(A_log.dtype))
    assert torch.equal(ddt_bias, ref_ddt.to(dt_bias.dtype))

    # --- Varlen num_seqs * HV > 65,535 with 2D a/b inputs ---
    fake_varlen = _RecordingFakeNative()
    _patch_fla_backward_env(monkeypatch, fake_varlen)

    num_seqs = 2500
    cu = torch.arange(0, num_seqs + 1, dtype=torch.int32)
    qv = torch.randn((1, num_seqs, heads, width), generator=g_gen, dtype=torch.bfloat16)
    kv = torch.randn((1, num_seqs, heads, width), generator=g_gen, dtype=torch.bfloat16)
    vv = torch.randn((1, num_seqs, value_heads, width), generator=g_gen, dtype=torch.bfloat16)
    av = torch.randn((num_seqs, value_heads), generator=g_gen, dtype=torch.bfloat16)
    bv = torch.randn((num_seqs, value_heads), generator=g_gen, dtype=torch.bfloat16)
    dov = torch.randn((1, num_seqs, value_heads, width), generator=g_gen, dtype=torch.bfloat16)

    dq_v, dk_v, dv_v, da_v, db_v, dA_v, ddt_v = fla_backward.fla_native_core_vjp(
        qv, kv, vv, av, bv, A_log, dt_bias, dov, initial_state=None, cu_seqlens=cu, chunk_size=64
    )
    by_op_v: dict[str, list[tuple[int, int]]] = {}
    for op, n_seq, hv in fake_varlen.calls:
        by_op_v.setdefault(op, []).append((n_seq, hv))
    for op in ("gdn_gate_chunk_cumsum", "kkt_solve", "chunk_gated_delta_rule_bwd"):
        assert len(by_op_v[op]) == 3
    assert sum(n for n, _ in by_op_v["chunk_gated_delta_rule_bwd"]) == num_seqs
    assert dq_v.shape == qv.shape and da_v.shape == av.shape and db_v.shape == bv.shape
    assert dA_v.shape == A_log.shape and ddt_v.shape == dt_bias.shape


def test_gdn_fla_wrappers_fail_fast_on_cu_seqlens_with_batch_gt_1() -> None:
    """P2: all 4 GDN FLA wrappers raise ValueError when cu_seqlens is provided with B != 1."""
    from invariant_kernel.kernels.gdn.fla.chunk_scaled_dot_kkt import chunk_scaled_dot_kkt_fwd
    from invariant_kernel.kernels.gdn.fla.cumsum import (
        chunk_local_cumsum,
        chunk_local_cumsum_scalar,
    )
    from invariant_kernel.kernels.gdn.fla.solve_tril import solve_tril
    from invariant_kernel.kernels.gdn.fla.wy_fast import recompute_w_u_fwd

    cu = torch.tensor([0, 4, 8], dtype=torch.int32)

    k = torch.empty((2, 8, 2, 16), dtype=torch.bfloat16)
    v = torch.empty((2, 8, 4, 16), dtype=torch.bfloat16)
    beta = torch.empty((2, 8, 4), dtype=torch.float32)
    g = torch.empty((2, 8, 4), dtype=torch.float32)
    A = torch.empty((2, 8, 4, 64), dtype=torch.float32)

    with pytest.raises(ValueError, match="batch size 1"):
        chunk_scaled_dot_kkt_fwd(k, g=g, beta=beta, cu_seqlens=cu)
    with pytest.raises(ValueError, match="batch size 1"):
        solve_tril(A, cu_seqlens=cu)
    with pytest.raises(ValueError, match="batch size 1"):
        chunk_local_cumsum_scalar(g, chunk_size=64, cu_seqlens=cu)
    with pytest.raises(ValueError, match="batch size 1"):
        chunk_local_cumsum(g, chunk_size=64, cu_seqlens=cu)
    with pytest.raises(ValueError, match="batch size 1"):
        recompute_w_u_fwd(k, v, beta, g, A, cu_seqlens=cu)


def test_ep_all2all_fc1_avail_and_p2_box_cursor_safety_guards() -> None:
    """R2-P0-9/P0-10/P1-21/P1-22: EP checkpoint side-channel, group-MIN HBM, physical save budget, and STE parity."""
    from pathlib import Path

    from invariant_kernel.kernels.common.checkpoint_frame import active_checkpoint_frame
    from invariant_kernel.kernels.common.moe import ep_all2all

    ep_path = (
        Path(__file__).resolve().parents[2]
        / "src"
        / "invariant_kernel"
        / "kernels"
        / "common"
        / "moe"
        / "ep_all2all.py"
    )
    src = ep_path.read_text(encoding="utf-8")
    assert "elif ep_size <= 1 and local_avail is not None:" in src

    # 1. R2-P0-9: Two same-shaped autograd Functions in one non-reentrant checkpoint frame under
    #    selective + repeated retain_graph=True backward never cross-associate or stall cursor.
    consumed: list[tuple[str, int, int]] = []  # (layer_tag, payload_layer_id, payload_gid)

    class _DualLayerSideChannelFn(torch.autograd.Function):
        @staticmethod
        def forward(ctx, x: torch.Tensor, layer_id: int) -> torch.Tensor:
            mode, frame = active_checkpoint_frame()
            ctx.layer_id = layer_id
            if mode == 1 and frame is not None:
                ctx._ep_fc1_side_box = ep_all2all._ep_ckpt_fc1_register_pass1(
                    frame, num_waves=2
                )
            elif mode == 2 and frame is not None:
                gid = ep_all2all._current_ep_autograd_gid()
                tag_t0 = torch.tensor([layer_id, gid, 0], dtype=torch.int64)
                tag_t1 = torch.tensor([layer_id, gid, 1], dtype=torch.int64)
                delivered = ep_all2all._ep_ckpt_fc1_deliver_pass2(frame, [tag_t0, tag_t1])
                assert delivered is True
            ctx.save_for_backward(x * 1.0)
            return x * (2.0 + layer_id)

        @staticmethod
        def backward(ctx, grad_out: torch.Tensor):
            (_x,) = ctx.saved_tensors
            payload = ep_all2all._ep_ckpt_fc1_consume_backward(
                getattr(ctx, "_ep_fc1_side_box", None), expected_waves=2
            )
            assert payload is not None and len(payload) == 2
            gid = ep_all2all._current_ep_autograd_gid()
            assert int(payload[0][0].item()) == ctx.layer_id
            assert int(payload[0][1].item()) == gid
            assert int(payload[1][0].item()) == ctx.layer_id
            assert int(payload[1][1].item()) == gid
            consumed.append((f"L{ctx.layer_id}", int(payload[0][0].item()), gid))
            return grad_out * (2.0 + ctx.layer_id), None

    x0 = torch.randn(4, requires_grad=True)
    x1 = torch.randn(4, requires_grad=True)

    def _two_layer_block(t0: torch.Tensor, t1: torch.Tensor):
        o0 = _DualLayerSideChannelFn.apply(t0, 0)
        o1 = _DualLayerSideChannelFn.apply(t1, 1)
        return o0, o1

    out0, out1 = torch.utils.checkpoint.checkpoint(
        _two_layer_block, x0, x1, use_reentrant=False
    )
    # Selective bwd #1: consume ONLY L1 (leaves L0 box unconsumed from gid=0!)
    out1.sum().backward(retain_graph=True)
    # Selective bwd #2: consume ONLY L0 (gid=1 must NOT stall on L0's leftover gid=0 box!)
    out0.sum().backward(retain_graph=True)
    # Full bwd #3: consume BOTH L1 and L0 (gid=2)
    (out0 + out1).sum().backward()
    assert [tag for tag, _, _ in consumed] == ["L1", "L0", "L1", "L0"]
    assert all(lid == int(tag[1:]) for tag, lid, _ in consumed)
    # Verify mismatched wave-count fails closed.
    class _FakeFrame:
        weak_holders = [object()]
        recomp_counter = {42: 1}

    ff = _FakeFrame()
    box = ep_all2all._ep_ckpt_fc1_register_pass1(ff, num_waves=2)
    with pytest.raises(RuntimeError, match="wave-count mismatch"):
        ep_all2all._ep_ckpt_fc1_deliver_pass2(ff, [torch.zeros(1)], gid=42)
    with pytest.raises(RuntimeError, match="backward wave-count mismatch"):
        ep_all2all._ep_ckpt_fc1_consume_backward(box, expected_waves=3, gid=42)

    # 2. R2-P0-10: Heterogeneous/MIG EP ranks compute group-wide MIN total_memory_bytes so
    #    save_uniq_cap & save_x_uniq are 100% uniform across ranks.
    gib = 1024**3
    cap_178 = ep_all2all._effective_stream_max_save_uniq_tokens(
        fp8_w8a8=False, fp8_backward=False, top_k=8, hidden=6144, ep_size=8,
        total_memory_bytes=int(178 * gib),
    )
    cap_80 = ep_all2all._effective_stream_max_save_uniq_tokens(
        fp8_w8a8=False, fp8_backward=False, top_k=8, hidden=6144, ep_size=8,
        total_memory_bytes=int(80 * gib),
    )
    assert cap_80 < cap_178
    min_hbm_bytes = min(178 * gib, 80 * gib)
    assert (
        ep_all2all._effective_stream_max_save_uniq_tokens(
            fp8_w8a8=False, fp8_backward=False, top_k=8, hidden=6144, ep_size=8,
            total_memory_bytes=min_hbm_bytes,
        )
        == cap_80
    )
    assert "min_total_mib = min(shm.exchange(local_total_mib))" in src
    assert "total_memory_bytes=(ws.group_total_memory_bytes or None)" in src
    assert "all_save_decisions = ws.shm.exchange(1 if save_x_uniq else 0)" in src

    # 3. R2-P1-21: Physical m_wave_total save_x_uniq budget never underestimates BF16 x_uniq capacity.
    m_1m = 1_048_576
    est_bf16_1m = ep_all2all._estimate_stream_save_x_uniq_bytes(
        m_1m, hidden=6144, top_k=8, ep_size=8, fp8_w8a8=False, exact_recv_bounds=False
    )
    physical_x_uniq_only = m_1m * 6144 * 2  # 12.0 GiB
    assert est_bf16_1m >= physical_x_uniq_only, (
        f"Physical save_x_uniq estimate {est_bf16_1m} underestimated 12 GiB x_uniq ({physical_x_uniq_only})"
    )
    est_exact_1m = ep_all2all._estimate_stream_save_x_uniq_bytes(
        m_1m, hidden=6144, top_k=8, ep_size=8, fp8_w8a8=False, exact_recv_bounds=True
    )
    assert est_exact_1m < est_bf16_1m

    # 4. R2-P1-22: Recompute path prequantization matches forward fp8_w8a8 (not backward flag).
    assert "prequant_fp8=bool(fp8_w8a8 and used_quack)" in src
    assert "fp8_w8a8=bool(getattr(ctx, \"fp8_w8a8\", False))" in src


def test_r2_p0_11_cs_rows_and_fla_recurrent_stride_and_sm100_compile_cpu(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """R2-P0-11: cs_rows contiguity/empty-map fail-fast, FLA stride_indices_tok, and SM100 compile."""
    import triton
    from triton.backends.compiler import GPUTarget
    from triton.compiler import ASTSource, compile as triton_compile

    from invariant_kernel.kernels.gdn.cs_rows import _cs_rows_kernel, cs_resolve_rows
    from invariant_kernel.kernels.gdn.fla import (
        fused_recurrent as fr_mod,
        fused_sigmoid_gating as fsg_mod,
    )

    # 1. cs_resolve_rows: empty map_n with non-empty slots raises ValueError; strided views return None.
    with pytest.raises(ValueError, match="non-empty slot2row"):
        cs_resolve_rows(torch.tensor([0, 1], dtype=torch.int32), torch.empty((0,), dtype=torch.int64))
    z_i64, z_i32 = cs_resolve_rows(
        torch.empty((0,), dtype=torch.int32), torch.empty((0,), dtype=torch.int64)
    )
    assert z_i64.numel() == 0 and z_i32.numel() == 0
    assert (
        cs_resolve_rows(
            torch.arange(4, dtype=torch.int32)[::2], torch.arange(4, dtype=torch.int64)
        )
        is None
    )
    assert (
        cs_resolve_rows(
            torch.arange(2, dtype=torch.int32), torch.arange(4, dtype=torch.int64)[::2]
        )
        is None
    )

    # 2. FLA wrappers reject invalid ssm_state_indices rank/len and forward true stride_indices_tok.
    captured_fr: list[dict] = []
    captured_fsg: list[dict] = []

    class _SpyKernel:
        def __init__(self, sink: list[dict]) -> None:
            self._sink = sink

        def __getitem__(self, grid):
            def _launch(**kwargs):
                self._sink.append({"grid": grid, **kwargs})

            return _launch

    monkeypatch.setattr(fr_mod, "fused_recurrent_gated_delta_rule_fwd_kernel", _SpyKernel(captured_fr))
    monkeypatch.setattr(
        fsg_mod, "fused_sigmoid_gating_delta_rule_update_kernel", _SpyKernel(captured_fsg)
    )
    q = torch.zeros((2, 3, 2, 16), dtype=torch.bfloat16)
    k = torch.zeros((2, 3, 2, 16), dtype=torch.bfloat16)
    v = torch.zeros((2, 3, 4, 16), dtype=torch.bfloat16)
    g = torch.zeros((2, 3, 4), dtype=torch.float32)
    beta = torch.zeros((2, 3, 4), dtype=torch.float32)
    h0 = torch.zeros((8, 4, 16, 16), dtype=torch.float32)
    # Strided 2D state indices with token stride == 2 (sliced along dim 1).
    idx_base = torch.ones((2, 6), dtype=torch.int32)
    idx_strided = idx_base[:, ::2]
    assert idx_strided.stride() == (6, 2)

    fr_mod.fused_recurrent_gated_delta_rule_fwd(
        q, k, v, g, beta, 0.25, h0, ssm_state_indices=idx_strided
    )
    assert captured_fr[-1]["stride_indices_seq"] == 6
    assert captured_fr[-1]["stride_indices_tok"] == 2
    assert captured_fr[-1]["num_init_states"] == 8
    assert captured_fr[-1]["num_final_states"] == 8

    # 1D state indices must set stride_indices_tok == 0.
    fr_mod.fused_recurrent_gated_delta_rule_fwd(
        q, k, v, g, beta, 0.25, h0, ssm_state_indices=torch.ones((2,), dtype=torch.int32)
    )
    assert captured_fr[-1]["stride_indices_tok"] == 0

    with pytest.raises(ValueError, match="1D or 2D"):
        fr_mod.fused_recurrent_gated_delta_rule_fwd(
            q, k, v, g, beta, 0.25, h0, ssm_state_indices=torch.ones((2, 1, 1), dtype=torch.int32)
        )

    A_log = torch.zeros((4,), dtype=torch.float32)
    dt_bias = torch.zeros((4,), dtype=torch.float32)
    a = torch.zeros((2, 3, 4), dtype=torch.bfloat16)
    b = torch.zeros((2, 3, 4), dtype=torch.bfloat16)
    fsg_mod.fused_sigmoid_gating_delta_rule_update(
        A_log, a, b, dt_bias, q, k, v, initial_state=h0, ssm_state_indices=idx_strided
    )
    assert captured_fsg[-1]["stride_indices_seq"] == 6
    assert captured_fsg[-1]["stride_indices_tok"] == 2
    assert captured_fsg[-1]["num_init_states"] == 8

    # 3. Offline SM100 Triton compilation proves _cs_rows_kernel and both FLA kernels compile cleanly
    #    with non-unit stride_indices_tok=3 genuinely folded into pointer arithmetic.
    target = GPUTarget("cuda", 100, 32)
    c_cs = triton_compile(
        ASTSource(
            fn=_cs_rows_kernel,
            signature={
                "slots_ptr": "*i32",
                "map_ptr": "*i64",
                "rows_ptr": "*i64",
                "rows32_ptr": "*i32",
                "n": "i64",
                "map_n": "i64",
            },
            constexprs={"BLK": 64},
        ),
        target=target,
        options={"num_warps": 4},
    )
    assert len(c_cs.asm["ptx"]) > 0

    # Reload real Triton JIT functions cleanly (before monkeypatch teardown) via original .fn
    monkeypatch.undo()
    c_fr = triton_compile(
        ASTSource(
            fn=fr_mod.fused_recurrent_gated_delta_rule_fwd_kernel.fn,
            signature={
                "q": "*bf16", "k": "*bf16", "v": "*bf16", "g": "*fp32", "beta": "*fp32",
                "o": "*bf16", "h0": "*fp32", "ht": "*fp32", "cu_seqlens": "*i32",
                "ssm_state_indices": "*i32", "num_accepted_tokens": "constexpr", "scale": "fp32",
                "N": "i64", "T": "i64", "num_init_states": "i64", "num_final_states": "i64",
                "num_indices_cols": "i64",
            },
            constexprs={
                "num_accepted_tokens": None,
                "B": 1, "H": 4, "HV": 8, "K": 128, "V": 128, "BK": 128, "BV": 32,
                "stride_init_state_token": 131072, "stride_final_state_token": 131072,
                "stride_indices_seq": 64, "stride_indices_tok": 3,
                "USE_INITIAL_STATE": True, "INPLACE_FINAL_STATE": True,
                "IS_BETA_HEADWISE": False, "USE_QK_L2NORM_IN_KERNEL": True,
                "IS_VARLEN": True, "IS_CONTINUOUS_BATCHING": True,
                "IS_SPEC_DECODING": False, "IS_KDA": False,
            },
        ),
        target=target,
        options={"num_warps": 1, "num_stages": 3},
    )
    assert len(c_fr.asm["ptx"]) > 0 and "c3_i64" in c_fr.asm["ttir"]

    c_fsg = triton_compile(
        ASTSource(
            fn=fsg_mod.fused_sigmoid_gating_delta_rule_update_kernel.fn,
            signature={
                "A_log": "*fp32", "a": "*bf16", "b": "*bf16", "dt_bias": "*fp32",
                "beta": "fp32", "threshold": "fp32", "q": "*bf16", "k": "*bf16",
                "v": "*bf16", "o": "*bf16", "h0": "*fp32", "ht": "*fp32",
                "cu_seqlens": "*i32", "ssm_state_indices": "*i32",
                "num_accepted_tokens": "constexpr", "scale": "fp32",
                "N": "i64", "T": "i64", "num_init_states": "i64", "num_final_states": "i64",
                "num_indices_cols": "i64",
            },
            constexprs={
                "num_accepted_tokens": None,
                "B": 1, "H": 4, "HV": 8, "K": 128, "V": 128, "BK": 128, "BV": 32,
                "stride_init_state_token": 131072, "stride_final_state_token": 131072,
                "stride_indices_seq": 64, "stride_indices_tok": 3,
                "USE_INITIAL_STATE": True, "INPLACE_FINAL_STATE": True,
                "USE_QK_L2NORM_IN_KERNEL": True, "IS_VARLEN": True,
                "IS_CONTINUOUS_BATCHING": True, "IS_SPEC_DECODING": False, "IS_KDA": False,
            },
        ),
        target=target,
        options={"num_warps": 4, "num_stages": 3},
    )
    assert len(c_fsg.asm["ptx"]) > 0 and "c3_i64" in c_fsg.asm["ttir"]


def test_r2_p1_25_fla_backward_varlen_host_boundaries_capture_guard_and_degradation_cpu(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """R2-P1-25: precomputed cu_seqlens_host avoids sync; missing host fails under capture & emits telemetry."""
    from invariant_kernel.kernels.common import degradation as deg_mod
    from invariant_kernel.kernels.gdn import fla_backward

    fake = _RecordingFakeNative()
    _patch_fla_backward_env(monkeypatch, fake)

    num_seqs, heads, value_heads, width = 2500, 1, 64, 2
    cu_vals = list(range(num_seqs + 1))

    class _NoToListTensor(torch.Tensor):
        @staticmethod
        def __new__(cls, data: torch.Tensor):
            return torch.Tensor._make_subclass(cls, data, require_grad=False)

        def tolist(self):
            raise AssertionError("cu_seqlens.tolist() must not run when cu_seqlens_host is provided")

    cu_guarded = _NoToListTensor(torch.tensor(cu_vals, dtype=torch.int32))
    q = torch.randn((1, num_seqs, heads, width), dtype=torch.bfloat16)
    k = torch.randn((1, num_seqs, heads, width), dtype=torch.bfloat16)
    v = torch.randn((1, num_seqs, value_heads, width), dtype=torch.bfloat16)
    g = torch.randn((1, num_seqs, value_heads), dtype=torch.float32)
    beta = torch.randn((1, num_seqs, value_heads), dtype=torch.float32)
    do = torch.randn((1, num_seqs, value_heads, width), dtype=torch.bfloat16)

    # Passing cu_seqlens_host executes zero-sync chunking cleanly.
    grads = fla_backward.fla_chunk_vjp(
        q, k, v, g, beta, do, None, cu_seqlens=cu_guarded, chunk_size=64, cu_seqlens_host=cu_vals
    )
    assert len(grads) == 5

    # Without cu_seqlens_host on a CUDA tensor: capture raises RuntimeError; non-capture records degradation.
    class _FakeCudaCu:
        is_cuda = True

        def detach(self):
            return self

        def cpu(self):
            return torch.tensor(cu_vals, dtype=torch.int32)

    monkeypatch.setattr(torch.cuda, "is_current_stream_capturing", lambda: True)
    with pytest.raises(RuntimeError, match="requires precomputed cu_seqlens_host under CUDA Graph capture"):
        fla_backward._resolve_fla_varlen_chunk_boundaries(
            _FakeCudaCu(),
            num_seqs=num_seqs,
            total_tokens=num_seqs,
            max_seqs=1023,
            cu_seqlens_host=None,
            op_name="fla_chunk_vjp",
        )

    deg_mod.reset_degradations()
    try:
        monkeypatch.setattr(torch.cuda, "is_current_stream_capturing", lambda: False)
        resolved = fla_backward._resolve_fla_varlen_chunk_boundaries(
            _FakeCudaCu(),
            num_seqs=num_seqs,
            total_tokens=num_seqs,
            max_seqs=1023,
            cu_seqlens_host=None,
            op_name="fla_chunk_vjp",
        )
        assert resolved == cu_vals
        snap = deg_mod.snapshot_degradations()
        assert any(r["full_code"] == "gdn/fla_backward_varlen_chunk_host_sync" for r in snap)
    finally:
        deg_mod.reset_degradations()


def test_r2_p1_24_gemma4_swa_and_fp8_col_quant_1d_grid_and_sm100_compile_cpu(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """R2-P1-24: Gemma4 fused SWA and FP8 col-quant Triton fallbacks flatten onto 1D gridDim.x."""
    import contextlib
    from triton.backends.compiler import GPUTarget
    from triton.compiler import ASTSource, compile as triton_compile

    from invariant_kernel.kernels.common.fp8 import backward as fp8_bwd
    from invariant_kernel.kernels.gemma4.swa import fused as swa_fused

    # 1. Offline SM100 Triton compilation of both flattened 1D kernels.
    target = GPUTarget("cuda", 100, 32)
    c_swa = triton_compile(
        ASTSource(
            fn=swa_fused._gemma4_swa_fused_canonical,
            signature={
                "Q": "*bf16", "K": "*bf16", "V": "*bf16", "O": "*bf16", "LSE": "*fp32",
                "stride_qb": "i64", "stride_qh": "i64", "stride_qq": "i64", "stride_qd": "i64",
                "stride_kb": "i64", "stride_kh": "i64", "stride_kk": "i64", "stride_kd": "i64",
                "stride_vb": "i64", "stride_vh": "i64", "stride_vk": "i64", "stride_vd": "i64",
                "stride_ob": "i64", "stride_oh": "i64", "stride_oq": "i64", "stride_od": "i64",
                "stride_lb": "i64", "stride_lh": "i64", "stride_lq": "i64",
                "query_start": "i32", "q_len": "i32", "kv_len": "i32",
            },
            constexprs={"NUM_REGION_SLOTS": 9, "BLOCK_M": 32, "BLOCK_Q": 16},
        ),
        target=target,
        options={"num_warps": 4, "num_stages": 3},
    )
    assert len(c_swa.asm["ptx"]) > 0

    for transp, bc in ((False, 64), (True, 32)):
        c_fp8 = triton_compile(
            ASTSource(
                fn=fp8_bwd._fp8_col_quant_128x1_triton_kernel,
                signature={
                    "X_ptr": "*bf16", "Q_ptr": "*fp8e4nv", "S_ptr": "*i32",
                    "M": "i64", "C": "i64", "M_PAD": "i64",
                    "stride_xm": "i64", "stride_xc": "i64", "stride_q0": "i64", "stride_s_outer": "i64",
                },
                constexprs={"BLOCK_C": bc, "TRANSPOSE": transp, "USE_UE8M0": True},
            ),
            target=target,
            options={"num_warps": 4},
        )
        assert len(c_fp8.asm["ptx"]) > 0

    # 2. Verify launch grids at B=8192 (batch*8=65536) and C=4,194,304 use 1D gridDim.x (gridDim.y==1).
    swa_grids: list[tuple[int, ...]] = []
    fp8_grids: list[tuple[int, ...]] = []

    class _GridRecorder:
        def __init__(self, sink: list[tuple[int, ...]]) -> None:
            self._sink = sink

        def __getitem__(self, grid):
            self._sink.append(tuple(int(g) for g in grid))
            return lambda *_a, **_kw: None

    monkeypatch.setattr(swa_fused, "require_supported_cuda_device", lambda _d: None)
    monkeypatch.setattr(torch.cuda, "device", lambda _d: contextlib.nullcontext())
    monkeypatch.setattr(swa_fused, "_gemma4_swa_fused_canonical", _GridRecorder(swa_grids))
    # Zero-stride expanded views avoid allocating multi-GiB RAM on CPU while preserving exact shapes.
    q_big = torch.empty((1, 16, 2, 256), dtype=torch.bfloat16).expand(8192, 16, 2, 256)
    k_big = torch.empty((1, 8, 3, 256), dtype=torch.bfloat16).expand(8192, 8, 3, 256)
    v_big = torch.empty((1, 8, 3, 256), dtype=torch.bfloat16).expand(8192, 8, 3, 256)
    out_big = torch.empty((1, 16, 2, 256), dtype=torch.bfloat16)
    lse_big = torch.empty((1, 16, 2), dtype=torch.float32)
    monkeypatch.setattr(torch, "empty_like", lambda _t: out_big)
    monkeypatch.setattr(torch, "empty", lambda *_a, **_kw: lse_big)
    swa_fused.gemma4_swa_contiguous_fused_forward(q_big, k_big, v_big, query_start=0)
    assert swa_grids == [(8192 * 8,)], f"Expected 1D grid (65536,), got {swa_grids}"

    monkeypatch.undo()
    monkeypatch.setattr(torch.cuda, "device", lambda _d: contextlib.nullcontext())
    monkeypatch.setattr(fp8_bwd, "_is_sm100_cached", lambda _d: False)
    monkeypatch.setattr(fp8_bwd, "_fp8_col_quant_128x1_triton_kernel", _GridRecorder(fp8_grids))

    class _FakeCuda2D:
        ndim = 2
        shape = (128, 4_194_304)
        dtype = torch.bfloat16
        is_cuda = True
        device = torch.device("cpu")

        def is_contiguous(self):
            return True

        def data_ptr(self):
            return 16

        def stride(self, dim):
            return 4_194_304 if dim == 0 else 1

    monkeypatch.setattr(
        torch,
        "empty",
        lambda shape, **_kw: type("_Buf", (), {"stride": lambda self, d: shape[1] if d == 0 else 1})(),
    )
    monkeypatch.setattr(
        torch,
        "empty_strided",
        lambda shape, strides, **_kw: type("_SBuf", (), {"stride": lambda self, d: strides[d]})(),
    )
    fp8_bwd.fp8_quantize_col_128x1_packed(_FakeCuda2D(), use_ue8m0=True)  # type: ignore[arg-type]
    fp8_bwd.fp8_quantize_col_128x1_transposed_packed(_FakeCuda2D(), use_ue8m0=True)  # type: ignore[arg-type]
    assert fp8_grids == [(65_536,), (131_072,)], f"Expected 1D grids, got {fp8_grids}"


def test_r2_p1_26_qsa_paged_decode_no_65535_row_cutoff_cpu(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """R2-P1-26: QSA warp-MMA decode stays uniformly selected at rows=65534, 65535, and 65536."""
    from pathlib import Path

    cute_fwd_path = (
        Path(__file__).resolve().parents[2]
        / "src"
        / "invariant_kernel"
        / "kernels"
        / "qwen38"
        / "qsa"
        / "cute_fwd.py"
    )
    src = cute_fwd_path.read_text(encoding="utf-8")
    assert "rows <= 65535" not in src
    assert "rows <= num_reqs * 4" in src

    try:
        from invariant_kernel.kernels.qwen38.qsa import cute_fwd
    except ImportError:
        return

    selected_routes: list[tuple[int, str]] = []
    monkeypatch.setattr(torch.cuda, "set_device", lambda _d: None)
    monkeypatch.setattr(cute_fwd, "sm_count", lambda _d: 148)
    monkeypatch.setattr(
        cute_fwd,
        "_get_dummies",
        lambda _dev, _hq, _hkv: (None,) * 11,
    )
    monkeypatch.setattr(
        cute_fwd,
        "_compile_qsa_cute_decode_warp_mma",
        lambda *_a, **_kw: lambda rows, *_r: selected_routes.append((int(rows), "warp_mma")),
    )
    monkeypatch.setattr(
        cute_fwd,
        "_compile_qsa_cute_classify",
        lambda *_a, **_kw: (_ for _ in ()).throw(
            AssertionError("rows=65536 decode workload must stay on warp_mma, not jump to classify")
        ),
    )

    kc = torch.zeros((4, 16, 1, 256), dtype=torch.bfloat16)
    vc = torch.zeros((4, 16, 1, 256), dtype=torch.bfloat16)
    q_one = torch.zeros((1, 6, 256), dtype=torch.bfloat16)
    out_one = torch.zeros((1, 6, 256), dtype=torch.bfloat16)
    idx_one = torch.zeros((1, cute_fwd.QWEN38_QSA_FWD_TOPK), dtype=torch.int32)
    bt_one = torch.zeros((1, 2), dtype=torch.int32)
    monkeypatch.setattr(cute_fwd, "_is_compact_3d", lambda _t: True)

    for rows in (65_534, 65_535, 65_536):
        q = q_one.expand(rows, 6, 256)
        out = out_one.expand(rows, 6, 256)
        idx = idx_one.expand(rows, cute_fwd.QWEN38_QSA_FWD_TOPK)
        bt = bt_one.expand(rows, 2)
        t2r = torch.arange(rows, dtype=torch.int32)
        ok = cute_fwd.try_qwen38_qsa_cute_paged_forward(
            q, kc, vc, idx, bt, t2r, out, scale=1.0 / 16.0
        )
        assert ok is True
    assert selected_routes == [
        (65_534, "warp_mma"),
        (65_535, "warp_mma"),
        (65_536, "warp_mma"),
    ]


def test_r2_p2_3_precompile_inkling2_and_glm5_cover_all_routing_scan_block_t_cpu() -> None:
    """R2-P2-3: precompile_kernels MoE fwd_ms covers every reachable BLOCK_T in {2, 4, 8, 16, 32}."""
    import ast
    from pathlib import Path
    import triton

    precompile_path = Path(__file__).resolve().parents[2] / "tools" / "precompile_kernels.py"
    tree = ast.parse(precompile_path.read_text(encoding="utf-8"))
    found_fwd_ms: list[tuple[int, ...]] = []
    for node in ast.walk(tree):
        if isinstance(node, ast.Assign):
            for target in node.targets:
                if isinstance(target, ast.Name) and target.id == "fwd_ms":
                    if isinstance(node.value, ast.Tuple):
                        vals = tuple(
                            int(elt.value)
                            for elt in node.value.elts
                            if isinstance(elt, ast.Constant) and isinstance(elt.value, int)
                        )
                        if 4096 in vals:
                            found_fwd_ms.append(vals)
    assert len(found_fwd_ms) >= 2
    for vals in found_fwd_ms:
        assert 256 in vals and 1024 in vals, f"Missing intermediate scan sizes in fwd_ms={vals}"
        block_ts = set()
        for m in vals:
            tpb = 64 if m <= 2048 else 128
            n_tiles = triton.cdiv(m, tpb)
            block_ts.add(min(32, max(2, triton.next_power_of_2(n_tiles))))
        assert block_ts == {2, 4, 8, 16, 32}, f"Incomplete scan BLOCK_T coverage: {block_ts}"


def test_r3_p0_7_and_p1_15_fla_recurrent_dim1_and_replay_capture_guards(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """R3-P0-7 & R3-P1-15: 2D ssm_state_indices dim-1 < T & short num_accepted_tokens fail fast; replay uses capture guard."""
    import torch

    from invariant_kernel.kernels.gdn import fla_backward
    from invariant_kernel.kernels.gdn.fla import fused_recurrent, fused_sigmoid_gating

    B, T, H, HV, K, V = 2, 4, 2, 2, 16, 16
    q = torch.zeros((B, T, H, K))
    k = torch.zeros((B, T, H, K))
    v = torch.zeros((B, T, HV, V))
    g = torch.zeros((B, T, HV))
    beta = torch.ones((B, T, HV))
    h0 = torch.zeros((8, HV, V, K))

    # 2D ssm_state_indices with dim-1 < T must fail fast before kernel launch.
    bad_idx = torch.ones((B, T - 1), dtype=torch.int64)
    with pytest.raises(ValueError, match="dim-1"):
        fused_recurrent.fused_recurrent_gated_delta_rule_fwd(
            q, k, v, g, beta, scale=1.0, initial_state=h0, ssm_state_indices=bad_idx
        )
    with pytest.raises(ValueError, match="dim-1"):
        fused_sigmoid_gating.fused_sigmoid_gating_delta_rule_update(
            torch.zeros(HV),
            torch.zeros((B, T, HV)),
            torch.zeros((B, T, HV)),
            torch.zeros(HV),
            q,
            k,
            v,
            initial_state=h0,
            ssm_state_indices=bad_idx,
        )

    # Short num_accepted_tokens (< N) must fail fast.
    good_idx = torch.ones((B, T), dtype=torch.int64)
    bad_acc = torch.ones((B - 1,), dtype=torch.int64)
    with pytest.raises(ValueError, match="num_accepted_tokens"):
        fused_recurrent.fused_recurrent_gated_delta_rule_fwd(
            q, k, v, g, beta, scale=1.0, initial_state=h0, ssm_state_indices=good_idx, num_accepted_tokens=bad_acc
        )

    # R3-P1-15: fla_chunk_vjp_replay routes through _resolve_fla_varlen_chunk_boundaries (accepting cu_seqlens_host).
    called_host: list[object] = []

    def _fake_resolve(cu, *, num_seqs, total_tokens, max_seqs, cu_seqlens_host, op_name):
        called_host.append((op_name, cu_seqlens_host))
        raise RuntimeError("capture-guard-invoked")

    monkeypatch.setattr(fla_backward, "get_fla_chunk_backward", lambda: object())
    monkeypatch.setattr(fla_backward, "_validate_fla_batch_and_chunk_limit", lambda *_a: 1)
    monkeypatch.setattr(fla_backward, "_resolve_fla_varlen_chunk_boundaries", _fake_resolve)
    cu = torch.tensor([0, 2, 4], dtype=torch.int32)
    with pytest.raises(RuntimeError, match="capture-guard-invoked"):
        fla_backward.fla_chunk_vjp_replay(
            torch.zeros((1, 4, H, K)),
            torch.zeros((1, 4, H, K)),
            torch.zeros((1, 4, HV, V)),
            torch.zeros((1, 4, HV)),
            torch.ones((1, 4, HV)),
            torch.zeros((1, 4, HV, V)),
            None,
            cu,
            chunk_size=32,
            cu_seqlens_host=[0, 2, 4],
        )
    assert called_host == [("fla_chunk_vjp_replay", [0, 2, 4])]
