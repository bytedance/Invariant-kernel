# Copyright (c) 2026 ByteDance Ltd. and/or its affiliates
# SPDX-License-Identifier: MIT
"""Contract, 0-ULP forward invariance, padding, CUDA Graph, and backward tests for SM100 SwiGLU MoE."""

from __future__ import annotations

import inspect
from pathlib import Path

import pytest
import torch

from invariant_kernel.kernels.common.moe import (
    sm100_swiglu as _sm100_moe,
    sm100_swiglu_backward as _sm100_moe_backward,
)


ROOT = Path(__file__).resolve().parents[2]


def _has_sm100_quack() -> bool:
    return (
        torch.cuda.is_available()
        and torch.cuda.get_device_capability() in ((10, 0), (10, 3))
        and _sm100_moe._HAS_QUACK_SM100
    )


from _shared.numerics import diff_bits as _diff_bits
from _shared.numerics import cosine_f64 as _cosine_f64

def _make_routing(
    kind: str,
    tokens: int,
    experts: int,
    top_k: int,
    *,
    seed: int = 42,
    offset: int = 0,
    pad_frac: float = 0.0,
    all_pad_rows: tuple[int, ...] = (),
) -> tuple[torch.Tensor, torch.Tensor]:
    g = torch.Generator(device="cpu").manual_seed(seed)
    logp = torch.zeros(experts, dtype=torch.float32)
    if kind == "skewed":
        ranks = 1 + torch.randperm(experts, generator=g)
        logp = -1.0 * torch.log(ranks.to(torch.float32))
    u = torch.rand((tokens, experts), generator=g).clamp_(1e-12, 1.0 - 1e-7)
    ids = (logp - torch.log(-torch.log(u))).topk(top_k, dim=-1).indices.to(torch.int32) + offset
    logits = torch.sort(torch.randn((tokens, top_k), generator=g), dim=-1, descending=True).values
    wts = torch.softmax(logits, dim=-1)
    if pad_frac > 0.0:
        mask = torch.rand((tokens, top_k), generator=g) < pad_frac
        ids[mask] = -1
    for r in all_pad_rows:
        if 0 <= r < tokens:
            ids[r, :] = -1
    return ids.cuda(), wts.cuda()


def test_geometry_and_calibration_cutoffs() -> None:
    q35 = _sm100_moe.QWEN35_SM100_MOE
    q38 = _sm100_moe.QWEN38_LOCAL_SM100_MOE
    q38_full = _sm100_moe.QWEN38_COMPLETE_SM100_MOE
    assert (q35.local_experts, q35.top_k, q35.hidden, q35.intermediate) == (256, 8, 2048, 512)
    assert q35.quack_cutoff == 2048
    assert (q38.local_experts, q38.top_k, q38.hidden, q38.intermediate) == (128, 10, 2560, 640)
    assert q38.quack_cutoff == 384
    assert (q38_full.local_experts, q38_full.top_k, q38_full.hidden, q38_full.intermediate) == (512, 10, 2560, 640)
    assert q38_full.quack_cutoff == 2048

    w13_35 = torch.empty((256, 1024, 2048), dtype=torch.bfloat16)
    w2_35 = torch.empty((256, 2048, 512), dtype=torch.bfloat16)
    assert _sm100_moe.infer_geometry(w13_35, w2_35, 8) == q35

    w13_38 = torch.empty((128, 1280, 2560), dtype=torch.bfloat16)
    w2_38 = torch.empty((128, 2560, 640), dtype=torch.bfloat16)
    assert _sm100_moe.infer_geometry(w13_38, w2_38, 10) == q38

    w13_38_full = torch.empty((512, 1280, 2560), dtype=torch.bfloat16)
    w2_38_full = torch.empty((512, 2560, 640), dtype=torch.bfloat16)
    assert _sm100_moe.infer_geometry(w13_38_full, w2_38_full, 10) == q38_full

    other = _sm100_moe.infer_geometry(torch.empty((64, 512, 1024)), torch.empty((64, 1024, 256)), 8)
    assert other == _sm100_moe.SM100SwiGLUMoEGeometry(1024, 256, 64, 8, 1024)


def test_validation_guards_fail_closed() -> None:
    x = torch.empty((2, 2048), dtype=torch.bfloat16)
    w13 = torch.empty((256, 1024, 2048), dtype=torch.bfloat16)
    w2 = torch.empty((256, 2048, 512), dtype=torch.bfloat16)
    wts = torch.empty((2, 8), dtype=torch.float32)
    ids = torch.empty((2, 8), dtype=torch.int32)
    with pytest.raises(ValueError, match="contiguous CUDA BF16"):
        _sm100_moe.sm100_swiglu_moe_forward(x, w13, w2, wts, ids)
    with pytest.raises(ValueError, match="matching \\[M, K\\] routes"):
        _sm100_moe.sm100_swiglu_moe_forward(x, w13, w2, wts, torch.empty((2, 7), dtype=torch.int32))
    with pytest.raises(ValueError, match="canonical weight/hidden geometry mismatch"):
        _sm100_moe.sm100_swiglu_moe_forward(torch.empty((2, 1024), dtype=torch.bfloat16), w13, w2, wts, ids)


def test_gemma4_geglu_modules_untouched() -> None:
    gemma_fwd = (ROOT / "src/invariant_kernel/kernels/gemma4/moe/moe.py").read_text(encoding="utf-8")
    gemma_bwd = (ROOT / "src/invariant_kernel/kernels/gemma4/moe/backward_gather.py").read_text(encoding="utf-8")
    assert "_sm100_moe" not in gemma_fwd
    assert "_sm100_moe" not in gemma_bwd
    assert "dswiglu" not in gemma_bwd


def test_wire_integration_targets_shared_sm100_modules() -> None:
    from invariant_kernel.kernels.qwen35 import moe_cute as qwen35_moe_cute
    from invariant_kernel.kernels.qwen38 import moe_complete as qwen38_moe_complete
    from invariant_kernel.integrations.transformers import moe_native_backward

    assert "sm100_swiglu_moe_forward" in inspect.getsource(qwen35_moe_cute)
    assert "sm100_swiglu_moe_forward" in inspect.getsource(qwen38_moe_complete)
    bwd_src = inspect.getsource(moe_native_backward)
    assert "sm100_swiglu_moe_backward" in bwd_src
    assert "sm100_cast_expert_weights_bf16" in bwd_src


@pytest.mark.gpu
@pytest.mark.sm100
@pytest.mark.skipif(not _has_sm100_quack(), reason="SM100 and QuACK required")
@pytest.mark.parametrize("routing", ["uniform", "skewed"])
def test_qwen35_zero_ulp_batch_and_regime_invariance(routing: str) -> None:
    torch.manual_seed(2026)
    g = _sm100_moe.QWEN35_SM100_MOE
    w13 = (torch.randn((g.local_experts, 2 * g.intermediate, g.hidden), device="cuda", dtype=torch.bfloat16) * (g.hidden ** -0.5))
    w2 = (torch.randn((g.local_experts, g.hidden, g.intermediate), device="cuda", dtype=torch.bfloat16) * (g.intermediate ** -0.5))
    m_ref = 2048
    x_ref = torch.randn((m_ref, g.hidden), device="cuda", dtype=torch.bfloat16)
    ids_ref, wts_ref = _make_routing(routing, m_ref, g.local_experts, g.top_k, seed=101 if routing == "uniform" else 102)

    y_ref = _sm100_moe.sm100_swiglu_moe_forward(x_ref, w13, w2, wts_ref, ids_ref)
    y_state, _ = _sm100_moe.sm100_swiglu_moe_forward_with_state(x_ref, w13, w2, wts_ref, ids_ref)
    assert _diff_bits(y_ref, y_state) == 0

    for m in (1, 8, 64, 128, 1024, 2048):
        ym = _sm100_moe.sm100_swiglu_moe_forward(
            x_ref[:m].contiguous(), w13, w2, wts_ref[:m].contiguous(), ids_ref[:m].contiguous(),
        )
        assert _diff_bits(ym, y_ref[:m]) == 0, f"mismatch at M={m}, routing={routing}"

    idx = torch.tensor([5, 19, 130, 1025, 2047], device="cuda", dtype=torch.long)
    y_sub = _sm100_moe.sm100_swiglu_moe_forward(
        x_ref[idx].contiguous(), w13, w2, wts_ref[idx].contiguous(), ids_ref[idx].contiguous(),
    )
    assert _diff_bits(y_sub, y_ref[idx]) == 0


@pytest.mark.gpu
@pytest.mark.sm100
@pytest.mark.skipif(not _has_sm100_quack(), reason="SM100 and QuACK required")
@pytest.mark.parametrize("padded", [False, True])
def test_qwen38_local_ep4_offset_and_neg1_padding_zero_ulp(padded: bool) -> None:
    torch.manual_seed(3801)
    g = _sm100_moe.QWEN38_LOCAL_SM100_MOE
    offset = 128
    w13 = (torch.randn((g.local_experts, 2 * g.intermediate, g.hidden), device="cuda", dtype=torch.bfloat16) * (g.hidden ** -0.5))
    w2 = (torch.randn((g.local_experts, g.hidden, g.intermediate), device="cuda", dtype=torch.bfloat16) * (g.intermediate ** -0.5))
    m_ref = 2048
    x_ref = torch.randn((m_ref, g.hidden), device="cuda", dtype=torch.bfloat16)
    all_pad = (0, 7, 130, 1500) if padded else ()
    ids_ref, wts_ref = _make_routing(
        "uniform", m_ref, g.local_experts, g.top_k,
        seed=301, offset=offset, pad_frac=0.30 if padded else 0.0, all_pad_rows=all_pad,
    )
    y_ref = _sm100_moe.sm100_swiglu_moe_forward(x_ref, w13, w2, wts_ref, ids_ref, expert_offset=offset)
    for r in all_pad:
        assert int((y_ref[r].view(torch.int16) != 0).sum().item()) == 0
    for m in (1, 8, 64, 128, 1024, 2048):
        ym = _sm100_moe.sm100_swiglu_moe_forward(
            x_ref[:m].contiguous(), w13, w2, wts_ref[:m].contiguous(), ids_ref[:m].contiguous(), expert_offset=offset,
        )
        assert _diff_bits(ym, y_ref[:m]) == 0

    if padded:
        yb = _sm100_moe.sm100_swiglu_moe_forward(
            x_ref[:8].contiguous(), w13, w2, wts_ref[:8].contiguous(),
            torch.full((8, g.top_k), -1, device="cuda", dtype=torch.int32),
            expert_offset=offset,
        )
        assert int((yb.view(torch.int16) != 0).sum().item()) == 0


@pytest.mark.gpu
@pytest.mark.sm100
@pytest.mark.skipif(not _has_sm100_quack(), reason="SM100 and QuACK required")
@pytest.mark.parametrize("m", [8, 128, 1025, 2048, 4097, 8193])
def test_changed_input_cuda_graph_replay_zero_ulp(m: int) -> None:
    torch.manual_seed(4400 + m)
    g = _sm100_moe.QWEN38_LOCAL_SM100_MOE
    offset = 128
    w13 = (torch.randn((g.local_experts, 2 * g.intermediate, g.hidden), device="cuda", dtype=torch.bfloat16) * (g.hidden ** -0.5))
    w2 = (torch.randn((g.local_experts, g.hidden, g.intermediate), device="cuda", dtype=torch.bfloat16) * (g.intermediate ** -0.5))

    x = torch.randn((m, g.hidden), device="cuda", dtype=torch.bfloat16)
    ids, wts = _make_routing("uniform", m, g.local_experts, g.top_k, seed=410 + m, offset=offset, pad_frac=0.25)
    out = torch.empty((m, g.hidden), device="cuda", dtype=torch.bfloat16)
    for _ in range(2):
        _sm100_moe.sm100_swiglu_moe_forward(x, w13, w2, wts, ids, expert_offset=offset, out=out)
    torch.cuda.synchronize()
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        _sm100_moe.sm100_swiglu_moe_forward(x, w13, w2, wts, ids, expert_offset=offset, out=out)

    x_alt = torch.randn((m, g.hidden), device="cuda", dtype=torch.bfloat16)
    ids_alt, wts_alt = _make_routing("skewed", m, g.local_experts, g.top_k, seed=910 + m, offset=offset, pad_frac=0.35, all_pad_rows=(0,))
    x.copy_(x_alt)
    ids.copy_(ids_alt)
    wts.copy_(wts_alt)
    graph.replay()
    eager = _sm100_moe.sm100_swiglu_moe_forward(x_alt, w13, w2, wts_alt, ids_alt, expert_offset=offset)
    torch.cuda.synchronize()
    assert _diff_bits(out, eager) == 0


@pytest.mark.gpu
@pytest.mark.sm100
@pytest.mark.skipif(not _has_sm100_quack(), reason="SM100 and QuACK required")
@pytest.mark.parametrize("model,offset,pad_frac", [("q35", 0, 0.0), ("q38", 128, 0.30)])
def test_forward_and_backward_fidelity_against_fp32_reference(model: str, offset: int, pad_frac: float) -> None:
    torch.manual_seed(5501)
    geom = _sm100_moe.QWEN35_SM100_MOE if model == "q35" else _sm100_moe.QWEN38_LOCAL_SM100_MOE
    E, K, H, I = geom.local_experts, geom.top_k, geom.hidden, geom.intermediate
    M = 256
    x = torch.randn((M, H), device="cuda", dtype=torch.bfloat16)
    dy = torch.randn((M, H), device="cuda", dtype=torch.bfloat16)
    w13_f32 = (torch.randn((E, 2 * I, H), device="cuda", dtype=torch.float32) * (H ** -0.5))
    w2_f32 = (torch.randn((E, H, I), device="cuda", dtype=torch.float32) * (I ** -0.5))
    w13, w2 = _sm100_moe.sm100_cast_expert_weights_bf16(w13_f32, w2_f32)
    ids, wts = _make_routing("uniform", M, E, K, seed=555, offset=offset, pad_frac=pad_frac, all_pad_rows=(0,) if pad_frac else ())

    y = _sm100_moe.sm100_swiglu_moe_forward(x, w13, w2, wts, ids, expert_offset=offset)
    y_st, st = _sm100_moe.sm100_swiglu_moe_forward_with_state(x, w13, w2, wts, ids, expert_offset=offset)
    assert _diff_bits(y, y_st) == 0
    grads_rec = _sm100_moe_backward.sm100_swiglu_moe_backward(
        x, w13, w2, wts, dy, ids, expert_offset=offset, dw13_dtype=torch.bfloat16, dw2_dtype=torch.bfloat16,
    )
    grads_st = _sm100_moe_backward.sm100_swiglu_moe_backward_from_state(st, dy, dw_dtype=torch.bfloat16)
    for gr, gs in zip(grads_rec, grads_st, strict=True):
        assert _diff_bits(gr, gs) == 0

    dx, dw13, dw2, droute = grads_rec
    y_ref = torch.zeros_like(y, dtype=torch.float32)
    dx_ref = torch.zeros_like(dx, dtype=torch.float32)
    dw13_ref = torch.zeros_like(w13_f32, dtype=torch.float32)
    dw2_ref = torch.zeros_like(w2_f32, dtype=torch.float32)
    dr_ref = torch.zeros_like(droute, dtype=torch.float32)
    for e_local in range(E):
        tok_idx, k_idx = torch.where(ids == (e_local + offset))
        if tok_idx.numel() == 0:
            continue
        xe = x[tok_idx].float()
        dye = dy[tok_idx].float()
        se = wts[tok_idx, k_idx].float().unsqueeze(-1)
        w13e = w13[e_local].float()
        w2e = w2[e_local].float()
        g, u = (xe @ w13e.t()).chunk(2, dim=-1)
        sig = torch.sigmoid(g)
        silu = g * sig
        h_act = silu * u
        out_e = h_act @ w2e.t()
        y_ref.index_add_(0, tok_idx, out_e * se)
        dr_ref[tok_idx, k_idx] = (out_e * dye).sum(dim=-1)
        d_h = (dye * se) @ w2e
        dw2_ref[e_local] += (dye * se).t() @ h_act
        du = d_h * silu
        dg = d_h * u * (sig + silu * (1.0 - sig))
        dgu = torch.cat([dg, du], dim=-1)
        dx_ref.index_add_(0, tok_idx, dgu @ w13e)
        dw13_ref[e_local] += dgu.t() @ xe

    if pad_frac > 0:
        assert int((y[0].view(torch.int16) != 0).sum().item()) == 0
        assert int((dx[0].view(torch.int16) != 0).sum().item()) == 0
        assert float(droute[ids == -1].abs().max().item()) == 0.0

    for name, c, r in [("y", y, y_ref.bfloat16()), ("dx", dx, dx_ref.bfloat16()), ("dw13", dw13, dw13_ref.bfloat16()), ("dw2", dw2, dw2_ref.bfloat16()), ("droute", droute, dr_ref)]:
        assert torch.isfinite(c).all()
        assert _cosine_f64(c, r) >= 0.9999, f"{model} {name} cosine too low"
        mae_limit = 0.1 if name == "droute" else 5e-3
        assert (c.float() - r.float()).abs().mean().item() <= mae_limit, f"{model} {name} MAE too high"


@pytest.mark.gpu
@pytest.mark.sm100
@pytest.mark.skipif(not _has_sm100_quack(), reason="SM100 and QuACK required")
def test_native_moe_vjp_matches_candidate_routed_vjp_bytes() -> None:
    from tools.kernel_benchmark.moe_vjp_probe import run_probe

    report = run_probe(tokens_list=(1024,))
    assert report["passed"] is True
    for row in report["cases"]:
        assert row["passed"] is True
        for name, check in row["compared"].items():
            if name in ("dw13", "dw2", "dx"):
                assert check["mismatched"] == 0, f"byte mismatch on {name} ({row['router']}): {check}"


@pytest.mark.gpu
@pytest.mark.sm100
@pytest.mark.skipif(not _has_sm100_quack(), reason="SM100 and QuACK required")
def test_qwen38_512e_single_pass_ep4_tree_and_state_backward() -> None:
    from invariant_kernel.kernels.common.moe import (
        sm100_swiglu as _sm100_moe,
        sm100_swiglu_backward as _sm100_moe_backward,
    )
    from invariant_kernel.kernels.qwen38.moe import qwen38_virtual_ep4_tree

    dev = torch.device("cuda")
    g = torch.Generator(device=dev).manual_seed(20261119)
    w13 = torch.randn((512, 1280, 2560), generator=g, device=dev, dtype=torch.bfloat16) * 0.02
    w2 = torch.randn((512, 2560, 640), generator=g, device=dev, dtype=torch.bfloat16) * 0.02

    for m in (1, 8, 64, 128, 1024, 3073):
        x = torch.randn((m, 2560), generator=g, device=dev, dtype=torch.bfloat16)
        ids, wts = _make_routing("skewed", m, 512, 10, seed=700 + m, pad_frac=0.1 if m >= 8 else 0.0)
        if m >= 8:
            # Exercise EP4 compact tree owner collisions: all-padded, pair-matching, all-same, all-distinct.
            ids[0, :] = -1
            ids[1, 2], ids[1, 6], ids[1, 3], ids[1, 7] = 0, 128, 0, 128
            ids[2, 2], ids[2, 6], ids[2, 3], ids[2, 7] = 0, 0, 0, 0
            ids[3, 2], ids[3, 6], ids[3, 3], ids[3, 7] = 128, 256, 384, 0
        shared = torch.randn((4, m, 2560), generator=g, device=dev, dtype=torch.bfloat16)
        zero_shared = torch.zeros_like(shared)

        routed_leaves = torch.stack(
            [
                _sm100_moe.sm100_swiglu_moe_forward(
                    x, w13[o * 128 : (o + 1) * 128], w2[o * 128 : (o + 1) * 128],
                    wts, ids, expert_offset=o * 128,
                )
                for o in range(4)
            ],
            dim=0,
        )
        ref_routed = qwen38_virtual_ep4_tree(routed_leaves, zero_shared)
        ref_complete = qwen38_virtual_ep4_tree(routed_leaves, shared)

        cand_routed = _sm100_moe.sm100_swiglu_moe_forward(x, w13, w2, wts, ids, ep_tree_leaves=4)
        cand_complete, state = _sm100_moe.sm100_swiglu_moe_forward_with_state(
            x, w13, w2, wts, ids, ep_tree_leaves=4, shared_leaves=shared,
        )
        assert _diff_bits(cand_routed, ref_routed) == 0, f"512E routed EP4 mismatch at M={m}"
        assert _diff_bits(cand_complete, ref_complete) == 0, f"512E complete EP4 mismatch at M={m}"

        # Also verify 8-leaf 3-level binary tree (ep_tree_leaves=8) against 8 local 64E slices.
        from invariant_kernel.kernels.common.dist_p2p import canonical_bf16_tree_reduce

        shared8 = torch.randn((8, m, 2560), generator=g, device=dev, dtype=torch.bfloat16)
        routed_leaves8 = torch.stack(
            [
                _sm100_moe.sm100_swiglu_moe_forward(
                    x, w13[o * 64 : (o + 1) * 64], w2[o * 64 : (o + 1) * 64],
                    wts, ids, expert_offset=o * 64, ep_tree_leaves=0,
                )
                for o in range(8)
            ],
            dim=0,
        )
        ref_routed8 = canonical_bf16_tree_reduce(routed_leaves8)
        ref_complete8 = canonical_bf16_tree_reduce((routed_leaves8.float() + shared8.float()).to(torch.bfloat16))
        cand_routed8 = _sm100_moe.sm100_swiglu_moe_forward(x, w13, w2, wts, ids, ep_tree_leaves=8)
        cand_complete8, _ = _sm100_moe.sm100_swiglu_moe_forward_with_state(
            x, w13, w2, wts, ids, ep_tree_leaves=8, shared_leaves=shared8,
        )
        assert _diff_bits(cand_routed8, ref_routed8) == 0, f"512E routed EP8 mismatch at M={m}"
        assert _diff_bits(cand_complete8, ref_complete8) == 0, f"512E complete EP8 mismatch at M={m}"

        if m in (64, 1024):
            dy = torch.randn_like(x)
            grads_rec = _sm100_moe_backward.sm100_swiglu_moe_backward(
                x, w13, w2, wts, dy, ids, dw13_dtype=torch.bfloat16, dw2_dtype=torch.bfloat16,
            )
            grads_st = _sm100_moe_backward.sm100_swiglu_moe_backward_from_state(
                state, dy, dw_dtype=torch.bfloat16, release_state=True,
            )
            for gr, gs in zip(grads_rec, grads_st, strict=True):
                assert _diff_bits(gr, gs) == 0
            assert all(item is None for item in state[:10])


def test_backward_adaptive_gemm_order_and_state_release_cpu(monkeypatch: pytest.MonkeyPatch) -> None:
    from types import SimpleNamespace
    from invariant_kernel.kernels.common.moe import sm100_swiglu_backward as bwd

    calls: list[str] = []

    def fake_epi(dy_c, w2, fc1_buf, *, out, score, cu_seqlens_m, A_idx, tuned, config):
        del dy_c, w2, fc1_buf, score, cu_seqlens_m, A_idx, tuned, config
        calls.append("epi")
        return {"dscore": torch.zeros((out["D"].shape[0],), dtype=torch.float32)}

    def fake_gemm(a, b, out, **kwargs):
        del a, b
        if "concat_layout" in kwargs and kwargs["concat_layout"] == ("out",):
            calls.append("dw13")
        elif "cu_seqlens_k" in kwargs:
            calls.append("dw2")
        else:
            calls.append("dx")
        return out

    monkeypatch.setattr(bwd, "_patch_quack_sm100", lambda: None)
    monkeypatch.setattr(bwd, "sm100_cast_expert_weights_bf16", lambda a, b: (a, b))
    monkeypatch.setattr(bwd, "_select_dswiglu_epi", lambda np, nd: fake_epi)
    monkeypatch.setattr(bwd, "_quack_gemm_tuned", SimpleNamespace(fn=fake_gemm))
    monkeypatch.setattr(bwd, "_sm100_gemm_config", lambda *a, **kw: None)
    monkeypatch.setattr(
        bwd,
        "_gather_droute_kernel",
        {
            (1,): lambda *a, **kw: None,
        },
        raising=False,
    )
    monkeypatch.setattr(
        bwd,
        "sm100_gather_combine",
        lambda sorted_dx, order, *, top_k, inverse, out=None: (
            out if out is not None else torch.zeros((sorted_dx.shape[0] // top_k, sorted_dx.shape[1]), dtype=sorted_dx.dtype)
        ),
    )

    class _NoopKernel:
        def __getitem__(self, _grid):
            return lambda *a, **kw: None

    monkeypatch.setattr(bwd, "_gather_droute_kernel", _NoopKernel())

    def make_state(tokens: int):
        x = torch.zeros((tokens, 2048), dtype=torch.bfloat16)
        w13 = torch.zeros((256, 1024, 2048), dtype=torch.bfloat16)
        w2 = torch.zeros((256, 2048, 512), dtype=torch.bfloat16)
        wts = torch.zeros((tokens, 8), dtype=torch.bfloat16)
        fc1 = torch.zeros((tokens * 8, 1024), dtype=torch.bfloat16)
        cu = torch.zeros((257,), dtype=torch.int32)
        rows = torch.zeros((tokens * 8,), dtype=torch.int32)
        inv = torch.zeros((tokens * 8,), dtype=torch.int32)
        sscores = torch.zeros((tokens * 8,), dtype=torch.float32)
        return [x, w13, w2, wts, fc1, cu, rows, rows, inv, sscores, 0]

    # Small tokens (T=64): postact_bytes (64*8*512*2 = 0.5 MiB) < dw2_alloc_bytes (512 MiB) -> dx before dw2!
    calls.clear()
    st_small = make_state(64)
    bwd._backward_from_sorted_state(
        st_small[0], st_small[1], st_small[2], torch.zeros_like(st_small[0]),
        st_small[4], st_small[5], st_small[6], st_small[7], st_small[8], st_small[9],
        (64, 8), torch.bfloat16, (64, 2048),
        (True, True, True, True), torch.bfloat16, torch.bfloat16,
        state_holder=st_small,
    )
    assert calls == ["epi", "dx", "dw2", "dw13"]
    assert all(v is None for v in st_small[:10])

    # Large tokens (T=4096, postact_bytes = 4096*8*512*2 = 32 MiB vs E=16 small dw2 or T=98304 -> test T=1024 with E=4):
    calls.clear()
    x_big = torch.zeros((1024, 2048), dtype=torch.bfloat16)
    w13_s = torch.zeros((4, 1024, 2048), dtype=torch.bfloat16)
    w2_s = torch.zeros((4, 2048, 512), dtype=torch.bfloat16)
    fc1_b = torch.zeros((1024 * 8, 1024), dtype=torch.bfloat16)
    cu_s = torch.zeros((5,), dtype=torch.int32)
    idx_b = torch.zeros((1024 * 8,), dtype=torch.int32)
    sc_b = torch.zeros((1024 * 8,), dtype=torch.float32)
    holder_big = [x_big, w13_s, w2_s, torch.zeros((1024, 8), dtype=torch.bfloat16), fc1_b, cu_s, idx_b, idx_b, idx_b, sc_b, 0]
    bwd._backward_from_sorted_state(
        x_big, w13_s, w2_s, torch.zeros_like(x_big),
        fc1_b, cu_s, idx_b, idx_b, idx_b, sc_b,
        (1024, 8), torch.bfloat16, (1024, 2048),
        (True, True, True, True), torch.bfloat16, torch.bfloat16,
        state_holder=holder_big,
    )
    assert calls == ["epi", "dw2", "dx", "dw13"]
    assert all(v is None for v in holder_big[:10])


def test_moe_decision_0011_and_saved_state_contracts_cpu() -> None:
    import ast
    from pathlib import Path

    repo = Path(__file__).resolve().parents[2]
    moe_kernel_files = (
        "src/invariant_kernel/kernels/common/moe/sm100_cute_small_m.py",
        "src/invariant_kernel/kernels/common/moe/sm100_swiglu.py",
        "src/invariant_kernel/kernels/common/moe/sm100_swiglu_backward.py",
        "src/invariant_kernel/kernels/qwen35/moe.py",
        "src/invariant_kernel/kernels/qwen35/moe_cute.py",
        "src/invariant_kernel/kernels/qwen38/moe.py",
        "src/invariant_kernel/kernels/qwen38/moe_complete.py",
    )
    for rel in moe_kernel_files:
        text = (repo / rel).read_text(encoding="utf-8")
        assert "MOE_MAX_TOKENS" not in text, f"{rel} still references MOE_MAX_TOKENS"
        tree = ast.parse(text, filename=rel)
        for node in ast.walk(tree):
            if isinstance(node, ast.Attribute) and isinstance(node.value, ast.Name) and node.value.id == "os":
                assert node.attr not in {"environ", "getenv"}, f"{rel}:{node.lineno} reads os.{node.attr}"

    q38_tree_src = (repo / "src/invariant_kernel/kernels/qwen38/moe.py").read_text(encoding="utf-8")
    assert "m: tl.constexpr" not in q38_tree_src
    assert "tl.int64" in q38_tree_src

    q38_comp_src = (repo / "src/invariant_kernel/kernels/qwen38/moe_complete.py").read_text(encoding="utf-8")
    assert "for owner in range(4):" not in q38_comp_src
    assert "sm100_swiglu_moe_forward_with_state" in q38_comp_src

    moe_kbench_src = (repo / "tools/kernel_benchmark/moe.py").read_text(encoding="utf-8")
    assert "sm100_swiglu_moe_forward_with_state" in moe_kbench_src
    assert "sm100_swiglu_moe_backward_from_state" in moe_kbench_src
    assert "sm100_cute_small_m" in moe_kbench_src


def test_cute_small_m_schedule_and_trtllm_kbench_contract_cpu() -> None:
    from invariant_kernel.kernels.common.moe import sm100_cute_small_m as cute_small_m
    from tools.kernel_benchmark import campaign, contract, moe as kbench_moe

    # Geometry-only schedule selection across all Qwen3.5 small-M regimes (no env knobs).
    assert cute_small_m.select_small_m_schedule(1, 256, 8) == ("gather", 8, 6, 6, True)
    assert cute_small_m.select_small_m_schedule(64, 256, 8) == ("gather", 8, 6, 6, True)
    assert cute_small_m.select_small_m_schedule(96, 256, 8) == ("gather", 16, 6, 6, True)
    assert cute_small_m.select_small_m_schedule(256, 256, 8) == ("gather", 16, 6, 6, True)
    assert cute_small_m.select_small_m_schedule(512, 256, 8) == ("gather", 16, 6, 6, False)
    assert cute_small_m.select_small_m_schedule(1024, 256, 8) == ("contig", 64, 4, 4, True)
    assert cute_small_m.select_small_m_schedule(1628, 256, 8) == ("contig", 64, 4, 4, True)

    # Qwen3.8 E=128 & E=512 schedule regimes (BN=32 contig at M~1024, BN=64 TM=128 at M>=3584).
    assert cute_small_m.select_small_m_schedule(256, 128, 10) == ("gather", 16, 6, 6, False)
    assert cute_small_m.select_small_m_schedule(1024, 128, 10) == ("contig", 32, 4, 6, True)
    assert cute_small_m.select_small_m_schedule(1025, 128, 10) == ("contig", 32, 4, 6, True)
    assert cute_small_m.select_small_m_schedule(2048, 128, 10) == ("contig", 64, 4, 4, True)
    assert cute_small_m.select_small_m_schedule(4096, 128, 10) == ("contig", 64, 5, 4, False)
    assert cute_small_m.select_small_m_schedule(4097, 128, 10) == ("contig", 64, 5, 4, False)
    assert cute_small_m.select_small_m_schedule(1024, 512, 10) == ("contig", 32, 4, 6, True)
    assert cute_small_m.select_small_m_schedule(1025, 512, 10) == ("contig", 32, 4, 6, True)

    # TRTLLM BF16 MoE inference baseline contract for Qwen3.5.
    assert "trtllm_moe" in contract.PROVIDERS
    assert "trtllm_moe" in contract.MOE_INFER_BASELINES
    assert contract.MOE_BASELINE_SLUG["trtllm_moe"] == "trtllm"
    assert contract.moe_baseline_of(
        {"mode": "F_inference"}, {"arms": {"baseline": {"provider": "trtllm_moe"}}}
    ) == "trtllm_moe"
    assert contract.moe_baseline_of(
        {"mode": "F+B"}, {"arms": {"baseline": {"provider": "trtllm_moe"}}}
    ) is None
    assert kbench_moe.provider_modules("trtllm_moe", {"mode": "F_inference"}) == ("flashinfer.fused_moe",)
    assert "invariant_kernel.kernels.common.moe.sm100_cute_small_m" in kbench_moe.provider_modules(
        "qwen35_moe", {"mode": "F_inference"}
    )

    cfg = campaign.load_config(ROOT / "tools/kernel_benchmark/campaigns/qwen35.toml")
    by_name = {f["name"]: f for f in campaign.pick_families(cfg)}
    assert "qwen35_moe_infer" in by_name
    infer_fam = by_name["qwen35_moe_infer"]
    assert infer_fam["baseline"] == "trtllm_moe"
    assert infer_fam["modes"] == ["F_inference"]
    assert set((96, 128, 192, 256)).issubset(set(infer_fam["concurrencies"]))
    infer_cells = campaign.select_cells(infer_fam)
    decode_concs = {c["concurrency"] for c in infer_cells if c["phase"] == "decode"}
    assert {96, 128, 192, 256}.issubset(decode_concs)
    assert all(
        c["baseline"] == "trtllm_moe"
        for c in infer_cells
        if c.get("support") != "not_applicable"
    )


@pytest.mark.gpu
@pytest.mark.sm100
@pytest.mark.skipif(not _has_sm100_quack(), reason="SM100 and QuACK required")
@pytest.mark.parametrize("routing", ["uniform", "skewed"])
def test_qwen35_cute_small_m_full_envelope_zero_ulp_and_graph_replay(routing: str) -> None:
    torch.manual_seed(202611)
    g = _sm100_moe.QWEN35_SM100_MOE
    w13 = (
        torch.randn((g.local_experts, 2 * g.intermediate, g.hidden), device="cuda", dtype=torch.bfloat16)
        * (g.hidden ** -0.5)
    )
    w2 = (
        torch.randn((g.local_experts, g.hidden, g.intermediate), device="cuda", dtype=torch.bfloat16)
        * (g.intermediate ** -0.5)
    )
    m_train = 4096
    x_ref = torch.randn((m_train, g.hidden), device="cuda", dtype=torch.bfloat16)
    ids_ref, wts_ref = _make_routing(
        routing, m_train, g.local_experts, g.top_k, seed=601 if routing == "uniform" else 602
    )
    y_train, _ = _sm100_moe.sm100_swiglu_moe_forward_with_state(x_ref, w13, w2, wts_ref, ids_ref)

    # Verify exact 0-ULP across every decode & mixed-batch schedule bucket (BN=8, BN=16 ev/noev, BN=64 contig, QuACK).
    for m in (1, 8, 16, 32, 48, 64, 96, 128, 192, 256, 512, 1024, 1628, 2048):
        ym = _sm100_moe.sm100_swiglu_moe_forward(
            x_ref[:m].contiguous(), w13, w2, wts_ref[:m].contiguous(), ids_ref[:m].contiguous()
        )
        assert _diff_bits(ym, y_train[:m]) == 0, f"0-ULP mismatch at M={m}, routing={routing}"

    # Verify all-(-1) padded routing and changed-input CUDA Graph replay at both BN=16 (M=96) and BN=64 (M=1628).
    for m in (96, 1628):
        y_all_pad = _sm100_moe.sm100_swiglu_moe_forward(
            x_ref[:m].contiguous(),
            w13,
            w2,
            wts_ref[:m].contiguous(),
            torch.full((m, g.top_k), -1, device="cuda", dtype=torch.int32),
        )
        assert int((y_all_pad.view(torch.int16) != 0).sum().item()) == 0

        x_buf = x_ref[:m].clone()
        ids_buf = ids_ref[:m].clone()
        wts_buf = wts_ref[:m].clone()
        out_buf = torch.empty_like(x_buf)
        for _ in range(2):
            _sm100_moe.sm100_swiglu_moe_forward(x_buf, w13, w2, wts_buf, ids_buf, out=out_buf)
        torch.cuda.synchronize()
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph):
            _sm100_moe.sm100_swiglu_moe_forward(x_buf, w13, w2, wts_buf, ids_buf, out=out_buf)

        x_alt = torch.randn((m, g.hidden), device="cuda", dtype=torch.bfloat16)
        ids_alt, wts_alt = _make_routing(
            "skewed" if routing == "uniform" else "uniform",
            m,
            g.local_experts,
            g.top_k,
            seed=999 + m,
            pad_frac=0.20,
            all_pad_rows=(0, m - 1),
        )
        x_buf.copy_(x_alt)
        ids_buf.copy_(ids_alt)
        wts_buf.copy_(wts_alt)
        graph.replay()
        eager = _sm100_moe.sm100_swiglu_moe_forward(x_alt, w13, w2, wts_alt, ids_alt)
        torch.cuda.synchronize()
        assert _diff_bits(out_buf, eager) == 0, f"CUDA Graph replay mismatch at M={m}, routing={routing}"


@pytest.mark.gpu
@pytest.mark.sm100
@pytest.mark.skipif(not _has_sm100_quack(), reason="SM100 and QuACK required")
@pytest.mark.parametrize("routing", ["uniform", "skewed"])
def test_qwen38_e128_cutoff_and_plus1_zero_ulp(routing: str) -> None:
    torch.manual_seed(38128)
    g = _sm100_moe.QWEN38_LOCAL_SM100_MOE
    w13 = (torch.randn((g.local_experts, 2 * g.intermediate, g.hidden), device="cuda", dtype=torch.bfloat16) * (g.hidden ** -0.5))
    w2 = (torch.randn((g.local_experts, g.hidden, g.intermediate), device="cuda", dtype=torch.bfloat16) * (g.intermediate ** -0.5))
    m_ref = 8193
    x_ref = torch.randn((m_ref, g.hidden), device="cuda", dtype=torch.bfloat16)
    ids_ref, wts_ref = _make_routing(routing, m_ref, 512, g.top_k, seed=801 if routing == "uniform" else 802, offset=0)
    y_ref, _ = _sm100_moe.sm100_swiglu_moe_forward_with_state(x_ref, w13, w2, wts_ref, ids_ref)

    for m in (1, 384, 513, 1024, 1025, 2048, 4096, 4097, 5120, 8192, 8193):
        ym = _sm100_moe.sm100_swiglu_moe_forward(
            x_ref[:m].contiguous(), w13, w2, wts_ref[:m].contiguous(), ids_ref[:m].contiguous(),
        )
        assert _diff_bits(ym, y_ref[:m]) == 0, f"0-ULP mismatch at M={m}, routing={routing}"


@pytest.mark.gpu
@pytest.mark.sm100
@pytest.mark.skipif(not _has_sm100_quack(), reason="SM100 and QuACK required")
@pytest.mark.parametrize("routing", ["uniform", "skewed"])
def test_qwen38_complete_512e_pregather_zero_ulp(routing: str) -> None:
    torch.manual_seed(38512)
    g = _sm100_moe.QWEN38_COMPLETE_SM100_MOE
    w13 = (
        torch.randn((g.local_experts, 2 * g.intermediate, g.hidden), device="cuda", dtype=torch.bfloat16)
        * (g.hidden ** -0.5)
    )
    w2 = (
        torch.randn((g.local_experts, g.hidden, g.intermediate), device="cuda", dtype=torch.bfloat16)
        * (g.intermediate ** -0.5)
    )
    m_ref = 8192
    x_ref = torch.randn((m_ref, g.hidden), device="cuda", dtype=torch.bfloat16) * 0.5
    ids_ref, wts_ref = _make_routing(
        routing, m_ref, g.local_experts, g.top_k, seed=851 if routing == "uniform" else 852,
    )
    y_state, _ = _sm100_moe.sm100_swiglu_moe_forward_with_state(
        x_ref, w13, w2, wts_ref, ids_ref, ep_tree_leaves=4,
    )
    for m in (1, 128, 2048, 2049, 4096, 4097, 8192):
        ym = _sm100_moe.sm100_swiglu_moe_forward(
            x_ref[:m].contiguous(), w13, w2, wts_ref[:m].contiguous(), ids_ref[:m].contiguous(),
            ep_tree_leaves=4,
        )
        assert _diff_bits(ym, y_state[:m]) == 0, f"512E 0-ULP mismatch at M={m}, routing={routing}"

    # Partial -1 and all-(-1) padding safety on pre-gather path (M=4096 >= quack_cutoff).
    ids_pad, wts_pad = _make_routing(
        routing, 4096, g.local_experts, g.top_k, seed=859, pad_frac=0.35, all_pad_rows=(0, 2048, 4095),
    )
    y_pad = _sm100_moe.sm100_swiglu_moe_forward(
        x_ref[:4096].contiguous(), w13, w2, wts_pad, ids_pad, ep_tree_leaves=4,
    )
    for r in (0, 2048, 4095):
        assert int((y_pad[r].view(torch.int16) != 0).sum().item()) == 0
    y_all_pad = _sm100_moe.sm100_swiglu_moe_forward(
        x_ref[:2048].contiguous(), w13, w2, wts_ref[:2048].contiguous(),
        torch.full((2048, g.top_k), -1, device="cuda", dtype=torch.int32),
        ep_tree_leaves=4,
    )
    assert int((y_all_pad.view(torch.int16) != 0).sum().item()) == 0


def _poison_cuda_allocator(megabytes: int = 128) -> None:
    """Fill a temporary CUDA buffer with NaN and release it without empty_cache()."""
    elems = (megabytes * 1024 * 1024) // 2
    poison = torch.full((elems,), float("nan"), device="cuda", dtype=torch.bfloat16)
    torch.cuda.synchronize()
    del poison


def _fp32_moe_backward_ref(
    x: torch.Tensor,
    w13: torch.Tensor,
    w2: torch.Tensor,
    wts: torch.Tensor,
    dy: torch.Tensor,
    ids: torch.Tensor,
    *,
    expert_offset: int = 0,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    E = w13.shape[0]
    dx_ref = torch.zeros_like(x, dtype=torch.float32)
    dw13_ref = torch.zeros_like(w13, dtype=torch.float32)
    dw2_ref = torch.zeros_like(w2, dtype=torch.float32)
    dr_ref = torch.zeros_like(wts, dtype=torch.float32)
    for e_local in range(E):
        tok_idx, k_idx = torch.where(ids == (e_local + expert_offset))
        if tok_idx.numel() == 0:
            continue
        xe = x[tok_idx].float()
        dye = dy[tok_idx].float()
        se = wts[tok_idx, k_idx].float().unsqueeze(-1)
        w13e = w13[e_local].float()
        w2e = w2[e_local].float()
        g, u = (xe @ w13e.t()).chunk(2, dim=-1)
        sig = torch.sigmoid(g)
        silu = g * sig
        h_act = silu * u
        out_e = h_act @ w2e.t()
        dr_ref[tok_idx, k_idx] = (out_e * dye).sum(dim=-1)
        d_h = (dye * se) @ w2e
        dw2_ref[e_local] += (dye * se).t() @ h_act
        du = d_h * silu
        dg = d_h * u * (sig + silu * (1.0 - sig))
        dgu = torch.cat([dg, du], dim=-1)
        dx_ref.index_add_(0, tok_idx, dgu @ w13e)
        dw13_ref[e_local] += dgu.t() @ xe
    return dx_ref, dw13_ref, dw2_ref, dr_ref


@pytest.mark.gpu
@pytest.mark.sm100
@pytest.mark.skipif(not _has_sm100_quack(), reason="SM100 and QuACK required")
def test_swiglu_moe_non_contiguous_cuda_rejected_fail_closed() -> None:
    g = _sm100_moe.QWEN35_SM100_MOE
    x = torch.randn((4, g.hidden), device="cuda", dtype=torch.bfloat16)
    w13 = torch.randn((g.local_experts, 2 * g.intermediate, g.hidden), device="cuda", dtype=torch.bfloat16)
    w2 = torch.randn((g.local_experts, g.hidden, g.intermediate), device="cuda", dtype=torch.bfloat16)
    wts = torch.ones((4, g.top_k), device="cuda", dtype=torch.float32) / g.top_k
    ids = torch.arange(g.top_k, device="cuda", dtype=torch.int32).unsqueeze(0).expand(4, -1).contiguous()

    x_nc = torch.randn((4, g.hidden * 2), device="cuda", dtype=torch.bfloat16)[:, ::2]
    w13_nc = torch.randn((g.local_experts, 2 * g.intermediate, g.hidden * 2), device="cuda", dtype=torch.bfloat16)[:, :, ::2]
    w2_nc = torch.randn((g.local_experts, g.hidden, g.intermediate * 2), device="cuda", dtype=torch.bfloat16)[:, :, ::2]
    wts_nc = torch.ones((4, g.top_k * 2), device="cuda", dtype=torch.float32)[:, ::2]
    ids_nc = torch.zeros((4, g.top_k * 2), device="cuda", dtype=torch.int32)[:, ::2]

    with pytest.raises(ValueError, match="contiguous CUDA BF16"):
        _sm100_moe.sm100_swiglu_moe_forward(x_nc, w13, w2, wts, ids)
    with pytest.raises(ValueError, match="contiguous CUDA BF16"):
        _sm100_moe.sm100_swiglu_moe_forward(x, w13_nc, w2, wts, ids)
    with pytest.raises(ValueError, match="contiguous CUDA BF16"):
        _sm100_moe.sm100_swiglu_moe_forward(x, w13, w2_nc, wts, ids)
    with pytest.raises(ValueError, match="contiguous CUDA route"):
        _sm100_moe.sm100_swiglu_moe_forward(x, w13, w2, wts_nc, ids)
    with pytest.raises(ValueError, match="contiguous CUDA route"):
        _sm100_moe.sm100_swiglu_moe_forward(x, w13, w2, wts, ids_nc)


@pytest.mark.gpu
@pytest.mark.sm100
@pytest.mark.skipif(not _has_sm100_quack(), reason="SM100 and QuACK required")
def test_swiglu_moe_empty_experts_m0_all_pad_and_poisoned_memory() -> None:
    torch.manual_seed(6601)
    g = _sm100_moe.QWEN35_SM100_MOE
    w13 = (torch.randn((g.local_experts, 2 * g.intermediate, g.hidden), device="cuda", dtype=torch.bfloat16) * (g.hidden ** -0.5))
    w2 = (torch.randn((g.local_experts, g.hidden, g.intermediate), device="cuda", dtype=torch.bfloat16) * (g.intermediate ** -0.5))

    _poison_cuda_allocator(128)

    # 1. M=0 across forward, routed, forward_with_state, backward, and backward_from_state.
    x0 = torch.empty((0, g.hidden), device="cuda", dtype=torch.bfloat16)
    dy0 = torch.empty((0, g.hidden), device="cuda", dtype=torch.bfloat16)
    wts0 = torch.empty((0, g.top_k), device="cuda", dtype=torch.float32)
    ids0 = torch.empty((0, g.top_k), device="cuda", dtype=torch.int32)
    y0 = _sm100_moe.sm100_swiglu_moe_forward(x0, w13, w2, wts0, ids0)
    r0 = _sm100_moe.sm100_swiglu_moe_forward_routed(x0, w13, w2, ids0)
    ys0, st0 = _sm100_moe.sm100_swiglu_moe_forward_with_state(x0, w13, w2, wts0, ids0)
    assert y0.shape == (0, g.hidden) and y0.dtype == torch.bfloat16
    assert r0.shape == (0, g.top_k, g.hidden) and r0.dtype == torch.bfloat16
    assert ys0.shape == (0, g.hidden)
    for grads0 in (
        _sm100_moe_backward.sm100_swiglu_moe_backward(x0, w13, w2, wts0, dy0, ids0),
        _sm100_moe_backward.sm100_swiglu_moe_backward_from_state(st0, dy0, dw_dtype=torch.bfloat16, release_state=True),
    ):
        dx0, dw13_0, dw2_0, dr0 = grads0
        assert dx0.shape == (0, g.hidden) and dr0.shape == (0, g.top_k)
        assert int((dw13_0.view(torch.int16) != 0).sum().item()) == 0
        assert int((dw2_0.view(torch.int16) != 0).sum().item()) == 0

    # 2. All-(-1) padded batch (100% empty experts) with NaN-poisoned allocator.
    m_pad = 16
    x_pad = torch.randn((m_pad, g.hidden), device="cuda", dtype=torch.bfloat16)
    dy_pad = torch.randn((m_pad, g.hidden), device="cuda", dtype=torch.bfloat16)
    wts_pad = torch.full((m_pad, g.top_k), 0.125, device="cuda", dtype=torch.float32)
    ids_pad = torch.full((m_pad, g.top_k), -1, device="cuda", dtype=torch.int32)
    _poison_cuda_allocator(64)
    y_pad = _sm100_moe.sm100_swiglu_moe_forward(x_pad, w13, w2, wts_pad, ids_pad)
    ys_pad, st_pad = _sm100_moe.sm100_swiglu_moe_forward_with_state(x_pad, w13, w2, wts_pad, ids_pad)
    assert int((y_pad.view(torch.int16) != 0).sum().item()) == 0
    assert int((ys_pad.view(torch.int16) != 0).sum().item()) == 0
    for grads_pad in (
        _sm100_moe_backward.sm100_swiglu_moe_backward(
            x_pad, w13, w2, wts_pad, dy_pad, ids_pad, dw13_dtype=torch.bfloat16, dw2_dtype=torch.bfloat16,
        ),
        _sm100_moe_backward.sm100_swiglu_moe_backward_from_state(
            st_pad, dy_pad, dw_dtype=torch.bfloat16, release_state=True,
        ),
    ):
        for g_t in grads_pad:
            assert torch.isfinite(g_t).all()
            assert float(g_t.abs().max().item()) == 0.0

    # 3. Extreme empty experts: only experts 0 and 255 active (254 experts have 0 tokens).
    m_ext = 2048
    x_ext = torch.randn((m_ext, g.hidden), device="cuda", dtype=torch.bfloat16)
    ids_ext = torch.full((m_ext, g.top_k), -1, device="cuda", dtype=torch.int32)
    ids_ext[:, 0] = 0
    ids_ext[:, 1] = 255
    wts_ext = torch.zeros((m_ext, g.top_k), device="cuda", dtype=torch.float32)
    wts_ext[:, 0] = 0.625
    wts_ext[:, 1] = 0.375

    y_ref, _ = _sm100_moe.sm100_swiglu_moe_forward_with_state(x_ext, w13, w2, wts_ext, ids_ext)
    for m in (8, 1024, 2048):
        ym = _sm100_moe.sm100_swiglu_moe_forward(
            x_ext[:m].contiguous(), w13, w2, wts_ext[:m].contiguous(), ids_ext[:m].contiguous(),
        )
        assert _diff_bits(ym, y_ref[:m]) == 0, f"extreme empty experts 0-ULP mismatch at M={m}"

    m_bwd = 32
    x_bwd = x_ext[:m_bwd].contiguous()
    dy_bwd = torch.randn((m_bwd, g.hidden), device="cuda", dtype=torch.bfloat16)
    wts_bwd = wts_ext[:m_bwd].contiguous()
    ids_bwd = ids_ext[:m_bwd].contiguous()
    _poison_cuda_allocator(64)
    _, st_bwd = _sm100_moe.sm100_swiglu_moe_forward_with_state(x_bwd, w13, w2, wts_bwd, ids_bwd)
    grads_rec = _sm100_moe_backward.sm100_swiglu_moe_backward(
        x_bwd, w13, w2, wts_bwd, dy_bwd, ids_bwd, dw13_dtype=torch.bfloat16, dw2_dtype=torch.bfloat16,
    )
    grads_st = _sm100_moe_backward.sm100_swiglu_moe_backward_from_state(
        st_bwd, dy_bwd, dw_dtype=torch.bfloat16, release_state=True,
    )
    dx_ref, dw13_ref, dw2_ref, dr_ref = _fp32_moe_backward_ref(x_bwd, w13, w2, wts_bwd, dy_bwd, ids_bwd)
    for gr, gs in zip(grads_rec, grads_st, strict=True):
        assert _diff_bits(gr, gs) == 0
    dx_g, dw13_g, dw2_g, dr_g = grads_rec
    assert int((dw13_g[1:255].view(torch.int16) != 0).sum().item()) == 0
    assert int((dw2_g[1:255].view(torch.int16) != 0).sum().item()) == 0
    assert float(dr_g[:, 2:].abs().max().item()) == 0.0
    assert _cosine_f64(dx_g, dx_ref) >= 0.9999
    assert _cosine_f64(dr_g[:, :2], dr_ref[:, :2]) >= 0.9999
    for active_e in (0, 255):
        assert _cosine_f64(dw13_g[active_e], dw13_ref[active_e]) >= 0.9999
        assert _cosine_f64(dw2_g[active_e], dw2_ref[active_e]) >= 0.9999

    # 4. Chunked backward where chunk 0 hits only expert 0 and chunk 1 hits only expert 255.
    ids_chk = torch.full((m_bwd, g.top_k), -1, device="cuda", dtype=torch.int32)
    ids_chk[:16, 0] = 0
    ids_chk[16:, 0] = 255
    wts_chk = torch.zeros((m_bwd, g.top_k), device="cuda", dtype=torch.float32)
    wts_chk[:, 0] = 1.0
    _poison_cuda_allocator(64)
    grads_unchunked = _sm100_moe_backward.sm100_swiglu_moe_backward(
        x_bwd, w13, w2, wts_chk, dy_bwd, ids_chk, dw13_dtype=torch.bfloat16, dw2_dtype=torch.bfloat16,
    )
    grads_chunked = _sm100_moe_backward.sm100_swiglu_moe_backward(
        x_bwd, w13, w2, wts_chk, dy_bwd, ids_chk,
        dw13_dtype=torch.bfloat16, dw2_dtype=torch.bfloat16, token_chunk=16, direct_accumulation=True,
    )
    assert int((grads_chunked[1][1:255].view(torch.int16) != 0).sum().item()) == 0
    assert int((grads_chunked[2][1:255].view(torch.int16) != 0).sum().item()) == 0
    assert _diff_bits(grads_chunked[0], grads_unchunked[0]) == 0
    assert _diff_bits(grads_chunked[3], grads_unchunked[3]) == 0
    for active_e in (0, 255):
        assert float(grads_chunked[1][active_e].abs().max().item()) > 0.0
        assert float(grads_chunked[2][active_e].abs().max().item()) > 0.0
        assert _cosine_f64(grads_chunked[1][active_e], grads_unchunked[1][active_e]) >= 0.9999
        assert _cosine_f64(grads_chunked[2][active_e], grads_unchunked[2][active_e]) >= 0.9999


@pytest.mark.gpu
@pytest.mark.sm100
@pytest.mark.skipif(not _has_sm100_quack(), reason="SM100 and QuACK required")
def test_swiglu_moe_backward_non_contiguous_dy_and_accumulators() -> None:
    torch.manual_seed(6602)
    g = _sm100_moe.QWEN35_SM100_MOE
    E, K, H, I = g.local_experts, g.top_k, g.hidden, g.intermediate
    M = 32
    w13 = (torch.randn((E, 2 * I, H), device="cuda", dtype=torch.bfloat16) * (H ** -0.5))
    w2 = (torch.randn((E, H, I), device="cuda", dtype=torch.bfloat16) * (I ** -0.5))
    x = torch.randn((M, H), device="cuda", dtype=torch.bfloat16)
    dy = torch.randn((M, H), device="cuda", dtype=torch.bfloat16)
    ids, wts = _make_routing("uniform", M, E, K, seed=6602, pad_frac=0.2)

    _, st = _sm100_moe.sm100_swiglu_moe_forward_with_state(x, w13, w2, wts, ids)
    ref_rec = _sm100_moe_backward.sm100_swiglu_moe_backward(
        x, w13, w2, wts, dy, ids, dw13_dtype=torch.bfloat16, dw2_dtype=torch.bfloat16,
    )
    ref_st = _sm100_moe_backward.sm100_swiglu_moe_backward_from_state(st, dy, dw_dtype=torch.bfloat16)

    # 1. Padded-row-stride non-contiguous dy.
    dy_wide = torch.full((M, H + 16), float("nan"), device="cuda", dtype=torch.bfloat16)
    dy_nc = dy_wide[:, :H]
    dy_nc.copy_(dy)
    assert not dy_nc.is_contiguous()

    # 2. Contiguous-but-unaligned dy (data_ptr() % 16 != 0).
    dy_1d = torch.empty((M * H + 1,), device="cuda", dtype=torch.bfloat16)
    dy_unaligned = dy_1d[1:].view(M, H)
    dy_unaligned.copy_(dy)
    assert dy_unaligned.is_contiguous() and dy_unaligned.data_ptr() % 16 != 0

    for label, dy_var in (("padded_stride", dy_nc), ("contiguous_unaligned", dy_unaligned)):
        got_rec = _sm100_moe_backward.sm100_swiglu_moe_backward(
            x, w13, w2, wts, dy_var, ids, dw13_dtype=torch.bfloat16, dw2_dtype=torch.bfloat16,
        )
        got_st = _sm100_moe_backward.sm100_swiglu_moe_backward_from_state(st, dy_var, dw_dtype=torch.bfloat16)
        for idx, (a, b) in enumerate(zip(got_rec, ref_rec, strict=True)):
            assert _diff_bits(a, b) == 0, f"rec {label} grad[{idx}] mismatch"
        for idx, (a, b) in enumerate(zip(got_st, ref_st, strict=True)):
            assert _diff_bits(a, b) == 0, f"state {label} grad[{idx}] mismatch"

    # 3. Non-contiguous FP32 accumulators (routing to experts 0 and 1 only; 2..255 empty).
    ids_2e = torch.full((M, K), -1, device="cuda", dtype=torch.int32)
    ids_2e[:, 0] = 0
    ids_2e[:, 1] = 1
    wts_2e = torch.zeros((M, K), device="cuda", dtype=torch.float32)
    wts_2e[:, 0] = 0.6
    wts_2e[:, 1] = 0.4

    ref_2e = _sm100_moe_backward.sm100_swiglu_moe_backward(
        x, w13, w2, wts_2e, dy, ids_2e, dw13_dtype=torch.float32, dw2_dtype=torch.float32,
    )

    acc_dw13_raw = torch.full((E, 2 * I + 8, H), float("nan"), device="cuda", dtype=torch.float32)
    acc_dw2_raw = torch.full((E, H + 8, I), float("nan"), device="cuda", dtype=torch.float32)
    acc_dw13_nc = acc_dw13_raw[:, : 2 * I, :]
    acc_dw2_nc = acc_dw2_raw[:, :H, :]
    assert not acc_dw13_nc.is_contiguous() and not acc_dw2_nc.is_contiguous()

    # overwrite_accumulators=True must clear NaN on empty experts to 0.0 and match active experts.
    _sm100_moe_backward._swiglu_route_vjp_impl(
        x, w13, w2, wts_2e, dy, ids_2e, (True, True, True, True),
        x.shape, torch.float32, torch.float32,
        accumulators=(acc_dw13_nc, acc_dw2_nc),
        direct_accumulation=True,
        overwrite_accumulators=True,
    )
    assert torch.isfinite(acc_dw13_nc).all() and torch.isfinite(acc_dw2_nc).all()
    assert int((acc_dw13_nc[2:].view(torch.int32) != 0).sum().item()) == 0
    assert int((acc_dw2_nc[2:].view(torch.int32) != 0).sum().item()) == 0
    for e in (0, 1):
        assert _cosine_f64(acc_dw13_nc[e], ref_2e[1][e]) >= 0.9999
        assert _cosine_f64(acc_dw2_nc[e], ref_2e[2][e]) >= 0.9999

    # overwrite_accumulators=False must preserve sentinel bit-for-bit on empty experts.
    sentinel = 3.25
    acc_dw13_nc.fill_(sentinel)
    acc_dw2_nc.fill_(sentinel)
    _sm100_moe_backward._swiglu_route_vjp_impl(
        x, w13, w2, wts_2e, dy, ids_2e, (True, True, True, True),
        x.shape, torch.float32, torch.float32,
        accumulators=(acc_dw13_nc, acc_dw2_nc),
        direct_accumulation=True,
        overwrite_accumulators=False,
    )
    assert torch.equal(
        acc_dw13_nc[2:].contiguous().view(torch.int32),
        torch.full_like(acc_dw13_nc[2:].contiguous(), sentinel).view(torch.int32),
    )
    assert torch.equal(
        acc_dw2_nc[2:].contiguous().view(torch.int32),
        torch.full_like(acc_dw2_nc[2:].contiguous(), sentinel).view(torch.int32),
    )
    for e in (0, 1):
        assert _cosine_f64(acc_dw13_nc[e] - sentinel, ref_2e[1][e]) >= 0.9999
        assert _cosine_f64(acc_dw2_nc[e] - sentinel, ref_2e[2][e]) >= 0.9999


@pytest.mark.gpu
@pytest.mark.sm100
@pytest.mark.skipif(not _has_sm100_quack(), reason="SM100 and QuACK required")
def test_non_pow2_e_actual_padded_starts_and_small_m_routed_with_poisoned_memory(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from invariant_kernel.kernels.common.moe import triton_sort

    # 1. Direct gemma4_fwd_padded_starts_kernel test with poisoned adjacent slots [E_ACTUAL:NUM_EXPERTS].
    e_actual, e_pow2, bm = 6, 8, 16
    poison = 777_777
    arena = torch.full((2 * e_pow2 + 1,), poison, dtype=torch.int32, device="cuda")
    counts = arena[:e_actual]
    padded_starts = arena[e_pow2 : e_pow2 + e_actual]
    num_post_pad = arena[2 * e_pow2 : 2 * e_pow2 + 1]
    counts.copy_(torch.tensor([3, 0, 17, 16, 1, 0], dtype=torch.int32, device="cuda"))

    triton_sort.gemma4_fwd_padded_starts_kernel[(1,)](
        counts,
        padded_starts,
        num_post_pad,
        NUM_EXPERTS=e_pow2,
        BLOCK_SIZE_M=bm,
        E_ACTUAL=e_actual,
    )
    assert padded_starts.tolist() == [0, 16, 16, 48, 64, 80]
    assert int(num_post_pad.item()) == 80
    assert arena[e_actual:e_pow2].tolist() == [poison, poison]
    assert arena[e_pow2 + e_actual : 2 * e_pow2].tolist() == [poison, poison]

    # 2. End-to-end _triton_small_m_routed & sm100_swiglu_moe_forward across non-pow2 E in {6, 192}
    #    with poisoned caching-allocator blocks and pure-PyTorch FP32 SwiGLU reference.
    torch.manual_seed(6609)
    for e_loc, inter in ((6, 192), (6, 128), (192, 128)):
        h_dim, top_k, m_tok = 256, 2, 33
        x = torch.randn((m_tok, h_dim), device="cuda", dtype=torch.bfloat16) * 0.5
        w13 = torch.randn((e_loc, 2 * inter, h_dim), device="cuda", dtype=torch.bfloat16) * (h_dim**-0.5)
        w2 = torch.randn((e_loc, h_dim, inter), device="cuda", dtype=torch.bfloat16) * (inter**-0.5)
        ids, wts = _make_routing("skewed", m_tok, e_loc, top_k, seed=700 + e_loc + inter, pad_frac=0.15)

        # Prime & release poisoned int32 blocks in the CUDA caching allocator right before launch.
        poison_blocks = [
            torch.full((sz,), 0x3FFF_FFFF, dtype=torch.int32, device="cuda")
            for sz in (8, 16, 64, 256, 512, 1024, 4096)
        ]
        del poison_blocks

        y_auto = _sm100_moe.sm100_swiglu_moe_forward(x, w13, w2, wts, ids)
        assert torch.isfinite(y_auto).all()

        with monkeypatch.context() as mp:
            mp.setattr(_sm100_moe, "supports_cute_small_m", lambda *_a, **_kw: False)
            poison_blocks = [
                torch.full((sz,), 0x3FFF_FFFF, dtype=torch.int32, device="cuda")
                for sz in (8, 16, 64, 256, 512, 1024, 4096)
            ]
            del poison_blocks
            y_triton = _sm100_moe.sm100_swiglu_moe_forward(x, w13, w2, wts, ids)
            y_triton_sub = _sm100_moe.sm100_swiglu_moe_forward(
                x[:9].contiguous(), w13, w2, wts[:9].contiguous(), ids[:9].contiguous()
            )
        assert _diff_bits(y_triton, y_auto) == 0
        assert _diff_bits(y_triton_sub, y_triton[:9]) == 0

        # Independent pure-PyTorch FP32 SwiGLU reference.
        y_ref = torch.zeros((m_tok, h_dim), device="cuda", dtype=torch.float32)
        for tok in range(m_tok):
            for slot in range(top_k):
                eid = int(ids[tok, slot].item())
                if 0 <= eid < e_loc:
                    gu = x[tok].float() @ w13[eid].float().t()
                    gate, up = gu[:inter], gu[inter:]
                    act = torch.nn.functional.silu(gate) * up
                    y_ref[tok] += float(wts[tok, slot].item()) * (act @ w2[eid].float().t())
        assert _cosine_f64(y_triton, y_ref) >= 0.9999
