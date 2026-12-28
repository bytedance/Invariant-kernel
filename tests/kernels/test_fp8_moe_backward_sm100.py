# Copyright (c) 2026 ByteDance Ltd. and/or its affiliates
# SPDX-License-Identifier: MIT

"""CPU contract + SM100 GPU verification tests for zero-host-sync FP8 MoE backward."""

from __future__ import annotations

import ast
import inspect
from pathlib import Path
from types import SimpleNamespace

import pytest
import torch

from invariant_kernel.kernels.common.arch import is_sm100
from invariant_kernel.kernels.common.fp8.moe import (
    fp8_moe_prepare_expert_weights,
    sm100_fp8_swiglu_moe_autograd,
    sm100_fp8_swiglu_moe_forward_with_state,
)
from invariant_kernel.kernels.common.fp8.moe_backward import (
    sm100_fp8_moe_backward_dedup,
    sm100_fp8_swiglu_moe_backward,
    sm100_fp8_swiglu_moe_backward_from_state,
)
from invariant_kernel.kernels.common.fp8.quant import (
    FP8_BWD_SCALE_FLOOR,
    fp8_quantize_act_1x128,
    fp8_quantize_weight_128x128,
)

REPO_ROOT = Path(__file__).resolve().parents[2]
MOE_BWD_PATH = REPO_ROOT / "src" / "invariant_kernel" / "kernels" / "common" / "fp8" / "moe_backward.py"


def _require_sm100() -> torch.device:
    if not torch.cuda.is_available():
        pytest.skip("SM100 CUDA required")
    device = torch.device("cuda")
    if not is_sm100(device):
        pytest.skip("SM100 CUDA required")
    return device


def _cos_and_rel(ref: torch.Tensor, got: torch.Tensor) -> tuple[float, float]:
    af = ref.float().reshape(-1)
    bf = got.float().reshape(-1)
    cos = torch.nn.functional.cosine_similarity(af, bf, dim=0).item()
    rel = (af - bf).norm().item() / (af.norm().item() + 1e-12)
    return float(cos), float(rel)


def _pack_fp8_rows(x: torch.Tensor, *, amax_floor: float | None = None) -> torch.Tensor:
    q, s = (
        fp8_quantize_act_1x128(x, use_ue8m0=True, pack_ue8m0=True, amax_floor=amax_floor)
        if amax_floor is not None
        else fp8_quantize_act_1x128(x, use_ue8m0=True, pack_ue8m0=True)
    )
    hidden = int(x.shape[1])
    s_cols = (hidden + 511) // 512
    row_bytes = ((hidden + s_cols * 4 + 15) // 16) * 16
    out = torch.zeros((x.shape[0], row_bytes), dtype=torch.uint8, device=x.device)
    out[:, :hidden] = q.view(torch.uint8)
    out[:, hidden : hidden + s_cols * 4] = (
        s.contiguous().reshape(-1).view(torch.uint8).reshape(x.shape[0], s_cols * 4)
    )
    return out


def _make_dedup_fixture(
    *,
    device: torch.device,
    num_experts: int,
    hidden: int,
    inter: int,
    top_k: int,
    n_tok: int,
    counts: torch.Tensor,
    seed: int = 0,
) -> dict[str, torch.Tensor | int]:
    gen = torch.Generator(device="cpu").manual_seed(seed)
    n_slot = int(counts.sum().item())
    x = (torch.randn((n_tok, hidden), generator=gen, dtype=torch.float32) * 0.5).to(
        device=device, dtype=torch.bfloat16
    )
    dy = (torch.randn((n_tok, hidden), generator=gen, dtype=torch.float32) * 0.5).to(
        device=device, dtype=torch.bfloat16
    )
    w13 = (torch.randn((num_experts, 2 * inter, hidden), generator=gen, dtype=torch.float32) * 0.02).to(
        device=device, dtype=torch.bfloat16
    )
    w2 = (torch.randn((num_experts, hidden, inter), generator=gen, dtype=torch.float32) * 0.02).to(
        device=device, dtype=torch.bfloat16
    )
    cu = torch.zeros((num_experts + 1,), dtype=torch.int32, device=device)
    cu[1:] = counts.to(device=device, dtype=torch.int32).cumsum(0)

    if n_slot > 0:
        # Construct consistent (rows, inverse, tok_bounds) where each token u owns [tok_bounds[u,0], tok_bounds[u,1]).
        perm = torch.randperm(n_slot, generator=gen, dtype=torch.int32)
        rows_cpu = torch.empty((n_slot,), dtype=torch.int32)
        tok_ids = torch.arange(n_slot, dtype=torch.int32) % max(n_tok, 1)
        tok_order = torch.argsort(tok_ids, stable=True)
        inv_cpu = perm[tok_order].to(torch.int32)
        rows_cpu[inv_cpu.long()] = tok_ids[tok_order]
        tok_counts = torch.bincount(tok_ids.long(), minlength=n_tok).to(torch.int32)
        tok_ends = tok_counts.cumsum(0, dtype=torch.int32)
        tok_starts = tok_ends - tok_counts
        tok_bounds = torch.stack([tok_starts, tok_ends], dim=1).to(device=device, dtype=torch.int32).contiguous()
        rows = rows_cpu.to(device=device).contiguous()
        inverse = inv_cpu.to(device=device).contiguous()
        sorted_scores = (torch.rand((n_slot,), generator=gen, dtype=torch.float32) * 0.25 + 0.05).to(device=device)
        recv_totals = torch.tensor([n_tok, n_slot], dtype=torch.int32, device=device)
    else:
        rows = torch.zeros((0,), dtype=torch.int32, device=device)
        inverse = torch.zeros((0,), dtype=torch.int32, device=device)
        tok_bounds = torch.zeros((n_tok, 2), dtype=torch.int32, device=device)
        sorted_scores = torch.zeros((0,), dtype=torch.float32, device=device)
        recv_totals = torch.tensor([0, 0], dtype=torch.int32, device=device)

    return {
        "x": x,
        "dy": dy,
        "w13": w13,
        "w2": w2,
        "cu": cu,
        "rows": rows,
        "inverse": inverse,
        "sorted_scores": sorted_scores,
        "tok_bounds": tok_bounds,
        "recv_totals": recv_totals,
        "n_tok": n_tok,
        "n_slot": n_slot,
        "top_k": top_k,
    }


def _bf16_dedup_reference(
    x: torch.Tensor,
    dy: torch.Tensor,
    w13: torch.Tensor,
    w2: torch.Tensor,
    cu: torch.Tensor,
    rows: torch.Tensor,
    inverse: torch.Tensor,
    sorted_scores: torch.Tensor,
    tok_bounds: torch.Tensor,
    recv_totals: torch.Tensor,
    *,
    dw13_dtype: torch.dtype = torch.bfloat16,
    dw2_dtype: torch.dtype = torch.bfloat16,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """Exact PyTorch FP32/BF16 reference for deduplicated routed SwiGLU MoE backward."""
    num_experts, two_i, hidden = map(int, w13.shape)
    inter = two_i // 2
    n_tok = int(x.shape[0])
    n_slot = int(rows.shape[0])
    dev = x.device

    cu_cpu = cu.cpu().tolist()
    dw13 = torch.zeros((num_experts, two_i, hidden), dtype=torch.float32, device=dev)
    dw2 = torch.zeros((num_experts, hidden, inter), dtype=torch.float32, device=dev)
    sorted_dx = torch.zeros((n_slot, hidden), dtype=torch.float32, device=dev)
    dscore = torch.zeros((n_slot,), dtype=torch.float32, device=dev)

    for e in range(num_experts):
        s, end = cu_cpu[e], cu_cpu[e + 1]
        if end <= s:
            continue
        idx = rows[s:end].long()
        xe = x[idx].float()
        dye = dy[idx].float()
        sc = sorted_scores[s:end].float().unsqueeze(-1)
        w13e = w13[e].float()
        w2e = w2[e].float()

        fc1 = xe @ w13e.T
        gate, up = fc1[:, :inter], fc1[:, inter:]
        sig = torch.sigmoid(gate)
        silu = gate * sig
        act = silu * up
        d_act = dye @ w2e

        dscore[s:end] = (act * d_act).sum(dim=-1)
        postact = act * sc
        dw2[e] = dye.T @ postact

        dout_s = d_act * sc
        dgate = (dout_s * up) * (sig * (1.0 + gate * (1.0 - sig)))
        dup = dout_s * silu
        dfc1 = torch.cat([dgate, dup], dim=-1)
        dw13[e] = dfc1.T @ xe
        sorted_dx[s:end] = dfc1 @ w13e

    dx_uniq = torch.zeros((n_tok, hidden), dtype=torch.float32, device=dev)
    n_active_tok = int(recv_totals[0].item())
    tb_cpu = tok_bounds[:n_active_tok].cpu().tolist()
    inv_cpu = inverse.cpu().tolist()
    for u, (st, en) in enumerate(tb_cpu):
        for s_idx in range(st, en):
            slot = inv_cpu[s_idx]
            if slot >= 0:
                dx_uniq[u] += sorted_dx[slot]
    return dx_uniq.to(torch.bfloat16), dw13.to(dw13_dtype), dw2.to(dw2_dtype), dscore


# ---------------------------------------------------------------------------
# CPU Contract Tests (no GPU required)
# ---------------------------------------------------------------------------


def test_fp8_moe_backward_exports_and_signatures() -> None:
    sig_dedup = inspect.signature(sm100_fp8_moe_backward_dedup)
    for required_kw in (
        "n_recv_tok_buf",
        "n_recv_slot_buf",
        "ep_size",
        "top_k",
        "needs",
        "dw13_acc",
        "dw2_acc",
        "overwrite_acc",
        "dw13_dtype",
        "dw2_dtype",
        "wait_before_epi_ev",
        "on_dscore_ready",
        "on_dx_ready",
        "hidden",
        "x_uniq_prequant_packed",
        "dy_uniq_prequant_packed",
        "x_uniq_fp8",
        "dy_uniq_fp8",
        "overlap_dg_sms",
        "overlap_dg_dw13_sms",
        "dx_dtype",
        "use_ue8m0",
        "precomputed_fc1_box",
        "t_pad_cap_override",
        "wt_cache",
        "overlap_dg_dact_sms",
        "overlap_x_col_before_dy",
    ):
        assert required_kw in sig_dedup.parameters, f"Missing kwarg {required_kw}"

    sig_ag = inspect.signature(sm100_fp8_swiglu_moe_autograd)
    assert "fp8_backward" in sig_ag.parameters
    assert sig_ag.parameters["fp8_backward"].default is False

    sig_st = inspect.signature(sm100_fp8_swiglu_moe_backward_from_state)
    assert "dw13_dtype" in sig_st.parameters and "dw2_dtype" in sig_st.parameters
    sig_ep1 = inspect.signature(sm100_fp8_swiglu_moe_backward)
    assert "expert_offset" in sig_ep1.parameters


def test_fp8_moe_backward_acyclicity_no_env_no_inline_ptx() -> None:
    src = MOE_BWD_PATH.read_text(encoding="utf-8")
    tree = ast.parse(src, filename=str(MOE_BWD_PATH))
    forbidden_imports = ("glm5", "qwen35", "qwen38", "gemma4", "integrations", "backward")
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            for alias in node.names:
                for bad in forbidden_imports:
                    assert bad not in alias.name, f"Forbidden import {alias.name}"
        elif isinstance(node, ast.ImportFrom):
            mod = node.module or ""
            # Allow ..moe.sm100_swiglu_backward and shared .backward weight transpose/quant helpers, never model kernels.
            if mod in ("moe.sm100_swiglu_backward", "backward"):
                continue
            for bad in forbidden_imports:
                assert bad not in mod, f"Forbidden import-from {mod}"
        elif isinstance(node, ast.Attribute):
            assert node.attr not in ("environ", "getenv", "inline_asm", "inline_ptx"), (
                f"Forbidden attribute {node.attr} in moe_backward.py"
            )
    assert "os.environ" not in src and "os.getenv" not in src


def test_fp8_moe_backward_cpu_fail_closed_and_prepare_weights() -> None:
    torch.manual_seed(0)
    w13 = torch.randn((2, 256, 256), dtype=torch.bfloat16) * 0.05
    w2 = torch.randn((2, 256, 128), dtype=torch.bfloat16) * 0.05
    x = torch.randn((4, 256), dtype=torch.bfloat16)
    dy = torch.randn((4, 256), dtype=torch.bfloat16)
    cu = torch.tensor([0, 2, 4], dtype=torch.int32)
    rows = torch.tensor([0, 1, 2, 3], dtype=torch.int32)
    inv = torch.tensor([0, 1, 2, 3], dtype=torch.int32)
    scores = torch.ones((4,), dtype=torch.float32)
    tb = torch.tensor([[0, 1], [1, 2], [2, 3], [3, 4]], dtype=torch.int32)
    rt = torch.tensor([4, 4], dtype=torch.int32)

    with pytest.raises(ValueError, match="use_ue8m0=True"):
        sm100_fp8_moe_backward_dedup(
            [x], [dy], w13, w2, cu, rows, inv, scores, tb, rt,
            n_recv_tok_buf=4, n_recv_slot_buf=4, ep_size=1, top_k=1,
            needs=(True, True, True, True), dw13_acc=None, dw2_acc=None, overwrite_acc=True,
            dw13_dtype=torch.bfloat16, dw2_dtype=torch.bfloat16, use_ue8m0=False,
        )

    with pytest.raises(RuntimeError, match="SM100"):
        sm100_fp8_moe_backward_dedup(
            [x], [dy], w13, w2, cu, rows, inv, scores, tb, rt,
            n_recv_tok_buf=4, n_recv_slot_buf=4, ep_size=1, top_k=1,
            needs=(True, True, True, True), dw13_acc=None, dw2_acc=None, overwrite_acc=True,
            dw13_dtype=torch.bfloat16, dw2_dtype=torch.bfloat16,
        )

    with pytest.raises(RuntimeError, match="SM100"):
        sm100_fp8_swiglu_moe_backward(
            x, w13, w2, torch.ones((4, 1)), dy, torch.zeros((4, 1), dtype=torch.int32)
        )

    # fp8_moe_prepare_expert_weights supports scale_fp32 and (q, s) tuple carriers on CPU.
    w13_q, w13_s = fp8_quantize_weight_128x128(w13, use_ue8m0=True, transform_for_deepgemm=False)
    w2_q, w2_s = fp8_quantize_weight_128x128(w2, use_ue8m0=True, transform_for_deepgemm=False)
    c13 = SimpleNamespace(qdata=w13_q, scale_fp32=w13_s)
    (p13_q, p13_s), (p2_q, p2_s) = fp8_moe_prepare_expert_weights(c13, (w2_q, w2_s), use_ue8m0=True)
    assert torch.equal(p13_q.view(torch.uint8), w13_q.view(torch.uint8))
    assert torch.equal(p13_s, w13_s)
    assert torch.equal(p2_q.view(torch.uint8), w2_q.view(torch.uint8))
    assert torch.equal(p2_s, w2_s)


# ---------------------------------------------------------------------------
# SM100 GPU Tests
# ---------------------------------------------------------------------------


@pytest.mark.gpu
@pytest.mark.parametrize(
    "case_name,E,H,I,K,n_tok,dist,dw_dtype",
    [
        ("uniform_bf16", 8, 1024, 512, 4, 256, "uniform", torch.bfloat16),
        ("uniform_fp32", 8, 1024, 512, 4, 256, "uniform", torch.float32),
        ("skewed_90pct", 16, 1024, 512, 4, 512, "skewed90", torch.bfloat16),
        ("empty_experts", 12, 1024, 512, 4, 256, "empty_half", torch.bfloat16),
        ("m1_single_tok", 8, 1024, 512, 2, 1, "m1", torch.bfloat16),
        ("non128_counts_tailI", 8, 1024, 640, 4, 129, "prime_tail", torch.bfloat16),
        ("e256_over128_groups", 256, 512, 256, 4, 512, "uniform", torch.bfloat16),
    ],
)
def test_sm100_fp8_moe_backward_dedup_accuracy_and_distributions(
    case_name: str,
    E: int,
    H: int,
    I: int,
    K: int,
    n_tok: int,
    dist: str,
    dw_dtype: torch.dtype,
) -> None:
    device = _require_sm100()
    n_slot = n_tok * K
    if dist == "uniform":
        base = n_slot // E
        counts = torch.full((E,), base, dtype=torch.int32)
        counts[0] += n_slot - int(counts.sum().item())
    elif dist == "skewed90":
        counts = torch.full((E,), int(n_slot * 0.10) // (E - 1), dtype=torch.int32)
        counts[0] = n_slot - int(counts[1:].sum().item())
    elif dist == "empty_half":
        counts = torch.zeros((E,), dtype=torch.int32)
        active = [0, 3, 5, 7, 11]
        per = n_slot // len(active)
        for idx in active:
            counts[idx] = per
        counts[active[0]] += n_slot - int(counts.sum().item())
    elif dist == "m1":
        counts = torch.zeros((E,), dtype=torch.int32)
        counts[2] = 1
        counts[5] = 1
    elif dist == "prime_tail":
        counts = torch.tensor([1, 17, 127, 129, 0, 63, 131, n_slot - 468], dtype=torch.int32)
    else:
        raise ValueError(dist)

    fx = _make_dedup_fixture(
        device=device, num_experts=E, hidden=H, inter=I, top_k=K, n_tok=n_tok, counts=counts, seed=42
    )
    ref = _bf16_dedup_reference(
        fx["x"], fx["dy"], fx["w13"], fx["w2"], fx["cu"], fx["rows"], fx["inverse"],
        fx["sorted_scores"], fx["tok_bounds"], fx["recv_totals"],
        dw13_dtype=dw_dtype, dw2_dtype=dw_dtype,
    )
    x_box = [fx["x"]]
    dy_box = [fx["dy"]]
    got = sm100_fp8_moe_backward_dedup(
        x_box, dy_box, fx["w13"], fx["w2"], fx["cu"], fx["rows"], fx["inverse"],
        fx["sorted_scores"], fx["tok_bounds"], fx["recv_totals"],
        n_recv_tok_buf=n_tok, n_recv_slot_buf=n_slot, ep_size=8, top_k=K,
        needs=(True, True, True, True), dw13_acc=None, dw2_acc=None, overwrite_acc=True,
        dw13_dtype=dw_dtype, dw2_dtype=dw_dtype,
    )
    assert x_box[0] is None and dy_box[0] is None
    for name, r_t, g_t in zip(("dx", "dw13", "dw2", "dscore"), ref, got):
        assert g_t is not None and g_t.shape == r_t.shape and g_t.dtype == r_t.dtype
        assert torch.isfinite(g_t).all(), f"{case_name}:{name} has non-finite values"
        cos, rel = _cos_and_rel(r_t, g_t)
        # Tiny 2-element scalar dscore vectors (M=1, K=2) have higher angular variance under ~6% E4M3 noise.
        min_cos = 0.99 if (name == "dscore" and g_t.numel() <= 4) else 0.997
        max_rel = 0.13 if (name == "dscore" and g_t.numel() <= 4) else 0.075
        assert cos >= min_cos, f"{case_name}:{name} cos={cos:.6f} < {min_cos}"
        assert rel <= max_rel, f"{case_name}:{name} rel={rel:.4f} > {max_rel}"

    # Empty experts MUST have exact 0.0 weight gradients.
    for e_idx in range(E):
        if int(counts[e_idx].item()) == 0:
            assert got[1][e_idx].abs().max().item() == 0.0
            assert got[2][e_idx].abs().max().item() == 0.0


@pytest.mark.gpu
def test_sm100_fp8_moe_backward_dedup_empty_and_zero_capacity() -> None:
    device = _require_sm100()
    E, H, I, K = 8, 512, 256, 4
    w13 = torch.randn((E, 2 * I, H), dtype=torch.bfloat16, device=device) * 0.02
    w2 = torch.randn((E, H, I), dtype=torch.bfloat16, device=device) * 0.02

    # 1. Static non-zero buffer with all-empty cu[E] == 0 (e.g. idle EP rank).
    cu_z = torch.zeros((E + 1,), dtype=torch.int32, device=device)
    rows_z = torch.zeros((64,), dtype=torch.int32, device=device)
    inv_z = torch.full((64,), -1, dtype=torch.int32, device=device)
    sc_z = torch.zeros((64,), dtype=torch.float32, device=device)
    tb_z = torch.zeros((16, 2), dtype=torch.int32, device=device)
    rt_z = torch.tensor([0, 0], dtype=torch.int32, device=device)
    x_z = torch.randn((16, H), dtype=torch.bfloat16, device=device)
    dy_z = torch.randn((16, H), dtype=torch.bfloat16, device=device)

    dx, dw13, dw2, ds = sm100_fp8_moe_backward_dedup(
        [x_z], [dy_z], w13, w2, cu_z, rows_z, inv_z, sc_z, tb_z, rt_z,
        n_recv_tok_buf=16, n_recv_slot_buf=64, ep_size=8, top_k=K,
        needs=(True, True, True, True), dw13_acc=None, dw2_acc=None, overwrite_acc=True,
        dw13_dtype=torch.bfloat16, dw2_dtype=torch.bfloat16,
    )
    assert dw13.abs().max().item() == 0.0
    assert dw2.abs().max().item() == 0.0
    assert ds.abs().max().item() == 0.0

    # 2. Zero-capacity buffer (n_recv_slot_buf == 0) with callbacks & accumulator preservation.
    dw13_acc = torch.full_like(w13, 3.0)
    dw2_acc = torch.full_like(w2, 5.0)
    got_cb = {}
    dx0, dw13_0, dw2_0, ds0 = sm100_fp8_moe_backward_dedup(
        [x_z[:0]], [dy_z[:0]], w13, w2, cu_z, rows_z[:0], inv_z[:0], sc_z[:0], tb_z[:0], rt_z,
        n_recv_tok_buf=0, n_recv_slot_buf=0, ep_size=8, top_k=K,
        needs=(True, True, True, True), dw13_acc=dw13_acc, dw2_acc=dw2_acc, overwrite_acc=False,
        dw13_dtype=torch.bfloat16, dw2_dtype=torch.bfloat16,
        on_dscore_ready=lambda t: got_cb.__setitem__("ds", t),
        on_dx_ready=lambda t: got_cb.__setitem__("dx", t),
    )
    assert dx0 is None and ds0 is None
    assert got_cb["ds"].shape == (0,) and got_cb["dx"].shape == (0, H)
    assert (dw13_0 == 3.0).all() and (dw2_0 == 5.0).all()


@pytest.mark.gpu
@pytest.mark.parametrize("dw_dtype", [torch.bfloat16, torch.float32])
def test_sm100_fp8_moe_backward_dedup_multiwave_accum_callbacks_and_needs(dw_dtype: torch.dtype) -> None:
    device = _require_sm100()
    import deep_gemm

    E, H, I, K = 8, 1024, 512, 4
    counts_w0 = torch.tensor([64, 0, 128, 32, 96, 64, 64, 64], dtype=torch.int32)
    counts_w1 = torch.tensor([0, 128, 64, 160, 0, 32, 96, 32], dtype=torch.int32)
    fx0 = _make_dedup_fixture(device=device, num_experts=E, hidden=H, inter=I, top_k=K, n_tok=128, counts=counts_w0, seed=11)
    fx1 = _make_dedup_fixture(device=device, num_experts=E, hidden=H, inter=I, top_k=K, n_tok=128, counts=counts_w1, seed=12)
    # Share weights across waves.
    fx1["w13"], fx1["w2"] = fx0["w13"], fx0["w2"]

    ref0 = _bf16_dedup_reference(
        fx0["x"], fx0["dy"], fx0["w13"], fx0["w2"], fx0["cu"], fx0["rows"], fx0["inverse"],
        fx0["sorted_scores"], fx0["tok_bounds"], fx0["recv_totals"], dw13_dtype=dw_dtype, dw2_dtype=dw_dtype,
    )
    ref1 = _bf16_dedup_reference(
        fx1["x"], fx1["dy"], fx1["w13"], fx1["w2"], fx1["cu"], fx1["rows"], fx1["inverse"],
        fx1["sorted_scores"], fx1["tok_bounds"], fx1["recv_totals"], dw13_dtype=dw_dtype, dw2_dtype=dw_dtype,
    )

    dw13_acc = torch.full((E, 2 * I, H), 99.0, dtype=dw_dtype, device=device)
    dw2_acc = torch.full((E, H, I), -77.0, dtype=dw_dtype, device=device)
    ev = torch.cuda.Event()
    ev.record()
    prev_sms = deep_gemm.get_num_sms()
    cb_log: list[str] = []

    # Wave 0: overwrite_acc=True (must overwrite garbage 99/-77 including empty expert 1!)
    dx0, dw13_0, dw2_0, ds0 = sm100_fp8_moe_backward_dedup(
        [fx0["x"]], [fx0["dy"]], fx0["w13"], fx0["w2"], fx0["cu"], fx0["rows"], fx0["inverse"],
        fx0["sorted_scores"], fx0["tok_bounds"], fx0["recv_totals"],
        n_recv_tok_buf=128, n_recv_slot_buf=512, ep_size=8, top_k=K,
        needs=(True, True, True, True), dw13_acc=dw13_acc, dw2_acc=dw2_acc, overwrite_acc=True,
        dw13_dtype=dw_dtype, dw2_dtype=dw_dtype,
        wait_before_epi_ev=ev,
        on_dscore_ready=lambda t: cb_log.append(f"ds0:{t.shape[0]}"),
        on_dx_ready=lambda t: cb_log.append(f"dx0:{t.shape[0]}"),
        overlap_dg_sms=max(16, prev_sms - 16),
        overlap_dg_dw13_sms=max(16, prev_sms - 16),
    )
    assert dx0 is None and ds0 is None
    assert dw13_0 is dw13_acc and dw2_0 is dw2_acc
    assert cb_log == ["ds0:512", "dx0:128"]
    assert deep_gemm.get_num_sms() == prev_sms
    assert dw13_acc[1].abs().max().item() == 0.0 and dw2_acc[1].abs().max().item() == 0.0

    # Wave 1: overwrite_acc=False (must accumulate onto Wave 0, preserving Wave 0 on experts 0 & 4!)
    _, dw13_1, dw2_1, _ = sm100_fp8_moe_backward_dedup(
        [fx1["x"]], [fx1["dy"]], fx1["w13"], fx1["w2"], fx1["cu"], fx1["rows"], fx1["inverse"],
        fx1["sorted_scores"], fx1["tok_bounds"], fx1["recv_totals"],
        n_recv_tok_buf=128, n_recv_slot_buf=512, ep_size=8, top_k=K,
        needs=(True, True, True, True), dw13_acc=dw13_acc, dw2_acc=dw2_acc, overwrite_acc=False,
        dw13_dtype=dw_dtype, dw2_dtype=dw_dtype,
    )
    assert dw13_1 is dw13_acc and dw2_1 is dw2_acc
    cos13, rel13 = _cos_and_rel(ref0[1].float() + ref1[1].float(), dw13_acc)
    cos2, rel2 = _cos_and_rel(ref0[2].float() + ref1[2].float(), dw2_acc)
    assert cos13 >= 0.997 and rel13 <= 0.075
    assert cos2 >= 0.997 and rel2 <= 0.075

    # Partial needs permutations (exercises Triton fallback branches of dSwiGLU).
    for needs in (
        (True, False, False, False),
        (False, True, False, False),
        (False, False, True, False),
        (True, True, False, True),
        (False, False, False, False),
    ):
        res = sm100_fp8_moe_backward_dedup(
            [fx0["x"]], [fx0["dy"]], fx0["w13"], fx0["w2"], fx0["cu"], fx0["rows"], fx0["inverse"],
            fx0["sorted_scores"], fx0["tok_bounds"], fx0["recv_totals"],
            n_recv_tok_buf=128, n_recv_slot_buf=512, ep_size=8, top_k=K,
            needs=needs, dw13_acc=None, dw2_acc=None, overwrite_acc=True,
            dw13_dtype=dw_dtype, dw2_dtype=dw_dtype,
        )
        for idx, want in enumerate(needs):
            if want:
                assert res[idx] is not None
                cos_i, _ = _cos_and_rel(ref0[idx], res[idx])
                assert cos_i >= 0.997, f"needs={needs} idx={idx} cos={cos_i}"
            else:
                assert res[idx] is None


@pytest.mark.gpu
def test_sm100_fp8_moe_backward_dedup_input_formats_and_lazy_scale_guard() -> None:
    device = _require_sm100()
    E, H, I, K = 8, 1024, 512, 4
    counts = torch.full((E,), 128, dtype=torch.int32)
    fx = _make_dedup_fixture(device=device, num_experts=E, hidden=H, inter=I, top_k=K, n_tok=256, counts=counts, seed=21)
    ref = _bf16_dedup_reference(
        fx["x"], fx["dy"], fx["w13"], fx["w2"], fx["cu"], fx["rows"], fx["inverse"],
        fx["sorted_scores"], fx["tok_bounds"], fx["recv_totals"],
    )

    w13_q, w13_s_packed = fp8_quantize_weight_128x128(fx["w13"], use_ue8m0=True, round_bf16=True, transform_for_deepgemm=True)
    w2_q, w2_s_packed = fp8_quantize_weight_128x128(fx["w2"], use_ue8m0=True, round_bf16=True, transform_for_deepgemm=True)

    # Guard: Glm5Fp8Weight-style wrapper with .scale_packed must NEVER trigger lazy .scale FP32 unpack!
    class _PackedOnlyCarrier:
        def __init__(self, qdata: torch.Tensor, scale_packed: torch.Tensor):
            self.qdata = qdata
            self.scale_packed = scale_packed

        @property
        def scale(self):
            raise AssertionError("Lazy .scale FP32 unpack should NOT be accessed when .scale_packed exists")

    # 1. Packed P2P FP8 uint8 activations + packed-only weight carrier.
    x_pack = _pack_fp8_rows(fx["x"])
    dy_pack = _pack_fp8_rows(fx["dy"])
    got_pack = sm100_fp8_moe_backward_dedup(
        [x_pack], [dy_pack],
        _PackedOnlyCarrier(w13_q, w13_s_packed),
        _PackedOnlyCarrier(w2_q, w2_s_packed),
        fx["cu"], fx["rows"], fx["inverse"], fx["sorted_scores"], fx["tok_bounds"], fx["recv_totals"],
        n_recv_tok_buf=256, n_recv_slot_buf=1024, ep_size=8, top_k=K,
        needs=(True, True, True, True), dw13_acc=None, dw2_acc=None, overwrite_acc=True,
        dw13_dtype=torch.bfloat16, dw2_dtype=torch.bfloat16,
        hidden=H, x_uniq_prequant_packed=True, dy_uniq_prequant_packed=True,
    )
    for name, r_t, g_t in zip(("dx", "dw13", "dw2", "ds"), ref, got_pack):
        cos, rel = _cos_and_rel(r_t, g_t)
        assert cos >= 0.997 and rel <= 0.075, f"pack {name}: cos={cos}, rel={rel}"

    # 2. Tuple FP8 (q, s) activations + tuple FP8 (q, s_fp32) weights.
    x_q, x_s = fp8_quantize_act_1x128(fx["x"], use_ue8m0=True, pack_ue8m0=True)
    dy_q, dy_s = fp8_quantize_act_1x128(fx["dy"], use_ue8m0=True, pack_ue8m0=True)
    w13_q_f, w13_s_f = fp8_quantize_weight_128x128(fx["w13"], use_ue8m0=True, round_bf16=True, transform_for_deepgemm=False)
    w2_q_f, w2_s_f = fp8_quantize_weight_128x128(fx["w2"], use_ue8m0=True, round_bf16=True, transform_for_deepgemm=False)
    got_tup = sm100_fp8_moe_backward_dedup(
        [None], [None], (w13_q_f, w13_s_f), (w2_q_f, w2_s_f),
        fx["cu"], fx["rows"], fx["inverse"], fx["sorted_scores"], fx["tok_bounds"], fx["recv_totals"],
        n_recv_tok_buf=256, n_recv_slot_buf=1024, ep_size=8, top_k=K,
        needs=(True, True, True, True), dw13_acc=None, dw2_acc=None, overwrite_acc=True,
        dw13_dtype=torch.bfloat16, dw2_dtype=torch.bfloat16,
        x_uniq_fp8=(x_q, x_s), dy_uniq_fp8=(dy_q, dy_s),
    )
    for name, r_t, g_t in zip(("dx", "dw13", "dw2", "ds"), ref, got_tup):
        cos, rel = _cos_and_rel(r_t, g_t)
        assert cos >= 0.997 and rel <= 0.075, f"tuple {name}: cos={cos}, rel={rel}"


@pytest.mark.gpu
@pytest.mark.parametrize(
    "H,I,K,expert_offset,w_dtype",
    [
        (512, 256, 4, 0, torch.bfloat16),    # can_use_state=True (from_state path, 4 GEMMs)
        (512, 256, 4, 4, torch.float32),     # expert_offset > 0 + FP32 weight grads
        (256, 256, 4, 0, torch.bfloat16),    # can_use_state=False (standalone path, 5 GEMMs)
    ],
)
def test_sm100_fp8_moe_ep1_autograd_and_from_state(
    H: int, I: int, K: int, expert_offset: int, w_dtype: torch.dtype
) -> None:
    device = _require_sm100()
    torch.manual_seed(31)
    E, M = 8, 128
    x0 = torch.randn((M, H), dtype=torch.bfloat16, device=device) * 0.5
    w13_0 = torch.randn((E, 2 * I, H), dtype=w_dtype, device=device) * 0.02
    w2_0 = torch.randn((E, H, I), dtype=w_dtype, device=device) * 0.02
    logits = torch.randn((M, E + expert_offset), dtype=torch.float32, device=device)
    vals, ids = torch.topk(logits, k=K, dim=-1)
    wts_0 = torch.softmax(vals, dim=-1)
    ids_i32 = ids.to(torch.int32)
    grad_out = torch.randn((M, H), dtype=torch.bfloat16, device=device) * 0.5

    # Default fp8_backward=False (BF16 STE reference)
    x_ref = x0.clone().requires_grad_(True)
    w13_ref = w13_0.clone().requires_grad_(True)
    w2_ref = w2_0.clone().requires_grad_(True)
    wts_ref = wts_0.clone().requires_grad_(True)
    y_ref = sm100_fp8_swiglu_moe_autograd(
        x_ref, w13_ref, w2_ref, wts_ref, ids_i32, use_ue8m0=True, expert_offset=expert_offset, fp8_backward=False
    )
    y_ref.backward(grad_out)

    # Pure FP8 backward (fp8_backward=True)
    x_fp8 = x0.clone().requires_grad_(True)
    w13_fp8 = w13_0.clone().requires_grad_(True)
    w2_fp8 = w2_0.clone().requires_grad_(True)
    wts_fp8 = wts_0.clone().requires_grad_(True)
    y_fp8 = sm100_fp8_swiglu_moe_autograd(
        x_fp8, w13_fp8, w2_fp8, wts_fp8, ids_i32, use_ue8m0=True, expert_offset=expert_offset, fp8_backward=True
    )
    # Forward must remain 0-ULP identical!
    assert torch.equal(y_fp8.view(torch.uint16), y_ref.view(torch.uint16))
    y_fp8.backward(grad_out)

    for name, r_g, f_g in (
        ("dx", x_ref.grad, x_fp8.grad),
        ("dw13", w13_ref.grad, w13_fp8.grad),
        ("dw2", w2_ref.grad, w2_fp8.grad),
        ("droute", wts_ref.grad, wts_fp8.grad),
    ):
        assert f_g is not None and f_g.dtype == r_g.dtype and f_g.shape == r_g.shape
        cos, rel = _cos_and_rel(r_g, f_g)
        assert cos >= 0.997, f"EP1(H={H},off={expert_offset}) {name} cos={cos:.6f}"
        if H >= 512:
            # from_state shares exact forward fc1 -> tighter VJP fidelity <= 0.06!
            assert rel <= 0.06, f"EP1 from_state {name} rel={rel:.4f} > 0.06"
        else:
            assert rel <= 0.075, f"EP1 standalone {name} rel={rel:.4f} > 0.075"

    # Zero-token M=0 autograd sanity.
    x_z = torch.empty((0, H), dtype=torch.bfloat16, device=device, requires_grad=True)
    w13_z = w13_0.clone().requires_grad_(True)
    w2_z = w2_0.clone().requires_grad_(True)
    wts_z = torch.empty((0, K), dtype=torch.float32, device=device, requires_grad=True)
    ids_z = torch.empty((0, K), dtype=torch.int32, device=device)
    yz = sm100_fp8_swiglu_moe_autograd(
        x_z, w13_z, w2_z, wts_z, ids_z, use_ue8m0=True, expert_offset=expert_offset, fp8_backward=True
    )
    yz.backward(torch.empty_like(yz))
    assert x_z.grad.shape == (0, H) and w13_z.grad.abs().max().item() == 0.0 and w2_z.grad.abs().max().item() == 0.0


@pytest.mark.gpu
def test_sm100_fp8_moe_autograd_fp8_expert_weight_subclass() -> None:
    """Verify VeOmni FP8ExpertWeight (torch.Tensor subclass) works in both BF16 & FP8 backward."""
    device = _require_sm100()
    veomni_fp8 = pytest.importorskip("veomni.ops.kernels.moe_experts.shared.fp8_weight")
    FP8ExpertWeight = veomni_fp8.FP8ExpertWeight

    torch.manual_seed(41)
    E, H, I, K, M = 8, 512, 256, 4, 64
    x0 = torch.randn((M, H), dtype=torch.bfloat16, device=device) * 0.5
    w13_b = torch.randn((E, 2 * I, H), dtype=torch.bfloat16, device=device) * 0.02
    w2_b = torch.randn((E, H, I), dtype=torch.bfloat16, device=device) * 0.02
    w13_q, w13_s = fp8_quantize_weight_128x128(w13_b, use_ue8m0=True, round_bf16=True, transform_for_deepgemm=False)
    w2_q, w2_s = fp8_quantize_weight_128x128(w2_b, use_ue8m0=True, round_bf16=True, transform_for_deepgemm=False)
    ids = torch.randint(0, E, (M, K), dtype=torch.int32, device=device)
    wts = torch.softmax(torch.randn((M, K), dtype=torch.float32, device=device), dim=-1)
    grad_out = torch.randn((M, H), dtype=torch.bfloat16, device=device) * 0.5

    for fp8_bwd in (False, True):
        x = x0.clone().requires_grad_(True)
        w13_ew = FP8ExpertWeight(w13_q.clone(), w13_s.clone())
        w2_ew = FP8ExpertWeight(w2_q.clone(), w2_s.clone())
        wts_t = wts.clone().requires_grad_(True)
        # Note: FP8ExpertWeight is a torch.Tensor subclass; ensure it is NOT routed through cast_bf16.
        y = sm100_fp8_swiglu_moe_autograd(
            x, w13_ew, w2_ew, wts_t, ids, use_ue8m0=True, fp8_backward=fp8_bwd
        )
        y.backward(grad_out)
        assert x.grad is not None and torch.isfinite(x.grad).all()
        assert wts_t.grad is not None and torch.isfinite(wts_t.grad).all()


@pytest.mark.gpu
def test_sm100_fp8_moe_backward_glm5_hbm_and_speed_vs_quack() -> None:
    """Verify GLM-5.3 E_local=32, H=6144, I=2048, K=8 peak HBM <= QuACK BF16 and speedup."""
    device = _require_sm100()
    from invariant_kernel.kernels.common.moe.ep_all2all import _stream_local_moe_backward_dedup

    E, H, I, K = 32, 6144, 2048, 8
    n_tok = 32768
    n_slot = n_tok * K  # 262,144 slots (exact GLM-5.3 32K wave)
    torch.manual_seed(55)
    x = torch.randn((n_tok, H), dtype=torch.bfloat16, device=device) * 0.5
    dy = torch.randn((n_tok, H), dtype=torch.bfloat16, device=device) * 0.5
    w13 = torch.randn((E, 2 * I, H), dtype=torch.bfloat16, device=device) * 0.02
    w2 = torch.randn((E, H, I), dtype=torch.bfloat16, device=device) * 0.02
    w13_q, w13_s = fp8_quantize_weight_128x128(w13, use_ue8m0=True, round_bf16=True, transform_for_deepgemm=True)
    w2_q, w2_s = fp8_quantize_weight_128x128(w2, use_ue8m0=True, round_bf16=True, transform_for_deepgemm=True)

    counts = torch.full((E,), n_slot // E, dtype=torch.int32, device=device)
    cu = torch.zeros((E + 1,), dtype=torch.int32, device=device)
    cu[1:] = counts.cumsum(0)
    rows = torch.arange(n_slot, dtype=torch.int32, device=device) % n_tok
    inverse = torch.arange(n_slot, dtype=torch.int32, device=device)
    sorted_scores = torch.rand((n_slot,), dtype=torch.float32, device=device) * 0.2 + 0.05
    tok_bounds = torch.stack(
        [
            torch.arange(n_tok, dtype=torch.int32, device=device) * K,
            (torch.arange(n_tok, dtype=torch.int32, device=device) + 1) * K,
        ],
        dim=1,
    ).contiguous()
    recv_totals = torch.tensor([n_tok, n_slot], dtype=torch.int32, device=device)

    def _run_quack():
        return _stream_local_moe_backward_dedup(
            [x], [dy], w13, w2, cu, rows, inverse, sorted_scores, tok_bounds, recv_totals,
            n_recv_tok_buf=n_tok, n_recv_slot_buf=n_slot, ep_size=8, top_k=K,
            needs=(True, True, True, True), dw13_acc=None, dw2_acc=None, overwrite_acc=True,
            dw13_dtype=torch.bfloat16, dw2_dtype=torch.bfloat16,
        )

    def _run_fp8():
        return sm100_fp8_moe_backward_dedup(
            [x], [dy], (w13_q, w13_s), (w2_q, w2_s), cu, rows, inverse, sorted_scores, tok_bounds, recv_totals,
            n_recv_tok_buf=n_tok, n_recv_slot_buf=n_slot, ep_size=8, top_k=K,
            needs=(True, True, True, True), dw13_acc=None, dw2_acc=None, overwrite_acc=True,
            dw13_dtype=torch.bfloat16, dw2_dtype=torch.bfloat16,
        )

    # 1. Accuracy
    ref = _run_quack()
    got = _run_fp8()
    for name, r_t, g_t in zip(("dx", "dw13", "dw2", "dscore"), ref, got):
        cos, rel = _cos_and_rel(r_t, g_t)
        assert cos >= 0.9975, f"GLM5 {name} cos={cos:.6f}"
        assert rel <= 0.072, f"GLM5 {name} rel={rel:.4f}"
    del ref, got

    # 2. Peak HBM delta (FP8 must be <= QuACK BF16)
    torch.cuda.synchronize()
    torch.cuda.empty_cache()
    base_q = torch.cuda.memory_allocated()
    torch.cuda.reset_peak_memory_stats()
    res_q = _run_quack()
    torch.cuda.synchronize()
    peak_q = torch.cuda.max_memory_allocated() - base_q
    del res_q

    torch.cuda.synchronize()
    torch.cuda.empty_cache()
    base_f = torch.cuda.memory_allocated()
    torch.cuda.reset_peak_memory_stats()
    res_f = _run_fp8()
    torch.cuda.synchronize()
    peak_f = torch.cuda.max_memory_allocated() - base_f
    del res_f
    assert peak_f <= peak_q, (
        f"FP8 peak HBM delta ({peak_f / 1024**3:.2f} GiB) exceeded QuACK BF16 ({peak_q / 1024**3:.2f} GiB)"
    )

    # 3. ABBA timing (must beat QuACK BF16)
    def _time(fn, iters: int = 3) -> float:
        fn()
        torch.cuda.synchronize()
        s = torch.cuda.Event(enable_timing=True)
        e = torch.cuda.Event(enable_timing=True)
        s.record()
        for _ in range(iters):
            fn()
        e.record()
        torch.cuda.synchronize()
        return float(s.elapsed_time(e)) / iters

    q1 = _time(_run_quack)
    f1 = _time(_run_fp8)
    f2 = _time(_run_fp8)
    q2 = _time(_run_quack)
    tq = 0.5 * (q1 + q2)
    tf = 0.5 * (f1 + f2)
    assert tf < tq, f"Expected FP8 ({tf:.2f}ms) faster than QuACK BF16 ({tq:.2f}ms)"


@pytest.mark.gpu
def test_sm100_fp8_moe_backward_dedup_precomputed_fc1_reuse_and_tight_cap() -> None:
    """Verify 4-GEMM precomputed fc1 reuse, tight t_pad_cap_override, wt_cache, and zero-work exit."""
    from invariant_kernel.kernels.common.fp8.moe_backward import (
        _build_zero_sync_layout,
        _gather_row_quant,
        _get_dg_bwd_api,
        _parse_act_source,
    )

    device = _require_sm100()
    E, H, I, K = 8, 1024, 512, 4
    dg_m_grouped, _, dg_get_align, dg_set_align, _, _, _, _ = _get_dg_bwd_api()

    for case_name, counts in [
        ("uniform", torch.full((E,), 192, dtype=torch.int32)),
        ("skewed90", torch.tensor([1100, 180, 120, 60, 40, 20, 12, 4], dtype=torch.int32)),
        ("empty_half", torch.tensor([256, 0, 256, 0, 256, 0, 256, 0], dtype=torch.int32)),
    ]:
        n_slot_active = int(counts.sum().item())
        n_tok = max(64, n_slot_active // K)
        fx = _make_dedup_fixture(
            device=device, num_experts=E, hidden=H, inter=I, top_k=K, n_tok=n_tok, counts=counts, seed=41
        )
        ref = _bf16_dedup_reference(
            fx["x"], fx["dy"], fx["w13"], fx["w2"], fx["cu"], fx["rows"], fx["inverse"],
            fx["sorted_scores"], fx["tok_bounds"], fx["recv_totals"],
        )
        w13_q, w13_s = fp8_quantize_weight_128x128(fx["w13"], use_ue8m0=True, round_bf16=True, transform_for_deepgemm=True)
        w2_q, w2_s = fp8_quantize_weight_128x128(fx["w2"], use_ue8m0=True, round_bf16=True, transform_for_deepgemm=True)
        x_pack = _pack_fp8_rows(fx["x"])
        dy_pack = _pack_fp8_rows(fx["dy"])

        # Simulate over-provisioned recv buffers (2x active slots) with tight t_pad_cap_override.
        n_slot_buf = n_slot_active * 2
        actual_pad = int((((counts + 127) // 128) * 128).sum().item())
        rows_pad = torch.zeros((n_slot_buf,), dtype=torch.int32, device=device)
        rows_pad[:n_slot_active] = fx["rows"]
        inv_pad = torch.full((n_slot_buf,), -1, dtype=torch.int32, device=device)
        inv_pad[:n_slot_active] = fx["inverse"]
        sc_pad = torch.zeros((n_slot_buf,), dtype=torch.float32, device=device)
        sc_pad[:n_slot_active] = fx["sorted_scores"]

        # Build exact 128-aligned forward fc1 (simulating EP forward Pass 2 output).
        _, expert_ends, block_meta, _, _, t_pad_cap, _ = _build_zero_sync_layout(
            fx["cu"], n_slot_buf, E, need_slot_to_pad=False, t_pad_cap_override=actual_pad
        )
        assert t_pad_cap == actual_pad
        x_info = _parse_act_source(x_pack, None, True, H)
        x_rq, x_rs = _gather_row_quant(x_info, rows_pad, block_meta, t_pad_cap, H)
        fc1_fwd = torch.empty((t_pad_cap + 128, 2 * I), dtype=torch.bfloat16, device=device)
        prev_al = dg_get_align()
        dg_set_align(128)
        try:
            dg_m_grouped(
                (x_rq, x_rs),
                (w13_q, w13_s),
                fc1_fwd[:t_pad_cap],
                expert_ends,
                compiled_dims="nk",
                disable_ue8m0_cast=False,
                use_psum_layout=True,
                ensure_zero_padding=False,
            )
        finally:
            dg_set_align(prev_al)

        fc1_box: list[torch.Tensor | None] = [fc1_fwd]
        wt_cache: list[object] = [None, None]
        got_reuse = sm100_fp8_moe_backward_dedup(
            [x_pack], [dy_pack], (w13_q, w13_s), (w2_q, w2_s),
            fx["cu"], rows_pad, inv_pad, sc_pad, fx["tok_bounds"], fx["recv_totals"],
            n_recv_tok_buf=n_tok, n_recv_slot_buf=n_slot_buf, ep_size=2, top_k=K,
            needs=(True, True, True, True), dw13_acc=None, dw2_acc=None, overwrite_acc=True,
            dw13_dtype=torch.bfloat16, dw2_dtype=torch.bfloat16,
            hidden=H, x_uniq_prequant_packed=True, dy_uniq_prequant_packed=True,
            precomputed_fc1_box=fc1_box, t_pad_cap_override=actual_pad,
            wt_cache=wt_cache, overlap_dg_dact_sms=144,
        )
        # Verify eager release of precomputed fc1 & population of wt_cache.
        assert fc1_box[0] is None, f"{case_name}: precomputed_fc1_box must be eagerly cleared"
        assert wt_cache[0] is not None and wt_cache[1] is not None

        # Compare against 5-GEMM recomputed FP8 backward (must match near-identically) and BF16 ref.
        got_recomp = sm100_fp8_moe_backward_dedup(
            [x_pack], [dy_pack], (w13_q, w13_s), (w2_q, w2_s),
            fx["cu"], rows_pad, inv_pad, sc_pad, fx["tok_bounds"], fx["recv_totals"],
            n_recv_tok_buf=n_tok, n_recv_slot_buf=n_slot_buf, ep_size=2, top_k=K,
            needs=(True, True, True, True), dw13_acc=None, dw2_acc=None, overwrite_acc=True,
            dw13_dtype=torch.bfloat16, dw2_dtype=torch.bfloat16,
            hidden=H, x_uniq_prequant_packed=True, dy_uniq_prequant_packed=True,
            t_pad_cap_override=actual_pad, wt_cache=wt_cache,
        )
        for name, r_t, u_t, c_t in zip(("dx", "dw13", "dw2", "ds"), ref, got_reuse, got_recomp):
            if name == "ds":
                u_t = u_t[:n_slot_active]
                c_t = c_t[:n_slot_active]
            cos_ref, rel_ref = _cos_and_rel(r_t, u_t)
            assert cos_ref >= 0.997 and rel_ref <= 0.075, f"{case_name}/{name} vs bf16: cos={cos_ref}, rel={rel_ref}"
            cos_rc, rel_rc = _cos_and_rel(c_t, u_t)
            assert cos_rc >= 0.9999 and rel_rc <= 0.01, f"{case_name}/{name} vs recomp: cos={cos_rc}, rel={rel_rc}"

    # Zero-work rank exit via t_pad_cap_override=0 must invoke callbacks and clear boxes.
    z_dx_cb: list[torch.Tensor] = []
    z_ds_cb: list[torch.Tensor] = []
    z_fc1_box: list[torch.Tensor | None] = [torch.zeros((128, 2 * I), dtype=torch.bfloat16, device=device)]
    z_x_box: list[torch.Tensor | None] = [torch.zeros((16, H), dtype=torch.bfloat16, device=device)]
    z_dy_box: list[torch.Tensor | None] = [torch.zeros((16, H), dtype=torch.bfloat16, device=device)]
    dx_z, dw13_z, dw2_z, ds_z = sm100_fp8_moe_backward_dedup(
        z_x_box, z_dy_box,
        torch.zeros((E, 2 * I, H), dtype=torch.bfloat16, device=device),
        torch.zeros((E, H, I), dtype=torch.bfloat16, device=device),
        torch.zeros((E + 1,), dtype=torch.int32, device=device),
        torch.zeros((64,), dtype=torch.int32, device=device),
        torch.full((64,), -1, dtype=torch.int32, device=device),
        torch.zeros((64,), dtype=torch.float32, device=device),
        torch.zeros((16, 2), dtype=torch.int32, device=device),
        torch.zeros((2,), dtype=torch.int32, device=device),
        n_recv_tok_buf=16, n_recv_slot_buf=64, ep_size=2, top_k=K,
        needs=(True, True, True, True), dw13_acc=None, dw2_acc=None, overwrite_acc=True,
        dw13_dtype=torch.bfloat16, dw2_dtype=torch.bfloat16,
        on_dscore_ready=z_ds_cb.append, on_dx_ready=z_dx_cb.append,
        precomputed_fc1_box=z_fc1_box, t_pad_cap_override=0,
    )
    assert dx_z is None and ds_z is None
    assert z_fc1_box[0] is None and z_x_box[0] is None and z_dy_box[0] is None
    assert len(z_dx_cb) == 1 and torch.equal(z_dx_cb[0], torch.zeros((16, H), dtype=torch.bfloat16, device=device))
    assert len(z_ds_cb) == 1 and torch.equal(z_ds_cb[0], torch.zeros((64,), dtype=torch.float32, device=device))
    assert dw13_z is not None and dw13_z.abs().max().item() == 0.0
    assert dw2_z is not None and dw2_z.abs().max().item() == 0.0


@pytest.mark.gpu
def test_sm100_fp8_moe_backward_tiny_rl_gradients_1e12_and_fwd_1e4_0ulp() -> None:
    """Anti-regression: tiny RL gradients (1e-8/1e-9) produce accurate MoE grads while Pass-1 fwd stays 1e-4 0-ULP."""
    device = _require_sm100()
    torch.manual_seed(707)

    def _cos_tiny(ref: torch.Tensor, got: torch.Tensor) -> float:
        return float(
            torch.nn.functional.cosine_similarity(
                ref.double().reshape(-1), got.double().reshape(-1), dim=0, eps=1e-300
            ).item()
        )

    e_cnt, m_tok, h_dim, i_dim, k_top = 8, 128, 512, 256, 4
    x0 = torch.randn((m_tok, h_dim), dtype=torch.bfloat16, device=device) * 0.5
    w13_0 = torch.randn((e_cnt, 2 * i_dim, h_dim), dtype=torch.bfloat16, device=device) * 0.05
    w2_0 = torch.randn((e_cnt, h_dim, i_dim), dtype=torch.bfloat16, device=device) * 0.05
    logits = torch.randn((m_tok, e_cnt), dtype=torch.float32, device=device)
    vals, ids = torch.topk(logits, k=k_top, dim=-1)
    wts_0 = torch.softmax(vals, dim=-1)
    ids_i32 = ids.to(torch.int32)

    for mag in (1e-8, 1e-9):
        grad_out = (torch.randn((m_tok, h_dim), dtype=torch.float32, device=device) * mag).to(
            torch.bfloat16
        )

        # 1. End-to-end EP1 autograd (from_state + standalone path via H=512).
        x_ref = x0.clone().requires_grad_(True)
        w13_ref = w13_0.clone().requires_grad_(True)
        w2_ref = w2_0.clone().requires_grad_(True)
        wts_ref = wts_0.clone().requires_grad_(True)
        y_ref = sm100_fp8_swiglu_moe_autograd(
            x_ref, w13_ref, w2_ref, wts_ref, ids_i32, use_ue8m0=True, fp8_backward=False
        )
        y_ref.backward(grad_out)

        x_fp8 = x0.clone().requires_grad_(True)
        w13_fp8 = w13_0.clone().requires_grad_(True)
        w2_fp8 = w2_0.clone().requires_grad_(True)
        wts_fp8 = wts_0.clone().requires_grad_(True)
        y_fp8 = sm100_fp8_swiglu_moe_autograd(
            x_fp8, w13_fp8, w2_fp8, wts_fp8, ids_i32, use_ue8m0=True, fp8_backward=True
        )
        # Pass-1 forward MUST remain strictly 0-ULP identical!
        assert torch.equal(y_fp8.view(torch.uint16), y_ref.view(torch.uint16))
        y_fp8.backward(grad_out)

        for name, r_g, f_g in (
            ("dx", x_ref.grad, x_fp8.grad),
            ("dw13", w13_ref.grad, w13_fp8.grad),
            ("dw2", w2_ref.grad, w2_fp8.grad),
            ("droute", wts_ref.grad, wts_fp8.grad),
        ):
            assert f_g is not None and r_g is not None
            assert torch.isfinite(f_g).all()
            assert f_g.abs().max().item() > 0.0, f"EP1 MoE tiny mag={mag} {name} flushed to 0!"
            cos_v = _cos_tiny(r_g, f_g)
            assert cos_v >= 0.99, f"EP1 MoE tiny mag={mag} {name} cos={cos_v:.6f}"

        # 2. Dedup EP backward path (both BF16 dy AND pre-quantized 1e-12 packed dy).
        counts = torch.full((e_cnt,), 64, dtype=torch.int32)
        fx = _make_dedup_fixture(
            device=device,
            num_experts=e_cnt,
            hidden=h_dim,
            inter=i_dim,
            top_k=k_top,
            n_tok=128,
            counts=counts,
            seed=71 if mag == 1e-8 else 72,
        )
        dy_tiny = (fx["dy"].float() * (mag / 0.5)).to(torch.bfloat16)
        ref_d = _bf16_dedup_reference(
            fx["x"],
            dy_tiny,
            fx["w13"],
            fx["w2"],
            fx["cu"],
            fx["rows"],
            fx["inverse"],
            fx["sorted_scores"],
            fx["tok_bounds"],
            fx["recv_totals"],
        )
        w13_q, w13_s = fp8_quantize_weight_128x128(fx["w13"], use_ue8m0=True, round_bf16=True)
        w2_q, w2_s = fp8_quantize_weight_128x128(fx["w2"], use_ue8m0=True, round_bf16=True)

        # 2a. BF16 dy input (quantized internally by _Sm100GatherRowQuantCute / _Sm100GatherColQuantCute).
        got_bf16 = sm100_fp8_moe_backward_dedup(
            [fx["x"].clone()],
            [dy_tiny.clone()],
            (w13_q, w13_s),
            (w2_q, w2_s),
            fx["cu"],
            fx["rows"],
            fx["inverse"],
            fx["sorted_scores"],
            fx["tok_bounds"],
            fx["recv_totals"],
            n_recv_tok_buf=128,
            n_recv_slot_buf=512,
            ep_size=2,
            top_k=k_top,
            needs=(True, True, True, True),
            dw13_acc=None,
            dw2_acc=None,
            overwrite_acc=True,
            dw13_dtype=torch.bfloat16,
            dw2_dtype=torch.bfloat16,
        )
        # 2b. Packed P2P FP8 x (Pass-1 1e-4) + packed P2P FP8 dy (Backward 1e-12).
        x_pack = _pack_fp8_rows(fx["x"])
        dy_pack = _pack_fp8_rows(dy_tiny, amax_floor=FP8_BWD_SCALE_FLOOR)
        got_pack = sm100_fp8_moe_backward_dedup(
            [x_pack],
            [dy_pack],
            (w13_q, w13_s),
            (w2_q, w2_s),
            fx["cu"],
            fx["rows"],
            fx["inverse"],
            fx["sorted_scores"],
            fx["tok_bounds"],
            fx["recv_totals"],
            n_recv_tok_buf=128,
            n_recv_slot_buf=512,
            ep_size=2,
            top_k=k_top,
            needs=(True, True, True, True),
            dw13_acc=None,
            dw2_acc=None,
            overwrite_acc=True,
            dw13_dtype=torch.bfloat16,
            dw2_dtype=torch.bfloat16,
            hidden=h_dim,
            x_uniq_prequant_packed=True,
            dy_uniq_prequant_packed=True,
        )
        for label, got_tup in (("dedup_bf16_dy", got_bf16), ("dedup_packed_dy", got_pack)):
            for name, r_t, g_t in zip(("dx", "dw13", "dw2", "ds"), ref_d, got_tup):
                assert g_t is not None and torch.isfinite(g_t).all()
                assert g_t.abs().max().item() > 0.0, f"{label} tiny mag={mag} {name} flushed to 0!"
                cos_v = _cos_tiny(r_t, g_t)
                assert cos_v >= 0.99, f"{label} tiny mag={mag} {name} cos={cos_v:.6f}"

    # 3. Pass-1 forward with tiny x (|x| ~ 1e-8) remains 0-ULP identical (1e-4 floor untouched!).
    x_tiny = (torch.randn((m_tok, h_dim), dtype=torch.float32, device=device) * 1e-8).to(torch.bfloat16)
    y_t_bf = sm100_fp8_swiglu_moe_autograd(
        x_tiny.clone(), w13_0.clone(), w2_0.clone(), wts_0.clone(), ids_i32, use_ue8m0=True, fp8_backward=False
    )
    y_t_fp8 = sm100_fp8_swiglu_moe_autograd(
        x_tiny.clone(), w13_0.clone(), w2_0.clone(), wts_0.clone(), ids_i32, use_ue8m0=True, fp8_backward=True
    )
    assert torch.equal(y_t_fp8.view(torch.uint16), y_t_bf.view(torch.uint16))


def test_cpu_fp8_moe_backward_situ_and_inkling2_geometry_contract() -> None:
    """CPU contract: SiTU softcap params, Inkling-2 H=4608/I=2304 layouts, K=8 leaf hook & carriers."""
    from functools import partial

    from invariant_kernel.kernels.common.fp8.moe_backward import (
        sm100_fp8_moe_backward_cute_prepare,
    )
    from invariant_kernel.kernels.common.moe import ep_all2all as _ep_mod
    from invariant_kernel.kernels.common.moe.ep_all2all import (
        _STREAM_MAX_SAVE_UNIQ_TOKENS,
        _combine_home_dx_dedup_fp8,
        _extract_k8_ep_tree_leaves_from_combine_fn,
        _fp8_dx_packed_row_layout,
        _fp8_packed_row_layout,
        _quant_pack_dx_fp8_active,
        _resolve_fp8_bwd_t_pad_cap_override,
        ep_all2all_moe,
    )
    from invariant_kernel.kernels.inkling2.moe import (
        _is_fp8_carrier_or_pair,
        _prepare_moe_weight_arg,
        inkling2_combine_k8_ep_tree,
        inkling2_ep_all2all_moe,
        inkling2_moe_autograd,
    )

    for fn in (
        sm100_fp8_moe_backward_dedup,
        sm100_fp8_swiglu_moe_backward_from_state,
        sm100_fp8_swiglu_moe_backward,
        sm100_fp8_swiglu_moe_autograd,
        ep_all2all_moe,
        inkling2_ep_all2all_moe,
        inkling2_moe_autograd,
    ):
        sig = inspect.signature(fn)
        assert "gate_softcap" in sig.parameters and "up_softcap" in sig.parameters
    assert "fp8_backward" in inspect.signature(sm100_fp8_swiglu_moe_autograd).parameters
    assert "fp8_backward" in inspect.signature(ep_all2all_moe).parameters
    assert "fp8_backward" in inspect.signature(inkling2_ep_all2all_moe).parameters
    assert "fp8_backward" in inspect.signature(inkling2_moe_autograd).parameters
    assert "situ_softcaps" in inspect.signature(sm100_fp8_moe_backward_cute_prepare).parameters

    # Inkling-2-Small H=4608 32B-aligned P2P wire layouts & K=8 remote leaf reduce auto-detection.
    assert _fp8_packed_row_layout(4608) == (9, 4672, 1168)
    assert _fp8_dx_packed_row_layout(4608) == (72, 4768, 2384)
    assert {"n_recv_tok_buf", "hidden"}.issubset(inspect.signature(_quant_pack_dx_fp8_active).parameters)
    assert {"m_wi", "hidden", "ep_size"}.issubset(inspect.signature(_combine_home_dx_dedup_fp8).parameters)
    # pre-release 32G/64G RL OOM guard + strict complementary SM partitioning (no 124-SM oversubscription).
    assert _STREAM_MAX_SAVE_UNIQ_TOKENS >= 655360
    assert not hasattr(_ep_mod, "_compute_admitted_overlap_dg_sms")
    assert _resolve_fp8_bwd_t_pad_cap_override(
        130000, is_capturing=True, actual_recv_slot=1024, recv_totals=None, local_experts=48, n_recv_slot_buf=1048576
    ) is None
    assert _resolve_fp8_bwd_t_pad_cap_override(
        130001, is_capturing=False, actual_recv_slot=-1, recv_totals=None, local_experts=48, n_recv_slot_buf=1048576
    ) == 130048
    assert _resolve_fp8_bwd_t_pad_cap_override(
        None, is_capturing=False, actual_recv_slot=-1, recv_totals=torch.tensor([512, 4096], dtype=torch.int32),
        local_experts=48, n_recv_slot_buf=1048576,
    ) == 10240
    assert _resolve_fp8_bwd_t_pad_cap_override(
        None, is_capturing=False, actual_recv_slot=-1, recv_totals=torch.tensor([0, 0], dtype=torch.int32),
        local_experts=48, n_recv_slot_buf=1048576,
    ) == 0
    for leaves in (2, 4, 8):
        cb = partial(inkling2_combine_k8_ep_tree, ep_tree_leaves=leaves)
        assert _extract_k8_ep_tree_leaves_from_combine_fn(cb) == leaves

    # Carrier pass-through never casts FP8 carriers or (q, s) pairs to BF16.
    q_dummy = torch.zeros((4, 256, 128), dtype=torch.float8_e4m3fn)
    s_dummy = torch.ones((4, 2, 1), dtype=torch.float32)
    carrier = SimpleNamespace(qdata=q_dummy, scale=s_dummy, shape=q_dummy.shape, dtype=torch.bfloat16)
    assert _is_fp8_carrier_or_pair(carrier)
    assert _is_fp8_carrier_or_pair((q_dummy, s_dummy))
    assert _prepare_moe_weight_arg(carrier, preserve_fp8_carrier=True) is carrier
    pair = (q_dummy, s_dummy)
    assert _prepare_moe_weight_arg(pair, preserve_fp8_carrier=True) is pair


@pytest.mark.gpu
def test_sm100_fp8_moe_backward_inkling2_situ_production_geometry_and_fc1_reuse() -> None:
    """SM100: Inkling-2-Small EP=8 (H=4608, I=2304, E_local=48, K=8) SiTU pure-FP8 bwd + fc1 reuse + dx Inf."""
    from invariant_kernel.kernels.common.moe.ep_all2all import (
        _combine_home_dx_dedup_fp8,
        _quant_pack_dx_fp8_active,
    )
    from invariant_kernel.kernels.inkling2.moe import (
        INKLING2_GATE_SOFTCAP,
        INKLING2_UP_SOFTCAP,
        inkling2_moe_autograd,
    )

    device = _require_sm100()
    torch.manual_seed(2026)

    e_cnt, h_dim, i_dim, k_top = 48, 4608, 2304, 8
    n_tok = 96
    # Skewed distribution across E_local=48 with empty experts + partial 128-row blocks.
    counts_list = [0 if (e % 7 == 0) else (19 + (e * 11) % 37) for e in range(e_cnt)]
    counts = torch.tensor(counts_list, dtype=torch.int32)
    fx = _make_dedup_fixture(
        device=device,
        num_experts=e_cnt,
        hidden=h_dim,
        inter=i_dim,
        top_k=k_top,
        n_tok=n_tok,
        counts=counts,
        seed=4808,
    )

    # Exact FP32 analytical SiTU reference on the deduplicated fixture.
    x_f = fx["x"].float()
    dy_f = fx["dy"].float()
    w13_f = fx["w13"].float()
    w2_f = fx["w2"].float()
    cu_l = fx["cu"].tolist()
    rows_l = fx["rows"].long()
    inv_l = fx["inverse"].long()
    sc_f = fx["sorted_scores"].float()
    n_slot = int(fx["n_slot"])
    dx_ref = torch.zeros_like(x_f)
    dw13_ref = torch.zeros_like(w13_f)
    dw2_ref = torch.zeros_like(w2_f)
    ds_ref = torch.zeros((n_slot,), dtype=torch.float32, device=device)
    for e in range(e_cnt):
        s, ed = cu_l[e], cu_l[e + 1]
        if s == ed:
            continue
        r_e = rows_l[s:ed]
        xe = x_f[r_e]
        dye = dy_f[r_e]
        sce = sc_f[s:ed].unsqueeze(-1)
        fc1_e = xe @ w13_f[e].t()
        g_e, u_e = fc1_e[:, :i_dim], fc1_e[:, i_dim:]
        tg = torch.tanh(g_e / INKLING2_GATE_SOFTCAP)
        tu = torch.tanh(u_e / INKLING2_UP_SOFTCAP)
        g_cap = INKLING2_GATE_SOFTCAP * tg
        u_cap = INKLING2_UP_SOFTCAP * tu
        sig = torch.sigmoid(g_e)
        fg = g_cap * sig
        out_e = fg * u_cap
        d_act_e = dye @ w2_f[e]
        ds_ref[s:ed] = (out_e * d_act_e).sum(dim=-1)
        dw2_ref[e] = dye.t() @ (out_e * sce)
        dout_s = d_act_e * sce
        dgate = (dout_s * u_cap) * ((1.0 - tg * tg) * sig + fg * (1.0 - sig))
        dup = (dout_s * fg) * (1.0 - tu * tu)
        dfc1_e = torch.cat([dgate, dup], dim=-1)
        dw13_ref[e] = dfc1_e.t() @ xe
        dx_slot_e = dfc1_e @ w13_f[e]
        dx_ref.index_add_(0, r_e, dx_slot_e)
    del inv_l

    w13_q, w13_s = fp8_quantize_weight_128x128(fx["w13"], use_ue8m0=True, round_bf16=True)
    w2_q, w2_s = fp8_quantize_weight_128x128(fx["w2"], use_ue8m0=True, round_bf16=True)
    x_pack = _pack_fp8_rows(fx["x"])
    dy_pack = _pack_fp8_rows(fx["dy"], amax_floor=FP8_BWD_SCALE_FLOOR)

    # 1a. Recomputed fc1 path with packed P2P FP8 x (1e-4) & dy (1e-12) and (q, s) weights.
    got_recomp = sm100_fp8_moe_backward_dedup(
        [x_pack.clone()],
        [dy_pack.clone()],
        (w13_q, w13_s),
        (w2_q, w2_s),
        fx["cu"],
        fx["rows"],
        fx["inverse"],
        fx["sorted_scores"],
        fx["tok_bounds"],
        fx["recv_totals"],
        n_recv_tok_buf=n_tok,
        n_recv_slot_buf=n_slot,
        ep_size=8,
        top_k=k_top,
        needs=(True, True, True, True),
        dw13_acc=None,
        dw2_acc=None,
        overwrite_acc=True,
        dw13_dtype=torch.bfloat16,
        dw2_dtype=torch.bfloat16,
        hidden=h_dim,
        x_uniq_prequant_packed=True,
        dy_uniq_prequant_packed=True,
        gate_softcap=INKLING2_GATE_SOFTCAP,
        up_softcap=INKLING2_UP_SOFTCAP,
    )
    for name, ref_t, got_t in zip(("dx", "dw13", "dw2", "dscore"), (dx_ref, dw13_ref, dw2_ref, ds_ref), got_recomp):
        assert got_t is not None and torch.isfinite(got_t).all(), f"Non-finite {name}"
        cos_v, _ = _cos_and_rel(ref_t, got_t)
        assert cos_v >= 0.99, f"Inkling-2 SiTU dedup {name} cos={cos_v:.6f}"

    # 1b. Precomputed fc1 reuse path (128-aligned padded fc1).
    pad_starts = [0]
    for c_e in counts_list:
        pad_starts.append(pad_starts[-1] + ((c_e + 127) // 128) * 128)
    t_pad_exact = pad_starts[-1]
    fc1_pre = torch.zeros((t_pad_exact, 2 * i_dim), dtype=torch.bfloat16, device=device)
    for e in range(e_cnt):
        s, ed = cu_l[e], cu_l[e + 1]
        if s == ed:
            continue
        p0 = pad_starts[e]
        fc1_pre[p0 : p0 + (ed - s)] = (x_f[rows_l[s:ed]] @ w13_f[e].t()).to(torch.bfloat16)

    fc1_box: list[torch.Tensor | None] = [fc1_pre]
    got_reuse = sm100_fp8_moe_backward_dedup(
        [x_pack.clone()],
        [dy_pack.clone()],
        (w13_q, w13_s),
        (w2_q, w2_s),
        fx["cu"],
        fx["rows"],
        fx["inverse"],
        fx["sorted_scores"],
        fx["tok_bounds"],
        fx["recv_totals"],
        n_recv_tok_buf=n_tok,
        n_recv_slot_buf=n_slot,
        ep_size=8,
        top_k=k_top,
        needs=(True, True, True, True),
        dw13_acc=None,
        dw2_acc=None,
        overwrite_acc=True,
        dw13_dtype=torch.bfloat16,
        dw2_dtype=torch.bfloat16,
        hidden=h_dim,
        x_uniq_prequant_packed=True,
        dy_uniq_prequant_packed=True,
        precomputed_fc1_box=fc1_box,
        t_pad_cap_override=t_pad_exact,
        gate_softcap=INKLING2_GATE_SOFTCAP,
        up_softcap=INKLING2_UP_SOFTCAP,
    )
    assert fc1_box[0] is None
    for name, ref_t, got_t in zip(("dx", "dw13", "dw2", "dscore"), (dx_ref, dw13_ref, dw2_ref, ds_ref), got_reuse):
        assert got_t is not None and torch.isfinite(got_t).all()
        cos_v, _ = _cos_and_rel(ref_t, got_t)
        assert cos_v >= 0.99, f"Inkling-2 SiTU fc1-reuse {name} cos={cos_v:.6f}"

    # 2. End-to-end inkling2_moe_autograd: 0-ULP forward invariance + pure-FP8 SiTU backward cosine.
    e_sub, m_tok = 16, 64
    x0 = (torch.randn((m_tok, h_dim), dtype=torch.bfloat16, device=device) * 0.25).contiguous()
    w13_0 = (torch.randn((e_sub, 2 * i_dim, h_dim), dtype=torch.bfloat16, device=device) * 0.02).contiguous()
    w2_0 = (torch.randn((e_sub, h_dim, i_dim), dtype=torch.bfloat16, device=device) * 0.02).contiguous()
    logits = torch.randn((m_tok, e_sub), dtype=torch.float32, device=device)
    vals, ids = torch.topk(logits, k=k_top, dim=-1)
    wts_0 = torch.softmax(vals, dim=-1)
    ids_i32 = ids.to(torch.int32)
    g_out = (torch.randn((m_tok, h_dim), dtype=torch.bfloat16, device=device) * 0.25).contiguous()

    x_bf, w13_bf, w2_bf, wts_bf = (t.clone().requires_grad_(True) for t in (x0, w13_0, w2_0, wts_0))
    y_bf = inkling2_moe_autograd(
        x_bf, w13_bf, w2_bf, wts_bf, ids_i32, fp8_w8a8=True, use_ue8m0=True, fp8_backward=False, ep_tree_leaves=8
    )
    y_bf.backward(g_out)

    x_fp, w13_fp, w2_fp, wts_fp = (t.clone().requires_grad_(True) for t in (x0, w13_0, w2_0, wts_0))
    y_fp = inkling2_moe_autograd(
        x_fp, w13_fp, w2_fp, wts_fp, ids_i32, fp8_w8a8=True, use_ue8m0=True, fp8_backward=True, ep_tree_leaves=8
    )
    assert torch.equal(y_fp.view(torch.uint16), y_bf.view(torch.uint16))
    y_fp.backward(g_out)
    for name, r_g, f_g in (
        ("dx", x_bf.grad, x_fp.grad),
        ("dw13", w13_bf.grad, w13_fp.grad),
        ("dw2", w2_bf.grad, w2_fp.grad),
        ("droute", wts_bf.grad, wts_fp.grad),
    ):
        assert f_g is not None and r_g is not None and torch.isfinite(f_g).all()
        cos_v, _ = _cos_and_rel(r_g, f_g)
        assert cos_v >= 0.99, f"inkling2_moe_autograd pure-FP8 {name} cos={cos_v:.6f}"

    # 3. pre-release dx Inf/NaN guard on H=4608 1x64 INT8 P2P quantizer.
    dx_inf = torch.randn((4, h_dim), dtype=torch.bfloat16, device=device) * 0.5
    dx_inf[0, 0] = float("inf")
    dx_inf[1, 65] = float("-inf")
    dx_inf[2, 130] = float("nan")
    rt_inf = torch.tensor([4, 4], dtype=torch.int32, device=device)
    packed_dx = _quant_pack_dx_fp8_active(dx_inf, rt_inf, n_recv_tok_buf=4, hidden=h_dim)
    out_dx = torch.empty((4, h_dim), dtype=torch.bfloat16, device=device)
    tok_inv = torch.arange(4, dtype=torch.int32, device=device).unsqueeze(1)
    _combine_home_dx_dedup_fp8(packed_dx, tok_inv, out_dx, m_wi=4, hidden=h_dim, ep_size=1)
    assert torch.isposinf(out_dx[0, 0]) and not torch.isnan(out_dx[0]).any()
    assert torch.isneginf(out_dx[1, 65]) and not torch.isnan(out_dx[1]).any()
    assert torch.isnan(out_dx[2, 130])
    assert torch.isfinite(out_dx[3]).all()
