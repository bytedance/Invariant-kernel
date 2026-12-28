# Copyright (c) 2026 ByteDance Ltd. and/or its affiliates
# SPDX-License-Identifier: MIT

"""0-ULP forward and Gate 2 backward contracts for Qwen3.5 VeOmni training glue fusions."""

from __future__ import annotations

import inspect

import pytest
import torch
import torch.nn as nn

from _shared.cuda import require_sm100
from _shared.numerics import assert_zero_ulp, diff_bits
from invariant_kernel.integrations.transformers import (
    _chunked_output_base as co_base,
)
from invariant_kernel.integrations.transformers.qwen3_5 import (
    chunked_output as q35_co,
    modeling as q35_mod,
)
from invariant_kernel.integrations.transformers.qwen3_8 import (
    chunked_output as q38_co,
)
from invariant_kernel.kernels.gdn import (
    ops as gdn_ops,
    split_qkv as gdn_split_qkv_mod,
)


def _rel_l2(actual: torch.Tensor, expected: torch.Tensor) -> float:
    num = (actual.detach().float() - expected.detach().float()).norm().item()
    den = max(expected.detach().float().norm().item(), 1e-8)
    return num / den


# ---------------------------------------------------------------------------
# CPU Contract Tests (always run under default ``pytest --contract``)
# ---------------------------------------------------------------------------


@pytest.mark.trainer
def test_cpu_sparse_vocab_mask_shared_and_strided_guards() -> None:
    assert (
        q35_co.score_hidden_rows_with_sm100_fastpath
        is co_base.score_hidden_rows_with_sm100_fastpath
    )
    assert q38_co.fused_selected_head_forward is co_base.fused_selected_head_forward
    assert q38_co.fused_selected_head_backward is co_base.fused_selected_head_backward

    torch.manual_seed(3501)
    base = torch.randn((4, 1024), dtype=torch.bfloat16)
    for mask in (
        torch.zeros((1024,), dtype=torch.bool),
        torch.tensor([i in (0, 17, 511, 1023) for i in range(1024)], dtype=torch.bool),
        torch.ones((1024,), dtype=torch.bool),
    ):
        a = base.clone()
        b = base.clone()
        a.masked_fill_(mask, float("-inf"))
        co_base.apply_sparse_vocab_mask(b, mask)
        assert_zero_ulp(b, a, label="cpu sparse vocab mask")

    # Non-unit stride mask and non-unit trailing-stride logits fall back cleanly.
    strided_mask = torch.tensor([i % 3 == 0 for i in range(2048)], dtype=torch.bool)[::2]
    assert strided_mask.stride(0) == 2
    a2 = base.clone()
    b2 = base.clone()
    a2.masked_fill_(strided_mask, float("-inf"))
    co_base.apply_sparse_vocab_mask(b2, strided_mask)
    assert_zero_ulp(b2, a2, label="cpu strided mask fallback")

    transposed = torch.randn((1024, 4), dtype=torch.bfloat16).t()
    assert transposed.stride(1) != 1
    a3 = transposed.clone()
    b3 = transposed.clone()
    a3.masked_fill_(strided_mask, float("-inf"))
    co_base.apply_sparse_vocab_mask(b3, strided_mask)
    assert_zero_ulp(b3, a3, label="cpu non-contig logits fallback")


@pytest.mark.trainer
@pytest.mark.parametrize("rows", [0, 1, 17])
def test_cpu_gdn_split_qkv_zero_ulp_and_backward(rows: int) -> None:
    torch.manual_seed(3502 + rows)
    mixed = torch.randn((rows, 8192), dtype=torch.bfloat16)
    dq = torch.randn((1, rows, 16, 128), dtype=torch.bfloat16)
    dk = torch.randn((1, rows, 16, 128), dtype=torch.bfloat16)
    dv = torch.randn((1, rows, 32, 128), dtype=torch.bfloat16)

    me = mixed.clone().requires_grad_(True)
    qe, ke, ve = torch.split(me, (2048, 2048, 4096), dim=-1)
    qe, ke, ve = (
        qe.contiguous().view(1, -1, 16, 128),
        ke.contiguous().view(1, -1, 16, 128),
        ve.contiguous().view(1, -1, 32, 128),
    )

    mf = mixed.clone().requires_grad_(True)
    qf, kf, vf = gdn_split_qkv_mod.gdn_split_qkv(mf, v_heads=32, block_r=4)

    assert_zero_ulp(qf, qe, label=f"cpu q35 gdn split q M={rows}")
    assert_zero_ulp(kf, ke, label=f"cpu q35 gdn split k M={rows}")
    assert_zero_ulp(vf, ve, label=f"cpu q35 gdn split v M={rows}")
    if rows > 0:
        torch.autograd.backward((qe, ke, ve), (dq, dk, dv))
        torch.autograd.backward((qf, kf, vf), (dq, dk, dv))
        assert_zero_ulp(mf.grad, me.grad, label=f"cpu q35 gdn split bwd M={rows}")


@pytest.mark.trainer
@pytest.mark.parametrize("rows", [0, 1, 17])
def test_cpu_split_q_gate_zero_ulp_and_backward(rows: int) -> None:
    torch.manual_seed(3503 + rows)
    proj = torch.randn((rows, 8192), dtype=torch.bfloat16)
    dq = torch.randn((rows, 16, 256), dtype=torch.bfloat16)
    dg = torch.randn((rows, 16, 256), dtype=torch.bfloat16)

    pe = proj.clone().requires_grad_(True)
    qe, ge = pe.view(-1, 16, 512).chunk(2, dim=-1)
    ge = ge.contiguous()

    pf = proj.clone().requires_grad_(True)
    qf, gf = q35_mod._qwen35_split_q_gate(pf)

    assert_zero_ulp(qf, qe, label=f"cpu q35 split_q_gate q M={rows}")
    assert_zero_ulp(gf, ge, label=f"cpu q35 split_q_gate g M={rows}")
    if rows > 0:
        torch.autograd.backward((qe, ge), (dq, dg))
        torch.autograd.backward((qf, gf), (dq, dg))
        assert_zero_ulp(pf.grad, pe.grad, label=f"cpu q35 split_q_gate bwd M={rows}")


@pytest.mark.trainer
def test_cpu_fused_add_norm_and_multi_linear_hook_guards() -> None:
    class FakeNorm(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.weight = nn.Parameter(torch.zeros(2048, dtype=torch.bfloat16))
            self.eps = 1e-6
            self._qwen35_invariant_norm = True
            self.calls = 0

        def forward(self, x: torch.Tensor) -> torch.Tensor:
            self.calls += 1
            return x * 2.0

    norm = FakeNorm()
    h = torch.randn((1, 4, 2048), dtype=torch.bfloat16)
    r = torch.randn((1, 4, 2048), dtype=torch.bfloat16)
    normed, added = q35_mod._fused_add_zero_centered_norm(h, r, norm)
    assert norm.calls == 1
    assert_zero_ulp(added, r + h, label="cpu fused_add_norm fallback added")
    assert_zero_ulp(normed, (r + h) * 2.0, label="cpu fused_add_norm fallback normed")

    # Multi-linear guard rejects plain nn.Linear or hooked invariant Linear.
    l1 = nn.Linear(16, 8, bias=False)
    l2 = nn.Linear(16, 4, bias=False)
    assert not q35_mod._can_use_multi_shared_linear((l1, l2))
    from types import MethodType

    l1.forward = MethodType(q35_mod._linear_forward, l1)
    l2.forward = MethodType(q35_mod._linear_forward, l2)
    assert q35_mod._can_use_multi_shared_linear((l1, l2))
    hook = l1.register_forward_pre_hook(lambda _m, _a: None)
    try:
        assert not q35_mod._can_use_multi_shared_linear((l1, l2))
    finally:
        hook.remove()


@pytest.mark.contract
def test_qwen35_glue_triton_kernels_int64_and_stride_guard_contracts() -> None:
    from invariant_kernel.kernels.common.logprob import (
        sm100_selected as lp_sel,
        softmax_backward as lp_bwd,
    )

    kernels = (
        co_base._sparse_vocab_mask_fill_kernel,
        lp_sel._sm100_tempered_tile_max_kernel,
        lp_sel._sm100_tempered_tile_exp_sum_kernel,
        lp_sel._sm100_tempered_fold_selected_logprob_vec_kernel,
        lp_sel._sm100_tempered_selected_logprob_kernel,
        lp_bwd._tempered_vjp_online_stats_kernel,
        lp_bwd._tempered_vjp_fold_stats_kernel,
        lp_bwd._tempered_vjp_write_grad_kernel,
        gdn_split_qkv_mod._gdn_split_qkv_fwd_kernel,
        gdn_split_qkv_mod._gdn_split_qkv_bwd_kernel,
        q35_mod._qwen35_split_q_gate_fwd_kernel,
        q35_mod._qwen35_split_q_gate_bwd_kernel,
        q35_mod._qwen35_router_softmax_vjp_kernel,
        q35_mod._qwen35_shared_silu_mul_fwd_kernel,
        q35_mod._qwen35_shared_silu_mul_bwd_kernel,
        q35_mod._qwen35_shared_scalar_gate_bwd_kernel,
        q35_mod._qwen35_shared_add_scalar_dx_kernel,
    )
    for kern in kernels:
        src = inspect.getsource(kern.fn)
        assert "tl.int64" in src, f"{kern.fn.__name__} missing 64-bit addressing (tl.int64)"

    mask_src = inspect.getsource(co_base.apply_sparse_vocab_mask)
    assert "mask_c.stride(0) == 1" in mask_src
    assert "logits.stride(1) == 1" in mask_src
    gdn_fwd_src = inspect.getsource(q35_mod._gdn_forward)
    assert "gdn_native_chunk_synced_mixed" in gdn_fwd_src
    assert not hasattr(q35_mod, "_qwen35_gdn_split_qkv")


# ---------------------------------------------------------------------------
# SM100 GPU 0-ULP + Gate 2 Backward Tests (run with ``-m full`` or ``-m ""``)
# ---------------------------------------------------------------------------


@pytest.mark.full
@pytest.mark.sm100
@pytest.mark.trainer
def test_sm100_sparse_vocab_mask_0ulp_and_strided_guards() -> None:
    require_sm100("Qwen3.5 glue fusion GPU tests require SM100/B200 CUDA")
    torch.manual_seed(3510)
    logits = torch.randn((513, 248320), device="cuda", dtype=torch.bfloat16)
    rl_mask = torch.zeros((248320,), device="cuda", dtype=torch.bool)
    rl_mask[248056:248058] = True
    rl_mask[248077:] = True

    for name, mask in (
        ("all_false_sft", torch.zeros((248320,), device="cuda", dtype=torch.bool)),
        ("245_true_rl", rl_mask),
        ("dense_random", torch.rand((248320,), device="cuda") > 0.7),
    ):
        ref = logits.clone()
        cand = logits.clone()
        ref.masked_fill_(mask, float("-inf"))
        co_base.apply_sparse_vocab_mask(cand, mask)
        assert_zero_ulp(cand, ref, label=f"sm100 sparse_vocab_mask {name}")

    # Non-unit mask stride and non-unit trailing logits stride must stay exact.
    strided_mask = torch.zeros((248320 * 2,), device="cuda", dtype=torch.bool)
    strided_mask[248077 * 2 :: 2] = True
    sm = strided_mask[::2]
    assert sm.stride(0) == 2
    ref_s = logits.clone()
    cand_s = logits.clone()
    ref_s.masked_fill_(sm, float("-inf"))
    co_base.apply_sparse_vocab_mask(cand_s, sm)
    assert_zero_ulp(cand_s, ref_s, label="sm100 sparse_vocab_mask strided_mask")

    t_base = torch.randn((248320, 17), device="cuda", dtype=torch.bfloat16)
    ref_t = t_base.clone().t()
    cand_t = t_base.clone().t()
    assert cand_t.stride(1) != 1
    ref_t.masked_fill_(rl_mask, float("-inf"))
    co_base.apply_sparse_vocab_mask(cand_t, rl_mask)
    assert_zero_ulp(cand_t, ref_t, label="sm100 sparse_vocab_mask non_unit_logits_stride")


@pytest.mark.full
@pytest.mark.sm100
@pytest.mark.trainer
@pytest.mark.parametrize("rows", [1, 17, 193, 1025, 4097, 8193])
@pytest.mark.parametrize("temp_mode", ["one", "mixed"])
@pytest.mark.parametrize("mask_mode", ["all_false", "rl_sparse"])
@pytest.mark.parametrize("weight_dtype", [torch.bfloat16, torch.float32])
def test_sm100_qwen35_fused_selected_head_0ulp_and_gate2(
    rows: int,
    temp_mode: str,
    mask_mode: str,
    weight_dtype: torch.dtype,
) -> None:
    require_sm100("Qwen3.5 glue fusion GPU tests require SM100/B200 CUDA")
    if rows in (4097, 8193) and (weight_dtype is torch.float32 or mask_mode == "all_false"):
        # Keep runtime lean while still testing 4097/8193 +1 tail absorption on both temp modes.
        return

    from invariant_kernel.integrations.transformers.qwen3_5.invariant_logprob import (
        _qwen35_entropy_from_logits,
        _qwen35_logprobs_from_logits,
    )

    device = torch.device("cuda")
    gen = torch.Generator(device=device).manual_seed(3520 + rows)
    h = (torch.randn((1, rows, 2048), device=device, generator=gen, dtype=torch.float32) * 0.5).bfloat16()
    w = (
        torch.randn((248320, 2048), device=device, generator=gen, dtype=torch.float32)
        * (2048 ** -0.5)
    ).to(weight_dtype)
    labels = torch.randint(0, 248000, (rows,), device=device, generator=gen, dtype=torch.long)
    indices = torch.arange(rows, device=device, dtype=torch.long)
    if temp_mode == "one":
        temps = torch.ones((rows,), device=device, dtype=torch.float32)
    else:
        base_t = torch.tensor([0.7, 1.0, 1.25, 0.85], device=device, dtype=torch.float32)
        temps = base_t[torch.arange(rows, device=device) % 4].contiguous()
    mask = torch.zeros((248320,), device=device, dtype=torch.bool)
    if mask_mode == "rl_sparse":
        mask[248056:248058] = True
        mask[248077:] = True

    req = q35_co.ScoringRequest(
        indices=indices,
        labels=labels,
        temperatures=co_base.fp32_bits(temps),
        vocabulary_mask=mask,
        calculate_entropy=False,
        calculate_sum_pi_squared=False,
        chunk_size=1024,
    )
    g_out = torch.randn((rows,), device=device, generator=gen, dtype=torch.float32)

    # Fused SM100 path
    hf = h.clone().requires_grad_(True)
    wf = w.clone().requires_grad_(True)
    lp_f = q35_co.score_hidden_rows(hf, wf, req, linear=q35_co._head_linear)["log_probs"]
    dh_f, dw_f = torch.autograd.grad(lp_f, (hf, wf), g_out)

    # Pre-edit eager reference path (score_chunked_lm_head_rows + rollout_tempered_logits_fp32)
    hr = h.clone().requires_grad_(True)
    wr = w.clone().requires_grad_(True)
    lp_r = co_base.score_chunked_lm_head_rows(
        hr,
        wr,
        req,
        linear=q35_co._head_linear,
        logprobs_fn=_qwen35_logprobs_from_logits,
        entropy_fn=_qwen35_entropy_from_logits,
        error_prefix="Qwen3.5",
        require_vocabulary_mask=True,
    )["log_probs"]
    dh_r, dw_r = torch.autograd.grad(lp_r, (hr, wr), g_out)

    assert_zero_ulp(
        lp_f.detach(),
        lp_r.detach(),
        label=f"q35 head fwd rows={rows} temp={temp_mode} mask={mask_mode} w={weight_dtype}",
    )
    assert dh_f.dtype is torch.bfloat16 and dw_f.dtype is weight_dtype
    assert torch.isfinite(dh_f).all() and torch.isfinite(dw_f).all()
    if mask_mode == "rl_sparse":
        assert torch.count_nonzero(dw_f[mask]) == 0
    assert _rel_l2(dh_f, dh_r) < 1e-2, f"dh rel_l2={_rel_l2(dh_f, dh_r)}"
    assert _rel_l2(dw_f, dw_r) < 1e-2, f"dw rel_l2={_rel_l2(dw_f, dw_r)}"


@pytest.mark.full
@pytest.mark.sm100
@pytest.mark.trainer
@pytest.mark.parametrize("rows", [0, 1, 17, 193, 1025, 4097, 8193])
def test_sm100_gdn_split_qkv_0ulp_fwd_and_bwd(rows: int) -> None:
    require_sm100("Qwen3.5 glue fusion GPU tests require SM100/B200 CUDA")
    torch.manual_seed(3530 + rows)
    mixed = torch.randn((rows, 8192), device="cuda", dtype=torch.bfloat16)
    dq = torch.randn((1, rows, 16, 128), device="cuda", dtype=torch.bfloat16)
    dk = torch.randn((1, rows, 16, 128), device="cuda", dtype=torch.bfloat16)
    dv = torch.randn((1, rows, 32, 128), device="cuda", dtype=torch.bfloat16)

    me = mixed.clone().requires_grad_(True)
    qe, ke, ve = torch.split(me, (2048, 2048, 4096), dim=-1)
    qe, ke, ve = (
        qe.contiguous().view(1, -1, 16, 128),
        ke.contiguous().view(1, -1, 16, 128),
        ve.contiguous().view(1, -1, 32, 128),
    )

    mf = mixed.clone().requires_grad_(True)
    qf, kf, vf = gdn_split_qkv_mod.gdn_split_qkv(mf, v_heads=32, block_r=4)

    assert_zero_ulp(qf.detach(), qe.detach(), label=f"q35 gdn split q M={rows}")
    assert_zero_ulp(kf.detach(), ke.detach(), label=f"q35 gdn split k M={rows}")
    assert_zero_ulp(vf.detach(), ve.detach(), label=f"q35 gdn split v M={rows}")
    if rows > 0:
        torch.autograd.backward((qe, ke, ve), (dq, dk, dv))
        torch.autograd.backward((qf, kf, vf), (dq, dk, dv))
        assert_zero_ulp(mf.grad, me.grad, label=f"q35 gdn split dmixed M={rows}")

        # Partial None grad (only v differentiated)
        mf2 = mixed.clone().requires_grad_(True)
        _, _, vf2 = gdn_split_qkv_mod.gdn_split_qkv(mf2, v_heads=32, block_r=4)
        vf2.backward(dv)
        expected_v_only = torch.cat(
            (torch.zeros((rows, 4096), device="cuda", dtype=torch.bfloat16), dv.reshape(rows, 4096)),
            dim=-1,
        )
        assert_zero_ulp(mf2.grad, expected_v_only, label=f"q35 gdn split v-only bwd M={rows}")


@pytest.mark.full
@pytest.mark.sm100
@pytest.mark.trainer
@pytest.mark.parametrize("rows", [0, 1, 17, 193, 1025, 4097, 8193])
def test_sm100_split_q_gate_0ulp_fwd_and_bwd(rows: int) -> None:
    require_sm100("Qwen3.5 glue fusion GPU tests require SM100/B200 CUDA")
    torch.manual_seed(3540 + rows)
    proj = torch.randn((rows, 8192), device="cuda", dtype=torch.bfloat16)
    dq = torch.randn((rows, 16, 256), device="cuda", dtype=torch.bfloat16)
    dg = torch.randn((rows, 16, 256), device="cuda", dtype=torch.bfloat16)

    pe = proj.clone().requires_grad_(True)
    qe, ge = pe.view(-1, 16, 512).chunk(2, dim=-1)
    qe, ge = qe.contiguous(), ge.contiguous()

    pf = proj.clone().requires_grad_(True)
    qf, gf = q35_mod._qwen35_split_q_gate(pf)

    assert qf.is_contiguous() and gf.is_contiguous()
    assert_zero_ulp(qf.detach(), qe.detach(), label=f"q35 split_q_gate q M={rows}")
    assert_zero_ulp(gf.detach(), ge.detach(), label=f"q35 split_q_gate g M={rows}")
    if rows > 0:
        torch.autograd.backward((qe, ge), (dq, dg))
        torch.autograd.backward((qf, gf), (dq, dg))
        assert_zero_ulp(pf.grad, pe.grad, label=f"q35 split_q_gate bwd M={rows}")


@pytest.mark.full
@pytest.mark.sm100
@pytest.mark.trainer
@pytest.mark.parametrize("weight_dtype", [torch.bfloat16, torch.float32])
def test_sm100_multi_shared_linear_and_fused_add_norm_0ulp_and_gate2(
    weight_dtype: torch.dtype,
) -> None:
    require_sm100("Qwen3.5 glue fusion GPU tests require SM100/B200 CUDA")
    from types import MethodType

    torch.manual_seed(3550)
    rows = 1025
    x = torch.randn((rows, 2048), device="cuda", dtype=torch.bfloat16) * 0.3

    # 4-way GDN input projections
    linears = tuple(nn.Linear(2048, n, bias=False, device="cuda", dtype=weight_dtype) for n in (8192, 4096, 32, 32))
    with torch.no_grad():
        for lin in linears:
            lin.weight.normal_(0.0, 0.02)
            lin.forward = MethodType(q35_mod._linear_forward, lin)
    grads_out = tuple(torch.randn((rows, n), device="cuda", dtype=torch.bfloat16) for n in (8192, 4096, 32, 32))

    xf = x.clone().requires_grad_(True)
    for lin in linears:
        lin.zero_grad(set_to_none=True)
    outs_f = q35_mod._run_multi_shared_linears(xf, linears)
    torch.autograd.backward(outs_f, grads_out)
    dx_f = xf.grad.detach().clone()
    dws_f = [lin.weight.grad.detach().clone() for lin in linears]

    # Reference via individual _SharedLinear calls
    xr = x.clone().requires_grad_(True)
    for lin in linears:
        lin.zero_grad(set_to_none=True)
    outs_r = tuple(lin(xr) for lin in linears)
    torch.autograd.backward(outs_r, grads_out)
    dx_r = xr.grad.detach().clone()
    dws_r = [lin.weight.grad.detach().clone() for lin in linears]

    for i, (of, or_) in enumerate(zip(outs_f, outs_r, strict=True)):
        assert_zero_ulp(of.detach(), or_.detach(), label=f"multi_shared_linear out[{i}]")
    assert _rel_l2(dx_f, dx_r) < 1e-2
    for i, (dwf, dwr) in enumerate(zip(dws_f, dws_r, strict=True)):
        assert dwf.dtype is weight_dtype
        assert _rel_l2(dwf, dwr) < 1e-2, f"multi_shared_linear dw[{i}] rel_l2={_rel_l2(dwf, dwr)}"

    # Fused residual-add + zero-centered RMSNorm
    class _Norm(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.weight = nn.Parameter(torch.randn((2048,), device="cuda", dtype=weight_dtype) * 0.05)
            self.eps = 1e-6
            self._qwen35_invariant_norm = True
            self.forward = MethodType(q35_mod._zero_centered_norm_forward, self)

    norm = _Norm()
    h = torch.randn((1, rows, 2048), device="cuda", dtype=torch.bfloat16)
    res = torch.randn((1, rows, 2048), device="cuda", dtype=torch.bfloat16)
    gn = torch.randn_like(h)
    ga = torch.randn_like(res)

    hf, rf = h.clone().requires_grad_(True), res.clone().requires_grad_(True)
    norm.zero_grad(set_to_none=True)
    nf, af = q35_mod._fused_add_zero_centered_norm(hf, rf, norm)
    torch.autograd.backward((nf, af), (gn, ga))
    dh_f, dr_f, dw_nf = hf.grad.detach().clone(), rf.grad.detach().clone(), norm.weight.grad.detach().clone()

    hr, rr = h.clone().requires_grad_(True), res.clone().requires_grad_(True)
    norm.zero_grad(set_to_none=True)
    ar = rr + hr
    nr = norm(ar)
    torch.autograd.backward((nr, ar), (gn, ga))
    dh_r, dr_r, dw_nr = hr.grad.detach().clone(), rr.grad.detach().clone(), norm.weight.grad.detach().clone()

    assert_zero_ulp(nf.detach(), nr.detach(), label="fused_add_norm normed")
    assert_zero_ulp(af.detach(), ar.detach(), label="fused_add_norm added")
    assert _rel_l2(dh_f, dh_r) < 1e-2
    assert _rel_l2(dr_f, dr_r) < 1e-2
    assert dw_nf.dtype is weight_dtype
    assert _rel_l2(dw_nf, dw_nr) < 1e-2


@pytest.mark.full
@pytest.mark.sm100
@pytest.mark.trainer
@pytest.mark.parametrize("weight_dtype", [torch.bfloat16, torch.float32])
def test_sm100_moe_vjp_from_state_0ulp_and_gate2(weight_dtype: torch.dtype) -> None:
    require_sm100("Qwen3.5 glue fusion GPU tests require SM100/B200 CUDA")
    from invariant_kernel.integrations.transformers.moe_backward import dispatch_qwen_moe_vjp

    torch.manual_seed(3560)
    rows = 513
    x = torch.randn((rows, 2048), device="cuda", dtype=torch.bfloat16) * 0.2
    shapes = (
        (256, 2048),
        (256, 1024, 2048),
        (256, 2048, 512),
        (512, 2048),
        (512, 2048),
        (2048, 512),
        (1, 2048),
    )
    params = [torch.randn(s, device="cuda", dtype=weight_dtype) * 0.02 for s in shapes]
    dy = torch.randn((rows, 2048), device="cuda", dtype=torch.bfloat16)
    moe_mod = nn.Module()
    moe_mod._qwen35_moe_max_tokens = 2048

    # Fused SM100 VJP path
    xf = x.clone().requires_grad_(True)
    pf = [p.clone().requires_grad_(True) for p in params]
    out_f = q35_mod._CompleteMoE.apply(xf, *pf, moe_mod)
    out_f.backward(dy)

    # Reference via dispatch_qwen_moe_vjp (native_moe_vjp)
    xr = x.clone().requires_grad_(True)
    pr = [p.clone().requires_grad_(True) for p in params]
    orig_vjp = q35_mod._qwen35_sm100_moe_vjp_from_state
    try:
        q35_mod._qwen35_sm100_moe_vjp_from_state = (
            lambda saved, needs, g, ids, state: dispatch_qwen_moe_vjp(
                saved, needs, g, ids, routed_state=state
            )
        )
        out_r = q35_mod._CompleteMoE.apply(xr, *pr, moe_mod)
        out_r.backward(dy)
    finally:
        q35_mod._qwen35_sm100_moe_vjp_from_state = orig_vjp

    assert_zero_ulp(out_f.detach(), out_r.detach(), label="q35 moe fwd")
    assert _rel_l2(xf.grad, xr.grad) < 1e-2, f"moe dx rel_l2={_rel_l2(xf.grad, xr.grad)}"
    for i, (gf, gr) in enumerate(zip((p.grad for p in pf), (p.grad for p in pr), strict=True)):
        assert gf.dtype is weight_dtype
        assert _rel_l2(gf, gr) < 1e-2, f"moe param[{i}] rel_l2={_rel_l2(gf, gr)}"


@pytest.mark.full
@pytest.mark.sm100
@pytest.mark.trainer
@pytest.mark.parametrize("mode", ["sft_t1", "rl_mixed_t"])
def test_sm100_veomni_qwen35_4layer_end_to_end_0ulp_and_gate2(mode: str) -> None:
    require_sm100("Qwen3.5 glue fusion GPU tests require SM100/B200 CUDA")
    import json
    from transformers import Qwen3_5MoeConfig
    from veomni.models.transformers.qwen3_5_moe.modeling_qwen3_5_moe import (
        Qwen3_5MoeForConditionalGeneration,
    )
    from invariant_kernel.integrations.transformers.moe_backward import dispatch_qwen_moe_vjp
    from invariant_kernel.integrations.transformers.qwen3_5.invariant_logprob import (
        _qwen35_entropy_from_logits,
        _qwen35_logprobs_from_logits,
    )
    from invariant_kernel.integrations.veomni.qwen3_5 import install_qwen35_veomni_forward

    device = torch.device("cuda")
    torch.manual_seed(3570)
    with open("./models/Qwen3.5-35B-A3B/config.json", encoding="utf-8") as f:
        raw_cfg = json.load(f)
    raw_cfg["text_config"]["num_hidden_layers"] = 4
    raw_cfg["text_config"]["layer_types"] = [
        "linear_attention",
        "linear_attention",
        "linear_attention",
        "full_attention",
    ]
    cfg = Qwen3_5MoeConfig(**raw_cfg)
    cfg.use_cache = False
    cfg.text_config.use_cache = False
    cfg.text_config._attn_implementation = "sdpa"
    cfg._attn_implementation = "sdpa"

    with torch.device(device):
        model = Qwen3_5MoeForConditionalGeneration(cfg)
        model.to(dtype=torch.bfloat16)
        with torch.no_grad():
            for name, p in model.named_parameters():
                if name.endswith(".A_log"):
                    p.data = torch.empty_like(p.data, dtype=torch.float32).uniform_(-2.0, -0.5)
                elif name.startswith("model.visual.") or "visual." in name:
                    p.requires_grad_(False)
                elif "norm" in name or name.endswith(".dt_bias"):
                    p.data.normal_(0.0, 0.05)
                else:
                    p.data.normal_(0.0, 0.02)
        rope = model.model.language_model.rotary_emb
        if hasattr(rope, "inv_freq"):
            rope.inv_freq.data = rope.inv_freq.data.float()

    install_qwen35_veomni_forward(model, strict=False, install_vision=False, max_tokens=8192)
    model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
    model.train()

    # Packed ragged +1 lengths
    lengths = [193, 513, 1025]
    total = sum(lengths)
    input_ids = torch.randint(10, 50000, (1, total), device=device, dtype=torch.long)
    position_ids = torch.cat([torch.arange(n, device=device, dtype=torch.long) for n in lengths]).unsqueeze(0)
    cu = [0]
    for n in lengths:
        cu.append(cu[-1] + n)
    cu_seqlens = torch.tensor(cu, device=device, dtype=torch.int32)

    mask = torch.zeros((248320,), device=device, dtype=torch.bool)
    if mode == "rl_mixed_t":
        mask[248056:248058] = True
        mask[248077:] = True
        temps = torch.cat(
            [
                torch.full((193,), 0.7, device=device, dtype=torch.float32),
                torch.full((513,), 1.0, device=device, dtype=torch.float32),
                torch.full((1024,), 1.25, device=device, dtype=torch.float32),
            ]
        )
    else:
        temps = torch.ones((total - 1,), device=device, dtype=torch.float32)

    scoring = q35_co.ScoringRequest(
        indices=torch.arange(total - 1, device=device, dtype=torch.long),
        labels=input_ids[0, 1:].contiguous(),
        temperatures=co_base.fp32_bits(temps),
        vocabulary_mask=mask,
        calculate_entropy=False,
        chunk_size=1024,
    )
    batch = {
        "input_ids": input_ids,
        "position_ids": position_ids,
        "cu_seq_lens_q": cu_seqlens,
        "cu_seq_lens_k": cu_seqlens,
        "max_length_q": max(lengths),
        "max_length_k": max(lengths),
        "use_cache": False,
        "_qwen35_scoring": scoring,
    }

    # Fused 4L forward + backward
    model.zero_grad(set_to_none=True)
    out_f = model(**batch)
    lp_f = out_f["qwen35_scores"]["log_probs"].detach().clone()
    (-out_f["qwen35_scores"]["log_probs"].mean()).backward()
    grads_f = {n: p.grad.detach().clone() for n, p in model.named_parameters() if p.grad is not None}

    # Pre-fusion eager bypass on identical weights
    text = model.model.language_model
    saved_dec = []
    hooks = []
    orig_gdn_mixed = gdn_ops.gdn_native_chunk_synced_mixed
    orig_q_gate = q35_mod._qwen35_split_q_gate
    orig_moe_vjp = q35_mod._qwen35_sm100_moe_vjp_from_state
    orig_score = q35_co.score_hidden_rows
    try:
        def _unfused_gdn_mixed(m, a, b, A_log, dt_bias, *, Hk, Hv, cu_seqlens=None, state_mode=None):
            kd, vd = Hk * 128, Hv * 128
            q, k, v = (
                t.contiguous().view(1, -1, h, 128)
                for t, h in zip(torch.split(m, (kd, kd, vd), dim=-1), (Hk, Hk, Hv), strict=True)
            )
            return gdn_ops.gdn_native_chunk_synced(
                q, k, v, a, b, A_log, dt_bias, cu_seqlens=cu_seqlens, state_mode=state_mode
            )

        gdn_ops.gdn_native_chunk_synced_mixed = _unfused_gdn_mixed
        q35_mod._qwen35_split_q_gate = lambda p: (
            p.view(-1, 16, 512).chunk(2, dim=-1)[0],
            p.view(-1, 16, 512).chunk(2, dim=-1)[1].contiguous(),
        )
        q35_mod._qwen35_sm100_moe_vjp_from_state = (
            lambda saved, needs, g, ids, state: dispatch_qwen_moe_vjp(
                saved, needs, g, ids, routed_state=state
            )
        )
        q35_co.score_hidden_rows = lambda hidden, weight, request, *, linear=None: co_base.score_chunked_lm_head_rows(
            hidden,
            weight,
            request,
            linear=q35_mod._SharedLinear.apply if linear is None else linear,
            logprobs_fn=_qwen35_logprobs_from_logits,
            entropy_fn=_qwen35_entropy_from_logits,
            error_prefix="Qwen3.5",
            require_vocabulary_mask=True,
        )
        for layer in text.layers:
            saved_dec.append((layer, layer._qwen35_veomni_decoder_forward))
            layer._qwen35_veomni_decoder_forward = layer._qwen35_original_decoder_forward
            if hasattr(layer, "linear_attn"):
                hooks.append(layer.linear_attn.in_proj_qkv.register_forward_pre_hook(lambda _m, _a: None))
            if hasattr(layer, "self_attn"):
                hooks.append(layer.self_attn.q_proj.register_forward_pre_hook(lambda _m, _a: None))

        model.zero_grad(set_to_none=True)
        out_r = model(**batch)
        lp_r = out_r["qwen35_scores"]["log_probs"].detach().clone()
        (-out_r["qwen35_scores"]["log_probs"].mean()).backward()
        grads_r = {n: p.grad.detach().clone() for n, p in model.named_parameters() if p.grad is not None}
    finally:
        gdn_ops.gdn_native_chunk_synced_mixed = orig_gdn_mixed
        q35_mod._qwen35_split_q_gate = orig_q_gate
        q35_mod._qwen35_sm100_moe_vjp_from_state = orig_moe_vjp
        q35_co.score_hidden_rows = orig_score
        for h in hooks:
            h.remove()
        for layer, dec in saved_dec:
            layer._qwen35_veomni_decoder_forward = dec

    assert diff_bits(lp_f, lp_r) == 0, f"4L {mode} log_probs 0-ULP mismatch: {diff_bits(lp_f, lp_r)}"
    assert set(grads_f) == set(grads_r)
    for name, gr in grads_r.items():
        rel = _rel_l2(grads_f[name], gr)
        assert rel < 2e-2, f"4L {mode} param {name} Gate 2 grad rel_l2={rel}"
