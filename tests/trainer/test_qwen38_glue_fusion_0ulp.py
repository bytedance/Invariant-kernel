# Copyright (c) 2026 ByteDance Ltd. and/or its affiliates
# SPDX-License-Identifier: MIT

"""0-ULP forward and Gate 2 backward contracts for Qwen3.8 VeOmni training glue fusions."""

from __future__ import annotations

import inspect

import pytest
import torch
import torch.nn as nn
import torch.nn.functional as F

from _shared.cuda import require_sm100
from _shared.numerics import assert_zero_ulp, diff_bits
from invariant_kernel.integrations.transformers import (
    _chunked_output_base as co_base,
)
from invariant_kernel.integrations.transformers.qwen3_8 import (
    attention as q38_attn,
    gated_residual as q38_gr,
    modeling as q38_moe,
    qsa_backward as q38_qsa_bwd,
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
@pytest.mark.parametrize("rows", [0, 1, 17])
def test_cpu_gr_inject_combine_zero_ulp_and_backward(rows: int) -> None:
    torch.manual_seed(101 + rows)
    hi = torch.randn((1, rows, 10240), dtype=torch.bfloat16)
    blk = torch.randn((1, rows, 2560), dtype=torch.bfloat16)
    iw = torch.randn((1, rows, 4), dtype=torch.bfloat16)
    go = torch.randn((1, rows, 10240), dtype=torch.bfloat16)

    hi_e = hi.clone().requires_grad_(True)
    blk_e = blk.clone().requires_grad_(True)
    iw_e = iw.clone().requires_grad_(True)
    y_e = hi_e + (blk_e.unsqueeze(-2) * iw_e.unsqueeze(-1)).flatten(-2)

    hi_f = hi.clone().requires_grad_(True)
    blk_f = blk.clone().requires_grad_(True)
    iw_f = iw.clone().requires_grad_(True)
    y_f = q38_gr.qwen38_gr_inject_combine(hi_f, blk_f, iw_f)

    assert_zero_ulp(y_f, y_e, label=f"cpu gr_inject_combine M={rows}")
    if rows > 0:
        y_e.backward(go)
        y_f.backward(go)
        assert_zero_ulp(hi_f.grad, hi_e.grad, label=f"cpu gr_inject d_hyper M={rows}")
        assert_zero_ulp(blk_f.grad, blk_e.grad, label=f"cpu gr_inject d_blk M={rows}")
        assert_zero_ulp(iw_f.grad, iw_e.grad, label=f"cpu gr_inject d_iw M={rows}")


@pytest.mark.trainer
@pytest.mark.parametrize("rows", [0, 1, 17])
def test_cpu_gr_inject_combine_and_block_fallback(rows: int) -> None:
    torch.manual_seed(151 + rows)
    hi = torch.randn((1, rows, 10240), dtype=torch.bfloat16)
    blk = torch.randn((1, rows, 2560), dtype=torch.bfloat16)
    iw = torch.randn((1, rows, 4), dtype=torch.bfloat16)

    class _DummyGr(nn.Module):
        def forward(self, x: torch.Tensor):
            return x[..., :2560] * 0.5, x, x[..., :4]

    gr = _DummyGr()
    out_f = q38_gr.qwen38_gr_inject_combine_and_block(hi, blk, iw, gr)
    out_r = gr(q38_gr.qwen38_gr_inject_combine(hi, blk, iw))
    for af, ar in zip(out_f, out_r, strict=True):
        assert_zero_ulp(af, ar, label=f"cpu gr_inject_combine_and_block M={rows}")


@pytest.mark.trainer
@pytest.mark.parametrize("rows", [0, 1, 17])
def test_cpu_gdn_split_qkv_zero_ulp_and_backward(rows: int) -> None:
    torch.manual_seed(202 + rows)
    mixed = torch.randn((rows, 10240), dtype=torch.bfloat16)
    dq = torch.randn((1, rows, 16, 128), dtype=torch.bfloat16)
    dk = torch.randn((1, rows, 16, 128), dtype=torch.bfloat16)
    dv = torch.randn((1, rows, 48, 128), dtype=torch.bfloat16)

    m_e = mixed.clone().requires_grad_(True)
    qe, ke, ve = torch.split(m_e, (2048, 2048, 6144), dim=-1)
    qe, ke, ve = (
        qe.contiguous().view(1, -1, 16, 128),
        ke.contiguous().view(1, -1, 16, 128),
        ve.contiguous().view(1, -1, 48, 128),
    )
    m_f = mixed.clone().requires_grad_(True)
    qf, kf, vf = gdn_split_qkv_mod.gdn_split_qkv(m_f, v_heads=48, block_r=1)

    assert_zero_ulp(qf, qe, label=f"cpu gdn_split q M={rows}")
    assert_zero_ulp(kf, ke, label=f"cpu gdn_split k M={rows}")
    assert_zero_ulp(vf, ve, label=f"cpu gdn_split v M={rows}")
    if rows > 0:
        torch.autograd.backward((qe, ke, ve), (dq, dk, dv))
        torch.autograd.backward((qf, kf, vf), (dq, dk, dv))
        assert_zero_ulp(m_f.grad, m_e.grad, label=f"cpu gdn_split bwd M={rows}")


@pytest.mark.trainer
def test_cpu_sparse_vocab_mask_zero_ulp() -> None:
    torch.manual_seed(303)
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


@pytest.mark.trainer
def test_cpu_ep_bridges_backward_and_edge_cases() -> None:
    torch.manual_seed(404)
    for rows in (0, 8):
        x = torch.randn((rows, 2560), dtype=torch.bfloat16)
        router = torch.randn((512, 2560), dtype=torch.float32) * 0.02
        ids = (
            torch.topk(F.linear(x, router.to(torch.bfloat16)).float(), 10, dim=-1)
            .indices.to(torch.int32)
            if rows > 0
            else torch.empty((0, 10), dtype=torch.int32)
        )
        if rows >= 4:
            ids[0, 6:] = -1
            ids[1, :] = -1
            ids[2, 1] = ids[2, 0]
        w0 = torch.randn((rows, 10), dtype=torch.float32)
        droute = torch.randn((rows, 10), dtype=torch.float32)

        xr = x.clone().requires_grad_(True)
        rr = router.clone().requires_grad_(True)
        out = q38_moe._ZeroUlpRouterBridge.apply(xr, rr, ids, w0)
        assert_zero_ulp(out.detach(), w0, label=f"cpu router bridge fwd M={rows}")
        out.backward(droute)
        assert xr.grad is not None and xr.grad.dtype is torch.bfloat16
        assert rr.grad is not None and rr.grad.dtype is torch.float32
        assert torch.isfinite(xr.grad).all() and torch.isfinite(rr.grad).all()

        gate = torch.randn((640, 2560), dtype=torch.float32) * 0.02
        up = torch.randn((640, 2560), dtype=torch.float32) * 0.02
        down = torch.randn((2560, 640), dtype=torch.float32) * 0.02
        scalar = torch.randn((1, 2560), dtype=torch.float32) * 0.02
        fused_o = torch.randn((rows, 2560), dtype=torch.bfloat16)
        dout = torch.randn((rows, 2560), dtype=torch.bfloat16)
        xs = x.clone().requires_grad_(True)
        gs, us, ds, ss = [t.clone().requires_grad_(True) for t in (gate, up, down, scalar)]
        fo = fused_o.clone().requires_grad_(True)
        so = q38_moe._ZeroUlpSharedBridge.apply(fo, xs, gs, us, ds, ss)
        assert_zero_ulp(so.detach(), fused_o, label=f"cpu shared bridge fwd M={rows}")
        so.backward(dout)
        assert xs.grad is not None and xs.grad.dtype is torch.bfloat16
        for g in (gs.grad, us.grad, ds.grad, ss.grad):
            assert g is not None and g.dtype is torch.float32
            assert torch.isfinite(g).all()


@pytest.mark.contract
def test_glue_triton_kernels_int64_and_fp_fusion_contracts() -> None:
    from invariant_kernel.kernels.common.moe import shared_expert_vjp as moe_vjp
    from invariant_kernel.kernels.qwen38.gr import fused_ops as q38_gr_fused, glue as q38_gr_glue

    kernels = (
        q38_gr._gr_inject_combine_fwd_kernel,
        q38_gr_fused._gr_inject_combine_norm_fwd_kernel,
        q38_gr._gr_inject_combine_bwd_kernel,
        q38_gr._qwen38_gr_grouped_rms_norm_bwd_add_5x512,
        q38_gr_glue._silu_and_inject_scale_fwd,
        q38_gr_glue._silu_div4_bwd,
        q38_gr_glue._inject_scale_bwd,
        gdn_split_qkv_mod._gdn_split_qkv_fwd_kernel,
        co_base._sparse_vocab_mask_fill_kernel,
        moe_vjp._router_softmax_vjp_kernel,
        moe_vjp._shared_silu_mul_fwd_kernel,
        moe_vjp._shared_silu_mul_bwd_kernel,
        moe_vjp._shared_scalar_gate_bwd_kernel,
        moe_vjp._shared_add_scalar_dx_kernel,
        q38_qsa_bwd._qsa_prepare_routes_and_counts_kernel,
        q38_qsa_bwd._qwen38_qsa_copy_q_grad_into_qgate_kernel,
    )
    for kern in kernels:
        src = inspect.getsource(kern.fn)
        assert "tl.int64" in src, f"{kern.fn.__name__} missing 64-bit row addressing (tl.int64)"
    fwd_launcher_src = inspect.getsource(q38_gr_fused.gr_inject_combine_fwd)
    assert "enable_fp_fusion=False" in fwd_launcher_src
    norm_launcher_src = inspect.getsource(q38_gr_fused.gr_inject_combine_norm_fwd)
    assert "enable_fp_fusion=False" in norm_launcher_src
    gdn_attn_src = inspect.getsource(q38_attn._gdn_attention_forward)
    assert "gdn_native_chunk_synced_mixed" in gdn_attn_src
    assert not hasattr(q38_attn, "_gdn_split_qkv")


# ---------------------------------------------------------------------------
# SM100 GPU 0-ULP + Gate 2 Backward Tests (run with ``-m full`` or ``-m ""``)
# ---------------------------------------------------------------------------


@pytest.mark.full
@pytest.mark.sm100
@pytest.mark.trainer
@pytest.mark.parametrize("rows", [0, 1, 17, 193, 1025, 4096])
def test_sm100_gr_inject_combine_0ulp_vs_eager_and_vllm_and_gate2_bwd(rows: int) -> None:
    require_sm100("Qwen3.8 glue fusion GPU tests require SM100/B200 CUDA")
    from invariant_kernel.kernels.qwen38.gr.glue import combine_norm

    torch.manual_seed(11 + rows)
    hi = torch.randn((1, rows, 10240), device="cuda", dtype=torch.bfloat16)
    blk = torch.randn((1, rows, 2560), device="cuda", dtype=torch.bfloat16)
    inj_logits = torch.randn((1, rows, 4), device="cuda", dtype=torch.bfloat16)
    iw = 2 * torch.sigmoid(inj_logits / 4)
    go = torch.randn((1, rows, 10240), device="cuda", dtype=torch.bfloat16)

    hi_e = hi.clone().requires_grad_(True)
    blk_e = blk.clone().requires_grad_(True)
    iw_e = iw.clone().requires_grad_(True)
    y_e = hi_e + (blk_e.unsqueeze(-2) * iw_e.unsqueeze(-1)).flatten(-2)

    hi_f = hi.clone().requires_grad_(True)
    blk_f = blk.clone().requires_grad_(True)
    iw_f = iw.clone().requires_grad_(True)
    y_f = q38_gr.qwen38_gr_inject_combine(hi_f, blk_f, iw_f)

    assert_zero_ulp(y_f.detach(), y_e.detach(), label=f"gr_inject_combine vs eager M={rows}")
    if rows > 0:
        vllm_y = combine_norm(hi.squeeze(0), blk.squeeze(0), inj_logits.squeeze(0))[0].unsqueeze(0)
        assert_zero_ulp(y_f.detach(), vllm_y, label=f"gr_inject_combine vs vLLM M={rows}")
        y_e.backward(go)
        y_f.backward(go)
        assert_zero_ulp(hi_f.grad, hi_e.grad, label=f"gr_inject d_hyper M={rows}")
        assert _rel_l2(blk_f.grad, blk_e.grad) < 1e-2
        assert _rel_l2(iw_f.grad, iw_e.grad) < 1e-2


@pytest.mark.full
@pytest.mark.sm100
@pytest.mark.trainer
@pytest.mark.parametrize("use_combine", [True, False])
@pytest.mark.parametrize("weight_dtype", [torch.bfloat16, torch.float32])
def test_sm100_gr_unified_block_0ulp_and_gate2_bwd(
    use_combine: bool, weight_dtype: torch.dtype
) -> None:
    require_sm100("Qwen3.8 glue fusion GPU tests require SM100/B200 CUDA")

    class _Norm(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.group_size = 2560
            self.eps = 1e-6
            self.weight = nn.Parameter(torch.randn((10240,), device="cuda", dtype=weight_dtype) * 0.02)

        def forward(self, value: torch.Tensor) -> torch.Tensor:
            return value

    class Qwen4ExpTextGatedResidual(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.hc_count = 4
            self.hidden_size = 2560
            self.hc_norm = _Norm()
            self.input_mix_weight_down = nn.Linear(10240, 320, bias=False, device="cuda", dtype=weight_dtype)
            self.input_mix_weight_up = nn.Linear(320, 10240, bias=False, device="cuda", dtype=weight_dtype)
            self.block_inject_weight = (
                nn.Linear(10240, 4, bias=False, device="cuda", dtype=weight_dtype)
                if use_combine
                else None
            )

        def forward(self, hyper_input: torch.Tensor):
            raise AssertionError("replaced by GR installer")

    torch.manual_seed(77)
    mod = Qwen4ExpTextGatedResidual()
    with torch.no_grad():
        for p in mod.parameters():
            p.normal_(0.0, 0.02)
    q38_gr.install_qwen38_gated_residual_hf_forward(mod, strict=False)

    rows = 513  # non-aligned +1 length
    x = torch.randn((1, rows, 10240), device="cuda", dtype=torch.bfloat16)
    g_mix = torch.randn((1, rows, 2560), device="cuda", dtype=torch.bfloat16)
    g_res = torch.randn((1, rows, 10240), device="cuda", dtype=torch.bfloat16)
    g_inj = torch.randn((1, rows, 4), device="cuda", dtype=torch.bfloat16)

    # Fused unified block path
    xf = x.clone().requires_grad_(True)
    mod.zero_grad(set_to_none=True)
    out_f = mod(xf)
    if use_combine:
        torch.autograd.backward(out_f, (g_mix, g_res, g_inj))
    else:
        out_f.backward(g_mix)
    dx_f = xf.grad.detach().clone()
    grads_f = {n: p.grad.detach().clone() for n, p in mod.named_parameters()}

    # Decomposed reference path forced cleanly via a no-op hook on hc_norm
    hook = mod.hc_norm.register_forward_pre_hook(lambda _m, _a: None)
    try:
        xr = x.clone().requires_grad_(True)
        mod.zero_grad(set_to_none=True)
        out_r = mod(xr)
        if use_combine:
            torch.autograd.backward(out_r, (g_mix, g_res, g_inj))
        else:
            out_r.backward(g_mix)
        dx_r = xr.grad.detach().clone()
        grads_r = {n: p.grad.detach().clone() for n, p in mod.named_parameters()}
    finally:
        hook.remove()

    if use_combine:
        for idx, (af, ar) in enumerate(zip(out_f, out_r, strict=True)):
            assert_zero_ulp(af.detach(), ar.detach(), label=f"gr_block out[{idx}]")
    else:
        assert_zero_ulp(out_f.detach(), out_r.detach(), label="gr_block final_mixer out")

    assert dx_f.dtype is torch.bfloat16
    assert _rel_l2(dx_f, dx_r) < 1.5e-2
    for name, gf in grads_f.items():
        gr = grads_r[name]
        assert gf.dtype is weight_dtype
        assert _rel_l2(gf, gr) < 1.5e-2, f"gr_block grad {name} rel_l2={_rel_l2(gf, gr)}"


@pytest.mark.full
@pytest.mark.sm100
@pytest.mark.trainer
@pytest.mark.parametrize("use_combine", [True, False])
@pytest.mark.parametrize("weight_dtype", [torch.bfloat16, torch.float32])
def test_sm100_gr_inject_combine_and_block_0ulp_fwd_and_bwd(
    use_combine: bool, weight_dtype: torch.dtype
) -> None:
    """Cross-sublayer qwen38_gr_inject_combine_and_block matches unfused inject+GR bit-for-bit
    on both no-grad forward (Fusion 1 + Fusion 2 + merged-336) and training forward+backward
    (Fusion 1 + Fusion 3, including partial requires_grad masks and hook fallback)."""
    require_sm100("Qwen3.8 glue fusion GPU tests require SM100/B200 CUDA")

    class _Norm(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.group_size = 2560
            self.eps = 1e-6
            self.weight = nn.Parameter(torch.randn((10240,), device="cuda", dtype=weight_dtype) * 0.02)

        def forward(self, value: torch.Tensor) -> torch.Tensor:
            return value

    class Qwen4ExpTextGatedResidual(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.hc_count = 4
            self.hidden_size = 2560
            self.hc_norm = _Norm()
            self.input_mix_weight_down = nn.Linear(10240, 320, bias=False, device="cuda", dtype=weight_dtype)
            self.input_mix_weight_up = nn.Linear(320, 10240, bias=False, device="cuda", dtype=weight_dtype)
            self.block_inject_weight = (
                nn.Linear(10240, 4, bias=False, device="cuda", dtype=weight_dtype)
                if use_combine
                else None
            )

        def forward(self, hyper_input: torch.Tensor):
            raise AssertionError("replaced by GR installer")

    torch.manual_seed(3809)
    mod = Qwen4ExpTextGatedResidual()
    with torch.no_grad():
        for p in mod.parameters():
            p.normal_(0.0, 0.02)
    q38_gr.install_qwen38_gated_residual_hf_forward(mod, strict=False)

    # 1. no_grad exact 0-ULP (exercises Fusion 1 + merged-336 + Fusion 2 GrUpGateSm100Tma8W)
    for rows in (0, 1, 17, 193, 513, 4096):
        hi = torch.randn((1, rows, 10240), device="cuda", dtype=torch.bfloat16) * 0.5
        blk = torch.randn((1, rows, 2560), device="cuda", dtype=torch.bfloat16) * 0.5
        iw = torch.randn((1, rows, 4), device="cuda", dtype=torch.bfloat16) * 0.5
        with torch.no_grad():
            out_f = q38_gr.qwen38_gr_inject_combine_and_block(hi, blk, iw, mod)
            hook = mod.hc_norm.register_forward_pre_hook(lambda _m, _a: None)
            try:
                out_r = mod(q38_gr.qwen38_gr_inject_combine(hi, blk, iw))
            finally:
                hook.remove()
        if use_combine:
            for idx, (af, ar) in enumerate(zip(out_f, out_r, strict=True)):
                assert torch.equal(af, ar), f"no_grad cross-sublayer out[{idx}] mismatch M={rows}"
        else:
            assert torch.equal(out_f, out_r), f"no_grad cross-sublayer final out mismatch M={rows}"

    # 2. Training fwd+bwd exact 0-ULP (diff_bits == 0) vs unfused inject_combine + GR block
    for rows in (17, 513, 4096):
        hi = torch.randn((1, rows, 10240), device="cuda", dtype=torch.bfloat16) * 0.5
        blk = torch.randn((1, rows, 2560), device="cuda", dtype=torch.bfloat16) * 0.5
        iw = torch.randn((1, rows, 4), device="cuda", dtype=torch.bfloat16) * 0.5
        g_mix = torch.randn((1, rows, 2560), device="cuda", dtype=torch.bfloat16) * 0.5
        g_res = torch.randn((1, rows, 10240), device="cuda", dtype=torch.bfloat16) * 0.5
        g_inj = torch.randn((1, rows, 4), device="cuda", dtype=torch.bfloat16) * 0.5

        hi_f = hi.clone().requires_grad_(True)
        blk_f = blk.clone().requires_grad_(True)
        iw_f = iw.clone().requires_grad_(True)
        mod.zero_grad(set_to_none=True)
        out_f = q38_gr.qwen38_gr_inject_combine_and_block(hi_f, blk_f, iw_f, mod)
        if use_combine:
            torch.autograd.backward(out_f, (g_mix, g_res, g_inj))
        else:
            out_f.backward(g_mix)
        g_hi_f, g_blk_f, g_iw_f = hi_f.grad.clone(), blk_f.grad.clone(), iw_f.grad.clone()
        pgrads_f = {n: p.grad.detach().clone() for n, p in mod.named_parameters()}

        hi_u = hi.clone().requires_grad_(True)
        blk_u = blk.clone().requires_grad_(True)
        iw_u = iw.clone().requires_grad_(True)
        mod.zero_grad(set_to_none=True)
        out_u = mod(q38_gr.qwen38_gr_inject_combine(hi_u, blk_u, iw_u))
        if use_combine:
            torch.autograd.backward(out_u, (g_mix, g_res, g_inj))
        else:
            out_u.backward(g_mix)
        g_hi_u, g_blk_u, g_iw_u = hi_u.grad.clone(), blk_u.grad.clone(), iw_u.grad.clone()
        pgrads_u = {n: p.grad.detach().clone() for n, p in mod.named_parameters()}

        if use_combine:
            for idx, (af, au) in enumerate(zip(out_f, out_u, strict=True)):
                assert torch.equal(af.detach(), au.detach()), f"train out[{idx}] mismatch M={rows}"
        else:
            assert torch.equal(out_f.detach(), out_u.detach()), f"train final out mismatch M={rows}"
        assert torch.equal(g_hi_f, g_hi_u), f"d_prev_hyper mismatch M={rows}"
        assert torch.equal(g_blk_f, g_blk_u), f"d_prev_block mismatch M={rows}"
        assert torch.equal(g_iw_f, g_iw_u), f"d_prev_iw mismatch M={rows}"
        for name, gf in pgrads_f.items():
            assert gf.dtype is weight_dtype
            assert torch.equal(gf, pgrads_u[name]), f"param grad {name} mismatch M={rows}"

    # 3. Partial requires_grad mask (prev_hyper frozen, prev_block active)
    hi_p = torch.randn((1, 513, 10240), device="cuda", dtype=torch.bfloat16, requires_grad=False)
    blk_p = torch.randn((1, 513, 2560), device="cuda", dtype=torch.bfloat16, requires_grad=True)
    iw_p = torch.randn((1, 513, 4), device="cuda", dtype=torch.bfloat16, requires_grad=False)
    mod.zero_grad(set_to_none=True)
    out_p = q38_gr.qwen38_gr_inject_combine_and_block(hi_p, blk_p, iw_p, mod)
    if use_combine:
        out_p[0].float().sum().backward()
    else:
        out_p.float().sum().backward()
    assert blk_p.grad is not None and torch.isfinite(blk_p.grad).all()


@pytest.mark.full
@pytest.mark.sm100
@pytest.mark.trainer
@pytest.mark.parametrize("rows", [0, 1, 17, 193, 1025, 4096])
def test_sm100_gdn_split_qkv_0ulp_fwd_and_bwd(rows: int) -> None:
    require_sm100("Qwen3.8 glue fusion GPU tests require SM100/B200 CUDA")
    torch.manual_seed(88 + rows)
    mixed = torch.randn((rows, 10240), device="cuda", dtype=torch.bfloat16)
    dq = torch.randn((1, rows, 16, 128), device="cuda", dtype=torch.bfloat16)
    dk = torch.randn((1, rows, 16, 128), device="cuda", dtype=torch.bfloat16)
    dv = torch.randn((1, rows, 48, 128), device="cuda", dtype=torch.bfloat16)

    me = mixed.clone().requires_grad_(True)
    qe, ke, ve = torch.split(me, (2048, 2048, 6144), dim=-1)
    qe, ke, ve = (
        qe.contiguous().view(1, -1, 16, 128),
        ke.contiguous().view(1, -1, 16, 128),
        ve.contiguous().view(1, -1, 48, 128),
    )

    mf = mixed.clone().requires_grad_(True)
    qf, kf, vf = gdn_split_qkv_mod.gdn_split_qkv(mf, v_heads=48, block_r=1)

    assert_zero_ulp(qf.detach(), qe.detach(), label=f"gdn_split q M={rows}")
    assert_zero_ulp(kf.detach(), ke.detach(), label=f"gdn_split k M={rows}")
    assert_zero_ulp(vf.detach(), ve.detach(), label=f"gdn_split v M={rows}")
    if rows > 0:
        torch.autograd.backward((qe, ke, ve), (dq, dk, dv))
        torch.autograd.backward((qf, kf, vf), (dq, dk, dv))
        assert_zero_ulp(mf.grad, me.grad, label=f"gdn_split dmixed M={rows}")


@pytest.mark.full
@pytest.mark.sm100
@pytest.mark.trainer
def test_sm100_sparse_vocab_mask_0ulp() -> None:
    require_sm100("Qwen3.8 glue fusion GPU tests require SM100/B200 CUDA")
    torch.manual_seed(99)
    logits = torch.randn((513, 248320), device="cuda", dtype=torch.bfloat16)
    rl_mask = torch.cat(
        [
            torch.zeros(248056, dtype=torch.bool),
            torch.ones(2, dtype=torch.bool),
            torch.zeros(19, dtype=torch.bool),
            torch.ones(243, dtype=torch.bool),
        ]
    ).cuda()
    for name, mask in (
        ("all_false_sft", torch.zeros((248320,), device="cuda", dtype=torch.bool)),
        ("245_true_rl", rl_mask),
        ("dense_random", torch.rand((248320,), device="cuda") > 0.7),
    ):
        ref = logits.clone()
        cand = logits.clone()
        ref.masked_fill_(mask, float("-inf"))
        co_base.apply_sparse_vocab_mask(cand, mask)
        assert_zero_ulp(cand, ref, label=f"sparse_vocab_mask {name}")


@pytest.mark.full
@pytest.mark.sm100
@pytest.mark.trainer
def test_sm100_qsa_routes_counts_and_copy_q_grad_0ulp() -> None:
    require_sm100("Qwen3.8 glue fusion GPU tests require SM100/B200 CUDA")
    torch.manual_seed(111)
    lengths = [193, 513, 1025]
    total = sum(lengths)
    starts = torch.tensor([0, 193, 706], device="cuda", dtype=torch.int32)
    req_list = []
    for req_id, seg_len in enumerate(lengths):
        req_list.extend([req_id] * seg_len)
    requests = torch.tensor(req_list, device="cuda", dtype=torch.int32)
    width = 128
    routes = torch.randint(0, 193, (1, total, width), device="cuda", dtype=torch.int32)
    routes[:, :, 64:] = -1
    routes[:, 0, :] = -1

    # Reference PyTorch logic (local segment routes -> global packed routes + valid counts)
    valid = routes >= 0
    ref_counts = valid.sum(dim=-1, dtype=torch.int32)
    row_starts = starts.index_select(0, requests.to(torch.int64)).to(dtype=routes.dtype).view(1, total, 1)
    ref_bwd = torch.where(valid, routes + row_starts, routes).contiguous()

    cand_bwd, cand_counts = q38_qsa_bwd._qsa_prepare_routes_and_counts(
        routes, starts, requests, translate=True, compute_counts=True
    )
    assert_zero_ulp(cand_counts, ref_counts, label="qsa fused counts")
    assert_zero_ulp(cand_bwd, ref_bwd, label="qsa fused bwd_routes")

    # Test coalesced copy_q_grad_into_qgate kernel (must overwrite [:256] and preserve [256:])
    drq = torch.randn((total, 24, 256), device="cuda", dtype=torch.bfloat16)
    base_dqgate = torch.randn((total, 24, 512), device="cuda", dtype=torch.bfloat16)
    ref_dqgate = base_dqgate.clone()
    ref_dqgate[:, :, :256].copy_(drq)

    cand_dqgate = base_dqgate.clone()
    with torch.cuda.device(drq.device):
        q38_qsa_bwd._qwen38_qsa_copy_q_grad_into_qgate_kernel[(total * 24,)](
            drq,
            cand_dqgate,
            cand_dqgate.stride(0),
            total,
            BLOCK_C=256,
            num_warps=4,
            num_stages=1,
        )
    assert_zero_ulp(cand_dqgate, ref_dqgate, label="qsa copy_q_grad_into_qgate")


@pytest.mark.full
@pytest.mark.sm100
@pytest.mark.trainer
@pytest.mark.parametrize("weight_dtype", [torch.bfloat16, torch.float32])
def test_sm100_ep_router_and_shared_bridges_gate2_and_extreme_logits(
    weight_dtype: torch.dtype,
) -> None:
    require_sm100("Qwen3.8 glue fusion GPU tests require SM100/B200 CUDA")
    torch.manual_seed(123)
    rows = 1025
    x = torch.randn((rows, 2560), device="cuda", dtype=torch.bfloat16)
    router = torch.randn((512, 2560), device="cuda", dtype=weight_dtype) * 0.02
    ids = torch.topk(F.linear(x, router.to(torch.bfloat16)).float(), 10, dim=-1).indices.to(torch.int32)
    ids[:8, 7:] = -1
    ids[8:12, :] = -1
    ids[12:16, 1] = ids[12:16, 0]
    droute = torch.randn((rows, 10), device="cuda", dtype=torch.float32)
    w0 = torch.randn((rows, 10), device="cuda", dtype=torch.float32)

    # Eager router reference
    xr = x.detach().requires_grad_(True)
    rr = router.detach().requires_grad_(True)
    logits = F.linear(xr, rr.to(torch.bfloat16))
    probs = F.softmax(logits, dim=-1, dtype=torch.float32)
    valid = ids >= 0
    sel = torch.where(valid, probs.gather(1, ids.clamp_min(0).to(torch.int64)), torch.zeros((), device="cuda"))
    denom = sel.sum(dim=-1, keepdim=True)
    pos = denom > 0
    wts = torch.where(pos, sel / torch.where(pos, denom, torch.ones_like(denom)), torch.zeros_like(sel))
    dx_ref, dr_ref = torch.autograd.grad(wts, (xr, rr), droute)

    xf = x.detach().requires_grad_(True)
    rf = router.detach().requires_grad_(True)
    wf = q38_moe._ZeroUlpRouterBridge.apply(xf, rf, ids, w0)
    assert_zero_ulp(wf.detach(), w0, label="router bridge fwd")
    wf.backward(droute)
    assert xf.grad.dtype is torch.bfloat16 and rf.grad.dtype is weight_dtype
    assert torch.isfinite(xf.grad).all() and torch.isfinite(rf.grad).all()
    assert _rel_l2(xf.grad, dx_ref) < 5e-3
    assert _rel_l2(rf.grad, dr_ref) < 5e-3

    # Extreme logit scale (std ~ 50) + non-top-k arbitrary ids must stay 100% finite (zero NaN/Inf)
    big_router = torch.randn((512, 2560), device="cuda", dtype=weight_dtype)
    rand_ids = torch.randint(0, 512, (64, 10), device="cuda", dtype=torch.int32)
    rand_ids[:4, :] = -1
    xe = x[:64].detach().requires_grad_(True)
    re = big_router.detach().requires_grad_(True)
    q38_moe._ZeroUlpRouterBridge.apply(xe, re, rand_ids, w0[:64]).backward(droute[:64])
    assert torch.isfinite(xe.grad).all() and torch.isfinite(re.grad).all()

    # SharedBridge Gate 2 + FP32 master weight preservation
    gate = torch.randn((640, 2560), device="cuda", dtype=weight_dtype) * 0.02
    up = torch.randn((640, 2560), device="cuda", dtype=weight_dtype) * 0.02
    down = torch.randn((2560, 640), device="cuda", dtype=weight_dtype) * 0.02
    scalar = torch.randn((1, 2560), device="cuda", dtype=weight_dtype) * 0.02
    fused_o = torch.randn((rows, 2560), device="cuda", dtype=torch.bfloat16)
    dout = torch.randn((rows, 2560), device="cuda", dtype=torch.bfloat16)

    xs = x.detach().requires_grad_(True)
    gs, us, ds, ss = [t.detach().requires_grad_(True) for t in (gate, up, down, scalar)]
    so = F.linear(
        F.silu(F.linear(xs, gs.to(torch.bfloat16))) * F.linear(xs, us.to(torch.bfloat16)),
        ds.to(torch.bfloat16),
    ) * torch.sigmoid(F.linear(xs, ss.to(torch.bfloat16)))
    ref_sg = torch.autograd.grad(so, (xs, gs, us, ds, ss), dout)

    xf2 = x.detach().requires_grad_(True)
    gf2, uf2, df2, sf2 = [t.detach().requires_grad_(True) for t in (gate, up, down, scalar)]
    fo2 = fused_o.detach().requires_grad_(True)
    out_sb = q38_moe._ZeroUlpSharedBridge.apply(fo2, xf2, gf2, uf2, df2, sf2)
    assert_zero_ulp(out_sb.detach(), fused_o, label="shared bridge fwd")
    out_sb.backward(dout)
    assert_zero_ulp(fo2.grad, dout, label="shared bridge dfused")
    for idx, (cand, ref) in enumerate(
        zip((xf2.grad, gf2.grad, uf2.grad, df2.grad, sf2.grad), ref_sg, strict=True)
    ):
        expected_dtype = torch.bfloat16 if idx == 0 else weight_dtype
        assert cand.dtype is expected_dtype
        assert _rel_l2(cand, ref) < 1e-2, f"shared bridge grad[{idx}] rel_l2={_rel_l2(cand, ref)}"


@pytest.mark.full
@pytest.mark.sm100
@pytest.mark.trainer
def test_sm100_veomni_qwen38_4layer_end_to_end_0ulp_and_gate2() -> None:
    require_sm100("Qwen3.8 glue fusion GPU tests require SM100/B200 CUDA")
    from transformers.models.qwen4_exp.configuration_qwen4_exp import Qwen4ExpConfig
    from veomni.models.auto import build_foundation_model

    from invariant_kernel.integrations.transformers.qwen3_8.chunked_output import ScoringRequest
    from invariant_kernel.integrations.transformers.qwen3_8.qsa_config import (
        enable_qsa_gradient_checkpointing,
    )
    from invariant_kernel.integrations.veomni.qwen3_8 import (
        build_qwen38_veomni_eager_ops_config,
        install_qwen38_veomni_forward,
    )

    torch.manual_seed(2026)
    cfg = Qwen4ExpConfig(
        architectures=["Qwen4ExpForConditionalGeneration"],
        text_config={
            "model_type": "qwen4_exp_text",
            "vocab_size": 248320,
            "hidden_size": 2560,
            "num_hidden_layers": 4,
            "layer_types": [
                "linear_attention",
                "linear_attention",
                "linear_attention",
                "indexed_attention",
            ],
            "num_attention_heads": 24,
            "num_key_value_heads": 2,
            "head_dim": 256,
            "linear_num_key_heads": 16,
            "linear_num_value_heads": 48,
            "linear_key_head_dim": 128,
            "linear_value_head_dim": 128,
            "linear_conv_kernel_dim": 4,
            "hidden_act": "silu",
            "output_gate_type": "sigmoid",
            "mamba_ssm_dtype": "float32",
            "moe_intermediate_size": 640,
            "shared_expert_intermediate_size": 640,
            "num_experts": 512,
            "num_experts_per_tok": 10,
            "norm_topk_prob": True,
            "hc_count": 4,
            "hc_lowrank": 320,
            "indexer_n_heads": 4,
            "indexer_kv_heads": 1,
            "indexer_head_dim": 128,
            "indexer_budget": 2048,
            "indexer_compress_ratio": 4,
            "eos_token_id": 248044,
            "ple_layer_ids": [],
            "tie_word_embeddings": False,
            "rope_parameters": {
                "rope_type": "default",
                "rope_theta": 10000000.0,
                "partial_rotary_factor": 0.25,
                "mrope_section": [11, 11, 10],
                "mrope_interleaved": True,
            },
        },
        vision_config={
            "model_type": "qwen4_exp_vision",
            "hidden_size": 1152,
            "intermediate_size": 4304,
            "num_heads": 16,
            "depth": 1,
            "patch_size": 16,
            "temporal_patch_size": 2,
            "spatial_merge_size": 2,
            "out_hidden_size": 2560,
            "num_position_embeddings": 2304,
            "in_channels": 3,
        },
        tie_word_embeddings=False,
    )
    model = build_foundation_model(
        config_path=cfg,
        weights_path=None,
        torch_dtype="bfloat16",
        attn_implementation="sdpa",
        ops_implementation=build_qwen38_veomni_eager_ops_config(),
        init_device="cuda",
    )
    with torch.no_grad():
        for name, p in model.named_parameters():
            if name.endswith(".A_log"):
                p.data = torch.empty_like(p.data, dtype=torch.float32).uniform_(-2.0, 0.0)
            elif "norm" in name or name.endswith(".dt_bias"):
                p.data.normal_(0.0, 0.05)
            else:
                p.data.normal_(0.0, 0.02)

    install_qwen38_veomni_forward(model, strict=False, install_vision=False, max_tokens=4096)
    model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
    enable_qsa_gradient_checkpointing(model)
    model.train()

    # Packed ragged +1 lengths
    lengths = [193, 513, 1025]
    total = sum(lengths)
    input_ids = torch.randint(10, 50000, (1, total), device="cuda", dtype=torch.long)
    pos_parts = [torch.arange(n, device="cuda", dtype=torch.long) for n in lengths]
    pos_1d = torch.cat(pos_parts, dim=0)
    position_ids = pos_1d.view(1, 1, total).expand(3, 1, total).contiguous()
    cu = [0]
    for n in lengths:
        cu.append(cu[-1] + n)
    cu_seqlens = torch.tensor(cu, device="cuda", dtype=torch.int32)
    mask = torch.zeros((248320,), device="cuda", dtype=torch.bool)
    mask[248056:248058] = True
    scoring = ScoringRequest(
        indices=torch.arange(total - 1, device="cuda", dtype=torch.long),
        labels=input_ids[0, 1:].contiguous(),
        temperatures=torch.ones((total - 1,), device="cuda", dtype=torch.float32).view(torch.int32),
        vocabulary_mask=mask,
        calculate_entropy=False,
        chunk_size=512,
    )
    batch = {
        "input_ids": input_ids,
        "position_ids": position_ids,
        "cu_seq_lens_q": cu_seqlens,
        "cu_seq_lens_k": cu_seqlens,
        "max_length_q": max(lengths),
        "max_length_k": max(lengths),
        "packed_seq_lens": lengths,
        "_qwen38_scoring": scoring,
    }

    # Fused run
    model.zero_grad(set_to_none=True)
    out_f = model(**batch)
    lp_f = out_f["qwen38_scores"]["log_probs"].detach().clone()
    (-out_f["qwen38_scores"]["log_probs"].mean()).backward()
    grads_f = {n: p.grad.detach().clone() for n, p in model.named_parameters() if p.grad is not None}

    # Bypass new fusions cleanly on identical weights to compare against pre-fusion eager
    text = model.model.language_model
    saved_dec = []
    hooks = []
    orig_gdn_mixed = gdn_ops.gdn_native_chunk_synced_mixed
    orig_mask = co_base.apply_sparse_vocab_mask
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
        co_base.apply_sparse_vocab_mask = lambda ls, mc: ls.masked_fill_(mc, float("-inf"))
        for layer in text.layers:
            saved_dec.append((layer, layer.forward))
            layer.forward = layer._qwen38_original_decoder_forward
            for gr in (layer.attn_hyper_connection, layer.mlp_hyper_connection):
                hooks.append(gr.hc_norm.register_forward_pre_hook(lambda _m, _a: None))
            if hasattr(layer, "linear_attn"):
                hooks.append(layer.linear_attn.in_proj_qkv.register_forward_pre_hook(lambda _m, _a: None))
            if hasattr(layer, "self_attn"):
                hooks.append(layer.self_attn.q_proj.register_forward_pre_hook(lambda _m, _a: None))
        hooks.append(text.hyper_connection_mixer.hc_norm.register_forward_pre_hook(lambda _m, _a: None))

        model.zero_grad(set_to_none=True)
        out_r = model(**batch)
        lp_r = out_r["qwen38_scores"]["log_probs"].detach().clone()
        (-out_r["qwen38_scores"]["log_probs"].mean()).backward()
        grads_r = {n: p.grad.detach().clone() for n, p in model.named_parameters() if p.grad is not None}
    finally:
        gdn_ops.gdn_native_chunk_synced_mixed = orig_gdn_mixed
        co_base.apply_sparse_vocab_mask = orig_mask
        for h in hooks:
            h.remove()
        for layer, dec in saved_dec:
            layer.forward = dec

    assert diff_bits(lp_f, lp_r) == 0, f"End-to-end 4L log_probs 0-ULP mismatch: {diff_bits(lp_f, lp_r)}"
    assert set(grads_f) == set(grads_r)
    for name, gr in grads_r.items():
        rel = _rel_l2(grads_f[name], gr)
        assert rel < 2e-2, f"End-to-end 4L param {name} Gate 2 grad rel_l2={rel}"
