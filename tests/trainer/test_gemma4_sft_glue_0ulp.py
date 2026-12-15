# Copyright (c) 2026 ByteDance Ltd. and/or its affiliates
# SPDX-License-Identifier: MIT

"""0-ULP forward and Gate 2 backward contracts for Gemma 4 SFT elementwise/copy glue fusions."""

from __future__ import annotations

import copy
import inspect

import pytest
import torch
from torch.utils.checkpoint import checkpoint

from _shared.cuda import require_sm100
from _shared.numerics import assert_zero_ulp, cosine_f64
from invariant_kernel.integrations.transformers.gemma4 import (
    direct_rope,
    fused_attention_glue,
    fused_head,
    operator_graph,
)
from invariant_kernel.kernels.gemma4 import sft_glue
from invariant_kernel.kernels.gemma4.rope import direct as rope_direct_mod


def _assert_gate2(
    actual: torch.Tensor | None,
    expected: torch.Tensor | None,
    label: str,
    *,
    rel_l2_tol: float = 5e-3,
    min_cos: float = 0.99999,
) -> None:
    assert (actual is None) == (expected is None), f"{label}: None mismatch"
    if actual is None or expected is None:
        return
    assert actual.shape == expected.shape, f"{label}: shape {actual.shape} != {expected.shape}"
    assert actual.dtype == expected.dtype, f"{label}: dtype {actual.dtype} != {expected.dtype}"
    a = actual.detach().float().reshape(-1)
    b = expected.detach().float().reshape(-1)
    assert torch.isfinite(a).all() and torch.isfinite(b).all(), f"{label}: non-finite"
    if a.numel() == 0:
        return
    diff = (a - b).abs()
    rel_l2 = (a - b).norm().item() / max(b.norm().item(), 1e-8)
    tol = max(rel_l2_tol, 1.5e-2) if (a.numel() == 1 and actual.dtype is torch.bfloat16) else rel_l2_tol
    assert rel_l2 <= tol, f"{label}: rel_l2={rel_l2:.6e}, mae={diff.mean().item():.6e}"
    if a.numel() > 1:
        if torch.count_nonzero(a) == 0 or torch.count_nonzero(b) == 0:
            assert torch.equal(a, b), f"{label}: zero mismatch"
        else:
            cos = cosine_f64(a, b)
            assert cos >= min_cos, f"{label}: cos={cos:.8f} < {min_cos} (rel_l2={rel_l2:.6e})"


# ---------------------------------------------------------------------------
# CPU Contract Tests (always run under default ``pytest --contract``)
# ---------------------------------------------------------------------------


@pytest.mark.contract
@pytest.mark.trainer
def test_gemma4_sft_glue_triton_kernels_int64_and_bucket_naming_contracts() -> None:
    glue_kernels = (
        sft_glue._g4_post_attn_rms_norm_fwd_kernel,
        sft_glue._g4_post_attn_rms_norm_bwd_stage1,
        sft_glue._g4_reduce_rms_norm_weight_partials_kernel,
        sft_glue._g4_ffn_tail_rms_norm_fwd_kernel,
        sft_glue._g4_ffn_tail_rms_norm_bwd_stage1,
        sft_glue._g4_rms_norm_rope_fwd_kernel,
        sft_glue._g4_rms_norm_rope_bwd_stage1,
        sft_glue._g4_unweighted_rms_norm_bwd_strided_kernel,
    )
    for kern in (*glue_kernels, rope_direct_mod._rope_rows_kernel):
        src = inspect.getsource(kern.fn)
        assert "tl.int64" in src, f"{kern.fn.__name__} missing 64-bit addressing (tl.int64)"

    # Every glue kernel must be classified honestly as Elementwise/Copy (never misbucketed as GEMM/MoE).
    for kern in glue_kernels:
        lname = kern.fn.__name__.lower()
        assert "gemm" not in lname and "moe" not in lname, (
            f"{kern.fn.__name__} must not contain 'gemm'/'moe' so profiler bucketing stays honest"
        )
        assert "rms_norm" in lname or "rope" in lname, (
            f"{kern.fn.__name__} should carry 'rms_norm'/'rope' for honest Elementwise/Copy bucketing"
        )


@pytest.mark.trainer
def test_cpu_broadcast_rope_shape_validation_and_fused_attention_hook_guards() -> None:
    x = torch.empty((16, 8, 16, 256), dtype=torch.bfloat16)
    cos_b1 = torch.empty((1, 8, 256), dtype=torch.bfloat16)
    assert not direct_rope._supports_direct(x, cos_b1, cos_b1, 2)

    mod = torch.nn.Linear(4, 4, bias=False)
    assert not fused_attention_glue._has_hooks_or_fsdp(mod)
    handle = mod.register_forward_pre_hook(lambda _m, _a: None)
    try:
        assert fused_attention_glue._has_hooks_or_fsdp(mod)
        assert operator_graph._has_hooks_or_fsdp(mod)
    finally:
        handle.remove()
    assert not fused_attention_glue._has_hooks_or_fsdp(mod)
    mod._fsdp_param_group = None
    assert fused_attention_glue._has_hooks_or_fsdp(mod)
    assert operator_graph._has_hooks_or_fsdp(mod)

    # Non-FSDP layer must not claim FSDP BF16 output casting.
    assert not operator_graph._layer_fsdp_casts_output_to_bf16(mod)


# ---------------------------------------------------------------------------
# SM100 GPU 0-ULP + Gate 2 Backward Tests (run with ``-m full`` or ``-m ""``)
# ---------------------------------------------------------------------------


@pytest.mark.full
@pytest.mark.sm100
@pytest.mark.trainer
@pytest.mark.parametrize("shape", [(16, 17, 16, 256), (16, 193, 8, 256), (4, 257, 16, 512), (4, 65, 2, 512)])
@pytest.mark.parametrize("cos_batch_one", [True, False])
def test_sm100_direct_rope_broadcast_and_strided_grad_0ulp(
    shape: tuple[int, int, int, int],
    cos_batch_one: bool,
) -> None:
    require_sm100("Gemma 4 SFT glue GPU tests require SM100/B200 CUDA")
    batch, tokens, heads, dim = shape
    device = torch.device("cuda")
    gen = torch.Generator(device=device).manual_seed(4100 + tokens + dim + int(cos_batch_one))
    x = torch.randn(shape, device=device, generator=gen, dtype=torch.bfloat16)
    cos_b = 1 if cos_batch_one else batch
    cos = torch.randn((cos_b, tokens, dim), device=device, generator=gen, dtype=torch.bfloat16)
    sin = torch.randn((cos_b, tokens, dim), device=device, generator=gen, dtype=torch.bfloat16)
    go_bhsd = torch.randn((batch, heads, tokens, dim), device=device, generator=gen, dtype=torch.bfloat16)
    go_strided = go_bhsd.transpose(1, 2)
    assert not go_strided.is_contiguous()

    x_ref = x.clone().requires_grad_(True)
    cos_exp = cos.expand(batch, tokens, dim).contiguous()
    sin_exp = sin.expand(batch, tokens, dim).contiguous()
    y_ref = rope_direct_mod.gemma4_rope_direct(x_ref, cos_exp, sin_exp)
    (dx_ref,) = torch.autograd.grad(y_ref, (x_ref,), go_strided.contiguous())

    assert direct_rope._supports_direct(x, cos, sin, 2)
    x_cand = x.clone().requires_grad_(True)
    y_cand = direct_rope._gemma4_direct_apply_rotary_pos_emb(x_cand, cos, sin, unsqueeze_dim=2)
    (dx_cand,) = torch.autograd.grad(y_cand, (x_cand,), go_strided)

    assert_zero_ulp(y_cand.detach(), y_ref.detach(), label=f"direct_rope fwd {shape} b1={cos_batch_one}")
    assert_zero_ulp(dx_cand, dx_ref, label=f"direct_rope bwd {shape} b1={cos_batch_one}")


@pytest.mark.full
@pytest.mark.sm100
@pytest.mark.trainer
@pytest.mark.parametrize("rows", [0, 1, 17, 193, 1025, 4097])
@pytest.mark.parametrize("w_dtype", [torch.bfloat16, torch.float32])
def test_sm100_post_attention_region_0ulp_and_gate2(rows: int, w_dtype: torch.dtype) -> None:
    require_sm100("Gemma 4 SFT glue GPU tests require SM100/B200 CUDA")
    from invariant_kernel.integrations.transformers.gemma4.invariant_rms_norm import _InvariantRMSNorm

    device = torch.device("cuda")
    gen = torch.Generator(device=device).manual_seed(4200 + rows)
    h = 2816
    x = torch.randn((rows, h), device=device, generator=gen, dtype=torch.bfloat16)
    res = torch.randn((rows, h), device=device, generator=gen, dtype=torch.bfloat16)
    w0 = torch.randn((h,), device=device, generator=gen, dtype=torch.float32).to(w_dtype)
    w1 = torch.randn((h,), device=device, generator=gen, dtype=torch.float32).to(w_dtype)
    w2 = torch.randn((h,), device=device, generator=gen, dtype=torch.float32).to(torch.bfloat16)
    w3 = torch.randn((h,), device=device, generator=gen, dtype=torch.float32).to(w_dtype)
    root = torch.tensor(h ** -0.5, device=device, dtype=torch.float32).to(torch.bfloat16)

    scale_g = 1.0 / max(rows, 1) ** 0.5
    g0 = (torch.randn((rows, h), device=device, generator=gen, dtype=torch.bfloat16) * scale_g).bfloat16()
    g1 = (torch.randn((rows, h), device=device, generator=gen, dtype=torch.bfloat16) * scale_g).bfloat16()
    g2 = (torch.randn((rows, h), device=device, generator=gen, dtype=torch.bfloat16) * scale_g).bfloat16()
    g3 = (torch.randn((rows, h), device=device, generator=gen, dtype=torch.bfloat16) * scale_g).bfloat16()

    xr, rr = x.clone().requires_grad_(True), res.clone().requires_grad_(True)
    w0r, w1r, w2r, w3r = (t.clone().requires_grad_(True) for t in (w0, w1, w2, w3))
    post = _InvariantRMSNorm.apply(xr, w0r, 1e-6, False)
    rb_ref = rr + post
    d_ref = _InvariantRMSNorm.apply(rb_ref, w1r, 1e-6, False)
    rn_ref = _InvariantRMSNorm.apply(rb_ref, None, 1e-6, False)
    rt_ref = (rn_ref * root) * w2r
    e_ref = _InvariantRMSNorm.apply(rb_ref, w3r, 1e-6, False)
    ref_grads = torch.autograd.grad((rb_ref, d_ref, rt_ref, e_ref), (xr, rr, w0r, w1r, w2r, w3r), (g0, g1, g2, g3))

    xc, rc = x.clone().requires_grad_(True), res.clone().requires_grad_(True)
    w0c, w1c, w2c, w3c = (t.clone().requires_grad_(True) for t in (w0, w1, w2, w3))
    rb_c, d_c, rt_c, e_c = checkpoint(
        operator_graph._FusedPostAttentionRegion.apply,
        xc, rc, w0c, w1c, w2c, w3c, root, 1e-6, 1e-6,
        use_reentrant=False,
    )

    assert_zero_ulp(rb_c.detach(), rb_ref.detach(), label=f"post_attn rb rows={rows} w={w_dtype}")
    assert_zero_ulp(d_c.detach(), d_ref.detach(), label=f"post_attn dense_in rows={rows} w={w_dtype}")
    assert_zero_ulp(rt_c.detach(), rt_ref.detach(), label=f"post_attn router_in rows={rows} w={w_dtype}")
    assert_zero_ulp(e_c.detach(), e_ref.detach(), label=f"post_attn expert_in rows={rows} w={w_dtype}")

    cand_grads = torch.autograd.grad((rb_c, d_c, rt_c, e_c), (xc, rc, w0c, w1c, w2c, w3c), (g0, g1, g2, g3))
    for name, cg, rg in zip(("dx", "dr", "dw0", "dw1", "dw2", "dw3"), cand_grads, ref_grads, strict=True):
        _assert_gate2(cg, rg, f"post_attn {name} rows={rows} w={w_dtype}")


@pytest.mark.full
@pytest.mark.sm100
@pytest.mark.trainer
@pytest.mark.parametrize("rows", [0, 1, 17, 193, 1025, 4097])
@pytest.mark.parametrize("w_dtype", [torch.bfloat16, torch.float32])
@pytest.mark.parametrize("sc_dtype", [torch.bfloat16, torch.float32])
def test_sm100_moe_tail_0ulp_and_gate2(rows: int, w_dtype: torch.dtype, sc_dtype: torch.dtype) -> None:
    require_sm100("Gemma 4 SFT glue GPU tests require SM100/B200 CUDA")
    from invariant_kernel.integrations.transformers.gemma4.invariant_rms_norm import _InvariantRMSNorm

    device = torch.device("cuda")
    gen = torch.Generator(device=device).manual_seed(4300 + rows)
    h = 2816
    x = torch.randn((rows, h), device=device, generator=gen, dtype=torch.bfloat16)
    z = torch.randn((rows, h), device=device, generator=gen, dtype=torch.bfloat16)
    res = torch.randn((rows, h), device=device, generator=gen, dtype=torch.bfloat16)
    wx = torch.randn((h,), device=device, generator=gen, dtype=torch.float32).to(w_dtype)
    wz = torch.randn((h,), device=device, generator=gen, dtype=torch.float32).to(w_dtype)
    wf = torch.randn((h,), device=device, generator=gen, dtype=torch.float32).to(w_dtype)
    sc = torch.tensor([0.71875], device=device, dtype=sc_dtype)
    go = (torch.randn((rows, h), device=device, generator=gen, dtype=torch.bfloat16) / max(rows, 1) ** 0.5).bfloat16()

    # Unfused exact invariant reference (matching FSDP2 output_dtype=bf16 cast when sc is FP32)
    xr, zr, rr = (t.clone().requires_grad_(True) for t in (x, z, res))
    wxr, wzr, wfr, scr = (t.clone().requires_grad_(True) for t in (wx, wz, wf, sc))
    nx = _InvariantRMSNorm.apply(xr, wxr, 1e-6, False)
    nz = _InvariantRMSNorm.apply(zr, wzr, 1e-6, False)
    nf = _InvariantRMSNorm.apply(nx + nz, wfr, 1e-6, False)
    pre_sc = rr + nf
    y_ref = (pre_sc * scr).to(torch.bfloat16)
    ref_grads = torch.autograd.grad(y_ref, (xr, zr, rr, wxr, wzr, wfr, scr), go)
    dsc_fp64 = (pre_sc.detach().double() * go.double()).sum().to(torch.bfloat16).to(sc_dtype).reshape(sc.shape)

    xc, zc, rc = (t.clone().requires_grad_(True) for t in (x, z, res))
    wxc, wzc, wfc, scc = (t.clone().requires_grad_(True) for t in (wx, wz, wf, sc))
    y_cand = checkpoint(
        operator_graph._FusedMoETail.apply,
        xc, zc, rc, wxc, wzc, wfc, scc, 1e-6, 1e-6, 1e-6,
        use_reentrant=False,
    )

    assert_zero_ulp(y_cand.detach(), y_ref.detach(), label=f"moe_tail y rows={rows} w={w_dtype} sc={sc_dtype}")
    cand_grads = torch.autograd.grad(y_cand, (xc, zc, rc, wxc, wzc, wfc, scc), go)
    for name, cg, rg in zip(("dx", "dz", "dr", "dwx", "dwz", "dwf"), cand_grads[:6], ref_grads[:6], strict=True):
        _assert_gate2(cg, rg, f"moe_tail {name} rows={rows} w={w_dtype} sc={sc_dtype}")
    # Scalar layer_scalar gradient sums M*H products in FP32 (far cleaner than PyTorch BF16*BF16 sum);
    # verify exact proximity to FP64 ground truth.
    _assert_gate2(cand_grads[6], dsc_fp64, f"moe_tail dsc(fp64) rows={rows} w={w_dtype} sc={sc_dtype}")


@pytest.mark.full
@pytest.mark.sm100
@pytest.mark.trainer
@pytest.mark.parametrize(
    "shape,k_eq_v",
    [
        ((2, 17, 16, 256), False),
        ((4, 193, 8, 256), False),
        ((2, 257, 16, 512), False),
        ((2, 193, 2, 512), True),
    ],
)
@pytest.mark.parametrize("cos_batch_one", [True, False])
def test_sm100_fused_rms_norm_rope_0ulp_and_gate2(
    shape: tuple[int, int, int, int],
    k_eq_v: bool,
    cos_batch_one: bool,
) -> None:
    require_sm100("Gemma 4 SFT glue GPU tests require SM100/B200 CUDA")
    from invariant_kernel.integrations.transformers.gemma4.invariant_rms_norm import _InvariantRMSNorm

    batch, tokens, heads, dim = shape
    device = torch.device("cuda")
    gen = torch.Generator(device=device).manual_seed(4400 + tokens + dim + int(k_eq_v) + int(cos_batch_one))
    x = torch.randn(shape, device=device, generator=gen, dtype=torch.bfloat16)
    w = torch.randn((dim,), device=device, generator=gen, dtype=torch.bfloat16)
    cos_b = 1 if cos_batch_one else batch
    cos = torch.randn((cos_b, tokens, dim), device=device, generator=gen, dtype=torch.bfloat16)
    sin = torch.randn((cos_b, tokens, dim), device=device, generator=gen, dtype=torch.bfloat16)
    scale_g = 1.0 / (batch * tokens * heads) ** 0.5
    gk = (torch.randn((batch, heads, tokens, dim), device=device, generator=gen, dtype=torch.bfloat16) * scale_g).bfloat16().transpose(1, 2)
    gv = (torch.randn((batch, heads, tokens, dim), device=device, generator=gen, dtype=torch.bfloat16) * scale_g).bfloat16().transpose(1, 2)
    assert not gk.is_contiguous() and not gv.is_contiguous()

    xr, wr = x.clone().requires_grad_(True), w.clone().requires_grad_(True)
    normed = _InvariantRMSNorm.apply(xr, wr, 1e-6, False)
    k_ref = rope_direct_mod.gemma4_rope_direct(
        normed,
        cos.expand(batch, tokens, dim),
        sin.expand(batch, tokens, dim),
    )
    if k_eq_v:
        v_ref = _InvariantRMSNorm.apply(xr, None, 1e-6, False)
        dx_ref, dw_ref = torch.autograd.grad((k_ref, v_ref), (xr, wr), (gk, gv))
    else:
        dx_ref, dw_ref = torch.autograd.grad(k_ref, (xr, wr), gk)

    xc, wc = x.clone().requires_grad_(True), w.clone().requires_grad_(True)
    if k_eq_v:
        k_cand, v_cand = fused_attention_glue._FusedKvEqNormRoPE.apply(xc, wc, cos, sin, 1e-6)
        assert_zero_ulp(k_cand.detach(), k_ref.detach(), label=f"kv_eq k {shape} b1={cos_batch_one}")
        assert_zero_ulp(v_cand.detach(), v_ref.detach(), label=f"kv_eq v {shape} b1={cos_batch_one}")
        dx_cand, dw_cand = torch.autograd.grad((k_cand, v_cand), (xc, wc), (gk, gv))
    else:
        k_cand = fused_attention_glue._FusedRMSNormRoPE.apply(xc, wc, cos, sin, 1e-6)
        assert_zero_ulp(k_cand.detach(), k_ref.detach(), label=f"norm_rope k {shape} b1={cos_batch_one}")
        dx_cand, dw_cand = torch.autograd.grad(k_cand, (xc, wc), gk)

    _assert_gate2(dx_cand, dx_ref, f"norm_rope dx {shape} k_eq_v={k_eq_v} b1={cos_batch_one}")
    _assert_gate2(dw_cand, dw_ref, f"norm_rope dw {shape} k_eq_v={k_eq_v} b1={cos_batch_one}")


@pytest.mark.full
@pytest.mark.sm100
@pytest.mark.trainer
def test_sm100_strided_unweighted_v_norm_and_320k_int64_safety() -> None:
    require_sm100("Gemma 4 SFT glue GPU tests require SM100/B200 CUDA")
    from invariant_kernel.integrations.transformers.gemma4.invariant_rms_norm import _InvariantRMSNorm

    device = torch.device("cuda")
    gen = torch.Generator(device=device).manual_seed(4500)

    x = torch.randn((4, 193, 8, 256), device=device, generator=gen, dtype=torch.bfloat16)
    g = torch.randn((4, 8, 193, 256), device=device, generator=gen, dtype=torch.bfloat16).transpose(1, 2)
    xr = x.clone().requires_grad_(True)
    yr = _InvariantRMSNorm.apply(xr, None, 1e-6, False)
    (dxr,) = torch.autograd.grad(yr, (xr,), g)
    xc = x.clone().requires_grad_(True)
    yc = fused_attention_glue._StridedUnweightedRMSNorm.apply(xc, 1e-6)
    (dxc,) = torch.autograd.grad(yc, (xc,), g)
    assert_zero_ulp(yc.detach(), yr.detach(), label="strided v_norm fwd")
    _assert_gate2(dxc, dxr, "strided v_norm bwd")

    # 320K int64 addressing check (327,680 x 2816 = 922,746,880 elems; verify tail rows exact).
    rows_big = 327680
    x_big = torch.randn((rows_big, 2816), device=device, generator=gen, dtype=torch.bfloat16)
    z_big = torch.randn((rows_big, 2816), device=device, generator=gen, dtype=torch.bfloat16)
    r_big = torch.randn((rows_big, 2816), device=device, generator=gen, dtype=torch.bfloat16)
    w0 = torch.randn((2816,), device=device, generator=gen, dtype=torch.bfloat16)
    w1 = torch.randn((2816,), device=device, generator=gen, dtype=torch.bfloat16)
    w2 = torch.randn((2816,), device=device, generator=gen, dtype=torch.bfloat16)
    w3 = torch.randn((2816,), device=device, generator=gen, dtype=torch.bfloat16)
    root = torch.tensor(2816 ** -0.5, device=device, dtype=torch.float32).to(torch.bfloat16)
    sc = torch.tensor([0.75], device=device, dtype=torch.bfloat16)

    rb, d_in, rt_in, e_in, _, _ = sft_glue.gemma4_post_attention_region_fwd(
        x_big, r_big, w0, w1, w2, w3, root, save_inv=False
    )
    rb_tail, d_tail, rt_tail, e_tail, _, _ = sft_glue.gemma4_post_attention_region_fwd(
        x_big[-128:].contiguous(), r_big[-128:].contiguous(), w0, w1, w2, w3, root, save_inv=False
    )
    assert_zero_ulp(rb[-128:], rb_tail, label="320k post_attn tail rb")
    assert_zero_ulp(d_in[-128:], d_tail, label="320k post_attn tail d")
    assert_zero_ulp(rt_in[-128:], rt_tail, label="320k post_attn tail rt")
    assert_zero_ulp(e_in[-128:], e_tail, label="320k post_attn tail e")
    del rb, d_in, rt_in, e_in

    y_big, _, _, _ = sft_glue.gemma4_moe_tail_fwd(
        x_big, z_big, r_big, w0, w1, w2, sc, save_inv=False
    )
    y_tail, _, _, _ = sft_glue.gemma4_moe_tail_fwd(
        x_big[-128:].contiguous(), z_big[-128:].contiguous(), r_big[-128:].contiguous(),
        w0, w1, w2, sc, save_inv=False,
    )
    assert_zero_ulp(y_big[-128:], y_tail, label="320k moe_tail tail y")
    del x_big, z_big, r_big, y_big


@pytest.mark.full
@pytest.mark.sm100
@pytest.mark.trainer
def test_sm100_fused_head_no_autocast_selected_vjp_0ulp_and_gate2() -> None:
    """VeOmni FSDP2 runs BF16 params without outer torch.autocast; fast selected VJP must fire and stay exact."""
    require_sm100("Gemma 4 SFT glue GPU tests require SM100/B200 CUDA")
    from invariant_kernel.integrations.transformers.gemma4.chunked_output import (
        ScoringRequest,
        score_hidden_rows,
    )

    device = torch.device("cuda")
    gen = torch.Generator(device=device).manual_seed(4600)
    rows, hidden_dim, vocab = 257, 2816, 262144
    h_in = torch.randn((1, rows, hidden_dim), device=device, generator=gen, dtype=torch.bfloat16)
    w = (torch.randn((vocab, hidden_dim), device=device, generator=gen, dtype=torch.bfloat16) * 0.02).bfloat16()
    indices = torch.arange(rows, device=device, dtype=torch.long)
    labels = torch.randint(0, vocab, (rows,), device=device, generator=gen, dtype=torch.long)
    temperatures = torch.ones((rows,), device=device, dtype=torch.float32)
    request = ScoringRequest(indices, labels, temperatures, False, False, 128)

    # Confirm no outer autocast (matching VeOmni FSDP2 MixedPrecisionConfig).
    assert not torch.is_autocast_enabled("cuda")

    hr = h_in.clone().requires_grad_(True)
    wr = w.clone().requires_grad_(True)
    out_ref = score_hidden_rows(hr, wr, request, softcap=30.0)["log_probs"]
    g_out = (torch.randn_like(out_ref) / rows ** 0.5).to(out_ref.dtype)
    dhr, dwr = torch.autograd.grad(out_ref, (hr, wr), g_out)

    hc = h_in.clone().requires_grad_(True)
    wc = w.clone().requires_grad_(True)
    out_cand = fused_head.fused_score_hidden_rows(hc, wc, request, softcap=30.0)["log_probs"]
    dhc, dwc = torch.autograd.grad(out_cand, (hc, wc), g_out)

    assert_zero_ulp(out_cand.detach(), out_ref.detach(), label="fused_head no_autocast fwd")
    _assert_gate2(dhc, dhr, "fused_head no_autocast dh")
    _assert_gate2(dwc, dwr, "fused_head no_autocast dw")


@pytest.mark.full
@pytest.mark.sm100
@pytest.mark.trainer
@pytest.mark.parametrize("layer_kind", ["sliding", "full"])
def test_sm100_decoder_layer_full_sft_glue_0ulp_and_gate2(layer_kind: str) -> None:
    """Full Gemma4TextDecoderLayer (sliding D=256 and full D=512 k_eq_v) unfused vs fused parity."""
    require_sm100("Gemma 4 SFT glue GPU tests require SM100/B200 CUDA")
    from transformers.models.gemma4 import modeling_gemma4
    from transformers.models.gemma4.configuration_gemma4 import Gemma4TextConfig
    from transformers.models.gemma4.modeling_gemma4 import (
        Gemma4TextDecoderLayer,
        Gemma4TextRotaryEmbedding,
    )

    saved_rope_fn = modeling_gemma4.apply_rotary_pos_emb
    saved_direct_selected = direct_rope._DIRECT_ROPE_SELECTED

    from invariant_kernel.integrations.transformers.gemma4.attention import (
        apply_gemma4_attention_backend,
        prepare_gemma4_attention_backend,
    )
    from invariant_kernel.integrations.transformers.gemma4.direct_rope import install_gemma4_direct_rope
    from invariant_kernel.integrations.transformers.gemma4.fused_mlp_activation import (
        install_gemma4_fused_mlp_activation,
    )
    from invariant_kernel.integrations.transformers.gemma4.invariant_linear import (
        install_gemma4_controlled_dense_mlp,
        install_gemma4_invariant_output_projections,
        install_gemma4_invariant_split_qkv_projections,
    )
    from invariant_kernel.integrations.transformers.gemma4.invariant_moe import (
        install_gemma4_invariant_experts,
    )
    from invariant_kernel.integrations.transformers.gemma4.invariant_rms_norm import (
        install_gemma4_invariant_rms_norms,
    )
    from invariant_kernel.integrations.transformers.gemma4.invariant_rope import install_gemma4_invariant_rope
    from invariant_kernel.integrations.transformers.gemma4.invariant_router import (
        install_gemma4_invariant_routers,
    )
    from invariant_kernel.integrations.transformers.gemma4.rms_norm_backward import (
        install_gemma4_rms_norm_backward,
    )

    device = torch.device("cuda")
    prepare_gemma4_attention_backend("triton_gqa")
    is_full = layer_kind == "full"
    # Transformers forces the last layer to full_attention; declare 2 layers so idx=0 is sliding and idx=1 is full.
    cfg = Gemma4TextConfig(
        vocab_size=262144,
        hidden_size=2816,
        intermediate_size=2112,
        moe_intermediate_size=704,
        num_hidden_layers=2,
        num_attention_heads=16,
        num_key_value_heads=8,
        num_global_key_value_heads=2,
        head_dim=256,
        global_head_dim=512,
        sliding_window=1024,
        layer_types=["sliding_attention", "full_attention"],
        attention_k_eq_v=True,
        enable_moe_block=True,
        num_experts=128,
        top_k_experts=8,
        hidden_size_per_layer_input=0,
        rms_norm_eps=1e-6,
    )
    cfg._attn_implementation = "sdpa"
    layer_idx = 1 if is_full else 0

    class _LayerContainer(torch.nn.Module):
        def __init__(self, text_cfg: Gemma4TextConfig) -> None:
            super().__init__()
            self.config = text_cfg
            self.language_model = torch.nn.Module()
            self.language_model.rotary_emb = Gemma4TextRotaryEmbedding(text_cfg)
            self.language_model.layers = torch.nn.ModuleList(
                [Gemma4TextDecoderLayer(text_cfg, layer_idx=layer_idx)]
            )

    gen = torch.Generator(device=device).manual_seed(4700 + int(is_full))
    ref_box = _LayerContainer(cfg).to(device=device, dtype=torch.bfloat16)
    from invariant_kernel.integrations.transformers.gemma4.invariant_rope import (
        _restore_text_rotary_fp32_buffers,
    )
    _restore_text_rotary_fp32_buffers(ref_box.language_model.rotary_emb)
    with torch.no_grad():
        for name, p in ref_box.named_parameters():
            if "norm" in name or "scale" in name:
                p.uniform_(0.7, 1.3, generator=gen)
            else:
                p.normal_(0.0, 0.02, generator=gen)
        ref_box.language_model.layers[0].layer_scalar.fill_(0.71875)
    cand_box = copy.deepcopy(ref_box)

    def _install_base(box: torch.nn.Module) -> None:
        apply_gemma4_attention_backend(box, "triton_gqa")
        operator_graph.install_gemma4_training_operator_graph(box)
        install_gemma4_invariant_routers(box, strict=True)
        install_gemma4_invariant_rms_norms(box, strict=True)
        install_gemma4_invariant_output_projections(box, strict=True)
        install_gemma4_invariant_split_qkv_projections(box, strict=False)
        install_gemma4_controlled_dense_mlp(box)
        install_gemma4_invariant_rope(box, strict=False)
        install_gemma4_invariant_experts(box, strict=True)
        install_gemma4_rms_norm_backward(box)
        install_gemma4_fused_mlp_activation(box)
        install_gemma4_direct_rope(box, strict=False)

    try:
        _install_base(ref_box)
        _install_base(cand_box)
        fused_attention_glue.install_gemma4_fused_attention_glue(cand_box)

        ref_layer = ref_box.language_model.layers[0]
        cand_layer = cand_box.language_model.layers[0]
        assert cand_layer.self_attn.head_dim == (512 if is_full else 256)
        assert (cand_layer.self_attn.v_proj is None) is is_full
        # Force unfused post_attn/moe_tail on ref_layer via a no-op forward hook on post_attention_layernorm & post_feedforward_layernorm_1.
        h1 = ref_layer.post_attention_layernorm.register_forward_pre_hook(lambda _m, _a: None)
        h2 = ref_layer.post_feedforward_layernorm_1.register_forward_pre_hook(lambda _m, _a: None)
        try:
            batch, seq_len = 2, 193
            dim = 512 if is_full else 256
            x = torch.randn((batch, seq_len, 2816), device=device, generator=gen, dtype=torch.bfloat16)
            cos = torch.randn((1, seq_len, dim), device=device, generator=gen, dtype=torch.bfloat16)
            sin = torch.randn((1, seq_len, dim), device=device, generator=gen, dtype=torch.bfloat16)
            go = (torch.randn_like(x) / (batch * seq_len) ** 0.5).bfloat16()

            assert fused_attention_glue._can_use_fused_attention(cand_layer.self_attn, x, (cos, sin), None, {})
            assert operator_graph._can_use_fused_post_attn_region(cand_layer, x, x)
            assert operator_graph._can_use_fused_moe_tail(cand_layer, x, x, x)
            assert not operator_graph._can_use_fused_post_attn_region(ref_layer, x, x)
            assert not operator_graph._can_use_fused_moe_tail(ref_layer, x, x, x)

            xr = x.clone().requires_grad_(True)
            yr = checkpoint(
                lambda inp: ref_layer(inp, position_embeddings=(cos, sin), shared_kv_states={}),
                xr,
                use_reentrant=False,
            )
            ref_params = list(ref_layer.named_parameters())
            ref_grads = torch.autograd.grad(yr, [xr, *(p for _, p in ref_params)], go)

            xc = x.clone().requires_grad_(True)
            yc = checkpoint(
                lambda inp: cand_layer(inp, position_embeddings=(cos, sin), shared_kv_states={}),
                xc,
                use_reentrant=False,
            )
            cand_params = list(cand_layer.named_parameters())
            cand_grads = torch.autograd.grad(yc, [xc, *(p for _, p in cand_params)], go)

            assert_zero_ulp(yc.detach(), yr.detach(), label=f"decoder_layer({layer_kind}) fwd")
            # Full 15-op layer includes inherited BF16 scatter_add router + MoE backward noise (~0.5-1% rel_l2).
            _assert_gate2(cand_grads[0], ref_grads[0], f"decoder_layer({layer_kind}) dx", rel_l2_tol=1.5e-2, min_cos=0.9999)
            for (pname, _), cg, rg in zip(cand_params, cand_grads[1:], ref_grads[1:], strict=True):
                _assert_gate2(cg, rg, f"decoder_layer({layer_kind}) grad[{pname}]", rel_l2_tol=1.5e-2, min_cos=0.9999)
        finally:
            h1.remove()
            h2.remove()
    finally:
        modeling_gemma4.apply_rotary_pos_emb = saved_rope_fn
        direct_rope._DIRECT_ROPE_SELECTED = saved_direct_selected
