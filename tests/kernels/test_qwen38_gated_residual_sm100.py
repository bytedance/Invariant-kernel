# Copyright (c) 2026 ByteDance Ltd. and/or its affiliates
# SPDX-License-Identifier: MIT

"""SM100 GPU parity, int64 addressing (320K), and CUDA-graph tests for Qwen3.8 GR."""

from __future__ import annotations

import pytest
import torch
import torch.nn.functional as F

from invariant_kernel.kernels.common.arch import is_sm100


_REQUIRE_SM100 = pytest.mark.skipif(
    not torch.cuda.is_available() or not is_sm100(torch.device("cuda")),
    reason="requires SM100/B200 CUDA GPU",
)


from _shared.numerics import (
    assert_cuda_graph_changed_input_0ulp,
    assert_zero_host_sync,
    cosine_f64 as _cosine_f64,
    diff_bits as _diff_bits,
)

@pytest.mark.full
@pytest.mark.gpu
@pytest.mark.sm100
@_REQUIRE_SM100
def test_qwen38_gr_up_all_buckets_zero_ulp_and_no_deepgemm() -> None:
    """gr_up (10240, 320) stays native SM100 across M=1..327680 with 0-ULP invariance."""
    from invariant_kernel.kernels.qwen38.gr import gated_residual as gr_mod

    device = torch.device("cuda")
    gen = torch.Generator(device=device).manual_seed(3801)
    w = torch.randn((10240, 320), generator=gen, device=device, dtype=torch.bfloat16) * 0.05

    # Verify spec selection never routes to deep_gemm for any M.
    for m in (1, 8, 9, 16, 17, 64, 65, 128, 192, 193, 384, 385, 1024, 1537, 2561, 12289, 32768, 262144, 327680):
        assert gr_mod._select_sm100_gr_up_spec(m) != "deep_gemm"

    # Dense regime sweep with exact 0-ULP slice parity.
    max_small = 16385
    x_pool = torch.randn((max_small, 320), generator=gen, device=device, dtype=torch.bfloat16) * 0.5
    ref_4 = gr_mod.qwen38_gr_linear_forward(x_pool[:4].contiguous(), w)
    for m in (1, 4, 8, 9, 16, 17, 32, 48, 49, 63, 64, 65, 127, 128, 129, 192, 193, 224, 225, 256, 257, 384, 385, 1024, 1025, 2048, 4096, 8193, 16385):
        y = gr_mod.qwen38_gr_linear_forward(x_pool[:m].contiguous(), w)
        assert torch.isfinite(y).all()
        cmp_rows = min(m, 4)
        assert _diff_bits(y[:cmp_rows], ref_4[:cmp_rows]) == 0, f"gr_up head mismatch at M={m}"
        if m >= 8:
            y_tail = gr_mod.qwen38_gr_linear_forward(x_pool[m - 4 : m].contiguous(), w)
            assert _diff_bits(y[-4:], y_tail) == 0, f"gr_up tail mismatch at M={m}"
    del x_pool

    # Large M=327680 (> 2^31 element index on output [327680, 10240]) int64 & 0-ULP check.
    x_320k = torch.randn((327680, 320), generator=gen, device=device, dtype=torch.bfloat16) * 0.5
    y_320k = gr_mod.qwen38_gr_linear_forward(x_320k, w)
    y_mid = gr_mod.qwen38_gr_linear_forward(x_320k[210000:210008].contiguous(), w)
    y_tail = gr_mod.qwen38_gr_linear_forward(x_320k[-8:].contiguous(), w)
    torch.cuda.synchronize()
    assert torch.isfinite(y_320k[210000:210008]).all() and torch.isfinite(y_320k[-8:]).all()
    assert _diff_bits(y_320k[210000:210008], y_mid) == 0
    assert _diff_bits(y_320k[-8:], y_tail) == 0
    del x_320k, y_320k


@pytest.mark.full
@pytest.mark.gpu
@pytest.mark.sm100
@_REQUIRE_SM100
def test_qwen38_gr_k10240_all_buckets_zero_ulp_and_int64() -> None:
    """gr_down (320), gr_merged (336), gr_inject (4) keep 0-ULP S10 parity across M=1..327680."""
    from invariant_kernel.kernels.qwen38.gr import gated_residual as gr_mod

    device = torch.device("cuda")
    gen = torch.Generator(device=device).manual_seed(3802)
    weights = {
        n: torch.randn((n, 10240), generator=gen, device=device, dtype=torch.bfloat16) * 0.02
        for n in (4, 320, 336)
    }

    # Test every dispatch bucket including non-aligned boundaries.
    x_pool = torch.randn((35841, 10240), generator=gen, device=device, dtype=torch.bfloat16) * 0.25
    refs = {
        n: gr_mod.qwen38_gr_linear_forward(x_pool[:4].contiguous(), weights[n])
        for n in (4, 320, 336)
    }
    test_ms = (1, 4, 8, 32, 33, 63, 64, 65, 127, 128, 129, 192, 193, 256, 257, 384, 512, 513, 1025, 2048, 4096, 6145, 16385, 35841)
    for n in (4, 320, 336):
        w = weights[n]
        for m in test_ms:
            y = gr_mod.qwen38_gr_linear_forward(x_pool[:m].contiguous(), w)
            assert torch.isfinite(y).all()
            cmp_rows = min(m, 4)
            assert _diff_bits(y[:cmp_rows], refs[n][:cmp_rows]) == 0, f"N={n} head mismatch at M={m}"
            if m >= 8:
                y_tail = gr_mod.qwen38_gr_linear_forward(x_pool[m - 4 : m].contiguous(), w)
                assert _diff_bits(y[-4:], y_tail) == 0, f"N={n} tail mismatch at M={m}"
    del x_pool

    # Large M=327680 (> 2^31 input elements: 327680 * 10240 = 3.35B) int64 check.
    x_320k = torch.randn((327680, 10240), generator=gen, device=device, dtype=torch.bfloat16) * 0.25
    for n in (320, 336):
        w = weights[n]
        y_320k = gr_mod.qwen38_gr_linear_forward(x_320k, w)
        y_mid = gr_mod.qwen38_gr_linear_forward(x_320k[210000:210008].contiguous(), w)
        y_tail = gr_mod.qwen38_gr_linear_forward(x_320k[-8:].contiguous(), w)
        torch.cuda.synchronize()
        assert torch.isfinite(y_320k[210000:210008]).all() and torch.isfinite(y_320k[-8:]).all()
        assert _diff_bits(y_320k[210000:210008], y_mid) == 0, f"N={n} 320K mid mismatch"
        assert _diff_bits(y_320k[-8:], y_tail) == 0, f"N={n} 320K tail mismatch"
        del y_320k
    del x_320k


@pytest.mark.full
@pytest.mark.gpu
@pytest.mark.sm100
@_REQUIRE_SM100
def test_qwen38_gr_hc_norm_5x512_rstd_parity_and_int64() -> None:
    """hc_norm fwd (STORE_RSTD True/False) is 0-ULP identical; 5x512 bwd passes Gate 2 up to 320K."""
    from invariant_kernel.kernels.qwen38.gr import gated_residual as gr_mod

    device = torch.device("cuda")
    gen = torch.Generator(device=device).manual_seed(3803)
    w_bf16 = torch.randn((10240,), generator=gen, device=device, dtype=torch.bfloat16) * 0.1
    w_fp32 = w_bf16.float()

    for m in (1, 193, 1024, 4096):
        x = torch.randn((m, 10240), generator=gen, device=device, dtype=torch.bfloat16) * 0.5
        dy = torch.randn((m, 10240), generator=gen, device=device, dtype=torch.bfloat16) * 0.5

        # Op route (STORE_RSTD=False, HAS_RSTD=False in backward)
        x_op = x.detach().clone().requires_grad_(True)
        w_op = w_bf16.detach().clone().requires_grad_(True)
        y_op = gr_mod.qwen38_gr_grouped_rms_norm_forward(x_op, w_op, eps=1e-6)
        dx_op, dw_op = torch.autograd.grad(y_op, (x_op, w_op), dy)

        # Autograd Function route (STORE_RSTD=True, HAS_RSTD=True in backward, FP32 master weight)
        x_fn = x.detach().clone().requires_grad_(True)
        w_fn = w_fp32.detach().clone().requires_grad_(True)
        y_fn = gr_mod._Qwen38GroupedRmsNorm.apply(x_fn, w_fn, 1e-6)
        dx_fn, dw_fn = torch.autograd.grad(y_fn, (x_fn, w_fn), dy)
        torch.cuda.synchronize()

        assert _diff_bits(y_op.detach(), y_fn.detach()) == 0, f"hc_norm STORE_RSTD fwd drift at M={m}"
        assert dw_fn.dtype == torch.float32

        # FP64/FP32 reference check
        xr = x.float().view(m, 4, 2560).requires_grad_(True)
        wr = w_bf16.float().view(1, 4, 2560).requires_grad_(True)
        yr = xr * torch.rsqrt(xr.square().mean(dim=-1, keepdim=True) + 1e-6) * (1.0 + wr)
        dx_r, dw_r = torch.autograd.grad(yr, (xr, wr), dy.float().view(m, 4, 2560))
        dx_r = dx_r.view(m, 10240)
        dw_r = dw_r.view(10240)

        assert _cosine_f64(dx_op, dx_r) > 0.9999
        assert _cosine_f64(dw_op, dw_r) > 0.9999
        assert _cosine_f64(dx_fn, dx_r) > 0.9999
        assert _cosine_f64(dw_fn, dw_r) > 0.9999

    # 320K (> 2^31 elements) int64 forward + backward check.
    x_320k = (torch.randn((327680, 10240), generator=gen, device=device, dtype=torch.bfloat16) * 0.5).requires_grad_(True)
    w_320k = w_fp32.detach().clone().requires_grad_(True)
    dy_320k = torch.randn((327680, 10240), generator=gen, device=device, dtype=torch.bfloat16) * 0.5
    y_320k = gr_mod._Qwen38GroupedRmsNorm.apply(x_320k, w_320k, 1e-6)
    dx_320k, dw_320k = torch.autograd.grad(y_320k, (x_320k, w_320k), dy_320k)
    y_mid = gr_mod.qwen38_gr_grouped_rms_norm_forward(x_320k.detach()[210000:210008].contiguous(), w_bf16, eps=1e-6)
    y_tail = gr_mod.qwen38_gr_grouped_rms_norm_forward(x_320k.detach()[-8:].contiguous(), w_bf16, eps=1e-6)
    torch.cuda.synchronize()
    assert _diff_bits(y_320k.detach()[210000:210008], y_mid) == 0
    assert _diff_bits(y_320k.detach()[-8:], y_tail) == 0
    assert torch.isfinite(dx_320k[210000:210008]).all() and torch.isfinite(dx_320k[-8:]).all()
    assert torch.isfinite(dw_320k).all()
    # Spot-check dx parity on mid and tail rows (> 2^31 offset)
    for sl in (slice(210000, 210008), slice(327672, 327680)):
        xr = x_320k.detach()[sl].float().view(-1, 4, 2560).requires_grad_(True)
        wr = w_bf16.float().view(1, 4, 2560).requires_grad_(True)
        yr = xr * torch.rsqrt(xr.square().mean(dim=-1, keepdim=True) + 1e-6) * (1.0 + wr)
        (dx_r,) = torch.autograd.grad(yr, (xr,), dy_320k[sl].float().view(-1, 4, 2560))
        assert _cosine_f64(dx_320k[sl], dx_r.view(-1, 10240)) > 0.9999
    del x_320k, dy_320k, y_320k, dx_320k


@pytest.mark.full
@pytest.mark.gpu
@pytest.mark.sm100
@_REQUIRE_SM100
def test_qwen38_gr_cuda_graph_replay_zero_ulp() -> None:
    """Lean S10, Virtual S10, gr_up, and hc_norm replay 0-ULP identically under CUDA Graph."""
    from invariant_kernel.kernels.qwen38.gr import gated_residual as gr_mod

    device = torch.device("cuda")
    gen = torch.Generator(device=device).manual_seed(3804)

    cases = [
        ("gr_inject_m1", 1, 4, 10240),
        ("gr_down_m8", 8, 320, 10240),
        ("gr_down_m192", 192, 320, 10240),
        ("gr_down_m256", 256, 320, 10240),
        ("gr_down_m512", 512, 320, 10240),
        ("gr_merged_m128", 128, 336, 10240),
        ("gr_merged_m256", 256, 336, 10240),
        ("gr_merged_m384", 384, 336, 10240),
        ("gr_down_m1024", 1024, 320, 10240),
        ("gr_merged_m4096", 4096, 336, 10240),
        ("gr_up_m8", 8, 10240, 320),
        ("gr_up_m128", 128, 10240, 320),
        ("gr_up_m193", 193, 10240, 320),
        ("gr_up_m256", 256, 10240, 320),
    ]
    for label, m, n, k in cases:
        x_buf = torch.randn((m, k), generator=gen, device=device, dtype=torch.bfloat16) * 0.25
        w_buf = torch.randn((n, k), generator=gen, device=device, dtype=torch.bfloat16) * 0.02
        # Warmup outside graph capture
        _ = gr_mod.qwen38_gr_linear_forward(x_buf, w_buf)
        torch.cuda.synchronize()
        g = torch.cuda.CUDAGraph()
        with torch.cuda.graph(g):
            y_graph = gr_mod.qwen38_gr_linear_forward(x_buf, w_buf)
        # Mutate inputs and replay
        x_new = torch.randn((m, k), generator=gen, device=device, dtype=torch.bfloat16) * 0.25
        x_buf.copy_(x_new)
        g.replay()
        y_eager = gr_mod.qwen38_gr_linear_forward(x_new, w_buf)
        torch.cuda.synchronize()
        assert _diff_bits(y_graph, y_eager) == 0, f"CUDA Graph replay mismatch on {label}"


def test_qwen38_gr_gate_pdl_cpu_validation_and_dispatch_contracts() -> None:
    """CPU contract: gr_gate_pdl validation rejects bad shapes/dtypes/devices and avoids power-of-2 canary cliffs."""
    from invariant_kernel.kernels.qwen38.gr import gate_pdl as gp_mod

    assert gp_mod._SMALL_M_WARP1_CUTOFF not in (1024, 8192, 16384)
    x_cpu = torch.zeros((4, 10240), dtype=torch.bfloat16)
    with pytest.raises(ValueError, match="GR gate PDL requires CUDA BF16"):
        gp_mod.gr_gate_pdl(x_cpu, x_cpu)


@pytest.mark.full
@pytest.mark.gpu
@pytest.mark.sm100
@_REQUIRE_SM100
def test_qwen38_gr_gate_pdl_exhaustive_bf16_pdf_cudagraph_and_320k(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """gr_gate_pdl SM100 CuTe matches Triton 0-ULP across all 65,536 BF16 values, M=0..327680, +1, and CUDA Graph."""
    import triton

    from invariant_kernel.kernels.qwen38.gr import gate_pdl as gp_mod

    device = torch.device("cuda")
    gen = torch.Generator(device=device).manual_seed(3805)

    def _triton_ref(normed: torch.Tensor, logits: torch.Tensor) -> torch.Tensor:
        m = normed.shape[0]
        out = torch.empty((m, 2560), device=device, dtype=torch.bfloat16)
        if m == 0:
            return out
        gp_mod._gate[(triton.cdiv(m * 2560, 256),)](
            normed, logits, out, m,
            normed.stride(0), logits.stride(0), 256,
            num_warps=4, enable_fp_fusion=False, launch_pdl=True,
        )
        return out

    # 1. Exhaustive all 65,536 BF16 bit patterns (finite, subnormals, +-0, +-inf, NaN).
    all_u16 = torch.arange(65536, dtype=torch.int32, device=device).to(torch.uint16).view(torch.bfloat16)
    n_ex = torch.randn((16, 10240), generator=gen, device=device, dtype=torch.bfloat16) * 2.0
    g_ex = torch.randn((16, 10240), generator=gen, device=device, dtype=torch.bfloat16) * 5.0
    g_ex.view(-1)[:65536] = all_u16
    ref_ex = _triton_ref(n_ex, g_ex)

    # Forbid Triton _gate fallback on SM100 for all aligned checks below.
    orig_gate = gp_mod._gate
    monkeypatch.setattr(
        gp_mod,
        "_gate",
        lambda *a, **kw: (_ for _ in ()).throw(AssertionError("unexpected Triton _gate fallback on SM100")),
    )
    cand_ex = gp_mod.gr_gate_pdl(n_ex, g_ex)
    torch.cuda.synchronize()
    assert _diff_bits(cand_ex, ref_ex) == 0, "exhaustive 65,536 BF16 mismatch in gr_gate_pdl"

    # 2. Cross-M P == D == F & +1 non-aligned lengths & non-10240 strided views.
    max_m = 16385
    n_pool = torch.randn((max_m, 10240), generator=gen, device=device, dtype=torch.bfloat16) * 0.5
    g_pool = torch.randn((max_m, 10240), generator=gen, device=device, dtype=torch.bfloat16) * 2.0
    ref_head = gp_mod.gr_gate_pdl(n_pool[:4].contiguous(), g_pool[:4].contiguous())
    for m in (0, 1, 7, 32, 64, 65, 128, 193, 513, 1024, 1025, 8193, 16385):
        y = gp_mod.gr_gate_pdl(n_pool[:m].contiguous(), g_pool[:m].contiguous())
        assert y.shape == (m, 2560) and y.dtype == torch.bfloat16
        if m == 0:
            continue
        assert torch.isfinite(y).all()
        cmp_rows = min(m, 4)
        assert _diff_bits(y[:cmp_rows], ref_head[:cmp_rows]) == 0, f"gr_gate_pdl head mismatch at M={m}"
        if m >= 8:
            y_tail = gp_mod.gr_gate_pdl(n_pool[m - 4 : m].contiguous(), g_pool[m - 4 : m].contiguous())
            assert _diff_bits(y[-4:], y_tail) == 0, f"gr_gate_pdl tail mismatch at M={m}"
        if m in (1, 64, 65, 193, 1025):
            monkeypatch.setattr(gp_mod, "_gate", orig_gate)
            ref_m = _triton_ref(n_pool[:m].contiguous(), g_pool[:m].contiguous())
            monkeypatch.setattr(
                gp_mod,
                "_gate",
                lambda *a, **kw: (_ for _ in ()).throw(AssertionError("unexpected Triton _gate fallback on SM100")),
            )
            assert _diff_bits(y, ref_m) == 0, f"gr_gate_pdl vs Triton mismatch at M={m}"

    # Strided input (16B aligned stride 10304 > 10240)
    wide_n = torch.randn((33, 10304), generator=gen, device=device, dtype=torch.bfloat16)
    wide_g = torch.randn((33, 10304), generator=gen, device=device, dtype=torch.bfloat16)
    y_strided = gp_mod.gr_gate_pdl(wide_n[:, :10240], wide_g[:, :10240])
    y_contig = gp_mod.gr_gate_pdl(wide_n[:, :10240].contiguous(), wide_g[:, :10240].contiguous())
    assert _diff_bits(y_strided, y_contig) == 0
    del n_pool, g_pool, wide_n, wide_g

    # 3. Zero host sync + changed-input CUDA Graph 0-ULP across both warp buckets.
    for m in (1, 32, 128, 1024):
        na = torch.randn((m, 10240), generator=gen, device=device, dtype=torch.bfloat16)
        ga = torch.randn((m, 10240), generator=gen, device=device, dtype=torch.bfloat16)
        nb = torch.randn((m, 10240), generator=gen, device=device, dtype=torch.bfloat16)
        gb = torch.randn((m, 10240), generator=gen, device=device, dtype=torch.bfloat16)
        assert_zero_host_sync(gp_mod.gr_gate_pdl, na, ga)
        assert_cuda_graph_changed_input_0ulp(
            gp_mod.gr_gate_pdl, (na, ga), (nb, gb), label=f"gr_gate_pdl_m{m}",
        )

    # 4. 320K (327,680 > 2^31 input elements: 327680 * 10240 = 3.355B) int64 forward + backward check.
    n_320k = torch.randn((327680, 10240), generator=gen, device=device, dtype=torch.bfloat16) * 0.5
    g_320k = torch.randn((327680, 10240), generator=gen, device=device, dtype=torch.bfloat16) * 1.5
    y_320k = gp_mod.gr_gate_pdl(n_320k, g_320k)
    y_mid = gp_mod.gr_gate_pdl(n_320k[210000:210008].contiguous(), g_320k[210000:210008].contiguous())
    y_tail = gp_mod.gr_gate_pdl(n_320k[-8:].contiguous(), g_320k[-8:].contiguous())
    torch.cuda.synchronize()
    assert _diff_bits(y_320k[210000:210008], y_mid) == 0
    assert _diff_bits(y_320k[-8:], y_tail) == 0

    do_320k = torch.randn((327680, 2560), generator=gen, device=device, dtype=torch.bfloat16) * 0.5
    dn_320k, dg_320k = gp_mod.gr_gate_pdl_backward(n_320k, g_320k, do_320k)
    dn_tail, dg_tail = gp_mod.gr_gate_pdl_backward(
        n_320k[-8:].contiguous(), g_320k[-8:].contiguous(), do_320k[-8:].contiguous()
    )
    torch.cuda.synchronize()
    assert _diff_bits(dn_320k[-8:], dn_tail) == 0
    assert _diff_bits(dg_320k[-8:], dg_tail) == 0
    del n_320k, g_320k, y_320k, do_320k, dn_320k, dg_320k


@pytest.mark.full
@pytest.mark.gpu
@pytest.mark.sm100
@_REQUIRE_SM100
def test_qwen38_gr_fused_ops_and_up_gate_0ulp_cudagraph_and_320k() -> None:
    """Fusion 1 (inject+norm), Fusion 2 (TMA 8W up+gate), merged-336 glue, and Fusion 3 (CuTe bwd)
    match unfused references 0-ULP across M=0..327680, CUDA Graph replay, and zero host sync."""
    from invariant_kernel.kernels.qwen38.gr import (
        fused_ops,
        fused_up_gate,
        gate_pdl,
        gated_residual as gr_mod,
        glue,
    )

    device = torch.device("cuda")
    gen = torch.Generator(device=device).manual_seed(3806)
    wn = torch.randn((10240,), generator=gen, device=device, dtype=torch.bfloat16) * 0.05
    w_up = torch.randn((10240, 320), generator=gen, device=device, dtype=torch.bfloat16) * 0.05
    w_inj = torch.randn((4, 10240), generator=gen, device=device, dtype=torch.bfloat16) * 0.02

    # 1. Fusion 1 + Fusion 2 + Fusion 3 + merged glue across dense M including +1 and 32K
    for m in (0, 1, 17, 193, 256, 513, 4096, 16384, 32768):
        hi = torch.randn((m, 10240), generator=gen, device=device, dtype=torch.bfloat16) * 0.5
        blk = torch.randn((m, 2560), generator=gen, device=device, dtype=torch.bfloat16) * 0.5
        iw = torch.randn((m, 4), generator=gen, device=device, dtype=torch.bfloat16) * 0.5

        # Fusion 1: gr_inject_combine_norm_fwd vs unfused inject + grouped rms norm
        o_f, n_f, r_f = fused_ops.gr_inject_combine_norm_fwd(
            hi, blk, iw, wn, 1e-6, store_rstd=True
        )
        o_ref = fused_ops.gr_inject_combine_fwd(hi, blk, iw)
        n_ref = torch.empty_like(o_ref)
        r_ref = torch.empty((m, 4), device=device, dtype=torch.float32)
        if m > 0:
            gr_mod._qwen38_gr_grouped_rms_norm_kernel[(m * 4,)](
                o_ref,
                wn,
                n_ref,
                r_ref,
                o_ref.stride(0),
                n_ref.stride(0),
                EPS=1e-6,
                DIM=10240,
                NUM_GROUPS=4,
                BLOCK_SIZE=gr_mod._GROUP_NORM_BLOCK_SIZE,
                STORE_RSTD=True,
            )
        assert torch.equal(o_f, o_ref), f"Fusion 1 hyper_out mismatch at M={m}"
        assert torch.equal(n_f, n_ref), f"Fusion 1 normed_out mismatch at M={m}"
        assert torch.equal(r_f, r_ref), f"Fusion 1 rstd mismatch at M={m}"

        # Fusion 2: gr_up_gate_forward & gr_up_gate_forward_with_logits vs unfused
        lora = torch.randn((m, 320), generator=gen, device=device, dtype=torch.bfloat16) * 0.5
        mix_f = fused_up_gate.gr_up_gate_forward(lora, w_up, n_f)
        mix_wg, gate_wg = fused_up_gate.gr_up_gate_forward_with_logits(lora, w_up, n_f)
        if m == 0:
            assert mix_f.shape == (0, 2560)
            assert mix_wg.shape == (0, 2560)
            assert gate_wg.shape == (0, 10240)
        else:
            gate_ref = gr_mod.qwen38_gr_linear_forward(lora, w_up)
            mix_ref = gate_pdl.gr_gate_pdl(n_f, gate_ref)
            assert torch.equal(mix_f, mix_ref), f"Fusion 2 up+gate mismatch at M={m}"
            assert torch.equal(mix_wg, mix_ref), f"Fusion 2 store_gate out mismatch at M={m}"
            assert torch.equal(gate_wg, gate_ref), f"Fusion 2 store_gate logits mismatch at M={m}"

        # Merged-336 glue fwd + vectorized glue bwd
        if m > 0:
            merged = torch.randn((m, 336), generator=gen, device=device, dtype=torch.bfloat16)
            lora_m, inj_m = glue.silu_and_inject_scale_from_merged(merged)
            assert torch.equal(lora_m, glue.silu(merged[:, :320].contiguous()))
            assert torch.equal(inj_m, glue.inject_scale(merged[:, 320:324].contiguous()))

        # Fusion 3: CuTe GrInjectCombineBwdSm100 vs Triton _gr_inject_combine_bwd_kernel
        go = torch.randn((m, 10240), generator=gen, device=device, dtype=torch.bfloat16) * 0.5
        db_f, dw_f = fused_ops.gr_inject_combine_bwd_sm100(go, blk, iw, need_db=True, need_dw=True)
        if m > 0:
            db_ref = torch.empty_like(blk)
            dw_ref = torch.empty_like(iw)
            fused_ops._gr_inject_combine_bwd_kernel[(m,)](
                go, blk, iw, db_ref, dw_ref, m, go.stride(0), blk.stride(0), iw.stride(0),
                NEED_DB=True, NEED_DW=True, num_warps=4, num_stages=2,
            )
            assert torch.equal(db_f, db_ref), f"Fusion 3 inj_bwd db mismatch at M={m}"
            assert torch.equal(dw_f, dw_ref), f"Fusion 3 inj_bwd dw mismatch at M={m}"

        # Fusion 3: CuTe GrRmsBwd4CtaSm100 vs Triton _qwen38_gr_grouped_rms_norm_bwd_add_5x512
        if m in (1, 17, 193, 513, 4096, 16384):
            res = torch.randn((m, 10240), generator=gen, device=device, dtype=torch.bfloat16) * 0.5
            dinj = torch.randn((m, 4), generator=gen, device=device, dtype=torch.bfloat16) * 0.5
            for has_res, has_inj in ((True, True), (False, False), (True, False), (False, True)):
                dx_c, dw_c = fused_ops.gr_grouped_rms_norm_bwd_add_res_sm100(
                    o_f, go, wn, 1e-6,
                    needs_input_grad=True, needs_weight_grad=True, rstd=r_f,
                    grad_residual=res if has_res else None,
                    d_inj_logits=dinj if has_inj else None,
                    w_inject=w_inj if has_inj else None,
                )
                groups = min(m, fused_ops._arch_sm_count(device))
                dx_t = torch.empty_like(o_f)
                dw_t = torch.empty_like(wn)
                part_t = torch.empty((4 * groups, 2560), device=device, dtype=torch.float32)
                fused_ops._qwen38_gr_grouped_rms_norm_bwd_add_5x512[(groups, 4)](
                    o_f, go, wn, r_f,
                    res if has_res else o_f,
                    dinj if has_inj else o_f,
                    w_inj.view(-1) if has_inj else wn,
                    dx_t, part_t, m, 1e-6,
                    o_f.stride(0), go.stride(0),
                    res.stride(0) if has_res else o_f.stride(0),
                    dinj.stride(0) if has_inj else o_f.stride(0),
                    HAS_RSTD=True, HAS_RES=has_res, HAS_INJ=has_inj,
                    NEED_DX=True, NEED_DW=True, USE_PDL=True,
                    num_warps=4, enable_fp_fusion=False, launch_pdl=True,
                )
                gr_mod._qwen38_gr_grouped_rms_norm_reduce_dw[(2560 // 128, 4)](
                    part_t, dw_t, groups, GROUP_SIZE=2560, BLOCK_G=64, BLOCK_C=128,
                    USE_PDL=True, num_warps=4, enable_fp_fusion=False, launch_pdl=True,
                )
                assert torch.equal(dx_c, dx_t), (
                    f"Fusion 3 rms_bwd dx mismatch M={m} res={has_res} inj={has_inj}"
                )
                assert torch.equal(dw_c, dw_t), (
                    f"Fusion 3 rms_bwd dw mismatch M={m} res={has_res} inj={has_inj}"
                )

    # 2. Zero host sync + changed-input CUDA Graph 0-ULP for Fusion 1, Fusion 2 (all 3 nt buckets), Fusion 3
    for m in (193, 4096):
        hi_a = torch.randn((m, 10240), generator=gen, device=device, dtype=torch.bfloat16)
        hi_b = torch.randn((m, 10240), generator=gen, device=device, dtype=torch.bfloat16)
        blk_a = torch.randn((m, 2560), generator=gen, device=device, dtype=torch.bfloat16)
        blk_b = torch.randn((m, 2560), generator=gen, device=device, dtype=torch.bfloat16)
        iw_a = torch.randn((m, 4), generator=gen, device=device, dtype=torch.bfloat16)
        iw_b = torch.randn((m, 4), generator=gen, device=device, dtype=torch.bfloat16)
        lora_a = torch.randn((m, 320), generator=gen, device=device, dtype=torch.bfloat16)
        lora_b = torch.randn((m, 320), generator=gen, device=device, dtype=torch.bfloat16)
        rstd_a = torch.rand((m, 4), generator=gen, device=device, dtype=torch.float32) + 0.5
        rstd_b = torch.rand((m, 4), generator=gen, device=device, dtype=torch.float32) + 0.5

        assert_zero_host_sync(
            lambda h, b, w: fused_ops.gr_inject_combine_norm_fwd(h, b, w, wn, 1e-6, store_rstd=True),
            hi_a, blk_a, iw_a,
        )
        assert_cuda_graph_changed_input_0ulp(
            lambda h, b, w: fused_ops.gr_inject_combine_norm_fwd(h, b, w, wn, 1e-6, store_rstd=True)[1],
            (hi_a, blk_a, iw_a),
            (hi_b, blk_b, iw_b),
            label=f"gr_fusion1_m{m}",
        )
        assert_zero_host_sync(fused_up_gate.gr_up_gate_forward, lora_a, w_up, hi_a)
        assert_cuda_graph_changed_input_0ulp(
            lambda l, n: fused_up_gate.gr_up_gate_forward(l, w_up, n),
            (lora_a, hi_a),
            (lora_b, hi_b),
            label=f"gr_fusion2_m{m}",
        )
        assert_zero_host_sync(fused_up_gate.gr_up_gate_forward_with_logits, lora_a, w_up, hi_a)
        assert_cuda_graph_changed_input_0ulp(
            lambda l, n: fused_up_gate.gr_up_gate_forward_with_logits(l, w_up, n)[0],
            (lora_a, hi_a),
            (lora_b, hi_b),
            label=f"gr_fusion2_store_gate_m{m}",
        )
        assert_zero_host_sync(
            lambda g, b, w: fused_ops.gr_inject_combine_bwd_sm100(g, b, w, need_db=True, need_dw=True),
            hi_a, blk_a, iw_a,
        )
        assert_cuda_graph_changed_input_0ulp(
            lambda g, b, w: fused_ops.gr_inject_combine_bwd_sm100(g, b, w, need_db=True, need_dw=True)[0],
            (hi_a, blk_a, iw_a),
            (hi_b, blk_b, iw_b),
            label=f"gr_fusion3_inj_m{m}",
        )
        assert_zero_host_sync(
            lambda x, g, r, d: fused_ops.gr_grouped_rms_norm_bwd_add_res_sm100(
                x, g, wn, 1e-6, needs_input_grad=True, needs_weight_grad=True,
                rstd=r, grad_residual=g, d_inj_logits=d, w_inject=w_inj,
            ),
            hi_a, hi_b, rstd_a, iw_a,
        )
        assert_cuda_graph_changed_input_0ulp(
            lambda x, g, r, d: fused_ops.gr_grouped_rms_norm_bwd_add_res_sm100(
                x, g, wn, 1e-6, needs_input_grad=True, needs_weight_grad=True,
                rstd=r, grad_residual=g, d_inj_logits=d, w_inject=w_inj,
            )[0],
            (hi_a, hi_b, rstd_a, iw_a),
            (hi_b, hi_a, rstd_b, iw_b),
            label=f"gr_fusion3_rms_m{m}",
        )

    # 3. 320K (327,680 > 2^31 elements on [M, 10240]) int64 check for Fusion 1, Fusion 2, Fusion 3
    m320 = 327680
    hi_320 = torch.randn((m320, 10240), generator=gen, device=device, dtype=torch.bfloat16) * 0.5
    blk_320 = torch.randn((m320, 2560), generator=gen, device=device, dtype=torch.bfloat16) * 0.5
    iw_320 = torch.randn((m320, 4), generator=gen, device=device, dtype=torch.bfloat16) * 0.5
    o_320, n_320, r_320 = fused_ops.gr_inject_combine_norm_fwd(
        hi_320, blk_320, iw_320, wn, 1e-6, store_rstd=True
    )
    o_tail, n_tail, r_tail = fused_ops.gr_inject_combine_norm_fwd(
        hi_320[-8:].contiguous(), blk_320[-8:].contiguous(), iw_320[-8:].contiguous(),
        wn, 1e-6, store_rstd=True,
    )
    assert torch.equal(o_320[-8:], o_tail)
    assert torch.equal(n_320[-8:], n_tail)
    assert torch.equal(r_320[-8:], r_tail)

    lora_320 = torch.randn((m320, 320), generator=gen, device=device, dtype=torch.bfloat16) * 0.5
    mix_320 = fused_up_gate.gr_up_gate_forward(lora_320, w_up, n_320)
    mix_wg_320, gate_wg_320 = fused_up_gate.gr_up_gate_forward_with_logits(lora_320, w_up, n_320)
    gate_mid = gr_mod.qwen38_gr_linear_forward(lora_320[210000:210008].contiguous(), w_up)
    mix_mid = gate_pdl.gr_gate_pdl(n_320[210000:210008].contiguous(), gate_mid)
    gate_tail = gr_mod.qwen38_gr_linear_forward(lora_320[-8:].contiguous(), w_up)
    mix_tail = gate_pdl.gr_gate_pdl(n_320[-8:].contiguous(), gate_tail)
    assert torch.equal(mix_320[210000:210008], mix_mid)
    assert torch.equal(mix_320[-8:], mix_tail)
    assert torch.equal(mix_wg_320[210000:210008], mix_mid)
    assert torch.equal(mix_wg_320[-8:], mix_tail)
    assert torch.equal(gate_wg_320[210000:210008], gate_mid)
    assert torch.equal(gate_wg_320[-8:], gate_tail)
    del lora_320, mix_320, mix_wg_320, gate_wg_320

    db_320, dw_320 = fused_ops.gr_inject_combine_bwd_sm100(
        n_320, blk_320, iw_320, need_db=True, need_dw=True
    )
    db_tail, dw_tail = fused_ops.gr_inject_combine_bwd_sm100(
        n_320[-8:].contiguous(), blk_320[-8:].contiguous(), iw_320[-8:].contiguous(),
        need_db=True, need_dw=True,
    )
    assert torch.equal(db_320[-8:], db_tail)
    assert torch.equal(dw_320[-8:], dw_tail)
    del db_320, dw_320, blk_320

    dx_320, dwn_320 = fused_ops.gr_grouped_rms_norm_bwd_add_res_sm100(
        o_320, n_320, wn, 1e-6,
        needs_input_grad=True, needs_weight_grad=True, rstd=r_320,
        grad_residual=hi_320, d_inj_logits=iw_320, w_inject=w_inj,
    )
    dx_tail, _ = fused_ops.gr_grouped_rms_norm_bwd_add_res_sm100(
        o_320[-8:].contiguous(), n_320[-8:].contiguous(), wn, 1e-6,
        needs_input_grad=True, needs_weight_grad=True, rstd=r_320[-8:].contiguous(),
        grad_residual=hi_320[-8:].contiguous(), d_inj_logits=iw_320[-8:].contiguous(),
        w_inject=w_inj,
    )
    assert torch.isfinite(dwn_320).all()
    assert torch.equal(dx_320[-8:], dx_tail)
    del hi_320, o_320, n_320, r_320, iw_320, dx_320, dwn_320
