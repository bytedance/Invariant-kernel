# Copyright (c) 2026 ByteDance Ltd. and/or its affiliates
# SPDX-License-Identifier: MIT

"""Tests for the shared SM100 RMSNorm forward/backward module and integrations."""

from __future__ import annotations

import pytest
import torch
import triton
import triton.language as tl
from triton.language.extra import libdevice

from invariant_kernel.integrations.transformers.qwen3_5.modeling import _ZeroCenteredNorm
from invariant_kernel.kernels.common.rms_norm import (
    SM100_RMS_NORM_WIDTHS,
    can_use_int32_offsets,
    is_sm100_cute_fused_add_rms_norm_4608_eligible,
    is_sm100_cute_rms_norm_4608_eligible,
    precompile_sm100_rms_norm_4608,
    resolve_rms_norm_layout,
    sm100_fused_add_rms_norm_forward,
    sm100_rms_norm_backward,
    sm100_rms_norm_forward,
    uniform_rms_norm_row_stride,
)
from invariant_kernel.kernels.gemma4.rms_norm import (
    gemma4_26b_a4b_rms_norm_forward,
    gemma4_26b_a4b_rms_norm_math_backward,
    gemma4_26b_a4b_rms_norm_reference,
    gemma4_rms_norm_backward,
)
from invariant_kernel.kernels.qwen35.norm_rope import (
    _qwen35_div_rn_nonftz,
    qwen35_fused_add_zero_centered_rms_norm_forward,
    qwen35_gdn_gated_rms_norm_forward,
    qwen35_zero_centered_rms_norm_forward,
)


from _shared.cuda import has_sm100 as _has_sm100
from _shared.numerics import (
    assert_cuda_graph_changed_input_0ulp,
    assert_zero_host_sync,
    diff_bits as _diff_bits,
)

_REQUIRE_SM100 = pytest.mark.skipif(not _has_sm100(), reason="requires B200/SM100")


def _metrics(cand: torch.Tensor, ref: torch.Tensor) -> tuple[float, float, float]:
    c = cand.float().reshape(-1)
    r = ref.float().reshape(-1)
    diff = (c - r).abs()
    mae = float(diff.mean().item())
    rel_mae = mae / max(float(r.abs().mean().item()), 1e-8)
    cos = float(torch.nn.functional.cosine_similarity(c.unsqueeze(0), r.unsqueeze(0)).item())
    return mae, rel_mae, cos


def _pytorch_zero_centered_oracle(
    x: torch.Tensor,
    weight: torch.Tensor,
    grad_output: torch.Tensor,
    eps: float = 1e-6,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    with torch.enable_grad():
        xr = x.detach().float().requires_grad_(True)
        wr = weight.detach().float().requires_grad_(True)
        inv = torch.rsqrt(xr.square().mean(dim=-1, keepdim=True) + eps)
        yr = xr * inv * (1.0 + wr)
        dx_ref, dw_ref = torch.autograd.grad(yr, (xr, wr), grad_output.float())
    return yr, dx_ref, dw_ref


def test_zero_centered_norm_cpu_fallback_and_replay() -> None:
    torch.manual_seed(7)
    x = torch.randn((4, 256), dtype=torch.bfloat16)
    dy = torch.randn((4, 256), dtype=torch.bfloat16)
    for w_dtype in (torch.float32, torch.bfloat16):
        w = torch.randn((256,), dtype=w_dtype)
        for needs_grad in ((True, True), (True, False), (False, True), (False, False)):
            ctx = type(
                "Ctx",
                (),
                {
                    "saved_tensors": (x, w),
                    "eps": 1e-6,
                    "needs_input_grad": (*needs_grad, False),
                },
            )()
            dx, dw, deps = _ZeroCenteredNorm.backward(ctx, dy)
            dx2, dw2, _ = _ZeroCenteredNorm.backward(ctx, dy)
            assert deps is None
            if needs_grad[0]:
                assert dx is not None and dx.dtype == x.dtype
                assert torch.equal(dx, dx2)
            else:
                assert dx is None
            if needs_grad[1]:
                assert dw is not None and dw.dtype == w.dtype
                assert torch.equal(dw, dw2)
            else:
                assert dw is None

        _, ref_dx, ref_dw = _pytorch_zero_centered_oracle(x, w, dy, eps=1e-6)
        ctx = type(
            "Ctx",
            (),
            {"saved_tensors": (x, w), "eps": 1e-6, "needs_input_grad": (True, True, False)},
        )()
        dx, dw, _ = _ZeroCenteredNorm.backward(ctx, dy)
        assert torch.allclose(dx.float(), ref_dx, rtol=1e-2, atol=2e-2)
        if w_dtype == torch.float32:
            assert torch.allclose(dw.double(), ref_dw.double(), rtol=1e-4, atol=1e-4)


def test_layout_classification_and_int32_guard() -> None:
    contig = torch.empty((16, 256), dtype=torch.bfloat16)
    view, is_c, heads, ts, rs = resolve_rms_norm_layout(contig, 256)
    assert view is contig and is_c and heads == 0 and rs == 256

    base_rollout = torch.empty((8, 9216), dtype=torch.bfloat16)
    q_rollout = base_rollout.as_strided((8, 16, 256), (9216, 512, 1), 0)
    view, is_c, heads, ts, rs = resolve_rms_norm_layout(q_rollout, 256)
    assert view.data_ptr() == q_rollout.data_ptr()
    assert not is_c and heads == 16 and ts == 9216 and rs == 512

    k_rollout = base_rollout.as_strided((8, 2, 256), (9216, 256, 1), 8192)
    view, is_c, heads, ts, rs = resolve_rms_norm_layout(k_rollout, 256)
    assert view.data_ptr() == k_rollout.data_ptr()
    assert not is_c and heads == 2 and ts == 9216 and rs == 256

    base_train = torch.empty((8, 8192), dtype=torch.bfloat16)
    q_train = base_train.as_strided((8, 16, 256), (8192, 512, 1), 0)
    view, is_c, heads, ts, rs = resolve_rms_norm_layout(q_train, 256)
    assert view.data_ptr() == q_train.data_ptr()
    assert not is_c and heads == 0 and rs == 512

    k_train = base_train.as_strided((8, 2, 256), (8192, 512, 1), 0)
    view, is_c, heads, ts, rs = resolve_rms_norm_layout(k_train, 256)
    assert view.data_ptr() == k_train.data_ptr()
    assert not is_c and heads == 2 and ts == 8192 and rs == 512

    col_slice = torch.empty((8, 512), dtype=torch.bfloat16)[:, :256]
    assert uniform_rms_norm_row_stride(col_slice, 256) == 512
    view, is_c, heads, ts, rs = resolve_rms_norm_layout(col_slice, 256)
    assert view.data_ptr() == col_slice.data_ptr() and not is_c and heads == 0 and rs == 512

    transposed = torch.empty((256, 8), dtype=torch.bfloat16).t()
    assert uniform_rms_norm_row_stride(transposed, 256) is None
    view, is_c, heads, ts, rs = resolve_rms_norm_layout(transposed, 256)
    assert is_c and view.is_contiguous()

    # T=262144 and T=327680 int64 offset boundaries:
    # - q_norm_rollout T=262144: 262144 * 9216 = 2.42e9 > 2^31 - 1
    # - gemma4 q_norm_global T=327680: (327680 * 16) * 512 = 2.68e9 > 2^31 - 1
    # - qwen38 q_norm T=327680: (327680 * 24 + 16) * 256 = 2.01e9 < 2^31 - 1
    assert not can_use_int32_offsets(262144 * 16, 256, False, 16, 512, 9216)
    assert not can_use_int32_offsets(327680 * 16, 256, False, 16, 512, 9216)
    assert not can_use_int32_offsets(327680 * 16, 512, True, 0, 512, 0)
    assert can_use_int32_offsets(327680 * 24, 256, True, 0, 256, 0)
    assert can_use_int32_offsets(16384 * 16, 256, False, 16, 512, 9216)


def test_validation_contracts_cpu() -> None:
    x_cpu = torch.zeros((2, 256), dtype=torch.bfloat16)
    w_cpu = torch.zeros((256,), dtype=torch.bfloat16)
    with pytest.raises(RuntimeError):
        qwen35_zero_centered_rms_norm_forward(x_cpu, w_cpu, 1e-6)
    with pytest.raises(RuntimeError):
        gemma4_26b_a4b_rms_norm_forward(x_cpu, w_cpu, 1e-6)
    with pytest.raises(ValueError):
        gemma4_rms_norm_backward(x_cpu, x_cpu, w_cpu, 1e-6, needs_input_grad=True, needs_weight_grad=True)
    assert {128, 256, 512, 1280, 2048, 2560, 2816, 4608, 5120, 6144} <= set(SM100_RMS_NORM_WIDTHS)

    import inspect

    assert list(inspect.signature(qwen35_zero_centered_rms_norm_forward).parameters) == [
        "hidden_states",
        "weight",
        "eps",
    ]
    fwd_src = inspect.getsource(qwen35_zero_centered_rms_norm_forward)
    assert "hidden_states.ndim == 3 and hidden_states.stride(-1) == 1" in fwd_src
    assert "row_stride = x.stride(1)" in fwd_src
    assert "heads, token_stride = x.shape[1], x.stride(0)" in fwd_src


@_REQUIRE_SM100
def test_forward_self_invariance_p_d_f_zero_ulp() -> None:
    torch.manual_seed(101)
    for width in (256, 2048, 2560):
        x_full = torch.randn((16384, width), device="cuda", dtype=torch.bfloat16)
        w = torch.randn((width,), device="cuda", dtype=torch.bfloat16)
        y_full = qwen35_zero_centered_rms_norm_forward(x_full, w, 1e-6)
        for m in (1, 2, 8, 15, 16, 31, 32, 128, 1024, 2048, 2049):
            y_sub = qwen35_zero_centered_rms_norm_forward(x_full[:m], w, 1e-6)
            assert _diff_bits(y_sub, y_full[:m]) == 0, f"width={width} m={m} slice mismatch"
            if width == 256 and m in (1, 8, 128, 1024):
                # Relocate rows to verify zero row-index dependency.
                y_mid = qwen35_zero_centered_rms_norm_forward(x_full[513 : 513 + m], w, 1e-6)
                assert _diff_bits(y_mid, y_full[513 : 513 + m]) == 0

        x_262k = torch.randn((262144, width), device="cuda", dtype=torch.bfloat16)
        y_262k = qwen35_zero_centered_rms_norm_forward(x_262k, w, 1e-6)
        assert _diff_bits(qwen35_zero_centered_rms_norm_forward(x_262k[:1], w, 1e-6), y_262k[:1]) == 0
        assert _diff_bits(qwen35_zero_centered_rms_norm_forward(x_262k[131071:131079], w, 1e-6), y_262k[131071:131079]) == 0


@_REQUIRE_SM100
def test_zero_copy_3d_strided_heads_forward_and_backward_zero_ulp() -> None:
    torch.manual_seed(202)
    w = torch.randn((256,), device="cuda", dtype=torch.bfloat16)
    w_f32 = w.float()
    contig_calls: list[int] = []
    orig_contiguous = torch.Tensor.contiguous

    def _spy_contiguous(self, *args, **kwargs):
        if self.numel() > 256:
            contig_calls.append(self.numel())
        return orig_contiguous(self, *args, **kwargs)

    layouts = [
        ("q_norm_rollout", 16, 9216, 512, 0),
        ("k_norm_rollout", 2, 9216, 256, 8192),
        ("q_norm_train", 16, 8192, 512, 0),
        ("k_norm_train", 2, 8192, 512, 0),
    ]
    for name, heads, ts, rs, offset in layouts:
        for T in (1, 8, 128, 1024):
            backing = torch.randn((T, ts), device="cuda", dtype=torch.bfloat16)
            x_view = backing.as_strided((T, heads, 256), (ts, rs, 1), offset)
            x_contig = x_view.clone().contiguous()
            g_backing = torch.randn((T, ts), device="cuda", dtype=torch.bfloat16)
            g_view = g_backing.as_strided((T, heads, 256), (ts, rs, 1), offset)
            g_contig = g_view.clone().contiguous()

            contig_calls.clear()
            orig = torch.Tensor.contiguous
            torch.Tensor.contiguous = _spy_contiguous
            try:
                y_strided = qwen35_zero_centered_rms_norm_forward(x_view, w, 1e-6)
                dx_s, dw_s = sm100_rms_norm_backward(
                    x_view, g_view, w_f32, 1e-6,
                    needs_input_grad=True, needs_weight_grad=True, zero_centered=True,
                )
                dx_asym, dw_asym = sm100_rms_norm_backward(
                    x_view, g_contig, w_f32, 1e-6,
                    needs_input_grad=True, needs_weight_grad=True, zero_centered=True,
                )
            finally:
                torch.Tensor.contiguous = orig

            assert contig_calls == [], f"{name} T={T} triggered unexpected .contiguous() copy: {contig_calls}"
            y_ref = qwen35_zero_centered_rms_norm_forward(x_contig, w, 1e-6)
            assert _diff_bits(y_strided, y_ref) == 0, f"{name} T={T} strided forward diff_bits != 0"
            dx_c, dw_c = sm100_rms_norm_backward(
                x_contig, g_contig, w_f32, 1e-6,
                needs_input_grad=True, needs_weight_grad=True, zero_centered=True,
            )
            assert _diff_bits(dx_s, dx_c) == 0
            assert _diff_bits(dx_asym, dx_c) == 0
            assert torch.allclose(dw_s, dw_c, rtol=1e-6, atol=1e-6)
            assert torch.allclose(dw_asym, dw_c, rtol=1e-6, atol=1e-6)

    # 64-bit stride overflow regression guard: T=262144 q_norm_rollout (262144 * 9216 = 2.42e9 > 2^31 - 1)
    T_large = 262144
    backing_large = torch.randn((T_large, 9216), device="cuda", dtype=torch.bfloat16)
    x_large = backing_large.as_strided((T_large, 16, 256), (9216, 512, 1), 0)
    g_large = torch.randn((T_large, 16, 256), device="cuda", dtype=torch.bfloat16)
    y_large = qwen35_zero_centered_rms_norm_forward(x_large, w, 1e-6)
    y_tail_ref = qwen35_zero_centered_rms_norm_forward(x_large[-16:].contiguous(), w, 1e-6)
    assert _diff_bits(y_large[-16:], y_tail_ref) == 0
    dx_large, dw_large = sm100_rms_norm_backward(
        x_large, g_large, w_f32, 1e-6,
        needs_input_grad=True, needs_weight_grad=True, zero_centered=True,
    )
    _, _, dw_tail_ref = _pytorch_zero_centered_oracle(x_large[-16:], w_f32, g_large[-16:], 1e-6)
    dx_tail_ref, _ = sm100_rms_norm_backward(
        x_large[-16:].contiguous(), g_large[-16:], w_f32, 1e-6,
        needs_input_grad=True, needs_weight_grad=False, zero_centered=True,
    )
    assert _diff_bits(dx_large[-16:], dx_tail_ref) == 0
    assert torch.isfinite(dw_large).all()


@_REQUIRE_SM100
def test_gate2_semantic_fidelity_vs_pytorch_and_liger() -> None:
    try:
        from liger_kernel.ops.rms_norm import LigerRMSNormFunction
    except Exception:
        pytest.skip("liger_kernel is not installed in this interpreter")

    torch.manual_seed(303)
    cases = [
        ("contig_256", 4096, 256, False),
        ("strided_q_norm_256", 256, 256, True),
        ("hidden_2048", 2048, 2048, False),
        ("qwen38_2560", 2048, 2560, False),
    ]
    for label, T, width, strided in cases:
        for w_dtype in (torch.float32, torch.bfloat16):
            w_master = torch.randn((width,), device="cuda", dtype=w_dtype, requires_grad=True)
            if strided:
                backing = torch.randn((T, 9216), device="cuda", dtype=torch.bfloat16)
                g_backing = torch.randn((T, 9216), device="cuda", dtype=torch.bfloat16)
                x_leaf = backing.as_strided((T, 16, 256), (9216, 512, 1), 0)
                dy = g_backing.as_strided((T, 16, 256), (9216, 512, 1), 0)
            else:
                x_leaf = torch.randn((T, width), device="cuda", dtype=torch.bfloat16)
                dy = torch.randn((T, width), device="cuda", dtype=torch.bfloat16)

            for fn_cls in (_ZeroCenteredNorm,):
                x_var = x_leaf.detach().requires_grad_(True)
                w_var = w_master.detach().requires_grad_(True)
                y = fn_cls.apply(x_var, w_var, 1e-6)
                dx, dw = torch.autograd.grad(y, (x_var, w_var), dy)

                yr, dx_pt, dw_pt = _pytorch_zero_centered_oracle(x_leaf, w_master, dy, 1e-6)
                xl = x_leaf.reshape(-1, width).contiguous().detach().requires_grad_(True)
                wl = w_master.detach().clone().requires_grad_(True)
                yl = LigerRMSNormFunction.apply(xl, wl, 1e-6, 1.0, "gemma", False, False)
                dx_l, dw_l = torch.autograd.grad(yl, (xl, wl), dy.reshape(-1, width).contiguous())

                y_mae, _, y_cos = _metrics(y, yr)
                dx_mae, _, dx_cos = _metrics(dx, dx_pt)
                dxl_mae, _, dxl_cos = _metrics(dx, dx_l)
                dw_mae, dw_rel, dw_cos = _metrics(dw, dw_pt)
                dwl_mae, dwl_rel, dwl_cos = _metrics(dw, dw_l)

                assert y_mae <= 3e-3 and y_cos >= 0.99999, (label, w_dtype, fn_cls, y_mae, y_cos)
                assert dx_mae <= 3e-3 and dx_cos >= 0.99999, (label, w_dtype, fn_cls, dx_mae, dx_cos)
                assert dxl_mae <= 1e-4 and dxl_cos >= 0.999999, (label, w_dtype, fn_cls, dxl_mae, dxl_cos)
                if w_dtype == torch.float32:
                    assert dw_mae <= 1e-4 and dw_cos >= 0.99999, (label, fn_cls, dw_mae, dw_cos)
                    assert dwl_mae <= 1e-4 and dwl_cos >= 0.99999, (label, fn_cls, dwl_mae, dwl_cos)
                else:
                    assert dw_rel <= 5e-3 and dw_cos >= 0.99999, (label, fn_cls, dw_rel, dw_cos)
                    assert dwl_rel <= 1e-4 and dwl_cos >= 0.999999, (label, fn_cls, dwl_rel, dwl_cos)

    # Selective grad flags and empty tensor edge cases
    x_empty = torch.empty((0, 256), device="cuda", dtype=torch.bfloat16)
    g_empty = torch.empty((0, 256), device="cuda", dtype=torch.bfloat16)
    w_empty = torch.ones((256,), device="cuda", dtype=torch.float32)
    y_e = qwen35_zero_centered_rms_norm_forward(x_empty, w_empty.bfloat16(), 1e-6)
    assert y_e.shape == (0, 256)
    dx_e, dw_e = sm100_rms_norm_backward(
        x_empty, g_empty, w_empty, 1e-6,
        needs_input_grad=True, needs_weight_grad=True, zero_centered=True,
    )
    assert dx_e.shape == (0, 256) and torch.equal(dw_e, torch.zeros_like(w_empty))
    assert sm100_rms_norm_backward(
        x_empty, g_empty, w_empty, 1e-6,
        needs_input_grad=False, needs_weight_grad=False, zero_centered=True,
    ) == (None, None)


@_REQUIRE_SM100
def test_cuda_graph_changed_input_replay_forward_and_backward() -> None:
    torch.manual_seed(404)
    # 1. Contiguous width=2048 & width=2560
    for width in (2048, 2560):
        x = torch.randn((512, width), device="cuda", dtype=torch.bfloat16)
        g = torch.randn((512, width), device="cuda", dtype=torch.bfloat16)
        w_f32 = torch.randn((width,), device="cuda", dtype=torch.float32)
        w_bf16 = w_f32.bfloat16()
        ctx = type(
            "Ctx", (), {"saved_tensors": (x, w_f32), "eps": 1e-6, "needs_input_grad": (True, True, False)}
        )()

        # Warmup
        _ = qwen35_zero_centered_rms_norm_forward(x, w_bf16, 1e-6)
        _ = _ZeroCenteredNorm.backward(ctx, g)

        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph):
            y_out = qwen35_zero_centered_rms_norm_forward(x, w_bf16, 1e-6)
            dx_out, dw_out, _ = _ZeroCenteredNorm.backward(ctx, g)

        x.copy_(torch.randn_like(x) * 1.7 + 0.3)
        g.copy_(torch.randn_like(g) * 0.9 - 0.2)
        w_f32.copy_(torch.randn_like(w_f32))
        w_bf16.copy_(w_f32.bfloat16())
        graph.replay()
        torch.cuda.synchronize()

        y_eager = qwen35_zero_centered_rms_norm_forward(x, w_bf16, 1e-6)
        dx_eager, dw_eager, _ = _ZeroCenteredNorm.backward(ctx, g)
        assert _diff_bits(y_out, y_eager) == 0
        assert _diff_bits(dx_out, dx_eager) == 0
        assert torch.equal(dw_out, dw_eager)

    # 2. 3D strided q_norm_rollout [128, 16, 256]
    backing_x = torch.randn((128, 9216), device="cuda", dtype=torch.bfloat16)
    backing_g = torch.randn((128, 9216), device="cuda", dtype=torch.bfloat16)
    x_v = backing_x.as_strided((128, 16, 256), (9216, 512, 1), 0)
    g_v = backing_g.as_strided((128, 16, 256), (9216, 512, 1), 0)
    w_s = torch.randn((256,), device="cuda", dtype=torch.float32)
    w_sb = w_s.bfloat16()
    _ = qwen35_zero_centered_rms_norm_forward(x_v, w_sb, 1e-6)
    _ = sm100_rms_norm_backward(
        x_v, g_v, w_s, 1e-6, needs_input_grad=True, needs_weight_grad=True, zero_centered=True
    )
    gs = torch.cuda.CUDAGraph()
    with torch.cuda.graph(gs):
        ys = qwen35_zero_centered_rms_norm_forward(x_v, w_sb, 1e-6)
        dxs, dws = sm100_rms_norm_backward(
            x_v, g_v, w_s, 1e-6, needs_input_grad=True, needs_weight_grad=True, zero_centered=True
        )
    backing_x.copy_(torch.randn_like(backing_x))
    backing_g.copy_(torch.randn_like(backing_g))
    gs.replay()
    torch.cuda.synchronize()
    assert _diff_bits(ys, qwen35_zero_centered_rms_norm_forward(x_v, w_sb, 1e-6)) == 0
    dxs_e, dws_e = sm100_rms_norm_backward(
        x_v, g_v, w_s, 1e-6, needs_input_grad=True, needs_weight_grad=True, zero_centered=True
    )
    assert _diff_bits(dxs, dxs_e) == 0
    assert torch.equal(dws, dws_e)


@_REQUIRE_SM100
def test_gemma4_rms_norm_preservation() -> None:
    torch.manual_seed(505)
    for width in (256, 512, 2816):
        x = torch.randn((4096, width), device="cuda", dtype=torch.bfloat16)
        g = torch.randn((256, width), device="cuda", dtype=torch.bfloat16)
        for use_weight in (True, False):
            w_bf16 = torch.randn((width,), device="cuda", dtype=torch.bfloat16) if use_weight else None
            y = gemma4_26b_a4b_rms_norm_forward(x, w_bf16, 1e-6)
            y_ref = gemma4_26b_a4b_rms_norm_reference(x[:256], w_bf16, 1e-6)
            mae, _, cos = _metrics(y[:256], y_ref)
            assert mae <= 2e-3 and cos >= 0.99999
            for m in (1, 2, 8, 15, 16, 17, 32, 128, 193, 256, 257, 1025, 2048, 2049):
                assert _diff_bits(gemma4_26b_a4b_rms_norm_forward(x[:m], w_bf16, 1e-6), y[:m]) == 0, (
                    f"gemma4 width={width} use_weight={use_weight} m={m} P-D-F diff_bits != 0"
                )
            dx, dw = gemma4_rms_norm_backward(
                x[:256], g, w_bf16, 1e-6, needs_input_grad=True, needs_weight_grad=use_weight
            )
            dx_ref, dw_ref = gemma4_26b_a4b_rms_norm_math_backward(x[:256], g, w_bf16, 1e-6)
            dx_mae, _, dx_cos = _metrics(dx, dx_ref)
            assert dx_mae <= 1e-4 and dx_cos >= 0.999999
            if use_weight:
                dw_mae, _, dw_cos = _metrics(dw, dw_ref)
                assert dw_mae <= 1e-4 and dw_cos >= 0.999999
            else:
                assert dw is None


@_REQUIRE_SM100
def test_sm100_rms_norm_320k_int64_and_zero_ulp_all_models() -> None:
    """Verify M=327680 (320K) int64 addressing and 0-ULP tail parity across Gemma4, Qwen3.5, and Qwen3.8."""
    torch.manual_seed(808)
    eps = 1e-6
    t_320k = 327680

    # 1. Hidden widths across all 3 models (Qwen3.5 2048, Qwen3.8 2560, Gemma4 2816)
    for width, fn in (
        (2048, qwen35_zero_centered_rms_norm_forward),
        (2560, qwen35_zero_centered_rms_norm_forward),
        (2816, gemma4_26b_a4b_rms_norm_forward),
    ):
        x = torch.randn((t_320k, width), device="cuda", dtype=torch.bfloat16)
        w = torch.randn((width,), device="cuda", dtype=torch.bfloat16)
        y = fn(x, w, eps)
        assert _diff_bits(fn(x[:1], w, eps), y[:1]) == 0
        assert _diff_bits(fn(x[-16:].contiguous(), w, eps), y[-16:]) == 0
        del x, y

    # 2. Gemma 4 global Q norm at 320K: rows = 327680 * 16 = 5,242,880, elems = 2.684e9 > 2^31 - 1 (int64 path)
    x_g4_q = torch.randn((t_320k * 16, 512), device="cuda", dtype=torch.bfloat16)
    w_512 = torch.randn((512,), device="cuda", dtype=torch.bfloat16)
    y_g4_q = gemma4_26b_a4b_rms_norm_forward(x_g4_q, w_512, eps)
    assert _diff_bits(gemma4_26b_a4b_rms_norm_forward(x_g4_q[:2], w_512, eps), y_g4_q[:2]) == 0
    assert _diff_bits(gemma4_26b_a4b_rms_norm_forward(x_g4_q[-16:].contiguous(), w_512, eps), y_g4_q[-16:]) == 0
    del x_g4_q, y_g4_q

    # 3. Qwen3.5 3D strided q_norm_rollout at 320K: 327680 * 9216 = 3.020e9 > 2^31 - 1 (int64 path)
    w_256 = torch.randn((256,), device="cuda", dtype=torch.bfloat16)
    qkv_320k = torch.randn((t_320k, 9216), device="cuda", dtype=torch.bfloat16)
    q_320k = qkv_320k.as_strided((t_320k, 16, 256), (9216, 512, 1), 0)
    yq_320k = qwen35_zero_centered_rms_norm_forward(q_320k, w_256, eps)
    assert _diff_bits(qwen35_zero_centered_rms_norm_forward(q_320k[:1], w_256, eps), yq_320k[:1]) == 0
    assert _diff_bits(qwen35_zero_centered_rms_norm_forward(q_320k[-8:].contiguous(), w_256, eps), yq_320k[-8:]) == 0
    del qkv_320k, q_320k, yq_320k

    # 4. Qwen3.5 fused_add_rms_norm at 320K (crosses nw=8 decode / nw=4 mid / nw=8 large-prefill regimes)
    w_2048 = torch.randn((2048,), device="cuda", dtype=torch.bfloat16)
    x_add = torch.randn((t_320k, 2048), device="cuda", dtype=torch.bfloat16)
    r_add = torch.randn((t_320k, 2048), device="cuda", dtype=torch.bfloat16)
    y_add, added_320k = qwen35_fused_add_zero_centered_rms_norm_forward(x_add, r_add, w_2048, eps)
    for sl in (slice(0, 1), slice(0, 128), slice(1000, 2024), slice(-16, None)):
        y_s, a_s = qwen35_fused_add_zero_centered_rms_norm_forward(
            x_add[sl].contiguous(), r_add[sl].contiguous(), w_2048, eps
        )
        y_ref = qwen35_zero_centered_rms_norm_forward(a_s, w_2048, eps)
        assert _diff_bits(a_s, added_320k[sl]) == 0
        assert _diff_bits(y_s, y_add[sl]) == 0
        assert _diff_bits(y_s, y_ref) == 0
    del x_add, r_add, y_add, added_320k


@triton.jit
def _orig_qwen35_gdn_gated_norm_ref_kernel(
    x_ptr,
    gate_ptr,
    weight_ptr,
    out_ptr,
    rows,
    gate_token_stride,
    eps: tl.constexpr,
    HEADS: tl.constexpr,
    BLOCK: tl.constexpr,
    ROWS_PER_PROGRAM: tl.constexpr,
):
    """Frozen reference snapshot of the original (ROWS_PER_PROGRAM=2, num_warps=1, int64) kernel."""
    row = (
        tl.program_id(0).to(tl.int64) * ROWS_PER_PROGRAM
        + tl.arange(0, ROWS_PER_PROGRAM)[:, None]
    )
    cols = tl.arange(0, BLOCK)[None, :]
    mask = row < rows

    x = tl.load(x_ptr + row * BLOCK + cols, mask=mask, other=0.0).to(tl.float32)
    sum_sq = tl.sum(x * x, axis=1)[:, None]
    inv = tl.rsqrt(sum_sq / BLOCK + eps)
    norm_bf16 = (x * inv).to(tl.bfloat16)
    weight = tl.load(weight_ptr + cols).to(tl.bfloat16)
    scaled_bf16 = (norm_bf16.to(tl.float32) * weight).to(tl.bfloat16)

    token = row // HEADS
    head = row % HEADS
    gate = tl.load(
        gate_ptr + token * gate_token_stride + head * BLOCK + cols,
        mask=mask,
        other=0.0,
    ).to(tl.float32)
    silu = _qwen35_div_rn_nonftz(gate, 1.0 + libdevice.exp(-gate))
    out = scaled_bf16.to(tl.float32) * silu
    tl.store(out_ptr + row * BLOCK + cols, out, mask=mask)


def _orig_qwen35_gdn_gated_norm_ref(
    hidden_states: torch.Tensor,
    gate: torch.Tensor,
    weight: torch.Tensor,
    eps: float = 1e-6,
) -> torch.Tensor:
    heads = hidden_states.shape[-2]
    x3 = hidden_states.reshape(-1, heads, 128)
    z3 = gate.reshape(-1, heads, 128)
    if not x3.is_contiguous():
        x3 = x3.contiguous()
    x = x3.reshape(-1, 128)
    out = torch.empty_like(x)
    if x.shape[0] > 0:
        _orig_qwen35_gdn_gated_norm_ref_kernel[(triton.cdiv(x.shape[0], 2),)](
            x,
            z3,
            weight.contiguous(),
            out,
            x.shape[0],
            z3.stride(0),
            eps=float(eps),
            HEADS=heads,
            BLOCK=128,
            ROWS_PER_PROGRAM=2,
            num_warps=1,
            num_stages=1,
            enable_fp_fusion=False,
        )
    return out.view(hidden_states.shape)


def test_fused_add_and_gdn_gated_norm_cpu_contracts() -> None:
    x_cpu = torch.zeros((2, 2048), dtype=torch.bfloat16)
    w_cpu = torch.zeros((2048,), dtype=torch.bfloat16)
    with pytest.raises(RuntimeError):
        qwen35_fused_add_zero_centered_rms_norm_forward(x_cpu, x_cpu, w_cpu, 1e-6)

    gx_cpu = torch.zeros((2, 32, 128), dtype=torch.bfloat16)
    gw_cpu = torch.zeros((128,), dtype=torch.bfloat16)
    with pytest.raises(RuntimeError):
        qwen35_gdn_gated_rms_norm_forward(gx_cpu, gx_cpu, gw_cpu, 1e-6)

    # Verify T=262144 wide uniform-stride overflow check on sm100_fused_add_rms_norm_forward
    assert can_use_int32_offsets(262144, 2048, True, 0, 2048, 0)
    assert not can_use_int32_offsets(262144, 2048, False, 0, 8192, 0)


@_REQUIRE_SM100
def test_qwen35_fused_add_rms_norm_rollout_vs_training_zero_ulp() -> None:
    torch.manual_seed(606)
    eps = 1e-6
    w = torch.randn((2048,), device="cuda", dtype=torch.bfloat16)

    # Empty edge case
    x_empty = torch.empty((0, 2048), device="cuda", dtype=torch.bfloat16)
    y_e, add_e = qwen35_fused_add_zero_centered_rms_norm_forward(x_empty, x_empty, w, eps)
    assert y_e.shape == (0, 2048) and add_e.shape == (0, 2048)

    # Exact 0-ULP parity across M in (1, 8, 128, 1024, 4096, 16384, 262144) for extra=None and extra=tensor
    for m in (1, 8, 128, 1024, 4096, 16384, 262144):
        x = torch.randn((m, 2048), device="cuda", dtype=torch.bfloat16)
        r = torch.randn((m, 2048), device="cuda", dtype=torch.bfloat16)
        e = torch.randn((m, 2048), device="cuda", dtype=torch.bfloat16)

        for extra in (None, e):
            y, added = qwen35_fused_add_zero_centered_rms_norm_forward(x, r, w, eps, extra=extra)
            added_ref = ((x + extra).bfloat16() + r).bfloat16() if extra is not None else (x + r).bfloat16()
            y_ref = qwen35_zero_centered_rms_norm_forward(added_ref, w, eps)
            assert _diff_bits(added, added_ref) == 0, f"m={m} extra={extra is not None} added diff_bits != 0"
            assert _diff_bits(y, y_ref) == 0, f"m={m} extra={extra is not None} y diff_bits != 0"

    # Uniform row-stride zero-copy check (no redundant .contiguous() copies) + 3D shape preservation
    contig_calls: list[int] = []
    orig_contiguous = torch.Tensor.contiguous

    def _spy_contiguous(self, *args, **kwargs):
        if self.numel() > 2048:
            contig_calls.append(self.numel())
        return orig_contiguous(self, *args, **kwargs)

    backing_x = torch.randn((4, 32, 4096), device="cuda", dtype=torch.bfloat16)
    backing_r = torch.randn((4, 32, 4096), device="cuda", dtype=torch.bfloat16)
    backing_e = torch.randn((4, 32, 4096), device="cuda", dtype=torch.bfloat16)
    x_strided = backing_x[:, :, :2048]
    r_strided = backing_r[:, :, 2048:]
    e_strided = backing_e[:, :, 1024:3072]

    torch.Tensor.contiguous = _spy_contiguous
    try:
        y_s, add_s = qwen35_fused_add_zero_centered_rms_norm_forward(
            x_strided, r_strided, w, eps, extra=e_strided
        )
    finally:
        torch.Tensor.contiguous = orig_contiguous
    assert contig_calls == [], f"unexpected .contiguous() copies on uniform strides: {contig_calls}"
    assert y_s.shape == (4, 32, 2048) and add_s.shape == (4, 32, 2048)
    add_s_ref = ((x_strided + e_strided).bfloat16() + r_strided).bfloat16()
    y_s_ref = qwen35_zero_centered_rms_norm_forward(add_s_ref, w, eps)
    assert _diff_bits(add_s, add_s_ref) == 0
    assert _diff_bits(y_s, y_s_ref) == 0

    # Non-uniform transposed view fallback + int64 overflow boundary on strided input (262144 * 8192 > 2^31)
    x_t = torch.randn((2048, 16), device="cuda", dtype=torch.bfloat16).t()
    r_t = torch.randn((16, 2048), device="cuda", dtype=torch.bfloat16)
    y_t, add_t = sm100_fused_add_rms_norm_forward(x_t, r_t, w, eps, zero_centered=True)
    add_t_ref = (x_t.contiguous() + r_t).bfloat16()
    assert _diff_bits(add_t, add_t_ref) == 0
    assert _diff_bits(y_t, qwen35_zero_centered_rms_norm_forward(add_t_ref, w, eps)) == 0

    # Changed-input CUDA Graph capture & replay for both extra=None and extra=tensor
    xg = torch.randn((256, 2048), device="cuda", dtype=torch.bfloat16)
    rg = torch.randn((256, 2048), device="cuda", dtype=torch.bfloat16)
    eg = torch.randn((256, 2048), device="cuda", dtype=torch.bfloat16)
    _ = qwen35_fused_add_zero_centered_rms_norm_forward(xg, rg, w, eps)
    _ = qwen35_fused_add_zero_centered_rms_norm_forward(xg, rg, w, eps, extra=eg)
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        yg1, ag1 = qwen35_fused_add_zero_centered_rms_norm_forward(xg, rg, w, eps)
        yg2, ag2 = qwen35_fused_add_zero_centered_rms_norm_forward(xg, rg, w, eps, extra=eg)
    xg.copy_(torch.randn_like(xg) * 1.4 - 0.5)
    rg.copy_(torch.randn_like(rg) * 0.8 + 0.2)
    eg.copy_(torch.randn_like(eg) * 1.1)
    graph.replay()
    torch.cuda.synchronize()
    yg1_e, ag1_e = qwen35_fused_add_zero_centered_rms_norm_forward(xg, rg, w, eps)
    yg2_e, ag2_e = qwen35_fused_add_zero_centered_rms_norm_forward(xg, rg, w, eps, extra=eg)
    assert _diff_bits(yg1, yg1_e) == 0 and _diff_bits(ag1, ag1_e) == 0
    assert _diff_bits(yg2, yg2_e) == 0 and _diff_bits(ag2, ag2_e) == 0


@_REQUIRE_SM100
def test_qwen35_gdn_gated_rms_norm_multiwarp_zero_ulp_and_overflow_guard() -> None:
    torch.manual_seed(707)
    eps = 1e-6
    w = torch.randn((128,), device="cuda", dtype=torch.bfloat16)

    # Empty edge case
    x_empty = torch.empty((0, 32, 128), device="cuda", dtype=torch.bfloat16)
    assert qwen35_gdn_gated_rms_norm_forward(x_empty, x_empty, w, eps).shape == (0, 32, 128)

    # 1. Exact 0-ULP vs original (ROWS_PER_PROGRAM=2, num_warps=1, int64) across tokens in (1, 3, 8, 33, 128, 1024, 16384, 262144)
    for tokens in (1, 3, 8, 33, 128, 1024, 16384, 262144):
        x = torch.randn((tokens, 32, 128), device="cuda", dtype=torch.bfloat16)
        # Training dense gate
        z_dense = torch.randn((tokens, 32, 128), device="cuda", dtype=torch.bfloat16)
        y_dense = qwen35_gdn_gated_rms_norm_forward(x, z_dense, w, eps)
        y_dense_ref = _orig_qwen35_gdn_gated_norm_ref(x, z_dense, w, eps)
        assert _diff_bits(y_dense, y_dense_ref) == 0, f"dense tokens={tokens} diff_bits != 0"

        # Rollout strided gate (token_stride=10240 at T=262144 explicitly crosses 2^31: 262143 * 10240 + 4096 = 2.684e9 > 2^31 - 1!)
        stride_cols = 10240 if tokens == 262144 else 12352
        offset_cols = 6144 if tokens == 262144 else 8192
        z_backing = torch.randn((tokens, stride_cols), device="cuda", dtype=torch.bfloat16)
        z_slice = z_backing.as_strided((tokens, 32, 128), (stride_cols, 128, 1), offset_cols)
        y_slice = qwen35_gdn_gated_rms_norm_forward(x, z_slice, w, eps)
        y_slice_ref = _orig_qwen35_gdn_gated_norm_ref(x, z_slice, w, eps)
        assert _diff_bits(y_slice, y_slice_ref) == 0, f"strided tokens={tokens} stride={stride_cols} diff_bits != 0"
        if tokens == 262144:
            # Also cross-check tail slice against standalone small-T invocation to prove zero int32 wraparound
            y_tail_standalone = qwen35_gdn_gated_rms_norm_forward(x[-5:], z_slice[-5:], w, eps)
            assert _diff_bits(y_slice[-5:], y_tail_standalone) == 0

    # 2. Subnormal gate exactness (gate < -88 where non-FTZ div.rn.f32 is observable)
    x_sub = torch.randn((16, 32, 128), device="cuda", dtype=torch.bfloat16) + 0.5
    sub_vals = torch.tensor([-103.5, -96.0, -91.5, -89.0, -88.5, -87.5, -50.0, 1.5], device="cuda", dtype=torch.bfloat16)
    z_sub = sub_vals.repeat(16 * 32 * (128 // 8)).reshape(16, 32, 128).contiguous()
    y_sub = qwen35_gdn_gated_rms_norm_forward(x_sub, z_sub, w, eps)
    y_sub_ref = _orig_qwen35_gdn_gated_norm_ref(x_sub, z_sub, w, eps)
    assert _diff_bits(y_sub, y_sub_ref) == 0
    # Verify against ATen FP32 SiLU expression
    xf = x_sub.float()
    norm_bf16 = (xf * torch.rsqrt(xf.square().mean(-1, keepdim=True) + eps)).bfloat16()
    scaled_bf16 = (norm_bf16.float() * w.float()).bfloat16()
    aten_ref = (scaled_bf16.float() * torch.nn.functional.silu(z_sub.float())).bfloat16()
    assert _diff_bits(y_sub, aten_ref) == 0

    # 3. Token-strided hidden_states zero-copy check + 4D [B, S, 32, 128] shape preservation
    contig_calls: list[int] = []
    orig_contiguous = torch.Tensor.contiguous

    def _spy_contiguous(self, *args, **kwargs):
        if self.numel() > 128:
            contig_calls.append(self.numel())
        return orig_contiguous(self, *args, **kwargs)

    x_back = torch.randn((64, 8192), device="cuda", dtype=torch.bfloat16)
    z_back = torch.randn((64, 12352), device="cuda", dtype=torch.bfloat16)
    x_tok_strided = x_back.as_strided((64, 32, 128), (8192, 128, 1), 2048)
    z_tok_strided = z_back.as_strided((64, 32, 128), (12352, 128, 1), 8192)
    torch.Tensor.contiguous = _spy_contiguous
    try:
        y_ts = qwen35_gdn_gated_rms_norm_forward(x_tok_strided, z_tok_strided, w, eps)
    finally:
        torch.Tensor.contiguous = orig_contiguous
    assert contig_calls == [], f"unexpected .contiguous() copy on token-strided GDN norm: {contig_calls}"
    assert _diff_bits(y_ts, _orig_qwen35_gdn_gated_norm_ref(x_tok_strided, z_tok_strided, w, eps)) == 0

    x_4d = torch.randn((2, 5, 32, 128), device="cuda", dtype=torch.bfloat16)
    z_4d = torch.randn((2, 5, 32, 128), device="cuda", dtype=torch.bfloat16)
    y_4d = qwen35_gdn_gated_rms_norm_forward(x_4d, z_4d, w, eps)
    assert y_4d.shape == (2, 5, 32, 128)
    assert _diff_bits(y_4d, _orig_qwen35_gdn_gated_norm_ref(x_4d, z_4d, w, eps)) == 0

    # 4. Changed-input CUDA Graph capture & replay (both decode M=32 and multi-warp M=4096 strided + dense)
    xd1 = torch.randn((1, 32, 128), device="cuda", dtype=torch.bfloat16)
    zb1 = torch.randn((1, 12352), device="cuda", dtype=torch.bfloat16)
    zs1 = zb1.as_strided((1, 32, 128), (12352, 128, 1), 8192)
    xd128 = torch.randn((128, 32, 128), device="cuda", dtype=torch.bfloat16)
    zb128 = torch.randn((128, 12352), device="cuda", dtype=torch.bfloat16)
    zs128 = zb128.as_strided((128, 32, 128), (12352, 128, 1), 8192)
    zd128 = torch.randn((128, 32, 128), device="cuda", dtype=torch.bfloat16)

    _ = qwen35_gdn_gated_rms_norm_forward(xd1, zs1, w, eps)
    _ = qwen35_gdn_gated_rms_norm_forward(xd128, zs128, w, eps)
    _ = qwen35_gdn_gated_rms_norm_forward(xd128, zd128, w, eps)

    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        yg_d1 = qwen35_gdn_gated_rms_norm_forward(xd1, zs1, w, eps)
        yg_s128 = qwen35_gdn_gated_rms_norm_forward(xd128, zs128, w, eps)
        yg_d128 = qwen35_gdn_gated_rms_norm_forward(xd128, zd128, w, eps)

    xd1.copy_(torch.randn_like(xd1) * 1.3)
    zb1.copy_(torch.randn_like(zb1) - 0.4)
    xd128.copy_(torch.randn_like(xd128) * 0.7 + 0.2)
    zb128.copy_(torch.randn_like(zb128) * 1.2)
    zd128.copy_(torch.randn_like(zd128) * 0.9 - 0.1)
    graph.replay()
    torch.cuda.synchronize()

    assert _diff_bits(yg_d1, _orig_qwen35_gdn_gated_norm_ref(xd1, zs1, w, eps)) == 0
    assert _diff_bits(yg_s128, _orig_qwen35_gdn_gated_norm_ref(xd128, zs128, w, eps)) == 0
    assert _diff_bits(yg_d128, _orig_qwen35_gdn_gated_norm_ref(xd128, zd128, w, eps)) == 0


def test_cute_rms_norm_bwd_eligibility_cpu() -> None:
    from invariant_kernel.kernels.common.rms_norm_cute_bwd import (
        SM100_CUTE_RMS_NORM_BWD_WIDTHS,
        is_sm100_cute_rms_norm_bwd_eligible,
    )

    assert SM100_CUTE_RMS_NORM_BWD_WIDTHS == (256, 512, 2048, 2560, 2816)
    x = torch.zeros((4, 2816), dtype=torch.bfloat16)
    g = torch.zeros((4, 2816), dtype=torch.bfloat16)
    w_f32 = torch.zeros((2816,), dtype=torch.float32)
    w_bf16 = torch.zeros((2816,), dtype=torch.bfloat16)
    dx = torch.zeros((4, 2816), dtype=torch.bfloat16)
    dw = torch.zeros((2816,), dtype=torch.float32)

    assert is_sm100_cute_rms_norm_bwd_eligible(
        2816, x, g, w_f32, dx, dw, x_heads=0, g_heads=0, x_rs=2816, g_rs=2816
    )
    assert is_sm100_cute_rms_norm_bwd_eligible(
        2816, x, g, w_bf16, dx, None, x_heads=0, g_heads=0, x_rs=2816, g_rs=2816
    )
    assert is_sm100_cute_rms_norm_bwd_eligible(
        2816, x, g, None, dx, None, x_heads=0, g_heads=0, x_rs=2816, g_rs=2816
    )
    # Narrow widths (256, 512) including 3D aligned HEADS views are eligible.
    x256 = torch.zeros((4, 256), dtype=torch.bfloat16)
    g256 = torch.zeros((4, 256), dtype=torch.bfloat16)
    w256 = torch.zeros((256,), dtype=torch.float32)
    dx256 = torch.zeros((4, 256), dtype=torch.bfloat16)
    dw256 = torch.zeros((256,), dtype=torch.float32)
    assert is_sm100_cute_rms_norm_bwd_eligible(
        256, x256, g256, w256, dx256, dw256, x_heads=16, g_heads=0, x_rs=512, g_rs=256, x_ts=9216, g_ts=0
    )
    assert is_sm100_cute_rms_norm_bwd_eligible(
        512, x[:, :512], g[:, :512], None, None, None, x_heads=0, g_heads=0, x_rs=512, g_rs=512
    )
    # Unsupported widths, wide 3D HEADS views, and non-8-elem strides fall back cleanly.
    assert not is_sm100_cute_rms_norm_bwd_eligible(
        1024, x[:, :1024], g[:, :1024], None, None, None, x_heads=0, g_heads=0, x_rs=1024, g_rs=1024
    )
    assert not is_sm100_cute_rms_norm_bwd_eligible(
        256, x256, g256, w256, dx256, dw256, x_heads=16, g_heads=0, x_rs=512, g_rs=256, x_ts=9217, g_ts=0
    )
    assert not is_sm100_cute_rms_norm_bwd_eligible(
        2816, x, g, w_f32, dx, dw, x_heads=2, g_heads=0, x_rs=2816, g_rs=2816
    )
    assert not is_sm100_cute_rms_norm_bwd_eligible(
        2816, x, g, w_f32, dx, dw, x_heads=0, g_heads=0, x_rs=2817, g_rs=2816
    )
    # Non-contiguous weight / dw / dx fall back cleanly instead of mis-indexing stride (1,).
    w_strided = torch.zeros((2816 * 2,), dtype=torch.float32)[::2]
    dw_strided = torch.zeros((2816 * 2,), dtype=torch.float32)[::2]
    dx_strided = torch.zeros((4, 2816 * 2), dtype=torch.bfloat16)[:, ::2]
    assert not is_sm100_cute_rms_norm_bwd_eligible(
        2816, x, g, w_strided, dx, dw, x_heads=0, g_heads=0, x_rs=2816, g_rs=2816
    )
    assert not is_sm100_cute_rms_norm_bwd_eligible(
        2816, x, g, w_f32, dx, dw_strided, x_heads=0, g_heads=0, x_rs=2816, g_rs=2816
    )
    assert not is_sm100_cute_rms_norm_bwd_eligible(
        2816, x, g, w_f32, dx_strided, dw, x_heads=0, g_heads=0, x_rs=2816, g_rs=2816
    )


@_REQUIRE_SM100
def test_sm100_cute_rms_norm_bwd_plus1_route_fidelity_and_edges(monkeypatch) -> None:
    """Verify CuTe SM100 wide backward routes natively (no Triton fallback) across +1, edges, and all widths."""
    from invariant_kernel.integrations.transformers.gemma4.invariant_rms_norm import (
        _reference_rms_norm_backward,
    )
    from invariant_kernel.kernels.common import rms_norm as common_rms

    # Forbid Triton wide fallback on aligned inputs so route is strictly proven.
    orig_triton_wide = common_rms._sm100_rms_norm_bwd_wide

    def _forbid_triton(*args, **kwargs):
        raise AssertionError("Unexpected fallback to Triton _sm100_rms_norm_bwd_wide")

    monkeypatch.setattr(common_rms, "_sm100_rms_norm_bwd_wide", _forbid_triton)

    torch.manual_seed(909)
    eps = 1e-6

    # 1. Gemma 4 H=2816 across +1 non-aligned lengths, weight dtypes, and selective grads
    for m in (1, 17, 193, 513, 1025, 8193, 35841):
        x = torch.randn((m, 2816), device="cuda", dtype=torch.bfloat16)
        g = torch.randn((m, 2816), device="cuda", dtype=torch.bfloat16) / (m ** 0.5)
        w_f32 = torch.randn((2816,), device="cuda", dtype=torch.float32)
        dx_ref, dw_ref = _reference_rms_norm_backward(
            x, g, w_f32, eps, needs_input_grad=True, needs_weight_grad=True
        )
        dx_f, dw_f = gemma4_rms_norm_backward(
            x, g, w_f32, eps, needs_input_grad=True, needs_weight_grad=True
        )
        dx_m, dw_m = gemma4_26b_a4b_rms_norm_math_backward(
            x, g, w_f32, eps, needs_input_grad=True, needs_weight_grad=True
        )
        assert _diff_bits(dx_f, dx_m) == 0 and torch.equal(dw_f, dw_m)
        dx_mae, _, dx_cos = _metrics(dx_f, dx_ref)
        dw_mae, _, dw_cos = _metrics(dw_f, dw_ref)
        assert dx_mae <= 1e-4 and dx_cos >= 0.99999, (m, dx_mae, dx_cos)
        assert dw_mae <= 1e-4 and dw_cos >= 0.99999, (m, dw_mae, dw_cos)

    # 2. All (has_weight, w_dtype, need_dx, need_dw, zero_centered) combinations on 2048/2560/2816
    for width in (2048, 2560, 2816):
        x = torch.randn((193, width), device="cuda", dtype=torch.bfloat16)
        g = torch.randn((193, width), device="cuda", dtype=torch.bfloat16) / (193 ** 0.5)
        for w_dtype in (None, torch.bfloat16, torch.float32):
            w = None if w_dtype is None else torch.randn((width,), device="cuda", dtype=w_dtype)
            for zero_centered in ((False,) if w is None else (False, True)):
                for need_dx, need_dw in ((True, True), (True, False), (False, True), (False, False)):
                    dx, dw = sm100_rms_norm_backward(
                        x,
                        g,
                        w,
                        eps,
                        needs_input_grad=need_dx,
                        needs_weight_grad=need_dw,
                        zero_centered=zero_centered,
                        round_weight_to_input=(not zero_centered),
                        cast_dw_to_input_dtype=(not zero_centered),
                    )
                    if zero_centered and w is not None:
                        _, dx_ref, dw_ref = _pytorch_zero_centered_oracle(x, w, g, eps)
                        dx_ref = dx_ref.bfloat16() if need_dx else None
                        dw_ref = dw_ref.to(w.dtype) if need_dw else None
                    else:
                        dx_ref, dw_ref = _reference_rms_norm_backward(
                            x, g, w, eps, needs_input_grad=need_dx, needs_weight_grad=need_dw
                        )
                    if need_dx:
                        dx_mae, _, dx_cos = _metrics(dx, dx_ref)
                        assert dx_mae <= 2e-3 and dx_cos >= 0.99999, (
                            width, w_dtype, zero_centered, need_dx, need_dw, dx_mae, dx_cos
                        )
                    else:
                        assert dx is None
                    if need_dw and w is not None:
                        dw_mae, dw_rel, dw_cos = _metrics(dw, dw_ref)
                        assert dw_cos >= 0.99999 and (dw_mae <= 1e-4 or dw_rel <= 5e-3), (
                            width, w_dtype, zero_centered, dw_mae, dw_rel, dw_cos
                        )
                    else:
                        assert dw is None

    # 3. Uniform-row-stride zero-copy view (e.g., [64, 5632][:, :2816])
    backing_x = torch.randn((64, 5632), device="cuda", dtype=torch.bfloat16)
    backing_g = torch.randn((64, 5632), device="cuda", dtype=torch.bfloat16)
    x_s = backing_x[:, :2816]
    g_s = backing_g[:, 2816:]
    w_2816 = torch.randn((2816,), device="cuda", dtype=torch.float32)
    dx_s, dw_s = gemma4_rms_norm_backward(
        x_s, g_s, w_2816, eps, needs_input_grad=True, needs_weight_grad=True
    )
    dx_c, dw_c = gemma4_rms_norm_backward(
        x_s.contiguous(), g_s.contiguous(), w_2816, eps, needs_input_grad=True, needs_weight_grad=True
    )
    assert _diff_bits(dx_s, dx_c) == 0 and torch.equal(dw_s, dw_c)

    # 4. Non-16B-aligned offset view falls back cleanly to Triton
    monkeypatch.setattr(common_rms, "_sm100_rms_norm_bwd_wide", orig_triton_wide)
    x_unaligned = backing_x[:, 1:2817]
    dx_u, dw_u = gemma4_rms_norm_backward(
        x_unaligned, g_s.contiguous(), w_2816, eps, needs_input_grad=True, needs_weight_grad=True
    )
    dx_uref, dw_uref = _reference_rms_norm_backward(
        x_unaligned, g_s.contiguous(), w_2816, eps, needs_input_grad=True, needs_weight_grad=True
    )
    assert _metrics(dx_u, dx_uref)[2] >= 0.99999
    assert _metrics(dw_u, dw_uref)[2] >= 0.99999


@_REQUIRE_SM100
def test_sm100_cute_rms_norm_bwd_320k_int64_and_cudagraph_zero_sync() -> None:
    """Verify M=327680 int64 addressing, zero-host-sync, and changed-input CUDA Graph 0-ULP replay."""
    torch.manual_seed(910)
    eps = 1e-6

    # 1. Zero-host-sync + changed-input CUDA Graph 0-ULP replay across H=2048, 2560, 2816
    for width, zero_centered in ((2816, False), (2560, True), (2048, True)):
        x_a = torch.randn((513, width), device="cuda", dtype=torch.bfloat16)
        g_a = torch.randn((513, width), device="cuda", dtype=torch.bfloat16)
        w_a = torch.randn((width,), device="cuda", dtype=torch.float32)
        x_b = torch.randn((513, width), device="cuda", dtype=torch.bfloat16)
        g_b = torch.randn((513, width), device="cuda", dtype=torch.bfloat16)
        w_b = torch.randn((width,), device="cuda", dtype=torch.float32)

        def _call(x, g, w, zc=zero_centered):
            return sm100_rms_norm_backward(
                x, g, w, eps,
                needs_input_grad=True,
                needs_weight_grad=True,
                zero_centered=zc,
                round_weight_to_input=(not zc),
                cast_dw_to_input_dtype=(not zc),
            )

        assert_zero_host_sync(_call, x_a, g_a, w_a)
        assert_cuda_graph_changed_input_0ulp(
            _call,
            (x_a, g_a, w_a),
            (x_b, g_b, w_b),
            label=f"sm100_rms_norm_backward_H{width}",
        )

    # Weightless Gemma 4 H=2816 CUDA Graph + zero-host-sync
    x_wa = torch.randn((513, 2816), device="cuda", dtype=torch.bfloat16)
    g_wa = torch.randn((513, 2816), device="cuda", dtype=torch.bfloat16)
    x_wb = torch.randn((513, 2816), device="cuda", dtype=torch.bfloat16)
    g_wb = torch.randn((513, 2816), device="cuda", dtype=torch.bfloat16)

    def _call_wl(x, g):
        dx, _ = gemma4_rms_norm_backward(x, g, None, eps, needs_input_grad=True, needs_weight_grad=False)
        return dx

    assert_zero_host_sync(_call_wl, x_wa, g_wa)
    assert_cuda_graph_changed_input_0ulp(
        _call_wl, (x_wa, g_wa), (x_wb, g_wb), label="gemma4_rms_norm_backward_weightless_H2816"
    )

    # 2. M=327,680 (320K) int64 addressing & tail parity on Gemma 4 H=2816
    t_320k = 327680
    x_320k = torch.randn((t_320k, 2816), device="cuda", dtype=torch.bfloat16)
    g_320k = torch.randn((t_320k, 2816), device="cuda", dtype=torch.bfloat16) / (t_320k ** 0.5)
    w_320k = torch.randn((2816,), device="cuda", dtype=torch.float32)
    dx_320k, dw_320k = gemma4_rms_norm_backward(
        x_320k, g_320k, w_320k, eps, needs_input_grad=True, needs_weight_grad=True
    )
    dx_tail, _ = gemma4_rms_norm_backward(
        x_320k[-16:].contiguous(), g_320k[-16:].contiguous(), w_320k, eps,
        needs_input_grad=True, needs_weight_grad=False,
    )
    assert _diff_bits(dx_320k[-16:], dx_tail) == 0
    dx_head, _ = gemma4_rms_norm_backward(
        x_320k[:16].contiguous(), g_320k[:16].contiguous(), w_320k, eps,
        needs_input_grad=True, needs_weight_grad=False,
    )
    assert _diff_bits(dx_320k[:16], dx_head) == 0
    assert torch.isfinite(dw_320k).all()
    del x_320k, g_320k, dx_320k, dw_320k


@_REQUIRE_SM100
def test_sm100_cute_rms_norm_bwd_narrow_route_fidelity_and_3d_strided(monkeypatch) -> None:
    """Verify CuTe SM100 narrow backward (D=256, 512) routes natively across +1, weightless, and 3D views."""
    from invariant_kernel.integrations.transformers.gemma4.invariant_rms_norm import (
        _reference_rms_norm_backward,
    )
    from invariant_kernel.kernels.common import rms_norm as common_rms

    orig_triton_2d = common_rms._sm100_rms_norm_bwd_2d

    def _forbid_triton_2d(*args, **kwargs):
        raise AssertionError("Unexpected fallback to Triton _sm100_rms_norm_bwd_2d")

    monkeypatch.setattr(common_rms, "_sm100_rms_norm_bwd_2d", _forbid_triton_2d)

    torch.manual_seed(911)
    eps = 1e-6

    # 1. +1 non-aligned lengths across D=256 and D=512 (zero-centered, Gemma-style, and weightless)
    for width in (256, 512):
        w_f32 = torch.randn((width,), device="cuda", dtype=torch.float32)
        for m in (1, 3, 7, 8, 9, 17, 193, 513, 1025, 8193, 35841):
            x = torch.randn((m, width), device="cuda", dtype=torch.bfloat16)
            g = torch.randn((m, width), device="cuda", dtype=torch.bfloat16) / (m ** 0.5)

            # Gemma-style weighted
            dx_g, dw_g = gemma4_rms_norm_backward(
                x, g, w_f32, eps, needs_input_grad=True, needs_weight_grad=True
            )
            dx_ref, dw_ref = _reference_rms_norm_backward(
                x, g, w_f32, eps, needs_input_grad=True, needs_weight_grad=True
            )
            assert _metrics(dx_g, dx_ref)[2] >= 0.99999, (width, m, _metrics(dx_g, dx_ref))
            assert _metrics(dw_g, dw_ref)[2] >= 0.99999, (width, m, _metrics(dw_g, dw_ref))

            # Gemma-style weightless
            dx_wl, dw_wl = gemma4_rms_norm_backward(
                x, g, None, eps, needs_input_grad=True, needs_weight_grad=False
            )
            dx_wl_ref, _ = _reference_rms_norm_backward(
                x, g, None, eps, needs_input_grad=True, needs_weight_grad=False
            )
            assert dw_wl is None
            assert _metrics(dx_wl, dx_wl_ref)[2] >= 0.99999, (width, m, _metrics(dx_wl, dx_wl_ref))

            # Zero-centered FP32 unrounded W (Qwen3.5 style)
            dx_z, dw_z = sm100_rms_norm_backward(
                x, g, w_f32, eps,
                needs_input_grad=True, needs_weight_grad=True,
                zero_centered=True, round_weight_to_input=False, cast_dw_to_input_dtype=False,
            )
            _, dx_zref, dw_zref = _pytorch_zero_centered_oracle(x, w_f32, g, eps)
            assert _metrics(dx_z, dx_zref)[2] >= 0.99999, (width, m, _metrics(dx_z, dx_zref))
            assert _metrics(dw_z, dw_zref)[2] >= 0.99999, (width, m, _metrics(dw_z, dw_zref))

    # 2. All (has_weight, w_dtype, zero_centered, need_dx, need_dw) combinations on D=256 and D=512
    for width in (256, 512):
        x = torch.randn((513, width), device="cuda", dtype=torch.bfloat16)
        g = torch.randn((513, width), device="cuda", dtype=torch.bfloat16) / (513 ** 0.5)
        for w_dtype in (None, torch.bfloat16, torch.float32):
            w = None if w_dtype is None else torch.randn((width,), device="cuda", dtype=w_dtype)
            for zero_centered in ((False,) if w is None else (False, True)):
                for need_dx, need_dw in ((True, True), (True, False), (False, True), (False, False)):
                    dx, dw = sm100_rms_norm_backward(
                        x,
                        g,
                        w,
                        eps,
                        needs_input_grad=need_dx,
                        needs_weight_grad=need_dw,
                        zero_centered=zero_centered,
                        round_weight_to_input=(not zero_centered),
                        cast_dw_to_input_dtype=(not zero_centered),
                    )
                    if zero_centered and w is not None:
                        _, dx_ref, dw_ref = _pytorch_zero_centered_oracle(x, w, g, eps)
                        dx_ref = dx_ref.bfloat16() if need_dx else None
                        dw_ref = dw_ref.to(w.dtype) if need_dw else None
                    else:
                        dx_ref, dw_ref = _reference_rms_norm_backward(
                            x, g, w, eps, needs_input_grad=need_dx, needs_weight_grad=need_dw
                        )
                    if need_dx:
                        dx_mae, _, dx_cos = _metrics(dx, dx_ref)
                        assert dx_mae <= 2e-3 and dx_cos >= 0.99999, (
                            width, w_dtype, zero_centered, need_dx, need_dw, dx_mae, dx_cos
                        )
                    else:
                        assert dx is None
                    if need_dw and w is not None:
                        dw_mae, dw_rel, dw_cos = _metrics(dw, dw_ref)
                        assert dw_cos >= 0.99999 and (dw_mae <= 1e-4 or dw_rel <= 5e-3), (
                            width, w_dtype, zero_centered, dw_mae, dw_rel, dw_cos
                        )
                    else:
                        assert dw is None

    # 3. Zero-copy 3D strided [T, HEADS, D] views on both D=256 and D=512 (no .contiguous() copies)
    contig_calls: list[int] = []
    orig_contiguous = torch.Tensor.contiguous

    def _spy_contiguous(self, *args, **kwargs):
        if self.numel() > 512:
            contig_calls.append(self.numel())
        return orig_contiguous(self, *args, **kwargs)

    strided_cases = [
        ("q_norm_rollout_256", 256, 16, 9216, 512, 0),
        ("k_norm_rollout_256", 256, 2, 9216, 256, 8192),
        ("q_norm_train_256", 256, 16, 8192, 512, 0),
        ("k_norm_asym_256", 256, 2, 8192, 512, 0),
        ("global_heads_512", 512, 4, 3072, 768, 256),
    ]
    for label, width, heads, ts, rs, offset in strided_cases:
        w_f32 = torch.randn((width,), device="cuda", dtype=torch.float32)
        for T in (1, 17, 193):
            bx = torch.randn((T, ts), device="cuda", dtype=torch.bfloat16)
            bg = torch.randn((T, ts), device="cuda", dtype=torch.bfloat16)
            xv = bx.as_strided((T, heads, width), (ts, rs, 1), offset)
            gv = bg.as_strided((T, heads, width), (ts, rs, 1), offset)
            xc = xv.clone().contiguous()
            gc = gv.clone().contiguous()

            contig_calls.clear()
            torch.Tensor.contiguous = _spy_contiguous
            try:
                dx_ss, dw_ss = sm100_rms_norm_backward(
                    xv, gv, w_f32, eps, needs_input_grad=True, needs_weight_grad=True, zero_centered=True
                )
                dx_sc, dw_sc = sm100_rms_norm_backward(
                    xv, gc, w_f32, eps, needs_input_grad=True, needs_weight_grad=True, zero_centered=True
                )
                dx_cs, dw_cs = sm100_rms_norm_backward(
                    xc, gv, w_f32, eps, needs_input_grad=True, needs_weight_grad=True, zero_centered=True
                )
            finally:
                torch.Tensor.contiguous = orig_contiguous
            assert contig_calls == [], f"{label} T={T} triggered unexpected .contiguous() copy: {contig_calls}"

            dx_cc, dw_cc = sm100_rms_norm_backward(
                xc, gc, w_f32, eps, needs_input_grad=True, needs_weight_grad=True, zero_centered=True
            )
            assert _diff_bits(dx_ss, dx_cc) == 0, (label, T, "ss dx mismatch")
            assert _diff_bits(dx_sc, dx_cc) == 0, (label, T, "sc dx mismatch")
            assert _diff_bits(dx_cs, dx_cc) == 0, (label, T, "cs dx mismatch")
            assert torch.equal(dw_ss, dw_cc) and torch.equal(dw_sc, dw_cc) and torch.equal(dw_cs, dw_cc)

    # 4. Non-16B-aligned offset falls back cleanly to Triton _sm100_rms_norm_bwd_2d
    monkeypatch.setattr(common_rms, "_sm100_rms_norm_bwd_2d", orig_triton_2d)
    for width in (256, 512):
        backing = torch.randn((32, width * 2), device="cuda", dtype=torch.bfloat16)
        x_u = backing[:, 1 : 1 + width]
        g_u = torch.randn((32, width), device="cuda", dtype=torch.bfloat16)
        w_u = torch.randn((width,), device="cuda", dtype=torch.float32)
        dx_u, dw_u = gemma4_rms_norm_backward(x_u, g_u, w_u, eps, needs_input_grad=True, needs_weight_grad=True)
        dx_ur, dw_ur = _reference_rms_norm_backward(x_u, g_u, w_u, eps, needs_input_grad=True, needs_weight_grad=True)
        assert _metrics(dx_u, dx_ur)[2] >= 0.99999
        assert _metrics(dw_u, dw_ur)[2] >= 0.99999


@_REQUIRE_SM100
def test_sm100_cute_rms_norm_bwd_narrow_262k_int64_and_cudagraph_zero_sync() -> None:
    """Verify D=256/512 CuTe narrow backward zero-host-sync, CUDA Graph replay, and >2^31 int64 offsets."""
    torch.manual_seed(912)
    eps = 1e-6

    # 1. Zero-host-sync + changed-input CUDA Graph 0-ULP replay on D=256 and D=512 (weighted & weightless)
    for width, zc, has_w in ((256, True, True), (256, False, False), (512, False, True), (512, False, False)):
        x_a = torch.randn((513, width), device="cuda", dtype=torch.bfloat16)
        g_a = torch.randn((513, width), device="cuda", dtype=torch.bfloat16)
        x_b = torch.randn((513, width), device="cuda", dtype=torch.bfloat16)
        g_b = torch.randn((513, width), device="cuda", dtype=torch.bfloat16)
        if has_w:
            w_a = torch.randn((width,), device="cuda", dtype=torch.float32)
            w_b = torch.randn((width,), device="cuda", dtype=torch.float32)

            def _call_w(x, g, w, _zc=zc):
                return sm100_rms_norm_backward(
                    x, g, w, eps,
                    needs_input_grad=True,
                    needs_weight_grad=True,
                    zero_centered=_zc,
                    round_weight_to_input=(not _zc),
                    cast_dw_to_input_dtype=(not _zc),
                )

            assert_zero_host_sync(_call_w, x_a, g_a, w_a)
            assert_cuda_graph_changed_input_0ulp(
                _call_w, (x_a, g_a, w_a), (x_b, g_b, w_b), label=f"sm100_narrow_bwd_H{width}_zc{zc}"
            )
        else:
            def _call_wl(x, g):
                dx, _ = gemma4_rms_norm_backward(x, g, None, eps, needs_input_grad=True, needs_weight_grad=False)
                return dx

            assert_zero_host_sync(_call_wl, x_a, g_a)
            assert_cuda_graph_changed_input_0ulp(
                _call_wl, (x_a, g_a), (x_b, g_b), label=f"sm100_narrow_bwd_weightless_H{width}"
            )

    # 2. 3D strided CUDA Graph replay (D=256 q_norm_rollout + D=512 global heads)
    bx_a = torch.randn((64, 9216), device="cuda", dtype=torch.bfloat16)
    bg_a = torch.randn((64, 9216), device="cuda", dtype=torch.bfloat16)
    bx_b = torch.randn((64, 9216), device="cuda", dtype=torch.bfloat16)
    bg_b = torch.randn((64, 9216), device="cuda", dtype=torch.bfloat16)
    w256_a = torch.randn((256,), device="cuda", dtype=torch.float32)
    w256_b = torch.randn((256,), device="cuda", dtype=torch.float32)

    def _call_3d(bx, bg, w):
        xv = bx.as_strided((64, 16, 256), (9216, 512, 1), 0)
        gv = bg.as_strided((64, 16, 256), (9216, 512, 1), 0)
        return sm100_rms_norm_backward(
            xv, gv, w, eps, needs_input_grad=True, needs_weight_grad=True, zero_centered=True
        )

    assert_zero_host_sync(_call_3d, bx_a, bg_a, w256_a)
    assert_cuda_graph_changed_input_0ulp(
        _call_3d, (bx_a, bg_a, w256_a), (bx_b, bg_b, w256_b), label="sm100_narrow_bwd_3d_256"
    )

    # 3. 262K-token / >2^31-byte int64 addressing parity for D=256 (contiguous + 3D strided) and D=512
    # D=256: 262144 * 16 = 4,194,304 rows -> 2.15 GB > 2^31 bytes!
    rows_256 = 262144 * 16
    x256 = torch.randn((rows_256, 256), device="cuda", dtype=torch.bfloat16)
    g256 = torch.randn((rows_256, 256), device="cuda", dtype=torch.bfloat16) / (rows_256 ** 0.5)
    w256 = torch.randn((256,), device="cuda", dtype=torch.float32)
    dx256, dw256 = sm100_rms_norm_backward(
        x256, g256, w256, eps, needs_input_grad=True, needs_weight_grad=True, zero_centered=True
    )
    dx256_tail, _ = sm100_rms_norm_backward(
        x256[-16:].contiguous(), g256[-16:].contiguous(), w256, eps,
        needs_input_grad=True, needs_weight_grad=False, zero_centered=True,
    )
    dx256_head, _ = sm100_rms_norm_backward(
        x256[:16].contiguous(), g256[:16].contiguous(), w256, eps,
        needs_input_grad=True, needs_weight_grad=False, zero_centered=True,
    )
    assert _diff_bits(dx256[-16:], dx256_tail) == 0
    assert _diff_bits(dx256[:16], dx256_head) == 0
    assert torch.isfinite(dw256).all()
    del x256, g256, dx256, dw256

    # D=512: 262144 * 10 = 2,621,440 rows -> 2.68 GB > 2^31 bytes (weighted + weightless)
    rows_512 = 262144 * 10
    x512 = torch.randn((rows_512, 512), device="cuda", dtype=torch.bfloat16)
    g512 = torch.randn((rows_512, 512), device="cuda", dtype=torch.bfloat16) / (rows_512 ** 0.5)
    w512 = torch.randn((512,), device="cuda", dtype=torch.float32)
    dx512, dw512 = gemma4_rms_norm_backward(
        x512, g512, w512, eps, needs_input_grad=True, needs_weight_grad=True
    )
    dx512_tail, _ = gemma4_rms_norm_backward(
        x512[-16:].contiguous(), g512[-16:].contiguous(), w512, eps,
        needs_input_grad=True, needs_weight_grad=False,
    )
    assert _diff_bits(dx512[-16:], dx512_tail) == 0
    assert torch.isfinite(dw512).all()
    dx512_wl, dw512_wl = gemma4_rms_norm_backward(
        x512, g512, None, eps, needs_input_grad=True, needs_weight_grad=False
    )
    dx512_wl_tail, _ = gemma4_rms_norm_backward(
        x512[-16:].contiguous(), g512[-16:].contiguous(), None, eps,
        needs_input_grad=True, needs_weight_grad=False,
    )
    assert dw512_wl is None
    assert _diff_bits(dx512_wl[-16:], dx512_wl_tail) == 0
    del x512, g512, dx512, dw512, dx512_wl


def test_sm100_cute_rms_norm_4608_eligibility_and_hygiene_cpu() -> None:
    """Verify H=4608 CuTe forward/fused-add eligibility gates, zero-copy views, and hygiene contracts."""
    import ast
    from pathlib import Path

    from invariant_kernel.kernels.common import rms_norm as common_rms

    x = torch.zeros((4, 4608), dtype=torch.bfloat16)
    r = torch.zeros((4, 4608), dtype=torch.bfloat16)
    e = torch.zeros((4, 4608), dtype=torch.bfloat16)
    out = torch.zeros((4, 4608), dtype=torch.bfloat16)
    added = torch.zeros((4, 4608), dtype=torch.bfloat16)
    w_bf16 = torch.zeros((4608,), dtype=torch.bfloat16)
    w_f32 = torch.zeros((4608,), dtype=torch.float32)

    # Contiguous, BF16/FP32 weights, weightless, uniform-strided, and 3D aligned views are eligible.
    for w_arg in (w_bf16, w_f32, None):
        assert is_sm100_cute_rms_norm_4608_eligible(
            4608, x, w_arg, out, use_rsqrt=True, use_gemma_sum=True, heads=0, row_stride=4608, token_stride=0
        )
    assert is_sm100_cute_rms_norm_4608_eligible(
        4608, x, w_bf16, out, use_rsqrt=True, use_gemma_sum=True, heads=0, row_stride=4616, token_stride=0
    )
    assert is_sm100_cute_rms_norm_4608_eligible(
        4608, x, w_bf16, out, use_rsqrt=True, use_gemma_sum=True, heads=2, row_stride=5120, token_stride=12288
    )

    # Non-4608 widths, non-rsqrt, non-gemma-sum, unsupported dtypes, odd strides, and unaligned pointers fall back.
    for other_width in (128, 256, 512, 2048, 2560, 2816, 6144):
        assert not is_sm100_cute_rms_norm_4608_eligible(
            other_width, x, w_bf16, out, use_rsqrt=True, use_gemma_sum=True, heads=0, row_stride=other_width, token_stride=0
        )
    assert not is_sm100_cute_rms_norm_4608_eligible(
        4608, x, w_bf16, out, use_rsqrt=False, use_gemma_sum=True, heads=0, row_stride=4608, token_stride=0
    )
    assert not is_sm100_cute_rms_norm_4608_eligible(
        4608, x, w_bf16, out, use_rsqrt=True, use_gemma_sum=False, heads=0, row_stride=4608, token_stride=0
    )
    assert not is_sm100_cute_rms_norm_4608_eligible(
        4608, x.float(), w_bf16, out, use_rsqrt=True, use_gemma_sum=True, heads=0, row_stride=4608, token_stride=0
    )
    assert not is_sm100_cute_rms_norm_4608_eligible(
        4608, x, w_bf16, out[:, ::2], use_rsqrt=True, use_gemma_sum=True, heads=0, row_stride=4608, token_stride=0
    )
    backing = torch.zeros((4, 5120), dtype=torch.bfloat16)
    assert not is_sm100_cute_rms_norm_4608_eligible(
        4608, backing[:, 1:4609], w_bf16, out, use_rsqrt=True, use_gemma_sum=True, heads=0, row_stride=5120, token_stride=0
    )
    assert not is_sm100_cute_rms_norm_4608_eligible(
        4608, x, w_bf16, out, use_rsqrt=True, use_gemma_sum=True, heads=0, row_stride=4609, token_stride=0
    )
    assert not is_sm100_cute_rms_norm_4608_eligible(
        4608, x, w_bf16, out, use_rsqrt=True, use_gemma_sum=True, heads=0, row_stride=-4608, token_stride=0
    )
    assert not is_sm100_cute_rms_norm_4608_eligible(
        4608, x, w_bf16, out, use_rsqrt=True, use_gemma_sum=True, heads=2, row_stride=4608, token_stride=9217
    )
    assert not is_sm100_cute_rms_norm_4608_eligible(
        4608, x, torch.zeros((4608 * 2,), dtype=torch.bfloat16)[::2], out,
        use_rsqrt=True, use_gemma_sum=True, heads=0, row_stride=4608, token_stride=0,
    )
    assert not is_sm100_cute_rms_norm_4608_eligible(
        4608, x, torch.zeros((4608,), dtype=torch.float16), out,
        use_rsqrt=True, use_gemma_sum=True, heads=0, row_stride=4608, token_stride=0,
    )

    # Fused-add eligibility gates (with and without extra).
    for extra_arg in (None, e):
        assert is_sm100_cute_fused_add_rms_norm_4608_eligible(
            4608, x, r, w_bf16, extra_arg, out, added,
            use_rsqrt=True, use_gemma_sum=True, x_rs=4608, r_rs=4608, e_rs=4608,
        )
    assert not is_sm100_cute_fused_add_rms_norm_4608_eligible(
        4608, x, r.float(), w_bf16, None, out, added,
        use_rsqrt=True, use_gemma_sum=True, x_rs=4608, r_rs=4608, e_rs=4608,
    )
    assert not is_sm100_cute_fused_add_rms_norm_4608_eligible(
        4608, x, backing[:, 1:4609], w_bf16, None, out, added,
        use_rsqrt=True, use_gemma_sum=True, x_rs=4608, r_rs=5120, e_rs=4608,
    )
    assert not is_sm100_cute_fused_add_rms_norm_4608_eligible(
        4608, x, r, w_bf16, backing[:, 1:4609], out, added,
        use_rsqrt=True, use_gemma_sum=True, x_rs=4608, r_rs=4608, e_rs=5120,
    )
    assert not is_sm100_cute_fused_add_rms_norm_4608_eligible(
        4608, x, r, w_bf16, None, out, added[:, ::2],
        use_rsqrt=True, use_gemma_sum=True, x_rs=4608, r_rs=4608, e_rs=4608,
    )
    assert not is_sm100_cute_fused_add_rms_norm_4608_eligible(
        4608, x, r, w_bf16, e, out, added,
        use_rsqrt=True, use_gemma_sum=True, x_rs=4608, r_rs=4608, e_rs=-4608,
    )

    # Zero-copy base-pointer anchoring view across 1D, 2D strided, and 3D strided layouts.
    v1d = common_rms._as_base_2d_view_4608(torch.zeros((4608,), dtype=torch.bfloat16))
    assert v1d.shape == (1, 4608) and v1d.stride() == (4608, 1)
    x_slice = backing[:, 8:4616]
    v2d = common_rms._as_base_2d_view_4608(x_slice)
    assert v2d.shape == (1, 4608) and v2d.data_ptr() == x_slice.data_ptr()
    b3d = torch.zeros((4, 12288), dtype=torch.bfloat16)
    x3d = b3d.as_strided((4, 2, 4608), (12288, 5120, 1), 64)
    v3d = common_rms._as_base_2d_view_4608(x3d)
    assert v3d.shape == (1, 4608) and v3d.data_ptr() == x3d.data_ptr()

    # AST/hygiene contract: zero inline PTX in rms_norm.py, zero env knobs, lazy cutlass import, exported precompile.
    src_path = Path(common_rms.__file__)
    src_text = src_path.read_text(encoding="utf-8")
    assert "inline_asm" not in src_text
    assert "os.environ" not in src_text and "os.getenv" not in src_text
    tree = ast.parse(src_text)
    top_imports = [
        n for n in tree.body if isinstance(n, (ast.Import, ast.ImportFrom))
    ]
    for node in top_imports:
        if isinstance(node, ast.Import):
            assert all(not a.name.startswith("cutlass") for a in node.names)
        else:
            assert not (node.module or "").startswith("cutlass")
    assert "precompile_sm100_rms_norm_4608" in common_rms.__all__
    assert callable(precompile_sm100_rms_norm_4608)


@_REQUIRE_SM100
def test_sm100_cute_rms_norm_4608_route_zero_ulp_and_cudagraph(monkeypatch) -> None:
    """Verify H=4608 CuTe forward & fused-add route natively, match 0-ULP P-D-F, 320K int64, and CUDA Graph."""
    from invariant_kernel.kernels.common import rms_norm as common_rms

    orig_triton_fwd = common_rms._sm100_rms_norm_resident_fast
    orig_triton_fa = common_rms._sm100_fused_add_rms_norm_resident_fast

    def _forbid_triton_fwd(*args, **kwargs):
        raise AssertionError("Unexpected fallback to Triton _sm100_rms_norm_resident_fast on aligned H=4608")

    def _forbid_triton_fa(*args, **kwargs):
        raise AssertionError(
            "Unexpected fallback to Triton _sm100_fused_add_rms_norm_resident_fast on aligned H=4608"
        )

    monkeypatch.setattr(common_rms, "_sm100_rms_norm_resident_fast", _forbid_triton_fwd)
    monkeypatch.setattr(common_rms, "_sm100_fused_add_rms_norm_resident_fast", _forbid_triton_fa)

    torch.manual_seed(913)
    eps = 1e-6
    width = 4608
    x_full = torch.randn((4096, width), device="cuda", dtype=torch.bfloat16)

    # 1. Exact 0-ULP P-D-F self-invariance & FP32 fidelity across BF16 W, FP32 W, weightless, and zero_centered.
    for w_dtype in (torch.bfloat16, torch.float32, None):
        w = None if w_dtype is None else (torch.randn((width,), device="cuda", dtype=w_dtype) * 0.25 + 1.0)
        for zc in ((False,) if w is None else (False, True)):
            y_full = sm100_rms_norm_forward(x_full, w, eps, zero_centered=zc)
            for m in (1, 7, 17, 65, 129, 256, 257, 1025):
                y_sub = sm100_rms_norm_forward(x_full[:m], w, eps, zero_centered=zc)
                assert _diff_bits(y_sub, y_full[:m]) == 0, (w_dtype, zc, m)
                if m in (1, 17, 257):
                    y_mid = sm100_rms_norm_forward(x_full[513 : 513 + m], w, eps, zero_centered=zc)
                    assert _diff_bits(y_mid, y_full[513 : 513 + m]) == 0, (w_dtype, zc, m, "mid")
            xf = x_full[:128].float()
            y_ref = xf * torch.rsqrt(xf.square().mean(dim=-1, keepdim=True) + eps)
            if w is not None:
                wf = (1.0 + w.float()) if zc else w.float()
                y_ref = y_ref * wf
            mae, _, cos = _metrics(y_full[:128], y_ref)
            assert mae <= 3e-3 and cos >= 0.99999, (w_dtype, zc, mae, cos)

    # 2. Zero-copy uniform-strided & 3D [T, HEADS, 4608] views (zero .contiguous() copies, 0-ULP vs contiguous).
    w_bf16 = torch.randn((width,), device="cuda", dtype=torch.bfloat16) * 0.2 + 1.0
    contig_calls: list[int] = []
    orig_contiguous = torch.Tensor.contiguous

    def _spy_contiguous(self, *args, **kwargs):
        if self.numel() > width:
            contig_calls.append(self.numel())
        return orig_contiguous(self, *args, **kwargs)

    b_2d = torch.randn((65, 5120), device="cuda", dtype=torch.bfloat16)
    x_2d_s = b_2d[:, 16 : 16 + width]
    b_3d = torch.randn((33, 12288), device="cuda", dtype=torch.bfloat16)
    x_3d_s = b_3d.as_strided((33, 2, width), (12288, 5120, 1), 64)
    torch.Tensor.contiguous = _spy_contiguous
    try:
        y_2d_s = sm100_rms_norm_forward(x_2d_s, w_bf16, eps)
        y_3d_s = sm100_rms_norm_forward(x_3d_s, w_bf16, eps)
    finally:
        torch.Tensor.contiguous = orig_contiguous
    assert contig_calls == [], f"unexpected .contiguous() copy on aligned strided H=4608: {contig_calls}"
    assert _diff_bits(y_2d_s, sm100_rms_norm_forward(x_2d_s.contiguous(), w_bf16, eps)) == 0
    assert _diff_bits(y_3d_s, sm100_rms_norm_forward(x_3d_s.contiguous(), w_bf16, eps)) == 0

    # 3. Fused-add H=4608 exact 0-ULP parity with standalone H=4608 across extra=None / extra=tensor.
    r_full = torch.randn((1025, width), device="cuda", dtype=torch.bfloat16)
    e_full = torch.randn((1025, width), device="cuda", dtype=torch.bfloat16)
    w_f32 = torch.randn((width,), device="cuda", dtype=torch.float32) * 0.2 + 1.0
    for w_arg in (w_bf16, w_f32, None):
        for zc in ((False,) if w_arg is None else (False, True)):
            for m in (1, 17, 257, 1025):
                for use_extra in (False, True):
                    ex = e_full[:m] if use_extra else None
                    y_fa, add_fa = sm100_fused_add_rms_norm_forward(
                        x_full[:m], r_full[:m], w_arg, eps, extra=ex, zero_centered=zc
                    )
                    add_ref = (
                        ((x_full[:m] + ex).bfloat16() + r_full[:m]).bfloat16()
                        if ex is not None
                        else (x_full[:m] + r_full[:m]).bfloat16()
                    )
                    y_ref = sm100_rms_norm_forward(add_ref, w_arg, eps, zero_centered=zc)
                    assert _diff_bits(add_fa, add_ref) == 0, (w_arg is not None, zc, m, use_extra)
                    assert _diff_bits(y_fa, y_ref) == 0, (w_arg is not None, zc, m, use_extra)

    # 4. Zero-host-sync + changed-input CUDA Graph 0-ULP replay (fwd BF16/FP32/weightless/3D & fused-add).
    xa = torch.randn((257, width), device="cuda", dtype=torch.bfloat16)
    xb = torch.randn((257, width), device="cuda", dtype=torch.bfloat16)
    ra = torch.randn((257, width), device="cuda", dtype=torch.bfloat16)
    rb = torch.randn((257, width), device="cuda", dtype=torch.bfloat16)
    ea = torch.randn((257, width), device="cuda", dtype=torch.bfloat16)
    eb = torch.randn((257, width), device="cuda", dtype=torch.bfloat16)
    wa_b = torch.randn((width,), device="cuda", dtype=torch.bfloat16)
    wb_b = torch.randn((width,), device="cuda", dtype=torch.bfloat16)

    assert_zero_host_sync(lambda x, w: sm100_rms_norm_forward(x, w, eps), xa, wa_b)
    assert_cuda_graph_changed_input_0ulp(
        lambda x, w: sm100_rms_norm_forward(x, w, eps),
        (xa, wa_b),
        (xb, wb_b),
        label="sm100_cute_rms_norm_4608_fwd_bf16",
    )
    assert_zero_host_sync(lambda x, r, e, w: sm100_fused_add_rms_norm_forward(x, r, w, eps, extra=e), xa, ra, ea, wa_b)
    assert_cuda_graph_changed_input_0ulp(
        lambda x, r, e, w: sm100_fused_add_rms_norm_forward(x, r, w, eps, extra=e),
        (xa, ra, ea, wa_b),
        (xb, rb, eb, wb_b),
        label="sm100_cute_fused_add_rms_norm_4608_extra",
    )

    # 5. M=327,680 (320K -> 2.81 GiB > 2^31 bytes) Int64 addressing & tail 0-ULP parity.
    t_320k = 327680
    x_320k = torch.randn((t_320k, width), device="cuda", dtype=torch.bfloat16)
    y_320k = sm100_rms_norm_forward(x_320k, w_bf16, eps)
    assert _diff_bits(sm100_rms_norm_forward(x_320k[:16].contiguous(), w_bf16, eps), y_320k[:16]) == 0
    assert _diff_bits(sm100_rms_norm_forward(x_320k[-16:].contiguous(), w_bf16, eps), y_320k[-16:]) == 0
    del x_320k, y_320k

    # 6. Restore Triton fallback: verify unaligned offset fallback + direct parity vs Triton 3.8+.
    monkeypatch.setattr(common_rms, "_sm100_rms_norm_resident_fast", orig_triton_fwd)
    monkeypatch.setattr(common_rms, "_sm100_fused_add_rms_norm_resident_fast", orig_triton_fa)
    x_unaligned = b_2d[:, 1 : 1 + width]
    y_u = sm100_rms_norm_forward(x_unaligned, w_bf16, eps)
    xf_u = x_unaligned.float()
    y_u_ref = xf_u * torch.rsqrt(xf_u.square().mean(dim=-1, keepdim=True) + eps) * w_bf16.float()
    assert _metrics(y_u, y_u_ref)[2] >= 0.99999

    x_cmp = x_full[:64].contiguous()
    y_cute = sm100_rms_norm_forward(x_cmp, w_bf16, eps)
    y_triton = torch.empty_like(x_cmp)
    orig_triton_fwd[(64,)](
        x_cmp, w_bf16, y_triton, float(eps), width, 0,
        H=width, HAS_WEIGHT=True, B=8192, ZERO_CENTERED=False,
        USE_RSQRT=True, USE_GEMMA_SUM=True, IS_CONTIG=True,
        HEADS=0, USE_INT32=True, EVICT_W=False, num_warps=8,
    )
    triton_ver = tuple(int(p) for p in triton.__version__.split(".")[:2])
    if triton_ver >= (3, 8):
        assert _diff_bits(y_cute, y_triton) == 0, "H=4608 CuTe must match Triton 3.8+ 5-slice tree at 0-ULP"
    else:
        assert _metrics(y_cute, y_triton)[2] >= 0.999999
        max_ulp = int((y_cute.view(torch.int16).int() - y_triton.view(torch.int16).int()).abs().max().item())
        assert max_ulp <= 1, f"H=4608 CuTe vs Triton 3.7 max_ulp={max_ulp}"
