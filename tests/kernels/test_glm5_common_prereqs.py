# Copyright (c) 2026 ByteDance Ltd. and/or its affiliates
# SPDX-License-Identifier: MIT

"""Gate 1/2 verification for GLM-5.3 `kernels/common/` prerequisites.

Covers:
- `common/rms_norm.py`: GLM-5.3 `D=6144` (`B=8192`, ordered 6x1024 tile reduction)
  forward, fused-add forward, and Triton backward, `D=512`/`2048` LoRA widths,
  fail-closed width validation, and `0-ULP` regression checks on `D=2560`/`2816`.
- `common/logprob/{sm100_selected,selected_backward,softmax_backward}.py`:
  GLM-5.3 `V=154880` (`152 = 76*2 = 19*8` split-tile fast path & unsplit `0-ULP`
  parity, tempered forward, first-order VJP, exact Gluon native VJP, and fast
  2-pass online VJP + tempered VJP), general positive vocab sizes, and `0-ULP`
  regression checks on Qwen `V=248320`.
"""

from __future__ import annotations

import pytest
import torch
import torch.nn.functional as F

from _shared.cuda import has_sm100 as _has_sm100
from _shared.numerics import (
    assert_cuda_graph_changed_input_0ulp,
    assert_zero_host_sync,
    assert_zero_ulp,
    diff_bits as _diff_bits,
)
from invariant_kernel.kernels.common.logprob.selected_backward import (
    selected_logprob_first_order_vjp,
)
from invariant_kernel.kernels.common.logprob.sm100_selected import (
    DEFAULT_SPLIT_MAX_ROWS,
    GLM5_VOCAB_SIZE,
    QWEN_VOCAB_SIZE,
    _SPLIT_TILE_CONFIGS,
    launch_sm100_selected_logprobs,
    launch_sm100_tempered_selected_logprobs,
)
from invariant_kernel.kernels.common.logprob.softmax_backward import (
    selected_logprob_logits_vjp,
    selected_logprob_logits_vjp_fast,
    selected_logprob_tempered_vjp_fast,
)
from invariant_kernel.kernels.common.rms_norm import (
    SM100_RMS_NORM_WIDTHS,
    sm100_fused_add_rms_norm_forward,
    sm100_rms_norm_backward,
    sm100_rms_norm_forward,
)
from invariant_kernel.kernels.common.rms_norm_cute_bwd import (
    is_sm100_cute_rms_norm_bwd_eligible,
)

_REQUIRE_SM100 = pytest.mark.skipif(not _has_sm100(), reason="SM100 CUDA required")


def _cosine(a: torch.Tensor, b: torch.Tensor) -> float:
    return float(
        F.cosine_similarity(a.float().reshape(1, -1), b.float().reshape(1, -1)).item()
    )


def _rms_norm_fp64_oracle(
    x: torch.Tensor,
    weight: torch.Tensor | None,
    grad_out: torch.Tensor,
    eps: float,
    *,
    zero_centered: bool = False,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor | None]:
    with torch.enable_grad():
        x64 = x.detach().to(torch.float64).requires_grad_(True)
        w64 = (
            None
            if weight is None
            else weight.detach().to(torch.float64).requires_grad_(True)
        )
        inv = torch.rsqrt(x64.pow(2).mean(dim=-1, keepdim=True) + eps)
        y64 = x64 * inv
        if w64 is not None:
            y64 = y64 * ((1.0 + w64) if zero_centered else w64)
        inputs = (x64,) if w64 is None else (x64, w64)
        grads = torch.autograd.grad(y64, inputs, grad_out.to(torch.float64))
    dx = grads[0]
    dw = None if w64 is None else grads[1]
    return y64, dx, dw


def _native_selected_vjp(
    logits: torch.Tensor,
    labels: torch.Tensor,
    grad_selected: torch.Tensor,
) -> torch.Tensor:
    probs = torch.softmax(logits.float(), dim=-1)
    out = -probs * grad_selected[:, None]
    out.scatter_add_(1, labels.long()[:, None], grad_selected[:, None])
    return out.to(logits.dtype)


def _native_tempered_vjp_fp64(
    logits: torch.Tensor,
    labels: torch.Tensor,
    grad_selected: torch.Tensor,
    temperatures: torch.Tensor,
) -> torch.Tensor:
    inv_t = 1.0 / temperatures.to(torch.float64)[:, None]
    scaled = logits.to(torch.float64) * inv_t
    probs = torch.softmax(scaled, dim=-1)
    g_scaled = grad_selected.to(torch.float64)[:, None] * inv_t
    out = -probs * g_scaled
    out.scatter_add_(1, labels.long()[:, None], g_scaled)
    out = torch.where(torch.isneginf(logits), torch.zeros_like(out), out)
    return out


# ============================================================================
# 1. Pure CPU Contract & Fail-Closed Validation Tests
# ============================================================================


def test_rms_norm_widths_and_fail_closed_validation_cpu() -> None:
    assert {128, 256, 512, 1280, 2048, 2560, 2816, 4608, 5120, 6144} <= set(SM100_RMS_NORM_WIDTHS)

    # D=6144 must NOT claim CuTe SM100 backward eligibility (falls back cleanly to Triton).
    x6144 = torch.zeros((4, 6144), dtype=torch.bfloat16)
    w6144 = torch.zeros((6144,), dtype=torch.float32)
    assert not is_sm100_cute_rms_norm_bwd_eligible(
        6144, x6144, x6144, w6144, x6144, w6144, x_heads=0, g_heads=0, x_rs=6144, g_rs=6144
    )

    # Unsupported widths (both <= 4096, > 4096, > 8192, and 0-row) must raise ValueError.
    for bad_width in (64, 192, 1024, 3072, 4096, 8192, 8193, 12288):
        for rows in (0, 2):
            x_bad = torch.zeros((rows, bad_width), dtype=torch.bfloat16)
            w_bad = torch.ones((bad_width,), dtype=torch.bfloat16)
            with pytest.raises(ValueError, match="unsupported"):
                sm100_rms_norm_forward(x_bad, w_bad, 1e-6)
            with pytest.raises(ValueError, match="unsupported"):
                sm100_fused_add_rms_norm_forward(x_bad, x_bad, w_bad, 1e-6)
            with pytest.raises(ValueError, match="unsupported"):
                sm100_rms_norm_backward(
                    x_bad,
                    x_bad,
                    w_bad,
                    1e-6,
                    needs_input_grad=True,
                    needs_weight_grad=True,
                )

    x_0d = torch.tensor(1.0, dtype=torch.bfloat16)
    with pytest.raises(ValueError, match="1D"):
        sm100_rms_norm_forward(x_0d, None, 1e-6)
    with pytest.raises(ValueError, match="1D"):
        sm100_fused_add_rms_norm_forward(x_0d, x_0d, None, 1e-6)
    with pytest.raises(ValueError, match="1D"):
        sm100_rms_norm_backward(
            x_0d, x_0d, None, 1e-6, needs_input_grad=True, needs_weight_grad=False
        )


def test_logprob_constants_and_validation_cpu() -> None:
    assert QWEN_VOCAB_SIZE == 248_320
    assert GLM5_VOCAB_SIZE == 154_880

    # Exact split-tile divisibility for both Qwen and GLM-5.3.
    q_tiles, q_sg, q_st, q_sp, q_lg, q_lt, q_lp = _SPLIT_TILE_CONFIGS[QWEN_VOCAB_SIZE]
    assert (q_tiles, q_sg, q_st, q_sp, q_lg, q_lt, q_lp) == (243, 81, 3, 128, 27, 9, 32)
    assert q_sg * q_st == q_tiles and q_lg * q_lt == q_tiles

    g_tiles, g_sg, g_st, g_sp, g_lg, g_lt, g_lp = _SPLIT_TILE_CONFIGS[GLM5_VOCAB_SIZE]
    assert (g_tiles, g_sg, g_st, g_sp, g_lg, g_lt, g_lp) == (152, 76, 2, 128, 19, 8, 32)
    assert g_sg * g_st == g_tiles and g_lg * g_lt == g_tiles

    # CPU / zero-vocab validation checks.
    with pytest.raises(ValueError, match="CUDA FP32"):
        selected_logprob_first_order_vjp(
            torch.empty(1, GLM5_VOCAB_SIZE),
            torch.zeros(1, dtype=torch.long),
            torch.ones(1),
            torch.float32,
        )
    with pytest.raises(ValueError, match="CUDA BF16/FP32"):
        selected_logprob_logits_vjp(
            torch.empty(1, GLM5_VOCAB_SIZE),
            torch.zeros(1, dtype=torch.long),
            torch.ones(1),
        )
    with pytest.raises(ValueError, match="CUDA BF16/FP32"):
        selected_logprob_logits_vjp_fast(
            torch.empty(1, GLM5_VOCAB_SIZE),
            torch.zeros(1, dtype=torch.long),
            torch.ones(1),
        )
    with pytest.raises(ValueError, match="CUDA BF16/FP32"):
        selected_logprob_tempered_vjp_fast(
            torch.empty(1, GLM5_VOCAB_SIZE),
            torch.zeros(1, dtype=torch.long),
            torch.ones(1),
            torch.ones(1),
        )


# ============================================================================
# 2. SM100 GPU RMSNorm Tests (D=512, 2048, 6144 + Regression D=2560, 2816)
# ============================================================================


@pytest.mark.gpu
@pytest.mark.sm100
@_REQUIRE_SM100
@pytest.mark.parametrize("width", [512, 2048, 6144])
def test_rms_norm_glm5_widths_0ulp_and_backward(width: int) -> None:
    dev = torch.device("cuda")
    torch.manual_seed(5300 + width)
    eps = 1e-5 if width == 6144 else 1e-6

    max_t = 4097
    x_full = torch.randn((max_t, width), device=dev, dtype=torch.bfloat16)
    w_bf16 = torch.randn((width,), device=dev, dtype=torch.bfloat16)
    w_fp32 = w_bf16.float()

    # 1. Forward 0-ULP across T=1, 17, 513, 4097 + zero NaNs + FP64 accuracy (incl. tail [4096:6144]).
    y_full = sm100_rms_norm_forward(
        x_full, w_bf16, eps, zero_centered=False, use_rsqrt=True, use_gemma_sum=True
    )
    assert torch.isfinite(y_full).all(), f"non-finite values in forward for D={width}"
    for t in (1, 17, 513, 4097):
        y_t = sm100_rms_norm_forward(
            x_full[:t].contiguous(),
            w_bf16,
            eps,
            zero_centered=False,
            use_rsqrt=True,
            use_gemma_sum=True,
        )
        assert _diff_bits(y_t, y_full[:t]) == 0, f"D={width} forward 0-ULP drift at T={t}"

    # Row-relocation invariance and BF16 vs FP32 weight parity (exact for BF16 values promoted to FP32).
    y_mid = sm100_rms_norm_forward(
        x_full[257:274].contiguous(),
        w_fp32,
        eps,
        zero_centered=False,
        use_rsqrt=True,
        use_gemma_sum=True,
    )
    assert _diff_bits(y_mid, y_full[257:274]) == 0

    # Weightless forward parity.
    y_wl_full = sm100_rms_norm_forward(
        x_full[:513].contiguous(),
        None,
        eps,
        zero_centered=False,
        use_rsqrt=True,
        use_gemma_sum=True,
    )
    y_wl_1 = sm100_rms_norm_forward(
        x_full[:1].contiguous(),
        None,
        eps,
        zero_centered=False,
        use_rsqrt=True,
        use_gemma_sum=True,
    )
    assert torch.isfinite(y_wl_full).all()
    assert _diff_bits(y_wl_1, y_wl_full[:1]) == 0

    # 2. Fused residual-add + RMSNorm matches separate add + sm100_rms_norm_forward at 0-ULP.
    r_full = torch.randn((513, width), device=dev, dtype=torch.bfloat16)
    e_full = torch.randn((513, width), device=dev, dtype=torch.bfloat16)
    for t in (1, 17, 513):
        for extra in (None, e_full[:t].contiguous()):
            y_fa, added_fa = sm100_fused_add_rms_norm_forward(
                x_full[:t].contiguous(),
                r_full[:t].contiguous(),
                w_bf16,
                eps,
                extra=extra,
                zero_centered=False,
                use_rsqrt=True,
                use_gemma_sum=True,
            )
            added_ref = (
                ((x_full[:t] + extra).bfloat16() + r_full[:t]).bfloat16()
                if extra is not None
                else (x_full[:t] + r_full[:t]).bfloat16()
            )
            y_ref = sm100_rms_norm_forward(
                added_ref, w_bf16, eps, zero_centered=False, use_rsqrt=True, use_gemma_sum=True
            )
            assert _diff_bits(added_fa, added_ref) == 0
            assert _diff_bits(y_fa, y_ref) == 0

    # 3. Forward & backward fidelity vs FP64 oracle across T=1, 17, 513, 4097.
    for t in (1, 17, 513, 4097):
        x_t = x_full[:t].contiguous()
        g_t = torch.randn_like(x_t) / (t ** 0.5)
        y_ref64, dx_ref64, dw_ref64 = _rms_norm_fp64_oracle(
            x_t, w_fp32, g_t, eps, zero_centered=False
        )
        assert _cosine(y_full[:t], y_ref64) > 0.99999
        assert (y_full[:t].float() - y_ref64.float()).abs().max().item() < 5e-2
        if width == 6144:
            # Explicitly check tail columns [4096:6144] that previously truncated/NaN'd.
            tail_err = (y_full[:t, 4096:].float() - y_ref64[:, 4096:].float()).abs().max().item()
            assert tail_err < 5e-2, f"D=6144 tail error too high: {tail_err}"

        dx, dw = sm100_rms_norm_backward(
            x_t,
            g_t,
            w_fp32,
            eps,
            needs_input_grad=True,
            needs_weight_grad=True,
            zero_centered=False,
        )
        assert dx is not None and dw is not None
        assert torch.isfinite(dx).all() and torch.isfinite(dw).all()
        assert _cosine(dx, dx_ref64) > 0.99995
        assert _cosine(dw, dw_ref64) > 0.99995
        if width == 6144:
            assert _cosine(dx[:, 4096:], dx_ref64[:, 4096:]) > 0.99995
            assert _cosine(dw[4096:], dw_ref64[4096:]) > 0.99995

    # Selective grad flags + weightless backward + BF16 weight backward on T=17.
    x17 = x_full[:17].contiguous()
    g17 = torch.randn_like(x17)
    dx_only, dw_none = sm100_rms_norm_backward(
        x17, g17, w_bf16, eps, needs_input_grad=True, needs_weight_grad=False
    )
    assert dx_only is not None and dw_none is None and torch.isfinite(dx_only).all()
    dx_none, dw_only = sm100_rms_norm_backward(
        x17, g17, w_bf16, eps, needs_input_grad=False, needs_weight_grad=True
    )
    assert dx_none is None and dw_only is not None and torch.isfinite(dw_only).all()
    dx_wl, dw_wl = sm100_rms_norm_backward(
        x17, g17, None, eps, needs_input_grad=True, needs_weight_grad=False
    )
    assert dx_wl is not None and dw_wl is None and torch.isfinite(dx_wl).all()
    assert sm100_rms_norm_backward(
        x17, g17, w_bf16, eps, needs_input_grad=False, needs_weight_grad=False
    ) == (None, None)


@pytest.mark.gpu
@pytest.mark.sm100
@_REQUIRE_SM100
def test_rms_norm_d6144_cudagraph_zero_sync_and_fail_closed_gpu() -> None:
    dev = torch.device("cuda")
    torch.manual_seed(6144)
    eps = 1e-5

    x_a = torch.randn((129, 6144), device=dev, dtype=torch.bfloat16)
    r_a = torch.randn((129, 6144), device=dev, dtype=torch.bfloat16)
    g_a = torch.randn((129, 6144), device=dev, dtype=torch.bfloat16)
    w_a = torch.randn((6144,), device=dev, dtype=torch.bfloat16)
    wf_a = w_a.float()

    x_b = torch.randn((129, 6144), device=dev, dtype=torch.bfloat16)
    r_b = torch.randn((129, 6144), device=dev, dtype=torch.bfloat16)
    g_b = torch.randn((129, 6144), device=dev, dtype=torch.bfloat16)
    w_b = torch.randn((6144,), device=dev, dtype=torch.bfloat16)
    wf_b = w_b.float()

    def _fwd(x, w):
        return sm100_rms_norm_forward(
            x, w, eps, zero_centered=False, use_rsqrt=True, use_gemma_sum=True
        )

    def _fused(x, r, w):
        return sm100_fused_add_rms_norm_forward(
            x, r, w, eps, zero_centered=False, use_rsqrt=True, use_gemma_sum=True
        )

    def _bwd(x, g, w):
        return sm100_rms_norm_backward(
            x, g, w, eps, needs_input_grad=True, needs_weight_grad=True, zero_centered=False
        )

    assert_zero_host_sync(_fwd, x_a, w_a)
    assert_cuda_graph_changed_input_0ulp(_fwd, (x_a, w_a), (x_b, w_b), label="rms_norm_d6144_fwd")

    assert_zero_host_sync(_fused, x_a, r_a, w_a)
    assert_cuda_graph_changed_input_0ulp(
        _fused, (x_a, r_a, w_a), (x_b, r_b, w_b), label="rms_norm_d6144_fused_add"
    )

    assert_zero_host_sync(_bwd, x_a, g_a, wf_a)
    assert_cuda_graph_changed_input_0ulp(
        _bwd, (x_a, g_a, wf_a), (x_b, g_b, wf_b), label="rms_norm_d6144_bwd"
    )

    # Fail-closed GPU checks on unsupported widths.
    for bad_w in (3072, 4096, 8192, 12288):
        x_bad = torch.randn((4, bad_w), device=dev, dtype=torch.bfloat16)
        w_bad = torch.ones((bad_w,), device=dev, dtype=torch.bfloat16)
        with pytest.raises(ValueError, match="unsupported"):
            sm100_rms_norm_forward(x_bad, w_bad, eps)
        with pytest.raises(ValueError, match="unsupported"):
            sm100_rms_norm_backward(
                x_bad, x_bad, w_bad, eps, needs_input_grad=True, needs_weight_grad=True
            )


@pytest.mark.gpu
@pytest.mark.sm100
@_REQUIRE_SM100
@pytest.mark.parametrize(
    "width,zero_centered,use_rsqrt",
    [(2560, True, True), (2816, False, False)],
)
def test_rms_norm_existing_widths_regression_0ulp(
    width: int,
    zero_centered: bool,
    use_rsqrt: bool,
) -> None:
    """Ensure D=2560 (Qwen3.8) and D=2816 (Gemma 4) remain 0-ULP bit-identical."""
    dev = torch.device("cuda")
    torch.manual_seed(7000 + width)
    eps = 1e-6

    x_full = torch.randn((4097, width), device=dev, dtype=torch.bfloat16)
    w = torch.randn((width,), device=dev, dtype=torch.bfloat16)

    y_full = sm100_rms_norm_forward(
        x_full, w, eps, zero_centered=zero_centered, use_rsqrt=use_rsqrt, use_gemma_sum=True
    )
    for t in (1, 17, 513, 4097):
        y_t = sm100_rms_norm_forward(
            x_full[:t].contiguous(),
            w,
            eps,
            zero_centered=zero_centered,
            use_rsqrt=use_rsqrt,
            use_gemma_sum=True,
        )
        assert _diff_bits(y_t, y_full[:t]) == 0

    g = torch.randn((257, width), device=dev, dtype=torch.bfloat16) / (257 ** 0.5)
    dx, dw = sm100_rms_norm_backward(
        x_full[:257].contiguous(),
        g,
        w.float(),
        eps,
        needs_input_grad=True,
        needs_weight_grad=True,
        zero_centered=zero_centered,
    )
    y_ref64, dx_ref64, dw_ref64 = _rms_norm_fp64_oracle(
        x_full[:257], w.float(), g, eps, zero_centered=zero_centered
    )
    assert _cosine(y_full[:257], y_ref64) > 0.99999
    assert dx is not None and dw is not None
    assert _cosine(dx, dx_ref64) > 0.99995
    assert _cosine(dw, dw_ref64) > 0.99995


# ============================================================================
# 3. SM100 GPU Logprob Forward & Backward Tests (V=154880 + Regression V=248320)
# ============================================================================


@pytest.mark.gpu
@pytest.mark.sm100
@_REQUIRE_SM100
@pytest.mark.parametrize("max_contiguous_4", [True, False])
def test_sm100_selected_logprobs_glm5_v154880_0ulp_all_regimes(
    max_contiguous_4: bool,
) -> None:
    """Verify V=154880 0-ULP across small split (<=64), large split (<=4096), and unsplit (>4096)."""
    dev = torch.device("cuda")
    torch.manual_seed(154880 + int(max_contiguous_4))
    vocab = GLM5_VOCAB_SIZE
    assert DEFAULT_SPLIT_MAX_ROWS == 4096

    max_rows = 4097
    logits_full = torch.randn((max_rows, vocab), device=dev, dtype=torch.bfloat16)
    # Exercise GLM-5.3 tail vocab mask [154856:154880] -> -inf.
    logits_full[:, 154856:] = float("-inf")
    ids_full = torch.randint(0, 154856, (max_rows,), device=dev, dtype=torch.int64)

    # 1. Scalar topk=1: rows=4097 uses unsplit 1-CTA/row; rows=1,17,64 use 76x2 split; rows=65,129,257 use 19x8 split.
    out_unsplit = torch.empty((max_rows,), device=dev, dtype=torch.float32)
    launch_sm100_selected_logprobs(
        logits_full,
        ids_full,
        out_unsplit,
        num_token_ids=1,
        max_contiguous_4=max_contiguous_4,
        scalar_topk=True,
    )
    assert torch.isfinite(out_unsplit).all()

    ws: dict[str, torch.Tensor] = {}
    for rows in (1, 17, 64, 65, 129, 257):
        out_r = torch.empty((rows,), device=dev, dtype=torch.float32)
        launch_sm100_selected_logprobs(
            logits_full[:rows].contiguous(),
            ids_full[:rows].contiguous(),
            out_r,
            num_token_ids=1,
            max_contiguous_4=max_contiguous_4,
            scalar_topk=True,
            workspace=ws,
        )
        assert _diff_bits(out_r, out_unsplit[:rows]) == 0, (
            f"V=154880 mc4={max_contiguous_4} scalar drift at rows={rows}"
        )

    # Precomputed row_max path must match 0-ULP.
    row_max_65 = logits_full[:65].float().max(dim=-1).values.contiguous()
    out_rm = torch.empty((65,), device=dev, dtype=torch.float32)
    launch_sm100_selected_logprobs(
        logits_full[:65].contiguous(),
        ids_full[:65].contiguous(),
        out_rm,
        num_token_ids=1,
        max_contiguous_4=max_contiguous_4,
        scalar_topk=True,
        precomputed_row_max=row_max_65,
        workspace=ws,
    )
    assert _diff_bits(out_rm, out_unsplit[:65]) == 0

    # Multi-token topk (num_token_ids=5, scalar_topk=False) across small/large/unsplit.
    ids_5 = torch.randint(0, 154856, (257, 5), device=dev, dtype=torch.int64)
    out_5_unsplit = torch.empty((257, 5), device=dev, dtype=torch.float32)
    launch_sm100_selected_logprobs(
        logits_full[:257].contiguous(),
        ids_5,
        out_5_unsplit,
        num_token_ids=5,
        max_contiguous_4=max_contiguous_4,
        scalar_topk=False,
        split_max_rows=0,
    )
    for rows in (1, 17, 64, 65, 257):
        out_5_r = torch.empty((rows, 5), device=dev, dtype=torch.float32)
        launch_sm100_selected_logprobs(
            logits_full[:rows].contiguous(),
            ids_5[:rows].contiguous(),
            out_5_r,
            num_token_ids=5,
            max_contiguous_4=max_contiguous_4,
            scalar_topk=False,
            workspace=ws,
        )
        assert _diff_bits(out_5_r, out_5_unsplit[:rows]) == 0

    # Gate 2 accuracy vs FP32 log_softmax reference.
    ref_17 = (
        F.log_softmax(logits_full[:17].float(), dim=-1)
        .gather(1, ids_full[:17, None])
        .squeeze(1)
    )
    assert (out_unsplit[:17] - ref_17).abs().max().item() < 1e-4

    # CUDA Graph capture + changed-input replay at rows=65 (large split) and rows=17 (small split).
    for rows in (17, 65):
        l_a = torch.randn((rows, vocab), device=dev, dtype=torch.bfloat16)
        i_a = torch.randint(0, vocab, (rows,), device=dev, dtype=torch.int64)
        l_b = torch.randn((rows, vocab), device=dev, dtype=torch.bfloat16)
        i_b = torch.randint(0, vocab, (rows,), device=dev, dtype=torch.int64)
        cg_ws: dict[str, torch.Tensor] = {}

        def _run(l_in, i_in):
            out = torch.empty((rows,), device=dev, dtype=torch.float32)
            return launch_sm100_selected_logprobs(
                l_in,
                i_in,
                out,
                num_token_ids=1,
                max_contiguous_4=max_contiguous_4,
                scalar_topk=True,
                workspace=cg_ws,
            )

        assert_zero_host_sync(_run, l_a, i_a)
        assert_cuda_graph_changed_input_0ulp(
            _run, (l_a, i_a), (l_b, i_b), label=f"sm100_selected_v154880_r{rows}"
        )


@pytest.mark.gpu
@pytest.mark.sm100
@_REQUIRE_SM100
def test_sm100_tempered_selected_logprobs_glm5_v154880_0ulp() -> None:
    dev = torch.device("cuda")
    torch.manual_seed(154881)
    vocab = GLM5_VOCAB_SIZE
    max_rows = 4097

    logits_full = torch.randn((max_rows, vocab), device=dev, dtype=torch.bfloat16)
    logits_full[:, 154856:] = float("-inf")
    ids_full = torch.randint(0, 154856, (max_rows,), device=dev, dtype=torch.int64)
    temps_full = (0.3 + 1.4 * torch.rand((max_rows,), device=dev, dtype=torch.float32)).contiguous()

    # rows=4097 exercises unsplit 1-CTA/row fallback.
    out_unsplit = torch.empty((max_rows,), device=dev, dtype=torch.float32)
    launch_sm100_tempered_selected_logprobs(logits_full, ids_full, temps_full, out_unsplit)
    assert torch.isfinite(out_unsplit).all()

    ws: dict[str, torch.Tensor] = {}
    for rows in (1, 17, 64, 65, 129, 257):
        out_r = torch.empty((rows,), device=dev, dtype=torch.float32)
        launch_sm100_tempered_selected_logprobs(
            logits_full[:rows].contiguous(),
            ids_full[:rows].contiguous(),
            temps_full[:rows].contiguous(),
            out_r,
            workspace=ws,
        )
        assert _diff_bits(out_r, out_unsplit[:rows]) == 0, (
            f"V=154880 tempered drift at rows={rows}"
        )

    ref_17 = (
        F.log_softmax(logits_full[:17].float() / temps_full[:17, None], dim=-1)
        .gather(1, ids_full[:17, None])
        .squeeze(1)
    )
    assert (out_unsplit[:17] - ref_17).abs().max().item() < 1e-4


@pytest.mark.gpu
@pytest.mark.sm100
@_REQUIRE_SM100
@pytest.mark.parametrize("dtype", [torch.bfloat16, torch.float32])
def test_logprob_vjp_glm5_v154880_all_kernels(dtype: torch.dtype) -> None:
    """Verify first_order_vjp, exact Gluon logits_vjp, fast online VJP, and tempered VJP at V=154880."""
    dev = torch.device("cuda")
    torch.manual_seed(154882 + (0 if dtype == torch.bfloat16 else 100))
    vocab = GLM5_VOCAB_SIZE

    ws: dict[str, torch.Tensor] = {}
    for rows in (1, 17, 65, 257):
        x = torch.randn((rows, vocab), device=dev, dtype=dtype)
        x[:, 154856:] = float("-inf")
        labels = torch.randint(0, 154856, (rows,), device=dev, dtype=torch.int64)
        grad = torch.randn((rows,), device=dev, dtype=torch.float32)
        temps = (0.4 + 1.2 * torch.rand((rows,), device=dev, dtype=torch.float32)).contiguous()

        ref = _native_selected_vjp(x, labels, grad)

        # 1. selected_logprob_first_order_vjp: exact 0-ULP vs native scatter_add.
        probs = torch.softmax(x.float(), dim=-1).contiguous()
        out_fo = selected_logprob_first_order_vjp(probs, labels, grad, dtype)
        assert_zero_ulp(out_fo, ref)
        if dtype == torch.float32:
            assert out_fo.data_ptr() == probs.data_ptr()

        # 2. selected_logprob_logits_vjp (Gluon exact native VJP): exact 0-ULP.
        if rows in (1, 17, 65):
            out_exact = selected_logprob_logits_vjp(x, labels, grad)
            assert_zero_ulp(out_exact, ref)

        # 3. selected_logprob_logits_vjp_fast: OOP == in-place, zero masked tail, cos > 0.99999.
        out_fast_oop = selected_logprob_logits_vjp_fast(x, labels, grad, workspace=ws)
        x_ip = x.clone()
        out_fast_ip = selected_logprob_logits_vjp_fast(x_ip, labels, grad, out=x_ip, workspace=ws)
        assert out_fast_ip.data_ptr() == x_ip.data_ptr()
        assert torch.isfinite(out_fast_oop).all()
        assert torch.count_nonzero(out_fast_oop[:, 154856:]) == 0
        assert_zero_ulp(out_fast_oop, out_fast_ip)
        assert _cosine(out_fast_oop, ref) > 0.99999

        # 4. selected_logprob_tempered_vjp_fast: OOP == in-place, zero masked tail, cos > 0.99999.
        ref_t64 = _native_tempered_vjp_fp64(x, labels, grad, temps)
        out_t_oop = selected_logprob_tempered_vjp_fast(x, labels, grad, temps, workspace=ws)
        x_tip = x.clone()
        out_t_ip = selected_logprob_tempered_vjp_fast(
            x_tip, labels, grad, temps, out=x_tip, workspace=ws
        )
        assert out_t_ip.data_ptr() == x_tip.data_ptr()
        assert torch.isfinite(out_t_oop).all()
        assert torch.count_nonzero(out_t_oop[:, 154856:]) == 0
        assert_zero_ulp(out_t_oop, out_t_ip)
        assert _cosine(out_t_oop, ref_t64) > 0.99999

    # 5. Alignment-dependent FP32/BF16 Gluon native VJP check at V=154880 (offsets 0, 1, 2, 3, 7).
    for offset in (0, 1, 2, 3, 7):
        storage = torch.randn((5 * vocab + offset,), device=dev, dtype=dtype)
        x_off = storage[offset:].view(5, vocab)
        x_off[:, 154856:] = float("-inf")
        lbl_off = torch.randint(0, 154856, (5,), device=dev, dtype=torch.int32)
        g_off = torch.randn((5,), device=dev, dtype=torch.float32)
        assert_zero_ulp(
            selected_logprob_logits_vjp(x_off, lbl_off, g_off),
            _native_selected_vjp(x_off, lbl_off, g_off),
        )


@pytest.mark.gpu
@pytest.mark.sm100
@_REQUIRE_SM100
def test_logprob_general_positive_vocab_and_qwen_v248320_regression() -> None:
    """Verify general vocab (V=1003) and exact Qwen V=248320 regression."""
    dev = torch.device("cuda")
    torch.manual_seed(248320)

    # 1. General non-aligned vocab V=1003 for selected_backward + fast VJP + tempered fast VJP.
    v_gen = 1003
    x_g = torch.randn((17, v_gen), device=dev, dtype=torch.bfloat16)
    l_g = torch.randint(0, v_gen, (17,), device=dev, dtype=torch.int64)
    g_g = torch.randn((17,), device=dev, dtype=torch.float32)
    t_g = torch.full((17,), 0.7, device=dev, dtype=torch.float32)
    ref_g = _native_selected_vjp(x_g, l_g, g_g)
    probs_g = torch.softmax(x_g.float(), dim=-1).contiguous()
    assert_zero_ulp(
        selected_logprob_first_order_vjp(probs_g, l_g, g_g, torch.bfloat16), ref_g
    )
    ws: dict[str, torch.Tensor] = {}
    out_fg = selected_logprob_logits_vjp_fast(x_g, l_g, g_g, workspace=ws)
    assert torch.isfinite(out_fg).all() and _cosine(out_fg, ref_g) > 0.99995
    out_tg = selected_logprob_tempered_vjp_fast(x_g, l_g, g_g, t_g, workspace=ws)
    assert torch.isfinite(out_tg).all() and _cosine(
        out_tg, _native_tempered_vjp_fp64(x_g, l_g, g_g, t_g)
    ) > 0.99995

    # 2. Qwen V=248320 regression: split (81x3 & 27x9) == unsplit 0-ULP + all VJP routes.
    vocab = QWEN_VOCAB_SIZE
    logits = torch.randn((129, vocab), device=dev, dtype=torch.bfloat16)
    logits[:, 248077:] = float("-inf")
    ids = torch.randint(0, 248077, (129,), device=dev, dtype=torch.int64)
    grad = torch.randn((129,), device=dev, dtype=torch.float32)
    temps = (0.5 + torch.rand((129,), device=dev, dtype=torch.float32)).contiguous()

    for mc4 in (True, False):
        unsplit = torch.empty((129,), device=dev, dtype=torch.float32)
        launch_sm100_selected_logprobs(
            logits, ids, unsplit, num_token_ids=1, max_contiguous_4=mc4, scalar_topk=True, split_max_rows=0
        )
        for rows in (1, 17, 64, 65, 129):
            split_out = torch.empty((rows,), device=dev, dtype=torch.float32)
            launch_sm100_selected_logprobs(
                logits[:rows].contiguous(),
                ids[:rows].contiguous(),
                split_out,
                num_token_ids=1,
                max_contiguous_4=mc4,
                scalar_topk=True,
                workspace=ws,
            )
            assert _diff_bits(split_out, unsplit[:rows]) == 0

    t_unsplit = torch.empty((129,), device=dev, dtype=torch.float32)
    launch_sm100_tempered_selected_logprobs(logits, ids, temps, t_unsplit, split_max_rows=0)
    for rows in (1, 17, 64, 65, 129):
        t_split = torch.empty((rows,), device=dev, dtype=torch.float32)
        launch_sm100_tempered_selected_logprobs(
            logits[:rows].contiguous(),
            ids[:rows].contiguous(),
            temps[:rows].contiguous(),
            t_split,
            workspace=ws,
        )
        assert _diff_bits(t_split, t_unsplit[:rows]) == 0

    # V=248320 VJP routes (split <=64 and single-CTA >64 Gluon exact, first_order, fast, tempered fast).
    for rows in (17, 65):
        ref_q = _native_selected_vjp(logits[:rows], ids[:rows], grad[:rows])
        assert_zero_ulp(
            selected_logprob_logits_vjp(logits[:rows], ids[:rows], grad[:rows]), ref_q
        )
        probs_q = torch.softmax(logits[:rows].float(), dim=-1).contiguous()
        assert_zero_ulp(
            selected_logprob_first_order_vjp(probs_q, ids[:rows], grad[:rows], torch.bfloat16),
            ref_q,
        )
        fast_q = selected_logprob_logits_vjp_fast(
            logits[:rows], ids[:rows], grad[:rows], workspace=ws
        )
        assert _cosine(fast_q, ref_q) > 0.99999
        tfast_q = selected_logprob_tempered_vjp_fast(
            logits[:rows], ids[:rows], grad[:rows], temps[:rows], workspace=ws
        )
        assert _cosine(
            tfast_q, _native_tempered_vjp_fp64(logits[:rows], ids[:rows], grad[:rows], temps[:rows])
        ) > 0.99999


@pytest.mark.gpu
@pytest.mark.sm100
@_REQUIRE_SM100
def test_glm5_prereqs_torch_compile_fullgraph_0ulp() -> None:
    """Verify TorchInductor fullgraph compilation preserves 0-ULP on D=6144 & V=154880."""
    dev = torch.device("cuda")
    torch.manual_seed(53154880)

    # 1. RMSNorm D=6144 under torch.compile(fullgraph=True).
    x = torch.randn((33, 6144), device=dev, dtype=torch.bfloat16)
    w = torch.randn((6144,), device=dev, dtype=torch.bfloat16)

    def _rms_fn(inp: torch.Tensor, weight: torch.Tensor) -> torch.Tensor:
        return sm100_rms_norm_forward(
            inp, weight, 1e-5, zero_centered=False, use_rsqrt=True, use_gemma_sum=True
        )

    compiled_rms = torch.compile(_rms_fn, fullgraph=True)
    assert_zero_ulp(compiled_rms(x, w), _rms_fn(x, w))

    # 2. V=154880 split-tile selected logprob + first-order VJP under torch.compile(fullgraph=True).
    logits = torch.randn((17, GLM5_VOCAB_SIZE), device=dev, dtype=torch.bfloat16)
    labels = torch.randint(0, GLM5_VOCAB_SIZE, (17,), device=dev, dtype=torch.int64)
    grad = torch.randn((17,), device=dev, dtype=torch.float32)

    def _lp_fn(l_in: torch.Tensor, ids_in: torch.Tensor) -> torch.Tensor:
        out = torch.empty((l_in.shape[0],), device=l_in.device, dtype=torch.float32)
        return launch_sm100_selected_logprobs(
            l_in, ids_in, out, num_token_ids=1, max_contiguous_4=False, scalar_topk=True
        )

    compiled_lp = torch.compile(_lp_fn, fullgraph=True)
    assert_zero_ulp(compiled_lp(logits, labels), _lp_fn(logits, labels))

    probs = torch.softmax(logits.float(), dim=-1).contiguous()
    compiled_vjp = torch.compile(
        lambda p, l, g: selected_logprob_first_order_vjp(p, l, g, torch.bfloat16),
        fullgraph=True,
    )
    assert_zero_ulp(
        compiled_vjp(probs, labels, grad),
        selected_logprob_first_order_vjp(probs, labels, grad, torch.bfloat16),
    )

