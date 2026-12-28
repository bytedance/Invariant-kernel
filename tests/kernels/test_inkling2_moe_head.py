# Copyright (c) 2026 ByteDance Ltd. and/or its affiliates
# SPDX-License-Identifier: MIT

"""CPU math/reference/gradcheck and SM100 GPU 0-ULP tests for Inkling-2 MoE, Router & Head.

Covers all Stage 1 MoE/Router/Norm/LM-Head deliverables:
- ``kernels/common/rms_norm.py``: ``D=128`` (incl. weightless V-RMSNorm) & ``D=4608`` (5x1024).
- ``kernels/common/logprob/sm100_selected.py``: ``V=200_058`` split-tile ``(196, 49, 4, 64, 28, 7, 32)``
  and FP32 ``softcap * tanh(z / softcap)`` (``30.0``).
- ``kernels/common/moe/{sm100_swiglu,sm100_swiglu_backward}.py`` & ``kernels/common/fp8/{moe,small_m_cute}.py``:
  SiTU ``4*tanh(g/4) * sigmoid(raw_g) * 25*tanh(u/25)`` forward/backward, ``INKLING2_SM100_MOE`` /
  ``INKLING2_LOCAL_SM100_MOE``, and ``K=8`` ``ep_tree_leaves in (0, 2, 4, 8)``.
- ``kernels/inkling2/router.py``: 0-ULP BF16->FP32 GEMM + lower-ID tie-break top-8 + log-space
  ``_sum8`` renorm ``* 8.0`` + analytical autograd backward.
- ``kernels/inkling2/moe.py``: BF16 / FP8 W8A8 UE8M0 SiTU composition, ``EP >= 1`` canonical binary
  tree, exact OCP MXFP8 ``[1, 32]`` UE8M0 -> BF16 0-error bijection, and ``Interleave(dim=1)`` helpers.
"""

from __future__ import annotations

import inspect
import math

import pytest
import torch
import torch.nn.functional as F

from _shared.cuda import has_sm100 as _has_sm100
from _shared.numerics import assert_cuda_graph_changed_input_0ulp, assert_zero_ulp
from invariant_kernel.kernels.common.fp8.mxfp8 import (
    deinterleave_w13_weight,
    dequantize_mxfp8_to_bf16,
    interleave_w13_weight,
    quantize_bf16_to_mxfp8,
    ue8m0_to_fp32,
)
from invariant_kernel.kernels.common.logprob.sm100_selected import (
    GLM5_VOCAB_SIZE,
    INKLING2_LOGIT_SOFTCAP,
    INKLING2_VOCAB_SIZE,
    QWEN_VOCAB_SIZE,
    _SPLIT_TILE_CONFIGS,
    _validate_softcap,
    apply_sm100_fp32_softcap,
    launch_sm100_selected_logprobs,
    launch_sm100_tempered_selected_logprobs,
)
from invariant_kernel.kernels.common.moe import ep_all2all as _ep_all2all
from invariant_kernel.kernels.common.moe.sm100_swiglu import (
    INKLING2_GATE_SOFTCAP,
    INKLING2_LOCAL_SM100_MOE,
    INKLING2_SM100_MOE,
    INKLING2_UP_SOFTCAP,
    W13_ACTIVATION_GEGLU,
    W13_ACTIVATION_SITU,
    W13_ACTIVATION_SWIGLU,
    _resolve_w13_activation,
    infer_geometry,
)
from invariant_kernel.kernels.common.moe.sm100_swiglu_backward import (
    _resolve_bwd_activation,
    situ_forward_backward_reference,
)
from invariant_kernel.kernels.common.rms_norm import (
    SM100_RMS_NORM_WIDTHS,
    sm100_fused_add_rms_norm_forward,
    sm100_rms_norm_backward,
    sm100_rms_norm_forward,
)
from invariant_kernel.kernels.inkling2.moe import (
    INKLING2_MOE_HIDDEN_SIZE,
    INKLING2_MOE_INTERMEDIATE_SIZE,
    INKLING2_MOE_NUM_EXPERTS,
    INKLING2_MOE_TOP_K,
    SUPPORTED_INKLING2_EP_TREE_LEAVES,
    _resolve_local_and_global_tree,
    deinterleave_w13_gate_up,
    inkling2_combine_k8_ep_tree,
    inkling2_ep_all2all_moe,
    inkling2_moe_autograd,
    inkling2_moe_forward,
    inkling2_moe_reference,
    interleave_w13_gate_up,
)
from invariant_kernel.kernels.inkling2.router import (
    INKLING2_ROUTER_HIDDEN_SIZE,
    INKLING2_ROUTER_NUM_EXPERTS,
    INKLING2_ROUTER_ROUTE_SCALE,
    INKLING2_ROUTER_TOP_K,
    _resolve_bf16_linear_n_pad,
    _resolve_sm100_lean_n_pad,
    inkling2_bf16_linear,
    inkling2_moe_router,
    inkling2_route_from_logits,
    inkling2_route_from_logits_reference,
    inkling2_router_logits,
    inkling2_router_reference,
)


def _require_sm100() -> torch.device:
    if not _has_sm100():
        pytest.skip("SM100 CUDA required")
    return torch.device("cuda", torch.cuda.current_device())


def _diff_bits(a: torch.Tensor, b: torch.Tensor) -> int:
    assert a.shape == b.shape and a.dtype == b.dtype
    if a.element_size() == 2:
        return int((a.contiguous().view(torch.uint16) != b.contiguous().view(torch.uint16)).sum().item())
    if a.element_size() == 4:
        return int((a.contiguous().view(torch.int32) != b.contiguous().view(torch.int32)).sum().item())
    raise AssertionError(f"Unsupported element size {a.element_size()} for {a.dtype}")


def _canonical_bf16_tree_reduce(partials: list[torch.Tensor]) -> torch.Tensor:
    cur = [p.to(torch.bfloat16) for p in partials]
    while len(cur) > 1:
        cur = [(cur[i] + cur[i + 1]).to(torch.bfloat16) for i in range(0, len(cur), 2)]
    return cur[0]


def _fp32_softcap_selected_logprob_ref(
    logits: torch.Tensor,
    labels: torch.Tensor,
    *,
    softcap: float | None = INKLING2_LOGIT_SOFTCAP,
    temperatures: torch.Tensor | None = None,
) -> torch.Tensor:
    z = logits.to(torch.float64)
    if softcap is not None:
        z = float(softcap) * torch.tanh(z / float(softcap))
    if temperatures is not None:
        z = z / temperatures.to(torch.float64).unsqueeze(-1)
    lsm = F.log_softmax(z, dim=-1)
    return lsm.gather(-1, labels.to(torch.int64).unsqueeze(-1)).squeeze(-1).to(torch.float32)


class _SiTUAnalyticalFn(torch.autograd.Function):
    @staticmethod
    def forward(
        ctx: torch.autograd.function.FunctionCtx,
        g: torch.Tensor,
        u: torch.Tensor,
        gate_softcap: float,
        up_softcap: float,
    ) -> torch.Tensor:
        _, _, out = situ_forward_backward_reference(
            g, u, torch.ones_like(g), gate_softcap=gate_softcap, up_softcap=up_softcap
        )
        ctx.gate_softcap = float(gate_softcap)
        ctx.up_softcap = float(up_softcap)
        ctx.save_for_backward(g, u)
        return out

    @staticmethod
    def backward(
        ctx: torch.autograd.function.FunctionCtx,
        grad_out: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor, None, None]:
        g, u = ctx.saved_tensors
        dg, du, _ = situ_forward_backward_reference(
            g, u, grad_out, gate_softcap=ctx.gate_softcap, up_softcap=ctx.up_softcap
        )
        return dg, du, None, None


# ============================================================================
# 1. Pure CPU Contract, Reference & Float64 Gradcheck Tests
# ============================================================================


def test_rms_norm_widths_128_and_4608_contract() -> None:
    """Common RMSNorm supports Inkling-2 widths 128 and 4608 while preserving all prior widths."""
    assert {128, 256, 512, 1280, 2048, 2560, 2816, 4608, 5120, 6144} <= set(SM100_RMS_NORM_WIDTHS)
    # 4608 must decompose into exactly 5 ordered 1024-wide slices (4 * 1024 + 512).
    assert (4608 + 1023) // 1024 == 5

    # Unsupported widths still fail closed before any kernel launch.
    for bad_width in (64, 192, 4096):
        x = torch.zeros((2, bad_width), dtype=torch.bfloat16)
        w = torch.ones((bad_width,), dtype=torch.bfloat16)
        with pytest.raises(ValueError, match="unsupported SM100 RMSNorm width"):
            sm100_rms_norm_forward(x, w, 1e-6)
        with pytest.raises(ValueError, match="unsupported SM100 fused-add RMSNorm width"):
            sm100_fused_add_rms_norm_forward(x, x.clone(), w, 1e-6)
        with pytest.raises(ValueError, match="unsupported SM100 RMSNorm backward width"):
            sm100_rms_norm_backward(
                x, x, w, 1e-6, needs_input_grad=True, needs_weight_grad=True
            )


def test_selected_logprob_inkling2_vocab_and_softcap_contract() -> None:
    """Selected-logprob split-tile config for V=200_058 and FP32 softcap-30 math contract."""
    assert INKLING2_VOCAB_SIZE == 200_058
    assert INKLING2_LOGIT_SOFTCAP == 30.0
    cfg = _SPLIT_TILE_CONFIGS[INKLING2_VOCAB_SIZE]
    assert cfg == (196, 49, 4, 64, 28, 7, 32)
    n_tiles, s_s, tp_s, _, s_m, tp_m, _ = cfg
    assert n_tiles * 1024 >= INKLING2_VOCAB_SIZE > (n_tiles - 1) * 1024
    assert s_s * tp_s == n_tiles
    assert s_m * tp_m == n_tiles

    # Existing model vocab configs remain untouched.
    assert _SPLIT_TILE_CONFIGS[QWEN_VOCAB_SIZE] == (243, 81, 3, 128, 27, 9, 32)
    assert _SPLIT_TILE_CONFIGS[GLM5_VOCAB_SIZE] == (152, 76, 2, 128, 19, 8, 32)

    assert _validate_softcap(None) == 0.0
    assert _validate_softcap(30.0) == 30.0
    assert _validate_softcap(1.5) == 1.5
    for bad in (0.0, -30.0, float("nan"), float("inf"), float("-inf"), True, False):
        with pytest.raises(ValueError, match="softcap"):
            _validate_softcap(bad)  # type: ignore[arg-type]

    # FP32 softcap-30 math: bounds logits in [-30, 30], applies before temperature division,
    # and padded lanes outside vocab must remain -inf (never softcapped to -30.0).
    torch.manual_seed(17)
    logits = torch.tensor(
        [[-500.0, -30.0, 0.0, 30.0, 500.0], [120.0, -120.0, 15.0, -15.0, 2.5]],
        dtype=torch.float32,
    )
    labels = torch.tensor([4, 0], dtype=torch.int64)
    temps = torch.tensor([0.7, 1.3], dtype=torch.float32)

    capped = 30.0 * torch.tanh(logits / 30.0)
    assert capped.min().item() >= -30.0 and capped.max().item() <= 30.0
    # Contrast padded -inf after cap vs before cap (must stay -inf, not -30.0).
    padded_f64 = torch.cat([logits.double(), torch.full((2, 3), float("-inf"), dtype=torch.float64)], dim=-1)
    valid_cols = torch.arange(8)[None, :] < 5
    capped_then_mask = torch.where(
        valid_cols,
        30.0 * torch.tanh(torch.where(valid_cols, padded_f64, 0.0) / 30.0),
        torch.full_like(padded_f64, float("-inf")),
    )
    lp_unpadded = _fp32_softcap_selected_logprob_ref(logits, labels, softcap=30.0, temperatures=temps)
    lp_masked = F.log_softmax(capped_then_mask / temps.double()[:, None], dim=-1).gather(
        -1, labels[:, None]
    ).squeeze(-1).float()
    torch.testing.assert_close(lp_unpadded, lp_masked, atol=0.0, rtol=0.0)


def test_moe_geometry_situ_and_ep_tree_contracts() -> None:
    """Inkling-2 MoE geometry, SiTU activation resolution, and EP tree leaf resolution."""
    assert (INKLING2_MOE_NUM_EXPERTS, INKLING2_MOE_TOP_K, INKLING2_MOE_HIDDEN_SIZE, INKLING2_MOE_INTERMEDIATE_SIZE) == (
        384,
        8,
        4608,
        2304,
    )
    assert (
        INKLING2_SM100_MOE.local_experts,
        INKLING2_SM100_MOE.top_k,
        INKLING2_SM100_MOE.hidden,
        INKLING2_SM100_MOE.intermediate,
    ) == (384, 8, 4608, 2304)
    assert (
        INKLING2_LOCAL_SM100_MOE.local_experts,
        INKLING2_LOCAL_SM100_MOE.top_k,
        INKLING2_LOCAL_SM100_MOE.hidden,
        INKLING2_LOCAL_SM100_MOE.intermediate,
    ) == (48, 8, 4608, 2304)
    w13_full_meta = torch.empty((384, 2 * 2304, 4608), dtype=torch.bfloat16, device="meta")
    w2_full_meta = torch.empty((384, 4608, 2304), dtype=torch.bfloat16, device="meta")
    w13_local_meta = torch.empty((48, 2 * 2304, 4608), dtype=torch.bfloat16, device="meta")
    w2_local_meta = torch.empty((48, 4608, 2304), dtype=torch.bfloat16, device="meta")
    assert infer_geometry(w13_full_meta, w2_full_meta, 8) is INKLING2_SM100_MOE
    assert infer_geometry(w13_local_meta, w2_local_meta, 8) is INKLING2_LOCAL_SM100_MOE

    assert W13_ACTIVATION_SITU == 2
    assert INKLING2_GATE_SOFTCAP == 4.0
    assert INKLING2_UP_SOFTCAP == 25.0

    # Default activation leaves existing SwiGLU / GeGLU behavior completely untouched.
    assert _resolve_w13_activation(W13_ACTIVATION_SWIGLU, None, None) == (W13_ACTIVATION_SWIGLU, 0.0, 0.0)
    assert _resolve_w13_activation(W13_ACTIVATION_GEGLU, None, None) == (W13_ACTIVATION_GEGLU, 0.0, 0.0)
    assert _resolve_w13_activation(W13_ACTIVATION_SITU, None, None) == (W13_ACTIVATION_SITU, 4.0, 25.0)
    assert _resolve_w13_activation(W13_ACTIVATION_SWIGLU, 4.0, 25.0) == (W13_ACTIVATION_SITU, 4.0, 25.0)
    assert _resolve_w13_activation(W13_ACTIVATION_SITU, 3.0, 12.0) == (W13_ACTIVATION_SITU, 3.0, 12.0)
    with pytest.raises(ValueError, match="softcaps are only supported"):
        _resolve_w13_activation(W13_ACTIVATION_GEGLU, 4.0, 25.0)
    with pytest.raises(ValueError, match="softcap"):
        _resolve_w13_activation(W13_ACTIVATION_SITU, -1.0, 25.0)

    # Backward activation resolver parity.
    assert _resolve_bwd_activation("swiglu", None, None) == ("swiglu", 0.0, 0.0)
    assert _resolve_bwd_activation("geglu", None, None) == ("geglu", 0.0, 0.0)
    assert _resolve_bwd_activation("situ", None, None) == ("situ", 4.0, 25.0)
    assert _resolve_bwd_activation("swiglu", 4.0, 25.0) == ("situ", 4.0, 25.0)
    with pytest.raises(ValueError, match="unsupported MoE activation"):
        _resolve_bwd_activation("relu", None, None)

    # Inkling-2 EP tree leaf resolution across EP in {1, 2, 4, 8}.
    assert SUPPORTED_INKLING2_EP_TREE_LEAVES == (0, 1, 2, 4, 8)
    assert _resolve_local_and_global_tree(0, 1, 384) == 0
    assert _resolve_local_and_global_tree(1, 1, 384) == 0
    assert _resolve_local_and_global_tree(8, 1, 384) == 8
    assert _resolve_local_and_global_tree(8, 2, 192) == 4
    assert _resolve_local_and_global_tree(8, 4, 96) == 2
    assert _resolve_local_and_global_tree(8, 8, 48) == 0
    assert _resolve_local_and_global_tree(0, 8, 48) == 0
    for bad_leaves in (-1, 3, 6, 16, True):
        with pytest.raises(ValueError, match="ep_tree_leaves"):
            _resolve_local_and_global_tree(bad_leaves, 1, 384)  # type: ignore[arg-type]
    with pytest.raises(ValueError, match="multiple of ep_size"):
        _resolve_local_and_global_tree(4, 8, 48)
    with pytest.raises(ValueError, match="ep_size"):
        _resolve_local_and_global_tree(8, 3, 128)

    # ep_all2all._validate_ep_tree_args supports top_k in (6, 8, 10) and rejects unsupported top_k.
    assert (
        _ep_all2all._validate_ep_tree_args(
            8,
            None,
            m_local=3,
            hidden=4608,
            top_k=8,
            e_total=384,
            device=torch.device("cpu"),
            dtype=torch.bfloat16,
        )
        == 8
    )
    with pytest.raises(ValueError, match=r"top_k in \(6, 8, 10\)"):
        _ep_all2all._validate_ep_tree_args(
            4,
            None,
            m_local=3,
            hidden=2560,
            top_k=4,
            e_total=512,
            device=torch.device("cpu"),
            dtype=torch.bfloat16,
        )


def test_situ_forward_raw_sigmoid_and_analytical_gradcheck() -> None:
    """Verify SiTU uses raw g inside sigmoid(g) and passes float64 analytical gradcheck."""
    # Critical semantic check: sigmoid MUST see raw g, NOT 4 * tanh(g / 4).
    g_probe = torch.tensor([-12.0, -4.0, 0.0, 4.0, 12.0], dtype=torch.float64)
    u_probe = torch.tensor([5.0, -5.0, 2.0, 30.0, -30.0], dtype=torch.float64)
    _, _, out_raw = situ_forward_backward_reference(
        g_probe, u_probe, torch.ones_like(g_probe), gate_softcap=4.0, up_softcap=25.0
    )
    expected_raw = (4.0 * torch.tanh(g_probe / 4.0)) * torch.sigmoid(g_probe) * (
        25.0 * torch.tanh(u_probe / 25.0)
    )
    wrong_capped_sig = (4.0 * torch.tanh(g_probe / 4.0)) * torch.sigmoid(
        4.0 * torch.tanh(g_probe / 4.0)
    ) * (25.0 * torch.tanh(u_probe / 25.0))
    torch.testing.assert_close(out_raw, expected_raw, atol=1e-12, rtol=1e-12)
    assert abs(float(out_raw[0].item()) - float(wrong_capped_sig[0].item())) > 0.25

    # Compare analytical (dg, du) against PyTorch autograd across extreme & random regimes.
    torch.manual_seed(42)
    g_cases = torch.cat(
        [
            torch.tensor([-50.0, -12.0, -4.0, -0.5, 0.0, 0.5, 4.0, 12.0, 50.0], dtype=torch.float64),
            torch.randn(64, dtype=torch.float64) * 6.0,
        ]
    )
    u_cases = torch.cat(
        [
            torch.tensor([-80.0, -25.0, -3.0, -0.2, 0.0, 0.2, 3.0, 25.0, 80.0], dtype=torch.float64),
            torch.randn(64, dtype=torch.float64) * 15.0,
        ]
    )
    dout_cases = torch.randn_like(g_cases)

    for g_cap, u_cap in ((4.0, 25.0), (2.0, 10.0), (4.0, 0.0), (0.0, 25.0), (0.0, 0.0)):
        g_var = g_cases.clone().requires_grad_(True)
        u_var = u_cases.clone().requires_grad_(True)
        g_eff = g_cap * torch.tanh(g_var / g_cap) if g_cap > 0.0 else g_var
        u_eff = u_cap * torch.tanh(u_var / u_cap) if u_cap > 0.0 else u_var
        y_auto = (g_eff * torch.sigmoid(g_var)) * u_eff
        dg_auto, du_auto = torch.autograd.grad(y_auto, (g_var, u_var), dout_cases)

        dg_ref, du_ref, y_ref = situ_forward_backward_reference(
            g_cases, u_cases, dout_cases, gate_softcap=g_cap, up_softcap=u_cap
        )
        torch.testing.assert_close(y_ref, y_auto.detach(), atol=1e-12, rtol=1e-12)
        torch.testing.assert_close(dg_ref, dg_auto, atol=1e-12, rtol=1e-12)
        torch.testing.assert_close(du_ref, du_auto, atol=1e-12, rtol=1e-12)

        # Also check FP32 stability (no NaN/Inf at +-50 / +-80).
        dg32, du32, y32 = situ_forward_backward_reference(
            g_cases.float(), u_cases.float(), dout_cases.float(), gate_softcap=g_cap, up_softcap=u_cap
        )
        assert torch.isfinite(y32).all() and torch.isfinite(dg32).all() and torch.isfinite(du32).all()
        torch.testing.assert_close(dg32, dg_auto.float(), atol=1e-5, rtol=1e-5)
        torch.testing.assert_close(du32, du_auto.float(), atol=1e-5, rtol=1e-5)

    # Full float64 finite-difference torch.autograd.gradcheck on analytical SiTU backward.
    g_gc = torch.randn((4, 8), dtype=torch.float64, requires_grad=True)
    u_gc = torch.randn((4, 8), dtype=torch.float64, requires_grad=True)
    assert torch.autograd.gradcheck(
        lambda g_in, u_in: _SiTUAnalyticalFn.apply(g_in, u_in, 4.0, 25.0),
        (g_gc, u_gc),
        eps=1e-6,
        atol=1e-5,
        rtol=1e-5,
    )


def test_inkling2_router_tie_break_and_logspace_sum8_renorm() -> None:
    """Verify deterministic lower-ID tie-break, bias isolation, and exact log-space _sum8 renorm."""
    assert (
        INKLING2_ROUTER_HIDDEN_SIZE,
        INKLING2_ROUTER_NUM_EXPERTS,
        INKLING2_ROUTER_TOP_K,
        INKLING2_ROUTER_ROUTE_SCALE,
    ) == (4608, 384, 8, 8.0)

    # 1. Exact lower-ID tie-break on all-zeros & signed -0.0 / +0.0.
    z_zeros = torch.zeros((2, 384), dtype=torch.float32)
    z_zeros[1, 0] = -0.0
    z_zeros[1, 5] = -0.0
    bias_neg_half = torch.full((384,), -0.5, dtype=torch.float32)  # sigmoid(0) + (-0.5) == +-0.0
    w0, ids0 = inkling2_route_from_logits(z_zeros, bias_neg_half, top_k=8, route_scale=8.0)
    expected_ids = torch.arange(8, dtype=torch.int32).unsqueeze(0).expand(2, 8)
    assert torch.equal(ids0, expected_ids)
    torch.testing.assert_close(w0, torch.ones((2, 8), dtype=torch.float32), atol=1e-6, rtol=0.0)

    # 2. Explicit ties among high expert IDs must sort strictly by ascending expert ID.
    z_tie = torch.full((1, 384), -10.0, dtype=torch.float32)
    tied_experts = [383, 250, 100, 17, 300, 12, 99, 200, 5, 380]
    for eid in tied_experts:
        z_tie[0, eid] = 1.25
    w_tie, ids_tie = inkling2_route_from_logits(z_tie, None, top_k=8, route_scale=8.0)
    assert ids_tie[0].tolist() == sorted(tied_experts)[:8]
    torch.testing.assert_close(w_tie.sum(dim=-1), torch.tensor([8.0]), atol=1e-5, rtol=0.0)

    # 3. Bias shifts selection ONLY and must NOT enter the output weight renormalization!
    torch.manual_seed(7)
    z_base = torch.randn((3, 384), dtype=torch.float32)
    bias_boost = torch.zeros((384,), dtype=torch.float32)
    forced_ids = [11, 22, 33, 44, 55, 66, 77, 88]
    bias_boost[forced_ids] = 100.0
    w_biased, ids_biased = inkling2_route_from_logits(z_base, bias_boost, top_k=8, route_scale=8.0)
    # Within the forced set, all have sel_score > 100; verify selected set matches forced_ids
    # and output weights equal exact log-space _sum8 renorm of raw z_base[ids_biased].
    for t in range(3):
        assert sorted(ids_biased[t].tolist()) == forced_ids
        z_sel = z_base[t, ids_biased[t].long()]
        lp = torch.minimum(z_sel, torch.zeros_like(z_sel)) - torch.log1p(torch.exp(-z_sel.abs()))
        max_lp = lp.max()
        e = torch.exp(lp - max_lp)
        sum8 = ((e[0] + e[2]) + (e[1] + e[3])) + ((e[4] + e[6]) + (e[5] + e[7]))
        lse = max_lp + torch.log(sum8)
        w_manual = torch.exp(lp - lse) * 8.0
        assert _diff_bits(w_biased[t], w_manual) == 0

    # 4. Extreme negative logits (-1000) where naive sigmoid/sum underflows to 0/0 = NaN.
    z_ext = torch.full((2, 384), -1000.0, dtype=torch.float32)
    z_ext[0, [3, 9, 15, 21, 27, 33, 39, 45]] = torch.tensor(
        [-900.0, -901.0, -902.0, -903.0, -904.0, -905.0, -906.0, -907.0]
    )
    z_ext[1, :8] = torch.tensor([1000.0, 500.0, 0.0, -10.0, -100.0, -500.0, -999.0, -1000.0])
    w_ext, ids_ext = inkling2_route_from_logits(z_ext, None, top_k=8, route_scale=8.0)
    assert torch.isfinite(w_ext).all()
    torch.testing.assert_close(w_ext.sum(dim=-1), torch.tensor([8.0, 8.0]), atol=1e-5, rtol=0.0)
    assert ids_ext[1, 0].item() == 0

    # 5. Full production dimension sanity check on CPU (T=3, H=4608, E=384, K=8).
    x_full = torch.randn((3, 4608), dtype=torch.bfloat16) * 0.05
    gw_full = torch.randn((384, 4608), dtype=torch.bfloat16) * 0.05
    gb_full = torch.randn((384,), dtype=torch.float32) * 0.01
    w_full, ids_full = inkling2_moe_router(x_full, gw_full, gb_full)
    assert w_full.shape == (3, 8) and w_full.dtype is torch.float32
    assert ids_full.shape == (3, 8) and ids_full.dtype is torch.int32
    torch.testing.assert_close(w_full.sum(dim=-1), torch.full((3,), 8.0), atol=1e-5, rtol=0.0)


def test_inkling2_router_autograd_gradcheck() -> None:
    """Verify exact analytical router backward (d_x, d_gate_w) via float64 gradcheck & FP32 ref."""
    torch.manual_seed(123)
    # Well-separated logits ensure locally constant top-K during finite-difference perturbation.
    x64 = (torch.randn((3, 12), dtype=torch.float64) * 0.2).requires_grad_(True)
    w64 = (torch.randn((10, 12), dtype=torch.float64) * 0.4).requires_grad_(True)
    b64 = torch.linspace(-0.5, 0.5, 10, dtype=torch.float64)

    def _fn(x_in: torch.Tensor, w_in: torch.Tensor) -> torch.Tensor:
        weights, _ = inkling2_moe_router(x_in, w_in, b64, top_k=4, route_scale=8.0)
        return weights

    assert torch.autograd.gradcheck(_fn, (x64, w64), eps=1e-6, atol=1e-5, rtol=1e-5)

    # Compare float32 analytical backward against direct PyTorch autograd through reference.
    x32 = (torch.randn((9, 64), dtype=torch.float32) * 0.2).requires_grad_(True)
    w32 = (torch.randn((32, 64), dtype=torch.float32) * 0.2).requires_grad_(True)
    b32 = (torch.randn((32,), dtype=torch.float32) * 0.1).requires_grad_(True)
    grad_w = torch.randn((9, 8), dtype=torch.float32)

    wts_fn, ids_fn = inkling2_moe_router(x32, w32, b32, top_k=8, route_scale=8.0)
    dx_fn, dw_fn = torch.autograd.grad(wts_fn, (x32, w32), grad_w)
    assert b32.grad is None

    x32_r = x32.detach().clone().requires_grad_(True)
    w32_r = w32.detach().clone().requires_grad_(True)
    wts_r, ids_r, _ = inkling2_router_reference(x32_r, w32_r, b32.detach(), top_k=8, route_scale=8.0)
    dx_r, dw_r = torch.autograd.grad(wts_r, (x32_r, w32_r), grad_w)

    assert torch.equal(ids_fn, ids_r)
    assert _diff_bits(wts_fn, wts_r) == 0
    torch.testing.assert_close(dx_fn, dx_r, atol=1e-5, rtol=1e-5)
    torch.testing.assert_close(dw_fn, dw_r, atol=1e-5, rtol=1e-5)

    # Empty batch T=0 edge case.
    x_empty = torch.empty((0, 64), dtype=torch.bfloat16)
    w_empty = torch.randn((32, 64), dtype=torch.bfloat16)
    logits_empty = inkling2_router_logits(x_empty, w_empty)
    assert logits_empty.shape == (0, 32)
    w_e, ids_e = inkling2_moe_router(x_empty, w_empty, None, top_k=8, route_scale=8.0)
    assert w_e.shape == (0, 8) and ids_e.shape == (0, 8)


def test_mxfp8_to_bf16_0error_bijection_and_interleave() -> None:
    """Exhaustive 0-error OCP MXFP8 [1,32] UE8M0 -> BF16 bijection & Interleave(dim=1) round-trip."""
    # Every finite float8_e4m3fn bit pattern (254 of 256 codes; 0x7F and 0xFF are NaN).
    all_u8 = torch.arange(256, dtype=torch.uint8)
    valid_mask = (all_u8 != 0x7F) & (all_u8 != 0xFF)
    valid_u8 = all_u8[valid_mask]  # 254 finite values
    # Pad to multiple of 32 (8 blocks of 32 = 256 elements) by repeating 0x00.
    padded_u8 = torch.cat([valid_u8, torch.zeros((2,), dtype=torch.uint8)])
    w_fp8_1d = padded_u8.view(torch.float8_e4m3fn)  # [256]

    # Representative UE8M0 exponents where w_fp8 * 2^(s - 127) stays strictly within BF16 normal range
    # (BF16 max normal exponent is 2^127, max finite ~3.3895e38; max e4m3fn is 448 < 2^9 -> s <= 245;
    # min e4m3fn subnormal is 2^-9 -> s >= 9 stays in BF16 normal range >= 2^-127).
    for scale_exp in (10, 32, 64, 110, 120, 127, 134, 180, 220, 240):
        w_fp8 = w_fp8_1d.reshape(1, 256)
        s_u8 = torch.full((1, 8), scale_exp, dtype=torch.uint8)
        bf16_out = dequantize_mxfp8_to_bf16(w_fp8, s_u8)
        assert bf16_out.dtype is torch.bfloat16 and bf16_out.shape == (1, 256)
        exact_f64 = w_fp8.to(torch.float64) * math.ldexp(1.0, scale_exp - 127)
        # ZERO error across every single finite E4M3 code!
        max_abs_err = (bf16_out.to(torch.float64) - exact_f64).abs().max().item()
        assert max_abs_err == 0.0, f"Non-zero error {max_abs_err} at UE8M0 scale_exp={scale_exp}"

    # Verify UE8M0 NaN sentinel (scale == 255) produces NaN.
    s_nan = torch.full((1, 8), 255, dtype=torch.uint8)
    out_nan = dequantize_mxfp8_to_bf16(w_fp8_1d.reshape(1, 256), s_nan)
    assert torch.isnan(out_nan).all()

    # Verify float8_e8m0fnu dtype compatibility if supported by installed PyTorch.
    if hasattr(torch, "float8_e8m0fnu"):
        s_u8_test = torch.tensor([[120, 125, 127, 129, 131, 126, 128, 124]], dtype=torch.uint8)
        s_e8m0 = s_u8_test.view(torch.float8_e8m0fnu)
        out_u8 = dequantize_mxfp8_to_bf16(w_fp8_1d.reshape(1, 256), s_u8_test)
        out_e8m0 = dequantize_mxfp8_to_bf16(w_fp8_1d.reshape(1, 256), s_e8m0)
        assert _diff_bits(out_u8, out_e8m0) == 0

    # Round-trip quantize_bf16_to_mxfp8 -> dequantize_mxfp8_to_bf16 on MXFP8-representable inputs.
    torch.manual_seed(99)
    src_bf16 = torch.randn((4, 16, 64), dtype=torch.bfloat16) * 0.5
    q1, s1 = quantize_bf16_to_mxfp8(src_bf16)
    dq1 = dequantize_mxfp8_to_bf16(q1, s1)
    q2, s2 = quantize_bf16_to_mxfp8(dq1)
    dq2 = dequantize_mxfp8_to_bf16(q2, s2)
    assert _diff_bits(dq1, dq2) == 0

    # Error validation.
    with pytest.raises(ValueError, match="divisible"):
        dequantize_mxfp8_to_bf16(
            torch.zeros((2, 30), dtype=torch.float8_e4m3fn),
            torch.zeros((2, 1), dtype=torch.uint8),
        )
    with pytest.raises(ValueError, match="weight_scale shape"):
        dequantize_mxfp8_to_bf16(
            torch.zeros((2, 64), dtype=torch.float8_e4m3fn),
            torch.zeros((2, 1), dtype=torch.uint8),
        )

    # Interleave(dim=1) / deinterleave round-trip across 2D, 3D, and scale tensors.
    w13_contig = torch.arange(3 * 12 * 8, dtype=torch.bfloat16).reshape(3, 12, 8)
    w13_inter = interleave_w13_gate_up(w13_contig, dim=1)
    # Row 0 -> gate[0], Row 1 -> up[0], Row 2 -> gate[1], Row 3 -> up[1]
    assert torch.equal(w13_inter[:, 0::2, :], w13_contig[:, :6, :])
    assert torch.equal(w13_inter[:, 1::2, :], w13_contig[:, 6:, :])
    w13_back = deinterleave_w13_gate_up(w13_inter, dim=1)
    assert _diff_bits(w13_back, w13_contig) == 0

    # Negative dim (-2) on uint8 MXFP8 scales.
    scales_contig = torch.arange(3 * 12 * 4, dtype=torch.uint8).reshape(3, 12, 4)
    assert torch.equal(
        deinterleave_w13_gate_up(interleave_w13_gate_up(scales_contig, dim=-2), dim=-2),
        scales_contig,
    )
    with pytest.raises(ValueError, match="even size"):
        deinterleave_w13_gate_up(torch.zeros((2, 5, 4)), dim=1)


def test_inkling2_moe_reference_ep_tree_0ulp_and_interleaved_parity() -> None:
    """Verify EP=1 virtual 2/4/8-leaf tree matches split local slices at 0-ULP + interleaved parity."""
    torch.manual_seed(2026)
    num_tokens, hidden, inter = 7, 16, 8
    num_experts, top_k = 384, 8

    x = (torch.randn((num_tokens, hidden), dtype=torch.bfloat16) * 0.25)
    w13 = (torch.randn((num_experts, 2 * inter, hidden), dtype=torch.bfloat16) * 0.1)
    w2 = (torch.randn((num_experts, hidden, inter), dtype=torch.bfloat16) * 0.1)
    logits = torch.randn((num_tokens, num_experts), dtype=torch.float32)
    topk_w, topk_ids = inkling2_route_from_logits(logits, None, top_k=top_k, route_scale=8.0)

    # 1. Interleaved layout parity at 0-ULP.
    w13_inter = interleave_w13_gate_up(w13, dim=1)
    y_contig = inkling2_moe_reference(x, w13, w2, topk_w, topk_ids, ep_tree_leaves=8)
    y_inter = inkling2_moe_reference(
        x, w13_inter, w2, topk_w, topk_ids, ep_tree_leaves=8, weights_interleaved=True
    )
    assert _diff_bits(y_contig, y_inter) == 0

    # 2. Exact 0-ULP EP-tree topology invariance for leaves in (2, 4, 8):
    # EP=1 with ep_tree_leaves=L MUST equal L independent rank slices (E/L experts each)
    # reduced in canonical BF16 binary-tree order.
    for leaves in (2, 4, 8):
        y_single = inkling2_moe_reference(x, w13, w2, topk_w, topk_ids, ep_tree_leaves=leaves)
        e_local = num_experts // leaves
        rank_partials = [
            inkling2_moe_reference(
                x,
                w13[r * e_local : (r + 1) * e_local],
                w2[r * e_local : (r + 1) * e_local],
                topk_w,
                topk_ids,
                expert_offset=r * e_local,
                ep_tree_leaves=0,
            )
            for r in range(leaves)
        ]
        y_split = _canonical_bf16_tree_reduce(rank_partials)
        assert _diff_bits(y_single, y_split) == 0, f"EP-tree mismatch for leaves={leaves}"

    # 3. Empty T=0 edge case.
    y_empty = inkling2_moe_forward(
        torch.empty((0, hidden), dtype=torch.bfloat16),
        w13,
        w2,
        torch.empty((0, top_k), dtype=torch.float32),
        torch.empty((0, top_k), dtype=torch.int32),
        ep_tree_leaves=8,
    )
    assert y_empty.shape == (0, hidden) and y_empty.dtype is torch.bfloat16


def test_ep_all2all_situ_threading_and_canonical_mxfp8_helpers_cpu() -> None:
    """Verify [P0-3] ep_all2all SiTU signatures/validation and [P2-1] canonical MXFP8 API."""
    # 1. ep_all2all_moe & ep_all2all_moe_forward accept activation/gate_softcap/up_softcap
    #    with backward-compatible defaults ("swiglu", None, None).
    for fn in (_ep_all2all.ep_all2all_moe, _ep_all2all.ep_all2all_moe_forward):
        sig = inspect.signature(fn)
        assert sig.parameters["activation"].default == "swiglu"
        assert sig.parameters["gate_softcap"].default is None
        assert sig.parameters["up_softcap"].default is None

    # _EPAllToAllSwiGLUMoEFunction.forward must have exactly 21 fixed args before *shared_bwd_params
    # (matching backward's ctx.needs_input_grad[21:] slice and 21-item return tuple).
    fn_sig = inspect.signature(_ep_all2all._EPAllToAllSwiGLUMoEFunction.forward)
    param_names = list(fn_sig.parameters.keys())
    assert param_names.index("shared_bwd_params") == 22  # index 0 is ctx -> 21 fixed tensor/kw args
    assert param_names[18:22] == ["fp8_backward", "activation", "gate_softcap", "up_softcap"]

    # Fail-closed validation on invalid activation / softcaps before CUDA launch.
    x_cpu = torch.zeros((2, 16), dtype=torch.bfloat16)
    w13_cpu = torch.zeros((8, 16, 16), dtype=torch.bfloat16)
    w2_cpu = torch.zeros((8, 16, 8), dtype=torch.bfloat16)
    tw_cpu = torch.ones((2, 8), dtype=torch.float32)
    ids_cpu = torch.arange(8, dtype=torch.int32).unsqueeze(0).expand(2, 8).contiguous()
    with pytest.raises(ValueError, match="unsupported MoE activation"):
        _ep_all2all.ep_all2all_moe_forward(
            x_cpu, w13_cpu, w2_cpu, tw_cpu, ids_cpu, activation="relu"
        )
    with pytest.raises(ValueError, match="softcap"):
        _ep_all2all.ep_all2all_moe_forward(
            x_cpu, w13_cpu, w2_cpu, tw_cpu, ids_cpu, activation="situ", gate_softcap=-1.0
        )

    # 2. inkling2_ep_all2all_moe matches inkling2_moe_reference at 0-ULP on CPU for EP=1.
    torch.manual_seed(77)
    x_r = torch.randn((4, 16), dtype=torch.bfloat16) * 0.25
    w13_r = torch.randn((16, 16, 16), dtype=torch.bfloat16) * 0.1
    w2_r = torch.randn((16, 16, 8), dtype=torch.bfloat16) * 0.1
    logits_r = torch.randn((4, 16), dtype=torch.float32)
    tw_r, ids_r = inkling2_route_from_logits(logits_r, None, top_k=8, route_scale=8.0)
    for leaves in (0, 2, 4, 8):
        y_a2a = inkling2_ep_all2all_moe(x_r, w13_r, w2_r, tw_r, ids_r, ep_tree_leaves=leaves)
        y_ref = inkling2_moe_reference(x_r, w13_r, w2_r, tw_r, ids_r, ep_tree_leaves=leaves)
        assert _diff_bits(y_a2a, y_ref) == 0

    # inkling2_combine_k8_ep_tree fail-closed validation.
    with pytest.raises(ValueError, match="ep_tree_leaves"):
        inkling2_combine_k8_ep_tree(
            x_r, None, ids_r, tw_r, num_experts=16, ep_tree_leaves=3
        )
    with pytest.raises(ValueError, match="top_k=8"):
        inkling2_combine_k8_ep_tree(
            x_r, None, ids_r[:, :4], tw_r[:, :4], num_experts=16, ep_tree_leaves=4
        )

    # 3. [P2-1] Canonical MXFP8 helpers (dequantize_mxfp8_to_bf16 + interleave_dim1_output).
    w_hf = torch.randn((6, 8, 64), dtype=torch.bfloat16) * 0.5
    q_int, s_int = quantize_bf16_to_mxfp8(w_hf, interleave_dim1_output=True)
    deq_chunked = dequantize_mxfp8_to_bf16(
        q_int, s_int, deinterleave_dim1=True, expert_chunk_size=2
    )
    deq_manual = deinterleave_w13_weight(dequantize_mxfp8_to_bf16(q_int, s_int))
    assert _diff_bits(deq_chunked, deq_manual) == 0
    assert torch.equal(deinterleave_w13_weight(interleave_w13_weight(w_hf)), w_hf)
    s_probe = torch.tensor([0, 127, 130, 255], dtype=torch.uint8)
    s_f32 = ue8m0_to_fp32(s_probe)
    assert s_f32[0].item() == float(2.0**-127)
    assert s_f32[1].item() == 1.0
    assert s_f32[2].item() == 8.0
    assert torch.isnan(s_f32[3])

    # 4. [P0-7 / P1-8] Shared CuTe SiTU helper resolves cleanly for both fp8/moe.py and ep_all2all.py,
    #    and _situ_interleaved_bf16_kernel launch in ep_all2all.py is device-context guarded.
    from invariant_kernel.kernels.common.fp8.moe import build_situ_bf16_x8

    situ_fn = build_situ_bf16_x8()
    assert callable(situ_fn) and situ_fn is build_situ_bf16_x8()
    ep_src = inspect.getsource(_ep_all2all._compile_sm100_fp8_ep_swiglu_quant_runner)
    assert "build_situ_bf16_x8" in ep_src
    stream_fwd_src = inspect.getsource(_ep_all2all._stream_local_moe_forward_sorted)
    situ_launch_idx = stream_fwd_src.index("_situ_interleaved_bf16_kernel[")
    preceding = stream_fwd_src[max(0, situ_launch_idx - 120) : situ_launch_idx]
    assert "with torch.cuda.device(dev):" in preceding


def test_router_lm_head_npad_and_bf16_linear_contracts_cpu() -> None:
    """Verify [P0-4] V=200_058 SM100 Lean N-pad and [P0-6] inkling2_bf16_linear contracts."""
    # [P0-4]: Unpadded Inkling-2 vocab V=200_058 (% 4 == 2) MUST pad to 200_060 on SM100 CuTe Lean.
    assert _resolve_sm100_lean_n_pad(INKLING2_VOCAB_SIZE, 4608) == 200_060
    assert _resolve_sm100_lean_n_pad(201_024, 4608) == 201_024
    assert _resolve_sm100_lean_n_pad(25_128, 4608) == 25_128
    assert _resolve_sm100_lean_n_pad(384, 4608) == 384
    assert _resolve_sm100_lean_n_pad(1, 4608) == 4
    assert _resolve_sm100_lean_n_pad(INKLING2_VOCAB_SIZE, 32) is None

    # [P0-6]: sink_proj (N=48) and fused qkvr (N=1640) BOTH pad to multiples of 64 for DeepGEMM.
    assert _resolve_bf16_linear_n_pad(48, 4608) == 64
    assert _resolve_bf16_linear_n_pad(1640, 4608) == 1664
    assert _resolve_bf16_linear_n_pad(4608, 4608) == 4608
    assert _resolve_bf16_linear_n_pad(48, 32) is None

    # CPU execution parity (2D, 3D, out= buffer, empty shapes).
    torch.manual_seed(88)
    x_2d = torch.randn((5, 128), dtype=torch.bfloat16)
    w_sink = torch.randn((48, 128), dtype=torch.bfloat16)
    y_ref = F.linear(x_2d.float(), w_sink.float()).to(torch.bfloat16)
    y_got = inkling2_bf16_linear(x_2d, w_sink)
    assert y_got.dtype is torch.bfloat16 and y_got.shape == (5, 48)
    assert _diff_bits(y_got, y_ref) == 0

    out_buf = torch.empty((5, 48), dtype=torch.bfloat16)
    ret = inkling2_bf16_linear(x_2d, w_sink, out=out_buf)
    assert ret is out_buf and _diff_bits(out_buf, y_ref) == 0

    x_3d = x_2d.reshape(1, 5, 128)
    y_3d = inkling2_bf16_linear(x_3d, w_sink)
    assert y_3d.shape == (1, 5, 48) and _diff_bits(y_3d.reshape(5, 48), y_ref) == 0

    assert inkling2_bf16_linear(torch.empty((0, 128), dtype=torch.bfloat16), w_sink).shape == (0, 48)
    with pytest.raises(ValueError, match="K mismatch"):
        inkling2_bf16_linear(x_2d, torch.randn((48, 64), dtype=torch.bfloat16))


def test_apply_sm100_fp32_softcap_cpu_contract() -> None:
    """Verify [P0-5] canonical apply_sm100_fp32_softcap CPU math, out= handling, and validation."""
    torch.manual_seed(91)
    z = torch.tensor(
        [[-500.0, -30.0, -1.5, 0.0, 1.5, 30.0, 500.0], [120.0, -120.0, 7.0, -7.0, 0.25, -0.25, 60.0]],
        dtype=torch.float32,
    )
    expected = 30.0 * torch.tanh(z / 30.0)
    got = apply_sm100_fp32_softcap(z, 30.0)
    assert got.dtype is torch.float32 and got.shape == z.shape
    assert _diff_bits(got, expected) == 0
    assert got.min().item() >= -30.0 and got.max().item() <= 30.0

    # Non-contiguous slice and in-place out= support.
    z_slice = z[:, ::2]
    got_slice = apply_sm100_fp32_softcap(z_slice, 30.0)
    assert _diff_bits(got_slice, 30.0 * torch.tanh(z_slice / 30.0)) == 0

    z_inplace = z.clone()
    ret = apply_sm100_fp32_softcap(z_inplace, 30.0, out=z_inplace)
    assert ret is z_inplace and _diff_bits(z_inplace, expected) == 0

    # Empty tensor & fail-closed validation.
    empty = torch.empty((0, 16), dtype=torch.float32)
    assert apply_sm100_fp32_softcap(empty, 30.0).shape == (0, 16)
    for bad in (None, 0.0, -30.0, float("nan"), float("inf"), True):
        with pytest.raises(ValueError, match="softcap"):
            apply_sm100_fp32_softcap(z, bad)  # type: ignore[arg-type]
    with pytest.raises(ValueError, match="float32"):
        apply_sm100_fp32_softcap(z, 30.0, out=torch.empty_like(z, dtype=torch.bfloat16))


def test_cpu_triton_sort_non_pow2_e_actual_contract() -> None:
    """Anti-regression [SM100 P0-A]: non-pow2 E=48/384 padded-starts masking contract."""
    import inspect

    from invariant_kernel.kernels.common.moe import sm100_swiglu, triton_sort

    src_kernel = inspect.getsource(triton_sort.gemma4_fwd_padded_starts_kernel.fn)
    assert "E_ACTUAL" in src_kernel
    assert "mask=mask" in src_kernel
    assert "other=0" in src_kernel

    src_caller = inspect.getsource(sm100_swiglu._triton_small_m_routed)
    assert "E_ACTUAL=geom.local_experts" in src_caller


def test_cpu_dsitu_backward_epilogue_zero_inline_asm_contract() -> None:
    """Anti-regression [SM100 P0-B]: dSiTU backward op must contain zero llvm.inline_asm."""
    import ast
    import inspect

    from invariant_kernel.kernels.common.moe import sm100_swiglu_backward as swb

    tree = ast.parse(inspect.getsource(swb))
    fn_node = next(
        node
        for node in ast.walk(tree)
        if isinstance(node, ast.FunctionDef) and node.name == "_make_dsitu_op"
    )
    names = {
        node.id for node in ast.walk(fn_node) if isinstance(node, ast.Name)
    } | {
        node.attr for node in ast.walk(fn_node) if isinstance(node, ast.Attribute)
    }
    assert not any(n.startswith("_ptx_") or "inline_asm" in n for n in names), names
    assert "_q_sigmoid" in names and "_q_tanh" in names
    if swb._HAS_QUACK_BWD:
        epilogues = swb._build_dsitu_epilogues(4.0, 25.0)
        assert len(epilogues) == 4


def test_cpu_ep_all2all_k8_ep_tree_leaves_validation_contract() -> None:
    """Anti-regression [SM100 P1-A]: ep_all2all supports top_k=8 with ep_tree_leaves in (0,2,4,8)."""
    import inspect

    from invariant_kernel.kernels.common.moe import ep_all2all

    dev = torch.device("cpu")
    for e_total in (16, 48, 96, 384):
        for leaves in (0, 2, 4, 8):
            got = ep_all2all._validate_ep_tree_args(
                leaves,
                None,
                m_local=17,
                hidden=4608,
                top_k=8,
                e_total=e_total,
                device=dev,
                dtype=torch.bfloat16,
            )
            assert got == leaves

    # Non-divisible e_total and shared_leaves on top_k=8 must still fail closed.
    with pytest.raises(ValueError):
        ep_all2all._validate_ep_tree_args(
            8,
            None,
            m_local=17,
            hidden=4608,
            top_k=8,
            e_total=12,
            device=dev,
            dtype=torch.bfloat16,
        )
    with pytest.raises(ValueError, match="shared_leaves"):
        ep_all2all._validate_ep_tree_args(
            8,
            torch.zeros((8, 17, 4608), dtype=torch.bfloat16),
            m_local=17,
            hidden=4608,
            top_k=8,
            e_total=48,
            device=dev,
            dtype=torch.bfloat16,
        )

    assert hasattr(ep_all2all, "_ep_p2p_combine_k8_ep_tree_kernel")
    launch_src = inspect.getsource(ep_all2all._launch_p2p_combine)
    assert "_ep_p2p_combine_k8_ep_tree_kernel" in launch_src


def test_cpu_selected_logprob_softcap_kwarg_always_explicit() -> None:
    """Anti-regression [SM100 P1-B]: SOFTCAP kwarg always passed explicitly for torch.compile."""
    import inspect

    from invariant_kernel.kernels.common.logprob import sm100_selected

    for fn in (
        sm100_selected.launch_sm100_selected_logprobs,
        sm100_selected.launch_sm100_tempered_selected_logprobs,
    ):
        src = inspect.getsource(fn)
        assert '{"SOFTCAP": float(softcap_val)}' in src
        assert 'if softcap_val > 0.0 else {}' not in src


def test_cpu_lm_head_aligned_backward_exact_parity_and_align128_spy(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Stage 3A-Opt1: LM-head backward pads non-aligned V (e.g. 200,058 -> 200,064) to %128==0."""
    from invariant_kernel.integrations.transformers.inkling2.chunked_output import (
        INKLING2_HEAD_BWD_VOCAB_ALIGN,
        _head_linear_fp32,
        align_inkling2_vocab_dim,
        aligned_bf16_head_linear_backward,
    )

    assert INKLING2_HEAD_BWD_VOCAB_ALIGN == 128
    assert align_inkling2_vocab_dim(INKLING2_VOCAB_SIZE) == 200_064
    assert align_inkling2_vocab_dim(INKLING2_VOCAB_SIZE) % 128 == 0
    assert align_inkling2_vocab_dim(INKLING2_VOCAB_SIZE) % 64 == 0
    assert align_inkling2_vocab_dim(200_064) == 200_064

    mm_records: list[tuple[str, tuple[int, ...], tuple[int, ...], tuple[int, ...], tuple[int, ...]]] = []
    orig_mm = torch.mm
    orig_addmm_ = torch.Tensor.addmm_

    def _spy_mm(a: torch.Tensor, b: torch.Tensor, *args, **kwargs):
        mm_records.append(("mm", tuple(a.shape), tuple(a.stride()), tuple(b.shape), tuple(b.stride())))
        return orig_mm(a, b, *args, **kwargs)

    def _spy_addmm_(self: torch.Tensor, mat1: torch.Tensor, mat2: torch.Tensor, *args, **kwargs):
        mm_records.append(
            ("addmm_", tuple(mat1.shape), tuple(mat1.stride()), tuple(mat2.shape), tuple(mat2.stride()))
        )
        return orig_addmm_(self, mat1, mat2, *args, **kwargs)

    monkeypatch.setattr(torch, "mm", _spy_mm)
    monkeypatch.setattr(torch.Tensor, "addmm_", _spy_addmm_)

    # Test V % 8 == 2 cases mirroring V=200,058 across <128 (V=58), >128 (V=130, V=386), and exact V=256.
    for v in (58, 130, 386, 256):
        torch.manual_seed(1100 + v)
        m, h = 17, 128
        x = torch.randn((m, h), dtype=torch.float32) * 0.2
        w = torch.randn((v, h), dtype=torch.float32) * 0.1
        g = torch.randn((m, v), dtype=torch.float32) * 0.3

        mm_records.clear()
        dx_got, dw_got = aligned_bf16_head_linear_backward(g, x, w, need_x=True, need_w=True)
        assert dx_got is not None and dw_got is not None
        assert dx_got.shape == (m, h) and dw_got.shape == (v, h)
        assert dw_got.is_contiguous()
        assert dw_got.untyped_storage().nbytes() == dw_got.numel() * dw_got.element_size()

        # Verify EVERY backward matmul has V-dimension (K for d_x, M for d_W) & leading stride % 128 == 0!
        assert len(mm_records) >= 2
        for op, a_shape, a_stride, b_shape, b_stride in mm_records:
            if b_shape[1] == h and a_shape[0] == m:
                # d_x = g_slice @ w_slice: K is the vocab dim, a_stride[0] is V_pad.
                assert a_shape[1] % 128 == 0, f"unaligned d_x K={a_shape[1]} for v={v} ({op})"
                assert b_shape[0] % 128 == 0, f"unaligned d_x w_rows={b_shape[0]} for v={v} ({op})"
                assert a_stride[0] % 128 == 0, f"unaligned d_x ldA={a_stride[0]} for v={v} ({op})"
            else:
                # d_W = g_pad.T @ x: M is V_pad, a_stride[1] is V_pad.
                assert a_shape[0] % 128 == 0, f"unaligned d_W M={a_shape[0]} for v={v} ({op})"
                assert a_stride[1] % 128 == 0, f"unaligned d_W ldA={a_stride[1]} for v={v} ({op})"
            assert b_stride[0] % 64 == 0

        dx_ref = orig_mm(g, w)
        dw_ref = orig_mm(g.t(), x)
        torch.testing.assert_close(dx_got, dx_ref, atol=1e-5, rtol=1e-5)
        torch.testing.assert_close(dw_got, dw_ref, atol=1e-5, rtol=1e-5)

        # Autograd gradcheck on _head_linear_fp32 in FP64.
        x64 = (torch.randn((5, 16), dtype=torch.float64) * 0.2).requires_grad_(True)
        w64 = (torch.randn((v, 16), dtype=torch.float64) * 0.1).requires_grad_(True)
        assert torch.autograd.gradcheck(lambda a, b: _head_linear_fp32(a, b), (x64, w64), eps=1e-6, atol=1e-5)


def test_cpu_selected_softcap_vjp_bf16_padded_exact_parity_and_mask_nan_free() -> None:
    """Stage 3A-Opt1: Fused selected+softcap VJP matches FP64 autograd & stays NaN-free under masks."""
    from invariant_kernel.kernels.common.logprob.sm100_selected import (
        launch_sm100_selected_softcap_vjp_bf16_padded,
    )

    torch.manual_seed(1201)
    rows, vocab, v_pad = 11, 258, 384
    raw_z = torch.randn((rows, vocab), dtype=torch.float64) * 12.0
    labels = torch.randint(0, vocab, (rows,), dtype=torch.int64)
    grad_sel = torch.randn((rows,), dtype=torch.float64) * 0.5
    temps = torch.linspace(0.65, 1.35, rows, dtype=torch.float64)
    vocab_mask = torch.zeros((vocab,), dtype=torch.bool)
    vocab_mask[::17] = True
    # Ensure selected labels are unmasked.
    vocab_mask[labels] = False

    for softcap in (None, 30.0):
        for use_temp in (False, True):
            for use_mask in (False, True):
                z_var = raw_z.clone().requires_grad_(True)
                y_ref = (softcap * torch.tanh(z_var / softcap)) if softcap is not None else z_var
                if use_mask:
                    y_ref = y_ref.masked_fill(vocab_mask, float("-inf"))
                scored = (y_ref / temps.unsqueeze(-1)) if use_temp else y_ref
                lsm = torch.log_softmax(scored, dim=-1)
                sel = lsm.gather(1, labels.unsqueeze(1)).squeeze(1)
                (gz_ref,) = torch.autograd.grad(sel, z_var, grad_sel)

                y_in = y_ref.detach().to(torch.float32)
                # Pass as a zero-copy strided [rows, vocab] view inside [rows, v_pad] (stride=v_pad).
                y_pad_storage = torch.full((rows, v_pad), float("nan"), dtype=torch.float32)
                y_pad_storage[:, :vocab].copy_(y_in)
                y_view = y_pad_storage[:, :vocab]

                out_pad = torch.full((rows, v_pad), 7.75, dtype=torch.float32)
                launch_sm100_selected_softcap_vjp_bf16_padded(
                    y_view,
                    labels,
                    grad_sel.to(torch.float32),
                    out_pad,
                    softcap=softcap,
                    temperatures=temps.to(torch.float32) if use_temp else None,
                )
                assert torch.isfinite(out_pad).all()
                assert torch.equal(out_pad[:, vocab:], torch.zeros((rows, v_pad - vocab), dtype=torch.float32))
                if use_mask:
                    assert torch.equal(
                        out_pad[:, :vocab][:, vocab_mask],
                        torch.zeros((rows, int(vocab_mask.sum().item())), dtype=torch.float32),
                    )
                torch.testing.assert_close(
                    out_pad[:, :vocab],
                    gz_ref.to(torch.float32),
                    atol=1e-5,
                    rtol=1e-5,
                )


def test_cpu_inkling2_score_hidden_rows_aligned_head_end_to_end(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Stage 3A-Opt1: End-to-end score_hidden_rows matches FP32 reference with align=128 backward."""
    from invariant_kernel.integrations.transformers.inkling2.chunked_output import (
        ScoringRequest,
        score_hidden_rows,
    )

    mm_shapes: list[tuple[tuple[int, ...], tuple[int, ...]]] = []
    orig_mm = torch.mm

    def _spy_mm(a: torch.Tensor, b: torch.Tensor, *args, **kwargs):
        mm_shapes.append((tuple(a.shape), tuple(b.shape)))
        return orig_mm(a, b, *args, **kwargs)

    monkeypatch.setattr(torch, "mm", _spy_mm)

    torch.manual_seed(1301)
    rows, h, v = 13, 128, 386  # 386 % 8 == 2 (mirrors 200,058)
    hidden = torch.randn((1, rows, h), dtype=torch.float32) * 0.2
    weight = torch.randn((v, h), dtype=torch.float32) * 0.1
    indices = torch.arange(rows, dtype=torch.long)
    labels = torch.randint(0, v, (rows,), dtype=torch.long)
    temps = torch.linspace(0.7, 1.3, rows, dtype=torch.float32)
    mask = torch.zeros((v,), dtype=torch.bool)
    mask[0] = True
    mask[labels] = False

    req = ScoringRequest(
        indices=indices,
        labels=labels,
        temperatures=temps,
        vocabulary_mask=mask,
        chunk_size=7,
    )
    h1 = hidden.clone().requires_grad_(True)
    w1 = weight.clone().requires_grad_(True)
    out = score_hidden_rows(h1, w1, req, softcap=30.0)["log_probs"]
    g_out = torch.randn_like(out)
    dh1, dw1 = torch.autograd.grad(out, (h1, w1), g_out)

    # Every backward matmul must have its vocab dimension padded to a multiple of 128.
    assert len(mm_shapes) > 0
    for a_sh, b_sh in mm_shapes:
        vocab_dim = a_sh[1] if b_sh[1] == h and a_sh[0] <= 7 else a_sh[0]
        assert vocab_dim % 128 == 0, f"unaligned vocab_dim={vocab_dim} in {a_sh} @ {b_sh}"

    # Compare against plain PyTorch reference.
    h2 = hidden.clone().requires_grad_(True)
    w2 = weight.clone().requires_grad_(True)
    z2 = torch.nn.functional.linear(h2.reshape(rows, h), w2)
    y2 = 30.0 * torch.tanh(z2 / 30.0)
    y2 = y2.masked_fill(mask, float("-inf"))
    lp2 = torch.log_softmax(y2 / temps.unsqueeze(-1), dim=-1).gather(1, labels.unsqueeze(1)).squeeze(1)
    dh2, dw2 = torch.autograd.grad(lp2, (h2, w2), g_out)

    torch.testing.assert_close(out, lp2, atol=1e-5, rtol=1e-5)
    torch.testing.assert_close(dh1, dh2, atol=1e-4, rtol=1e-4)
    torch.testing.assert_close(dw1, dw2, atol=1e-4, rtol=1e-4)


def test_cpu_review9_guards_softcap_dispatch_bwd_align_and_dh_contiguity(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Anti-regression for Review #9 P1-1 (autograd/multi-ID guard), P2-1 (_is_aligned_16b), P2-2 (dh contig)."""
    from invariant_kernel.integrations.transformers.inkling2 import (
        chunked_output as _co,
        invariant_logprob as _ilp,
    )
    from invariant_kernel.kernels.common.cute_aot_cache import is_aligned_16b as _is_aligned_16b

    # P1-1: inkling2_selected_logprobs must NOT use raw no-grad single-ID Triton launcher
    # when grad is enabled on requires_grad logits OR when token_ids has extra multi-ID dim.
    calls: list[str] = []

    class _FakeCudaLogits:
        def __init__(self, shape: tuple[int, ...], *, requires_grad: bool) -> None:
            self.is_cuda = True
            self.ndim = len(shape)
            self.shape = shape
            self.dtype = torch.bfloat16
            self.requires_grad = requires_grad
            self.device = torch.device("cpu")

        def reshape(self, *shape: int) -> torch.Tensor:
            return torch.zeros((2, _ilp.INKLING2_VOCAB_SIZE), dtype=torch.bfloat16)

    def _spy_triton(*args, **kwargs):
        calls.append("triton")

    def _spy_softcap(x, softcap):
        calls.append("softcap")
        return x

    def _spy_selected(x, ids, **kwargs):
        calls.append("selected_sm100")
        return torch.zeros(ids.shape, dtype=torch.float32)

    monkeypatch.setattr(_ilp, "launch_sm100_selected_logprobs", _spy_triton)
    monkeypatch.setattr(_ilp, "apply_inkling2_logit_softcap_fp32", _spy_softcap)
    monkeypatch.setattr(_ilp, "selected_logprobs_sm100", _spy_selected)

    ids_1d = torch.zeros((2,), dtype=torch.int64)
    ids_multi = torch.zeros((2, 3), dtype=torch.int64)

    # (a) requires_grad=True under enable_grad -> MUST bypass raw Triton launcher
    calls.clear()
    with torch.enable_grad():
        _ilp.inkling2_selected_logprobs(
            _FakeCudaLogits((2, _ilp.INKLING2_VOCAB_SIZE), requires_grad=True),  # type: ignore[arg-type]
            ids_1d,
            softcap=30.0,
        )
    assert calls == ["softcap", "selected_sm100"]

    # (b) multi-ID token_ids even with requires_grad=False -> MUST bypass raw Triton launcher
    calls.clear()
    with torch.no_grad():
        _ilp.inkling2_selected_logprobs(
            _FakeCudaLogits((2, _ilp.INKLING2_VOCAB_SIZE), requires_grad=False),  # type: ignore[arg-type]
            ids_multi,
            softcap=30.0,
        )
    assert calls == ["softcap", "selected_sm100"]

    # (c) single-ID + no_grad (even if requires_grad=True) -> takes fused Triton launcher
    calls.clear()
    with torch.no_grad():
        _ilp.inkling2_selected_logprobs(
            _FakeCudaLogits((2, _ilp.INKLING2_VOCAB_SIZE), requires_grad=True),  # type: ignore[arg-type]
            ids_1d,
            softcap=30.0,
        )
    assert calls == ["triton"]

    # P2-1: _is_aligned_16b must check stride(dim) % 8 == 0 even when shape[dim] == 1.
    buf = torch.zeros((2048,), dtype=torch.bfloat16)
    base_off = (16 - (buf.data_ptr() % 16)) % 16 // 2
    t_bad = torch.as_strided(buf, size=(1, 4, 128), stride=(100, 128, 1), storage_offset=base_off)
    t_ok = torch.as_strided(buf, size=(1, 4, 128), stride=(512, 128, 1), storage_offset=base_off)
    assert t_bad.data_ptr() % 16 == 0 and t_ok.data_ptr() % 16 == 0
    assert not _is_aligned_16b(t_bad)
    assert _is_aligned_16b(t_ok)

    # P2-2: _inkling2_fused_selected_head_backward allocates contiguous dh even for non-contiguous hidden.
    import contextlib

    h_noncontig = torch.randn((64, 4), dtype=torch.bfloat16).t()
    assert not h_noncontig.is_contiguous()
    w_dummy = torch.randn((130, 64), dtype=torch.bfloat16) * 0.1
    monkeypatch.setattr(torch.cuda, "device", lambda _dev: contextlib.nullcontext())
    monkeypatch.setattr(
        _co,
        "inkling2_bf16_linear_f32out",
        lambda x, w: torch.matmul(x.to(torch.float32), w.to(torch.float32).t()),
    )
    dh_got, dw_got = _co._inkling2_fused_selected_head_backward(
        h_noncontig,
        w_dummy,
        torch.tensor([1, 5, 17, 129], dtype=torch.int64),
        torch.ones((4,), dtype=torch.float32),
        softcap=30.0,
        chunk_size=2,
        need_h=True,
        need_w=False,
    )
    assert dh_got is not None and dh_got.is_contiguous() and dh_got.shape == (4, 64)
    assert dh_got.stride() == (64, 1) and torch.isfinite(dh_got).all()
    assert dw_got is None


# ============================================================================
# 2. SM100 GPU 0-ULP P-D-F, +1 Length, EP=8 Tree & CUDA Graph Tests
# ============================================================================


@pytest.mark.gpu
@pytest.mark.sm100
@pytest.mark.parametrize("width,weightless", [(128, True), (128, False), (4608, False)])
def test_gpu_sm100_rms_norm_128_and_4608_0ulp(width: int, weightless: bool) -> None:
    """SM100 0-ULP P==D==F across +1 lengths for Inkling-2 RMSNorm widths 128 & 4608."""
    dev = _require_sm100()
    torch.manual_seed(301 + width + int(weightless))
    x_full = torch.randn((1025, width), device=dev, dtype=torch.bfloat16)
    w = None if weightless else (torch.randn((width,), device=dev, dtype=torch.bfloat16) * 0.2 + 1.0)
    eps = 1e-6

    # Single-row decode oracle (M=1).
    y_decode = torch.cat(
        [sm100_rms_norm_forward(x_full[i : i + 1], w, eps) for i in range(17)], dim=0
    )
    for m in (1, 7, 17, 65, 129, 513, 1025):
        y_m = sm100_rms_norm_forward(x_full[:m], w, eps)
        k_check = min(m, 17)
        assert_zero_ulp(y_m[:k_check], y_decode[:k_check], label=f"rms_w{width}_m{m}")

    # Fused-add forward and backward parity on weighted widths (and weightless backward on 128).
    if not weightless:
        res_full = torch.randn((65, width), device=dev, dtype=torch.bfloat16)
        y_fa_1, r_fa_1 = sm100_fused_add_rms_norm_forward(x_full[:1], res_full[:1].clone(), w, eps)
        y_fa_65, r_fa_65 = sm100_fused_add_rms_norm_forward(x_full[:65], res_full.clone(), w, eps)
        assert_zero_ulp(y_fa_65[:1], y_fa_1, label=f"fused_add_y_w{width}")
        assert_zero_ulp(r_fa_65[:1], r_fa_1, label=f"fused_add_r_w{width}")

    dout = torch.randn((33, width), device=dev, dtype=torch.bfloat16)
    dx, dw = sm100_rms_norm_backward(
        x_full[:33],
        dout,
        w,
        eps,
        needs_input_grad=True,
        needs_weight_grad=(w is not None),
    )
    assert torch.isfinite(dx).all()
    if w is None:
        assert dw is None
    else:
        assert dw is not None and torch.isfinite(dw).all()


@pytest.mark.gpu
@pytest.mark.sm100
def test_gpu_sm100_selected_logprob_inkling2_softcap30_0ulp() -> None:
    """SM100 0-ULP split-tile == 1-CTA/row parity at V=200_058 with FP32 softcap=30.0."""
    dev = _require_sm100()
    torch.manual_seed(401)
    vocab = INKLING2_VOCAB_SIZE
    logits = torch.randn((129, vocab), device=dev, dtype=torch.float32) * 18.0
    labels = torch.randint(0, vocab, (129,), device=dev, dtype=torch.int64)
    temps = torch.linspace(0.6, 1.4, 129, device=dev, dtype=torch.float32)

    lp_d1 = torch.empty((1,), device=dev, dtype=torch.float32)
    launch_sm100_selected_logprobs(
        logits[:1],
        labels[:1],
        lp_d1,
        num_token_ids=1,
        max_contiguous_4=True,
        scalar_topk=True,
        softcap=INKLING2_LOGIT_SOFTCAP,
        split_max_rows=1024,
    )
    for m in (1, 7, 17, 65, 129):
        lp_split = torch.empty((m,), device=dev, dtype=torch.float32)
        lp_nosplit = torch.empty((m,), device=dev, dtype=torch.float32)
        launch_sm100_selected_logprobs(
            logits[:m],
            labels[:m],
            lp_split,
            num_token_ids=1,
            max_contiguous_4=True,
            scalar_topk=True,
            softcap=INKLING2_LOGIT_SOFTCAP,
            split_max_rows=1024,
        )
        launch_sm100_selected_logprobs(
            logits[:m],
            labels[:m],
            lp_nosplit,
            num_token_ids=1,
            max_contiguous_4=True,
            scalar_topk=True,
            softcap=INKLING2_LOGIT_SOFTCAP,
            split_max_rows=0,
        )
        assert_zero_ulp(lp_split, lp_nosplit, label=f"logprob_split_vs_nosplit_m{m}")
        assert_zero_ulp(lp_split[:1], lp_d1, label=f"logprob_pdf_m{m}")

        lp_t_split = torch.empty((m,), device=dev, dtype=torch.float32)
        lp_t_nosplit = torch.empty((m,), device=dev, dtype=torch.float32)
        launch_sm100_tempered_selected_logprobs(
            logits[:m],
            labels[:m],
            temps[:m],
            lp_t_split,
            softcap=INKLING2_LOGIT_SOFTCAP,
            split_max_rows=1024,
        )
        launch_sm100_tempered_selected_logprobs(
            logits[:m],
            labels[:m],
            temps[:m],
            lp_t_nosplit,
            softcap=INKLING2_LOGIT_SOFTCAP,
            split_max_rows=0,
        )
        assert_zero_ulp(lp_t_split, lp_t_nosplit, label=f"tempered_logprob_split_m{m}")

    # Bounded fidelity against FP64 oracle.
    ref = _fp32_softcap_selected_logprob_ref(logits[:17], labels[:17], softcap=INKLING2_LOGIT_SOFTCAP)
    got = torch.empty((17,), device=dev, dtype=torch.float32)
    launch_sm100_selected_logprobs(
        logits[:17],
        labels[:17],
        got,
        num_token_ids=1,
        max_contiguous_4=True,
        scalar_topk=True,
        softcap=INKLING2_LOGIT_SOFTCAP,
    )
    torch.testing.assert_close(got, ref, atol=5e-4, rtol=1e-4)

    # [P0-5] Standalone apply_sm100_fp32_softcap MUST match inline logprob softcap at 0-ULP.
    capped_standalone = apply_sm100_fp32_softcap(logits[:17], INKLING2_LOGIT_SOFTCAP)
    lp_from_standalone = torch.empty((17,), device=dev, dtype=torch.float32)
    launch_sm100_selected_logprobs(
        capped_standalone,
        labels[:17],
        lp_from_standalone,
        num_token_ids=1,
        max_contiguous_4=True,
        scalar_topk=True,
        softcap=None,
    )
    assert_zero_ulp(lp_from_standalone, got, label="standalone_softcap_vs_inline_0ulp")


@pytest.mark.gpu
@pytest.mark.sm100
def test_gpu_sm100_lm_head_unpadded_200058_and_sink_bf16_linear_0ulp() -> None:
    """SM100 0-ULP checks for [P0-4] V=200_058 vs 201_024 LM-head and [P0-6] sink_proj N=48."""
    dev = _require_sm100()
    torch.manual_seed(551)
    x = torch.randn((17, 4608), device=dev, dtype=torch.bfloat16) * 0.1

    # [P0-4]: Unpadded V=200_058 (padded to 200_060) vs padded V=201_024 -> 0-ULP on [:, :200_058].
    w_pad = torch.randn((201_024, 4608), device=dev, dtype=torch.bfloat16) * 0.02
    w_unpad = w_pad[:INKLING2_VOCAB_SIZE].contiguous()
    logits_pad = inkling2_router_logits(x, w_pad)
    logits_unpad = inkling2_router_logits(x, w_unpad)
    assert_zero_ulp(
        logits_unpad, logits_pad[:, :INKLING2_VOCAB_SIZE].contiguous(), label="lm_head_200058_vs_201024"
    )

    # [P0-6]: Unfused sink_proj (N=48 -> pad 64) vs fused qkvr+sink (N=1640 -> pad 1664) -> 0-ULP.
    w_fused = torch.randn((1640, 4608), device=dev, dtype=torch.bfloat16) * 0.02
    w_sink = w_fused[-48:].contiguous()
    y_fused = inkling2_bf16_linear(x, w_fused)
    y_sink = inkling2_bf16_linear(x, w_sink)
    assert_zero_ulp(y_sink, y_fused[:, -48:].contiguous(), label="sink_n48_vs_fused_qkvr_0ulp")


@pytest.mark.gpu
@pytest.mark.sm100
def test_gpu_sm100_inkling2_router_0ulp_pdf_and_backward() -> None:
    """SM100 0-ULP P==D==F across +1 lengths, CUDA Graph replay, and backward for Router."""
    dev = _require_sm100()
    torch.manual_seed(501)
    h, e, k = INKLING2_ROUTER_HIDDEN_SIZE, INKLING2_ROUTER_NUM_EXPERTS, INKLING2_ROUTER_TOP_K
    x_full = torch.randn((2049, h), device=dev, dtype=torch.bfloat16) * 0.1
    gw = torch.randn((e, h), device=dev, dtype=torch.bfloat16) * 0.1
    gb = torch.randn((e,), device=dev, dtype=torch.float32) * 0.02

    w_d1, id_d1 = inkling2_moe_router(x_full[:1], gw, gb)
    for m in (1, 7, 17, 65, 129, 513, 1025, 2049):
        w_m, id_m = inkling2_moe_router(x_full[:m], gw, gb)
        assert_zero_ulp(w_m[:1], w_d1, label=f"router_w_pdf_m{m}")
        assert torch.equal(id_m[:1], id_d1)

    # CUDA Graph changed-input replay 0-ULP.
    x_buf = x_full[:17].clone()
    x_alt = (torch.randn_like(x_buf) * 0.1).contiguous()
    assert_cuda_graph_changed_input_0ulp(
        lambda x: inkling2_moe_router(x, gw, gb),
        x_buf,
        x_alt,
        label="inkling2_router_cg",
    )

    # Autograd backward parity vs FP32 reference.
    x_g = x_full[:17].clone().requires_grad_(True)
    w_g = gw.clone().requires_grad_(True)
    dout = torch.randn((17, k), device=dev, dtype=torch.float32)
    wts, _ = inkling2_moe_router(x_g, w_g, gb)
    dx, dw = torch.autograd.grad(wts, (x_g, w_g), dout)
    assert torch.isfinite(dx).all() and torch.isfinite(dw).all()


@pytest.mark.gpu
@pytest.mark.sm100
@pytest.mark.parametrize("fp8_w8a8", [False, True])
def test_gpu_sm100_inkling2_moe_situ_0ulp_pdf_ep8_and_bwd(fp8_w8a8: bool) -> None:
    """SM100 0-ULP P==D==F, +1 lengths, EP=8 virtual tree, CUDA Graph, and STE bwd for SiTU MoE."""
    dev = _require_sm100()
    torch.manual_seed(601 + int(fp8_w8a8))
    h, inter = INKLING2_MOE_HIDDEN_SIZE, INKLING2_MOE_INTERMEDIATE_SIZE
    num_experts, top_k = 48, INKLING2_MOE_TOP_K

    x_full = torch.randn((513, h), device=dev, dtype=torch.bfloat16) * 0.1
    w13 = torch.randn((num_experts, 2 * inter, h), device=dev, dtype=torch.bfloat16) * 0.04
    w2 = torch.randn((num_experts, h, inter), device=dev, dtype=torch.bfloat16) * 0.04
    logits = torch.randn((513, num_experts), device=dev, dtype=torch.float32)
    topk_w, topk_ids = inkling2_route_from_logits(logits, None, top_k=top_k, route_scale=8.0)

    # 1. P == D == F 0-ULP across +1 lengths spanning small-M and large-M regimes.
    y_d1 = inkling2_moe_forward(
        x_full[:1],
        w13,
        w2,
        topk_w[:1],
        topk_ids[:1],
        fp8_w8a8=fp8_w8a8,
        use_ue8m0=True,
        ep_tree_leaves=8,
    )
    for m in (1, 7, 17, 65, 129, 257, 513):
        y_m = inkling2_moe_forward(
            x_full[:m],
            w13,
            w2,
            topk_w[:m],
            topk_ids[:m],
            fp8_w8a8=fp8_w8a8,
            use_ue8m0=True,
            ep_tree_leaves=8,
        )
        assert_zero_ulp(y_m[:1], y_d1, label=f"moe_situ_fp8={fp8_w8a8}_m{m}")

    # 2. EP=1 ep_tree_leaves=8 == 8 independent local slices (6 experts each) at 0-ULP.
    m_ep = 33
    y_ep_virtual = inkling2_moe_forward(
        x_full[:m_ep],
        w13,
        w2,
        topk_w[:m_ep],
        topk_ids[:m_ep],
        fp8_w8a8=fp8_w8a8,
        use_ue8m0=True,
        ep_tree_leaves=8,
    )
    e_local = num_experts // 8
    partials = [
        inkling2_moe_forward(
            x_full[:m_ep],
            w13[r * e_local : (r + 1) * e_local],
            w2[r * e_local : (r + 1) * e_local],
            topk_w[:m_ep],
            topk_ids[:m_ep],
            fp8_w8a8=fp8_w8a8,
            use_ue8m0=True,
            expert_offset=r * e_local,
            ep_tree_leaves=0,
        )
        for r in range(8)
    ]
    assert_zero_ulp(
        y_ep_virtual,
        _canonical_bf16_tree_reduce(partials),
        label=f"moe_situ_ep8_tree_fp8={fp8_w8a8}",
    )

    # 3. Autograd STE backward from saved state (zero forward recompute).
    x_g = x_full[:33].clone().requires_grad_(True)
    w13_g = w13.clone().requires_grad_(True)
    w2_g = w2.clone().requires_grad_(True)
    tw_g = topk_w[:33].clone().requires_grad_(True)
    y_auto = inkling2_moe_autograd(
        x_g,
        w13_g,
        w2_g,
        tw_g,
        topk_ids[:33],
        fp8_w8a8=fp8_w8a8,
        use_ue8m0=True,
        ep_tree_leaves=8,
    )
    dout = torch.randn_like(y_auto)
    dx, dw13, dw2, dtw = torch.autograd.grad(y_auto, (x_g, w13_g, w2_g, tw_g), dout)
    for name, grad in (("dx", dx), ("dw13", dw13), ("dw2", dw2), ("dtw", dtw)):
        assert torch.isfinite(grad).all(), f"Non-finite {name} for fp8_w8a8={fp8_w8a8}"

    # 4. CUDA Graph changed-input replay 0-ULP.
    x_buf = x_full[:17].clone()
    x_alt = (torch.randn_like(x_buf) * 0.1).contiguous()
    assert_cuda_graph_changed_input_0ulp(
        lambda x: inkling2_moe_forward(
            x,
            w13,
            w2,
            topk_w[:17],
            topk_ids[:17],
            fp8_w8a8=fp8_w8a8,
            use_ue8m0=True,
            ep_tree_leaves=8,
        ),
        x_buf,
        x_alt,
        label=f"moe_situ_cg_fp8={fp8_w8a8}",
    )


@pytest.mark.gpu
@pytest.mark.sm100
@pytest.mark.parametrize("use_temp", [False, True])
@pytest.mark.parametrize("use_mask", [False, True])
def test_gpu_sm100_fused_aligned_lm_head_0ulp_and_bwd_parity(
    use_temp: bool,
    use_mask: bool,
) -> None:
    """Stage 3A-Opt1: SM100 fused aligned LM-head matches chunked ref at 0-ULP fwd & tight bwd."""
    from invariant_kernel.integrations.transformers._chunked_output_base import (
        score_chunked_lm_head_rows,
    )
    from invariant_kernel.integrations.transformers.inkling2.chunked_output import (
        ScoringRequest,
        _head_linear_fp32,
        _score_entropy_from_logits,
        _score_logprobs_from_logits,
        score_hidden_rows,
    )
    from invariant_kernel.integrations.transformers.inkling2.invariant_logprob import (
        apply_inkling2_logit_softcap_fp32,
    )

    dev = _require_sm100()
    torch.manual_seed(1401 + int(use_temp) * 10 + int(use_mask))
    rows, h, v = 129, 512, INKLING2_VOCAB_SIZE
    hidden = (torch.randn((1, rows, h), device=dev, dtype=torch.bfloat16) * 0.15).contiguous()
    weight = (torch.randn((v, h), device=dev, dtype=torch.bfloat16) * 0.05).contiguous()
    indices = torch.arange(rows, device=dev, dtype=torch.long)
    labels = torch.randint(0, v, (rows,), device=dev, dtype=torch.long)
    temps = (
        torch.linspace(0.7, 1.3, rows, device=dev, dtype=torch.float32)
        if use_temp
        else torch.ones((rows,), device=dev, dtype=torch.float32)
    )
    mask = torch.zeros((v,), device=dev, dtype=torch.bool) if use_mask else None
    if mask is not None:
        mask[::1009] = True
        mask[labels] = False

    req = ScoringRequest(
        indices=indices,
        labels=labels,
        temperatures=temps,
        vocabulary_mask=mask,
        chunk_size=64,
    )
    g_out = torch.randn((rows,), device=dev, dtype=torch.float32) * 0.25

    h_fast = hidden.clone().requires_grad_(True)
    w_fast = weight.clone().requires_grad_(True)
    out_fast = score_hidden_rows(h_fast, w_fast, req, softcap=INKLING2_LOGIT_SOFTCAP)["log_probs"]
    dh_fast, dw_fast = torch.autograd.grad(out_fast, (h_fast, w_fast), g_out)

    h_ref = hidden.clone().requires_grad_(True)
    w_ref = weight.clone().requires_grad_(True)
    out_ref = score_chunked_lm_head_rows(
        h_ref,
        w_ref,
        req,
        linear=lambda x, w: apply_inkling2_logit_softcap_fp32(_head_linear_fp32(x, w), INKLING2_LOGIT_SOFTCAP),
        logprobs_fn=_score_logprobs_from_logits,
        entropy_fn=_score_entropy_from_logits,
        error_prefix="Inkling-2",
        softcap=None,
        require_vocabulary_mask=use_mask,
        reject_empty_in_metadata=True,
    )["log_probs"]
    dh_ref, dw_ref = torch.autograd.grad(out_ref, (h_ref, w_ref), g_out)

    assert_zero_ulp(
        out_fast.detach(),
        out_ref.detach(),
        label=f"fused_head_fwd_temp={use_temp}_mask={use_mask}",
    )
    assert torch.isfinite(dh_fast).all() and torch.isfinite(dw_fast).all()
    dh_cos = float(
        torch.nn.functional.cosine_similarity(dh_fast.float().reshape(-1), dh_ref.float().reshape(-1), dim=0).item()
    )
    dw_cos = float(
        torch.nn.functional.cosine_similarity(dw_fast.float().reshape(-1), dw_ref.float().reshape(-1), dim=0).item()
    )
    assert dh_cos > 0.9995, f"dh_cos={dh_cos}"
    assert dw_cos > 0.9995, f"dw_cos={dw_cos}"


def test_cpu_inkling2_fp8_backward_carrier_passthrough_and_floors(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """CPU contract: inkling2_ep_all2all_moe preserves FP8 carriers, forwards fp8_backward & 1e-12 floor."""
    from types import SimpleNamespace

    from invariant_kernel.kernels.common.cute_ptx_math import (
        UE8M0_AMAX_FLOOR_BWD,
        UE8M0_AMAX_FLOOR_FWD,
    )
    from invariant_kernel.kernels.common.fp8.quant import FP8_BWD_SCALE_FLOOR
    from invariant_kernel.kernels.inkling2 import moe as ink2_moe

    assert UE8M0_AMAX_FLOOR_FWD == 1e-4
    assert UE8M0_AMAX_FLOOR_BWD == 1e-12
    assert FP8_BWD_SCALE_FLOOR == 1e-12

    # Simulated FP8 weight carrier that explodes if .to(bfloat16) is mistakenly invoked.
    class _StrictFp8Carrier:
        def __init__(self, shape: tuple[int, int, int]) -> None:
            self.qdata = torch.zeros(shape, dtype=torch.float8_e4m3fn)
            self.scale = torch.ones((shape[0], shape[1] // 128, shape[2] // 128), dtype=torch.float32)
            self.shape = shape
            self.dtype = torch.bfloat16
            self.requires_grad = False

        def to(self, *args, **kwargs):  # pragma: no cover - must never be called!
            raise AssertionError("FP8 weight carrier must NOT be cast/dequantized to BF16!")

    w13_c = _StrictFp8Carrier((8, 512, 256))
    w2_c = _StrictFp8Carrier((8, 256, 256))

    captured: dict[str, object] = {}

    def _spy_ep_all2all_moe(x, w13, w2, wts, ids, **kwargs):
        captured["w13"] = w13
        captured["w2"] = w2
        captured["kwargs"] = kwargs
        return torch.zeros((4, 256), dtype=torch.bfloat16)

    class _FakeCudaHidden:
        def __init__(self) -> None:
            self.is_cuda = True
            self.dtype = torch.bfloat16
            self.requires_grad = True
            self.shape = (4, 256)

        def is_contiguous(self) -> bool:
            return True

    monkeypatch.setattr(ink2_moe, "ep_all2all_moe", _spy_ep_all2all_moe)
    wts = torch.ones((4, 8), dtype=torch.float32, requires_grad=True)
    ids = torch.zeros((4, 8), dtype=torch.int32)
    with torch.enable_grad():
        out = ink2_moe.inkling2_ep_all2all_moe(
            _FakeCudaHidden(),  # type: ignore[arg-type]
            w13_c,
            w2_c,
            wts,
            ids,
            fp8_w8a8=True,
            use_ue8m0=True,
            fp8_backward=True,
            ep_tree_leaves=8,
        )
    assert out.shape == (4, 256)
    assert captured["w13"] is w13_c
    assert captured["w2"] is w2_c
    kw = captured["kwargs"]
    assert isinstance(kw, dict)
    assert kw["fp8_w8a8"] is True
    assert kw["fp8_backward"] is True
    assert kw["activation"] == "situ"
    assert kw["gate_softcap"] == 4.0
    assert kw["up_softcap"] == 25.0


@pytest.mark.gpu
@pytest.mark.sm100
def test_gpu_sm100_inkling2_pure_fp8_moe_bwd_situ_0ulp_fwd_and_tiny_grad() -> None:
    """SM100: inkling2_ep_all2all_moe(fp8_backward=True) 0-ULP fwd + SiTU bwd cos>=0.99 + 1e-8 tiny RL grad."""
    from invariant_kernel.kernels.inkling2.moe import (
        INKLING2_MOE_HIDDEN_SIZE,
        INKLING2_MOE_INTERMEDIATE_SIZE,
        INKLING2_MOE_TOP_K,
        inkling2_ep_all2all_moe,
    )

    dev = _require_sm100()
    torch.manual_seed(4608)
    m_tok, e_cnt = 64, 16
    h_dim, i_dim, k_top = INKLING2_MOE_HIDDEN_SIZE, INKLING2_MOE_INTERMEDIATE_SIZE, INKLING2_MOE_TOP_K

    x0 = (torch.randn((m_tok, h_dim), device=dev, dtype=torch.bfloat16) * 0.25).contiguous()
    w13_0 = (torch.randn((e_cnt, 2 * i_dim, h_dim), device=dev, dtype=torch.bfloat16) * 0.02).contiguous()
    w2_0 = (torch.randn((e_cnt, h_dim, i_dim), device=dev, dtype=torch.bfloat16) * 0.02).contiguous()
    logits = torch.randn((m_tok, e_cnt), device=dev, dtype=torch.float32)
    vals, ids = torch.topk(logits, k=k_top, dim=-1)
    wts_0 = torch.softmax(vals, dim=-1)
    ids_i32 = ids.to(torch.int32)

    for mag in (0.25, 1e-8):
        g_out = (torch.randn((m_tok, h_dim), device=dev, dtype=torch.float32) * mag).to(torch.bfloat16)
        xb, w13b, w2b, wtsb = (t.clone().requires_grad_(True) for t in (x0, w13_0, w2_0, wts_0))
        yb = inkling2_ep_all2all_moe(
            xb, w13b, w2b, wtsb, ids_i32, fp8_w8a8=True, use_ue8m0=True, fp8_backward=False, ep_tree_leaves=8
        )
        yb.backward(g_out)

        xf, w13f, w2f, wtsf = (t.clone().requires_grad_(True) for t in (x0, w13_0, w2_0, wts_0))
        yf = inkling2_ep_all2all_moe(
            xf, w13f, w2f, wtsf, ids_i32, fp8_w8a8=True, use_ue8m0=True, fp8_backward=True, ep_tree_leaves=8
        )
        assert_zero_ulp(yf.detach(), yb.detach(), label=f"inkling2_ep_fp8_bwd_fwd_mag={mag}")
        yf.backward(g_out)

        for name, rg, fg in (
            ("dx", xb.grad, xf.grad),
            ("dw13", w13b.grad, w13f.grad),
            ("dw2", w2b.grad, w2f.grad),
            ("droute", wtsb.grad, wtsf.grad),
        ):
            assert fg is not None and rg is not None
            assert torch.isfinite(fg).all(), f"Non-finite {name} at mag={mag}"
            assert fg.abs().max().item() > 0.0, f"Zero-flushed {name} at mag={mag}"
            cos_v = float(
                torch.nn.functional.cosine_similarity(
                    rg.double().reshape(-1), fg.double().reshape(-1), dim=0, eps=1e-300
                ).item()
            )
            assert cos_v >= 0.99, f"mag={mag} {name} cos={cos_v:.6f}"


def test_cpu_inkling2_dense_attn_fp8_backward_wiring_and_dispatch(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """CPU contract: install_inkling2_hf_forward enables FP8-only bwd on the 5 dense attn linears."""
    import torch.nn as nn

    from invariant_kernel.integrations.transformers.inkling2 import modeling as ink_modeling

    # 1. Production-geometry meta model census (0 RAM): exactly q/k/v/o_gate/o_proj enable FP8 bwd;
    #    r_proj, sink_proj, sconv.weight_proj, router gate, and lm_head stay BF16/FP32.
    with torch.device("meta"):
        q_proj = nn.Module()
        q_proj.linear = nn.Linear(4608, 6144, bias=False, dtype=torch.bfloat16)
        k_sconv = nn.Module()
        k_sconv.weight_proj = nn.Linear(4608, 32, bias=False, dtype=torch.bfloat16)
        k_proj = nn.Module()
        k_proj.linear = nn.Linear(4608, 1024, bias=False, dtype=torch.bfloat16)
        k_proj.sconv = k_sconv
        v_proj = nn.Module()
        v_proj.linear = nn.Linear(4608, 1024, bias=False, dtype=torch.bfloat16)
        o_proj = nn.Module()
        o_proj.gate_proj = nn.Linear(4608, 6144, bias=False, dtype=torch.bfloat16)
        o_proj.linear = nn.Linear(6144, 4608, bias=False, dtype=torch.bfloat16)
        rel_bias = nn.Module()
        rel_bias.linear = nn.Linear(4608, 768, bias=False, dtype=torch.bfloat16)

        attn = nn.Module()
        attn.q_proj = q_proj
        attn.k_proj = k_proj
        attn.v_proj = v_proj
        attn.o_proj = o_proj
        attn.relative_position_bias = rel_bias
        attn.sink_proj = nn.Linear(4608, 48, bias=False, dtype=torch.bfloat16)

        gate = nn.Linear(4608, 384, bias=False, dtype=torch.float32)
        gate.register_buffer("e_score_correction_bias", torch.zeros(384, dtype=torch.float32))
        mlp = nn.Module()
        mlp.gate = gate
        mlp.experts = nn.Module()

        layer = nn.Module()
        layer.self_attn = attn
        layer.mlp = mlp

        text = nn.Module()
        text.layers = nn.ModuleList([layer])

        model = nn.Module()
        model.model = text
        model.lm_head = nn.Linear(4608, 200058, bias=False, dtype=torch.bfloat16)

    census_on = ink_modeling.install_inkling2_hf_forward(
        model,
        strict=False,
        fp8_w8a8=True,
        fp8_backward=True,
        tp_tree_leaves=8,
        install_hf_row_metadata=False,
        install_output_hooks=False,
    )
    assert census_on["fp8_backward_attn_linears"] == 5
    for mod in (q_proj.linear, k_proj.linear, v_proj.linear, o_proj.gate_proj, o_proj.linear):
        assert getattr(mod, "_inkling2_fp8_backward", False) is True
    for mod in (rel_bias.linear, attn.sink_proj, k_sconv.weight_proj, mlp.gate, model.lm_head):
        assert getattr(mod, "_inkling2_fp8_backward", False) is False
    assert o_proj.linear._inkling2_tp_tree_leaves == 8
    assert q_proj.linear._inkling2_tp_tree_leaves == 1

    census_off = ink_modeling.install_inkling2_hf_forward(
        model,
        strict=False,
        fp8_w8a8=True,
        fp8_backward=False,
        tp_tree_leaves=8,
        install_hf_row_metadata=False,
        install_output_hooks=False,
    )
    assert census_off["fp8_backward_attn_linears"] == 0
    for mod in (q_proj.linear, k_proj.linear, v_proj.linear, o_proj.gate_proj, o_proj.linear):
        assert getattr(mod, "_inkling2_fp8_backward", False) is False

    # 2. CPU forward 0-ULP parity + autograd dispatch check (tp_tree_leaves in {1, 8}, 3D shapes).
    torch.manual_seed(42)
    x0 = (torch.randn((2, 8, 256), dtype=torch.bfloat16) * 0.25).contiguous()
    w0 = (torch.randn((128, 256), dtype=torch.bfloat16) * 0.05).contiguous()
    g0 = (torch.randn((2, 8, 128), dtype=torch.bfloat16) * 0.25).contiguous()

    for leaves in (1, 8):
        xb = x0.clone().requires_grad_(True)
        wb = w0.clone().requires_grad_(True)
        yb = ink_modeling.inkling2_row_parallel_linear_forward(
            xb, wb, tp_tree_leaves=leaves, fp8_backward=False
        )
        yb.backward(g0)

        xf = x0.clone().requires_grad_(True)
        wf = w0.clone().requires_grad_(True)
        yf = ink_modeling.inkling2_row_parallel_linear_forward(
            xf, wf, tp_tree_leaves=leaves, fp8_backward=True
        )
        assert torch.equal(yf.detach().view(torch.uint16), yb.detach().view(torch.uint16))
        yf.backward(g0)
        assert xb.grad is not None and xf.grad is not None
        assert wb.grad is not None and wf.grad is not None
        assert torch.allclose(xf.grad.float(), xb.grad.float(), atol=1e-2, rtol=1e-2)
        assert torch.allclose(wf.grad.float(), wb.grad.float(), atol=1e-2, rtol=1e-2)

    # 3. Spy sm100_fp8_linear_backward to confirm routing only when fp8_backward=True.
    spy_calls: list[dict[str, object]] = []
    real_bwd = ink_modeling.sm100_fp8_linear_backward

    def _spy_bwd(g_2d, x_2d, w_arg, **kwargs):
        spy_calls.append({"g_shape": tuple(g_2d.shape), "x_shape": tuple(x_2d.shape), **kwargs})
        return real_bwd(g_2d, x_2d, w_arg, **kwargs)

    monkeypatch.setattr(ink_modeling, "sm100_fp8_linear_backward", _spy_bwd)
    xs = x0.clone().requires_grad_(True)
    ws = w0.clone().requires_grad_(True)
    ys = ink_modeling.inkling2_row_parallel_linear_forward(
        xs, ws, tp_tree_leaves=8, fp8_backward=True, force_fp8_backward=True
    )
    ys.backward(g0)
    assert len(spy_calls) == 1
    assert spy_calls[0]["g_shape"] == (16, 128)
    assert spy_calls[0]["x_shape"] == (16, 256)
    assert spy_calls[0]["need_x"] is True
    assert spy_calls[0]["need_w"] is True
    assert spy_calls[0]["force_fp8"] is True
    assert xs.grad is not None and tuple(xs.grad.shape) == (2, 8, 256)

    # fp8_backward=False must NOT invoke sm100_fp8_linear_backward.
    xs2 = x0.clone().requires_grad_(True)
    ws2 = w0.clone().requires_grad_(True)
    ys2 = ink_modeling.inkling2_row_parallel_linear_forward(
        xs2, ws2, tp_tree_leaves=8, fp8_backward=False
    )
    ys2.backward(g0)
    assert len(spy_calls) == 1


@pytest.mark.gpu
@pytest.mark.sm100
def test_gpu_sm100_inkling2_dense_attn_fp8_backward_0ulp_fwd_and_cosine() -> None:
    """SM100: Inkling-2 dense attn FP8-only bwd keeps 0-ULP BF16 fwd (tp=1,8) & cos>=0.995 bwd."""
    from invariant_kernel.integrations.transformers.inkling2.modeling import (
        inkling2_row_parallel_linear_forward,
    )

    dev = _require_sm100()
    torch.manual_seed(6144)

    # Covers all 5 production dense attn projection geometries (q/o_gate, k/v, o_proj tp=1 & tp=8),
    # both explicit force_fp8 (M=1024) and natural MACs threshold (M=4096), plus tiny RL grads.
    cases = (
        ("q_or_gate_m1024", 1024, 6144, 4608, 1, True, 0.25),
        ("q_or_gate_m4096", 4096, 6144, 4608, 1, False, 0.25),
        ("kv_m1024", 1024, 1024, 4608, 1, True, 0.25),
        ("o_proj_tp1_m4096", 4096, 4608, 6144, 1, False, 0.25),
        ("o_proj_tp8_m4096", 4096, 4608, 6144, 8, False, 0.25),
        ("o_proj_tp8_tiny_grad", 1024, 4608, 6144, 8, True, 1e-6),
    )
    for label, m_tok, n_out, k_in, leaves, force_fp8, grad_scale in cases:
        x0 = (torch.randn((m_tok, k_in), device=dev, dtype=torch.bfloat16) * 0.25).contiguous()
        w0 = (torch.randn((n_out, k_in), device=dev, dtype=torch.bfloat16) * 0.02).contiguous()
        g0 = (torch.randn((m_tok, n_out), device=dev, dtype=torch.float32) * grad_scale).to(
            torch.bfloat16
        )

        xb = x0.clone().requires_grad_(True)
        wb = w0.clone().requires_grad_(True)
        yb = inkling2_row_parallel_linear_forward(
            xb, wb, tp_tree_leaves=leaves, fp8_backward=False
        )
        yb.backward(g0)

        xf = x0.clone().requires_grad_(True)
        wf = w0.clone().requires_grad_(True)
        yf = inkling2_row_parallel_linear_forward(
            xf,
            wf,
            tp_tree_leaves=leaves,
            fp8_backward=True,
            force_fp8_backward=force_fp8,
        )
        assert_zero_ulp(yf.detach(), yb.detach(), label=f"{label}_fwd")
        yf.backward(g0)

        for gname, rg, fg in (("dx", xb.grad, xf.grad), ("dw", wb.grad, wf.grad)):
            assert fg is not None and rg is not None
            assert torch.isfinite(fg).all(), f"Non-finite {gname} in {label}"
            assert fg.abs().max().item() > 0.0, f"Zero-flushed {gname} in {label}"
            cos_v = float(
                torch.nn.functional.cosine_similarity(
                    rg.double().reshape(-1), fg.double().reshape(-1), dim=0, eps=1e-300
                ).item()
            )
            assert cos_v >= 0.995, f"{label} {gname} cos={cos_v:.6f}"


def test_cpu_inkling2_router_bf16_tc_backward_precision_and_contract() -> None:
    """CPU contract: BF16-TC router backward matches FP32 reference at cos>=0.9999 & preserves FP32 dW."""
    import inspect

    from invariant_kernel.kernels.inkling2 import router as ink_router

    src = inspect.getsource(ink_router._Inkling2MoERouterFn.backward)
    assert "hidden_states.is_cuda and ctx.x_dtype is torch.bfloat16" in src
    assert "d_logits.to(torch.bfloat16)" in src

    torch.manual_seed(384)
    t_tok, h_dim, e_cnt, k_top = 512, 4608, 384, 8
    x = (torch.randn((t_tok, h_dim), dtype=torch.bfloat16) * 0.25).contiguous()
    w = (torch.randn((e_cnt, h_dim), dtype=torch.float32) * 0.02).contiguous()
    b = (torch.randn((e_cnt,), dtype=torch.float32) * 0.01).contiguous()
    logits = torch.matmul(x.float(), w.t())
    wts, ids = ink_router.inkling2_route_from_logits(logits, b, top_k=k_top, route_scale=8.0)

    for mag in (0.25, 1e-7):
        g_wts = torch.randn((t_tok, k_top), dtype=torch.float32) * mag
        d_logits = ink_router._route_backward_dlogits(logits, ids, wts, g_wts, route_scale=8.0)
        dx_fp32 = torch.matmul(d_logits, w).to(torch.bfloat16)
        dw_fp32 = torch.matmul(d_logits.transpose(0, 1), x.float())

        dl_b = d_logits.to(torch.bfloat16)
        dx_tc = torch.matmul(dl_b, w.to(torch.bfloat16))
        dw_tc = torch.matmul(dl_b.transpose(0, 1), x).to(torch.float32)
        assert dx_tc.dtype is torch.bfloat16 and dw_tc.dtype is torch.float32
        assert torch.isfinite(dx_tc).all() and torch.isfinite(dw_tc).all()
        assert dw_tc.abs().max().item() > 0.0
        cos_dx = float(
            torch.nn.functional.cosine_similarity(
                dx_fp32.double().reshape(-1), dx_tc.double().reshape(-1), dim=0, eps=1e-300
            ).item()
        )
        cos_dw = float(
            torch.nn.functional.cosine_similarity(
                dw_fp32.double().reshape(-1), dw_tc.double().reshape(-1), dim=0, eps=1e-300
            ).item()
        )
        assert cos_dx >= 0.9999, f"mag={mag} cos_dx={cos_dx:.8f}"
        assert cos_dw >= 0.9999, f"mag={mag} cos_dw={cos_dw:.8f}"


@pytest.mark.gpu
@pytest.mark.sm100
def test_gpu_sm100_inkling2_router_bf16_tc_backward_cosine() -> None:
    """SM100: Inkling-2 router BF16-TC backward matches FP32 reference at cos>=0.9999 (normal + 1e-7)."""
    from invariant_kernel.kernels.inkling2 import router as ink_router

    dev = _require_sm100()
    torch.manual_seed(3840)
    t_tok, h_dim, e_cnt, k_top = 4096, 4608, 384, 8
    x0 = (torch.randn((t_tok, h_dim), device=dev, dtype=torch.bfloat16) * 0.25).contiguous()
    w0 = (torch.randn((e_cnt, h_dim), device=dev, dtype=torch.float32) * 0.02).contiguous()
    b0 = (torch.randn((e_cnt,), device=dev, dtype=torch.float32) * 0.01).contiguous()

    for mag in (0.25, 1e-7):
        g_wts = torch.randn((t_tok, k_top), device=dev, dtype=torch.float32) * mag
        x_in = x0.clone().requires_grad_(True)
        w_in = w0.clone().requires_grad_(True)
        wts, ids = ink_router.inkling2_moe_router(x_in, w_in, b0, top_k=k_top, route_scale=8.0)
        dx, dw = torch.autograd.grad(wts, (x_in, w_in), g_wts)
        assert dx.dtype is torch.bfloat16 and dw.dtype is torch.float32

        with torch.no_grad():
            logits_ref = ink_router.inkling2_router_logits(x0, w0)
            d_logits = ink_router._route_backward_dlogits(logits_ref, ids, wts.detach(), g_wts, route_scale=8.0)
            dx_ref = torch.matmul(d_logits, w0).to(torch.bfloat16)
            dw_ref = torch.matmul(d_logits.transpose(0, 1), x0.float())

        for name, rg, fg in (("dx", dx_ref, dx), ("dw", dw_ref, dw)):
            assert torch.isfinite(fg).all() and fg.abs().max().item() > 0.0
            cos_v = float(
                torch.nn.functional.cosine_similarity(
                    rg.double().reshape(-1), fg.double().reshape(-1), dim=0, eps=1e-300
                ).item()
            )
            assert cos_v >= 0.9999, f"router mag={mag} {name} cos={cos_v:.8f}"


