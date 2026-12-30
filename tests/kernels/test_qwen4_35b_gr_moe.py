# Copyright (c) 2026 ByteDance Ltd. and/or its affiliates
# SPDX-License-Identifier: MIT

"""CPU contract & SM100 GPU 0-ULP / P-D-F / backward tests for Qwen4-35B GR, Linear & MoE."""

from __future__ import annotations

import pytest
import torch
import torch.nn.functional as F

from invariant_kernel.kernels.common.arch import is_sm100
from invariant_kernel.kernels.common.dist_p2p import canonical_bf16_tree_reduce
from invariant_kernel.kernels.common.fp8.linear import sm100_fp8_linear_forward
from invariant_kernel.kernels.common.fp8.moe import fp8_moe_prepare_expert_weights
from invariant_kernel.kernels.common.fp8.quant import fp8_quantize_weight_128x128
from invariant_kernel.kernels.common.fp8.tp_tree_cute import sm100_fp8_tp_tree_cute_forward
from invariant_kernel.kernels.common.linear import sm100_core
from invariant_kernel.kernels.common.linear.virtual_sm100 import VirtualGemmSm100
from invariant_kernel.kernels.common.moe.sm100_swiglu_backward import (
    sm100_swiglu_moe_backward_from_state,
)
from invariant_kernel.kernels.qwen38 import (
    linear as q38_linear,
    linear_configs as q38_linear_configs,
    linear_fp8 as q38_linear_fp8,
    linear_sm100 as q38_sm100,
    moe as q38_moe,
    moe_complete as q38_moe_complete,
    moe_fp8 as q38_moe_fp8,
    o_projection_cute as q38_oproj_cute,
)
from invariant_kernel.kernels.qwen38.gr import (
    fused_ops as gr_fused_ops,
    fused_up_gate as gr_fused_up_gate,
    gate_pdl as gr_gate_pdl_mod,
    gated_residual as gr_mod,
    glue as gr_glue,
    virtual as gr_virtual,
)
from invariant_kernel.kernels.qwen38.gr.virtual import explicit_pdl as gr_explicit_pdl
from invariant_kernel.kernels.qwen38.spec import (
    QWEN38_FLASH_NEXT_SPEC,
    QWEN4_35B_A3B_SPEC,
)

from _shared.numerics import (
    assert_cuda_graph_changed_input_0ulp,
    assert_zero_ulp,
)
from _shared.refs import deepgemm_nk_ref, reference_bk64_n1


def _require_sm100() -> torch.device:
    if not torch.cuda.is_available():
        pytest.skip("SM100 CUDA required")
    device = torch.device("cuda")
    if not is_sm100(device):
        pytest.skip("SM100 CUDA required")
    return device


def _grad_cosine(actual: torch.Tensor, expected: torch.Tensor) -> float:
    a = actual.detach().float().reshape(-1)
    b = expected.detach().float().reshape(-1)
    return float(F.cosine_similarity(a, b, dim=0).item())


def _ref_grouped_rms_norm_fp32(
    x: torch.Tensor, w: torch.Tensor, eps: float = 1e-6
) -> torch.Tensor:
    m, hyper = x.shape
    h = hyper // 4
    xf = x.float().view(m, 4, h)
    wf = w.float().view(1, 4, h)
    rstd = torch.rsqrt(xf.pow(2).mean(dim=-1, keepdim=True) + eps)
    return (xf * rstd * (1.0 + wf)).view(m, hyper)


def _ref_swiglu_moe_fp32(
    x: torch.Tensor,
    w13: torch.Tensor,
    w2: torch.Tensor,
    weights: torch.Tensor,
    ids: torch.Tensor,
) -> torch.Tensor:
    m, h = x.shape
    xf = x.float()
    w13f = w13.float()
    w2f = w2.float()
    wf = weights.float()
    inter = w13.shape[1] // 2
    out = torch.zeros((m, h), dtype=torch.float32, device=x.device)
    top_k = ids.shape[1]
    for tok in range(m):
        for k in range(top_k):
            eid = int(ids[tok, k].item())
            if eid < 0:
                continue
            fc1 = xf[tok] @ w13f[eid].t()
            act = F.silu(fc1[:inter]) * fc1[inter:]
            out[tok] = out[tok] + wf[tok, k] * (act @ w2f[eid].t())
    return out


# ---------------------------------------------------------------------------
# 1. CPU Contracts
# ---------------------------------------------------------------------------


def test_qwen4_35b_gr_linear_moe_cpu_contracts() -> None:
    """Verify Qwen4-35B tables, dispatch keys, virtual_splits kwarg, and FP8 policy on CPU."""
    valid_core = set(sm100_core.CANDIDATE_SPEC_KEYS)
    valid_custom = (
        set(q38_sm100._QWEN38_CUSTOM_LEAN_SPECS)
        | set(q38_sm100._QWEN38_CUSTOM_QUACK_SPECS)
    )

    # Model spec 1-indexed PLE layer IDs (config.json layer 2 == 0-indexed layers.1)
    assert QWEN38_FLASH_NEXT_SPEC.ple_layer_ids == (2,)
    assert QWEN4_35B_A3B_SPEC.ple_layer_ids == (2,)

    # VirtualGemmSm100 virtual_splits kwarg & virtual tile selection schedules
    vg_q4 = VirtualGemmSm100(128, 128, cluster_m=2, virtual_splits=8)
    assert vg_q4.virtual_splits == 8
    vg_q38 = VirtualGemmSm100(128, 128, cluster_m=2)
    assert vg_q38.virtual_splits == 10
    for k, n_vals in ((8192, (4, 256, 272)), (10240, (4, 320, 336))):
        assert gr_virtual._ALLOWED_N_BY_K[k] == n_vals
        for n in n_vals:
            assert gr_virtual._selected_virtual_config(64, n, k) is None
            if n == 4:
                assert gr_virtual._selected_virtual_config(128, n, k) is None
            else:
                assert gr_virtual._selected_virtual_config(128, n, k) is None
            assert gr_virtual._selected_virtual_config(4096, n, k) is not None
            assert gr_virtual._selected_virtual_config(32768, n, k) is not None

    # GR shapes & fused_up_gate tile divisors
    assert gr_mod.QWEN4_35B_GR_LINEAR_SHAPES == QWEN4_35B_A3B_SPEC.gr.linear_shapes
    assert {(256, 8192), (8192, 256), (4, 8192), (272, 8192)} == set(
        gr_mod.QWEN4_35B_GR_LINEAR_SHAPES
    )
    for m in (1, 16, 128, 512, 1024, 4096):
        nt_q4 = gr_fused_up_gate._select_nt_tiles(m, hidden_size=2048)
        assert nt_q4 in (2, 4, 8) and 16 % nt_q4 == 0
        nt_q38 = gr_fused_up_gate._select_nt_tiles(m, hidden_size=2560)
        assert nt_q38 in (2, 5, 10) and 20 % nt_q38 == 0

    # Linear configs & SM100 dispatch tables
    for shape in (
        (272, 8192),
        (256, 8192),
        (4, 8192),
        (8192, 256),
        (248320, 2048),
        (8192, 2048),
        (2048, 2048),
        (10240, 2048),
        (12288, 2048),
        (4096, 2048),
        (64, 2048),
        (32, 2048),
        (9856, 2048),
        (640, 2048),
        (512, 2048),
        (2048, 4096),
    ):
        cfg = q38_linear_configs.qwen38_linear_config(128, shape[0], shape[1])
        assert cfg["BLOCK_SIZE_K"] in (64, 128, 256, 512)

    assert q38_sm100.QWEN4_35B_VLLM_SM100_SHAPES <= q38_sm100.QWEN38_VLLM_SM100_SHAPES
    for (n, k), buckets in q38_sm100.QWEN4_35B_SM100_DISPATCH.items():
        assert buckets[-1][0] == sm100_core._INF
        for _, key in buckets:
            assert key in valid_core, ((n, k), key)
        for m in (0, 1, 17, 128, 1025, 8192):
            assert q38_sm100.select_qwen38_vllm_spec(n, k, m) in (valid_core | valid_custom)

    for (n, k), buckets in q38_sm100.QWEN4_35B_MOE_SHARED_SM100_DISPATCH.items():
        assert buckets[-1][0] == sm100_core._INF
        for _, key in buckets:
            assert key in valid_core, ((n, k), key)

    for m in (0, 1, 17, 128, 512, 1025, 8192):
        assert q38_sm100.select_qwen38_n1_spec(m, 2048) in q38_sm100._QWEN38_N1_LEAN_SPECS
        assert q38_sm100.select_qwen38_head_spec(m, 2048) in valid_core

    # FP8 linear naming policy on Qwen4-35B shapes
    assert q38_linear_fp8.qwen38_is_fp8_linear_name(
        "model.layers.3.self_attn.q_proj", (8192, 2048)
    )
    assert q38_linear_fp8.qwen38_is_fp8_linear_name(
        "model.layers.3.self_attn.o_proj", (2048, 4096)
    )
    assert q38_linear_fp8.qwen38_is_fp8_linear_name(
        "model.layers.0.linear_attn.in_proj_qkvz", (12288, 2048), include_gdn=True
    )
    assert not q38_linear_fp8.qwen38_is_fp8_linear_name(
        "model.layers.0.linear_attn.in_proj_ba", (64, 2048), include_gdn=True
    )
    assert not q38_linear_fp8.qwen38_is_fp8_linear_name(
        "model.layers.0.mlp.gate", (256, 2048), include_gdn=True, include_lm_head=True
    )
    assert not q38_linear_fp8.qwen38_is_fp8_linear_name(
        "model.layers.0.mlp.shared_expert.gate_proj", (512, 2048), include_gdn=True
    )
    assert q38_linear_fp8.qwen38_is_fp8_linear_name(
        "lm_head", (248320, 2048), include_lm_head=True
    )


# ---------------------------------------------------------------------------
# 2. GR Forward 0-ULP (H=2048, hyper=8192, lowrank=256, merged=272, split_k=8)
# ---------------------------------------------------------------------------


@pytest.mark.gpu
@pytest.mark.sm100
def test_qwen4_35b_gr_forward_0ulp() -> None:
    """Verify exact 0-ULP GR forward paths for Qwen4-35B across M in {1, 7, 17, 128, 1025, 4096}."""
    device = _require_sm100()
    torch.manual_seed(4351)
    h, hyper, low_rank, merged = 2048, 8192, 256, 272
    m_max = 4096
    ms = (1, 7, 17, 128, 1025, 4096)

    x_pool = (torch.randn((m_max, hyper), dtype=torch.float32) * 0.25).bfloat16().to(device)
    norm_w = (torch.randn((hyper,), dtype=torch.float32) * 0.1).bfloat16().to(device)
    w_down = (torch.randn((low_rank, hyper), dtype=torch.float32) * 0.02).bfloat16().to(device)
    w_inj = (torch.randn((4, hyper), dtype=torch.float32) * 0.02).bfloat16().to(device)
    w_merged = torch.zeros((merged, hyper), dtype=torch.bfloat16, device=device)
    w_merged[:low_rank].copy_(w_down)
    w_merged[low_rank : low_rank + 4].copy_(w_inj)
    w_up = (torch.randn((hyper, low_rank), dtype=torch.float32) * 0.02).bfloat16().to(device)
    block_pool = (torch.randn((m_max, h), dtype=torch.float32) * 0.25).bfloat16().to(device)
    inj_pool = (torch.randn((m_max, 4), dtype=torch.float32) * 0.25).bfloat16().to(device)

    # B=1 decode references for row 0
    x_row0 = x_pool[:1].contiguous()
    norm_row0 = gr_mod.qwen38_gr_grouped_rms_norm_forward(x_row0, norm_w)
    down_row0 = gr_mod.qwen38_gr_linear_forward(norm_row0, w_down)
    inj_row0 = gr_mod.qwen38_gr_linear_forward(norm_row0, w_inj)
    merged_row0 = gr_mod.qwen38_gr_linear_forward(norm_row0, w_merged)
    assert_zero_ulp(merged_row0[:, :low_rank], down_row0, label="Q4 GR merged vs down B=1")
    assert_zero_ulp(
        merged_row0[:, low_rank : low_rank + 4], inj_row0, label="Q4 GR merged vs inj B=1"
    )
    lora_row0 = gr_glue.silu(down_row0)
    up_row0 = gr_mod.qwen38_gr_linear_forward(lora_row0, w_up)
    assert_zero_ulp(up_row0, deepgemm_nk_ref(lora_row0, w_up), label="Q4 GR up vs DG B=1")
    gate_row0 = gr_gate_pdl_mod.gr_gate_pdl(norm_row0, up_row0)

    for m in ms:
        xm = x_pool[:m].contiguous()
        bm = block_pool[:m].contiguous()
        im = inj_pool[:m].contiguous()

        # 1. Grouped RMSNorm forward (batch invariance & non-zero finite)
        norm_m = gr_mod.qwen38_gr_grouped_rms_norm_forward(xm, norm_w)
        assert_zero_ulp(norm_m[:1], norm_row0, label=f"Q4 GR norm B=1==B={m}")

        # 2. GR linear forward for all 4 shapes: (256,8192), (4,8192), (272,8192), (8192,256)
        down_m = gr_mod.qwen38_gr_linear_forward(norm_m, w_down)
        inj_m = gr_mod.qwen38_gr_linear_forward(norm_m, w_inj)
        merged_m = gr_mod.qwen38_gr_linear_forward(norm_m, w_merged)
        assert_zero_ulp(down_m[:1], down_row0, label=f"Q4 GR down B=1==B={m}")
        assert_zero_ulp(inj_m[:1], inj_row0, label=f"Q4 GR inj B=1==B={m}")
        assert_zero_ulp(merged_m[:1], merged_row0, label=f"Q4 GR merged B=1==B={m}")
        assert_zero_ulp(merged_m[:, :low_rank], down_m, label=f"Q4 GR merged[:256]==down m={m}")
        assert_zero_ulp(
            merged_m[:, low_rank : low_rank + 4], inj_m, label=f"Q4 GR merged[256:260]==inj m={m}"
        )

        # Direct virtual_gemm (split_k=8) vs explicit_gemm_pdl (split_k=8) parity check
        out_virt = torch.empty((m, low_rank), dtype=torch.bfloat16, device=device)
        gr_virtual.virtual_gemm(norm_m, w_down, out_virt, tile_m=128, tile_n=128)
        assert_zero_ulp(out_virt, down_m, label=f"Q4 GR virtual_gemm S8 vs gr_gemm m={m}")

        out_pdl = torch.empty_strided((m, 4), (8, 1), dtype=torch.bfloat16, device=device)
        gr_explicit_pdl.explicit_gemm_pdl(norm_m, w_inj, out_pdl)
        assert_zero_ulp(out_pdl, inj_m, label=f"Q4 GR explicit_gemm_pdl N=4 S8 m={m}")

        # 3. Glue SiLU + merged silu_and_inject_scale
        lora_m = gr_glue.silu(down_m)
        lora_merged, inj_scale_merged = gr_glue.silu_and_inject_scale_from_merged(merged_m)
        inj_scale_sep = gr_glue.inject_scale(inj_m)
        assert_zero_ulp(lora_merged, lora_m, label=f"Q4 GR glue merged silu m={m}")
        assert_zero_ulp(inj_scale_merged, inj_scale_sep, label=f"Q4 GR glue inject_scale m={m}")

        # 4. GR up linear (8192, 256) vs DeepGEMM + gr_gate_pdl + fused_up_gate
        up_m = gr_mod.qwen38_gr_linear_forward(lora_m, w_up)
        assert_zero_ulp(up_m, deepgemm_nk_ref(lora_m, w_up), label=f"Q4 GR up vs DG m={m}")

        gate_m = gr_gate_pdl_mod.gr_gate_pdl(norm_m, up_m)
        assert_zero_ulp(gate_m[:1], gate_row0, label=f"Q4 GR gate_pdl B=1==B={m}")

        fused_out = gr_fused_up_gate.gr_up_gate_forward(lora_m, w_up, norm_m)
        assert_zero_ulp(fused_out, gate_m, label=f"Q4 GR fused_up_gate m={m}")

        fused_out2, fused_logits = gr_fused_up_gate.gr_up_gate_forward_with_logits(
            lora_m, w_up, norm_m
        )
        assert_zero_ulp(fused_out2, gate_m, label=f"Q4 GR fused_up_gate_with_logits out m={m}")
        assert_zero_ulp(fused_logits, up_m, label=f"Q4 GR fused_up_gate_with_logits logits m={m}")

        # 5. Glue combine_norm + fused_ops gr_inject_combine_fwd & gr_inject_combine_norm_fwd
        # Note: glue.combine_norm takes raw injection logits and applies inject_scale internally,
        # while fused_ops.gr_inject_combine* take pre-scaled injection_weights = glue.inject_scale(im).
        im_scaled = gr_glue.inject_scale(im)
        comb_sep = gr_fused_ops.gr_inject_combine_fwd(xm, bm, im_scaled)
        comb_glue_no_w, _ = gr_glue.combine_norm(xm, bm, im, weight=None)
        assert_zero_ulp(comb_sep, comb_glue_no_w, label=f"Q4 GR inject_combine vs glue m={m}")

        comb_glue_out, comb_glue_norm = gr_glue.combine_norm(xm, bm, im, weight=norm_w, eps=1e-6)
        norm_after_sep = gr_mod.qwen38_gr_grouped_rms_norm_forward(comb_sep, norm_w, eps=1e-6)
        assert_zero_ulp(comb_glue_out, comb_sep, label=f"Q4 GR glue combine_norm out m={m}")
        assert_zero_ulp(comb_glue_norm, norm_after_sep, label=f"Q4 GR glue combine_norm norm m={m}")

        comb_f, norm_f, rstd_f = gr_fused_ops.gr_inject_combine_norm_fwd(
            xm, bm, im_scaled, norm_w, eps=1e-6, store_rstd=True
        )
        assert_zero_ulp(comb_f, comb_sep, label=f"Q4 GR inject_combine_norm comb m={m}")
        assert_zero_ulp(norm_f, norm_after_sep, label=f"Q4 GR inject_combine_norm norm m={m}")
        assert rstd_f is not None and rstd_f.shape == (m, 4) and torch.isfinite(rstd_f).all()

    # CUDA Graph changed-input 0-ULP replay on Qwen4-35B GR CuTe paths
    m_cg = 128
    lora_a = (torch.randn((m_cg, low_rank), dtype=torch.float32) * 0.25).bfloat16().to(device)
    lora_b = (torch.randn((m_cg, low_rank), dtype=torch.float32) * 0.25).bfloat16().to(device)
    norm_a = (torch.randn((m_cg, hyper), dtype=torch.float32) * 0.25).bfloat16().to(device)
    norm_b = (torch.randn((m_cg, hyper), dtype=torch.float32) * 0.25).bfloat16().to(device)

    assert_cuda_graph_changed_input_0ulp(
        lambda l_in, n_in: gr_fused_up_gate.gr_up_gate_forward(l_in, w_up, n_in),
        (lora_a, norm_a),
        (lora_b, norm_b),
        label="Q4 GR fused_up_gate CUDA Graph",
    )
    assert_cuda_graph_changed_input_0ulp(
        lambda n_in: gr_mod.qwen38_gr_linear_forward(n_in, w_down),
        (norm_a,),
        (norm_b,),
        label="Q4 GR down S8 CUDA Graph",
    )


# ---------------------------------------------------------------------------
# 3. GR Backward Accuracy (H=2048, hyper=8192, lowrank=256, chunks=4)
# ---------------------------------------------------------------------------


@pytest.mark.gpu
@pytest.mark.sm100
def test_qwen4_35b_gr_backward_accuracy() -> None:
    """Verify Qwen4-35B GR backward paths (4-CTA CuTe + Triton 4x512 + gate + silu + inject) vs FP32."""
    device = _require_sm100()
    torch.manual_seed(4352)
    h, hyper, low_rank = 2048, 8192, 256
    eps = 1e-6

    for m in (1, 17, 128, 1025):
        x = (torch.randn((m, hyper), dtype=torch.float32) * 0.3).bfloat16().to(device)
        w = (torch.randn((hyper,), dtype=torch.float32) * 0.1).bfloat16().to(device)
        dy = (torch.randn((m, hyper), dtype=torch.float32) * 0.3).bfloat16().to(device)

        # FP32 autograd reference for grouped RMSNorm
        x_ref = x.detach().float().requires_grad_(True)
        w_ref = w.detach().float().requires_grad_(True)
        y_ref = _ref_grouped_rms_norm_fp32(x_ref, w_ref, eps=eps)
        (y_ref * dy.float()).sum().backward()
        dx_ref, dw_ref = x_ref.grad, w_ref.grad

        # 1. _Qwen38GroupedRmsNorm autograd (saves rstd -> CuTe 4-CTA backward on SM100)
        x_a = x.clone().requires_grad_(True)
        w_a = w.clone().requires_grad_(True)
        y_a = gr_mod._Qwen38GroupedRmsNorm.apply(x_a, w_a, eps)
        y_a.backward(dy)
        assert _grad_cosine(x_a.grad, dx_ref) > 0.9999, f"RMSNorm autograd dx m={m}"
        assert _grad_cosine(w_a.grad, dw_ref) > 0.9999, f"RMSNorm autograd dw m={m}"

        # 2. Triton 4x512 fallback (rstd=None)
        dx_tri, dw_tri = gr_mod._run_sm100_grouped_rms_norm_backward(
            x, dy, w, eps, needs_input_grad=True, needs_weight_grad=True, rstd=None
        )
        assert _grad_cosine(dx_tri, dx_ref) > 0.9999, f"RMSNorm Triton 4x512 dx m={m}"
        assert _grad_cosine(dw_tri, dw_ref) > 0.9999, f"RMSNorm Triton 4x512 dw m={m}"

        # 3. Fused RMSNorm backward + residual + inject (all 4 (has_res, has_inj) combos)
        rstd = torch.rsqrt(
            x.float().view(m, 4, h).pow(2).mean(dim=-1) + eps
        ).contiguous()
        grad_res = (torch.randn((m, hyper), dtype=torch.float32) * 0.2).bfloat16().to(device)
        d_inj = (torch.randn((m, 4), dtype=torch.float32) * 0.2).bfloat16().to(device)
        w_inj = (torch.randn((4, hyper), dtype=torch.float32) * 0.05).bfloat16().to(device)
        for has_res in (False, True):
            for has_inj in (False, True):
                dx_f, dw_f = gr_fused_ops.gr_grouped_rms_norm_bwd_add_res_sm100(
                    x,
                    dy,
                    w,
                    eps,
                    needs_input_grad=True,
                    needs_weight_grad=True,
                    rstd=rstd,
                    grad_residual=grad_res if has_res else None,
                    d_inj_logits=d_inj if has_inj else None,
                    w_inject=w_inj if has_inj else None,
                )
                dy_eff = dy.float() + (d_inj.float() @ w_inj.float()) if has_inj else dy.float()
                xf_r = x.detach().float().requires_grad_(True)
                wf_r = w.detach().float().requires_grad_(True)
                (_ref_grouped_rms_norm_fp32(xf_r, wf_r, eps=eps) * dy_eff).sum().backward()
                expected_dx = xf_r.grad + (grad_res.float() if has_res else 0.0)
                expected_dw = wf_r.grad
                assert _grad_cosine(dx_f, expected_dx) > 0.9999, (
                    f"fused rms bwd dx m={m} res={has_res} inj={has_inj}"
                )
                assert _grad_cosine(dw_f, expected_dw) > 0.9999, (
                    f"fused rms bwd dw m={m} res={has_res} inj={has_inj}"
                )

        # 4. Fused inject-combine backward (CuTe PDL 4-chunk)
        blk = (torch.randn((m, h), dtype=torch.float32) * 0.3).bfloat16().to(device)
        inj = (torch.randn((m, 4), dtype=torch.float32) * 0.3).bfloat16().to(device)
        db, dw_i = gr_fused_ops.gr_inject_combine_bwd_sm100(
            dy, blk, inj, need_db=True, need_dw=True
        )
        dy_4h = dy.float().view(m, 4, h)
        db_ref = (dy_4h * inj.float().unsqueeze(-1)).sum(dim=1)
        dw_i_ref = (dy_4h * blk.float().unsqueeze(1)).sum(dim=-1)
        assert _grad_cosine(db, db_ref) > 0.9999, f"inject_combine bwd db m={m}"
        assert _grad_cosine(dw_i, dw_i_ref) > 0.9999, f"inject_combine bwd dw m={m}"

        # 5. gr_gate_pdl_backward & glue.silu_backward
        logits = (torch.randn((m, hyper), dtype=torch.float32) * 0.5).bfloat16().to(device)
        dout_h = (torch.randn((m, h), dtype=torch.float32) * 0.3).bfloat16().to(device)
        dn_gate, dl_gate = gr_gate_pdl_mod.gr_gate_pdl_backward(x, logits, dout_h)
        xn_r = x.detach().float().view(m, 4, h).requires_grad_(True)
        lg_r = logits.detach().float().view(m, 4, h).requires_grad_(True)
        g_out = (xn_r * torch.sigmoid(lg_r)).sum(dim=1)
        (g_out * dout_h.float()).sum().backward()
        assert _grad_cosine(dn_gate, xn_r.grad.view(m, hyper)) > 0.9999, f"gate bwd dn m={m}"
        assert _grad_cosine(dl_gate, lg_r.grad.view(m, hyper)) > 0.9999, f"gate bwd dl m={m}"

        s_in = (torch.randn((m, low_rank), dtype=torch.float32) * 0.5).bfloat16().to(device)
        s_dy = (torch.randn((m, low_rank), dtype=torch.float32) * 0.3).bfloat16().to(device)
        ds = gr_glue.silu_backward(s_in, s_dy)
        sr = s_in.detach().float().requires_grad_(True)
        (F.silu(sr * 0.25) * s_dy.float()).sum().backward()
        assert _grad_cosine(ds, sr.grad) > 0.9999, f"glue silu bwd m={m}"

        is_in = (torch.randn((m, 4), dtype=torch.float32) * 0.5).bfloat16().to(device)
        is_dy = (torch.randn((m, 4), dtype=torch.float32) * 0.3).bfloat16().to(device)
        dis = gr_glue.inject_scale_backward(is_in, is_dy)
        isr = is_in.detach().float().requires_grad_(True)
        ((2.0 * torch.sigmoid(isr * 0.25)) * is_dy.float()).sum().backward()
        assert _grad_cosine(dis, isr.grad) > 0.9999, f"glue inject_scale bwd m={m}"


# ---------------------------------------------------------------------------
# 4. SM100 Linear BF16 + FP8 W8A8 0-ULP (Qwen4-35B TP=1 + TP=2/4)
# ---------------------------------------------------------------------------


@pytest.mark.gpu
@pytest.mark.sm100
def test_qwen4_35b_linear_bf16_and_fp8_0ulp() -> None:
    """Verify Qwen4-35B SM100 BF16 & FP8 W8A8 linear 0-ULP (incl. LM head rowmax & O-proj)."""
    device = _require_sm100()
    torch.manual_seed(4353)

    # 1. BF16 attention / PLE / GDN / QSA / router shapes vs DeepGEMM NK ref
    bf16_shapes = (
        (8192, 2048),   # QSA q_proj / GDN qkv / PLE key_proj
        (2048, 2048),   # PLE value_proj / TP=2 O-proj
        (10240, 2048),  # PLE merged kv_proj
        (12288, 2048),  # GDN TP=1 qkvz
        (4096, 2048),   # GDN z
        (64, 2048),     # GDN TP=1 ba
        (32, 2048),     # GDN a / b
        (9856, 2048),   # QSA TP=1 merged qkv + index
        (9216, 2048),   # QSA TP=1 merged qkv
        (640, 2048),    # QSA index_qk
        (512, 2048),    # QSA k / v
        (256, 2048),    # MoE router
        (2048, 4096),   # TP=1 O-proj
    )
    for n, k in bf16_shapes:
        w = (torch.randn((n, k), dtype=torch.float32) * 0.02).bfloat16().to(device)
        for m in (1, 17, 128, 513):
            x = (torch.randn((m, k), dtype=torch.float32) * 0.25).bfloat16().to(device)
            ref = deepgemm_nk_ref(x, w)
            cand = q38_linear.qwen38_bf16_linear_forward(x, w)
            assert_zero_ulp(cand, ref, label=f"Q4 BF16 linear {(n, k)} m={m}")

            out_vllm = torch.empty((m, n), dtype=torch.bfloat16, device=device)
            q38_sm100.run_qwen38_vllm_sm100_linear_into(x, w, out_vllm)
            assert_zero_ulp(out_vllm, ref, label=f"Q4 vLLM SM100 linear {(n, k)} m={m}")

    # PLE value_proj dedicated entry (2048, 2048) & N=1 scalar gate (1, 2048)
    w_ple = (torch.randn((2048, 2048), dtype=torch.float32) * 0.02).bfloat16().to(device)
    w_n1 = (torch.randn((1, 2048), dtype=torch.float32) * 0.02).bfloat16().to(device)
    for m in (1, 17, 128, 1025):
        x = (torch.randn((m, 2048), dtype=torch.float32) * 0.25).bfloat16().to(device)
        out_ple = torch.empty((m, 2048), dtype=torch.bfloat16, device=device)
        q38_sm100.run_qwen38_ple_value_sm100_linear_into(x, w_ple, out_ple)
        assert_zero_ulp(out_ple, deepgemm_nk_ref(x, w_ple), label=f"Q4 PLE value_proj m={m}")

        out_n1 = torch.empty((m, 1), dtype=torch.bfloat16, device=device)
        q38_sm100.run_qwen38_n1_sm100_linear_into(x, w_n1, out_n1)
        assert_zero_ulp(out_n1, reference_bk64_n1(x, w_n1), label=f"Q4 N=1 scalar gate m={m}")

    # 2. LM head (248320, 2048) + fused rowmax
    w_head = (torch.randn((248320, 2048), dtype=torch.float32) * 0.02).bfloat16().to(device)
    for m in (1, 17, 256, 512, 513):
        x = (torch.randn((m, 2048), dtype=torch.float32) * 0.25).bfloat16().to(device)
        ref = deepgemm_nk_ref(x, w_head)
        out_h = torch.empty((m, 248320), dtype=torch.bfloat16, device=device)
        q38_sm100.run_qwen38_head_sm100_linear_into(x, w_head, out_h)
        assert_zero_ulp(out_h, ref, label=f"Q4 LM head (248320,2048) m={m}")
        if m == 512:
            out_rm = torch.empty((m, 248320), dtype=torch.bfloat16, device=device)
            row_max = torch.empty((m,), dtype=torch.float32, device=device)
            ws: dict[str, torch.Tensor] = {}
            q38_sm100.run_qwen38_head_sm100_linear_with_rowmax_into(
                x, w_head, out_rm, row_max, workspace=ws
            )
            assert_zero_ulp(out_rm, ref, label="Q4 LM head rowmax logits m=512")
            assert_zero_ulp(
                row_max, ref.float().amax(dim=1), label="Q4 LM head rowmax amax m=512"
            )
    del w_head
    torch.cuda.empty_cache()

    # 3. BF16 O-projection (2048, 4096): TP=1 direct single-GEMM + TP=2/TP=4 tree parity
    w_o = (torch.randn((2048, 4096), dtype=torch.float32) * 0.02).bfloat16().to(device)
    for m in (1, 17, 128, 1025):
        x_o = (torch.randn((m, 4096), dtype=torch.float32) * 0.25).bfloat16().to(device)
        ref_tp1 = deepgemm_nk_ref(x_o, w_o)

        # TP=1 default (no TP tree)
        y_fsdp = q38_linear.qwen38_fsdp_attention_output_projection(x_o, w_o)
        y_oracle, leaves_o = q38_linear.qwen38_fsdp_attention_output_projection_oracle(x_o, w_o)
        y_rollout, _ = q38_linear.qwen38_attention_output_projection(x_o, w_o, tp_size=1)
        y_cute = torch.empty((m, 2048), dtype=torch.bfloat16, device=device)
        q38_oproj_cute.qwen38_o_projection_cute_forward(x_o, w_o, y_cute)
        assert_zero_ulp(y_fsdp, ref_tp1, label=f"Q4 O-proj TP=1 FSDP m={m}")
        assert_zero_ulp(y_oracle, ref_tp1, label=f"Q4 O-proj TP=1 oracle m={m}")
        assert_zero_ulp(leaves_o[0], ref_tp1, label=f"Q4 O-proj TP=1 leaf0 m={m}")
        assert_zero_ulp(y_rollout, ref_tp1, label=f"Q4 O-proj TP=1 rollout m={m}")
        assert_zero_ulp(y_cute, ref_tp1, label=f"Q4 O-proj TP=1 cute m={m}")

    for tp in (2, 4):
        x_o = (torch.randn((128, 4096), dtype=torch.float32) * 0.25).bfloat16().to(device)
        y_fsdp = q38_linear.qwen38_fsdp_attention_output_projection(x_o, w_o, tp_size=tp)
        y_oracle, _ = q38_linear.qwen38_fsdp_attention_output_projection_oracle(
            x_o, w_o, tp_size=tp
        )
        k_local = 4096 // tp
        rx = torch.stack(
            [x_o[:, r * k_local : (r + 1) * k_local].contiguous() for r in range(tp)], dim=0
        )
        rw = torch.stack(
            [w_o[:, r * k_local : (r + 1) * k_local].contiguous() for r in range(tp)], dim=0
        )
        y_rollout, _ = q38_linear.qwen38_attention_output_projection(rx, rw, tp_size=tp)
        assert_zero_ulp(y_fsdp, y_oracle, label=f"Q4 O-proj TP={tp} FSDP vs oracle")
        assert_zero_ulp(y_rollout, y_oracle, label=f"Q4 O-proj TP={tp} rollout vs oracle")

    # 4. FP8 W8A8 Linear & O-projection (2048, 4096) TP=1 direct single-GEMM & TP=2 tree
    for n, k in ((8192, 2048), (9856, 2048), (640, 2048), (512, 2048), (2048, 4096)):
        w_bf16 = (torch.randn((n, k), dtype=torch.float32) * 0.02).bfloat16().to(device)
        w_fp8, w_scale = fp8_quantize_weight_128x128(
            w_bf16, use_ue8m0=True, round_bf16=True, transform_for_deepgemm=True
        )
        x_pool = (torch.randn((257, k), dtype=torch.float32) * 0.4).bfloat16().to(device)
        ref_b1 = sm100_fp8_linear_forward(x_pool[:1].contiguous(), w_fp8, w_scale, use_ue8m0=True)
        for m in (1, 17, 128, 257):
            cand = sm100_fp8_linear_forward(x_pool[:m].contiguous(), w_fp8, w_scale, use_ue8m0=True)
            assert_zero_ulp(cand[:1], ref_b1, label=f"Q4 FP8 linear {(n, k)} B=1==B={m}")

    for tp in (1, 2):
        k_leaf = 4096 // tp
        rank_q = [
            fp8_quantize_weight_128x128(
                w_o[:, r * k_leaf : (r + 1) * k_leaf].contiguous(),
                use_ue8m0=True,
                round_bf16=True,
                transform_for_deepgemm=True,
            )
            for r in range(tp)
        ]
        for m in (1, 17, 128, 513):
            x_o = (torch.randn((m, 4096), dtype=torch.float32) * 0.4).bfloat16().to(device)
            if tp == 1:
                ref_fp8 = sm100_fp8_linear_forward(
                    x_o, rank_q[0][0], rank_q[0][1], use_ue8m0=True
                )
            else:
                leaves_fp8 = [
                    sm100_fp8_linear_forward(
                        x_o[:, r * k_leaf : (r + 1) * k_leaf].contiguous(),
                        rank_q[r][0],
                        rank_q[r][1],
                        use_ue8m0=True,
                    )
                    for r in range(tp)
                ]
                ref_fp8 = canonical_bf16_tree_reduce(torch.stack(leaves_fp8, dim=0))
            cand_fp8 = q38_linear_fp8.qwen38_fp8_fsdp_o_projection(x_o, w_o, tp_size=tp)
            assert_zero_ulp(cand_fp8, ref_fp8, label=f"Q4 FP8 O-proj TP={tp} m={m}")

            out_cute_fp8 = torch.empty((m, 2048), dtype=torch.bfloat16, device=device)
            if tp == 1:
                q38_linear_fp8.qwen38_fp8_fsdp_o_projection(
                    x_o, w_o, tp_size=1, output=out_cute_fp8
                )
            else:
                sm100_fp8_tp_tree_cute_forward(
                    x_o, w_o, out_cute_fp8, tp_size=tp
                )
            assert_zero_ulp(out_cute_fp8, ref_fp8, label=f"Q4 FP8 O-proj cute TP={tp} m={m}")


# ---------------------------------------------------------------------------
# 5. Complete MoE (E=256, K=8, H=2048, I=512 + 1 shared, ep_tree_leaves=0)
# ---------------------------------------------------------------------------


@pytest.mark.gpu
@pytest.mark.sm100
def test_qwen4_35b_moe_bf16_and_fp8_0ulp_and_backward() -> None:
    """Verify Qwen4-35B MoE (256E/K=8/H=2048/I=512, ep_tree_leaves=0) BF16 & FP8 P==D==F + bwd."""
    device = _require_sm100()
    torch.manual_seed(4354)
    e, top_k, h, inter = 256, 8, 2048, 512
    ms = (1, 8, 65, 256, 2049)

    router = (torch.randn((e, h), dtype=torch.float32) * 0.05).bfloat16().to(device)
    w13 = (torch.randn((e, 2 * inter, h), dtype=torch.float32) * 0.02).bfloat16().to(device)
    w2 = (torch.randn((e, h, inter), dtype=torch.float32) * 0.02).bfloat16().to(device)
    gate = (torch.randn((inter, h), dtype=torch.float32) * 0.02).bfloat16().to(device)
    up = (torch.randn((inter, h), dtype=torch.float32) * 0.02).bfloat16().to(device)
    down = (torch.randn((h, inter), dtype=torch.float32) * 0.02).bfloat16().to(device)
    scalar_gate = (torch.randn((1, h), dtype=torch.float32) * 0.05).bfloat16().to(device)

    x_pool = (torch.randn((max(ms), h), dtype=torch.float32) * 0.25).bfloat16().to(device)

    # Shared split_silu_and_mul & inductor_silu_and_mul on Qwen4-35B widths
    for width in (64, 128, 256, 512):
        g_t = (torch.randn((17, width), dtype=torch.float32) * 0.5).bfloat16().to(device)
        u_t = (torch.randn((17, width), dtype=torch.float32) * 0.5).bfloat16().to(device)
        gu_t = torch.cat([g_t, u_t], dim=1).contiguous()
        y_split = q38_moe.qwen38_split_silu_and_mul(g_t, u_t)
        y_ind = q38_moe.qwen38_inductor_silu_and_mul(gu_t)
        assert_zero_ulp(y_split, y_ind, label=f"Q4 shared silu_and_mul width={width}")

    # Empty M=0 check (BF16 & FP8)
    x0 = x_pool[:0].contiguous()
    o0, l0, wt0, id0 = q38_moe_complete.qwen38_complete_moe_forward(
        x0, router, w13, w2, gate, up, down, scalar_gate
    )
    assert o0.shape == (0, h) and l0.shape == (0, e) and wt0.shape == (0, top_k) and id0.shape == (0, top_k)
    o0s, _, _, _, st0 = q38_moe_fp8.qwen38_fp8_complete_moe_forward_with_state(
        x0, router, w13, w2, gate, up, down, scalar_gate
    )
    assert o0s.shape == (0, h) and st0[5].shape == (e + 1,)

    # B=1 decode references for BF16 and FP8
    (w13_fp8, w13_scale), (w2_fp8, w2_scale) = fp8_moe_prepare_expert_weights(
        w13, w2, use_ue8m0=True
    )
    x_b1 = x_pool[:1].contiguous()
    bf16_d_out, bf16_d_logits, bf16_d_wts, bf16_d_ids = q38_moe_complete.qwen38_local_moe_forward(
        x_b1, router, w13, w2, gate, up, down, scalar_gate, owner=0, ep_size=1
    )
    fp8_d_out, fp8_d_logits, fp8_d_wts, fp8_d_ids = q38_moe_fp8.qwen38_fp8_local_moe_forward(
        x_b1,
        router,
        w13_fp8,
        w13_scale,
        w2_fp8,
        w2_scale,
        gate,
        up,
        down,
        scalar_gate,
        owner=0,
        ep_size=1,
    )

    for m in ms:
        xm = x_pool[:m].contiguous()

        # BF16: F (complete default ep_tree_leaves=None->0) == P (local ep_size=1) == D (B=1)
        f_out, f_logits, f_wts, f_ids = q38_moe_complete.qwen38_complete_moe_forward(
            xm, router, w13, w2, gate, up, down, scalar_gate
        )
        p_out, p_logits, p_wts, p_ids = q38_moe_complete.qwen38_local_moe_forward(
            xm, router, w13, w2, gate, up, down, scalar_gate, owner=0, ep_size=1
        )
        assert_zero_ulp(f_out, p_out, label=f"Q4 BF16 MoE F==P out m={m}")
        assert_zero_ulp(f_logits, p_logits, label=f"Q4 BF16 MoE F==P logits m={m}")
        assert_zero_ulp(f_wts, p_wts, label=f"Q4 BF16 MoE F==P wts m={m}")
        assert_zero_ulp(f_ids, p_ids, label=f"Q4 BF16 MoE F==P ids m={m}")
        assert_zero_ulp(f_out[:1], bf16_d_out, label=f"Q4 BF16 MoE F==D B=1 m={m}")
        assert_zero_ulp(f_ids[:1], bf16_d_ids, label=f"Q4 BF16 MoE F==D ids m={m}")

        # FP8 W8A8: F (complete default ep_tree_leaves=None->0) == P (local ep_size=1) == D (B=1)
        ff_out, ff_logits, ff_wts, ff_ids = q38_moe_fp8.qwen38_fp8_complete_moe_forward(
            xm, router, w13, w2, gate, up, down, scalar_gate
        )
        fp_out, fp_logits, fp_wts, fp_ids = q38_moe_fp8.qwen38_fp8_local_moe_forward(
            xm,
            router,
            w13_fp8,
            w13_scale,
            w2_fp8,
            w2_scale,
            gate,
            up,
            down,
            scalar_gate,
            owner=0,
            ep_size=1,
        )
        assert_zero_ulp(ff_out, fp_out, label=f"Q4 FP8 MoE F==P out m={m}")
        assert_zero_ulp(ff_logits, fp_logits, label=f"Q4 FP8 MoE F==P logits m={m}")
        assert_zero_ulp(ff_wts, fp_wts, label=f"Q4 FP8 MoE F==P wts m={m}")
        assert_zero_ulp(ff_ids, fp_ids, label=f"Q4 FP8 MoE F==P ids m={m}")
        assert_zero_ulp(ff_out[:1], fp8_d_out, label=f"Q4 FP8 MoE F==D B=1 m={m}")
        assert_zero_ulp(ff_ids[:1], fp8_d_ids, label=f"Q4 FP8 MoE F==D ids m={m}")

    # Padding mask parity check (BF16 + FP8)
    m_pad = 17
    x_pad = x_pool[:m_pad].contiguous()
    pad_mask = torch.zeros((m_pad,), dtype=torch.bool, device=device)
    pad_mask[-3:] = True
    f_pad, _, _, ids_pad = q38_moe_complete.qwen38_complete_moe_forward(
        x_pad, router, w13, w2, gate, up, down, scalar_gate, is_padding=pad_mask
    )
    p_pad, _, _, p_ids_pad = q38_moe_complete.qwen38_local_moe_forward(
        x_pad, router, w13, w2, gate, up, down, scalar_gate, owner=0, ep_size=1, is_padding=pad_mask
    )
    assert_zero_ulp(f_pad, p_pad, label="Q4 BF16 MoE is_padding F==P")
    assert (ids_pad[-3:] == -1).all() and (p_ids_pad[-3:] == -1).all()

    ff_pad, _, _, ff_ids_pad = q38_moe_fp8.qwen38_fp8_complete_moe_forward(
        x_pad, router, w13, w2, gate, up, down, scalar_gate, is_padding=pad_mask
    )
    fp_pad, _, _, _ = q38_moe_fp8.qwen38_fp8_local_moe_forward(
        x_pad,
        router,
        w13_fp8,
        w13_scale,
        w2_fp8,
        w2_scale,
        gate,
        up,
        down,
        scalar_gate,
        owner=0,
        ep_size=1,
        is_padding=pad_mask,
    )
    assert_zero_ulp(ff_pad, fp_pad, label="Q4 FP8 MoE is_padding F==P")
    assert (ff_ids_pad[-3:] == -1).all()

    # Backward accuracy: BF16 & FP8 STE routed backward_from_state vs FP32 SwiGLU autograd ref
    m_bwd = 65
    x_bwd = x_pool[:m_bwd].contiguous()
    grad_out = (torch.randn((m_bwd, h), dtype=torch.float32) * 0.25).bfloat16().to(device)

    out_bf16_fwd, _, _, _ = q38_moe_complete.qwen38_complete_moe_forward(
        x_bwd, router, w13, w2, gate, up, down, scalar_gate
    )
    out_bf16_st, _, wts_bwd, ids_bwd, bf16_state = (
        q38_moe_complete.qwen38_complete_moe_forward_with_state(
            x_bwd, router, w13, w2, gate, up, down, scalar_gate
        )
    )
    assert_zero_ulp(out_bf16_st, out_bf16_fwd, label="Q4 BF16 MoE with_state 0-ULP")
    dx_b, dw13_b, dw2_b, droute_b = sm100_swiglu_moe_backward_from_state(
        bf16_state, grad_out, release_state=True
    )

    out_fp8_fwd, _, _, _ = q38_moe_fp8.qwen38_fp8_complete_moe_forward(
        x_bwd, router, w13, w2, gate, up, down, scalar_gate
    )
    out_fp8_st, _, _, _, fp8_state = q38_moe_fp8.qwen38_fp8_complete_moe_forward_with_state(
        x_bwd, router, w13, w2, gate, up, down, scalar_gate
    )
    assert_zero_ulp(out_fp8_st, out_fp8_fwd, label="Q4 FP8 MoE with_state 0-ULP")
    dx_f, dw13_f, dw2_f, droute_f = sm100_swiglu_moe_backward_from_state(
        fp8_state, grad_out, release_state=True
    )

    # FP32 reference for routed SwiGLU MoE backward
    xr = x_bwd.detach().float().requires_grad_(True)
    w13r = w13.detach().float().requires_grad_(True)
    w2r = w2.detach().float().requires_grad_(True)
    wtr = wts_bwd.detach().float().requires_grad_(True)
    y_ref = _ref_swiglu_moe_fp32(xr, w13r, w2r, wtr, ids_bwd)
    (y_ref * grad_out.float()).sum().backward()

    assert _grad_cosine(dx_b, xr.grad) > 0.999, "Q4 BF16 MoE bwd dx"
    assert _grad_cosine(dw13_b, w13r.grad) > 0.999, "Q4 BF16 MoE bwd dw13"
    assert _grad_cosine(dw2_b, w2r.grad) > 0.999, "Q4 BF16 MoE bwd dw2"
    assert _grad_cosine(droute_b, wtr.grad) > 0.999, "Q4 BF16 MoE bwd droute"

    assert _grad_cosine(dx_f, dx_b) > 0.99, "Q4 FP8 STE MoE bwd dx"
    assert _grad_cosine(dw13_f, dw13_b) > 0.99, "Q4 FP8 STE MoE bwd dw13"
    assert _grad_cosine(dw2_f, dw2_b) > 0.99, "Q4 FP8 STE MoE bwd dw2"
    assert _grad_cosine(droute_f, droute_b) > 0.99, "Q4 FP8 STE MoE bwd droute"


# ---------------------------------------------------------------------------
# 6. Qwen3.8 (H=2560, lowrank=320, E=512, K=10, ep_tree_leaves=4) Regression
# ---------------------------------------------------------------------------


@pytest.mark.gpu
@pytest.mark.sm100
def test_qwen38_regression_gr_linear_moe() -> None:
    """Quick regression check proving Qwen3.8 (H=2560/320/512E/K=10/EP4) stays exact 0-ULP."""
    device = _require_sm100()
    torch.manual_seed(3838)

    # 1. Qwen3.8 GR forward (H=2560, hyper=10240, lowrank=320, split_k=10) + backward
    m = 65
    h, hyper, low_rank = 2560, 10240, 320
    x_gr = (torch.randn((m, hyper), dtype=torch.float32) * 0.25).bfloat16().to(device)
    nw = (torch.randn((hyper,), dtype=torch.float32) * 0.1).bfloat16().to(device)
    wd = (torch.randn((low_rank, hyper), dtype=torch.float32) * 0.02).bfloat16().to(device)
    wu = (torch.randn((hyper, low_rank), dtype=torch.float32) * 0.02).bfloat16().to(device)
    norm = gr_mod.qwen38_gr_grouped_rms_norm_forward(x_gr, nw)
    down = gr_mod.qwen38_gr_linear_forward(norm, wd)
    lora = gr_glue.silu(down)
    up = gr_mod.qwen38_gr_linear_forward(lora, wu)
    assert_zero_ulp(up, deepgemm_nk_ref(lora, wu), label="Q38 GR up vs DG")
    gate = gr_gate_pdl_mod.gr_gate_pdl(norm, up)
    fused_gate = gr_fused_up_gate.gr_up_gate_forward(lora, wu, norm)
    assert_zero_ulp(fused_gate, gate, label="Q38 GR fused_up_gate")

    dy = (torch.randn((m, hyper), dtype=torch.float32) * 0.25).bfloat16().to(device)
    xa = x_gr.clone().requires_grad_(True)
    wa = nw.clone().requires_grad_(True)
    gr_mod._Qwen38GroupedRmsNorm.apply(xa, wa, 1e-6).backward(dy)
    xr = x_gr.detach().float().requires_grad_(True)
    wr = nw.detach().float().requires_grad_(True)
    (_ref_grouped_rms_norm_fp32(xr, wr, 1e-6) * dy.float()).sum().backward()
    assert _grad_cosine(xa.grad, xr.grad) > 0.9999
    assert _grad_cosine(wa.grad, wr.grad) > 0.9999

    # 2. Qwen3.8 Linear + TP4 O-projection (2560, 6144)
    xo = (torch.randn((m, 6144), dtype=torch.float32) * 0.25).bfloat16().to(device)
    wo = (torch.randn((2560, 6144), dtype=torch.float32) * 0.02).bfloat16().to(device)
    y_o = q38_linear.qwen38_fsdp_attention_output_projection(xo, wo)
    y_o_ref, _ = q38_linear.qwen38_fsdp_attention_output_projection_oracle(xo, wo)
    assert_zero_ulp(y_o, y_o_ref, label="Q38 O-proj TP4 regression")

    # 3. Qwen3.8 Complete MoE (512E/K=10/H=2560/I=640, default ep_tree_leaves=4) BF16 + FP8
    e, inter = 512, 640
    xm = (torch.randn((17, h), dtype=torch.float32) * 0.25).bfloat16().to(device)
    router = (torch.randn((e, h), dtype=torch.float32) * 0.05).bfloat16().to(device)
    w13 = (torch.randn((e, 2 * inter, h), dtype=torch.float32) * 0.02).bfloat16().to(device)
    w2 = (torch.randn((e, h, inter), dtype=torch.float32) * 0.02).bfloat16().to(device)
    gate_w = (torch.randn((inter, h), dtype=torch.float32) * 0.02).bfloat16().to(device)
    up_w = (torch.randn((inter, h), dtype=torch.float32) * 0.02).bfloat16().to(device)
    down_w = (torch.randn((h, inter), dtype=torch.float32) * 0.02).bfloat16().to(device)
    sg = (torch.randn((1, h), dtype=torch.float32) * 0.05).bfloat16().to(device)

    out_c, _, _, _ = q38_moe_complete.qwen38_complete_moe_forward(
        xm, router, w13, w2, gate_w, up_w, down_w, sg
    )
    r_leaves, s_leaves = [], []
    for owner in range(4):
        elo, ehi = owner * 128, (owner + 1) * 128
        ilo, ihi = owner * 160, (owner + 1) * 160
        ro, sh, _, _, _ = q38_moe_complete.qwen38_local_moe_forward(
            xm,
            router,
            w13[elo:ehi].contiguous(),
            w2[elo:ehi].contiguous(),
            gate_w[ilo:ihi].contiguous(),
            up_w[ilo:ihi].contiguous(),
            down_w[:, ilo:ihi].contiguous(),
            sg,
            owner=owner,
            ep_size=4,
            return_split_parts=True,
        )
        r_leaves.append(ro)
        s_leaves.append(sh)
    ref_c = q38_moe.qwen38_virtual_ep4_tree(
        torch.stack(r_leaves, dim=0), torch.stack(s_leaves, dim=0)
    )
    assert_zero_ulp(out_c, ref_c, label="Q38 BF16 MoE EP4 regression")

    out_fp8_c, _, _, _ = q38_moe_fp8.qwen38_fp8_complete_moe_forward(
        xm, router, w13, w2, gate_w, up_w, down_w, sg
    )
    (w13_fp8, w13_s), (w2_fp8, w2_s) = fp8_moe_prepare_expert_weights(w13, w2, use_ue8m0=True)
    fr_leaves, fs_leaves = [], []
    for owner in range(4):
        elo, ehi = owner * 128, (owner + 1) * 128
        ilo, ihi = owner * 160, (owner + 1) * 160
        ro, sh, _, _, _ = q38_moe_fp8.qwen38_fp8_local_moe_forward(
            xm,
            router,
            w13_fp8[elo:ehi].contiguous(),
            w13_s[elo:ehi],
            w2_fp8[elo:ehi].contiguous(),
            w2_s[elo:ehi],
            gate_w[ilo:ihi].contiguous(),
            up_w[ilo:ihi].contiguous(),
            down_w[:, ilo:ihi].contiguous(),
            sg,
            owner=owner,
            ep_size=4,
            return_split_parts=True,
        )
        fr_leaves.append(ro)
        fs_leaves.append(sh)
    ref_fp8_c = q38_moe.qwen38_virtual_ep4_tree(
        torch.stack(fr_leaves, dim=0), torch.stack(fs_leaves, dim=0)
    )
    assert_zero_ulp(out_fp8_c, ref_fp8_c, label="Q38 FP8 MoE EP4 regression")
