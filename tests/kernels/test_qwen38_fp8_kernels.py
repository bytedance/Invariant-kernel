# Copyright (c) 2026 ByteDance Ltd. and/or its affiliates
# SPDX-License-Identifier: MIT

"""CPU contract + SM100 GPU verification tests for Qwen3.8 FP8 W8A8 0-ULP kernels."""

from __future__ import annotations

import ast
from pathlib import Path

import pytest
import torch

from invariant_kernel.kernels.common.arch import is_sm100
from invariant_kernel.kernels.common.dist_p2p import canonical_bf16_tree_reduce
from invariant_kernel.kernels.common.fp8.linear import sm100_fp8_linear_forward
from invariant_kernel.kernels.common.fp8.moe import (
    fp8_moe_prepare_expert_weights,
    sm100_fp8_swiglu_moe_forward,
    sm100_fp8_swiglu_moe_forward_routed,
    sm100_fp8_swiglu_moe_forward_with_state,
)
from invariant_kernel.kernels.common.fp8.quant import fp8_quantize_weight_128x128
from invariant_kernel.kernels.common.moe.ep_all2all import (
    ep_all2all_moe,
    ep_all2all_moe_forward,
)
from invariant_kernel.kernels.common.moe.sm100_swiglu import (
    sm100_swiglu_moe_combine_slots,
)
from invariant_kernel.kernels.common.moe.sm100_swiglu_backward import (
    sm100_swiglu_moe_backward_from_state,
)
from invariant_kernel.kernels.qwen38.linear_fp8 import (
    qwen38_fp8_fsdp_o_projection,
    qwen38_fp8_fsdp_o_projection_autograd,
    qwen38_is_fp8_linear_name,
)
from invariant_kernel.kernels.qwen38.moe_complete import (
    qwen38_complete_moe_forward_with_state,
)
from invariant_kernel.kernels.qwen38.moe_fp8 import (
    qwen38_fp8_complete_moe_forward,
    qwen38_fp8_complete_moe_forward_with_state,
    qwen38_fp8_ep_moe_forward,
    qwen38_fp8_local_moe_forward,
)

REPO_ROOT = Path(__file__).resolve().parents[2]
QWEN38_FP8_FILES = (
    REPO_ROOT / "src" / "invariant_kernel" / "kernels" / "qwen38" / "linear_fp8.py",
    REPO_ROOT / "src" / "invariant_kernel" / "kernels" / "qwen38" / "moe_fp8.py",
)


def _require_sm100() -> torch.device:
    if not torch.cuda.is_available():
        pytest.skip("SM100 CUDA required")
    device = torch.device("cuda")
    if not is_sm100(device):
        pytest.skip("SM100 CUDA required")
    return device


def _grad_cosine(actual: torch.Tensor, expected: torch.Tensor) -> float:
    a = actual.float().reshape(-1)
    b = expected.float().reshape(-1)
    return float(torch.nn.functional.cosine_similarity(a, b, dim=0).item())


def _diff_bits(a: torch.Tensor, b: torch.Tensor) -> int:
    return int((a.view(torch.uint16) != b.view(torch.uint16)).sum().item())


# ---------------------------------------------------------------------------
# CPU Contracts: Acyclicity, Naming Policy & Fail-Closed Validation
# ---------------------------------------------------------------------------


def test_qwen38_fp8_package_acyclicity() -> None:
    """``kernels/qwen38/*_fp8.py`` must never import qwen35, gemma4, or integrations."""
    forbidden = ("qwen35", "gemma4", "integrations")
    for py_path in QWEN38_FP8_FILES:
        tree = ast.parse(py_path.read_text(encoding="utf-8"), filename=str(py_path))
        for node in ast.walk(tree):
            if isinstance(node, ast.Import):
                for alias in node.names:
                    for bad in forbidden:
                        assert bad not in alias.name, f"{py_path} imports forbidden {alias.name}"
            elif isinstance(node, ast.ImportFrom):
                mod = node.module or ""
                for bad in forbidden:
                    assert bad not in mod, f"{py_path} imports forbidden {mod}"


def test_qwen38_is_fp8_linear_name_policy() -> None:
    """Verify Qwen3.8 FP8 linear eligibility across QSA, GDN, shared, router, GR, PLE, visual."""
    # QSA projections (HF/VeOmni & vLLM packed): enabled by default.
    assert qwen38_is_fp8_linear_name("model.layers.3.self_attn.q_proj", (12288, 2560))
    assert qwen38_is_fp8_linear_name("model.layers.3.self_attn.k_proj", (512, 2560))
    assert qwen38_is_fp8_linear_name("model.layers.3.self_attn.v_proj", (512, 2560))
    assert qwen38_is_fp8_linear_name("model.layers.3.self_attn.indexer.index_qk_proj", (640, 2560))
    assert qwen38_is_fp8_linear_name("model.layers.3.self_attn.o_proj", (2560, 6144))
    assert qwen38_is_fp8_linear_name("model.layers.3.self_attn.o_proj", (2560, 1536))
    assert qwen38_is_fp8_linear_name("model.layers.3.self_attn.qkv_proj", (3968, 2560))
    assert qwen38_is_fp8_linear_name("model.language_model.layers.3.self_attn.q_proj.weight", (12288, 2560))

    # GDN projections: excluded by default, enabled when include_gdn=True (except in_proj_a/b/ba).
    for gdn_name, gdn_shape in (
        ("model.layers.0.linear_attn.in_proj_qkv", (10240, 2560)),
        ("model.layers.0.linear_attn.in_proj_z", (6144, 2560)),
        ("model.layers.0.linear_attn.in_proj_qkvz", (4096, 2560)),
        ("model.layers.0.linear_attn.out_proj", (2560, 6144)),
        ("model.layers.0.linear_attn.out_proj", (2560, 1536)),
    ):
        assert not qwen38_is_fp8_linear_name(gdn_name, gdn_shape)
        assert qwen38_is_fp8_linear_name(gdn_name, gdn_shape, include_gdn=True)

    # Always-excluded projections (even with include_gdn=True, include_lm_head=True, eligible shape).
    always_excluded = (
        ("model.layers.0.linear_attn.in_proj_b", (48, 2560)),
        ("model.layers.0.linear_attn.in_proj_b", (128, 2560)),
        ("model.layers.0.linear_attn.in_proj_a", (48, 2560)),
        ("model.layers.0.linear_attn.in_proj_a", (128, 2560)),
        ("model.layers.0.linear_attn.in_proj_ba", (24, 2560)),
        ("model.layers.0.linear_attn.in_proj_ba", (128, 2560)),
        ("model.layers.0.mlp.shared_expert.gate_proj", (640, 2560)),
        ("model.layers.0.mlp.shared_expert.up_proj", (640, 2560)),
        ("model.layers.0.mlp.shared_expert.gate_up_proj", (320, 2560)),
        ("model.layers.0.mlp.shared_expert.down_proj", (2560, 640)),
        ("model.layers.0.mlp.shared_expert_gate", (1, 2560)),
        ("model.layers.0.mlp.shared_expert_gate", (128, 2560)),
        ("model.layers.0.mlp.gate", (512, 2560)),
        ("model.layers.0.mlp.router", (512, 2560)),
        ("model.layers.0.attn_hyper_connection.down_proj", (320, 10240)),
        ("model.layers.0.mlp_hyper_connection.up_proj", (10240, 320)),
        ("model.layers.0.gr.o_proj", (2560, 2560)),
        ("model.layers.0.gr_proj.q_proj", (2560, 2560)),
        ("model.layers.0.ple.kv_proj", (1024, 2560)),
        ("model.layers.0.ple_embedding.k_proj", (512, 2560)),
        ("model.layers.0.ple_embedding.v_proj", (512, 2560)),
        ("model.visual.blocks.0.self_attn.q_proj", (2560, 2560)),
        ("model.visual.blocks.0.attn.qkv_proj", (3840, 1280)),
        ("vision_tower.blocks.0.o_proj", (2560, 2560)),
    )
    for name, shape in always_excluded:
        assert not qwen38_is_fp8_linear_name(name, shape), f"must exclude {name}"
        assert not qwen38_is_fp8_linear_name(
            name, shape, include_gdn=True, include_lm_head=True
        ), f"must still exclude {name} with flags"

    # lm_head toggle & shape eligibility bounds.
    assert not qwen38_is_fp8_linear_name("lm_head", (248320, 2560))
    assert qwen38_is_fp8_linear_name("lm_head", (248320, 2560), include_lm_head=True)
    assert not qwen38_is_fp8_linear_name("model.layers.3.self_attn.q_proj", (32, 2560))
    assert not qwen38_is_fp8_linear_name("model.layers.3.self_attn.q_proj", (512, 192))
    assert not qwen38_is_fp8_linear_name("model.layers.3.self_attn.q_proj", (512,))  # type: ignore[arg-type]


def test_qwen38_fp8_cpu_fail_closed_guards() -> None:
    x_cpu = torch.randn((4, 6144), dtype=torch.bfloat16)
    w_cpu = torch.randn((2560, 6144), dtype=torch.bfloat16)
    with pytest.raises(RuntimeError, match="SM100 CUDA"):
        qwen38_fp8_fsdp_o_projection(x_cpu, w_cpu, tp_size=4)
    with pytest.raises(ValueError, match="tp_size"):
        qwen38_fp8_fsdp_o_projection(x_cpu, w_cpu, tp_size=3)
    with pytest.raises(ValueError, match="UE8M0"):
        qwen38_fp8_fsdp_o_projection(x_cpu, w_cpu, tp_size=4, use_ue8m0=False)


# ---------------------------------------------------------------------------
# GPU Tests (SM100 / B200)
# ---------------------------------------------------------------------------


@pytest.mark.gpu
def test_qwen38_fp8_fsdp_o_projection_0ulp_and_ste_grads() -> None:
    """Verify 0-ULP parity across tp_size={1,2,4,8}, M={0,1,7,17,129,2049,4097}, ND, and STE grads."""
    device = _require_sm100()
    torch.manual_seed(101)
    n, k = 2560, 6144
    weight = torch.randn((n, k), dtype=torch.bfloat16, device=device) * 0.02
    x_full = torch.randn((4097, k), dtype=torch.bfloat16, device=device) * 0.5

    for tp_size in (1, 2, 4, 8):
        k_leaf = k // tp_size
        rank_q = [
            fp8_quantize_weight_128x128(
                weight[:, r * k_leaf : (r + 1) * k_leaf].contiguous(),
                use_ue8m0=True,
                round_bf16=True,
                transform_for_deepgemm=True,
            )
            for r in range(tp_size)
        ]

        # Empty M=0 check.
        y0 = qwen38_fp8_fsdp_o_projection(x_full[:0], weight, tp_size=tp_size)
        assert y0.shape == (0, n) and y0.dtype == torch.bfloat16

        # Exact 0-ULP parity against rank-by-rank sm100_fp8_linear_forward + canonical binary tree.
        m_list = (1, 7, 17, 129, 2049, 4097) if tp_size == 4 else (1, 7, 17, 129, 2049)
        ref_row0: torch.Tensor | None = None
        for m in m_list:
            xm = x_full[:m]
            actual = qwen38_fp8_fsdp_o_projection(xm, weight, tp_size=tp_size, use_ue8m0=True)
            leaves = torch.stack(
                [
                    sm100_fp8_linear_forward(
                        xm[:, r * k_leaf : (r + 1) * k_leaf].contiguous(),
                        rank_q[r][0],
                        rank_q[r][1],
                        use_ue8m0=True,
                    )
                    for r in range(tp_size)
                ],
                dim=0,
            )
            expected = canonical_bf16_tree_reduce(leaves)
            assert _diff_bits(actual, expected) == 0, f"O-proj 0-ULP failed tp={tp_size} M={m}"
            if ref_row0 is None:
                ref_row0 = actual[:1].clone()
            else:
                assert _diff_bits(actual[:1], ref_row0) == 0, (
                    f"Batch invariance failed tp={tp_size} M={m}"
                )

        # 3D ND input + STE BF16 autograd check.
        x_nd = x_full[:34].view(2, 17, k).clone().requires_grad_(True)
        w_in = weight.clone().requires_grad_(True)
        out_nd = qwen38_fp8_fsdp_o_projection_autograd(x_nd, w_in, tp_size=tp_size, use_ue8m0=True)
        assert out_nd.shape == (2, 17, n)
        ref_2d = qwen38_fp8_fsdp_o_projection(x_full[:34], weight, tp_size=tp_size, use_ue8m0=True)
        assert _diff_bits(out_nd.view(34, n), ref_2d) == 0

        dy = torch.randn_like(out_nd) * 0.25
        out_nd.backward(dy)
        assert x_nd.grad is not None and torch.isfinite(x_nd.grad).all()
        assert w_in.grad is not None and torch.isfinite(w_in.grad).all()
        ref_dx = torch.mm(dy.view(34, n), weight).view(2, 17, k)
        ref_dw = torch.mm(dy.view(34, n).t(), x_full[:34])
        assert _grad_cosine(x_nd.grad, ref_dx) > 0.9999
        assert _grad_cosine(w_in.grad, ref_dw) > 0.9999


@pytest.mark.gpu
def test_sm100_fp8_moe_qwen38_ep_tree_padding_routed_and_cudagraph() -> None:
    """Verify E=512, top_k=10, ep_tree_leaves={0,4,8}, shared_leaves, is_padding, routed, and Graph."""
    device = _require_sm100()
    torch.manual_seed(202)
    num_experts, hidden, inter, top_k = 512, 2560, 640, 10
    w13 = torch.randn((num_experts, 2 * inter, hidden), dtype=torch.bfloat16, device=device) * 0.02
    w2 = torch.randn((num_experts, hidden, inter), dtype=torch.bfloat16, device=device) * 0.02
    (w13_q, w13_s), (w2_q, w2_s) = fp8_moe_prepare_expert_weights(w13, w2, use_ue8m0=True)

    # Covers sort_mode=1 (M<=153 -> <=1530 slots <= 1536) and sort_mode=2 (M=154, 513 -> >1536 slots).
    max_m = 513
    x_full = torch.randn((max_m, hidden), dtype=torch.bfloat16, device=device) * 0.5
    logits = torch.randn((max_m, num_experts), dtype=torch.float32, device=device)
    vals, ids = torch.topk(logits, k=top_k, dim=-1)
    weights = torch.softmax(vals, dim=-1)
    ids_i32 = ids.to(torch.int32)

    # Inject padded rows (eid = -1, weight = 0.0) across the batch.
    ids_pad = ids_i32.clone()
    weights_pad = weights.clone()
    pad_rows = [0, 3, 16, 152, 153, 512]
    for r in pad_rows:
        ids_pad[r] = -1
        weights_pad[r] = 0.0

    # 1. Batch invariance across +1/prime M & sort_mode=1/2 for ep_tree_leaves in {0, 4, 8}.
    for leaves in (0, 4, 8):
        shared_full = (
            torch.randn((leaves, max_m, hidden), dtype=torch.bfloat16, device=device) * 0.1
            if leaves > 0
            else None
        )
        # Pick row 1 (valid) and row 0 (padded) as reference anchors.
        ref_2 = sm100_fp8_swiglu_moe_forward(
            x_full[:2],
            w13_q,
            w13_s,
            w2_q,
            w2_s,
            weights_pad[:2],
            ids_pad[:2],
            use_ue8m0=True,
            ep_tree_leaves=leaves,
            shared_leaves=None if shared_full is None else shared_full[:, :2].contiguous(),
        )
        for m in (2, 7, 17, 153, 154, 513):
            sh_m = None if shared_full is None else shared_full[:, :m].contiguous()
            out_m = sm100_fp8_swiglu_moe_forward(
                x_full[:m],
                w13_q,
                w13_s,
                w2_q,
                w2_s,
                weights_pad[:m],
                ids_pad[:m],
                use_ue8m0=True,
                ep_tree_leaves=leaves,
                shared_leaves=sh_m,
            )
            assert _diff_bits(out_m[:2], ref_2) == 0, f"0-ULP failed leaves={leaves} M={m}"
            # On padded row 0: without shared_leaves output must be exact 0; with shared_leaves must equal tree(shared).
            if leaves == 0:
                assert torch.equal(out_m[0], torch.zeros((hidden,), dtype=torch.bfloat16, device=device))
            else:
                assert sh_m is not None
                expected_pad0 = canonical_bf16_tree_reduce(sh_m[:, :1].contiguous())[0]
                assert _diff_bits(out_m[0], expected_pad0) == 0

    # 2. All-padded rows edge case (0 active slots -> expert_ends all 0).
    ids_all_pad = torch.full((17, top_k), -1, dtype=torch.int32, device=device)
    w_all_pad = torch.zeros((17, top_k), dtype=torch.float32, device=device)
    y_all_pad = sm100_fp8_swiglu_moe_forward(
        x_full[:17], w13_q, w13_s, w2_q, w2_s, w_all_pad, ids_all_pad, use_ue8m0=True, ep_tree_leaves=0
    )
    assert torch.equal(y_all_pad, torch.zeros_like(y_all_pad))

    # 3. sm100_fp8_swiglu_moe_forward_routed: M=0, top_k=10 w/ padding, top_k=1 (EP All-to-All), and out=.
    y_r0 = sm100_fp8_swiglu_moe_forward_routed(
        x_full[:0], w13_q, w13_s, w2_q, w2_s, ids_pad[:0], use_ue8m0=True
    )
    assert y_r0.shape == (0, top_k, hidden) and y_r0.dtype == torch.bfloat16

    out_prealloc = torch.empty((19, top_k, hidden), dtype=torch.bfloat16, device=device)
    routed_19 = sm100_fp8_swiglu_moe_forward_routed(
        x_full[:19],
        w13_q,
        w13_s,
        w2_q,
        w2_s,
        ids_pad[:19],
        out=out_prealloc,
        use_ue8m0=True,
        mask_invalid=True,
    )
    assert routed_19.data_ptr() == out_prealloc.data_ptr()
    assert torch.equal(routed_19[0], torch.zeros((top_k, hidden), dtype=torch.bfloat16, device=device))
    assert torch.equal(routed_19[3], torch.zeros((top_k, hidden), dtype=torch.bfloat16, device=device))
    comb_from_routed = sm100_swiglu_moe_combine_slots(
        routed_19, weights_pad[:19], ids_pad[:19], num_experts, ep_tree_leaves=4
    )
    direct_19 = sm100_fp8_swiglu_moe_forward(
        x_full[:19],
        w13_q,
        w13_s,
        w2_q,
        w2_s,
        weights_pad[:19],
        ids_pad[:19],
        use_ue8m0=True,
        ep_tree_leaves=4,
    )
    assert _diff_bits(comb_from_routed, direct_19) == 0

    # top_k=1 routed forward (exact shape used by EP All-to-All single-shot/streaming/NCCL).
    eids_k1 = ids_pad[:65, :1].contiguous()
    routed_k1 = sm100_fp8_swiglu_moe_forward_routed(
        x_full[:65], w13_q, w13_s, w2_q, w2_s, eids_k1, use_ue8m0=True, mask_invalid=True
    )
    assert routed_k1.shape == (65, 1, hidden)
    assert torch.equal(routed_k1[0, 0], torch.zeros((hidden,), dtype=torch.bfloat16, device=device))
    # Row 1 slot 0 in top_k=1 must match row 1 slot 0 in top_k=10 bit-exactly (0-ULP)!
    assert _diff_bits(routed_k1[1, 0], routed_19[1, 0]) == 0

    # 4. CUDA Graph capture & changed-input replay invariance (0-ULP, E=512, top_k=10, ep_tree_leaves=4).
    gx = x_full[:17].clone()
    gw = weights_pad[:17].clone()
    gi = ids_pad[:17].clone()
    gsh = torch.randn((4, 17, hidden), dtype=torch.bfloat16, device=device) * 0.1
    g_out = torch.empty((17, hidden), dtype=torch.bfloat16, device=device)
    for _ in range(3):
        sm100_fp8_swiglu_moe_forward(
            gx, w13_q, w13_s, w2_q, w2_s, gw, gi,
            use_ue8m0=True, ep_tree_leaves=4, shared_leaves=gsh, out=g_out,
        )
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        sm100_fp8_swiglu_moe_forward(
            gx, w13_q, w13_s, w2_q, w2_s, gw, gi,
            use_ue8m0=True, ep_tree_leaves=4, shared_leaves=gsh, out=g_out,
        )
    g_out.zero_()
    graph.replay()
    ref_g1 = sm100_fp8_swiglu_moe_forward(
        gx, w13_q, w13_s, w2_q, w2_s, gw, gi,
        use_ue8m0=True, ep_tree_leaves=4, shared_leaves=gsh,
    )
    assert _diff_bits(g_out, ref_g1) == 0

    gx.copy_(x_full[20:37])
    gw.copy_(weights_pad[20:37])
    gi.copy_(ids_pad[20:37])
    gsh.copy_(torch.randn_like(gsh) * 0.1)
    g_out.zero_()
    graph.replay()
    ref_g2 = sm100_fp8_swiglu_moe_forward(
        gx, w13_q, w13_s, w2_q, w2_s, gw, gi,
        use_ue8m0=True, ep_tree_leaves=4, shared_leaves=gsh,
    )
    assert _diff_bits(g_out, ref_g2) == 0
    assert _diff_bits(ref_g1, ref_g2) > 0

    # 5. ep_all2all_moe_forward & ep_all2all_moe (EP=1, fp8_w8a8=True) 0-ULP + STE backward check.
    sh_ep = torch.randn((4, 17, hidden), dtype=torch.bfloat16, device=device) * 0.1
    ep1_fwd = ep_all2all_moe_forward(
        x_full[:17],
        w13,
        w2,
        weights_pad[:17],
        ids_pad[:17],
        ep_group=None,
        ep_tree_leaves=4,
        shared_leaves=sh_ep,
        fp8_w8a8=True,
        fp8_use_ue8m0=True,
    )
    ref_ep1 = sm100_fp8_swiglu_moe_forward(
        x_full[:17],
        w13_q,
        w13_s,
        w2_q,
        w2_s,
        weights_pad[:17],
        ids_pad[:17],
        use_ue8m0=True,
        ep_tree_leaves=4,
        shared_leaves=sh_ep,
    )
    assert _diff_bits(ep1_fwd, ref_ep1) == 0

    x_epg = x_full[:17].clone().requires_grad_(True)
    w13_epg = w13.clone().requires_grad_(True)
    w2_epg = w2.clone().requires_grad_(True)
    wt_epg = weights[:17].clone().requires_grad_(True)
    sh_epg = sh_ep.clone().requires_grad_(True)
    ep1_auto = ep_all2all_moe(
        x_epg,
        w13_epg,
        w2_epg,
        wt_epg,
        ids_i32[:17],
        ep_group=None,
        ep_tree_leaves=4,
        shared_leaves=sh_epg,
        fp8_w8a8=True,
        fp8_use_ue8m0=True,
    )
    ep1_auto.backward(torch.randn_like(ep1_auto) * 0.25)
    for g in (x_epg.grad, w13_epg.grad, w2_epg.grad, wt_epg.grad, sh_epg.grad):
        assert g is not None and torch.isfinite(g).all()


@pytest.mark.gpu
def test_qwen38_fp8_complete_vs_simulated_ep4_ep8_and_state_ste_backward() -> None:
    """Verify Qwen3.8 complete FP8 MoE matches simulated EP4/EP8 local leaves 0-ULP (incl. padding) + STE bwd."""
    device = _require_sm100()
    torch.manual_seed(303)
    num_experts, hidden, inter = 512, 2560, 640

    router = torch.randn((num_experts, hidden), dtype=torch.bfloat16, device=device) * 0.02
    w13 = torch.randn((num_experts, 2 * inter, hidden), dtype=torch.bfloat16, device=device) * 0.02
    w2 = torch.randn((num_experts, hidden, inter), dtype=torch.bfloat16, device=device) * 0.02
    gate = torch.randn((inter, hidden), dtype=torch.bfloat16, device=device) * 0.02
    up = torch.randn((inter, hidden), dtype=torch.bfloat16, device=device) * 0.02
    down = torch.randn((hidden, inter), dtype=torch.bfloat16, device=device) * 0.02
    scalar_gate = torch.randn((1, hidden), dtype=torch.bfloat16, device=device) * 0.02

    # 1. Exact 0-ULP match: qwen38_fp8_complete_moe_forward vs simulated 4-rank & 8-rank local leaves + binary tree.
    for ep_size in (4, 8):
        local_e = num_experts // ep_size
        shared_i = inter // ep_size
        rank_fp8_weights = [
            fp8_moe_prepare_expert_weights(
                w13[r * local_e : (r + 1) * local_e].contiguous(),
                w2[r * local_e : (r + 1) * local_e].contiguous(),
                use_ue8m0=True,
            )
            for r in range(ep_size)
        ]

        m_cases = (0, 1, 17, 155) if ep_size == 4 else (1, 17)
        for m in m_cases:
            x = torch.randn((m, hidden), dtype=torch.bfloat16, device=device) * 0.5
            is_padding: torch.Tensor | None = None
            if m >= 17:
                is_padding = torch.zeros((m,), dtype=torch.bool, device=device)
                is_padding[0] = True
                is_padding[7] = True
                is_padding[-1] = True

            out_complete, logits_c, weights_c, ids_c = qwen38_fp8_complete_moe_forward(
                x,
                router,
                w13,
                w2,
                gate,
                up,
                down,
                scalar_gate,
                ep_tree_leaves=ep_size,
                use_ue8m0=True,
                is_padding=is_padding,
            )

            rank_leaves: list[torch.Tensor] = []
            for owner in range(ep_size):
                (w13_rq, w13_rs), (w2_rq, w2_rs) = rank_fp8_weights[owner]
                ilo, ihi = owner * shared_i, (owner + 1) * shared_i
                leaf_r, logits_r, weights_r, ids_r = qwen38_fp8_local_moe_forward(
                    x,
                    router,
                    w13_rq,
                    w13_rs,
                    w2_rq,
                    w2_rs,
                    gate[ilo:ihi].contiguous(),
                    up[ilo:ihi].contiguous(),
                    down[:, ilo:ihi].contiguous(),
                    scalar_gate,
                    owner=owner,
                    ep_size=ep_size,
                    is_padding=is_padding,
                    use_ue8m0=True,
                )
                assert torch.equal(ids_r, ids_c)
                assert torch.equal(weights_r, weights_c)
                assert torch.equal(logits_r.view(torch.uint16), logits_c.view(torch.uint16))
                rank_leaves.append(leaf_r)

            if m == 0:
                assert out_complete.shape == (0, hidden)
                continue
            sim_tree = canonical_bf16_tree_reduce(torch.stack(rank_leaves, dim=0))
            assert _diff_bits(out_complete, sim_tree) == 0, (
                f"Qwen3.8 complete vs simulated EP={ep_size} 0-ULP mismatch at M={m}"
            )

    # 1b. qwen38_fp8_ep_moe_forward (EP=1, ep_group=None) matches qwen38_fp8_local_moe_forward(owner=0, ep_size=1) 0-ULP.
    (w13_q1, w13_s1), (w2_q1, w2_s1) = fp8_moe_prepare_expert_weights(w13, w2, use_ue8m0=True)
    x_ep1 = torch.randn((19, hidden), dtype=torch.bfloat16, device=device) * 0.5
    pad_ep1 = torch.zeros((19,), dtype=torch.bool, device=device)
    pad_ep1[0] = True
    pad_ep1[9] = True
    out_ep1, _, _, _ = qwen38_fp8_ep_moe_forward(
        x_ep1, router, w13, w2, gate, up, down, scalar_gate,
        ep_group=None, is_padding=pad_ep1, use_ue8m0=True,
    )
    out_loc1, _, _, _ = qwen38_fp8_local_moe_forward(
        x_ep1, router, w13_q1, w13_s1, w2_q1, w2_s1, gate, up, down, scalar_gate,
        owner=0, ep_size=1, is_padding=pad_ep1, use_ue8m0=True,
    )
    assert _diff_bits(out_ep1, out_loc1) == 0

    # 2. qwen38_fp8_complete_moe_forward_with_state + sm100_swiglu_moe_backward_from_state vs BF16 STE reference.
    for m in (0, 33, 161):
        x = torch.randn((m, hidden), dtype=torch.bfloat16, device=device) * 0.5
        is_padding = None
        if m == 33:
            is_padding = torch.zeros((m,), dtype=torch.bool, device=device)
            is_padding[0] = True
            is_padding[11] = True

        out_fwd, _, _, _ = qwen38_fp8_complete_moe_forward(
            x,
            router,
            w13,
            w2,
            gate,
            up,
            down,
            scalar_gate,
            ep_tree_leaves=4,
            use_ue8m0=True,
            is_padding=is_padding,
        )
        out_st, _, _, _, fp8_state = qwen38_fp8_complete_moe_forward_with_state(
            x,
            router,
            w13,
            w2,
            gate,
            up,
            down,
            scalar_gate,
            ep_tree_leaves=4,
            use_ue8m0=True,
            is_padding=is_padding,
        )
        assert _diff_bits(out_st, out_fwd) == 0, f"with_state 0-ULP mismatch at M={m}"

        dy = torch.randn((m, hidden), dtype=torch.bfloat16, device=device) * 0.25
        fp8_grads = sm100_swiglu_moe_backward_from_state(
            fp8_state, dy, needs=(True, True, True, True), release_state=True
        )
        if m == 0:
            for g in fp8_grads:
                assert g is not None and torch.isfinite(g).all() and (g == 0).all()
            continue

        if is_padding is not None:
            # Verify padded rows receive exact 0 gradients in dx and droute.
            assert fp8_grads[0] is not None and fp8_grads[3] is not None
            assert torch.equal(fp8_grads[0][0], torch.zeros((hidden,), dtype=torch.bfloat16, device=device))
            assert torch.equal(fp8_grads[0][11], torch.zeros((hidden,), dtype=torch.bfloat16, device=device))
            assert torch.equal(fp8_grads[3][0], torch.zeros((10,), dtype=torch.float32, device=device))
            assert torch.equal(fp8_grads[3][11], torch.zeros((10,), dtype=torch.float32, device=device))
            for g in fp8_grads:
                assert g is not None and torch.isfinite(g).all()
            continue

        _, _, _, _, bf16_state = qwen38_complete_moe_forward_with_state(
            x, router, w13, w2, gate, up, down, scalar_gate, ep_tree_leaves=4
        )
        bf16_grads = sm100_swiglu_moe_backward_from_state(
            bf16_state, dy, needs=(True, True, True, True), release_state=True
        )
        for name, actual_g, ref_g in zip(
            ("dx", "dw13", "dw2", "droute"), fp8_grads, bf16_grads, strict=True
        ):
            assert actual_g is not None and ref_g is not None
            assert torch.isfinite(actual_g).all(), f"non-finite {name} at M={m}"
            assert torch.count_nonzero(actual_g) > 0, f"zero {name} at M={m}"
            cos = _grad_cosine(actual_g, ref_g)
            assert cos > 0.99, f"Qwen3.8 FP8 STE {name} cosine={cos:.6f} at M={m}"


@pytest.mark.gpu
def test_qwen38_fp8_oproj_above_6144_and_leaf_reduce_k10_0ulp() -> None:
    """Verify swp192 O-proj > 6144 and EP remote-leaf pre-reduction 0-ULP parity across (EP, V_EP)."""
    device = _require_sm100()
    torch.manual_seed(404)

    from invariant_kernel.kernels.common.moe.ep_all2all import (
        _run_home_leaf_combine_k10,
        _run_remote_leaf_reduce_k10,
    )
    from invariant_kernel.kernels.common.fp8.tp_tree_cute import (
        sm100_fp8_tp_tree_cute_forward,
    )

    # 1. sm100_fp8_tp_tree_cute_forward swp192 above legacy M=6144 cliff (M=6145 and M=8192).
    n, k = 2560, 6144
    tp = 4
    k_leaf = k // tp
    weight = torch.randn((n, k), dtype=torch.bfloat16, device=device) * 0.02
    x_big = torch.randn((8192, k), dtype=torch.bfloat16, device=device) * 0.5
    rank_q = [
        fp8_quantize_weight_128x128(
            weight[:, r * k_leaf : (r + 1) * k_leaf].contiguous(),
            use_ue8m0=True,
            round_bf16=True,
            transform_for_deepgemm=True,
        )
        for r in range(tp)
    ]
    for m in (6145, 8192):
        xm = x_big[:m]
        actual = torch.empty((m, n), dtype=torch.bfloat16, device=device)
        sm100_fp8_tp_tree_cute_forward(xm, weight, actual, tp_size=tp)
        leaves = torch.stack(
            [
                sm100_fp8_linear_forward(
                    xm[:, r * k_leaf : (r + 1) * k_leaf].contiguous(),
                    rank_q[r][0],
                    rank_q[r][1],
                    use_ue8m0=True,
                )
                for r in range(tp)
            ],
            dim=0,
        )
        expected = canonical_bf16_tree_reduce(leaves)
        assert _diff_bits(actual, expected) == 0, f"O-proj swp192 0-ULP mismatch at M={m}"

    # 2. _run_remote_leaf_reduce_k10 + _run_home_leaf_combine_k10 parity vs sm100_swiglu_moe_combine_slots.
    hidden = 2560
    e_total = 512
    top_k = 10
    m_tok = 9
    slot_vals = torch.randn((m_tok * top_k, hidden), dtype=torch.bfloat16, device=device) * 0.5
    ids = torch.randint(0, e_total, (m_tok, top_k), dtype=torch.int32, device=device)
    weights = torch.softmax(torch.randn((m_tok, top_k), dtype=torch.float32, device=device), dim=-1)
    shared_l4 = torch.randn((4, m_tok, hidden), dtype=torch.bfloat16, device=device) * 0.25
    shared_l8 = torch.randn((8, m_tok, hidden), dtype=torch.bfloat16, device=device) * 0.25

    for ep_size, virtual_ep in ((2, 4), (4, 4), (4, 8), (8, 8)):
        local_experts = e_total // ep_size
        leaves_per_rank = virtual_ep // ep_size
        y_leaf_chunks: list[torch.Tensor] = []
        tok_inv_perm = torch.full((m_tok, ep_size), -1, dtype=torch.int32, device=device)
        leaf_offset = 0
        ids_cpu = ids.cpu()
        wts_cpu = weights.cpu()
        for rank in range(ep_size):
            e_lo, e_hi = rank * local_experts, (rank + 1) * local_experts
            meta_rows: list[list[int]] = []
            idx_rows: list[int] = []
            bounds_rows: list[list[int]] = []
            for t in range(m_tok):
                s_start = len(idx_rows)
                for k_idx in range(top_k):
                    eid = int(ids_cpu[t, k_idx].item())
                    if e_lo <= eid < e_hi:
                        slot_flat = t * top_k + k_idx
                        w_bits = int(
                            wts_cpu[t, k_idx].view(torch.int32).item()
                        )
                        meta_rows.append([eid - e_lo, t, w_bits, k_idx])
                        idx_rows.append(slot_flat)
                s_end = len(idx_rows)
                if s_end > s_start:
                    tok_inv_perm[t, rank] = leaf_offset + len(bounds_rows)
                    bounds_rows.append([s_start, s_end])
            n_u = len(bounds_rows)
            if n_u == 0:
                recv_totals = torch.zeros((3,), dtype=torch.int32, device=device)
                dummy_idx = torch.zeros((1,), dtype=torch.int32, device=device)
                dummy_meta = torch.zeros((1, 4), dtype=torch.int32, device=device)
                dummy_tb = torch.zeros((1, 2), dtype=torch.int32, device=device)
                y_leaf_empty = _run_remote_leaf_reduce_k10(
                    slot_vals,
                    dummy_idx,
                    dummy_meta,
                    dummy_tb,
                    recv_totals,
                    n_recv_tok_buf=0,
                    hidden=hidden,
                    local_experts=local_experts,
                    leaves_per_rank=leaves_per_rank,
                    empty_local_recv=True,
                    cold_sync=True,
                )
                assert y_leaf_empty.shape[1:] == (leaves_per_rank, hidden)
                continue
            y_src_idx = torch.tensor(idx_rows, dtype=torch.int32, device=device)
            recv_meta = torch.tensor(meta_rows, dtype=torch.int32, device=device)
            tok_bounds = torch.tensor(bounds_rows, dtype=torch.int32, device=device)
            recv_totals = torch.tensor([n_u, len(idx_rows), 0], dtype=torch.int32, device=device)
            y_leaf_r = _run_remote_leaf_reduce_k10(
                slot_vals,
                y_src_idx,
                recv_meta,
                tok_bounds,
                recv_totals,
                n_recv_tok_buf=n_u,
                hidden=hidden,
                local_experts=local_experts,
                leaves_per_rank=leaves_per_rank,
                empty_local_recv=False,
                cold_sync=True,
            )
            y_leaf_chunks.append(y_leaf_r)
            leaf_offset += n_u

        y_leaf_back = torch.cat(y_leaf_chunks, dim=0)
        sh = shared_l4 if virtual_ep == 4 else shared_l8
        for sh_arg in (None, sh):
            out_actual = torch.empty((m_tok, hidden), dtype=torch.bfloat16, device=device)
            _run_home_leaf_combine_k10(
                y_leaf_back,
                tok_inv_perm,
                sh_arg,
                out_actual,
                lo=0,
                m_w=m_tok,
                m_local=m_tok,
                hidden=hidden,
                ep_size=ep_size,
                ep_tree_leaves=virtual_ep,
                leaves_per_rank=leaves_per_rank,
                cold_sync=True,
            )
            # Also exercise m_w=0 cold_sync compile-only launch safely.
            _run_home_leaf_combine_k10(
                y_leaf_back,
                tok_inv_perm[:0],
                sh_arg,
                out_actual[:0],
                lo=0,
                m_w=0,
                m_local=m_tok,
                hidden=hidden,
                ep_size=ep_size,
                ep_tree_leaves=virtual_ep,
                leaves_per_rank=leaves_per_rank,
                cold_sync=True,
            )
            out_ref = sm100_swiglu_moe_combine_slots(
                slot_vals,
                weights,
                ids,
                e_total,
                ep_tree_leaves=virtual_ep,
                shared_leaves=sh_arg,
            )
            assert _diff_bits(out_actual, out_ref) == 0, (
                f"k10 remote+home leaf reduce 0-ULP mismatch for (EP={ep_size}, V={virtual_ep}, shared={sh_arg is not None})"
            )


@pytest.mark.gpu
def test_qwen38_fp8_ep_cute_kernels_0ulp_vs_triton() -> None:
    """Verify Wave 3 SM100 CuTe EP kernels (SwiGLU+Quant, Quant+Scatter A1, Remote Leaf) match Triton 0-ULP."""
    device = _require_sm100()
    import triton

    from invariant_kernel.kernels.common.moe.ep_all2all import (
        _ep_remote_leaf_reduce_k10_kernel,
        _fp8_ep_quant_scatter_a1_kernel,
        _fp8_ep_swiglu_quant_kernel,
        _get_sm100_ep_remote_leaf_reduce_k10_runner,
        _get_sm100_fp8_ep_quant_scatter_a1_runner,
        _get_sm100_fp8_ep_swiglu_quant_runner,
        _launch_triton_cached,
    )

    torch.manual_seed(404)
    s_ptr = torch.cuda.current_stream(device).cuda_stream
    dev_idx = int(device.index or 0)

    # 1. _get_sm100_fp8_ep_swiglu_quant_runner vs Triton reference (active padded rows + tail).
    e_loc, inter, swq_bm, align = 16, 640, 8, 128
    counts = torch.tensor([0, 3, 17, 1, 9, 0, 5, 11, 2, 0, 7, 13, 4, 8, 6, 10], dtype=torch.int32, device=device)
    starts_l, ends_l, tile0_l = [], [], []
    row_cur, tile_cur = 0, 0
    for c in counts.tolist():
        starts_l.append(row_cur)
        ends_l.append(row_cur + c)
        tile0_l.append(tile_cur)
        if c > 0:
            row_cur += ((c + align - 1) // align) * align
            tile_cur += (c + swq_bm - 1) // swq_bm
    m_padded = max(row_cur, 128)
    e_steps = int(e_loc).bit_length()
    fp8_meta = torch.tensor(starts_l + ends_l + tile0_l + [tile_cur], dtype=torch.int32, device=device)
    gate_up = torch.randn((m_padded, 2 * inter), dtype=torch.bfloat16, device=device) * 0.5
    s_cols = (inter + 511) // 512

    a2_cute = torch.zeros((m_padded, inter), dtype=torch.float8_e4m3fn, device=device)
    a2s_cute = torch.zeros((s_cols, m_padded), dtype=torch.int32, device=device)
    _get_sm100_fp8_ep_swiglu_quant_runner()(
        gate_up.data_ptr(), fp8_meta, a2_cute.data_ptr(), a2s_cute.data_ptr(),
        inter, e_loc, swq_bm, m_padded, max(tile_cur, 1),
    )

    a2_tri = torch.zeros_like(a2_cute)
    a2s_tri = torch.zeros_like(a2s_cute)
    _launch_triton_cached(
        _fp8_ep_swiglu_quant_kernel,
        ("test_ep_swq_ref", dev_idx, e_loc, e_steps, inter, swq_bm, gate_up.dtype),
        (max(tile_cur, 1), s_cols),
        device,
        (gate_up, fp8_meta, a2_tri, a2s_tri, m_padded),
        dict(NUM_EXPERTS=e_loc, E_STEPS=e_steps, I=inter, SWQ_BM=swq_bm, num_warps=4, enable_fp_fusion=False),
        stream_ptr=s_ptr,
    )
    assert torch.equal(a2_cute.view(torch.uint8), a2_tri.view(torch.uint8))
    assert torch.equal(a2s_cute, a2s_tri)

    # 2. _get_sm100_fp8_ep_quant_scatter_a1_runner vs Triton reference (+1 count & hole rows).
    n_tok, hidden = 73, 2560
    x_uniq = torch.randn((n_tok, hidden), dtype=torch.bfloat16, device=device) * 0.5
    tb_list, inv_list = [], []
    slot_cur = 0
    for i in range(n_tok):
        n_rep = (i % 5) + 1
        tb_list.append([slot_cur, slot_cur + n_rep])
        for j in range(n_rep):
            inv_list.append(-1 if (i == 3 and j == 0) else min(m_padded - 1, slot_cur * 2 + j))
        slot_cur += n_rep
    tok_bounds = torch.tensor(tb_list, dtype=torch.int32, device=device)
    inv_padded = torch.tensor(inv_list, dtype=torch.int32, device=device)
    recv_totals = torch.tensor([n_tok, slot_cur, 0], dtype=torch.int32, device=device)
    a1_s_cols = (hidden + 511) // 512

    a1_cute = torch.zeros((m_padded, hidden), dtype=torch.float8_e4m3fn, device=device)
    a1s_cute = torch.zeros((a1_s_cols, m_padded), dtype=torch.int32, device=device)
    _get_sm100_fp8_ep_quant_scatter_a1_runner()(
        x_uniq.data_ptr(), tok_bounds.data_ptr(), inv_padded.data_ptr(), recv_totals,
        a1_cute.data_ptr(), a1s_cute.data_ptr(), hidden, m_padded, (n_tok + 7) // 8,
    )

    a1_tri = torch.zeros_like(a1_cute)
    a1s_tri = torch.zeros_like(a1s_cute)
    _launch_triton_cached(
        _fp8_ep_quant_scatter_a1_kernel,
        ("test_ep_qsa1_ref", dev_idx, hidden, True, x_uniq.dtype),
        (n_tok, a1_s_cols),
        device,
        (x_uniq, tok_bounds.view(-1), inv_padded, recv_totals, a1_tri, a1s_tri, m_padded),
        dict(H=hidden, UNMASKED_K=True, num_warps=1, enable_fp_fusion=False),
        stream_ptr=s_ptr,
    )
    assert torch.equal(a1_cute.view(torch.uint8), a1_tri.view(torch.uint8))
    assert torch.equal(a1s_cute, a1s_tri)

    # 3. _get_sm100_ep_remote_leaf_reduce_k10_runner vs Triton reference for LPR in (1, 2),
    #    including non-256-multiple hidden=384 (deadlock regression) and n_recv_tok=0 empty launch.
    for h_test in (hidden, 384):
        y_src = torch.randn((slot_cur, h_test), dtype=torch.bfloat16, device=device) * 0.25
        y_src_idx = torch.arange(slot_cur, dtype=torch.int32, device=device)
        recv_meta = torch.zeros((slot_cur, 4), dtype=torch.int32, device=device)
        recv_meta[:, 0] = torch.randint(0, e_loc, (slot_cur,), dtype=torch.int32, device=device)
        recv_meta[:, 2] = torch.rand((slot_cur,), dtype=torch.float32, device=device).view(torch.int32)
        for i in range(n_tok):
            s0, s1 = tb_list[i]
            for k_pos, s_idx in enumerate(range(s0, s1)):
                recv_meta[s_idx, 3] = (k_pos * 2) % 10
        recv_empty = torch.zeros((3,), dtype=torch.int32, device=device)
        for lpr in (1, 2):
            y_leaf_cute = torch.empty((n_tok, lpr, h_test), dtype=torch.bfloat16, device=device)
            wpc = 2 if lpr == 1 else 1
            _get_sm100_ep_remote_leaf_reduce_k10_runner(lpr)(
                y_src.data_ptr(), y_src_idx.data_ptr(), recv_meta.data_ptr(),
                tok_bounds.data_ptr(), recv_totals, y_leaf_cute.data_ptr(),
                h_test, e_loc, (n_tok + wpc - 1) // wpc,
            )
            _get_sm100_ep_remote_leaf_reduce_k10_runner(lpr)(
                y_src.data_ptr(), y_src_idx.data_ptr(), recv_meta.data_ptr(),
                tok_bounds.data_ptr(), recv_empty, y_leaf_cute.data_ptr(),
                h_test, e_loc, 1,
            )
            y_leaf_tri = torch.empty_like(y_leaf_cute)
            _launch_triton_cached(
                _ep_remote_leaf_reduce_k10_kernel,
                ("test_ep_rl_ref", dev_idx, h_test, e_loc, lpr, 128, h_test % 128 == 0),
                (n_tok,),
                device,
                (y_src, y_src_idx, recv_meta, recv_meta.view(torch.float32), tok_bounds.view(-1), recv_totals, y_leaf_tri),
                dict(
                    H=h_test,
                    E_LOCAL=e_loc,
                    LEAVES_PER_RANK=lpr,
                    BLOCK_H=128,
                    UNMASKED_H=(h_test % 128 == 0),
                    num_warps=1,
                    enable_fp_fusion=False,
                ),
                stream_ptr=s_ptr,
            )
            assert _diff_bits(y_leaf_cute, y_leaf_tri) == 0, (
                f"CuTe vs Triton leaf reduce mismatch h={h_test} lpr={lpr}"
            )

    # 4. sm100_ordered_topk_into (E=512, K=10) small-M path (M<=8192) vs large-M (M=8193) + ties/-0.0.
    from invariant_kernel.kernels.common.moe.sm100_routing import sm100_ordered_topk_into

    m_lg = 8193
    logits_lg = (torch.randn((m_lg, 512), dtype=torch.bfloat16, device=device) * 0.2).contiguous()
    logits_lg[0, :32] = 0.25
    logits_lg[1, :16] = torch.tensor(float("-0.0"), dtype=torch.bfloat16, device=device)
    logits_lg[1, 16:32] = torch.tensor(float("0.0"), dtype=torch.bfloat16, device=device)
    w_lg = torch.empty((m_lg, 10), dtype=torch.float32, device=device)
    ids_lg = torch.empty((m_lg, 10), dtype=torch.int32, device=device)
    sm100_ordered_topk_into(logits_lg, w_lg, ids_lg, E=512, K=10)
    for m_sm in (1, 7, 64, 96):
        w_sm = torch.empty((m_sm, 10), dtype=torch.float32, device=device)
        ids_sm = torch.empty((m_sm, 10), dtype=torch.int32, device=device)
        sm100_ordered_topk_into(logits_lg[:m_sm].contiguous(), w_sm, ids_sm, E=512, K=10)
        assert torch.equal(ids_sm, ids_lg[:m_sm]), f"routing small_m ids mismatch M={m_sm}"
        assert _diff_bits(w_sm, w_lg[:m_sm]) == 0, f"routing small_m weights mismatch M={m_sm}"


@pytest.mark.gpu
def test_qwen38_fp8_ep_prequant_and_gather_cute_0ulp_vs_triton() -> None:
    """Verify Wave 4 SM100 CuTe PDL quant_pack_local and gather_prequant_a1 match Triton 0-ULP."""
    device = _require_sm100()
    import triton

    from invariant_kernel.kernels.common.moe.ep_all2all import (
        _fp8_ep_gather_prequant_a1_kernel,
        _fp8_ep_quant_pack_local_kernel,
        _fp8_packed_row_layout,
        _get_sm100_fp8_ep_gather_prequant_a1_runner,
        _get_sm100_fp8_ep_quant_pack_local_runner,
        _launch_triton_cached,
    )

    torch.manual_seed(405)
    s_ptr = torch.cuda.current_stream(device).cuda_stream
    dev_idx = int(device.index or 0)
    dev_anchor = torch.zeros((16,), dtype=torch.uint8, device=device)

    # 1. _get_sm100_fp8_ep_quant_pack_local_runner vs Triton (H={2560, 384, 4096}, M={0, 1, 17, 73}).
    for h_test in (2560, 384, 4096):
        s_cols, row_bytes, row_i32 = _fp8_packed_row_layout(h_test)
        for m_test in (0, 1, 17, 73):
            x = (torch.randn((m_test, h_test), dtype=torch.bfloat16, device=device) * 0.5).contiguous()
            if m_test > 0:
                x[0, :16] = 0.0
                x[0, 16:32] = torch.tensor(float("-0.0"), dtype=torch.bfloat16, device=device)
                x[0, 32:48] = 1e-5
                x[0, 48:64] = -128.0
            out_cute = torch.zeros((m_test, row_bytes), dtype=torch.uint8, device=device)
            out_tri = torch.zeros((m_test, row_bytes), dtype=torch.uint8, device=device)
            _get_sm100_fp8_ep_quant_pack_local_runner()(
                dev_anchor,
                x.data_ptr() if m_test > 0 else dev_anchor.data_ptr(),
                out_cute.data_ptr() if m_test > 0 else dev_anchor.data_ptr(),
                m_test,
                h_test,
                row_bytes,
                max(1, (m_test + 7) // 8),
            )
            if m_test > 0:
                _launch_triton_cached(
                    _fp8_ep_quant_pack_local_kernel,
                    ("test_w4_qpack_ref", dev_idx, h_test, row_bytes, row_i32, 16, x.dtype),
                    (triton.cdiv(m_test, 16), s_cols),
                    device,
                    (x, out_tri.view(torch.float8_e4m3fn), out_tri.view(torch.int32), m_test),
                    dict(
                        H=h_test,
                        ROW_BYTES=row_bytes,
                        ROW_I32=row_i32,
                        BLOCK_M=16,
                        num_warps=4,
                        enable_fp_fusion=False,
                    ),
                    stream_ptr=s_ptr,
                )
            active_bytes = h_test + s_cols * 4
            assert torch.equal(out_cute[:, :active_bytes], out_tri[:, :active_bytes]), (
                f"quant_pack_local CuTe vs Triton mismatch H={h_test} M={m_test}"
            )

    # 2. _get_sm100_fp8_ep_gather_prequant_a1_runner vs Triton (H={2560, 384, 4096}, holes, cnt>32, empty).
    e_loc, align, swq_bm = 16, 128, 8
    counts = [0, 3, 17, 1, 9, 0, 5, 11, 2, 0, 7, 13, 4, 8, 6, 37]
    starts_l, ends_l, tile0_l = [], [], []
    row_cur, tile_cur = 0, 0
    for c in counts:
        starts_l.append(row_cur)
        ends_l.append(row_cur + c)
        tile0_l.append(tile_cur)
        if c > 0:
            row_cur += ((c + align - 1) // align) * align
            tile_cur += (c + swq_bm - 1) // swq_bm
    m_padded = max(row_cur, 128)
    e_steps = int(e_loc).bit_length()
    fp8_meta = torch.tensor(starts_l + ends_l + tile0_l + [tile_cur], dtype=torch.int32, device=device)

    # Assign active padded rows across tokens, ensuring token 0 has cnt=35 (>32 fallback path) and holes (-1).
    active_rows: list[int] = []
    for s, e in zip(starts_l, ends_l):
        active_rows.extend(range(s, e))
    n_active = len(active_rows)
    n_tok = 29
    tb_list: list[list[int]] = []
    inv_list: list[int] = []
    padded_tok_cpu = torch.zeros((m_padded,), dtype=torch.int32)
    cur_slot = 0
    row_pos = 0
    for t in range(n_tok):
        if t == 0:
            n_rep = 35
        elif t == 5:
            # Explicit 0-slot token
            n_rep = 0
        else:
            remain_toks = n_tok - t
            remain_rows = n_active - row_pos
            n_rep = min(remain_rows, max(1, (remain_rows + remain_toks - 1) // remain_toks))
        s0 = cur_slot
        for j in range(n_rep):
            if t == 2 and j == 0:
                # Hole slot (-1) that neither kernel writes
                inv_list.append(-1)
                cur_slot += 1
            if row_pos < n_active:
                dst_r = active_rows[row_pos]
                row_pos += 1
                inv_list.append(dst_r)
                padded_tok_cpu[dst_r] = t
                cur_slot += 1
        tb_list.append([s0, cur_slot])
    assert row_pos == n_active

    tok_bounds = torch.tensor(tb_list, dtype=torch.int32, device=device)
    inv_padded = torch.tensor(inv_list, dtype=torch.int32, device=device)
    padded_tok = padded_tok_cpu.to(device=device)
    recv_totals = torch.tensor([n_tok, cur_slot, 0], dtype=torch.int32, device=device)
    recv_empty = torch.zeros((3,), dtype=torch.int32, device=device)

    for h_test in (2560, 384, 4096):
        s_cols, row_bytes, row_i32 = _fp8_packed_row_layout(h_test)
        x_src = (torch.randn((n_tok, h_test), dtype=torch.bfloat16, device=device) * 0.5).contiguous()
        x_packed = torch.zeros((n_tok, row_bytes), dtype=torch.uint8, device=device)
        _get_sm100_fp8_ep_quant_pack_local_runner()(
            dev_anchor, x_src.data_ptr(), x_packed.data_ptr(), n_tok, h_test, row_bytes, (n_tok + 7) // 8,
        )

        a1_cute = torch.zeros((m_padded, h_test), dtype=torch.float8_e4m3fn, device=device)
        a1s_cute = torch.zeros((s_cols, m_padded), dtype=torch.int32, device=device)
        _get_sm100_fp8_ep_gather_prequant_a1_runner()(
            x_packed.data_ptr(),
            tok_bounds.data_ptr(),
            inv_padded.data_ptr(),
            recv_totals,
            a1_cute.data_ptr(),
            a1s_cute.data_ptr(),
            h_test,
            row_bytes,
            m_padded,
            max(1, (n_tok + 7) // 8),
        )

        a1_tri = torch.zeros_like(a1_cute)
        a1s_tri = torch.zeros_like(a1s_cute)
        _launch_triton_cached(
            _fp8_ep_gather_prequant_a1_kernel,
            ("test_w4_ga1_ref", dev_idx, e_loc, e_steps, h_test // 4, row_i32, swq_bm, h_test % 512 == 0),
            (max(tile_cur, 1), s_cols),
            device,
            (x_packed.view(torch.int32), padded_tok, fp8_meta, a1_tri.view(torch.int32), a1s_tri, m_padded),
            dict(
                NUM_EXPERTS=e_loc,
                E_STEPS=e_steps,
                H_I32=h_test // 4,
                ROW_I32=row_i32,
                BM=swq_bm,
                UNMASKED_K=(h_test % 512 == 0),
                num_warps=4,
            ),
            stream_ptr=s_ptr,
        )
        assert torch.equal(a1_cute.view(torch.uint8), a1_tri.view(torch.uint8)), (
            f"gather_prequant_a1 data mismatch H={h_test}"
        )
        assert torch.equal(a1s_cute, a1s_tri), f"gather_prequant_a1 scale mismatch H={h_test}"

        # Empty n_recv_slot=0 / n_recv_tok=0 launch must be a safe no-op.
        a1_zero = torch.zeros((m_padded, h_test), dtype=torch.float8_e4m3fn, device=device)
        a1s_zero = torch.zeros((s_cols, m_padded), dtype=torch.int32, device=device)
        _get_sm100_fp8_ep_gather_prequant_a1_runner()(
            x_packed.data_ptr(),
            tok_bounds.data_ptr(),
            inv_padded.data_ptr(),
            recv_empty,
            a1_zero.data_ptr(),
            a1s_zero.data_ptr(),
            h_test,
            row_bytes,
            m_padded,
            1,
        )
        assert int(a1_zero.view(torch.uint8).sum().item()) == 0
        assert int(a1s_zero.sum().item()) == 0
