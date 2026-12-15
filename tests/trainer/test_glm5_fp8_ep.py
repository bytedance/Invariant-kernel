# Copyright (c) 2026 ByteDance Ltd. and/or its affiliates
# SPDX-License-Identifier: MIT

"""CPU contract & SM100 EP=2 0-ULP/backward tests for GLM-5.3 FP8 EP All-to-All."""

from __future__ import annotations

import inspect
import pytest
import torch
import torch.distributed as dist

from _shared.dist import has_sm100_multi_gpu, run_nccl_mp
from _shared.numerics import diff_bits
from invariant_kernel.integrations.transformers.glm5.modeling import (
    _Glm5SwiGLUMlpFn,
    glm5_fp8_ep_all2all_moe,
)
from invariant_kernel.kernels.common.fp8.moe import (
    fp8_moe_prepare_expert_weights,
    sm100_fp8_swiglu_moe_autograd,
    sm100_fp8_swiglu_moe_forward_routed,
)
from invariant_kernel.kernels.common.moe import ep_all2all as _ep_all2all
from invariant_kernel.kernels.common.moe import sm100_swiglu as _sm100_moe
from invariant_kernel.kernels.common.moe.sm100_swiglu_backward import sm100_swiglu_moe_backward
from invariant_kernel.kernels.glm5.ep_tree import glm5_combine_k8_ep_tree


# ---------------------------------------------------------------------------
# CPU Contract Tests (zero skips under `pytest --contract`)
# ---------------------------------------------------------------------------


def test_glm5_fp8_ep_uses_symm_p2p_with_nccl_fallback_contract() -> None:
    """Verify ``glm5_fp8_ep_all2all_moe`` delegates to ``ep_all2all.py`` with SymmP2P & NCCL fallback."""
    sig = inspect.signature(glm5_fp8_ep_all2all_moe)
    assert "use_symm_p2p" in sig.parameters
    assert sig.parameters["use_symm_p2p"].default is True
    assert "ep_tree_leaves" in sig.parameters

    wrapper_src = inspect.getsource(glm5_fp8_ep_all2all_moe)
    assert "ep_all2all_moe" in wrapper_src
    assert "ep_all2all_moe_forward" in wrapper_src
    assert "glm5_combine_k8_ep_tree" in wrapper_src
    # Zero private ep_all2all imports or direct Triton launches in transformers/glm5/modeling.py!
    for forbidden_priv in (
        "_get_or_init_symm_workspace",
        "_stream_dedup_dispatch_wave",
        "_launch_p2p_stream_transfer",
        "_p2p_stream_backward_waves",
        "_dispatch_slots",
    ):
        assert forbidden_priv not in wrapper_src

    ep_sig = inspect.signature(_ep_all2all.ep_all2all_moe)
    assert "combine_fn" in ep_sig.parameters
    assert "shared_mlp_fn" in ep_sig.parameters
    ep_src = inspect.getsource(_ep_all2all)
    for required in (
        "_get_or_init_symm_workspace",
        "_stream_dedup_dispatch_wave",
        "_launch_p2p_stream_transfer",
        "_p2p_stream_backward_waves",
        "_dispatch_slots",
        "# p2p-exempt:",
        "ensure_zero_padding",
    ):
        assert required in ep_src, f"Missing expected SymmP2P/fallback primitive {required!r}"


# ---------------------------------------------------------------------------
# Multi-GPU SM100 EP=2 vs EP=1 Exact 0-ULP Forward & BF16 STE Backward Parity
# ---------------------------------------------------------------------------


def _make_routing(
    m: int,
    num_experts: int,
    top_k: int,
    local_experts: int,
    *,
    mode: str,
    seed: int,
    device: torch.device,
) -> tuple[torch.Tensor, torch.Tensor]:
    if m == 0:
        return (
            torch.empty((0, top_k), device=device, dtype=torch.float32),
            torch.empty((0, top_k), device=device, dtype=torch.int32),
        )
    gen = torch.Generator(device=device).manual_seed(seed)
    logits = torch.randn((m, num_experts), generator=gen, device=device, dtype=torch.float32)
    if mode == "skewed_rank0_only":
        # Route 100% of tokens to rank 0 experts [0, local_experts) so rank 1 receives 0 slots.
        logits[:, local_experts:] = -1e9
    elif mode == "skewed_heavy_rank0":
        # Heavy imbalance: ~90% tokens routed to rank 0 experts.
        logits[:, :local_experts] += 4.0
    vals, ids = torch.topk(logits, top_k, dim=-1, sorted=True)
    weights = torch.softmax(vals, dim=-1).to(dtype=torch.float32).contiguous()
    ids_i32 = ids.to(dtype=torch.int32).contiguous()
    return weights, ids_i32


def _assert_grad_close(
    name: str,
    got: torch.Tensor,
    ref: torch.Tensor,
    *,
    cos_min: float = 0.999,
    rel_l2_max: float = 0.02,
) -> None:
    assert got.shape == ref.shape, f"{name} shape mismatch: {got.shape} vs {ref.shape}"
    assert got.dtype == ref.dtype, f"{name} dtype mismatch: {got.dtype} vs {ref.dtype}"
    assert torch.isfinite(got).all(), f"{name} contains non-finite values"
    if got.numel() == 0:
        return
    # Chunked FP64 reduction avoids >2^31 BLAS dot limits and multi-GiB FP64 copies on E_local=128 w13.
    a_flat = got.reshape(-1)
    b_flat = ref.reshape(-1)
    chunk = 1 << 26
    dot_acc = 0.0
    na2_acc = 0.0
    nb2_acc = 0.0
    diff2_acc = 0.0
    max_err = 0.0
    n_total = a_flat.numel()
    for start in range(0, n_total, chunk):
        end = min(start + chunk, n_total)
        ac = a_flat[start:end].to(torch.float64)
        bc = b_flat[start:end].to(torch.float64)
        diff = ac - bc
        dot_acc += float((ac * bc).sum().item())
        na2_acc += float((ac * ac).sum().item())
        nb2_acc += float((bc * bc).sum().item())
        diff2_acc += float((diff * diff).sum().item())
        max_err = max(max_err, float(diff.abs().max().item()))
    ref_norm = nb2_acc ** 0.5
    got_norm = na2_acc ** 0.5
    if ref_norm < 1e-6:
        assert max_err < 1e-3, f"{name} zero-ref max_err={max_err}"
        return
    assert got_norm > 0.0, f"{name} unexpectedly zero (ref_norm={ref_norm})"
    cos = dot_acc / (got_norm * ref_norm)
    rel_l2 = (diff2_acc ** 0.5) / max(ref_norm, 1e-12)
    assert cos >= cos_min and rel_l2 <= rel_l2_max, (
        f"{name} backward drift: cos={cos:.6f} (min {cos_min}), rel_l2={rel_l2:.6f} (max {rel_l2_max}), "
        f"got_norm={got_norm:.4f}, ref_norm={ref_norm:.4f}"
    )


def _glm5_fp8_ep2_worker(rank: int, world_size: int, use_symm_p2p: bool) -> None:
    dev = torch.device(f"cuda:{rank}")
    ep_group = dist.group.WORLD
    H = 6144
    E = 256
    I = 2048
    K = 8
    E_local = E // world_size
    elo, ehi = rank * E_local, (rank + 1) * E_local

    # Deterministic full EP=1 weights shared across ranks; each rank shards [elo:ehi].
    gen_w = torch.Generator(device=dev).manual_seed(2026053)
    w13_full = torch.randn((E, 2 * I, H), generator=gen_w, device=dev, dtype=torch.bfloat16) * 0.02
    w2_full = torch.randn((E, H, I), generator=gen_w, device=dev, dtype=torch.bfloat16) * 0.02
    w13_local_base = w13_full[elo:ehi].contiguous()
    w2_local_base = w2_full[elo:ehi].contiguous()

    if use_symm_p2p:
        scenarios: list[tuple[str, list[int], str]] = [
            ("uniform_M1", [1, 1], "uniform"),
            ("uniform_M17", [17, 17], "uniform"),
            ("uniform_M513", [513, 513], "uniform"),
            ("uniform_M4097", [4097, 4097], "uniform"),
            ("skewed_heavy_M513", [513, 513], "skewed_heavy_rank0"),
            ("skewed_empty_recv_M17", [17, 17], "skewed_rank0_only"),
            ("skewed_empty_recv_M513", [513, 513], "skewed_rank0_only"),
            ("empty_input_rank0", [0, 513], "uniform"),
            ("empty_input_rank1", [17, 0], "uniform"),
            ("empty_all_ranks", [0, 0], "uniform"),
        ]
    else:
        scenarios = [
            ("nccl_uniform_M17", [17, 17], "uniform"),
            ("nccl_uniform_M513", [513, 513], "uniform"),
            ("nccl_skewed_empty_recv_M17", [17, 17], "skewed_rank0_only"),
            ("nccl_empty_input_rank0", [0, 17], "uniform"),
        ]

    for idx, (name, m_per_rank, route_mode) in enumerate(scenarios):
        m_total = sum(m_per_rank)
        m_local = m_per_rank[rank]
        lo = sum(m_per_rank[:rank])
        hi = lo + m_local

        gen_x = torch.Generator(device=dev).manual_seed(5000 + idx * 31)
        x_full = (
            torch.randn((m_total, H), generator=gen_x, device=dev, dtype=torch.bfloat16) * 0.25
            if m_total > 0
            else torch.empty((0, H), device=dev, dtype=torch.bfloat16)
        )
        dy_full = (
            torch.randn((m_total, H), generator=gen_x, device=dev, dtype=torch.bfloat16) * 0.1
            if m_total > 0
            else torch.empty((0, H), device=dev, dtype=torch.bfloat16)
        )
        w_full, ids_full = _make_routing(
            m_total, E, K, E_local, mode=route_mode, seed=7000 + idx * 37, device=dev
        )

        x_local = x_full[lo:hi].contiguous()
        dy_local = dy_full[lo:hi].contiguous()
        w_local = w_full[lo:hi].contiguous()
        ids_local = ids_full[lo:hi].contiguous()

        # 1. Inference (no_grad) exact 0-ULP forward check.
        with torch.no_grad():
            y_ref_inf = sm100_fp8_swiglu_moe_autograd(
                x_full, w13_full, w2_full, w_full, ids_full, use_ue8m0=True
            )
            y_ep_inf = glm5_fp8_ep_all2all_moe(
                x_local,
                w13_local_base,
                w2_local_base,
                w_local,
                ids_local,
                ep_group,
                use_ue8m0=True,
                use_symm_p2p=use_symm_p2p,
            )
        assert y_ep_inf.shape == (m_local, H), f"{name} rank={rank} shape mismatch"
        if m_local > 0:
            db_inf = diff_bits(y_ep_inf, y_ref_inf[lo:hi].contiguous())
            assert db_inf == 0, f"{name} (no_grad, rank={rank}) diff_bits={db_inf}"

        # 2. Training forward (0-ULP) + backward gradient parity vs EP=1 BF16 STE & FP8 autograd.
        x_ref = x_full.detach().clone().requires_grad_(True)
        w13_ref = w13_full.detach().clone().requires_grad_(True)
        w2_ref = w2_full.detach().clone().requires_grad_(True)
        rw_ref = w_full.detach().clone().requires_grad_(True)
        y_ref = sm100_fp8_swiglu_moe_autograd(
            x_ref, w13_ref, w2_ref, rw_ref, ids_full, use_ue8m0=True
        )
        y_ref.backward(dy_full)

        # Exact EP=1 BF16 STE backward reference (matching EP>1 BF16 fc1 recomputation).
        if m_total > 0:
            dx_ste, dw13_ste, dw2_ste, dr_ste = sm100_swiglu_moe_backward(
                x_full,
                w13_full,
                w2_full,
                w_full,
                dy_full,
                ids_full,
                needs=(True, True, True, True),
                dw13_dtype=torch.bfloat16,
                dw2_dtype=torch.bfloat16,
                direct_accumulation=True,
            )
        else:
            dx_ste = torch.empty_like(x_full)
            dw13_ste = torch.zeros_like(w13_full)
            dw2_ste = torch.zeros_like(w2_full)
            dr_ste = torch.empty_like(w_full)

        x_ep = x_local.detach().clone().requires_grad_(True)
        w13_ep = w13_local_base.detach().clone().requires_grad_(True)
        w2_ep = w2_local_base.detach().clone().requires_grad_(True)
        rw_ep = w_local.detach().clone().requires_grad_(True)
        y_ep = glm5_fp8_ep_all2all_moe(
            x_ep,
            w13_ep,
            w2_ep,
            rw_ep,
            ids_local,
            ep_group,
            use_ue8m0=True,
            use_symm_p2p=use_symm_p2p,
        )
        if m_local > 0:
            db_trn = diff_bits(y_ep.detach(), y_ref.detach()[lo:hi].contiguous())
            assert db_trn == 0, f"{name} (train, rank={rank}) diff_bits={db_trn}"

        y_ep.backward(dy_local)
        assert x_ep.grad is not None and w13_ep.grad is not None
        assert w2_ep.grad is not None and rw_ep.grad is not None
        assert x_ref.grad is not None and w13_ref.grad is not None
        assert w2_ref.grad is not None and rw_ref.grad is not None
        assert dx_ste is not None and dw13_ste is not None and dw2_ste is not None and dr_ste is not None

        # Tight parity against EP=1 BF16 STE backward.
        _assert_grad_close(f"{name}/ste_dx[r{rank}]", x_ep.grad, dx_ste[lo:hi].contiguous())
        _assert_grad_close(f"{name}/ste_dw13[r{rank}]", w13_ep.grad, dw13_ste[elo:ehi].contiguous())
        _assert_grad_close(f"{name}/ste_dw2[r{rank}]", w2_ep.grad, dw2_ste[elo:ehi].contiguous())
        _assert_grad_close(f"{name}/ste_droute[r{rank}]", rw_ep.grad, dr_ste[lo:hi].contiguous())

        # Bounded agreement against EP=1 FP8 autograd (whose saved fc1 has E4M3 quantization).
        _assert_grad_close(
            f"{name}/fp8_dx[r{rank}]", x_ep.grad, x_ref.grad[lo:hi].contiguous(), cos_min=0.985, rel_l2_max=0.15
        )
        _assert_grad_close(
            f"{name}/fp8_dw13[r{rank}]", w13_ep.grad, w13_ref.grad[elo:ehi].contiguous(), cos_min=0.985, rel_l2_max=0.15
        )
        _assert_grad_close(
            f"{name}/fp8_dw2[r{rank}]", w2_ep.grad, w2_ref.grad[elo:ehi].contiguous(), cos_min=0.985, rel_l2_max=0.15
        )
        _assert_grad_close(
            f"{name}/fp8_droute[r{rank}]", rw_ep.grad, rw_ref.grad[lo:hi].contiguous(), cos_min=0.985, rel_l2_max=0.15
        )

        del x_ref, w13_ref, w2_ref, rw_ref, y_ref, dx_ste, dw13_ste, dw2_ste, dr_ste
        del x_ep, w13_ep, w2_ep, rw_ep, y_ep

    # 3. FP32 master weights + partial requires_grad check on SymmP2P.
    if use_symm_p2p:
        torch.cuda.empty_cache()
        m_f32 = 17
        gen_f = torch.Generator(device=dev).manual_seed(9999)
        x_full = torch.randn((2 * m_f32, H), generator=gen_f, device=dev, dtype=torch.bfloat16) * 0.25
        dy_full = torch.randn((2 * m_f32, H), generator=gen_f, device=dev, dtype=torch.bfloat16) * 0.1
        w_full, ids_full = _make_routing(
            2 * m_f32, E, K, E_local, mode="uniform", seed=9998, device=dev
        )
        lo, hi = rank * m_f32, (rank + 1) * m_f32

        w13_f32_full = w13_full.float().detach().clone().requires_grad_(True)
        w2_f32_full = w2_full.float().detach().clone().requires_grad_(True)
        y_ref_f32 = sm100_fp8_swiglu_moe_autograd(
            x_full, w13_f32_full, w2_f32_full, w_full, ids_full, use_ue8m0=True
        )
        y_ref_f32.backward(dy_full)

        w13_f32_ep = w13_local_base.float().detach().clone().requires_grad_(True)
        w2_f32_ep = w2_local_base.float().detach().clone().requires_grad_(True)
        y_ep_f32 = glm5_fp8_ep_all2all_moe(
            x_full[lo:hi].contiguous(),
            w13_f32_ep,
            w2_f32_ep,
            w_full[lo:hi].contiguous(),
            ids_full[lo:hi].contiguous(),
            ep_group,
            use_ue8m0=True,
            use_symm_p2p=True,
        )
        assert diff_bits(y_ep_f32.detach(), y_ref_f32.detach()[lo:hi].contiguous()) == 0
        y_ep_f32.backward(dy_full[lo:hi].contiguous())
        assert w13_f32_ep.grad is not None and w13_f32_ep.grad.dtype is torch.float32
        assert w2_f32_ep.grad is not None and w2_f32_ep.grad.dtype is torch.float32
        assert w13_f32_full.grad is not None and w2_f32_full.grad is not None
        _assert_grad_close(
            f"fp32_dw13[r{rank}]", w13_f32_ep.grad, w13_f32_full.grad[elo:ehi].contiguous(), cos_min=0.985, rel_l2_max=0.15
        )
        _assert_grad_close(
            f"fp32_dw2[r{rank}]", w2_f32_ep.grad, w2_f32_full.grad[elo:ehi].contiguous(), cos_min=0.985, rel_l2_max=0.15
        )

    # 4. Canonical ep_tree_leaves in (2, 4, 8) (combine_fn=glm5_combine_k8_ep_tree) 0-ULP check.
    torch.cuda.empty_cache()
    m_tree = 33
    gen_t = torch.Generator(device=dev).manual_seed(12345)
    x_tree = torch.randn((2 * m_tree, H), generator=gen_t, device=dev, dtype=torch.bfloat16) * 0.25
    dy_tree = torch.randn((2 * m_tree, H), generator=gen_t, device=dev, dtype=torch.bfloat16) * 0.1
    w_tree, ids_tree = _make_routing(
        2 * m_tree, E, K, E_local, mode="uniform", seed=12346, device=dev
    )
    lo_t, hi_t = rank * m_tree, (rank + 1) * m_tree
    with torch.no_grad():
        (w13_fp8_ref, w13_s_ref), (w2_fp8_ref, w2_s_ref) = fp8_moe_prepare_expert_weights(
            w13_full, w2_full, use_ue8m0=True
        )
        routed_tree_ref = sm100_fp8_swiglu_moe_forward_routed(
            x_tree, w13_fp8_ref, w13_s_ref, w2_fp8_ref, w2_s_ref, ids_tree,
            use_ue8m0=True, mask_invalid=False,
        ).view(-1, H)
        del w13_fp8_ref, w13_s_ref, w2_fp8_ref, w2_s_ref
        for ep_leaves in (2, 4, 8):
            y_ref_tree = glm5_combine_k8_ep_tree(
                routed_tree_ref, None, ids_tree, w_tree, num_experts=E, ep_tree_leaves=ep_leaves
            )
            y_ep_tree = glm5_fp8_ep_all2all_moe(
                x_tree[lo_t:hi_t].contiguous(),
                w13_local_base,
                w2_local_base,
                w_tree[lo_t:hi_t].contiguous(),
                ids_tree[lo_t:hi_t].contiguous(),
                ep_group,
                use_ue8m0=True,
                use_symm_p2p=use_symm_p2p,
                ep_tree_leaves=ep_leaves,
            )
            db_tree = diff_bits(y_ep_tree, y_ref_tree[lo_t:hi_t].contiguous())
            assert db_tree == 0, f"ep_tree_leaves={ep_leaves} (symm={use_symm_p2p}, r{rank}) diff_bits={db_tree}"
        del routed_tree_ref

    # 5. Additive shared_mlp_fn overlap (FP8 shared + ep_tree_leaves=8 + down_tp_tree_leaves=2)
    #    exact 0-ULP forward + backward gradient parity.
    gen_sh = torch.Generator(device=dev).manual_seed(54321)
    sg_base = torch.randn((I, H), generator=gen_sh, device=dev, dtype=torch.bfloat16) * 0.02
    su_base = torch.randn((I, H), generator=gen_sh, device=dev, dtype=torch.bfloat16) * 0.02
    sd_base = torch.randn((H, I), generator=gen_sh, device=dev, dtype=torch.bfloat16) * 0.02

    x_sh_ref = x_tree[lo_t:hi_t].detach().clone().requires_grad_(True)
    sg_ref = sg_base.detach().clone().requires_grad_(True)
    su_ref = su_base.detach().clone().requires_grad_(True)
    sd_ref = sd_base.detach().clone().requires_grad_(True)
    y_sh_only_ref = _Glm5SwiGLUMlpFn.apply(x_sh_ref, sg_ref, su_ref, sd_ref, True, True, 2)
    y_sh_only_ref.backward(dy_tree[lo_t:hi_t].contiguous())

    with torch.no_grad():
        y_routed_only = glm5_fp8_ep_all2all_moe(
            x_tree[lo_t:hi_t].contiguous(),
            w13_local_base,
            w2_local_base,
            w_tree[lo_t:hi_t].contiguous(),
            ids_tree[lo_t:hi_t].contiguous(),
            ep_group,
            use_ue8m0=True,
            use_symm_p2p=use_symm_p2p,
            ep_tree_leaves=8,
        )
        y_comb_ref = y_routed_only + y_sh_only_ref.detach()

    x_sh_ep = x_tree[lo_t:hi_t].detach().clone().requires_grad_(True)
    w13_sh_ep = w13_local_base.detach().clone().requires_grad_(True)
    w2_sh_ep = w2_local_base.detach().clone().requires_grad_(True)
    rw_sh_ep = w_tree[lo_t:hi_t].detach().clone().requires_grad_(True)
    sg_ep = sg_base.detach().clone().requires_grad_(True)
    su_ep = su_base.detach().clone().requires_grad_(True)
    sd_ep = sd_base.detach().clone().requires_grad_(True)

    y_sh_ep = glm5_fp8_ep_all2all_moe(
        x_sh_ep,
        w13_sh_ep,
        w2_sh_ep,
        rw_sh_ep,
        ids_tree[lo_t:hi_t].contiguous(),
        ep_group,
        use_ue8m0=True,
        use_symm_p2p=use_symm_p2p,
        shared_gate_w=sg_ep,
        shared_up_w=su_ep,
        shared_down_w=sd_ep,
        shared_use_fp8=True,
        ep_tree_leaves=8,
        shared_down_tp_tree_leaves=2,
    )
    assert diff_bits(y_sh_ep.detach(), y_comb_ref) == 0, f"shared overlap 0-ULP failed on r{rank}"
    y_sh_ep.backward(dy_tree[lo_t:hi_t].contiguous())
    assert sg_ep.grad is not None and su_ep.grad is not None and sd_ep.grad is not None
    assert x_sh_ep.grad is not None and w13_sh_ep.grad is not None and w2_sh_ep.grad is not None
    _assert_grad_close(f"shared_dw_sg[r{rank}]", sg_ep.grad, sg_ref.grad)
    _assert_grad_close(f"shared_dw_su[r{rank}]", su_ep.grad, su_ref.grad)
    _assert_grad_close(f"shared_dw_sd[r{rank}]", sd_ep.grad, sd_ref.grad)

    # 6. Frozen routed experts (not any(needs)) with trainable shared experts: routed bwd skipped!
    sg_frz = sg_base.detach().clone().requires_grad_(True)
    su_frz = su_base.detach().clone().requires_grad_(True)
    sd_frz = sd_base.detach().clone().requires_grad_(True)
    y_frz = glm5_fp8_ep_all2all_moe(
        x_tree[lo_t:hi_t].detach().contiguous(),
        w13_local_base.detach(),
        w2_local_base.detach(),
        w_tree[lo_t:hi_t].detach().contiguous(),
        ids_tree[lo_t:hi_t].contiguous(),
        ep_group,
        use_ue8m0=True,
        use_symm_p2p=use_symm_p2p,
        shared_gate_w=sg_frz,
        shared_up_w=su_frz,
        shared_down_w=sd_frz,
        shared_use_fp8=True,
        ep_tree_leaves=8,
        shared_down_tp_tree_leaves=2,
    )
    assert diff_bits(y_frz.detach(), y_comb_ref) == 0
    y_frz.backward(dy_tree[lo_t:hi_t].contiguous())
    assert sg_frz.grad is not None and su_frz.grad is not None and sd_frz.grad is not None
    _assert_grad_close(f"frozen_routed_dw_sg[r{rank}]", sg_frz.grad, sg_ref.grad)
    _assert_grad_close(f"frozen_routed_dw_su[r{rank}]", su_frz.grad, su_ref.grad)
    _assert_grad_close(f"frozen_routed_dw_sd[r{rank}]", sd_frz.grad, sd_ref.grad)

    dist.barrier(group=ep_group)


@pytest.mark.trainer
@pytest.mark.contract
def test_dist_p2p_vmm_attrs_cleanup_and_asymmetric_failure_non_deadlock_cpu(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Guard CUDA Driver VMM attribute enums (102/103), cleanup device/u64 flags, and Phase-1/3 non-deadlock."""
    import ast
    import contextlib
    import ctypes
    import socket
    import textwrap
    import threading
    from types import SimpleNamespace

    import invariant_kernel.kernels.common.dist_p2p as dp

    # 1. Exact CUDA Driver attribute enum values from cuda.h (NOT 113!).
    assert dp._VMM_ATTR_VMM_SUPPORTED == 102
    assert dp._VMM_ATTR_POSIX_FD_SUPPORTED == 103

    class _BlockingMockStore:
        """Minimal thread-safe blocking TCPStore stub with short timeout to catch deadlocks fast."""

        def __init__(self, timeout_s: float = 2.0) -> None:
            self._timeout_s = timeout_s
            self._cv = threading.Condition()
            self._kv: dict[str, bytes] = {}
            self.set_keys: list[str] = []
            self.get_keys: list[str] = []

        def set(self, key: str, val: bytes) -> None:
            with self._cv:
                self._kv[key] = bytes(val)
                self.set_keys.append(key)
                self._cv.notify_all()

        def get(self, key: str) -> bytes:
            with self._cv:
                self.get_keys.append(key)
                if not self._cv.wait_for(lambda: key in self._kv, timeout=self._timeout_s):
                    raise TimeoutError(f"Mock TCPStore deadlock waiting for key {key!r}")
                return self._kv[key]

    # 2. Phase-1 asymmetric failure: rank 0 passes VMM/POSIX-FD probe (102 & 103), rank 1 fails.
    #    _collective_all_ok MUST run BEFORE any store.set/store.get -> zero hang and zero store touches!
    for fail_attr in (102, 103):
        store_p1 = _BlockingMockStore(timeout_s=2.0)
        barrier_p1 = threading.Barrier(2, timeout=2.0)
        shared_flags: list[bool] = [True, True]
        attrs_probed: dict[int, list[int]] = {0: [], 1: []}
        results_p1: dict[int, tuple[object, object]] = {}
        errors_p1: list[BaseException] = []
        tls = threading.local()

        class _FakeLibCudaP1:
            def cuDeviceGetAttribute(self, out_ptr, attr: int, _dev_idx: int) -> int:
                r = tls.rank
                attrs_probed[r].append(int(attr))
                val = 0 if (r == 1 and int(attr) == fail_attr) else 1
                ctypes.cast(out_ptr, ctypes.POINTER(ctypes.c_int))[0] = val
                return 0

            def cuDeviceGetUuid(self, out_ptr, _dev_idx: int) -> int:
                buf = ctypes.cast(out_ptr, ctypes.POINTER(ctypes.c_ubyte * 16)).contents
                for i in range(16):
                    buf[i] = (tls.rank + 1) * 16 + i
                return 0

            def cuMemGetAllocationGranularity(self, out_ptr, _prop_ptr, _opt: int) -> int:
                ctypes.cast(out_ptr, ctypes.POINTER(ctypes.c_size_t))[0] = 2 * 1024 * 1024
                return 0

        def _fake_all_ok_p1(_pg, _dev, local_ok: bool) -> bool:
            shared_flags[tls.rank] = bool(local_ok)
            barrier_p1.wait()
            res = all(shared_flags)
            barrier_p1.wait()
            return res

        monkeypatch.setattr(dp, "_get_libcuda", lambda: _FakeLibCudaP1())
        monkeypatch.setattr(dp, "_collective_all_ok", _fake_all_ok_p1)
        monkeypatch.setattr(torch.cuda, "device", lambda _dev: contextlib.nullcontext())
        monkeypatch.setattr(torch.cuda, "current_stream", lambda _dev=None: None)
        monkeypatch.setattr(dp.dist, "get_rank", lambda _pg: tls.rank)
        monkeypatch.setattr(dp.dist, "get_global_rank", lambda _pg, r: int(r))
        monkeypatch.setattr(
            dp.dist,
            "distributed_c10d",
            SimpleNamespace(_get_process_group_store=lambda _pg: store_p1),
        )

        def _worker_p1(rank: int) -> None:
            tls.rank = rank
            try:
                results_p1[rank] = dp._PosixVmmSymmHandle.create(
                    pg="mock_pg",
                    device=torch.device("cuda", 0),
                    alloc_bytes=4096,
                    world_size=2,
                    group_key="ep",
                    tag="test",
                    generation=0,
                )
            except BaseException as exc:  # pragma: no cover - surfaced below
                errors_p1.append(exc)

        threads = [threading.Thread(target=_worker_p1, args=(r,)) for r in (0, 1)]
        for t in threads:
            t.start()
        for t in threads:
            t.join(timeout=3.0)
            assert not t.is_alive(), f"Phase-1 worker hung for fail_attr={fail_attr}"
        assert not errors_p1, f"Phase-1 errors: {errors_p1}"
        assert results_p1 == {0: (None, None), 1: (None, None)}
        assert attrs_probed[0] == [102, 103]
        assert attrs_probed[1] == [102, 103]
        assert store_p1.set_keys == [] and store_p1.get_keys == []

    # 3. Phase-3 asymmetric failure: rank 0 fails socket.bind() before publishing sock token.
    #    Rank 0 MUST publish empty sentinel b"" so rank 1 unblocks immediately and returns None!
    store_p3 = _BlockingMockStore(timeout_s=2.0)
    orig_socket_cls = socket.socket
    connect_called: list[bool] = []

    class _FailBindSocket:
        def __init__(self, *_a, **_kw) -> None:
            self.closed = False

        def settimeout(self, _t: float) -> None:
            pass

        def bind(self, _addr: str) -> None:
            raise OSError("simulated bind failure")

        def connect(self, _addr: str) -> None:
            connect_called.append(True)

        def close(self) -> None:
            self.closed = True

    monkeypatch.setattr(dp.socket, "socket", _FailBindSocket)
    res_p3: dict[int, list[int] | None] = {}
    errs_p3: list[BaseException] = []

    def _worker_p3(rank: int) -> None:
        try:
            res_p3[rank] = dp._exchange_vmm_fds_star(
                store_p3, "invrl_vmm/0/ep/test/0", rank, 2, local_fd=10 + rank
            )
        except BaseException as exc:  # pragma: no cover - surfaced below
            errs_p3.append(exc)

    t_p3 = [threading.Thread(target=_worker_p3, args=(r,)) for r in (0, 1)]
    for t in t_p3:
        t.start()
    for t in t_p3:
        t.join(timeout=3.0)
        assert not t.is_alive(), "Phase-3 _exchange_vmm_fds_star hung on rank-0 bind failure"
    monkeypatch.setattr(dp.socket, "socket", orig_socket_cls)
    assert not errs_p3, f"Phase-3 errors: {errs_p3}"
    assert res_p3 == {0: None, 1: None}
    assert store_p3._kv.get("invrl_vmm/0/ep/test/0/sock") == b""
    assert not connect_called

    # 4. _PosixVmmSymmHandle.close() enters torch.cuda.device(self.device) and releases VAs & handles;
    #    64-bit flags in cuMemCreate/Export/AddressReserve/Map use ctypes.c_uint64(0).
    entered_devs: list[torch.device] = []

    @contextlib.contextmanager
    def _track_device(dev: torch.device):
        entered_devs.append(dev)
        yield

    monkeypatch.setattr(torch.cuda, "device", _track_device)
    driver_calls: list[tuple[str, int]] = []

    class _TrackCleanupLib:
        def cuMemUnmap(self, va, _sz) -> int:
            assert len(entered_devs) == 1
            driver_calls.append(("unmap", int(va.value)))
            return 0

        def cuMemAddressFree(self, va, _sz) -> int:
            assert len(entered_devs) == 1
            driver_calls.append(("free", int(va.value)))
            return 0

        def cuMemRelease(self, h) -> int:
            assert len(entered_devs) == 1
            driver_calls.append(("release", int(h.value)))
            return 0

    hdl = object.__new__(dp._PosixVmmSymmHandle)
    hdl._closed = False
    hdl._libcuda = _TrackCleanupLib()
    hdl.device = torch.device("cuda", 0)
    hdl.vmm_bytes = 2 * 1024 * 1024
    hdl._peer_u8 = ()
    hdl._vas = [0x1000, 0x2000]
    hdl._handles = [11, 22]
    hdl._dlpack_pins = ["pin"]
    hdl.close()
    assert entered_devs == [torch.device("cuda", 0)]
    assert driver_calls == [
        ("unmap", 0x1000),
        ("free", 0x1000),
        ("unmap", 0x2000),
        ("free", 0x2000),
        ("release", 11),
        ("release", 22),
    ]
    assert hdl._vas == [] and hdl._handles == [] and hdl._dlpack_pins == []

    create_tree = ast.parse(textwrap.dedent(inspect.getsource(dp._PosixVmmSymmHandle.create)))
    u64_flag_calls = {"cuMemCreate", "cuMemExportToShareableHandle", "cuMemAddressReserve", "cuMemMap"}
    checked_calls: set[str] = set()
    for node in ast.walk(create_tree):
        if isinstance(node, ast.Call) and isinstance(node.func, ast.Attribute) and node.func.attr in u64_flag_calls:
            checked_calls.add(node.func.attr)
            assert node.args, f"{node.func.attr} missing args"
            assert ast.unparse(node.args[-1]) == "ctypes.c_uint64(0)", (
                f"{node.func.attr} must pass ctypes.c_uint64(0) for 64-bit flags, got {ast.unparse(node.args[-1])}"
            )
    assert checked_calls == u64_flag_calls


@pytest.mark.full
@pytest.mark.gpu
@pytest.mark.sm100
@pytest.mark.gate1
def test_glm5_fp8_ep2_symm_p2p_0ulp_and_backward_sm100() -> None:
    if not (has_sm100_multi_gpu(2) and _sm100_moe._HAS_QUACK_SM100):
        pytest.skip("Requires 2x SM100 GPUs and QuACK")
    run_nccl_mp(_glm5_fp8_ep2_worker, 2, True, timeout_s=240)


@pytest.mark.full
@pytest.mark.gpu
@pytest.mark.sm100
@pytest.mark.gate1
def test_glm5_fp8_ep2_nccl_fallback_0ulp_and_backward_sm100() -> None:
    if not (has_sm100_multi_gpu(2) and _sm100_moe._HAS_QUACK_SM100):
        pytest.skip("Requires 2x SM100 GPUs and QuACK")
    run_nccl_mp(_glm5_fp8_ep2_worker, 2, False, timeout_s=240)
