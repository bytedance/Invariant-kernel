# Copyright (c) 2026 ByteDance Ltd. and/or its affiliates
# SPDX-License-Identifier: MIT

"""Lever 2A CPU contracts & SM100 0-ULP tests for DeepSeek-V4.1 mHC, Shared SwiGLU, L2-5, and wq_a+wkv fusion."""

from __future__ import annotations

import gc
import inspect
import pytest
import torch
import torch.nn.functional as F

from invariant_kernel.integrations.transformers.deepseek_v41 import modeling as dsv41_mod
from invariant_kernel.integrations.transformers.deepseek_v41.modeling import (
    DeepseekV41Attention,
    DeepseekV41Config,
    DeepseekV41DecoderLayer,
    DeepseekV41Model,
    DeepseekV41TextConfig,
    Fp32WeightCarrier,
    _Dsv41FusedQaKvFp8Fn,
    _get_or_build_dsv41_topk_all,
)
from invariant_kernel.kernels.common.arch import is_sm100
from invariant_kernel.kernels.deepseek_v41 import mhc as mhc_mod
from invariant_kernel.kernels.deepseek_v41.mhc import (
    DSV41_HC_MULT,
    mhc_mixes,
    mhc_post_expand,
    mhc_post_expand_with_next_x,
    mhc_pre_collapse,
    mhc_sublayer_prepare,
)
from invariant_kernel.kernels.deepseek_v41.shared_swiglu import (
    dsv41_shared_clamped_swiglu_bwd,
    dsv41_shared_clamped_swiglu_quant_fwd,
)


def _require_sm100() -> torch.device:
    if not torch.cuda.is_available() or not is_sm100(torch.device("cuda")):
        pytest.skip("SM100 CUDA required")
    return torch.device("cuda")


def _independent_clamped_swiglu_fwd_f32(
    gate: torch.Tensor, up: torch.Tensor, limit: float
) -> torch.Tensor:
    g = gate.to(torch.float32)
    u = up.to(torch.float32)
    if limit > 0.0:
        g = g.clamp(max=limit)
        u = u.clamp(min=-limit, max=limit)
    return (g * torch.sigmoid(g) * u).to(gate.dtype)


def _independent_clamped_swiglu_bwd_f32(
    grad_act: torch.Tensor, gate: torch.Tensor, up: torch.Tensor, limit: float
) -> tuple[torch.Tensor, torch.Tensor]:
    g = gate.detach().to(torch.float32).requires_grad_(True)
    u = up.detach().to(torch.float32).requires_grad_(True)
    g_c = g.clamp(max=limit) if limit > 0.0 else g
    u_c = u.clamp(min=-limit, max=limit) if limit > 0.0 else u
    out = F.silu(g_c) * u_c
    dg, du = torch.autograd.grad(out, (g, u), grad_outputs=grad_act.to(torch.float32))
    return dg.to(gate.dtype), du.to(up.dtype)


def _tiny_dsv41_text_config(*, num_hidden_layers: int = 4) -> DeepseekV41TextConfig:
    ratios = [0, 0] + [2] * max(0, num_hidden_layers - 2)
    kv_src = [2] if num_hidden_layers > 2 else []
    idx_src = [2] if num_hidden_layers > 2 else []
    return DeepseekV41TextConfig(
        vocab_size=256,
        hidden_size=64,
        num_hidden_layers=num_hidden_layers,
        num_attention_heads=4,
        num_key_value_heads=1,
        head_dim=32,
        qk_nope_head_dim=16,
        qk_rope_head_dim=16,
        q_lora_rank=32,
        o_lora_rank=16,
        o_groups=2,
        sliding_window=8,
        index_n_heads=2,
        index_head_dim=16,
        index_topk=4,
        candidate_source_layer_id=-1,
        candidate_topk_blocks=2,
        candidate_block_size=4,
        compress_ratios=ratios[:num_hidden_layers],
        kv_source_layer_ids=kv_src,
        index_source_layer_ids=idx_src,
        n_routed_experts=4,
        n_shared_experts=1,
        num_experts_per_tok=2,
        moe_intermediate_size=32,
        shared_expert_intermediate_size=32,
        hc_mult=4,
        hc_sinkhorn_iters=4,
        engram_layer_ids=[],
        vision_enabled=False,
        max_position_embeddings=512,
    )


def _install_cpu_dsv41_attention_stubs(monkeypatch: pytest.MonkeyPatch) -> None:
    """Install lightweight differentiable CPU stubs for CUDA-only attention/compressor kernels."""

    def _stub_rope(x, positions, cos_sin, *, inverse=False, inplace=False, head_dim=None):
        del positions, cos_sin, inverse, head_dim
        return x if inplace else x.clone()

    def _stub_rope_cache(device, min_seqlen, *, rotary_dim, **_kw):
        return torch.ones((max(min_seqlen, 8), rotary_dim), device=device, dtype=torch.float32)

    def _stub_group_starts(
        t_total, *, ratio, device, cu_seqlens=None, position_ids=None, packed_lengths=None, **_kw
    ):
        del cu_seqlens, position_ids, packed_lengths
        starts = torch.arange(0, t_total, max(int(ratio), 1), device=device, dtype=torch.int32)
        cu_c = torch.tensor([0, int(starts.shape[0])], device=device, dtype=torch.int32)
        return starts, cu_c

    def _stub_compressor(x_2d, wkv_w, wgate_w, norm_w, *, ratio, eps, group_token_starts=None, **_kw):
        del wgate_w, norm_w, ratio, eps
        assert group_token_starts is not None
        x_g = x_2d.index_select(0, group_token_starts.to(torch.int64))
        return F.linear(x_g.float(), wkv_w.float()).to(x_2d.dtype)

    def _stub_router_logits(x_2d, w_idx):
        return F.linear(x_2d.float(), w_idx.float())

    def _stub_indexer(idx_q, idx_k, idx_w, *, top_k, **_kw):
        del idx_k, idx_w
        t_n = int(idx_q.shape[0])
        topk = torch.zeros((t_n, int(top_k)), device=idx_q.device, dtype=torch.int32)
        return None, topk, None

    def _stub_sparse_mqa(q, kv_all, attn_sink, topk_all, *, sm_scale, apply_inv_rope_cos_sin=None):
        del attn_sink, topk_all, sm_scale, apply_inv_rope_cos_sin
        kv_summary = kv_all.mean(dim=0, keepdim=True).unsqueeze(1)
        return q * 0.5 + kv_summary * 0.1

    def _stub_wo_a(o_grouped, wo_a_w, *, n_groups):
        w_3d = wo_a_w.reshape(n_groups, -1, o_grouped.shape[-1])
        return torch.einsum("tgi,goi->tgo", o_grouped.float(), w_3d.float()).to(o_grouped.dtype)

    monkeypatch.setattr(dsv41_mod, "dsv41_apply_trailing_rope", _stub_rope)
    monkeypatch.setattr(dsv41_mod, "_get_dsv41_rope_cache", _stub_rope_cache)
    monkeypatch.setattr(dsv41_mod, "dsv41_build_compressor_group_starts", _stub_group_starts)
    monkeypatch.setattr(dsv41_mod, "dsv41_compressor_forward", _stub_compressor)
    monkeypatch.setattr(dsv41_mod, "dsv41_router_logits", _stub_router_logits)
    monkeypatch.setattr(dsv41_mod, "dsv41_indexer_scores_and_topk_contiguous", _stub_indexer)
    monkeypatch.setattr(dsv41_mod, "dsv41_sparse_mqa_autograd", _stub_sparse_mqa)
    monkeypatch.setattr(dsv41_mod, "dsv41_grouped_wo_a_bf16", _stub_wo_a)


# ---------------------------------------------------------------------------
# Pure-CPU Contract & Parity Tests (Always Executed in --contract CI)
# ---------------------------------------------------------------------------


@pytest.mark.contract
def test_cpu_mhc_sublayer_prepare_and_post_expand_with_next_x_exact_parity() -> None:
    """Verify exact CPU forward/backward parity, precomputed_x reuse, M=0, 4D, and non-mutation."""
    torch.manual_seed(42)
    for x_dtype in (torch.float32, torch.bfloat16):
        for shape in ((7, 4, 32), (2, 5, 4, 32)):
            leading = shape[:-2]
            k, d = shape[-2], shape[-1]
            hc_dim = k * d
            mix_dim = (2 + k) * k

            h0 = torch.randn(shape, dtype=x_dtype)
            pre0 = torch.softmax(torch.randn((*leading, k), dtype=torch.float32), dim=-1)
            fn1 = torch.randn((mix_dim, hc_dim), dtype=torch.float32) * 0.05
            s1 = torch.tensor([0.2, 0.3, 0.4], dtype=torch.float32)
            b1 = torch.randn((mix_dim,), dtype=torch.float32) * 0.1
            fn2 = torch.randn((mix_dim, hc_dim), dtype=torch.float32) * 0.05
            s2 = torch.tensor([0.25, 0.35, 0.45], dtype=torch.float32)
            b2 = torch.randn((mix_dim,), dtype=torch.float32) * 0.1
            w_sub1 = torch.randn((d, d), dtype=torch.float32) * 0.1
            w_sub2 = torch.randn((d, d), dtype=torch.float32) * 0.1
            g_final = torch.randn(shape, dtype=x_dtype)

            # Reference: separate mhc_mixes + mhc_pre_collapse + mhc_post_expand
            h_ref = h0.clone().requires_grad_(True)
            pre_ref = pre0.clone().requires_grad_(True)
            fn1_r, s1_r, b1_r = fn1.clone().requires_grad_(True), s1.clone().requires_grad_(True), b1.clone().requires_grad_(True)
            fn2_r, s2_r, b2_r = fn2.clone().requires_grad_(True), s2.clone().requires_grad_(True), b2.clone().requires_grad_(True)

            ap_r, apo_r, ac_r = mhc_mixes(h_ref, fn1_r, s1_r, b1_r, sinkhorn_iters=6)
            x1_r = mhc_pre_collapse(h_ref, pre_ref)
            sub1_r = F.linear(x1_r.float(), w_sub1).to(x_dtype)
            h_mid_r = mhc_post_expand(sub1_r, h_ref, apo_r, ac_r)
            fp_r, fpo_r, fc_r = mhc_mixes(h_mid_r, fn2_r, s2_r, b2_r, sinkhorn_iters=6)
            x2_r = mhc_pre_collapse(h_mid_r, ap_r)
            sub2_r = F.linear(x2_r.float(), w_sub2).to(x_dtype)
            h_out_r = mhc_post_expand(sub2_r, h_mid_r, fpo_r, fc_r)
            loss_r = (h_out_r.float() * g_final.float()).sum() + (fp_r * 0.5).sum()
            loss_r.backward()

            # Candidate: mhc_sublayer_prepare + mhc_post_expand_with_next_x
            h_c = h0.clone().requires_grad_(True)
            pre_c = pre0.clone().requires_grad_(True)
            fn1_c, s1_c, b1_c = fn1.clone().requires_grad_(True), s1.clone().requires_grad_(True), b1.clone().requires_grad_(True)
            fn2_c, s2_c, b2_c = fn2.clone().requires_grad_(True), s2.clone().requires_grad_(True), b2.clone().requires_grad_(True)

            x1_c, h_res1, ap_c, apo_c, ac_c = mhc_sublayer_prepare(
                h_c, pre_c, fn1_c, s1_c, b1_c, sinkhorn_iters=6
            )
            sub1_c = F.linear(x1_c.float(), w_sub1).to(x_dtype)
            h_mid_c, precomp_x2 = mhc_post_expand_with_next_x(sub1_c, h_res1, apo_c, ac_c, ap_c)
            assert not precomp_x2.requires_grad
            assert torch.equal(precomp_x2, x2_r.detach())

            x2_c, h_res2, fp_c, fpo_c, fc_c = mhc_sublayer_prepare(
                h_mid_c, ap_c, fn2_c, s2_c, b2_c, sinkhorn_iters=6, precomputed_x_collapsed=precomp_x2
            )
            sub2_c = F.linear(x2_c.float(), w_sub2).to(x_dtype)
            h_out_c = mhc_post_expand(sub2_c, h_res2, fpo_c, fc_c)

            assert torch.equal(h_out_c, h_out_r)
            assert torch.equal(fp_c, fp_r)

            loss_c = (h_out_c.float() * g_final.float()).sum() + (fp_c * 0.5).sum()
            loss_c.backward()

            # FP32 has zero intermediate rounding diff; BF16 fused accumulates d_h_mid in FP32
            # before a single BF16 round (strictly more accurate than 2 separate BF16 rounds).
            rtol, atol = (1e-5, 1e-5) if x_dtype is torch.float32 else (2e-2, 1.5e-1)
            for name, got, ref in (
                ("dh", h_c.grad, h_ref.grad),
                ("dpre", pre_c.grad, pre_ref.grad),
                ("dfn1", fn1_c.grad, fn1_r.grad),
                ("ds1", s1_c.grad, s1_r.grad),
                ("db1", b1_c.grad, b1_r.grad),
                ("dfn2", fn2_c.grad, fn2_r.grad),
                ("ds2", s2_c.grad, s2_r.grad),
                ("db2", b2_c.grad, b2_r.grad),
            ):
                assert got is not None and ref is not None, f"missing grad for {name}"
                torch.testing.assert_close(
                    got.float(), ref.float(), rtol=rtol, atol=atol, msg=f"dtype={x_dtype} mismatch on {name}"
                )

    # M=0 empty batch and partial None grad safety.
    h_empty = torch.empty((0, 4, 32), dtype=torch.bfloat16, requires_grad=True)
    pre_empty = torch.empty((0, 4), dtype=torch.float32, requires_grad=True)
    fn_e = torch.randn((24, 128), dtype=torch.float32, requires_grad=True)
    s_e = torch.ones((3,), dtype=torch.float32, requires_grad=True)
    b_e = torch.zeros((24,), dtype=torch.float32, requires_grad=True)
    x_e, hr_e, np_e, po_e, cb_e = mhc_sublayer_prepare(h_empty, pre_empty, fn_e, s_e, b_e, sinkhorn_iters=4)
    assert x_e.shape == (0, 32) and hr_e.shape == (0, 4, 32)
    (x_e.float().sum() + hr_e.float().sum() + np_e.sum() + po_e.sum() + cb_e.sum()).backward()
    assert h_empty.grad is not None and h_empty.grad.shape == (0, 4, 32)

    # Caller-supplied grad_outputs must NEVER be mutated in-place.
    h_t = torch.randn((5, 4, 32), dtype=torch.bfloat16, requires_grad=True)
    pre_t = torch.full((5, 4), 0.25, dtype=torch.float32, requires_grad=True)
    ox, hr, np_t, po_t, cb_t = mhc_sublayer_prepare(h_t, pre_t, fn_e.detach(), s_e.detach(), b_e.detach(), sinkhorn_iters=4)
    g_hr = torch.randn_like(hr)
    g_hr_snap = g_hr.clone()
    torch.autograd.grad((ox, hr), (h_t, pre_t), grad_outputs=(torch.randn_like(ox), g_hr))
    assert torch.equal(g_hr, g_hr_snap)

    # Partial-freeze autograd safety on CPU:
    # (a) x frozen + pre_mix trainable; (b) x & pre_mix frozen + hc_fn trainable.
    h_frz = torch.randn((5, 4, 32), dtype=torch.float32, requires_grad=False)
    pre_tr = torch.full((5, 4), 0.25, dtype=torch.float32, requires_grad=True)
    fn_frz = torch.randn((24, 128), dtype=torch.float32, requires_grad=False) * 0.05
    s_frz = torch.tensor([0.2, 0.3, 0.4], dtype=torch.float32, requires_grad=False)
    b_frz = torch.zeros((24,), dtype=torch.float32, requires_grad=False)
    ox_a, hr_a, np_a, po_a, cb_a = mhc_sublayer_prepare(
        h_frz, pre_tr, fn_frz, s_frz, b_frz, sinkhorn_iters=4
    )
    (ox_a.sum() + hr_a.sum() + np_a.sum() + po_a.sum() + cb_a.sum()).backward()
    assert pre_tr.grad is not None and torch.isfinite(pre_tr.grad).all()
    torch.testing.assert_close(pre_tr.grad, h_frz.sum(dim=-1), rtol=1e-5, atol=1e-5)

    pre_frz = torch.full((5, 4), 0.25, dtype=torch.float32, requires_grad=False)
    fn_tr = (torch.randn((24, 128), dtype=torch.float32) * 0.05).requires_grad_(True)
    ox_b, hr_b, np_b, po_b, cb_b = mhc_sublayer_prepare(
        h_frz, pre_frz, fn_tr, s_frz, b_frz, sinkhorn_iters=4
    )
    (ox_b.sum() + hr_b.sum() + np_b.sum() + po_b.sum() + cb_b.sum()).backward()
    assert fn_tr.grad is not None and torch.isfinite(fn_tr.grad).all()
    fn_ref_tr = fn_tr.detach().clone().requires_grad_(True)
    np_r2, po_r2, cb_r2 = mhc_mixes(h_frz, fn_ref_tr, s_frz, b_frz, sinkhorn_iters=4)
    (np_r2.sum() + po_r2.sum() + cb_r2.sum()).backward()
    torch.testing.assert_close(fn_tr.grad, fn_ref_tr.grad, rtol=1e-5, atol=1e-5)


@pytest.mark.contract
def test_cpu_decoder_layer_zero_addbackward_fanout_on_h_and_grad_ckpt_parity(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Verify DeepseekV41DecoderLayer has ZERO AddBackward0 fanout on h and exact grad-ckpt parity."""
    _install_cpu_dsv41_attention_stubs(monkeypatch)
    torch.manual_seed(7)
    cfg = _tiny_dsv41_text_config(num_hidden_layers=3)
    layer = DeepseekV41DecoderLayer(cfg, layer_id=0).to(torch.bfloat16)
    with torch.no_grad():
        for name, p in layer.named_parameters():
            if name.startswith("hc_"):
                p.data = p.data.to(torch.float32)
                if name.endswith("_fn"):
                    torch.nn.init.normal_(p.data, std=0.02)
                elif name.endswith("_scale"):
                    p.data.fill_(0.05)
                else:
                    p.data.zero_()
            elif name.endswith("attn_sink") or name.endswith("gate.weight"):
                p.data = p.data.to(torch.float32)
    # Keep FFN on CPU-safe shared expert so full autograd runs without CUDA MoE kernels.
    monkeypatch.setattr(layer.ffn, "forward", lambda x, image_mask=None: layer.ffn.shared_experts(x))

    t_len = 6
    pos = torch.arange(t_len, dtype=torch.int64)
    cu_q = torch.tensor([0, t_len], dtype=torch.int32)
    h_in = torch.randn((t_len, 4, cfg.hidden_size), dtype=torch.bfloat16, requires_grad=True)
    pre_in = torch.full((t_len, 4), 0.25, dtype=torch.float32, requires_grad=True)

    # 1. Verify autograd graph around mHC residual stream has ZERO multi-consumer fanout on h!
    # Count incoming edges to every grad_fn node in the graph: h_in (AccumulateGrad) and h_mid
    # (Attn mhc_post_expand output) must each have EXACTLY ONE consumer (_MhcSublayerPrepareFnBackward).
    h_out, pre_out, *_ = layer(h_in, Fp32WeightCarrier(pre_in), pos, cu_q, t_len)
    prep_nodes = []
    edge_counts: dict[int, int] = {}
    stack = [h_out.grad_fn]
    seen_ids: set[int] = set()
    while stack:
        fn = stack.pop()
        if fn is None or id(fn) in seen_ids:
            continue
        seen_ids.add(id(fn))
        if type(fn).__name__ == "_MhcSublayerPrepareFnBackward":
            prep_nodes.append(fn)
        for nxt, _ in fn.next_functions:
            if nxt is not None:
                edge_counts[id(nxt)] = edge_counts.get(id(nxt), 0) + 1
                stack.append(nxt)
    assert len(prep_nodes) == 2, f"Expected 2 _MhcSublayerPrepareFnBackward nodes (Attn+FFN), got {len(prep_nodes)}"
    for prep in prep_nodes:
        # Slot 0 is the [T, 4, D] residual stream h input to each sublayer: must have fanout == 1!
        h_producer = prep.next_functions[0][0]
        assert h_producer is not None
        assert edge_counts[id(h_producer)] == 1, (
            f"Residual stream h fed into _MhcSublayerPrepareFnBackward had fanout={edge_counts[id(h_producer)]} > 1 "
            f"(producer={type(h_producer).__name__})"
        )
    slot0_names = {type(fn.next_functions[0][0]).__name__ for fn in prep_nodes if fn.next_functions[0][0] is not None}
    assert "AccumulateGrad" in slot0_names

    # 2. Verify forward + backward parity with gradient_checkpointing enabled vs disabled.
    g_h = torch.randn_like(h_out)
    g_p = torch.randn_like(pre_out)
    layer.zero_grad(set_to_none=True)
    ((h_out.float() * g_h.float()).sum() + (pre_out * g_p).sum()).backward()
    grad_no_ckpt_h = h_in.grad.detach().clone()
    grad_no_ckpt_pre = pre_in.grad.detach().clone()
    grad_no_ckpt_hc = layer.hc_attn_fn.grad.detach().clone()

    from torch.utils.checkpoint import checkpoint as _torch_ckpt

    layer._gradient_checkpointing_func = lambda fn, *a, **kw: _torch_ckpt(
        fn, *a, use_reentrant=False, **kw
    )
    layer.gradient_checkpointing = True
    layer.zero_grad(set_to_none=True)
    h_in2 = h_in.detach().clone().requires_grad_(True)
    pre_in2 = pre_in.detach().clone().requires_grad_(True)
    h_out2, pre_out2, *_ = layer(h_in2, Fp32WeightCarrier(pre_in2), pos, cu_q, t_len)
    assert torch.equal(h_out2, h_out.detach())
    assert torch.equal(pre_out2, pre_out.detach())
    ((h_out2.float() * g_h.float()).sum() + (pre_out2 * g_p).sum()).backward()
    torch.testing.assert_close(h_in2.grad.float(), grad_no_ckpt_h.float(), rtol=1e-4, atol=1e-4)
    torch.testing.assert_close(pre_in2.grad.float(), grad_no_ckpt_pre.float(), rtol=1e-4, atol=1e-4)
    torch.testing.assert_close(layer.hc_attn_fn.grad.float(), grad_no_ckpt_hc.float(), rtol=1e-4, atol=1e-4)


@pytest.mark.contract
def test_cpu_l2_5_win_topk_hoist_and_topk_all_cache_lifecycle(monkeypatch: pytest.MonkeyPatch) -> None:
    """Verify L2-5 hoists win_topk to 1 call across layers+ckpt and caches topk_all with weakref cleanup."""
    _install_cpu_dsv41_attention_stubs(monkeypatch)
    torch.manual_seed(11)
    # 5 layers: L0/L1 SWA, L2 KV+index source, L3/L4 consumers sharing L2's comp_global_topk.
    text_cfg = _tiny_dsv41_text_config(num_hidden_layers=5)
    full_cfg = DeepseekV41Config(text_config=text_cfg.to_dict(), vision_enabled=False)
    model = DeepseekV41Model(full_cfg)
    for lyr in model.layers:
        monkeypatch.setattr(lyr.ffn, "forward", lambda x, image_mask=None, _l=lyr: _l.ffn.shared_experts(x))
    model.train()

    win_calls = 0
    orig_win_fn = dsv41_mod.dsv41_build_window_topk_idxs

    def _spy_win(*args, **kwargs):
        nonlocal win_calls
        win_calls += 1
        return orig_win_fn(*args, **kwargs)

    cat_calls = 0
    orig_cat = torch.cat

    def _spy_cat(tensors, dim=0, *args, **kwargs):
        nonlocal cat_calls
        if (
            dim == -1
            and len(tensors) == 2
            and tensors[0].dtype is torch.int32
            and tensors[1].dtype is torch.int32
        ):
            cat_calls += 1
        return orig_cat(tensors, dim=dim, *args, **kwargs)

    monkeypatch.setattr(dsv41_mod, "dsv41_build_window_topk_idxs", _spy_win)
    monkeypatch.setattr(torch, "cat", _spy_cat)

    input_ids = torch.randint(0, text_cfg.vocab_size, (1, 10), dtype=torch.long)
    out_no_ckpt = model(input_ids=input_ids, return_dict=True).last_hidden_state
    # 5 layers -> ONLY 1 dsv41_build_window_topk_idxs call (hoisted in DeepseekV41Model.forward)!
    assert win_calls == 1, f"Expected 1 hoisted win_topk call across 5 layers, got {win_calls}"
    # 3 compressed layers (L2, L3, L4) sharing L2's topk -> ONLY 1 topk_all cat!
    assert cat_calls == 1, f"Expected 1 cached topk_all cat across L2/L3/L4, got {cat_calls}"

    # Verify with gradient checkpointing across Pass-1 + Pass-2: STILL 1 win_topk call and 1 topk_all cat!
    win_calls = 0
    cat_calls = 0
    model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
    out_ckpt = model(input_ids=input_ids, return_dict=True).last_hidden_state
    assert torch.equal(out_ckpt, out_no_ckpt)
    out_ckpt.float().square().mean().backward()
    assert win_calls == 1, f"Expected 1 win_topk call across Pass-1+Pass-2 ckpt, got {win_calls}"
    # L2 is the only index-source group so L4/L3/L2 in Pass-2 STILL hit L2's cached topk_all!
    assert cat_calls == 1, f"Expected 1 topk_all cat across Pass-1+Pass-2 single-group ckpt, got {cat_calls}"

    # Verify weakref.finalize clears _LAST_TOPK_ALL_BY_DEV when either comp_global_topk or win_topk is GC'd,
    # in-place .fill_() invalidates cached values via _version, and FakeTensorMode bypasses caching.
    dsv41_mod._LAST_TOPK_ALL_BY_DEV.clear()
    wt = torch.zeros((4, 8), dtype=torch.int32)
    ct = torch.full((4, 4), 10, dtype=torch.int32)
    ta1 = _get_or_build_dsv41_topk_all(wt, ct)
    ta2 = _get_or_build_dsv41_topk_all(wt, ct)
    assert ta1 is ta2
    assert torch.device("cpu") in dsv41_mod._LAST_TOPK_ALL_BY_DEV
    # In-place mutation of static buffer (CUDA Graph replay pattern) must invalidate cache!
    ct.fill_(99)
    ta3 = _get_or_build_dsv41_topk_all(wt, ct)
    assert ta3 is not ta1
    assert int(ta3[0, -1].item()) == 99
    wt.fill_(7)
    ta4 = _get_or_build_dsv41_topk_all(wt, ct)
    assert ta4 is not ta3
    assert int(ta4[0, 0].item()) == 7
    # FakeTensorMode must bypass caching and never pollute _LAST_TOPK_ALL_BY_DEV.
    from torch._subclasses.fake_tensor import FakeTensorMode

    dsv41_mod._LAST_TOPK_ALL_BY_DEV.clear()
    with FakeTensorMode():
        f_wt = torch.zeros((4, 8), dtype=torch.int32)
        f_ct = torch.ones((4, 4), dtype=torch.int32)
        f_ta = _get_or_build_dsv41_topk_all(f_wt, f_ct)
        assert f_ta.shape == (4, 12)
    assert not dsv41_mod._LAST_TOPK_ALL_BY_DEV
    # Cleanup when comp_global_topk dies:
    ta5 = _get_or_build_dsv41_topk_all(wt, ct)
    assert torch.device("cpu") in dsv41_mod._LAST_TOPK_ALL_BY_DEV
    del ta1, ta2, ta3, ta4, ta5, ct
    gc.collect()
    assert torch.device("cpu") not in dsv41_mod._LAST_TOPK_ALL_BY_DEV
    # Cleanup when win_topk dies:
    ct2 = torch.ones((4, 4), dtype=torch.int32)
    ta6 = _get_or_build_dsv41_topk_all(wt, ct2)
    assert torch.device("cpu") in dsv41_mod._LAST_TOPK_ALL_BY_DEV
    del ta6, wt
    gc.collect()
    assert torch.device("cpu") not in dsv41_mod._LAST_TOPK_ALL_BY_DEV


@pytest.mark.contract
def test_cpu_shared_swiglu_fwd_quant_and_bwd_exact_oracle() -> None:
    """Verify CPU fallback of dsv41_shared_clamped_swiglu_{quant_fwd,bwd} incl. extremes & non-contig."""
    torch.manual_seed(19)
    m, inter = 19, 256
    gate = torch.randn((m, inter), dtype=torch.bfloat16) * 5.0
    up = torch.randn((m, inter), dtype=torch.bfloat16) * 5.0
    # Inject deterministic extreme values: exact clamp boundary ±10.0, beyond clamp, 0.0, bfloat16.min.
    bf16_min = torch.finfo(torch.bfloat16).min
    gate[0, :6] = torch.tensor([10.0, 10.5, -10.0, 0.0, -0.0, bf16_min], dtype=torch.bfloat16)
    up[0, :6] = torch.tensor([10.0, -10.0, 12.0, -12.0, 0.0, 1.0], dtype=torch.bfloat16)

    for lim in (10.0, 0.0):
        q_emit, s_emit, act_emit = dsv41_shared_clamped_swiglu_quant_fwd(
            gate, up, swiglu_limit=lim, emit_bf16_act=True
        )
        q_no, s_no, act_no = dsv41_shared_clamped_swiglu_quant_fwd(
            gate, up, swiglu_limit=lim, emit_bf16_act=False
        )
        assert act_emit is not None and act_no is None
        assert torch.equal(q_emit.view(torch.uint8), q_no.view(torch.uint8))
        assert torch.equal(s_emit, s_no)
        assert s_emit.stride(0) == 1 and (s_emit.stride(1) % 4) == 0

        act_oracle = _independent_clamped_swiglu_fwd_f32(gate, up, lim)
        torch.testing.assert_close(act_emit.float(), act_oracle.float(), rtol=2e-2, atol=2e-2)
        assert torch.isfinite(act_emit).all()

        # Backward with non-contiguous grad_act.
        ga_base = torch.randn((inter, m), dtype=torch.bfloat16)
        ga_noncontig = ga_base.transpose(0, 1)
        assert not ga_noncontig.is_contiguous()
        dg, du = dsv41_shared_clamped_swiglu_bwd(ga_noncontig, gate, up, swiglu_limit=lim)
        dg_ref, du_ref = dsv41_mod._dsv41_clamped_swiglu_bwd_ref(ga_noncontig, gate, up, lim)
        assert torch.equal(dg, dg_ref)
        assert torch.equal(du, du_ref)
        assert torch.isfinite(dg).all() and torch.isfinite(du).all()

        # Compare against independent autograd oracle on interior (non-boundary) finite inputs.
        g_int = torch.randn((8, 128), dtype=torch.bfloat16) * 2.0
        u_int = torch.randn((8, 128), dtype=torch.bfloat16) * 2.0
        ga_int = torch.randn((8, 128), dtype=torch.bfloat16)
        dg_i, du_i = dsv41_shared_clamped_swiglu_bwd(ga_int, g_int, u_int, swiglu_limit=lim)
        dg_o, du_o = _independent_clamped_swiglu_bwd_f32(ga_int, g_int, u_int, lim)
        torch.testing.assert_close(dg_i.float(), dg_o.float(), rtol=1e-2, atol=1e-2)
        torch.testing.assert_close(du_i.float(), du_o.float(), rtol=1e-2, atol=1e-2)

    # Empty M=0 handling.
    g0 = torch.empty((0, 256), dtype=torch.bfloat16)
    u0 = torch.empty((0, 256), dtype=torch.bfloat16)
    q0, s0, a0 = dsv41_shared_clamped_swiglu_quant_fwd(g0, u0, swiglu_limit=10.0, emit_bf16_act=True)
    assert q0.shape == (0, 256) and s0.shape == (0, 1) and a0 is not None and a0.shape == (0, 256)
    dg0, du0 = dsv41_shared_clamped_swiglu_bwd(g0, g0, u0, swiglu_limit=10.0)
    assert dg0.shape == (0, 256) and du0.shape == (0, 256)


@pytest.mark.contract
def test_cpu_fused_qa_kv_fp8_eligibility_and_bwd_fallback(monkeypatch: pytest.MonkeyPatch) -> None:
    """Verify _can_fuse_qa_kv_fp8 guards and _Dsv41FusedQaKvFp8Fn backward fallback parity."""
    cfg = _tiny_dsv41_text_config(num_hidden_layers=2)
    cfg.hidden_size = 128
    cfg.q_lora_rank = 128
    cfg.head_dim = 128
    cfg.num_attention_heads = 2
    cfg.o_groups = 2
    cfg.o_lora_rank = 64
    attn = DeepseekV41Attention(cfg, layer_id=0)
    x_cpu = torch.randn((8, 128), dtype=torch.bfloat16)

    # CPU tensor must never trigger SM100 FP8 fusion.
    assert not attn._can_fuse_qa_kv_fp8(x_cpu)

    # Even with fp8_w8a8 flags and wo_b tp_tree_leaves=8, check hooks/bias/tp guards via mock SM100 tensor.
    attn._dsv41_fp8_w8a8 = True
    attn._dsv41_tp_tree_leaves = 8
    attn.wq_a._dsv41_fp8_w8a8 = True
    attn.wkv._dsv41_fp8_w8a8 = True

    class _FakeCudaTensor:
        is_cuda = True
        device = torch.device("cpu")

    monkeypatch.setattr(dsv41_mod, "is_sm100", lambda _dev: True)
    assert attn._can_fuse_qa_kv_fp8(_FakeCudaTensor())  # type: ignore[arg-type]

    # Forward and backward hooks on wq_a/wkv must disable fusion.
    h = attn.wq_a.register_forward_hook(lambda *_a: None)
    assert not attn._can_fuse_qa_kv_fp8(_FakeCudaTensor())  # type: ignore[arg-type]
    h.remove()
    hb = attn.wkv.register_full_backward_hook(lambda *_a: None)
    assert not attn._can_fuse_qa_kv_fp8(_FakeCudaTensor())  # type: ignore[arg-type]
    hb.remove()
    assert attn._can_fuse_qa_kv_fp8(_FakeCudaTensor())  # type: ignore[arg-type]

    # tp_tree_leaves > 1 on wkv must disable fusion.
    attn.wkv._dsv41_tp_tree_leaves = 2
    assert not attn._can_fuse_qa_kv_fp8(_FakeCudaTensor())  # type: ignore[arg-type]
    attn.wkv._dsv41_tp_tree_leaves = 1
    assert attn._can_fuse_qa_kv_fp8(_FakeCudaTensor())  # type: ignore[arg-type]

    # Verify _Dsv41FusedQaKvFp8Fn backward BF16 fallback directly against pure-PyTorch oracle.
    torch.manual_seed(23)
    x = torch.randn((9, 128), dtype=torch.bfloat16, requires_grad=True)
    wqa = torch.randn((128, 128), dtype=torch.bfloat16, requires_grad=True)
    wkv = torch.randn((128, 128), dtype=torch.bfloat16, requires_grad=True)
    d_qa = torch.randn((128, 9), dtype=torch.bfloat16).transpose(0, 1)  # non-contiguous
    d_kv = torch.randn((128, 9), dtype=torch.bfloat16).transpose(0, 1)  # non-contiguous

    class _StubCtx:
        fp8_bwd = False
        x_dtype = torch.bfloat16
        w_qa_dtype = torch.bfloat16
        w_kv_dtype = torch.bfloat16
        needs_input_grad = (True, True, True, False, False)
        saved_tensors = (x.detach(), wqa.detach(), wkv.detach())

    dx, dwqa, dwkv, _, _ = _Dsv41FusedQaKvFp8Fn.backward(_StubCtx(), d_qa, d_kv)
    qa_ref = F.linear(x.float(), wqa.float())
    kv_ref = F.linear(x.float(), wkv.float())
    dx_r, dwqa_r, dwkv_r = torch.autograd.grad(
        (qa_ref, kv_ref), (x, wqa, wkv), (d_qa.float(), d_kv.float())
    )
    # torch.addmm accumulates dx + d_kv @ w_kv in FP32 before single BF16 round (<= 1 BF16 ULP).
    torch.testing.assert_close(dx.float(), dx_r.float(), rtol=2e-2, atol=1e-1)
    torch.testing.assert_close(dwqa.float(), dwqa_r.float(), rtol=2e-2, atol=1e-1)
    torch.testing.assert_close(dwkv.float(), dwkv_r.float(), rtol=2e-2, atol=1e-1)

    # Partial None grad (only d_qa provided).
    dx_only, dwqa_only, dwkv_only, _, _ = _Dsv41FusedQaKvFp8Fn.backward(_StubCtx(), d_qa, None)
    assert dx_only is not None and dwqa_only is not None and dwkv_only is None


@pytest.mark.contract
def test_cpu_l2_mhc_post_bwd_warp_bump_and_hygiene() -> None:
    """Verify L2-1 post-expand backward single-warp zero-bar.sync, D-specialization, and _can_mutate_dh_inplace."""
    assert mhc_mod._MHC_POST_BWD_1D_BLOCK_D == 512
    bwd_src = inspect.getsource(mhc_mod._launch_post_expand_bwd)
    assert "BLOCK_D=_MHC_POST_BWD_1D_BLOCK_D" in bwd_src
    assert "num_warps=1" in bwd_src
    # Anti-regression: D must stay specialized (NOT in do_not_specialize) for LDG.128 vectorization!
    assert list(mhc_mod._mhc_bwd_dx_pre_accum_kernel.do_not_specialize) == ["M"]

    # Verify _can_mutate_dh_inplace accepts ONLY exclusively owned fresh chain grads and rejects all aliases.
    from torch.autograd.function import once_differentiable

    seen: list[bool] = []

    class _ProbeBwd(torch.autograd.Function):
        @staticmethod
        def forward(ctx, x):
            return x.view(x.shape)

        @staticmethod
        @once_differentiable
        def backward(ctx, g):
            seen.append(mhc_mod._can_mutate_dh_inplace(g, g.shape, g.dtype))
            return g

    class _FreshProducer(torch.autograd.Function):
        @staticmethod
        def forward(ctx, x):
            return x * 2.0

        @staticmethod
        @once_differentiable
        def backward(ctx, g):
            return torch.empty_like(g)

    # 1. Exclusive chain producer -> True.
    x1 = torch.randn((4, 4, 16), dtype=torch.bfloat16, requires_grad=True)
    _FreshProducer.apply(_ProbeBwd.apply(x1)).float().sum().backward()
    assert seen == [True]

    # 2. Caller-held external grad_outputs -> False.
    seen.clear()
    x2 = torch.randn((4, 4, 16), dtype=torch.bfloat16, requires_grad=True)
    y2 = _ProbeBwd.apply(x2)
    g_ext = torch.randn_like(y2)
    torch.autograd.grad(y2, x2, g_ext)
    assert seen == [False]

    # 3. register_hook holding a ref to grad -> False (no corruption of saved hook ref).
    seen.clear()
    saved_hook_refs: list[torch.Tensor] = []
    x3 = torch.randn((4, 4, 16), dtype=torch.bfloat16, requires_grad=True)
    y3 = _ProbeBwd.apply(x3)
    y3.register_hook(lambda g: (saved_hook_refs.append(g), g)[1])
    _FreshProducer.apply(y3).float().sum().backward()
    assert seen == [False] and len(saved_hook_refs) == 1

    # 4. FakeTensorMode / tensor subclass -> False (never mutate traced/fake tensors).
    from torch._subclasses.fake_tensor import FakeTensorMode

    with FakeTensorMode():
        f_g = torch.empty((4, 4, 16), dtype=torch.bfloat16)
        assert not mhc_mod._can_mutate_dh_inplace(f_g, f_g.shape, f_g.dtype)

    # 5. View / storage-aliased / requires_grad / non-contiguous / wrong dtype -> False.
    base = torch.randn((4, 4, 16), dtype=torch.bfloat16)
    view = base.view_as(base)
    noncontig = torch.randn((4, 16, 4), dtype=torch.bfloat16).transpose(1, 2)
    req_g = torch.randn((4, 4, 16), dtype=torch.bfloat16, requires_grad=True)
    assert not mhc_mod._can_mutate_dh_inplace(view, view.shape, view.dtype)
    assert not mhc_mod._can_mutate_dh_inplace(base, base.shape, base.dtype)  # aliased by `view`
    assert not mhc_mod._can_mutate_dh_inplace(noncontig, noncontig.shape, noncontig.dtype)
    assert not mhc_mod._can_mutate_dh_inplace(req_g, req_g.shape, req_g.dtype)
    assert not mhc_mod._can_mutate_dh_inplace(None, base.shape, base.dtype)


# ---------------------------------------------------------------------------
# SM100 GPU 0-ULP Qualification & Backward Parity Tests
# ---------------------------------------------------------------------------


@pytest.mark.gpu
@pytest.mark.sm100
@pytest.mark.parametrize("t_len", [1, 17, 2048, 2049, 4096])
def test_gpu_mhc_sublayer_prepare_and_post_expand_next_x_0ulp_and_bwd(t_len: int) -> None:
    """Verify 0-ULP forward + fused single-pass backward parity at authentic D=5120 on SM100."""
    device = _require_sm100()
    torch.manual_seed(100 + t_len)
    k, d = DSV41_HC_MULT, 5120
    hc_dim = k * d
    mix_dim = (2 + k) * k

    h0 = torch.randn((t_len, k, d), device=device, dtype=torch.bfloat16) * 0.5
    pre0 = torch.softmax(torch.randn((t_len, k), device=device, dtype=torch.float32), dim=-1)
    fn1 = torch.randn((mix_dim, hc_dim), device=device, dtype=torch.float32) * 0.02
    s1 = torch.tensor([0.2, 0.3, 0.4], device=device, dtype=torch.float32)
    b1 = torch.randn((mix_dim,), device=device, dtype=torch.float32) * 0.05
    fn2 = torch.randn((mix_dim, hc_dim), device=device, dtype=torch.float32) * 0.02
    s2 = torch.tensor([0.25, 0.35, 0.45], device=device, dtype=torch.float32)
    b2 = torch.randn((mix_dim,), device=device, dtype=torch.float32) * 0.05
    sub1_w = torch.randn((d,), device=device, dtype=torch.bfloat16) * 0.5
    sub2_w = torch.randn((d,), device=device, dtype=torch.bfloat16) * 0.5
    g_final = torch.randn((t_len, k, d), device=device, dtype=torch.bfloat16) * 0.5

    # Reference: separate mhc_mixes + mhc_pre_collapse + mhc_post_expand
    h_r = h0.clone().requires_grad_(True)
    pre_r = pre0.clone().requires_grad_(True)
    fn1_r, s1_r, b1_r = fn1.clone().requires_grad_(True), s1.clone().requires_grad_(True), b1.clone().requires_grad_(True)
    fn2_r, s2_r, b2_r = fn2.clone().requires_grad_(True), s2.clone().requires_grad_(True), b2.clone().requires_grad_(True)

    ap_r, apo_r, ac_r = mhc_mixes(h_r, fn1_r, s1_r, b1_r)
    x1_r = mhc_pre_collapse(h_r, pre_r)
    h_mid_r = mhc_post_expand((x1_r * sub1_w), h_r, apo_r, ac_r)
    fp_r, fpo_r, fc_r = mhc_mixes(h_mid_r, fn2_r, s2_r, b2_r)
    x2_r = mhc_pre_collapse(h_mid_r, ap_r)
    h_out_r = mhc_post_expand((x2_r * sub2_w), h_mid_r, fpo_r, fc_r)
    ((h_out_r.float() * g_final.float()).sum() + (fp_r * 0.25).sum()).backward()

    # Candidate: mhc_sublayer_prepare + mhc_post_expand_with_next_x
    h_c = h0.clone().requires_grad_(True)
    pre_c = pre0.clone().requires_grad_(True)
    fn1_c, s1_c, b1_c = fn1.clone().requires_grad_(True), s1.clone().requires_grad_(True), b1.clone().requires_grad_(True)
    fn2_c, s2_c, b2_c = fn2.clone().requires_grad_(True), s2.clone().requires_grad_(True), b2.clone().requires_grad_(True)

    x1_c, h_res1, ap_c, apo_c, ac_c = mhc_sublayer_prepare(h_c, pre_c, fn1_c, s1_c, b1_c)
    h_mid_c, precomp_x2 = mhc_post_expand_with_next_x((x1_c * sub1_w), h_res1, apo_c, ac_c, ap_c)
    x2_c, h_res2, fp_c, fpo_c, fc_c = mhc_sublayer_prepare(
        h_mid_c, ap_c, fn2_c, s2_c, b2_c, precomputed_x_collapsed=precomp_x2
    )
    h_out_c = mhc_post_expand((x2_c * sub2_w), h_res2, fpo_c, fc_c)

    # Strict 0-ULP forward identity!
    assert torch.equal(x1_c, x1_r)
    assert torch.equal(precomp_x2, x2_r.detach())
    assert torch.equal(x2_c, x2_r)
    assert torch.equal(h_mid_c, h_mid_r)
    assert torch.equal(h_out_c, h_out_r)
    assert torch.equal(fp_c, fp_r)

    ((h_out_c.float() * g_final.float()).sum() + (fp_c * 0.25).sum()).backward()

    for name, got, ref in (
        ("dh", h_c.grad, h_r.grad),
        ("dpre", pre_c.grad, pre_r.grad),
        ("dfn1", fn1_c.grad, fn1_r.grad),
        ("ds1", s1_c.grad, s1_r.grad),
        ("db1", b1_c.grad, b1_r.grad),
        ("dfn2", fn2_c.grad, fn2_r.grad),
        ("ds2", s2_c.grad, s2_r.grad),
        ("db2", b2_c.grad, b2_r.grad),
    ):
        assert got is not None and ref is not None
        assert torch.isfinite(got).all(), f"non-finite {name}"
        gf = got.float().reshape(-1)
        rf = ref.float().reshape(-1)
        if name in ("dfn2", "ds2", "db2"):
            torch.testing.assert_close(gf, rf, rtol=1e-4, atol=1e-4, msg=f"T={t_len} {name}")
        else:
            # Fused sublayer 2 accumulates d_h_mid in FP32 before a single BF16 round vs
            # unfused's 2 BF16 rounds (~1 BF16 ULP, rel_l2 ~0.003-0.01, cos > 0.9999).
            cos = float(F.cosine_similarity(gf.unsqueeze(0), rf.unsqueeze(0)).item())
            rel_l2 = float((gf - rf).norm().item() / (rf.norm().item() + 1e-12))
            assert cos >= 0.999 and rel_l2 <= 2.5e-2, (
                f"T={t_len} {name} mismatch: cos={cos:.6f}, rel_l2={rel_l2:.6f}"
            )


@pytest.mark.gpu
@pytest.mark.sm100
def test_gpu_mhc_sinkhorn_bwd_fused_and_external_grad_non_mutation() -> None:
    """Verify fused Sinkhorn backward vs independent FP32 VJP and external d_h_res non-mutation."""
    device = _require_sm100()
    torch.manual_seed(303)
    t_len, k, d = 131, 4, 256
    hc_dim, mix_dim = k * d, (2 + k) * k

    x = torch.randn((t_len, k, d), device=device, dtype=torch.bfloat16)
    fn = torch.randn((mix_dim, hc_dim), device=device, dtype=torch.float32) * 0.05
    s = torch.tensor([0.3, 0.4, 0.5], device=device, dtype=torch.float32)
    b = torch.randn((mix_dim,), device=device, dtype=torch.float32) * 0.1
    gp = torch.randn((t_len, k), device=device, dtype=torch.float32)
    gpo = torch.randn((t_len, k), device=device, dtype=torch.float32)
    gc_t = torch.randn((t_len, k, k), device=device, dtype=torch.float32)

    # Independent CPU FP32 oracle.
    x_cpu = x.detach().cpu().float().requires_grad_(True)
    fn_cpu = fn.detach().cpu().requires_grad_(True)
    s_cpu = s.detach().cpu().requires_grad_(True)
    b_cpu = b.detach().cpu().requires_grad_(True)
    pr_o, po_o, cb_o = mhc_mixes(x_cpu, fn_cpu, s_cpu, b_cpu)
    ((pr_o * gp.cpu()).sum() + (po_o * gpo.cpu()).sum() + (cb_o * gc_t.cpu()).sum()).backward()

    # GPU fused Sinkhorn backward.
    x_g = x.clone().requires_grad_(True)
    fn_g = fn.clone().requires_grad_(True)
    s_g = s.clone().requires_grad_(True)
    b_g = b.clone().requires_grad_(True)
    pr_g, po_g, cb_g = mhc_mixes(x_g, fn_g, s_g, b_g)
    ((pr_g * gp).sum() + (po_g * gpo).sum() + (cb_g * gc_t).sum()).backward()

    torch.testing.assert_close(x_g.grad.cpu().float(), x_cpu.grad, rtol=3e-2, atol=3e-2)
    torch.testing.assert_close(fn_g.grad.cpu().float(), fn_cpu.grad, rtol=2e-2, atol=2e-2)
    torch.testing.assert_close(s_g.grad.cpu().float(), s_cpu.grad, rtol=1e-3, atol=1e-3)
    torch.testing.assert_close(b_g.grad.cpu().float(), b_cpu.grad, rtol=1e-3, atol=1e-3)

    # External grad_outputs passed to torch.autograd.grad must NOT be mutated in-place on SM100.
    pre_g = torch.full((t_len, k), 0.25, device=device, dtype=torch.float32, requires_grad=True)
    x_g2 = x.clone().requires_grad_(True)
    ox, hr, np_g, po_g2, cb_g2 = mhc_sublayer_prepare(x_g2, pre_g, fn.detach(), s.detach(), b.detach())
    g_hr_ext = torch.randn_like(hr)
    g_hr_snap = g_hr_ext.clone()
    torch.autograd.grad(
        (ox, hr, np_g, po_g2, cb_g2),
        (x_g2, pre_g),
        grad_outputs=(torch.randn_like(ox), g_hr_ext, gp, gpo, gc_t),
    )
    assert torch.equal(g_hr_ext, g_hr_snap)


@pytest.mark.gpu
@pytest.mark.sm100
@pytest.mark.parametrize("m", [1, 17, 64, 256, 2049])
def test_gpu_shared_swiglu_quant_fwd_0ulp_and_bwd_parity(m: int) -> None:
    """Verify bit-exact 0-ULP FP8+scale parity vs fp8_shared_silu_mul_quant_packed_ue8m0 and bwd parity."""
    from invariant_kernel.kernels.common.fp8.shared_expert import (
        fp8_shared_silu_mul_quant_packed_ue8m0,
    )

    device = _require_sm100()
    torch.manual_seed(400 + m)
    inter = 1536
    gate = torch.randn((m, inter), device=device, dtype=torch.bfloat16) * 4.0
    up = torch.randn((m, inter), device=device, dtype=torch.bfloat16) * 4.0
    bf16_min = torch.finfo(torch.bfloat16).min
    gate[0, :6] = torch.tensor([10.0, 11.0, -10.0, 0.0, -0.0, bf16_min], device=device, dtype=torch.bfloat16)
    up[0, :6] = torch.tensor([10.0, -10.0, 15.0, -15.0, 0.0, 1.0], device=device, dtype=torch.bfloat16)

    q_ref, s_ref = fp8_shared_silu_mul_quant_packed_ue8m0(
        torch.cat((gate, up), dim=-1), swiglu_limit=10.0
    )
    q_emit, s_emit, act_emit = dsv41_shared_clamped_swiglu_quant_fwd(
        gate, up, swiglu_limit=10.0, emit_bf16_act=True
    )
    q_no, s_no, act_no = dsv41_shared_clamped_swiglu_quant_fwd(
        gate, up, swiglu_limit=10.0, emit_bf16_act=False
    )

    # Strict 0-ULP FP8 + packed UE8M0 scale identity!
    assert act_emit is not None and act_no is None
    assert torch.equal(q_emit.view(torch.uint8), q_ref.view(torch.uint8))
    assert torch.equal(s_emit, s_ref)
    assert torch.equal(q_no.view(torch.uint8), q_ref.view(torch.uint8))
    assert torch.equal(s_no, s_ref)
    assert torch.isfinite(act_emit).all()
    act_ref = dsv41_mod._dsv41_clamped_swiglu_fwd_ref(gate, up, 10.0)
    torch.testing.assert_close(act_emit.float(), act_ref.float(), rtol=2e-2, atol=2e-2)

    # Single-pass Triton backward (incl. genuinely non-contiguous grad_act even at m == 1) vs eager reference.
    ga = torch.randn((m, 2 * inter), device=device, dtype=torch.bfloat16)[:, ::2]
    assert not ga.is_contiguous()
    dg, du = dsv41_shared_clamped_swiglu_bwd(ga, gate, up, swiglu_limit=10.0)
    dg_ref, du_ref = dsv41_mod._dsv41_clamped_swiglu_bwd_ref(ga, gate, up, 10.0)
    assert torch.isfinite(dg).all() and torch.isfinite(du).all()
    torch.testing.assert_close(dg.float(), dg_ref.float(), rtol=2e-2, atol=2e-2)
    torch.testing.assert_close(du.float(), du_ref.float(), rtol=2e-2, atol=2e-2)


@pytest.mark.gpu
@pytest.mark.sm100
@pytest.mark.parametrize("m", [1, 17, 128, 2049])
def test_gpu_fused_qa_kv_fp8_0ulp_and_dx_accum_bwd(m: int) -> None:
    """Verify _Dsv41FusedQaKvFp8Fn 0-ULP forward and dx_accum backward vs separate SM100 FP8 linears."""
    from invariant_kernel.kernels.common.fp8.linear import sm100_fp8_linear_autograd

    device = _require_sm100()
    torch.manual_seed(500 + m)
    h, n_qa, n_kv = 5120, 1536, 512
    x0 = torch.randn((m, h), device=device, dtype=torch.bfloat16) * 0.25
    wqa0 = torch.randn((n_qa, h), device=device, dtype=torch.bfloat16) * 0.02
    wkv0 = torch.randn((n_kv, h), device=device, dtype=torch.bfloat16) * 0.02
    d_qa = torch.randn((n_qa, m), device=device, dtype=torch.bfloat16).transpose(0, 1)  # non-contiguous
    d_kv = torch.randn((n_kv, m), device=device, dtype=torch.bfloat16).transpose(0, 1)  # non-contiguous

    # Separate SM100 FP8 linears reference.
    x_r = x0.clone().requires_grad_(True)
    wqa_r = wqa0.clone().requires_grad_(True)
    wkv_r = wkv0.clone().requires_grad_(True)
    qa_r = sm100_fp8_linear_autograd(x_r, wqa_r, use_ue8m0=True, fp8_backward=True)
    kv_r = sm100_fp8_linear_autograd(x_r, wkv_r, use_ue8m0=True, fp8_backward=True)
    dx_r, dwqa_r, dwkv_r = torch.autograd.grad((qa_r, kv_r), (x_r, wqa_r, wkv_r), (d_qa, d_kv))

    # Fused _Dsv41FusedQaKvFp8Fn.
    x_c = x0.clone().requires_grad_(True)
    wqa_c = wqa0.clone().requires_grad_(True)
    wkv_c = wkv0.clone().requires_grad_(True)
    qa_c, kv_c = _Dsv41FusedQaKvFp8Fn.apply(x_c, wqa_c, wkv_c, True, True)

    # Strict 0-ULP forward identity!
    assert torch.equal(qa_c, qa_r)
    assert torch.equal(kv_c, kv_r)

    dx_c, dwqa_c, dwkv_c = torch.autograd.grad((qa_c, kv_c), (x_c, wqa_c, wkv_c), (d_qa, d_kv))
    torch.testing.assert_close(dx_c.float(), dx_r.float(), rtol=3e-2, atol=3e-2)
    torch.testing.assert_close(dwqa_c.float(), dwqa_r.float(), rtol=3e-2, atol=3e-2)
    torch.testing.assert_close(dwkv_c.float(), dwkv_r.float(), rtol=3e-2, atol=3e-2)
