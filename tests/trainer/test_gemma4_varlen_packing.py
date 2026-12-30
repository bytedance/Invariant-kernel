# Copyright (c) 2026 ByteDance Ltd. and/or its affiliates
# SPDX-License-Identifier: MIT

"""Gemma 4 native SM100 varlen sequence packing (`use_remove_padding=True`) verification.

Verifies:
1. Exact 0-ULP (`0` bit diffs) forward parity between packed `[1, T]` (`cu_seq_lens_q` /
   `cu_seq_lens_k` / `max_length_q` / `max_length_k`) and individual `B=1` sequences across
   both sliding (`window=1024, D=256`) and full (`D=512, R=512, k_eq_v=True`) layers with
   `sft_glue` + `fused_attention_glue` + `direct_rope` + `_FusedHead` + `grad_ckpt=True`
   on `+1` non-aligned lengths (`[65, 193, 129]`) and `> sliding_window=1024` (`[1025, 513]`).
2. Gate-2 backward parity (`cos >= 0.99999`) for `dx`, `dW`, and `d_router` between packed
   `[1, T]` and sum of individual `B=1` sequences.
3. Zero cross-sequence attention leakage: perturbing tokens in sequence 1 causes `0` bit diffs
   in sequence 0 forward outputs and `0` bit diffs in sequence 0 gradients.
4. Route verification: native single-launch `_InvariantFrontierVarlenAttention` executes without
   falling back to `_segmented_frontier_attention`, and dense `[B, S]` compatibility is preserved.
"""

from __future__ import annotations

import pytest
import torch

from _shared.numerics import cos_sim as _cos_sim
from _shared.numerics import diff_bits as _diff_bits
from _shared.refs import segment_slices as _segment_slices


def _is_sm100_gemma4_ready() -> bool:
    if not torch.cuda.is_available() or torch.cuda.get_device_capability() not in ((10, 0), (10, 3)):
        return False
    try:
        import transformers.models.gemma4.modeling_gemma4  # noqa: F401
        return True
    except ImportError:
        return False


_sm100_gemma4_only = pytest.mark.skipif(
    not _is_sm100_gemma4_ready(),
    reason="SM100 (B200) GPU and Gemma 4 transformers support required",
)


@pytest.fixture(autouse=True)
def isolate_gemma4_process_routes(monkeypatch):
    try:
        from transformers.models.gemma4 import modeling_gemma4
    except ImportError:
        yield
        return

    from invariant_kernel.integrations.transformers.gemma4 import (
        cute_swa_backward,
        direct_rope,
        fused_swa,
        invariant_rope,
    )

    monkeypatch.setattr(direct_rope, "_DIRECT_ROPE_SELECTED", False)
    original_apply = invariant_rope._ORIGINAL_APPLY_ROTARY or modeling_gemma4.apply_rotary_pos_emb
    monkeypatch.setattr(invariant_rope, "_ORIGINAL_APPLY_ROTARY", original_apply)
    monkeypatch.setattr(modeling_gemma4, "apply_rotary_pos_emb", original_apply)
    monkeypatch.setattr(
        fused_swa.invariant_attention,
        "_load_shared_attention_api",
        fused_swa._original_shared_attention_api,
    )
    monkeypatch.setattr(
        cute_swa_backward.invariant_attention._InvariantFrontierAttention,
        "forward",
        staticmethod(cute_swa_backward._original_forward),
    )
    monkeypatch.setattr(
        cute_swa_backward.invariant_attention._InvariantFrontierAttention,
        "backward",
        staticmethod(cute_swa_backward._original_backward),
    )
    yield


def _build_two_layer_gemma4_model(device: torch.device, seed: int = 202604):
    from transformers.models.gemma4.configuration_gemma4 import (
        Gemma4Config,
        Gemma4TextConfig,
        Gemma4VisionConfig,
    )

    from invariant_kernel.integrations.transformers.gemma4.attention import (
        apply_gemma4_attention_backend,
        prepare_gemma4_attention_backend,
    )
    from invariant_kernel.integrations.transformers.gemma4.cute_swa_backward import (
        install_gemma4_cute_swa_backward,
    )
    from invariant_kernel.integrations.transformers.gemma4.invariant_rope import (
        _restore_text_rotary_fp32_buffers,
    )
    from invariant_kernel.integrations.transformers.gemma4.modeling import (
        Gemma4ForConditionalGenerationWithSparseSFTLoss,
        prepare_gemma4_model_for_training,
    )
    from invariant_kernel.integrations.transformers.gemma4.stable_router_install import (
        install_gemma4_stable_router_gradients,
    )

    torch.manual_seed(seed)
    prepare_gemma4_attention_backend("triton_gqa")

    text_cfg = Gemma4TextConfig(
        vocab_size=262144,
        hidden_size=2816,
        intermediate_size=2112,
        num_hidden_layers=30,
        num_attention_heads=16,
        num_key_value_heads=8,
        num_global_key_value_heads=2,
        head_dim=256,
        global_head_dim=512,
        enable_moe_block=True,
        num_experts=128,
        top_k_experts=8,
        moe_intermediate_size=704,
        sliding_window=1024,
        hidden_size_per_layer_input=0,
        num_kv_shared_layers=0,
        attention_k_eq_v=True,
        attention_bias=False,
        use_double_wide_mlp=False,
        hidden_activation="gelu_pytorch_tanh",
        final_logit_softcapping=30.0,
        use_bidirectional_attention="vision",
        rope_parameters={
            "full_attention": {
                "partial_rotary_factor": 0.25,
                "rope_theta": 1000000.0,
                "rope_type": "proportional",
            },
            "sliding_attention": {
                "rope_theta": 10000.0,
                "rope_type": "default",
            },
        },
        layer_types=["full_attention" if (i + 1) % 6 == 0 else "sliding_attention" for i in range(30)],
    )
    vision_cfg = Gemma4VisionConfig(
        hidden_size=1152,
        intermediate_size=4304,
        num_hidden_layers=1,
        num_attention_heads=16,
        num_key_value_heads=16,
        head_dim=72,
    )
    cfg = Gemma4Config(text_config=text_cfg, vision_config=vision_cfg)

    with torch.device("meta"):
        model = Gemma4ForConditionalGenerationWithSparseSFTLoss(cfg)
    model.model.vision_tower = torch.nn.Module()
    model.model.embed_vision = torch.nn.Module()
    apply_gemma4_attention_backend(model, "triton_gqa")
    prepare_gemma4_model_for_training(model, enable_training_optimizations=True)

    # Keep 1 sliding_attention layer (idx 0) + 1 full_attention layer (idx 5, k_eq_v=True).
    import copy

    lm = model.model.language_model
    lm.rotary_emb.config = copy.deepcopy(lm.config)
    lm.layers = torch.nn.ModuleList([lm.layers[0], lm.layers[5]])
    for idx, layer in enumerate(lm.layers):
        if hasattr(layer, "self_attn") and hasattr(layer.self_attn, "layer_idx"):
            layer.self_attn.layer_idx = idx
    for target_cfg in (model.config.text_config, lm.config):
        target_cfg.num_hidden_layers = 2
        target_cfg.layer_types = ["sliding_attention", "full_attention"]

    model.to_empty(device=device)
    model.to(dtype=torch.bfloat16)
    model.tie_weights()
    model.set_dummy_vision(enabled=False)
    with torch.no_grad():
        for name, p in model.named_parameters():
            if not torch.is_floating_point(p):
                continue
            if p.ndim == 0 or name.endswith(".layer_scalar"):
                p.fill_(0.5)
            elif "post_" in name and "norm" in name:
                p.uniform_(0.15, 0.25)
            elif "norm" in name or name.endswith(".scale") or name.endswith(".per_expert_scale"):
                p.uniform_(0.8, 1.2)
            else:
                fan_in = max(int(p.shape[-1]), 1)
                p.normal_(0.0, (1.0 / fan_in) ** 0.5)
        for name, buf in model.named_buffers():
            if name.endswith(".layer_scalar"):
                buf.fill_(0.5)
        for submod in model.modules():
            root_size = getattr(submod, "_gemma4_root_size_bf16", None)
            if isinstance(root_size, torch.Tensor):
                submod.register_buffer(
                    "_gemma4_root_size_bf16",
                    torch.tensor(float(submod.scalar_root_size), dtype=torch.float32, device=device).to(
                        torch.bfloat16
                    ),
                    persistent=False,
                )
    _restore_text_rotary_fp32_buffers(lm.rotary_emb)
    install_gemma4_stable_router_gradients(model)
    install_gemma4_cute_swa_backward(model)
    model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
    model.train()
    return model


@pytest.mark.contract
@pytest.mark.trainer
def test_cpu_varlen_metadata_extraction_and_layout_conversion() -> None:
    """CPU contract for varlen metadata plumbing in Gemma 4 invariant attention."""
    from invariant_kernel.integrations.transformers.gemma4.invariant_attention import (
        _extract_varlen_metadata,
        _varlen_meta_from_layout,
    )

    q_b1 = torch.empty((1, 16, 387, 256), dtype=torch.bfloat16)
    cu = torch.tensor([0, 65, 258, 387], dtype=torch.int32)
    meta = _extract_varlen_metadata(
        q_b1,
        {
            "cu_seq_lens_q": cu,
            "cu_seq_lens_k": cu,
            "max_length_q": 193,
            "max_length_k": 193,
        },
    )
    assert meta is not None
    cu_q, cu_k, max_q, max_k = meta
    assert torch.equal(cu_q, cu) and torch.equal(cu_k, cu)
    assert max_q == 193 and max_k == 193

    # Precomputed layout conversion for VeRL position_ids-only packed B=1 batches
    packed_layout = (((0, 65), (65, 258), (258, 387)),)
    lmeta = _varlen_meta_from_layout(packed_layout, 387, torch.device("cpu"))
    assert lmeta is not None
    assert torch.equal(lmeta[0], cu) and lmeta[1] == 193

    # Right-padded layouts or multi-row dense layouts must not trigger varlen extraction
    padded_layout = (((0, 65), (65, 193)),)
    assert _varlen_meta_from_layout(padded_layout, 387, torch.device("cpu")) is None
    assert _varlen_meta_from_layout((((0, 65),), ((0, 65),)), 65, torch.device("cpu")) is None

    q_b2 = torch.empty((2, 16, 65, 256), dtype=torch.bfloat16)
    with pytest.raises(RuntimeError, match="batch=1"):
        _extract_varlen_metadata(q_b2, {"cu_seq_lens_q": cu, "cu_seq_lens_k": cu})


def _make_scoring_request(
    indices: torch.Tensor,
    labels: torch.Tensor,
    device: torch.device,
    *,
    chunk_size: int = 1024,
):
    from invariant_kernel.integrations.transformers._chunked_output_base import (
        ScoringRequestBase,
        fp32_bits,
    )

    temps = fp32_bits(torch.ones((int(indices.numel()),), dtype=torch.float32, device=device))
    return ScoringRequestBase(
        indices=indices,
        labels=labels,
        temperatures=temps,
        calculate_entropy=False,
        chunk_size=chunk_size,
    )


@pytest.mark.full
@pytest.mark.gpu
@pytest.mark.sm100
@pytest.mark.trainer
@pytest.mark.stack
@pytest.mark.gate1
@pytest.mark.gate2
@_sm100_gemma4_only
@pytest.mark.parametrize(
    "lengths",
    [
        [65, 193, 129],  # Multi-seq +1 non-aligned lengths
        [1025, 513],     # > sliding_window=1024 with +1 non-aligned lengths
    ],
)
def test_gemma4_varlen_packed_vs_unpacked_0ulp_bwd_and_isolation(monkeypatch, lengths):
    """Verify 0-ULP packed forward, Gate-2 backward (dx/dW/d_router), and zero leakage."""
    from invariant_kernel.integrations.transformers.gemma4 import invariant_attention

    device = torch.device("cuda")
    model = _build_two_layer_gemma4_model(device, seed=4410 + sum(lengths))
    lm = model.model.language_model

    # Verify fused attention glue, k_eq_v, sft_glue, and _FusedHead are all installed.
    assert getattr(lm.layers[0].self_attn, "_gemma4_fused_attention_glue_installed", False)
    assert getattr(lm.layers[1].self_attn, "_gemma4_fused_attention_glue_installed", False)
    assert lm.layers[1].self_attn.v_proj is None  # k_eq_v on full_attention layer
    assert getattr(model, "_gemma4_fused_head_installed", False)

    # Guard against silent fallback to the legacy per-segment Python loop.
    def _forbid_segmented(*args, **kwargs):
        raise AssertionError("Unexpected fallback to _segmented_frontier_attention in varlen mode")

    monkeypatch.setattr(invariant_attention, "_segmented_frontier_attention", _forbid_segmented)

    varlen_calls = []
    orig_varlen_apply = invariant_attention._InvariantFrontierVarlenAttention.apply

    def _spy_varlen_apply(*args):
        varlen_calls.append(int(args[7]))  # sliding_window
        return orig_varlen_apply(*args)

    monkeypatch.setattr(
        invariant_attention._InvariantFrontierVarlenAttention,
        "apply",
        staticmethod(_spy_varlen_apply),
    )

    torch.manual_seed(7700 + sum(lengths))
    total = sum(lengths)
    max_len = max(lengths)
    seg_slices = _segment_slices(lengths)

    seq_embeds = [
        torch.randn(1, L, 2816, device=device, dtype=torch.bfloat16)
        for L in lengths
    ]
    seq_pos = [torch.arange(L, device=device, dtype=torch.long).unsqueeze(0) for L in lengths]
    seq_labels = [torch.randint(16, 200000, (L,), device=device, dtype=torch.long) for L in lengths]

    cu_vals = [0]
    for L in lengths:
        cu_vals.append(cu_vals[-1] + L)
    cu = torch.tensor(cu_vals, device=device, dtype=torch.int32)

    packed_embeds = torch.cat(seq_embeds, dim=1)
    packed_pos = torch.cat(seq_pos, dim=1)
    packed_labels = torch.cat(seq_labels, dim=0)
    req_packed = _make_scoring_request(
        torch.arange(total, device=device, dtype=torch.long),
        packed_labels,
        device,
    )

    # 1. Forward 0-ULP parity (last_hidden_state AND _FusedHead log_probs)
    varlen_calls.clear()
    with torch.no_grad():
        hid_packed = model.model(
            inputs_embeds=packed_embeds,
            position_ids=packed_pos,
            cu_seq_lens_q=cu,
            cu_seq_lens_k=cu,
            max_length_q=max_len,
            max_length_k=max_len,
            use_cache=False,
        ).last_hidden_state
        scores_packed = model(
            inputs_embeds=packed_embeds,
            position_ids=packed_pos,
            cu_seq_lens_q=cu,
            cu_seq_lens_k=cu,
            max_length_q=max_len,
            max_length_k=max_len,
            use_cache=False,
            _gemma4_scoring=req_packed,
        )["gemma4_scores"]["log_probs"]

        # Both sliding (1024) and full (0) layers hit single-launch SM100 varlen twice (hid + scores).
        assert varlen_calls == [1024, 0, 1024, 0], varlen_calls
        assert float(hid_packed.float().norm().item()) > 0.0
        assert float(scores_packed.float().abs().max().item()) > 0.0

        for i, (L, sl) in enumerate(zip(lengths, seg_slices, strict=True)):
            hid_i = model.model(
                inputs_embeds=seq_embeds[i],
                position_ids=seq_pos[i],
                use_cache=False,
            ).last_hidden_state
            assert _diff_bits(hid_packed[0, sl], hid_i[0]) == 0, (
                f"last_hidden_state mismatch on seq {i} (L={L})"
            )
            req_i = _make_scoring_request(
                torch.arange(L, device=device, dtype=torch.long),
                seq_labels[i],
                device,
            )
            scores_i = model(
                inputs_embeds=seq_embeds[i],
                position_ids=seq_pos[i],
                use_cache=False,
                _gemma4_scoring=req_i,
            )["gemma4_scores"]["log_probs"]
            assert _diff_bits(scores_packed[sl], scores_i) == 0, (
                f"_FusedHead log_probs mismatch on seq {i} (L={L})"
            )

    # 2. Zero cross-sequence leakage (forward AND backward) when seq 1 is heavily perturbed.
    perturbed_embeds = packed_embeds.clone()
    perturbed_embeds[0, seg_slices[1]] = torch.randn_like(perturbed_embeds[0, seg_slices[1]]) * 5.0
    with torch.no_grad():
        hid_pert = model.model(
            inputs_embeds=perturbed_embeds,
            position_ids=packed_pos,
            cu_seq_lens_q=cu,
            cu_seq_lens_k=cu,
            max_length_q=max_len,
            max_length_k=max_len,
            use_cache=False,
        ).last_hidden_state
        assert _diff_bits(hid_packed[0, seg_slices[0]], hid_pert[0, seg_slices[0]]) == 0, (
            "Cross-sequence forward hidden-state leakage detected!"
        )

    # Loss solely on seq 0 -> dx on seq 0 is bit-identical regardless of seq 1 perturbation,
    # and dx on seq 1 is identically 0.0!
    def _seq0_loss_dx(embeds_in: torch.Tensor) -> torch.Tensor:
        model.zero_grad(set_to_none=True)
        x = embeds_in.detach().clone().requires_grad_(True)
        out = model(
            inputs_embeds=x,
            position_ids=packed_pos,
            cu_seq_lens_q=cu,
            cu_seq_lens_k=cu,
            max_length_q=max_len,
            max_length_k=max_len,
            use_cache=False,
            _gemma4_scoring=_make_scoring_request(
                torch.arange(lengths[0], device=device, dtype=torch.long),
                seq_labels[0],
                device,
            ),
        )["gemma4_scores"]["log_probs"]
        (-out.sum()).backward()
        assert x.grad is not None
        return x.grad.detach().clone()

    dx_orig_s0 = _seq0_loss_dx(packed_embeds)
    dx_pert_s0 = _seq0_loss_dx(perturbed_embeds)
    assert _diff_bits(dx_orig_s0[0, seg_slices[0]], dx_pert_s0[0, seg_slices[0]]) == 0, (
        "Cross-sequence backward dx leakage into seq 0 detected!"
    )
    assert float(dx_orig_s0[0, seg_slices[1]].abs().max().item()) == 0.0, (
        "Non-zero backward grad leaked onto seq 1 from seq 0 loss!"
    )

    # 3. Gate-2 backward parity (cos >= 0.99999) for dx, dW, and d_router:
    #    packed [1, T] vs sum of individual B=1 sequences (with grad_ckpt=True!).
    #    Use chunk_size=64 when total < 1024 so cuBLAS K=262144 lm_head backward uses a consistent
    #    split-K tile across packed vs single-sequence M; keep chunk_size=1024 for long sequences.
    bwd_chunk_size = 1024 if total >= 1024 else 64
    req_packed_bwd = _make_scoring_request(
        torch.arange(total, device=device, dtype=torch.long),
        packed_labels,
        device,
        chunk_size=bwd_chunk_size,
    )
    model.zero_grad(set_to_none=True)
    x_pk = packed_embeds.detach().clone().requires_grad_(True)
    loss_pk = -model(
        inputs_embeds=x_pk,
        position_ids=packed_pos,
        cu_seq_lens_q=cu,
        cu_seq_lens_k=cu,
        max_length_q=max_len,
        max_length_k=max_len,
        use_cache=False,
        _gemma4_scoring=req_packed_bwd,
    )["gemma4_scores"]["log_probs"].sum()
    loss_pk.backward()
    dx_pk = x_pk.grad.detach().clone()
    dw_pk = {
        name: p.grad.detach().clone()
        for name, p in model.named_parameters()
        if p.grad is not None
    }

    # Accumulate individual B=1 parameter gradients in FP32 to avoid repeated BF16 rounding noise.
    dx_ref_parts = []
    dw_ref: dict[str, torch.Tensor] = {}
    for i, L in enumerate(lengths):
        model.zero_grad(set_to_none=True)
        x_i = seq_embeds[i].detach().clone().requires_grad_(True)
        req_i = _make_scoring_request(
            torch.arange(L, device=device, dtype=torch.long),
            seq_labels[i],
            device,
            chunk_size=bwd_chunk_size,
        )
        loss_i = -model(
            inputs_embeds=x_i,
            position_ids=seq_pos[i],
            use_cache=False,
            _gemma4_scoring=req_i,
        )["gemma4_scores"]["log_probs"].sum()
        loss_i.backward()
        dx_ref_parts.append(x_i.grad.detach().clone())
        for name, p in model.named_parameters():
            if p.grad is not None:
                g_f32 = p.grad.detach().float()
                if name in dw_ref:
                    dw_ref[name] = dw_ref[name] + g_f32
                else:
                    dw_ref[name] = g_f32
    dx_ref = torch.cat(dx_ref_parts, dim=1)

    # Verify dx cosine >= 0.99999 per sequence and overall (non-trivial grads)
    assert float(dx_pk.float().norm().item()) > 0.0
    assert _cos_sim(dx_pk, dx_ref) >= 0.99999, f"overall dx cos={_cos_sim(dx_pk, dx_ref)}"
    for i, sl in enumerate(seg_slices):
        c_dx = _cos_sim(dx_pk[0, sl], dx_ref[0, sl])
        assert c_dx >= 0.99999, f"seq {i} dx cos={c_dx}"

    # Verify dW and d_router cosine >= 0.99999 across all active parameters
    checked_router = 0
    checked_attn = 0
    checked_experts = 0
    for name, g_ref in dw_ref.items():
        if float(g_ref.float().norm().item()) == 0.0:
            continue
        assert name in dw_pk, f"missing grad for {name}"
        c = _cos_sim(dw_pk[name], g_ref)
        assert c >= 0.99999, f"param {name} grad cos={c} < 0.99999"
        if ".router." in name:
            checked_router += 1
        if ".self_attn." in name:
            checked_attn += 1
        if ".experts." in name:
            checked_experts += 1
    assert checked_router >= 4, f"expected router grads checked, got {checked_router}"
    assert checked_attn >= 8, f"expected attention grads checked, got {checked_attn}"
    assert checked_experts >= 2, f"expected MoE expert grads checked, got {checked_experts}"


@pytest.mark.full
@pytest.mark.gpu
@pytest.mark.sm100
@pytest.mark.trainer
@pytest.mark.stack
@pytest.mark.gate1
@pytest.mark.gate2
@_sm100_gemma4_only
def test_gemma4_dense_bs_backward_compatibility():
    """Verify dense [B, S] inputs remain 0-ULP forward and Gate-2 backward compatible."""
    device = torch.device("cuda")
    model = _build_two_layer_gemma4_model(device, seed=4499)
    torch.manual_seed(7799)

    bsz, seq_len = 2, 129
    x_dense = torch.randn(bsz, seq_len, 2816, device=device, dtype=torch.bfloat16)
    pos_dense = torch.arange(seq_len, device=device, dtype=torch.long).unsqueeze(0).expand(bsz, -1)
    labels_dense = torch.randint(16, 200000, (bsz * seq_len,), device=device, dtype=torch.long)

    with torch.no_grad():
        hid_dense = model.model(
            inputs_embeds=x_dense,
            position_ids=pos_dense,
            use_cache=False,
        ).last_hidden_state
        for r in range(bsz):
            hid_r = model.model(
                inputs_embeds=x_dense[r : r + 1],
                position_ids=pos_dense[r : r + 1],
                use_cache=False,
            ).last_hidden_state
            assert _diff_bits(hid_dense[r], hid_r[0]) == 0

    model.zero_grad(set_to_none=True)
    x_d = x_dense.detach().clone().requires_grad_(True)
    req_d = _make_scoring_request(
        torch.arange(bsz * seq_len, device=device, dtype=torch.long),
        labels_dense,
        device,
        chunk_size=64,
    )
    loss_d = -model(
        inputs_embeds=x_d,
        position_ids=pos_dense,
        use_cache=False,
        _gemma4_scoring=req_d,
    )["gemma4_scores"]["log_probs"].sum()
    loss_d.backward()
    dx_d = x_d.grad.detach().clone()

    model.zero_grad(set_to_none=True)
    dx_refs = []
    for r in range(bsz):
        x_r = x_dense[r : r + 1].detach().clone().requires_grad_(True)
        req_r = _make_scoring_request(
            torch.arange(seq_len, device=device, dtype=torch.long),
            labels_dense[r * seq_len : (r + 1) * seq_len],
            device,
            chunk_size=64,
        )
        loss_r = -model(
            inputs_embeds=x_r,
            position_ids=pos_dense[r : r + 1],
            use_cache=False,
            _gemma4_scoring=req_r,
        )["gemma4_scores"]["log_probs"].sum()
        loss_r.backward()
        dx_refs.append(x_r.grad.detach().clone())
    assert _cos_sim(dx_d, torch.cat(dx_refs, dim=0)) >= 0.99999
