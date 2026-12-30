# Copyright (c) 2026 ByteDance Ltd. and/or its affiliates
# SPDX-License-Identifier: MIT

"""CPU unit tests for Qwen3.5 sequence packing row metadata and boundary checks."""
from __future__ import annotations

import pytest
import torch
from torch.utils.checkpoint import checkpoint

from invariant_kernel.integrations.transformers._packed_row_metadata import (
    packed_lengths_from_position_ids,
)
from invariant_kernel.integrations.transformers.qwen3_5.modeling import _right_padded_lengths
from invariant_kernel.integrations.transformers.qwen3_5.row_metadata import (
    current_rows,
    install_row_metadata,
    prepare_rows,
    rows_for_layer,
)


def test_packed_row_metadata_derives_cu_seqlens_and_roundtrips_zero_copy():
    pos = torch.tensor([[0, 1, 2, 0, 1, 0, 1, 2, 3]])
    rows = prepare_rows(None, 1, 9, "cpu", validator=_right_padded_lengths, position_ids=pos)
    assert rows.packed is True
    assert rows.batch == 1
    assert rows.num_sequences == 3
    assert rows.lengths == [3, 2, 4]
    assert rows.valid_tokens == 9
    assert rows.cu_seqlens.dtype == torch.int32
    assert rows.cu_seqlens.tolist() == [0, 3, 5, 9]

    x = torch.arange(18.0).reshape(1, 9, 2).requires_grad_()
    packed = rows.pack(x)
    assert packed.shape == (9, 2)
    assert packed.data_ptr() == x.data_ptr()
    rows.validate_mask(None, _right_padded_lengths)
    restored = rows.scatter(packed)
    assert restored.shape == (1, 9, 2)
    assert torch.equal(restored, x)
    (restored * 2.0).sum().backward()
    assert torch.equal(x.grad, torch.full_like(x, 2.0))


def test_packed_row_metadata_accepts_4axis_multimodal_mrope_positions():
    # Axis 0 strictly tracks text coordinate resets; image axes 1..3 may repeat.
    axis0 = torch.tensor([[0, 1, 2, 3, 0, 1, 2]])
    img_t = torch.tensor([[0, 1, 1, 1, 0, 1, 1]])
    img_h = torch.tensor([[0, 0, 0, 1, 0, 0, 1]])
    img_w = torch.tensor([[0, 0, 1, 0, 0, 2, 2]])
    pos_4d = torch.stack([axis0, img_t, img_h, img_w], dim=0)

    assert packed_lengths_from_position_ids(pos_4d, 7) == [4, 3]
    rows = prepare_rows(
        None, 1, 7, "cpu", validator=_right_padded_lengths, position_ids=pos_4d
    )
    assert rows.lengths == [4, 3]
    assert rows.cu_seqlens.tolist() == [0, 4, 7]


@pytest.mark.parametrize(
    "bad_pos,match",
    [
        (torch.tensor([[1, 2, 3]]), "start at position 0"),
        (torch.tensor([[0, 1, 3]]), "invalid packed position jumps"),
        (torch.tensor([[0, 1, 2, 1, 2]]), "invalid packed position jumps"),
        (torch.tensor([[0, 1], [0, 1]]), "mismatched packed position_ids shape"),
    ],
)
def test_packed_position_validation_rejects_malformed_sequences(bad_pos, match):
    with pytest.raises(RuntimeError, match=match):
        prepare_rows(
            None,
            1,
            bad_pos.shape[-1],
            "cpu",
            validator=_right_padded_lengths,
            position_ids=bad_pos,
        )


def test_install_row_metadata_supports_packed_and_dense_under_checkpoint():
    seen: list[tuple[bool, int, tuple[int, ...], list[int]]] = []

    class Layer(torch.nn.Module):
        def forward(self, hidden_states, attention_mask=None, **kwargs):
            rows = rows_for_layer(
                hidden_states, attention_mask, kwargs, validator=_right_padded_lengths
            )
            seen.append(
                (rows.packed, rows.batch, tuple(rows.lengths), rows.cu_seqlens.tolist())
            )
            assert current_rows() is rows
            return rows.scatter(rows.pack(hidden_states).sin())

    class Text(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.layers = torch.nn.ModuleList([Layer()])

        def forward(
            self,
            input_ids=None,
            attention_mask=None,
            position_ids=None,
            past_key_values=None,
            inputs_embeds=None,
            **kwargs,
        ):
            return checkpoint(
                self.layers[0],
                inputs_embeds,
                attention_mask=attention_mask,
                use_reentrant=False,
                **kwargs,
            )

    text = Text()
    install_row_metadata(text, validator=_right_padded_lengths)

    # First call: packed [1, 5] with two sequences [2, 3].
    x_packed = torch.randn(1, 5, 4, requires_grad=True)
    y_packed = text(
        inputs_embeds=x_packed,
        attention_mask=None,
        position_ids=torch.tensor([[0, 1, 0, 1, 2]]),
    )
    # Second call: dense right-padded [2, 3] with lengths [2, 1].
    x_dense = torch.randn(2, 3, 4, requires_grad=True)
    text(
        inputs_embeds=x_dense,
        attention_mask=torch.tensor([[1, 1, 0], [1, 0, 0]]),
        position_ids=torch.tensor([[0, 1, 0], [0, 0, 0]]),
    )
    # Backward on first packed invocation replays its own [2, 3] metadata!
    y_packed.sum().backward()
    assert seen == [
        (True, 1, (2, 3), [0, 2, 5]),
        (False, 2, (2, 1), [0, 2, 3]),
        (True, 1, (2, 3), [0, 2, 5]),
    ]

    # Packed batch must reject an unexpected non-None layer attention mask.
    rows = prepare_rows(
        None,
        1,
        5,
        "cpu",
        validator=_right_padded_lengths,
        position_ids=torch.tensor([[0, 1, 0, 1, 2]]),
    )
    with pytest.raises(RuntimeError, match="validated packed rows"):
        rows.validate_mask(torch.ones(1, 5), _right_padded_lengths)


def test_packed_output_policy_accepts_use_remove_padding(monkeypatch):
    import sys
    import types
    from types import SimpleNamespace

    from invariant_kernel.integrations.verl.qwen3_5.patches.output_policy import (
        _patch_verl_qwen35_output_policy,
    )
    from invariant_kernel.integrations.verl.rollout_sampling import as_fp32

    verl_mod = types.ModuleType("verl")
    utils_mod = types.ModuleType("verl.utils")
    tu_mod = types.ModuleType("verl.utils.tensordict_utils")
    tu_mod.get_non_tensor_data = lambda mb, key, default=None: mb.get(key, default)

    workers_mod = types.ModuleType("verl.workers")
    engine_mod = types.ModuleType("verl.workers.engine")
    fsdp_mod = types.ModuleType("verl.workers.engine.fsdp")
    ti_mod = types.ModuleType("verl.workers.engine.fsdp.transformer_impl")
    rollout_mod = types.ModuleType("verl.workers.rollout")
    rutils_mod = types.ModuleType("verl.workers.rollout.utils")
    rutils_mod.get_vision_placeholder_token_ids = lambda proc: [proc.image_token_id, proc.video_token_id]

    class FakeEngine:
        @staticmethod
        def prepare_model_inputs(self, micro_batch):
            jagged = micro_batch["input_ids"]
            vals = jagged.values()
            return (
                {"input_ids": vals.unsqueeze(0), "attention_mask": None},
                {
                    "input_ids_rmpad_rolled": vals,
                    "temperature": torch.tensor([0.7, 1.0]),
                },
            )

        @staticmethod
        def prepare_model_outputs(self, output, output_args, micro_batch, logits_processor_func):
            return output

    ti_mod.FSDPEngineWithLMHead = FakeEngine
    for name, mod in (
        ("verl", verl_mod),
        ("verl.utils", utils_mod),
        ("verl.utils.tensordict_utils", tu_mod),
        ("verl.workers", workers_mod),
        ("verl.workers.engine", engine_mod),
        ("verl.workers.engine.fsdp", fsdp_mod),
        ("verl.workers.engine.fsdp.transformer_impl", ti_mod),
        ("verl.workers.rollout", rollout_mod),
        ("verl.workers.rollout.utils", rutils_mod),
    ):
        monkeypatch.setitem(sys.modules, name, mod)

    _patch_verl_qwen35_output_policy()

    class Tokenizer:
        def __len__(self):
            return 248077

    engine = SimpleNamespace(
        model_config=SimpleNamespace(
            hf_config=SimpleNamespace(model_type="qwen3_5_moe"),
            tokenizer=Tokenizer(),
            processor=SimpleNamespace(image_token_id=248056, video_token_id=248057),
        ),
        use_ulysses_sp=False,
    )
    seqs = [torch.tensor([10, 11]), torch.tensor([12, 13, 14])]
    micro = {
        "input_ids": torch.nested.nested_tensor(seqs, layout=torch.jagged),
        "use_remove_padding": True,
        "calculate_entropy": True,
        "calculate_sum_pi_squared": False,
    }
    model_inputs, output_args = FakeEngine.prepare_model_inputs(engine, micro)
    req = model_inputs["_qwen35_scoring"]
    assert req.indices.tolist() == [0, 1, 2, 3, 4]
    temps = as_fp32(req.temperatures, "temperatures")
    torch.testing.assert_close(temps, torch.tensor([0.7, 0.7, 1.0, 1.0, 1.0]))

    scores_out = FakeEngine.prepare_model_outputs(
        engine,
        {"qwen35_scores": {"log_probs": torch.tensor([-1.0, -2.0, -3.0, -4.0, -5.0])}},
        output_args,
        micro,
        None,
    )
    assert scores_out["log_probs"].offsets().tolist() == [0, 2, 5]


def test_packed_row_metadata_supports_right_padded_tail_and_inference_cache():
    from invariant_kernel.kernels.gdn.chunk_synced import _seq_cache_key

    # Lengths [4, 2, 3] = 9 valid tokens, followed by 5 pad tokens (total 14).
    pos_2d = torch.tensor([[0, 1, 2, 3, 0, 1, 0, 1, 2, 0, 0, 0, 0, 0]])
    mask = torch.tensor([[1] * 9 + [0] * 5])
    rows = prepare_rows(
        mask,
        1,
        14,
        "cpu",
        validator=_right_padded_lengths,
        position_ids=pos_2d,
    )
    assert rows.packed is True
    assert rows.batch == 1
    assert rows.lengths == [4, 2, 3]
    assert rows.valid_tokens == 9
    assert rows.tokens == 14
    assert rows.cu_seqlens.tolist() == [0, 4, 6, 9]
    assert rows.indices.tolist() == list(range(9))

    x = torch.arange(28.0).reshape(1, 14, 2).requires_grad_()
    packed = rows.pack(x)
    assert packed.shape == (9, 2)
    restored = rows.scatter(packed)
    assert torch.equal(restored[:, :9], x[:, :9])
    assert torch.equal(restored[:, 9:], torch.zeros(1, 5, 2))
    restored.sum().backward()
    assert torch.equal(x.grad[:, :9], torch.ones(1, 9, 2))
    assert torch.equal(x.grad[:, 9:], torch.zeros(1, 5, 2))

    # Layer mask validation: cached identical mask passes, tail/all-ones/mutated fail appropriately.
    rows.validate_mask(mask, _right_padded_lengths)
    assert len(rows.masks) == 1
    with pytest.raises(RuntimeError, match="validated packed rows"):
        rows.validate_mask(None, _right_padded_lengths)
    mutated = mask.clone()
    mutated[0, 8] = 0
    with pytest.raises(RuntimeError, match="validated packed rows"):
        rows.validate_mask(mutated, _right_padded_lengths)

    # All-ones initial mask allows HF-stripped None at decoder layers.
    full_mask = torch.ones(1, 9)
    full_pos = pos_2d[:, :9]
    full_rows = prepare_rows(
        full_mask, 1, 9, "cpu", validator=_right_padded_lengths, position_ids=full_pos
    )
    assert full_rows.lengths == [4, 2, 3]
    full_rows.validate_mask(None, _right_padded_lengths)
    with pytest.raises(RuntimeError, match="validated packed rows"):
        full_rows.validate_mask(torch.tensor([[1] * 8 + [0]]), _right_padded_lengths)

    # 4-axis MRoPE + right-padded tail.
    axis0 = torch.tensor([[0, 1, 2, 0, 1, 0, 0]])
    other = torch.zeros(3, 1, 7, dtype=torch.long)
    pos_4d = torch.cat([axis0.unsqueeze(0), other], dim=0)
    rows_4d = prepare_rows(
        torch.tensor([[1, 1, 1, 1, 1, 0, 0]]),
        1,
        7,
        "cpu",
        validator=_right_padded_lengths,
        position_ids=pos_4d,
    )
    assert rows_4d.lengths == [3, 2]
    assert rows_4d.cu_seqlens.tolist() == [0, 3, 5]

    # Hole in mask or left padding must still fail closed even with packed positions.
    with pytest.raises(RuntimeError, match="holes|left padding"):
        prepare_rows(
            torch.tensor([[1, 1, 0, 1, 1]]),
            1,
            5,
            "cpu",
            validator=_right_padded_lengths,
            position_ids=torch.tensor([[0, 1, 0, 0, 1]]),
        )

    # Zero-valid-token mask matches dense all-zero convention.
    zero_rows = prepare_rows(
        torch.zeros(1, 4),
        1,
        4,
        "cpu",
        validator=_right_padded_lengths,
        position_ids=torch.zeros(1, 4, dtype=torch.long),
    )
    assert zero_rows.lengths == [0]
    assert zero_rows.valid_tokens == 0
    assert zero_rows.cu_seqlens.tolist() == [0, 0]

    # Non-zero-start single sequence with mask falls back to dense/unpacked handling.
    offset_rows = prepare_rows(
        torch.tensor([[1, 1, 1, 0]]),
        1,
        4,
        "cpu",
        validator=_right_padded_lengths,
        position_ids=torch.tensor([[5, 6, 7, 0]]),
    )
    assert offset_rows.packed is False
    assert offset_rows.lengths == [3]

    # Inference-mode cu_seqlens must not crash _seq_cache_key on ._version access.
    with torch.inference_mode():
        cu_inf = torch.tensor([0, 3, 5], dtype=torch.int32)
        assert _seq_cache_key(cu_inf, 64) is None


# ---------------------------------------------------------------------------
# SM100 / B200 GPU 0-ULP end-to-end Sequence Packing verification
# ---------------------------------------------------------------------------


def _has_sm100_cuda() -> bool:
    return torch.cuda.is_available() and torch.cuda.get_device_capability(0) in ((10, 0), (10, 3))


_sm100_only = pytest.mark.skipif(
    not _has_sm100_cuda(),
    reason="Qwen3.5 sequence packing GPU verification requires SM100/B200 CUDA",
)


from _shared.numerics import diff_bits as _diff_bits
from _shared.numerics import cos_sim as _cos_sim
from _shared.numerics import rel_l2 as _rel_l2
from _shared.refs import segment_slices as _segment_slices

@pytest.mark.gpu
@pytest.mark.sm100
@pytest.mark.gate1
@pytest.mark.gate2
@_sm100_only
def test_qwen35_operators_packed_zero_ulp_and_gradient_isolation(monkeypatch):
    from invariant_kernel.integrations.transformers.qwen3_5.modeling import (
        _CompleteMoE,
        _GatedNorm,
        _RaggedGatedAttention,
        _SharedLinear,
        _TextRope,
        _ZeroCenteredNorm,
    )
    from invariant_kernel.integrations.transformers.qwen3_5.chunked_output import (
        ScoringRequest,
        _head_linear,
        score_hidden_rows,
    )
    from invariant_kernel.integrations.transformers.qwen3_5.native_backward import (
        gdn_native_conv_fla_backward,
    )
    from invariant_kernel.integrations.verl.rollout_sampling import fp32_bits
    from invariant_kernel.kernels.gdn.ops import gdn_native_chunk_synced
    from invariant_kernel.kernels.qwen35.moe_cute import qwen35_require_cute_api

    monkeypatch.setenv("BATCH_INVARIANT_QWEN35_FLA_SOURCE", os.path.expanduser("~/.cache/invariant_kernel/fla-source"))
    qwen35_require_cute_api()

    device = torch.device("cuda")
    torch.manual_seed(2026)
    lengths = [37, 128, 523]
    total = sum(lengths)
    seg_slices = _segment_slices(lengths)
    cu = torch.tensor([0, 37, 165, 688], dtype=torch.int32, device=device)

    # 1. TextRoPE forward & VJP (2D origin-0 per segment).
    q_rope = torch.randn(total, 16, 256, device=device, dtype=torch.bfloat16)
    k_rope = torch.randn(total, 2, 256, device=device, dtype=torch.bfloat16)
    inv_freq = 1.0 / (10000.0 ** (torch.arange(0, 64, 2, device=device, dtype=torch.float32) / 64.0))
    pos_segs = [torch.arange(L, device=device, dtype=torch.float32) for L in lengths]
    pos_packed = torch.cat(pos_segs)
    angles_packed = torch.outer(pos_packed, inv_freq)
    emb_packed = torch.cat([angles_packed, angles_packed], dim=-1)
    cos_packed = emb_packed.cos().to(torch.bfloat16)
    sin_packed = emb_packed.sin().to(torch.bfloat16)

    q_p = q_rope.clone().requires_grad_(True)
    k_p = k_rope.clone().requires_grad_(True)
    qo_p, ko_p = _TextRope.apply(q_p, k_p, cos_packed, sin_packed)
    dqo = torch.randn_like(qo_p)
    dko = torch.randn_like(ko_p)
    dq_p, dk_p = torch.autograd.grad((qo_p, ko_p), (q_p, k_p), (dqo, dko))

    for sl, pos_s in zip(seg_slices, pos_segs, strict=True):
        ang_s = torch.outer(pos_s, inv_freq)
        emb_s = torch.cat([ang_s, ang_s], dim=-1)
        qs = q_rope[sl].clone().requires_grad_(True)
        ks = k_rope[sl].clone().requires_grad_(True)
        qos, kos = _TextRope.apply(qs, ks, emb_s.cos().to(torch.bfloat16), emb_s.sin().to(torch.bfloat16))
        assert _diff_bits(qo_p[sl], qos) == 0
        assert _diff_bits(ko_p[sl], kos) == 0
        dqs, dks = torch.autograd.grad((qos, kos), (qs, ks), (dqo[sl], dko[sl]))
        assert _diff_bits(dq_p[sl], dqs) == 0
        assert _diff_bits(dk_p[sl], dks) == 0

    # 2. Full Attention (FA4 R=512 virtual split) forward diff_bits==0 across [37, 128, 523] and [523, 37, 128].
    q_a = torch.randn(total, 16, 256, device=device, dtype=torch.bfloat16) * 0.5
    k_a = torch.randn(total, 2, 256, device=device, dtype=torch.bfloat16) * 0.5
    v_a = torch.randn(total, 2, 256, device=device, dtype=torch.bfloat16) * 0.5
    g_a = torch.randn(total, 16, 256, device=device, dtype=torch.bfloat16) * 0.5
    dao = torch.randn_like(q_a)

    q_ap, k_ap, v_ap, g_ap = (t.clone().requires_grad_(True) for t in (q_a, k_a, v_a, g_a))
    out_ap = _RaggedGatedAttention.apply(q_ap, k_ap, v_ap, g_ap, cu, tuple(lengths))
    grads_ap = torch.autograd.grad(out_ap, (q_ap, k_ap, v_ap, g_ap), dao)

    unpacked_a_outs = []
    unpacked_a_grads = []
    for L, sl in zip(lengths, seg_slices, strict=True):
        cu_s = torch.tensor([0, L], dtype=torch.int32, device=device)
        qs, ks, vs, gs = (t[sl].clone().requires_grad_(True) for t in (q_a, k_a, v_a, g_a))
        os_ = _RaggedGatedAttention.apply(qs, ks, vs, gs, cu_s, (L,))
        assert _diff_bits(out_ap[sl], os_) == 0
        unpacked_a_outs.append(os_.detach())
        unpacked_a_grads.append(torch.autograd.grad(os_, (qs, ks, vs, gs), dao[sl]))

    # Permuted order [523, 37, 128] still matches unpacked 0-ULP!
    perm = [2, 0, 1]
    perm_lengths = [lengths[i] for i in perm]
    cu_perm = torch.tensor([0, 523, 560, 688], dtype=torch.int32, device=device)
    with torch.inference_mode():
        out_perm = _RaggedGatedAttention.apply(
            torch.cat([q_a[seg_slices[i]] for i in perm]),
            torch.cat([k_a[seg_slices[i]] for i in perm]),
            torch.cat([v_a[seg_slices[i]] for i in perm]),
            torch.cat([g_a[seg_slices[i]] for i in perm]),
            cu_perm,
            tuple(perm_lengths),
        )
    for out_sl, orig_idx in zip(_segment_slices(perm_lengths), perm, strict=True):
        assert _diff_bits(out_perm[out_sl], unpacked_a_outs[orig_idx]) == 0

    # Attention backward non-bleeding (perturb seq2 tokens/grad_out) and Gate 2 accuracy vs unpacked.
    q_p2, k_p2, v_p2, g_p2, dao_p2 = (t.clone() for t in (q_a, k_a, v_a, g_a, dao))
    for t in (q_p2, k_p2, v_p2, g_p2, dao_p2):
        t[seg_slices[1]] = t[seg_slices[1]] + 1.5
    q_p2, k_p2, v_p2, g_p2 = (t.requires_grad_(True) for t in (q_p2, k_p2, v_p2, g_p2))
    out_p2 = _RaggedGatedAttention.apply(q_p2, k_p2, v_p2, g_p2, cu, tuple(lengths))
    assert _diff_bits(out_p2[seg_slices[0]], out_ap.detach()[seg_slices[0]]) == 0
    assert _diff_bits(out_p2[seg_slices[2]], out_ap.detach()[seg_slices[2]]) == 0
    grads_p2 = torch.autograd.grad(out_p2, (q_p2, k_p2, v_p2, g_p2), dao_p2)
    for name, gp, gu, gp2 in zip(("dq", "dk", "dv", "dg"), grads_ap, unpacked_a_grads[0], grads_p2, strict=True):
        # Seq1 must not bleed from seq2 perturbation and must match unpacked Gate 2 closely.
        assert torch.allclose(gp[seg_slices[0]], gp2[seg_slices[0]], atol=1e-2, rtol=1e-2), name
        assert _cos_sim(gp[seg_slices[0]], gp2[seg_slices[0]]) > 0.99999, name
        assert _cos_sim(gp[seg_slices[0]], gu) > 0.9999, name

    # 3. GDN conv + chunk_synced + gated_norm: inference_mode + forward diff_bits==0 + backward isolation.
    qkv_in = torch.randn(total, 8192, device=device, dtype=torch.bfloat16) * 0.2
    conv_w = torch.randn(8192, 4, device=device, dtype=torch.bfloat16) * 0.2
    conv_b = torch.randn(8192, device=device, dtype=torch.bfloat16) * 0.05
    a_in = torch.randn(total, 32, device=device, dtype=torch.bfloat16) * 0.2
    b_in = torch.randn(total, 32, device=device, dtype=torch.bfloat16) * 0.2
    z_in = torch.randn(total, 32, 128, device=device, dtype=torch.bfloat16) * 0.2
    A_log = torch.empty(32, device=device, dtype=torch.float32).uniform_(-3.0, -0.5)
    dt_bias = torch.randn(32, device=device, dtype=torch.bfloat16) * 0.05
    norm_w = torch.randn(128, device=device, dtype=torch.bfloat16) * 0.2 + 1.0
    dgo = torch.randn(total, 32, 128, device=device, dtype=torch.bfloat16) * 0.5

    def _run_gdn_block(qkv, conv_weight, conv_bias, a, b, z, alog, dtb, nw, cu_arg):
        mixed = gdn_native_conv_fla_backward(
            qkv, conv_weight, conv_bias, cu_seqlens=cu_arg, activation="silu"
        )
        qg, kg, vg = torch.split(mixed, (2048, 2048, 4096), dim=-1)
        core = gdn_native_chunk_synced(
            qg.contiguous().view(1, -1, 16, 128),
            kg.contiguous().view(1, -1, 16, 128),
            vg.contiguous().view(1, -1, 32, 128),
            a,
            b,
            alog,
            dtb,
            cu_seqlens=cu_arg,
        )
        return _GatedNorm.apply(core.view(-1, 32, 128), z, nw, 1e-6)

    with torch.inference_mode():
        cu_inf = torch.tensor([0, 37, 165, 688], dtype=torch.int32, device=device)
        out_gdn_inf = _run_gdn_block(qkv_in, conv_w, conv_b, a_in, b_in, z_in, A_log, dt_bias, norm_w, cu_inf)
        for L, sl in zip(lengths, seg_slices, strict=True):
            cu_s_inf = torch.tensor([0, L], dtype=torch.int32, device=device)
            out_s_inf = _run_gdn_block(
                qkv_in[sl], conv_w, conv_b, a_in[sl], b_in[sl], z_in[sl], A_log, dt_bias, norm_w, cu_s_inf
            )
            assert _diff_bits(out_gdn_inf[sl], out_s_inf) == 0

    gdn_leaves_p = [t.clone().requires_grad_(True) for t in (qkv_in, a_in, b_in, z_in, conv_w, conv_b, A_log, dt_bias, norm_w)]
    out_gdn_p = _run_gdn_block(
        gdn_leaves_p[0], gdn_leaves_p[4], gdn_leaves_p[5],
        gdn_leaves_p[1], gdn_leaves_p[2], gdn_leaves_p[3],
        gdn_leaves_p[6], gdn_leaves_p[7], gdn_leaves_p[8],
        cu,
    )
    gdn_grads_p = torch.autograd.grad(out_gdn_p, gdn_leaves_p, dgo)

    # Perturb seq2 inputs + grad_output and check seq1 input grads do not bleed.
    qkv_p2, a_p2, b_p2, z_p2, dgo_p2 = (t.clone() for t in (qkv_in, a_in, b_in, z_in, dgo))
    for t in (qkv_p2, a_p2, b_p2, z_p2, dgo_p2):
        t[seg_slices[1]] = t[seg_slices[1]] + 0.75
    gdn_leaves_p2 = [
        t.requires_grad_(True) for t in (qkv_p2, a_p2, b_p2, z_p2, conv_w.clone(), conv_b.clone(), A_log.clone(), dt_bias.clone(), norm_w.clone())
    ]
    out_gdn_p2 = _run_gdn_block(
        gdn_leaves_p2[0], gdn_leaves_p2[4], gdn_leaves_p2[5],
        gdn_leaves_p2[1], gdn_leaves_p2[2], gdn_leaves_p2[3],
        gdn_leaves_p2[6], gdn_leaves_p2[7], gdn_leaves_p2[8],
        cu,
    )
    assert _diff_bits(out_gdn_p2[seg_slices[0]], out_gdn_p.detach()[seg_slices[0]]) == 0
    assert _diff_bits(out_gdn_p2[seg_slices[2]], out_gdn_p.detach()[seg_slices[2]]) == 0
    gdn_grads_p2 = torch.autograd.grad(out_gdn_p2, gdn_leaves_p2[:4], dgo_p2)
    for name, g1, g2 in zip(("dqkv", "da", "db", "dz"), gdn_grads_p[:4], gdn_grads_p2, strict=True):
        assert torch.allclose(g1[seg_slices[0]], g2[seg_slices[0]], atol=1e-2, rtol=1e-2), name
        assert _cos_sim(g1[seg_slices[0]], g2[seg_slices[0]]) > 0.99999, name
        assert torch.allclose(g1[seg_slices[2]], g2[seg_slices[2]], atol=1e-2, rtol=1e-2), name

    # Compare packed GDN grads against sum of independent B=1 runs.
    unpacked_param_accum = [torch.zeros_like(t) for t in (conv_w, conv_b, A_log, dt_bias, norm_w)]
    for L, sl in zip(lengths, seg_slices, strict=True):
        cu_s = torch.tensor([0, L], dtype=torch.int32, device=device)
        leaves_s = [
            qkv_in[sl].clone().requires_grad_(True),
            a_in[sl].clone().requires_grad_(True),
            b_in[sl].clone().requires_grad_(True),
            z_in[sl].clone().requires_grad_(True),
            conv_w.clone().requires_grad_(True),
            conv_b.clone().requires_grad_(True),
            A_log.clone().requires_grad_(True),
            dt_bias.clone().requires_grad_(True),
            norm_w.clone().requires_grad_(True),
        ]
        out_s = _run_gdn_block(
            leaves_s[0], leaves_s[4], leaves_s[5],
            leaves_s[1], leaves_s[2], leaves_s[3],
            leaves_s[6], leaves_s[7], leaves_s[8],
            cu_s,
        )
        assert _diff_bits(out_gdn_p.detach()[sl], out_s.detach()) == 0
        gs = torch.autograd.grad(out_s, leaves_s, dgo[sl])
        for name, gp, gsu in zip(("dqkv", "da", "db", "dz"), gdn_grads_p[:4], gs[:4], strict=True):
            assert _cos_sim(gp[sl], gsu) > 0.9999, name
        for i in range(5):
            unpacked_param_accum[i] = unpacked_param_accum[i] + gs[4 + i]
    for name, gp, gu in zip(("dconv_w", "dconv_b", "dA_log", "ddt_bias", "dnorm_w"), gdn_grads_p[4:], unpacked_param_accum, strict=True):
        assert _cos_sim(gp, gu) > 0.9999, name

    # 4. MoE + ZeroCenteredNorm + SharedLinear forward diff_bits==0 and non-bleeding.
    x_lin = torch.randn(total, 2048, device=device, dtype=torch.bfloat16) * 0.2
    w_lin = torch.randn(4096, 2048, device=device, dtype=torch.bfloat16) * 0.02
    x_lp = x_lin.clone().requires_grad_(True)
    w_lp = w_lin.clone().requires_grad_(True)
    out_lp = _SharedLinear.apply(x_lp, w_lp)
    d_lp_lin = torch.randn_like(out_lp)
    dx_lp, dw_lp = torch.autograd.grad(out_lp, (x_lp, w_lp), d_lp_lin)
    dw_lu_acc = torch.zeros_like(w_lp)
    for sl in seg_slices:
        xs = x_lin[sl].clone().requires_grad_(True)
        ws = w_lin.clone().requires_grad_(True)
        outs = _SharedLinear.apply(xs, ws)
        assert _diff_bits(out_lp[sl], outs) == 0
        dxs, dws = torch.autograd.grad(outs, (xs, ws), d_lp_lin[sl])
        assert torch.allclose(dx_lp[sl], dxs, atol=1e-2, rtol=1e-2)
        assert _cos_sim(dx_lp[sl], dxs) > 0.99999
        dw_lu_acc = dw_lu_acc + dws
    assert _cos_sim(dw_lp, dw_lu_acc) > 0.99999

    x_moe = torch.randn(total, 2048, device=device, dtype=torch.bfloat16) * 0.2
    rms_w = torch.randn(2048, device=device, dtype=torch.bfloat16) * 0.1
    rw = torch.randn(256, 2048, device=device, dtype=torch.bfloat16) * 0.05
    egu = torch.randn(256, 1024, 2048, device=device, dtype=torch.bfloat16) * 0.02
    ed = torch.randn(256, 2048, 512, device=device, dtype=torch.bfloat16) * 0.02
    sg = torch.randn(512, 2048, device=device, dtype=torch.bfloat16) * 0.02
    su = torch.randn(512, 2048, device=device, dtype=torch.bfloat16) * 0.02
    sd = torch.randn(2048, 512, device=device, dtype=torch.bfloat16) * 0.02
    ssg = torch.randn(1, 2048, device=device, dtype=torch.bfloat16) * 0.05
    moe_mod = torch.nn.Module()
    moe_mod._qwen35_moe_max_tokens = 2048

    xp = x_moe.clone().requires_grad_(True)
    rwp, egup, edp, sgp, sup, sdp, ssgp = (t.clone().requires_grad_(True) for t in (rw, egu, ed, sg, su, sd, ssg))
    rmsp = rms_w.clone().requires_grad_(True)
    nx_p = _ZeroCenteredNorm.apply(xp, rmsp, 1e-6)
    mo_p = _CompleteMoE.apply(nx_p, rwp, egup, edp, sgp, sup, sdp, ssgp, moe_mod)
    dmo = torch.randn_like(mo_p)
    dx_moe_p, = torch.autograd.grad(mo_p, (xp,), dmo)

    for sl in seg_slices:
        xs = x_moe[sl].clone().requires_grad_(True)
        nxs = _ZeroCenteredNorm.apply(xs, rmsp, 1e-6)
        mos = _CompleteMoE.apply(nxs, rwp, egup, edp, sgp, sup, sdp, ssgp, moe_mod)
        assert _diff_bits(nx_p[sl], nxs) == 0
        assert _diff_bits(mo_p[sl], mos) == 0
        dxs, = torch.autograd.grad(mos, (xs,), dmo[sl])
        assert _cos_sim(dx_moe_p[sl], dxs) > 0.9999

    # 5. Chunked Selected-Logprob spanning chunk_size=1024 across packed sequences [37, 128, 900].
    chunk_lens = [37, 128, 900]
    chunk_total = sum(chunk_lens)
    chunk_slices = _segment_slices(chunk_lens)
    h_score = torch.randn(1, chunk_total, 2048, device=device, dtype=torch.bfloat16, requires_grad=True)
    lm_w = torch.randn(248320, 2048, device=device, dtype=torch.bfloat16) * 0.02
    labels = torch.randint(0, 248000, (chunk_total,), device=device)
    temps = torch.cat([
        torch.full((37,), 0.7, device=device, dtype=torch.float32),
        torch.full((128,), 1.0, device=device, dtype=torch.float32),
        torch.full((900,), 1.3, device=device, dtype=torch.float32),
    ])
    vocab_mask = torch.zeros(248320, dtype=torch.bool, device=device)
    vocab_mask[248077:] = True
    vocab_mask[[248056, 248057]] = True
    req_p = ScoringRequest(
        indices=torch.arange(chunk_total, device=device),
        labels=labels,
        temperatures=fp32_bits(temps),
        vocabulary_mask=vocab_mask,
        calculate_entropy=False,
        calculate_sum_pi_squared=False,
        chunk_size=1024,
    )
    scores_p = score_hidden_rows(h_score, lm_w, req_p, linear=_head_linear)
    d_lp = torch.randn(chunk_total, device=device, dtype=scores_p["log_probs"].dtype)
    dh_p, = torch.autograd.grad(scores_p["log_probs"], (h_score,), d_lp)

    for sl in chunk_slices:
        hs = h_score[:, sl].detach().clone().requires_grad_(True)
        req_s = ScoringRequest(
            indices=torch.arange(hs.shape[1], device=device),
            labels=labels[sl],
            temperatures=fp32_bits(temps[sl]),
            vocabulary_mask=vocab_mask,
            calculate_entropy=False,
            calculate_sum_pi_squared=False,
            chunk_size=1024,
        )
        scores_s = score_hidden_rows(hs, lm_w, req_s, linear=_head_linear)
        assert _diff_bits(scores_p["log_probs"][sl], scores_s["log_probs"]) == 0
        dhs, = torch.autograd.grad(scores_s["log_probs"], (hs,), d_lp[sl])
        assert _cos_sim(dh_p[:, sl], dhs) > 0.999999


@pytest.mark.gpu
@pytest.mark.sm100
@pytest.mark.stack
@pytest.mark.gate1
@pytest.mark.gate2
@_sm100_only
def test_qwen35_4layer_hf_model_and_verl_engine_sequence_packing(monkeypatch):
    from types import SimpleNamespace

    from transformers import Qwen3_5MoeForCausalLM, Qwen3_5MoeTextConfig
    from verl.workers.engine.fsdp.transformer_impl import FSDPEngineWithLMHead

    from invariant_kernel.integrations.transformers.qwen3_5.chunked_output import ScoringRequest
    from invariant_kernel.integrations.transformers.qwen3_5.modeling import install_qwen35_hf_forward
    from invariant_kernel.integrations.verl.qwen3_5.patches.output_policy import (
        _patch_verl_qwen35_output_policy,
    )
    from invariant_kernel.integrations.transformers.qwen3_5.row_metadata import current_rows
    from invariant_kernel.integrations.verl.rollout_sampling import fp32_bits

    monkeypatch.setenv("BATCH_INVARIANT_QWEN35_FLA_SOURCE", os.path.expanduser("~/.cache/invariant_kernel/fla-source"))

    torch.manual_seed(3501)
    cfg = Qwen3_5MoeTextConfig(
        num_hidden_layers=4,
        layer_types=["linear_attention", "linear_attention", "linear_attention", "full_attention"],
        tie_word_embeddings=False,
        dtype=torch.bfloat16,
    )
    device = torch.device("cuda")
    model = Qwen3_5MoeForCausalLM(cfg).to(device=device, dtype=torch.bfloat16)
    with torch.no_grad():
        for name, param in model.named_parameters():
            if name.endswith("linear_attn.A_log"):
                param.data = torch.empty_like(param, dtype=torch.float32).uniform_(-3.0, -0.5)
            elif name.endswith("linear_attn.dt_bias"):
                param.zero_()
            elif name.endswith("norm.weight"):
                param.data.uniform_(-0.05, 0.05)

    census = install_qwen35_hf_forward(model, strict=False)
    assert census["layers"] == 4
    assert census["gdn_layers"] == 3
    assert census["full_attention_layers"] == 1
    assert census["moe_layers"] == 4
    assert census["fp32_A_log"] == 3

    lengths = [37, 128, 523]
    total = sum(lengths)
    seg_slices = _segment_slices(lengths)
    seq_ids = [torch.randint(10, 240000, (L,), device=device) for L in lengths]
    seq_pos = [torch.arange(L, device=device, dtype=torch.long) for L in lengths]
    seq_temps = [0.7, 1.0, 1.3]

    packed_ids = torch.cat(seq_ids).unsqueeze(0)
    packed_pos = torch.cat(seq_pos).unsqueeze(0)
    packed_labels = torch.roll(packed_ids.squeeze(0), shifts=-1, dims=0)
    packed_temps = torch.cat([
        torch.full((L,), t, device=device, dtype=torch.float32)
        for L, t in zip(lengths, seq_temps, strict=True)
    ])
    vocab_mask = torch.zeros(248320, dtype=torch.bool, device=device)
    vocab_mask[248077:] = True
    vocab_mask[[248056, 248057]] = True

    def _req(indices, labels, temps):
        return ScoringRequest(
            indices=indices,
            labels=labels,
            temperatures=fp32_bits(temps),
            vocabulary_mask=vocab_mask,
            calculate_entropy=False,
            calculate_sum_pi_squared=False,
            chunk_size=1024,
        )

    # Independent unpacked B=1 forward hidden states and selected logprobs.
    unpacked_hiddens = []
    unpacked_logprobs = []
    with torch.inference_mode():
        for L, ids_s, pos_s, temp_s in zip(lengths, seq_ids, seq_pos, seq_temps, strict=True):
            # Build per-seq labels matching packed_labels slice for exact logprob check.
            out_s = model.model(
                input_ids=ids_s.unsqueeze(0),
                attention_mask=None,
                position_ids=pos_s.unsqueeze(0),
                use_cache=False,
                return_dict=True,
            )
            unpacked_hiddens.append(out_s.last_hidden_state.squeeze(0).clone())

        # Compute independent scored logprobs matching each sequence's slice of packed_labels.
        for sl, ids_s, pos_s, temp_s in zip(seg_slices, seq_ids, seq_pos, seq_temps, strict=True):
            req_s = _req(
                torch.arange(ids_s.shape[0], device=device),
                packed_labels[sl],
                torch.full((ids_s.shape[0],), temp_s, device=device, dtype=torch.float32),
            )
            sc_s = model(
                input_ids=ids_s.unsqueeze(0),
                attention_mask=None,
                position_ids=pos_s.unsqueeze(0),
                use_cache=False,
                _qwen35_scoring=req_s,
            )
            unpacked_logprobs.append(sc_s["qwen35_scores"]["log_probs"].clone())

        # Packed [1, 37+128+523] in inference_mode -> 0-ULP hidden states and selected logprobs!
        packed_hidden_out = model.model(
            input_ids=packed_ids,
            attention_mask=None,
            position_ids=packed_pos,
            use_cache=False,
            return_dict=True,
        ).last_hidden_state.squeeze(0)
        for sl, uh in zip(seg_slices, unpacked_hiddens, strict=True):
            assert _diff_bits(packed_hidden_out[sl], uh) == 0

        packed_req = _req(torch.arange(total, device=device), packed_labels, packed_temps)
        packed_scores = model(
            input_ids=packed_ids,
            attention_mask=None,
            position_ids=packed_pos,
            use_cache=False,
            _qwen35_scoring=packed_req,
        )["qwen35_scores"]["log_probs"]
        for sl, ulp in zip(seg_slices, unpacked_logprobs, strict=True):
            assert _diff_bits(packed_scores[sl], ulp) == 0

        # 4-axis MRoPE [4, 1, T] matches 2D text position_ids when visual axes equal text axis.
        pos_4d = packed_pos.unsqueeze(0).expand(4, -1, -1).contiguous()
        packed_hidden_4d = model.model(
            input_ids=packed_ids,
            attention_mask=None,
            position_ids=pos_4d,
            use_cache=False,
            return_dict=True,
        ).last_hidden_state.squeeze(0)
        assert _diff_bits(packed_hidden_4d, packed_hidden_out) == 0

        # Permuted order [523, 37, 128] -> 0-ULP per sequence!
        perm = [2, 0, 1]
        perm_ids = torch.cat([seq_ids[i] for i in perm]).unsqueeze(0)
        perm_pos = torch.cat([seq_pos[i] for i in perm]).unsqueeze(0)
        perm_hidden = model.model(
            input_ids=perm_ids,
            attention_mask=None,
            position_ids=perm_pos,
            use_cache=False,
            return_dict=True,
        ).last_hidden_state.squeeze(0)
        for p_sl, orig_idx in zip(_segment_slices([lengths[i] for i in perm]), perm, strict=True):
            assert _diff_bits(perm_hidden[p_sl], unpacked_hiddens[orig_idx]) == 0

        # Packed + right-padded tail [1, 37+128+523+19] with attention_mask -> 0-ULP on valid tokens!
        pad_len = 19
        padded_ids = torch.cat([packed_ids, torch.full((1, pad_len), 99, device=device, dtype=torch.long)], dim=1)
        padded_pos = torch.cat([packed_pos, torch.zeros((1, pad_len), device=device, dtype=torch.long)], dim=1)
        padded_mask = torch.cat([torch.ones((1, total), device=device, dtype=torch.long), torch.zeros((1, pad_len), device=device, dtype=torch.long)], dim=1)
        padded_hidden = model.model(
            input_ids=padded_ids,
            attention_mask=padded_mask,
            position_ids=padded_pos,
            use_cache=False,
            return_dict=True,
        ).last_hidden_state.squeeze(0)
        assert _diff_bits(padded_hidden[:total], packed_hidden_out) == 0

        padded_scores = model(
            input_ids=padded_ids,
            attention_mask=padded_mask,
            position_ids=padded_pos,
            use_cache=False,
            _qwen35_scoring=packed_req,
        )["qwen35_scores"]["log_probs"]
        assert _diff_bits(padded_scores, packed_scores) == 0
    assert current_rows() is None

    # Real VeRL FSDPEngineWithLMHead bridge with use_remove_padding=True (2D and 4-axis jagged positions).
    _patch_verl_qwen35_output_policy()

    class Tokenizer:
        def __len__(self):
            return 248077

    class Micro(dict):
        batch_size = (3,)

    engine = SimpleNamespace(
        model_config=SimpleNamespace(
            hf_config=cfg,
            tokenizer=Tokenizer(),
            processor=SimpleNamespace(image_token_id=248056, video_token_id=248057),
        ),
        use_ulysses_sp=False,
        pad_to_length=None,
        _get_packed_pad_size=lambda _n: 0,
    )
    jagged_ids = torch.nested.nested_tensor(seq_ids, layout=torch.jagged)
    jagged_pos = torch.nested.nested_tensor(seq_pos, layout=torch.jagged)
    micro = Micro(
        input_ids=jagged_ids,
        position_ids=jagged_pos,
        temperature=torch.tensor(seq_temps, device=device),
        use_remove_padding=True,
        calculate_entropy=False,
        calculate_sum_pi_squared=False,
    )
    verl_inputs, verl_out_args = FSDPEngineWithLMHead.prepare_model_inputs(engine, micro)
    assert verl_inputs["attention_mask"] is None
    with torch.inference_mode():
        raw_out = model(**verl_inputs, use_cache=False)
        verl_out = FSDPEngineWithLMHead.prepare_model_outputs(engine, raw_out, verl_out_args, micro, None)
        assert verl_out["log_probs"].offsets().tolist() == [0, 37, 165, 688]
        verl_lp = verl_out["log_probs"].values().clone()
    for sl, ulp in zip(seg_slices, unpacked_logprobs, strict=True):
        assert _diff_bits(verl_lp[sl], ulp) == 0

    # Also test 4-axis jagged multimodal position_ids through real FSDPEngineWithLMHead.
    jagged_pos_4d = torch.nested.nested_tensor(
        [p.unsqueeze(0).expand(4, -1).contiguous() for p in seq_pos], layout=torch.jagged
    )
    micro_4d = Micro(
        input_ids=jagged_ids,
        position_ids=jagged_pos_4d,
        temperature=torch.tensor(seq_temps, device=device),
        use_remove_padding=True,
    )
    verl_inputs_4d, verl_out_args_4d = FSDPEngineWithLMHead.prepare_model_inputs(engine, micro_4d)
    assert tuple(verl_inputs_4d["position_ids"].shape) == (4, 1, total)
    with torch.inference_mode():
        verl_out_4d = FSDPEngineWithLMHead.prepare_model_outputs(
            engine, model(**verl_inputs_4d, use_cache=False), verl_out_args_4d, micro_4d, None
        )
        verl_lp_4d = verl_out_4d["log_probs"].values().clone()
    assert _diff_bits(verl_lp_4d, verl_lp) == 0

    # Real VeRL FSDPEngineWithLMHead packed training step (grad enabled through nested jagged output).
    model.train()
    model.zero_grad(set_to_none=True)
    verl_train_raw = model(**verl_inputs, use_cache=False)
    verl_train_out = FSDPEngineWithLMHead.prepare_model_outputs(
        engine, verl_train_raw, verl_out_args, micro, None
    )
    verl_train_lp = verl_train_out["log_probs"].values()
    assert _diff_bits(verl_train_lp.detach(), verl_lp) == 0
    verl_train_lp.sum().backward()
    assert torch.isfinite(model.lm_head.weight.grad).all()

    # Activation checkpointing + interleaved dense invocation + backward gradient isolation + Gate 2 accuracy.
    model.train()
    base_embeds = model.model.embed_tokens(packed_ids).detach()
    emb_p = base_embeds.clone().requires_grad_(True)
    req_grad = _req(torch.arange(total, device=device), packed_labels, packed_temps)
    model.zero_grad(set_to_none=True)
    res_p = model(
        inputs_embeds=emb_p,
        attention_mask=None,
        position_ids=packed_pos,
        use_cache=False,
        _qwen35_scoring=req_grad,
    )
    loss_p = res_p["qwen35_scores"]["log_probs"].sum()
    loss_p.backward()
    d_emb_p = emb_p.grad.detach().clone()
    param_grads_p = {
        name: p.grad.detach().clone()
        for name, p in model.named_parameters()
        if p.grad is not None and (
            "linear_attn.A_log" in name
            or "linear_attn.conv1d.weight" in name
            or "self_attn.q_proj.weight" in name
            or "mlp.gate.weight" in name
            or "lm_head.weight" in name
        )
    }
    assert all(torch.isfinite(g).all() for g in param_grads_p.values())

    # Perturb seq2 embeds & seq2 labels -> seq1 & seq3 input gradients must not bleed.
    emb_p2 = base_embeds.clone()
    emb_p2[:, seg_slices[1]] = emb_p2[:, seg_slices[1]] + 0.5
    emb_p2 = emb_p2.requires_grad_(True)
    labels_p2 = packed_labels.clone()
    labels_p2[seg_slices[1]] = (labels_p2[seg_slices[1]] + 77) % 240000
    req_p2 = _req(torch.arange(total, device=device), labels_p2, packed_temps)
    model.zero_grad(set_to_none=True)
    res_p2 = model(
        inputs_embeds=emb_p2,
        attention_mask=None,
        position_ids=packed_pos,
        use_cache=False,
        _qwen35_scoring=req_p2,
    )
    assert _diff_bits(res_p2["qwen35_scores"]["log_probs"][seg_slices[0]], res_p["qwen35_scores"]["log_probs"].detach()[seg_slices[0]]) == 0
    assert _diff_bits(res_p2["qwen35_scores"]["log_probs"][seg_slices[2]], res_p["qwen35_scores"]["log_probs"].detach()[seg_slices[2]]) == 0
    res_p2["qwen35_scores"]["log_probs"].sum().backward()
    d_emb_p2 = emb_p2.grad.detach().clone()
    assert _cos_sim(d_emb_p[0, seg_slices[0]], d_emb_p2[0, seg_slices[0]]) > 0.9999
    assert _cos_sim(d_emb_p[0, seg_slices[2]], d_emb_p2[0, seg_slices[2]]) > 0.9999

    # Sum of 3 independent unpacked B=1 backwards matches packed backward (Gate 2).
    unpacked_param_grads = {k: torch.zeros_like(v) for k, v in param_grads_p.items()}
    for sl, pos_s, temp_s in zip(seg_slices, seq_pos, seq_temps, strict=True):
        emb_s = base_embeds[:, sl].clone().requires_grad_(True)
        req_s = _req(
            torch.arange(emb_s.shape[1], device=device),
            packed_labels[sl],
            torch.full((emb_s.shape[1],), temp_s, device=device, dtype=torch.float32),
        )
        model.zero_grad(set_to_none=True)
        res_s = model(
            inputs_embeds=emb_s,
            attention_mask=None,
            position_ids=pos_s.unsqueeze(0),
            use_cache=False,
            _qwen35_scoring=req_s,
        )
        res_s["qwen35_scores"]["log_probs"].sum().backward()
        assert _cos_sim(d_emb_p[0, sl], emb_s.grad.detach()[0]) > 0.999
        for name in unpacked_param_grads:
            unpacked_param_grads[name] = unpacked_param_grads[name] + dict(model.named_parameters())[name].grad.detach()
    for name in param_grads_p:
        assert _cos_sim(param_grads_p[name], unpacked_param_grads[name]) > 0.999, name

    # Gradient checkpointing (use_reentrant=False) with an interleaved dense invocation between forward and backward.
    model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
    try:
        emb_ckpt = base_embeds.clone().requires_grad_(True)
        model.zero_grad(set_to_none=True)
        res_ckpt = model(
            inputs_embeds=emb_ckpt,
            attention_mask=None,
            position_ids=packed_pos,
            use_cache=False,
            _qwen35_scoring=req_grad,
        )
        assert _diff_bits(res_ckpt["qwen35_scores"]["log_probs"], res_p["qwen35_scores"]["log_probs"].detach()) == 0

        # Interleave a dense right-padded invocation before calling backward on res_ckpt!
        with torch.no_grad():
            dense_ids = torch.randint(10, 240000, (2, 25), device=device)
            dense_mask = torch.cat([
                torch.tensor([1] * 11 + [0] * 14, device=device).unsqueeze(0),
                torch.tensor([1] * 19 + [0] * 6, device=device).unsqueeze(0),
            ])
            dense_pos = torch.arange(25, device=device).unsqueeze(0).expand(2, -1)
            model.model(
                input_ids=dense_ids,
                attention_mask=dense_mask,
                position_ids=dense_pos,
                use_cache=False,
                return_dict=True,
            )

        res_ckpt["qwen35_scores"]["log_probs"].sum().backward()
        assert _cos_sim(emb_ckpt.grad.detach(), d_emb_p) > 0.9999
        for name, ref_g in param_grads_p.items():
            g_ckpt = dict(model.named_parameters())[name].grad.detach()
            assert _cos_sim(g_ckpt, ref_g) > 0.9999, name
    finally:
        model.gradient_checkpointing_disable()
        assert current_rows() is None


@pytest.mark.gpu
@pytest.mark.sm100
@pytest.mark.stack
@pytest.mark.gate1
@pytest.mark.gate2
@_sm100_only
def test_qwen35_packed_vs_padded_vs_rollout_prefill_and_fsdp2(monkeypatch):
    import copy
    import torch.distributed as dist
    from torch.distributed.device_mesh import init_device_mesh
    from torch.distributed.fsdp import MixedPrecisionPolicy, fully_shard
    from torch.distributed.tensor import DTensor
    from transformers import Qwen3_5MoeForCausalLM, Qwen3_5MoeTextConfig

    from invariant_kernel.integrations.transformers.qwen3_5.chunked_output import ScoringRequest
    from invariant_kernel.integrations.transformers.qwen3_5.modeling import (
        _GatedNorm,
        _RaggedGatedAttention,
        _right_padded_lengths,
        install_qwen35_hf_forward,
        preserve_qwen35_a_log_across_module_to,
    )
    from invariant_kernel.integrations.transformers.qwen3_5.native_backward import (
        gdn_native_conv_fla_backward,
    )
    from invariant_kernel.integrations.verl.qwen3_5.patches.fsdp import (
        _qwen35_a_log_parameters,
    )
    from invariant_kernel.integrations.verl._common import (
        native_fp32_param_groups,
    )
    from invariant_kernel.integrations.transformers.qwen3_5.row_metadata import prepare_rows
    from invariant_kernel.integrations.verl.rollout_sampling import fp32_bits
    from invariant_kernel.integrations.vllm.backends.qwen35_fa4 import (
        Qwen35FA4PagedAttention,
    )
    from invariant_kernel.kernels.gdn.ops import gdn_native_chunk_synced

    monkeypatch.setenv("BATCH_INVARIANT_QWEN35_FLA_SOURCE", os.path.expanduser("~/.cache/invariant_kernel/fla-source"))
    device = torch.device("cuda")
    torch.manual_seed(3509)

    lengths = [37, 128, 523]
    total = sum(lengths)
    max_len = max(lengths)
    batch = len(lengths)
    seg_slices = _segment_slices(lengths)
    cu = torch.tensor([0, 37, 165, 688], dtype=torch.int32, device=device)
    cu_cpu = cu.cpu()
    lens_cpu = torch.tensor(lengths, dtype=torch.int32)
    lens_gpu = lens_cpu.to(device=device)

    # 1. FA4 Attention: F_packed == F_padded == P (scrambled 64-token paged KV cache).
    q_a = torch.randn(total, 16, 256, device=device, dtype=torch.bfloat16) * 0.5
    k_a = torch.randn(total, 2, 256, device=device, dtype=torch.bfloat16) * 0.5
    v_a = torch.randn(total, 2, 256, device=device, dtype=torch.bfloat16) * 0.5
    g_a = torch.randn(total, 16, 256, device=device, dtype=torch.bfloat16) * 0.5

    with torch.inference_mode():
        out_f_packed = _RaggedGatedAttention.apply(q_a, k_a, v_a, g_a, cu, tuple(lengths))

        # Populate scrambled 64-token physical pages for rollout prefill P.
        pages_per_req = [(L + 63) // 64 for L in lengths]
        max_pages = max(pages_per_req)
        total_pages = sum(pages_per_req) + 4
        perm_pages = torch.randperm(total_pages, dtype=torch.int32, device=device)
        k_cache = torch.randn(total_pages, 64, 2, 256, device=device, dtype=torch.bfloat16)
        v_cache = torch.randn(total_pages, 64, 2, 256, device=device, dtype=torch.bfloat16)
        block_table = torch.zeros((batch, max_pages), dtype=torch.int32, device=device)
        page_cursor = 0
        for r, (L, sl, n_pg) in enumerate(zip(lengths, seg_slices, pages_per_req, strict=True)):
            req_pages = perm_pages[page_cursor : page_cursor + n_pg]
            page_cursor += n_pg
            block_table[r, :n_pg] = req_pages
            for pos in range(L):
                pg = int(req_pages[pos // 64].item())
                off = pos % 64
                k_cache[pg, off].copy_(k_a[sl][pos])
                v_cache[pg, off].copy_(v_a[sl][pos])

        paged_attn = Qwen35FA4PagedAttention(device, 64)
        paged_attn.plan(cu_cpu, block_table, seq_lens_cpu=lens_cpu, seq_lens=lens_gpu)
        out_p_rollout = torch.empty_like(q_a)
        paged_attn.run(q_a, k_cache, v_cache, g_a, output=out_p_rollout, return_lse=False)
        assert _diff_bits(out_f_packed, out_p_rollout) == 0

    # 2. GDN: Causal-WY (Decision 0016) F_packed == P_rollout (causal_wy_prefill_varlen) == F_unpacked at 0-ULP,
    #    plus Gate-2 fidelity vs legacy state_mode="pool" reference.
    from invariant_kernel.kernels.gdn.causal_wy_prefill import causal_wy_prefill_varlen

    qkv_in = torch.randn(total, 8192, device=device, dtype=torch.bfloat16) * 0.2
    conv_w = torch.randn(8192, 4, device=device, dtype=torch.bfloat16) * 0.2
    conv_b = torch.randn(8192, device=device, dtype=torch.bfloat16) * 0.05
    a_in = torch.randn(total, 32, device=device, dtype=torch.bfloat16) * 0.2
    b_in = torch.randn(total, 32, device=device, dtype=torch.bfloat16) * 0.2
    z_in = torch.randn(total, 32, 128, device=device, dtype=torch.bfloat16) * 0.2
    A_log = torch.empty(32, device=device, dtype=torch.float32).uniform_(-3.0, -0.5)
    dt_bias = torch.randn(32, device=device, dtype=torch.bfloat16) * 0.05
    norm_w = torch.randn(128, device=device, dtype=torch.bfloat16) * 0.2 + 1.0
    with torch.inference_mode():
        mixed_p = gdn_native_conv_fla_backward(qkv_in, conv_w, conv_b, cu_seqlens=cu, activation="silu")
        qg, kg, vg = torch.split(mixed_p, (2048, 2048, 4096), dim=-1)
        core_f = gdn_native_chunk_synced(
            qg.contiguous().view(1, -1, 16, 128),
            kg.contiguous().view(1, -1, 16, 128),
            vg.contiguous().view(1, -1, 32, 128),
            a_in, b_in, A_log, dt_bias, cu_seqlens=cu,
        )
        out_gdn_f = _GatedNorm.apply(core_f.view(-1, 32, 128), z_in, norm_w, 1e-6)
        # Rollout prefill P uses SM100 Causal-WY varlen directly on fused post-conv mixed_p.
        e_pool = torch.zeros((len(lengths), 32, 128, 128), dtype=torch.float32, device=device)
        core_p_cwy, _ = causal_wy_prefill_varlen(
            a=a_in, b=b_in, A_log=A_log, dt_bias=dt_bias,
            cu_seqlens=cu, Hk=16, Hv=32, y=mixed_p, lens_host=list(lengths), out_E=e_pool,
        )
        out_gdn_p = _GatedNorm.apply(core_p_cwy.view(-1, 32, 128), z_in, norm_w, 1e-6)
        assert _diff_bits(out_gdn_f, out_gdn_p) == 0
        # Per-segment unpacked Causal-WY matches packed Causal-WY at exact 0-ULP.
        for L, sl in zip(lengths, seg_slices, strict=True):
            cu_s = torch.tensor([0, L], dtype=torch.int32, device=device)
            core_u = gdn_native_chunk_synced(
                qg[sl].contiguous().view(1, L, 16, 128),
                kg[sl].contiguous().view(1, L, 16, 128),
                vg[sl].contiguous().view(1, L, 32, 128),
                a_in[sl], b_in[sl], A_log, dt_bias, cu_seqlens=cu_s,
            )
            out_gdn_u = _GatedNorm.apply(core_u.view(L, 32, 128), z_in[sl], norm_w, 1e-6)
            assert _diff_bits(out_gdn_f[sl], out_gdn_u) == 0
        # Gate-2 fidelity vs legacy state_mode="pool" FP32-SIMT reference.
        core_pool = gdn_native_chunk_synced(
            qg.contiguous().view(1, -1, 16, 128),
            kg.contiguous().view(1, -1, 16, 128),
            vg.contiguous().view(1, -1, 32, 128),
            a_in, b_in, A_log, dt_bias, cu_seqlens=cu, state_mode="pool",
        )
        out_gdn_pool = _GatedNorm.apply(core_pool.view(-1, 32, 128), z_in, norm_w, 1e-6)
        assert _cos_sim(out_gdn_f, out_gdn_pool) > 0.9999

    # 3. 4-Layer HF + FSDP2 wrapper: F_packed == F_padded ([B=3, S=523]) + Gate-2 backward parity.
    cfg = Qwen3_5MoeTextConfig(
        num_hidden_layers=4,
        layer_types=["linear_attention", "linear_attention", "linear_attention", "full_attention"],
        tie_word_embeddings=False,
        dtype=torch.bfloat16,
    )
    model = Qwen3_5MoeForCausalLM(cfg).to(device=device, dtype=torch.bfloat16)
    with torch.no_grad():
        for name, param in model.named_parameters():
            if name.endswith("linear_attn.A_log"):
                param.data = torch.empty_like(param, dtype=torch.float32).uniform_(-3.0, -0.5)
            elif name.endswith("linear_attn.dt_bias"):
                param.zero_()
            elif name.endswith("norm.weight"):
                param.data.uniform_(-0.05, 0.05)

    # Clone into FP32 master-weight FSDP2 candidate before binding.
    fsdp_model = copy.deepcopy(model)
    preserve_qwen35_a_log_across_module_to(fsdp_model)
    fsdp_model.to(device=device, dtype=torch.float32)
    install_qwen35_hf_forward(model, strict=False)
    install_qwen35_hf_forward(fsdp_model, strict=False)

    seq_ids = [torch.randint(10, 240000, (L,), device=device) for L in lengths]
    seq_pos = [torch.arange(L, device=device, dtype=torch.long) for L in lengths]
    seq_temps = [0.7, 1.0, 1.3]

    packed_ids = torch.cat(seq_ids).unsqueeze(0)
    packed_pos = torch.cat(seq_pos).unsqueeze(0)
    packed_labels = torch.randint(10, 240000, (total,), device=device)
    packed_temps = torch.cat([
        torch.full((L,), t, device=device, dtype=torch.float32)
        for L, t in zip(lengths, seq_temps, strict=True)
    ])

    dense_ids = torch.zeros((batch, max_len), dtype=torch.long, device=device)
    dense_mask = torch.zeros((batch, max_len), dtype=torch.long, device=device)
    dense_pos = torch.zeros((batch, max_len), dtype=torch.long, device=device)
    for r, (L, ids_s, pos_s) in enumerate(zip(lengths, seq_ids, seq_pos, strict=True)):
        dense_ids[r, :L] = ids_s
        dense_mask[r, :L] = 1
        dense_pos[r, :L] = pos_s
    dense_rows = prepare_rows(
        dense_mask, batch, max_len, device, validator=_right_padded_lengths, position_ids=dense_pos
    )
    assert dense_rows.packed is False

    vocab_mask = torch.zeros(248320, dtype=torch.bool, device=device)
    vocab_mask[248077:] = True
    vocab_mask[[248056, 248057]] = True

    req_packed = ScoringRequest(
        indices=torch.arange(total, device=device, dtype=torch.long),
        labels=packed_labels,
        temperatures=fp32_bits(packed_temps),
        vocabulary_mask=vocab_mask,
        calculate_entropy=False,
        calculate_sum_pi_squared=False,
        chunk_size=256,
    )
    req_padded = ScoringRequest(
        indices=dense_rows.indices,
        labels=packed_labels,
        temperatures=fp32_bits(packed_temps),
        vocabulary_mask=vocab_mask,
        calculate_entropy=False,
        calculate_sum_pi_squared=False,
        chunk_size=256,
    )

    with torch.inference_mode():
        hid_packed = model.model(
            input_ids=packed_ids, attention_mask=None, position_ids=packed_pos,
            use_cache=False, return_dict=True,
        ).last_hidden_state.squeeze(0)
        hid_padded = model.model(
            input_ids=dense_ids, attention_mask=dense_mask, position_ids=dense_pos,
            use_cache=False, return_dict=True,
        ).last_hidden_state
        hid_padded_valid = dense_rows.pack(hid_padded)
        assert _diff_bits(hid_packed, hid_padded_valid) == 0

        lp_packed = model(
            input_ids=packed_ids, attention_mask=None, position_ids=packed_pos,
            use_cache=False, _qwen35_scoring=req_packed,
        )["qwen35_scores"]["log_probs"]
        lp_padded = model(
            input_ids=dense_ids, attention_mask=dense_mask, position_ids=dense_pos,
            use_cache=False, _qwen35_scoring=req_padded,
        )["qwen35_scores"]["log_probs"]
        assert _diff_bits(lp_packed, lp_padded) == 0

    created_pg = not dist.is_initialized()
    if created_pg:
        dist.init_process_group("nccl", store=dist.HashStore(), rank=0, world_size=1)
    try:
        mesh = init_device_mesh("cuda", (1,))
        child_mp = MixedPrecisionPolicy(
            param_dtype=torch.bfloat16, reduce_dtype=torch.float32, output_dtype=torch.bfloat16,
        )
        root_mp = MixedPrecisionPolicy(
            param_dtype=torch.bfloat16, reduce_dtype=torch.float32, output_dtype=None,
        )
        a_logs = _qwen35_a_log_parameters(fsdp_model)
        with native_fp32_param_groups(a_logs):
            for layer in fsdp_model.model.layers:
                fully_shard(layer, mesh=mesh, mp_policy=child_mp, reshard_after_forward=True)
            fully_shard(fsdp_model.lm_head, mesh=mesh, mp_policy=root_mp, reshard_after_forward=True)
            fully_shard(fsdp_model, mesh=mesh, mp_policy=root_mp, reshard_after_forward=True)

        loss_weights = torch.randn(total, device=device, dtype=torch.float32)

        fsdp_model.zero_grad(set_to_none=True)
        out_fsdp_packed = fsdp_model(
            input_ids=packed_ids, attention_mask=None, position_ids=packed_pos,
            use_cache=False, _qwen35_scoring=req_packed,
        )["qwen35_scores"]["log_probs"]
        assert _diff_bits(out_fsdp_packed.detach(), lp_packed) == 0
        (out_fsdp_packed * loss_weights).sum().backward()
        grads_fsdp_packed = {
            name: (p.grad.full_tensor() if isinstance(p.grad, DTensor) else p.grad).detach().clone()
            for name, p in fsdp_model.named_parameters()
            if p.grad is not None
        }

        fsdp_model.zero_grad(set_to_none=True)
        out_fsdp_padded = fsdp_model(
            input_ids=dense_ids, attention_mask=dense_mask, position_ids=dense_pos,
            use_cache=False, _qwen35_scoring=req_padded,
        )["qwen35_scores"]["log_probs"]
        assert _diff_bits(out_fsdp_padded.detach(), lp_padded) == 0
        (out_fsdp_padded * loss_weights).sum().backward()
        grads_fsdp_padded = {
            name: (p.grad.full_tensor() if isinstance(p.grad, DTensor) else p.grad).detach().clone()
            for name, p in fsdp_model.named_parameters()
            if p.grad is not None
        }

        assert len(grads_fsdp_packed) == len(list(fsdp_model.parameters()))
        for name, gp in grads_fsdp_packed.items():
            gu = grads_fsdp_padded[name]
            assert torch.isfinite(gp).all() and torch.isfinite(gu).all(), name
            assert _cos_sim(gp, gu) > 0.9995, f"{name}: cos={_cos_sim(gp, gu)}"
            # Decision 0016 Causal-WY BF16 tensor-core backward has 1-ULP BF16 relative step
            # 2^-7 = 7.8125e-3; packed vs padded reductions across all params have max rel_l2
            # ~7.1e-3 (< 1 BF16 ULP, cos_sim >= 0.999975) while forward parity remains 0-ULP.
            assert _rel_l2(gp, gu) < 1e-2, f"{name}: rel_l2={_rel_l2(gp, gu)}"
    finally:
        if created_pg and dist.is_initialized():
            dist.destroy_process_group()



