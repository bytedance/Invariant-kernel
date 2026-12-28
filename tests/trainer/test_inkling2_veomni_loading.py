# Copyright (c) 2026 ByteDance Ltd. and/or its affiliates
# SPDX-License-Identifier: MIT

"""CPU tests for Inkling-2 MXFP8 dequantization, VeOmni registration, fast_stream_load, and tiny checkpoints."""

from __future__ import annotations

import importlib.util
import json
from pathlib import Path
import subprocess
import sys
from types import SimpleNamespace

import pytest
import torch
import torch.nn as nn
from safetensors import safe_open
from safetensors.torch import save_file

from invariant_kernel.integrations.veomni.fast_stream_load import (
    _DTensorShardPlan,
    _Mxfp8ExpertPlan,
    _ReadSpec,
    _read_dense_local_slice,
    _read_ep_mxfp8_local_payload,
)
from invariant_kernel.integrations.veomni.inkling2_modeling import (
    Inkling2CheckpointTensorConverter,
    _chunked_softcapped_ce_loss,
    _chunked_softcapped_log_probs,
    convert_inkling2_checkpoint_key,
    convert_inkling2_fqn_to_index_mapping,
    deinterleave_dim1,
    dequantize_mxfp8_to_bf16,
    freeze_inkling2_vision_tower,
    interleave_dim1,
    is_inkling2_mtp_key,
    quantize_bf16_to_mxfp8,
    register_inkling2_veomni_modeling,
    revert_inkling2_checkpoint_key,
    ue8m0_to_fp32,
)

REPO_ROOT = Path(__file__).resolve().parents[2]
_HAS_INKLING2 = importlib.util.find_spec("transformers.models.inkling2") is not None
_HAS_VEOMNI = importlib.util.find_spec("veomni") is not None

_TOOLS_DIR = str(REPO_ROOT / "tools")
if _TOOLS_DIR not in sys.path:
    sys.path.insert(0, _TOOLS_DIR)

from checkpoints.build_tiny_checkpoint import shrink_config_dict  # noqa: E402


def _synthetic_inkling2_config_dict() -> dict:
    """Minimal authentic Inkling-2-Small-shaped config dictionary."""
    return {
        "architectures": ["Inkling2ForConditionalGeneration"],
        "model_type": "inkling2",
        "eos_token_id": 200006,
        "text_config": {
            "model_max_length": 1048576,
            "torch_dtype": "bfloat16",
            "hidden_size": 4608,
            "num_hidden_layers": 48,
            "vocab_size": 201024,
            "unpadded_vocab_size": 200058,
            "num_attention_heads": 48,
            "num_key_value_heads": 8,
            "head_dim": 128,
            "d_rel": 16,
            "rel_extent": 1024,
            "q_bias": False,
            "o_bias": False,
            "log_scaling_n_floor": 8192,
            "log_scaling_alpha": 0.1,
            "rms_norm_eps": 1e-6,
            "pre_norm_pre_affine": False,
            "final_norm_pre_affine": False,
            "use_value_norm_no_gamma": True,
            "qk_l2_clip_threshold": 22.627416997969522,
            "rel_l2_clip_threshold": 8.0,
            "local_layer_ids": [i for i in range(48) if (i + 1) % 6 != 0],
            "sconv_kernel_size": 4,
            "final_logit_softcapping": 30.0,
            "swa_head_dim": 128,
            "swa_num_attention_heads": 48,
            "swa_num_key_value_heads": 8,
            "sliding_window_size": 1024,
            "n_layers_per_attn_res_block": 6,
            "attn_res_normalize_values": True,
            "n_routed_experts": 384,
            "num_experts_per_tok": 8,
            "n_shared_experts": 0,
            "intermediate_size": 2304,
            "mlp_gate_softcap": 4.0,
            "mlp_up_softcap": 25.0,
            "route_scale": 8.0,
            "use_gate_bias": True,
        },
        "vision_config": {
            "temporal_patch_size": 2,
            "native_patch_size": 20,
            "adapter_merge_size": 2,
            "projection_hidden_dim": 4096,
            "projector_bias": False,
            "hidden_size": 1024,
            "num_hidden_layers": 23,
            "num_attention_heads": 16,
            "mlp_ratio": 4.0,
            "posemb_grid_size": 32,
            "layer_norm_eps": 1e-5,
        },
        "mtp_config": {"num_hidden_layers": 5},
        "quantization_config": {
            "quant_method": "fp8",
            "activation_scheme": "dynamic",
            "weight_block_size": [1, 32],
            "scale_fmt": "ue8m0",
        },
    }


def test_ue8m0_all_256_codes_bit_exact() -> None:
    codes = torch.arange(256, dtype=torch.uint8)
    decoded = ue8m0_to_fp32(codes)
    assert decoded[0].item() == 2.0**-127
    for e in range(1, 255):
        assert decoded[e].item() == float(2.0 ** (e - 127))
    assert torch.isnan(decoded[255])


def test_mxfp8_quantize_dequantize_and_deinterleave_commute() -> None:
    torch.manual_seed(0)
    w_hf = torch.randn((6, 16, 64), dtype=torch.bfloat16) * 0.5
    q_interleaved, s_interleaved = quantize_bf16_to_mxfp8(w_hf, interleave_dim1_output=True)
    assert q_interleaved.dtype is torch.float8_e4m3fn
    assert s_interleaved.dtype is torch.uint8
    assert s_interleaved.shape == (6, 16, 2)

    # Deinterleave after vs before scaling must be bitwise identical.
    deq_after = dequantize_mxfp8_to_bf16(
        q_interleaved, s_interleaved, deinterleave_dim1=True, expert_chunk_size=2
    )
    deq_before = dequantize_mxfp8_to_bf16(
        deinterleave_dim1(q_interleaved),
        deinterleave_dim1(s_interleaved),
        deinterleave_dim1=False,
        expert_chunk_size=6,
    )
    assert torch.equal(deq_after.view(torch.uint16), deq_before.view(torch.uint16))

    # Quantization error bounded by E4M3 precision (~12.5% worst-case ulp, <0.06 RMS).
    rel_err = (deq_after.float() - w_hf.float()).abs().mean() / w_hf.float().abs().mean()
    assert rel_err.item() < 0.04

    # Round-trip interleave / deinterleave is exact.
    assert torch.equal(deinterleave_dim1(interleave_dim1(w_hf)), w_hf)


def test_inkling2_key_mapping_bijection_and_index_conversion() -> None:
    sample_raw_keys = [
        "model.llm.embed.weight",
        "model.llm.embed_norm.weight",
        "model.llm.unembed.weight",
        "model.llm.norm.weight",
        "model.llm.attn_res.attn_queries.0",
        "model.llm.attn_res.attn_queries.4",
        "model.llm.attn_res.mlp_queries.0",
        "model.llm.attn_res.mlp_queries.5",
        "model.llm.attn_res.output_query",
        "model.llm.layers.0.attn_norm.weight",
        "model.llm.layers.0.mlp_norm.weight",
        "model.llm.layers.0.attn.wq_du.weight",
        "model.llm.layers.0.attn.wk_dv.weight",
        "model.llm.layers.0.attn.wv_dv.weight",
        "model.llm.layers.0.attn.wo_ud.weight",
        "model.llm.layers.0.attn.gate_attn.weight",
        "model.llm.layers.0.attn.attn_sink_proj.weight",
        "model.llm.layers.0.attn.q_l2_clip.scale",
        "model.llm.layers.0.attn.rel_l2_clip.scale",
        "model.llm.layers.0.attn.rel_logits_proj.proj",
        "model.llm.layers.0.attn.wr_du.weight",
        "model.llm.layers.0.attn.k_sconv.weight",
        "model.llm.layers.0.attn.v_sconv.weight",
        "model.llm.layers.0.attn_sconv.weight",
        "model.llm.layers.0.mlp_sconv.weight",
        "model.llm.layers.0.mlp.gate.weight",
        "model.llm.layers.0.mlp.gate.bias",
        "model.llm.layers.0.mlp.experts.w13_weight",
        "model.llm.layers.0.mlp.experts.w2_weight",
        "model.llm.layers.5.q_input_norm.weight",
        "model.llm.layers.5.k_input_norm.weight",
        "model.llm.layers.5.v_input_norm.weight",
        "model.llm.layers.5.attn.k_sconv.static_w",
        "model.llm.layers.5.attn.k_sconv.weight_proj",
        "model.llm.layers.5.attn.v_sconv.static_w",
        "model.llm.layers.5.attn.v_sconv.weight_proj",
        "model.visual.backbone.embeddings.patch_embedding.weight",
        "model.visual.backbone.embeddings.position_embedding",
        "model.visual.backbone.embeddings.class_embedding",
        "model.visual.backbone.embeddings.cls_position_embedding",
        "model.visual.backbone.ln_pre.weight",
        "model.visual.backbone.layers.0.ln_1.weight",
        "model.visual.backbone.layers.0.ln_2.weight",
        "model.visual.backbone.layers.0.mlp.c_fc.weight",
        "model.visual.backbone.layers.0.mlp.c_proj.weight",
        "model.visual.backbone.layers.0.ls_1.gamma",
        "model.visual.backbone.layers.0.ls_2.gamma",
        "model.visual.proj_in.weight",
        "model.visual.proj_out.weight",
    ]
    for raw in sample_raw_keys:
        hf = convert_inkling2_checkpoint_key(raw)
        assert convert_inkling2_checkpoint_key(hf) == hf, f"not idempotent: {hf}"
        assert revert_inkling2_checkpoint_key(hf) == raw, f"bijection failed: {raw} -> {hf}"

    # Verify +1 offset on attn_queries.
    assert (
        convert_inkling2_checkpoint_key("model.llm.attn_res.attn_queries.0")
        == "model.language_model.layers.1.attention_input.query"
    )
    assert is_inkling2_mtp_key("mtp.layers.0.self_attn.q_proj.weight")

    raw_index = {
        "model.llm.layers.0.mlp.experts.w13_weight": 1,
        "model.llm.layers.0.mlp.experts.w13_weight_scale": 1,
        "model.llm.layers.1.mlp.experts.w13_weight": 2,
        "model.llm.layers.1.mlp.experts.w13_weight_scale": 2,
        "model.llm.layers.6.mlp.experts.w13_weight": 7,
        "model.llm.attn_res.attn_queries.5": 7,  # maps to layer 6 -> pruned when num_layers=6
        "mtp.fuse_weight": 49,
        "model.llm.unembed.weight": 48,
    }
    dummy_model = SimpleNamespace(
        config=SimpleNamespace(get_text_config=lambda: SimpleNamespace(num_hidden_layers=6)),
        model=SimpleNamespace(vision_tower=object()),
    )
    mapped_index = convert_inkling2_fqn_to_index_mapping(raw_index, model=dummy_model)
    assert mapped_index == {
        "model.language_model.layers.0.mlp.experts.gate_up_proj": 1,
        "model.language_model.layers.1.mlp.experts.gate_up_proj": 2,
        "lm_head.weight": 48,
    }


def test_converter_and_fast_stream_load_mxfp8_shard0_and_shard1_bit_exact(tmp_path: Path) -> None:
    torch.manual_seed(7)
    num_experts, inter, hidden = 8, 32, 64
    w13_hf = torch.randn((num_experts, 2 * inter, hidden), dtype=torch.bfloat16) * 0.25
    w2_hf = torch.randn((num_experts, hidden, inter), dtype=torch.bfloat16) * 0.25
    unembed_padded = torch.randn((128, hidden), dtype=torch.bfloat16)

    q13, s13 = quantize_bf16_to_mxfp8(w13_hf, interleave_dim1_output=True)
    q2, s2 = quantize_bf16_to_mxfp8(w2_hf, interleave_dim1_output=False)

    shard_path = tmp_path / "model-00001-of-00001.safetensors"
    save_file(
        {
            "model.llm.layers.0.mlp.experts.w13_weight": q13,
            "model.llm.layers.0.mlp.experts.w13_weight_scale": s13,
            "model.llm.layers.0.mlp.experts.w2_weight": q2,
            "model.llm.layers.0.mlp.experts.w2_weight_scale": s2,
            "model.llm.unembed.weight": unembed_padded,
        },
        str(shard_path),
    )

    conv = Inkling2CheckpointTensorConverter(num_hidden_layers=2, unpadded_vocab_size=100)
    # Full reference via converter.convert()
    assert conv.convert("model.llm.layers.0.mlp.experts.w13_weight", q13) is None
    res13 = conv.convert("model.llm.layers.0.mlp.experts.w13_weight_scale", s13)
    assert res13 is not None and res13.name == "model.language_model.layers.0.mlp.experts.gate_up_proj"
    ref_gate_up = res13.tensor

    assert conv.convert("model.llm.layers.0.mlp.experts.w2_weight", q2) is None
    res2 = conv.convert("model.llm.layers.0.mlp.experts.w2_weight_scale", s2)
    assert res2 is not None and res2.name == "model.language_model.layers.0.mlp.experts.down_proj"
    ref_down = res2.tensor

    res_unembed = conv.convert("model.llm.unembed.weight", unembed_padded)
    assert res_unembed is not None and res_unembed.name == "lm_head.weight"
    assert torch.equal(res_unembed.tensor, unembed_padded[:100])
    assert conv.finalize() == []

    # Verify Shard(0) and Shard(1) (both aligned and crossing midpoint!) match ref bit-for-bit.
    with safe_open(str(shard_path), framework="pt", device="cpu") as fh:
        # 1) Shard(0) expert slice [2:6]
        plan_s0 = _Mxfp8ExpertPlan(
            fused_name="model.language_model.layers.0.mlp.experts.gate_up_proj",
            weight_raw_name="model.llm.layers.0.mlp.experts.w13_weight",
            scale_raw_name="model.llm.layers.0.mlp.experts.w13_weight_scale",
            weight_file=shard_path.name,
            scale_file=shard_path.name,
            deinterleave_dim1=True,
            e_start=2,
            e_len=4,
            dim1_start=0,
            dim1_len=2 * inter,
            dim1_global=2 * inter,
            expected_full_shape=(num_experts, 2 * inter, hidden),
            expected_local_shape=(4, 2 * inter, hidden),
            dispatch_as_local_shard=True,
        )
        p_s0 = _read_ep_mxfp8_local_payload(
            fh,
            _ReadSpec(
                kind="ep_mxfp8_local",
                raw_name=plan_s0.weight_raw_name,
                bare_name=plan_s0.weight_raw_name,
                dest_name=plan_s0.fused_name,
                mxfp8_plan=plan_s0,
            ),
        )
        got_s0 = conv.dequantize_mxfp8_slice(
            p_s0.segments[0][0], p_s0.segments[0][1], deinterleave_dim1=p_s0.segments[0][2]
        )
        assert torch.equal(got_s0.view(torch.uint16), ref_gate_up[2:6].view(torch.uint16))

        # 2) Shard(1) slices across pure-gate, pure-up, and midpoint-crossing ranges
        for d0, d1 in ((0, 16), (16, 32), (32, 48), (48, 64), (24, 40)):
            plan_s1 = _Mxfp8ExpertPlan(
                fused_name="model.language_model.layers.0.mlp.experts.gate_up_proj",
                weight_raw_name="model.llm.layers.0.mlp.experts.w13_weight",
                scale_raw_name="model.llm.layers.0.mlp.experts.w13_weight_scale",
                weight_file=shard_path.name,
                scale_file=shard_path.name,
                deinterleave_dim1=True,
                e_start=4,
                e_len=4,
                dim1_start=d0,
                dim1_len=d1 - d0,
                dim1_global=2 * inter,
                expected_full_shape=(num_experts, 2 * inter, hidden),
                expected_local_shape=(4, d1 - d0, hidden),
                dispatch_as_local_shard=True,
            )
            p_s1 = _read_ep_mxfp8_local_payload(
                fh,
                _ReadSpec(
                    kind="ep_mxfp8_local",
                    raw_name=plan_s1.weight_raw_name,
                    bare_name=plan_s1.weight_raw_name,
                    dest_name=plan_s1.fused_name,
                    mxfp8_plan=plan_s1,
                ),
            )
            parts = [
                conv.dequantize_mxfp8_slice(w_seg, s_seg, deinterleave_dim1=deint)
                for w_seg, s_seg, deint in p_s1.segments
            ]
            got_s1 = parts[0] if len(parts) == 1 else torch.cat(parts, dim=1)
            assert torch.equal(
                got_s1.view(torch.uint16),
                ref_gate_up[4:8, d0:d1, :].view(torch.uint16),
            )

        # 3) Dense unpad local slice for model.llm.unembed.weight -> lm_head.weight [100, 64]
        dt_unembed = _DTensorShardPlan(
            global_shape=(100, hidden),
            local_shape=(25, hidden),
            dim_offsets=(75, 0),
            dim_even=(True, True),
            sharded_dims=frozenset({0}),
            mesh_dim_names=("dp_shard",),
            is_sharded=True,
        )
        got_lm_head = _read_dense_local_slice(
            fh,
            _ReadSpec(
                kind="dense_local",
                raw_name="model.llm.unembed.weight",
                bare_name="model.llm.unembed.weight",
                dest_name="lm_head.weight",
                expected_dim0=100,
                dt_plan=dt_unembed,
            ),
        )
        assert torch.equal(got_lm_head, unembed_padded[75:100])


def test_chunked_softcapped_ce_and_log_probs_match_dense_reference() -> None:
    torch.manual_seed(11)
    hidden = torch.randn((2, 11, 32), dtype=torch.bfloat16, requires_grad=True)
    hidden_ref = hidden.detach().clone().requires_grad_(True)
    lm_head = nn.Linear(32, 64, bias=False, dtype=torch.bfloat16)
    lm_head_ref = nn.Linear(32, 64, bias=False, dtype=torch.bfloat16)
    lm_head_ref.weight.data.copy_(lm_head.weight.data)

    labels = torch.randint(0, 64, (2, 11))
    labels[0, 3] = -100
    labels[1, 0] = -100
    softcap = 30.0

    # Reference unchunked softcapped CE
    logits_ref = torch.tanh(lm_head_ref(hidden_ref).float() / softcap) * softcap
    loss_ref = torch.nn.functional.cross_entropy(
        logits_ref[:, :-1, :].reshape(-1, 64),
        labels[:, 1:].reshape(-1),
        ignore_index=-100,
    )
    loss_ref.backward()

    loss_chunked = _chunked_softcapped_ce_loss(
        hidden, lm_head, softcap, labels=labels, chunk_size=4
    )
    loss_chunked.backward()

    assert torch.allclose(loss_chunked, loss_ref, atol=1e-6, rtol=1e-6)
    assert torch.allclose(hidden.grad.float(), hidden_ref.grad.float(), atol=1e-4, rtol=1e-4)
    # BF16 weight.grad accumulates per chunk (1-ULP BF16 rounding); verify <= 1e-3 diff.
    assert torch.allclose(lm_head.weight.grad.float(), lm_head_ref.weight.grad.float(), atol=1e-3, rtol=1e-2)

    # Chunked log_probs & entropy parity
    with torch.no_grad():
        lp_chunk, ent_chunk = _chunked_softcapped_log_probs(
            hidden.detach(), lm_head, softcap, labels=labels, chunk_size=5
        )
        shifted = torch.nn.functional.pad(labels[:, 1:], (0, 1), value=-100)
        log_probs_all = torch.log_softmax(logits_ref.detach(), dim=-1)
        probs_all = torch.softmax(logits_ref.detach(), dim=-1)
        valid = shifted != -100
        ref_lp = torch.where(
            valid,
            log_probs_all.gather(-1, shifted.clamp(min=0).unsqueeze(-1)).squeeze(-1),
            torch.zeros_like(lp_chunk),
        )
        ref_ent = torch.where(
            valid,
            -(probs_all * log_probs_all).sum(dim=-1),
            torch.zeros_like(ent_chunk),
        )
        assert torch.allclose(lp_chunk, ref_lp, atol=1e-6, rtol=1e-6)
        assert torch.allclose(ent_chunk, ref_ent, atol=1e-6, rtol=1e-6)


def test_shrink_config_dict_inkling2_tier_a_and_tier_b() -> None:
    cfg = _synthetic_inkling2_config_dict()

    # Tier-B: 6L = 1 exact AttnRes block (5 local + 1 global), full width + full 23L ViT
    tier_b = shrink_config_dict(cfg, num_layers=6, strip_quantization=True)
    tc_b = tier_b["text_config"]
    assert tc_b["num_hidden_layers"] == 6
    assert tc_b["local_layer_ids"] == [0, 1, 2, 3, 4]
    assert tc_b["hidden_size"] == 4608
    assert tc_b["n_routed_experts"] == 384
    assert tier_b["vision_config"]["num_hidden_layers"] == 23
    assert "quantization_config" not in tier_b
    assert "mtp_config" not in tier_b

    # Tier-A: 6L with 2 AttnRes blocks (block_size=3 -> local [0,1,3,4], global [2,5])
    tier_a = shrink_config_dict(
        cfg,
        num_layers=6,
        attn_res_block_size=3,
        hidden_size=512,
        intermediate_size=256,
        num_attention_heads=8,
        num_kv_heads=2,
        num_experts=16,
        vision_layers=2,
        vision_hidden_size=256,
        vocab_size=4096,
        strip_quantization=True,
    )
    tc_a = tier_a["text_config"]
    assert tc_a["num_hidden_layers"] == 6
    assert tc_a["n_layers_per_attn_res_block"] == 3
    assert tc_a["local_layer_ids"] == [0, 1, 3, 4]
    assert tc_a["hidden_size"] == 512
    assert tc_a["intermediate_size"] == 256
    assert tc_a["num_attention_heads"] == 8
    assert tc_a["swa_num_attention_heads"] == 8
    assert tc_a["num_key_value_heads"] == 2
    assert tc_a["swa_num_key_value_heads"] == 2
    assert tc_a["n_routed_experts"] == 16
    assert tc_a["vocab_size"] == 4096
    assert tc_a["unpadded_vocab_size"] == 4096
    assert tier_a["vision_config"]["num_hidden_layers"] == 2
    assert tier_a["vision_config"]["hidden_size"] == 256


def test_offline_dequant_cli_round_trip(tmp_path: Path) -> None:
    torch.manual_seed(13)
    in_dir = tmp_path / "mxfp8_in"
    out_dir = tmp_path / "bf16_out"
    in_dir.mkdir()
    (in_dir / "config.json").write_text(
        json.dumps(
            shrink_config_dict(
                _synthetic_inkling2_config_dict(),
                num_layers=2,
                hidden_size=64,
                intermediate_size=32,
                num_experts=4,
                vocab_size=128,
            )
        ),
        encoding="utf-8",
    )
    (in_dir / "tiktoken").mkdir()
    (in_dir / "tiktoken" / "tokenizer.model").write_text("dummy\n", encoding="utf-8")

    w13 = torch.randn((4, 64, 64), dtype=torch.bfloat16) * 0.2
    w2 = torch.randn((4, 64, 32), dtype=torch.bfloat16) * 0.2
    q13, s13 = quantize_bf16_to_mxfp8(w13, interleave_dim1_output=True)
    q2, s2 = quantize_bf16_to_mxfp8(w2, interleave_dim1_output=False)
    unembed = torch.randn((128, 64), dtype=torch.bfloat16)

    s1 = "model-00001-of-00002.safetensors"
    s2_file = "model-00002-of-00002.safetensors"
    save_file(
        {
            "model.llm.layers.0.mlp.experts.w13_weight": q13,
            "model.llm.layers.0.mlp.experts.w13_weight_scale": s13,
            "model.llm.layers.0.mlp.experts.w2_weight": q2,
            "model.llm.layers.0.mlp.experts.w2_weight_scale": s2,
        },
        str(in_dir / s1),
    )
    save_file(
        {
            "model.llm.layers.1.mlp.experts.w13_weight": q13,
            "model.llm.layers.1.mlp.experts.w13_weight_scale": s13,
            "model.llm.unembed.weight": unembed,
            "mtp.fuse_weight": torch.zeros((64, 64), dtype=torch.bfloat16),
        },
        str(in_dir / s2_file),
    )
    (in_dir / "model.safetensors.index.json").write_text(
        json.dumps(
            {
                "metadata": {"total_size": 0},
                "weight_map": {
                    "model.llm.layers.0.mlp.experts.w13_weight": s1,
                    "model.llm.layers.0.mlp.experts.w13_weight_scale": s1,
                    "model.llm.layers.0.mlp.experts.w2_weight": s1,
                    "model.llm.layers.0.mlp.experts.w2_weight_scale": s1,
                    "model.llm.layers.1.mlp.experts.w13_weight": s2_file,
                    "model.llm.layers.1.mlp.experts.w13_weight_scale": s2_file,
                    "model.llm.unembed.weight": s2_file,
                    "mtp.fuse_weight": s2_file,
                },
            }
        ),
        encoding="utf-8",
    )

    proc = subprocess.run(
        [
            sys.executable,
            str(REPO_ROOT / "tools" / "checkpoints" / "dequant_inkling2_mxfp8.py"),
            "--input-dir",
            str(in_dir),
            "--output-dir",
            str(out_dir),
            "--max-layers",
            "1",
            "--workers",
            "2",
        ],
        cwd=REPO_ROOT,
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc.returncode == 0, proc.stderr
    payload = json.loads(proc.stdout)
    assert payload["ok"] is True
    assert payload["mxfp8_pairs_dequantized"] == 2
    assert (out_dir / "tiktoken" / "tokenizer.model").is_file()
    out_cfg = json.loads((out_dir / "config.json").read_text(encoding="utf-8"))
    assert "quantization_config" not in out_cfg
    assert "mtp_config" not in out_cfg
    assert out_cfg["text_config"]["num_hidden_layers"] == 1
    out_idx = json.loads((out_dir / "model.safetensors.index.json").read_text(encoding="utf-8"))
    assert set(out_idx["weight_map"].keys()) == {
        "model.language_model.layers.0.mlp.experts.gate_up_proj",
        "model.language_model.layers.0.mlp.experts.down_proj",
        "lm_head.weight",
    }


def test_live_veomni_inkling2_registration_mxfp8_load_and_forward(tmp_path: Path) -> None:
    if not (_HAS_INKLING2 and _HAS_VEOMNI):
        pytest.skip("transformers.models.inkling2 is not installed in this environment")

    status = register_inkling2_veomni_modeling()
    assert status["veomni_registry_inkling2"] is True

    # Build a tiny authentic MXFP8 checkpoint via build_tiny_checkpoint.py CLI.
    src_cfg_dir = tmp_path / "src_cfg"
    src_cfg_dir.mkdir()
    (src_cfg_dir / "config.json").write_text(
        json.dumps(_synthetic_inkling2_config_dict()), encoding="utf-8"
    )
    mxfp8_dir = tmp_path / "tiny_mxfp8"
    proc = subprocess.run(
        [
            sys.executable,
            str(REPO_ROOT / "tools" / "checkpoints" / "build_tiny_checkpoint.py"),
            "--from-config",
            str(src_cfg_dir),
            "--output-dir",
            str(mxfp8_dir),
            "--num-layers",
            "2",
            "--attn-res-block-size",
            "2",
            "--hidden-size",
            "64",
            "--intermediate-size",
            "32",
            "--num-attention-heads",
            "4",
            "--num-kv-heads",
            "2",
            "--num-experts",
            "4",
            "--vision-layers",
            "1",
            "--vision-hidden-size",
            "32",
            "--vocab-size",
            "128",
            "--format",
            "mxfp8",
        ],
        cwd=REPO_ROOT,
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc.returncode == 0, proc.stderr
    assert (mxfp8_dir / "hf_quant_config.json").is_file()
    assert (mxfp8_dir / "model.safetensors.index.json").is_file()

    # Load through VeOmni's own build_foundation_model + load_model_weights with sdpa requested!
    from veomni.arguments import OpsImplementationConfig
    from veomni.models.auto import build_foundation_model
    from veomni.models.checkpoint.weights import load_model_weights

    ops_cfg = OpsImplementationConfig(
        attn_implementation="sdpa",
        moe_implementation="eager",
        cross_entropy_loss_implementation="eager",
        rms_norm_implementation="eager",
        gated_mlp_implementation="eager",
        rotary_pos_emb_implementation="eager",
        rotary_pos_emb_vision_implementation="eager",
        load_balancing_loss_implementation="eager",
        rms_norm_gated_implementation="eager",
        causal_conv1d_implementation="eager",
        chunk_gated_delta_rule_implementation="eager",
        qsa_attention_implementation="eager",
        dsa_indexer_implementation="eager",
        dsa_attention_implementation="eager",
        mhc_implementation="eager",
        kv_round_implementation="none",
    )
    model = build_foundation_model(
        str(mxfp8_dir),
        weights_path=None,
        torch_dtype="bfloat16",
        init_device="meta",
        ops_implementation=ops_cfg,
    )
    assert model.config.text_config._attn_implementation == "eager"
    assert model.model.vision_tower.config._attn_implementation == "sdpa"
    plan = model.get_parallel_plan()
    assert "ep" in plan.extra_parallel_plan
    assert set(plan.extra_parallel_plan["ep"].keys()) == {
        "model.language_model.layers.*.mlp.experts.gate_up_proj",
        "model.language_model.layers.*.mlp.experts.down_proj",
    }
    assert len(model.get_ignore_modules_in_mixed_precision()) == 3

    load_model_weights(model, str(mxfp8_dir), init_device="cpu")

    # Verify fast_stream_load produces a 100% bit-identical state_dict on the same MXFP8 checkpoint.
    from invariant_kernel.integrations.veomni.fast_stream_load import (
        load_model_weights_ep_sharded_fast,
    )

    model_fast = build_foundation_model(
        str(mxfp8_dir),
        weights_path=None,
        torch_dtype="bfloat16",
        init_device="meta",
        ops_implementation=ops_cfg,
    )
    load_model_weights_ep_sharded_fast(model_fast, str(mxfp8_dir), init_device="cpu")
    sd_ref = model.state_dict()
    sd_fast = model_fast.state_dict()
    assert set(sd_ref.keys()) == set(sd_fast.keys())
    for k in sd_ref:
        assert torch.equal(sd_ref[k], sd_fast[k]), f"Mismatch on {k}"

    freeze_audit = freeze_inkling2_vision_tower(model)
    assert freeze_audit["frozen_vision_tower_parameters"] > 0
    assert freeze_audit["trainable_vision_tower_parameters"] == 0

    # Verify forward + chunked softcapped CE + return_log_probs work on CPU.
    input_ids = torch.randint(0, 100, (1, 8))
    labels = input_ids.clone()
    out_logits = model(input_ids=input_ids)
    assert out_logits.logits.shape == (1, 8, model.config.text_config.unpadded_vocab_size)
    assert torch.isfinite(out_logits.logits).all()

    out_loss = model(input_ids=input_ids, labels=labels)
    assert out_loss.loss is not None and torch.isfinite(out_loss.loss)
    assert out_loss.logits is None

    out_lp = model(input_ids=input_ids, labels=labels, return_log_probs=True)
    assert out_lp.fused_linear_aux is not None
    assert out_lp.fused_linear_aux.log_probs.shape == (1, 8)
    assert torch.isfinite(out_lp.fused_linear_aux.log_probs).all()


# ---------------------------------------------------------------------------
# Mixed NVFP4 (L0..39) + MXFP8 (L40..47) Streaming Loader & Tokenizer Tests
# ---------------------------------------------------------------------------


def _reference_dequantize_nvfp4(
    weight_u8: torch.Tensor,
    scale_e4m3: torch.Tensor,
    amax: torch.Tensor,
    outer_scale_denominator: torch.Tensor,
    *,
    deinterleave: bool = False,
) -> torch.Tensor:
    """Bit-exact reference matching upstream vllm/models/inkling2/nvidia/ops/nvfp4.py & moe.py:213."""
    e2m1 = torch.tensor(
        [0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0, -0.0, -0.5, -1.0, -1.5, -2.0, -3.0, -4.0, -6.0],
        dtype=torch.float32,
    )
    low = e2m1[(weight_u8 & 0x0F).to(torch.int64)]
    high = e2m1[((weight_u8 >> 4) & 0x0F).to(torch.int64)]
    unpacked = torch.stack((low, high), dim=-1).reshape(*weight_u8.shape[:-1], -1)
    blocks = unpacked.reshape(*weight_u8.shape[:-1], scale_e4m3.shape[-1], 16)
    global_scale = amax.to(torch.float32) / outer_scale_denominator.reshape(()).to(torch.float32)
    while global_scale.ndim < blocks.ndim:
        global_scale = global_scale.unsqueeze(-1)
    out = ((blocks * scale_e4m3.to(torch.float32).unsqueeze(-1)) * global_scale).reshape(
        *weight_u8.shape[:-1], -1
    ).to(torch.bfloat16)
    if deinterleave:
        out = deinterleave_dim1(out)
    return out


@pytest.mark.trainer
@pytest.mark.contract
def test_nvfp4_dequantize_exact_reference_and_chunk_invariance() -> None:
    """dequantize_nvfp4_to_bf16 matches upstream nibble/scale formula bitwise across chunk sizes."""
    from invariant_kernel.kernels.common.fp8.mxfp8 import (
        NVFP4_OUTER_SCALE_DENOMINATOR as INKLING2_NVFP4_OUTER_SCALE_DENOMINATOR,
        dequantize_nvfp4_to_bf16,
    )

    gen = torch.Generator().manual_seed(20261207)
    # Cover every possible uint8 nibble pair (0..255) across 12 experts, N=24, K=64 (packed K/2=32).
    w_u8 = torch.randint(0, 256, (12, 24, 32), dtype=torch.uint8, generator=gen)
    scale_e4m3 = (
        torch.empty((12, 24, 4), dtype=torch.float32)
        .uniform_(0.25, 256.0, generator=gen)
        .to(torch.float8_e4m3fn)
    )
    amax = torch.empty((12,), dtype=torch.float32).uniform_(0.05, 1.5, generator=gen)
    denom = torch.tensor([INKLING2_NVFP4_OUTER_SCALE_DENOMINATOR], dtype=torch.float32)

    for deint in (False, True):
        ref = _reference_dequantize_nvfp4(w_u8, scale_e4m3, amax, denom, deinterleave=deint)
        full = dequantize_nvfp4_to_bf16(
            w_u8, scale_e4m3, amax, denom, deinterleave_dim1=deint, expert_chunk_size=0
        )
        chunked = dequantize_nvfp4_to_bf16(
            w_u8, scale_e4m3, amax, denom, deinterleave_dim1=deint, expert_chunk_size=5
        )
        assert full.shape == (12, 24, 64) and full.dtype is torch.bfloat16
        assert torch.equal(full, ref), f"Bitwise mismatch vs reference (deint={deint})"
        assert torch.equal(chunked, ref), f"Chunked mismatch vs reference (deint={deint})"


@pytest.mark.trainer
@pytest.mark.contract
def test_inkling2_converter_mixed_nvfp4_and_mxfp8_and_index_mapping() -> None:
    """Inkling2CheckpointTensorConverter handles 4-tensor NVFP4 (any arrival order) + 2-tensor MXFP8."""
    from invariant_kernel.kernels.common.fp8.mxfp8 import (
        dequantize_mxfp8_to_bf16,
        quantize_bf16_to_mxfp8,
    )

    conv = Inkling2CheckpointTensorConverter(num_hidden_layers=48, unpadded_vocab_size=200058)
    gen = torch.Generator().manual_seed(77)

    # Layer 0 (NVFP4, out-of-order: amax & denom arrive before weight & scale)
    w13_u8 = torch.randint(0, 256, (4, 16, 32), dtype=torch.uint8, generator=gen)
    s13_e4m3 = torch.empty((4, 16, 4)).uniform_(0.5, 64.0, generator=gen).to(torch.float8_e4m3fn)
    amax13 = torch.tensor([0.2, 0.4, 0.6, 0.8], dtype=torch.float32)
    denom13 = torch.tensor([2688.0], dtype=torch.float32)

    assert conv.convert("model.llm.layers.0.mlp.experts.w13_weight_amax", amax13) is None
    assert (
        conv.convert("model.llm.layers.0.mlp.experts.w13_weight_outer_scale_denominator", denom13)
        is None
    )
    assert conv.convert("model.llm.layers.0.mlp.experts.w13_weight_scale", s13_e4m3) is None
    emitted_nvfp4 = conv.convert("model.llm.layers.0.mlp.experts.w13_weight", w13_u8)
    assert emitted_nvfp4 is not None
    assert emitted_nvfp4.name == "model.language_model.layers.0.mlp.experts.gate_up_proj"
    ref_nvfp4 = _reference_dequantize_nvfp4(w13_u8, s13_e4m3, amax13, denom13, deinterleave=True)
    assert torch.equal(emitted_nvfp4.tensor, ref_nvfp4)

    # Layer 40 (MXFP8)
    w2_bf16 = torch.randn((4, 16, 64), dtype=torch.bfloat16, generator=gen)
    w2_fp8, w2_ue8m0 = quantize_bf16_to_mxfp8(w2_bf16)
    assert conv.convert("model.llm.layers.40.mlp.experts.w2_weight_scale", w2_ue8m0) is None
    emitted_mxfp8 = conv.convert("model.llm.layers.40.mlp.experts.w2_weight", w2_fp8)
    assert emitted_mxfp8 is not None
    assert emitted_mxfp8.name == "model.language_model.layers.40.mlp.experts.down_proj"
    assert torch.equal(emitted_mxfp8.tensor, dequantize_mxfp8_to_bf16(w2_fp8, w2_ue8m0))
    assert conv.finalize() == []

    # Index mapping drops *_weight_amax and *_weight_outer_scale_denominator companion keys cleanly.
    raw_idx = {
        "model.llm.layers.0.mlp.experts.w13_weight": 2,
        "model.llm.layers.0.mlp.experts.w13_weight_scale": 2,
        "model.llm.layers.0.mlp.experts.w13_weight_amax": 1,
        "model.llm.layers.0.mlp.experts.w13_weight_outer_scale_denominator": 1,
        "model.llm.layers.40.mlp.experts.w2_weight": 21,
        "model.llm.layers.40.mlp.experts.w2_weight_scale": 21,
    }
    mapped = convert_inkling2_fqn_to_index_mapping(raw_idx)
    assert mapped == {
        "model.language_model.layers.0.mlp.experts.gate_up_proj": 2,
        "model.language_model.layers.40.mlp.experts.down_proj": 21,
    }


@pytest.mark.trainer
@pytest.mark.contract
def test_fast_stream_load_cross_shard_nvfp4_ep_fsdp_1_and_4_shard1_exact(tmp_path: Path) -> None:
    """Cross-shard NVFP4 streaming matches full dequant bitwise for both ep_fsdp=1 and Shard(1) ep_fsdp=4."""
    from safetensors.torch import save_file
    from invariant_kernel.integrations.veomni.fast_stream_load import (
        _Mxfp8ExpertPlan,
        _ReadSpec,
        _read_ep_mxfp8_local_payload,
    )

    gen = torch.Generator().manual_seed(99)
    e_global, dim1_global, k_full = 8, 32, 64  # w13 interleaved [8, 32, 64] -> packed [8, 32, 32]
    w13_u8 = torch.randint(0, 256, (e_global, dim1_global, k_full // 2), dtype=torch.uint8, generator=gen)
    s13_e4m3 = (
        torch.empty((e_global, dim1_global, k_full // 16))
        .uniform_(0.5, 32.0, generator=gen)
        .to(torch.float8_e4m3fn)
    )
    amax13 = torch.empty((e_global,), dtype=torch.float32).uniform_(0.1, 1.0, generator=gen)
    denom13 = torch.tensor([2688.0], dtype=torch.float32)

    # Mirror nas-4 layout: amax + denom in shard 1, weight + scale in shard 2.
    shard1 = tmp_path / "model-00001-of-00002.safetensors"
    shard2 = tmp_path / "model-00002-of-00002.safetensors"
    save_file(
        {
            "model.llm.layers.0.mlp.experts.w13_weight_amax": amax13,
            "model.llm.layers.0.mlp.experts.w13_weight_outer_scale_denominator": denom13,
        },
        str(shard1),
    )
    save_file(
        {
            "model.llm.layers.0.mlp.experts.w13_weight": w13_u8,
            "model.llm.layers.0.mlp.experts.w13_weight_scale": s13_e4m3,
        },
        str(shard2),
    )

    full_ref = _reference_dequantize_nvfp4(w13_u8, s13_e4m3, amax13, denom13, deinterleave=True)
    conv = Inkling2CheckpointTensorConverter(num_hidden_layers=2, unpadded_vocab_size=128)

    from safetensors import safe_open

    # Case A: ep_fsdp=1 (EP=2, full dim1) and Case B: ep_fsdp=4 Shard(1) (4 dim1 ranks covering gate & up).
    for ep_rank in range(2):
        e0, e_len = ep_rank * 4, 4
        for ep_fsdp in (1, 4):
            d_len = dim1_global // ep_fsdp
            for f_rank in range(ep_fsdp):
                d0 = f_rank * d_len
                plan = _Mxfp8ExpertPlan(
                    fused_name="model.language_model.layers.0.mlp.experts.gate_up_proj",
                    weight_raw_name="model.llm.layers.0.mlp.experts.w13_weight",
                    scale_raw_name="model.llm.layers.0.mlp.experts.w13_weight_scale",
                    weight_file=shard2.name,
                    scale_file=shard2.name,
                    deinterleave_dim1=True,
                    e_start=e0,
                    e_len=e_len,
                    dim1_start=d0,
                    dim1_len=d_len,
                    dim1_global=dim1_global,
                    expected_full_shape=(e_global, dim1_global, k_full),
                    expected_local_shape=(e_len, d_len, k_full),
                    dispatch_as_local_shard=True,
                    amax_raw_name="model.llm.layers.0.mlp.experts.w13_weight_amax",
                    amax_file=shard1.name,
                    outer_scale_denom_raw_name="model.llm.layers.0.mlp.experts.w13_weight_outer_scale_denominator",
                    outer_scale_denom_file=shard1.name,
                )
                spec = _ReadSpec(
                    kind="ep_mxfp8_local",
                    raw_name=plan.weight_raw_name,
                    bare_name=plan.weight_raw_name,
                    dest_name=plan.fused_name,
                    mxfp8_plan=plan,
                    scale_file_path=str(shard2),
                    amax_file_path=str(shard1),
                    outer_scale_denom_file_path=str(shard1),
                )
                with safe_open(str(shard2), framework="pt", device="cpu") as f_w:
                    payload = _read_ep_mxfp8_local_payload(f_w, spec)
                parts = [
                    conv.dequantize_mxfp8_slice(
                        w_seg,
                        s_seg,
                        weight_amax=payload.amax,
                        outer_scale_denominator=payload.outer_scale_denominator,
                        deinterleave_dim1=seg_deint,
                    )
                    for w_seg, s_seg, seg_deint in payload.segments
                ]
                local_bf16 = parts[0] if len(parts) == 1 else torch.cat(parts, dim=1)
                expected_slice = full_ref[e0 : e0 + e_len, d0 : d0 + d_len, :]
                assert torch.equal(local_bf16, expected_slice), (
                    f"Shard mismatch ep_rank={ep_rank} ep_fsdp={ep_fsdp} f_rank={f_rank}"
                )


@pytest.mark.trainer
@pytest.mark.contract
def test_vllm_inkling2_nvfp4_policy_and_expert_load_weights(tmp_path: Path) -> None:
    """vLLM inkling2_fp8_policy detects quant_method='inkling2' and Inkling2InvariantExperts loads NVFP4."""
    from types import SimpleNamespace
    from invariant_kernel.integrations.vllm.inkling2.config import inkling2_fp8_policy
    from invariant_kernel.integrations.vllm.inkling2.moe import Inkling2InvariantExperts

    # 1. Policy detects hf_quant_config.json quant_method="inkling2" when config.json has quantization_config=None.
    (tmp_path / "hf_quant_config.json").write_text(
        json.dumps({"quant_method": "inkling2", "model": {"parameter_groups": []}}),
        encoding="utf-8",
    )
    fake_vllm_cfg = SimpleNamespace(
        additional_config={},
        quant_config=None,
        model_config=SimpleNamespace(model=str(tmp_path), hf_config=SimpleNamespace()),
    )
    assert inkling2_fp8_policy(fake_vllm_cfg) == (True, True)

    # 2. Inkling2InvariantExperts loads 4-tensor NVFP4 w13/w2 in arbitrary order with EP=2 slicing.
    gen = torch.Generator().manual_seed(123)
    w13_u8 = torch.randint(0, 256, (4, 32, 32), dtype=torch.uint8, generator=gen)
    s13_e4m3 = torch.empty((4, 32, 4)).uniform_(0.5, 16.0, generator=gen).to(torch.float8_e4m3fn)
    amax13 = torch.tensor([0.2, 0.3, 0.4, 0.5], dtype=torch.float32)
    denom = torch.tensor([2688.0], dtype=torch.float32)

    w2_u8 = torch.randint(0, 256, (4, 64, 8), dtype=torch.uint8, generator=gen)
    s2_e4m3 = torch.empty((4, 64, 1)).uniform_(0.5, 16.0, generator=gen).to(torch.float8_e4m3fn)
    amax2 = torch.tensor([0.1, 0.25, 0.5, 0.75], dtype=torch.float32)

    experts = Inkling2InvariantExperts(
        num_experts=4,
        hidden_size=64,
        intermediate_size=16,
        ep_rank=1,
        ep_size=2,
        fp8_w8a8=False,
    )
    loaded = experts.load_weights(
        [
            ("w13_weight_amax", amax13),
            ("w13_weight_outer_scale_denominator", denom),
            ("w13_weight_scale", s13_e4m3),
            ("w13_weight", w13_u8),
            ("w2_weight", w2_u8),
            ("w2_weight_outer_scale_denominator", denom),
            ("w2_weight_amax", amax2),
            ("w2_weight_scale", s2_e4m3),
        ]
    )
    assert loaded == {"gate_up_proj", "down_proj"}
    assert experts._pending_mxfp8 == {}
    ref_w13 = _reference_dequantize_nvfp4(w13_u8[2:4], s13_e4m3[2:4], amax13[2:4], denom, deinterleave=True)
    ref_w2 = _reference_dequantize_nvfp4(w2_u8[2:4], s2_e4m3[2:4], amax2[2:4], denom, deinterleave=False)
    assert experts.gate_up_proj is not None and torch.equal(experts.gate_up_proj.data, ref_w13)
    assert experts.down_proj is not None and torch.equal(experts.down_proj.data, ref_w2)


@pytest.mark.trainer
@pytest.mark.contract
def test_inkling2_tokenizer_eos_and_pad_fallback() -> None:
    """normalize_inkling2_tokenizer_special_tokens fills missing eos/pad from config without touching set ones."""
    from types import SimpleNamespace
    from invariant_kernel.integrations.veomni.inkling2 import (
        normalize_inkling2_tokenizer_special_tokens,
    )

    class _FakeTok:
        def __init__(self, eos_tok=None, eos_id=None, pad_tok=None, pad_id=None) -> None:
            self._eos_tok = eos_tok
            self._eos_id = eos_id
            self._pad_tok = pad_tok
            self._pad_id = pad_id
            self.unk_token_id = None
            self._id_to_tok = {
                200006: "<|content_model_end_sampling|>",
                199999: "<|endoftext|>",
            }
            self._tok_to_id = {v: k for k, v in self._id_to_tok.items()}

        @property
        def eos_token(self):
            return self._eos_tok

        @eos_token.setter
        def eos_token(self, v):
            self._eos_tok = v
            self._eos_id = self._tok_to_id.get(v)

        @property
        def eos_token_id(self):
            return self._eos_id

        @eos_token_id.setter
        def eos_token_id(self, v):
            self._eos_id = v

        @property
        def pad_token(self):
            return self._pad_tok

        @pad_token.setter
        def pad_token(self, v):
            self._pad_tok = v
            self._pad_id = self._tok_to_id.get(v)

        @property
        def pad_token_id(self):
            return self._pad_id

        @pad_token_id.setter
        def pad_token_id(self, v):
            self._pad_id = v

        def convert_ids_to_tokens(self, tid: int):
            return self._id_to_tok.get(tid)

        def convert_tokens_to_ids(self, tok: str):
            return self._tok_to_id.get(tok)

    ink_cfg = SimpleNamespace(model_type="inkling2", eos_token_id=200006)
    tok = _FakeTok()
    normalize_inkling2_tokenizer_special_tokens(tok, config=ink_cfg)
    assert tok.eos_token == "<|content_model_end_sampling|>"
    assert tok.eos_token_id == 200006
    assert tok.pad_token == "<|endoftext|>"
    assert tok.pad_token_id == 199999

    # Non-Inkling-2 config is left completely untouched.
    other_tok = _FakeTok()
    other_cfg = SimpleNamespace(model_type="qwen3_5", eos_token_id=151645)
    normalize_inkling2_tokenizer_special_tokens(other_tok, config=other_cfg)
    assert other_tok.eos_token_id is None and other_tok.pad_token_id is None
