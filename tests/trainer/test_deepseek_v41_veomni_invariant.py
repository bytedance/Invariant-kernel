# Copyright (c) 2026 ByteDance Ltd. and/or its affiliates
# SPDX-License-Identifier: MIT

"""CPU & 1-GPU B200 invariant tests for DeepSeek-V4.1-Flash HF/Transformers + VeOmni integration."""

from __future__ import annotations

import ast
import contextlib
import json
from pathlib import Path
from typing import Any

import pytest
import torch
from safetensors import safe_open
from safetensors.torch import save_file

from invariant_kernel.integrations.transformers.deepseek_v41 import (
    DEEPSEEK_V41_IMAGE_TOKEN_ID,
    DEEPSEEK_V41_VOCAB_SIZE,
    DeepseekV41Config,
    DeepseekV41ForCausalLM,
    attach_deepseek_v41_engram_token_map,
    DeepseekV41TextConfig,
    DeepseekV41VisionConfig,
    ScoringRequest,
    deepseek_v41_fp32_parameters,
    ensure_meta_deepseek_v41_fp32_params,
    install_deepseek_v41_hf_forward,
    is_deepseek_v41_config,
    is_deepseek_v41_fp32_buffer_name,
    is_deepseek_v41_fp32_param_name,
    is_deepseek_v41_fp32_state_name,
    is_deepseek_v41_frozen_param_name,
    prepare_rows,
)
from invariant_kernel.integrations.veomni.deepseek_v41 import (
    apply_deepseek_v41_veomni_verl_patches,
    build_deepseek_v41_veomni_eager_ops_config,
    deepseek_v41_moe_param_handler,
    deepseek_v41_sleep_preserve_patterns,
    install_deepseek_v41_veomni_forward,
    _normalize_dsv41_refit_name,
)
from invariant_kernel.integrations.veomni.deepseek_v41_modeling import (
    DeepseekV41CheckpointTensorConverter,
    convert_deepseek_v41_checkpoint_key,
    convert_deepseek_v41_fqn_to_index_mapping,
    dequantize_dsv41_fp8_blockwise,
    dequantize_dsv41_mxfp4_blockwise,
    get_deepseek_v41_parallel_plan,
    is_deepseek_v41_mtp_key,
    quantize_dsv41_fp8_blockwise,
    quantize_dsv41_mxfp4_blockwise,
    register_deepseek_v41_veomni_modeling,
    revert_deepseek_v41_checkpoint_key,
)
from invariant_kernel.kernels.common.arch import is_sm100

REPO_ROOT = Path(__file__).resolve().parents[2]
TIERB_MODEL_DIR = Path("./models/DeepSeek-V4.1-Flash-tierB-6L")


def _require_sm100() -> torch.device:
    if not torch.cuda.is_available() or not is_sm100(torch.device("cuda", 0)):
        pytest.skip("SM100 CUDA required")
    return torch.device("cuda", 0)


def _tiny_dsv41_config(
    *,
    fp8_aligned: bool = True,
    with_vision: bool = True,
    vocab_size: int = 512,
    engram_num_embeddings: int = 460,
) -> DeepseekV41Config:
    """Build a 4-layer Tier-A DeepSeek-V4.1 config exercising every architectural mechanism."""
    hidden = 512 if fp8_aligned else 256
    q_lora = 256 if fp8_aligned else 128
    o_lora = 128
    o_groups = 4 if fp8_aligned else 2
    moe_inter = 256 if fp8_aligned else 128
    text_cfg = DeepseekV41TextConfig(
        vocab_size=vocab_size,
        hidden_size=hidden,
        moe_intermediate_size=moe_inter,
        shared_expert_intermediate_size=moe_inter,
        num_hidden_layers=4,
        num_attention_heads=8,
        num_key_value_heads=1,
        head_dim=512,
        qk_rope_head_dim=64,
        q_lora_rank=q_lora,
        o_lora_rank=o_lora,
        o_groups=o_groups,
        swiglu_limit=10.0,
        rms_norm_eps=1e-20,
        n_routed_experts=16,
        n_shared_experts=1,
        num_experts_per_tok=6,
        routed_scaling_factor=1.5,
        sliding_window=16,
        compress_ratios=[0, 0, 2, 1],
        compress_rope_theta=160000.0,
        kv_source_layer_ids=[2, 3],
        index_source_layer_ids=[2, 3],
        index_n_heads=4,
        index_head_dim=128,
        index_topk=16,
        candidate_source_layer_id=3,
        candidate_topk_blocks=16,
        candidate_block_size=4,
        hc_mult=4,
        hc_sinkhorn_iters=20,
        hc_eps=1e-6,
        engram_layer_ids=[1],
        engram_num_embeddings=[engram_num_embeddings],
        engram_max_ngram_size=4,
        engram_vocab_size=16,
        engram_n_heads=4,
        engram_head_dim=64,
        engram_pad_token_id=2,
        engram_compressed_vocab_size=vocab_size,
        vision_enabled=with_vision,
        image_token_id=vocab_size - 2,
    )
    vis_cfg = (
        DeepseekV41VisionConfig(
            num_hidden_layers=2,
            hidden_size=128,
            num_attention_heads=4,
            intermediate_size=256,
            patch_size=14,
            rope_theta=10000.0,
            downsample_ratio=3,
        )
        if with_vision
        else None
    )
    return DeepseekV41Config(
        text_config=text_cfg,
        vision_config=vis_cfg,
        image_token_id=vocab_size - 2,
    )


def _init_deterministic_tiny_model(
    cfg: DeepseekV41Config,
    *,
    seed: int = 1234,
    device: torch.device,
) -> DeepseekV41ForCausalLM:
    torch.manual_seed(seed)
    model = DeepseekV41ForCausalLM(cfg).to(device=device, dtype=torch.bfloat16)
    with torch.no_grad():
        for name, param in model.named_parameters():
            if is_deepseek_v41_fp32_param_name(name):
                param.data = param.data.to(torch.float32)
            if name.endswith(".attn_sink"):
                param.data.fill_(-1.0)
            elif name.endswith((".hc_attn_scale", ".hc_ffn_scale")):
                param.data.fill_(0.25)
            elif name.endswith((".hc_attn_base", ".hc_ffn_base")):
                param.data.normal_(0.0, 0.05)
        for name, buf in model.named_buffers():
            if is_deepseek_v41_fp32_buffer_name(name):
                buf.data = buf.data.to(torch.float32)
            if name.endswith(".engram.embed.weight"):
                w_fp32 = torch.randn(buf.shape, device=device, dtype=torch.float32) * 0.25
                buf.copy_(w_fp32.to(torch.float8_e4m3fn))
            elif name.endswith(".engram.embed.scale"):
                exps = torch.randint(125, 129, buf.shape, device=device, dtype=torch.uint8)
                buf.view(torch.uint8).copy_(exps)
    return model


# ---------------------------------------------------------------------------
# CPU Contracts & Loading / Converter Tests
# ---------------------------------------------------------------------------


def test_transformers_deepseek_v41_package_strictly_acyclic() -> None:
    """``integrations/transformers/deepseek_v41/`` must never import veomni, verl, or vllm."""
    pkg_dir = REPO_ROOT / "src" / "invariant_kernel" / "integrations" / "transformers" / "deepseek_v41"
    py_files = sorted(pkg_dir.glob("*.py"))
    expected_modules = {"__init__.py", "chunked_output.py", "modeling.py", "vision_render.py"}
    found_names = {p.name for p in py_files}
    assert expected_modules.issubset(found_names), (
        f"Missing expected modules in transformers/deepseek_v41: "
        f"missing={sorted(expected_modules - found_names)}, found={sorted(found_names)}"
    )
    forbidden = ("veomni", "verl", "vllm")
    violations: list[str] = []
    for path in py_files:
        tree = ast.parse(path.read_text(encoding="utf-8"), filename=str(path))
        for node in ast.walk(tree):
            if isinstance(node, ast.Import):
                for alias in node.names:
                    parts = set(alias.name.split("."))
                    if parts & set(forbidden):
                        violations.append(f"{path.name}:{node.lineno}: import {alias.name}")
            elif isinstance(node, ast.ImportFrom):
                mod = node.module or ""
                parts = set(mod.split("."))
                if parts & set(forbidden):
                    violations.append(f"{path.name}:{node.lineno}: from {mod} import ...")
    assert not violations, "Acyclicity violations:\n" + "\n".join(violations)


def test_fp32_and_frozen_predicates_contract() -> None:
    """FP32 & frozen predicates in ``transformers/deepseek_v41`` classify every parameter family cleanly."""
    expected_fp32_params = {
        "model.layers.0.attn.attn_sink",
        "model.layers.0.hc_attn_fn",
        "model.layers.0.hc_attn_base",
        "model.layers.0.hc_attn_scale",
        "model.layers.0.hc_ffn_fn",
        "model.layers.0.hc_ffn_base",
        "model.layers.0.hc_ffn_scale",
        "model.layers.0.ffn.gate.weight",
        "model.layers.0.ffn.gate.bias",
        "model.layers.0.ffn.gate.bias_vl",
    }
    expected_fp32_bufs = {
        "model.layers.0.ffn.gate.bias",
        "model.layers.0.ffn.gate.bias_vl",
        "model.rotary_emb.inv_freq",
    }
    expected_fp32_state = (expected_fp32_params | expected_fp32_bufs) - {
        "model.layers.0.ffn.gate.weight",
    }
    sample_names = [
        "model.embed.weight",
        "lm_head.weight",
        "model.norm.weight",
        "model.vision.blocks.0.wqkv.weight",
        "model.aligner.w1.weight",
        "model.image_start",
        "model.layers.0.attn.attn_sink",
        "model.layers.0.hc_attn_fn",
        "model.layers.0.hc_attn_base",
        "model.layers.0.hc_attn_scale",
        "model.layers.0.hc_ffn_fn",
        "model.layers.0.hc_ffn_base",
        "model.layers.0.hc_ffn_scale",
        "model.layers.0.ffn.gate.weight",
        "model.layers.0.ffn.gate.bias",
        "model.layers.0.ffn.gate.bias_vl",
        "model.layers.0.ffn.experts.gate_up_proj",
        "model.layers.1.engram.embed.weight",
        "model.layers.1.engram.embed.scale",
        "model.layers.1.engram.wkv.weight",
        "model.layers.1.engram.q_weight",
        "model.rotary_emb.inv_freq",
    ]
    for name in sample_names:
        assert is_deepseek_v41_fp32_param_name(name) == (name in expected_fp32_params), name
        assert is_deepseek_v41_fp32_buffer_name(name) == (name in expected_fp32_bufs), name
        assert is_deepseek_v41_fp32_state_name(name) == (name in expected_fp32_state), name
        wrapped = f"_fsdp_wrapped_module.{name}"
        assert is_deepseek_v41_fp32_state_name(wrapped) == (name in expected_fp32_state), wrapped

    assert is_deepseek_v41_frozen_param_name("model.vision.blocks.0.wqkv.weight")
    assert not is_deepseek_v41_frozen_param_name("model.aligner.w1.weight")
    assert not is_deepseek_v41_frozen_param_name("model.image_start")
    assert is_deepseek_v41_frozen_param_name("model.layers.1.engram.embed.weight")
    assert is_deepseek_v41_frozen_param_name("model.layers.1.engram.embed.scale")
    assert not is_deepseek_v41_frozen_param_name("model.layers.1.engram.wkv.weight")
    assert not is_deepseek_v41_frozen_param_name("model.layers.0.ffn.gate.bias")


def test_veomni_registration_config_and_meta_build() -> None:
    """Register ``deepseek_v41`` in HF/VeOmni/VeRL and verify meta ``build_foundation_model``."""
    from transformers import AutoConfig
    from veomni.models.auto import build_foundation_model

    status = register_deepseek_v41_veomni_modeling()
    assert status["hf_autoconfig_registered"]
    assert status["veomni_config_registry_deepseek_v41"]
    assert status["veomni_registry_deepseek_v41"]
    assert status["veomni_registry_deepseek_v41_text"]

    ops_cfg = build_deepseek_v41_veomni_eager_ops_config()
    assert ops_cfg.attn_implementation in ("eager", "veomni_eager")

    if TIERB_MODEL_DIR.is_dir():
        cfg = AutoConfig.from_pretrained(str(TIERB_MODEL_DIR))
        assert isinstance(cfg, DeepseekV41Config)
        assert is_deepseek_v41_config(cfg)
        assert cfg.num_hidden_layers == 6
        assert cfg.n_routed_experts == 384
        assert list(cfg.engram_layer_ids) == [1]
        assert cfg.vision_config is not None

        model = build_foundation_model(
            config_path=str(TIERB_MODEL_DIR),
            weights_path=None,
            torch_dtype="float32",
            attn_implementation="eager",
            ops_implementation=ops_cfg,
            init_device="meta",
        )
        assert len(model.model.layers) == 6
        ensure_meta_deepseek_v41_fp32_params(model)
        assert all(p.dtype is torch.float32 for p in deepseek_v41_fp32_parameters(model))
        plan = model.get_parallel_plan()
        ep_plan = plan.extra_parallel_plan["ep"]
        assert "model.layers.*.ffn.experts.gate_up_proj" in ep_plan
        assert "model.layers.*.ffn.experts.down_proj" in ep_plan
        census = install_deepseek_v41_veomni_forward(
            model, fp8_w8a8=True, strict=False, train_vision_projector=True
        )
        assert census["layers"] == 6
        assert census["engrams"] == 1
        assert census["moes"] == 6
        assert census["compressors"] == 2
        assert census["indexers"] == 3
        assert census["vision_blocks"] == 32
        assert census["aligners"] == 1
        assert census["fp8_linears"] > 0
        conv = model._create_checkpoint_tensor_converter(model)
        assert conv.weights_dir == str(TIERB_MODEL_DIR)
        assert conv._has_scale_keys is True
        assert conv.should_skip_without_loading("layers.1.engram.embed.weight") is True
        # Real tokenizer.json must be auto-attached even after VeOmni clears `_name_or_path`.
        assert model.model._engram_tokenizer_loaded is True
        assert int(model.model._engram_token_map.numel()) == 129_280
        assert int(model.model._engram_token_map.max().item()) < 99_092
        assert model.model.engram_pad_id == int(model.model._engram_token_map[2].item())
        # Canonical 8-leaf wo_b auto-resolution on authentic full dims (wo_b_in=8192, H=5120).
        assert model.model.layers[0].attn.wo_b._dsv41_tp_tree_leaves == 8
        with pytest.raises(FileNotFoundError):
            attach_deepseek_v41_engram_token_map(model, "/nonexistent/dsv41/tokenizer.json")


def test_fp8_32x32_and_mxfp4_1x32_dequant_0ulp_vs_veomni() -> None:
    """Verify bit-exact ``32x32`` FP8 & ``1x32`` MXFP4 dequantization vs VeOmni reference (and tierB-6L)."""
    from veomni.models.seed_omni.modules.deepseek_v41.checkpoint_tensor_converter import (
        dequant_fp4_blockwise as veomni_dequant_fp4,
        dequant_fp8_blockwise as veomni_dequant_fp8,
    )

    torch.manual_seed(7)
    w_dense = torch.randn((128, 256), dtype=torch.bfloat16)
    q_fp8, s_fp8 = quantize_dsv41_fp8_blockwise(w_dense, block=(32, 32))
    out_ours_fp8 = dequantize_dsv41_fp8_blockwise(q_fp8, s_fp8, out_dtype=torch.bfloat16)
    out_ref_fp8 = veomni_dequant_fp8(q_fp8, s_fp8, out_dtype=torch.bfloat16)
    assert torch.equal(out_ours_fp8, out_ref_fp8)

    w_exp = torch.randn((96, 128), dtype=torch.bfloat16)
    q_fp4, s_fp4 = quantize_dsv41_mxfp4_blockwise(w_exp, block=32)
    out_ours_fp4 = dequantize_dsv41_mxfp4_blockwise(q_fp4, s_fp4, out_dtype=torch.bfloat16)
    out_ref_fp4 = veomni_dequant_fp4(q_fp4, s_fp4, out_dtype=torch.bfloat16)
    assert torch.equal(out_ours_fp4, out_ref_fp4)

    # Also test all 16 E2M1 nibble codes explicitly.
    codes = torch.arange(16, dtype=torch.uint8)
    packed_all = (codes[0::2] | (codes[1::2] << 4)).repeat(1, 4).view(torch.int8)  # [1, 32] -> 64 cols
    scales_one = torch.full((1, 2), 127, dtype=torch.uint8).view(torch.float8_e8m0fnu)
    assert torch.equal(
        dequantize_dsv41_mxfp4_blockwise(packed_all, scales_one),
        veomni_dequant_fp4(packed_all, scales_one),
    )

    # Verify against authentic DeepSeek-V4.1-Flash-tierB-6L safetensors tensors when available.
    if TIERB_MODEL_DIR.is_dir():
        idx = json.loads((TIERB_MODEL_DIR / "model.safetensors.index.json").read_text(encoding="utf-8"))[
            "weight_map"
        ]
        # 1) Dense 32x32 FP8: layers.0.attn.wq_a
        shard_wqa = TIERB_MODEL_DIR / idx["layers.0.attn.wq_a.weight"]
        with safe_open(str(shard_wqa), framework="pt", device="cpu") as f:
            w = f.get_tensor("layers.0.attn.wq_a.weight")
            s = f.get_tensor("layers.0.attn.wq_a.scale")
        assert torch.equal(dequantize_dsv41_fp8_blockwise(w, s), veomni_dequant_fp8(w, s))

        # 2) Routed expert 1x32 MXFP4: layers.0.ffn.experts.0.w1
        shard_e0 = TIERB_MODEL_DIR / idx["layers.0.ffn.experts.0.w1.weight"]
        with safe_open(str(shard_e0), framework="pt", device="cpu") as f:
            we = f.get_tensor("layers.0.ffn.experts.0.w1.weight")
            se = f.get_tensor("layers.0.ffn.experts.0.w1.scale")
        assert torch.equal(dequantize_dsv41_mxfp4_blockwise(we, se), veomni_dequant_fp4(we, se))

        # 3) Zero-OOM sliced Engram read [0:64] from layers.1.engram.embed
        shard_eng_w = TIERB_MODEL_DIR / idx["layers.1.engram.embed.weight"]
        shard_eng_s = TIERB_MODEL_DIR / idx["layers.1.engram.embed.scale"]
        with safe_open(str(shard_eng_w), framework="pt", device="cpu") as fw:
            ew_slice = fw.get_slice("layers.1.engram.embed.weight")[:64]
        with safe_open(str(shard_eng_s), framework="pt", device="cpu") as fs:
            es_slice = fs.get_slice("layers.1.engram.embed.scale")[:64]
        assert ew_slice.shape == (64, 256) and ew_slice.dtype is torch.float8_e4m3fn
        assert es_slice.shape == (64, 8) and es_slice.dtype is torch.float8_e8m0fnu
        deq_eng = dequantize_dsv41_fp8_blockwise(ew_slice, es_slice)
        assert torch.isfinite(deq_eng).all()


def test_checkpoint_converter_mxfp4_experts_and_zero_oom_engram_slice(tmp_path: Path) -> None:
    """Verify key mapping, ``for_expert_range`` MXFP4 stacking, MTP skip, and sliced Engram finalize."""
    assert is_deepseek_v41_mtp_key("mtp.0.norm.weight")
    assert convert_deepseek_v41_checkpoint_key("head.weight") == "lm_head.weight"
    assert convert_deepseek_v41_checkpoint_key("embed.weight") == "model.embed.weight"
    assert convert_deepseek_v41_checkpoint_key("vision.norm.weight") == "model.vision.norm.weight"
    assert convert_deepseek_v41_checkpoint_key("aligner.w1.weight") == "model.aligner.w1.weight"
    assert convert_deepseek_v41_checkpoint_key("image_start") == "model.image_start"
    assert revert_deepseek_v41_checkpoint_key("lm_head.weight") == "head.weight"
    assert revert_deepseek_v41_checkpoint_key("model.layers.1.engram.embed.weight") == "layers.1.engram.embed.weight"

    torch.manual_seed(11)
    n_experts = 8
    inter, hidden = 64, 64
    tensors: dict[str, torch.Tensor] = {
        "embed.weight": torch.randn((32, hidden), dtype=torch.bfloat16),
        "head.weight": torch.randn((32, hidden), dtype=torch.bfloat16),
        "mtp.0.norm.weight": torch.ones((hidden,), dtype=torch.bfloat16),
        "layers.9.attn_norm.weight": torch.ones((hidden,), dtype=torch.bfloat16),
    }
    wqa_bf16 = torch.randn((64, 64), dtype=torch.bfloat16)
    wqa_q, wqa_s = quantize_dsv41_fp8_blockwise(wqa_bf16, block=(32, 32))
    tensors["layers.0.attn.wq_a.weight"] = wqa_q
    tensors["layers.0.attn.wq_a.scale"] = wqa_s

    expected_w1: list[torch.Tensor] = []
    expected_w3: list[torch.Tensor] = []
    expected_w2: list[torch.Tensor] = []
    for e in range(n_experts):
        for proj, dst in (("w1", expected_w1), ("w3", expected_w3), ("w2", expected_w2)):
            shape = (inter, hidden) if proj != "w2" else (hidden, inter)
            raw = torch.randn(shape, dtype=torch.bfloat16)
            q, s = quantize_dsv41_mxfp4_blockwise(raw, block=32)
            tensors[f"layers.0.ffn.experts.{e}.{proj}.weight"] = q
            tensors[f"layers.0.ffn.experts.{e}.{proj}.scale"] = s
            dst.append(dequantize_dsv41_mxfp4_blockwise(q, s))

    # Engram table with 13 rows -> rank 1 of 2 owns [7:13] padded to 7 rows!
    eng_w = (torch.randn((13, 64)) * 0.25).to(torch.float8_e4m3fn)
    eng_s = torch.randint(125, 129, (13, 2), dtype=torch.uint8).view(torch.float8_e8m0fnu)
    tensors["layers.1.engram.embed.weight"] = eng_w
    tensors["layers.1.engram.embed.scale"] = eng_s

    save_file(tensors, str(tmp_path / "model.safetensors"))

    conv = DeepseekV41CheckpointTensorConverter(
        num_hidden_layers=2,
        num_experts=n_experts,
        engram_slices={
            "model.layers.1.engram.embed.weight": (7, 13, 7),
            "model.layers.1.engram.embed.scale": (7, 13, 7),
        },
        weights_dir=str(tmp_path),
    )
    assert conv.should_skip_without_loading("mtp.0.norm.weight")
    assert conv.should_skip_without_loading("layers.9.attn_norm.weight")
    assert conv.should_skip_without_loading("layers.1.engram.embed.weight")
    assert conv.should_skip_without_loading("layers.1.engram.embed.scale")
    assert conv.resolve_direct_target("embed.weight") == ("model.embed.weight", None)
    assert conv.resolve_direct_target("head.weight") == ("lm_head.weight", None)
    assert conv.resolve_direct_target("layers.0.attn.wq_a.weight") is None
    assert conv.fused_expert_target("layers.0.ffn.experts.5.w1.scale") == (
        "model.layers.0.ffn.experts.gate_up_proj",
        5,
    )

    # Dense FP8 conversion
    assert conv.convert("layers.0.attn.wq_a.weight", wqa_q) is None
    wqa_out = conv.convert("layers.0.attn.wq_a.scale", wqa_s)
    assert wqa_out is not None and wqa_out.name == "model.layers.0.attn.wq_a.weight"
    assert torch.equal(wqa_out.tensor, dequantize_dsv41_fp8_blockwise(wqa_q, wqa_s))

    # Record deferred engram skips and finalize -> reads ONLY rows [7:13] + 1 padded row
    conv.record_skip_without_loading("layers.1.engram.embed.weight")
    conv.record_skip_without_loading("layers.1.engram.embed.scale")
    fin = {item.name: item.tensor for item in conv.finalize()}
    assert fin["model.layers.1.engram.embed.weight"].shape == (7, 64)
    assert torch.equal(
        fin["model.layers.1.engram.embed.weight"][:6].view(torch.uint8),
        eng_w[7:13].view(torch.uint8),
    )
    assert int(fin["model.layers.1.engram.embed.weight"][6].view(torch.uint8).abs().sum()) == 0
    assert torch.equal(
        fin["model.layers.1.engram.embed.scale"][:6].view(torch.uint8),
        eng_s[7:13].view(torch.uint8),
    )
    assert (fin["model.layers.1.engram.embed.scale"][6].view(torch.uint8) == 127).all()

    # Per-expert range streaming [4..7]
    sub_conv = conv.for_expert_range(4, 4)
    emitted: dict[str, torch.Tensor] = {}
    for e in range(4, 8):
        for proj in ("w1", "w3", "w2"):
            for leaf in ("weight", "scale"):
                k = f"layers.0.ffn.experts.{e}.{proj}.{leaf}"
                res = sub_conv.convert(k, tensors[k])
                if res is not None:
                    emitted[res.name] = res.tensor
    assert sub_conv.finalize() == []
    exp_gu = torch.cat(
        [torch.stack(expected_w1[4:8], dim=0), torch.stack(expected_w3[4:8], dim=0)], dim=1
    )
    exp_dn = torch.stack(expected_w2[4:8], dim=0)
    assert torch.equal(emitted["model.layers.0.ffn.experts.gate_up_proj"], exp_gu)
    assert torch.equal(emitted["model.layers.0.ffn.experts.down_proj"], exp_dn)

    # Index mapping rewrite preserves engram.embed.scale while dropping quant scales & mtp.*
    idx_map = {k: 1 for k in tensors}
    rewritten = convert_deepseek_v41_fqn_to_index_mapping(idx_map)
    assert "model.layers.1.engram.embed.scale" in rewritten
    assert "model.layers.0.attn.wq_a.scale" not in rewritten
    assert "mtp.0.norm.weight" not in rewritten
    assert "model.layers.0.ffn.experts.gate_up_proj" in rewritten
    assert "model.layers.0.ffn.experts.down_proj" in rewritten


def test_verl_entrypoints_sleep_preserve_and_refit_helpers() -> None:
    """Verify VeRL entrypoints, pinned offload/export chain, sleep preserve, and refit mappers."""
    apply_deepseek_v41_veomni_verl_patches(fp8_w8a8=True)

    import verl.workers.engine.veomni.transformer_impl as veomni_ti
    import verl.workers.engine.veomni.utils as veomni_utils
    from verl.utils import flops_counter as verl_flops_counter

    for fn_name, marker in (
        ("offload_veomni_model_to_cpu", "_fast_pinned_offload_patched"),
        ("load_veomni_model_to_gpu", "_fast_pinned_load_patched"),
        ("offload_veomni_optimizer", "_fast_pinned_opt_offload_patched"),
        ("load_veomni_optimizer", "_fast_pinned_opt_load_patched"),
    ):
        assert getattr(veomni_utils, fn_name) is getattr(veomni_ti, fn_name)
        assert getattr(getattr(veomni_utils, fn_name), marker, False)

    cur = veomni_ti.VeOmniEngine.get_per_tensor_param
    found_fast_export = False
    for _ in range(8):
        if cur is None:
            break
        if getattr(cur, "_fast_fsdp2_export_patched", False):
            found_fast_export = True
            break
        cur = getattr(cur, "_original_get_per_tensor_param", None) or getattr(cur, "__wrapped__", None)
    assert found_fast_export
    assert "deepseek_v41" in verl_flops_counter.ESTIMATE_FUNC
    assert veomni_utils.MOE_PARAM_HANDERS.get("deepseek_v41") is deepseek_v41_moe_param_handler

    cfg = _tiny_dsv41_config(with_vision=True)
    pats = deepseek_v41_sleep_preserve_patterns(cfg, {})
    assert "vision.*" in pats
    assert "*.engram.embed.weight" in pats
    assert "*.engram.embed.scale" in pats
    assert _normalize_dsv41_refit_name("model.aligner.w1.weight") == "aligner.w1.weight"
    assert _normalize_dsv41_refit_name("model.image_start") == "image_start"
    assert _normalize_dsv41_refit_name("model.layers.0.ffn.experts.gate_up_proj") == "model.layers.0.ffn.experts.gate_up_proj"

    stacked_gu = torch.arange(2 * 8 * 4, dtype=torch.bfloat16).reshape(2, 8, 4)
    split = dict(deepseek_v41_moe_param_handler("model.layers.0.ffn.experts.gate_up_proj", stacked_gu, 4))
    assert set(split.keys()) == {
        "model.layers.0.ffn.experts.4.w1.weight",
        "model.layers.0.ffn.experts.5.w1.weight",
        "model.layers.0.ffn.experts.4.w3.weight",
        "model.layers.0.ffn.experts.5.w3.weight",
    }
    assert torch.equal(split["model.layers.0.ffn.experts.5.w1.weight"], stacked_gu[1, :4])
    assert torch.equal(split["model.layers.0.ffn.experts.5.w3.weight"], stacked_gu[1, 4:])


def test_fsdp2_cast_forward_inputs_preserves_fp32_pre_mix_and_grad_ckpt() -> None:
    """Verify ``Fp32WeightCarrier(pre_mix)`` survives FSDP2 ``cast_forward_inputs`` + grad-ckpt autograd."""
    from functools import partial

    from torch.distributed.fsdp._fully_shard._fsdp_common import _cast_fp_tensor
    from torch.utils._pytree import tree_map

    # Also verify fail-closed Engram table capacity check.
    bad_cfg = _tiny_dsv41_config(with_vision=False, engram_num_embeddings=64)
    with pytest.raises(ValueError, match="prime-table capacity"):
        DeepseekV41ForCausalLM(bad_cfg)

    cfg = _tiny_dsv41_config(fp8_aligned=False, with_vision=False)
    cfg.text_config.num_hidden_layers = 2
    cfg.text_config.compress_ratios = [0, 0]
    cfg.text_config.kv_source_layer_ids = []
    cfg.text_config.index_source_layer_ids = []
    cfg.text_config.engram_layer_ids = []
    cfg.text_config.engram_num_embeddings = []
    cfg.num_hidden_layers = 2
    cfg.engram_layer_ids = []
    cfg.engram_num_embeddings = []

    dev = torch.device("cpu")
    model = _init_deterministic_tiny_model(cfg, seed=77, device=dev)
    install_deepseek_v41_veomni_forward(model, fp8_w8a8=False, strict=False)

    # Replace SM100-only attention/MoE kernels with differentiable CPU linear stubs so
    # this test exercises the real DeepseekV41Model -> Fp32WeightCarrier(pre_mix) ->
    # FSDP2 cast_forward_inputs -> _unwrap_dsv41_layer_fp32_pre_mix ->
    # call_with_gradient_checkpointing -> mhc_mixes/mhc_pre_collapse chain on CPU.
    class _CpuAttnStub(torch.nn.Module):
        def __init__(self, hidden: int) -> None:
            super().__init__()
            self.proj = torch.nn.Linear(hidden, hidden, bias=False, dtype=torch.bfloat16)

        def forward(self, x: torch.Tensor, *_args: Any, **_kwargs: Any):
            return self.proj(x), None, None, None, None, None

    class _CpuFfnStub(torch.nn.Module):
        def __init__(self, hidden: int) -> None:
            super().__init__()
            self.proj = torch.nn.Linear(hidden, hidden, bias=False, dtype=torch.bfloat16)

        def forward(self, x: torch.Tensor, **_kwargs: Any):
            return self.proj(x)

    for layer in model.model.layers:
        layer.attn = _CpuAttnStub(cfg.text_config.hidden_size)
        layer.ffn = _CpuFfnStub(cfg.text_config.hidden_size)

    # Simulate FSDP2's `prepend=True, with_kwargs=True` `_cast_forward_inputs` pre-hook
    # casting every raw float Tensor argument to BF16 across decoder layer boundaries.
    cast_bf16 = partial(_cast_fp_tensor, torch.bfloat16)

    def _sim_fsdp2_cast(_mod: torch.nn.Module, args: tuple[Any, ...], kwargs: dict[str, Any]):
        return tree_map(cast_bf16, args), tree_map(cast_bf16, kwargs)

    seen_pre_mix_dtypes: list[torch.dtype] = []
    seen_pre_mix_vals: list[torch.Tensor] = []
    l0_ffn_pre: list[torch.Tensor] = []

    def _spy_pre_mix(_mod: torch.nn.Module, args: tuple[Any, ...], _kwargs: dict[str, Any]):
        seen_pre_mix_dtypes.append(args[1].dtype)
        seen_pre_mix_vals.append(args[1].detach().clone())

    def _spy_l0_out(_mod: torch.nn.Module, _inp: Any, out: Any):
        l0_ffn_pre.append(out[1].detach().clone())

    for layer in model.model.layers:
        layer.register_forward_pre_hook(_sim_fsdp2_cast, prepend=True, with_kwargs=True)
        layer.register_forward_pre_hook(_spy_pre_mix, prepend=False, with_kwargs=True)
    model.model.layers[0].register_forward_hook(_spy_l0_out)

    torch.manual_seed(123)
    ids = torch.randint(4, cfg.vocab_size - 8, (1, 10), dtype=torch.long)
    pos = torch.arange(10, dtype=torch.long).unsqueeze(0)
    cu = torch.tensor([0, 10], dtype=torch.int32)

    # Uncheckpointed baseline forward + backward
    model.train()
    out_eager = model(input_ids=ids, position_ids=pos, cu_seq_lens_q=cu, cu_seq_lens_k=cu).logits
    assert seen_pre_mix_dtypes == [torch.float32, torch.float32]
    assert torch.equal(
        seen_pre_mix_vals[1].view(torch.int32),
        l0_ffn_pre[0].view(torch.int32),
    ), "Layer 1 pre_mix must remain bit-exact FP32 across FSDP2 cast_forward_inputs"

    loss_eager = out_eager.float().pow(2).mean()
    loss_eager.backward()
    g_hc0_eager = model.model.layers[0].hc_ffn_fn.grad.detach().clone()
    assert g_hc0_eager is not None and torch.isfinite(g_hc0_eager).all()
    assert float(g_hc0_eager.abs().max()) > 0.0

    # Both use_reentrant=False and use_reentrant=True grad_ckpt must match forward 0-ULP and flow grads!
    for use_reentrant in (False, True):
        model.zero_grad(set_to_none=True)
        seen_pre_mix_dtypes.clear()
        seen_pre_mix_vals.clear()
        l0_ffn_pre.clear()
        model.gradient_checkpointing_enable(
            gradient_checkpointing_kwargs={"use_reentrant": use_reentrant}
        )
        out_ckpt = model(input_ids=ids, position_ids=pos, cu_seq_lens_q=cu, cu_seq_lens_k=cu).logits
        assert torch.equal(out_ckpt.view(torch.uint16), out_eager.view(torch.uint16))
        assert seen_pre_mix_dtypes == [torch.float32, torch.float32]
        out_ckpt.float().pow(2).mean().backward()
        g_hc0_ckpt = model.model.layers[0].hc_ffn_fn.grad
        assert g_hc0_ckpt is not None and torch.isfinite(g_hc0_ckpt).all()
        assert torch.allclose(g_hc0_ckpt, g_hc0_eager, atol=1e-6, rtol=1e-5), (
            f"grad_ckpt(use_reentrant={use_reentrant}) broke L0.hc_ffn_fn grad through pre_mix"
        )


def test_stage2b_review_anti_regressions_cpu() -> None:
    """CPU anti-regression suite covering P0-1..5 and P1-1..3 review contracts."""
    from types import SimpleNamespace

    from invariant_kernel.integrations.transformers.deepseek_v41.modeling import (
        DeepseekV41Gate,
        _Dsv41SharedExpertCarrier,
    )
    from invariant_kernel.integrations.veomni.deepseek_v41 import (
        _deepseek_v41_install_forward_kwargs,
        _freeze_deepseek_v41_before_forward,
    )
    from invariant_kernel.integrations.veomni.deepseek_v41_modeling import (
        _chunked_ce_loss,
        _chunked_log_probs,
        freeze_deepseek_v41_vision_and_engram,
        resolve_veomni_deepseek_v41_model_class,
    )
    from invariant_kernel.integrations.verl.deepseek_v41.compat import (
        DEEPSEEK_V41_SPLITTING_OPS,
    )

    # P0-1: default `train_vision_projector=True` keeps aligner.* & image_* trainable while
    # vision.* stays frozen; `is_deepseek_v41_frozen_param_name` never excludes aligner/image_*.
    cfg = _tiny_dsv41_config(fp8_aligned=False, with_vision=True)
    model = _init_deterministic_tiny_model(cfg, seed=101, device=torch.device("cpu"))
    install_deepseek_v41_veomni_forward(model, fp8_w8a8=False, strict=False)
    assert all(not p.requires_grad for p in model.model.vision.parameters())
    assert all(p.requires_grad for p in model.model.aligner.parameters())
    assert model.model.image_start.requires_grad
    assert model.model.image_newline.requires_grad
    assert model.model.image_end.requires_grad
    summary_freeze = _freeze_deepseek_v41_before_forward(model)
    assert summary_freeze["trainable_vision_projector_parameters"] > 0
    assert freeze_deepseek_v41_vision_and_engram(model)["trainable_vision_projector_parameters"] > 0
    # Refit parameter selection uses `not is_deepseek_v41_frozen_param_name(name)` regardless of requires_grad.
    freeze_deepseek_v41_vision_and_engram(model, train_vision_projector=False)
    export_names = {
        name for name, _ in model.named_parameters() if not is_deepseek_v41_frozen_param_name(name)
    }
    assert "model.aligner.w1.weight" in export_names
    assert "model.image_start" in export_names
    assert not any(n.startswith("model.vision.") for n in export_names)

    # P0-2: Step-1 post-AdamW FP32 `gate.weight` (non-zero lower FP32 mantissa bits that round
    # to the same BF16 value) matches BF16-refit router at exact 0-ULP and flows FP32 grad!
    import invariant_kernel.integrations.transformers.deepseek_v41.modeling as dsv41_modeling_mod

    gate_fp32 = DeepseekV41Gate(cfg.text_config)
    gate_bf16 = DeepseekV41Gate(cfg.text_config)
    torch.manual_seed(202)
    w_bf16 = torch.randn_like(gate_fp32.weight, dtype=torch.bfloat16)
    # Perturb lower FP32 mantissa bits strictly below half a BF16 ULP (~1e-5 on O(1) values).
    w_fp32_step1 = w_bf16.float() + torch.full_like(w_bf16, 1e-5, dtype=torch.float32)
    # Ensure perturbation truly populates FP32 low bits while rounding back to exact w_bf16.
    w_fp32_step1 = torch.where(w_fp32_step1.to(torch.bfloat16) == w_bf16, w_fp32_step1, w_bf16.float())
    assert not torch.equal(w_fp32_step1, w_bf16.float())
    with torch.no_grad():
        gate_fp32.weight.data = w_fp32_step1.clone().requires_grad_(True)
        gate_bf16.weight.data = w_bf16.clone().requires_grad_(True)
        bias = torch.randn_like(gate_fp32.bias)
        bias_vl = torch.randn_like(gate_fp32.bias_vl)
        gate_fp32.bias.copy_(bias)
        gate_bf16.bias.copy_(bias)
        gate_fp32.bias_vl.copy_(bias_vl)
        gate_bf16.bias_vl.copy_(bias_vl)
    x_gate = torch.randn((12, cfg.text_config.hidden_size), dtype=torch.bfloat16)
    imask = torch.zeros(12, dtype=torch.bool)
    imask[3:6] = True
    seen_router_w_dtypes: list[torch.dtype] = []

    def _cpu_router_oracle(x_in, w_in, b_in, bvl_in, m_in, *, top_k, **_kw):
        seen_router_w_dtypes.append(w_in.dtype)
        logits = x_in.float() @ w_in.float().t()
        sel_b = torch.where(m_in.unsqueeze(-1), bvl_in, b_in) if (m_in is not None and bvl_in is not None) else b_in
        scores = torch.nn.functional.softplus(logits).sqrt()
        vals, idx = torch.topk(scores + sel_b, k=top_k, dim=-1)
        return logits, vals, idx.to(torch.int32)

    orig_router = dsv41_modeling_mod.dsv41_topk_router
    dsv41_modeling_mod.dsv41_topk_router = _cpu_router_oracle  # type: ignore[assignment]
    try:
        l_f32, tw_f32, id_f32 = gate_fp32(x_gate, image_mask=imask)
        l_b16, tw_b16, id_b16 = gate_bf16(x_gate, image_mask=imask)
    finally:
        dsv41_modeling_mod.dsv41_topk_router = orig_router
    assert seen_router_w_dtypes == [torch.bfloat16, torch.bfloat16]
    assert torch.equal(l_f32.view(torch.int32), l_b16.view(torch.int32))
    assert torch.equal(tw_f32.view(torch.int32), tw_b16.view(torch.int32))
    assert torch.equal(id_f32, id_b16)
    tw_f32.sum().backward()
    assert gate_fp32.weight.grad is not None and gate_fp32.weight.grad.dtype is torch.float32
    assert torch.isfinite(gate_fp32.weight.grad).all() and float(gate_fp32.weight.grad.abs().max()) > 0.0

    # P0-3: multimodal `input_ids` with sentinel `image_token_id` and `token_types=None` derives
    # `image_mask` & `engram_mask` automatically for both router (`bias_vl`) and Engram.
    cfg_mm = _tiny_dsv41_config(fp8_aligned=False, with_vision=False)
    cfg_mm.text_config.num_hidden_layers = 2
    cfg_mm.text_config.compress_ratios = [0, 0]
    cfg_mm.text_config.kv_source_layer_ids = []
    cfg_mm.text_config.index_source_layer_ids = []
    cfg_mm.num_hidden_layers = 2
    m_mm = _init_deterministic_tiny_model(cfg_mm, seed=303, device=torch.device("cpu"))
    install_deepseek_v41_veomni_forward(m_mm, fp8_w8a8=False, strict=False)
    captured_masks: dict[str, torch.Tensor | None] = {}

    class _SpyAttn(torch.nn.Module):
        def forward(self, x, *_a, **_kw):
            return x, None, None, None, None, None

    class _SpyFfn(torch.nn.Module):
        def forward(self, x, image_mask=None):
            captured_masks["ffn_image_mask"] = image_mask
            return x

    for lyr in m_mm.model.layers:
        lyr.attn = _SpyAttn()
        lyr.ffn = _SpyFfn()
    orig_eng = m_mm.model.layers[1].engram.forward

    def _spy_eng(h, hash_ids, token_mask=None):
        captured_masks["engram_token_mask"] = token_mask
        return orig_eng(h, hash_ids, token_mask=token_mask)

    m_mm.model.layers[1].engram.forward = _spy_eng  # type: ignore[method-assign]
    ids_mm = torch.tensor([[5, 6, cfg_mm.image_token_id, cfg_mm.image_token_id, 7, 8]], dtype=torch.long)
    pos_mm = torch.arange(6, dtype=torch.long).unsqueeze(0)
    m_mm(input_ids=ids_mm, position_ids=pos_mm, cu_seq_lens_q=torch.tensor([0, 6], dtype=torch.int32))
    expected_im = torch.tensor([[False, False, True, True, False, False]])
    assert captured_masks["ffn_image_mask"] is not None
    assert torch.equal(captured_masks["ffn_image_mask"].reshape(1, -1), expected_im)
    assert captured_masks["engram_token_mask"] is not None
    assert torch.equal(captured_masks["engram_token_mask"].reshape(1, -1), ~expected_im)

    # P0-4: canonical 8-leaf resolution in `_deepseek_v41_install_forward_kwargs` across rollout TP/EP=1,2,4,8.
    full_cfg = DeepseekV41Config()
    for rollout_tp in (1, 2, 4, 8):
        eng = SimpleNamespace(
            model_config=SimpleNamespace(
                hf_config=full_cfg,
                override_config={
                    "_deepseek_v41_rollout_tp_tree_leaves": rollout_tp,
                    "_deepseek_v41_rollout_ep_tree_leaves": rollout_tp,
                },
            )
        )
        kw_fp8 = _deepseek_v41_install_forward_kwargs(eng, model, True, fp8_w8a8=True)
        assert kw_fp8["tp_tree_leaves"] == 0  # auto-resolves to canonical 8-leaf on wo_b_in=8192
        assert kw_fp8["ep_tree_leaves"] == 0  # auto-resolves to canonical 8-leaf on E=384
        assert kw_fp8["train_vision_projector"] is True

    # P0-5: `DeepseekV41Experts.forward` fails closed if `shared_carrier` is passed on non-EP path.
    dummy_carrier = _Dsv41SharedExpertCarrier(
        torch.zeros(1), torch.zeros(1), torch.zeros(1), use_fp8=False, down_tp_tree_leaves=1
    )
    with pytest.raises(RuntimeError, match="shared_carrier"):
        model.model.layers[0].ffn.experts(
            torch.zeros((4, cfg.text_config.hidden_size), dtype=torch.bfloat16),
            torch.zeros((4, 6), dtype=torch.int32),
            torch.ones((4, 6), dtype=torch.float32),
            shared_carrier=dummy_carrier,
        )

    # P1-1: Real-vocab (129280) model without tokenizer.json must fail closed (no silent modulo fallback).
    with torch.device("meta"):
        real_vocab_cfg = DeepseekV41Config(
            text_config=DeepseekV41TextConfig(
                num_hidden_layers=2,
                hidden_size=128,
                moe_intermediate_size=64,
                shared_expert_intermediate_size=64,
                num_attention_heads=4,
                head_dim=64,
                qk_rope_head_dim=32,
                q_lora_rank=64,
                o_lora_rank=32,
                o_groups=2,
                n_routed_experts=8,
                compress_ratios=[0, 0],
                kv_source_layer_ids=[],
                index_source_layer_ids=[],
                engram_layer_ids=[1],
                engram_num_embeddings=[460],
                engram_vocab_size=16,
                engram_n_heads=4,
                engram_head_dim=64,
                vision_enabled=False,
            ),
            vision_config=None,
        )
        m_real_vocab = DeepseekV41ForCausalLM(real_vocab_cfg)
    with pytest.raises(FileNotFoundError, match="tokenizer.json"):
        m_real_vocab.model._ensure_engram_hash_buffers(torch.device("cpu"))

    # P1-2: `apply_deepseek_v41_veomni_verl_patches` delegates to Stage-2E's strict runtime patch
    # (preserving `load_format='dummy'` rejection and `DEEPSEEK_V41_SPLITTING_OPS`).
    from verl.workers.rollout.vllm_rollout import vllm_async_server

    apply_deepseek_v41_veomni_verl_patches(fp8_w8a8=True)
    fake_server = SimpleNamespace(
        model_config=SimpleNamespace(hf_config=full_cfg),
        config=SimpleNamespace(checkpoint_engine=None),
    )
    with pytest.raises(RuntimeError, match="load_format='auto'"):
        vllm_async_server.vLLMHttpServer._preprocess_engine_kwargs(
            fake_server,
            {"load_format": "dummy", "enforce_eager": False},
        )
    ok_kwargs: dict[str, Any] = {"load_format": "auto", "enforce_eager": False}
    vllm_async_server.vLLMHttpServer._preprocess_engine_kwargs(fake_server, ok_kwargs)
    assert ok_kwargs["additional_config"]["deepseek_v41_fp8_w8a8"] is True
    assert set(DEEPSEEK_V41_SPLITTING_OPS).issubset(
        set(ok_kwargs["compilation_config"]["splitting_ops"])
    )

    # P1-3: VeOmni `_chunked_ce_loss` / `_chunked_log_probs` route through `score_hidden_rows`
    # and honor `temperature` cleanly (and dead `_install_deepseek_v41_veomni_causal_lm_labels_hook` is gone).
    import invariant_kernel.integrations.veomni.deepseek_v41 as dsv41_veomni_mod

    assert not hasattr(dsv41_veomni_mod, "_install_deepseek_v41_veomni_causal_lm_labels_hook")
    torch.manual_seed(404)
    lm_head = torch.nn.Linear(64, 96, bias=False, dtype=torch.bfloat16)
    h_in = torch.randn((1, 8, 64), dtype=torch.bfloat16, requires_grad=True)
    lbl = torch.tensor([[10, 20, -100, 30, 40, 50, -100, 60]], dtype=torch.long)
    temp = 0.7
    lp, ent = _chunked_log_probs(
        h_in, lm_head, labels=lbl, compute_entropy=True, temperature=temp, chunk_size=3
    )
    loss_ce = _chunked_ce_loss(h_in, lm_head, labels=lbl, temperature=temp, chunk_size=3)
    ref_logits = (lm_head(h_in).float()) / temp
    shifted_lbl = torch.nn.functional.pad(lbl[:, 1:], (0, 1), value=-100)
    ref_lp_all = torch.nn.functional.log_softmax(ref_logits, dim=-1)
    ref_lp = torch.where(
        shifted_lbl != -100,
        ref_lp_all.gather(-1, shifted_lbl.clamp(min=0).unsqueeze(-1)).squeeze(-1),
        torch.zeros_like(lp),
    )
    ref_ent = torch.where(
        shifted_lbl != -100,
        -(ref_lp_all.exp() * ref_lp_all).sum(dim=-1),
        torch.zeros_like(lp),
    )
    assert torch.allclose(lp, ref_lp, atol=1e-5, rtol=1e-5)
    # VeRL's installed `entropy_from_logits` returns BF16 on BF16 logits while log_probs stay FP32.
    assert ent is not None and torch.allclose(ent, ref_ent, atol=3e-2, rtol=1e-2)
    lp_t1, _ = _chunked_log_probs(
        h_in, lm_head, labels=lbl, compute_entropy=False, temperature=1.0, chunk_size=3
    )
    assert not torch.allclose(lp, lp_t1, atol=1e-3), "temperature=0.7 must affect log_probs"
    valid_ce = lbl[:, 1:] != -100
    expected_ce = -ref_lp[:, :-1][valid_ce].mean()
    assert torch.allclose(loss_ce, expected_ce, atol=1e-5, rtol=1e-5)
    loss_ce.backward()
    assert h_in.grad is not None and torch.isfinite(h_in.grad).all()
    assert resolve_veomni_deepseek_v41_model_class("DeepseekV41ForCausalLM") is not None

    # Round-2 P0-1: BF16 routed MoE uses `controlled_linear(..., deepseek_v41_bf16_linear_forward)`
    # (zero raw `F.linear`), `grad_enabled=True == no_grad()` at 0-ULP with `ep_tree_leaves=8`,
    # exact Stage-2A leaf-tree parity + finite accurate grads + simulated EP=2/4/8 tree parity.
    import inspect
    import textwrap

    from invariant_kernel.integrations.transformers.deepseek_v41.modeling import (
        _Dsv41CombineK6EpTreeFn,
        _dsv41_bf16_ep_all2all_moe,
        _dsv41_bf16_local_expert_slots,
        _dsv41_bf16_routed_moe_local,
        deepseek_v41_bf16_linear_forward,
    )
    from invariant_kernel.kernels.deepseek_v41.ep_tree import (
        dsv41_canonical_bf16_tree_reduce,
    )

    for fn_obj in (
        _dsv41_bf16_local_expert_slots,
        _dsv41_bf16_routed_moe_local,
        _dsv41_bf16_ep_all2all_moe,
    ):
        tree = ast.parse(textwrap.dedent(inspect.getsource(fn_obj)))
        for node in ast.walk(tree):
            if isinstance(node, ast.Call) and isinstance(node.func, ast.Attribute):
                assert node.func.attr != "linear", (
                    f"{fn_obj.__name__} must not call raw F.linear directly"
                )

    torch.manual_seed(505)
    m_moe, h_moe, inter_moe, e_tot, top_k = 11, 64, 64, 16, 6
    x_moe = (torch.randn((m_moe, h_moe), dtype=torch.bfloat16) * 0.3).requires_grad_(True)
    w13_moe = (torch.randn((e_tot, 2 * inter_moe, h_moe), dtype=torch.bfloat16) * 0.1).requires_grad_(True)
    w2_moe = (torch.randn((e_tot, h_moe, inter_moe), dtype=torch.bfloat16) * 0.1).requires_grad_(True)
    # Distinct expert IDs per token spanning all 8 leaves (2 experts/leaf).
    topk_ids_moe = torch.stack(
        [torch.randperm(e_tot)[:top_k] for _ in range(m_moe)], dim=0
    ).to(torch.int32)
    topk_w_raw = torch.rand((m_moe, top_k), dtype=torch.float32) + 0.1
    topk_w_moe = (topk_w_raw / topk_w_raw.sum(dim=-1, keepdim=True) * 1.5).detach().requires_grad_(True)

    seen_linear_forwards: list[Any] = []
    orig_controlled_linear = dsv41_modeling_mod.controlled_linear

    def _spy_controlled_linear(inp, weight, forward, *, allow_cpu_reference=False):
        seen_linear_forwards.append(forward)
        return orig_controlled_linear(
            inp, weight, forward, allow_cpu_reference=allow_cpu_reference
        )

    dsv41_modeling_mod.controlled_linear = _spy_controlled_linear  # type: ignore[assignment]
    try:
        out_grad = _dsv41_bf16_routed_moe_local(
            x_moe,
            w13_moe,
            w2_moe,
            topk_w_moe,
            topk_ids_moe,
            swiglu_limit=10.0,
            expert_offset=0,
            num_total_experts=e_tot,
            ep_tree_leaves=8,
        )
        with torch.no_grad():
            out_nograd = _dsv41_bf16_routed_moe_local(
                x_moe.detach(),
                w13_moe.detach(),
                w2_moe.detach(),
                topk_w_moe.detach(),
                topk_ids_moe,
                swiglu_limit=10.0,
                expert_offset=0,
                num_total_experts=e_tot,
                ep_tree_leaves=8,
            )
    finally:
        dsv41_modeling_mod.controlled_linear = orig_controlled_linear

    assert len(seen_linear_forwards) > 0
    assert all(fn is deepseek_v41_bf16_linear_forward for fn in seen_linear_forwards)
    assert torch.equal(out_grad.detach().view(torch.uint16), out_nograd.view(torch.uint16)), (
        "grad_enabled=True vs torch.no_grad() BF16 routed MoE must match at exact 0-ULP"
    )

    # Compare 0-ULP against independent Stage-2A leaf-tree oracle (including -0.0 -> +0.0).
    with torch.no_grad():
        oracle_slots = torch.zeros((m_moe, top_k, h_moe), dtype=torch.bfloat16)
        for t_i in range(m_moe):
            for k_i in range(top_k):
                e_id = int(topk_ids_moe[t_i, k_i].item())
                gu_r = torch.nn.functional.linear(x_moe[t_i : t_i + 1], w13_moe[e_id])
                g_r, u_r = gu_r[:, :inter_moe].float(), gu_r[:, inter_moe:].float()
                g_r = g_r.clamp(max=10.0)
                u_r = u_r.clamp(min=-10.0, max=10.0)
                act_r = (torch.nn.functional.silu(g_r) * u_r).to(torch.bfloat16)
                oracle_slots[t_i, k_i] = torch.nn.functional.linear(act_r, w2_moe[e_id])[0]
        oracle_leaves: list[torch.Tensor] = []
        for leaf in range(8):
            lo, hi = leaf * 2, (leaf + 1) * 2
            lmask = (topk_ids_moe >= lo) & (topk_ids_moe < hi)
            ws = torch.where(
                lmask.unsqueeze(-1),
                oracle_slots.float() * topk_w_moe.unsqueeze(-1),
                torch.zeros((m_moe, top_k, h_moe), dtype=torch.float32),
            )
            acc = ((ws[:, 0] + ws[:, 1]) + (ws[:, 2] + ws[:, 3])) + (ws[:, 4] + ws[:, 5])
            oracle_leaves.append(torch.where(acc == 0.0, torch.zeros_like(acc), acc).to(torch.bfloat16))
        oracle_out = dsv41_canonical_bf16_tree_reduce(oracle_leaves)
    assert torch.equal(out_nograd.view(torch.uint16), oracle_out.view(torch.uint16)), (
        "BF16 routed MoE ep_tree_leaves=8 must match Stage-2A canonical 8-leaf tree at 0-ULP"
    )

    # Check negative-zero canonicalization explicitly in _Dsv41CombineK6EpTreeFn.
    neg0_slots = torch.zeros((2, 6, 8), dtype=torch.bfloat16)
    neg0_slots[:, 0, :] = -0.0
    neg0_ids = torch.arange(6, dtype=torch.int32).unsqueeze(0).expand(2, 6).contiguous()
    neg0_w = torch.ones((2, 6), dtype=torch.float32)
    neg0_out = _Dsv41CombineK6EpTreeFn.apply(neg0_slots.reshape(-1, 8), neg0_ids, neg0_w, 8, 8, 0)
    assert (neg0_out.view(torch.uint16) == 0).all(), "-0.0 must canonicalize to +0.0"

    # Backward analytical grads must be finite, non-zero, and match pure-FP32 PyTorch autograd.
    grad_scale = torch.randn_like(out_grad)
    (out_grad.float() * grad_scale.float()).sum().backward()
    for name_g, tensor_g in (
        ("x", x_moe),
        ("w13", w13_moe),
        ("w2", w2_moe),
        ("topk_weights", topk_w_moe),
    ):
        assert tensor_g.grad is not None, f"Missing grad for {name_g}"
        assert torch.isfinite(tensor_g.grad).all(), f"Non-finite grad for {name_g}"
        assert float(tensor_g.grad.abs().max()) > 0.0, f"Zero grad for {name_g}"

    x_ref = x_moe.detach().float().requires_grad_(True)
    w13_ref = w13_moe.detach().float().requires_grad_(True)
    w2_ref = w2_moe.detach().float().requires_grad_(True)
    tw_ref = topk_w_moe.detach().float().requires_grad_(True)
    ref_out = torch.zeros((m_moe, h_moe), dtype=torch.float32)
    for t_i in range(m_moe):
        for k_i in range(top_k):
            e_id = int(topk_ids_moe[t_i, k_i].item())
            gu_r = x_ref[t_i : t_i + 1] @ w13_ref[e_id].t()
            g_r = gu_r[:, :inter_moe].clamp(max=10.0)
            u_r = gu_r[:, inter_moe:].clamp(min=-10.0, max=10.0)
            y_r = (torch.nn.functional.silu(g_r) * u_r) @ w2_ref[e_id].t()
            ref_out[t_i] = ref_out[t_i] + y_r[0] * tw_ref[t_i, k_i]
    (ref_out * grad_scale.float()).sum().backward()
    for name_g, got_g, exp_g in (
        ("x", x_moe.grad, x_ref.grad),
        ("w13", w13_moe.grad, w13_ref.grad),
        ("w2", w2_moe.grad, w2_ref.grad),
        ("topk_weights", topk_w_moe.grad, tw_ref.grad),
    ):
        cos = float(
            torch.nn.functional.cosine_similarity(
                got_g.float().reshape(1, -1), exp_g.float().reshape(1, -1)
            ).item()
        )
        assert cos > 0.995, f"BF16 routed MoE grad cosine mismatch for {name_g}: cos={cos:.6f}"

    # Simulated EP=2, 4, 8 local-leaf combine + canonical BF16 binary-tree reduce == EP=1 at 0-ULP!
    with torch.no_grad():
        for sim_ep in (2, 4, 8):
            local_e = e_tot // sim_ep
            local_leaves = 8 // sim_ep  # 4, 2, 1 (1 -> single-leaf ((s0+s1)+(s2+s3))+(s4+s5))
            rank_partials = [
                _dsv41_bf16_routed_moe_local(
                    x_moe.detach(),
                    w13_moe.detach()[r * local_e : (r + 1) * local_e],
                    w2_moe.detach()[r * local_e : (r + 1) * local_e],
                    topk_w_moe.detach(),
                    topk_ids_moe,
                    swiglu_limit=10.0,
                    expert_offset=r * local_e,
                    num_total_experts=e_tot,
                    ep_tree_leaves=local_leaves,
                )
                for r in range(sim_ep)
            ]
            sim_out = dsv41_canonical_bf16_tree_reduce(rank_partials)
            assert torch.equal(sim_out.view(torch.uint16), out_nograd.view(torch.uint16)), (
                f"Simulated EP={sim_ep} local-leaf + canonical BF16 tree must match EP=1 at 0-ULP"
            )

    # Round-2 P2-1: Indexer `weights_proj.weight` casts FP32 -> BF16 before `dsv41_router_logits`.
    attn_idx_cfg = _tiny_dsv41_config(fp8_aligned=False, with_vision=False).text_config
    attn_idx = dsv41_modeling_mod.DeepseekV41Attention(attn_idx_cfg, layer_id=2)
    assert attn_idx.indexer is not None
    with torch.no_grad():
        attn_idx.indexer.weights_proj.weight.data = attn_idx.indexer.weights_proj.weight.data.float()
    assert attn_idx.indexer.weights_proj.weight.dtype is torch.float32
    seen_idx_w_dtypes: list[torch.dtype] = []

    def _spy_idx_router_logits(x_in, w_in):
        seen_idx_w_dtypes.append(w_in.dtype)
        return x_in.float() @ w_in.float().t()

    def _stub_rope(x_in, *_a, **_kw):
        return x_in

    def _stub_indexer(idx_q, _idx_k, _idx_w, *, top_k, **_kw):
        t_q = int(idx_q.shape[0])
        return None, torch.zeros((t_q, top_k), dtype=torch.int32), None

    def _stub_mqa(q_in, *_a, **_kw):
        return q_in

    def _stub_wo_a(o_in, w_in, *, n_groups):
        return torch.zeros((int(o_in.shape[0]), n_groups, int(w_in.shape[0]) // n_groups), dtype=o_in.dtype)

    orig_attrs = {
        "dsv41_router_logits": dsv41_modeling_mod.dsv41_router_logits,
        "dsv41_apply_trailing_rope": dsv41_modeling_mod.dsv41_apply_trailing_rope,
        "dsv41_indexer_scores_and_topk_contiguous": dsv41_modeling_mod.dsv41_indexer_scores_and_topk_contiguous,
        "dsv41_sparse_mqa_autograd": dsv41_modeling_mod.dsv41_sparse_mqa_autograd,
        "dsv41_grouped_wo_a_bf16": dsv41_modeling_mod.dsv41_grouped_wo_a_bf16,
    }
    dsv41_modeling_mod.dsv41_router_logits = _spy_idx_router_logits  # type: ignore[assignment]
    dsv41_modeling_mod.dsv41_apply_trailing_rope = _stub_rope  # type: ignore[assignment]
    dsv41_modeling_mod.dsv41_indexer_scores_and_topk_contiguous = _stub_indexer  # type: ignore[assignment]
    dsv41_modeling_mod.dsv41_sparse_mqa_autograd = _stub_mqa  # type: ignore[assignment]
    dsv41_modeling_mod.dsv41_grouped_wo_a_bf16 = _stub_wo_a  # type: ignore[assignment]
    try:
        attn_idx.to(dtype=torch.bfloat16)
        attn_idx.indexer.weights_proj.weight.data = attn_idx.indexer.weights_proj.weight.data.float()
        x_a = torch.randn((1, 8, attn_idx_cfg.hidden_size), dtype=torch.bfloat16)
        p_a = torch.arange(8, dtype=torch.long).unsqueeze(0)
        cu_a = torch.tensor([0, 8], dtype=torch.int32)
        attn_idx(x_a, p_a, cu_seqlens_q=cu_a, max_seqlen_q=8)
    finally:
        for k_attr, v_attr in orig_attrs.items():
            setattr(dsv41_modeling_mod, k_attr, v_attr)
    assert seen_idx_w_dtypes == [torch.bfloat16], (
        f"Indexer weights_proj must cast to BF16 before dsv41_router_logits, got {seen_idx_w_dtypes}"
    )

    # Layer-2 #86 fix: `deepseek_v41_right_padded_lengths(attention_mask, batch, tokens)` 3-arg
    # validator + `prepare_rows(..., position_ids=None)` + `install_deepseek_v41_hf_forward(...,
    # install_hf_row_metadata=True)` dense right-padded 0-ULP + autograd parity (with & without grad_ckpt).
    from invariant_kernel.integrations.transformers.deepseek_v41 import (
        deepseek_v41_right_padded_lengths,
    )

    assert deepseek_v41_right_padded_lengths(None, 2, 6) == [6, 6]
    rpad_mask = torch.tensor([[1, 1, 1, 1, 1, 0], [1, 1, 1, 0, 0, 0]], dtype=torch.long)
    assert deepseek_v41_right_padded_lengths(rpad_mask, 2, 6) == [5, 3]
    lpad_mask = torch.tensor([[0, 1, 1, 1, 1, 1], [1, 1, 1, 0, 0, 0]], dtype=torch.long)
    with pytest.raises(RuntimeError, match="DeepSeek-V4.1"):
        deepseek_v41_right_padded_lengths(lpad_mask, 2, 6)

    rows_dense = prepare_rows(
        rpad_mask,
        2,
        6,
        torch.device("cpu"),
        validator=deepseek_v41_right_padded_lengths,
        position_ids=None,
    )
    assert rows_dense.lengths == [5, 3]
    assert rows_dense.cu_seqlens.tolist() == [0, 5, 8]
    assert rows_dense.indices.tolist() == [0, 1, 2, 3, 4, 6, 7, 8]

    cfg_rp = _tiny_dsv41_config(fp8_aligned=False, with_vision=False)
    cfg_rp.text_config.num_hidden_layers = 2
    cfg_rp.text_config.compress_ratios = [0, 0]
    cfg_rp.text_config.kv_source_layer_ids = []
    cfg_rp.text_config.index_source_layer_ids = []
    cfg_rp.num_hidden_layers = 2
    m_rp = _init_deterministic_tiny_model(cfg_rp, seed=707, device=torch.device("cpu"))
    install_deepseek_v41_hf_forward(
        m_rp,
        fp8_w8a8=False,
        strict=False,
        install_hf_row_metadata=True,
    )

    class _CpuDocAttn(torch.nn.Module):
        def __init__(self, hidden: int) -> None:
            super().__init__()
            self.proj = torch.nn.Linear(hidden, hidden, bias=False, dtype=torch.bfloat16)

        def forward(self, x, _pos, *, cu_seqlens_q, **_kw):
            # Per-document deterministic prefix mix proving cu_seqlens_q splits documents cleanly.
            chunks = []
            for d in range(int(cu_seqlens_q.shape[0]) - 1):
                s, e = int(cu_seqlens_q[d].item()), int(cu_seqlens_q[d + 1].item())
                chunks.append(self.proj(x[s:e]))
            return torch.cat(chunks, dim=0), None, None, None, None, None

    class _CpuDocFfn(torch.nn.Module):
        def __init__(self, hidden: int) -> None:
            super().__init__()
            self.proj = torch.nn.Linear(hidden, hidden, bias=False, dtype=torch.bfloat16)

        def forward(self, x, **_kw):
            return self.proj(x)

    for lyr in m_rp.model.layers:
        lyr.attn = _CpuDocAttn(cfg_rp.text_config.hidden_size)
        lyr.ffn = _CpuDocFfn(cfg_rp.text_config.hidden_size)

    torch.manual_seed(808)
    ids_r0 = torch.randint(4, cfg_rp.vocab_size - 8, (1, 5), dtype=torch.long)
    ids_r1 = torch.randint(4, cfg_rp.vocab_size - 8, (1, 3), dtype=torch.long)
    ids_pad = torch.zeros((2, 6), dtype=torch.long)
    ids_pad[0, :5] = ids_r0[0]
    ids_pad[1, :3] = ids_r1[0]

    m_rp.eval()
    with torch.no_grad():
        out_r0 = m_rp(input_ids=ids_r0, attention_mask=torch.ones_like(ids_r0)).logits
        out_r1 = m_rp(input_ids=ids_r1, attention_mask=torch.ones_like(ids_r1)).logits
        out_pad = m_rp(input_ids=ids_pad, attention_mask=rpad_mask).logits
    assert torch.equal(out_pad[0, :5].view(torch.uint16), out_r0[0].view(torch.uint16))
    assert torch.equal(out_pad[1, :3].view(torch.uint16), out_r1[0].view(torch.uint16))
    assert (out_pad[0, 5:] == 0).all() and (out_pad[1, 3:] == 0).all()

    # Verify training forward + backward under grad_ckpt (no double-checkpointing or in-place errors).
    m_rp.train()
    m_rp.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
    m_rp.zero_grad(set_to_none=True)
    out_pad_train = m_rp(input_ids=ids_pad, attention_mask=rpad_mask, labels=ids_pad)
    assert out_pad_train.loss is not None and torch.isfinite(out_pad_train.loss)
    out_pad_train.loss.backward()
    assert m_rp.model.embed.weight.grad is not None and torch.isfinite(m_rp.model.embed.weight.grad).all()
    assert float(m_rp.model.embed.weight.grad.abs().max()) > 0.0

    # Also verify naked DeepseekV41Model (without install_row_metadata) on right-padded 2D mask.
    m_naked = _init_deterministic_tiny_model(cfg_rp, seed=707, device=torch.device("cpu"))
    for idx_l, lyr in enumerate(m_naked.model.layers):
        lyr.attn = m_rp.model.layers[idx_l].attn
        lyr.ffn = m_rp.model.layers[idx_l].ffn
    with torch.no_grad():
        out_naked = m_naked(input_ids=ids_pad, attention_mask=rpad_mask).logits
    assert torch.equal(out_naked.view(torch.uint16), out_pad.view(torch.uint16))


def _cpu_gloo_bf16_ep_all2all_worker(
    rank: int,
    world_size: int,
    port: int,
    payload_path: str,
    out_dir: str,
) -> None:
    import os
    import torch.distributed as dist

    from invariant_kernel.integrations.transformers.deepseek_v41.modeling import (
        _dsv41_bf16_ep_all2all_moe,
    )

    os.environ["MASTER_ADDR"] = "127.0.0.1"
    os.environ["MASTER_PORT"] = str(port)
    os.environ["RANK"] = str(rank)
    os.environ["WORLD_SIZE"] = str(world_size)
    dist.init_process_group(backend="gloo", rank=rank, world_size=world_size)
    try:
        payload = torch.load(payload_path, map_location="cpu", weights_only=True)
        e_tot = int(payload["e_tot"])
        local_e = e_tot // world_size
        ep_group = dist.group.WORLD
        assert ep_group is not None

        # Case 1: Asymmetric ragged batches (M_0=7, M_1=11) fwd 0-ULP + exact bwd grads!
        x_r = payload[f"x_{rank}"].clone().requires_grad_(True)
        w13_r = payload["w13"][rank * local_e : (rank + 1) * local_e].clone().requires_grad_(True)
        w2_r = payload["w2"][rank * local_e : (rank + 1) * local_e].clone().requires_grad_(True)
        tw_r = payload[f"tw_{rank}"].clone().requires_grad_(True)
        ids_r = payload[f"ids_{rank}"]
        g_out_r = payload[f"g_out_{rank}"]

        y_r = _dsv41_bf16_ep_all2all_moe(
            x_r,
            w13_r,
            w2_r,
            tw_r,
            ids_r,
            ep_group,
            swiglu_limit=10.0,
            num_total_experts=e_tot,
            ep_tree_leaves=8,
        )
        (y_r.float() * g_out_r.float()).sum().backward()

        # Case 2: Ragged empty-rank edge case (rank 0 has M_0=0 AND n_recv=0 while rank 1 has M_1=5
        # routed exclusively to rank 1's experts) -> zero deadlock in forward AND backward!
        if rank == 0:
            x_e = torch.empty((0, x_r.shape[-1]), dtype=torch.bfloat16, requires_grad=True)
            tw_e = torch.empty((0, 6), dtype=torch.float32, requires_grad=True)
            ids_e = torch.empty((0, 6), dtype=torch.int32)
        else:
            x_e = payload["x_1"][:5].clone().requires_grad_(True)
            tw_e = payload["tw_1"][:5].clone().requires_grad_(True)
            ids_e = (
                torch.arange(local_e, local_e + 6, dtype=torch.int32)
                .unsqueeze(0)
                .expand(5, 6)
                .contiguous()
            )
        w13_e = payload["w13"][rank * local_e : (rank + 1) * local_e].clone().requires_grad_(True)
        w2_e = payload["w2"][rank * local_e : (rank + 1) * local_e].clone().requires_grad_(True)
        y_e = _dsv41_bf16_ep_all2all_moe(
            x_e,
            w13_e,
            w2_e,
            tw_e,
            ids_e,
            ep_group,
            swiglu_limit=10.0,
            num_total_experts=e_tot,
            ep_tree_leaves=8,
        )
        y_e.float().square().sum().backward()
        assert w13_e.grad is not None and torch.isfinite(w13_e.grad).all()
        assert w2_e.grad is not None and torch.isfinite(w2_e.grad).all()

        torch.save(
            {
                "y": y_r.detach(),
                "dx": x_r.grad.detach(),
                "dw13": w13_r.grad.detach(),
                "dw2": w2_r.grad.detach(),
                "dtw": tw_r.grad.detach(),
            },
            Path(out_dir) / f"rank{rank}.pt",
        )
        dist.barrier()
    finally:
        if dist.is_initialized():
            dist.destroy_process_group()


def test_cpu_2rank_bf16_ep_all2all_moe_0ulp_and_ragged_grad_parity(tmp_path: Path) -> None:
    """2-rank CPU Gloo BF16 EP All-to-All matches EP=1 0-ULP on ragged batches and zero-token ranks."""
    import socket
    import torch.multiprocessing as mp

    from invariant_kernel.integrations.transformers.deepseek_v41.modeling import (
        _dsv41_bf16_routed_moe_local,
    )

    torch.manual_seed(606)
    e_tot, h, inter, top_k = 16, 64, 64, 6
    w13 = torch.randn((e_tot, 2 * inter, h), dtype=torch.bfloat16) * 0.1
    w2 = torch.randn((e_tot, h, inter), dtype=torch.bfloat16) * 0.1
    x0 = torch.randn((7, h), dtype=torch.bfloat16) * 0.3
    x1 = torch.randn((11, h), dtype=torch.bfloat16) * 0.3
    ids0 = torch.stack([torch.randperm(e_tot)[:top_k] for _ in range(7)], dim=0).to(torch.int32)
    ids1 = torch.stack([torch.randperm(e_tot)[:top_k] for _ in range(11)], dim=0).to(torch.int32)
    tw0 = (torch.rand((7, top_k), dtype=torch.float32) + 0.1)
    tw0 = tw0 / tw0.sum(dim=-1, keepdim=True) * 1.5
    tw1 = (torch.rand((11, top_k), dtype=torch.float32) + 0.1)
    tw1 = tw1 / tw1.sum(dim=-1, keepdim=True) * 1.5
    g_out0 = torch.randn((7, h), dtype=torch.bfloat16)
    g_out1 = torch.randn((11, h), dtype=torch.bfloat16)

    payload_path = tmp_path / "payload.pt"
    torch.save(
        {
            "e_tot": e_tot,
            "w13": w13,
            "w2": w2,
            "x_0": x0,
            "x_1": x1,
            "ids_0": ids0,
            "ids_1": ids1,
            "tw_0": tw0,
            "tw_1": tw1,
            "g_out_0": g_out0,
            "g_out_1": g_out1,
        },
        payload_path,
    )

    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
        s.bind(("127.0.0.1", 0))
        port = int(s.getsockname()[1])

    out_dir = tmp_path / "ep_out"
    out_dir.mkdir()
    mp.spawn(
        _cpu_gloo_bf16_ep_all2all_worker,
        args=(2, port, str(payload_path), str(out_dir)),
        nprocs=2,
        join=True,
    )

    r0 = torch.load(out_dir / "rank0.pt", map_location="cpu", weights_only=True)
    r1 = torch.load(out_dir / "rank1.pt", map_location="cpu", weights_only=True)

    # Compare against single-rank EP=1 over concatenated [x0; x1] with ep_tree_leaves=8!
    x_all = torch.cat([x0, x1], dim=0).requires_grad_(True)
    w13_ref = w13.clone().requires_grad_(True)
    w2_ref = w2.clone().requires_grad_(True)
    tw_all = torch.cat([tw0, tw1], dim=0).requires_grad_(True)
    ids_all = torch.cat([ids0, ids1], dim=0)
    g_out_all = torch.cat([g_out0, g_out1], dim=0)

    y_ref = _dsv41_bf16_routed_moe_local(
        x_all,
        w13_ref,
        w2_ref,
        tw_all,
        ids_all,
        swiglu_limit=10.0,
        expert_offset=0,
        num_total_experts=e_tot,
        ep_tree_leaves=8,
    )
    (y_ref.float() * g_out_all.float()).sum().backward()

    assert torch.equal(r0["y"].view(torch.uint16), y_ref[:7].detach().view(torch.uint16))
    assert torch.equal(r1["y"].view(torch.uint16), y_ref[7:].detach().view(torch.uint16))
    # BF16 backward accumulates 6 expert slots in rank-grouped vs expert-grouped order (<= 1-2 BF16 ULP).
    assert torch.allclose(r0["dx"], x_all.grad[:7], atol=2e-3, rtol=2e-2)
    assert torch.allclose(r1["dx"], x_all.grad[7:], atol=2e-3, rtol=2e-2)
    assert torch.allclose(r0["dtw"], tw_all.grad[:7], atol=1e-5, rtol=1e-5)
    assert torch.allclose(r1["dtw"], tw_all.grad[7:], atol=1e-5, rtol=1e-5)
    assert torch.allclose(torch.cat([r0["dw13"], r1["dw13"]], dim=0), w13_ref.grad, atol=3e-3, rtol=2e-2)
    assert torch.allclose(torch.cat([r0["dw2"], r1["dw2"]], dim=0), w2_ref.grad, atol=3e-3, rtol=2e-2)


# ---------------------------------------------------------------------------
# 1-GPU SM100 Forward / Backward / 0-ULP Packed / GradCkpt / Vision Tests
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("fp8_w8a8", [False, True])
def test_tiny_dsv41_0ulp_packed_chunked_loss_grad_ckpt_and_multimodal(fp8_w8a8: bool) -> None:
    """Verify BF16 & Pure-FP8 0-ULP packed invariance, chunked LM-head, Pass-1/Pass-2 ckpt, and ViT+Aligner."""
    device = _require_sm100()
    cfg = _tiny_dsv41_config(fp8_aligned=True, with_vision=True)
    model = _init_deterministic_tiny_model(cfg, seed=2026, device=device)
    install_deepseek_v41_veomni_forward(
        model,
        fp8_w8a8=fp8_w8a8,
        strict=False,
        train_vision_projector=True,
    )
    model.eval()

    # 1) 0-ULP packed multi-doc invariance: Doc A (len=19) & Doc B (len=23) separately vs packed (42)
    torch.manual_seed(99)
    ids_a = torch.randint(4, cfg.vocab_size - 8, (1, 19), device=device, dtype=torch.long)
    ids_b = torch.randint(4, cfg.vocab_size - 8, (1, 23), device=device, dtype=torch.long)
    pos_a = torch.arange(19, device=device, dtype=torch.long).unsqueeze(0)
    pos_b = torch.arange(23, device=device, dtype=torch.long).unsqueeze(0)
    cu_a = torch.tensor([0, 19], device=device, dtype=torch.int32)
    cu_b = torch.tensor([0, 23], device=device, dtype=torch.int32)

    ids_ab = torch.cat([ids_a, ids_b], dim=1)
    pos_ab = torch.cat([pos_a, pos_b], dim=1)
    cu_ab = torch.tensor([0, 19, 42], device=device, dtype=torch.int32)

    with torch.no_grad():
        out_a = model(input_ids=ids_a, position_ids=pos_a, cu_seq_lens_q=cu_a, cu_seq_lens_k=cu_a).logits
        out_b = model(input_ids=ids_b, position_ids=pos_b, cu_seq_lens_q=cu_b, cu_seq_lens_k=cu_b).logits
        out_ab = model(input_ids=ids_ab, position_ids=pos_ab, cu_seq_lens_q=cu_ab, cu_seq_lens_k=cu_ab).logits

    assert torch.isfinite(out_ab).all()
    assert torch.equal(out_ab[:, :19], out_a), (
        f"fp8={fp8_w8a8} packed Doc A max_diff={(out_ab[:, :19] - out_a).abs().max().item()}"
    )
    assert torch.equal(out_ab[:, 19:], out_b), (
        f"fp8={fp8_w8a8} packed Doc B max_diff={(out_ab[:, 19:] - out_b).abs().max().item()}"
    )

    # 2) 0-ULP chunked LM-head scoring via ScoringRequest vs dense FP32 log_softmax
    labels_ab = ids_ab.clone()
    labels_ab[0, 0] = -100
    labels_ab[0, 19] = -100
    shifted = labels_ab[0, 1:]
    valid_pos = torch.nonzero(shifted != -100, as_tuple=False).squeeze(-1).to(dtype=torch.long)
    valid_tgt = shifted[valid_pos].to(dtype=torch.long)
    scoring_req = ScoringRequest(indices=valid_pos, labels=valid_tgt)
    model_inputs = {
        "input_ids": ids_ab,
        "position_ids": pos_ab,
        "cu_seq_lens_q": cu_ab,
        "cu_seq_lens_k": cu_ab,
        "max_length_q": 23,
        "max_length_k": 23,
        "_deepseek_v41_scoring": scoring_req,
    }
    with torch.no_grad():
        scored_out = model(**model_inputs)
        per_tok_nll = -scored_out["deepseek_v41_scores"]["log_probs"].float()
        nll_sum = per_tok_nll.sum()
    # Tight agreement vs independent dense PyTorch oracle + exact 0-ULP chunk-size invariance
    dense_lp = torch.log_softmax(out_ab[0].float(), dim=-1)
    ref_nll = -dense_lp[valid_pos, valid_tgt]
    torch.testing.assert_close(per_tok_nll, ref_nll, atol=1e-5, rtol=1e-5)
    torch.testing.assert_close(nll_sum, per_tok_nll.sum(), atol=0.0, rtol=0.0)
    # Chunk-size invariance (chunk_size=7 vs default 2048): exact 0-ULP!
    inputs_small_chunk = dict(
        model_inputs,
        _deepseek_v41_scoring=ScoringRequest(indices=valid_pos, labels=valid_tgt, chunk_size=7),
    )
    with torch.no_grad():
        per_tok_nll_7 = -model(**inputs_small_chunk)["deepseek_v41_scores"]["log_probs"].float()
    assert torch.equal(per_tok_nll_7, per_tok_nll)

    # 3) Pass-1 / Pass-2 gradient checkpointing exactness vs uncheckpointed (fwd 0-ULP + matching grads)
    model.train()
    model.model.vision.eval()
    model.zero_grad(set_to_none=True)
    out_nockpt = model(**model_inputs)
    loss_nockpt = (-out_nockpt["deepseek_v41_scores"]["log_probs"].float()).sum()
    loss_nockpt.backward()
    grads_nockpt = {
        n: p.grad.detach().clone()
        for n, p in model.named_parameters()
        if p.grad is not None
    }

    # Frozen ViT must have None grad; trainable Aligner gets 0.0 dummy grad on text-only batch.
    for n, p in model.named_parameters():
        if is_deepseek_v41_frozen_param_name(n):
            assert p.grad is None, f"Frozen param {n} unexpectedly received grad"
    assert model.model.aligner.w1.weight.grad is not None
    assert float(model.model.aligner.w1.weight.grad.abs().max()) == 0.0

    # Enable gradient checkpointing and verify Pass-1/Pass-2 matches!
    model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
    model.zero_grad(set_to_none=True)
    out_ckpt = model(**model_inputs)
    loss_ckpt = (-out_ckpt["deepseek_v41_scores"]["log_probs"].float()).sum()
    assert torch.equal(loss_ckpt.detach(), loss_nockpt.detach()), (
        f"grad_ckpt forward loss mismatch: {loss_ckpt.item()} vs {loss_nockpt.item()}"
    )
    loss_ckpt.backward()

    for n, g_ref in grads_nockpt.items():
        g_ck = dict(model.named_parameters())[n].grad
        assert g_ck is not None, f"Missing grad with grad_ckpt for {n}"
        assert torch.isfinite(g_ck).all(), f"Non-finite grad with grad_ckpt for {n}"
        ref_f = g_ref.float().reshape(-1)
        ck_f = g_ck.float().reshape(-1)
        ref_norm = float(ref_f.norm().item())
        if ref_norm == 0.0:
            assert float(ck_f.norm().item()) == 0.0, f"Zero-grad param {n} became non-zero under grad_ckpt"
        else:
            # Sparse-MQA backward uses FP32 red.v4.f32 atomicAdd into dkv.
            # Under BF16 and all non-tiny FP8 params (numel > 16), require cos >= 0.998
            # and relL2 <= 0.05. Under fp8_w8a8=True, upstream grads cross 1x128 FP8 E4M3
            # quantization (3-bit mantissa -> 6.25%-12.5% per-ULP quantum), so tiny
            # numel <= 16 FP32 mHC/scalar params (e.g. layer-0 hc_ffn_scale, shape=(3,))
            # can see ~6-9% run-to-run relL2 jitter even across consecutive uncheckpointed
            # runs while cos >= 0.9999; bound those at the exact 1-E4M3-ULP 0.125 ceiling.
            rel_l2_limit = 0.125 if (fp8_w8a8 and ref_f.numel() <= 16) else 0.05
            cos = float(torch.nn.functional.cosine_similarity(ck_f.unsqueeze(0), ref_f.unsqueeze(0)).item())
            rel_l2 = float((ck_f - ref_f).norm().item() / ref_norm)
            assert cos >= 0.998 and rel_l2 <= rel_l2_limit, (
                f"grad_ckpt mismatch for {n} (fp8={fp8_w8a8}, numel={ref_f.numel()}): "
                f"cos={cos:.6f}, rel_l2={rel_l2:.6f} (limit={rel_l2_limit:.3f})"
            )

    # 4) Multimodal ViT + trainable Aligner forward + backward (image_grid_thw=[1, 3, 3] -> 1x1 aligned!)
    # 1 image of 3x3 patches -> 1 aligned token -> span: [start, img, nl, end] = 4 tokens
    seq_mm = 20
    ids_mm = torch.randint(4, cfg.vocab_size - 8, (1, seq_mm), device=device, dtype=torch.long)
    pos_mm = torch.arange(seq_mm, device=device, dtype=torch.long).unsqueeze(0)
    cu_mm = torch.tensor([0, seq_mm], device=device, dtype=torch.int32)
    token_types = torch.full((1, seq_mm), -1, device=device, dtype=torch.long)
    token_types[0, 5:9] = torch.tensor([0, 1, 2, 3], device=device, dtype=torch.long)
    image_mask = token_types >= 0
    pixel_values = torch.randn((9, 3 * 14 * 14), device=device, dtype=torch.bfloat16)
    image_grid_thw = torch.tensor([[1, 3, 3]], device=device, dtype=torch.long)

    model.zero_grad(set_to_none=True)
    mm_out = model(
        input_ids=ids_mm,
        position_ids=pos_mm,
        cu_seq_lens_q=cu_mm,
        cu_seq_lens_k=cu_mm,
        pixel_values=pixel_values,
        image_grid_thw=image_grid_thw,
        token_types=token_types,
        image_mask=image_mask,
    )
    assert torch.isfinite(mm_out.logits).all()
    mm_out.logits.float().square().mean().backward()
    assert model.model.aligner.w1.weight.grad is not None
    assert float(model.model.aligner.w1.weight.grad.abs().max()) > 0.0
    assert model.model.image_start.grad is not None
    assert float(model.model.image_start.grad.abs().max()) > 0.0
    for p in model.model.vision.parameters():
        assert p.grad is None


def test_tiny_dsv41_enable_kv_round_and_tp_tree_leaves_determinism() -> None:
    """Verify ``enable_kv_round=True`` and ``tp_tree_leaves=8`` replay determinism."""
    device = _require_sm100()
    cfg = _tiny_dsv41_config(fp8_aligned=True, with_vision=False)
    model = _init_deterministic_tiny_model(cfg, seed=77, device=device)
    install_deepseek_v41_veomni_forward(
        model,
        fp8_w8a8=True,
        strict=False,
        enable_kv_round=True,
        tp_tree_leaves=4,
    )
    model.eval()
    ids = torch.randint(4, cfg.vocab_size - 8, (1, 24), device=device, dtype=torch.long)
    pos = torch.arange(24, device=device, dtype=torch.long).unsqueeze(0)
    cu = torch.tensor([0, 24], device=device, dtype=torch.int32)
    with torch.no_grad():
        y1 = model(input_ids=ids, position_ids=pos, cu_seq_lens_q=cu, cu_seq_lens_k=cu).logits
        y2 = model(input_ids=ids, position_ids=pos, cu_seq_lens_q=cu, cu_seq_lens_k=cu).logits
    assert torch.isfinite(y1).all()
    assert torch.equal(y1, y2)


def test_sm100_chunked_output_real_vocab_129280_0ulp() -> None:
    """Verify real ``V=129280, H=5120`` SM100 chunked LM-head matches ``deepseek_v41_selected_logprobs`` 0-ULP."""
    from invariant_kernel.integrations.transformers.deepseek_v41 import (
        deepseek_v41_bf16_linear_forward,
        deepseek_v41_selected_logprobs,
        score_hidden_rows,
    )

    device = _require_sm100()
    torch.manual_seed(5120)
    t_rows = 17
    hidden = torch.randn((t_rows, 5120), device=device, dtype=torch.bfloat16) * 0.05
    lm_head = torch.nn.Linear(5120, DEEPSEEK_V41_VOCAB_SIZE, bias=False, device=device, dtype=torch.bfloat16)
    torch.nn.init.normal_(lm_head.weight, mean=0.0, std=0.02)
    targets = torch.randint(0, DEEPSEEK_V41_VOCAB_SIZE, (t_rows,), device=device, dtype=torch.long)

    req_a = ScoringRequest(
        indices=torch.arange(t_rows, device=device, dtype=torch.long),
        labels=targets,
        temperatures=1.0,
        vocabulary_mask=None,
        calculate_entropy=True,
        chunk_size=5,
        temperature_is_one=True,
    )
    req_b = ScoringRequest(
        indices=torch.arange(t_rows, device=device, dtype=torch.long),
        labels=targets,
        temperatures=1.0,
        vocabulary_mask=None,
        calculate_entropy=True,
        chunk_size=17,
        temperature_is_one=True,
    )
    with torch.no_grad():
        res_a = score_hidden_rows(hidden, lm_head.weight, req_a)
        res_b = score_hidden_rows(hidden, lm_head.weight, req_b)
        logits_full = deepseek_v41_bf16_linear_forward(hidden, lm_head.weight)
        lp_ref = deepseek_v41_selected_logprobs(logits_full, targets)

    assert torch.equal(res_a["log_probs"], res_b["log_probs"])
    assert torch.equal(res_a["entropy"], res_b["entropy"])
    assert torch.equal(res_a["log_probs"], lp_ref), (
        f"V=129280 chunked vs selected_logprobs max_diff={(res_a['log_probs'] - lp_ref).abs().max().item()}"
    )


# ---------------------------------------------------------------------------
# Stage-3A/3B MFU Pre-Flight CPU Anti-Regression Tests (CUDA-Free)
# ---------------------------------------------------------------------------


def test_cpu_dsv41_row_parallel_tree_fp8_bwd_signature_and_dispatch(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Verify ``_Dsv41RowParallelTreeLinearFn.backward`` passes valid ``need_x``/``need_w`` kwargs."""
    import inspect
    from types import SimpleNamespace

    import invariant_kernel.integrations.transformers.deepseek_v41.modeling as dsv41_mod
    import invariant_kernel.kernels.common.fp8.backward as fp8_bwd_mod

    real_sig = inspect.signature(fp8_bwd_mod.sm100_fp8_linear_backward)
    recorded_calls: list[dict[str, Any]] = []

    def _spy_sm100_fp8_linear_backward(*args: Any, **kwargs: Any):
        bound = real_sig.bind(*args, **kwargs)
        bound.apply_defaults()
        recorded_calls.append(dict(bound.arguments))
        g_t, x_t, w_t = bound.arguments["grad_out"], bound.arguments["x"], bound.arguments["weight"]
        need_x = bool(bound.arguments["need_x"])
        need_w = bool(bound.arguments["need_w"])
        dx = torch.mm(g_t.float(), w_t.float()).to(bound.arguments["x_dtype"]) if need_x else None
        dw = torch.mm(g_t.float().t(), x_t.float()).to(bound.arguments["w_dtype"]) if need_w else None
        return dx, dw

    class _FakeCudaTensor(torch.Tensor):
        @property
        def is_cuda(self) -> bool:
            return True

    @contextlib.contextmanager
    def _noop_cuda_device(_dev: Any):
        yield

    monkeypatch.setattr(fp8_bwd_mod, "sm100_fp8_linear_backward", _spy_sm100_fp8_linear_backward)
    monkeypatch.setattr(dsv41_mod, "is_sm100", lambda _dev: True)
    monkeypatch.setattr(torch.cuda, "device", _noop_cuda_device)

    torch.manual_seed(301)
    x_2d = torch.randn((4, 32), dtype=torch.bfloat16)
    w = torch.randn((16, 32), dtype=torch.bfloat16)
    g_raw = torch.randn((2, 2, 16), dtype=torch.bfloat16)
    g_fake = g_raw.as_subclass(_FakeCudaTensor)

    ctx = SimpleNamespace(
        needs_input_grad=(True, True, False, False, False, False),
        saved_tensors=(x_2d, w),
        x_shape=(2, 2, 32),
        x_dtype=torch.bfloat16,
        w_dtype=torch.bfloat16,
        use_fp8=True,
        fp8_backward=True,
    )
    dx, dw, *rest = dsv41_mod._Dsv41RowParallelTreeLinearFn.backward(ctx, g_fake)
    assert len(recorded_calls) == 1
    assert recorded_calls[0]["need_x"] is True
    assert recorded_calls[0]["need_w"] is True
    assert dx is not None and tuple(dx.shape) == (2, 2, 32)
    assert dw is not None and tuple(dw.shape) == (16, 32)
    assert rest == [None, None, None, None]

    ref_dx = torch.mm(g_raw.reshape(4, 16).float(), w.float()).to(torch.bfloat16).reshape(2, 2, 32)
    ref_dw = torch.mm(g_raw.reshape(4, 16).float().t(), x_2d.float()).to(torch.bfloat16)
    assert torch.equal(dx, ref_dx)
    assert torch.equal(dw, ref_dw)


def test_cpu_dsv41_shared_expert_fp8_bwd_and_chunked_clamped_swiglu_0ulp(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Verify chunked clamped SwiGLU 0-ULP parity, FP8 shared-expert bwd routing, and dead-branch removal."""
    import inspect

    import invariant_kernel.integrations.transformers.deepseek_v41.modeling as dsv41_mod
    import invariant_kernel.kernels.common.fp8.backward as fp8_bwd_mod

    # 1. Row-chunked clamped SwiGLU fwd & bwd must be 0-ULP bitwise identical to single-chunk.
    torch.manual_seed(302)
    m_chunk = dsv41_mod._CLAMPED_SWIGLU_CHUNK_ROWS + 17
    gate_big = torch.randn((m_chunk, 8), dtype=torch.bfloat16) * 8.0
    up_big = torch.randn((m_chunk, 8), dtype=torch.bfloat16) * 8.0
    dact_big = torch.randn((m_chunk, 8), dtype=torch.bfloat16)

    fwd_chunked = dsv41_mod._dsv41_clamped_swiglu_fwd_ref(gate_big, up_big, 10.0)
    fwd_single = dsv41_mod._dsv41_clamped_swiglu_fwd_chunk(gate_big, up_big, 10.0)
    assert torch.equal(fwd_chunked, fwd_single)

    dg_chunked, du_chunked = dsv41_mod._dsv41_clamped_swiglu_bwd_ref(dact_big, gate_big, up_big, 10.0)
    dg_single, du_single = dsv41_mod._dsv41_clamped_swiglu_bwd_chunk(dact_big, gate_big, up_big, 10.0)
    assert torch.equal(dg_chunked, dg_single)
    assert torch.equal(du_chunked, du_single)

    # 2. Verify _dsv41_shared_expert_bwd_core routes through sm100_fp8_linear_backward
    #    with shared prequant_x_t + in-place dx_accum and exact BF16 reference parity.
    real_sig = inspect.signature(fp8_bwd_mod.sm100_fp8_linear_backward)
    lin_calls: list[dict[str, Any]] = []
    prequant_calls: list[tuple[int, int]] = []

    def _spy_prequant_col_t(x_in: torch.Tensor, *, use_ue8m0: bool = True):
        assert use_ue8m0 is True
        prequant_calls.append((int(x_in.shape[0]), int(x_in.shape[1])))
        return (x_in.detach(), torch.ones((1,), dtype=torch.int32))

    def _spy_sm100_fp8_linear_backward(*args: Any, **kwargs: Any):
        bound = real_sig.bind(*args, **kwargs)
        bound.apply_defaults()
        lin_calls.append(dict(bound.arguments))
        g_t = bound.arguments["grad_out"].to(torch.bfloat16)
        x_t = bound.arguments["x"].to(torch.bfloat16)
        w_t = bound.arguments["weight"].to(torch.bfloat16)
        dx_acc = bound.arguments["dx_accum"]
        need_x = bool(bound.arguments["need_x"])
        need_w = bool(bound.arguments["need_w"])
        dx = None
        if need_x:
            dx_part = torch.mm(g_t, w_t).to(bound.arguments["x_dtype"])
            if dx_acc is not None:
                dx_acc.add_(dx_part)
                dx = dx_acc
            else:
                dx = dx_part
        dw = torch.mm(g_t.t(), x_t).to(bound.arguments["w_dtype"]) if need_w else None
        return dx, dw

    monkeypatch.setattr(dsv41_mod, "_dsv41_shared_expert_fp8_bwd_eligible", lambda *_a: True)
    monkeypatch.setattr(dsv41_mod, "_SHARED_EXPERT_FP8_WGRAD_PREQUANT_MIN_M", 2)
    monkeypatch.setattr(dsv41_mod, "_SHARED_EXPERT_FP8_WGRAD_PREQUANT_MIN_MACS", 1)
    monkeypatch.setattr(fp8_bwd_mod, "sm100_fp8_linear_backward", _spy_sm100_fp8_linear_backward)
    monkeypatch.setattr(fp8_bwd_mod, "fp8_quantize_col_128x1_transposed_packed", _spy_prequant_col_t)

    torch.manual_seed(303)
    m, h_dim, inter = 6, 32, 16
    x = torch.randn((m, h_dim), dtype=torch.bfloat16)
    w1 = torch.randn((inter, h_dim), dtype=torch.bfloat16)
    w3 = torch.randn((inter, h_dim), dtype=torch.bfloat16)
    w2 = torch.randn((h_dim, inter), dtype=torch.bfloat16)
    gate = torch.mm(x, w1.t())
    up = torch.mm(x, w3.t())
    act = dsv41_mod._dsv41_clamped_swiglu_fwd_ref(gate, up, 10.0)
    grad_out = torch.randn((m, h_dim), dtype=torch.bfloat16)

    dx_fp8, dw1_fp8, dw3_fp8, dw2_fp8 = dsv41_mod._dsv41_shared_expert_bwd_core(
        grad_out,
        x,
        gate,
        up,
        act,
        w1,
        w3,
        w2,
        swiglu_limit=10.0,
        needs=(True, True, True, True),
        x_dtype=torch.bfloat16,
        w1_dtype=torch.bfloat16,
        w3_dtype=torch.bfloat16,
        w2_dtype=torch.bfloat16,
        use_fp8=True,
    )
    dx_ref, dw1_ref, dw3_ref, dw2_ref = dsv41_mod._dsv41_shared_expert_bwd_core(
        grad_out,
        x,
        gate,
        up,
        act,
        w1,
        w3,
        w2,
        swiglu_limit=10.0,
        needs=(True, True, True, True),
        x_dtype=torch.bfloat16,
        w1_dtype=torch.bfloat16,
        w3_dtype=torch.bfloat16,
        w2_dtype=torch.bfloat16,
        use_fp8=False,
    )
    assert len(lin_calls) == 3
    assert prequant_calls == [(m, h_dim)]
    assert lin_calls[1]["prequant_x_t"] is not None
    assert lin_calls[2]["prequant_x_t"] is lin_calls[1]["prequant_x_t"]
    assert lin_calls[2]["dx_accum"] is dx_fp8
    assert dx_fp8 is not None and dx_ref is not None and torch.equal(dx_fp8, dx_ref)
    assert dw1_fp8 is not None and dw1_ref is not None and torch.equal(dw1_fp8, dw1_ref)
    assert dw3_fp8 is not None and dw3_ref is not None and torch.equal(dw3_fp8, dw3_ref)
    assert dw2_fp8 is not None and dw2_ref is not None and torch.equal(dw2_fp8, dw2_ref)

    # 3. Verify _Dsv41SharedExpertFn autograd path propagates use_fp8_bwd and #94 P2 dead code is gone.
    cfg = _tiny_dsv41_config(fp8_aligned=False, with_vision=False)
    shared = dsv41_mod.DeepseekV41SharedExpert(cfg.get_text_config()).to(torch.bfloat16)
    shared._dsv41_fp8_w8a8 = True
    shared._dsv41_fp8_backward = True
    lin_calls.clear()
    prequant_calls.clear()
    x_req = torch.randn((4, cfg.hidden_size), dtype=torch.bfloat16, requires_grad=True)
    y_shared = shared(x_req)
    y_shared.float().square().mean().backward()
    assert len(lin_calls) == 3
    assert x_req.grad is not None and torch.isfinite(x_req.grad).all()

    dec_src = inspect.getsource(dsv41_mod.DeepseekV41DecoderLayer.forward)
    assert "_deepseek_v41_decoder_forward" not in dec_src


def test_cpu_dsv41_fp8_all_gather_comm_overlap_and_predicates() -> None:
    """Verify DeepSeek-V4.1 FP32/expert predicates, root FP32 coalescing, and compact dense unsharded-after-fwd."""
    from types import SimpleNamespace
    from torch.distributed.fsdp import FSDPModule, MixedPrecisionPolicy

    from invariant_kernel.integrations.transformers.deepseek_v41.modeling import (
        DeepseekV41Experts,
    )
    from invariant_kernel.integrations.veomni.fp8_all_gather import (
        _is_deepseek_v41_model,
        _is_fp32_contract_param_name,
        _is_glm5_fp8_dense_linear,
        _is_glm5_fp8_expert_module,
        configure_glm5_fsdp2_comm_overlap,
    )

    for fp32_name in (
        "model.layers.0.hc_attn_fn",
        "model.layers.0.hc_ffn_base",
        "model.layers.0.attn.attn_sink",
        "model.layers.0.ffn.gate.weight",
    ):
        assert _is_fp32_contract_param_name(fp32_name), f"missing FP32 contract for {fp32_name}"
    assert not _is_fp32_contract_param_name("model.layers.0.attn.wq_a.weight")

    cfg = _tiny_dsv41_config(fp8_aligned=False, with_vision=False)
    exp_mod = DeepseekV41Experts(cfg.get_text_config())
    assert _is_glm5_fp8_expert_module("model.layers.0.ffn.experts", exp_mod)

    lin_fp8 = torch.nn.Linear(128, 128, bias=False)
    lin_fp8._dsv41_fp8_w8a8 = True
    lin_fp8._dsv41_tp_tree_leaves = 1
    assert _is_glm5_fp8_dense_linear("model.layers.0.attn.wq_a", lin_fp8)
    lin_fp8._dsv41_tp_tree_leaves = 8
    assert not _is_glm5_fp8_dense_linear("model.layers.0.attn.wo_b", lin_fp8)

    # Build lightweight FSDPModule-subclassed DeepSeek-V4.1 hierarchy (2 compact dense + 1 heavy Engram layer).
    class _StubParam:
        def __init__(self, orig_shape: tuple[int, ...], dtype: torch.dtype, pname: str) -> None:
            self._orig_size = torch.Size(orig_shape)
            self.sharded_param = torch.empty((1,), dtype=dtype)
            self.post_forward_mesh_info: Any = object()
            self._module_info = SimpleNamespace(param_name=pname, module=None)
            self.mp_policy: Any = None

        def init_dtype_attrs(self, mp: Any) -> None:
            self.mp_policy = mp

    class _StubGroup:
        def __init__(self, params: list[_StubParam], param_dtype: torch.dtype | None) -> None:
            self.fsdp_params = list(params)
            self.mp_policy = MixedPrecisionPolicy(param_dtype=param_dtype, reduce_dtype=torch.float32)
            self.post_forward_mesh_info: Any = object()
            self.reshard_after_backward = True
            self._reset_sharded_params = False
            self.mesh_info = SimpleNamespace(shard_mesh_size=1, shard_process_group="pg0")
            self.offload_policy = None
            self.device = torch.device("cpu")
            self.gradient_divide_factor = None
            self.reduce_grads = True
            self.reduce_scatter_unused_params = False
            self.force_sum_reduction_for_comms = False
            self.modules: tuple[Any, ...] = ()

    class _StubFSDP(torch.nn.Module, FSDPModule):
        def __new__(cls, *args: Any, **kwargs: Any):
            return torch.nn.Module.__new__(cls)

        def __init__(self, groups: list[_StubGroup]) -> None:
            super().__init__()
            for g in groups:
                g.modules = (self,)
            self._state = SimpleNamespace(
                _is_root=None,
                _fsdp_param_groups=groups,
                _modules=(self,),
                _states_to_forward_prefetch=[],
                _states_to_backward_prefetch=[],
            )

        def _get_fsdp_state(self) -> Any:
            return self._state

    layers = torch.nn.ModuleList()
    for idx in range(3):
        # Layer 0 simulates a 630 MiB Engram dense layer (<= 640 MiB cap, kept unsharded);
        # Layer 1 simulates an oversized 700 MiB layer (> 640 MiB cap, stays resharded).
        if idx == 0:
            dense_elems = 315 * 1024 * 1024
        elif idx == 1:
            dense_elems = 350 * 1024 * 1024
        else:
            dense_elems = 16 * 1024 * 1024
        dense_grp = _StubGroup([_StubParam((dense_elems,), torch.bfloat16, "wq_a.weight")], torch.bfloat16)
        hc_grp = _StubGroup([_StubParam((24, 256), torch.float32, "hc_attn_fn")], None)
        gate_grp = _StubGroup([_StubParam((16, 256), torch.float32, "gate.weight")], None)
        gate_mod = _StubFSDP([gate_grp])
        layer_mod = _StubFSDP([dense_grp, hc_grp])
        layer_mod.gate = gate_mod
        layers.append(layer_mod)

    root = _StubFSDP([_StubGroup([_StubParam((1024, 256), torch.bfloat16, "embed.weight")], torch.bfloat16)])
    root.config = SimpleNamespace(model_type="deepseek_v41")
    root.model = torch.nn.Module()
    root.model.layers = layers
    assert _is_deepseek_v41_model(root)

    summary = configure_glm5_fsdp2_comm_overlap(root)
    # DeepSeek-V4.1 defaults skip small-FP32 coalescing (rejected +595ms tail RS & 11.8 GiB retries),
    # while keeping dense layers <= 640 MiB unsharded after forward!
    assert summary["fp32_groups_coalesced_from"] == 0
    assert summary["fp32_groups_coalesced_to"] == 0
    assert summary["fp32_params_coalesced"] == 0
    # L0 (630 MiB <= 640 MiB) and L2 (32 MiB) kept unsharded after forward; oversized L1 (700 MiB > 640 MiB) stays resharded!
    assert summary["dense_groups_kept_unsharded_after_forward"] == 2
    assert layers[0]._get_fsdp_state()._fsdp_param_groups[0].post_forward_mesh_info is None
    assert layers[0]._get_fsdp_state()._fsdp_param_groups[0].reshard_after_backward is True
    assert layers[1]._get_fsdp_state()._fsdp_param_groups[0].post_forward_mesh_info is not None
    assert layers[2]._get_fsdp_state()._fsdp_param_groups[0].post_forward_mesh_info is None

    # Explicit opt-in coalesce_small_fp32_groups=True still coalesces 6 per-layer FP32 groups -> 1 root group.
    summary_explicit = configure_glm5_fsdp2_comm_overlap(root, coalesce_small_fp32_groups=True)
    assert summary_explicit["fp32_groups_coalesced_from"] == 6
    assert summary_explicit["fp32_groups_coalesced_to"] == 1
    assert summary_explicit["fp32_params_coalesced"] == 6


def test_cpu_dsv41_bench_random_engram_init_and_vit_exclusion() -> None:
    """Verify standalone VeOmni bench random init preserves Engram data_ptr and excludes frozen ViT."""
    import importlib.util
    import inspect

    cfg = _tiny_dsv41_config(fp8_aligned=False, with_vision=True)
    model = DeepseekV41ForCausalLM(cfg).to(dtype=torch.float32)

    bench_path = Path(__file__).resolve().parents[2] / "tools" / "bench_veomni_train_standalone.py"
    spec = importlib.util.spec_from_file_location("_dsv41_bench_mod", bench_path)
    assert spec is not None and spec.loader is not None
    bench_mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(bench_mod)

    engram_ptrs: dict[str, int] = {}
    with torch.no_grad():
        for name, buf in model.named_buffers():
            if name.endswith(".engram.embed.weight"):
                buf.view(torch.uint8).fill_(42)
                engram_ptrs[name] = int(buf.data_ptr())
            elif name.endswith(".engram.embed.scale"):
                buf.view(torch.uint8).fill_(99)
                engram_ptrs[name] = int(buf.data_ptr())
    assert len(engram_ptrs) >= 2

    bench_mod._init_random_weights_local_shards(model, seed=29)

    for name, buf in model.named_buffers():
        if name.endswith(".engram.embed.weight"):
            assert int(buf.data_ptr()) == engram_ptrs[name]
        elif name.endswith(".engram.embed.scale"):
            assert int(buf.data_ptr()) == engram_ptrs[name]

    for name, param in model.named_parameters():
        if name.endswith(".attn_sink"):
            assert bool((param == -1.0e30).all())
        elif name.endswith((".hc_attn_base", ".hc_ffn_base")):
            assert bool((param == 0.0).all())
        elif name.endswith((".hc_attn_scale", ".hc_ffn_scale", ".engram.q_weight", ".engram.k_weight")):
            assert bool((param == 1.0).all())

    bench_build_src = inspect.getsource(bench_mod._build_veomni_model_and_optimizer)
    assert "deepseek_v41_frozen_vit_backbone_parameters" in bench_build_src
    assert "temporarily_exclude_no_split_modules" in bench_build_src


def test_cpu_dsv41_inference_mode_followed_by_training_backward() -> None:
    """Verify VeRL ``inference_mode()`` compute_log_prob never taints lazy RoPE/Engram caches for Step-1 backward."""
    import invariant_kernel.integrations.transformers.deepseek_v41.modeling as dsv41_mod

    cfg = _tiny_dsv41_config(fp8_aligned=False, with_vision=False)
    model = _init_deterministic_tiny_model(cfg, seed=411, device=torch.device("cpu"))
    install_deepseek_v41_hf_forward(model, fp8_w8a8=False, strict=False)

    # Clear process-wide RoPE cache so lazy population occurs strictly inside torch.inference_mode().
    with dsv41_mod._ROPE_CACHE_LOCK:
        dsv41_mod._ROPE_CACHE.clear()

    cpu = torch.device("cpu")
    tcfg = cfg.get_text_config()
    attn0 = model.model.layers[0].attn
    eng1 = model.model.layers[1].engram
    assert eng1 is not None
    assert model.model.engram_layout is not None

    # Pre-taint Engram buffers & a RoPE cache entry as inference tensors to verify recovery too.
    with torch.inference_mode():
        cos_sin_fresh = attn0._rope_cache(cpu, 32)
        tmap, mult, primes, offsets = model.model._ensure_engram_hash_buffers(cpu)
        eng1.embed._buffers["weight"] = eng1.embed.weight.clone()
        eng1.embed._buffers["scale"] = eng1.embed.scale.clone()
        assert eng1.embed.weight.is_inference()
        hash_ids = torch.zeros((4, model.model.engram_layout.n_hash_cols), dtype=torch.long)
        _ = eng1.embed(hash_ids)

    assert not cos_sin_fresh.is_inference()
    with dsv41_mod._ROPE_CACHE_LOCK:
        assert len(dsv41_mod._ROPE_CACHE) > 0
        for cached_tbl in dsv41_mod._ROPE_CACHE.values():
            assert not cached_tbl.is_inference()
        # Also test cloning an existing tainted entry already sitting in _ROPE_CACHE.
        first_key = next(iter(dsv41_mod._ROPE_CACHE))
        with torch.inference_mode():
            dsv41_mod._ROPE_CACHE[first_key] = dsv41_mod._ROPE_CACHE[first_key].clone()
        assert dsv41_mod._ROPE_CACHE[first_key].is_inference()

    cos_sin_recovered = attn0._rope_cache(cpu, 32)
    assert not cos_sin_recovered.is_inference()
    for name, buf in (
        ("_engram_token_map", tmap),
        ("_engram_multipliers", mult),
        ("_engram_primes", primes),
        ("_engram_offsets", offsets),
        ("engram.embed.weight", eng1.embed.weight),
        ("engram.embed.scale", eng1.embed.scale),
    ):
        assert not buf.is_inference(), f"{name} leaked inference-mode taint"

    # Verify the cached RoPE table can be saved in autograd.Function.save_for_backward (mirrors _Dsv41InterleavedRopeFn).
    class _SaveCacheFn(torch.autograd.Function):
        @staticmethod
        def forward(ctx: Any, x: torch.Tensor, cache: torch.Tensor) -> torch.Tensor:
            ctx.save_for_backward(cache)
            return x * cache[: x.shape[0], : x.shape[1]].to(x.dtype)

        @staticmethod
        def backward(ctx: Any, grad_out: torch.Tensor):
            (cache,) = ctx.saved_tensors
            return grad_out * cache[: grad_out.shape[0], : grad_out.shape[1]].to(grad_out.dtype), None

    x_rope = torch.randn((4, attn0.rope_head_dim), dtype=torch.bfloat16, requires_grad=True)
    y_rope = _SaveCacheFn.apply(x_rope, cos_sin_recovered)
    y_rope.float().square().mean().backward()
    assert x_rope.grad is not None and torch.isfinite(x_rope.grad).all()

    # Verify Engram training forward + backward succeeds cleanly right after inference_mode().
    h_in = torch.randn((4, tcfg.hc_mult, tcfg.hidden_size), dtype=torch.bfloat16, requires_grad=True)
    y_eng = eng1(h_in, hash_ids)
    y_eng.float().square().mean().backward()
    assert h_in.grad is not None and torch.isfinite(h_in.grad).all()
    assert eng1.wkv.weight.grad is not None and torch.isfinite(eng1.wkv.weight.grad).all()


@pytest.mark.parametrize(
    "mode",
    ["naked_hf", "hf_installed", "veomni_installed", "veomni_fsdp2_subclassed"],
)
def test_cpu_dsv41_gradient_checkpointing_layer_pass1_pass2_and_non_view_outputs(
    mode: str,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Verify ``DeepseekV41DecoderLayer(GradientCheckpointingLayer)`` runs Pass-1/Pass-2 once and returns non-views."""
    from transformers.modeling_layers import GradientCheckpointingLayer

    from invariant_kernel.integrations.transformers.deepseek_v41.modeling import (
        DeepseekV41DecoderLayer,
    )
    from invariant_kernel.integrations.transformers._moe_ep_base import Fp32WeightCarrier
    from invariant_kernel.kernels.deepseek_v41.router_rope import (
        dsv41_active_checkpoint_frame,
    )

    assert issubclass(DeepseekV41DecoderLayer, GradientCheckpointingLayer)

    cfg = _tiny_dsv41_config(fp8_aligned=False, with_vision=False)
    cfg.text_config.kv_source_layer_ids = [2]
    model = _init_deterministic_tiny_model(cfg, seed=521, device=torch.device("cpu"))
    if mode == "hf_installed":
        install_deepseek_v41_hf_forward(model, fp8_w8a8=False, strict=False)
    elif mode in ("veomni_installed", "veomni_fsdp2_subclassed"):
        install_deepseek_v41_veomni_forward(model, fp8_w8a8=False, strict=False)

    ckpt_kwargs: dict[str, Any] = {"use_reentrant": False}
    if mode == "veomni_fsdp2_subclassed":
        ckpt_kwargs["early_stop"] = True
    model.gradient_checkpointing_enable(gradient_checkpointing_kwargs=ckpt_kwargs)
    if mode == "veomni_fsdp2_subclassed":
        fake_fsdp_cls = type("FSDPDeepseekV41DecoderLayer", (DeepseekV41DecoderLayer,), {})
        for layer in model.model.layers:
            layer.__class__ = fake_fsdp_cls
    model.train()

    for layer in model.model.layers:
        assert getattr(layer, "gradient_checkpointing", False) is True
        assert callable(getattr(layer, "_gradient_checkpointing_func", None))

    # Exercise both a KV-source layer (L2) and a non-KV-source consumer layer (L3) on CPU
    # by stubbing `attn.forward` (dsv41_interleaved_rope is CUDA-only) while running real
    # mHC + norms + MoE + GradientCheckpointingLayer + _veomni_decoder_layer_forward!
    l2 = model.model.layers[2]
    l3 = model.model.layers[3]
    assert l2.attn.is_kv_source is True
    assert l3.attn.is_kv_source is False

    frame_log: dict[int, list[tuple[int, int]]] = {2: [], 3: []}
    ckpt_calls: dict[int, int] = {2: 0, 3: 0}

    for lid, layer in ((2, l2), (3, l3)):
        orig_ckpt = layer._gradient_checkpointing_func

        def _counting_ckpt(fn, *args, _lid=lid, _orig=orig_ckpt, **kwargs):
            ckpt_calls[_lid] += 1
            return _orig(fn, *args, **kwargs)

        layer._gradient_checkpointing_func = _counting_ckpt

        def _stub_attn_forward(
            x,
            position_ids,
            *,
            cu_seqlens_q,
            max_seqlen_q,
            shared_compress_kv=None,
            shared_cu_seqlens_c=None,
            shared_index_k=None,
            shared_topk_idxs=None,
            shared_candidates=None,
            _layer=layer,
            _lid=lid,
        ):
            del position_ids, cu_seqlens_q, max_seqlen_q, shared_index_k, shared_topk_idxs, shared_candidates
            cmode, cframe = dsv41_active_checkpoint_frame()
            frame_log[_lid].append((cmode, id(cframe) if cframe is not None else 0))
            q_proj = _layer.attn.wq_a(x)
            reps = max(1, (_layer.attn.wo_b.in_features + q_proj.shape[-1] - 1) // q_proj.shape[-1])
            out_attn = _layer.attn.wo_b(q_proj.repeat(1, reps)[:, : _layer.attn.wo_b.in_features])
            if _layer.attn.is_kv_source:
                new_kv = _layer.attn.wkv(x) * 0.5
                return out_attn, new_kv, shared_cu_seqlens_c, None, None, None
            assert shared_compress_kv is not None
            out_attn = out_attn + shared_compress_kv.mean(dim=-1, keepdim=True) * 0.1
            return out_attn, shared_compress_kv, shared_cu_seqlens_c, None, None, None

        monkeypatch.setattr(layer.attn, "forward", _stub_attn_forward)

        def _stub_ffn_forward(x_in, image_mask=None, _layer=layer):
            del image_mask
            return _layer.ffn.shared_experts(x_in)

        monkeypatch.setattr(layer.ffn, "forward", _stub_ffn_forward)

    tcfg = cfg.get_text_config()
    t_rows = 6
    h_in = torch.randn((t_rows, tcfg.hc_mult, tcfg.hidden_size), dtype=torch.bfloat16, requires_grad=True)
    pre_in = torch.full((t_rows, tcfg.hc_mult), 0.25, dtype=torch.float32, requires_grad=True)
    pos = torch.arange(t_rows, dtype=torch.long)
    cu = torch.tensor([0, t_rows], dtype=torch.int32)

    out2 = l2(h_in, Fp32WeightCarrier(pre_in), pos, cu, t_rows)
    h2, pre2, kv2, *_ = out2
    assert kv2 is not None and kv2.requires_grad
    for t in out2:
        if isinstance(t, torch.Tensor) and t.requires_grad:
            assert t._base is None, f"L2 returned grad-requiring view tensor: {tuple(t.shape)}"

    # Pass a view of kv2 into consumer L3 (simulating FSDP2 RegisterPostBackwardFunction input view).
    kv2_view = kv2.view_as(kv2)
    assert kv2_view._base is not None
    out3 = l3(h2, Fp32WeightCarrier(pre2), pos, cu, t_rows, shared_compress_kv=kv2_view)
    h3, pre3, kv3, *_ = out3
    assert kv3 is None, "non-KV-source consumer layer must return None (never echo FSDP2 input view)"
    for t in out3:
        if isinstance(t, torch.Tensor) and t.requires_grad:
            assert t._base is None, f"L3 returned grad-requiring view tensor: {tuple(t.shape)}"

    (h3.float().square().mean() + pre3.float().square().mean()).backward()

    # Every layer must checkpoint EXACTLY ONCE (no silent bypass, no double-checkpointing)
    # and observe Pass-1 (mode=1) + Pass-2 (mode=2) sharing the exact same _CheckpointFrame!
    for lid in (2, 3):
        assert ckpt_calls[lid] == 1, f"mode={mode} L{lid} ckpt_calls={ckpt_calls[lid]} (expected 1)"
        assert len(frame_log[lid]) == 2, f"mode={mode} L{lid} frame_log={frame_log[lid]}"
        assert frame_log[lid][0][0] == 1 and frame_log[lid][1][0] == 2
        assert frame_log[lid][0][1] != 0 and frame_log[lid][0][1] == frame_log[lid][1][1]

    # Verify gradients propagated through checkpointed L3 back to L2's wkv (via kwarg shared_compress_kv)
    # and through unwrapped FP32 pre_mix across GradientCheckpointingLayer!
    assert l2.attn.wkv.weight.grad is not None and float(l2.attn.wkv.weight.grad.abs().max()) > 0.0
    assert l3.hc_ffn_fn.grad is not None and torch.isfinite(l3.hc_ffn_fn.grad).all()
    assert h_in.grad is not None and torch.isfinite(h_in.grad).all()
    assert pre_in.grad is not None and torch.isfinite(pre_in.grad).all()


def test_cpu_dsv41_engram_pass2_embed_cache_and_hoisted_comp_global(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Verify Pass-1->Pass-2 Engram embed skip (0-ULP + zero leak) and hoisted index-source ``comp_global``."""
    import gc

    import invariant_kernel.integrations.transformers.deepseek_v41.modeling as dsv41_mod
    from invariant_kernel.integrations.transformers._moe_ep_base import Fp32WeightCarrier

    # ---- Part A: Engram Pass-1 -> Pass-2 raw_embed cache (skip 2nd lookup, 0-ULP, zero leak) ----
    cfg = _tiny_dsv41_config(fp8_aligned=False, with_vision=False)
    cfg.text_config.kv_source_layer_ids = [2]
    cfg.text_config.index_source_layer_ids = [2]
    model = _init_deterministic_tiny_model(cfg, seed=733, device=torch.device("cpu"))
    install_deepseek_v41_veomni_forward(model, fp8_w8a8=False, strict=False)

    l1 = model.model.layers[1]
    assert l1.engram is not None

    # Populate non-zero FP8 Engram weights so raw_embed carries real signal.
    with torch.no_grad():
        torch.manual_seed(734)
        l1.engram.embed.weight.copy_(
            (torch.randn(l1.engram.embed.weight.shape) * 0.5).to(torch.float8_e4m3fn)
        )

    def _stub_l1_attn(x, *_a, **_kw):
        return x, None, None, None, None, None

    def _stub_l1_ffn(x, image_mask=None):
        del image_mask
        return l1.ffn.shared_experts(x)

    monkeypatch.setattr(l1.attn, "forward", _stub_l1_attn)
    monkeypatch.setattr(l1.ffn, "forward", _stub_l1_ffn)

    embed_calls = 0
    orig_embed_fwd = l1.engram.embed.forward

    def _counting_embed(indices: torch.Tensor) -> torch.Tensor:
        nonlocal embed_calls
        embed_calls += 1
        return orig_embed_fwd(indices)

    monkeypatch.setattr(l1.engram.embed, "forward", _counting_embed)

    tcfg = cfg.get_text_config()
    t_rows = 8
    torch.manual_seed(735)
    h_base = torch.randn((t_rows, tcfg.hc_mult, tcfg.hidden_size), dtype=torch.bfloat16)
    pre_base = torch.full((t_rows, tcfg.hc_mult), 0.25, dtype=torch.float32)
    pos = torch.arange(t_rows, dtype=torch.long)
    cu = torch.tensor([0, t_rows], dtype=torch.int32)
    hash_ids = torch.randint(
        0, l1.engram.embed.num_embeddings, (t_rows, model.model.engram_layout.n_hash_cols), dtype=torch.int64
    )
    eng_mask = torch.ones((t_rows,), dtype=torch.bool)
    eng_mask[0] = False

    # 1. Uncheckpointed eager baseline.
    model.train()
    h_eager = h_base.clone().requires_grad_(True)
    pre_eager = pre_base.clone().requires_grad_(True)
    out_h_eager, out_pre_eager, *_ = l1(
        h_eager,
        Fp32WeightCarrier(pre_eager),
        pos,
        cu,
        t_rows,
        engram_hash_ids=hash_ids,
        engram_mask=eng_mask,
    )
    (out_h_eager.float().square().mean() + out_pre_eager.float().square().mean()).backward()
    assert embed_calls == 1
    assert len(dsv41_mod._CHECKPOINT_ENGRAM_EMBED_CACHE) == 0
    g_h_eager = h_eager.grad.detach().clone()
    g_wkv_eager = l1.engram.wkv.weight.grad.detach().clone()
    g_q_eager = l1.engram.q_weight.grad.detach().clone()
    g_k_eager = l1.engram.k_weight.grad.detach().clone()

    # 2. Checkpointed (use_reentrant=False, early_stop=True): Pass-1 + Pass-2 must call embed ONCE!
    model.zero_grad(set_to_none=True)
    embed_calls = 0
    model.gradient_checkpointing_enable(
        gradient_checkpointing_kwargs={"use_reentrant": False, "early_stop": True}
    )
    model.train()
    h_ckpt = h_base.clone().requires_grad_(True)
    pre_ckpt = pre_base.clone().requires_grad_(True)
    out_h_ckpt, out_pre_ckpt, *_ = l1(
        h_ckpt,
        Fp32WeightCarrier(pre_ckpt),
        pos,
        cu,
        t_rows,
        engram_hash_ids=hash_ids,
        engram_mask=eng_mask,
    )
    assert embed_calls == 1
    assert len(dsv41_mod._CHECKPOINT_ENGRAM_EMBED_CACHE) == 1
    assert torch.equal(out_h_ckpt.view(torch.uint16), out_h_eager.view(torch.uint16))
    assert torch.equal(out_pre_ckpt.view(torch.int32), out_pre_eager.view(torch.int32))
    (out_h_ckpt.float().square().mean() + out_pre_ckpt.float().square().mean()).backward()
    assert embed_calls == 1, f"Pass-2 recompute must reuse cached Engram embed (got {embed_calls} calls)"
    assert len(dsv41_mod._CHECKPOINT_ENGRAM_EMBED_CACHE) == 0, "Pass-2 must pop Engram embed cache entry"
    assert torch.allclose(h_ckpt.grad, g_h_eager, atol=1e-6, rtol=1e-5)
    assert torch.allclose(l1.engram.wkv.weight.grad, g_wkv_eager, atol=1e-6, rtol=1e-5)
    assert torch.allclose(l1.engram.q_weight.grad, g_q_eager, atol=1e-6, rtol=1e-5)
    assert torch.allclose(l1.engram.k_weight.grad, g_k_eager, atol=1e-6, rtol=1e-5)

    # 3. Abandoned forward (no backward / exception path): WeakKeyDictionary auto-frees on GC.
    embed_calls = 0
    h_drop = h_base.clone().requires_grad_(True)
    pre_drop = pre_base.clone().requires_grad_(True)
    out_drop = l1(
        h_drop, Fp32WeightCarrier(pre_drop), pos, cu, t_rows, engram_hash_ids=hash_ids, engram_mask=eng_mask
    )
    assert len(dsv41_mod._CHECKPOINT_ENGRAM_EMBED_CACHE) == 1
    del out_drop
    gc.collect()
    assert len(dsv41_mod._CHECKPOINT_ENGRAM_EMBED_CACHE) == 0

    # 4. Eval / no_grad never populates cache.
    model.eval()
    with torch.no_grad():
        l1(h_base, Fp32WeightCarrier(pre_base), pos, cu, t_rows, engram_hash_ids=hash_ids, engram_mask=eng_mask)
    assert len(dsv41_mod._CHECKPOINT_ENGRAM_EMBED_CACHE) == 0

    # 5. Forward hook attached on engram.embed disables Pass-2 skip so hooks always fire.
    model.train()
    model.zero_grad(set_to_none=True)
    embed_calls = 0
    hook_hits = 0
    handle = l1.engram.embed.register_forward_hook(lambda _m, _i, _o: None)
    try:
        def _count_hook(_m, _i, _o):
            nonlocal hook_hits
            hook_hits += 1

        handle2 = l1.engram.embed.register_forward_hook(_count_hook)
        try:
            h_hk = h_base.clone().requires_grad_(True)
            pre_hk = pre_base.clone().requires_grad_(True)
            oh_hk, op_hk, *_ = l1(
                h_hk, Fp32WeightCarrier(pre_hk), pos, cu, t_rows, engram_hash_ids=hash_ids, engram_mask=eng_mask
            )
            (oh_hk.float().square().mean() + op_hk.float().square().mean()).backward()
        finally:
            handle2.remove()
    finally:
        handle.remove()
    assert embed_calls == 2 and hook_hits == 2
    assert len(dsv41_mod._CHECKPOINT_ENGRAM_EMBED_CACHE) == 0

    # ---- Part B: Hoist doc_c_offsets + comp_global once per index-source layer ----
    l2 = model.model.layers[2]
    l3 = model.model.layers[3]
    assert l2.attn.is_kv_source and l2.attn.is_index_source
    assert (not l3.attn.is_kv_source) and (not l3.attn.is_index_source)

    t_packed = 10
    cu_q = torch.tensor([0, 4, 10], dtype=torch.int32)
    pos_packed = torch.tensor([0, 1, 2, 3, 0, 1, 2, 3, 4, 5], dtype=torch.long)
    # Ratio=2 -> doc0 has 2 compressed tokens ([0, 2]), doc1 has 3 compressed tokens ([4, 6, 8]) -> cu_c = [0, 2, 5].
    expected_cu_c = torch.tensor([0, 2, 5], dtype=torch.int32)
    expected_group_starts = torch.tensor([0, 2, 4, 6, 8], dtype=torch.int32)
    stub_doc_local_topk = torch.tensor(
        [
            [-1, -1],
            [0, -1],
            [0, 1],
            [1, 0],
            [-1, -1],
            [0, -1],
            [1, 0],
            [2, 1],
            [0, 2],
            [2, -1],
        ],
        dtype=torch.int32,
    )
    # Expected global indices in kv_all = [win_kv (10), comp_kv (5)]:
    # doc0 offset = 10 + 0 = 10; doc1 offset = 10 + 2 = 12; -1 preserved.
    expected_comp_global = torch.tensor(
        [
            [-1, -1],
            [10, -1],
            [10, 11],
            [11, 10],
            [-1, -1],
            [12, -1],
            [13, 12],
            [14, 13],
            [12, 14],
            [14, -1],
        ],
        dtype=torch.int32,
    )

    indexer_calls = 0
    comp_global_calls = 0
    seen_topk_all: list[torch.Tensor] = []

    orig_build_comp_global = dsv41_mod._dsv41_build_comp_global_topk

    def _spy_build_comp_global(*args, **kwargs):
        nonlocal comp_global_calls
        comp_global_calls += 1
        return orig_build_comp_global(*args, **kwargs)

    def _stub_rope(x, positions, cos_sin, *, inverse=False, inplace=False, head_dim=None):
        del positions, cos_sin, inverse, inplace, head_dim
        return x.clone()

    def _stub_rope_cache(device, max_pos_plus_one, **_kw):
        return torch.ones((max_pos_plus_one, tcfg.qk_rope_head_dim), device=device, dtype=torch.float32)

    def _stub_win_topk(pos_f, *, window_size, ring_mode=False, doc_local=False):
        del window_size, ring_mode, doc_local
        return torch.arange(int(pos_f.shape[0]), dtype=torch.int32, device=pos_f.device).unsqueeze(-1)

    def _stub_group_starts(
        t_tot, *, ratio, device, cu_seqlens=None, position_ids=None, packed_lengths=None, **_kw
    ):
        del t_tot, ratio, cu_seqlens, position_ids, packed_lengths
        return expected_group_starts.to(device=device), expected_cu_c.to(device=device)

    def _stub_compressor(x_2d, wkv_w, wgate_w, norm_w, *, ratio, eps, group_token_starts=None, **_kw):
        del wgate_w, norm_w, ratio, eps
        assert group_token_starts is not None
        gathered = x_2d.index_select(0, group_token_starts.to(torch.int64))
        return torch.nn.functional.linear(gathered, wkv_w)

    def _stub_router_logits(x_2d, w_idx, **_kw):
        return torch.nn.functional.linear(x_2d.float(), w_idx.float())

    def _stub_indexer(*_args, pack_uint16=False, **_kw):
        nonlocal indexer_calls
        indexer_calls += 1
        assert pack_uint16 is False, "Hoisted training path must emit int32 directly (no redundant u16 roundtrip)"
        return None, stub_doc_local_topk.clone(), None

    def _stub_sparse_mqa(q, kv_all, attn_sink, topk_all, *, sm_scale, apply_inv_rope_cos_sin=None):
        del attn_sink, sm_scale
        assert apply_inv_rope_cos_sin is not None
        seen_topk_all.append(topk_all.detach().clone())
        # Differentiable dependency on both q and kv_all (including out_compress_kv slice).
        kv_summary = kv_all.mean(dim=0, keepdim=True).unsqueeze(1)
        return q * 0.5 + kv_summary * 0.1

    def _stub_wo_a(o_grouped, wo_a_w, *, n_groups):
        t_n = o_grouped.shape[0]
        w_3d = wo_a_w.reshape(n_groups, -1, o_grouped.shape[-1])
        return torch.einsum("tgi,goi->tgo", o_grouped.float(), w_3d.float()).to(o_grouped.dtype)

    monkeypatch.setattr(dsv41_mod, "_dsv41_build_comp_global_topk", _spy_build_comp_global)
    monkeypatch.setattr(dsv41_mod, "dsv41_apply_trailing_rope", _stub_rope)
    monkeypatch.setattr(dsv41_mod, "_get_dsv41_rope_cache", _stub_rope_cache)
    monkeypatch.setattr(dsv41_mod, "dsv41_build_window_topk_idxs", _stub_win_topk)
    monkeypatch.setattr(dsv41_mod, "dsv41_build_compressor_group_starts", _stub_group_starts)
    monkeypatch.setattr(dsv41_mod, "dsv41_compressor_forward", _stub_compressor)
    monkeypatch.setattr(dsv41_mod, "dsv41_router_logits", _stub_router_logits)
    monkeypatch.setattr(dsv41_mod, "dsv41_indexer_scores_and_topk_contiguous", _stub_indexer)
    monkeypatch.setattr(dsv41_mod, "dsv41_sparse_mqa_autograd", _stub_sparse_mqa)
    monkeypatch.setattr(dsv41_mod, "dsv41_grouped_wo_a_bf16", _stub_wo_a)
    monkeypatch.setattr(l2.ffn, "forward", lambda x, image_mask=None: l2.ffn.shared_experts(x))
    monkeypatch.setattr(l3.ffn, "forward", lambda x, image_mask=None: l3.ffn.shared_experts(x))

    model.zero_grad(set_to_none=True)
    model.train()
    h2_in = torch.randn((t_packed, tcfg.hc_mult, tcfg.hidden_size), dtype=torch.bfloat16, requires_grad=True)
    pre2_in = torch.full((t_packed, tcfg.hc_mult), 0.25, dtype=torch.float32, requires_grad=True)

    h2_out, pre2_out, kv2, cu_c2, idx_k2, topk2, cands2 = l2(
        h2_in, Fp32WeightCarrier(pre2_in), pos_packed, cu_q, 6
    )
    assert kv2 is not None and cu_c2 is not None and topk2 is not None
    assert topk2.dtype is torch.int32 and topk2._base is None
    assert torch.equal(topk2, expected_comp_global)

    h3_out, pre3_out, kv3, cu_c3, idx_k3, topk3, cands3 = l3(
        h2_out,
        Fp32WeightCarrier(pre2_out),
        pos_packed,
        cu_q,
        6,
        shared_compress_kv=kv2,
        shared_cu_seqlens_c=cu_c2,
        shared_index_k=idx_k2,
        shared_topk_idxs=topk2,
        shared_candidates=cands2,
    )
    assert kv3 is None and cu_c3 is None and idx_k3 is None and topk3 is None and cands3 is None

    (h3_out.float().square().mean() + pre3_out.float().square().mean()).backward()

    # Across all 4 layer-passes (L2 Pass-1, L3 Pass-1, L3 Pass-2, L2 Pass-2):
    # - indexer runs ONCE (L2 Pass-1 only; L2 Pass-2 hits Dsv41IndexerPass2Cache; L3 is consumer)
    # - _dsv41_build_comp_global_topk runs ONCE (L2 Pass-1 only; reused on L3 Pass-1/2 and L2 Pass-2!)
    assert indexer_calls == 1, f"expected 1 indexer call across L2+L3 Pass-1/2, got {indexer_calls}"
    assert comp_global_calls == 1, (
        f"expected 1 _dsv41_build_comp_global_topk call across L2+L3 Pass-1/2, got {comp_global_calls}"
    )
    assert len(seen_topk_all) == 4
    for call_idx, tk in enumerate(seen_topk_all):
        assert torch.equal(tk[:, 1:], expected_comp_global), f"topk_all mismatch on call {call_idx}"
    assert h2_in.grad is not None and torch.isfinite(h2_in.grad).all()
    assert pre2_in.grad is not None and torch.isfinite(pre2_in.grad).all()
    assert l2.attn.compressor is not None and l2.attn.compressor.wkv.weight.grad is not None


def test_cpu_dsv41_bf16_row_parallel_tree_routes_canonical_linear_to_sm100_tp_tree(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Verify ``dsv41_bf16_row_parallel_tree_forward`` routes canonical BF16 linear to SM100 fast path."""
    import invariant_kernel.kernels.deepseek_v41.ep_tree as ep_tree_mod
    from invariant_kernel.integrations.transformers.deepseek_v41.modeling import (
        deepseek_v41_bf16_linear_forward,
    )

    assert getattr(deepseek_v41_bf16_linear_forward, "_is_canonical_dsv41_bf16_linear", False) is True

    class _FakeCudaTensor:
        def __init__(self, data: torch.Tensor) -> None:
            self._data = data
            self.shape = data.shape
            self.dtype = data.dtype
            self.is_cuda = True
            self.device = torch.device("cuda", 0)

        def __getitem__(self, item: Any) -> torch.Tensor:
            return self._data[item]

    x_cpu = torch.randn((4, 128), dtype=torch.bfloat16)
    w_cpu = torch.randn((32, 128), dtype=torch.bfloat16)
    x_fake = _FakeCudaTensor(x_cpu)
    w_fake = _FakeCudaTensor(w_cpu)
    sentinel = torch.full((4, 32), 7.5, dtype=torch.bfloat16)

    tp_tree_calls: list[tuple[int, int]] = []

    def _spy_tp_tree(x_bf16: Any, w_bf16: Any, *, num_leaves: int, tp_size: int) -> torch.Tensor:
        assert x_bf16 is x_cpu and w_bf16 is w_cpu
        tp_tree_calls.append((int(num_leaves), int(tp_size)))
        return sentinel

    monkeypatch.setattr(ep_tree_mod, "is_sm100", lambda _dev: True)
    monkeypatch.setattr(ep_tree_mod, "_ensure_bf16_aligned16", lambda t: t._data if isinstance(t, _FakeCudaTensor) else t)
    monkeypatch.setattr(ep_tree_mod, "tp_row_parallel_linear_local_forward", _spy_tp_tree)

    # 1. Canonical deepseek_v41_bf16_linear_forward MUST take SM100 tp_row_parallel_linear_local_forward.
    out = ep_tree_mod.dsv41_bf16_row_parallel_tree_forward(
        x_fake,  # type: ignore[arg-type]
        w_fake,  # type: ignore[arg-type]
        tp_tree_leaves=8,
        bf16_linear_fn=deepseek_v41_bf16_linear_forward,
    )
    assert out is sentinel
    assert tp_tree_calls == [(8, 1)]

    # 2. Custom non-canonical bf16_linear_fn MUST still invoke the 8-leaf fallback loop.
    fallback_calls: list[tuple[tuple[int, ...], tuple[int, ...]]] = []

    def _custom_linear(x_leaf: torch.Tensor, w_leaf: torch.Tensor) -> torch.Tensor:
        fallback_calls.append((tuple(x_leaf.shape), tuple(w_leaf.shape)))
        return torch.nn.functional.linear(x_leaf, w_leaf)

    out_custom = ep_tree_mod.dsv41_bf16_row_parallel_tree_forward(
        x_fake,  # type: ignore[arg-type]
        w_fake,  # type: ignore[arg-type]
        tp_tree_leaves=8,
        bf16_linear_fn=_custom_linear,
    )
    assert len(fallback_calls) == 8
    assert all(xs == (4, 16) and ws == (32, 16) for xs, ws in fallback_calls)
    assert tp_tree_calls == [(8, 1)]
    assert out_custom.shape == (4, 32) and out_custom.dtype is torch.bfloat16

    # 3. Explicit use_sm100_tp_tree=False overrides canonical fast path cleanly.
    forced_calls = 0

    def _spy_canonical_fallback(x_leaf: torch.Tensor, w_leaf: torch.Tensor) -> torch.Tensor:
        nonlocal forced_calls
        forced_calls += 1
        return torch.nn.functional.linear(x_leaf, w_leaf)

    _spy_canonical_fallback._is_canonical_dsv41_bf16_linear = True  # type: ignore[attr-defined]
    _ = ep_tree_mod.dsv41_bf16_row_parallel_tree_forward(
        x_fake,  # type: ignore[arg-type]
        w_fake,  # type: ignore[arg-type]
        tp_tree_leaves=4,
        bf16_linear_fn=_spy_canonical_fallback,
        use_sm100_tp_tree=False,
    )
    assert forced_calls == 4
    assert tp_tree_calls == [(8, 1)]


def test_tiny_deepseek_v41_model_hoisted_compressor_and_cpu_grids_0ulp_fwd_bwd(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Verify DeepseekV41Model hoists compressor plans once per distinct ratio across grad-ckpt Pass-2."""
    import torch.nn as nn
    from invariant_kernel.integrations.transformers.deepseek_v41 import (
        DeepseekV41Model,
        modeling as dsv41_mod,
    )

    torch.manual_seed(123)
    cfg = DeepseekV41Config(
        text_config=DeepseekV41TextConfig(
            vocab_size=256,
            hidden_size=128,
            moe_intermediate_size=64,
            shared_expert_intermediate_size=64,
            num_hidden_layers=4,
            num_attention_heads=4,
            num_key_value_heads=1,
            head_dim=64,
            qk_rope_head_dim=16,
            q_lora_rank=64,
            o_lora_rank=32,
            o_groups=2,
            swiglu_limit=10.0,
            rms_norm_eps=1e-20,
            n_routed_experts=8,
            n_shared_experts=1,
            num_experts_per_tok=2,
            routed_scaling_factor=1.5,
            sliding_window=8,
            compress_ratios=[0, 2, 2, 1],
            compress_rope_theta=160000.0,
            kv_source_layer_ids=[1, 3],
            index_source_layer_ids=[1, 3],
            index_n_heads=2,
            index_head_dim=32,
            index_topk=4,
            hc_mult=2,
            engram_layer_ids=[],
        ),
        vision_config=None,
    )
    model = DeepseekV41Model(cfg).to(dtype=torch.bfloat16)
    model.train()

    seen_plans: list[tuple[int, bool, torch.Tensor, torch.Tensor]] = []

    def _make_cpu_attn_stub(attn_mod: nn.Module):
        orig_is_kv_source = bool(attn_mod.is_kv_source)
        orig_ratio = int(attn_mod.compress_ratio)
        layer_idx = int(attn_mod.layer_id)
        proj = attn_mod.wq_a

        def _cpu_attn_forward(
            hidden_states: torch.Tensor,
            position_ids: torch.Tensor,
            *,
            cu_seqlens_q: torch.Tensor,
            max_seqlen_q: int,
            shared_comp_group_starts: torch.Tensor | None = None,
            shared_comp_cu_c: torch.Tensor | None = None,
            **kwargs,
        ):
            t_total = int(hidden_states.shape[0])
            out_cu_c = None
            if orig_is_kv_source:
                if (
                    shared_comp_group_starts is not None
                    and shared_comp_cu_c is not None
                    and shared_comp_group_starts.device == hidden_states.device
                    and shared_comp_cu_c.device == hidden_states.device
                ):
                    gs, cu_c = shared_comp_group_starts, shared_comp_cu_c
                    used_hoisted = True
                else:
                    gs, cu_c = dsv41_mod.dsv41_build_compressor_group_starts(
                        t_total,
                        ratio=orig_ratio,
                        device=hidden_states.device,
                        cu_seqlens=cu_seqlens_q,
                        position_ids=position_ids.reshape(-1),
                    )
                    used_hoisted = False
                seen_plans.append((layer_idx, used_hoisted, gs.detach().clone(), cu_c.detach().clone()))
                out_cu_c = cu_c
                scale = (gs.float().mean() + 1.0).to(hidden_states.dtype) * 0.01
            else:
                scale = torch.tensor(0.01, dtype=hidden_states.dtype, device=hidden_states.device)
            p_out = torch.nn.functional.linear(hidden_states, proj.weight)
            out = torch.zeros_like(hidden_states)
            out[:, : p_out.shape[-1]] = p_out * scale
            return out, None, out_cu_c, None, None, None

        return _cpu_attn_forward

    for layer in model.layers:
        monkeypatch.setattr(layer.attn, "forward", _make_cpu_attn_stub(layer.attn))
        monkeypatch.setattr(layer.ffn, "forward", lambda x, *a, **kw: x * 0.0)

    packed_lengths = [7, 9]
    total_tok = sum(packed_lengths)
    input_ids = torch.randint(0, 256, (1, total_tok), dtype=torch.long)
    pos_ids = torch.tensor(
        [list(range(packed_lengths[0])) + list(range(packed_lengths[1]))],
        dtype=torch.long,
    )
    cu_q = torch.tensor([0, 7, 16], dtype=torch.int32)

    out_ref = model(
        input_ids=input_ids,
        position_ids=pos_ids,
        cu_seq_lens_q=cu_q,
        max_length_q=9,
        use_cache=False,
    ).last_hidden_state
    loss_ref = out_ref.float().square().mean()
    loss_ref.backward()
    ref_plans = list(seen_plans)
    ref_grads = {
        n: p.grad.detach().clone()
        for n, p in model.named_parameters()
        if p.grad is not None
    }
    model.zero_grad(set_to_none=True)
    seen_plans.clear()

    orig_builder = dsv41_mod.dsv41_build_compressor_group_starts
    builder_calls: list[tuple[int, bool]] = []

    def _spy_builder(*args, **kwargs):
        builder_calls.append((int(kwargs.get("ratio", 2)), kwargs.get("packed_lengths") is not None))
        return orig_builder(*args, **kwargs)

    monkeypatch.setattr(dsv41_mod, "dsv41_build_compressor_group_starts", _spy_builder)
    model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})

    out_opt = model(
        input_ids=input_ids,
        position_ids=pos_ids,
        cu_seq_lens_q=cu_q,
        max_length_q=9,
        use_cache=False,
        _deepseek_v41_packed_lengths=tuple(packed_lengths),
    ).last_hidden_state
    loss_opt = out_opt.float().square().mean()
    loss_opt.backward()

    assert builder_calls == [(1, True), (2, True)]
    assert len(seen_plans) == 4
    assert all(used_hoisted for _, used_hoisted, _, _ in seen_plans)
    for (_, _, gs_r, cu_r), (_, _, gs_o, cu_o) in zip(ref_plans, seen_plans[:2], strict=True):
        assert torch.equal(gs_o, gs_r)
        assert torch.equal(cu_o, cu_r)
    assert torch.equal(out_opt, out_ref)
    for n, p in model.named_parameters():
        if n in ref_grads:
            assert p.grad is not None
            assert torch.equal(p.grad, ref_grads[n]), f"grad mismatch on {n}"

    monkeypatch.setattr(
        dsv41_mod,
        "_grids_from_image_grid_thw",
        lambda _t: (_ for _ in ()).throw(AssertionError("unexpected GPU->CPU .tolist() sync")),
    )
    dummy_v = nn.Module()
    dummy_v.extract_weights = lambda _aligner: None
    dummy_aligner = nn.Module()
    dummy_aligner.forward = lambda pf, grids: torch.zeros((4, 128), dtype=torch.bfloat16)
    model.vision = dummy_v
    model.aligner = dummy_aligner
    model.vision_config = type(
        "VC",
        (),
        {"hidden_size": 144, "num_attention_heads": 2, "rope_theta": 10000.0, "downsample_ratio": 2},
    )()
    model.image_start = nn.Parameter(torch.zeros(128, dtype=torch.bfloat16))
    model.image_newline = nn.Parameter(torch.zeros(128, dtype=torch.bfloat16))
    model.image_end = nn.Parameter(torch.zeros(128, dtype=torch.bfloat16))
    monkeypatch.setattr(
        dsv41_mod,
        "dsv41_vision_backbone_encode",
        lambda patches, meta, weights: torch.zeros((4, 144), dtype=torch.bfloat16),
    )
    h_in = torch.zeros((1, 8, 128), dtype=torch.bfloat16)
    tt = torch.tensor([[-1, -1, 0, 0, 0, 0, -1, -1]], dtype=torch.long)
    h_out = model._merge_vision_and_aligner(
        h_in,
        input_ids=None,
        pixel_values=torch.zeros((16, 12), dtype=torch.bfloat16),
        image_grid_thw=torch.tensor([[1, 4, 4]], dtype=torch.long),
        token_types=tt,
        image_grids_cpu=((4, 4),),
    )
    assert h_out.shape == h_in.shape


def test_hf_row_metadata_with_explicit_packed_cu_seqlens_preserves_doc_boundaries(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Standalone HF install_row_metadata + explicit packed cu_seq_lens_q (position_ids=None)
    must NOT reuse unvalidated single-doc rows_meta.lengths."""
    import torch.nn as nn
    from invariant_kernel.integrations.transformers.deepseek_v41 import (
        DeepseekV41Model,
        modeling as dsv41_mod,
    )

    torch.manual_seed(7)
    cfg = DeepseekV41Config(
        text_config=DeepseekV41TextConfig(
            vocab_size=256,
            hidden_size=128,
            moe_intermediate_size=64,
            shared_expert_intermediate_size=64,
            num_hidden_layers=2,
            num_attention_heads=4,
            num_key_value_heads=1,
            head_dim=64,
            qk_rope_head_dim=16,
            q_lora_rank=64,
            o_lora_rank=32,
            o_groups=2,
            swiglu_limit=10.0,
            rms_norm_eps=1e-20,
            n_routed_experts=8,
            n_shared_experts=1,
            num_experts_per_tok=2,
            routed_scaling_factor=1.5,
            sliding_window=8,
            compress_ratios=[0, 2],
            compress_rope_theta=160000.0,
            kv_source_layer_ids=[1],
            index_source_layer_ids=[1],
            index_n_heads=2,
            index_head_dim=32,
            index_topk=4,
            hc_mult=2,
            engram_layer_ids=[],
        ),
        vision_config=None,
    )
    model = DeepseekV41Model(cfg).to(dtype=torch.bfloat16)
    dsv41_mod.install_row_metadata(model, validator=dsv41_mod.deepseek_v41_right_padded_lengths)

    observed: list[tuple[torch.Tensor, torch.Tensor]] = []

    def _make_stub(attn_mod: nn.Module):
        is_kv = bool(attn_mod.is_kv_source)
        ratio = int(attn_mod.compress_ratio)

        def _fwd(
            hidden_states: torch.Tensor,
            position_ids: torch.Tensor,
            *,
            cu_seqlens_q: torch.Tensor,
            max_seqlen_q: int,
            shared_comp_group_starts: torch.Tensor | None = None,
            shared_comp_cu_c: torch.Tensor | None = None,
            **kwargs,
        ):
            if is_kv:
                if shared_comp_group_starts is not None and shared_comp_cu_c is not None:
                    gs, cu_c = shared_comp_group_starts, shared_comp_cu_c
                else:
                    gs, cu_c = dsv41_mod.dsv41_build_compressor_group_starts(
                        int(hidden_states.shape[0]),
                        ratio=ratio,
                        device=hidden_states.device,
                        cu_seqlens=cu_seqlens_q,
                        position_ids=position_ids.reshape(-1),
                    )
                observed.append((gs.detach().clone(), cu_c.detach().clone()))
                return hidden_states * 0.0, None, cu_c, None, None, None
            return hidden_states * 0.0, None, None, None, None, None

        return _fwd

    for layer in model.layers:
        monkeypatch.setattr(layer.attn, "forward", _make_stub(layer.attn))
        monkeypatch.setattr(layer.ffn, "forward", lambda x, *a, **kw: x * 0.0)

    input_ids = torch.randint(0, 256, (1, 16), dtype=torch.long)
    cu_two_docs = torch.tensor([0, 7, 16], dtype=torch.int32)
    with torch.no_grad():
        model(
            input_ids=input_ids,
            position_ids=None,
            cu_seq_lens_q=cu_two_docs,
            max_length_q=9,
            use_cache=False,
        )

    assert len(observed) == 1
    gs_actual, cu_c_actual = observed[0]
    assert torch.equal(gs_actual, torch.tensor([0, 2, 4, 7, 9, 11, 13], dtype=torch.int32))
    assert torch.equal(cu_c_actual, torch.tensor([0, 3, 7], dtype=torch.int32))


def test_cpu_dsv41_topk_all_and_fp8_ag_inference_mode_safe() -> None:
    """``_get_or_build_dsv41_topk_all`` and ``fp8_all_gather`` must not crash on inference_mode tensors."""
    import invariant_kernel.integrations.transformers.deepseek_v41.modeling as dsv41_mod
    from invariant_kernel.integrations.veomni.fp8_all_gather import _Glm5Fp8AllGatherHook

    with torch.inference_mode():
        win = torch.tensor([[0, 1, -1, -1]], dtype=torch.int32)
        comp = torch.tensor([[2, 3]], dtype=torch.int32)
        assert win.is_inference() and comp.is_inference()
        out = dsv41_mod._get_or_build_dsv41_topk_all(win, comp)
        expected = torch.cat((win, comp), dim=-1)
        assert torch.equal(out, expected)

        # Verify commit_cpu_fp8_writeback aborts cleanly instead of reading ._version on inference tensors.
        hook = _Glm5Fp8AllGatherHook(
            param_name="layer0.weight",
            orig_shape=(128, 128),
            shard_dim=0,
            gpu_fp8_cache=False,
            offload_to_cpu=True,
            device=torch.device("cpu"),
            cpu_fp8_cache=False,
        )
        inf_p = torch.zeros((128, 128), dtype=torch.bfloat16)
        assert inf_p.is_inference()
        hook.commit_cpu_fp8_writeback(inf_p)
        assert hook._cache_valid is False


def test_cpu_dsv41_logits_to_keep_int_and_tensor_indices(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """DeepseekV41ForCausalLM.forward handles int, scalar tensor(0), and multi-element tensor indices."""
    from transformers.modeling_outputs import BaseModelOutputWithPast

    cfg = _tiny_dsv41_config(fp8_aligned=False, with_vision=False, vocab_size=64, engram_num_embeddings=460)
    model = _init_deterministic_tiny_model(cfg, seed=41, device=torch.device("cpu"))
    model.eval()
    torch.manual_seed(42)
    hidden = torch.randn((2, 5, cfg.text_config.hidden_size), dtype=torch.bfloat16)
    monkeypatch.setattr(
        model.model,
        "forward",
        lambda *args, **kwargs: BaseModelOutputWithPast(last_hidden_state=hidden),
    )
    input_ids = torch.randint(0, 64, (2, 5), dtype=torch.long)

    with torch.no_grad():
        full = model(input_ids=input_ids, logits_to_keep=0).logits
        tail2 = model(input_ids=input_ids, logits_to_keep=2).logits
        idx_scalar_zero = model(input_ids=input_ids, logits_to_keep=torch.tensor(0)).logits
        idx_multi = model(input_ids=input_ids, logits_to_keep=torch.tensor([0, 2])).logits

    assert full.shape == (2, 5, 64)
    assert tail2.shape == (2, 2, 64)
    assert torch.equal(tail2, full[:, -2:, :])
    assert idx_scalar_zero.shape == (2, 64)
    assert torch.equal(idx_scalar_zero, full[:, 0, :])
    assert idx_multi.shape == (2, 2, 64)
    assert torch.equal(idx_multi, full[:, [0, 2], :])


def test_cpu_dsv41_public_loader_converts_official_checkpoint_and_fails_closed(
    tmp_path: Path,
) -> None:
    """Public loader seamlessly converts official w1/w2/w3 checkpoints and fails closed when unsupported."""
    from invariant_kernel.transformers import AutoInvariantModelForCausalLM

    cfg = DeepseekV41Config(
        text_config=DeepseekV41TextConfig(
            vocab_size=64,
            hidden_size=64,
            moe_intermediate_size=64,
            shared_expert_intermediate_size=64,
            num_hidden_layers=2,
            num_attention_heads=4,
            num_key_value_heads=1,
            head_dim=128,
            qk_rope_head_dim=64,
            q_lora_rank=64,
            o_lora_rank=64,
            o_groups=2,
            swiglu_limit=10.0,
            rms_norm_eps=1e-20,
            n_routed_experts=4,
            n_shared_experts=1,
            num_experts_per_tok=2,
            routed_scaling_factor=1.5,
            sliding_window=8,
            compress_ratios=[0, 0],
            kv_source_layer_ids=[],
            index_source_layer_ids=[],
            hc_mult=4,
            hc_sinkhorn_iters=4,
            hc_eps=1e-6,
            engram_layer_ids=[1],
            engram_num_embeddings=[460],
            engram_max_ngram_size=4,
            engram_vocab_size=16,
            engram_n_heads=4,
            engram_head_dim=64,
            engram_pad_token_id=2,
            engram_compressed_vocab_size=64,
            vision_enabled=False,
        ),
        vision_config=None,
    )
    ref_model = _init_deterministic_tiny_model(cfg, seed=77, device=torch.device("cpu"))

    # 1. Build an official-format unconverted checkpoint (flat keys, FP8 dense, MXFP4 split w1/w2/w3, mtp.*).
    official_dir = tmp_path / "official_dsv41"
    official_dir.mkdir()
    cfg.save_pretrained(official_dir)

    raw_tensors: dict[str, torch.Tensor] = {}
    expected_deq: dict[str, torch.Tensor] = {}
    for fqn, tensor in ref_model.state_dict().items():
        if fqn.endswith(".ffn.experts.gate_up_proj"):
            layer_prefix = revert_deepseek_v41_checkpoint_key(fqn).removesuffix(".experts.gate_up_proj")
            num_e, two_i, _ = tensor.shape
            inter = two_i // 2
            deq_g_list, deq_u_list = [], []
            for e in range(num_e):
                q_g, s_g = quantize_dsv41_mxfp4_blockwise(tensor[e, :inter], block=32)
                q_u, s_u = quantize_dsv41_mxfp4_blockwise(tensor[e, inter:], block=32)
                raw_tensors[f"{layer_prefix}.experts.{e}.w1.weight"] = q_g
                raw_tensors[f"{layer_prefix}.experts.{e}.w1.scale"] = s_g
                raw_tensors[f"{layer_prefix}.experts.{e}.w3.weight"] = q_u
                raw_tensors[f"{layer_prefix}.experts.{e}.w3.scale"] = s_u
                deq_g_list.append(dequantize_dsv41_mxfp4_blockwise(q_g, s_g))
                deq_u_list.append(dequantize_dsv41_mxfp4_blockwise(q_u, s_u))
            expected_deq[fqn] = torch.cat(
                [torch.stack(deq_g_list, dim=0), torch.stack(deq_u_list, dim=0)], dim=1
            )
        elif fqn.endswith(".ffn.experts.down_proj"):
            layer_prefix = revert_deepseek_v41_checkpoint_key(fqn).removesuffix(".experts.down_proj")
            num_e = tensor.shape[0]
            deq_d_list = []
            for e in range(num_e):
                q_d, s_d = quantize_dsv41_mxfp4_blockwise(tensor[e], block=32)
                raw_tensors[f"{layer_prefix}.experts.{e}.w2.weight"] = q_d
                raw_tensors[f"{layer_prefix}.experts.{e}.w2.scale"] = s_d
                deq_d_list.append(dequantize_dsv41_mxfp4_blockwise(q_d, s_d))
            expected_deq[fqn] = torch.stack(deq_d_list, dim=0)
        elif fqn == "model.layers.0.attn.wq_a.weight":
            q_w, s_w = quantize_dsv41_fp8_blockwise(tensor, block=(32, 32))
            raw_tensors["layers.0.attn.wq_a.weight"] = q_w
            raw_tensors["layers.0.attn.wq_a.scale"] = s_w
            expected_deq[fqn] = dequantize_dsv41_fp8_blockwise(q_w, s_w)
        else:
            raw_tensors[revert_deepseek_v41_checkpoint_key(fqn)] = tensor.detach().cpu().contiguous()
    raw_tensors["mtp.0.norm.weight"] = torch.ones((64,), dtype=torch.bfloat16)
    save_file(raw_tensors, str(official_dir / "model.safetensors"))

    # 1a. Direct DeepseekV41ForCausalLM.from_pretrained must fail closed on unconverted official format.
    with pytest.raises(ValueError, match="unconverted official DeepSeek-V4.1 checkpoint"):
        DeepseekV41ForCausalLM.from_pretrained(official_dir)

    # 1b. Public AutoInvariantModelForCausalLM.from_pretrained seamlessly converts and loads exact weights.
    loaded = AutoInvariantModelForCausalLM.from_pretrained(
        official_dir, dtype=torch.bfloat16, strict=False, tp_size=1
    )
    loaded_sd = loaded.state_dict()
    for fqn, exp_tensor in expected_deq.items():
        assert torch.equal(loaded_sd[fqn], exp_tensor), f"Mismatch on converted tensor {fqn}"
    assert torch.equal(loaded_sd["model.embed.weight"], ref_model.state_dict()["model.embed.weight"])
    assert torch.equal(loaded_sd["lm_head.weight"], ref_model.state_dict()["lm_head.weight"])
    assert loaded_sd["model.layers.0.ffn.gate.weight"].dtype == torch.float32
    assert loaded_sd["model.layers.1.engram.embed.weight"].dtype == torch.float8_e4m3fn

    # 1c. Unsupported HF dispatch option on unconverted checkpoint must fail closed with ValueError.
    with pytest.raises(ValueError, match="Unconverted official DeepSeek-V4.1 checkpoint"):
        AutoInvariantModelForCausalLM.from_pretrained(
            official_dir, dtype=torch.bfloat16, strict=False, device_map="auto"
        )

    # 1d. Incomplete unconverted checkpoint (missing expert w2) must fail closed with ValueError.
    incomplete_dir = tmp_path / "official_dsv41_incomplete"
    incomplete_dir.mkdir()
    cfg.save_pretrained(incomplete_dir)
    broken_tensors = {
        k: v for k, v in raw_tensors.items() if not k.startswith("layers.0.ffn.experts.3.w2.")
    }
    save_file(broken_tensors, str(incomplete_dir / "model.safetensors"))
    with pytest.raises(ValueError, match="DeepSeek-V4.1"):
        AutoInvariantModelForCausalLM.from_pretrained(
            incomplete_dir, dtype=torch.bfloat16, strict=False, tp_size=1
        )

    # 2. Canonical pre-converted HF checkpoint loads cleanly via both direct and public loaders.
    converted_dir = tmp_path / "converted_dsv41"
    loaded.save_pretrained(converted_dir)
    direct_loaded = DeepseekV41ForCausalLM.from_pretrained(converted_dir, dtype=torch.bfloat16)
    assert torch.equal(
        direct_loaded.state_dict()["model.layers.0.ffn.experts.gate_up_proj"],
        loaded_sd["model.layers.0.ffn.experts.gate_up_proj"],
    )



