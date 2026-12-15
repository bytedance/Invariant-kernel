# Copyright (c) 2026 ByteDance Ltd. and/or its affiliates
# SPDX-License-Identifier: MIT

"""GLM-5.3 Tier-A tiny checkpoint integrity, VeOmni, and vLLM BF16 smoke tests."""

from __future__ import annotations

import gc
import json
from pathlib import Path
import sys
from types import SimpleNamespace
from typing import Any

import pytest
import torch
import torch.nn.functional as F

_REPO_ROOT = Path(__file__).resolve().parents[2]
_TOOLS_DIR = str(_REPO_ROOT / "tools")
if _TOOLS_DIR not in sys.path:
    sys.path.insert(0, _TOOLS_DIR)

GLM53_TIERA_DIR = Path("./models/GLM-5.3-tiny-tierA")
PROMPT_TOKEN_IDS: tuple[int, ...] = tuple(101 * i for i in range(1, 33))


def _require_tiera_dir() -> Path:
    if not (GLM53_TIERA_DIR / "config.json").is_file():
        pytest.skip("GLM-5.3 Tier-A tiny checkpoint is not present")
    return GLM53_TIERA_DIR


def _require_sm100_cuda() -> None:
    if not torch.cuda.is_available():
        pytest.skip("SM100 CUDA required")
    major, _ = torch.cuda.get_device_capability(0)
    if major < 10:
        pytest.skip("SM100 CUDA required")


def _inspect_vllm_glm5_worker(worker: Any) -> dict[str, Any]:
    model = worker.model_runner.model
    layers = model.model.layers
    return {
        "model_cls": f"{type(model).__module__}.{type(model).__name__}",
        "num_layers": len(layers),
        "has_indexer": [layer.self_attn.indexer is not None for layer in layers],
        "cache_dtype": worker.vllm_config.cache_config.cache_dtype,
        "rope_theta": getattr(model.config, "rope_parameters", {}).get("rope_theta"),
    }


def test_glm53_config_shrink_preserves_indexshare_and_rope_theta() -> None:
    """CPU-only check that GLM-5.3 IndexShare and RoPE fields survive generic shrinking."""
    from checkpoints.build_tiny_checkpoint import shrink_config_dict

    indexer_types_78 = ["full", "full", "full"] + ["shared", "shared", "shared", "full"] * 18 + [
        "shared",
        "shared",
        "shared",
    ]
    assert len(indexer_types_78) == 78

    raw_cfg = {
        "architectures": ["GlmMoeDsaForCausalLM"],
        "model_type": "glm_moe_dsa",
        "dtype": "bfloat16",
        "hidden_size": 6144,
        "intermediate_size": 12288,
        "moe_intermediate_size": 2048,
        "num_hidden_layers": 78,
        "num_attention_heads": 64,
        "num_key_value_heads": 64,
        "kv_lora_rank": 512,
        "q_lora_rank": 2048,
        "qk_nope_head_dim": 192,
        "qk_rope_head_dim": 64,
        "v_head_dim": 256,
        "index_n_heads": 32,
        "index_head_dim": 128,
        "index_topk": 2048,
        "index_topk_freq": 4,
        "index_skip_topk_offset": 3,
        "index_share_for_mtp_iteration": True,
        "indexer_rope_interleave": True,
        "indexer_types": indexer_types_78,
        "first_k_dense_replace": 3,
        "mlp_layer_types": ["dense"] * 3 + ["sparse"] * 75,
        "n_routed_experts": 256,
        "n_shared_experts": 1,
        "num_experts_per_tok": 8,
        "n_group": 1,
        "topk_group": 1,
        "routed_scaling_factor": 2.5,
        "moe_router_dtype": "float32",
        "max_position_embeddings": 1048576,
        "rope_parameters": {"rope_theta": 8000000, "rope_type": "default"},
        "vocab_size": 154880,
    }

    tier_a = shrink_config_dict(raw_cfg, num_layers=4, num_experts=16)
    assert tier_a["num_hidden_layers"] == 4
    assert tier_a["first_k_dense_replace"] == 3
    assert tier_a["mlp_layer_types"] == ["dense", "dense", "dense", "sparse"]
    assert tier_a["indexer_types"] == ["full", "full", "full", "shared"]
    assert tier_a["n_routed_experts"] == 16
    assert tier_a["rope_parameters"]["rope_theta"] == 8000000
    assert tier_a["max_position_embeddings"] == 1048576
    assert tier_a["moe_router_dtype"] == "float32"

    tier_b = shrink_config_dict(raw_cfg, num_layers=7)
    assert tier_b["num_hidden_layers"] == 7
    assert tier_b["mlp_layer_types"] == ["dense"] * 3 + ["sparse"] * 4
    assert tier_b["indexer_types"] == ["full", "full", "full", "shared", "shared", "shared", "full"]
    assert tier_b["n_routed_experts"] == 256


@pytest.mark.stack
def test_vllm_glm_moe_dsa_config_requires_explicit_bfloat16_kv_cache(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """vLLM overrides cache_dtype='auto' to 'fp8_e4m3' on SM100 unless 'bfloat16' is explicit."""
    import vllm.platforms as vllm_platforms
    from vllm.model_executor.models.config import GlmMoeDsaForCausalLM as GlmConfigUpdater

    fake_sm100 = SimpleNamespace(
        is_cuda=lambda: True,
        is_device_capability_family=lambda family: family == 100,
    )
    monkeypatch.setattr(vllm_platforms, "current_platform", fake_sm100)

    def _run_update(cache_dtype: str) -> str:
        dcp_calls: list[dict[str, Any]] = []
        vllm_cfg = SimpleNamespace(
            cache_config=SimpleNamespace(cache_dtype=cache_dtype),
            speculative_config=None,
            parallel_config=SimpleNamespace(
                set_dcp_defaults=lambda **kw: dcp_calls.append(kw)
            ),
        )
        GlmConfigUpdater.verify_and_update_config(vllm_cfg)
        assert dcp_calls == [{"comm_backend": "a2a", "q_replicate": True}]
        return str(vllm_cfg.cache_config.cache_dtype)

    assert _run_update("auto") == "fp8_e4m3"
    assert _run_update("bfloat16") == "bfloat16"


def test_glm53_tiera_manifest_config_and_indexshare_layout() -> None:
    """CPU-safe integrity check on the materialized GLM-5.3 Tier-A checkpoint."""
    ckpt = _require_tiera_dir()

    manifest = json.loads((ckpt / "tiny_checkpoint_manifest.json").read_text(encoding="utf-8"))
    assert manifest["ok"] is True
    assert manifest["dry_run"] is False
    assert manifest["model_type"] == "glm_moe_dsa"
    assert manifest["architectures"] == ["GlmMoeDsaForCausalLM"]
    assert manifest["dtype"] == "bfloat16"
    assert manifest["seed"] == 42
    assert manifest["overrides"]["num_layers"] == 4
    assert manifest["overrides"]["num_experts"] == 16
    assert manifest["footprint"]["exact_meta_count"] is True
    assert manifest["footprint"]["total_params"] > 0

    cfg = json.loads((ckpt / "config.json").read_text(encoding="utf-8"))
    assert cfg["model_type"] == "glm_moe_dsa"
    assert cfg["architectures"] == ["GlmMoeDsaForCausalLM"]
    assert cfg["num_hidden_layers"] == 4
    assert cfg["first_k_dense_replace"] == 3
    assert cfg["mlp_layer_types"] == ["dense", "dense", "dense", "sparse"]
    assert cfg["indexer_types"] == ["full", "full", "full", "shared"]
    assert cfg["index_topk_freq"] == 4
    assert cfg["index_skip_topk_offset"] == 3
    assert cfg["index_share_for_mtp_iteration"] is True
    assert cfg["indexer_rope_interleave"] is True
    assert cfg["rope_interleave"] is True
    assert cfg["rope_parameters"]["rope_theta"] == 8000000
    assert cfg["max_position_embeddings"] == 1048576
    assert cfg["moe_router_dtype"] == "float32"
    assert cfg["hidden_size"] == 6144
    assert cfg["num_attention_heads"] == 64
    assert cfg["kv_lora_rank"] == 512
    assert cfg["q_lora_rank"] == 2048
    assert cfg["qk_nope_head_dim"] == 192
    assert cfg["qk_rope_head_dim"] == 64
    assert cfg["v_head_dim"] == 256
    assert cfg["index_n_heads"] == 32
    assert cfg["index_head_dim"] == 128
    assert cfg["index_topk"] == 2048
    assert cfg["n_routed_experts"] == 16
    assert cfg["n_shared_experts"] == 1
    assert cfg["num_experts_per_tok"] == 8
    assert cfg["routed_scaling_factor"] == 2.5

    for asset in ("tokenizer.json", "tokenizer_config.json", "chat_template.jinja"):
        assert (ckpt / asset).is_file(), f"Missing copied tokenizer asset: {asset}"

    weight_map = json.loads(
        (ckpt / "model.safetensors.index.json").read_text(encoding="utf-8")
    )["weight_map"]
    for layer_idx in range(3):
        idx_keys = [k for k in weight_map if f".layers.{layer_idx}.self_attn.indexer." in k]
        exp_keys = [k for k in weight_map if f".layers.{layer_idx}.mlp.experts." in k]
        assert len(idx_keys) == 5, f"Expected 5 indexer keys on full layer {layer_idx}, got {idx_keys}"
        assert len(exp_keys) == 0, f"Expected dense MLP on layer {layer_idx}"

    # Layer 3 is both sparse MoE (16 routed experts * 3 projections) and IndexShare "shared" (0 indexer keys).
    layer3_idx_keys = [k for k in weight_map if ".layers.3.self_attn.indexer." in k]
    layer3_exp_keys = [k for k in weight_map if ".layers.3.mlp.experts." in k]
    assert layer3_idx_keys == [], f"Shared IndexShare layer 3 must not carry indexer weights: {layer3_idx_keys}"
    assert len(layer3_exp_keys) == 16 * 3

    from veomni.models.transformers.glm_moe_dsa.checkpoint_tensor_converter import (
        convert_glm_moe_dsa_fqn_to_index_mapping,
    )

    fused_map = convert_glm_moe_dsa_fqn_to_index_mapping(weight_map)
    assert "model.layers.3.mlp.experts.gate_up_proj" in fused_map
    assert "model.layers.3.mlp.experts.down_proj" in fused_map
    assert "model.layers.3.mlp.shared_experts.gate_proj.weight" in fused_map
    assert not any(".mlp.experts.0." in k for k in fused_map)


@pytest.mark.gpu
@pytest.mark.sm100
@pytest.mark.stack
def test_glm53_tiera_veomni_converter_and_forward_backward() -> None:
    """Load GLM-5.3 Tier-A in VeOmni, check PerExpert converter, IndexShare, and T=32 forward+backward."""
    _require_sm100_cuda()
    ckpt = _require_tiera_dir()

    from safetensors import safe_open
    from veomni.arguments.arguments_types import OpsImplementationConfig
    from veomni.models.auto import build_foundation_model
    from veomni.models.transformers.glm_moe_dsa.checkpoint_tensor_converter import (
        GlmMoeDsaCheckpointTensorConverter,
    )
    from veomni.ops.kernels.dsa.mask import create_standard_causal_mask

    # 1. Verify PerExpertFusedCheckpointTensorConverter directly on Tier-A safetensors shards.
    conv = GlmMoeDsaCheckpointTensorConverter(num_experts=16)
    emitted: dict[str, tuple[tuple[int, ...], torch.dtype]] = {}
    exp0_raw: dict[str, torch.Tensor] = {}
    for sf in sorted(ckpt.glob("*.safetensors")):
        with safe_open(sf, framework="pt", device="cpu") as f:
            for k in f.keys():
                if k in (
                    "model.layers.3.mlp.experts.0.gate_proj.weight",
                    "model.layers.3.mlp.experts.0.up_proj.weight",
                    "model.layers.3.mlp.experts.0.down_proj.weight",
                ):
                    exp0_raw[k.rsplit(".", 2)[1]] = f.get_tensor(k)
                if conv.can_handle(k):
                    converted = conv.convert(k, f.get_tensor(k))
                    if converted is not None:
                        emitted[converted.name] = (
                            tuple(converted.tensor.shape),
                            converted.tensor.dtype,
                        )
    assert conv.finalize() == []
    assert emitted == {
        "model.layers.3.mlp.experts.gate_up_proj": ((16, 4096, 6144), torch.bfloat16),
        "model.layers.3.mlp.experts.down_proj": ((16, 6144, 2048), torch.bfloat16),
    }

    # 2. Load via VeOmni build_foundation_model and verify weights, IndexShare, and T=32 fwd+bwd.
    ops_cfg = OpsImplementationConfig(
        attn_implementation="sdpa",
        moe_implementation="eager",
        cross_entropy_loss_implementation="eager",
        rms_norm_implementation="eager",
        gated_mlp_implementation="eager",
        dsa_indexer_implementation="eager",
        dsa_attention_implementation="eager",
    )
    model = None
    try:
        model = build_foundation_model(
            config_path=str(ckpt),
            weights_path=str(ckpt),
            torch_dtype="bfloat16",
            attn_implementation="sdpa",
            init_device="cuda",
            ops_implementation=ops_cfg,
        )
        assert type(model).__module__ == "veomni.models.transformers.glm_moe_dsa.modeling_glm_moe_dsa"
        assert model.config.rope_parameters["rope_theta"] == 8000000
        assert model.config.indexer_types == ["full", "full", "full", "shared"]

        for i in range(3):
            assert model.model.layers[i].self_attn.skip_topk is False
            assert model.model.layers[i].self_attn.indexer is not None
        assert model.model.layers[3].self_attn.skip_topk is True
        assert model.model.layers[3].self_attn.indexer is None

        # Verify bit-for-bit expert 0 load through VeOmni's streaming converter.
        assert torch.equal(
            model.model.layers[3].mlp.experts.gate_up_proj[0].detach().cpu(),
            torch.cat([exp0_raw["gate_proj"], exp0_raw["up_proj"]], dim=0),
        )
        assert torch.equal(
            model.model.layers[3].mlp.experts.down_proj[0].detach().cpu(),
            exp0_raw["down_proj"],
        )

        input_ids = torch.tensor([list(PROMPT_TOKEN_IDS)], device="cuda", dtype=torch.long)
        attention_mask = torch.ones_like(input_ids)
        pos_ids = torch.arange(input_ids.shape[1], device="cuda", dtype=torch.long).unsqueeze(0)

        # Pass explicit dict mask keyed by config.layer_types ("indexed_attention") to bridge
        # VeOmni 0.1.12 ("deepseek_sparse_attention") vs Transformers 5.19.0 ("indexed_attention").
        with torch.no_grad():
            inputs_embeds = model.model.embed_tokens(input_ids)
            causal_mask = create_standard_causal_mask(
                config=model.config,
                inputs_embeds=inputs_embeds,
                attention_mask=attention_mask,
                past_key_values=None,
                position_ids=pos_ids,
            )

        model.train()
        model.zero_grad(set_to_none=True)
        out = model(
            input_ids=input_ids,
            attention_mask={"indexed_attention": causal_mask},
            position_ids=pos_ids,
            labels=input_ids.clone(),
            use_cache=False,
        )
        assert out.loss is not None and torch.isfinite(out.loss)
        out.loss.backward()

        grads = [(n, p.grad) for n, p in model.named_parameters() if p.grad is not None]
        no_grads = [n for n, p in model.named_parameters() if p.grad is None]
        assert len(grads) == 54
        assert all(torch.isfinite(g).all().item() for _, g in grads)
        # Only the 3 full indexer blocks (5 params each) run under @torch.no_grad().
        assert len(no_grads) == 15
        assert all(".self_attn.indexer." in n for n in no_grads)

        # Eval-mode prompt logprobs sanity check (all finite).
        model.eval()
        with torch.no_grad():
            eval_out = model(
                input_ids=input_ids,
                attention_mask={"indexed_attention": causal_mask},
                position_ids=pos_ids,
                use_cache=False,
            )
            log_probs = F.log_softmax(eval_out.logits.float()[:, :-1, :], dim=-1)
            tok_lps = log_probs.gather(-1, input_ids[:, 1:].unsqueeze(-1)).squeeze(-1).squeeze(0)
            assert tok_lps.shape == (len(PROMPT_TOKEN_IDS) - 1,)
            assert torch.isfinite(tok_lps).all()
    finally:
        if model is not None:
            model.zero_grad(set_to_none=True)
            del model
        gc.collect()
        torch.cuda.empty_cache()


@pytest.mark.gpu
@pytest.mark.sm100
@pytest.mark.stack
def test_glm53_tiera_vllm_bfloat16_kv_cache_and_indexshare_smoke(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Boot vLLM on GLM-5.3 Tier-A with BF16 KV cache, assert no FP8 override, and verify smoke."""
    _require_sm100_cuda()
    ckpt = _require_tiera_dir()

    from vllm import LLM, SamplingParams
    from vllm.inputs import TokensPrompt

    monkeypatch.setenv("VLLM_ALLOW_INSECURE_SERIALIZATION", "1")
    llm = None
    try:
        llm = LLM(
            model=str(ckpt),
            dtype="bfloat16",
            kv_cache_dtype="bfloat16",
            gpu_memory_utilization=0.5,
            max_model_len=4096,
            tensor_parallel_size=1,
        )
        vllm_cfg = llm.llm_engine.vllm_config
        assert vllm_cfg.cache_config.cache_dtype == "bfloat16", (
            f"vLLM silently overrode kv_cache_dtype to {vllm_cfg.cache_config.cache_dtype!r}"
        )
        assert vllm_cfg.model_config.dtype == torch.bfloat16
        assert vllm_cfg.model_config.architectures == ["GlmMoeDsaForCausalLM"]

        worker_info = llm.collective_rpc(_inspect_vllm_glm5_worker)[0]
        assert worker_info["cache_dtype"] == "bfloat16"
        assert worker_info["num_layers"] == 4
        assert worker_info["has_indexer"] == [True, True, True, False]
        assert worker_info["rope_theta"] == 8000000

        sp = SamplingParams(
            temperature=1.0,
            top_p=1.0,
            top_k=-1,
            max_tokens=8,
            prompt_logprobs=1,
            logprobs=1,
            seed=42,
        )
        outs = llm.generate([TokensPrompt(prompt_token_ids=list(PROMPT_TOKEN_IDS))], sampling_params=sp)
        assert len(outs) == 1
        out0 = outs[0]
        assert len(out0.outputs[0].token_ids) == 8
        assert out0.prompt_logprobs is not None and len(out0.prompt_logprobs) == len(PROMPT_TOKEN_IDS)

        prompt_lps = []
        for pos in range(1, len(PROMPT_TOKEN_IDS)):
            tok = PROMPT_TOKEN_IDS[pos]
            lp_dict = out0.prompt_logprobs[pos]
            assert lp_dict is not None and tok in lp_dict
            prompt_lps.append(float(lp_dict[tok].logprob))
        assert torch.isfinite(torch.tensor(prompt_lps, dtype=torch.float32)).all()
    finally:
        if llm is not None:
            del llm
        gc.collect()
        torch.cuda.empty_cache()
