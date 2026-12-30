# Copyright (c) 2026 ByteDance Ltd. and/or its affiliates
# SPDX-License-Identifier: MIT

"""CPU contract & SM100 Tier-A GPU tests for GLM-5.3 VeOmni / Transformers integration."""

from __future__ import annotations

import ast
import gc
import importlib.util
import os
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import pytest
import torch
import torch.nn as nn

from _shared.loaders import free_port
from _shared.numerics import diff_bits
from invariant_kernel.integrations.transformers.glm5 import (
    GLM5_VOCAB_SIZE,
    ScoringRequest,
    ensure_meta_glm5_fp32_params,
    glm5_fp32_parameters,
    glm5_is_fp8_linear_name,
    is_glm5_fp32_param_name,
    is_glm5_fp32_state_name,
    preserve_glm5_fp32_params,
)
from invariant_kernel.integrations.veomni.glm5 import (
    _estimate_glm5_flops,
    _glm5_active_linear_params,
    _glm5_compilation_config,
    _validate_glm5_veomni_engine_config,
    apply_glm5_veomni_verl_patches,
    build_glm5_veomni_eager_ops_config,
    install_glm5_flops_counter_patch,
    install_glm5_veomni_forward,
    is_glm5_config,
    patch_veomni_glm_moe_dsa_mask_abi,
)

TIER_A_CHECKPOINT = Path("./models/GLM-5.3-tiny-tierA")


def _require_sm100_tier_a() -> None:
    if not torch.cuda.is_available():
        pytest.skip("SM100 CUDA required")
    major, _ = torch.cuda.get_device_capability(0)
    if major < 10:
        pytest.skip("SM100 CUDA required")
    if not TIER_A_CHECKPOINT.is_dir():
        pytest.skip("SM100 CUDA required")
    if (
        importlib.util.find_spec("veomni") is None
        or importlib.util.find_spec("transformers") is None
        or importlib.util.find_spec("invariant_kernel.kernels.glm5.sparse_mla") is None
    ):
        pytest.skip("SM100 CUDA required")


def _load_tier_a_veomni_model(device: torch.device) -> nn.Module:
    """Load real ``GLM-5.3-tiny-tierA`` on ``device`` via VeOmni with FP32 router/indexer."""
    from safetensors import safe_open
    from transformers import GlmMoeDsaConfig
    from veomni.models.transformers.glm_moe_dsa.modeling_glm_moe_dsa import (
        GlmMoeDsaForCausalLM,
    )

    patch_veomni_glm_moe_dsa_mask_abi()
    cfg = GlmMoeDsaConfig.from_pretrained(str(TIER_A_CHECKPOINT))
    cfg.ops_implementation = build_glm5_veomni_eager_ops_config()
    cfg._attn_implementation = "sdpa"
    cfg.use_cache = False

    with torch.device("meta"):
        model = GlmMoeDsaForCausalLM(cfg)
    model = model.to_empty(device="cpu")
    model = model.to(dtype=torch.bfloat16)
    with torch.no_grad():
        for name, param in model.named_parameters():
            if is_glm5_fp32_param_name(name):
                param.data = param.data.to(torch.float32)
        for name, buf in model.named_buffers():
            if is_glm5_fp32_state_name(name):
                buf.data = buf.data.to(torch.float32)

    state_dict: dict[str, torch.Tensor] = {}
    for shard in sorted(TIER_A_CHECKPOINT.glob("*.safetensors")):
        with safe_open(str(shard), framework="pt", device="cpu") as f:
            for key in f.keys():
                state_dict[key] = f.get_tensor(key)

    # Fuse per-expert safetensors keys into VeOmni's 3D [E, 2*I, H] / [E, H, I] layout if split.
    num_experts = int(cfg.n_routed_experts)
    for layer_idx, mlp_kind in enumerate(cfg.mlp_layer_types):
        if mlp_kind != "sparse":
            continue
        prefix = f"model.layers.{layer_idx}.mlp.experts"
        if f"{prefix}.gate_up_proj" not in state_dict and f"{prefix}.0.gate_proj.weight" in state_dict:
            gate_up_list = []
            down_list = []
            for e in range(num_experts):
                g = state_dict.pop(f"{prefix}.{e}.gate_proj.weight")
                u = state_dict.pop(f"{prefix}.{e}.up_proj.weight")
                d = state_dict.pop(f"{prefix}.{e}.down_proj.weight")
                gate_up_list.append(torch.cat((g, u), dim=0))
                down_list.append(d)
            state_dict[f"{prefix}.gate_up_proj"] = torch.stack(gate_up_list, dim=0)
            state_dict[f"{prefix}.down_proj"] = torch.stack(down_list, dim=0)

    # Convert floating tensors to checkpoint target dtypes before loading.
    clean_sd: dict[str, torch.Tensor] = {}
    for key, val in state_dict.items():
        if key.startswith(f"model.layers.{cfg.num_hidden_layers}."):
            continue
        if is_glm5_fp32_state_name(key):
            clean_sd[key] = val.to(torch.float32)
        elif val.is_floating_point():
            clean_sd[key] = val.to(torch.bfloat16)
        else:
            clean_sd[key] = val

    incompatible = model.load_state_dict(clean_sd, strict=False)
    missing = [k for k in incompatible.missing_keys if not k.endswith(("inv_freq", "original_inv_freq"))]
    assert not missing, f"Unexpected missing keys loading Tier-A: {missing}"

    # Re-materialize non-persistent RoPE inv_freq buffers after meta -> to_empty().
    rotary_emb = model.model.rotary_emb
    inv_freq, _ = rotary_emb.compute_default_rope_parameters(cfg, device="cpu")
    rotary_emb.register_buffer("inv_freq", inv_freq.to(torch.float32), persistent=False)
    rotary_emb.register_buffer(
        "original_inv_freq", inv_freq.to(torch.float32).clone(), persistent=False
    )

    preserve_glm5_fp32_params(model)
    model = model.to(device=device)
    model.eval()
    return model


# ---------------------------------------------------------------------------
# Pure CPU Contract & Unit Tests
# ---------------------------------------------------------------------------


@pytest.mark.trainer
@pytest.mark.contract
def test_glm5_transformers_package_is_acyclic() -> None:
    """``integrations/transformers/glm5/`` must never import ``veomni``, ``verl``, or ``vllm``."""
    pkg_dir = (
        Path(__file__).resolve().parents[2]
        / "src"
        / "invariant_kernel"
        / "integrations"
        / "transformers"
        / "glm5"
    )
    forbidden = (
        "invariant_kernel.integrations.veomni",
        "invariant_kernel.integrations.verl",
        "invariant_kernel.integrations.vllm",
    )
    py_files = sorted(pkg_dir.glob("*.py"))
    assert py_files, "Expected glm5 transformers modules"
    for path in py_files:
        tree = ast.parse(path.read_text(encoding="utf-8"), filename=str(path))
        for node in ast.walk(tree):
            if isinstance(node, ast.Import):
                for alias in node.names:
                    for bad in forbidden:
                        assert not alias.name.startswith(bad), f"{path.name} imports {alias.name}"
            elif isinstance(node, ast.ImportFrom) and node.module:
                for bad in forbidden:
                    assert not node.module.startswith(bad), f"{path.name} imports {node.module}"


@pytest.mark.trainer
@pytest.mark.contract
def test_glm5_fp8_linear_allowlist_contract() -> None:
    """Verify exact FP8 W8A8 vs high-precision BF16/FP32 leaf classification."""
    quantizable = [
        ("model.layers.0.self_attn.q_a_proj", (2048, 6144)),
        ("model.layers.0.self_attn.q_b_proj", (16384, 2048)),
        ("model.layers.0.self_attn.o_proj", (6144, 16384)),
        ("model.layers.0.mlp.gate_proj", (12288, 6144)),
        ("model.layers.1.mlp.up_proj", (12288, 6144)),
        ("model.layers.2.mlp.down_proj", (6144, 12288)),
        ("model.layers.3.mlp.shared_experts.gate_proj", (2048, 6144)),
        ("model.layers.3.mlp.shared_experts.up_proj", (2048, 6144)),
        ("model.layers.3.mlp.shared_experts.down_proj", (6144, 2048)),
        ("_fsdp_wrapped_module.model.layers.3.self_attn.q_a_proj", (2048, 6144)),
    ]
    for name, shape in quantizable:
        assert glm5_is_fp8_linear_name(name, shape), f"Expected FP8-eligible: {name} {shape}"

    high_precision = [
        ("lm_head", (154880, 6144)),
        ("model.embed_tokens", (154880, 6144)),
        ("model.layers.0.self_attn.kv_a_proj_with_mqa", (576, 6144)),
        ("model.layers.0.self_attn.kv_b_proj", (28672, 512)),
        ("model.layers.0.self_attn.indexer.wq_b", (4096, 2048)),
        ("model.layers.0.self_attn.indexer.wk", (128, 6144)),
        ("model.layers.0.self_attn.indexer.weights_proj", (32, 6144)),
        ("model.layers.3.mlp.gate", (256, 6144)),
        # Ineligible non-128-aligned input dim
        ("model.layers.0.self_attn.q_a_proj", (2048, 96)),
    ]
    for name, shape in high_precision:
        assert not glm5_is_fp8_linear_name(name, shape), f"Expected high-precision: {name} {shape}"


@pytest.mark.trainer
@pytest.mark.contract
def test_glm5_fp32_param_preservation_across_module_to() -> None:
    """Router weight, indexer weights_proj, e_score_correction_bias, and inv_freq stay FP32."""

    class _MiniBlock(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.self_attn = nn.Module()
            self.self_attn.indexer = nn.Module()
            self.self_attn.indexer.weights_proj = nn.Linear(16, 4, bias=False, dtype=torch.float32)
            self.self_attn.q_a_proj = nn.Linear(16, 16, bias=False, dtype=torch.float32)
            self.mlp = nn.Module()
            self.mlp.gate = nn.Module()
            self.mlp.gate.weight = nn.Parameter(torch.randn(8, 16, dtype=torch.float32))
            self.mlp.gate.register_buffer(
                "e_score_correction_bias", torch.randn(8, dtype=torch.float32)
            )

    class _MiniModel(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.model = nn.Module()
            self.model.layers = nn.ModuleList([_MiniBlock()])
            self.model.rotary_emb = nn.Module()
            self.model.rotary_emb.register_buffer(
                "inv_freq", torch.linspace(0.1, 1.0, 4, dtype=torch.float32), persistent=False
            )

    m = _MiniModel()
    preserve_glm5_fp32_params(m)
    gate_w_id = id(m.model.layers[0].mlp.gate.weight)
    wp_id = id(m.model.layers[0].self_attn.indexer.weights_proj.weight)
    gate_w_orig = m.model.layers[0].mlp.gate.weight.detach().clone()
    wp_orig = m.model.layers[0].self_attn.indexer.weights_proj.weight.detach().clone()
    bias_orig = m.model.layers[0].mlp.gate.e_score_correction_bias.detach().clone()
    inv_orig = m.model.rotary_emb.inv_freq.detach().clone()

    m.to(dtype=torch.bfloat16)

    assert id(m.model.layers[0].mlp.gate.weight) == gate_w_id
    assert id(m.model.layers[0].self_attn.indexer.weights_proj.weight) == wp_id
    assert m.model.layers[0].self_attn.q_a_proj.weight.dtype is torch.bfloat16
    assert m.model.layers[0].mlp.gate.weight.dtype is torch.float32
    assert m.model.layers[0].self_attn.indexer.weights_proj.weight.dtype is torch.float32
    assert m.model.layers[0].mlp.gate.e_score_correction_bias.dtype is torch.float32
    assert m.model.rotary_emb.inv_freq.dtype is torch.float32
    assert torch.equal(m.model.layers[0].mlp.gate.weight, gate_w_orig)
    assert torch.equal(m.model.layers[0].self_attn.indexer.weights_proj.weight, wp_orig)
    assert torch.equal(m.model.layers[0].mlp.gate.e_score_correction_bias, bias_orig)
    assert torch.equal(m.model.rotary_emb.inv_freq, inv_orig)
    assert len(glm5_fp32_parameters(m)) == 2

    # Meta tensor preservation check.
    with torch.device("meta"):
        meta_m = _MiniModel().to(dtype=torch.bfloat16)
    ensure_meta_glm5_fp32_params(meta_m)
    assert meta_m.model.layers[0].mlp.gate.weight.dtype is torch.float32
    assert meta_m.model.layers[0].self_attn.indexer.weights_proj.weight.dtype is torch.float32
    assert meta_m.model.layers[0].mlp.gate.e_score_correction_bias.dtype is torch.float32


@pytest.mark.trainer
@pytest.mark.contract
def test_glm5_veomni_mask_abi_and_synthetic_cpu_fwd_bwd() -> None:
    """Verify VeOmni ``indexed_attention`` ABI skew fix, IndexShare, packed/padded parity, and AdamW on CPU."""
    pytest.importorskip("veomni")
    pytest.importorskip("transformers")

    from transformers import GlmMoeDsaConfig
    from veomni.models.transformers.glm_moe_dsa.modeling_glm_moe_dsa import (
        GlmMoeDsaForCausalLM,
    )

    patch_veomni_glm_moe_dsa_mask_abi()
    # Second call is a clean idempotent no-op.
    assert patch_veomni_glm_moe_dsa_mask_abi() is False

    cfg = GlmMoeDsaConfig(
        vocab_size=64,
        hidden_size=32,
        intermediate_size=64,
        moe_intermediate_size=32,
        num_hidden_layers=2,
        first_k_dense_replace=1,
        mlp_layer_types=["dense", "sparse"],
        indexer_types=["full", "shared"],
        num_attention_heads=4,
        num_key_value_heads=4,
        q_lora_rank=16,
        kv_lora_rank=16,
        qk_nope_head_dim=8,
        qk_rope_head_dim=8,
        v_head_dim=8,
        index_n_heads=2,
        index_head_dim=16,
        index_topk=4,
        n_routed_experts=4,
        n_shared_experts=1,
        num_experts_per_tok=2,
        n_group=1,
        topk_group=1,
        routed_scaling_factor=2.5,
        norm_topk_prob=True,
        rms_norm_eps=1e-5,
        max_position_embeddings=64,
        rope_parameters={"rope_theta": 8_000_000.0, "rope_type": "default"},
        tie_word_embeddings=False,
        use_cache=False,
    )
    assert cfg.layer_types == ["indexed_attention", "indexed_attention"]
    cfg.ops_implementation = build_glm5_veomni_eager_ops_config()
    cfg._attn_implementation = "sdpa"

    torch.manual_seed(42)
    native_model = GlmMoeDsaForCausalLM(cfg).eval()
    ids_a = torch.tensor([[1, 5, 9, 12, 3, 7]], dtype=torch.long)
    mask_a = torch.ones_like(ids_a)
    with torch.no_grad():
        native_out = native_model(input_ids=ids_a, attention_mask=mask_a)
    assert native_out.logits.shape == (1, 6, 64)
    assert torch.isfinite(native_out.logits).all()

    # Now bind invariant VeOmni operators on a fresh copy and test B=1 vs B=2 vs packed + bwd + AdamW.
    torch.manual_seed(42)
    inv_model = GlmMoeDsaForCausalLM(cfg)
    preserve_glm5_fp32_params(inv_model)
    inv_model = inv_model.to(dtype=torch.bfloat16)
    census = install_glm5_veomni_forward(inv_model, fp8_w8a8=False, strict=False)
    assert census["layers"] == 2
    assert census["dense_mlp_layers"] == 1
    assert census["sparse_moe_layers"] == 1
    assert census["full_indexer_layers"] == 1
    assert census["shared_indexer_layers"] == 1
    assert census["fp32_router_weights"] == 1
    assert census["fp32_indexer_weights_proj"] == 1
    assert census["fp32_e_score_correction_bias"] == 1

    ids_b = torch.tensor([[2, 4, 8, 15]], dtype=torch.long)
    with torch.no_grad():
        out_a = inv_model(input_ids=ids_a, attention_mask=torch.ones_like(ids_a)).logits
        out_b = inv_model(input_ids=ids_b, attention_mask=torch.ones_like(ids_b)).logits
        # Right-padded B=2 batch.
        padded_ids = torch.tensor([[1, 5, 9, 12, 3, 7], [2, 4, 8, 15, 0, 0]], dtype=torch.long)
        padded_mask = torch.tensor([[1, 1, 1, 1, 1, 1], [1, 1, 1, 1, 0, 0]], dtype=torch.long)
        out_pad = inv_model(input_ids=padded_ids, attention_mask=padded_mask).logits
        # Packed varlen [1, 10] batch.
        packed_ids = torch.cat((ids_a, ids_b), dim=1)
        packed_pos = torch.tensor([[0, 1, 2, 3, 4, 5, 0, 1, 2, 3]], dtype=torch.long)
        cu = torch.tensor([0, 6, 10], dtype=torch.int32)
        out_pack = inv_model(
            input_ids=packed_ids,
            attention_mask=None,
            position_ids=packed_pos,
            cu_seq_lens_q=cu,
        ).logits

    assert torch.allclose(out_a[0], out_pad[0], atol=1e-2, rtol=1e-2)
    assert torch.allclose(out_b[0], out_pad[1, :4], atol=1e-2, rtol=1e-2)
    assert torch.allclose(out_a[0], out_pack[0, :6], atol=1e-2, rtol=1e-2)
    assert torch.allclose(out_b[0], out_pack[0, 6:], atol=1e-2, rtol=1e-2)

    # Backward + @torch.no_grad() indexer p.grad is None + clean AdamW step.
    inv_model.train()
    opt = torch.optim.AdamW(inv_model.parameters(), lr=1e-4)
    out_loss = inv_model(input_ids=ids_a, attention_mask=mask_a, labels=ids_a)
    assert out_loss.loss is not None and torch.isfinite(out_loss.loss)
    out_loss.loss.backward()

    indexer_params = [(n, p) for n, p in inv_model.named_parameters() if ".indexer." in n]
    non_indexer_params = [(n, p) for n, p in inv_model.named_parameters() if ".indexer." not in n]
    assert len(indexer_params) == 5
    for name, param in indexer_params:
        assert param.grad is None, f"Indexer param {name} must stay @torch.no_grad() (grad=None)"
    for name, param in non_indexer_params:
        assert param.grad is not None, f"Trainable param {name} missing grad"
        assert torch.isfinite(param.grad).all(), f"Non-finite grad on {name}"

    torch.nn.utils.clip_grad_norm_(inv_model.parameters(), 1.0)
    opt.step()
    opt.zero_grad(set_to_none=True)


@pytest.mark.trainer
@pytest.mark.contract
def test_glm5_engine_config_validation_and_compilation_policy_cpu() -> None:
    """Validate VeOmni engine config fail-closed rules and VLLM_COMPILE (mode=3) policy."""
    assert is_glm5_config(SimpleNamespace(model_type="glm_moe_dsa"))
    assert is_glm5_config(SimpleNamespace(text_config=SimpleNamespace(model_type="glm_moe_dsa")))
    assert not is_glm5_config(SimpleNamespace(model_type="qwen3_5_moe"))
    assert not is_glm5_config(None)

    def _make_engine(**overrides: Any) -> Any:
        ec = SimpleNamespace(
            expert_parallel_size=overrides.get("expert_parallel_size", 1),
            fsdp_size=overrides.get("fsdp_size", 8),
            ulysses_parallel_size=overrides.get("ulysses_parallel_size", 1),
            use_fused_kernels=overrides.get("use_fused_kernels", False),
            pad_to_length=overrides.get("pad_to_length", False),
            router_replay=SimpleNamespace(mode=overrides.get("rr_mode", "disabled")),
        )
        mc = SimpleNamespace(
            hf_config=SimpleNamespace(model_type="glm_moe_dsa", n_routed_experts=256),
            use_fused_kernels=overrides.get("model_fused_kernels", False),
            use_liger=overrides.get("use_liger", False),
        )
        return SimpleNamespace(engine_config=ec, model_config=mc)

    for ep in (1, 2, 4, 8):
        _validate_glm5_veomni_engine_config(_make_engine(expert_parallel_size=ep, fsdp_size=8))

    with pytest.raises(RuntimeError, match="divide"):
        _validate_glm5_veomni_engine_config(_make_engine(expert_parallel_size=3, fsdp_size=6))
    with pytest.raises(RuntimeError, match="Ulysses"):
        _validate_glm5_veomni_engine_config(_make_engine(ulysses_parallel_size=2))
    with pytest.raises(RuntimeError, match="use_fused_kernels=false"):
        _validate_glm5_veomni_engine_config(_make_engine(use_fused_kernels=True))
    with pytest.raises(RuntimeError, match="use_liger=false"):
        _validate_glm5_veomni_engine_config(_make_engine(use_liger=True))
    with pytest.raises(RuntimeError, match="pad_to_length=false"):
        _validate_glm5_veomni_engine_config(_make_engine(pad_to_length=True))
    with pytest.raises(RuntimeError, match="router_replay"):
        _validate_glm5_veomni_engine_config(_make_engine(rr_mode="record"))

    comp = _glm5_compilation_config(None)
    assert comp["mode"] == 3
    assert comp["backend"] == "inductor"
    assert comp["cudagraph_mode"] == "FULL_AND_PIECEWISE"
    assert comp["custom_ops"] == ["all"]
    assert "vllm::glm5_invariant_indexer" in comp["splitting_ops"]
    assert "vllm::glm5_invariant_sparse_mla" in comp["splitting_ops"]

    # Entrypoint modules exist and verl_glm5_fp8 invokes apply_glm5_veomni_verl_patches(fp8_w8a8=True).
    assert callable(apply_glm5_veomni_verl_patches)
    assert importlib.util.find_spec("invariant_kernel.integrations.veomni.verl_glm5") is not None
    assert importlib.util.find_spec("invariant_kernel.integrations.veomni.verl_glm5_fp8") is not None

    import sys
    import invariant_kernel.integrations.veomni.glm5 as veomni_glm5

    recorded_apply: list[dict[str, object]] = []
    orig_apply = veomni_glm5.apply_glm5_veomni_verl_patches
    veomni_glm5.apply_glm5_veomni_verl_patches = lambda **kw: recorded_apply.append(kw)
    sys.modules.pop("invariant_kernel.integrations.veomni.verl_glm5_fp8", None)
    try:
        fp8_mod = importlib.import_module("invariant_kernel.integrations.veomni.verl_glm5_fp8")
        assert fp8_mod is not None
        assert recorded_apply == [{"fp8_w8a8": True}]
    finally:
        veomni_glm5.apply_glm5_veomni_verl_patches = orig_apply
        sys.modules.pop("invariant_kernel.integrations.veomni.verl_glm5_fp8", None)

    # FP8 spec wires post-parallelize (comm overlap + FP8 AG + BF16 D2H) and post-optimizer cache invalidation.
    assert veomni_glm5._GLM5_SPEC.post_optimizer_fn is None
    assert veomni_glm5._GLM5_FP8_SPEC.post_parallelize_fn is veomni_glm5._glm5_fp8_post_parallelize
    assert veomni_glm5._GLM5_FP8_SPEC.post_optimizer_fn is veomni_glm5._glm5_fp8_post_optimizer


@pytest.mark.trainer
@pytest.mark.contract
def test_glm5_verl_output_policy_vllm_runtime_and_publication_cpu() -> None:
    """Verify text-only output policy, FP32 publication filter, and vLLM FP8 additional_config."""
    pytest.importorskip("verl")
    pytest.importorskip("veomni")

    from invariant_kernel.integrations.veomni.compat import (
        install_veomni_verl_compat,
    )
    from invariant_kernel.integrations.veomni.glm5 import (
        _patch_verl_glm5_veomni_engine,
        _patch_verl_vllm_glm5_invariant_runtime,
        _resolve_glm5_output_policy,
    )

    install_veomni_verl_compat()
    from verl.workers.engine.veomni import transformer_impl as veomni_ti
    from verl.workers.rollout.vllm_rollout import vllm_async_server

    # 1. Text-only output policy (processor=None, tokenizer len 154856 < 154880).
    class _FakeTokenizer:
        def __len__(self) -> int:
            return 154_856

    fake_engine = SimpleNamespace(
        model_config=SimpleNamespace(
            tokenizer=_FakeTokenizer(),
            processor=None,
            hf_config=SimpleNamespace(model_type="glm_moe_dsa", vocab_size=GLM5_VOCAB_SIZE),
        )
    )
    policy = _resolve_glm5_output_policy(fake_engine)
    assert policy == {"vocab_size": 154_856, "banned_token_ids": []}

    # 2. vLLM runtime kwargs patch for BF16 vs FP8 W8A8 (without mutating global state permanently).
    orig_preprocess = vllm_async_server.vLLMHttpServer._preprocess_engine_kwargs
    try:
        # Install on a clean dummy base so we test our wrapper directly.
        def _base_preprocess(_self, _kwargs):
            return None

        vllm_async_server.vLLMHttpServer._preprocess_engine_kwargs = _base_preprocess
        fake_server = SimpleNamespace(
            model_config=SimpleNamespace(
                hf_config=SimpleNamespace(model_type="glm_moe_dsa", vocab_size=GLM5_VOCAB_SIZE)
            )
        )

        _patch_verl_vllm_glm5_invariant_runtime(fp8_w8a8=False)
        bf16_kwargs: dict[str, Any] = {}
        vllm_async_server.vLLMHttpServer._preprocess_engine_kwargs(fake_server, bf16_kwargs)
        assert bf16_kwargs["dtype"] == "bfloat16"
        assert bf16_kwargs["kv_cache_dtype"] == "bfloat16"
        assert bf16_kwargs["enforce_eager"] is False
        assert bf16_kwargs["compilation_config"]["mode"] == 3
        assert bf16_kwargs["compilation_config"]["cudagraph_mode"] == "FULL_AND_PIECEWISE"
        assert "additional_config" not in bf16_kwargs

        _patch_verl_vllm_glm5_invariant_runtime(fp8_w8a8=True)
        fp8_kwargs: dict[str, Any] = {}
        vllm_async_server.vLLMHttpServer._preprocess_engine_kwargs(fake_server, fp8_kwargs)
        assert fp8_kwargs["additional_config"]["glm5_fp8_w8a8"] is True
        assert fp8_kwargs["additional_config"]["glm5_fp8_use_ue8m0"] is True
    finally:
        vllm_async_server.vLLMHttpServer._preprocess_engine_kwargs = orig_preprocess

    # 3. VeOmniEngine.get_per_tensor_param FP32 preservation vs BF16 cast.
    orig_export = veomni_ti.VeOmniEngine.get_per_tensor_param
    orig_build = veomni_ti.VeOmniEngine._build_model_optimizer
    try:
        def _fake_export(_self, *args, **kwargs):
            items = [
                ("model.layers.3.mlp.gate.weight", torch.zeros(16, 6144, dtype=torch.float32)),
                ("model.layers.3.mlp.gate.e_score_correction_bias", torch.zeros(16, dtype=torch.float32)),
                ("model.layers.0.self_attn.indexer.weights_proj.weight", torch.zeros(32, 6144, dtype=torch.float32)),
                ("model.layers.0.self_attn.q_a_proj.weight", torch.zeros(2048, 6144, dtype=torch.float32)),
                ("lm_head.weight", torch.zeros(16, 16, dtype=torch.float32)),
            ]
            return iter(items), None

        veomni_ti.VeOmniEngine.get_per_tensor_param = _fake_export
        _patch_verl_glm5_veomni_engine(fp8_w8a8=False)
        stub = SimpleNamespace(module=SimpleNamespace(_glm5_veomni_invariant_installed=True))
        gen, _ = veomni_ti.VeOmniEngine.get_per_tensor_param(stub)
        exported = dict(gen)
        assert exported["model.layers.3.mlp.gate.weight"].dtype is torch.float32
        assert exported["model.layers.3.mlp.gate.e_score_correction_bias"].dtype is torch.float32
        assert exported["model.layers.0.self_attn.indexer.weights_proj.weight"].dtype is torch.float32
        assert exported["model.layers.0.self_attn.q_a_proj.weight"].dtype is torch.bfloat16
        assert exported["lm_head.weight"].dtype is torch.bfloat16
    finally:
        veomni_ti.VeOmniEngine.get_per_tensor_param = orig_export
        veomni_ti.VeOmniEngine._build_model_optimizer = orig_build


# ---------------------------------------------------------------------------
# SM100 / B200 GPU Verification on Real GLM-5.3-tiny-tierA
# ---------------------------------------------------------------------------


@pytest.mark.gpu
@pytest.mark.sm100
@pytest.mark.stack
@pytest.mark.trainer
@pytest.mark.gate2
def test_glm5_tier_a_native_veomni_mask_abi_fix_and_gate2_fidelity_gpu() -> None:
    """Native VeOmni forward succeeds without KeyError('indexed_attention') and matches invariant Gate 2."""
    _require_sm100_tier_a()
    from _shared.numerics import cosine_f64

    device = torch.device("cuda:0")
    model = _load_tier_a_veomni_model(device)
    try:
        input_ids = torch.tensor(
            [[12, 345, 6789, 101, 202, 303, 404, 505, 606, 707, 808, 909, 1001]],
            device=device,
            dtype=torch.long,
        )
        attn_mask = torch.ones_like(input_ids)
        with torch.no_grad():
            native_logits = model(input_ids=input_ids, attention_mask=attn_mask).logits
        assert native_logits.shape == (1, 13, GLM5_VOCAB_SIZE)
        assert torch.isfinite(native_logits).all()

        install_glm5_veomni_forward(model, fp8_w8a8=False, strict=False)
        with torch.no_grad():
            inv_bf16_logits = model(input_ids=input_ids, attention_mask=attn_mask).logits
        bf16_cos = cosine_f64(inv_bf16_logits.float(), native_logits.float())
        assert bf16_cos > 0.999, f"BF16 Gate 2 fidelity too low vs native VeOmni: cos={bf16_cos}"

        install_glm5_veomni_forward(model, fp8_w8a8=True, strict=False)
        with torch.no_grad():
            inv_fp8_logits = model(input_ids=input_ids, attention_mask=attn_mask).logits
        fp8_cos = cosine_f64(inv_fp8_logits.float(), native_logits.float())
        assert fp8_cos > 0.98, f"FP8 W8A8 Gate 2 fidelity too low vs native VeOmni: cos={fp8_cos}"
    finally:
        del model
        gc.collect()
        torch.cuda.empty_cache()


@pytest.mark.gpu
@pytest.mark.sm100
@pytest.mark.stack
@pytest.mark.trainer
@pytest.mark.gate1
@pytest.mark.parametrize("fp8_w8a8", [False, True], ids=["bf16", "fp8_w8a8"])
def test_glm5_tier_a_veomni_invariant_0ulp_fwd_bwd_and_adamw_gpu(fp8_w8a8: bool) -> None:
    """Verify Tier-A 0-ULP (B=1 == B=2 right-padded == packed varlen), 54 grads, 15 indexer None, AdamW."""
    _require_sm100_tier_a()
    from invariant_kernel.integrations.verl.rollout_sampling import fp32_bits

    device = torch.device("cuda:0")
    model = _load_tier_a_veomni_model(device)
    try:
        census = install_glm5_veomni_forward(model, fp8_w8a8=fp8_w8a8, strict=False)
        assert census["layers"] == 4
        assert census["dense_mlp_layers"] == 3
        assert census["sparse_moe_layers"] == 1
        assert census["full_indexer_layers"] == 3
        assert census["shared_indexer_layers"] == 1
        assert census["fp32_router_weights"] == 1
        assert census["fp32_indexer_weights_proj"] == 3
        assert census["fp32_e_score_correction_bias"] == 1
        if fp8_w8a8:
            # 4 layers * 3 MLA (q_a, q_b, o) + 3 dense * 3 + 1 shared * 3 = 24 FP8 linears
            assert census["fp8_linears"] == 24
        else:
            assert census["fp8_linears"] == 0

        seq_a = torch.tensor([[12, 345, 6789, 101, 202, 303, 404, 505, 606, 707, 808, 909, 1001]], device=device)
        seq_b = torch.tensor([[99, 88, 77, 66, 55, 44, 33, 22, 11]], device=device)
        len_a, len_b = int(seq_a.shape[1]), int(seq_b.shape[1])

        labels_a = torch.roll(seq_a.squeeze(0), shifts=-1, dims=0)
        labels_b = torch.roll(seq_b.squeeze(0), shifts=-1, dims=0)

        def _make_req(indices: torch.Tensor, labels: torch.Tensor, vocab_mask: torch.Tensor | None) -> ScoringRequest:
            temps = torch.ones((labels.numel(),), device=device, dtype=torch.float32)
            return ScoringRequest(
                indices=indices,
                labels=labels,
                temperatures=fp32_bits(temps),
                calculate_entropy=False,
                calculate_sum_pi_squared=False,
                chunk_size=16,
                vocabulary_mask=vocab_mask,
            )

        tail_mask = torch.arange(GLM5_VOCAB_SIZE, device=device) >= 154_856

        with torch.no_grad():
            # B=1 individual dense logits & chunked selected logprobs (unmasked + masked).
            logits_a = model(input_ids=seq_a, attention_mask=torch.ones_like(seq_a)).logits
            logits_b = model(input_ids=seq_b, attention_mask=torch.ones_like(seq_b)).logits
            lp_a = model(
                input_ids=seq_a,
                attention_mask=torch.ones_like(seq_a),
                _glm5_scoring=_make_req(torch.arange(len_a, device=device), labels_a, None),
            )["glm5_scores"]["log_probs"]
            lp_b = model(
                input_ids=seq_b,
                attention_mask=torch.ones_like(seq_b),
                _glm5_scoring=_make_req(torch.arange(len_b, device=device), labels_b, None),
            )["glm5_scores"]["log_probs"]
            lp_a_masked = model(
                input_ids=seq_a,
                attention_mask=torch.ones_like(seq_a),
                _glm5_scoring=_make_req(torch.arange(len_a, device=device), labels_a, tail_mask),
            )["glm5_scores"]["log_probs"]

            # B=2 right-padded batch [seq_a (13), seq_b (9) + 4 pads].
            pad_b = torch.cat((seq_b, torch.zeros((1, len_a - len_b), device=device, dtype=torch.long)), dim=1)
            ids_b2 = torch.cat((seq_a, pad_b), dim=0)
            mask_b2 = torch.zeros((2, len_a), device=device, dtype=torch.long)
            mask_b2[0, :len_a] = 1
            mask_b2[1, :len_b] = 1
            logits_b2 = model(input_ids=ids_b2, attention_mask=mask_b2).logits
            idx_b2 = torch.cat(
                (torch.arange(len_a, device=device), len_a + torch.arange(len_b, device=device))
            )
            labels_ab = torch.cat((labels_a, labels_b))
            lp_b2 = model(
                input_ids=ids_b2,
                attention_mask=mask_b2,
                _glm5_scoring=_make_req(idx_b2, labels_ab, None),
            )["glm5_scores"]["log_probs"]

            # Packed varlen [1, 22] batch (use_remove_padding=True).
            ids_pack = torch.cat((seq_a, seq_b), dim=1)
            pos_pack = torch.cat(
                (
                    torch.arange(len_a, device=device, dtype=torch.long),
                    torch.arange(len_b, device=device, dtype=torch.long),
                )
            ).unsqueeze(0)
            cu_pack = torch.tensor([0, len_a, len_a + len_b], device=device, dtype=torch.int32)
            logits_pack = model(
                input_ids=ids_pack,
                attention_mask=None,
                position_ids=pos_pack,
                cu_seq_lens_q=cu_pack,
            ).logits
            lp_pack = model(
                input_ids=ids_pack,
                attention_mask=None,
                position_ids=pos_pack,
                cu_seq_lens_q=cu_pack,
                _glm5_scoring=_make_req(torch.arange(len_a + len_b, device=device), labels_ab, None),
            )["glm5_scores"]["log_probs"]
            lp_pack_masked = model(
                input_ids=ids_pack,
                attention_mask=None,
                position_ids=pos_pack,
                cu_seq_lens_q=cu_pack,
                _glm5_scoring=_make_req(
                    torch.arange(len_a + len_b, device=device), labels_ab, tail_mask
                ),
            )["glm5_scores"]["log_probs"]

        # Exact 0-ULP bitwise equality across B=1, B=2 right-padded, and packed varlen!
        assert diff_bits(logits_a[0], logits_b2[0]) == 0
        assert diff_bits(logits_b[0], logits_b2[1, :len_b]) == 0
        assert diff_bits(logits_a[0], logits_pack[0, :len_a]) == 0
        assert diff_bits(logits_b[0], logits_pack[0, len_a:]) == 0
        assert diff_bits(lp_a, lp_b2[:len_a]) == 0
        assert diff_bits(lp_b, lp_b2[len_a:]) == 0
        assert diff_bits(lp_a, lp_pack[:len_a]) == 0
        assert diff_bits(lp_b, lp_pack[len_a:]) == 0
        assert diff_bits(lp_a_masked, lp_pack_masked[:len_a]) == 0

        # Backward + exact 54 trainable grads / 15 None indexer grads + clean AdamW step.
        model.train()
        opt = torch.optim.AdamW(model.parameters(), lr=1e-5)
        indexer_before = {
            n: p.detach().clone()
            for n, p in model.named_parameters()
            if ".indexer." in n
        }
        scores_train = model(
            input_ids=ids_pack,
            attention_mask=None,
            position_ids=pos_pack,
            cu_seq_lens_q=cu_pack,
            _glm5_scoring=_make_req(torch.arange(len_a + len_b, device=device), labels_ab, None),
        )["glm5_scores"]["log_probs"]
        loss = -scores_train.mean()
        assert torch.isfinite(loss)
        loss.backward()

        grad_present = []
        grad_none = []
        for name, param in model.named_parameters():
            if param.grad is None:
                grad_none.append(name)
            else:
                assert torch.isfinite(param.grad).all(), f"Non-finite grad on {name}"
                grad_present.append(name)

        assert len(grad_present) == 54, f"Expected 54 trainable grads, got {len(grad_present)}"
        assert len(grad_none) == 15, f"Expected 15 None indexer grads, got {len(grad_none)}: {grad_none}"
        assert all(".indexer." in n for n in grad_none)

        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step()
        opt.zero_grad(set_to_none=True)

        for name, param in model.named_parameters():
            assert torch.isfinite(param).all(), f"Non-finite weight after step: {name}"
            if name in indexer_before:
                assert torch.equal(param, indexer_before[name]), f"Indexer param {name} mutated!"
    finally:
        del model
        gc.collect()
        torch.cuda.empty_cache()


@pytest.mark.gpu
@pytest.mark.sm100
@pytest.mark.stack
@pytest.mark.trainer
@pytest.mark.parametrize("fp8_w8a8", [False, True], ids=["bf16", "fp8_w8a8"])
def test_glm5_tier_a_fsdp2_fp32_param_retention_and_step_gpu(fp8_w8a8: bool) -> None:
    """Verify FSDP2 MixedPrecisionPolicy + native_fp32_param_groups + grad-ckpt + CPU offload/reload."""
    _require_sm100_tier_a()
    import torch.distributed as dist
    from torch.distributed.fsdp import MixedPrecisionPolicy, fully_shard
    from invariant_kernel.integrations.veomni.compat import (
        install_veomni_verl_compat,
    )
    from invariant_kernel.integrations.verl._common import native_fp32_param_groups
    from invariant_kernel.integrations.verl.rollout_sampling import fp32_bits

    install_veomni_verl_compat()
    import verl.workers.engine.veomni.utils as veomni_utils

    device = torch.device("cuda:0")
    init_pg = not dist.is_initialized()
    if init_pg:
        os.environ.setdefault("MASTER_ADDR", "127.0.0.1")
        os.environ["MASTER_PORT"] = str(free_port())
        dist.init_process_group("nccl", rank=0, world_size=1)

    model: nn.Module | None = None
    try:
        model = _load_tier_a_veomni_model(device)
        install_glm5_veomni_forward(model, fp8_w8a8=fp8_w8a8, strict=False)
        model.gradient_checkpointing_enable(
            gradient_checkpointing_kwargs={"use_reentrant": False}
        )

        # Match VeOmni FSDP2 mixed_precision=True: FP32 master weights, BF16 param_dtype,
        # with router & indexer.weights_proj split into native FP32 FSDP2 param groups.
        with torch.no_grad():
            for p in model.parameters():
                p.data = p.data.to(torch.float32)

        fp32_params = glm5_fp32_parameters(model)
        assert len(fp32_params) == 4  # 1 sparse router + 3 full indexer weights_proj
        mp_policy = MixedPrecisionPolicy(
            param_dtype=torch.bfloat16, reduce_dtype=torch.float32
        )
        with native_fp32_param_groups(fp32_params):
            for layer in model.model.layers:
                fully_shard(layer, mp_policy=mp_policy)
            fully_shard(model, mp_policy=mp_policy)

        observed_dtypes: dict[str, torch.dtype] = {}
        hooks = []

        def _record_dtype(tag: str, getter):
            def _pre(_mod, _inp):
                observed_dtypes[tag] = getter().dtype

            return _pre

        hooks.append(
            model.model.layers[0].self_attn.indexer.weights_proj.register_forward_pre_hook(
                _record_dtype(
                    "indexer_weights_proj",
                    lambda: model.model.layers[0].self_attn.indexer.weights_proj.weight,
                )
            )
        )
        hooks.append(
            model.model.layers[0].self_attn.q_a_proj.register_forward_pre_hook(
                _record_dtype(
                    "q_a_proj",
                    lambda: model.model.layers[0].self_attn.q_a_proj.weight,
                )
            )
        )
        hooks.append(
            model.model.layers[3].mlp.gate.register_forward_pre_hook(
                _record_dtype(
                    "router_weight",
                    lambda: model.model.layers[3].mlp.gate.weight,
                )
            )
        )
        hooks.append(
            model.model.layers[3].mlp.gate.register_forward_pre_hook(
                _record_dtype(
                    "e_score_correction_bias",
                    lambda: model.model.layers[3].mlp.gate.e_score_correction_bias,
                )
            )
        )

        model.train()
        opt = torch.optim.AdamW(model.parameters(), lr=1e-5)
        seq = torch.tensor([[11, 22, 33, 44, 55, 66, 77, 88]], device=device, dtype=torch.long)
        labels = torch.roll(seq.squeeze(0), shifts=-1, dims=0)
        req = ScoringRequest(
            indices=torch.arange(seq.shape[1], device=device),
            labels=labels,
            temperatures=fp32_bits(torch.ones((seq.shape[1],), device=device, dtype=torch.float32)),
            calculate_entropy=False,
            calculate_sum_pi_squared=False,
            chunk_size=16,
            vocabulary_mask=None,
        )
        scores = model(input_ids=seq, attention_mask=torch.ones_like(seq), _glm5_scoring=req)[
            "glm5_scores"
        ]["log_probs"]
        loss = -scores.mean()
        assert torch.isfinite(loss)
        loss.backward()

        for h in hooks:
            h.remove()

        assert observed_dtypes["indexer_weights_proj"] is torch.float32
        assert observed_dtypes["router_weight"] is torch.float32
        assert observed_dtypes["e_score_correction_bias"] is torch.float32
        assert observed_dtypes["q_a_proj"] is torch.bfloat16

        grad_present = [n for n, p in model.named_parameters() if p.grad is not None]
        grad_none = [n for n, p in model.named_parameters() if p.grad is None]
        assert len(grad_present) == 54
        assert len(grad_none) == 15
        assert all(".indexer." in n for n in grad_none)

        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step()
        opt.zero_grad(set_to_none=True)

        # Verify VeOmni FSDP2 CPU offload -> GPU reload -> second forward/backward/step.
        veomni_utils.offload_veomni_model_to_cpu(model, empty_cache=True)
        assert all(p.device.type == "cpu" for p in model.parameters())
        veomni_utils.load_veomni_model_to_gpu(model)
        assert all(p.device.type == "cuda" for p in model.parameters())

        scores2 = model(input_ids=seq, attention_mask=torch.ones_like(seq), _glm5_scoring=req)[
            "glm5_scores"
        ]["log_probs"]
        loss2 = -scores2.mean()
        assert torch.isfinite(loss2)
        loss2.backward()
        opt.step()
        opt.zero_grad(set_to_none=True)
    finally:
        if model is not None:
            del model
        gc.collect()
        torch.cuda.empty_cache()
        if init_pg and dist.is_initialized():
            dist.destroy_process_group()


def test_glm5_experts_forward_ep_tree_leaves_routing_and_fail_closed_cpu() -> None:
    """Verify BF16 EP>1 routes canonical ep_tree_leaves via combine_fn while EP==1 fails closed."""
    from functools import partial
    from types import SimpleNamespace
    from unittest.mock import patch

    from invariant_kernel.integrations.transformers.glm5.modeling import _glm5_experts_forward
    from invariant_kernel.kernels.glm5.ep_tree import glm5_combine_k8_ep_tree

    class _FakeCudaTensor:
        def __init__(self, shape: tuple[int, ...], dtype: torch.dtype = torch.bfloat16) -> None:
            self.shape = shape
            self.dtype = dtype
            self.is_cuda = True
            self.requires_grad = False

        def reshape(self, *args: int) -> "_FakeCudaTensor":
            return self

        def contiguous(self) -> "_FakeCudaTensor":
            return self

    fake_self = SimpleNamespace(
        gate_up_proj=_FakeCudaTensor((8, 64, 32)),
        down_proj=_FakeCudaTensor((8, 32, 32)),
        _glm5_fp8_w8a8=False,
        _glm5_fp8_use_ue8m0=True,
        _glm5_ep_tree_leaves=8,
    )
    x = _FakeCudaTensor((4, 32))
    ids = _FakeCudaTensor((4, 8), dtype=torch.int32)
    w = _FakeCudaTensor((4, 8), dtype=torch.float32)

    # Case 1a: BF16 EP > 1 with ep_tree_leaves=8 routes native ep_tree_leaves=8 (unlocks K=8 remote leaf combine).
    captured: dict[str, Any] = {}

    def _fake_ep_fwd(*args: Any, **kwargs: Any) -> str:
        captured["kwargs"] = kwargs
        return "ok_bf16_ep8"

    with (
        patch(
            "invariant_kernel.integrations.transformers.glm5.modeling.resolve_ep_state",
            return_value=(8, 0, object()),
        ),
        patch(
            "invariant_kernel.integrations.transformers.glm5.modeling.local_expert_bf16",
            side_effect=lambda t: t,
        ),
        patch(
            "invariant_kernel.kernels.common.moe.ep_all2all.ep_all2all_moe_forward",
            side_effect=_fake_ep_fwd,
        ),
    ):
        assert _glm5_experts_forward(fake_self, x, ids, w) == "ok_bf16_ep8"
    assert captured["kwargs"]["ep_tree_leaves"] == 8
    assert captured["kwargs"]["combine_fn"] is None

    # Case 1b: BF16 EP > 1 with ep_tree_leaves=2 still routes canonical glm5_combine_k8_ep_tree via combine_fn.
    fake_self._glm5_ep_tree_leaves = 2
    captured.clear()
    with (
        patch(
            "invariant_kernel.integrations.transformers.glm5.modeling.resolve_ep_state",
            return_value=(2, 0, object()),
        ),
        patch(
            "invariant_kernel.integrations.transformers.glm5.modeling.local_expert_bf16",
            side_effect=lambda t: t,
        ),
        patch(
            "invariant_kernel.kernels.common.moe.ep_all2all.ep_all2all_moe_forward",
            side_effect=_fake_ep_fwd,
        ),
    ):
        assert _glm5_experts_forward(fake_self, x, ids, w) == "ok_bf16_ep8"
    assert captured["kwargs"]["ep_tree_leaves"] == 0
    combine_fn = captured["kwargs"]["combine_fn"]
    assert isinstance(combine_fn, partial)
    assert combine_fn.func is glm5_combine_k8_ep_tree
    assert combine_fn.keywords == {"ep_tree_leaves": 2}
    fake_self._glm5_ep_tree_leaves = 8

    # Case 2: EP == 1 (FP8 or BF16) with ep_tree_leaves=8 must fail closed.
    fake_self._glm5_fp8_w8a8 = True
    with patch(
        "invariant_kernel.integrations.transformers.glm5.modeling.resolve_ep_state",
        return_value=(1, 0, None),
    ):
        with pytest.raises(ValueError, match="ep_tree_leaves=8"):
            _glm5_experts_forward(fake_self, x, ids, w)


def test_glm5_indexer_forwards_max_seqlen_k_without_cu_seqlens_item_sync_cpu() -> None:
    """Verify _glm5_indexer_forward forwards max_seqlen_k to avoid GPU->CPU .item() sync."""
    from types import SimpleNamespace
    from unittest.mock import patch

    from invariant_kernel.integrations.transformers.glm5.modeling import _glm5_indexer_forward

    class _FakeCudaTensor:
        def __init__(self, shape: tuple[int, ...], dtype: torch.dtype = torch.bfloat16) -> None:
            self.shape = shape
            self.dtype = dtype
            self.is_cuda = True
            self.device = torch.device("cpu")

        def view(self, *shape: int) -> "_FakeCudaTensor":
            return _FakeCudaTensor(shape, self.dtype)

        def __getitem__(self, _idx: Any) -> "_FakeCudaTensor":
            return self

        def copy_(self, _other: Any) -> "_FakeCudaTensor":
            return self

        def __mul__(self, _other: Any) -> "_FakeCudaTensor":
            return self

        def item(self) -> int:
            raise AssertionError("cu_seqlens .item() sync must not be called")

    fake_indexer = SimpleNamespace(
        index_topk=2048,
        n_heads=32,
        head_dim=128,
        qk_rope_head_dim=64,
        softmax_scale=128 ** -0.5,
        k_norm=SimpleNamespace(weight=None, bias=None, eps=1e-6),
        wq_b=lambda _x: _FakeCudaTensor((12, 32 * 128)),
        wk=lambda _x: _FakeCudaTensor((12, 128)),
        weights_proj=lambda _x: _FakeCudaTensor((12, 32), torch.float32),
    )
    captured: dict[str, Any] = {}

    def _fake_contig(*args: Any, **kwargs: Any) -> tuple[None, str]:
        captured.update(kwargs)
        return None, "topk_ok"

    with (
        patch(
            "invariant_kernel.kernels.glm5.router_rope.glm5_layernorm_fp32",
            side_effect=lambda x, *_a, **_kw: x,
        ),
        patch(
            "invariant_kernel.integrations.transformers.glm5.modeling._apply_glm5_interleaved_rope",
            side_effect=lambda x, *_a, **_kw: x,
        ),
        patch(
            "invariant_kernel.kernels.glm5.indexer.glm5_indexer_scores_and_topk_contiguous",
            side_effect=_fake_contig,
        ),
    ):
        out = _glm5_indexer_forward(
            fake_indexer,
            _FakeCudaTensor((12, 64)),
            _FakeCudaTensor((12, 32)),
            _FakeCudaTensor((12,), torch.int64),
            _FakeCudaTensor((64, 64), torch.float32),
            _FakeCudaTensor((4,), torch.int32),
            max_seqlen_k=7,
        )
    assert out == "topk_ok"
    assert captured["max_seqlen_k"] == 7


def test_resolve_temperature_is_one_returns_none_when_temperature_rmpad_present_cpu() -> None:
    """Verify packed temperature_rmpad never silently short-circuits to temperature_is_one=True."""
    from invariant_kernel.integrations.verl._output_policy_base import _resolve_temperature_is_one

    assert _resolve_temperature_is_one({"temperature_rmpad": torch.full((4,), 0.7)}) is None
    assert _resolve_temperature_is_one({"temperature_rmpad": torch.full((4,), 0.7), "temperature": 1.0}) is None
    assert _resolve_temperature_is_one({"temperature_rmpad": torch.full((4,), 1.0), "temperature_is_one": True}) is True
    assert _resolve_temperature_is_one({"temperature": 1.0}) is True
    assert _resolve_temperature_is_one({}) is True


def _make_glm5_744b_config() -> SimpleNamespace:
    """Return the exact 744B GLM-5.3 config shape (78L, 3 dense + 75 MoE, 21 full indexers)."""
    num_layers = 78
    mlp_layer_types = ["dense"] * 3 + ["sparse"] * (num_layers - 3)
    # Matches config.json: index_skip_topk_offset=3, index_topk_freq=4 -> 21 full, 57 shared.
    indexer_types = [
        "full" if (max(i - 3 + 1, 0) % 4) == 0 else "shared" for i in range(num_layers)
    ]
    return SimpleNamespace(
        model_type="glm_moe_dsa",
        vocab_size=154_880,
        hidden_size=6144,
        intermediate_size=12_288,
        moe_intermediate_size=2048,
        num_hidden_layers=num_layers,
        first_k_dense_replace=3,
        mlp_layer_types=mlp_layer_types,
        indexer_types=indexer_types,
        num_attention_heads=64,
        num_key_value_heads=64,
        q_lora_rank=2048,
        kv_lora_rank=512,
        qk_nope_head_dim=192,
        qk_rope_head_dim=64,
        v_head_dim=256,
        n_routed_experts=256,
        n_shared_experts=1,
        num_experts_per_tok=8,
        index_n_heads=32,
        index_head_dim=128,
        index_topk=2048,
    )


@pytest.mark.trainer
@pytest.mark.contract
def test_glm5_flops_counter_registration_and_idempotency_cpu(
    capsys: pytest.CaptureFixture[str],
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Verify idempotent VeRL FlopsCounter registration, zero warning, and B200 MFU wiring."""
    pytest.importorskip("verl")

    from verl.utils import flops_counter as verl_flops_counter

    had_entry = "glm_moe_dsa" in verl_flops_counter.ESTIMATE_FUNC
    prev_entry = verl_flops_counter.ESTIMATE_FUNC.pop("glm_moe_dsa", None)
    orig_get_device_flops = verl_flops_counter.get_device_flops
    try:
        assert "glm_moe_dsa" not in verl_flops_counter.ESTIMATE_FUNC
        assert install_glm5_flops_counter_patch() is True
        assert verl_flops_counter.ESTIMATE_FUNC["glm_moe_dsa"] is _estimate_glm5_flops
        # Second install is an idempotent no-op.
        assert install_glm5_flops_counter_patch() is False
        # Standard VeRL B200 BF16-equivalent peak table must remain untouched.
        assert verl_flops_counter._DEVICE_FLOPS["B200"] == 2.25e15

        cfg = _make_glm5_744b_config()
        capsys.readouterr()
        counter = verl_flops_counter.FlopsCounter(cfg)
        captured = capsys.readouterr()
        assert captured.out == "", f"Unexpected FlopsCounter warning: {captured.out!r}"

        # Exercise FlopsCounter.estimate_flops end-to-end on CPU using VeRL's test device_name hook.
        monkeypatch.setattr(
            verl_flops_counter,
            "get_device_flops",
            lambda unit="T": orig_get_device_flops(unit=unit, device_name="NVIDIA B200"),
        )
        batch_seqlens = [2048, 17_182]
        delta_time = 2.5
        estimated_flops, promised_flops = counter.estimate_flops(
            batch_seqlens, delta_time, images_seqlens=None
        )
        assert estimated_flops > 0.0
        assert promised_flops == pytest.approx(2250.0, rel=1e-12)
        expected = _estimate_glm5_flops(cfg, sum(batch_seqlens), batch_seqlens, delta_time)
        assert estimated_flops == pytest.approx(expected, rel=1e-12)
    finally:
        if had_entry and prev_entry is not None:
            verl_flops_counter.ESTIMATE_FUNC["glm_moe_dsa"] = prev_entry
        else:
            verl_flops_counter.ESTIMATE_FUNC.pop("glm_moe_dsa", None)


@pytest.mark.trainer
@pytest.mark.contract
def test_glm5_flops_analytical_short_long_and_744b_cpu() -> None:
    """Verify exact analytical FLOPs for short (S<=K), long (S>K), and full 744B GLM-5.3 shapes."""

    def _hand_glm5_tflops(
        *,
        h: int,
        v: int,
        num_layers: int,
        num_dense: int,
        inter: int,
        moe_inter: int,
        n_routed: int,
        n_shared: int,
        topk_exp: int,
        n_heads: int,
        q_lora: int | None,
        kv_lora: int,
        qk_nope: int,
        qk_rope: int,
        v_dim: int,
        num_full_idx: int,
        idx_heads: int,
        idx_dim: int,
        idx_topk: int | None,
        seqlens: list[int],
        delta_time: float,
    ) -> float:
        q_dim = qk_nope + qk_rope
        num_moe = num_layers - num_dense
        dense_mlp = 3 * h * inter
        moe_mlp = h * n_routed + 3 * h * moe_inter * (topk_exp + n_shared)
        if q_lora is None:
            attn_lin = h * n_heads * q_dim
        else:
            attn_lin = h * q_lora + q_lora * n_heads * q_dim
        attn_lin += h * (kv_lora + qk_rope)
        attn_lin += n_heads * (qk_nope + v_dim) * kv_lora
        attn_lin += n_heads * v_dim * h
        emb_lm = 2 * v * h
        trainable = (dense_mlp + attn_lin) * num_dense + (moe_mlp + attn_lin) * num_moe + emb_lm

        idx_q_in = q_lora if q_lora is not None else h
        idx_lin = (
            num_full_idx * (idx_q_in * idx_heads * idx_dim + h * idx_dim + h * idx_heads)
            if (num_full_idx > 0 and idx_heads > 0 and idx_dim > 0)
            else 0
        )

        tokens = sum(seqlens)
        lin_flops = (6 * trainable + 2 * idx_lin) * tokens
        sparse_pairs = sum(
            (s * s / 2.0) if (idx_topk is None or s <= idx_topk) else idx_topk * (s - idx_topk / 2.0)
            for s in seqlens
        )
        causal_pairs = sum(s * s / 2.0 for s in seqlens)
        mla_flops = 6.0 * sparse_pairs * n_heads * (q_dim + v_dim) * num_layers
        idx_score_flops = 2.0 * causal_pairs * idx_heads * idx_dim * num_full_idx
        return (lin_flops + mla_flops + idx_score_flops) / delta_time / 1e12

    # (a) Short sequence (S <= index_topk): dense causal branch + boundary continuity at S == topk.
    short_cfg = SimpleNamespace(
        model_type="glm_moe_dsa",
        vocab_size=256,
        hidden_size=64,
        intermediate_size=128,
        moe_intermediate_size=48,
        num_hidden_layers=4,
        first_k_dense_replace=1,
        mlp_layer_types=["dense", "sparse", "sparse", "sparse"],
        indexer_types=["full", "full", "shared", "full"],
        num_attention_heads=8,
        q_lora_rank=32,
        kv_lora_rank=16,
        qk_nope_head_dim=12,
        qk_rope_head_dim=4,
        v_head_dim=16,
        n_routed_experts=8,
        n_shared_experts=1,
        num_experts_per_tok=2,
        index_n_heads=4,
        index_head_dim=16,
        index_topk=64,
    )
    short_seqlens = [16, 32, 64]
    short_got = _estimate_glm5_flops(short_cfg, sum(short_seqlens), short_seqlens, delta_time=0.5)
    short_expected = _hand_glm5_tflops(
        h=64,
        v=256,
        num_layers=4,
        num_dense=1,
        inter=128,
        moe_inter=48,
        n_routed=8,
        n_shared=1,
        topk_exp=2,
        n_heads=8,
        q_lora=32,
        kv_lora=16,
        qk_nope=12,
        qk_rope=4,
        v_dim=16,
        num_full_idx=3,
        idx_heads=4,
        idx_dim=16,
        idx_topk=64,
        seqlens=short_seqlens,
        delta_time=0.5,
    )
    assert short_got == pytest.approx(short_expected, rel=1e-12)

    # Dense branch equivalence when S <= index_topk vs index_topk=None.
    short_dense_cfg = SimpleNamespace(**{**short_cfg.__dict__, "index_topk": None})
    assert _estimate_glm5_flops(
        short_dense_cfg, sum(short_seqlens), short_seqlens, delta_time=0.5
    ) == pytest.approx(short_got, rel=1e-12)

    # Fallback branches: mlp_layer_types=None -> first_k_dense_replace, indexer_types=None -> L,
    # q_lora_rank=None, and wrapped text_config.
    fallback_cfg = SimpleNamespace(
        text_config=SimpleNamespace(
            **{
                **short_cfg.__dict__,
                "mlp_layer_types": None,
                "indexer_types": None,
                "q_lora_rank": None,
            }
        )
    )
    fallback_expected = _hand_glm5_tflops(
        h=64,
        v=256,
        num_layers=4,
        num_dense=1,
        inter=128,
        moe_inter=48,
        n_routed=8,
        n_shared=1,
        topk_exp=2,
        n_heads=8,
        q_lora=None,
        kv_lora=16,
        qk_nope=12,
        qk_rope=4,
        v_dim=16,
        num_full_idx=4,
        idx_heads=4,
        idx_dim=16,
        idx_topk=64,
        seqlens=short_seqlens,
        delta_time=0.5,
    )
    assert _estimate_glm5_flops(
        fallback_cfg, sum(short_seqlens), short_seqlens, delta_time=0.5
    ) == pytest.approx(fallback_expected, rel=1e-12)

    # Exact parity with VeRL's _estimate_deepseek_v3_flops when indexer is disabled and index_topk=None.
    if importlib.util.find_spec("verl") is not None:
        from verl.utils.flops_counter import _estimate_deepseek_v3_flops

        no_dsa_cfg = SimpleNamespace(
            **{**short_cfg.__dict__, "index_topk": None, "index_n_heads": 0, "index_head_dim": 0}
        )
        assert _estimate_glm5_flops(
            no_dsa_cfg, sum(short_seqlens), short_seqlens, delta_time=0.5
        ) == pytest.approx(
            _estimate_deepseek_v3_flops(no_dsa_cfg, sum(short_seqlens), short_seqlens, 0.5),
            rel=1e-12,
        )

    # (b) Long sequence (S = 17182 > index_topk = 2048) & (c) full 744B GLM-5.3 config shape.
    cfg_744b = _make_glm5_744b_config()
    trainable_N, indexer_N, num_full_idx = _glm5_active_linear_params(cfg_744b)
    active_N = trainable_N + indexer_N
    assert num_full_idx == 21
    assert trainable_N == 41_052_536_832
    assert indexer_N == 196_804_608
    assert active_N == 41_249_341_440
    assert 38e9 < active_N < 45e9

    long_seq = 17_182
    long_got = _estimate_glm5_flops(cfg_744b, long_seq, [long_seq], delta_time=1.0)
    long_expected = _hand_glm5_tflops(
        h=6144,
        v=154_880,
        num_layers=78,
        num_dense=3,
        inter=12_288,
        moe_inter=2048,
        n_routed=256,
        n_shared=1,
        topk_exp=8,
        n_heads=64,
        q_lora=2048,
        kv_lora=512,
        qk_nope=192,
        qk_rope=64,
        v_dim=256,
        num_full_idx=21,
        idx_heads=32,
        idx_dim=128,
        idx_topk=2048,
        seqlens=[long_seq],
        delta_time=1.0,
    )
    assert long_got == pytest.approx(long_expected, rel=1e-12)

    # Sparse topk branch must be strictly smaller than dense S^2 core attention by the exact saved pairs.
    dense_744b_cfg = SimpleNamespace(**{**cfg_744b.__dict__, "index_topk": None})
    dense_long_tflops = _estimate_glm5_flops(dense_744b_cfg, long_seq, [long_seq], delta_time=1.0)
    assert long_got < dense_long_tflops
    saved_pairs = (long_seq * long_seq / 2.0) - (2048.0 * (long_seq - 2048.0 / 2.0))
    expected_saved_tflops = 6.0 * saved_pairs * 64 * (256 + 256) * 78 / 1e12
    assert (dense_long_tflops - long_got) == pytest.approx(expected_saved_tflops, rel=1e-12)

    # Mixed packed batch combining short (S<=K) and long (S>K) sequences.
    mixed_seqlens = [1024, 2048, long_seq]
    mixed_got = _estimate_glm5_flops(cfg_744b, sum(mixed_seqlens), mixed_seqlens, delta_time=2.0)
    mixed_expected = _hand_glm5_tflops(
        h=6144,
        v=154_880,
        num_layers=78,
        num_dense=3,
        inter=12_288,
        moe_inter=2048,
        n_routed=256,
        n_shared=1,
        topk_exp=8,
        n_heads=64,
        q_lora=2048,
        kv_lora=512,
        qk_nope=192,
        qk_rope=64,
        v_dim=256,
        num_full_idx=21,
        idx_heads=32,
        idx_dim=128,
        idx_topk=2048,
        seqlens=mixed_seqlens,
        delta_time=2.0,
    )
    assert mixed_got == pytest.approx(mixed_expected, rel=1e-12)

    # Verify real transformers.GlmMoeDsaConfig produces identical results when available.
    if importlib.util.find_spec("transformers") is not None:
        from transformers import GlmMoeDsaConfig

        hf_744b_cfg = GlmMoeDsaConfig(index_topk_freq=4, index_skip_topk_offset=3)
        assert _glm5_active_linear_params(hf_744b_cfg) == (trainable_N, indexer_N, num_full_idx)
        assert _estimate_glm5_flops(hf_744b_cfg, long_seq, [long_seq], delta_time=1.0) == pytest.approx(
            long_got, rel=1e-12
        )

    tflops_per_tok_2048 = (
        _estimate_glm5_flops(cfg_744b, 2048, [2048], delta_time=1.0) / 2048.0
    )
    tflops_per_tok_17182 = long_got / float(long_seq)
    print(
        f"[GLM-5.3 744B MFU sanity] trainable_N={trainable_N / 1e9:.4f}B, "
        f"indexer_N={indexer_N / 1e9:.4f}B (fwd-only, {num_full_idx} full layers), "
        f"active_N={active_N / 1e9:.4f}B, "
        f"TFLOPs/tok(S=2048)={tflops_per_tok_2048:.6f}, "
        f"TFLOPs/tok(S=17182)={tflops_per_tok_17182:.6f}"
    )


# ---------------------------------------------------------------------------
# Fast FSDP x EP Streaming Checkpoint Loader CPU Unit Tests
# ---------------------------------------------------------------------------


def _build_synthetic_glm5_sharded_checkpoint(
    root: Path,
    *,
    num_layers: int = 2,
    num_experts: int = 64,
    hidden_size: int = 32,
    moe_intermediate: int = 16,
    experts_per_shard: int = 4,
    include_mtp_shard: bool = True,
    fused_experts: bool = False,
) -> tuple[dict[str, torch.Tensor], dict[str, str]]:
    """Create a realistic multi-shard GLM-5.3 safetensors checkpoint on disk."""
    import json
    from safetensors.torch import save_file

    rng = torch.Generator(device="cpu").manual_seed(20260503)
    full_tensors: dict[str, torch.Tensor] = {}
    weight_map: dict[str, str] = {}
    shard_payloads: list[tuple[str, dict[str, torch.Tensor]]] = []

    # Shard 1: dense BF16 + FP32 router + uneven-dim0 dense + persistent FP32 buffers.
    dense_payload: dict[str, torch.Tensor] = {
        "model.embed_tokens.weight": torch.randn((64, hidden_size), generator=rng, dtype=torch.bfloat16),
        "lm_head.weight": torch.randn((64, hidden_size), generator=rng, dtype=torch.bfloat16),
    }
    for layer_idx in range(num_layers):
        dense_payload[f"model.layers.{layer_idx}.self_attn.q_a_proj.weight"] = torch.randn(
            (32, hidden_size), generator=rng, dtype=torch.bfloat16
        )
        # Deliberately uneven dim0=10 so high FSDP ranks (e.g. >= 10 of 32/64) get 0-row tail shards.
        dense_payload[f"model.layers.{layer_idx}.self_attn.indexer.weights_proj.weight"] = torch.randn(
            (10, hidden_size), generator=rng, dtype=torch.float32
        )
        dense_payload[f"model.layers.{layer_idx}.mlp.gate.weight"] = torch.randn(
            (num_experts, hidden_size), generator=rng, dtype=torch.float32
        )
        dense_payload[f"model.layers.{layer_idx}.mlp.gate.e_score_correction_bias"] = torch.randn(
            (num_experts,), generator=rng, dtype=torch.float32
        )
    shard_payloads.append(("dense", dense_payload))
    full_tensors.update(dense_payload)

    # Expert shards grouped by small expert blocks so remote-expert shards have 0 needed keys.
    if fused_experts:
        for layer_idx in range(num_layers):
            prefix = f"model.layers.{layer_idx}.mlp.experts"
            gu = torch.randn(
                (num_experts, 2 * moe_intermediate, hidden_size), generator=rng, dtype=torch.bfloat16
            )
            dn = torch.randn(
                (num_experts, hidden_size, moe_intermediate), generator=rng, dtype=torch.bfloat16
            )
            shard_payloads.append((f"fused_l{layer_idx}", {f"{prefix}.gate_up_proj": gu, f"{prefix}.down_proj": dn}))
            full_tensors[f"{prefix}.gate_up_proj"] = gu
            full_tensors[f"{prefix}.down_proj"] = dn
    else:
        for e_start in range(0, num_experts, experts_per_shard):
            e_end = min(num_experts, e_start + experts_per_shard)
            payload: dict[str, torch.Tensor] = {}
            for layer_idx in range(num_layers):
                prefix = f"model.layers.{layer_idx}.mlp.experts"
                for e in range(e_start, e_end):
                    g = torch.randn((moe_intermediate, hidden_size), generator=rng, dtype=torch.bfloat16)
                    u = torch.randn((moe_intermediate, hidden_size), generator=rng, dtype=torch.bfloat16)
                    d = torch.randn((hidden_size, moe_intermediate), generator=rng, dtype=torch.bfloat16)
                    payload[f"{prefix}.{e}.gate_proj.weight"] = g
                    payload[f"{prefix}.{e}.up_proj.weight"] = u
                    payload[f"{prefix}.{e}.down_proj.weight"] = d
            shard_payloads.append((f"exp_{e_start}_{e_end}", payload))
            full_tensors.update(payload)

    if include_mtp_shard:
        # Unbuilt MTP layer (model.layers.{num_layers}.*): shard must never be opened!
        mtp_payload: dict[str, torch.Tensor] = {}
        mtp_prefix = f"model.layers.{num_layers}.mlp.experts"
        for e in range(min(4, num_experts)):
            mtp_payload[f"{mtp_prefix}.{e}.gate_proj.weight"] = torch.randn(
                (moe_intermediate, hidden_size), generator=rng, dtype=torch.bfloat16
            )
            mtp_payload[f"{mtp_prefix}.{e}.up_proj.weight"] = torch.randn(
                (moe_intermediate, hidden_size), generator=rng, dtype=torch.bfloat16
            )
            mtp_payload[f"{mtp_prefix}.{e}.down_proj.weight"] = torch.randn(
                (hidden_size, moe_intermediate), generator=rng, dtype=torch.bfloat16
            )
        shard_payloads.append(("mtp_unbuilt", mtp_payload))

    total_shards = len(shard_payloads)
    for idx, (_tag, payload) in enumerate(shard_payloads, start=1):
        fname = f"model-{idx:05d}-of-{total_shards:05d}.safetensors"
        save_file(payload, str(root / fname), metadata={"format": "pt"})
        for key in payload:
            weight_map[key] = fname

    index_path = root / "model.safetensors.index.json"
    index_path.write_text(
        json.dumps({"metadata": {"total_size": 0}, "weight_map": weight_map}, indent=2),
        encoding="utf-8",
    )
    return full_tensors, weight_map


def _build_synthetic_glm5_dtensor_model(
    *,
    num_layers: int,
    num_experts: int,
    hidden_size: int,
    moe_intermediate: int,
    dense_mesh: Any,
    dense_placements: tuple[Any, ...],
    expert_mesh: Any,
    expert_placements: tuple[Any, ...],
    ep_in_expert_mesh: bool = False,
    ep_size: int = 8,
    param_dtype: torch.dtype = torch.float32,
) -> nn.Module:
    """Build a meta-initialized synthetic GLM-5.3 module with real PyTorch ``DTensor`` parameters."""
    from torch.distributed.tensor import distribute_tensor
    from veomni.models.transformers.glm_moe_dsa.checkpoint_tensor_converter import (
        create_glm_moe_dsa_checkpoint_tensor_converter,
    )
    from veomni.models.transformers.glm_moe_dsa.parallel_plan import get_parallel_plan

    class _FakeGlm5Model(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.config = SimpleNamespace(
                n_routed_experts=num_experts,
                tie_word_embeddings=False,
            )
            self.model = nn.Module()
            self.model.embed_tokens = nn.Module()
            self.model.embed_tokens.weight = nn.Parameter(
                distribute_tensor(
                    torch.empty((64, hidden_size), device="meta", dtype=param_dtype),
                    dense_mesh,
                    dense_placements,
                    src_data_rank=None,
                ),
                requires_grad=False,
            )
            self.model.rotary_emb = nn.Module()
            self.model.rotary_emb.register_buffer(
                "inv_freq", torch.linspace(0.1, 1.0, 8, dtype=torch.float32), persistent=False
            )
            layers = nn.ModuleList()
            expert_dim0 = num_experts if ep_in_expert_mesh else (num_experts // ep_size)
            for _ in range(num_layers):
                layer = nn.Module()
                layer.self_attn = nn.Module()
                layer.self_attn.q_a_proj = nn.Module()
                layer.self_attn.q_a_proj.weight = nn.Parameter(
                    distribute_tensor(
                        torch.empty((32, hidden_size), device="meta", dtype=param_dtype),
                        dense_mesh,
                        dense_placements,
                        src_data_rank=None,
                    ),
                    requires_grad=False,
                )
                layer.self_attn.indexer = nn.Module()
                layer.self_attn.indexer.weights_proj = nn.Module()
                layer.self_attn.indexer.weights_proj.weight = nn.Parameter(
                    distribute_tensor(
                        torch.empty((10, hidden_size), device="meta", dtype=torch.float32),
                        dense_mesh,
                        dense_placements,
                        src_data_rank=None,
                    ),
                    requires_grad=False,
                )
                layer.mlp = nn.Module()
                layer.mlp.gate = nn.Module()
                layer.mlp.gate.weight = nn.Parameter(
                    distribute_tensor(
                        torch.empty((num_experts, hidden_size), device="meta", dtype=torch.float32),
                        dense_mesh,
                        dense_placements,
                        src_data_rank=None,
                    ),
                    requires_grad=False,
                )
                layer.mlp.gate.register_buffer(
                    "e_score_correction_bias",
                    torch.zeros((num_experts,), dtype=torch.float32),
                )
                layer.mlp.experts = nn.Module()
                layer.mlp.experts.gate_up_proj = nn.Parameter(
                    distribute_tensor(
                        torch.empty(
                            (expert_dim0, 2 * moe_intermediate, hidden_size),
                            device="meta",
                            dtype=param_dtype,
                        ),
                        expert_mesh,
                        expert_placements,
                        src_data_rank=None,
                    ),
                    requires_grad=False,
                )
                layer.mlp.experts.down_proj = nn.Parameter(
                    distribute_tensor(
                        torch.empty(
                            (expert_dim0, hidden_size, moe_intermediate),
                            device="meta",
                            dtype=param_dtype,
                        ),
                        expert_mesh,
                        expert_placements,
                        src_data_rank=None,
                    ),
                    requires_grad=False,
                )
                layers.append(layer)
            self.model.layers = layers
            self.lm_head = nn.Module()
            self.lm_head.weight = nn.Parameter(
                distribute_tensor(
                    torch.empty((64, hidden_size), device="meta", dtype=param_dtype),
                    dense_mesh,
                    dense_placements,
                    src_data_rank=None,
                ),
                requires_grad=False,
            )

        _create_checkpoint_tensor_converter = staticmethod(
            create_glm_moe_dsa_checkpoint_tensor_converter
        )

        @staticmethod
        def get_parallel_plan():
            return get_parallel_plan()

    return _FakeGlm5Model()


def _clear_dtensor_caches() -> None:
    """Clear PyTorch C++/Python DTensor sharding caches when simulating multiple ranks in one process."""
    from torch.distributed.tensor import DTensor

    clear_cpp = getattr(torch._C, "_clear_DTensor_sharding_propagator_cache", None)
    if callable(clear_cpp):
        clear_cpp()
    sp = DTensor._op_dispatcher.sharding_propagator
    for attr in ("propagate_op_sharding", "_propagate_tensor_meta_cached"):
        fn = getattr(sp, attr, None)
        if fn is not None and hasattr(fn, "cache_clear"):
            fn.cache_clear()


class _SafeOpenTracker:
    """Thread-safe wrapper around ``safetensors.safe_open`` recording opens, key reads, and bytes."""

    def __init__(self, orig_safe_open: Any) -> None:
        import threading

        self._orig = orig_safe_open
        self._lock = threading.Lock()
        self.opened_files: list[str] = []
        self.tensor_reads: list[str] = []
        self.slice_reads: list[str] = []
        self.expert_reads: int = 0
        self.expert_bytes: int = 0
        self.total_bytes: int = 0

    def __call__(self, filename: str, *args: Any, **kwargs: Any) -> Any:
        tracker = self
        orig_cm = self._orig(filename, *args, **kwargs)

        class _TrackedSlice:
            def __init__(self, key: str, inner: Any) -> None:
                self._key = key
                self._inner = inner

            def get_shape(self) -> list[int]:
                return self._inner.get_shape()

            def get_dtype(self) -> str:
                return self._inner.get_dtype()

            def __getitem__(self, item: Any) -> torch.Tensor:
                t = self._inner[item]
                nbytes = t.numel() * t.element_size()
                with tracker._lock:
                    tracker.slice_reads.append(self._key)
                    tracker.total_bytes += nbytes
                    if ".mlp.experts." in self._key:
                        tracker.expert_reads += 1
                        tracker.expert_bytes += nbytes
                return t

        class _TrackedFile:
            def __init__(self, inner: Any) -> None:
                self._inner = inner

            def keys(self) -> list[str]:
                return list(self._inner.keys())

            def get_tensor(self, key: str) -> torch.Tensor:
                t = self._inner.get_tensor(key)
                nbytes = t.numel() * t.element_size()
                with tracker._lock:
                    tracker.tensor_reads.append(key)
                    tracker.total_bytes += nbytes
                    if ".mlp.experts." in key:
                        tracker.expert_reads += 1
                        tracker.expert_bytes += nbytes
                return t

            def get_slice(self, key: str) -> _TrackedSlice:
                return _TrackedSlice(key, self._inner.get_slice(key))

        class _TrackedContext:
            def __enter__(self) -> _TrackedFile:
                with tracker._lock:
                    tracker.opened_files.append(os.path.basename(filename))
                return _TrackedFile(orig_cm.__enter__())

            def __exit__(self, exc_type: Any, exc: Any, tb: Any) -> Any:
                return orig_cm.__exit__(exc_type, exc, tb)

        return _TrackedContext()


@pytest.mark.trainer
@pytest.mark.contract
def test_glm5_fast_stream_load_shard0_and_shard1_bit_exact_and_io_reduction_cpu(
    tmp_path: Path,
) -> None:
    """Verify bit-exact parity, 4x/8x expert I/O reduction, shard skipping, and 0 CPU empty_cache."""
    pytest.importorskip("veomni")
    pytest.importorskip("safetensors")

    from functools import partial
    import torch.distributed as dist
    from torch.distributed.device_mesh import init_device_mesh
    from torch.distributed.tensor import DTensor, Shard, distribute_tensor
    from torch.testing._internal.distributed.fake_pg import FakeStore
    from veomni.distributed.parallel_state import (
        _init_parallel_state,
        clear_parallel_state,
    )
    from veomni.models.checkpoint import weights as veomni_weights
    from invariant_kernel.integrations.veomni.fast_stream_load import (
        load_model_weights_ep_sharded_fast,
    )

    ref_loader = getattr(
        veomni_weights.load_model_weights_ep_sharded,
        "_original_load_model_weights_ep_sharded",
        veomni_weights.load_model_weights_ep_sharded,
    )
    dt_local_split = partial(distribute_tensor, src_data_rank=None)

    num_layers = 2
    num_experts = 64
    hidden_size = 32
    moe_intermediate = 16
    full_tensors, weight_map = _build_synthetic_glm5_sharded_checkpoint(
        tmp_path,
        num_layers=num_layers,
        num_experts=num_experts,
        hidden_size=hidden_size,
        moe_intermediate=moe_intermediate,
        experts_per_shard=4,
        include_mtp_shard=True,
    )
    mtp_shards = {
        fname for key, fname in weight_map.items() if key.startswith(f"model.layers.{num_layers}.")
    }
    assert len(mtp_shards) == 1

    def _run_compare(
        *,
        ep_size: int,
        ep_fsdp_size: int,
        ranks_to_check: list[int],
        expert_shard_dim: int,
    ) -> tuple[int, int, int, int]:
        world_size = ep_size * ep_fsdp_size
        orig_safe_open = veomni_weights.safe_open
        orig_empty_cache = veomni_weights.empty_cache
        last_ref_reads = last_fast_reads = last_ref_bytes = last_fast_bytes = 0

        for rank in ranks_to_check:
            store = FakeStore()
            dist.init_process_group("fake", rank=rank, world_size=world_size, store=store)
            try:
                clear_parallel_state()
                ps = _init_parallel_state(
                    dp_size=world_size,
                    dp_replicate_size=1,
                    dp_shard_size=world_size,
                    extra_parallel_sizes=(ep_size,),
                    extra_parallel_names=("ep",),
                    extra_parallel_placement_innermost=(False,),
                    dp_mode="fsdp2",
                    device_type="cpu",
                )
                ep_fsdp_mesh = ps.extra_parallel_fsdp_device_mesh["ep"]["ep_fsdp"]

                ref_model = _build_synthetic_glm5_dtensor_model(
                    num_layers=num_layers,
                    num_experts=num_experts,
                    hidden_size=hidden_size,
                    moe_intermediate=moe_intermediate,
                    dense_mesh=ps.fsdp_mesh,
                    dense_placements=(Shard(0),),
                    expert_mesh=ep_fsdp_mesh,
                    expert_placements=(Shard(expert_shard_dim),),
                    ep_size=ep_size,
                    param_dtype=torch.float32,
                )
                fast_model = _build_synthetic_glm5_dtensor_model(
                    num_layers=num_layers,
                    num_experts=num_experts,
                    hidden_size=hidden_size,
                    moe_intermediate=moe_intermediate,
                    dense_mesh=ps.fsdp_mesh,
                    dense_placements=(Shard(0),),
                    expert_mesh=ep_fsdp_mesh,
                    expert_placements=(Shard(expert_shard_dim),),
                    ep_size=ep_size,
                    param_dtype=torch.float32,
                )

                ref_tracker = _SafeOpenTracker(orig_safe_open)
                fast_tracker = _SafeOpenTracker(orig_safe_open)
                ref_empty_calls = [0]
                fast_empty_calls = [0]
                try:
                    veomni_weights.safe_open = ref_tracker
                    veomni_weights.empty_cache = lambda: ref_empty_calls.__setitem__(
                        0, ref_empty_calls[0] + 1
                    )
                    ref_loader(
                        ref_model,
                        str(tmp_path),
                        init_device="cpu",
                        dtensor_factory=dt_local_split,
                    )

                    veomni_weights.safe_open = fast_tracker
                    veomni_weights.empty_cache = lambda: fast_empty_calls.__setitem__(
                        0, fast_empty_calls[0] + 1
                    )
                    load_model_weights_ep_sharded_fast(
                        fast_model,
                        str(tmp_path),
                        init_device="cpu",
                        dtensor_factory=dt_local_split,
                    )
                finally:
                    veomni_weights.safe_open = orig_safe_open
                    veomni_weights.empty_cache = orig_empty_cache

                # 1. Exact bit-for-bit equality across ALL parameters and buffers (incl. BF16 -> FP32).
                ref_params = dict(ref_model.named_parameters())
                fast_params = dict(fast_model.named_parameters())
                assert set(ref_params) == set(fast_params)
                for pname in sorted(ref_params):
                    rp = ref_params[pname].data
                    fp = fast_params[pname].data
                    assert isinstance(rp, DTensor) and isinstance(fp, DTensor)
                    assert rp.dtype is fp.dtype
                    assert tuple(rp.to_local().shape) == tuple(fp.to_local().shape)
                    assert torch.equal(rp.to_local(), fp.to_local()), (
                        f"Bit mismatch on {pname} (ep={ep_size}, ep_fsdp={ep_fsdp_size}, "
                        f"shard_dim={expert_shard_dim}, rank={rank})"
                    )

                ref_bufs = dict(ref_model.named_buffers())
                fast_bufs = dict(fast_model.named_buffers())
                assert set(ref_bufs) == set(fast_bufs)
                for bname in sorted(ref_bufs):
                    assert torch.equal(ref_bufs[bname], fast_bufs[bname]), f"Buffer mismatch on {bname}"

                # 2. Verify zero CPU empty_cache() calls vs per-shard empty_cache() in reference.
                assert ref_empty_calls[0] == len(set(weight_map.values()))
                assert fast_empty_calls[0] == 0

                # 3. Verify unbuilt MTP shard is NEVER opened by fast loader.
                assert mtp_shards.isdisjoint(set(fast_tracker.opened_files))
                assert len(fast_tracker.opened_files) < len(ref_tracker.opened_files)

                # 4. Verify exact ep_fsdp_size x reduction in expert reads/bytes.
                assert fast_tracker.expert_bytes * ep_fsdp_size == ref_tracker.expert_bytes
                if expert_shard_dim == 0:
                    assert fast_tracker.expert_reads * ep_fsdp_size == ref_tracker.expert_reads
                    # With 4 experts/shard and 8 experts/EP rank:
                    # ep_fsdp=4 reads 2 experts (1 shard); ep_fsdp=8 reads 1 expert (1 shard)
                    # plus 1 dense shard => 2 shards opened out of 18!
                    assert len(fast_tracker.opened_files) == 2

                last_ref_reads = ref_tracker.expert_reads
                last_fast_reads = fast_tracker.expert_reads
                last_ref_bytes = ref_tracker.expert_bytes
                last_fast_bytes = fast_tracker.expert_bytes
            finally:
                clear_parallel_state()
                _clear_dtensor_caches()
                dist.destroy_process_group()

        return last_ref_reads, last_fast_reads, last_ref_bytes, last_fast_bytes

    # (a) ep_size=8, ep_fsdp_size=4 (32 ranks) Shard(0) — check representative ranks across all quadrants
    #     including uneven-dense empty-tail ranks (rank >= 10).
    ref_r4, fast_r4, ref_b4, fast_b4 = _run_compare(
        ep_size=8, ep_fsdp_size=4, ranks_to_check=[0, 5, 11, 19, 31], expert_shard_dim=0
    )
    assert ref_r4 == 4 * fast_r4 and ref_b4 == 4 * fast_b4

    # (b) ep_size=8, ep_fsdp_size=8 (64 ranks) Shard(0) — exact 8x reduction!
    ref_r8, fast_r8, ref_b8, fast_b8 = _run_compare(
        ep_size=8, ep_fsdp_size=8, ranks_to_check=[0, 9, 27, 42, 63], expert_shard_dim=0
    )
    assert ref_r8 == 8 * fast_r8 and ref_b8 == 8 * fast_b8

    # (c) ep_size=8, ep_fsdp_size=4 & 8 Shard(1) (live VeOmni GLM-5.3 default!) — exact 4x/8x byte reduction!
    _, _, ref_s1_b4, fast_s1_b4 = _run_compare(
        ep_size=8, ep_fsdp_size=4, ranks_to_check=[0, 8, 16, 24, 31], expert_shard_dim=1
    )
    assert ref_s1_b4 == 4 * fast_s1_b4

    _, _, ref_s1_b8, fast_s1_b8 = _run_compare(
        ep_size=8, ep_fsdp_size=8, ranks_to_check=[0, 15, 32, 47, 63], expert_shard_dim=1
    )
    assert ref_s1_b8 == 8 * fast_s1_b8

    # (d) Odd ep_fsdp_size=3 with Shard(1) where middle rank straddles gate_proj/up_proj boundary!
    odd_dir = tmp_path / "odd_shard1"
    odd_dir.mkdir()
    _build_synthetic_glm5_sharded_checkpoint(
        odd_dir, num_layers=1, num_experts=12, hidden_size=18, moe_intermediate=9, experts_per_shard=3
    )
    for rank in (0, 2, 3, 5):  # covers all 3 ep_fsdp ranks across both EP ranks
        store = FakeStore()
        dist.init_process_group("fake", rank=rank, world_size=6, store=store)
        try:
            clear_parallel_state()
            ps = _init_parallel_state(
                dp_size=6, dp_replicate_size=1, dp_shard_size=6,
                extra_parallel_sizes=(2,), extra_parallel_names=("ep",),
                extra_parallel_placement_innermost=(False,), dp_mode="fsdp2", device_type="cpu",
            )
            ep_fsdp_mesh = ps.extra_parallel_fsdp_device_mesh["ep"]["ep_fsdp"]
            ref_m = _build_synthetic_glm5_dtensor_model(
                num_layers=1, num_experts=12, hidden_size=18, moe_intermediate=9,
                dense_mesh=ps.fsdp_mesh, dense_placements=(Shard(0),),
                expert_mesh=ep_fsdp_mesh, expert_placements=(Shard(1),), ep_size=2,
            )
            fast_m = _build_synthetic_glm5_dtensor_model(
                num_layers=1, num_experts=12, hidden_size=18, moe_intermediate=9,
                dense_mesh=ps.fsdp_mesh, dense_placements=(Shard(0),),
                expert_mesh=ep_fsdp_mesh, expert_placements=(Shard(1),), ep_size=2,
            )
            ref_loader(ref_m, str(odd_dir), init_device="cpu", dtensor_factory=dt_local_split)
            load_model_weights_ep_sharded_fast(
                fast_m, str(odd_dir), init_device="cpu", dtensor_factory=dt_local_split
            )
            for pname, rp in ref_m.named_parameters():
                fp = dict(fast_m.named_parameters())[pname]
                assert torch.equal(rp.data.to_local(), fp.data.to_local()), f"Odd Shard(1) mismatch {pname} rank={rank}"
        finally:
            clear_parallel_state()
            _clear_dtensor_caches()
            dist.destroy_process_group()

    # (e) 2D DTensor with BOTH mesh orderings ('ep_fsdp', 'ep') AND ('ep', 'ep_fsdp') and (Shard(0), Shard(0)).
    # Build ground-truth full fused expert tensors from full_tensors for exact reference comparison.
    full_fused_experts: dict[str, torch.Tensor] = {}
    for l_idx in range(num_layers):
        pref = f"model.layers.{l_idx}.mlp.experts"
        gu = torch.stack(
            [
                torch.cat(
                    [full_tensors[f"{pref}.{e}.gate_proj.weight"], full_tensors[f"{pref}.{e}.up_proj.weight"]],
                    dim=0,
                )
                for e in range(num_experts)
            ],
            dim=0,
        ).to(torch.float32)
        dn = torch.stack(
            [full_tensors[f"{pref}.{e}.down_proj.weight"] for e in range(num_experts)], dim=0
        ).to(torch.float32)
        full_fused_experts[f"{pref}.gate_up_proj"] = gu
        full_fused_experts[f"{pref}.down_proj"] = dn

    for mesh_shape, mesh_names in (((4, 8), ("ep_fsdp", "ep")), ((8, 4), ("ep", "ep_fsdp"))):
        for rank in (0, 11, 29):
            store = FakeStore()
            dist.init_process_group("fake", rank=rank, world_size=32, store=store)
            orig_safe_open = veomni_weights.safe_open
            try:
                clear_parallel_state()
                ps = _init_parallel_state(
                    dp_size=32, dp_replicate_size=1, dp_shard_size=32,
                    extra_parallel_sizes=(8,), extra_parallel_names=("ep",),
                    extra_parallel_placement_innermost=(False,), dp_mode="fsdp2", device_type="cpu",
                )
                mesh_2d = init_device_mesh("cpu", mesh_shape, mesh_dim_names=mesh_names)
                m_2d = _build_synthetic_glm5_dtensor_model(
                    num_layers=num_layers, num_experts=num_experts,
                    hidden_size=hidden_size, moe_intermediate=moe_intermediate,
                    dense_mesh=ps.fsdp_mesh, dense_placements=(Shard(0),),
                    expert_mesh=mesh_2d, expert_placements=(Shard(0), Shard(0)),
                    ep_in_expert_mesh=True, ep_size=8,
                )
                tracker = _SafeOpenTracker(orig_safe_open)
                veomni_weights.safe_open = tracker
                try:
                    load_model_weights_ep_sharded_fast(
                        m_2d, str(tmp_path), init_device="cpu", dtensor_factory=dt_local_split
                    )
                finally:
                    veomni_weights.safe_open = orig_safe_open

                for ename, full_t in full_fused_experts.items():
                    expected = distribute_tensor(
                        full_t, mesh_2d, (Shard(0), Shard(0)), src_data_rank=None
                    ).to_local()
                    actual = dict(m_2d.named_parameters())[ename].data.to_local()
                    assert torch.equal(actual, expected), (
                        f"2D mesh {mesh_names} mismatch on {ename} rank={rank}"
                    )
                # 2 experts/rank * 3 projs * 2 layers = 12 expert tensor reads (vs 48 EP-only = 4x fewer!)
                assert tracker.expert_reads == 12
                assert mtp_shards.isdisjoint(set(tracker.opened_files))
            finally:
                clear_parallel_state()
                _clear_dtensor_caches()
                dist.destroy_process_group()


@pytest.mark.trainer
@pytest.mark.contract
def test_glm5_fast_stream_load_fallbacks_hsdp_fused_determinism_and_installer_cpu(
    tmp_path: Path,
) -> None:
    """Verify non-divisible fallback, ep_fsdp=1, HSDP, fused checkpoint, prefetch determinism & installer."""
    pytest.importorskip("veomni")
    pytest.importorskip("safetensors")

    from functools import partial
    import torch.distributed as dist
    from torch.distributed.tensor import Replicate, Shard, distribute_tensor
    from torch.testing._internal.distributed.fake_pg import FakeStore
    from veomni import models as veomni_models
    from veomni.distributed import torch_parallelize as veomni_tp
    from veomni.distributed.parallel_state import (
        _init_parallel_state,
        clear_parallel_state,
    )
    from veomni.models import checkpoint as veomni_ckpt
    from veomni.models.checkpoint import weights as veomni_weights
    from invariant_kernel.integrations.veomni.fast_stream_load import (
        install_veomni_fast_ep_stream_load,
        load_model_weights_ep_sharded_fast,
    )

    ref_loader = getattr(
        veomni_weights.load_model_weights_ep_sharded,
        "_original_load_model_weights_ep_sharded",
        veomni_weights.load_model_weights_ep_sharded,
    )
    dt_local_split = partial(distribute_tensor, src_data_rank=None)

    # 1. Safe fallback when num_ep_local % ep_fsdp_size != 0 (num_experts=12, ep=2 => num_ep_local=6, ep_fsdp=4).
    nondiv_dir = tmp_path / "nondiv"
    nondiv_dir.mkdir()
    _build_synthetic_glm5_sharded_checkpoint(
        nondiv_dir, num_layers=1, num_experts=12, hidden_size=16, moe_intermediate=8, experts_per_shard=3
    )
    for rank in (0, 2, 4, 6):  # all 4 ep_fsdp ranks for ep_rank=0 (rank 6 has 0 experts!)
        store = FakeStore()
        dist.init_process_group("fake", rank=rank, world_size=8, store=store)
        try:
            clear_parallel_state()
            ps = _init_parallel_state(
                dp_size=8, dp_replicate_size=1, dp_shard_size=8,
                extra_parallel_sizes=(2,), extra_parallel_names=("ep",),
                extra_parallel_placement_innermost=(False,), dp_mode="fsdp2", device_type="cpu",
            )
            ep_fsdp_mesh = ps.extra_parallel_fsdp_device_mesh["ep"]["ep_fsdp"]
            ref_m = _build_synthetic_glm5_dtensor_model(
                num_layers=1, num_experts=12, hidden_size=16, moe_intermediate=8,
                dense_mesh=ps.fsdp_mesh, dense_placements=(Shard(0),),
                expert_mesh=ep_fsdp_mesh, expert_placements=(Shard(0),), ep_size=2,
            )
            fast_m = _build_synthetic_glm5_dtensor_model(
                num_layers=1, num_experts=12, hidden_size=16, moe_intermediate=8,
                dense_mesh=ps.fsdp_mesh, dense_placements=(Shard(0),),
                expert_mesh=ep_fsdp_mesh, expert_placements=(Shard(0),), ep_size=2,
            )
            ref_loader(ref_m, str(nondiv_dir), init_device="cpu", dtensor_factory=dt_local_split)
            load_model_weights_ep_sharded_fast(
                fast_m, str(nondiv_dir), init_device="cpu", dtensor_factory=dt_local_split
            )
            for pname, rp in ref_m.named_parameters():
                fp = dict(fast_m.named_parameters())[pname]
                assert torch.equal(rp.data.to_local(), fp.data.to_local()), f"Fallback mismatch {pname} rank={rank}"
        finally:
            clear_parallel_state()
            _clear_dtensor_caches()
            dist.destroy_process_group()

    # 2. Safe ep_fsdp_size == 1 (ep=4, world=4) + multi-run prefetch determinism.
    ep1_dir = tmp_path / "ep_fsdp_1"
    ep1_dir.mkdir()
    _build_synthetic_glm5_sharded_checkpoint(
        ep1_dir, num_layers=2, num_experts=16, hidden_size=16, moe_intermediate=8, experts_per_shard=2
    )
    store = FakeStore()
    dist.init_process_group("fake", rank=2, world_size=4, store=store)
    try:
        clear_parallel_state()
        ps = _init_parallel_state(
            dp_size=4, dp_replicate_size=1, dp_shard_size=4,
            extra_parallel_sizes=(4,), extra_parallel_names=("ep",),
            extra_parallel_placement_innermost=(False,), dp_mode="fsdp2", device_type="cpu",
        )
        ep_fsdp_mesh = ps.extra_parallel_fsdp_device_mesh["ep"]["ep_fsdp"]
        ref_m = _build_synthetic_glm5_dtensor_model(
            num_layers=2, num_experts=16, hidden_size=16, moe_intermediate=8,
            dense_mesh=ps.fsdp_mesh, dense_placements=(Shard(0),),
            expert_mesh=ep_fsdp_mesh, expert_placements=(Shard(0),), ep_size=4,
        )
        ref_loader(ref_m, str(ep1_dir), init_device="cpu", dtensor_factory=dt_local_split)
        for _run in range(3):
            fast_m = _build_synthetic_glm5_dtensor_model(
                num_layers=2, num_experts=16, hidden_size=16, moe_intermediate=8,
                dense_mesh=ps.fsdp_mesh, dense_placements=(Shard(0),),
                expert_mesh=ep_fsdp_mesh, expert_placements=(Shard(0),), ep_size=4,
            )
            load_model_weights_ep_sharded_fast(
                fast_m, str(ep1_dir), init_device="cpu", dtensor_factory=dt_local_split
            )
            for pname, rp in ref_m.named_parameters():
                fp = dict(fast_m.named_parameters())[pname]
                assert torch.equal(rp.data.to_local(), fp.data.to_local())
    finally:
        clear_parallel_state()
        _clear_dtensor_caches()
        dist.destroy_process_group()

    # 3. HSDP (dp_replicate=2, dp_shard=8, ep=2 => ep_replicate=2, ep_fsdp=4) for Shard(0) & Shard(1),
    #    plus already-fused 3D expert checkpoint!
    fused_dir = tmp_path / "fused_ckp"
    fused_dir.mkdir()
    _build_synthetic_glm5_sharded_checkpoint(
        fused_dir, num_layers=1, num_experts=16, hidden_size=16, moe_intermediate=8, fused_experts=True
    )
    for ckp_dir in (ep1_dir, fused_dir):
        n_layers = 2 if ckp_dir is ep1_dir else 1
        for shard_dim in (0, 1):
            store = FakeStore()
            dist.init_process_group("fake", rank=13, world_size=16, store=store)
            try:
                clear_parallel_state()
                ps = _init_parallel_state(
                    dp_size=16, dp_replicate_size=2, dp_shard_size=8,
                    extra_parallel_sizes=(2,), extra_parallel_names=("ep",),
                    extra_parallel_placement_innermost=(False,), dp_mode="fsdp2", device_type="cpu",
                )
                ep_fsdp_mesh = ps.extra_parallel_fsdp_device_mesh["ep"]["ep_replicate", "ep_fsdp"]
                ref_m = _build_synthetic_glm5_dtensor_model(
                    num_layers=n_layers, num_experts=16, hidden_size=16, moe_intermediate=8,
                    dense_mesh=ps.fsdp_mesh, dense_placements=(Replicate(), Shard(0)),
                    expert_mesh=ep_fsdp_mesh, expert_placements=(Replicate(), Shard(shard_dim)), ep_size=2,
                )
                fast_m = _build_synthetic_glm5_dtensor_model(
                    num_layers=n_layers, num_experts=16, hidden_size=16, moe_intermediate=8,
                    dense_mesh=ps.fsdp_mesh, dense_placements=(Replicate(), Shard(0)),
                    expert_mesh=ep_fsdp_mesh, expert_placements=(Replicate(), Shard(shard_dim)), ep_size=2,
                )
                ref_loader(ref_m, str(ckp_dir), init_device="cpu", dtensor_factory=dt_local_split)
                load_model_weights_ep_sharded_fast(
                    fast_m, str(ckp_dir), init_device="cpu", dtensor_factory=dt_local_split
                )
                for pname, rp in ref_m.named_parameters():
                    fp = dict(fast_m.named_parameters())[pname]
                    assert torch.equal(rp.data.to_local(), fp.data.to_local())
            finally:
                clear_parallel_state()
                _clear_dtensor_caches()
                dist.destroy_process_group()

    # 4. Idempotent installer updates all four VeOmni module bindings cleanly.
    saved = {
        mod: mod.load_model_weights_ep_sharded
        for mod in (veomni_weights, veomni_ckpt, veomni_models, veomni_tp)
    }
    try:
        for mod in saved:
            mod.load_model_weights_ep_sharded = ref_loader
        assert install_veomni_fast_ep_stream_load() is True
        for mod in saved:
            assert mod.load_model_weights_ep_sharded is load_model_weights_ep_sharded_fast
        assert install_veomni_fast_ep_stream_load() is False
    finally:
        for mod, orig_fn in saved.items():
            mod.load_model_weights_ep_sharded = orig_fn


# ---------------------------------------------------------------------------
# Wave-A Cleanup, 3D EP Refit, HBM Reclamation & Live-Run Perf Unit Tests
# ---------------------------------------------------------------------------


def _glm5_colocated_ep_gloo_worker(rank: int, world_size: int, port: int) -> None:
    import torch.distributed as dist
    from invariant_kernel.integrations.veomni._common import (
        ColocatedRolloutEpConfig,
        resolve_colocated_rollout_ep_config,
    )
    from invariant_kernel.integrations.veomni.compat import install_veomni_verl_compat
    from invariant_kernel.integrations.veomni.glm5 import _patch_verl_glm5_veomni_engine

    install_veomni_verl_compat()
    from verl.workers.engine.veomni import transformer_impl as veomni_ti
    from verl.workers.engine.veomni import utils as veomni_utils

    dist.init_process_group(
        "gloo",
        init_method=f"tcp://127.0.0.1:{port}",
        rank=rank,
        world_size=world_size,
    )
    orig_export = veomni_ti.VeOmniEngine.get_per_tensor_param
    orig_build = veomni_ti.VeOmniEngine._build_model_optimizer
    orig_get_ps = veomni_ti.parallel_state.get_parallel_state
    orig_dev = veomni_ti.get_device_id
    orig_handler = veomni_utils.get_moe_param_handler
    orig_conv = veomni_ti.get_checkpoint_tensor_converter
    orig_convert_keys = veomni_ti.convert_weight_keys
    try:
        # Build 2-rank EP=2 GLM-5 module with FP32 master expert weights (testing BF16 cast BEFORE bucket check!).
        e_local = 4
        gate_up = torch.full((e_local, 8, 6), float(rank + 1), dtype=torch.float32)
        down = torch.full((e_local, 6, 4), float(rank + 11), dtype=torch.float32)
        router_w = torch.full((8, 6), 0.25, dtype=torch.float32)
        router_bias = torch.full((8,), 0.5, dtype=torch.float32)
        idx_w = torch.full((4, 6), 0.125, dtype=torch.float32)

        class _FakeGlm5Mod(nn.Module):
            def __init__(self) -> None:
                super().__init__()
                self.config = SimpleNamespace(model_type="glm_moe_dsa")
                self._glm5_veomni_invariant_installed = True

            def state_dict(self, *args, **kwargs):
                return {
                    "model.layers.3.mlp.experts.gate_up_proj": gate_up,
                    "model.layers.3.mlp.experts.down_proj": down,
                    "model.layers.3.mlp.gate.weight": router_w,
                    "model.layers.3.mlp.gate.e_score_correction_bias": router_bias,
                    "model.layers.0.self_attn.indexer.weights_proj.weight": idx_w,
                }

        mod = _FakeGlm5Mod()

        # Verify resolve_colocated_rollout_ep_config accepts glm_moe_dsa.
        fake_worker = SimpleNamespace(
            config={
                "rollout": {
                    "name": "vllm",
                    "tensor_model_parallel_size": world_size,
                    "expert_parallel_size": world_size,
                    "data_parallel_size": 1,
                    "pipeline_model_parallel_size": 1,
                    "checkpoint_engine": {
                        "backend": "naive",
                        "update_weights_bucket_megabytes": 2048,
                    },
                },
                "model": {"lora_rank": 0},
            },
            rollout=SimpleNamespace(rollout_rank=rank, use_shm=True),
            actor=SimpleNamespace(engine=SimpleNamespace(module=mod, _is_lora=False)),
        )
        plan = resolve_colocated_rollout_ep_config(fake_worker)
        assert plan is not None
        assert plan.rollout_ep_size == world_size
        assert plan.rollout_ep_rank == rank

        veomni_ti.parallel_state.get_parallel_state = lambda: SimpleNamespace(
            ep_enabled=True,
            ep_size=world_size,
            ep_rank=rank,
            ep_group=dist.group.WORLD,
        )
        veomni_ti.get_device_id = lambda: torch.device("cpu")
        veomni_ti.get_checkpoint_tensor_converter = lambda _m: None
        veomni_ti.convert_weight_keys = lambda sd, _m: sd
        veomni_utils.get_moe_param_handler = lambda _mt, _ep: (
            lambda name, t, expert_id_base=0: [
                (f"{name}.e{expert_id_base + i}", t[i]) for i in range(t.size(0))
            ]
        )

        veomni_ti.VeOmniEngine.get_per_tensor_param = lambda _s, *a, **kw: (iter(()), None)
        _patch_verl_glm5_veomni_engine(fp8_w8a8=True)
        eng = SimpleNamespace(module=mod, _is_offload_param=False)

        # Bucket fits BF16 (4*8*6*2 = 384 B) but NOT FP32 (768 B) -> proves BF16 cast runs BEFORE bucket check!
        bf16_only_plan = ColocatedRolloutEpConfig(
            rollout_ep_size=world_size,
            rollout_ep_rank=rank,
            bucket_size_bytes=512,
            use_shm=True,
        )
        gen, meta = veomni_ti.VeOmniEngine.get_per_tensor_param(
            eng, colocated_rollout_ep=bf16_only_plan
        )
        assert meta is None
        exported = dict(gen)
        assert "model.layers.3.mlp.experts.gate_up_proj" in exported
        assert "model.layers.3.mlp.experts.down_proj" in exported
        g_out = exported["model.layers.3.mlp.experts.gate_up_proj"]
        d_out = exported["model.layers.3.mlp.experts.down_proj"]
        assert g_out.shape == (e_local, 8, 6) and g_out.dtype is torch.bfloat16
        assert d_out.shape == (e_local, 6, 4) and d_out.dtype is torch.bfloat16
        assert torch.equal(g_out, gate_up.to(torch.bfloat16))
        assert torch.equal(d_out, down.to(torch.bfloat16))
        assert exported["model.layers.3.mlp.gate.weight"].dtype is torch.float32
        assert exported["model.layers.3.mlp.gate.e_score_correction_bias"].dtype is torch.float32
        assert exported["model.layers.0.self_attn.indexer.weights_proj.weight"].dtype is torch.float32

        # Tiny bucket (< 384 B) falls back to broadcast + per-expert process_func cleanly.
        tiny_plan = ColocatedRolloutEpConfig(
            rollout_ep_size=world_size,
            rollout_ep_rank=rank,
            bucket_size_bytes=64,
            use_shm=True,
        )
        gen_fb, _ = veomni_ti.VeOmniEngine.get_per_tensor_param(
            eng, colocated_rollout_ep=tiny_plan
        )
        exported_fb = dict(gen_fb)
        assert "model.layers.3.mlp.experts.gate_up_proj" not in exported_fb
        assert len([k for k in exported_fb if k.startswith("model.layers.3.mlp.experts.gate_up_proj.e")]) == (
            world_size * e_local
        )
        dist.barrier()
    finally:
        veomni_ti.VeOmniEngine.get_per_tensor_param = orig_export
        veomni_ti.VeOmniEngine._build_model_optimizer = orig_build
        veomni_ti.parallel_state.get_parallel_state = orig_get_ps
        veomni_ti.get_device_id = orig_dev
        veomni_utils.get_moe_param_handler = orig_handler
        veomni_ti.get_checkpoint_tensor_converter = orig_conv
        veomni_ti.convert_weight_keys = orig_convert_keys
        dist.destroy_process_group()


@pytest.mark.trainer
@pytest.mark.contract
def test_glm5_colocated_ep_3d_refit_config_and_gloo_export_cpu() -> None:
    """Verify GLM-5 colocated 3D EP refit over 2-rank CPU Gloo (BF16-before-bucket + FP32 states)."""
    pytest.importorskip("verl")
    pytest.importorskip("veomni")
    import torch.multiprocessing as mp

    port = free_port()
    mp.spawn(_glm5_colocated_ep_gloo_worker, args=(2, port), nprocs=2, join=True)


@pytest.mark.trainer
@pytest.mark.contract
def test_glm5_rope_cache_lazy_growth_and_reclaim_training_caches_cpu() -> None:
    """Verify lazy _ROPE_CACHE sizing (65K vs 1M) and _reclaim_training_caches reclamation."""
    from invariant_kernel.integrations.transformers.glm5 import modeling as glm5_mod
    from invariant_kernel.integrations.veomni.compat import _reclaim_training_caches
    from invariant_kernel.integrations.veomni.fsdp2_cpu_offload_opt import (
        get_async_cpu_grad_accumulator,
    )

    glm5_mod.clear_glm5_rope_cache()
    table = glm5_mod._get_glm5_rope_cos_sin_cache(
        torch.device("cpu"),
        rotary_dim=64,
        rope_theta=8_000_000.0,
        max_position_embeddings=1_048_576,
        min_required=4097,
    )
    assert table.shape == (65_536, 64)
    table_grown = glm5_mod._get_glm5_rope_cos_sin_cache(
        torch.device("cpu"),
        rotary_dim=64,
        rope_theta=8_000_000.0,
        max_position_embeddings=1_048_576,
        min_required=70_000,
    )
    assert table_grown.shape == (73_728, 64)

    acc = get_async_cpu_grad_accumulator(create=True)
    assert acc is not None
    acc._free_buffers[0] = torch.empty((128,), dtype=torch.float32)

    reclaimed = _reclaim_training_caches()
    assert reclaimed["glm5_rope_cleared"] >= 1
    assert reclaimed["async_grad_acc_released"] is True
    assert len(glm5_mod._ROPE_CACHE) == 0
    assert all(b is None for b in acc._free_buffers)


@pytest.mark.trainer
@pytest.mark.contract
def test_glm5_chunked_output_zero_sync_temperature_is_one_cpu() -> None:
    """Verify temperature_is_one / Python float 1.0 avoids GPU->CPU .item() sync."""
    from invariant_kernel.integrations.transformers._chunked_output_base import (
        resolve_untempered_temperatures,
    )

    class _NoItemTensor(torch.Tensor):
        def item(self):  # type: ignore[override]
            raise AssertionError("Unexpected .item() host sync!")

    t_one = torch.ones((8,), dtype=torch.float32).as_subclass(_NoItemTensor)
    t_non_one = torch.full((8,), 0.7, dtype=torch.float32).as_subclass(_NoItemTensor)

    assert resolve_untempered_temperatures(t_one, temperature_is_one=True) is None
    res_false = resolve_untempered_temperatures(t_non_one, temperature_is_one=False)
    assert res_false is not None and torch.allclose(res_false, torch.full((8,), 0.7))
    assert resolve_untempered_temperatures(t_one, raw_temperatures=1.0) is None
    assert resolve_untempered_temperatures(t_one, raw_temperatures=None) is None


@pytest.mark.trainer
@pytest.mark.contract
def test_veomni_compat_old_log_prob_skips_entropy_when_disabled_and_preserves_gate1_cpu() -> None:
    """Verify _compute_old_log_prob skips unused entropy when calculate_entropy=False & entropy_coeff=0."""
    pytest.importorskip("verl")
    pytest.importorskip("veomni")

    from invariant_kernel.integrations.veomni.compat import install_veomni_verl_compat
    from verl.trainer.ppo.v1 import trainer_base as v1_tb

    install_veomni_verl_compat()

    captured: dict[str, Any] = {}
    orig_tq = v1_tb.tq
    orig_resp = v1_tb.response_from_nested
    orig_dp = v1_tb.DataProto
    orig_dbg = v1_tb.calculate_debug_metrics
    try:
        class _FakeData(dict):
            def select(self, *keys):
                return {k: self[k] for k in keys}

            def to_padded_tensor(self):
                return dict(self)

        class _FakeTQ:
            def kv_batch_get(self, **kw):
                captured["select_fields"] = list(kw["select_fields"])
                return _FakeData(
                    log_probs=torch.zeros(2, 3),
                    response_mask=torch.ones(2, 3),
                    responses=torch.zeros(2, 3, dtype=torch.long),
                    rollout_log_probs=torch.zeros(2, 3),
                )

            def kv_batch_put(self, **kw):
                captured["put_fields"] = sorted(kw["fields"].keys())
                return SimpleNamespace(keys=kw["keys"], partition_id=kw["partition_id"])

        v1_tb.tq = _FakeTQ()
        v1_tb.response_from_nested = lambda lp, _mask: lp
        v1_tb.DataProto = lambda batch: SimpleNamespace(batch=batch)
        v1_tb.calculate_debug_metrics = lambda _dp: {"rollout_probs/abs_diff_max": 0.0}

        class _FakeWG:
            def compute_log_prob(self, batch):
                captured["extra_info"] = dict(batch.extra_info)
                return [0, 1]

        trainer = SimpleNamespace(
            use_reference_policy=False,
            use_critic=False,
            ref_in_actor=False,
            global_steps=1,
            actor_rollout_wg=_FakeWG(),
            config=SimpleNamespace(
                trainer=SimpleNamespace(critic_warmup=0),
                algorithm=SimpleNamespace(rollout_correction=None),
                actor_rollout_ref=SimpleNamespace(
                    actor=SimpleNamespace(calculate_entropy=False, entropy_coeff=0.0),
                    rollout=SimpleNamespace(temperature=1.0, calculate_log_probs=True),
                ),
            ),
        )

        class _FakeBatch:
            keys = [0, 1]
            partition_id = 0
            extra_info: dict[str, Any] = {}

            def __len__(self) -> int:
                return 2

        metrics: dict[str, Any] = {}
        v1_tb.PPOTrainer._compute_old_log_prob(trainer, _FakeBatch(), metrics)
        assert captured["extra_info"]["calculate_entropy"] is False
        assert captured["extra_info"]["keep_model_on_device"] is True
        assert "entropy" not in captured["select_fields"]
        assert captured["put_fields"] == ["old_log_probs"]
        assert metrics["rollout_probs/abs_diff_max"] == 0.0
        assert "actor/entropy" not in metrics
    finally:
        v1_tb.tq = orig_tq
        v1_tb.response_from_nested = orig_resp
        v1_tb.DataProto = orig_dp
        v1_tb.calculate_debug_metrics = orig_dbg


@pytest.mark.trainer
@pytest.mark.contract
def test_glm5_rotary_emb_noop_and_main_ppo_ep_validation_cpu() -> None:
    """Verify rotary_emb short-circuit, Glm5VeOmniInvariantTaskRunner export & rollout_ep>1 check."""
    pytest.importorskip("veomni")
    pytest.importorskip("transformers")
    pytest.importorskip("verl")

    from transformers import GlmMoeDsaConfig
    from veomni.models.transformers.glm_moe_dsa.modeling_glm_moe_dsa import (
        GlmMoeDsaForCausalLM,
    )
    from invariant_kernel.integrations.veomni import main_ppo
    from invariant_kernel.integrations.verl._common import unwrap_ray_actor_class

    assert "Glm5VeOmniInvariantTaskRunner" in main_ppo.__all__

    cfg = GlmMoeDsaConfig(
        vocab_size=128,
        hidden_size=32,
        intermediate_size=64,
        moe_intermediate_size=32,
        num_hidden_layers=2,
        first_k_dense_replace=1,
        num_attention_heads=2,
        num_key_value_heads=2,
        q_lora_rank=16,
        kv_lora_rank=16,
        qk_nope_head_dim=8,
        qk_rope_head_dim=8,
        v_head_dim=8,
        index_n_heads=2,
        index_head_dim=16,
        index_topk=8,
        n_routed_experts=4,
        n_shared_experts=1,
        num_experts_per_tok=2,
        n_group=1,
        topk_group=1,
        layer_types=["indexed_attention", "indexed_attention"],
        indexer_types=["full", "shared"],
    )
    cfg.ops_implementation = build_glm5_veomni_eager_ops_config()
    cfg._attn_implementation = "sdpa"
    model = GlmMoeDsaForCausalLM(cfg)
    install_glm5_veomni_forward(model, strict=False, fp8_w8a8=False)
    assert getattr(model.model.rotary_emb, "_glm5_invariant_rotary_noop", False) is True
    assert model.model.rotary_emb(torch.zeros(1, 4, 32), torch.arange(4).unsqueeze(0)) == (None, None)
    assert hasattr(model.model.rotary_emb, "inv_freq")

    from omegaconf import OmegaConf

    runner_cls = unwrap_ray_actor_class(main_ppo.Glm5VeOmniInvariantTaskRunner)
    bad_cfg = OmegaConf.create(
        {
            "trainer": {"use_v1": True},
            "actor_rollout_ref": {
                "rollout": {
                    "temperature": 1.0,
                    "top_p": 1.0,
                    "top_k": -1,
                    "tensor_model_parallel_size": 1,
                    "expert_parallel_size": 8,
                },
                "model": {
                    "external_lib": "invariant_kernel.integrations.veomni.verl_glm5_fp8",
                },
            },
        }
    )
    with pytest.raises(RuntimeError, match="expert_parallel_size == rollout.tensor_model_parallel_size"):
        runner_cls.run(SimpleNamespace(), bad_cfg)


@pytest.mark.trainer
@pytest.mark.contract
def test_fast_stream_load_aggregates_unexpected_keys_cpu(tmp_path: Path) -> None:
    """Verify fast_stream_load emits 1 aggregated INFO line instead of N per-key lines."""
    pytest.importorskip("veomni")
    pytest.importorskip("safetensors")
    from functools import partial
    import torch.distributed as dist
    from torch.distributed.tensor import Shard, distribute_tensor
    from torch.testing._internal.distributed.fake_pg import FakeStore
    from veomni.distributed.parallel_state import _init_parallel_state, clear_parallel_state
    from veomni.models.checkpoint import weights as veomni_weights
    from invariant_kernel.integrations.veomni.fast_stream_load import (
        load_model_weights_ep_sharded_fast,
    )

    dt_local_split = partial(distribute_tensor, src_data_rank=None)
    _build_synthetic_glm5_sharded_checkpoint(
        tmp_path,
        num_layers=1,
        num_experts=8,
        hidden_size=16,
        moe_intermediate=8,
        experts_per_shard=4,
        include_mtp_shard=True,
    )

    msgs: list[str] = []
    orig_info = veomni_weights.logger.info_rank0
    store = FakeStore()
    dist.init_process_group("fake", rank=0, world_size=2, store=store)
    try:
        veomni_weights.logger.info_rank0 = lambda msg, *a, **kw: msgs.append(str(msg))
        clear_parallel_state()
        ps = _init_parallel_state(
            dp_size=2,
            dp_replicate_size=1,
            dp_shard_size=2,
            extra_parallel_sizes=(2,),
            extra_parallel_names=("ep",),
            extra_parallel_placement_innermost=(False,),
            dp_mode="fsdp2",
            device_type="cpu",
        )
        ep_fsdp_mesh = ps.extra_parallel_fsdp_device_mesh["ep"]["ep_fsdp"]
        model = _build_synthetic_glm5_dtensor_model(
            num_layers=1,
            num_experts=8,
            hidden_size=16,
            moe_intermediate=8,
            dense_mesh=ps.fsdp_mesh,
            dense_placements=(Shard(0),),
            expert_mesh=ep_fsdp_mesh,
            expert_placements=(Shard(0),),
            ep_size=2,
            param_dtype=torch.float32,
        )
        load_model_weights_ep_sharded_fast(
            model, str(tmp_path), init_device="cpu", dtensor_factory=dt_local_split
        )
        unexp_msgs = [msg for msg in msgs if "unexpected state-dict keys" in msg]
        assert len(unexp_msgs) == 1, f"Expected 1 aggregated message, got {msgs}"
        assert "ignored" in unexp_msgs[0]
        assert not any("Unexpected key in state dict:" in msg for msg in msgs)
    finally:
        veomni_weights.logger.info_rank0 = orig_info
        clear_parallel_state()
        _clear_dtensor_caches()
        dist.destroy_process_group()


@pytest.mark.trainer
@pytest.mark.contract
def test_fast_stream_load_evicts_page_cache_on_cpu_offload_cpu(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Verify post-load page-cache eviction runs once per node when dtensor_to_cpu=True."""
    import os
    from invariant_kernel.integrations.veomni import fast_stream_load

    f1 = tmp_path / "shard1.safetensors"
    f2 = tmp_path / "shard2.safetensors"
    f1.write_bytes(b"abc")
    f2.write_bytes(b"def")

    advised: list[tuple[int, int, int]] = []
    synced: list[int] = []

    def _fake_fdatasync(fd: int) -> None:
        synced.append(fd)
        if len(synced) == 1:
            raise OSError("read-only filesystem")

    def _fake_fadvise(fd: int, offset: int, length: int, advice: int) -> None:
        advised.append((offset, length, advice))

    monkeypatch.setattr(os, "fdatasync", _fake_fdatasync, raising=False)
    monkeypatch.setattr(os, "posix_fadvise", _fake_fadvise, raising=False)
    monkeypatch.setattr(os, "POSIX_FADV_DONTNEED", 4, raising=False)

    # Deduplicates paths, skips missing files, and fails open if fdatasync raises OSError.
    count = fast_stream_load._evict_checkpoint_page_cache(
        [str(f1), str(f2), str(f1), str(tmp_path / "missing.safetensors")]
    )
    assert count == 2
    assert len(synced) == 2
    assert advised == [(0, 0, 4), (0, 0, 4)]

    # End-to-end check through load_model_weights_ep_sharded_fast gating on dtensor_to_cpu + LOCAL_RANK.
    pytest.importorskip("veomni")
    pytest.importorskip("safetensors")
    from functools import partial
    import torch.distributed as dist
    from torch.distributed.tensor import Shard, distribute_tensor
    from torch.testing._internal.distributed.fake_pg import FakeStore
    from veomni.distributed.parallel_state import _init_parallel_state, clear_parallel_state

    ckpt_dir = tmp_path / "ckpt"
    ckpt_dir.mkdir()
    _build_synthetic_glm5_sharded_checkpoint(
        ckpt_dir,
        num_layers=1,
        num_experts=8,
        hidden_size=16,
        moe_intermediate=8,
        experts_per_shard=4,
    )

    evict_calls: list[list[str]] = []
    monkeypatch.setattr(
        fast_stream_load,
        "_evict_checkpoint_page_cache",
        lambda paths: evict_calls.append(list(paths)) or len(list(paths)),
    )

    dt_local_split = partial(distribute_tensor, src_data_rank=None)
    store = FakeStore()
    dist.init_process_group("fake", rank=0, world_size=2, store=store)
    try:
        clear_parallel_state()
        ps = _init_parallel_state(
            dp_size=2,
            dp_replicate_size=1,
            dp_shard_size=2,
            extra_parallel_sizes=(2,),
            extra_parallel_names=("ep",),
            extra_parallel_placement_innermost=(False,),
            dp_mode="fsdp2",
            device_type="cpu",
        )
        ep_fsdp_mesh = ps.extra_parallel_fsdp_device_mesh["ep"]["ep_fsdp"]

        def _make_model() -> torch.nn.Module:
            return _build_synthetic_glm5_dtensor_model(
                num_layers=1,
                num_experts=8,
                hidden_size=16,
                moe_intermediate=8,
                dense_mesh=ps.fsdp_mesh,
                dense_placements=(Shard(0),),
                expert_mesh=ep_fsdp_mesh,
                expert_placements=(Shard(0),),
                ep_size=2,
                param_dtype=torch.float32,
            )

        # 1. init_device="cpu" (dtensor_to_cpu=True) on LOCAL_RANK=1 -> skipped (only local_rank 0 evicts per node)
        monkeypatch.setenv("LOCAL_RANK", "1")
        fast_stream_load.load_model_weights_ep_sharded_fast(
            _make_model(), str(ckpt_dir), init_device="cpu", dtensor_factory=dt_local_split
        )
        assert evict_calls == []

        # 2. init_device="cpu" (dtensor_to_cpu=True) on LOCAL_RANK=0 -> evicts all checkpoint shard files
        monkeypatch.setenv("LOCAL_RANK", "0")
        fast_stream_load.load_model_weights_ep_sharded_fast(
            _make_model(), str(ckpt_dir), init_device="cpu", dtensor_factory=dt_local_split
        )
        assert len(evict_calls) == 1
        assert len(evict_calls[0]) >= 2
        assert all(p.endswith(".safetensors") for p in evict_calls[0])
    finally:
        clear_parallel_state()
        _clear_dtensor_caches()
        dist.destroy_process_group()


@pytest.mark.gpu
@pytest.mark.sm100
@pytest.mark.trainer
def test_glm5_checkpoint_fp8_mla_recomp_router_topk_cache_0ulp_and_no_checkpoint_error(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Pass-1 router topk_ids cache prevents FP8 MLA recompute flips, CheckpointError & leaks."""
    import gc
    import math
    from types import MethodType

    from invariant_kernel.integrations.transformers.glm5 import modeling as glm5_mod
    from invariant_kernel.kernels.common.arch import is_sm100
    import invariant_kernel.kernels.glm5.sparse_mla as sm_mod

    if not torch.cuda.is_available() or not is_sm100(torch.device("cuda", 0)):
        pytest.skip("SM100 CUDA required")

    dev = torch.device("cuda", 0)
    t_q, num_heads, kv_rank, pe_dim, k_top = 129, 64, 512, 64, 64
    num_experts, top_k = 256, 8
    sm_scale = 1.0 / math.sqrt(576.0)

    gen = torch.Generator(device=dev).manual_seed(4242)
    q_nope_base = (torch.randn((t_q, num_heads, kv_rank), generator=gen, device=dev, dtype=torch.bfloat16) * 0.2).contiguous()
    q_pe_base = (torch.randn((t_q, num_heads, pe_dim), generator=gen, device=dev, dtype=torch.bfloat16) * 0.2).contiguous()
    kv_base = (torch.randn((t_q, kv_rank + pe_dim), generator=gen, device=dev, dtype=torch.bfloat16) * 0.2).contiguous()
    topk_attn = torch.randint(0, t_q, (t_q, k_top), generator=gen, device=dev, dtype=torch.int32)
    # Gate projection matching router hidden width (512) -> 256 experts with near-tie logits
    # so FP8 MLA recompute perturbation reliably flips raw top-8 expert selection without cache.
    gate = torch.nn.Module()
    gate.weight = torch.nn.Parameter(
        (torch.randn((num_experts, kv_rank), generator=gen, device=dev, dtype=torch.float32) * 0.02)
    )
    gate.register_buffer(
        "e_score_correction_bias",
        torch.zeros((num_experts,), device=dev, dtype=torch.float32),
    )
    gate.num_group = 1
    gate.topk_group = 1
    gate.top_k = top_k
    gate.norm_topk_prob = True
    gate.routed_scaling_factor = 2.5
    gate.forward = MethodType(glm5_mod._glm5_router_forward, gate)

    # Dynamic-shape autograd op mimicking NCCL EP fallback: saves a tensor whose length equals
    # the count of selected tokens routed to even experts (any single topk_ids flip raises CheckpointError!).
    # Uses non-uniform per-slot coefficients so d(loss)/d(topk_weights) is non-constant across slots
    # (remember sum_k normalized_topk_w == routed_scaling_factor is constant!).
    slot_scale = torch.linspace(0.5, 2.0, top_k, device=dev, dtype=torch.float32).unsqueeze(0)

    class _DynamicShapeEpProbeFn(torch.autograd.Function):
        @staticmethod
        def forward(ctx, x_in: torch.Tensor, topk_w: torch.Tensor, topk_i: torch.Tensor) -> torch.Tensor:
            even_mask = (topk_i & 1) == 0
            dyn_saved = topk_w[even_mask].contiguous()
            ctx.save_for_backward(x_in, topk_w, dyn_saved)
            ctx.even_mask = even_mask
            w_eff = (topk_w * slot_scale).sum(dim=-1, keepdim=True)
            return (x_in.float() * w_eff).to(x_in.dtype)

        @staticmethod
        def backward(ctx, grad_out: torch.Tensor):
            x_in, topk_w, _dyn_saved = ctx.saved_tensors
            go = grad_out.float()
            w_eff = (topk_w * slot_scale).sum(dim=-1, keepdim=True)
            dx = (go * w_eff).to(x_in.dtype)
            dw = ((go * x_in.float()).sum(dim=-1, keepdim=True) * slot_scale).contiguous()
            return dx, dw, None

    recomp_calls = 0
    orig_recomp = sm_mod._try_cute_sparse_mla_fp8_recomp_forward

    def _spy_recomp(*args, **kwargs):
        nonlocal recomp_calls
        recomp_calls += 1
        return orig_recomp(*args, **kwargs)

    monkeypatch.setattr(sm_mod, "_try_cute_sparse_mla_fp8_recomp_forward", _spy_recomp)

    observed_ids: list[torch.Tensor] = []
    observed_hidden: list[torch.Tensor] = []
    observed_cached_dtype: list[torch.dtype] = []

    def _layer_block(qn, qp, kv):
        attn_out = sm_mod.glm5_sparse_mla_autograd(qn, qp, kv, topk_attn, sm_scale)
        h = attn_out[:, 0, :].contiguous()
        observed_hidden.append(h.detach().clone())
        _logits, topk_w, topk_i = gate(h)
        observed_ids.append(topk_i.detach().clone())
        mode, frame = glm5_mod._active_checkpoint_frame()
        if mode == 1 and frame is not None:
            cached = glm5_mod._lookup_checkpoint_router_topk(frame, id(gate))
            assert cached is not None
            observed_cached_dtype.append(cached.dtype)
        return _DynamicShapeEpProbeFn.apply(h, topk_w, topk_i)

    # 1. Direct (non-checkpointed) Pass-1 0-ULP reference.
    with torch.no_grad():
        attn_ref = sm_mod.glm5_sparse_mla_autograd(q_nope_base, q_pe_base, kv_base, topk_attn, sm_scale)
        h_ref = attn_ref[:, 0, :].contiguous()
        _, tw_ref, ti_ref = gate(h_ref)
        out_ref = (h_ref.float() * (tw_ref * slot_scale).sum(dim=-1, keepdim=True)).to(h_ref.dtype)

    # 2. Checkpointed forward + backward under gc.disable() to verify deterministic refcount cleanup.
    qn = q_nope_base.detach().clone().requires_grad_(True)
    qp = q_pe_base.detach().clone().requires_grad_(True)
    kv = kv_base.detach().clone().requires_grad_(True)
    dout = (torch.randn_like(out_ref) * 0.5).contiguous()

    gc_was_enabled = gc.isenabled()
    gc.disable()
    try:
        out_ckpt = torch.utils.checkpoint.checkpoint(_layer_block, qn, qp, kv, use_reentrant=False)
        assert recomp_calls == 0, "Pass-1 must remain 0-ULP BF16 Sparse MLA"
        assert (out_ckpt.detach().view(torch.uint16) != out_ref.view(torch.uint16)).sum().item() == 0
        assert observed_cached_dtype == [torch.uint8], f"expected uint8 packing for E<=256, got {observed_cached_dtype}"

        # Backward recompute runs FP8 MLA + cached Pass-1 router topk_ids -> ZERO CheckpointError!
        out_ckpt.backward(dout)
        del out_ckpt
    finally:
        if gc_was_enabled:
            gc.enable()

    assert recomp_calls == 1, f"expected Pass-2 FP8 MLA recompute, got {recomp_calls}"
    assert len(observed_ids) == 2
    # Confirm Pass-1 vs Pass-2 hidden_states actually differed (FP8 MLA perturbation),
    # yet Pass-2 topk_ids matched Pass-1 bit-for-bit (0/N flips)!
    assert not torch.equal(observed_hidden[0], observed_hidden[1]), "Pass-2 FP8 MLA should perturb hidden_states"
    assert torch.equal(observed_ids[0], observed_ids[1]), "Pass-2 router topk_ids must match Pass-1 0/N flips"
    assert torch.equal(observed_ids[0], ti_ref)
    assert len(glm5_mod._CHECKPOINT_ROUTER_TOPK_CACHE) == 0, "WeakKeyDictionary must drain to 0 under gc.disable()"

    # 3. Verify mlp.gate.weight.grad is finite and matches analytical reference on Pass-2 hidden_states + Pass-1 ids.
    assert gate.weight.grad is not None and torch.isfinite(gate.weight.grad).all()
    w_ref = gate.weight.detach().clone().requires_grad_(True)
    h2_ref = observed_hidden[1].detach().clone()
    logits_r = torch.nn.functional.linear(h2_ref.float(), w_ref)
    sel_s = logits_r.gather(1, observed_ids[0].long()).sigmoid()
    tw_r = (sel_s / (sel_s.sum(dim=-1, keepdim=True) + 1e-20)) * 2.5
    loss_r = ((h2_ref.float() * (tw_r * slot_scale).sum(dim=-1, keepdim=True)) * dout.float()).sum()
    loss_r.backward()
    cos_dw = torch.nn.functional.cosine_similarity(
        gate.weight.grad.float().flatten(), w_ref.grad.float().flatten(), dim=0
    ).item()
    assert cos_dw >= 0.999, f"mlp.gate.weight.grad cosine too low: {cos_dw:.6f}"

    # 4. Verify int32 fallback when num_experts > 256.
    class _DummyFrame:
        pass

    dummy_frame = _DummyFrame()
    big_ids = torch.tensor([[0, 255, 256, 300]], device=dev, dtype=torch.int32)
    glm5_mod._store_checkpoint_router_topk(dummy_frame, 999999, big_ids, num_experts=320)
    got_big = glm5_mod._lookup_checkpoint_router_topk(dummy_frame, 999999)
    assert got_big is not None and got_big.dtype is torch.int32 and torch.equal(got_big, big_ids)
    del dummy_frame
    assert len(glm5_mod._CHECKPOINT_ROUTER_TOPK_CACHE) == 0
