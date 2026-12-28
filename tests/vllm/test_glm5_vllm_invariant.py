# Copyright (c) 2026 ByteDance Ltd. and/or its affiliates
# SPDX-License-Identifier: MIT

"""CPU contract & SM100 GPU E2E tests for the GLM-5.3 vLLM 0.32.0 plugin."""

from __future__ import annotations

import ast
import json
import os
from pathlib import Path
import subprocess
import sys
from types import ModuleType, SimpleNamespace
from typing import Any

import pytest
import torch

from invariant_kernel.integrations.vllm import plugin
from invariant_kernel.integrations.vllm.glm5.config import (
    GLM5_INDEXER_SPLITTING_OP,
    GLM5_SPARSE_MLA_SPLITTING_OP,
    GLM5_SPLITTING_OPS,
    GlmMoeDsaInvariantConfig,
    compute_glm5_mla_scale,
    glm5_fp8_policy,
    install_glm5_vllm_config,
    resolve_glm5_layer_types,
    resolve_glm5_rope_theta,
    validate_glm5_contract,
)

REPO_ROOT = Path(__file__).resolve().parents[2]
GLM5_VLLM_DIR = REPO_ROOT / "src" / "invariant_kernel" / "integrations" / "vllm" / "glm5"
TIER_A_MODEL_DIR = Path("./models/GLM-5.3-tiny-tierA")

SKIP_REASON_SM100 = "SM100 CUDA required"
SKIP_REASON_TIER_A = "GLM-5.3-tiny-tierA checkpoint required"


def _make_synthetic_hf_config(
    *,
    num_hidden_layers: int = 2,
    indexer_types: list[str] | None = None,
    mlp_layer_types: list[str] | None = None,
    n_routed_experts: int = 4,
    hidden_size: int = 256,
    intermediate_size: int = 256,
    moe_intermediate_size: int = 128,
    q_lora_rank: int = 128,
    kv_lora_rank: int = 64,
    qk_nope_head_dim: int = 64,
    qk_rope_head_dim: int = 64,
    v_head_dim: int = 64,
    num_attention_heads: int = 2,
    index_n_heads: int = 4,
    index_head_dim: int = 128,
    index_topk: int = 32,
    vocab_size: int = 256,
) -> SimpleNamespace:
    if indexer_types is None:
        indexer_types = ["full"] + ["shared"] * (num_hidden_layers - 1)
    if mlp_layer_types is None:
        mlp_layer_types = ["dense"] + ["sparse"] * (num_hidden_layers - 1)
    return SimpleNamespace(
        architectures=["GlmMoeDsaForCausalLM"],
        model_type="glm_moe_dsa",
        vocab_size=vocab_size,
        hidden_size=hidden_size,
        intermediate_size=intermediate_size,
        moe_intermediate_size=moe_intermediate_size,
        num_hidden_layers=num_hidden_layers,
        num_attention_heads=num_attention_heads,
        num_key_value_heads=num_attention_heads,
        q_lora_rank=q_lora_rank,
        kv_lora_rank=kv_lora_rank,
        qk_nope_head_dim=qk_nope_head_dim,
        qk_rope_head_dim=qk_rope_head_dim,
        qk_head_dim=qk_nope_head_dim + qk_rope_head_dim,
        v_head_dim=v_head_dim,
        index_n_heads=index_n_heads,
        index_head_dim=index_head_dim,
        index_topk=index_topk,
        indexer_types=indexer_types,
        mlp_layer_types=mlp_layer_types,
        n_routed_experts=n_routed_experts,
        n_shared_experts=1,
        num_experts_per_tok=2,
        n_group=1,
        topk_group=1,
        norm_topk_prob=True,
        routed_scaling_factor=2.5,
        rms_norm_eps=1e-5,
        attention_bias=False,
        mlp_bias=False,
        tie_word_embeddings=False,
        max_position_embeddings=4096,
        rope_parameters={"rope_theta": 8_000_000.0, "rope_type": "default"},
    )


def _make_fake_vllm_config(
    hf_cfg: SimpleNamespace,
    *,
    cache_dtype: str = "bfloat16",
    block_size: int = 64,
    dtype: torch.dtype = torch.bfloat16,
    fp8_w8a8: bool = False,
    fp8_use_ue8m0: bool = True,
    tp_size: int = 1,
    pp_size: int = 1,
    enable_ep: bool = False,
    enforce_eager: bool = False,
    speculative_config: Any = None,
    lora_config: Any = None,
    compilation_mode: Any | None = None,
    backend: str | None = "inductor",
    cudagraph_mode: Any = "FULL_AND_PIECEWISE",
    splitting_ops: list[str] | None = None,
    inductor_compile_config: dict[str, Any] | None = None,
) -> SimpleNamespace:
    from vllm.config.compilation import CompilationMode

    mode = CompilationMode.VLLM_COMPILE if compilation_mode is None else compilation_mode
    return SimpleNamespace(
        model_config=SimpleNamespace(
            hf_config=hf_cfg,
            hf_text_config=hf_cfg,
            architectures=list(hf_cfg.architectures),
            dtype=dtype,
            quantization=None,
            max_model_len=4096,
            enforce_eager=enforce_eager,
        ),
        cache_config=SimpleNamespace(
            cache_dtype=cache_dtype,
            block_size=block_size,
        ),
        parallel_config=SimpleNamespace(
            tensor_parallel_size=tp_size,
            pipeline_parallel_size=pp_size,
            enable_expert_parallel=enable_ep,
        ),
        speculative_config=speculative_config,
        lora_config=lora_config,
        compilation_config=SimpleNamespace(
            mode=mode,
            backend=backend,
            cudagraph_mode=cudagraph_mode,
            inductor_compile_config=inductor_compile_config or {},
            static_forward_context={},
            splitting_ops=splitting_ops,
            _attention_ops=["vllm::unified_mla_attention_with_output"],
            compile_ranges_split_points=[],
            use_cudagraph=(not enforce_eager),
        ),
        additional_config={
            "glm5_fp8_w8a8": fp8_w8a8,
            "glm5_fp8_use_ue8m0": fp8_use_ue8m0,
        },
    )


def _build_synthetic_weights(
    hf_cfg: SimpleNamespace,
    *,
    fused_3d_experts: bool,
    include_extra_ignored: bool = False,
    seed: int = 1234,
) -> list[tuple[str, torch.Tensor]]:
    gen = torch.Generator(device="cpu").manual_seed(seed)

    def _bf16(*shape: int) -> torch.Tensor:
        return (torch.randn(shape, generator=gen, dtype=torch.float32) * 0.02).to(torch.bfloat16)

    def _f32(*shape: int) -> torch.Tensor:
        return torch.randn(shape, generator=gen, dtype=torch.float32) * 0.05

    h = hf_cfg.hidden_size
    v = hf_cfg.vocab_size
    ql = hf_cfg.q_lora_rank
    kvl = hf_cfg.kv_lora_rank
    n_heads = hf_cfg.num_attention_heads
    qk_nope = hf_cfg.qk_nope_head_dim
    qk_rope = hf_cfg.qk_rope_head_dim
    v_dim = hf_cfg.v_head_dim
    idx_h = hf_cfg.index_n_heads
    idx_d = hf_cfg.index_head_dim

    weights: list[tuple[str, torch.Tensor]] = [
        ("model.embed_tokens.weight", _bf16(v, h)),
        ("model.norm.weight", _bf16(h)),
        ("lm_head.weight", _bf16(v, h)),
    ]

    for layer_idx in range(hf_cfg.num_hidden_layers):
        p = f"model.layers.{layer_idx}"
        weights.extend(
            [
                (f"{p}.input_layernorm.weight", _bf16(h)),
                (f"{p}.post_attention_layernorm.weight", _bf16(h)),
                (f"{p}.self_attn.q_a_proj.weight", _bf16(ql, h)),
                (f"{p}.self_attn.q_a_layernorm.weight", _bf16(ql)),
                (f"{p}.self_attn.q_b_proj.weight", _bf16(n_heads * (qk_nope + qk_rope), ql)),
                (f"{p}.self_attn.kv_a_proj_with_mqa.weight", _bf16(kvl + qk_rope, h)),
                (f"{p}.self_attn.kv_a_layernorm.weight", _bf16(kvl)),
                (f"{p}.self_attn.kv_b_proj.weight", _bf16(n_heads * (qk_nope + v_dim), kvl)),
                (f"{p}.self_attn.o_proj.weight", _bf16(h, n_heads * v_dim)),
            ]
        )
        if hf_cfg.indexer_types[layer_idx] == "full":
            weights.extend(
                [
                    (f"{p}.self_attn.indexer.wq_b.weight", _bf16(idx_h * idx_d, ql)),
                    (f"{p}.self_attn.indexer.wk.weight", _bf16(idx_d, h)),
                    (f"{p}.self_attn.indexer.k_norm.weight", _bf16(idx_d)),
                    (f"{p}.self_attn.indexer.k_norm.bias", _bf16(idx_d)),
                    (f"{p}.self_attn.indexer.weights_proj.weight", _f32(idx_h, h)),
                ]
            )
        elif include_extra_ignored:
            # Shared layer should safely ignore stray indexer keys if present.
            weights.append((f"{p}.self_attn.indexer.wk.weight", _bf16(idx_d, h)))

        if hf_cfg.mlp_layer_types[layer_idx] == "dense":
            inter = hf_cfg.intermediate_size
            weights.extend(
                [
                    (f"{p}.mlp.gate_proj.weight", _bf16(inter, h)),
                    (f"{p}.mlp.up_proj.weight", _bf16(inter, h)),
                    (f"{p}.mlp.down_proj.weight", _bf16(h, inter)),
                ]
            )
        else:
            e = hf_cfg.n_routed_experts
            mi = hf_cfg.moe_intermediate_size
            sh_i = mi * hf_cfg.n_shared_experts
            weights.extend(
                [
                    (f"{p}.mlp.gate.weight", _f32(e, h)),
                    (f"{p}.mlp.gate.e_score_correction_bias", _f32(e)),
                    (f"{p}.mlp.shared_experts.gate_proj.weight", _bf16(sh_i, h)),
                    (f"{p}.mlp.shared_experts.up_proj.weight", _bf16(sh_i, h)),
                    (f"{p}.mlp.shared_experts.down_proj.weight", _bf16(h, sh_i)),
                ]
            )
            gate_all = torch.stack([_bf16(mi, h) for _ in range(e)], dim=0)
            up_all = torch.stack([_bf16(mi, h) for _ in range(e)], dim=0)
            down_all = torch.stack([_bf16(h, mi) for _ in range(e)], dim=0)
            if fused_3d_experts:
                gate_up = torch.cat((gate_all, up_all), dim=1).contiguous()
                weights.append((f"{p}.mlp.experts.gate_up_proj", gate_up))
                weights.append((f"{p}.mlp.experts.down_proj", down_all.contiguous()))
            else:
                for eid in range(e):
                    weights.append((f"{p}.mlp.experts.{eid}.gate_proj.weight", gate_all[eid]))
                    weights.append((f"{p}.mlp.experts.{eid}.up_proj.weight", up_all[eid]))
                    weights.append((f"{p}.mlp.experts.{eid}.down_proj.weight", down_all[eid]))

    if include_extra_ignored:
        # Trailing MTP layer (like model.layers.78.* in 744B) & mtp.* keys must be ignored.
        mtp_idx = hf_cfg.num_hidden_layers
        weights.extend(
            [
                (f"model.layers.{mtp_idx}.eh_proj.weight", _bf16(h, h)),
                ("mtp.shared_head.head.weight", _bf16(v, h)),
                ("model.layers.0.self_attn.rotary_emb.inv_freq", _f32(qk_rope // 2)),
            ]
        )

    return weights


# ---------------------------------------------------------------------------
# CPU Contract Tests
# ---------------------------------------------------------------------------


def test_glm5_plugin_registration_and_default_isolation(monkeypatch) -> None:
    """VLLM_BATCH_INVARIANT=0 is a no-op; =1 registers GlmMoeDsaForCausalLM."""
    for invariant_enabled in (False, True):
        registered: dict[str, str] = {}

        class FakeRegistry:
            @staticmethod
            def register_model(arch: str, cls_ref: str) -> None:
                registered[arch] = cls_ref

        fake_vllm = ModuleType("vllm")
        fake_vllm.ModelRegistry = FakeRegistry
        fake_envs = ModuleType("vllm.envs")
        fake_envs.VLLM_BATCH_INVARIANT = invariant_enabled
        fake_vllm.envs = fake_envs
        monkeypatch.setitem(sys.modules, "vllm", fake_vllm)
        monkeypatch.setitem(sys.modules, "vllm.envs", fake_envs)
        monkeypatch.setattr(plugin, "register_training_aligned_rope", lambda: None)
        monkeypatch.setattr(plugin, "install_gemma4_inductor_compatibility", lambda: {})

        plugin.register()

        if not invariant_enabled:
            assert registered == {}
        else:
            assert "GlmMoeDsaForCausalLM" in registered
            assert registered["GlmMoeDsaForCausalLM"] == (
                "invariant_kernel.integrations.vllm.glm5.modeling:GlmMoeDsaForCausalLM"
            )


def test_glm5_kv_cache_bfloat16_enforcement_and_fail_closed() -> None:
    """Enforce auto -> bfloat16, accept bfloat16, fail closed on fp8 KV caches."""
    hf_cfg = _make_synthetic_hf_config()

    cfg_auto = _make_fake_vllm_config(hf_cfg, cache_dtype="auto")
    GlmMoeDsaInvariantConfig.verify_and_update_config(cfg_auto)
    assert cfg_auto.cache_config.cache_dtype == "bfloat16"
    for op in GLM5_SPLITTING_OPS:
        assert op in cfg_auto.compilation_config.splitting_ops

    cfg_bf16 = _make_fake_vllm_config(hf_cfg, cache_dtype="bfloat16")
    cfg_bf16.compilation_config.splitting_ops = ["vllm::unified_mla_attention_with_output"]
    GlmMoeDsaInvariantConfig.verify_and_update_config(cfg_bf16)
    assert cfg_bf16.cache_config.cache_dtype == "bfloat16"
    assert GLM5_INDEXER_SPLITTING_OP in cfg_bf16.compilation_config.splitting_ops
    assert GLM5_SPARSE_MLA_SPLITTING_OP in cfg_bf16.compilation_config.splitting_ops

    # Empty splitting_ops=[] must also get GLM-5 stateful splitting ops populated.
    cfg_empty_split = _make_fake_vllm_config(hf_cfg, cache_dtype="bfloat16", splitting_ops=[])
    GlmMoeDsaInvariantConfig.verify_and_update_config(cfg_empty_split)
    for op in GLM5_SPLITTING_OPS:
        assert op in cfg_empty_split.compilation_config.splitting_ops
    assert "vllm::unified_mla_kv_cache_update" in cfg_empty_split.compilation_config.splitting_ops

    for bad_dtype in ("fp8", "fp8_e4m3", "fp8_ds_mla", "fp8_e5m2"):
        cfg_bad = _make_fake_vllm_config(hf_cfg, cache_dtype=bad_dtype)
        with pytest.raises(ValueError, match="bfloat16"):
            GlmMoeDsaInvariantConfig.verify_and_update_config(cfg_bad)


def test_glm5_fp8_policy_zero_env_knobs() -> None:
    """FP8 W8A8 is controlled solely by additional_config with zero os.environ reads."""
    hf_cfg = _make_synthetic_hf_config()
    assert glm5_fp8_policy(_make_fake_vllm_config(hf_cfg, fp8_w8a8=False)) == (False, True)
    assert glm5_fp8_policy(
        _make_fake_vllm_config(hf_cfg, fp8_w8a8=True, fp8_use_ue8m0=True)
    ) == (True, True)
    assert glm5_fp8_policy(
        _make_fake_vllm_config(hf_cfg, fp8_w8a8=True, fp8_use_ue8m0=False)
    ) == (True, False)

    # AST hygiene: zero os.environ / os.getenv calls inside integrations/vllm/glm5/
    for py_file in sorted(GLM5_VLLM_DIR.glob("*.py")):
        tree = ast.parse(py_file.read_text(encoding="utf-8"), filename=str(py_file))
        for node in ast.walk(tree):
            if isinstance(node, ast.Attribute) and isinstance(node.value, ast.Name):
                if node.value.id == "os" and node.attr in ("environ", "getenv"):
                    pytest.fail(f"Forbidden env access os.{node.attr} in {py_file.name}")


def test_glm5_indexshare_and_scale_helpers() -> None:
    """Validate IndexShare patterns (Tier-A, 78L, invalid) and MLA scaling."""
    # Tier-A pattern
    tier_a = _make_synthetic_hf_config(
        num_hidden_layers=4,
        indexer_types=["full", "full", "full", "shared"],
        mlp_layer_types=["dense", "dense", "dense", "sparse"],
    )
    idx_types, mlp_types = resolve_glm5_layer_types(tier_a)
    assert idx_types == ["full", "full", "full", "shared"]
    assert mlp_types == ["dense", "dense", "dense", "sparse"]

    # Full 78L pattern
    full_78 = _make_synthetic_hf_config(
        num_hidden_layers=78,
        indexer_types=["full", "full", "full"]
        + ["shared", "shared", "shared", "full"] * 18
        + ["shared", "shared", "shared"],
        mlp_layer_types=["dense"] * 3 + ["sparse"] * 75,
    )
    idx_78, mlp_78 = resolve_glm5_layer_types(full_78)
    assert len(idx_78) == 78 and idx_78.count("full") == 21
    assert len(mlp_78) == 78 and mlp_78.count("dense") == 3

    # Leading "shared" must fail closed
    bad = _make_synthetic_hf_config(num_hidden_layers=2, indexer_types=["shared", "full"])
    with pytest.raises(ValueError, match="indexer_types\\[0\\]"):
        resolve_glm5_layer_types(bad)

    # Scale & theta checks matching GLM-5.3 default config
    glm5_dims = _make_synthetic_hf_config(qk_nope_head_dim=192, qk_rope_head_dim=64)
    assert compute_glm5_mla_scale(glm5_dims) == pytest.approx(256.0**-0.5)
    assert resolve_glm5_rope_theta(glm5_dims) == 8_000_000.0


@pytest.mark.parametrize("fp8_w8a8", [False, True])
def test_glm5_dual_2d_and_3d_weight_loading_and_backends(
    monkeypatch, fp8_w8a8: bool
) -> None:
    """Verify 2D per-expert vs 3D fused loading, IndexShare, FP32 router/weights_proj, & KV specs."""
    from vllm.v1.attention.backend import AttentionCGSupport
    from vllm.v1.kv_cache_interface import MLAAttentionSpec, SparseCacheRole

    from invariant_kernel.integrations.vllm.glm5.attention import (
        Glm5InvariantIndexerBackend,
        Glm5InvariantMetadataBuilder,
        Glm5InvariantSparseMLABackend,
    )
    from invariant_kernel.integrations.vllm.glm5.modeling import GlmMoeDsaForCausalLM

    monkeypatch.setenv("VLLM_BATCH_INVARIANT", "1")

    from vllm.config.compilation import CompilationMode

    hf_cfg = _make_synthetic_hf_config(num_hidden_layers=2)
    vcfg_2d = _make_fake_vllm_config(
        hf_cfg,
        fp8_w8a8=fp8_w8a8,
        fp8_use_ue8m0=True,
        enforce_eager=True,
        compilation_mode=CompilationMode.NONE,
    )
    vcfg_3d = _make_fake_vllm_config(
        hf_cfg,
        fp8_w8a8=fp8_w8a8,
        fp8_use_ue8m0=True,
        enforce_eager=True,
        compilation_mode=CompilationMode.NONE,
    )

    model_2d = GlmMoeDsaForCausalLM(vllm_config=vcfg_2d)
    model_3d = GlmMoeDsaForCausalLM(vllm_config=vcfg_3d)

    # Verify IndexShare structure & backend capabilities
    assert [layer.self_attn.has_indexer for layer in model_2d.model.layers] == [True, False]
    assert model_2d.model.layers[0].self_attn.indexer is not None
    assert model_2d.model.layers[1].self_attn.indexer is None
    # Official HF/VeOmni GlmMoeDsaAttention uses eps=1e-6 for q_a/kv_a layernorms
    # and config.rms_norm_eps (1e-5) for decoder-layer and final norms.
    assert model_2d.model.layers[0].self_attn.mla_norm_eps == 1e-6
    assert model_2d.model.layers[0].rms_norm_eps == hf_cfg.rms_norm_eps
    assert model_2d.model.rms_norm_eps == hf_cfg.rms_norm_eps

    # Verify KV specs & batch-invariance flags
    idx_cache = model_2d.model.layers[0].self_attn.indexer.k_cache
    mla_cache_0 = model_2d.model.layers[0].self_attn.mla_cache
    mla_cache_1 = model_2d.model.layers[1].self_attn.mla_cache
    assert idx_cache.get_attn_backend() is Glm5InvariantIndexerBackend
    assert mla_cache_0.get_attn_backend() is Glm5InvariantSparseMLABackend
    assert Glm5InvariantIndexerBackend.supports_batch_invariance() is True
    assert Glm5InvariantSparseMLABackend.supports_batch_invariance() is True
    assert Glm5InvariantIndexerBackend.is_mla() is True
    assert Glm5InvariantSparseMLABackend.is_mla() is True
    assert Glm5InvariantSparseMLABackend.is_sparse() is True
    assert Glm5InvariantMetadataBuilder._cudagraph_support == AttentionCGSupport.ALWAYS

    idx_spec = idx_cache.get_kv_cache_spec(vcfg_2d)
    mla_spec_0 = mla_cache_0.get_kv_cache_spec(vcfg_2d)
    mla_spec_1 = mla_cache_1.get_kv_cache_spec(vcfg_2d)
    assert isinstance(idx_spec, MLAAttentionSpec)
    assert idx_spec.cache_role == SparseCacheRole.INDEXER
    assert idx_spec.dtype == torch.bfloat16
    assert idx_spec.head_size == hf_cfg.index_head_dim
    assert isinstance(mla_spec_0, MLAAttentionSpec)
    assert mla_spec_0.cache_role == SparseCacheRole.SPARSE
    assert mla_spec_0.dtype == torch.bfloat16
    assert mla_spec_0.head_size == hf_cfg.kv_lora_rank + hf_cfg.qk_rope_head_dim
    assert mla_spec_0 == mla_spec_1  # Uniform spec across full + shared layers

    # Load identical weights in split 2D vs fused 3D format (+ ignored MTP/indexer keys)
    w_2d = _build_synthetic_weights(
        hf_cfg, fused_3d_experts=False, include_extra_ignored=True, seed=99
    )
    w_3d = _build_synthetic_weights(
        hf_cfg, fused_3d_experts=True, include_extra_ignored=True, seed=99
    )
    loaded_2d = model_2d.load_weights(w_2d)
    loaded_3d = model_3d.load_weights(w_3d)
    model_2d.process_weights_after_loading()
    model_3d.process_weights_after_loading()

    assert "model.layers.1.mlp.experts.gate_up_proj" in loaded_2d
    assert "model.layers.1.mlp.experts.down_proj" in loaded_2d
    assert "model.layers.1.mlp.experts.gate_up_proj" in loaded_3d
    assert "model.layers.1.mlp.experts.down_proj" in loaded_3d

    # Exact bitwise identity of MoE routed expert storage between 2D and 3D loads
    exp_2d = model_2d.model.layers[1].mlp.experts
    exp_3d = model_3d.model.layers[1].mlp.experts
    if fp8_w8a8:
        assert torch.equal(exp_2d._w13_fp8.view(torch.uint8), exp_3d._w13_fp8.view(torch.uint8))
        assert torch.equal(exp_2d._w13_scale, exp_3d._w13_scale)
        assert torch.equal(exp_2d._w2_fp8.view(torch.uint8), exp_3d._w2_fp8.view(torch.uint8))
        assert torch.equal(exp_2d._w2_scale, exp_3d._w2_scale)
    else:
        assert torch.equal(exp_2d.gate_up_proj.view(torch.uint16), exp_3d.gate_up_proj.view(torch.uint16))
        assert torch.equal(exp_2d.down_proj.view(torch.uint16), exp_3d.down_proj.view(torch.uint16))

    # Router weight & indexer.weights_proj stay lossless FP32
    assert model_2d.model.layers[1].mlp.gate.weight.dtype is torch.float32
    assert model_2d.model.layers[1].mlp.gate.e_score_correction_bias.dtype is torch.float32
    assert model_2d.model.layers[0].self_attn.indexer.weights_proj.weight.dtype is torch.float32

    # Absorbed W_UK and W_UV exact shapes and values
    attn0 = model_2d.model.layers[0].self_attn
    raw_kvb = attn0.kv_b_proj.weight.view(
        hf_cfg.num_attention_heads,
        hf_cfg.qk_nope_head_dim + hf_cfg.v_head_dim,
        hf_cfg.kv_lora_rank,
    )
    assert torch.equal(attn0._w_uk, raw_kvb[:, : hf_cfg.qk_nope_head_dim, :])
    assert torch.equal(attn0._w_uv, raw_kvb[:, hf_cfg.qk_nope_head_dim :, :].transpose(1, 2))

    # Fixed-address in-place reload preserves W_UK / W_UV / FP8 storage data_ptr
    uk_ptr = attn0._w_uk.data_ptr()
    uv_ptr = attn0._w_uv.data_ptr()
    w13_ptr = (exp_2d._w13_fp8 if fp8_w8a8 else exp_2d.gate_up_proj).data_ptr()
    model_2d.load_weights(w_3d)
    model_2d.process_weights_after_loading()
    assert attn0._w_uk.data_ptr() == uk_ptr
    assert attn0._w_uv.data_ptr() == uv_ptr
    assert (exp_2d._w13_fp8 if fp8_w8a8 else exp_2d.gate_up_proj).data_ptr() == w13_ptr


def test_glm5_install_vllm_config_preserves_stock_class() -> None:
    """install_glm5_vllm_config replaces MODELS_CONFIG_MAP without mutating stock class."""
    from vllm.model_executor.models import config as models_config

    stock_cls = getattr(models_config, "GlmMoeDsaForCausalLM", None)
    assert install_glm5_vllm_config() is True
    assert issubclass(
        models_config.MODELS_CONFIG_MAP["GlmMoeDsaForCausalLM"],
        GlmMoeDsaInvariantConfig,
    )
    if stock_cls is not None:
        assert models_config.MODELS_CONFIG_MAP["GlmMoeDsaForCausalLM"] is not stock_cls


def test_glm5_validate_contract_rejects_non_bfloat16_kv(monkeypatch) -> None:
    """Model constructor contract fails closed on every unsupported GLM-5 rollout config."""
    from vllm.config.compilation import CompilationMode

    monkeypatch.setenv("VLLM_BATCH_INVARIANT", "1")
    hf_cfg = _make_synthetic_hf_config()

    # Valid baseline passes after verify_and_update_config.
    valid_cfg = _make_fake_vllm_config(hf_cfg)
    GlmMoeDsaInvariantConfig.verify_and_update_config(valid_cfg)
    validate_glm5_contract(valid_cfg)

    bad_kv = _make_fake_vllm_config(hf_cfg, cache_dtype="fp8_e4m3")
    with pytest.raises(ValueError, match="bfloat16"):
        validate_glm5_contract(bad_kv)

    bad_quant = _make_fake_vllm_config(hf_cfg, cache_dtype="bfloat16")
    bad_quant.model_config.quantization = "fp8"
    with pytest.raises(ValueError, match="additional_config"):
        validate_glm5_contract(bad_quant)

    with pytest.raises(ValueError, match="pipeline_parallel_size"):
        validate_glm5_contract(_make_fake_vllm_config(hf_cfg, pp_size=2))

    with pytest.raises(ValueError, match="speculative_config"):
        validate_glm5_contract(
            _make_fake_vllm_config(hf_cfg, speculative_config=SimpleNamespace(method="eagle"))
        )

    with pytest.raises(ValueError, match="lora_config"):
        validate_glm5_contract(
            _make_fake_vllm_config(hf_cfg, lora_config=SimpleNamespace(max_loras=1))
        )

    for bad_bs in (0, 12, 24):
        with pytest.raises(ValueError, match="block_size"):
            validate_glm5_contract(_make_fake_vllm_config(hf_cfg, block_size=bad_bs))

    hf_no_shared = _make_synthetic_hf_config()
    hf_no_shared.n_shared_experts = 0
    with pytest.raises(ValueError, match="n_shared_experts"):
        validate_glm5_contract(_make_fake_vllm_config(hf_no_shared))

    hf_tp3 = _make_synthetic_hf_config(num_attention_heads=6)
    with pytest.raises(ValueError, match="tensor_parallel_size"):
        validate_glm5_contract(_make_fake_vllm_config(hf_tp3, tp_size=3))

    # Invalid compilation_config rejections when enforce_eager=False.
    no_comp = _make_fake_vllm_config(hf_cfg)
    no_comp.compilation_config = None
    with pytest.raises(ValueError, match="compilation_config"):
        validate_glm5_contract(no_comp)

    with pytest.raises(ValueError, match="mode=3"):
        validate_glm5_contract(
            _make_fake_vllm_config(hf_cfg, compilation_mode=CompilationMode.NONE)
        )

    with pytest.raises(ValueError, match="backend='inductor'"):
        validate_glm5_contract(_make_fake_vllm_config(hf_cfg, backend="eager"))

    for bad_cg in ("FULL_DECODE_ONLY", "PIECEWISE", "NONE", None):
        with pytest.raises(ValueError, match="FULL_AND_PIECEWISE"):
            validate_glm5_contract(_make_fake_vllm_config(hf_cfg, cudagraph_mode=bad_cg))

    with pytest.raises(ValueError, match="splitting_ops"):
        validate_glm5_contract(_make_fake_vllm_config(hf_cfg, splitting_ops=[]))

    with pytest.raises(ValueError, match="emulate_precision_casts"):
        validate_glm5_contract(
            _make_fake_vllm_config(
                hf_cfg,
                splitting_ops=list(GLM5_SPLITTING_OPS),
                inductor_compile_config={"emulate_precision_casts": False},
            )
        )


@pytest.mark.parametrize("enable_ep", [False, True], ids=["tp2", "ep2"])
def test_glm5_tp_and_ep_weight_sharding_partitions_cleanly(enable_ep: bool) -> None:
    """Verify TP>1 and EP>1 weight slicing partitions full weights with 2D == 3D parity."""
    from invariant_kernel.integrations.vllm.glm5.moe import (
        Glm5InvariantExperts,
        Glm5InvariantLinear,
    )

    gen = torch.Generator(device="cpu").manual_seed(77)
    w_col = torch.randn((256, 256), generator=gen, dtype=torch.bfloat16)
    lin0 = Glm5InvariantLinear(256, 256, shard_mode="column", tp_rank=0, tp_size=2)
    lin1 = Glm5InvariantLinear(256, 256, shard_mode="column", tp_rank=1, tp_size=2)
    lin0.load_weight_tensor(w_col)
    lin1.load_weight_tensor(w_col)
    assert torch.equal(torch.cat((lin0.weight, lin1.weight), dim=0), w_col)

    lin_r0 = Glm5InvariantLinear(256, 256, shard_mode="row", tp_rank=0, tp_size=2)
    lin_r1 = Glm5InvariantLinear(256, 256, shard_mode="row", tp_rank=1, tp_size=2)
    lin_r0.load_weight_tensor(w_col)
    lin_r1.load_weight_tensor(w_col)
    assert torch.equal(torch.cat((lin_r0.weight, lin_r1.weight), dim=1), w_col)

    e_cnt, h, inter = 4, 256, 256
    gates = torch.randn((e_cnt, inter, h), generator=gen, dtype=torch.bfloat16)
    ups = torch.randn((e_cnt, inter, h), generator=gen, dtype=torch.bfloat16)
    downs = torch.randn((e_cnt, h, inter), generator=gen, dtype=torch.bfloat16)
    w13_full = torch.cat((gates, ups), dim=1).contiguous()

    for rank in (0, 1):
        exp_3d = Glm5InvariantExperts(
            e_cnt,
            h,
            inter,
            tp_rank=rank,
            tp_size=2,
            ep_rank=rank,
            ep_size=2,
            enable_ep=enable_ep,
        )
        exp_2d = Glm5InvariantExperts(
            e_cnt,
            h,
            inter,
            tp_rank=rank,
            tp_size=2,
            ep_rank=rank,
            ep_size=2,
            enable_ep=enable_ep,
        )
        exp_3d.load_fused_3d("gate_up_proj", w13_full)
        exp_3d.load_fused_3d("down_proj", downs)
        for eid in range(e_cnt):
            exp_2d.load_per_expert_2d(eid, "gate_proj", gates[eid])
            exp_2d.load_per_expert_2d(eid, "up_proj", ups[eid])
            exp_2d.load_per_expert_2d(eid, "down_proj", downs[eid])
        assert torch.equal(exp_3d.gate_up_proj, exp_2d.gate_up_proj)
        assert torch.equal(exp_3d.down_proj, exp_2d.down_proj)


# ---------------------------------------------------------------------------
# SM100 GPU End-to-End Tests on GLM-5.3-tiny-tierA
# ---------------------------------------------------------------------------


def _require_sm100_and_tier_a() -> None:
    if not torch.cuda.is_available() or torch.cuda.get_device_capability()[0] < 10:
        pytest.skip(SKIP_REASON_SM100)
    if not TIER_A_MODEL_DIR.is_dir():
        pytest.skip(SKIP_REASON_TIER_A)


_GPU_E2E_SCRIPT = r"""
import json
import os
import struct
import sys
import torch
from vllm import LLM, SamplingParams
from vllm.config.compilation import CompilationMode, CUDAGraphMode

model_dir = sys.argv[1]
fp8_w8a8 = sys.argv[2] == "1"

def _f32_bits(val: float) -> int:
    return struct.unpack("<I", struct.pack("<f", float(val)))[0]

llm = LLM(
    model=model_dir,
    dtype="bfloat16",
    kv_cache_dtype="bfloat16",
    tensor_parallel_size=1,
    max_model_len=512,
    gpu_memory_utilization=0.35,
    enforce_eager=False,
    enable_sleep_mode=True,
    compilation_config={
        "mode": 3,
        "cudagraph_mode": "FULL_AND_PIECEWISE",
        "cudagraph_capture_sizes": [1, 2, 4, 8],
    },
    additional_config={"glm5_fp8_w8a8": fp8_w8a8},
)

def _inspect_worker(worker):
    runner = worker.model_runner
    model = runner.get_model()
    vcfg = runner.vllm_config
    return {
        "model_cls": f"{type(model).__module__}.{type(model).__qualname__}",
        "cache_dtype": vcfg.cache_config.cache_dtype,
        "comp_mode": int(vcfg.compilation_config.mode.value),
        "cg_mode": str(vcfg.compilation_config.cudagraph_mode),
        "has_indexer": [layer.self_attn.has_indexer for layer in model.model.layers],
        "fp8_w8a8": model.model._fp8_w8a8,
    }

info = llm.collective_rpc(_inspect_worker)[0]
assert info["model_cls"] == "invariant_kernel.integrations.vllm.glm5.modeling.GlmMoeDsaForCausalLM", info
assert info["cache_dtype"] == "bfloat16", info
assert info["comp_mode"] == int(CompilationMode.VLLM_COMPILE.value), info
assert "FULL_AND_PIECEWISE" in info["cg_mode"], info
assert info["has_indexer"] == [True, True, True, False], info
assert info["fp8_w8a8"] is fp8_w8a8, info

prompts = [
    [1, 15, 42, 128, 7, 91, 203, 55],
    [1, 300, 12, 88, 4096, 17, 63, 19, 250, 77, 11],
    [1, 9, 800, 31, 64],
    [1, 512, 1024, 3, 27, 45, 99, 130, 212, 8, 16, 32, 64, 128],
]
sp = SamplingParams(temperature=0.0, max_tokens=6, logprobs=1, prompt_logprobs=1)

# 1. B=1 vs B=4 exact 0-ULP decode + prompt logprobs
single_outs = [llm.generate([{"prompt_token_ids": p}], sp, use_tqdm=False)[0] for p in prompts]
batch_outs = llm.generate([{"prompt_token_ids": p} for p in prompts], sp, use_tqdm=False)

prompt_diff_bits = 0
decode_diff_bits = 0
for i, (s_out, b_out) in enumerate(zip(single_outs, batch_outs)):
    assert s_out.outputs[0].token_ids == b_out.outputs[0].token_ids, f"req {i} token mismatch"
    for s_lp, b_lp in zip(s_out.prompt_logprobs[1:], b_out.prompt_logprobs[1:]):
        for tid in s_lp:
            if _f32_bits(s_lp[tid].logprob) != _f32_bits(b_lp[tid].logprob):
                prompt_diff_bits += 1
    for s_lp, b_lp in zip(s_out.outputs[0].logprobs, b_out.outputs[0].logprobs):
        for tid in s_lp:
            if _f32_bits(s_lp[tid].logprob) != _f32_bits(b_lp[tid].logprob):
                decode_diff_bits += 1

assert prompt_diff_bits == 0, f"B=1 vs B=4 prompt logprob diff_bits={prompt_diff_bits}"
assert decode_diff_bits == 0, f"B=1 vs B=4 decode logprob diff_bits={decode_diff_bits}"

# 2. P == D parity: prefill(p + [t0]) prompt_logprob(t0) == decode_step(p) logprob(t0)
p0 = prompts[0]
t0 = single_outs[0].outputs[0].token_ids[0]
d_lp0 = single_outs[0].outputs[0].logprobs[0][t0].logprob
prefill_ext = llm.generate([{"prompt_token_ids": p0 + [t0]}], SamplingParams(temperature=0.0, max_tokens=1, prompt_logprobs=1), use_tqdm=False)[0]
p_lp0 = prefill_ext.prompt_logprobs[-1][t0].logprob
pd_diff_bits = int(_f32_bits(d_lp0) != _f32_bits(p_lp0))
assert pd_diff_bits == 0, f"P==D diff: prefill={p_lp0!r} vs decode={d_lp0!r}"

# 3. sleep(2) / wake_up() + VeOmni canonical 3D fused expert weight reload -> 0-ULP bit-exact!
llm.sleep(level=2)
llm.wake_up()

def _reload_fused_3d(worker):
    from pathlib import Path
    import json as _json
    import torch as _torch
    from safetensors import safe_open as _safe_open
    model = worker.model_runner.get_model()
    idx_path = Path(model_dir) / "model.safetensors.index.json"
    idx = _json.loads(idx_path.read_text())
    by_file = {}
    for k, fname in idx["weight_map"].items():
        by_file.setdefault(fname, []).append(k)
    raw = {}
    for fname, keys in by_file.items():
        with _safe_open(str(Path(model_dir) / fname), framework="pt", device="cpu") as f:
            for k in keys:
                raw[k] = f.get_tensor(k)
    # Convert split 2D experts to canonical VeOmni 3D tensors
    e_cnt = model.config.n_routed_experts
    weights_3d = []
    skip_keys = set()
    for L in range(model.config.num_hidden_layers):
        p = f"model.layers.{L}.mlp.experts"
        if f"{p}.0.gate_proj.weight" in raw:
            gates = _torch.stack([raw[f"{p}.{e}.gate_proj.weight"] for e in range(e_cnt)], dim=0)
            ups = _torch.stack([raw[f"{p}.{e}.up_proj.weight"] for e in range(e_cnt)], dim=0)
            downs = _torch.stack([raw[f"{p}.{e}.down_proj.weight"] for e in range(e_cnt)], dim=0)
            weights_3d.append((f"{p}.gate_up_proj", _torch.cat((gates, ups), dim=1).contiguous()))
            weights_3d.append((f"{p}.down_proj", downs.contiguous()))
            for e in range(e_cnt):
                skip_keys.add(f"{p}.{e}.gate_proj.weight")
                skip_keys.add(f"{p}.{e}.up_proj.weight")
                skip_keys.add(f"{p}.{e}.down_proj.weight")
    for k, v in raw.items():
        if k not in skip_keys:
            weights_3d.append((k, v))
    model.load_weights(weights_3d)
    model.process_weights_after_loading()
    return len(weights_3d)

n_reloaded = llm.collective_rpc(_reload_fused_3d)[0]
after_out = llm.generate([{"prompt_token_ids": p0}], sp, use_tqdm=False)[0]
assert after_out.outputs[0].token_ids == single_outs[0].outputs[0].token_ids
reload_diff_bits = sum(
    int(_f32_bits(a[tid].logprob) != _f32_bits(b[tid].logprob))
    for a, b in zip(single_outs[0].outputs[0].logprobs, after_out.outputs[0].logprobs)
    for tid in a
)
assert reload_diff_bits == 0, f"post-sleep/3D-reload diff_bits={reload_diff_bits}"

print(json.dumps({
    "ok": True,
    "info": info,
    "prompt_diff_bits": prompt_diff_bits,
    "decode_diff_bits": decode_diff_bits,
    "pd_diff_bits": pd_diff_bits,
    "reload_diff_bits": reload_diff_bits,
    "n_reloaded": n_reloaded,
}))
"""


@pytest.mark.gpu
@pytest.mark.sm100
@pytest.mark.parametrize("fp8_w8a8", [False, True], ids=["bf16", "fp8_w8a8"])
def test_glm5_tier_a_vllm_compile_full_and_piecewise_0ulp(fp8_w8a8: bool) -> None:
    """Boot Tier-A in vLLM 0.32.0 with VLLM_COMPILE + FULL_AND_PIECEWISE and verify 0-ULP."""
    _require_sm100_and_tier_a()

    env = os.environ.copy()
    env["VLLM_BATCH_INVARIANT"] = "1"
    env["VLLM_WORKER_MULTIPROC_METHOD"] = "spawn"
    env["VLLM_ALLOW_INSECURE_SERIALIZATION"] = "1"
    proc = subprocess.run(
        [sys.executable, "-c", _GPU_E2E_SCRIPT, str(TIER_A_MODEL_DIR), "1" if fp8_w8a8 else "0"],
        env=env,
        capture_output=True,
        text=True,
        timeout=300,
    )
    assert proc.returncode == 0, (
        f"GLM-5.3 vLLM E2E (fp8_w8a8={fp8_w8a8}) failed (rc={proc.returncode}):\n"
        f"STDOUT:\n{proc.stdout[-3000:]}\nSTDERR:\n{proc.stderr[-3000:]}"
    )
    lines = [line for line in proc.stdout.splitlines() if line.strip().startswith("{")]
    assert lines, f"Missing JSON summary in stdout:\n{proc.stdout[-2000:]}"
    payload = json.loads(lines[-1])
    assert payload["ok"] is True
    assert payload["prompt_diff_bits"] == 0
    assert payload["decode_diff_bits"] == 0
    assert payload["pd_diff_bits"] == 0
    assert payload["reload_diff_bits"] == 0


@pytest.mark.gpu
@pytest.mark.sm100
def test_glm5_tier_a_vllm_rejects_fp8_kv_cache() -> None:
    """Confirm vLLM startup fails closed if kv_cache_dtype='fp8' is requested under invariant mode."""
    _require_sm100_and_tier_a()

    script = (
        "import sys; from vllm import LLM; "
        "LLM(model=sys.argv[1], dtype='bfloat16', kv_cache_dtype='fp8', "
        "tensor_parallel_size=1, max_model_len=256, gpu_memory_utilization=0.2)"
    )
    env = os.environ.copy()
    env["VLLM_BATCH_INVARIANT"] = "1"
    proc = subprocess.run(
        [sys.executable, "-c", script, str(TIER_A_MODEL_DIR)],
        env=env,
        capture_output=True,
        text=True,
        timeout=120,
    )
    assert proc.returncode != 0
    combined = proc.stdout + proc.stderr
    assert "bfloat16" in combined, f"Expected fail-closed bfloat16 message, got:\n{combined[-2000:]}"


def test_glm5_model_defers_tp_comm_init_and_refreshes_rope_in_load_weights() -> None:
    """Lock sleep(level=2) safety: TP comm init deferred out of __init__; RoPE refreshed in load_weights."""
    model_py = GLM5_VLLM_DIR / "modeling.py"
    tree = ast.parse(model_py.read_text(encoding="utf-8"))
    cls_node = next(
        n for n in tree.body if isinstance(n, ast.ClassDef) and n.name == "GlmMoeDsaForCausalLM"
    )
    methods = {n.name: n for n in cls_node.body if isinstance(n, ast.FunctionDef)}
    assert {"__init__", "forward", "load_weights"} <= methods.keys()

    def _called_names(fn: ast.FunctionDef) -> set[str]:
        names: set[str] = set()
        for node in ast.walk(fn):
            if isinstance(node, ast.Call):
                if isinstance(node.func, ast.Name):
                    names.add(node.func.id)
                elif isinstance(node.func, ast.Attribute):
                    names.add(node.func.attr)
        return names

    assert "init_model_tp_comm" not in _called_names(methods["__init__"]), (
        "init_model_tp_comm must not be called in __init__ (CuMemAllocator weights pool is unmapped on sleep(2))"
    )
    assert "init_model_tp_comm" in _called_names(methods["forward"])
    assert "refresh_rope_cache" in _called_names(methods["load_weights"])


@pytest.mark.parametrize("num_leaves", [1, 2, 4, 8])
def test_glm5_canonical_bf16_tree_reduce_cpu(num_leaves: int) -> None:
    """Verify canonical BF16 binary-tree reduction bit-matches explicit pairwise reduction on CPU."""
    from invariant_kernel.kernels.glm5.ep_tree import glm5_canonical_bf16_tree_reduce

    gen = torch.Generator(device="cpu").manual_seed(42 + num_leaves)
    partials = [
        (torch.randn((17, 64), generator=gen, dtype=torch.float32) * 0.5).to(torch.bfloat16)
        for _ in range(num_leaves)
    ]
    # Inject +/-0.0 edge cases
    partials[0][0, 0] = torch.tensor(-0.0, dtype=torch.bfloat16)
    got = glm5_canonical_bf16_tree_reduce(partials)

    cur = [p.to(torch.bfloat16) for p in partials]
    while len(cur) > 1:
        cur = [(cur[i].float() + cur[i + 1].float()).to(torch.bfloat16) for i in range(0, len(cur), 2)]
    expected = cur[0]
    assert got.dtype == torch.bfloat16
    assert torch.equal(got.view(torch.uint16), expected.view(torch.uint16))


def test_glm5_comm_reuses_symm_p2p_and_copy_comm_and_fails_closed(monkeypatch) -> None:
    """Verify symm_p2p.py reuses existing SymmP2P/copy comms and fails closed on non-0-ULP paths."""
    from invariant_kernel.integrations.vllm import copy_all_gather, symm_p2p
    from invariant_kernel.integrations.vllm.glm5 import moe as glm5_moe

    # 1. Reuse existing CudaCommunicator._symm_p2p and pynccl copy_comm without reallocating.
    reused_symm = object.__new__(symm_p2p.SymmP2PAllReduce)
    reused_symm.world_size = 4
    reused_symm.disabled = False
    reused_symm.device = torch.device("cpu")
    closed_reused: list[bool] = []
    reused_symm.close = lambda: closed_reused.append(True)

    sentinel_copy_comm = object()
    fake_pynccl = SimpleNamespace(
        available=True,
        disabled=False,
        world_size=4,
        nccl_version=22800,
        device=torch.device("cpu"),
    )
    setattr(fake_pynccl, copy_all_gather.COPY_COMM_ATTR, sentinel_copy_comm)
    fake_dev_comm = SimpleNamespace(
        _symm_p2p=reused_symm,
        pynccl_comm=fake_pynccl,
        device=torch.device("cpu"),
    )
    class _FakeTPGroup:
        def __init__(self) -> None:
            self.world_size = 4
            self.device = torch.device("cpu")
            self.device_group = object()
            self.device_communicator = fake_dev_comm

    fake_tp_group = _FakeTPGroup()

    monkeypatch.setattr(
        symm_p2p,
        "create_copy_nccl_comm",
        lambda *a, **kw: (_ for _ in ()).throw(AssertionError("should reuse existing copy comm")),
    )
    aborted: list[object] = []
    monkeypatch.setattr(
        symm_p2p,
        "abort_copy_nccl_comm",
        lambda _p, c: aborted.append(c),
    )

    state = symm_p2p.ModelTPCommState(fake_tp_group, 4)
    assert state.symm_ar is reused_symm
    assert state._owns_symm_ar is False
    assert state.copy_comm is sentinel_copy_comm
    assert state._owns_copy_comm is False
    # Closing state must NOT close or abort borrowed communicators.
    state.close()
    assert closed_reused == []
    assert aborted == []

    # 2. model_tp_all_reduce_symm fails closed instead of falling back to NCCL.
    cpu_t = torch.ones((2, 16), dtype=torch.bfloat16)
    assert symm_p2p.model_tp_all_reduce_symm(cpu_t, 1, model_label="GLM-5.3") is cpu_t
    assert symm_p2p.model_tp_all_reduce_symm(cpu_t[:0], 4, model_label="GLM-5.3").shape == (0, 16)
    with pytest.raises(RuntimeError, match="tp_size"):
        symm_p2p.model_tp_all_reduce_symm(cpu_t, 3, model_label="GLM-5.3")
    with pytest.raises(RuntimeError, match="CUDA tensor"):
        symm_p2p.model_tp_all_reduce_symm(cpu_t, 4, model_label="GLM-5.3")

    class _FakeCudaTensor(torch.Tensor):
        @property
        def is_cuda(self) -> bool:
            return True

    fake_cuda = torch.ones((2, 16), dtype=torch.bfloat16).as_subclass(_FakeCudaTensor)
    monkeypatch.setattr(symm_p2p, "_get_active_model_tp_comm_state", lambda _tp: None)
    with pytest.raises(RuntimeError, match="unavailable"):
        symm_p2p.model_tp_all_reduce_symm(fake_cuda, 4, model_label="GLM-5.3")

    disabled_state = SimpleNamespace(symm_ar=SimpleNamespace(disabled=True))
    monkeypatch.setattr(symm_p2p, "_get_active_model_tp_comm_state", lambda _tp: disabled_state)
    with pytest.raises(RuntimeError, match="unavailable"):
        symm_p2p.model_tp_all_reduce_symm(fake_cuda, 4, model_label="GLM-5.3")

    rejected_state = SimpleNamespace(
        symm_ar=SimpleNamespace(disabled=False, should_custom_ar=lambda _t: False)
    )
    monkeypatch.setattr(symm_p2p, "_get_active_model_tp_comm_state", lambda _tp: rejected_state)
    with pytest.raises(RuntimeError, match="rejected"):
        symm_p2p.model_tp_all_reduce_symm(fake_cuda, 4, model_label="GLM-5.3")

    ar_seen: list[torch.Tensor] = []
    ok_state = SimpleNamespace(
        symm_ar=SimpleNamespace(
            disabled=False,
            should_custom_ar=lambda _t: True,
            all_reduce=lambda t: ar_seen.append(t) or (t * 2),
        )
    )
    monkeypatch.setattr(symm_p2p, "_get_active_model_tp_comm_state", lambda _tp: ok_state)
    out = symm_p2p.model_tp_all_reduce_symm(fake_cuda, 4, model_label="GLM-5.3")
    assert len(ar_seen) == 1
    assert torch.equal(out, fake_cuda * 2)

    # 3. Glm5InvariantMoE EP reduction fails closed on ep_size != tp_size and reduces routed & shared separately.
    hf_cfg = _make_synthetic_hf_config(n_routed_experts=4, moe_intermediate_size=256)
    moe_mismatch = glm5_moe.Glm5InvariantMoE(
        hf_cfg, tp_rank=0, tp_size=2, ep_rank=0, ep_size=4, enable_ep=True
    )
    with pytest.raises(RuntimeError, match="ep_size == tp_size"):
        moe_mismatch._reduce_ep_and_shared(cpu_t, cpu_t)

    moe_ep2 = glm5_moe.Glm5InvariantMoE(
        hf_cfg, tp_rank=0, tp_size=2, ep_rank=0, ep_size=2, enable_ep=True
    )
    reduce_calls: list[tuple[torch.Tensor, int]] = []
    monkeypatch.setattr(
        glm5_moe,
        "tp_all_reduce",
        lambda t, tp: reduce_calls.append((t.clone(), tp)) or (t * 3),
    )
    r_in = torch.full((2, 16), 1.0, dtype=torch.bfloat16)
    s_in = torch.full((2, 16), 2.0, dtype=torch.bfloat16)
    summed = moe_ep2._reduce_ep_and_shared(r_in, s_in)
    assert len(reduce_calls) == 2
    assert reduce_calls[0][1] == 2 and reduce_calls[1][1] == 2
    assert torch.equal(reduce_calls[0][0], r_in)
    assert torch.equal(reduce_calls[1][0], s_in)
    assert torch.equal(summed, (r_in * 3) + (s_in * 3))

    # n_shared_experts == 0 fails closed in Glm5InvariantMoE.__init__.
    hf_no_shared = _make_synthetic_hf_config()
    hf_no_shared.n_shared_experts = 0
    with pytest.raises(ValueError, match="n_shared_experts"):
        glm5_moe.Glm5InvariantMoE(hf_no_shared)


def test_glm5_operators_fake_tensor_tracing_and_dead_surface_removed() -> None:
    """Every exported GLM-5 custom op traces cleanly with FakeTensorMode and dead ops are removed."""
    from torch._subclasses.fake_tensor import FakeTensorMode
    from vllm.model_executor.models.interfaces import SupportsPP

    from invariant_kernel.integrations.vllm import glm5 as glm5_pkg
    from invariant_kernel.integrations.vllm.glm5 import attention as glm5_attn
    from invariant_kernel.integrations.vllm.glm5 import modeling as glm5_modeling
    from invariant_kernel.integrations.vllm.glm5 import moe as glm5_moe
    from invariant_kernel.integrations.vllm.glm5 import operators as glm5_ops

    # Dead ops & dead APIs must stay deleted.
    for dead_op in (
        "glm5_invariant_layernorm_fp32",
        "glm5_invariant_interleaved_rope",
        "glm5_invariant_weights_proj",
        "glm5_invariant_mla_absorb_q",
        "glm5_invariant_topk_router",
        "glm5_invariant_bf16_routed_moe",
        "glm5_invariant_fp8_routed_moe",
    ):
        assert dead_op not in glm5_ops.__all__
        assert not hasattr(glm5_ops, dead_op)

    assert "forward" not in glm5_attn.Glm5InvariantIndexer.__dict__
    assert "forward" not in glm5_moe.Glm5InvariantTopkRouter.__dict__
    assert "load_weights" not in glm5_moe.Glm5InvariantLinear.__dict__
    assert SupportsPP not in glm5_modeling.GlmMoeDsaForCausalLM.__mro__
    assert not hasattr(glm5_modeling.GlmMoeDsaForCausalLM, "make_empty_intermediate_tensors")
    assert not hasattr(glm5_modeling.GlmMoeDsaForCausalLM, "get_input_embeddings")
    assert "GLM5_ARCHITECTURES" not in glm5_pkg.__all__
    assert "GLM5_MODEL_TYPE" not in glm5_pkg.__all__
    for removed_fp8 in (
        "alloc_fp8_weight_buffers",
        "copy_fp8_slice",
        "init_dummy_fp8_buffers",
        "move_fp8_buffers",
        "quantize_for_fp8_dst",
    ):
        assert removed_fp8 not in glm5_moe.__all__

    # Trace every live op in operators.__all__ under FakeTensorMode.
    m, h, inter, e = 8, 256, 128, 4
    ql, kvl, heads, nope, rope, vdim = 128, 64, 2, 64, 64, 64
    idx_h, idx_d, topk = 4, 128, 32
    with FakeTensorMode():
        x = torch.empty((m, h), dtype=torch.bfloat16)
        res = torch.empty((m, h), dtype=torch.bfloat16)
        w_h = torch.empty((h,), dtype=torch.bfloat16)
        w_lin = torch.empty((inter, h), dtype=torch.bfloat16)
        w_fp8 = torch.empty((inter, h), dtype=torch.float8_e4m3fn)
        s_fp8 = torch.empty((1, 2), dtype=torch.float32)
        w_gu_fp8 = torch.empty((2 * inter, h), dtype=torch.float8_e4m3fn)
        s_gu_fp8 = torch.empty((2, 2), dtype=torch.float32)
        w_dn_fp8 = torch.empty((h, inter), dtype=torch.float8_e4m3fn)
        s_dn_fp8 = torch.empty((2, 1), dtype=torch.float32)
        router_w = torch.empty((e, h), dtype=torch.float32)
        router_b = torch.empty((e,), dtype=torch.float32)
        w13_bf16 = torch.empty((e, 2 * inter, h), dtype=torch.bfloat16)
        w2_bf16 = torch.empty((e, h, inter), dtype=torch.bfloat16)
        w13_fp8 = torch.empty((e, 2 * inter, h), dtype=torch.float8_e4m3fn)
        s13_fp8 = torch.empty((e, 2, 2), dtype=torch.float32)
        w2_fp8 = torch.empty((e, h, inter), dtype=torch.float8_e4m3fn)
        s2_fp8 = torch.empty((e, 2, 1), dtype=torch.float32)
        sh_g = torch.empty((inter, h), dtype=torch.bfloat16)
        sh_u = torch.empty((inter, h), dtype=torch.bfloat16)
        sh_d = torch.empty((h, inter), dtype=torch.bfloat16)

        assert glm5_ops.glm5_invariant_rms_norm(x, w_h, 1e-5).shape == (m, h)
        n_out, r_out = glm5_ops.glm5_invariant_add_rms_norm(x, res, w_h, 1e-5)
        assert n_out.shape == (m, h) and r_out.shape == (m, h)
        assert glm5_ops.glm5_invariant_tp_all_reduce(x, 2).shape == (m, h)
        assert glm5_ops.glm5_invariant_bf16_linear(x, w_lin).shape == (m, inter)
        assert glm5_ops.glm5_invariant_fp8_linear(x, w_fp8, s_fp8, True).shape == (m, inter)
        assert glm5_ops.glm5_invariant_fp8_swiglu_mlp(
            x, w_gu_fp8, s_gu_fp8, w_dn_fp8, s_dn_fp8, True
        ).shape == (m, h)
        assert glm5_ops.glm5_invariant_silu_mul(
            torch.empty((m, inter), dtype=torch.bfloat16),
            torch.empty((m, inter), dtype=torch.bfloat16),
        ).shape == (m, inter)
        assert glm5_ops.glm5_invariant_mla_project_v(
            torch.empty((m, heads, kvl), dtype=torch.bfloat16),
            torch.empty((heads, kvl, vdim), dtype=torch.bfloat16),
        ).shape == (m, heads, vdim)

        assert glm5_ops.glm5_invariant_fp8_complete_moe(
            x, router_w, router_b, w13_fp8, s13_fp8, w2_fp8, s2_fp8,
            w_gu_fp8, s_gu_fp8, w_dn_fp8, s_dn_fp8,
            top_k=2, n_group=1, topk_group=1, routed_scaling_factor=2.5, norm_topk_prob=True,
        ).shape == (m, h)
        rp, sp = glm5_ops.glm5_invariant_fp8_complete_moe_parts(
            x, router_w, router_b, w13_fp8, s13_fp8, w2_fp8, s2_fp8,
            w_gu_fp8, s_gu_fp8, w_dn_fp8, s_dn_fp8,
            top_k=2, n_group=1, topk_group=1, routed_scaling_factor=2.5, norm_topk_prob=True,
        )
        assert rp.shape == (m, h) and sp.shape == (m, h)
        assert glm5_ops.glm5_invariant_bf16_complete_moe(
            x, router_w, router_b, w13_bf16, w2_bf16, sh_g, sh_u, sh_d,
            top_k=2, n_group=1, topk_group=1, routed_scaling_factor=2.5, norm_topk_prob=True,
        ).shape == (m, h)
        rp_b, sp_b = glm5_ops.glm5_invariant_bf16_complete_moe_parts(
            x, router_w, router_b, w13_bf16, w2_bf16, sh_g, sh_u, sh_d,
            top_k=2, n_group=1, topk_group=1, routed_scaling_factor=2.5, norm_topk_prob=True,
        )
        assert rp_b.shape == (m, h) and sp_b.shape == (m, h)

        pos = torch.empty((m,), dtype=torch.int64)
        cos_sin = torch.empty((128, rope), dtype=torch.float32)
        qa_w = torch.empty((ql, h), dtype=torch.bfloat16)
        qa_fp8 = torch.empty((ql, h), dtype=torch.float8_e4m3fn)
        qa_s = torch.empty((1, 2), dtype=torch.float32)
        qa_ln = torch.empty((ql,), dtype=torch.bfloat16)
        qb_w = torch.empty((heads * (nope + rope), ql), dtype=torch.bfloat16)
        qb_fp8 = torch.empty((heads * (nope + rope), ql), dtype=torch.float8_e4m3fn)
        qb_s = torch.empty((2, 1), dtype=torch.float32)
        kva_w = torch.empty((kvl + rope, h), dtype=torch.bfloat16)
        kva_ln = torch.empty((kvl,), dtype=torch.bfloat16)
        w_uk = torch.empty((heads, nope, kvl), dtype=torch.bfloat16)
        idx_wqb = torch.empty((idx_h * idx_d, ql), dtype=torch.bfloat16)
        idx_wk = torch.empty((idx_d, h), dtype=torch.bfloat16)
        idx_knw = torch.empty((idx_d,), dtype=torch.bfloat16)
        idx_knb = torch.empty((idx_d,), dtype=torch.bfloat16)
        idx_ww = torch.empty((idx_h, h), dtype=torch.float32)

        full_fp8 = glm5_ops.glm5_invariant_fp8_attn_prep_full(
            x, pos, cos_sin, qa_fp8, qa_s, qa_ln, qb_fp8, qb_s, kva_w, kva_ln, w_uk,
            idx_wqb, idx_wk, idx_knw, idx_knb, idx_ww,
            num_local_heads=heads, qk_nope_head_dim=nope, qk_rope_head_dim=rope,
            kv_lora_rank=kvl, mla_norm_eps=1e-6, use_ue8m0=True,
            idx_n_heads=idx_h, idx_head_dim=idx_d, idx_k_norm_eps=1e-6, idx_weights_scale=0.5,
        )
        assert [tuple(t.shape) for t in full_fp8] == [
            (m, heads, kvl), (m, heads, rope), (m, kvl), (m, rope),
            (m, idx_h, idx_d), (m, idx_d), (m, idx_h),
        ]
        assert full_fp8[6].dtype is torch.float32

        shared_fp8 = glm5_ops.glm5_invariant_fp8_attn_prep_shared(
            x, pos, cos_sin, qa_fp8, qa_s, qa_ln, qb_fp8, qb_s, kva_w, kva_ln, w_uk,
            num_local_heads=heads, qk_nope_head_dim=nope, qk_rope_head_dim=rope,
            kv_lora_rank=kvl, mla_norm_eps=1e-6, use_ue8m0=True,
        )
        assert [tuple(t.shape) for t in shared_fp8] == [
            (m, heads, kvl), (m, heads, rope), (m, kvl), (m, rope),
        ]

        full_bf16 = glm5_ops.glm5_invariant_bf16_attn_prep_full(
            x, pos, cos_sin, qa_w, qa_ln, qb_w, kva_w, kva_ln, w_uk,
            idx_wqb, idx_wk, idx_knw, idx_knb, idx_ww,
            num_local_heads=heads, qk_nope_head_dim=nope, qk_rope_head_dim=rope,
            kv_lora_rank=kvl, mla_norm_eps=1e-6,
            idx_n_heads=idx_h, idx_head_dim=idx_d, idx_k_norm_eps=1e-6, idx_weights_scale=0.5,
        )
        assert len(full_bf16) == 7

        shared_bf16 = glm5_ops.glm5_invariant_bf16_attn_prep_shared(
            x, pos, cos_sin, qa_w, qa_ln, qb_w, kva_w, kva_ln, w_uk,
            num_local_heads=heads, qk_nope_head_dim=nope, qk_rope_head_dim=rope,
            kv_lora_rank=kvl, mla_norm_eps=1e-6,
        )
        assert len(shared_bf16) == 4

        topk_out = glm5_ops.glm5_invariant_indexer(
            full_bf16[4], full_bf16[5], full_bf16[6], topk, "model.layers.0.self_attn.indexer.k_cache"
        )
        assert topk_out.shape == (m, topk) and topk_out.dtype is torch.int32

        mla_out = glm5_ops.glm5_invariant_sparse_mla(
            full_bf16[0], full_bf16[1], full_bf16[2], full_bf16[3], topk_out,
            "model.layers.0.self_attn.mla",
        )
        assert mla_out.shape == (m, heads, kvl) and mla_out.dtype is torch.bfloat16


def test_glm5_readiness_guards_aux_streams_and_sleep_cleanup(monkeypatch) -> None:
    """Verify _kv_b_ready/_moe_runtime_ready guards, aux-stream threshold, copy_all_gather, and sleep cleanup."""
    from vllm.config.compilation import CompilationMode
    from invariant_kernel.integrations.vllm import (
        copy_all_gather,
        moe_streams,
        sampling_v2,
    )
    from invariant_kernel.integrations.vllm.glm5 import config as glm5_config
    from invariant_kernel.integrations.vllm.glm5.modeling import GlmMoeDsaForCausalLM
    from invariant_kernel.kernels.common.fp8 import quant as fp8_quant

    monkeypatch.setenv("VLLM_BATCH_INVARIANT", "1")
    hf_cfg = _make_synthetic_hf_config(num_hidden_layers=2)
    vcfg = _make_fake_vllm_config(
        hf_cfg, enforce_eager=True, compilation_mode=CompilationMode.NONE
    )
    model = GlmMoeDsaForCausalLM(vllm_config=vcfg)
    attn0 = model.model.layers[0].self_attn
    moe1 = model.model.layers[1].mlp

    # Under torch.compiler.is_compiling() == True, stale readiness flags must fail fast.
    assert attn0._kv_b_ready is False
    assert moe1._moe_runtime_ready is False
    monkeypatch.setattr(torch.compiler, "is_compiling", lambda: True)
    x = torch.zeros((2, hf_cfg.hidden_size), dtype=torch.bfloat16)
    pos = torch.arange(2, dtype=torch.int64)
    cos_sin = torch.zeros((16, hf_cfg.qk_rope_head_dim), dtype=torch.float32)
    with pytest.raises(RuntimeError, match="absorbed attention buffers"):
        attn0(x, pos, cos_sin)
    with pytest.raises(RuntimeError, match="MoE runtime buffers"):
        moe1(x)
    monkeypatch.setattr(torch.compiler, "is_compiling", lambda: False)

    # Direct load_weights refreshes both attention and MoE readiness flags.
    model.load_weights(_build_synthetic_weights(hf_cfg, fused_3d_experts=True))
    assert attn0._kv_b_ready is True
    assert moe1._moe_runtime_ready is True
    assert model.model._rope_cache_ready is True

    # Reject non-None intermediate_tensors cleanly (no SupportsPP).
    with pytest.raises(RuntimeError, match="pipeline parallelism"):
        model(input_ids=torch.zeros((2,), dtype=torch.int64), positions=pos, intermediate_tensors=object())

    # sampling_v2 exports GLM5 symbols and exposes clear_workspace().
    assert "GLM5_V2_SAMPLER_CONFIG" in sampling_v2.__all__
    assert "GLM5_V2_VOCAB_SIZE" in sampling_v2.__all__
    assert sampling_v2.GLM5_V2_VOCAB_SIZE == 154_880

    fake_base = SimpleNamespace(
        use_flashinfer=True,
        sampling_states=SimpleNamespace(temperature=SimpleNamespace(np=None, gpu=None)),
    )
    sampler = sampling_v2.wrap_v2_sampler(fake_base, config="glm5")
    sampler._workspace["k"] = torch.zeros(1)
    pworker = sampling_v2.wrap_v2_prompt_logprobs_worker(
        SimpleNamespace(), config="glm5", sampler=sampler
    )
    pworker._workspace["p"] = torch.zeros(1)

    scratch_cleared: list[bool] = []
    monkeypatch.setattr(fp8_quant, "clear_fp8_stream_scratch", lambda: scratch_cleared.append(True))
    fake_worker = SimpleNamespace(
        model_runner=SimpleNamespace(sampler=sampler, prompt_logprobs_worker=pworker)
    )
    glm5_config._cleanup_glm5_worker_before_sleep(fake_worker)
    assert sampler._workspace == {}
    assert pworker._workspace == {}
    assert scratch_cleared == [True]

    # moe_streams.resolve_aux_stream uses VLLM_SHARED_EXPERTS_STREAM_TOKEN_THRESHOLD (default 256).
    monkeypatch.setenv("VLLM_DISABLE_SHARED_EXPERTS_STREAM", "0")
    monkeypatch.setenv("VLLM_SHARED_EXPERTS_STREAM_TOKEN_THRESHOLD", "256")
    import vllm.utils.torch_utils as vllm_tu

    fake_stream = SimpleNamespace(device=torch.device("cpu"))
    monkeypatch.setattr(vllm_tu, "aux_stream", lambda: fake_stream)
    assert moe_streams.resolve_aux_stream(SimpleNamespace(is_cuda=True, shape=(256, 64))) is fake_stream
    assert moe_streams.resolve_aux_stream(SimpleNamespace(is_cuda=True, shape=(257, 64))) is None

    # run_on_aux_stream sequential path on CPU tensors.
    m_out, a_out = moe_streams.run_on_aux_stream(
        x, main_fn=lambda: x + 1, aux_fn=lambda: x + 2, aux_inputs=(x,)
    )
    assert torch.equal(m_out, x + 1) and torch.equal(a_out, x + 2)

    # copy_all_gather guards.
    assert copy_all_gather.create_copy_nccl_comm(None) is None
    assert copy_all_gather.create_copy_nccl_comm(SimpleNamespace(available=False, disabled=False, world_size=4, nccl_version=22800)) is None
    assert copy_all_gather.create_copy_nccl_comm(SimpleNamespace(available=True, disabled=False, world_size=3, nccl_version=22800)) is None
    assert copy_all_gather.create_copy_nccl_comm(SimpleNamespace(available=True, disabled=False, world_size=4, nccl_version=22700)) is None
    with pytest.raises(RuntimeError, match="NCCL >= 2.28"):
        copy_all_gather.create_copy_nccl_comm(
            SimpleNamespace(available=True, disabled=False, world_size=4, nccl_version=22700),
            strict_version=True,
        )
    fake_pynccl = SimpleNamespace(device=torch.device("cpu"), world_size=2)
    with pytest.raises(RuntimeError, match="extent mismatch"):
        copy_all_gather.run_copy_all_gather(
            fake_pynccl,
            object(),
            torch.empty((3,), dtype=torch.bfloat16),
            torch.empty((2,), dtype=torch.bfloat16),
        )


def _tensor_storage_ptr(tensor: torch.Tensor) -> int:
    return int(tensor.untyped_storage().data_ptr())


@pytest.mark.stack
def test_vllm35_real_discardable_allocations_all_five_fp8_models_and_plugins(
    monkeypatch,
) -> None:
    """End-to-end CPU check against real vLLM 0.35.0 GPUWorker & discardable_allocations."""
    import vllm.envs as vllm_envs
    import vllm.v1.worker.gpu_worker as gw_mod
    from vllm.device_allocator import discardable_allocations
    from vllm.v1.worker.gpu_worker import Worker as RealGPUWorker

    from invariant_kernel.integrations.vllm.fp8_weights import (
        _GPU_WORKER_DISCARDABLE_PATCH_MARKER,
        collect_discardable_weight_storage_ptrs,
        install_fp8_sleep_discardable_patch,
        patch_vllm_gpu_worker_discardable_parameters,
    )
    from invariant_kernel.integrations.vllm.glm5.attention import Glm5InvariantAttention
    from invariant_kernel.integrations.vllm.glm5.moe import (
        Glm5InvariantExperts,
        Glm5InvariantLinear,
        Glm5InvariantMLP,
        Glm5InvariantTopkRouter,
    )
    from invariant_kernel.integrations.vllm.inkling2.attention import (
        Inkling2InvariantAttention,
        Inkling2InvariantConvState,
    )
    from invariant_kernel.integrations.vllm.inkling2.moe import (
        Inkling2InvariantExperts,
        Inkling2InvariantRouter,
    )
    from invariant_kernel.integrations.vllm.inkling2.vision import (
        Inkling2InvariantVisionEncoder,
    )
    from invariant_kernel.integrations.vllm.qwen3_5.modeling import (
        _InvariantFullAttention as Qwen35InvariantFullAttention,
        _InvariantGDN as Qwen35InvariantGDN,
        _InvariantLinear as Qwen35InvariantLinear,
        _InvariantMoE as Qwen35InvariantMoE,
    )
    from invariant_kernel.integrations.vllm.qwen3_8 import tp as q38_tp
    from invariant_kernel.integrations.vllm.qwen3_8.fp8 import (
        convert_linear_to_fp8,
        convert_qwen38_routed_experts_to_fp8,
    )

    # 1. Verify BOTH vLLM plugin families install the patch strictly when VLLM_BATCH_INVARIANT=1.
    for target in ("plugin", "qwen38_tp"):
        class _ProbeWorker(RealGPUWorker):
            pass

        stock_orig = getattr(
            RealGPUWorker._discardable_parameters,
            "__wrapped__",
            RealGPUWorker._discardable_parameters,
        )
        _ProbeWorker._discardable_parameters = stock_orig  # type: ignore[method-assign]
        monkeypatch.setattr(gw_mod, "Worker", _ProbeWorker)

        monkeypatch.setenv("VLLM_BATCH_INVARIANT", "0")
        vllm_envs.__dict__.pop("VLLM_BATCH_INVARIANT", None)
        if target == "plugin":
            plugin.register()
        else:
            q38_tp.register()
        assert not getattr(
            _ProbeWorker._discardable_parameters,
            _GPU_WORKER_DISCARDABLE_PATCH_MARKER,
            False,
        )

        monkeypatch.setenv("VLLM_BATCH_INVARIANT", "1")
        vllm_envs.__dict__.pop("VLLM_BATCH_INVARIANT", None)
        if target == "plugin":
            plugin.register(native_model_provider=True)
        else:
            q38_tp.register()
        assert getattr(
            _ProbeWorker._discardable_parameters,
            _GPU_WORKER_DISCARDABLE_PATCH_MARKER,
            False,
        )
        vllm_envs.__dict__.pop("VLLM_BATCH_INVARIANT", None)

    monkeypatch.undo()
    assert install_fp8_sleep_discardable_patch() is True
    assert install_fp8_sleep_discardable_patch() is True
    assert patch_vllm_gpu_worker_discardable_parameters(RealGPUWorker) is True

    worker = RealGPUWorker.__new__(RealGPUWorker)
    worker.model_config = SimpleNamespace(sleep_preserve_parameter_names=[])
    worker.get_draft_model = lambda: None  # type: ignore[method-assign]
    stock_fn = getattr(
        RealGPUWorker._discardable_parameters,
        "__wrapped__",
        RealGPUWorker._discardable_parameters,
    )

    # 2. GLM-5.3 real modules + real vLLM 0.35 discardable_allocations slab check
    glm_cfg = SimpleNamespace(
        hidden_size=128,
        num_attention_heads=2,
        q_lora_rank=128,
        kv_lora_rank=64,
        qk_nope_head_dim=64,
        qk_rope_head_dim=32,
        v_head_dim=64,
        index_n_heads=2,
        index_head_dim=32,
        index_topk=16,
    )
    glm_vcfg = SimpleNamespace(
        compilation_config=SimpleNamespace(static_forward_context={}),
        cache_config=SimpleNamespace(block_size=16),
    )

    class _Glm5Mini(torch.nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.self_attn = Glm5InvariantAttention(
                glm_cfg,
                glm_vcfg,
                layer_idx=0,
                has_indexer=False,
                fp8_w8a8=True,
                fp8_use_ue8m0=False,
                prefix="layers.0.self_attn",
            )
            self.mlp = Glm5InvariantMLP(128, 128, fp8_w8a8=True, fp8_use_ue8m0=False)
            self.gate = Glm5InvariantTopkRouter(
                128,
                4,
                top_k=2,
                n_group=1,
                topk_group=1,
                routed_scaling_factor=1.0,
                norm_topk_prob=True,
            )
            self.experts = Glm5InvariantExperts(4, 128, 128, fp8_w8a8=True, fp8_use_ue8m0=False)
            self.register_buffer("_rope_cos_sin_cache", torch.ones(64, 32), persistent=False)

    glm_model = _Glm5Mini()
    segments = [
        {
            "address": 0x1000,
            "blocks": [{"state": "active_allocated", "address": _tensor_storage_ptr(glm_model.experts._w13_fp8)}],
        },
        {
            "address": 0x2000,
            "blocks": [{"state": "active_allocated", "address": _tensor_storage_ptr(glm_model.experts._w2_fp8)}],
        },
        {
            "address": 0x3000,
            "blocks": [
                {"state": "active_allocated", "address": _tensor_storage_ptr(glm_model.self_attn.kv_b_proj.weight)},
                {"state": "active_allocated", "address": _tensor_storage_ptr(glm_model.self_attn._w_uk)},
                {"state": "active_allocated", "address": _tensor_storage_ptr(glm_model.self_attn._w_uv)},
                {"state": "active_allocated", "address": _tensor_storage_ptr(glm_model.experts._w13_scale)},
                {"state": "active_allocated", "address": _tensor_storage_ptr(glm_model.experts._w2_scale)},
                {"state": "active_allocated", "address": _tensor_storage_ptr(glm_model.self_attn.q_a_proj._fp8_weight)},
                {"state": "active_allocated", "address": _tensor_storage_ptr(glm_model.self_attn.q_a_proj._fp8_scale)},
                {"state": "active_allocated", "address": _tensor_storage_ptr(glm_model.self_attn.q_b_proj._fp8_weight)},
                {"state": "active_allocated", "address": _tensor_storage_ptr(glm_model.self_attn.q_b_proj._fp8_scale)},
                {"state": "active_allocated", "address": _tensor_storage_ptr(glm_model.self_attn.o_proj._fp8_weight)},
                {"state": "active_allocated", "address": _tensor_storage_ptr(glm_model.self_attn.o_proj._fp8_scale)},
                {"state": "active_allocated", "address": _tensor_storage_ptr(glm_model.mlp._gate_up_fp8)},
                {"state": "active_allocated", "address": _tensor_storage_ptr(glm_model.mlp._gate_up_scale)},
                {"state": "active_allocated", "address": _tensor_storage_ptr(glm_model.mlp.down_proj._fp8_weight)},
                {"state": "active_allocated", "address": _tensor_storage_ptr(glm_model.mlp.down_proj._fp8_scale)},
                {"state": "inactive", "address": 0xDEAD},
            ],
        },
        {
            "address": 0x4000,
            "blocks": [
                {"state": "active_allocated", "address": _tensor_storage_ptr(glm_model.gate.weight)},
                {"state": "active_allocated", "address": _tensor_storage_ptr(glm_model.gate.e_score_correction_bias)},
            ],
        },
        {
            "address": 0x5000,
            "blocks": [{"state": "active_allocated", "address": _tensor_storage_ptr(glm_model._rope_cos_sin_cache)}],
        },
    ]

    class _FakePool:
        def snapshot(self):
            return segments

    pools = {"weights": [(_FakePool(), None)]}
    assert discardable_allocations(pools, stock_fn(worker, glm_model)) == set()
    glm_ptrs = worker._discardable_parameters(glm_model)
    assert discardable_allocations(pools, glm_ptrs) == {0x1000, 0x2000, 0x3000}
    assert _tensor_storage_ptr(glm_model.gate.e_score_correction_bias) not in glm_ptrs
    assert _tensor_storage_ptr(glm_model._rope_cos_sin_cache) not in glm_ptrs

    # Preserving kv_b_proj.weight also preserves derived _w_uk/_w_uv.
    worker.model_config = SimpleNamespace(sleep_preserve_parameter_names=["*kv_b_proj.weight"])
    glm_ptrs_kept_kvb = worker._discardable_parameters(glm_model)
    assert _tensor_storage_ptr(glm_model.self_attn._w_uk) not in glm_ptrs_kept_kvb
    assert _tensor_storage_ptr(glm_model.self_attn._w_uv) not in glm_ptrs_kept_kvb
    assert _tensor_storage_ptr(glm_model.experts._w13_fp8) in glm_ptrs_kept_kvb

    # 3. Inkling-2-Small FP8 experts + attention derived buffer + frozen ViT preservation
    ink_cfg = SimpleNamespace(
        hidden_size=128,
        num_attention_heads=4,
        num_key_value_heads=2,
        head_dim=32,
        d_rel=16,
        sliding_window_size=64,
        rel_extent=64,
        rms_norm_eps=1e-6,
        sconv_kernel_size=4,
    )
    ink_vcfg = SimpleNamespace(
        compilation_config=SimpleNamespace(static_forward_context={}),
        cache_config=SimpleNamespace(block_size=16),
    )

    class _MiniInkling2(torch.nn.Module):
        def __init__(self) -> None:
            super().__init__()
            vision_cfg = SimpleNamespace(
                hidden_size=64,
                num_hidden_layers=1,
                num_attention_heads=4,
                native_patch_size=20,
                adapter_merge_size=2,
                posemb_grid_size=4,
                layer_norm_eps=1e-5,
                intermediate_size=128,
                projection_hidden_dim=64,
                projector_bias=False,
            )
            self.visual = Inkling2InvariantVisionEncoder(vision_cfg, text_hidden_size=128)
            conv_state = Inkling2InvariantConvState(
                num_kv_heads=2,
                head_dim=32,
                hidden_size=128,
                kernel_size=4,
                tp_size=1,
                vllm_config=ink_vcfg,
                prefix="layers.0.conv_state",
                replicate_hidden=True,
            )
            self.attn = Inkling2InvariantAttention(
                ink_cfg,
                ink_vcfg,
                layer_idx=0,
                is_local=True,
                conv_state=conv_state,
                prefix="layers.0.attn",
            )
            self.gate = Inkling2InvariantRouter(128, 4, top_k=2)
            self.experts = Inkling2InvariantExperts(4, 128, 128, fp8_w8a8=True, fp8_use_ue8m0=False)

    ink_model = _MiniInkling2()
    worker.model_config = SimpleNamespace(sleep_preserve_parameter_names=["visual.*"])
    ink_ptrs = worker._discardable_parameters(ink_model)
    for t in (
        ink_model.experts._w13_fp8,
        ink_model.experts._w13_scale,
        ink_model.experts._w2_fp8,
        ink_model.experts._w2_scale,
        ink_model.attn.rel_logits_proj,
        ink_model.attn._rel_logits_proj_t,
        ink_model.gate.weight,
        ink_model.gate.bias,
    ):
        assert t is not None and _tensor_storage_ptr(t) in ink_ptrs
    for _, vp in ink_model.visual.named_parameters():
        assert _tensor_storage_ptr(vp) not in ink_ptrs

    # 4. Qwen3.5 FP8 linear + MoE + FullAttention (_qkv_fp8/scale, inv_freq excluded)
    #    + GDN derived _in_proj_qkvzba_weight
    worker.model_config = SimpleNamespace(sleep_preserve_parameter_names=[])
    q35_lin = Qwen35InvariantLinear(128, 128, fp8_w8a8=True, fp8_use_ue8m0=False)
    q35_vcfg = SimpleNamespace(
        additional_config={"qwen35_fp8_w8a8": True, "qwen35_fp8_use_ue8m0": False},
        scheduler_config=SimpleNamespace(max_num_batched_tokens=64),
        compilation_config=SimpleNamespace(
            cudagraph_capture_sizes=[64],
            static_forward_context={},
        ),
        cache_config=SimpleNamespace(
            block_size=128,
            cache_dtype="bfloat16",
            sliding_window=None,
            calculate_kv_scales=False,
        ),
    )
    q35_moe = Qwen35InvariantMoE(q35_vcfg)

    import invariant_kernel.integrations.vllm.qwen3_5.modeling as q35_mod

    monkeypatch.setattr(q35_mod, "Attention", lambda *a, **kw: torch.nn.Module())
    q35_hf_cfg = SimpleNamespace(
        head_dim=256,
        rms_norm_eps=1e-6,
        rope_parameters={"partial_rotary_factor": 0.25, "rope_type": "default", "rope_theta": 10000000.0},
    )
    q35_full_attn = Qwen35InvariantFullAttention(
        q35_hf_cfg, q35_vcfg, prefix="model.layers.3.self_attn"
    )

    from vllm.platforms import current_platform as _vllm_platform

    def _fake_gdn_super_init(self, *args, **kwargs):
        del args, kwargs
        torch.nn.Module.__init__(self)
        self.in_proj_qkvz = None
        self.in_proj_ba = None
        self.out_proj = None
        self.norm = None

    monkeypatch.setattr(q35_mod.QwenGatedDeltaNetAttention, "__init__", _fake_gdn_super_init)
    monkeypatch.setattr(_vllm_platform, "current_device", lambda: torch.device("cpu"))
    q35_gdn = Qwen35InvariantGDN(
        q35_hf_cfg, q35_vcfg, prefix="model.layers.0.linear_attn"
    )

    q35_bundle = torch.nn.ModuleList([q35_lin, q35_moe, q35_full_attn, q35_gdn])
    q35_ptrs = worker._discardable_parameters(q35_bundle)
    for t in (
        q35_lin._fp8_weight,
        q35_lin._fp8_scale,
        q35_moe._w13_fp8,
        q35_moe._w13_scale,
        q35_moe._w2_fp8,
        q35_moe._w2_scale,
        q35_moe._sgu_fp8,
        q35_moe._sgu_scale,
        q35_moe._sd_fp8,
        q35_moe._sd_scale,
        q35_full_attn._qkv_fp8,
        q35_full_attn._qkv_scale,
        q35_full_attn.o_proj._fp8_weight,
        q35_full_attn.o_proj._fp8_scale,
        q35_gdn._in_proj_qkvzba_weight,
    ):
        assert t is not None and _tensor_storage_ptr(t) in q35_ptrs
    assert _tensor_storage_ptr(q35_full_attn.inv_freq) not in q35_ptrs

    worker.model_config = SimpleNamespace(sleep_preserve_parameter_names=["*in_proj_b.weight"])
    q35_ptrs_kept_gdn = worker._discardable_parameters(q35_bundle)
    assert _tensor_storage_ptr(q35_gdn.in_proj_b.weight) not in q35_ptrs_kept_gdn
    assert _tensor_storage_ptr(q35_gdn._in_proj_qkvzba_weight) not in q35_ptrs_kept_gdn
    assert _tensor_storage_ptr(q35_full_attn._qkv_fp8) in q35_ptrs_kept_gdn
    worker.model_config = SimpleNamespace(sleep_preserve_parameter_names=[])

    # 5 & 6. Qwen3.8 / Qwen4-35B FP8 RoutedExperts + FP8 Linear (with 0-element placeholders)
    from vllm.model_executor.layers.quantization.base_config import QuantizeMethodBase
    from vllm.model_executor.model_loader.reload.layerwise import (
        finalize_layerwise_reload,
        initialize_layerwise_reload,
        record_metadata_for_reloading,
    )

    class _DummyQuantMethod(QuantizeMethodBase):
        def create_weights(self, layer, *args, **kwargs):
            return None

        def apply(self, layer, *args, **kwargs):
            return None

        def process_weights_after_loading(self, layer):
            return None

    q38_experts = torch.nn.Module()
    q38_experts.quant_method = _DummyQuantMethod()
    convert_qwen38_routed_experts_to_fp8(
        q38_experts,
        owner=0,
        local_experts=2,
        use_ue8m0=False,
        global_experts=2,
        hidden_size=128,
        intermediate_size=128,
        device=torch.device("cpu"),
    )
    q38_lin = torch.nn.Module()
    q38_lin.quant_method = _DummyQuantMethod()
    q38_lin.weight = torch.nn.Parameter(
        torch.empty((128, 128), dtype=torch.bfloat16), requires_grad=False
    )
    convert_linear_to_fp8(q38_lin, use_ue8m0=False, device=torch.device("cpu"))

    q38_wrapper = torch.nn.Module()
    q38_wrapper.moe_runner = torch.nn.Module()
    q38_wrapper.moe_runner.routed_experts = q38_experts
    q38_wrapper.proj = q38_lin

    q38_ptrs = worker._discardable_parameters(q38_wrapper)
    for t in (
        q38_experts._w13_fp8,
        q38_experts._w13_scale,
        q38_experts._w2_fp8,
        q38_experts._w2_scale,
        q38_lin._fp8_weight,
        q38_lin._fp8_scale,
    ):
        assert _tensor_storage_ptr(t) in q38_ptrs
    assert 0 not in collect_discardable_weight_storage_ptrs(q38_wrapper)

    worker.model_config = SimpleNamespace(sleep_preserve_parameter_names=["*.w13_weight"])
    q38_ptrs_w13_kept = worker._discardable_parameters(q38_wrapper)
    assert _tensor_storage_ptr(q38_experts._w13_fp8) not in q38_ptrs_w13_kept
    assert _tensor_storage_ptr(q38_experts._w13_scale) not in q38_ptrs_w13_kept
    assert _tensor_storage_ptr(q38_experts._w2_fp8) in q38_ptrs_w13_kept
    assert _tensor_storage_ptr(q38_experts._w2_scale) in q38_ptrs_w13_kept
    assert _tensor_storage_ptr(q38_lin._fp8_weight) in q38_ptrs_w13_kept

    record_metadata_for_reloading(q38_wrapper)
    q38_experts.process_weights_after_loading()
    q38_lin.process_weights_after_loading()
    assert q38_experts._fp8_ready is True and q38_lin._fp8_ready is True

    initialize_layerwise_reload(q38_wrapper)
    list(
        q38_experts.load_weights(
            [
                ("gate_up_proj", torch.randn((2, 256, 128), dtype=torch.bfloat16)),
                ("down_proj", torch.randn((2, 128, 128), dtype=torch.bfloat16)),
            ]
        )
    )
    q38_lin.weight_loader(q38_lin.weight, torch.randn((128, 128), dtype=torch.bfloat16))
    assert q38_experts._fp8_ready is False and q38_lin._fp8_ready is False

    finalize_layerwise_reload(q38_wrapper, SimpleNamespace())
    assert q38_experts._fp8_ready is True and q38_lin._fp8_ready is True
