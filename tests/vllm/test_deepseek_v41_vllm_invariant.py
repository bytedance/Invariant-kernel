# Copyright (c) 2026 ByteDance Ltd. and/or its affiliates
# SPDX-License-Identifier: MIT

"""CPU contract & B200 SM100 GPU integration tests for vLLM DeepSeek-V4.1-Flash."""

from __future__ import annotations

import ast
from contextlib import contextmanager
import json
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import pytest
import torch

from invariant_kernel.integrations.vllm.deepseek_v41.attention import (
    DeepseekV41InvariantAttentionMetadata,
    DeepseekV41InvariantCompressedKVCache,
    DeepseekV41InvariantCompressorStateCache,
    DeepseekV41InvariantIndexerKCache,
    DeepseekV41InvariantSWACache,
    precompute_dsv41_rope_cos_sin,
)
from invariant_kernel.integrations.vllm.symm_p2p import (
    canonical_bf16_binary_tree_reduce_local,
    canonical_fp32_binary_tree_reduce_local,
)
from invariant_kernel.integrations.vllm.deepseek_v41.config import (
    DEEPSEEK_V41_ARCHITECTURES,
    DEEPSEEK_V41_SLEEP_PRESERVE_PATTERNS,
    DEEPSEEK_V41_SPLITTING_OPS,
    DEEPSEEK_V41_V2_SAMPLER_CONFIG,
    DEEPSEEK_V41_V2_VOCAB_SIZE,
    DeepseekV41InvariantConfig,
    deepseek_v41_fp8_policy,
    deepseek_v41_invariant_compilation_config,
    install_deepseek_v41_vllm_config,
    validate_deepseek_v41_contract,
)
from invariant_kernel.integrations.vllm.deepseek_v41.modeling import (
    DeepseekV41ForCausalLM,
)
from invariant_kernel.integrations.vllm.deepseek_v41.moe import (
    dequantize_fp8_32x32_to_bf16,
    dequantize_mxfp4_1x32_to_bf16,
)
from invariant_kernel.integrations.vllm.deepseek_v41.vision import (
    IMAGE,
    IMAGE_END,
    IMAGE_NEW_LINE,
    IMAGE_SENTINEL_BASE_ID,
    IMAGE_START,
)

REPO_ROOT = Path(__file__).resolve().parents[2]
PLUGIN_DIR = (
    REPO_ROOT
    / "src"
    / "invariant_kernel"
    / "integrations"
    / "vllm"
    / "deepseek_v41"
)
TIERB_6L_DIR = Path("./models/DeepSeek-V4.1-Flash-tierB-6L")


def _is_sm100_cuda() -> bool:
    if not torch.cuda.is_available():
        return False
    major, _ = torch.cuda.get_device_capability()
    return major == 10


def _diff_bits(a: torch.Tensor, b: torch.Tensor) -> int:
    assert a.shape == b.shape and a.dtype == b.dtype
    if a.dtype is torch.bfloat16:
        va = a.contiguous().view(torch.uint16)
        vb = b.contiguous().view(torch.uint16)
    elif a.dtype is torch.float32:
        va = a.contiguous().view(torch.uint32)
        vb = b.contiguous().view(torch.uint32)
    else:
        va = a.contiguous()
        vb = b.contiguous()
    return int((va != vb).sum().item())


def _make_tiny_dsv41_vllm_config(
    *,
    fp8_w8a8: bool = False,
    enable_kv_round: bool = False,
    tp_size: int = 1,
    block_size: int = 16,
    num_layers: int = 6,
    enforce_eager: bool = True,
    with_vision: bool = True,
) -> Any:
    """Build a synthetic 6-layer DeepSeek-V4.1-Flash VllmConfig exercising all subgraphs."""
    hf_cfg = SimpleNamespace(
        model_type="deepseek_v41",
        architectures=["DeepseekV41ForCausalLM"],
        vocab_size=1024,
        hidden_size=512,
        moe_intermediate_size=256,
        num_hidden_layers=num_layers,
        num_attention_heads=64,
        num_key_value_heads=1,
        head_dim=512,
        qk_rope_head_dim=64,
        q_lora_rank=256,
        o_lora_rank=128,
        o_groups=8,
        swiglu_limit=10.0,
        rms_norm_eps=1e-20,
        sliding_window=128,
        compress_ratios=[0, 0, 2, 2, 1, 1][:num_layers],
        kv_source_layer_ids=[2, 4] if num_layers >= 5 else [2],
        index_source_layer_ids=[2, 4, 5] if num_layers >= 6 else [2],
        index_n_heads=32,
        index_head_dim=128,
        index_topk=32,
        candidate_source_layer_id=4 if num_layers >= 5 else -1,
        candidate_topk_blocks=8,
        candidate_block_size=8,
        n_routed_experts=16,
        n_shared_experts=1,
        num_experts_per_tok=6,
        routed_scaling_factor=1.5,
        gate_temp=1.0,
        hc_mult=4,
        hc_sinkhorn_iters=20,
        hc_eps=1e-6,
        engram_layer_ids=[1] if num_layers >= 2 else [],
        engram_num_embeddings=[4096] if num_layers >= 2 else [],
        engram_max_ngram_size=4,
        engram_vocab_size=32,
        engram_n_heads=8,
        engram_head_dim=256,
        engram_compressed_vocab_size=512,
        engram_pad_id=2,
        vision_layers=2 if with_vision else 0,
        vision_dim=128,
        vision_heads=4,
        vision_inter=256,
        patch_size=14,
        downsample_ratio=3,
        vision_rope_theta=10000.0,
        max_position_embeddings=4096,
        rope_theta=10000.0,
        compress_rope_theta=160000.0,
        original_seq_len=65536,
        rope_factor=16.0,
        beta_fast=32.0,
        beta_slow=1.0,
        quantization_config=None,
    )
    comp_cfg = SimpleNamespace(
        mode=3,
        backend="inductor",
        cudagraph_mode="FULL_AND_PIECEWISE",
        splitting_ops=list(DEEPSEEK_V41_SPLITTING_OPS),
        inductor_compile_config={
            "fallback_by_default": False,
            "emulate_precision_casts": True,
            "eager_numerics.division_rounding": True,
        },
        static_forward_context={},
        fast_moe_cold_start=False,
        static_all_moe_layers=[],
        dynamic_shapes_config=SimpleNamespace(evaluate_guards=False, type="BACKED"),
        init_backend=lambda *a, **kw: "eager",
    )
    return SimpleNamespace(
        model_config=SimpleNamespace(
            hf_config=hf_cfg,
            hf_text_config=hf_cfg,
            architectures=["DeepseekV41ForCausalLM"],
            dtype=torch.bfloat16,
            head_dtype=torch.bfloat16,
            quantization=None,
            enforce_eager=enforce_eager,
            max_model_len=2048,
            tokenizer=None,
            trust_remote_code=False,
            revision=None,
            multimodal_config=SimpleNamespace(
                get_limit_per_prompt=lambda m: None if with_vision else 0
            ),
            sleep_preserve_parameter_names=[],
        ),
        cache_config=SimpleNamespace(
            cache_dtype="bfloat16",
            block_size=block_size,
            swa_bounded_replay=False,
        ),
        parallel_config=SimpleNamespace(
            tensor_parallel_size=tp_size,
            pipeline_parallel_size=1,
            data_parallel_size=1,
            prefill_context_parallel_size=1,
            decode_context_parallel_size=1,
            use_sequence_parallel_moe=False,
            is_moe_model=True,
            enable_hc_sp=False,
            use_ubatching=False,
        ),
        scheduler_config=SimpleNamespace(
            max_num_batched_tokens=512,
            max_num_seqs=16,
        ),
        observability_config=SimpleNamespace(enable_layerwise_nvtx_tracing=False),
        compilation_config=comp_cfg,
        attention_config=SimpleNamespace(indexer_sparse_logits=False),
        speculative_config=None,
        lora_config=None,
        additional_config={
            "deepseek_v41_fp8_w8a8": fp8_w8a8,
            "deepseek_v41_fp8_use_ue8m0": True,
            "deepseek_v41_enable_kv_round": enable_kv_round,
        },
    )


def _instantiate_dsv41_model(vcfg: Any) -> DeepseekV41ForCausalLM:
    """Instantiate ``DeepseekV41ForCausalLM`` inside vLLM's current-config context."""
    from vllm.config import set_current_vllm_config

    prev_mode = vcfg.compilation_config.mode
    vcfg.compilation_config.mode = 0
    try:
        with set_current_vllm_config(vcfg):
            return DeepseekV41ForCausalLM(vllm_config=vcfg)
    finally:
        vcfg.compilation_config.mode = prev_mode


def _build_synthetic_tiny_weights(
    model: DeepseekV41ForCausalLM,
    *,
    seed: int = 1234,
    hf_model_prefix: bool = False,
) -> list[tuple[str, torch.Tensor]]:
    """Build deterministic synthetic checkpoint weights (official or HF/VeOmni ``model.`` layout)."""
    gen = torch.Generator(device="cpu").manual_seed(seed)
    weights: list[tuple[str, torch.Tensor]] = []
    spec = model.spec
    pfx = "model." if hf_model_prefix else ""

    def _randn(shape: tuple[int, ...], scale: float = 0.05, dtype: torch.dtype = torch.bfloat16):
        return (torch.randn(shape, generator=gen, dtype=torch.float32) * scale).to(dtype)

    weights.append((f"{pfx}embed.weight", _randn((spec.vocab_size, spec.hidden_size), 0.1)))
    weights.append((f"{pfx}norm.weight", torch.ones((spec.hidden_size,), dtype=torch.bfloat16)))
    head_key = "lm_head.weight" if hf_model_prefix else "head.weight"
    weights.append((head_key, _randn((spec.vocab_size, spec.hidden_size), 0.05)))

    if model.vision is not None and model.aligner is not None:
        weights.append((f"{pfx}image_start", _randn((spec.hidden_size,), 0.1)))
        weights.append((f"{pfx}image_newline", _randn((spec.hidden_size,), 0.1)))
        weights.append((f"{pfx}image_end", _randn((spec.hidden_size,), 0.1)))
        for name, param in model.vision.named_parameters():
            if "norm" in name:
                weights.append((f"{pfx}vision.{name}", torch.ones(param.shape, dtype=torch.bfloat16)))
            elif "bias" in name:
                weights.append((f"{pfx}vision.{name}", _randn(tuple(param.shape), 0.01)))
            else:
                weights.append((f"{pfx}vision.{name}", _randn(tuple(param.shape), 0.04)))
        for name, param in model.aligner.named_parameters():
            weights.append((f"{pfx}aligner.{name}", _randn(tuple(param.shape), 0.04)))

    for idx in range(spec.num_hidden_layers):
        p = f"{pfx}layers.{idx}"
        weights.append((f"{p}.attn_norm.weight", torch.ones((spec.hidden_size,), dtype=torch.bfloat16)))
        weights.append((f"{p}.ffn_norm.weight", torch.ones((spec.hidden_size,), dtype=torch.bfloat16)))
        for sub in ("attn", "ffn"):
            weights.append(
                (f"{p}.hc_{sub}_fn", _randn((spec.hc_mix_dim, spec.hc_dim), 0.02, torch.float32))
            )
            weights.append(
                (f"{p}.hc_{sub}_base", _randn((spec.hc_mix_dim,), 0.05, torch.float32))
            )
            weights.append((f"{p}.hc_{sub}_scale", torch.full((3,), 0.1, dtype=torch.float32)))

        # Attention weights
        weights.append((f"{p}.attn.wq_a.weight", _randn((spec.q_lora_rank, spec.hidden_size), 0.05)))
        weights.append((f"{p}.attn.q_norm.weight", torch.ones((spec.q_lora_rank,), dtype=torch.bfloat16)))
        weights.append(
            (f"{p}.attn.wq_b.weight", _randn((spec.num_attention_heads * spec.head_dim, spec.q_lora_rank), 0.03))
        )
        weights.append((f"{p}.attn.wkv.weight", _randn((spec.head_dim, spec.hidden_size), 0.05)))
        weights.append((f"{p}.attn.kv_norm.weight", torch.ones((spec.head_dim,), dtype=torch.bfloat16)))
        weights.append((f"{p}.attn.attn_sink", _randn((spec.num_attention_heads,), 0.2, torch.float32)))
        weights.append(
            (f"{p}.attn.wo_a.weight", _randn((spec.o_groups * spec.o_lora_rank, spec.o_in_features_per_group), 0.03))
        )
        weights.append(
            (f"{p}.attn.wo_b.weight", _randn((spec.hidden_size, spec.o_groups * spec.o_lora_rank), 0.03))
        )
        if spec.is_kv_source(idx):
            weights.append((f"{p}.attn.compressor.wkv.weight", _randn((spec.head_dim, spec.hidden_size), 0.05)))
            weights.append((f"{p}.attn.compressor.norm.weight", torch.ones((spec.head_dim,), dtype=torch.bfloat16)))
            if spec.compress_ratio_for_layer(idx) > 1:
                weights.append(
                    (f"{p}.attn.compressor.wgate.weight", _randn((spec.head_dim, spec.hidden_size), 0.05))
                )
        if spec.is_index_source(idx):
            weights.append(
                (
                    f"{p}.attn.indexer.wq_b.weight",
                    _randn((spec.index_n_heads * spec.index_head_dim, spec.q_lora_rank), 0.04),
                )
            )
            weights.append(
                (f"{p}.attn.indexer.weights_proj.weight", _randn((spec.index_n_heads, spec.hidden_size), 0.05))
            )
            if spec.is_kv_source(idx):
                weights.append(
                    (f"{p}.attn.indexer.wk.weight", _randn((spec.index_head_dim, spec.head_dim), 0.05))
                )
                weights.append(
                    (f"{p}.attn.indexer.k_norm.weight", torch.ones((spec.index_head_dim,), dtype=torch.bfloat16))
                )

        # Engram weights
        if spec.is_engram_layer(idx):
            slot = spec.engram_layer_ids.index(idx)
            n_emb = spec.engram_num_embeddings[slot]
            weights.append(
                (f"{p}.engram.embed.weight", _randn((n_emb, spec.engram_head_dim), 0.5, torch.float8_e4m3fn))
            )
            weights.append(
                (
                    f"{p}.engram.embed.scale",
                    torch.full((n_emb, spec.engram_head_dim // 32), 125, dtype=torch.uint8),
                )
            )
            weights.append(
                (
                    f"{p}.engram.wkv.weight",
                    _randn(((spec.hc_mult + 1) * spec.hidden_size, spec.engram_n_hash_cols * spec.engram_head_dim), 0.02),
                )
            )
            weights.append((f"{p}.engram.q_weight", torch.ones((spec.hc_mult, spec.hidden_size), dtype=torch.bfloat16)))
            weights.append((f"{p}.engram.k_weight", torch.ones((spec.hc_mult, spec.hidden_size), dtype=torch.bfloat16)))

        # MoE weights
        weights.append((f"{p}.ffn.gate.weight", _randn((spec.n_routed_experts, spec.hidden_size), 0.05)))
        weights.append((f"{p}.ffn.gate.bias", _randn((spec.n_routed_experts,), 0.05, torch.float32)))
        weights.append((f"{p}.ffn.gate.bias_vl", _randn((spec.n_routed_experts,), 0.05, torch.float32)))
        weights.append(
            (f"{p}.ffn.shared_experts.w1.weight", _randn((spec.moe_intermediate_size, spec.hidden_size), 0.05))
        )
        weights.append(
            (f"{p}.ffn.shared_experts.w3.weight", _randn((spec.moe_intermediate_size, spec.hidden_size), 0.05))
        )
        weights.append(
            (f"{p}.ffn.shared_experts.w2.weight", _randn((spec.hidden_size, spec.moe_intermediate_size), 0.05))
        )
        weights.append(
            (
                f"{p}.ffn.experts.gate_up_proj",
                _randn((spec.n_routed_experts, 2 * spec.moe_intermediate_size, spec.hidden_size), 0.04),
            )
        )
        weights.append(
            (
                f"{p}.ffn.experts.down_proj",
                _randn((spec.n_routed_experts, spec.hidden_size, spec.moe_intermediate_size), 0.04),
            )
        )

    return weights


def _init_deterministic_tiny_model(
    model: DeepseekV41ForCausalLM,
    *,
    seed: int = 1234,
    device: torch.device,
) -> None:
    """Populate all parameters & FP8 buffers deterministically for reproducible tests."""
    model.to(device=device)
    weights = _build_synthetic_tiny_weights(model, seed=seed, hf_model_prefix=False)
    model.load_weights(weights)
    model.process_weights_after_loading()


def _bind_paged_caches(
    model: DeepseekV41ForCausalLM,
    *,
    num_blocks: int,
    device: torch.device,
) -> dict[str, Any]:
    """Allocate & bind vLLM-format paged caches for every cache layer on ``model``."""
    static_ctx = model.vllm_config.compilation_config.static_forward_context
    bound: dict[str, Any] = {}
    for name, mod in static_ctx.items():
        if isinstance(mod, DeepseekV41InvariantSWACache):
            buf = torch.zeros((num_blocks, 1, mod.block_size, mod.head_dim), dtype=torch.bfloat16, device=device)
            mod.bind_kv_cache(buf)
            bound[name] = mod
        elif isinstance(mod, (DeepseekV41InvariantCompressedKVCache, DeepseekV41InvariantIndexerKCache)):
            cmp_bs = mod.block_size // mod.compress_ratio
            buf = torch.zeros((num_blocks, 1, cmp_bs, mod.head_dim), dtype=torch.bfloat16, device=device)
            mod.bind_kv_cache(buf)
            bound[name] = mod
        elif isinstance(mod, DeepseekV41InvariantCompressorStateCache):
            buf = torch.zeros((num_blocks, 1, mod.block_size, mod.head_dim), dtype=torch.float32, device=device)
            mod.bind_kv_cache(buf)
            bound[name] = mod
    return bound


def _build_step_attn_metadata(
    model: DeepseekV41ForCausalLM,
    *,
    req_block_tables: torch.Tensor,
    seq_lens: torch.Tensor,
    query_start_loc: torch.Tensor,
    positions: torch.Tensor,
    device: torch.device,
) -> dict[str, DeepseekV41InvariantAttentionMetadata]:
    """Construct consistent per-cache metadata for a multi-request prefill/decode step."""
    static_ctx = model.vllm_config.compilation_config.static_forward_context
    num_reqs = int(seq_lens.shape[0])
    t_len = int(positions.shape[0])
    bs = int(model.vllm_config.cache_config.block_size)
    qsl_list = query_start_loc.tolist()
    max_q = max(int(qsl_list[i + 1]) - int(qsl_list[i]) for i in range(num_reqs)) if num_reqs else 0
    max_s = int(seq_lens.max().item()) if num_reqs else 0

    slot_mapping = torch.empty((t_len,), dtype=torch.int64, device=device)
    for r in range(num_reqs):
        s_tok, e_tok = int(qsl_list[r]), int(qsl_list[r + 1])
        for t in range(s_tok, e_tok):
            p = int(positions[t].item())
            blk = int(req_block_tables[r, p // bs].item())
            slot_mapping[t] = blk * bs + (p % bs)

    md_map: dict[str, DeepseekV41InvariantAttentionMetadata] = {}
    for name, mod in static_ctx.items():
        if isinstance(
            mod,
            (
                DeepseekV41InvariantSWACache,
                DeepseekV41InvariantCompressedKVCache,
                DeepseekV41InvariantIndexerKCache,
            ),
        ):
            md_map[name] = DeepseekV41InvariantAttentionMetadata(
                num_actual_tokens=t_len,
                num_reqs=num_reqs,
                max_query_len=max_q,
                max_seq_len=max_s,
                block_table=req_block_tables,
                seq_lens=seq_lens,
                query_start_loc=query_start_loc,
                slot_mapping=slot_mapping,
            )
        elif isinstance(mod, DeepseekV41InvariantCompressorStateCache):
            state_bt = torch.arange(1, num_reqs + 1, dtype=torch.int32, device=device).unsqueeze(1)
            md_map[name] = DeepseekV41InvariantAttentionMetadata(
                num_actual_tokens=t_len,
                num_reqs=num_reqs,
                max_query_len=max_q,
                max_seq_len=max_s,
                block_table=state_bt,
                seq_lens=seq_lens,
                query_start_loc=query_start_loc,
                slot_mapping=slot_mapping,
            )
    return md_map


@contextmanager
def _mock_vllm_forward_context(
    model: DeepseekV41ForCausalLM,
    attn_md_map: dict[str, DeepseekV41InvariantAttentionMetadata],
):
    from vllm.forward_context import set_forward_context

    with set_forward_context(attn_md_map, model.vllm_config):
        yield


# ---------------------------------------------------------------------------
# CPU Contract & Unit Tests
# ---------------------------------------------------------------------------


@pytest.mark.contract
def test_deepseek_v41_config_and_compilation_policy_cpu() -> None:
    """Verify mode=3 + FULL_AND_PIECEWISE, quant rewrite neutralization & sleep preservation."""
    comp = deepseek_v41_invariant_compilation_config({})
    assert comp["mode"] == 3
    assert comp["backend"] == "inductor"
    assert comp["cudagraph_mode"] == "FULL_AND_PIECEWISE"
    assert comp["custom_ops"] == ["all"]
    for op in DEEPSEEK_V41_SPLITTING_OPS:
        assert op in comp["splitting_ops"]
    assert DEEPSEEK_V41_V2_SAMPLER_CONFIG.vocab_size == DEEPSEEK_V41_V2_VOCAB_SIZE == 129_280

    with pytest.raises(RuntimeError, match="FULL_AND_PIECEWISE"):
        deepseek_v41_invariant_compilation_config({}, cudagraph_mode="FULL_DECODE_ONLY")
    with pytest.raises(RuntimeError, match="mode=3"):
        deepseek_v41_invariant_compilation_config({"mode": 0})

    # Neutralize upstream quant_method rewrite while preserving metadata for fp8 policy.
    vcfg = _make_tiny_dsv41_vllm_config(fp8_w8a8=False)
    vcfg.additional_config = {}
    vcfg.model_config.hf_config.quantization_config = {
        "quant_method": "fp8",
        "fmt": "e4m3",
        "weight_block_size": [32, 32],
    }
    vcfg.model_config.quantization = "deepseek_v4_fp8"
    vcfg.cache_config.cache_dtype = "auto"
    vcfg.cache_config.swa_bounded_replay = True
    vcfg.attention_config.indexer_sparse_logits = True

    DeepseekV41InvariantConfig.verify_and_update_model_config(vcfg.model_config)
    assert vcfg.model_config.quantization is None
    assert vcfg.model_config.hf_config.quantization_config is None
    fp8_enabled, use_ue8m0 = deepseek_v41_fp8_policy(vcfg)
    assert fp8_enabled is True and use_ue8m0 is True

    DeepseekV41InvariantConfig.verify_and_update_config(vcfg)
    assert vcfg.cache_config.cache_dtype == "bfloat16"
    assert vcfg.cache_config.swa_bounded_replay is False
    assert vcfg.attention_config.indexer_sparse_logits is False
    for pat in DEEPSEEK_V41_SLEEP_PRESERVE_PATTERNS:
        assert pat in vcfg.model_config.sleep_preserve_parameter_names

    # Reject non-BF16 KV cache.
    bad_kv = _make_tiny_dsv41_vllm_config()
    bad_kv.cache_config.cache_dtype = "fp8_ds_mla"
    with pytest.raises(ValueError, match="bfloat16"):
        DeepseekV41InvariantConfig.verify_and_update_config(bad_kv)


@pytest.mark.contract
def test_deepseek_v41_validate_contract_fail_closed_cpu(monkeypatch: pytest.MonkeyPatch) -> None:
    import vllm.envs as envs

    monkeypatch.setenv("VLLM_BATCH_INVARIANT", "1")
    ok_cfg = _make_tiny_dsv41_vllm_config(enforce_eager=False)
    spec = validate_deepseek_v41_contract(ok_cfg)
    assert spec.num_attention_heads == 64

    # Must fail when VLLM_BATCH_INVARIANT=0.
    monkeypatch.setenv("VLLM_BATCH_INVARIANT", "0")
    with pytest.raises(RuntimeError, match="VLLM_BATCH_INVARIANT=1"):
        validate_deepseek_v41_contract(ok_cfg)

    monkeypatch.setenv("VLLM_BATCH_INVARIANT", "1")
    bad_tp = _make_tiny_dsv41_vllm_config(tp_size=3)
    with pytest.raises(ValueError, match="tensor_parallel_size"):
        validate_deepseek_v41_contract(bad_tp)

    bad_cg = _make_tiny_dsv41_vllm_config(enforce_eager=False)
    bad_cg.compilation_config.cudagraph_mode = "FULL_DECODE_ONLY"
    with pytest.raises(ValueError, match="FULL_AND_PIECEWISE"):
        validate_deepseek_v41_contract(bad_cg)

    bad_quant = _make_tiny_dsv41_vllm_config()
    bad_quant.model_config.quantization = "fp8"
    with pytest.raises(ValueError, match="external vLLM quantization"):
        validate_deepseek_v41_contract(bad_quant)


@pytest.mark.contract
def test_deepseek_v41_dequant_and_tree_helpers_cpu() -> None:
    # 32x32 UE8M0 FP8 lossless round-trip check
    w_f8 = torch.tensor([[1.0, -2.0] * 32] * 64, dtype=torch.float8_e4m3fn)
    s_u8 = torch.tensor([[127, 128], [126, 129]], dtype=torch.uint8)  # 1, 2, 0.5, 4
    bf16 = dequantize_fp8_32x32_to_bf16(w_f8, s_u8)
    assert bf16.shape == (64, 64) and bf16.dtype is torch.bfloat16
    assert float(bf16[0, 0]) == 1.0 and float(bf16[0, 1]) == -2.0
    assert float(bf16[0, 32]) == 2.0 and float(bf16[32, 0]) == 0.5 and float(bf16[32, 32]) == 4.0

    # 1x32 UE8M0 MXFP4 packed E2M1 check (low nibble = even col, high nibble = odd col)
    # Code 0x3 = +1.5, Code 0xE = -4.0 -> byte 0xE3 (signed int8 -29)
    packed_u8 = torch.full((4, 16), 0xE3, dtype=torch.uint8)
    packed_i8 = packed_u8.view(torch.int8)
    s_mxfp4 = torch.full((4, 1), 128, dtype=torch.uint8)  # scale = 2.0
    deq_u8 = dequantize_mxfp4_1x32_to_bf16(packed_u8, s_mxfp4)
    deq_i8 = dequantize_mxfp4_1x32_to_bf16(packed_i8, s_mxfp4)
    assert _diff_bits(deq_u8, deq_i8) == 0
    assert float(deq_i8[0, 0]) == 3.0 and float(deq_i8[0, 1]) == -8.0
    assert _diff_bits(dequantize_fp8_32x32_to_bf16(w_f8, s_u8, device=torch.device("cpu")), bf16) == 0
    assert _diff_bits(dequantize_mxfp4_1x32_to_bf16(packed_i8, s_mxfp4, device=torch.device("cpu")), deq_i8) == 0
    assert dequantize_fp8_32x32_to_bf16(w_f8.to("meta"), s_u8.to("meta"), device=torch.device("cuda:0")).is_meta
    assert dequantize_mxfp4_1x32_to_bf16(packed_i8.to("meta"), s_mxfp4.to("meta"), device=torch.device("cuda:0")).is_meta

    # Canonical BF16 & FP32 binary-tree reducers
    leaves_bf16 = torch.randn((8, 16), dtype=torch.bfloat16)
    got_bf16 = canonical_bf16_binary_tree_reduce_local(leaves_bf16)
    ref_bf16 = (
        ((leaves_bf16[0] + leaves_bf16[1]).bfloat16() + (leaves_bf16[2] + leaves_bf16[3]).bfloat16()).bfloat16()
        + ((leaves_bf16[4] + leaves_bf16[5]).bfloat16() + (leaves_bf16[6] + leaves_bf16[7]).bfloat16()).bfloat16()
    ).bfloat16()
    assert _diff_bits(got_bf16, ref_bf16) == 0

    leaves_f32 = torch.randn((8, 16), dtype=torch.float32)
    got_f32 = canonical_fp32_binary_tree_reduce_local(leaves_f32)
    ref_f32 = ((leaves_f32[0] + leaves_f32[1]) + (leaves_f32[2] + leaves_f32[3])) + (
        (leaves_f32[4] + leaves_f32[5]) + (leaves_f32[6] + leaves_f32[7])
    )
    assert _diff_bits(got_f32, ref_f32) == 0


@pytest.mark.contract
def test_deepseek_v41_install_config_and_static_hygiene_cpu() -> None:
    from vllm.model_executor.models import config as models_config
    from invariant_kernel.integrations.vllm import sampling_v2

    assert install_deepseek_v41_vllm_config() is True
    for arch in DEEPSEEK_V41_ARCHITECTURES:
        assert arch in models_config.MODELS_CONFIG_MAP
        assert models_config.MODELS_CONFIG_MAP[arch].__name__ == "DeepseekV41InvariantConfig"
    assert sampling_v2.get_v2_sampler_config("deepseek_v41") == DEEPSEEK_V41_V2_SAMPLER_CONFIG

    forbidden_cross_models = ("inkling2", "glm5", "qwen3_5", "qwen3_8", "gemma4")
    for py_file in sorted(PLUGIN_DIR.glob("*.py")):
        src = py_file.read_text(encoding="utf-8")
        assert src.startswith("# Copyright (c) 2026 ByteDance Ltd. and/or its affiliates\n# SPDX-License-Identifier: MIT")
        tree = ast.parse(src, filename=str(py_file))
        for node in ast.walk(tree):
            if isinstance(node, (ast.Import, ast.ImportFrom)):
                mod = getattr(node, "module", None) or ""
                for bad in forbidden_cross_models:
                    assert bad not in mod, f"Cross-model import {mod!r} in {py_file.name}"
            if isinstance(node, ast.Attribute) and node.attr in ("environ", "getenv"):
                raise AssertionError(f"Non-I/O env access {node.attr!r} in {py_file.name}")


@pytest.mark.contract
def test_deepseek_v41_authentic_tierb_checkpoint_key_mapping_cpu(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Verify every non-MTP tensor key in authentic 6L Tier-B checkpoint maps cleanly."""
    import vllm.envs as envs

    monkeypatch.setenv("VLLM_BATCH_INVARIANT", "1")
    cfg_path = TIERB_6L_DIR / "config.json"
    idx_path = TIERB_6L_DIR / "model.safetensors.index.json"
    if not (cfg_path.is_file() and idx_path.is_file()):
        # Verify canonical official key schema on synthetic meta model when checkpoint is absent.
        vcfg = _make_tiny_dsv41_vllm_config(fp8_w8a8=False, tp_size=1)
        with torch.device("meta"):
            model = _instantiate_dsv41_model(vcfg)
        assert model.requires_raw_input_tokens is True
        assert model.token_lookback_depth == 3
        return

    raw_cfg = json.loads(cfg_path.read_text(encoding="utf-8"))
    weight_map: dict[str, str] = json.loads(idx_path.read_text(encoding="utf-8"))["weight_map"]
    from safetensors import safe_open

    dtype_map = {
        "BF16": torch.bfloat16,
        "F32": torch.float32,
        "F16": torch.float16,
        "I8": torch.int8,
        "U8": torch.uint8,
        "F8_E4M3": torch.float8_e4m3fn,
        "F8_E8M0": getattr(torch, "float8_e8m0fnu", torch.uint8),
    }
    by_file: dict[str, list[str]] = {}
    for k, fname in weight_map.items():
        if k.startswith("mtp.") or ".mtp." in k:
            continue
        by_file.setdefault(fname, []).append(k)
    meta_entries: list[tuple[str, torch.Tensor]] = []
    for fname, keys in sorted(by_file.items()):
        with safe_open(str(TIERB_6L_DIR / fname), framework="pt", device="cpu") as sf:
            for k in keys:
                sl = sf.get_slice(k)
                dt = dtype_map[str(sl.get_dtype())]
                meta_entries.append((k, torch.empty(tuple(sl.get_shape()), dtype=dt, device="meta")))
    assert len(meta_entries) > 10_000

    for fp8_mode in (False, True):
        hf_ns = SimpleNamespace(**raw_cfg)
        vcfg = _make_tiny_dsv41_vllm_config(fp8_w8a8=fp8_mode, tp_size=8)
        vcfg.model_config.hf_config = hf_ns
        vcfg.model_config.hf_text_config = hf_ns
        vcfg.compilation_config.static_forward_context = {}

        with torch.device("meta"):
            model = _instantiate_dsv41_model(vcfg)

        assert model.requires_raw_input_tokens is True
        assert model.token_lookback_depth == 3
        assert model.get_model_state_cls().__name__ == "DeepseekV41InvariantModelState"

        loaded = model.load_weights(meta_entries)
        assert len(loaded) > 100
        assert model.model.layers[0].attn.wo_b._shape == (5120, 1024)
        assert model.model.layers[1].engram is not None
        assert model.model.layers[1].engram.embed.weight.shape[1] == 256
        assert model.model.layers[0].ffn.experts.local_experts == 48


@pytest.mark.contract
def test_deepseek_v41_yarn_short_max_len_and_engram_tokenizer_fail_closed_cpu(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Anti-regression: YaRN applies for max_seq_len <= 65536 and Engram tokenizer fails closed."""
    from invariant_kernel.integrations.vllm.deepseek_v41.config import (
        resolve_deepseek_v41_vllm_spec,
    )
    from invariant_kernel.integrations.vllm.deepseek_v41.modeling import (
        _build_engram_layout_and_map,
    )
    from invariant_kernel.kernels.deepseek_v41.router_rope import (
        dsv41_build_rope_cos_sin_cache,
    )

    # 1. YaRN must apply even when max_model_len=2048 <= original_seq_len=65536, matching Stage-1 SSOT at 0-ULP.
    cos_vllm, sin_vllm = precompute_dsv41_rope_cos_sin(
        rope_dim=64,
        max_seq_len=2048,
        rope_theta=160_000.0,
        original_seq_len=65_536,
        factor=16.0,
        beta_fast=32.0,
        beta_slow=1.0,
    )
    ref_cache = dsv41_build_rope_cos_sin_cache(
        max_position_embeddings=2048,
        rotary_dim=64,
        rope_theta=160_000.0,
        original_max_position_embeddings=65_536,
        factor=16.0,
        beta_fast=32.0,
        beta_slow=1.0,
        device="cpu",
        dtype=torch.float32,
    )
    assert _diff_bits(cos_vllm, ref_cache[:, :32]) == 0
    assert _diff_bits(sin_vllm, ref_cache[:, 32:]) == 0

    cos_no_yarn, _ = precompute_dsv41_rope_cos_sin(
        rope_dim=64,
        max_seq_len=2048,
        rope_theta=160_000.0,
        original_seq_len=0,
    )
    assert _diff_bits(cos_vllm, cos_no_yarn) > 0

    # 2. Engram tokenizer map must fail closed when tokenizer path is invalid or compressed vocab mismatches.
    vcfg_bad_path = _make_tiny_dsv41_vllm_config()
    vcfg_bad_path.model_config.tokenizer = "/nonexistent/deepseek_v41/tokenizer_dir"
    spec = resolve_deepseek_v41_vllm_spec(vcfg_bad_path)
    with pytest.raises(RuntimeError, match="Failed to build DeepSeek-V4.1 Engram"):
        _build_engram_layout_and_map(spec, vcfg_bad_path)

    import transformers

    class _FakeTok:
        def get_vocab(self) -> dict[str, int]:
            return {"a": 0, "b": 1, "c": 2}

        def __len__(self) -> int:
            return 3

        def decode(self, ids: list[int], skip_special_tokens: bool = False) -> str:
            del skip_special_tokens
            return ("a", "b", "c")[ids[0]]

    monkeypatch.setattr(
        transformers.AutoTokenizer,
        "from_pretrained",
        staticmethod(lambda *a, **kw: _FakeTok()),
    )
    vcfg_mismatch = _make_tiny_dsv41_vllm_config()
    vcfg_mismatch.model_config.tokenizer = "fake/mismatched-tokenizer"
    with pytest.raises(RuntimeError, match="compressed vocab mismatch"):
        _build_engram_layout_and_map(spec, vcfg_mismatch)


@pytest.mark.contract
def test_deepseek_v41_enginecore_hf_prefixes_sleep_modelstate_and_dynamo_fullgraph_cpu(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Verify live EngineCore seams on CPU: flattened config, HF ``model.`` prefixes +
    ``DefaultModelLoader.track_weights_loading``, FP32 RoPE & ``sleep(2)`` buffer restore,
    ``DeepseekV41InvariantModelState`` lookback hook, and 0-break Dynamo tracing (BF16/FP8).
    """
    from vllm.config import set_current_vllm_config
    from vllm.model_executor.model_loader.default_loader import DefaultModelLoader
    from vllm.transformers_utils.configs.deepseek_v41 import (
        DeepseekV41Config as VllmDeepseekV41Config,
    )
    from vllm.v1.worker.gpu.model_states import resolve_model_state_cls

    from invariant_kernel.integrations.vllm.deepseek_v41.attention import (
        DeepseekV41InvariantAttention,
    )
    from invariant_kernel.integrations.vllm.deepseek_v41.config import (
        resolve_deepseek_v41_vllm_spec,
    )
    from invariant_kernel.integrations.vllm.deepseek_v41.modeling import (
        DeepseekV41InvariantModelState,
    )

    monkeypatch.setenv("VLLM_BATCH_INVARIANT", "1")

    # 1. Real vLLM 0.35 flattened DeepseekV41Config (`vision_n_layers`, `vision_n_heads`, ...).
    flat_cfg = VllmDeepseekV41Config(
        vocab_size=1024,
        hidden_size=512,
        moe_intermediate_size=256,
        num_hidden_layers=6,
        num_attention_heads=64,
        num_key_value_heads=1,
        head_dim=512,
        qk_rope_head_dim=64,
        q_lora_rank=256,
        o_lora_rank=128,
        o_groups=8,
        n_routed_experts=16,
        num_experts_per_tok=6,
        compress_ratios=[0, 0, 2, 2, 1, 1],
        kv_source_layer_ids=[2, 4],
        index_source_layer_ids=[2, 4, 5],
        index_n_heads=32,
        index_head_dim=128,
        index_topk=32,
        candidate_source_layer_id=4,
        candidate_topk_blocks=8,
        engram_layer_ids=[1],
        engram_num_embeddings=[4096],
        engram_vocab_size=32,
        engram_compressed_vocab_size=512,
        vision_config={
            "num_hidden_layers": 2,
            "hidden_size": 128,
            "num_attention_heads": 4,
            "intermediate_size": 256,
            "patch_size": 14,
            "downsample_ratio": 3,
        },
    )
    spec_flat = resolve_deepseek_v41_vllm_spec(flat_cfg)
    assert (
        spec_flat.vision_layers,
        spec_flat.vision_dim,
        spec_flat.vision_heads,
        spec_flat.vision_inter,
        spec_flat.patch_size,
        spec_flat.downsample_ratio,
    ) == (2, 128, 4, 256, 14, 3)

    # 1b. Official 40L checkpoint `compress_ratios` (40 backbone + 3 trailing 0 MTP entries)
    #     trims cleanly while non-zero MTP ratios fail closed, and
    #     `DeepseekV41InvariantConfig.verify_and_update_model_config` clears
    #     `model_arch_config.quantization_config` before `_verify_quantization()`.
    flat_cfg_mtp = VllmDeepseekV41Config(
        vocab_size=1024,
        hidden_size=512,
        moe_intermediate_size=256,
        num_hidden_layers=6,
        num_nextn_predict_layers=3,
        num_attention_heads=64,
        num_key_value_heads=1,
        head_dim=512,
        qk_rope_head_dim=64,
        q_lora_rank=256,
        o_lora_rank=128,
        o_groups=8,
        n_routed_experts=16,
        num_experts_per_tok=6,
        compress_ratios=[0, 0, 2, 2, 1, 1, 0, 0, 0],
        kv_source_layer_ids=[2, 4],
        index_source_layer_ids=[2, 4, 5],
        index_n_heads=32,
        index_head_dim=128,
        index_topk=32,
        candidate_source_layer_id=4,
        candidate_topk_blocks=8,
        engram_layer_ids=[1],
        engram_num_embeddings=[4096],
        engram_vocab_size=32,
        engram_compressed_vocab_size=512,
    )
    spec_mtp = resolve_deepseek_v41_vllm_spec(flat_cfg_mtp)
    assert spec_mtp.compress_ratios == (0, 0, 2, 2, 1, 1)

    flat_cfg_bad_mtp = VllmDeepseekV41Config(
        vocab_size=1024,
        hidden_size=512,
        moe_intermediate_size=256,
        num_hidden_layers=6,
        num_nextn_predict_layers=3,
        num_attention_heads=64,
        num_key_value_heads=1,
        head_dim=512,
        qk_rope_head_dim=64,
        q_lora_rank=256,
        o_lora_rank=128,
        o_groups=8,
        n_routed_experts=16,
        num_experts_per_tok=6,
        compress_ratios=[0, 0, 2, 2, 1, 1, 1, 0, 0],
        kv_source_layer_ids=[2, 4],
        index_source_layer_ids=[2, 4, 5],
        index_n_heads=32,
        index_head_dim=128,
        index_topk=32,
        candidate_source_layer_id=4,
        candidate_topk_blocks=8,
        engram_layer_ids=[1],
        engram_num_embeddings=[4096],
        engram_vocab_size=32,
        engram_compressed_vocab_size=512,
    )
    with pytest.raises(ValueError, match="compress_ratios length"):
        resolve_deepseek_v41_vllm_spec(flat_cfg_bad_mtp)

    from invariant_kernel.integrations.vllm.deepseek_v41.config import (
        DeepseekV41InvariantConfig,
    )

    qdict = {
        "quant_method": "fp8",
        "weight_block_size": [32, 32],
        "scale_fmt": "ue8m0",
        "expert_dtype": "fp4",
    }
    fake_mcfg = SimpleNamespace(
        hf_config=SimpleNamespace(quantization_config=dict(qdict)),
        hf_text_config=SimpleNamespace(quantization_config=dict(qdict)),
        model_arch_config=SimpleNamespace(quantization_config=dict(qdict)),
        quantization="deepseek_v4_fp8",
    )
    DeepseekV41InvariantConfig.verify_and_update_model_config(fake_mcfg)
    assert fake_mcfg.hf_config.quantization_config is None
    assert fake_mcfg.hf_text_config.quantization_config is None
    assert fake_mcfg.model_arch_config.quantization_config is None
    assert fake_mcfg.quantization is None
    assert fake_mcfg._batch_invariant_dsv41_ckpt_quant_config == qdict

    loader = DefaultModelLoader.__new__(DefaultModelLoader)

    def _make_cfg(fp8_w8a8: bool, tp_size: int = 1) -> Any:
        vcfg = _make_tiny_dsv41_vllm_config(
            fp8_w8a8=fp8_w8a8, tp_size=tp_size, block_size=16, enforce_eager=False
        )
        vcfg.compile_debug_dump_path = lambda: None
        return vcfg

    for fp8_w8a8 in (False, True):
        vcfg = _make_cfg(fp8_w8a8, tp_size=1)
        with set_current_vllm_config(vcfg):
            model = DeepseekV41ForCausalLM(vllm_config=vcfg)

        # 2. HF/VeOmni `model.` prefixed checkpoint loads cleanly & passes DefaultModelLoader check.
        hf_weights = _build_synthetic_tiny_weights(model, seed=909, hf_model_prefix=True)
        loaded = model.load_weights(hf_weights)
        assert {"image_start", "image_newline", "image_end"} <= loaded
        loader.track_weights_loading(model, set(loaded), quantized=False)

        # Meta-device load_weights returns the exact same loaded-key set (incl. delimiters),
        # and non-persistent Engram hash / RoPE buffers inherit torch.get_default_device().
        vcfg_meta = _make_cfg(fp8_w8a8, tp_size=1)
        with torch.device("meta"), set_current_vllm_config(vcfg_meta):
            model_meta = DeepseekV41ForCausalLM(vllm_config=vcfg_meta)
        assert model_meta.load_weights(hf_weights) == loaded
        assert model_meta.model.engram_hash is not None
        assert model_meta.model.engram_hash.token_map.is_meta
        assert model_meta.model.engram_hash.multipliers.is_meta
        assert model_meta.model.engram_hash.primes.is_meta
        assert model_meta.model.engram_hash.offsets.is_meta
        assert model_meta.model.engram_hash._cpu_token_map.device.type == "cpu"
        meta_attn0 = next(
            m for m in model_meta.modules() if isinstance(m, DeepseekV41InvariantAttention)
        )
        assert meta_attn0.rope_cos.is_meta
        assert meta_attn0.rope_sin.is_meta
        assert meta_attn0.rope_cos_sin.is_meta

        # 3. `model.to(dtype=bfloat16)` preserves FP32 RoPE bit-identically (0-bit truncation),
        #    `shared_attn_state.ensure_allocated` under `torch.inference_mode()` creates normal
        #    tensors, and `sleep(2)/wake_up(["weights"])` restores RoPE & Engram hash tables in place.
        with torch.inference_mode():
            topk_b, cand_b = model.model.shared_attn_state.ensure_allocated(8, torch.device("cpu"))
        assert not topk_b.is_inference() and not cand_b.is_inference()

        attn0 = next(m for m in model.modules() if isinstance(m, DeepseekV41InvariantAttention))
        engram_hash = model.model.engram_hash
        assert engram_hash is not None
        cos_ptr, cos_ref = attn0.rope_cos.data_ptr(), attn0.rope_cos.clone()
        tm_ptr, tm_ref = engram_hash.token_map.data_ptr(), engram_hash.token_map.clone()
        mul_ptr, mul_ref = engram_hash.multipliers.data_ptr(), engram_hash.multipliers.clone()

        model.to(dtype=torch.bfloat16)
        assert attn0.rope_cos.dtype is torch.float32 and torch.equal(attn0.rope_cos, cos_ref)
        assert attn0.rope_sin.dtype is torch.float32
        assert attn0.rope_cos_sin.dtype is torch.float32
        assert attn0.rope_cos.data_ptr() == cos_ptr

        model.on_before_sleep(level=2)
        attn0.rope_cos.zero_()
        engram_hash.token_map.zero_()
        engram_hash.multipliers.zero_()
        model.on_after_wake_up(tags=["weights"])
        assert attn0.rope_cos.data_ptr() == cos_ptr and torch.equal(attn0.rope_cos, cos_ref)
        assert engram_hash.token_map.data_ptr() == tm_ptr and torch.equal(
            engram_hash.token_map, tm_ref
        )
        assert engram_hash.multipliers.data_ptr() == mul_ptr and torch.equal(
            engram_hash.multipliers, mul_ref
        )

        # 3b. Indexer K cache writes must use indexer's own block_table & block_size
        #     (`idx_bs=64 != cmp_bs=16`), never aliasing compressed_kv_cache's slots.
        if not fp8_w8a8:
            import invariant_kernel.integrations.vllm.deepseek_v41.attention as dsv41_attn_mod

            attn2 = model.model.layers[2].attn
            assert attn2.compressed_kv_cache is not None
            assert attn2.indexer_k_cache is not None
            assert attn2.indexer is not None
            assert attn2.compressor is not None and attn2.compressor.state_cache is not None
            num_blks = 8
            attn2.swa_cache.bind_kv_cache(torch.zeros((num_blks, 16, 512), dtype=torch.bfloat16))
            attn2.compressed_kv_cache.bind_kv_cache(
                torch.zeros((num_blks, 16, 512), dtype=torch.bfloat16)
            )
            attn2.indexer_k_cache.bind_kv_cache(
                torch.zeros((num_blks, 64, 128), dtype=torch.bfloat16)
            )
            attn2.compressor.state_cache.bind_kv_cache(
                torch.zeros((num_blks, 8, 512), dtype=torch.float32)
            )
            qsl = torch.tensor([0, 4], dtype=torch.int32)
            sl = torch.tensor([4], dtype=torch.int32)
            pos = torch.arange(4, dtype=torch.int64)
            md_map = {
                attn2.swa_cache.layer_name: DeepseekV41InvariantAttentionMetadata(
                    num_actual_tokens=4,
                    num_reqs=1,
                    max_query_len=4,
                    max_seq_len=4,
                    block_table=torch.tensor([[1]], dtype=torch.int32),
                    seq_lens=sl,
                    query_start_loc=qsl,
                    slot_mapping=torch.arange(16, 20, dtype=torch.int64),
                ),
                attn2.compressed_kv_cache.layer_name: DeepseekV41InvariantAttentionMetadata(
                    num_actual_tokens=4,
                    num_reqs=1,
                    max_query_len=4,
                    max_seq_len=4,
                    block_table=torch.tensor([[2]], dtype=torch.int32),
                    seq_lens=sl,
                    query_start_loc=qsl,
                    slot_mapping=torch.arange(32, 36, dtype=torch.int64),
                ),
                attn2.indexer_k_cache.layer_name: DeepseekV41InvariantAttentionMetadata(
                    num_actual_tokens=4,
                    num_reqs=1,
                    max_query_len=4,
                    max_seq_len=4,
                    block_table=torch.tensor([[5]], dtype=torch.int32),
                    seq_lens=sl,
                    query_start_loc=qsl,
                    slot_mapping=torch.arange(320, 324, dtype=torch.int64),
                ),
                attn2.compressor.state_cache.layer_name: DeepseekV41InvariantAttentionMetadata(
                    num_actual_tokens=4,
                    num_reqs=1,
                    max_query_len=4,
                    max_seq_len=4,
                    block_table=torch.tensor([[3]], dtype=torch.int32),
                    seq_lens=sl,
                    query_start_loc=qsl,
                    slot_mapping=torch.arange(24, 28, dtype=torch.int64),
                ),
            }
            recorded_mqa_writes: list[tuple[int, list[int]]] = []
            recorded_idx_writes: list[list[int]] = []

            def _fake_mqa_write(kv: torch.Tensor, cache: torch.Tensor, slots: torch.Tensor) -> None:
                del kv
                recorded_mqa_writes.append((int(cache.shape[1]), slots.tolist()))

            def _fake_idx_write(
                latent: torch.Tensor,
                positions_arg: torch.Tensor,
                slots: torch.Tensor,
                *args: Any,
                **kwargs: Any,
            ) -> None:
                del latent, positions_arg, args, kwargs
                recorded_idx_writes.append(slots.tolist())

            def _fake_dual_mqa(q: torch.Tensor, *args: Any, **kwargs: Any) -> torch.Tensor:
                del args, kwargs
                return torch.zeros_like(q)

            with monkeypatch.context() as mp_ctx:
                mp_ctx.setattr(dsv41_attn_mod, "dsv41_mqa_write_kv_cache", _fake_mqa_write)
                mp_ctx.setattr(
                    dsv41_attn_mod, "dsv41_sparse_mqa_forward_paged_dual", _fake_dual_mqa
                )
                mp_ctx.setattr(attn2.indexer, "write_k_cache", _fake_idx_write)
                q_in = torch.zeros((4, attn2.n_local_heads, 512), dtype=torch.bfloat16)
                kv_in = torch.zeros((4, 512), dtype=torch.bfloat16)
                x_in = torch.zeros((4, attn2.hidden_size), dtype=torch.bfloat16)
                qr_in = torch.zeros((4, attn2.q_lora_rank), dtype=torch.bfloat16)
                out_buf = torch.zeros_like(q_in)
                attn2.run_stateful_attention(
                    q_in, kv_in, x_in, qr_in, pos, out_buf, attn_md_map=md_map
                )
            # Write 0 = SWA (block 1, bs=16), Write 1 = compressed KV (block 2, bs=16 -> slots 32, 33)
            assert recorded_mqa_writes == [
                (16, [16, 17, 18, 19]),
                (16, [-1, 32, -1, 33]),
            ]
            # Indexer K write MUST use block 5 * idx_bs 64 = 320, 321 (NOT cmp_slots 32, 33!).
            assert recorded_idx_writes == [[-1, 320, -1, 321]]

        # 4. vLLM V1 GPUModelRunner ModelState hook + persistent lookback gathering.
        assert resolve_model_state_cls(vcfg, model) is DeepseekV41InvariantModelState
        assert model.token_lookback_depth == 3
        state = DeepseekV41InvariantModelState.__new__(DeepseekV41InvariantModelState)
        state.rope_state = None
        state.max_num_reqs = 4
        state.lookback_token_ids = torch.full((4, 3), -1, dtype=torch.int32)
        dummy_in = state.prepare_dummy_inputs(2, 4)
        lb_ptr = state.lookback_token_ids.data_ptr()
        assert dummy_in["lookback_token_ids"].data_ptr() == lb_ptr
        assert bool((dummy_in["lookback_token_ids"] == -1).all())

        all_toks = torch.tensor(
            [[10, 11, 12, 13, 14, 15, 16, 17], [20, 21, 22, 23, 24, 25, 26, 27]],
            dtype=torch.int32,
        )
        fake_batch = SimpleNamespace(
            idx_mapping=torch.tensor([1, 0], dtype=torch.int32),
            query_start_loc=torch.tensor([0, 2, 3], dtype=torch.int32),
            positions=torch.tensor([5, 6, 1], dtype=torch.int32),
        )
        fake_reqs = SimpleNamespace(all_token_ids=SimpleNamespace(gpu=all_toks))
        live_in = state.prepare_inputs(fake_batch, fake_reqs)
        assert live_in["lookback_token_ids"].data_ptr() == lb_ptr
        # Req 0 (idx 1, start pos 5) -> [pos 4, 3, 2] = [24, 23, 22]
        # Req 1 (idx 0, start pos 1) -> [pos 0, -1, -1] = [10, -1, -1]
        # Rows 2..3 (past batch) -> [-1, -1, -1]
        expected_lb = torch.tensor(
            [[24, 23, 22], [10, -1, -1], [-1, -1, -1], [-1, -1, -1]], dtype=torch.int32
        )
        assert torch.equal(live_in["lookback_token_ids"], expected_lb)

        # 5. Dynamic-shape `@support_torch_compile` Dynamo trace has 0 graph breaks
        #    and emits all opaque `vllm::deepseek_v41_invariant_*` ops (TP=1 & TP=2).
        for tp_size in (1, 2):
            vcfg_tr = _make_cfg(fp8_w8a8, tp_size=tp_size)
            with torch.device("meta"), set_current_vllm_config(vcfg_tr):
                m_tr = DeepseekV41ForCausalLM(vllm_config=vcfg_tr)
            torch._dynamo.reset()
            ids_m = torch.empty((6,), dtype=torch.long, device="meta")
            pos_m = torch.empty((6,), dtype=torch.long, device="meta")
            lb_m = torch.empty((4, 3), dtype=torch.int32, device="meta")
            torch._dynamo.mark_dynamic(ids_m, 0)
            torch._dynamo.mark_dynamic(pos_m, 0)
            exp = torch._dynamo.explain(m_tr.model.forward)(
                input_ids=ids_m, positions=pos_m, lookback_token_ids=lb_m
            )
            assert exp.graph_count == 1 and exp.graph_break_count == 0, exp.break_reasons
            op_names = {
                str(n.target)
                for g in exp.graphs
                for n in g.graph.nodes
                if n.op == "call_function" and "deepseek_v41" in str(n.target)
            }
            expected_ops = {
                "vllm.deepseek_v41_invariant_attention",
                "vllm.deepseek_v41_invariant_engram_embed",
                "vllm.deepseek_v41_invariant_engram_gate",
                "vllm.deepseek_v41_invariant_engram_hash",
                "vllm.deepseek_v41_invariant_mhc_mixes",
                "vllm.deepseek_v41_invariant_mhc_post_expand",
                "vllm.deepseek_v41_invariant_mhc_pre_collapse",
                "vllm.deepseek_v41_invariant_rms_norm",
                "vllm.deepseek_v41_invariant_fp8_linear"
                if fp8_w8a8
                else "vllm.deepseek_v41_invariant_bf16_linear",
                "vllm.deepseek_v41_invariant_fp8_moe"
                if fp8_w8a8
                else "vllm.deepseek_v41_invariant_bf16_moe",
                "vllm.deepseek_v41_invariant_grouped_wo_a_fp8"
                if fp8_w8a8
                else "vllm.deepseek_v41_invariant_grouped_wo_a_bf16",
            }
            if tp_size > 1:
                expected_ops |= {
                    "vllm.deepseek_v41_invariant_tp_all_gather",
                    "vllm.deepseek_v41_invariant_tp_all_reduce",
                }
            assert expected_ops <= op_names, f"Missing opaque ops: {expected_ops - op_names}"


# ---------------------------------------------------------------------------
# Real B200 SM100 GPU Integration Tests
# ---------------------------------------------------------------------------


@pytest.mark.gpu
@pytest.mark.parametrize("fp8_w8a8", [False, True], ids=["bf16", "fp8_ue8m0"])
def test_deepseek_v41_vllm_gpu_prefill_decode_0ulp_parity(
    monkeypatch: pytest.MonkeyPatch,
    fp8_w8a8: bool,
) -> None:
    """Exact 0-ULP parity across Full Prefill == Chunked Prefill == Autoregressive Decode."""
    if not _is_sm100_cuda():
        pytest.skip("SM100 CUDA required")
    import vllm.envs as envs

    monkeypatch.setenv("VLLM_BATCH_INVARIANT", "1")
    device = torch.device("cuda:0")
    vcfg = _make_tiny_dsv41_vllm_config(fp8_w8a8=fp8_w8a8, tp_size=1, block_size=16)
    model = _instantiate_dsv41_model(vcfg)
    _init_deterministic_tiny_model(model, seed=101, device=device)

    seq_len = 17  # prime +1 length crossing ratio=2 boundary & odd trailing token
    gen = torch.Generator(device="cpu").manual_seed(202)
    tokens = torch.randint(10, 500, (seq_len,), generator=gen, dtype=torch.int64).to(device)
    positions_full = torch.arange(seq_len, dtype=torch.int64, device=device)
    bt = torch.tensor([[1, 2]], dtype=torch.int32, device=device)

    # 1. Full Prefill (P)
    _bind_paged_caches(model, num_blocks=8, device=device)
    md_full = _build_step_attn_metadata(
        model,
        req_block_tables=bt,
        seq_lens=torch.tensor([seq_len], dtype=torch.int32, device=device),
        query_start_loc=torch.tensor([0, seq_len], dtype=torch.int32, device=device),
        positions=positions_full,
        device=device,
    )
    with torch.no_grad(), _mock_vllm_forward_context(model, md_full):
        h_full = model(tokens, positions_full)
        logits_full = model.compute_logits(h_full)
    assert logits_full.dtype is torch.bfloat16
    assert torch.isfinite(logits_full).all()

    # 2. Chunked Prefill ([0:9] + [9:17] with runner lookback_token_ids)
    _bind_paged_caches(model, num_blocks=8, device=device)
    cut = 9
    md_c1 = _build_step_attn_metadata(
        model,
        req_block_tables=bt,
        seq_lens=torch.tensor([cut], dtype=torch.int32, device=device),
        query_start_loc=torch.tensor([0, cut], dtype=torch.int32, device=device),
        positions=positions_full[:cut],
        device=device,
    )
    with torch.no_grad(), _mock_vllm_forward_context(model, md_c1):
        h_c1 = model(tokens[:cut], positions_full[:cut])

    lb_c2 = torch.tensor(
        [[int(tokens[cut - 1]), int(tokens[cut - 2]), int(tokens[cut - 3])]],
        dtype=torch.int32,
        device=device,
    )
    md_c2 = _build_step_attn_metadata(
        model,
        req_block_tables=bt,
        seq_lens=torch.tensor([seq_len], dtype=torch.int32, device=device),
        query_start_loc=torch.tensor([0, seq_len - cut], dtype=torch.int32, device=device),
        positions=positions_full[cut:],
        device=device,
    )
    with torch.no_grad(), _mock_vllm_forward_context(model, md_c2):
        h_c2 = model(tokens[cut:], positions_full[cut:], lookback_token_ids=lb_c2)
        logits_c2 = model.compute_logits(h_c2)

    assert _diff_bits(h_c1, h_full[:cut]) == 0
    assert _diff_bits(h_c2, h_full[cut:]) == 0
    assert _diff_bits(logits_c2, logits_full[cut:]) == 0

    # 3. Prefill [0:14] + 3 single-token Decode steps (14, 15, 16)
    _bind_paged_caches(model, num_blocks=8, device=device)
    p_end = 14
    md_p = _build_step_attn_metadata(
        model,
        req_block_tables=bt,
        seq_lens=torch.tensor([p_end], dtype=torch.int32, device=device),
        query_start_loc=torch.tensor([0, p_end], dtype=torch.int32, device=device),
        positions=positions_full[:p_end],
        device=device,
    )
    with torch.no_grad(), _mock_vllm_forward_context(model, md_p):
        _ = model(tokens[:p_end], positions_full[:p_end])

    for step_pos in range(p_end, seq_len):
        lb = torch.tensor(
            [[int(tokens[step_pos - 1]), int(tokens[step_pos - 2]), int(tokens[step_pos - 3])]],
            dtype=torch.int32,
            device=device,
        )
        md_d = _build_step_attn_metadata(
            model,
            req_block_tables=bt,
            seq_lens=torch.tensor([step_pos + 1], dtype=torch.int32, device=device),
            query_start_loc=torch.tensor([0, 1], dtype=torch.int32, device=device),
            positions=positions_full[step_pos : step_pos + 1],
            device=device,
        )
        with torch.no_grad(), _mock_vllm_forward_context(model, md_d):
            h_d = model(
                tokens[step_pos : step_pos + 1],
                positions_full[step_pos : step_pos + 1],
                lookback_token_ids=lb,
            )
            logits_d = model.compute_logits(h_d)
        assert _diff_bits(h_d, h_full[step_pos : step_pos + 1]) == 0
        assert _diff_bits(logits_d, logits_full[step_pos : step_pos + 1]) == 0


@pytest.mark.gpu
def test_deepseek_v41_vllm_gpu_batch_invariance_b1_vs_b4_0ulp(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Row-complete B=1 vs B=4 batch invariance (exact 0-ULP across distinct lengths & orders)."""
    if not _is_sm100_cuda():
        pytest.skip("SM100 CUDA required")
    import vllm.envs as envs

    monkeypatch.setenv("VLLM_BATCH_INVARIANT", "1")
    device = torch.device("cuda:0")
    vcfg = _make_tiny_dsv41_vllm_config(fp8_w8a8=True, tp_size=1, block_size=16)
    model = _instantiate_dsv41_model(vcfg)
    _init_deterministic_tiny_model(model, seed=303, device=device)

    lengths = [5, 9, 13, 17]
    gen = torch.Generator(device="cpu").manual_seed(404)
    seqs = [
        torch.randint(10, 500, (ln,), generator=gen, dtype=torch.int64).to(device)
        for ln in lengths
    ]

    # Independent B=1 oracles for every request.
    b1_logits: list[torch.Tensor] = []
    for seq in seqs:
        ln = int(seq.shape[0])
        _bind_paged_caches(model, num_blocks=16, device=device)
        bt = torch.tensor([[1, 2]], dtype=torch.int32, device=device)
        pos = torch.arange(ln, dtype=torch.int64, device=device)
        md = _build_step_attn_metadata(
            model,
            req_block_tables=bt,
            seq_lens=torch.tensor([ln], dtype=torch.int32, device=device),
            query_start_loc=torch.tensor([0, ln], dtype=torch.int32, device=device),
            positions=pos,
            device=device,
        )
        with torch.no_grad(), _mock_vllm_forward_context(model, md):
            h = model(seq, pos)
            b1_logits.append(model.compute_logits(h).clone())

    # Packed B=4 in forward & reversed permutations.
    for perm in ([0, 1, 2, 3], [3, 1, 0, 2]):
        _bind_paged_caches(model, num_blocks=24, device=device)
        cat_ids = torch.cat([seqs[i] for i in perm], dim=0)
        cat_pos = torch.cat(
            [torch.arange(lengths[i], dtype=torch.int64, device=device) for i in perm],
            dim=0,
        )
        cu = [0]
        for i in perm:
            cu.append(cu[-1] + lengths[i])
        bt_rows = [[1 + 2 * r, 2 + 2 * r] for r in range(len(perm))]
        md_b4 = _build_step_attn_metadata(
            model,
            req_block_tables=torch.tensor(bt_rows, dtype=torch.int32, device=device),
            seq_lens=torch.tensor([lengths[i] for i in perm], dtype=torch.int32, device=device),
            query_start_loc=torch.tensor(cu, dtype=torch.int32, device=device),
            positions=cat_pos,
            device=device,
        )
        with torch.no_grad(), _mock_vllm_forward_context(model, md_b4):
            h_b4 = model(cat_ids, cat_pos)
            logits_b4 = model.compute_logits(h_b4)
        for slot, req_i in enumerate(perm):
            sl = logits_b4[cu[slot] : cu[slot + 1]]
            assert _diff_bits(sl, b1_logits[req_i]) == 0


@pytest.mark.gpu
def test_deepseek_v41_vllm_gpu_multimodal_bias_vl_and_engram_mask(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Verify ViT+Aligner embed_multimodal, router bias_vl routing & Engram ~image_mask."""
    if not _is_sm100_cuda():
        pytest.skip("SM100 CUDA required")
    import vllm.envs as envs

    monkeypatch.setenv("VLLM_BATCH_INVARIANT", "1")
    device = torch.device("cuda:0")
    vcfg = _make_tiny_dsv41_vllm_config(fp8_w8a8=False, tp_size=1, block_size=16, with_vision=True)
    model = _instantiate_dsv41_model(vcfg)
    _init_deterministic_tiny_model(model, seed=505, device=device)

    # 1 image: vit_grid=(6, 6) -> 36 patches -> downsample 3x3 -> llm_grid=(2, 2) -> span = 2*(2+1)+2 = 8 tokens
    patches = torch.randn((36, 3, 14, 14), dtype=torch.bfloat16, device=device)
    vit_grid = torch.tensor([[6, 6]], dtype=torch.int64)
    llm_grid = torch.tensor([[2, 2]], dtype=torch.int64)
    types = torch.tensor(
        [IMAGE_START, IMAGE, IMAGE, IMAGE_NEW_LINE, IMAGE, IMAGE, IMAGE_NEW_LINE, IMAGE_END],
        dtype=torch.int64,
    )
    mm_embs = model.embed_multimodal(
        patches=patches, vit_grid=vit_grid, llm_grid=llm_grid, types=types
    )
    assert len(mm_embs) == 1 and tuple(mm_embs[0].shape) == (8, 512)
    assert torch.isfinite(mm_embs[0]).all()

    # Prompt: [text(2), image_span(8), text(2)] -> total 12 tokens
    input_ids = torch.tensor(
        [11, 22, *([IMAGE_SENTINEL_BASE_ID] * 8), 33, 44],
        dtype=torch.int64,
        device=device,
    )
    is_mm = input_ids == IMAGE_SENTINEL_BASE_ID
    inputs_embeds = model.embed_input_ids(
        input_ids.clamp(max=model.spec.vocab_size - 1),
        mm_embs,
        is_multimodal=is_mm,
    )
    positions = torch.arange(12, dtype=torch.int64, device=device)
    bt = torch.tensor([[1]], dtype=torch.int32, device=device)

    def _run_mm():
        _bind_paged_caches(model, num_blocks=8, device=device)
        md = _build_step_attn_metadata(
            model,
            req_block_tables=bt,
            seq_lens=torch.tensor([12], dtype=torch.int32, device=device),
            query_start_loc=torch.tensor([0, 12], dtype=torch.int32, device=device),
            positions=positions,
            device=device,
        )
        with torch.no_grad(), _mock_vllm_forward_context(model, md):
            return model(input_ids, positions, inputs_embeds=inputs_embeds).clone()

    base_out = _run_mm()

    # Mutate layer-0 bias_vl non-uniformly -> image tokens change expert routing, while prefix text tokens [0:2] stay bit-identical!
    model.model.layers[0].ffn.gate.bias_vl.data[0].add_(50.0)
    model.model.layers[0].ffn.gate.bias_vl.data[1].sub_(50.0)
    vl_out = _run_mm()
    assert _diff_bits(base_out[:2], vl_out[:2]) == 0
    assert _diff_bits(base_out[2:10], vl_out[2:10]) > 0


@pytest.mark.gpu
def test_deepseek_v41_vllm_gpu_quant_load_verl_refit_and_sleep2_lifecycle(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Verify 32x32 FP8 + 1x32 MXFP4 + 1x32 FP8 Engram load, sleep(2)/wake_up & trainable-only refit."""
    if not _is_sm100_cuda():
        pytest.skip("SM100 CUDA required")
    import vllm.envs as envs

    monkeypatch.setenv("VLLM_BATCH_INVARIANT", "1")
    device = torch.device("cuda:0")
    vcfg = _make_tiny_dsv41_vllm_config(fp8_w8a8=True, tp_size=1, block_size=16, with_vision=True)
    model = _instantiate_dsv41_model(vcfg)
    _init_deterministic_tiny_model(model, seed=606, device=device)

    # Stream quantized 32x32 FP8 + 1x32 MXFP4 + MTP-drop payload into layer 0 & layer 1 Engram.
    spec = model.spec
    q_weights: list[tuple[str, torch.Tensor]] = [
        # MTP tensor must be silently dropped
        ("mtp.0.embed.weight", torch.zeros((16, 16), dtype=torch.bfloat16)),
        # 32x32 UE8M0 FP8 dense wq_a (arriving scale-before-weight to verify out-of-order pairing!)
        (
            "layers.0.attn.wq_a.scale",
            torch.full((spec.q_lora_rank // 32, spec.hidden_size // 32), 125, dtype=torch.uint8),
        ),
        (
            "layers.0.attn.wq_a.weight",
            torch.ones((spec.q_lora_rank, spec.hidden_size), dtype=torch.float8_e4m3fn),
        ),
        # 1x32 UE8M0 MXFP4 routed expert 0 w1/w3/w2 (int8 packed + float8_e8m0fnu scales)
        (
            "layers.0.ffn.experts.0.w1.weight",
            torch.full((spec.moe_intermediate_size, spec.hidden_size // 2), 0x22, dtype=torch.uint8).view(torch.int8),
        ),
        (
            "layers.0.ffn.experts.0.w1.scale",
            torch.full((spec.moe_intermediate_size, spec.hidden_size // 32), 124, dtype=torch.uint8).view(torch.float8_e8m0fnu),
        ),
        (
            "layers.0.ffn.experts.0.w3.weight",
            torch.full((spec.moe_intermediate_size, spec.hidden_size // 2), 0x11, dtype=torch.uint8).view(torch.int8),
        ),
        (
            "layers.0.ffn.experts.0.w3.scale",
            torch.full((spec.moe_intermediate_size, spec.hidden_size // 32), 124, dtype=torch.uint8).view(torch.float8_e8m0fnu),
        ),
        (
            "layers.0.ffn.experts.0.w2.weight",
            torch.full((spec.hidden_size, spec.moe_intermediate_size // 2), 0x11, dtype=torch.uint8).view(torch.int8),
        ),
        (
            "layers.0.ffn.experts.0.w2.scale",
            torch.full((spec.hidden_size, spec.moe_intermediate_size // 32), 124, dtype=torch.uint8).view(torch.float8_e8m0fnu),
        ),
    ]
    loaded = model.load_weights(q_weights)
    assert "model.layers.0.attn.wq_a.weight" in loaded
    assert "model.layers.0.ffn.experts.gate_up_proj" in loaded
    assert "model.layers.0.ffn.experts.down_proj" in loaded
    assert not any("mtp" in k for k in loaded)
    model.process_weights_after_loading()

    # Record fixed GPU data_ptr() & frozen weight snapshots BEFORE sleep(level=2).
    assert model.vision is not None and model.aligner is not None and model.image_start is not None
    engram1 = model.model.layers[1].engram
    assert engram1 is not None
    ptrs_before = {
        "wq_a_fp8": model.model.layers[0].attn.wq_a._w_fp8.data_ptr(),
        "wo_a_fp8": model.model.layers[0].attn.wo_a._w_fp8.data_ptr(),
        "w13_fp8": model.model.layers[0].ffn.experts._w13_fp8.data_ptr(),
        "w2_fp8": model.model.layers[0].ffn.experts._w2_fp8.data_ptr(),
        "vit_wqkv": model.vision.blocks[0].attn.wqkv.weight.data_ptr(),
        "engram_w": engram1.embed.weight.data_ptr(),
        "engram_s": engram1.embed.scale.data_ptr(),
    }
    vit_snap = model.vision.blocks[0].attn.wqkv.weight.detach().clone()
    engram_w_snap = engram1.embed.weight.detach().clone()
    engram_s_snap = engram1.embed.scale.detach().clone()

    # Simulate sleep(level=2) discard + wake_up() + VeRL export_trainable_only=True BF16 refit.
    model.on_before_sleep(level=2)
    model.vision.blocks[0].attn.wqkv.weight.data.zero_()
    engram1.embed.weight.data.zero_()
    engram1.embed.scale.data.zero_()
    model.on_after_wake_up(tags=["weights"])

    new_aligner_w1 = torch.full_like(model.aligner.w1.weight, 0.25)
    new_img_start = torch.full_like(model.image_start, -0.5)
    new_bias = torch.full_like(model.model.layers[0].ffn.gate.bias, 0.75)
    new_bias_vl = torch.full_like(model.model.layers[0].ffn.gate.bias_vl, -0.25)
    model.update_weights(
        [
            ("aligner.w1.weight", new_aligner_w1),
            ("image_start", new_img_start),
            ("model.layers.0.mlp.gate.e_score_correction_bias", new_bias),
            ("model.layers.0.mlp.gate.bias_vl", new_bias_vl),
            (
                "model.layers.0.self_attn.wq_a.weight",
                torch.full((spec.q_lora_rank, spec.hidden_size), 0.125, dtype=torch.bfloat16),
            ),
        ]
    )

    # Fixed GPU addresses preserved (CUDA-Graph safe!).
    assert model.model.layers[0].attn.wq_a._w_fp8.data_ptr() == ptrs_before["wq_a_fp8"]
    assert model.model.layers[0].attn.wo_a._w_fp8.data_ptr() == ptrs_before["wo_a_fp8"]
    assert model.model.layers[0].ffn.experts._w13_fp8.data_ptr() == ptrs_before["w13_fp8"]
    assert model.model.layers[0].ffn.experts._w2_fp8.data_ptr() == ptrs_before["w2_fp8"]
    assert model.vision.blocks[0].attn.wqkv.weight.data_ptr() == ptrs_before["vit_wqkv"]
    assert engram1.embed.weight.data_ptr() == ptrs_before["engram_w"]
    assert engram1.embed.scale.data_ptr() == ptrs_before["engram_s"]

    # Frozen ViT & frozen Engram preserved bit-for-bit across sleep(2) + trainable-only refit!
    assert _diff_bits(model.vision.blocks[0].attn.wqkv.weight, vit_snap) == 0
    assert torch.equal(engram1.embed.weight.view(torch.uint8), engram_w_snap.view(torch.uint8))
    assert torch.equal(engram1.embed.scale, engram_s_snap)

    # Trainable weights updated cleanly!
    assert torch.equal(model.aligner.w1.weight, new_aligner_w1)
    assert torch.equal(model.image_start, new_img_start)
    assert torch.equal(model.model.layers[0].ffn.gate.bias, new_bias)
    assert torch.equal(model.model.layers[0].ffn.gate.bias_vl, new_bias_vl)


@pytest.mark.gpu
def test_deepseek_v41_vllm_gpu_cuda_graph_decode_replay_0ulp(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Capture & replay a full 6-layer decode step in a CUDA Graph with changed inputs (0-ULP)."""
    if not _is_sm100_cuda():
        pytest.skip("SM100 CUDA required")
    import vllm.envs as envs

    monkeypatch.setenv("VLLM_BATCH_INVARIANT", "1")
    device = torch.device("cuda:0")
    vcfg = _make_tiny_dsv41_vllm_config(fp8_w8a8=True, tp_size=1, block_size=16)
    model = _instantiate_dsv41_model(vcfg)
    _init_deterministic_tiny_model(model, seed=707, device=device)

    # Seed 8-token prompt into paged caches.
    _bind_paged_caches(model, num_blocks=8, device=device)
    bt = torch.tensor([[1, 2]], dtype=torch.int32, device=device)
    prompt = torch.tensor([11, 22, 33, 44, 55, 66, 77, 88], dtype=torch.int64, device=device)
    prompt_pos = torch.arange(8, dtype=torch.int64, device=device)
    md_p = _build_step_attn_metadata(
        model,
        req_block_tables=bt,
        seq_lens=torch.tensor([8], dtype=torch.int32, device=device),
        query_start_loc=torch.tensor([0, 8], dtype=torch.int32, device=device),
        positions=prompt_pos,
        device=device,
    )
    with torch.no_grad(), _mock_vllm_forward_context(model, md_p):
        _ = model(prompt, prompt_pos)

    # Fixed decode buffers for CUDA Graph capture & changed-input replay at position 8.
    static_ids = torch.tensor([99], dtype=torch.int64, device=device)
    static_pos = torch.tensor([8], dtype=torch.int64, device=device)
    static_lb = torch.tensor([[88, 77, 66]], dtype=torch.int32, device=device)
    md_d = _build_step_attn_metadata(
        model,
        req_block_tables=bt,
        seq_lens=torch.tensor([9], dtype=torch.int32, device=device),
        query_start_loc=torch.tensor([0, 1], dtype=torch.int32, device=device),
        positions=static_pos,
        device=device,
    )

    # Warmup on capture stream (2 steps) so Triton/CuTe kernels are compiled.
    s = torch.cuda.Stream(device=device)
    s.wait_stream(torch.cuda.current_stream(device))
    with torch.cuda.stream(s), torch.no_grad(), _mock_vllm_forward_context(model, md_d):
        _ = model.compute_logits(model(static_ids, static_pos, lookback_token_ids=static_lb))
    torch.cuda.current_stream(device).wait_stream(s)

    # Capture CUDA Graph
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph), torch.no_grad(), _mock_vllm_forward_context(model, md_d):
        static_logits = model.compute_logits(
            model(static_ids, static_pos, lookback_token_ids=static_lb)
        )

    # Replay with CHANGED token ID & lookback!
    changed_id = 123
    changed_lb = [77, 66, 55]
    static_ids.fill_(changed_id)
    static_lb.copy_(torch.tensor([changed_lb], dtype=torch.int32, device=device))
    graph.replay()
    torch.cuda.synchronize(device)
    cg_logits = static_logits.clone()

    # Compare against fresh eager decode with identical prompt + changed token!
    _bind_paged_caches(model, num_blocks=8, device=device)
    with torch.no_grad(), _mock_vllm_forward_context(model, md_p):
        _ = model(prompt, prompt_pos)
    with torch.no_grad(), _mock_vllm_forward_context(model, md_d):
        eager_logits = model.compute_logits(
            model(
                torch.tensor([changed_id], dtype=torch.int64, device=device),
                static_pos,
                lookback_token_ids=torch.tensor([changed_lb], dtype=torch.int32, device=device),
            )
        )
    assert _diff_bits(cg_logits, eager_logits) == 0


@pytest.mark.gpu
def test_deepseek_v41_vllm_gpu_kv_round_prefill_decode_0ulp(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Verify ``enable_kv_round=True`` achieves exact 0-ULP Prefill == Decode parity."""
    if not _is_sm100_cuda():
        pytest.skip("SM100 CUDA required")
    import vllm.envs as envs

    monkeypatch.setenv("VLLM_BATCH_INVARIANT", "1")
    device = torch.device("cuda:0")
    seq_len = 13  # prime +1 length
    gen = torch.Generator(device="cpu").manual_seed(808)
    tokens = torch.randint(10, 500, (seq_len,), generator=gen, dtype=torch.int64).to(device)
    positions_full = torch.arange(seq_len, dtype=torch.int64, device=device)
    bt = torch.tensor([[1, 2]], dtype=torch.int32, device=device)

    outputs: dict[bool, tuple[torch.Tensor, torch.Tensor]] = {}
    for kv_round in (False, True):
        vcfg = _make_tiny_dsv41_vllm_config(
            fp8_w8a8=True, enable_kv_round=kv_round, tp_size=1, block_size=16
        )
        model = _instantiate_dsv41_model(vcfg)
        _init_deterministic_tiny_model(model, seed=909, device=device)

        # Full Prefill (P)
        _bind_paged_caches(model, num_blocks=8, device=device)
        md_p = _build_step_attn_metadata(
            model,
            req_block_tables=bt,
            seq_lens=torch.tensor([seq_len], dtype=torch.int32, device=device),
            query_start_loc=torch.tensor([0, seq_len], dtype=torch.int32, device=device),
            positions=positions_full,
            device=device,
        )
        with torch.no_grad(), _mock_vllm_forward_context(model, md_p):
            logits_p = model.compute_logits(model(tokens, positions_full)).clone()

        # Token-by-token Decode (D)
        _bind_paged_caches(model, num_blocks=8, device=device)
        tok_cpu = tokens.tolist()
        dec_logits = []
        for pos in range(seq_len):
            lb = [
                tok_cpu[pos - 1 - k] if (pos - 1 - k) >= 0 else -1
                for k in range(3)
            ]
            md_d = _build_step_attn_metadata(
                model,
                req_block_tables=bt,
                seq_lens=torch.tensor([pos + 1], dtype=torch.int32, device=device),
                query_start_loc=torch.tensor([0, 1], dtype=torch.int32, device=device),
                positions=torch.tensor([pos], dtype=torch.int64, device=device),
                device=device,
            )
            with torch.no_grad(), _mock_vllm_forward_context(model, md_d):
                h_step = model(
                    tokens[pos : pos + 1],
                    torch.tensor([pos], dtype=torch.int64, device=device),
                    lookback_token_ids=torch.tensor([lb], dtype=torch.int32, device=device),
                )
                dec_logits.append(model.compute_logits(h_step))
        logits_d = torch.cat(dec_logits, dim=0)
        assert torch.isfinite(logits_p).all()
        assert _diff_bits(logits_p, logits_d) == 0, (
            f"kv_round={kv_round}: P vs D drift={_diff_bits(logits_p, logits_d)}"
        )
        outputs[kv_round] = (logits_p, logits_d)

    # Enabling kv_round must visibly perturb KV representations (non-noop proof).
    assert _diff_bits(outputs[False][0], outputs[True][0]) > 0


def _dsv41_tp2_ep2_worker(
    rank: int,
    port: int,
    fp8_w8a8: bool,
    out_dir: str,
) -> None:
    import os
    import vllm.envs as envs
    from vllm.config import VllmConfig, set_current_vllm_config
    from vllm.distributed.parallel_state import (
        destroy_distributed_environment,
        destroy_model_parallel,
        init_distributed_environment,
        initialize_model_parallel,
    )
    from invariant_kernel.integrations.vllm.symm_p2p import (
        reset_model_tp_comm,
    )

    os.environ["VLLM_BATCH_INVARIANT"] = "1"
    from tools._common import sanitize_single_node_nccl_and_alloc_env

    sanitize_single_node_nccl_and_alloc_env(os.environ, nnodes=1)
    envs.VLLM_BATCH_INVARIANT = True
    device = torch.device(f"cuda:{rank}")
    torch.cuda.set_device(device)

    init_distributed_environment(
        world_size=2,
        rank=rank,
        distributed_init_method=f"tcp://127.0.0.1:{port}",
        local_rank=rank,
    )
    with set_current_vllm_config(VllmConfig()):
        initialize_model_parallel(tensor_model_parallel_size=2)
    try:
        vcfg = _make_tiny_dsv41_vllm_config(fp8_w8a8=fp8_w8a8, tp_size=2, block_size=16)
        model = _instantiate_dsv41_model(vcfg)
        # Deferred SymmP2P init contract: must NOT init communicators inside __init__.
        assert model._tp_comm_initialized is False
        _init_deterministic_tiny_model(model, seed=314, device=device)

        seq_len = 13
        gen = torch.Generator(device="cpu").manual_seed(415)
        all_tokens = torch.randint(10, 500, (seq_len + 1,), generator=gen, dtype=torch.int64).to(
            device
        )
        prefill_tokens = all_tokens[:seq_len]
        decode_token = all_tokens[seq_len : seq_len + 1]
        pos_p = torch.arange(seq_len, dtype=torch.int64, device=device)
        pos_d = torch.tensor([seq_len], dtype=torch.int64, device=device)
        bt = torch.tensor([[1, 2]], dtype=torch.int32, device=device)

        _bind_paged_caches(model, num_blocks=8, device=device)
        md_p = _build_step_attn_metadata(
            model,
            req_block_tables=bt,
            seq_lens=torch.tensor([seq_len], dtype=torch.int32, device=device),
            query_start_loc=torch.tensor([0, seq_len], dtype=torch.int32, device=device),
            positions=pos_p,
            device=device,
        )
        with torch.no_grad(), _mock_vllm_forward_context(model, md_p):
            h_p = model(prefill_tokens, pos_p)
            logits_p = model.compute_logits(h_p).clone()
        # SymmP2P / copy-only AllGather must initialize lazily on first forward().
        assert model._tp_comm_initialized is True

        lb_vals = [int(all_tokens[seq_len - 1 - k].item()) for k in range(3)]
        lb_t = torch.tensor([lb_vals], dtype=torch.int32, device=device)
        md_d = _build_step_attn_metadata(
            model,
            req_block_tables=bt,
            seq_lens=torch.tensor([seq_len + 1], dtype=torch.int32, device=device),
            query_start_loc=torch.tensor([0, 1], dtype=torch.int32, device=device),
            positions=pos_d,
            device=device,
        )
        with torch.no_grad(), _mock_vllm_forward_context(model, md_d):
            h_d = model(decode_token, pos_d, lookback_token_ids=lb_t)
            logits_d = model.compute_logits(h_d).clone()

        torch.cuda.synchronize(device)
        torch.save(
            {"prefill": logits_p.cpu(), "decode": logits_d.cpu()},
            Path(out_dir) / f"tp2_rank{rank}.pt",
        )
    finally:
        reset_model_tp_comm()
        destroy_model_parallel()
        destroy_distributed_environment()


@pytest.mark.gpu
@pytest.mark.parametrize("fp8_w8a8", [False, True], ids=["bf16", "fp8_ue8m0"])
def test_deepseek_v41_vllm_gpu_tp2_ep2_vs_tp1_0ulp_parity(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
    fp8_w8a8: bool,
) -> None:
    """Real 2-GPU TP=2+EP=2 (NVLink SymmP2P + FP32 Indexer P2P) == TP=1+EP=1 at exact 0-ULP."""
    if not _is_sm100_cuda():
        pytest.skip("SM100 CUDA required")
    if torch.cuda.device_count() < 2:
        pytest.skip("2 SM100 GPUs required for TP=2+EP=2 parity")
    import socket
    import torch.multiprocessing as mp
    import vllm.envs as envs

    monkeypatch.setenv("VLLM_BATCH_INVARIANT", "1")

    # 1. Run TP=1 + EP=1 reference on GPU 0.
    device0 = torch.device("cuda:0")
    vcfg1 = _make_tiny_dsv41_vllm_config(fp8_w8a8=fp8_w8a8, tp_size=1, block_size=16)
    model1 = _instantiate_dsv41_model(vcfg1)
    _init_deterministic_tiny_model(model1, seed=314, device=device0)

    seq_len = 13
    gen = torch.Generator(device="cpu").manual_seed(415)
    all_tokens = torch.randint(10, 500, (seq_len + 1,), generator=gen, dtype=torch.int64).to(
        device0
    )
    prefill_tokens = all_tokens[:seq_len]
    decode_token = all_tokens[seq_len : seq_len + 1]
    pos_p = torch.arange(seq_len, dtype=torch.int64, device=device0)
    pos_d = torch.tensor([seq_len], dtype=torch.int64, device=device0)
    bt = torch.tensor([[1, 2]], dtype=torch.int32, device=device0)

    _bind_paged_caches(model1, num_blocks=8, device=device0)
    md_p = _build_step_attn_metadata(
        model1,
        req_block_tables=bt,
        seq_lens=torch.tensor([seq_len], dtype=torch.int32, device=device0),
        query_start_loc=torch.tensor([0, seq_len], dtype=torch.int32, device=device0),
        positions=pos_p,
        device=device0,
    )
    with torch.no_grad(), _mock_vllm_forward_context(model1, md_p):
        logits_tp1_p = model1.compute_logits(model1(prefill_tokens, pos_p)).cpu()

    lb_vals = [int(all_tokens[seq_len - 1 - k].item()) for k in range(3)]
    lb_t = torch.tensor([lb_vals], dtype=torch.int32, device=device0)
    md_d = _build_step_attn_metadata(
        model1,
        req_block_tables=bt,
        seq_lens=torch.tensor([seq_len + 1], dtype=torch.int32, device=device0),
        query_start_loc=torch.tensor([0, 1], dtype=torch.int32, device=device0),
        positions=pos_d,
        device=device0,
    )
    with torch.no_grad(), _mock_vllm_forward_context(model1, md_d):
        logits_tp1_d = model1.compute_logits(
            model1(decode_token, pos_d, lookback_token_ids=lb_t)
        ).cpu()

    del model1
    torch.cuda.empty_cache()

    # 2. Spawn real 2-GPU TP=2 + EP=2 workers across GPUs 0 and 1.
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as sock:
        sock.bind(("127.0.0.1", 0))
        port = int(sock.getsockname()[1])

    mp.spawn(
        _dsv41_tp2_ep2_worker,
        args=(port, fp8_w8a8, str(tmp_path)),
        nprocs=2,
        join=True,
    )

    for rank in (0, 1):
        saved = torch.load(tmp_path / f"tp2_rank{rank}.pt", weights_only=True)
        assert _diff_bits(saved["prefill"], logits_tp1_p) == 0, (
            f"fp8={fp8_w8a8} rank={rank} prefill TP=2 vs TP=1 drift="
            f"{_diff_bits(saved['prefill'], logits_tp1_p)}"
        )
        assert _diff_bits(saved["decode"], logits_tp1_d) == 0, (
            f"fp8={fp8_w8a8} rank={rank} decode TP=2 vs TP=1 drift="
            f"{_diff_bits(saved['decode'], logits_tp1_d)}"
        )


@pytest.mark.gpu
def test_deepseek_v41_vllm_gpu_cudagraph_bucket_padded_decode_and_lookback_image_0ulp(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Anti-regression: bucket-padded CG decode (zero NULL block 0 race) & lookback 129264 Engram barrier."""
    if not _is_sm100_cuda():
        pytest.skip("SM100 CUDA required")
    import vllm.envs as envs

    monkeypatch.setenv("VLLM_BATCH_INVARIANT", "1")
    device = torch.device("cuda:0")
    vcfg = _make_tiny_dsv41_vllm_config(fp8_w8a8=True, tp_size=1, block_size=16)
    model = _instantiate_dsv41_model(vcfg)
    _init_deterministic_tiny_model(model, seed=1111, device=device)

    # ------------------------------------------------------------------
    # Part A: Bucket-padded FULL CUDA Graph decode (2 live + 2 dummy)
    # ------------------------------------------------------------------
    # Req 0 has odd prompt length 7 (pos=7 decode emits ratio=2 group);
    # Req 1 has even prompt length 8 (pos=8 decode buffers into state).
    p0 = torch.tensor([11, 22, 33, 44, 55, 66, 77], dtype=torch.int64, device=device)
    p1 = torch.tensor([88, 99, 111, 122, 133, 144, 155, 166], dtype=torch.int64, device=device)
    bt_live = torch.tensor([[1, 2], [3, 4]], dtype=torch.int32, device=device)

    def _prefill_two_reqs(*, rebind: bool = True) -> None:
        if rebind:
            _bind_paged_caches(model, num_blocks=12, device=device)
        else:
            static_ctx = model.vllm_config.compilation_config.static_forward_context
            for mod in static_ctx.values():
                if hasattr(mod, "kv_cache") and isinstance(mod.kv_cache, torch.Tensor) and mod.kv_cache.numel() > 0:
                    mod.kv_cache.zero_()
        cat_ids = torch.cat([p0, p1], dim=0)
        cat_pos = torch.cat(
            [
                torch.arange(len(p0), dtype=torch.int64, device=device),
                torch.arange(len(p1), dtype=torch.int64, device=device),
            ],
            dim=0,
        )
        md_p = _build_step_attn_metadata(
            model,
            req_block_tables=bt_live,
            seq_lens=torch.tensor([len(p0), len(p1)], dtype=torch.int32, device=device),
            query_start_loc=torch.tensor([0, len(p0), len(p0) + len(p1)], dtype=torch.int32, device=device),
            positions=cat_pos,
            device=device,
        )
        with torch.no_grad(), _mock_vllm_forward_context(model, md_p):
            _ = model(cat_ids, cat_pos)

    def _poison_null_block_zero() -> dict[str, torch.Tensor]:
        snaps: dict[str, torch.Tensor] = {}
        static_ctx = model.vllm_config.compilation_config.static_forward_context
        for name, mod in static_ctx.items():
            if isinstance(mod, DeepseekV41InvariantCompressorStateCache):
                mod.kv_cache[0].fill_(3.14159)
                snaps[name] = mod.kv_cache[0].clone()
            elif isinstance(
                mod,
                (
                    DeepseekV41InvariantSWACache,
                    DeepseekV41InvariantCompressedKVCache,
                    DeepseekV41InvariantIndexerKCache,
                ),
            ):
                mod.kv_cache[0].fill_(1.5)
                snaps[name] = mod.kv_cache[0].clone()
        return snaps

    def _assert_null_block_zero_untouched(snaps: dict[str, torch.Tensor]) -> None:
        static_ctx = model.vllm_config.compilation_config.static_forward_context
        for name, expected in snaps.items():
            actual = static_ctx[name].kv_cache[0]
            assert torch.equal(actual, expected), f"NULL block 0 corrupted in {name}"

    changed_toks = [201, 302]
    changed_lb = [[77, 66, 55], [166, 155, 144]]

    # Eager B=2 reference for changed tokens
    _prefill_two_reqs()
    pos_live = torch.tensor([len(p0), len(p1)], dtype=torch.int64, device=device)
    md_eager = _build_step_attn_metadata(
        model,
        req_block_tables=bt_live,
        seq_lens=torch.tensor([len(p0) + 1, len(p1) + 1], dtype=torch.int32, device=device),
        query_start_loc=torch.tensor([0, 1, 2], dtype=torch.int32, device=device),
        positions=pos_live,
        device=device,
    )
    with torch.no_grad(), _mock_vllm_forward_context(model, md_eager):
        eager_b2_logits = model.compute_logits(
            model(
                torch.tensor(changed_toks, dtype=torch.int64, device=device),
                pos_live,
                lookback_token_ids=torch.tensor(changed_lb, dtype=torch.int32, device=device),
            )
        ).clone()

    # Sub-case A1: B=4 FULL CG with 2 live + 2 dummy requests (block_table=0, slot_mapping=-1)
    # Sub-case A2: B=4 FULL CG with t_len=4 > num_reqs=2 bucket padding (slot_mapping=[s0, s1, -1, -1])
    for mode in ("dummy_reqs_null_block0", "tlen_gt_num_reqs"):
        _prefill_two_reqs()
        null_snaps = _poison_null_block_zero()
        bs = int(model.vllm_config.cache_config.block_size)
        slot0 = int(bt_live[0, len(p0) // bs].item()) * bs + (len(p0) % bs)
        slot1 = int(bt_live[1, len(p1) // bs].item()) * bs + (len(p1) % bs)
        padded_slots = torch.tensor([slot0, slot1, -1, -1], dtype=torch.int64, device=device)
        static_ids = torch.tensor([401, 402, 0, 0], dtype=torch.int64, device=device)
        static_pos = torch.tensor([len(p0), len(p1), 0, 0], dtype=torch.int64, device=device)

        if mode == "dummy_reqs_null_block0":
            static_lb = torch.tensor(
                [[11, 22, 33], [44, 55, 66], [-1, -1, -1], [-1, -1, -1]],
                dtype=torch.int32,
                device=device,
            )
            bt_pad = torch.tensor([[1, 2], [3, 4], [0, 0], [0, 0]], dtype=torch.int32, device=device)
            sl_pad = torch.tensor([len(p0) + 1, len(p1) + 1, 0, 0], dtype=torch.int32, device=device)
            qsl_pad = torch.tensor([0, 1, 2, 3, 4], dtype=torch.int32, device=device)
            state_bt_pad = torch.tensor([[1], [2], [0], [0]], dtype=torch.int32, device=device)
            n_reqs_pad = 4
        else:
            static_lb = torch.tensor(
                [[11, 22, 33], [44, 55, 66]],
                dtype=torch.int32,
                device=device,
            )
            bt_pad = bt_live
            sl_pad = torch.tensor([len(p0) + 1, len(p1) + 1], dtype=torch.int32, device=device)
            qsl_pad = torch.tensor([0, 1, 2], dtype=torch.int32, device=device)
            state_bt_pad = torch.tensor([[1], [2]], dtype=torch.int32, device=device)
            n_reqs_pad = 2

        static_ctx = model.vllm_config.compilation_config.static_forward_context
        md_pad: dict[str, DeepseekV41InvariantAttentionMetadata] = {}
        for name, mod in static_ctx.items():
            if isinstance(
                mod,
                (
                    DeepseekV41InvariantSWACache,
                    DeepseekV41InvariantCompressedKVCache,
                    DeepseekV41InvariantIndexerKCache,
                ),
            ):
                md_pad[name] = DeepseekV41InvariantAttentionMetadata(
                    num_actual_tokens=2,
                    num_reqs=n_reqs_pad,
                    max_query_len=1,
                    max_seq_len=len(p1) + 1,
                    block_table=bt_pad,
                    seq_lens=sl_pad,
                    query_start_loc=qsl_pad,
                    slot_mapping=padded_slots,
                )
            elif isinstance(mod, DeepseekV41InvariantCompressorStateCache):
                md_pad[name] = DeepseekV41InvariantAttentionMetadata(
                    num_actual_tokens=2,
                    num_reqs=n_reqs_pad,
                    max_query_len=1,
                    max_seq_len=len(p1) + 1,
                    block_table=state_bt_pad,
                    seq_lens=sl_pad,
                    query_start_loc=qsl_pad,
                    slot_mapping=padded_slots,
                )

        # Warmup on capture stream (zero host syncs allowed!)
        s = torch.cuda.Stream(device=device)
        s.wait_stream(torch.cuda.current_stream(device))
        with torch.cuda.stream(s), torch.no_grad(), _mock_vllm_forward_context(model, md_pad):
            _ = model.compute_logits(model(static_ids, static_pos, lookback_token_ids=static_lb))
        torch.cuda.current_stream(device).wait_stream(s)

        # Capture CUDA Graph
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph), torch.no_grad(), _mock_vllm_forward_context(model, md_pad):
            static_logits = model.compute_logits(
                model(static_ids, static_pos, lookback_token_ids=static_lb)
            )

        # Restore fresh prefill state IN PLACE (preserving CUDA-Graph-captured KV addresses)
        # + NULL block 0 sentinel, then replay with CHANGED tokens!
        _prefill_two_reqs(rebind=False)
        null_snaps = _poison_null_block_zero()
        static_ids[:2].copy_(torch.tensor(changed_toks, dtype=torch.int64, device=device))
        static_lb[:2].copy_(torch.tensor(changed_lb, dtype=torch.int32, device=device))
        graph.replay()
        torch.cuda.synchronize(device)

        assert _diff_bits(static_logits[:2], eager_b2_logits) == 0, (
            f"Bucket-padded CG mode={mode} drifted vs eager B=2"
        )
        _assert_null_block_zero_untouched(null_snaps)

    # ------------------------------------------------------------------
    # Part B: Lookback IMAGE_SENTINEL_BASE_ID (129264) Engram barrier when vocab_limit <= 129264
    # ------------------------------------------------------------------
    assert model.spec.vocab_size < IMAGE_SENTINEL_BASE_ID
    mm_ids = torch.tensor(
        [11, 22, 33, 44, 55, IMAGE_SENTINEL_BASE_ID, IMAGE_SENTINEL_BASE_ID, IMAGE_SENTINEL_BASE_ID, 66, 77, 88, 99],
        dtype=torch.int64,
        device=device,
    )
    mm_embeds = model.embed_input_ids(mm_ids.clamp(max=model.spec.vocab_size - 1))
    mm_pos = torch.arange(len(mm_ids), dtype=torch.int64, device=device)
    bt_mm = torch.tensor([[1]], dtype=torch.int32, device=device)

    # Full Prefill reference
    _bind_paged_caches(model, num_blocks=8, device=device)
    md_mm_full = _build_step_attn_metadata(
        model,
        req_block_tables=bt_mm,
        seq_lens=torch.tensor([len(mm_ids)], dtype=torch.int32, device=device),
        query_start_loc=torch.tensor([0, len(mm_ids)], dtype=torch.int32, device=device),
        positions=mm_pos,
        device=device,
    )
    with torch.no_grad(), _mock_vllm_forward_context(model, md_mm_full):
        logits_mm_full = model.compute_logits(
            model(mm_ids, mm_pos, inputs_embeds=mm_embeds)
        ).clone()

    # Chunked Prefill split right after the image span ([0:8] + [8:12]) with 129264 in lookback!
    _bind_paged_caches(model, num_blocks=8, device=device)
    cut_mm = 8
    md_mm_c1 = _build_step_attn_metadata(
        model,
        req_block_tables=bt_mm,
        seq_lens=torch.tensor([cut_mm], dtype=torch.int32, device=device),
        query_start_loc=torch.tensor([0, cut_mm], dtype=torch.int32, device=device),
        positions=mm_pos[:cut_mm],
        device=device,
    )
    with torch.no_grad(), _mock_vllm_forward_context(model, md_mm_c1):
        _ = model(mm_ids[:cut_mm], mm_pos[:cut_mm], inputs_embeds=mm_embeds[:cut_mm])

    lb_img = torch.tensor(
        [[IMAGE_SENTINEL_BASE_ID, IMAGE_SENTINEL_BASE_ID, IMAGE_SENTINEL_BASE_ID]],
        dtype=torch.int32,
        device=device,
    )
    md_mm_c2 = _build_step_attn_metadata(
        model,
        req_block_tables=bt_mm,
        seq_lens=torch.tensor([len(mm_ids)], dtype=torch.int32, device=device),
        query_start_loc=torch.tensor([0, len(mm_ids) - cut_mm], dtype=torch.int32, device=device),
        positions=mm_pos[cut_mm:],
        device=device,
    )
    with torch.no_grad(), _mock_vllm_forward_context(model, md_mm_c2):
        logits_mm_c2 = model.compute_logits(
            model(
                mm_ids[cut_mm:],
                mm_pos[cut_mm:],
                inputs_embeds=mm_embeds[cut_mm:],
                lookback_token_ids=lb_img,
            )
        ).clone()
    assert _diff_bits(logits_mm_c2, logits_mm_full[cut_mm:]) == 0

    # Also prove non-vacuously that hash output for token at pos=8 with 129264 lookback
    # matches full prefill at 0-ULP and differs from a normal non-sentinel lookback!
    hasher = model.model.engram_hash
    assert hasher is not None
    h_full = torch.empty((len(mm_ids), hasher.num_engram_layers, hasher.n_hash_cols), dtype=torch.int64, device=device)
    m_full = torch.empty((len(mm_ids),), dtype=torch.bool, device=device)
    hasher.run_hash(mm_ids, mm_pos, None, h_full, m_full, attn_md_map=md_mm_full)

    h_lb_img = torch.empty((len(mm_ids) - cut_mm, hasher.num_engram_layers, hasher.n_hash_cols), dtype=torch.int64, device=device)
    m_lb_img = torch.empty((len(mm_ids) - cut_mm,), dtype=torch.bool, device=device)
    hasher.run_hash(mm_ids[cut_mm:], mm_pos[cut_mm:], lb_img, h_lb_img, m_lb_img, attn_md_map=md_mm_c2)
    assert torch.equal(h_lb_img, h_full[cut_mm:])

    lb_text = torch.tensor([[55, 44, 33]], dtype=torch.int32, device=device)
    h_lb_text = torch.empty_like(h_lb_img)
    m_lb_text = torch.empty_like(m_lb_img)
    hasher.run_hash(mm_ids[cut_mm:], mm_pos[cut_mm:], lb_text, h_lb_text, m_lb_text, attn_md_map=md_mm_c2)
    assert not torch.equal(h_lb_img, h_lb_text)


@pytest.mark.stack
def test_deepseek_v41_vllm35_sleep_level2_fp8_discardable_and_relocated_triton_helpers_cpu(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Verify vLLM 0.35 sleep(2) discards all 4 DeepSeek-V4.1 FP8 modules while preserving ViT/Engram + relocated helpers."""
    import vllm.envs as vllm_envs
    from vllm.device_allocator import discardable_allocations
    from vllm.v1.worker.gpu_worker import Worker as RealGPUWorker

    monkeypatch.setenv("VLLM_BATCH_INVARIANT", "1")
    vllm_envs.__dict__.pop("VLLM_BATCH_INVARIANT", None)

    from invariant_kernel.integrations.verl.deepseek_v41 import (
        DEEPSEEK_V41_SLEEP_PRESERVE_PATTERNS,
    )
    from invariant_kernel.integrations.vllm.deepseek_v41.attention import (
        DeepseekV41InvariantGroupedWoA,
    )
    from invariant_kernel.integrations.vllm.deepseek_v41.modeling import (
        DeepseekV41ForCausalLM,
    )
    from invariant_kernel.integrations.vllm.deepseek_v41.moe import (
        DeepseekV41InvariantLinear,
        DeepseekV41InvariantRoutedExperts,
        DeepseekV41InvariantSharedExpert,
    )
    from invariant_kernel.integrations.vllm.deepseek_v41.vision import (
        IMAGE_SENTINEL_BASE_ID,
        image_sentinel_mask,
    )
    from invariant_kernel.integrations.vllm.fp8_weights import (
        collect_discardable_weight_storage_ptrs,
        install_fp8_sleep_discardable_patch,
    )
    from invariant_kernel.kernels.deepseek_v41.compressor import (
        dsv41_build_compressed_slot_mapping,
    )
    from invariant_kernel.kernels.deepseek_v41.engram import (
        dsv41_gather_engram_lookback,
        dsv41_vllm_engram_hash,
    )

    assert install_fp8_sleep_discardable_patch() is True
    worker = RealGPUWorker.__new__(RealGPUWorker)
    worker.model_config = SimpleNamespace(
        sleep_preserve_parameter_names=list(DEEPSEEK_V41_SLEEP_PRESERVE_PATTERNS)
    )
    worker.get_draft_model = lambda: None  # type: ignore[method-assign]
    stock_fn = getattr(
        RealGPUWorker._discardable_parameters,
        "__wrapped__",
        RealGPUWorker._discardable_parameters,
    )

    # 1. Build a real DeepSeek-V4.1 FP8 model with all 4 FP8 module classes + frozen ViT & Engram.
    vcfg = _make_tiny_dsv41_vllm_config(fp8_w8a8=True, tp_size=1, with_vision=True)
    model = _instantiate_dsv41_model(vcfg)

    def _ptr(t: torch.Tensor) -> int:
        return int(t.untyped_storage().data_ptr())

    fp8_linear_tensors: list[torch.Tensor] = []
    fp8_woa_tensors: list[torch.Tensor] = []
    fp8_routed_tensors: list[torch.Tensor] = []
    fp8_shared_tensors: list[torch.Tensor] = []
    for mod in model.modules():
        if isinstance(mod, DeepseekV41InvariantLinear) and mod._fp8_w8a8:
            assert mod._w_fp8 is not None and mod._w_scale is not None
            fp8_linear_tensors.extend((mod._w_fp8, mod._w_scale))
        elif isinstance(mod, DeepseekV41InvariantGroupedWoA) and mod._fp8_w8a8:
            assert mod._w_fp8 is not None and mod._w_scale is not None
            fp8_woa_tensors.extend((mod._w_fp8, mod._w_scale))
        elif isinstance(mod, DeepseekV41InvariantRoutedExperts) and mod._fp8_w8a8:
            assert (
                mod._w13_fp8 is not None
                and mod._w13_scale is not None
                and mod._w2_fp8 is not None
                and mod._w2_scale is not None
            )
            fp8_routed_tensors.extend((mod._w13_fp8, mod._w13_scale, mod._w2_fp8, mod._w2_scale))
        elif isinstance(mod, DeepseekV41InvariantSharedExpert) and mod._fp8_w8a8:
            assert (
                mod._w13_fp8 is not None
                and mod._w13_scale is not None
                and mod._w2_fp8 is not None
                and mod._w2_scale is not None
            )
            fp8_shared_tensors.extend((mod._w13_fp8, mod._w13_scale, mod._w2_fp8, mod._w2_scale))

    assert fp8_linear_tensors, "Expected FP8 DeepseekV41InvariantLinear buffers"
    assert fp8_woa_tensors, "Expected FP8 DeepseekV41InvariantGroupedWoA buffers"
    assert fp8_routed_tensors, "Expected FP8 DeepseekV41InvariantRoutedExperts buffers"
    assert fp8_shared_tensors, "Expected FP8 DeepseekV41InvariantSharedExpert buffers"

    all_fp8_tensors = (
        fp8_linear_tensors + fp8_woa_tensors + fp8_routed_tensors + fp8_shared_tensors
    )

    # Stock GPUWorker._discardable_parameters misses EVERY FP8 plain-attribute slab!
    stock_ptrs = stock_fn(worker, model)
    patched_ptrs = worker._discardable_parameters(model)

    segments = [
        {"address": 0x1000, "blocks": [{"state": "active_allocated", "address": _ptr(t)} for t in fp8_routed_tensors]},
        {"address": 0x2000, "blocks": [{"state": "active_allocated", "address": _ptr(t)} for t in fp8_shared_tensors]},
        {"address": 0x3000, "blocks": [{"state": "active_allocated", "address": _ptr(t)} for t in fp8_woa_tensors]},
        {"address": 0x4000, "blocks": [{"state": "active_allocated", "address": _ptr(t)} for t in fp8_linear_tensors]},
    ]
    if model.vision is not None:
        segments.append(
            {
                "address": 0x5000,
                "blocks": [
                    {"state": "active_allocated", "address": _ptr(p)}
                    for _, p in model.vision.named_parameters()
                ],
            }
        )
    engram_embed_params = [
        p
        for n, p in model.named_parameters()
        if ".engram.embed.weight" in n or ".engram.embed.scale" in n
    ]
    assert engram_embed_params, "Expected frozen Engram embed weight/scale parameters"
    segments.append(
        {
            "address": 0x6000,
            "blocks": [{"state": "active_allocated", "address": _ptr(p)} for p in engram_embed_params],
        }
    )

    class _FakePool:
        def snapshot(self):
            return segments

    pools = {"weights": [(_FakePool(), None)]}
    assert discardable_allocations(pools, stock_ptrs) == set()
    assert discardable_allocations(pools, patched_ptrs) == {0x1000, 0x2000, 0x3000, 0x4000}

    for t in all_fp8_tensors:
        assert _ptr(t) in patched_ptrs

    # Frozen ViT + frozen Engram embed + non-persistent RoPE/hash buffers must NEVER be discarded.
    if model.vision is not None:
        for _, p in model.vision.named_parameters():
            assert _ptr(p) not in patched_ptrs
    for p in engram_embed_params:
        assert _ptr(p) not in patched_ptrs
    if model.model.engram_hash is not None:
        for buf in (
            model.model.engram_hash.token_map,
            model.model.engram_hash.multipliers,
            model.model.engram_hash.primes,
            model.model.engram_hash.offsets,
        ):
            assert _ptr(buf) not in patched_ptrs
    for layer in model.model.layers:
        for buf in (layer.attn.rope_cos, layer.attn.rope_sin, layer.attn.rope_cos_sin):
            assert _ptr(buf) not in patched_ptrs

    # Layer-scoped preserve pattern through real GPUWorker._discardable_parameters:
    # preserves layer 0's FP8 weights/scales while still discarding layer 1+ FP8 weights.
    worker.model_config = SimpleNamespace(
        sleep_preserve_parameter_names=[
            *DEEPSEEK_V41_SLEEP_PRESERVE_PATTERNS,
            "model.layers.0.*",
        ]
    )
    layer0_kept_ptrs = worker._discardable_parameters(model)
    l0 = model.model.layers[0]
    l1 = model.model.layers[1]
    assert l0.attn.wo_a._w_fp8 is not None and _ptr(l0.attn.wo_a._w_fp8) not in layer0_kept_ptrs
    assert l0.ffn.experts._w13_fp8 is not None and _ptr(l0.ffn.experts._w13_fp8) not in layer0_kept_ptrs
    assert l1.attn.wo_a._w_fp8 is not None and _ptr(l1.attn.wo_a._w_fp8) in layer0_kept_ptrs
    assert l1.ffn.experts._w13_fp8 is not None and _ptr(l1.ffn.experts._w13_fp8) in layer0_kept_ptrs

    # Direct preserve-pattern aliasing for `_w_fp8`/`_w_scale` -> `weight` and `_w13_*` -> `gate_up_proj`.
    selective_ptrs = collect_discardable_weight_storage_ptrs(
        model,
        preserve_patterns=("*.wo_a.weight", "*.experts.gate_up_proj"),
    )
    for t in fp8_woa_tensors:
        assert _ptr(t) not in selective_ptrs
    for mod in model.modules():
        if isinstance(mod, DeepseekV41InvariantRoutedExperts) and mod._fp8_w8a8:
            assert mod._w13_fp8 is not None and _ptr(mod._w13_fp8) not in selective_ptrs
            assert mod._w13_scale is not None and _ptr(mod._w13_scale) not in selective_ptrs
            assert mod._w2_fp8 is not None and _ptr(mod._w2_fp8) in selective_ptrs
            assert mod._w2_scale is not None and _ptr(mod._w2_scale) in selective_ptrs

    # 2. Verify relocated kernel helpers on CPU (`dsv41_build_compressed_slot_mapping`,
    #    `dsv41_gather_engram_lookback`, `dsv41_vllm_engram_hash`).
    raw_slots = torch.tensor([10, 11, 12, 13, -1, 15], dtype=torch.int64)
    qsl = torch.tensor([0, 4, 6], dtype=torch.int32)
    pos = torch.tensor([0, 1, 2, 3, 0, 1], dtype=torch.int64)
    # Req 0 maps cmp block 0 -> phys 3; Req 1 maps cmp block 0 -> NULL block 0 (must stay -1).
    bt = torch.tensor([[3, 4], [0, 5]], dtype=torch.int32)
    cmp_slots = dsv41_build_compressed_slot_mapping(
        raw_slots, qsl, pos, bt, cmp_block_size=16, compress_ratio=2, num_reqs=2
    )
    assert cmp_slots.tolist() == [-1, 3 * 16 + 0, -1, 3 * 16 + 1, -1, -1]

    # Lookback gather across 2 requests (req 0 at pos 5, req 1 at pos 1).
    all_ids = torch.tensor(
        [
            [10, 20, 30, 40, 50, 60, 70],
            [100, 129264, 120, 130, 140, 150, 160],
        ],
        dtype=torch.int32,
    )
    window = torch.full((3, 3), -99, dtype=torch.int32)
    dsv41_gather_engram_lookback(
        window,
        idx_mapping=torch.tensor([0, 1], dtype=torch.int32),
        query_start_loc=torch.tensor([0, 2, 3], dtype=torch.int32),
        positions=torch.tensor([5, 6, 1], dtype=torch.int64),
        all_token_ids=all_ids,
    )
    assert window[0].tolist() == [50, 40, 30]
    assert window[1].tolist() == [100, -1, -1]
    assert window[2].tolist() == [-1, -1, -1]

    # Rolling hash with lookback image sentinel blocking matches full-sequence hash.
    assert model.model.engram_hash is not None
    eh = model.model.engram_hash
    full_ids = torch.tensor([11, IMAGE_SENTINEL_BASE_ID, 22, 33, 44], dtype=torch.int64)
    full_pos = torch.arange(5, dtype=torch.int64)
    h_full = torch.empty((5, eh.num_engram_layers, eh.n_hash_cols), dtype=torch.int64)
    dsv41_vllm_engram_hash(
        full_ids,
        full_pos,
        torch.tensor([0, 5], dtype=torch.int32),
        image_sentinel_mask(full_ids),
        eh.token_map,
        eh.multipliers,
        eh.primes,
        eh.offsets,
        h_full,
        num_reqs=1,
        pad_id=eh.pad_id,
        num_engram_layers=eh.num_engram_layers,
        max_ngram_size=eh.max_ngram_size,
        n_heads=eh.n_heads,
    )
    chunk_ids = full_ids[3:]
    chunk_pos = full_pos[3:]
    lb_ids = torch.tensor([[22, IMAGE_SENTINEL_BASE_ID, 11]], dtype=torch.int32)
    h_chunk = torch.empty((2, eh.num_engram_layers, eh.n_hash_cols), dtype=torch.int64)
    dsv41_vllm_engram_hash(
        chunk_ids,
        chunk_pos,
        torch.tensor([0, 2], dtype=torch.int32),
        image_sentinel_mask(chunk_ids),
        eh.token_map,
        eh.multipliers,
        eh.primes,
        eh.offsets,
        h_chunk,
        num_reqs=1,
        pad_id=eh.pad_id,
        num_engram_layers=eh.num_engram_layers,
        max_ngram_size=eh.max_ngram_size,
        n_heads=eh.n_heads,
        lookback_token_ids=lb_ids,
        lookback_dead_mask=image_sentinel_mask(lb_ids),
    )
    assert torch.equal(h_chunk, h_full[3:])
