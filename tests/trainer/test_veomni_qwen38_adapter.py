# Copyright (c) 2026 ByteDance Ltd. and/or its affiliates
# SPDX-License-Identifier: MIT

"""CPU contracts and GPU SM100 0-ULP / backward tests for Qwen3.8 VeOmni adapter."""

from __future__ import annotations

from pathlib import Path
from types import SimpleNamespace
import sys

import pytest
import torch

from entry.rl.main import compose_recipe
from entry.rl.validate import (
    ALLOWED_VEOMNI_ARM_DIFF_EXACT,
    is_allowed_veomni_arm_diff_key,
    validate_arm_isolation,
    validate_verl_schema,
)


_HAS_SM100 = torch.cuda.is_available() and torch.cuda.get_device_capability(0) in ((10, 0), (10, 3))
_REQUIRE_SM100 = pytest.mark.skipif(
    not _HAS_SM100,
    reason="Qwen3.8 VeOmni GPU verification requires SM100/B200 CUDA",
)


from _shared.numerics import diff_bits as _diff_bits

def _tiny_qwen38_config(*, with_ple: bool = True, with_vision: bool = False):
    from transformers.models.qwen4_exp.configuration_qwen4_exp import Qwen4ExpConfig

    vision_cfg = {
        "model_type": "qwen4_exp_vision",
        "hidden_size": 1152,
        "intermediate_size": 4304,
        "num_heads": 16,
        "depth": 1,
        "patch_size": 16,
        "temporal_patch_size": 2,
        "spatial_merge_size": 2,
        "out_hidden_size": 2560,
        "num_position_embeddings": 2304,
        "in_channels": 3,
    }
    text_cfg = {
        "model_type": "qwen4_exp_text",
        "vocab_size": 248320,
        "hidden_size": 2560,
        "num_hidden_layers": 4,
        "layer_types": [
            "linear_attention",
            "linear_attention",
            "linear_attention",
            "indexed_attention",
        ],
        "num_attention_heads": 24,
        "num_key_value_heads": 2,
        "head_dim": 256,
        "linear_num_key_heads": 16,
        "linear_num_value_heads": 48,
        "linear_key_head_dim": 128,
        "linear_value_head_dim": 128,
        "linear_conv_kernel_dim": 4,
        "hidden_act": "silu",
        "output_gate_type": "sigmoid",
        "mamba_ssm_dtype": "float32",
        "moe_intermediate_size": 640,
        "shared_expert_intermediate_size": 640,
        "num_experts": 512,
        "num_experts_per_tok": 10,
        "norm_topk_prob": True,
        "hc_count": 4,
        "hc_lowrank": 320,
        "indexer_n_heads": 4,
        "indexer_kv_heads": 1,
        "indexer_head_dim": 128,
        "indexer_budget": 2048,
        "indexer_compress_ratio": 4,
        "eos_token_id": 248044,
        "ple_layer_ids": [2] if with_ple else [],
        "ple_embed_dim": 2560,
        "split_ngram_parts": 4,
        "ngram_vocab_size_base": 64,
        "make_ngram_vocab_size_divisible_by": 128,
        "ngram_size": 3,
        "ple_conv_kernel_size": 3,
        "tie_word_embeddings": False,
        "rope_parameters": {
            "rope_type": "default",
            "rope_theta": 10000000.0,
            "partial_rotary_factor": 0.25,
            "mrope_section": [11, 11, 10],
            "mrope_interleaved": True,
        },
    }
    return Qwen4ExpConfig(
        architectures=["Qwen4ExpForConditionalGeneration"],
        text_config=text_cfg,
        vision_config=vision_cfg if with_vision else vision_cfg,
        tie_word_embeddings=False,
    )


def _build_veomni_tiny_qwen38(cfg, *, device: str = "cpu"):
    from veomni.models.auto import build_foundation_model
    from invariant_kernel.integrations.veomni.qwen3_8 import (
        build_qwen38_veomni_eager_ops_config,
    )

    init_dev = "meta" if device == "cpu" else device
    model = build_foundation_model(
        config_path=cfg,
        weights_path=None,
        torch_dtype="bfloat16",
        attn_implementation="sdpa",
        ops_implementation=build_qwen38_veomni_eager_ops_config(),
        init_device=init_dev,
    )
    if device == "cpu":
        model = model.to_empty(device="cpu")
    with torch.no_grad():
        for name, param in model.named_parameters():
            if name.endswith(".A_log") or ".ngram_embedding." in name:
                param.data = param.data.to(dtype=torch.float32)
    return model


def _sync_hf_from_veomni(hf_model: torch.nn.Module, veomni_model: torch.nn.Module) -> None:
    """Copy exact parameter + buffer state from VeOmni Qwen4Exp to HF Qwen4Exp."""
    veomni_params = dict(veomni_model.named_parameters())
    hf_params = dict(hf_model.named_parameters())

    # Reconstruct HF's concatenated BF16 ngram_embedding.weight from VeOmni's
    # checkpoint-unpadded shard_k.weight[:rows_per_checkpoint_shard] rows.
    with torch.no_grad():
        for name, hf_param in hf_params.items():
            if name in veomni_params:
                src = veomni_params[name].detach()
                hf_param.data.copy_(src.to(device=hf_param.device, dtype=hf_param.dtype))
                continue
            if name.endswith(".ple.ple_embedding.ngram_embedding.weight"):
                ple_emb_prefix = name.rsplit(".ngram_embedding.weight", 1)[0]
                ple_emb = veomni_model.get_submodule(ple_emb_prefix)
                rows_per_shard = int(ple_emb.rows_per_checkpoint_shard)
                parts = [
                    emb.weight.detach()[:rows_per_shard]
                    for emb in ple_emb.ngram_embedding.values()
                ]
                merged = torch.cat(parts, dim=0)[: hf_param.shape[0]]
                hf_param.data.copy_(merged.to(device=hf_param.device, dtype=hf_param.dtype))
                continue
            raise AssertionError(f"Unmapped HF parameter {name!r} during VeOmni sync")

        veomni_bufs = dict(veomni_model.named_buffers())
        for name, hf_buf in hf_model.named_buffers():
            if name in veomni_bufs:
                hf_buf.data.copy_(
                    veomni_bufs[name].detach().to(device=hf_buf.device, dtype=hf_buf.dtype)
                )


def test_veomni_qwen38_ops_config_and_rl_recipes() -> None:
    from invariant_kernel.integrations.veomni.qwen3_8 import (
        _validate_veomni_engine_config,
        build_qwen38_veomni_eager_ops_config,
    )

    ops = build_qwen38_veomni_eager_ops_config()
    assert ops.attn_implementation == "veomni_sdpa"
    assert ops.moe_implementation == "eager"
    assert ops.qsa_attention_implementation == "eager"
    assert ops.chunk_gated_delta_rule_implementation == "eager"

    assert "ray_kwargs.ray_init.runtime_env.worker_process_setup_hook" in ALLOWED_VEOMNI_ARM_DIFF_EXACT

    def _mk_engine(**overrides):
        eng = SimpleNamespace(
            engine_config=SimpleNamespace(
                expert_parallel_size=1,
                ulysses_parallel_size=1,
                use_fused_kernels=False,
                pad_to_length=False,
                router_replay=SimpleNamespace(mode="disabled"),
            ),
            model_config=SimpleNamespace(use_fused_kernels=False, use_liger=False),
        )
        for k, v in overrides.items():
            target = eng.model_config if k.startswith("model_") else eng.engine_config
            setattr(target, k.removeprefix("model_"), v)
        return eng

    _validate_veomni_engine_config(_mk_engine())
    for ep_size in (1, 2, 4, 8):
        _validate_veomni_engine_config(_mk_engine(expert_parallel_size=ep_size, fsdp_size=8))
    for bad_kwargs in (
        {"expert_parallel_size": 0},
        {"expert_parallel_size": 3},
        {"expert_parallel_size": 8, "fsdp_size": 4},
        {"ulysses_parallel_size": 2},
        {"use_fused_kernels": True},
        {"model_use_fused_kernels": True},
        {"model_use_liger": True},
        {"pad_to_length": True},
        {"router_replay": SimpleNamespace(mode="R2")},
    ):
        with pytest.raises(RuntimeError):
            _validate_veomni_engine_config(_mk_engine(**bad_kwargs))

    for recipe in ("qwen38_geo3k_8gpu", "qwen38_dapo", "qwen38_dapo_8gpu"):
        arms = {
            arm: compose_recipe(recipe, arm=arm)
            for arm in ("native_veomni", "invariant_veomni", "native_veomni_tis")
        }
        for arm_name, composed in arms.items():
            schema_errors = validate_verl_schema(composed.config)
            assert not schema_errors, f"{recipe}/{arm_name} schema errors: {schema_errors}"

        iso = validate_arm_isolation(
            arms["native_veomni"].config,
            arms["invariant_veomni"].config,
            arm_a="native_veomni",
            arm_b="invariant_veomni",
        )
        assert iso["ok"], f"{recipe} VeOmni isolation failed: {iso['violations']}"
        for key in iso["diff"]:
            assert is_allowed_veomni_arm_diff_key(key), f"Disallowed key {key}"

        tis_iso = validate_arm_isolation(
            arms["native_veomni"].config,
            arms["native_veomni_tis"].config,
            arm_a="native_veomni",
            arm_b="native_veomni_tis",
        )
        assert tis_iso["ok"], f"{recipe} TIS isolation failed: {tis_iso['violations']}"

        inv_cfg = arms["invariant_veomni"].config
        if recipe in ("qwen38_geo3k_8gpu", "qwen38_dapo_8gpu"):
            assert inv_cfg["trainer"]["nnodes"] == 1
            assert inv_cfg["trainer"]["n_gpus_per_node"] == 8
            actor_v = inv_cfg["actor_rollout_ref"]["actor"]["veomni"]
            assert actor_v["fsdp_size"] == 8
            assert actor_v["expert_parallel_size"] == 8
            assert actor_v["param_offload"] is True
            assert actor_v["optimizer_offload"] is True
            assert actor_v["enable_async_activation_offload"] is False
            assert actor_v["activation_offload_modules"] == ["model.language_model.layers.{*}"]
            assert actor_v["activation_offload_host_cache_limit_gb"] > 0
            assert (
                inv_cfg["actor_rollout_ref"]["actor"]["optim"]["override_optimizer_config"][
                    "state_offload"
                ]
                == "cpu"
            )
            assert inv_cfg["actor_rollout_ref"]["ref"]["veomni"]["fsdp_size"] == 8
            assert inv_cfg["actor_rollout_ref"]["ref"]["veomni"]["expert_parallel_size"] == 8
        assert (
            inv_cfg["actor_rollout_ref"]["model"]["external_lib"]
            == "invariant_kernel.integrations.veomni.verl_qwen3_8"
        )
        rt_env = inv_cfg["ray_kwargs"]["ray_init"]["runtime_env"]
        assert (
            rt_env["worker_process_setup_hook"]
            == "invariant_kernel.integrations.verl.qwen3_8.worker.setup_worker"
        )
        assert (
            rt_env["env_vars"]["VERL_USE_EXTERNAL_MODULES"]
            == "invariant_kernel.integrations.veomni.verl_qwen3_8"
        )
        assert "invariant_kernel_qwen38" in rt_env["env_vars"]["VLLM_PLUGINS"]
        assert arms["native_veomni"].config["actor_rollout_ref"]["model"]["external_lib"] == (
            "invariant_kernel.integrations.veomni.verl_default"
        )
        assert (
            arms["native_veomni"].config["ray_kwargs"]["ray_init"]["runtime_env"]["env_vars"][
                "VLLM_PLUGINS"
            ]
            == ""
        )


def test_veomni_qwen38_cpu_installer_binds_operators_and_guards() -> None:
    from invariant_kernel.integrations.veomni.qwen3_8 import (
        install_qwen38_veomni_forward,
    )

    cfg = _tiny_qwen38_config(with_ple=True)
    model = _build_veomni_tiny_qwen38(cfg, device="cpu")
    before_params = tuple((n, id(p)) for n, p in model.named_parameters())

    census = install_qwen38_veomni_forward(model, strict=False, install_vision=False)
    assert census["layers"] == 4
    assert census["gdn_layers"] == 3
    assert census["full_attention_layers"] == 1
    assert census["fp32_A_log"] == 3
    assert tuple((n, id(p)) for n, p in model.named_parameters()) == before_params
    assert getattr(model, "_qwen38_veomni_invariant_installed", False)
    assert getattr(model, "_qwen38_chunked_output_installed", False)
    assert getattr(model.model, "_qwen38_veomni_dummy_vit_guard_installed", False)
    assert getattr(model.model.language_model, "_qwen38_veomni_row_metadata_installed", False)

    # A_log remains FP32 even if model.to(dtype=torch.bfloat16) is invoked.
    model = model.to(dtype=torch.bfloat16)
    for name, param in model.named_parameters():
        if name.endswith(".A_log"):
            assert param.dtype is torch.float32

    with pytest.raises(RuntimeError, match="stateless"):
        model.model.language_model(
            input_ids=torch.zeros((1, 8), dtype=torch.long),
            use_cache=True,
        )

    with pytest.raises(RuntimeError, match="router-logit"):
        model.model.language_model.layers[0](
            torch.zeros((1, 8, 2560 * 4), dtype=torch.bfloat16),
            position_embeddings=(
                torch.zeros((1, 8, 64), dtype=torch.bfloat16),
                torch.zeros((1, 8, 64), dtype=torch.bfloat16),
            ),
            output_router_logits=True,
        )

    # BF16 A_log must be rejected loudly.
    bad_model = _build_veomni_tiny_qwen38(cfg, device="cpu")
    with torch.no_grad():
        bad_model.model.language_model.layers[0].linear_attn.A_log.data = (
            bad_model.model.language_model.layers[0].linear_attn.A_log.data.to(torch.bfloat16)
        )
    with pytest.raises(RuntimeError, match="FP32 A_log"):
        install_qwen38_veomni_forward(bad_model, strict=False, install_vision=False)


@_REQUIRE_SM100
@pytest.mark.gpu
@pytest.mark.sm100
@pytest.mark.stack
@pytest.mark.gate1
@pytest.mark.gate2
def test_veomni_qwen38_packed_varlen_zero_ulp_vs_hf_and_backward_on_sm100() -> None:
    from transformers.models.qwen4_exp.modeling_qwen4_exp import (
        Qwen4ExpForConditionalGeneration as HFQwen4Exp,
    )

    from invariant_kernel.integrations.transformers.qwen3_8.attention import (
        _gdn_right_padded_lengths,
        install_qwen38_attention_hf_forward,
    )
    from invariant_kernel.integrations.transformers.qwen3_8.chunked_output import (
        ScoringRequest,
        install_chunked_output,
    )
    from invariant_kernel.integrations.transformers.qwen3_8.gated_residual import (
        install_qwen38_gated_residual_hf_forward,
    )
    from invariant_kernel.integrations.transformers.qwen3_8.modeling import (
        install_qwen38_moe_hf_forward,
    )
    from invariant_kernel.integrations.transformers.qwen3_8.ple import (
        install_qwen38_ple_hf_forward,
    )
    from invariant_kernel.integrations.transformers.qwen3_8.qsa_config import (
        enable_qsa_gradient_checkpointing,
    )
    from invariant_kernel.integrations.transformers.qwen3_8.row_metadata import (
        install_row_metadata,
    )
    from invariant_kernel.integrations.veomni.qwen3_8 import (
        install_qwen38_veomni_forward,
    )

    torch.manual_seed(2026)
    cfg = _tiny_qwen38_config(with_ple=True)

    veomni_model = _build_veomni_tiny_qwen38(cfg, device="cuda")
    # Seed non-zero random weights so PLE lookup, GDN, QSA, GR, MoE, and LM head
    # all exercise non-trivial numerics.
    with torch.no_grad():
        for name, param in veomni_model.named_parameters():
            if name.endswith(".A_log"):
                param.data.copy_(torch.empty_like(param, dtype=torch.float32).uniform_(-2.0, 0.5))
            elif "norm" in name or "hc_norm" in name:
                param.data.normal_(0.0, 0.05)
            else:
                param.data.normal_(0.0, 0.02)
            if ".ngram_embedding." in name:
                param.data.copy_(param.data.to(torch.bfloat16).to(torch.float32))

    with torch.device("cuda"):
        hf_model = HFQwen4Exp(cfg).to(dtype=torch.bfloat16)
    with torch.no_grad():
        for name, param in hf_model.named_parameters():
            if name.endswith(".A_log"):
                param.data = param.data.to(dtype=torch.float32)
        rotary = hf_model.model.language_model.rotary_emb
        if hasattr(rotary, "inv_freq") and rotary.inv_freq.dtype is not torch.float32:
            rotary.register_buffer("inv_freq", rotary.inv_freq.to(dtype=torch.float32), persistent=False)
        if hasattr(rotary, "original_inv_freq") and rotary.original_inv_freq.dtype is not torch.float32:
            rotary.register_buffer(
                "original_inv_freq", rotary.original_inv_freq.to(dtype=torch.float32), persistent=False
            )
    _sync_hf_from_veomni(hf_model, veomni_model)

    install_qwen38_veomni_forward(veomni_model, strict=False, install_vision=False, max_tokens=2048)

    install_qwen38_attention_hf_forward(hf_model, strict=False)
    install_qwen38_gated_residual_hf_forward(hf_model, strict=False)
    install_qwen38_moe_hf_forward(hf_model, max_tokens=2048, strict=False)
    install_qwen38_ple_hf_forward(hf_model, strict=False)
    install_row_metadata(
        hf_model.model.language_model,
        validator=_gdn_right_padded_lengths,
        compact_masks=True,
    )
    install_chunked_output(hf_model)
    hf_model.config.use_cache = False
    hf_model.config.text_config.use_cache = False

    veomni_model.eval()
    hf_model.eval()

    # Non-128-aligned +1 segment lengths verify GDN, QSA, GR, MoE, and PLE boundary resets.
    lengths = [37, 130, 1025]
    total_tokens = sum(lengths)
    seq_inputs = [
        torch.randint(10, 240000, (1, L), device="cuda", dtype=torch.long) for L in lengths
    ]
    packed_ids = torch.cat(seq_inputs, dim=1)
    pos_1d = torch.cat(
        [torch.arange(L, device="cuda", dtype=torch.long) for L in lengths]
    ).unsqueeze(0)
    # 4-plane position_ids: plane 0 is text-axis positions, planes 1..3 are M-RoPE.
    packed_pos = pos_1d.unsqueeze(0).expand(4, 1, total_tokens).contiguous()
    cu_seqlens = torch.tensor(
        [0, lengths[0], lengths[0] + lengths[1], total_tokens],
        device="cuda",
        dtype=torch.int32,
    )

    with torch.inference_mode():
        veomni_logits = veomni_model(
            input_ids=packed_ids,
            position_ids=packed_pos,
            cu_seq_lens_q=cu_seqlens,
            use_cache=False,
        ).logits.squeeze(0)

        hf_logits_parts = []
        for ids_i, L in zip(seq_inputs, lengths, strict=True):
            pos_i = torch.arange(L, device="cuda", dtype=torch.long).unsqueeze(0)
            logits_i = hf_model(
                input_ids=ids_i,
                position_ids=pos_i,
                use_cache=False,
            ).logits.squeeze(0)
            hf_logits_parts.append(logits_i)
        hf_logits = torch.cat(hf_logits_parts, dim=0)

    assert veomni_logits.dtype is torch.bfloat16
    assert _diff_bits(veomni_logits, hf_logits) == 0

    # Also verify chunked selected-logprob parity via ScoringRequest.
    labels = torch.randint(10, 240000, (total_tokens,), device="cuda", dtype=torch.long)
    indices = torch.arange(total_tokens, device="cuda", dtype=torch.long)
    temps = torch.full((total_tokens,), 1.0, device="cuda", dtype=torch.float32)
    vocab_mask = torch.zeros(248320, device="cuda", dtype=torch.bool)
    vocab_mask[248056:248058] = True
    vocab_mask[248077:] = True

    with torch.inference_mode():
        veomni_scores = veomni_model(
            input_ids=packed_ids,
            position_ids=packed_pos,
            cu_seq_lens_q=cu_seqlens,
            use_cache=False,
            _qwen38_scoring=ScoringRequest(
                indices=indices,
                labels=labels,
                temperatures=temps.view(torch.int32),
                vocabulary_mask=vocab_mask,
                calculate_entropy=True,
                chunk_size=512,
            ),
        )["qwen38_scores"]

        hf_logprobs_parts = []
        hf_entropy_parts = []
        cursor = 0
        for ids_i, L in zip(seq_inputs, lengths, strict=True):
            pos_i = torch.arange(L, device="cuda", dtype=torch.long).unsqueeze(0)
            res_i = hf_model(
                input_ids=ids_i,
                position_ids=pos_i,
                use_cache=False,
                _qwen38_scoring=ScoringRequest(
                    indices=torch.arange(L, device="cuda", dtype=torch.long),
                    labels=labels[cursor : cursor + L],
                    temperatures=temps[cursor : cursor + L].view(torch.int32),
                    vocabulary_mask=vocab_mask,
                    calculate_entropy=True,
                    chunk_size=512,
                ),
            )["qwen38_scores"]
            hf_logprobs_parts.append(res_i["log_probs"])
            hf_entropy_parts.append(res_i["entropy"])
            cursor += L
        hf_logprobs = torch.cat(hf_logprobs_parts, dim=0)
        hf_entropy = torch.cat(hf_entropy_parts, dim=0)

    assert _diff_bits(veomni_scores["log_probs"], hf_logprobs) == 0
    assert _diff_bits(veomni_scores["entropy"], hf_entropy) == 0

    # Verify forward + backward with QSA gradient checkpointing and frozen PLE/visual.
    for name, param in veomni_model.named_parameters():
        if ".ple." in name or name.startswith(("model.visual.", "visual.")):
            param.requires_grad_(False)
        else:
            param.requires_grad_(True)
    veomni_model.train()
    enable_qsa_gradient_checkpointing(veomni_model, min_sequence=512)

    veomni_model.zero_grad(set_to_none=True)
    scores_train = veomni_model(
        input_ids=packed_ids,
        position_ids=packed_pos,
        cu_seq_lens_q=cu_seqlens,
        use_cache=False,
        _qwen38_scoring=ScoringRequest(
            indices=indices,
            labels=labels,
            temperatures=temps.view(torch.int32),
            vocabulary_mask=vocab_mask,
            calculate_entropy=False,
            chunk_size=512,
        ),
    )["qwen38_scores"]
    loss = -scores_train["log_probs"].mean()
    loss.backward()

    grad_count = 0
    for name, param in veomni_model.named_parameters():
        if not param.requires_grad:
            assert param.grad is None, f"Frozen param {name} unexpectedly received grad"
        elif param.grad is not None:
            assert torch.isfinite(param.grad).all(), f"Non-finite grad on {name}"
            grad_count += 1
    assert grad_count > 0


def test_veomni_qwen38_ple_cpu_offload_placement_mmap_and_fsdp_exclusion_cpu(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """CPU contract: PLE ngram_embedding stays frozen CPU BF16, zero-copy mmap-loaded, FSDP-excluded."""
    import json
    from safetensors.torch import save_file
    from veomni.distributed import torch_parallelize as tp_mod
    from veomni.models.auto import build_foundation_model
    from veomni.models.checkpoint import weights as weights_mod

    from invariant_kernel.integrations.veomni._common import exclude_cpu_params_from_fsdp2
    from invariant_kernel.integrations.veomni.qwen3_8 import (
        build_qwen38_veomni_eager_ops_config,
        install_qwen38_ple_cpu_offload,
        ple_ngram_parameters,
    )

    cfg = _tiny_qwen38_config(with_ple=True)
    meta_model = build_foundation_model(
        config_path=cfg,
        weights_path=None,
        torch_dtype="float32",
        attn_implementation="sdpa",
        ops_implementation=build_qwen38_veomni_eager_ops_config(),
        init_device="meta",
    )

    ple_emb = meta_model.model.language_model.layers[1].ple.ple_embedding
    logical_rows = int(ple_emb.rows_per_checkpoint_shard)
    head_dim = int(ple_emb.ngram_embedding["shard_0"].embedding_dim)
    torch.manual_seed(77)
    saved_shards: dict[str, torch.Tensor] = {}
    for idx in range(len(ple_emb.ngram_embedding)):
        key = f"model.language_model.layers.1.ple.ple_embedding.ngram_embedding.shard_{idx}.weight"
        saved_shards[key] = torch.randn((logical_rows, head_dim), dtype=torch.bfloat16)

    shard_file = tmp_path / "model-00001-of-00001.safetensors"
    save_file(saved_shards, str(shard_file))
    (tmp_path / "model.safetensors.index.json").write_text(
        json.dumps({"weight_map": {k: shard_file.name for k in saved_shards}}),
        encoding="utf-8",
    )

    before_ids = [id(p) for p in ple_ngram_parameters(meta_model)]
    info = install_qwen38_ple_cpu_offload(meta_model, weights_path=tmp_path)
    assert info["ple_ngram_shards"] == len(saved_shards)
    assert info["ple_ngram_mmap_preloaded"] == len(saved_shards)
    assert info["ple_ngram_preloaded_names"] == set(saved_shards)
    assert [id(p) for p in ple_ngram_parameters(meta_model)] == before_ids

    for idx, (key, expected) in enumerate(saved_shards.items()):
        weight = ple_emb.ngram_embedding[f"shard_{idx}"].weight
        assert weight.device.type == "cpu"
        assert weight.dtype is torch.bfloat16
        assert not weight.requires_grad
        assert getattr(weight, "_qwen38_ple_cpu_offloaded", False) is True
        assert getattr(weight, "_qwen38_ple_cpu_mmap_loaded", False) is True
        assert torch.equal(weight, expected), f"Shard {key} mismatch after mmap load"

    # Immune to model.float(), model.bfloat16(), and to_empty().
    meta_model.float()
    meta_model.bfloat16()
    meta_model.to_empty(device="cpu")
    for idx, expected in enumerate(saved_shards.values()):
        weight = ple_emb.ngram_embedding[f"shard_{idx}"].weight
        assert weight.device.type == "cpu"
        assert weight.dtype is torch.bfloat16
        assert not weight.requires_grad
        assert torch.equal(weight, expected)

    # Verify exclude_cpu_params_from_fsdp2 injects ignored_params, skips preloaded keys,
    # and removes preloaded keys from post_process_after_weight_loading.
    seen_ignored: list[set[int]] = []
    seen_left: list[set[str]] = []

    def _fake_fully_shard(mod, *args, **kwargs):
        seen_ignored.append({id(p) for p in (kwargs.get("ignored_params") or ())})
        return mod

    def _fake_post_process(model, buffer_dict, parameter_names_left=None, **kwargs):
        seen_left.append(set(parameter_names_left or ()))

    monkeypatch.setattr(tp_mod, "fully_shard", _fake_fully_shard)
    monkeypatch.setattr(weights_mod, "post_process_after_weight_loading", _fake_post_process)

    with exclude_cpu_params_from_fsdp2(info["ple_ngram_params"], info["ple_ngram_preloaded_names"]):
        tp_mod.fully_shard(meta_model.model.language_model.layers[1])
        tp_mod.fully_shard(meta_model.model.language_model.layers[0])
        skip_fn = weights_mod._skip_without_loading_fn(meta_model, None)
        assert all(skip_fn(k) for k in saved_shards)
        assert not skip_fn("model.language_model.embed_tokens.weight")
        weights_mod.post_process_after_weight_loading(
            meta_model,
            {},
            parameter_names_left=set(saved_shards) | {"other.weight"},
        )

    assert seen_ignored[0] == {id(p) for p in info["ple_ngram_params"]}
    assert seen_ignored[1] == set()
    assert seen_left == [{"other.weight"}]

    # Without weights_path (random-init meta path), guarded _apply materializes on CPU BF16.
    meta_rand = build_foundation_model(
        config_path=cfg,
        weights_path=None,
        torch_dtype="float32",
        attn_implementation="sdpa",
        ops_implementation=build_qwen38_veomni_eager_ops_config(),
        init_device="meta",
    )
    info_rand = install_qwen38_ple_cpu_offload(meta_rand, weights_path=None)
    assert info_rand["ple_ngram_mmap_preloaded"] == 0
    meta_rand.float()
    meta_rand.to_empty(device="cpu")
    for p in ple_ngram_parameters(meta_rand):
        assert p.device.type == "cpu" and p.dtype is torch.bfloat16 and not p.requires_grad


def test_veomni_async_offload_reset_and_swap_adamw_lifecycle_cpu() -> None:
    """CPU contract: async_offload reset wiring + SwapAdamW override + host-resident offload skip."""
    pytest.importorskip("verl")
    pytest.importorskip("veomni")
    from veomni.distributed.async_offload import apply_async_activation_offload
    from veomni.optim.swap_adamw import SwapAdamW
    from invariant_kernel.integrations.veomni.compat import (
        _is_host_resident_optimizer,
        _reset_veomni_async_activation_offload,
        install_veomni_verl_compat,
    )

    install_veomni_verl_compat()
    import verl.workers.engine.veomni.transformer_impl as veomni_ti
    import verl.workers.engine.veomni.utils as veomni_utils

    assert getattr(veomni_ti.VeOmniEngine._build_optimizer, "_veomni_override_opt_patched", False)
    assert getattr(
        veomni_ti.VeOmniEngine.forward_backward_batch, "_async_offload_reset_patched", False
    )

    # 1. Verify async_offload attachment + _reset_veomni_async_activation_offload lifecycle.
    class _TinyBlock(torch.nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.lin = torch.nn.Linear(16, 16, bias=False)

        def forward(self, hidden_states: torch.Tensor) -> torch.Tensor:
            return self.lin(hidden_states)

    class _TinyNet(torch.nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.model = torch.nn.Module()
            self.model.language_model = torch.nn.Module()
            self.model.language_model.layers = torch.nn.ModuleList([_TinyBlock(), _TinyBlock()])
            self.config = SimpleNamespace(model_type="qwen4_exp")

    net = _TinyNet()
    apply_async_activation_offload(
        net,
        ["model.language_model.layers.{*}"],
        host_cache_limit_bytes=16 * 1024 * 1024,
    )
    mgr = net.model.language_model.layers[0]._veomni_offload_manager
    mgr.get_cnt(0)
    mgr.get_cnt(1)
    assert mgr.getcnt._block_idx == 1

    reset_count = _reset_veomni_async_activation_offload(net, sync_streams=True)
    assert reset_count == 1
    assert mgr.getcnt._block_idx == -1
    assert len(mgr.items) == 0

    # Calling offload_veomni_model_to_cpu resets managers AND drains idle pooled host buffers.
    buf, key = mgr.host_buffer_pool.acquire(torch.empty((4, 16), dtype=torch.bfloat16))
    mgr.host_buffer_pool.release(buf, key)
    assert mgr.host_buffer_pool.cached_bytes > 0
    mgr.get_cnt(0)
    assert mgr.getcnt._block_idx == 0
    # Default reset (inter-microbatch) preserves the warm host buffer pool.
    _reset_veomni_async_activation_offload(net, sync_streams=False)
    assert mgr.getcnt._block_idx == -1
    assert mgr.host_buffer_pool.cached_bytes > 0
    # CPU offload between RL steps resets managers AND clears idle host pool buffers.
    mgr.get_cnt(0)
    veomni_utils.offload_veomni_model_to_cpu(net, empty_cache=False)
    assert mgr.getcnt._block_idx == -1
    assert mgr.host_buffer_pool.cached_bytes == 0

    # 2. Verify VeOmniEngine._build_optimizer respects override_optimizer_config -> SwapAdamW.
    fake_engine = SimpleNamespace(
        optimizer_config=SimpleNamespace(
            optimizer="adamw",
            lr=1e-4,
            betas=(0.9, 0.999),
            weight_decay=0.01,
            override_optimizer_config={
                "state_offload": "cpu",
                "state_offload_device_memory_fraction": 0.5,
                "state_offload_pin_memory": False,
            },
        ),
        data_parallel_mode="fsdp2",
    )
    opt = veomni_ti.VeOmniEngine._build_optimizer(fake_engine, net)
    assert isinstance(opt, SwapAdamW)
    assert _is_host_resident_optimizer(opt) is True
    assert opt.device_memory_fraction == pytest.approx(0.5)

    # offload_veomni_optimizer / load_veomni_optimizer must leave SwapAdamW's host states intact.
    veomni_utils.offload_veomni_optimizer(opt)
    veomni_utils.load_veomni_optimizer(opt, "cpu")
    x = torch.randn(2, 16)
    out = net.model.language_model.layers[1](net.model.language_model.layers[0](x))
    out.sum().backward()
    opt.step()
    assert all(s["step"] == 1 for s in opt.state.values())


@_REQUIRE_SM100
@pytest.mark.gpu
@pytest.mark.sm100
@pytest.mark.stack
@pytest.mark.gate1
def test_veomni_qwen38_ple_cpu_offload_and_async_act_offload_zero_ulp_on_sm100() -> None:
    """1-GPU SM100 verification: CPU-offloaded BF16 PLE + VeOmni async_offload + SwapAdamW 0-ULP."""
    pytest.importorskip("verl")
    pytest.importorskip("veomni")
    from veomni.distributed.async_offload import apply_async_activation_offload
    from veomni.optim.swap_adamw import SwapAdamW

    from invariant_kernel.integrations.transformers.qwen3_8.chunked_output import ScoringRequest
    from invariant_kernel.integrations.transformers.qwen3_8.qsa_config import (
        enable_qsa_gradient_checkpointing,
    )
    from invariant_kernel.integrations.veomni.compat import (
        _reset_veomni_async_activation_offload,
        install_veomni_verl_compat,
    )
    from invariant_kernel.integrations.veomni.qwen3_8 import (
        install_qwen38_ple_cpu_offload,
        install_qwen38_veomni_forward,
        ple_ngram_parameters,
    )

    install_veomni_verl_compat()
    import verl.workers.engine.veomni.utils as veomni_utils

    torch.manual_seed(2027)
    cfg = _tiny_qwen38_config(with_ple=True)

    gpu_model = _build_veomni_tiny_qwen38(cfg, device="cuda")
    with torch.no_grad():
        for name, param in gpu_model.named_parameters():
            if name.endswith(".A_log"):
                param.data.copy_(torch.empty_like(param, dtype=torch.float32).uniform_(-2.0, 0.5))
            elif "norm" in name or "hc_norm" in name:
                param.data.normal_(0.0, 0.05)
            else:
                param.data.normal_(0.0, 0.02)
            if ".ngram_embedding." in name:
                param.data.copy_(param.data.to(torch.bfloat16).to(torch.float32))

    # Build an exact twin whose PLE ngram_embedding lives exclusively on CPU in BF16.
    cpu_ple_model = _build_veomni_tiny_qwen38(cfg, device="cuda")
    with torch.no_grad():
        for (n1, p1), (n2, p2) in zip(
            gpu_model.named_parameters(), cpu_ple_model.named_parameters(), strict=True
        ):
            assert n1 == n2
            p2.data.copy_(p1.data)
        for (n1, b1), (n2, b2) in zip(
            gpu_model.named_buffers(), cpu_ple_model.named_buffers(), strict=True
        ):
            assert n1 == n2
            b2.data.copy_(b1.data)

    install_qwen38_veomni_forward(gpu_model, strict=False, install_vision=False, max_tokens=2048)
    install_qwen38_veomni_forward(
        cpu_ple_model, strict=False, install_vision=False, max_tokens=2048
    )
    ple_info = install_qwen38_ple_cpu_offload(cpu_ple_model, weights_path=None)
    assert ple_info["ple_ngram_shards"] == 4

    # Freeze PLE & visual and prove ngram_embedding stays 0 GPU bytes across .to("cuda") & load_veomni_model_to_gpu.
    for name, param in cpu_ple_model.named_parameters():
        if ".ple." in name or name.startswith(("model.visual.", "visual.")):
            param.requires_grad_(False)
        else:
            param.requires_grad_(True)

    cpu_ple_model.to("cuda")
    cpu_ple_model.float()
    cpu_ple_model.bfloat16()
    # Restore FP32 RoPE inv_freq buffer (which align_text_rope_inv_freq_cpu_fp32 runs after dtype casts).
    from invariant_kernel.integrations.veomni._common import align_text_rope_inv_freq_cpu_fp32
    from invariant_kernel.integrations.veomni.qwen3_8 import _QWEN38_SPEC

    align_text_rope_inv_freq_cpu_fp32(cpu_ple_model, _QWEN38_SPEC)
    veomni_utils.load_veomni_model_to_gpu(cpu_ple_model)
    for p in ple_ngram_parameters(cpu_ple_model):
        assert p.device.type == "cpu"
        assert p.dtype is torch.bfloat16
        assert not p.requires_grad
    gpu_ple_bytes = sum(
        p.numel() * p.element_size()
        for p in ple_ngram_parameters(cpu_ple_model)
        if p.device.type != "cpu"
    )
    assert gpu_ple_bytes == 0

    lengths = [37, 130, 513]
    total_tokens = sum(lengths)
    packed_ids = torch.randint(10, 240000, (1, total_tokens), device="cuda", dtype=torch.long)
    pos_1d = torch.cat(
        [torch.arange(L, device="cuda", dtype=torch.long) for L in lengths]
    ).unsqueeze(0)
    packed_pos = pos_1d.unsqueeze(0).expand(4, 1, total_tokens).contiguous()
    cu_seqlens = torch.tensor(
        [0, lengths[0], lengths[0] + lengths[1], total_tokens],
        device="cuda",
        dtype=torch.int32,
    )
    labels = torch.randint(10, 240000, (total_tokens,), device="cuda", dtype=torch.long)
    indices = torch.arange(total_tokens, device="cuda", dtype=torch.long)
    temps = torch.full((total_tokens,), 1.0, device="cuda", dtype=torch.float32)
    vocab_mask = torch.zeros(248320, device="cuda", dtype=torch.bool)
    vocab_mask[248056:248058] = True
    vocab_mask[248077:] = True

    gpu_model.eval()
    cpu_ple_model.eval()
    with torch.no_grad():
        ref_logits = gpu_model(
            input_ids=packed_ids,
            position_ids=packed_pos,
            cu_seq_lens_q=cu_seqlens,
            use_cache=False,
        ).logits
        cand_logits = cpu_ple_model(
            input_ids=packed_ids,
            position_ids=packed_pos,
            cu_seq_lens_q=cu_seqlens,
            use_cache=False,
        ).logits
        ref_lp = gpu_model(
            input_ids=packed_ids,
            position_ids=packed_pos,
            cu_seq_lens_q=cu_seqlens,
            use_cache=False,
            _qwen38_scoring=ScoringRequest(
                indices=indices,
                labels=labels,
                temperatures=temps.view(torch.int32),
                vocabulary_mask=vocab_mask,
                calculate_entropy=False,
                chunk_size=512,
            ),
        )["qwen38_scores"]["log_probs"]
        cand_lp = cpu_ple_model(
            input_ids=packed_ids,
            position_ids=packed_pos,
            cu_seq_lens_q=cu_seqlens,
            use_cache=False,
            _qwen38_scoring=ScoringRequest(
                indices=indices,
                labels=labels,
                temperatures=temps.view(torch.int32),
                vocabulary_mask=vocab_mask,
                calculate_entropy=False,
                chunk_size=512,
            ),
        )["qwen38_scores"]["log_probs"]

    assert _diff_bits(cand_logits, ref_logits) == 0
    assert _diff_bits(cand_lp, ref_lp) == 0

    # Attach VeOmni async activation offload + gradient checkpointing + QSA SAC,
    # verify 0-ULP forward parity + backward + SwapAdamW step + manager reset!
    apply_async_activation_offload(
        cpu_ple_model,
        ["model.language_model.layers.{*}"],
        host_cache_limit_bytes=2 * 1024**3,
    )
    enable_qsa_gradient_checkpointing(cpu_ple_model, min_sequence=512)
    cpu_ple_model.train()

    with torch.no_grad():
        eval_offload_lp = cpu_ple_model(
            input_ids=packed_ids,
            position_ids=packed_pos,
            cu_seq_lens_q=cu_seqlens,
            use_cache=False,
            _qwen38_scoring=ScoringRequest(
                indices=indices,
                labels=labels,
                temperatures=temps.view(torch.int32),
                vocabulary_mask=vocab_mask,
                calculate_entropy=False,
                chunk_size=512,
            ),
        )["qwen38_scores"]["log_probs"]
    assert _diff_bits(eval_offload_lp, ref_lp) == 0

    cpu_ple_model.zero_grad(set_to_none=True)
    train_scores = cpu_ple_model(
        input_ids=packed_ids,
        position_ids=packed_pos,
        cu_seq_lens_q=cu_seqlens,
        use_cache=False,
        _qwen38_scoring=ScoringRequest(
            indices=indices,
            labels=labels,
            temperatures=temps.view(torch.int32),
            vocabulary_mask=vocab_mask,
            calculate_entropy=False,
            chunk_size=512,
        ),
    )["qwen38_scores"]
    assert _diff_bits(train_scores["log_probs"].detach(), ref_lp) == 0

    mgr = cpu_ple_model.model.language_model.layers[0]._veomni_offload_manager
    assert mgr.host_buffer_pool.allocations > 0, "Expected VeOmni async activation offload to allocate pinned host buffers"

    (-train_scores["log_probs"].mean()).backward()
    assert _reset_veomni_async_activation_offload(cpu_ple_model, sync_streams=True) == 1
    assert len(mgr.items) == 0 and mgr.getcnt._block_idx == -1
    assert _reset_veomni_async_activation_offload(
        cpu_ple_model, sync_streams=True, clear_host_pool=True
    ) == 1
    assert mgr.host_buffer_pool.cached_bytes == 0

    # Verify PLE key_proj (10240, 2560) routes through SM100 linear at 0-ULP across small/odd M.
    from invariant_kernel.kernels.qwen38.linear_sm100 import run_qwen38_vllm_sm100_linear_into

    ple_mod = cpu_ple_model.model.language_model.layers[1].ple
    assert getattr(ple_mod.key_proj, "_qwen38_ple_key_proj_provider", None) == "qwen38_ple_key_sm100_linear"
    key_w = ple_mod.key_proj.weight.detach().to(device="cuda", dtype=torch.bfloat16).contiguous()
    for m_test in (1, 7, 17):
        x_ple = torch.randn((1, m_test, 2560), device="cuda", dtype=torch.bfloat16) * 0.25
        with torch.no_grad():
            got_k = ple_mod.key_proj(x_ple)
            ref_k = torch.empty((m_test, 10240), device="cuda", dtype=torch.bfloat16)
            run_qwen38_vllm_sm100_linear_into(x_ple.reshape(m_test, 2560), key_w, ref_k)
        assert _diff_bits(got_k.reshape(m_test, 10240), ref_k) == 0

    # Verify SwapAdamW updates trainable params on GPU and leaves 0-byte device moment storages.
    trainable_params = [p for p in cpu_ple_model.parameters() if p.requires_grad]
    opt = SwapAdamW(trainable_params, lr=1e-4, device_memory_fraction=0.2, pin_memory=True)
    opt.step()
    for p in trainable_params:
        for key in ("exp_avg", "exp_avg_sq"):
            assert opt._device_states[p][key].untyped_storage().nbytes() == 0
    for p in ple_ngram_parameters(cpu_ple_model):
        assert p.grad is None and p.device.type == "cpu" and p.dtype is torch.bfloat16


def test_veomni_qwen38_a_log_device_passthrough_and_ple_key_proj_binding_cpu() -> None:
    """CPU contract: A_log guard passes FP32-preserving moves through _apply and PLE binds key_proj."""
    pytest.importorskip("veomni")
    from invariant_kernel.integrations.veomni.qwen3_8 import (
        _preserve_qwen38_a_log_across_module_to,
        install_qwen38_veomni_forward,
    )

    cfg = _tiny_qwen38_config(with_ple=True)
    model = _build_veomni_tiny_qwen38(cfg, device="cpu")
    install_qwen38_veomni_forward(model, strict=False, install_vision=False, max_tokens=2048)

    ple = model.model.language_model.layers[1].ple
    assert getattr(ple.key_proj, "_qwen38_ple_key_proj_provider", None) == "qwen38_ple_key_sm100_linear"

    # A_log stays FP32 across .bfloat16() cast while FP32-preserving _apply calls see A_log directly.
    lin_attn = model.model.language_model.layers[0].linear_attn
    _preserve_qwen38_a_log_across_module_to(model)
    assert lin_attn.A_log.dtype is torch.float32
    model.bfloat16()
    assert lin_attn.A_log.dtype is torch.float32
    assert lin_attn.in_proj_qkv.weight.dtype is torch.bfloat16

    visited: list[int] = []

    def _fp32_preserving_fn(t: torch.Tensor) -> torch.Tensor:
        visited.append(id(t))
        return t

    lin_attn._apply(_fp32_preserving_fn)
    assert id(lin_attn.A_log) in visited
