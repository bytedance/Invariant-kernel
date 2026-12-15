# Copyright (c) 2026 ByteDance Ltd. and/or its affiliates
# SPDX-License-Identifier: MIT

"""Declarative tiny-model registry and dual-key weight exporters for Layer 2 E2E checks."""

from __future__ import annotations

import importlib.util
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable

import torch
from torch import nn


@dataclass(frozen=True)
class TinyModelSpec:
    """Declarative specification for 1-GPU tiny-model E2E lifecycle verification."""

    name: str
    engine_kind: str
    is_available: Callable[[], bool]
    build_config: Callable[[], Any]
    build_hf_model: Callable[[Any], nn.Module]
    init_weights: Callable[[nn.Module, int], None]
    save_hf_checkpoint: Callable[[nn.Module, Any, Path], None]
    install_training_hooks: Callable[[nn.Module, str], dict[str, Any]]
    build_multimodal_batch: Callable[[Path, torch.device], dict[str, Any]]
    export_dual_weight_iterators: Callable[
        [nn.Module], tuple[list[tuple[str, torch.Tensor]], list[tuple[str, torch.Tensor]]]
    ]
    vllm_engine_kwargs: Callable[[Path], dict[str, Any]]
    compute_training_logprobs: Callable[
        [nn.Module, dict[str, Any], torch.Tensor, torch.device], torch.Tensor
    ]
    use_remove_padding: bool = False
    scoring_kwarg: str = ""
    scoring_result_key: str = ""
    scoring_uses_vocab_mask: bool = False
    prepare_text_training: Callable[[nn.Module], None] | None = None
    is_multimodal: bool = True
    fp32_param_predicate: Callable[[str], bool] | None = None
    vllm_plugins: str = "invariant_kernel"


def _make_synthetic_pil_image(width: int = 64, height: int = 64) -> Any:
    import numpy as np
    from PIL import Image

    rng = np.random.default_rng(2026)
    arr = rng.integers(0, 255, (height, width, 3), dtype=np.uint8)
    return Image.fromarray(arr, mode="RGB")


def _build_clean_checkpoint_state_dict(
    model: nn.Module,
    *,
    preserve_fp32_predicate: Callable[[str], bool] | None = None,
) -> dict[str, torch.Tensor]:
    """Build a checkpoint-format CPU BF16 state dict (preserving FP32 params and unpadding PLE shards)."""
    ple_shard_rows: dict[str, int] = {
        prefix: int(mod.rows_per_checkpoint_shard)
        for prefix, mod in model.named_modules()
        if hasattr(mod, "rows_per_checkpoint_shard") and hasattr(mod, "ngram_embedding")
    }
    clean_sd: dict[str, torch.Tensor] = {}
    for k, v in model.state_dict().items():
        t = v.full_tensor() if hasattr(v, "full_tensor") else v
        t = t.detach().cpu()
        for prefix, rows in ple_shard_rows.items():
            shard_prefix = (
                f"{prefix}.ngram_embedding.shard_" if prefix else "ngram_embedding.shard_"
            )
            if k.startswith(shard_prefix) and k.endswith(".weight") and t.ndim >= 1 and t.shape[0] > rows:
                t = t[:rows]
                break
        keep_fp32 = k == "A_log" or k.endswith(".A_log") or (
            preserve_fp32_predicate is not None and preserve_fp32_predicate(k)
        )
        if t.is_floating_point() and not keep_fp32:
            t = t.to(torch.bfloat16)
        clean_sd[k] = t.contiguous()
    return clean_sd


def _export_canonical_and_split_expert_weights(
    model: nn.Module,
    *,
    preserve_fp32_predicate: Callable[[str], bool] | None = None,
) -> tuple[list[tuple[str, torch.Tensor]], list[tuple[str, torch.Tensor]]]:
    """Yield canonical 3D expert weights AND split 2D per-expert weights."""
    sd = _build_clean_checkpoint_state_dict(
        model, preserve_fp32_predicate=preserve_fp32_predicate
    )
    canonical = list(sd.items())
    split_items: list[tuple[str, torch.Tensor]] = []
    for name, tensor in canonical:
        if name.endswith("experts.gate_up_proj") and tensor.ndim == 3:
            prefix = name[: -len("gate_up_proj")]
            half = tensor.shape[1] // 2
            for e in range(tensor.shape[0]):
                split_items.append((f"{prefix}{e}.gate_proj.weight", tensor[e, :half].contiguous()))
                split_items.append((f"{prefix}{e}.up_proj.weight", tensor[e, half:].contiguous()))
        elif name.endswith("experts.down_proj") and tensor.ndim == 3:
            prefix = name[: -len("down_proj")]
            for e in range(tensor.shape[0]):
                split_items.append((f"{prefix}{e}.down_proj.weight", tensor[e].contiguous()))
        else:
            split_items.append((name, tensor))
    return canonical, split_items


def _save_bf16_ckpt_with_tokenizer(
    model: nn.Module,
    cfg: Any,
    ckpt_dir: Path,
    *,
    preserve_fp32_predicate: Callable[[str], bool],
    snapshot_candidates: tuple[Path, ...],
    copy_files: tuple[str, ...],
    require_file: str | None = None,
) -> None:
    ckpt_dir.mkdir(parents=True, exist_ok=True)
    cfg.save_pretrained(ckpt_dir)
    clean_sd = _build_clean_checkpoint_state_dict(
        model, preserve_fp32_predicate=preserve_fp32_predicate
    )
    model.save_pretrained(ckpt_dir, state_dict=clean_sd)
    for candidate in snapshot_candidates:
        found = (
            (candidate / require_file).is_file()
            if require_file is not None
            else candidate.is_dir()
        )
        if found:
            for fname in copy_files:
                src = candidate / fname
                if src.is_file():
                    (ckpt_dir / fname).write_bytes(src.read_bytes())
            break


def _qwen_vl_multimodal_batch(
    ckpt_dir: Path,
    device: torch.device,
    *,
    trust_remote_code: bool = False,
) -> dict[str, Any]:
    from transformers import AutoProcessor

    image = _make_synthetic_pil_image(64, 64)
    processor = AutoProcessor.from_pretrained(ckpt_dir, trust_remote_code=trust_remote_code)
    messages = [
        {
            "role": "user",
            "content": [
                {"type": "image", "image": image},
                {"type": "text", "text": "Describe the image briefly."},
            ],
        }
    ]
    text = processor.apply_chat_template(
        messages, tokenize=False, add_generation_prompt=True
    )
    inputs = processor(text=[text], images=[image], return_tensors="pt")
    out: dict[str, Any] = {
        "prompt": text,
        "image": image,
        "input_ids": inputs["input_ids"].to(device),
        "attention_mask": inputs["attention_mask"].to(device),
    }
    if "pixel_values" in inputs:
        out["pixel_values"] = inputs["pixel_values"].to(device=device, dtype=torch.bfloat16)
    if "image_grid_thw" in inputs:
        out["image_grid_thw"] = inputs["image_grid_thw"].to(device)
    return out


def _qwen_vl_training_logprobs(
    model: nn.Module,
    batch: dict[str, Any],
    full_ids: torch.Tensor,
    device: torch.device,
    *,
    family: str,
) -> torch.Tensor:
    if family == "qwen35":
        from invariant_kernel.integrations.transformers.qwen3_5.chunked_output import (
            ScoringRequest,
        )
        scoring_kwarg, result_key = "_qwen35_scoring", "qwen35_scores"
    else:
        from invariant_kernel.integrations.transformers.qwen3_8.chunked_output import (
            ScoringRequest,
        )
        scoring_kwarg, result_key = "_qwen38_scoring", "qwen38_scores"
    from invariant_kernel.integrations.verl.rollout_sampling import fp32_bits

    seq = full_ids.to(device).unsqueeze(0)
    attn_mask = torch.ones_like(seq)
    pos = torch.arange(seq.shape[1], device=device, dtype=torch.long).unsqueeze(0)
    labels = torch.roll(seq.squeeze(0), shifts=-1, dims=0)
    temps = torch.ones_like(labels, dtype=torch.float32)
    req = ScoringRequest(
        indices=torch.arange(seq.shape[1], device=device),
        labels=labels,
        temperatures=fp32_bits(temps),
        vocabulary_mask=torch.zeros(
            model.lm_head.weight.shape[0], device=device, dtype=torch.bool
        ),
        calculate_entropy=False,
        calculate_sum_pi_squared=False,
        chunk_size=512,
    )
    kwargs: dict[str, Any] = {
        "input_ids": seq,
        "attention_mask": attn_mask,
        "position_ids": pos,
        scoring_kwarg: req,
    }
    if "pixel_values" in batch:
        kwargs["pixel_values"] = batch["pixel_values"]
    if "image_grid_thw" in batch:
        kwargs["image_grid_thw"] = batch["image_grid_thw"]
        img_tok_id = getattr(model.config, "image_token_id", 248056)
        mm_type = (seq == img_tok_id).long()
        kwargs["mm_token_type_ids"] = mm_type
        if hasattr(getattr(model, "model", None), "get_rope_index"):
            pos_3d, _ = model.model.get_rope_index(
                input_ids=seq,
                image_grid_thw=batch["image_grid_thw"],
                mm_token_type_ids=mm_type,
                attention_mask=attn_mask,
            )
            text_pos = pos.unsqueeze(0).to(dtype=pos_3d.dtype)
            kwargs["position_ids"] = torch.cat([text_pos, pos_3d], dim=0)
    with torch.inference_mode():
        return model(**kwargs)[result_key]["log_probs"]


# ---------------------------------------------------------------------------
# Qwen3.5-MoE tiny spec (3 GDN + 1 full_attention + depth=1 ViT)
# ---------------------------------------------------------------------------


def _qwen35_available() -> bool:
    return (
        importlib.util.find_spec("transformers") is not None
        and importlib.util.find_spec("vllm") is not None
    )


def _qwen35_build_config() -> Any:
    from transformers import Qwen3_5MoeConfig

    return Qwen3_5MoeConfig(
        architectures=["Qwen3_5MoeForConditionalGeneration"],
        text_config={
            "vocab_size": 248320,
            "hidden_size": 2048,
            "num_hidden_layers": 4,
            "layer_types": [
                "linear_attention",
                "linear_attention",
                "linear_attention",
                "full_attention",
            ],
            "num_attention_heads": 16,
            "num_key_value_heads": 2,
            "head_dim": 256,
            "linear_num_key_heads": 16,
            "linear_num_value_heads": 32,
            "linear_key_head_dim": 128,
            "linear_value_head_dim": 128,
            "linear_conv_kernel_dim": 4,
            "num_experts": 256,
            "num_experts_per_tok": 8,
            "moe_intermediate_size": 512,
            "shared_expert_intermediate_size": 512,
            "hidden_act": "silu",
            "rms_norm_eps": 1e-6,
            "tie_word_embeddings": False,
            "output_router_logits": False,
            "router_aux_loss_coef": 0.0,
            "use_cache": False,
            "rope_parameters": {
                "rope_type": "default",
                "rope_theta": 10_000_000.0,
                "partial_rotary_factor": 0.25,
                "mrope_interleaved": True,
                "mrope_section": [11, 11, 10],
            },
        },
        vision_config={
            "depth": 1,
            "hidden_size": 1152,
            "intermediate_size": 4304,
            "num_heads": 16,
            "out_hidden_size": 2048,
            "patch_size": 16,
            "spatial_merge_size": 2,
            "temporal_patch_size": 2,
            "num_position_embeddings": 2304,
        },
        tie_word_embeddings=False,
    )


def _qwen35_build_hf_model(cfg: Any) -> nn.Module:
    from transformers import Qwen3_5MoeForConditionalGeneration

    from invariant_kernel.integrations.transformers.qwen3_5.modeling import (
        preserve_qwen35_a_log_across_module_to,
    )

    model = Qwen3_5MoeForConditionalGeneration(cfg)
    preserve_qwen35_a_log_across_module_to(model)
    for layer in model.model.language_model.layers:
        if not hasattr(layer, "layer_type") and hasattr(layer, "block_type"):
            layer.layer_type = layer.block_type
    return model


def _qwen35_init_weights(model: nn.Module, seed: int) -> None:
    torch.manual_seed(seed)
    with torch.no_grad():
        for name, param in model.named_parameters():
            if name.endswith("linear_attn.A_log"):
                param.data = torch.empty(
                    param.shape, device=param.device, dtype=torch.float32
                ).uniform_(-2.5, -0.4)
            elif name.endswith("linear_attn.dt_bias"):
                param.data = (
                    torch.randn(param.shape, device=param.device, dtype=torch.float32) * 0.05
                ).to(param.dtype)
            elif name.endswith("norm.weight") and "linear_attn" in name:
                param.data.uniform_(0.85, 1.15)
            elif name.endswith("norm.weight") or name.endswith("layernorm.weight"):
                param.data.uniform_(-0.08, 0.08)
            elif "conv1d" in name:
                param.data.normal_(mean=0.0, std=0.1)
            elif name.endswith("bias"):
                param.data.zero_()
            else:
                param.data.normal_(mean=0.0, std=0.02)


def _qwen35_save_ckpt(model: nn.Module, cfg: Any, ckpt_dir: Path) -> None:
    _save_bf16_ckpt_with_tokenizer(
        model,
        cfg,
        ckpt_dir,
        preserve_fp32_predicate=_is_qwen35_a_log_param,
        snapshot_candidates=(Path("./models/Qwen3.5-35B-A3B"),),
        copy_files=(
            "tokenizer.json",
            "tokenizer_config.json",
            "vocab.json",
            "merges.txt",
            "preprocessor_config.json",
            "processor_config.json",
            "chat_template.jinja",
        ),
    )


def _qwen35_install_hooks(model: nn.Module, engine_kind: str) -> dict[str, Any]:
    if engine_kind == "veomni":
        from invariant_kernel.integrations.veomni.qwen3_5 import (
            install_qwen35_veomni_forward,
        )

        return install_qwen35_veomni_forward(model, strict=False, install_vision=True)
    from invariant_kernel.integrations.transformers.qwen3_5.modeling import (
        install_qwen35_hf_forward,
    )

    return install_qwen35_hf_forward(model, strict=False)


def _qwen35_multimodal_batch(ckpt_dir: Path, device: torch.device) -> dict[str, Any]:
    return _qwen_vl_multimodal_batch(ckpt_dir, device, trust_remote_code=False)


def _qwen35_vllm_kwargs(ckpt_dir: Path) -> dict[str, Any]:
    from invariant_kernel.integrations.vllm.compilation import (
        qwen35_invariant_compilation_config,
    )

    return {
        "model": str(ckpt_dir),
        "dtype": "bfloat16",
        "tensor_parallel_size": 1,
        "gpu_memory_utilization": 0.35,
        "max_model_len": 512,
        "max_num_seqs": 4,
        "enable_sleep_mode": True,
        "enforce_eager": False,
        "block_size": 128,
        "enable_prefix_caching": False,
        "mm_device_do_normalize": False,
        "mm_processor_cache_gb": 0,
        "logprobs_mode": "processed_logprobs",
        "mamba_cache_mode": "align",
        "mamba_ssm_cache_dtype": "float32",
        "compilation_config": qwen35_invariant_compilation_config({"cudagraph_capture_sizes": [1, 2, 4]}),
    }


def _qwen35_training_logprobs(
    model: nn.Module,
    batch: dict[str, Any],
    full_ids: torch.Tensor,
    device: torch.device,
) -> torch.Tensor:
    return _qwen_vl_training_logprobs(model, batch, full_ids, device, family="qwen35")


def _qwen35_prepare_text_training(model: nn.Module) -> None:
    for name, param in model.named_parameters():
        if name.startswith(("model.visual.", "visual.")):
            param.requires_grad_(False)
    model.train()
    model.gradient_checkpointing_enable(
        gradient_checkpointing_kwargs={"use_reentrant": False}
    )


# ---------------------------------------------------------------------------
# Gemma 4 tiny spec (1 sliding_attention + 1 full_attention + depth=1 ViT)
# ---------------------------------------------------------------------------


def _gemma4_available() -> bool:
    return (
        importlib.util.find_spec("transformers") is not None
        and importlib.util.find_spec("vllm") is not None
        and importlib.util.find_spec("transformers.models.gemma4") is not None
    )


def _gemma4_text_config(*, num_hidden_layers: int = 2) -> Any:
    from transformers.models.gemma4.configuration_gemma4 import Gemma4TextConfig

    if num_hidden_layers == 2:
        layer_types = ["sliding_attention", "full_attention"]
    else:
        layer_types = [
            "full_attention" if (idx + 1) % 6 == 0 else "sliding_attention"
            for idx in range(num_hidden_layers)
        ]
    return Gemma4TextConfig(
        vocab_size=262144,
        hidden_size=2816,
        intermediate_size=2112,
        num_hidden_layers=num_hidden_layers,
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
        layer_types=layer_types,
    )


def _gemma4_build_config() -> Any:
    from transformers.models.gemma4.configuration_gemma4 import (
        Gemma4Config,
        Gemma4VisionConfig,
    )

    text_cfg = _gemma4_text_config(num_hidden_layers=2)
    vision_cfg = Gemma4VisionConfig(
        hidden_size=1152,
        intermediate_size=4304,
        num_hidden_layers=1,
        num_attention_heads=16,
        num_key_value_heads=16,
        head_dim=72,
    )
    return Gemma4Config(
        architectures=["Gemma4ForConditionalGeneration"],
        text_config=text_cfg,
        vision_config=vision_cfg,
    )


def _gemma4_build_hf_model(cfg: Any) -> nn.Module:
    from invariant_kernel.integrations.transformers.gemma4.modeling import (
        Gemma4ForConditionalGenerationWithSparseSFTLoss,
    )

    return Gemma4ForConditionalGenerationWithSparseSFTLoss(cfg)


def _gemma4_init_weights(model: nn.Module, seed: int) -> None:
    torch.manual_seed(seed)
    with torch.no_grad():
        for name, param in model.named_parameters():
            if not torch.is_floating_point(param):
                continue
            if param.ndim == 0 or name.endswith(".layer_scalar"):
                param.fill_(1.0)
            elif "norm" in name:
                param.uniform_(0.8, 1.2)
            else:
                param.normal_(0.0, 0.02)


def _gemma4_save_ckpt(model: nn.Module, cfg: Any, ckpt_dir: Path) -> None:
    ckpt_dir.mkdir(parents=True, exist_ok=True)
    cfg.save_pretrained(ckpt_dir)
    model.save_pretrained(ckpt_dir)
    local_snapshot = Path("./models/gemma-4-26B-A4B-it")
    if local_snapshot.is_dir():
        for fname in (
            "tokenizer.json",
            "tokenizer_config.json",
            "processor_config.json",
            "chat_template.jinja",
            "generation_config.json",
        ):
            src = local_snapshot / fname
            if src.is_file():
                (ckpt_dir / fname).write_bytes(src.read_bytes())


def _gemma4_install_hooks(model: nn.Module, engine_kind: str) -> dict[str, Any]:
    del engine_kind
    from invariant_kernel.integrations.transformers.gemma4.attention import (
        apply_gemma4_attention_backend,
        prepare_gemma4_attention_backend,
    )
    from invariant_kernel.integrations.transformers.gemma4.chunked_output import (
        install_chunked_output,
    )
    from invariant_kernel.integrations.transformers.gemma4.cute_swa_backward import (
        install_gemma4_cute_swa_backward,
    )
    from invariant_kernel.integrations.transformers.gemma4.invariant_rope import (
        _restore_text_rotary_fp32_buffers,
    )
    from invariant_kernel.integrations.transformers.gemma4.modeling import (
        prepare_gemma4_model_for_training,
    )
    from invariant_kernel.integrations.verl.gemma4.patches.fsdp import (
        _freeze_gemma4_vision_tower,
    )

    prepare_gemma4_attention_backend("triton_gqa")
    apply_gemma4_attention_backend(model, "triton_gqa")

    orig_text_cfg = model.config.text_config
    swap_for_tiny = int(getattr(orig_text_cfg, "num_hidden_layers", 30)) != 30
    if swap_for_tiny:
        # validate_config() enforces the 30-layer production layout; swap only
        # model.config.text_config transiently while keeping rotary_emb.config
        # intact on the 2-layer tiny model so all real training optimizations bind.
        model.config.text_config = _gemma4_text_config(num_hidden_layers=30)
    try:
        prepare_gemma4_model_for_training(model, enable_training_optimizations=True)
    finally:
        if swap_for_tiny:
            model.config.text_config = orig_text_cfg

    _restore_text_rotary_fp32_buffers(model.model.language_model.rotary_emb)
    _freeze_gemma4_vision_tower(model, fp32_storage=False)
    install_gemma4_cute_swa_backward(model)
    install_chunked_output(model)
    return {"layers": len(model.model.language_model.layers)}


def _gemma4_prepare_text_training(model: nn.Module) -> None:
    if hasattr(model, "set_dummy_vision"):
        model.set_dummy_vision(enabled=False)
    model.train()
    model.gradient_checkpointing_enable(
        gradient_checkpointing_kwargs={"use_reentrant": False}
    )


def _gemma4_multimodal_batch(ckpt_dir: Path, device: torch.device) -> dict[str, Any]:
    from transformers import AutoProcessor

    image = _make_synthetic_pil_image(64, 64)
    processor = AutoProcessor.from_pretrained(ckpt_dir, trust_remote_code=False)
    messages = [
        {
            "role": "user",
            "content": [
                {"type": "image", "image": image},
                {"type": "text", "text": "Describe the image briefly."},
            ],
        }
    ]
    text = processor.apply_chat_template(
        messages, tokenize=False, add_generation_prompt=True
    )
    inputs = processor(text=[text], images=[image], return_tensors="pt")
    out: dict[str, Any] = {
        "prompt": text,
        "image": image,
        "input_ids": inputs["input_ids"].to(device),
        "attention_mask": inputs["attention_mask"].to(device),
    }
    if "pixel_values" in inputs:
        out["pixel_values"] = inputs["pixel_values"].to(device=device, dtype=torch.bfloat16)
    if "image_position_ids" in inputs:
        out["image_position_ids"] = inputs["image_position_ids"].to(device)
    return out


def _gemma4_vllm_kwargs(ckpt_dir: Path) -> dict[str, Any]:
    from invariant_kernel.integrations.vllm.compilation import (
        gemma4_invariant_compilation_config,
    )

    return {
        "model": str(ckpt_dir),
        "dtype": "bfloat16",
        "tensor_parallel_size": 1,
        "gpu_memory_utilization": 0.35,
        "max_model_len": 512,
        "max_num_seqs": 4,
        "enable_sleep_mode": True,
        "enable_chunked_prefill": False,
        "enforce_eager": False,
        "compilation_config": gemma4_invariant_compilation_config({}),
    }


def _gemma4_training_logprobs(
    model: nn.Module,
    batch: dict[str, Any],
    full_ids: torch.Tensor,
    device: torch.device,
) -> torch.Tensor:
    from invariant_kernel.integrations.transformers.gemma4.chunked_output import (
        ScoringRequest,
    )
    from invariant_kernel.integrations.verl.rollout_sampling import fp32_bits

    seq = full_ids.to(device).unsqueeze(0)
    pos = torch.arange(seq.shape[1], device=device, dtype=torch.long).unsqueeze(0)
    labels = torch.roll(seq.squeeze(0), shifts=-1, dims=0)
    temps = torch.ones_like(labels, dtype=torch.float32)
    req = ScoringRequest(
        indices=torch.arange(seq.shape[1], device=device),
        labels=labels,
        temperatures=fp32_bits(temps),
        calculate_entropy=False,
        chunk_size=512,
    )
    kwargs: dict[str, Any] = {
        "input_ids": seq,
        "position_ids": pos,
        "use_cache": False,
        "_gemma4_scoring": req,
    }
    if "pixel_values" in batch:
        kwargs["pixel_values"] = batch["pixel_values"]
    if "image_position_ids" in batch:
        kwargs["image_position_ids"] = batch["image_position_ids"]
    with torch.inference_mode():
        return model(**kwargs)["gemma4_scores"]["log_probs"]


# ---------------------------------------------------------------------------
# Qwen4-family (Qwen3.8 & Qwen4-35B-A3B) shared tiny builders
# ---------------------------------------------------------------------------

_QWEN4_VLLM_PLUGINS = (
    "invariant_kernel_qwen38,invariant_kernel_qwen38_gdn,"
    "invariant_kernel_qwen38_qsa,invariant_kernel_qwen38_moe"
)


def _qwen38_available() -> bool:
    return (
        importlib.util.find_spec("transformers.models.qwen4_exp.modeling_qwen4_exp")
        is not None
        and importlib.util.find_spec("veomni.models.transformers.qwen4_exp.modeling_qwen4_exp")
        is not None
        and importlib.util.find_spec("vllm.models.qwen4_exp") is not None
    )


def _build_qwen4_tiny_config(*, qwen4_35b: bool) -> Any:
    text_config: dict[str, Any] = {
        "vocab_size": 248320,
        "num_hidden_layers": 4,
        "num_key_value_heads": 2,
        "head_dim": 256,
        "linear_num_key_heads": 16,
        "linear_key_head_dim": 128,
        "linear_value_head_dim": 128,
        "linear_conv_kernel_dim": 4,
        "hidden_act": "silu",
        "output_gate_type": "sigmoid",
        "mamba_ssm_dtype": "float32",
        "norm_topk_prob": True,
        "hc_count": 4,
        "indexer_n_heads": 4,
        "indexer_kv_heads": 1,
        "indexer_head_dim": 128,
        "indexer_budget": 2048,
        "indexer_compress_ratio": 4,
        "eos_token_id": 248044,
        "ple_layer_ids": [2],
        "split_ngram_parts": 4,
        "ngram_vocab_size_base": 64,
        "ngram_size": 3,
        "tie_word_embeddings": False,
        "rope_parameters": {
            "rope_type": "default",
            "rope_theta": 10_000_000.0,
            "partial_rotary_factor": 0.25,
            "mrope_interleaved": True,
            "mrope_section": [11, 11, 10],
        },
    }
    vision_config: dict[str, Any] = {
        "hidden_size": 1152,
        "intermediate_size": 4304,
        "num_heads": 16,
        "depth": 1,
        "patch_size": 16,
        "temporal_patch_size": 2,
        "spatial_merge_size": 2,
        "num_position_embeddings": 2304,
        "in_channels": 3,
    }
    if qwen4_35b:
        from transformers import AutoConfig

        from invariant_kernel.integrations.transformers.qwen3_8.qwen4_moe_bridge import (
            install_hf_qwen4_moe_bridge,
        )

        install_hf_qwen4_moe_bridge()
        text_config.update(
            {
                "model_type": "qwen4_moe_text",
                "hidden_size": 2048,
                "layer_types": [
                    "linear_attention",
                    "linear_attention",
                    "linear_attention",
                    "full_attention",
                ],
                "num_attention_heads": 16,
                "linear_num_value_heads": 32,
                "moe_intermediate_size": 512,
                "shared_expert_intermediate_size": 512,
                "num_experts": 256,
                "num_experts_per_tok": 8,
                "hc_lowrank": 256,
                "ple_embed_dim": 2048,
                "make_ngram_vocab_size_divisible_by": 512,
                "heads_per_ngram": 8,
                "ple_conv_kernel_size": 4,
            }
        )
        vision_config.update(
            {
                "model_type": "qwen4_moe_vision",
                "out_hidden_size": 2048,
                "hidden_act": "gelu_pytorch_tanh",
                "deepstack_visual_indexes": [],
            }
        )
        return AutoConfig.for_model(
            "qwen4_moe",
            architectures=["Qwen4MoeForConditionalGeneration"],
            image_token_id=248056,
            video_token_id=248057,
            vision_start_token_id=248053,
            vision_end_token_id=248054,
            text_config=text_config,
            vision_config=vision_config,
            tie_word_embeddings=False,
        )

    from transformers.models.qwen4_exp.configuration_qwen4_exp import Qwen4ExpConfig

    text_config.update(
        {
            "model_type": "qwen4_exp_text",
            "hidden_size": 2560,
            "layer_types": [
                "linear_attention",
                "linear_attention",
                "linear_attention",
                "indexed_attention",
            ],
            "num_attention_heads": 24,
            "linear_num_value_heads": 48,
            "moe_intermediate_size": 640,
            "shared_expert_intermediate_size": 640,
            "num_experts": 512,
            "num_experts_per_tok": 10,
            "hc_lowrank": 320,
            "ple_embed_dim": 2560,
            "make_ngram_vocab_size_divisible_by": 128,
            "ple_conv_kernel_size": 3,
        }
    )
    vision_config.update(
        {
            "model_type": "qwen4_exp_vision",
            "out_hidden_size": 2560,
        }
    )
    return Qwen4ExpConfig(
        architectures=["Qwen4ExpForConditionalGeneration"],
        text_config=text_config,
        vision_config=vision_config,
        tie_word_embeddings=False,
    )


def _qwen4_build_hf_model(cfg: Any, *, install_moe_bridge: bool = False) -> nn.Module:
    from veomni.models.auto import build_foundation_model

    from invariant_kernel.integrations.veomni import qwen3_8 as qwen38_veomni

    if install_moe_bridge:
        from invariant_kernel.integrations.transformers.qwen3_8.qwen4_moe_bridge import (
            install_hf_qwen4_moe_bridge,
        )

        install_hf_qwen4_moe_bridge()
        qwen38_veomni.install_qwen4_moe_veomni_verl_bridges()

    model = build_foundation_model(
        config_path=cfg,
        weights_path=None,
        torch_dtype="bfloat16",
        attn_implementation="sdpa",
        ops_implementation=qwen38_veomni.build_qwen38_veomni_eager_ops_config(),
        init_device=str(torch.get_default_device()),
    )
    qwen38_veomni._preserve_qwen38_a_log_across_module_to(model)
    return model


def _qwen4_install_hooks(
    model: nn.Module,
    engine_kind: str,
    *,
    qwen4_35b: bool = False,
) -> dict[str, Any]:
    if qwen4_35b:
        from invariant_kernel.integrations.transformers.qwen3_8.qwen4_moe_bridge import (
            install_hf_qwen4_moe_bridge,
        )

        install_hf_qwen4_moe_bridge()
    if engine_kind == "veomni":
        from invariant_kernel.integrations.veomni.qwen3_8 import (
            install_qwen4_veomni_forward,
        )

        if qwen4_35b:
            return install_qwen4_veomni_forward(model, strict=False, install_vision=True, tp_size=1)
        return install_qwen4_veomni_forward(model, strict=False, install_vision=False)
    from invariant_kernel.integrations.verl.qwen3_8.fsdp import install_before_fsdp

    return install_before_fsdp(model)


def _qwen4_vllm_kwargs(ckpt_dir: Path, *, qwen4_35b: bool = False) -> dict[str, Any]:
    from invariant_kernel.integrations.vllm.compilation import (
        qwen38_invariant_compilation_config,
        qwen4_35b_invariant_compilation_config,
    )

    kwargs: dict[str, Any] = {
        "model": str(ckpt_dir),
        "dtype": "bfloat16",
        "tensor_parallel_size": 1,
        "gpu_memory_utilization": 0.35,
        "max_model_len": 512,
        "enable_sleep_mode": True,
    }
    if qwen4_35b:
        from invariant_kernel.integrations.vllm.qwen3_8.qwen4_moe_bridge import (
            install_vllm_qwen4_moe_bridge,
        )

        install_vllm_qwen4_moe_bridge()
        kwargs.update(
            {
                "trust_remote_code": True,
                "max_num_seqs": 4,
                "enforce_eager": False,
                "kernel_config": {"moe_backend": "triton"},
                "compilation_config": qwen4_35b_invariant_compilation_config(
                    {"cudagraph_capture_sizes": [1, 2, 4]}
                ),
            }
        )
    else:
        kwargs["compilation_config"] = qwen38_invariant_compilation_config({})
    return kwargs


def _qwen38_build_config() -> Any:
    return _build_qwen4_tiny_config(qwen4_35b=False)


def _qwen38_build_hf_model(cfg: Any) -> nn.Module:
    return _qwen4_build_hf_model(cfg, install_moe_bridge=False)


def _qwen38_init_weights(model: nn.Module, seed: int) -> None:
    torch.manual_seed(seed)
    with torch.no_grad():
        for name, param in model.named_parameters():
            if name.endswith(".A_log"):
                param.data = torch.empty(
                    param.shape, device=param.device, dtype=torch.float32
                ).uniform_(-2.5, -0.4)
            elif ".ngram_embedding." in name:
                param.data = (
                    torch.empty(param.shape, device=param.device, dtype=torch.bfloat16)
                    .normal_(mean=0.0, std=0.02)
                    .to(torch.float32)
                )
            elif name.endswith("linear_attn.dt_bias"):
                param.data = (
                    torch.randn(param.shape, device=param.device, dtype=torch.float32) * 0.05
                ).to(param.dtype)
            elif name.endswith("norm.weight") and "linear_attn" in name:
                param.data.uniform_(0.85, 1.15)
            elif "norm" in name or "hc_norm" in name:
                param.data.normal_(mean=0.0, std=0.05)
            elif "conv1d" in name:
                param.data.normal_(mean=0.0, std=0.1)
            elif name.endswith("bias"):
                param.data.zero_()
            else:
                param.data.normal_(mean=0.0, std=0.02)


def _qwen38_install_hooks(model: nn.Module, engine_kind: str) -> dict[str, Any]:
    return _qwen4_install_hooks(model, engine_kind, qwen4_35b=False)


def _qwen38_prepare_text_training(model: nn.Module) -> None:
    from invariant_kernel.integrations.transformers.qwen3_8.qsa_config import (
        enable_qsa_gradient_checkpointing,
    )

    for name, param in model.named_parameters():
        if ".ple." in name or name.startswith(("model.visual.", "visual.")):
            param.requires_grad_(False)
        else:
            param.requires_grad_(True)
    model.train()
    enable_qsa_gradient_checkpointing(model)


def _qwen38_save_ckpt(model: nn.Module, cfg: Any, ckpt_dir: Path) -> None:
    ckpt_dir.mkdir(parents=True, exist_ok=True)
    cfg.save_pretrained(ckpt_dir)
    clean_sd = _build_clean_checkpoint_state_dict(
        model, preserve_fp32_predicate=_is_qwen35_a_log_param
    )
    model.save_pretrained(ckpt_dir, state_dict=clean_sd)


def _qwen38_vllm_kwargs(ckpt_dir: Path) -> dict[str, Any]:
    return _qwen4_vllm_kwargs(ckpt_dir, qwen4_35b=False)


def _qwen4_35b_build_config() -> Any:
    return _build_qwen4_tiny_config(qwen4_35b=True)


def _qwen4_35b_build_hf_model(cfg: Any) -> nn.Module:
    return _qwen4_build_hf_model(cfg, install_moe_bridge=True)


def _qwen4_35b_save_ckpt(model: nn.Module, cfg: Any, ckpt_dir: Path) -> None:
    _save_bf16_ckpt_with_tokenizer(
        model,
        cfg,
        ckpt_dir,
        preserve_fp32_predicate=_is_qwen35_a_log_param,
        snapshot_candidates=(
            Path("./models/Qwen4-35B-A3B"),
            Path("~/.cache/invariant_kernel/hf_cache/Qwen4-35B-A3B").expanduser(),
            Path("./models/Qwen3.5-35B-A3B"),
        ),
        copy_files=(
            "encoding_qwen4.py",
            "processing_qwen4.py",
            "qwen4_detector.py",
            "tokenization_qwen4.py",
            "tiktoken.model",
            "tokenizer.json",
            "tokenizer_config.json",
            "vocab.json",
            "merges.txt",
            "preprocessor_config.json",
            "processor_config.json",
            "video_preprocessor_config.json",
            "chat_template.jinja",
            "generation_config.json",
        ),
    )


def _qwen4_35b_install_hooks(model: nn.Module, engine_kind: str) -> dict[str, Any]:
    return _qwen4_install_hooks(model, engine_kind, qwen4_35b=True)


def _qwen4_35b_multimodal_batch(ckpt_dir: Path, device: torch.device) -> dict[str, Any]:
    return _qwen_vl_multimodal_batch(ckpt_dir, device, trust_remote_code=True)


def _qwen4_35b_vllm_kwargs(ckpt_dir: Path) -> dict[str, Any]:
    return _qwen4_vllm_kwargs(ckpt_dir, qwen4_35b=True)


def _qwen4_35b_training_logprobs(
    model: nn.Module,
    batch: dict[str, Any],
    full_ids: torch.Tensor,
    device: torch.device,
) -> torch.Tensor:
    return _qwen_vl_training_logprobs(model, batch, full_ids, device, family="qwen38")


# ---------------------------------------------------------------------------
# GLM-5.3 tiny spec (text-only: 3 dense/full + 1 sparse-MoE/shared IndexShare)
# ---------------------------------------------------------------------------

_GLM5_FP32_NAME_SUFFIXES: tuple[str, ...] = (
    ".mlp.gate.weight",
    ".indexer.weights_proj.weight",
    ".mlp.gate.e_score_correction_bias",
    ".inv_freq",
    ".original_inv_freq",
)
_GLM5_FALLBACK_PROMPT_TOKEN_IDS: tuple[int, ...] = tuple(101 * i for i in range(1, 33))


def _is_qwen35_a_log_param(name: str) -> bool:
    return name.endswith(".A_log")


def _glm5_is_fp32_name(name: str) -> bool:
    return name.endswith(_GLM5_FP32_NAME_SUFFIXES)


def _glm5_available() -> bool:
    return (
        importlib.util.find_spec("transformers.models.glm_moe_dsa.configuration_glm_moe_dsa")
        is not None
        and importlib.util.find_spec("veomni.models.transformers.glm_moe_dsa.modeling_glm_moe_dsa")
        is not None
        and importlib.util.find_spec("vllm") is not None
    )


def _glm5_build_config() -> Any:
    from transformers.models.glm_moe_dsa.configuration_glm_moe_dsa import GlmMoeDsaConfig

    return GlmMoeDsaConfig(
        architectures=["GlmMoeDsaForCausalLM"],
        dtype="bfloat16",
        vocab_size=154880,
        hidden_size=6144,
        intermediate_size=12288,
        moe_intermediate_size=2048,
        num_hidden_layers=4,
        num_attention_heads=64,
        num_key_value_heads=64,
        n_shared_experts=1,
        n_routed_experts=16,
        output_router_logits=False,
        routed_scaling_factor=2.5,
        kv_lora_rank=512,
        q_lora_rank=2048,
        qk_rope_head_dim=64,
        v_head_dim=256,
        qk_nope_head_dim=192,
        n_group=1,
        topk_group=1,
        num_experts_per_tok=8,
        norm_topk_prob=True,
        hidden_act="silu",
        max_position_embeddings=1048576,
        rms_norm_eps=1e-5,
        use_cache=False,
        pad_token_id=154820,
        bos_token_id=0,
        eos_token_id=[154820, 154827, 154829],
        tie_word_embeddings=False,
        rope_parameters={"rope_theta": 8000000, "rope_type": "default"},
        mlp_layer_types=["dense", "dense", "dense", "sparse"],
        first_k_dense_replace=3,
        index_topk=2048,
        index_head_dim=128,
        index_n_heads=32,
        head_dim=64,
        indexer_types=["full", "full", "full", "shared"],
        layer_types=["indexed_attention"] * 4,
        rope_interleave=True,
        indexer_rope_interleave=True,
        moe_router_dtype="float32",
        scoring_func="sigmoid",
        topk_method="noaux_tc",
        index_topk_freq=4,
        index_skip_topk_offset=3,
        index_share_for_mtp_iteration=True,
    )


def _glm5_build_hf_model(cfg: Any) -> nn.Module:
    from veomni.models.auto import build_foundation_model

    from invariant_kernel.integrations.transformers.glm5.modeling import (
        preserve_glm5_fp32_params,
    )
    from invariant_kernel.integrations.veomni.glm5 import (
        build_glm5_veomni_eager_ops_config,
    )

    model = build_foundation_model(
        config_path=cfg,
        weights_path=None,
        torch_dtype="bfloat16",
        attn_implementation="sdpa",
        ops_implementation=build_glm5_veomni_eager_ops_config(),
        init_device=str(torch.get_default_device()),
    )
    preserve_glm5_fp32_params(model)
    return model


def _glm5_init_weights(model: nn.Module, seed: int) -> None:
    torch.manual_seed(seed)
    with torch.no_grad():
        for name, param in model.named_parameters():
            if not torch.is_floating_point(param):
                continue
            if _glm5_is_fp32_name(name):
                param.data = torch.empty(
                    param.shape, device=param.device, dtype=torch.float32
                ).normal_(mean=0.0, std=0.02)
            elif name.endswith("bias"):
                param.data.zero_()
            elif "norm" in name and param.ndim == 1:
                param.data.uniform_(0.85, 1.15)
            else:
                param.data.normal_(mean=0.0, std=0.02)
        for name, buf in model.named_buffers():
            if name.endswith(".e_score_correction_bias"):
                buf.data = torch.zeros(buf.shape, device=buf.device, dtype=torch.float32)


def _glm5_save_ckpt(model: nn.Module, cfg: Any, ckpt_dir: Path) -> None:
    _save_bf16_ckpt_with_tokenizer(
        model,
        cfg,
        ckpt_dir,
        preserve_fp32_predicate=_glm5_is_fp32_name,
        snapshot_candidates=(
            Path("./models/GLM-5.3-BF16"),
            Path("./models/GLM-5.3-tiny-tierA"),
        ),
        copy_files=(
            "tokenizer.json",
            "tokenizer_config.json",
            "chat_template.jinja",
            "special_tokens_map.json",
            "added_tokens.json",
            "generation_config.json",
        ),
        require_file="tokenizer.json",
    )


def _glm5_install_hooks(model: nn.Module, engine_kind: str) -> dict[str, Any]:
    del engine_kind
    from invariant_kernel.integrations.veomni.glm5 import (
        install_glm5_veomni_forward,
    )

    return install_glm5_veomni_forward(model, strict=False, fp8_w8a8=False)


def _glm5_text_batch(ckpt_dir: Path, device: torch.device) -> dict[str, Any]:
    if (ckpt_dir / "tokenizer.json").is_file():
        from transformers import AutoTokenizer

        tokenizer = AutoTokenizer.from_pretrained(ckpt_dir, trust_remote_code=False)
        prompt = "Briefly explain sparse multi-head latent attention."
        inputs = tokenizer(prompt, return_tensors="pt")
        input_ids = inputs["input_ids"].to(device)
        attention_mask = inputs["attention_mask"].to(device)
        return {
            "prompt": prompt,
            "prompt_token_ids": input_ids[0].tolist(),
            "input_ids": input_ids,
            "attention_mask": attention_mask,
        }

    ids_list = list(_GLM5_FALLBACK_PROMPT_TOKEN_IDS)
    input_ids = torch.tensor([ids_list], device=device, dtype=torch.long)
    return {
        "prompt": None,
        "prompt_token_ids": ids_list,
        "input_ids": input_ids,
        "attention_mask": torch.ones_like(input_ids),
    }


def _glm5_export_dual_weights(
    model: nn.Module,
) -> tuple[list[tuple[str, torch.Tensor]], list[tuple[str, torch.Tensor]]]:
    return _export_canonical_and_split_expert_weights(
        model, preserve_fp32_predicate=_glm5_is_fp32_name
    )


def _glm5_vllm_kwargs(ckpt_dir: Path) -> dict[str, Any]:
    from invariant_kernel.integrations.vllm import compilation as compilation_mod

    comp_fn = getattr(compilation_mod, "glm5_invariant_compilation_config", None)
    if comp_fn is not None:
        comp_cfg = comp_fn({"cudagraph_capture_sizes": [1, 2, 4]})
    else:
        comp_cfg = {
            "mode": 3,
            "backend": "inductor",
            "cudagraph_mode": "FULL_AND_PIECEWISE",
            "cudagraph_capture_sizes": [1, 2, 4],
            "splitting_ops": [
                "vllm::glm5_invariant_indexer",
                "vllm::glm5_invariant_sparse_mla",
            ],
        }
    kwargs: dict[str, Any] = {
        "model": str(ckpt_dir),
        "dtype": "bfloat16",
        "kv_cache_dtype": "bfloat16",
        "tensor_parallel_size": 1,
        "gpu_memory_utilization": 0.35,
        "max_model_len": 512,
        "max_num_seqs": 4,
        "enable_sleep_mode": True,
        "enforce_eager": False,
        "enable_prefix_caching": False,
        "logprobs_mode": "processed_logprobs",
        "compilation_config": comp_cfg,
    }
    if not (ckpt_dir / "tokenizer.json").is_file():
        kwargs["skip_tokenizer_init"] = True
    return kwargs


def _glm5_training_logprobs(
    model: nn.Module,
    batch: dict[str, Any],
    full_ids: torch.Tensor,
    device: torch.device,
) -> torch.Tensor:
    del batch
    from invariant_kernel.integrations.transformers.glm5.chunked_output import (
        ScoringRequest,
    )
    from invariant_kernel.integrations.verl.rollout_sampling import fp32_bits

    seq = full_ids.to(device).unsqueeze(0)
    attn_mask = torch.ones_like(seq)
    pos = torch.arange(seq.shape[1], device=device, dtype=torch.long).unsqueeze(0)
    labels = torch.roll(seq.squeeze(0), shifts=-1, dims=0)
    temps = torch.ones_like(labels, dtype=torch.float32)
    req = ScoringRequest(
        indices=torch.arange(seq.shape[1], device=device),
        labels=labels,
        temperatures=fp32_bits(temps),
        vocabulary_mask=torch.zeros(
            model.lm_head.weight.shape[0], device=device, dtype=torch.bool
        ),
        calculate_entropy=False,
        calculate_sum_pi_squared=False,
        chunk_size=512,
    )
    with torch.inference_mode():
        return model(
            input_ids=seq,
            attention_mask=attn_mask,
            position_ids=pos,
            use_cache=False,
            _glm5_scoring=req,
        )["glm5_scores"]["log_probs"]


def _glm5_prepare_text_training(model: nn.Module) -> None:
    model.train()
    model.gradient_checkpointing_enable(
        gradient_checkpointing_kwargs={"use_reentrant": False}
    )


QWEN35_TINY_SPEC = TinyModelSpec(
    name="qwen35",
    engine_kind="veomni",
    is_available=_qwen35_available,
    build_config=_qwen35_build_config,
    build_hf_model=_qwen35_build_hf_model,
    init_weights=_qwen35_init_weights,
    save_hf_checkpoint=_qwen35_save_ckpt,
    install_training_hooks=_qwen35_install_hooks,
    build_multimodal_batch=_qwen35_multimodal_batch,
    export_dual_weight_iterators=_export_canonical_and_split_expert_weights,
    vllm_engine_kwargs=_qwen35_vllm_kwargs,
    compute_training_logprobs=_qwen35_training_logprobs,
    use_remove_padding=True,
    scoring_kwarg="_qwen35_scoring",
    scoring_result_key="qwen35_scores",
    scoring_uses_vocab_mask=True,
    prepare_text_training=_qwen35_prepare_text_training,
    fp32_param_predicate=_is_qwen35_a_log_param,
)

GEMMA4_TINY_SPEC = TinyModelSpec(
    name="gemma4",
    engine_kind="hf",
    is_available=_gemma4_available,
    build_config=_gemma4_build_config,
    build_hf_model=_gemma4_build_hf_model,
    init_weights=_gemma4_init_weights,
    save_hf_checkpoint=_gemma4_save_ckpt,
    install_training_hooks=_gemma4_install_hooks,
    build_multimodal_batch=_gemma4_multimodal_batch,
    export_dual_weight_iterators=_export_canonical_and_split_expert_weights,
    vllm_engine_kwargs=_gemma4_vllm_kwargs,
    compute_training_logprobs=_gemma4_training_logprobs,
    use_remove_padding=True,
    scoring_kwarg="_gemma4_scoring",
    scoring_result_key="gemma4_scores",
    scoring_uses_vocab_mask=False,
    prepare_text_training=_gemma4_prepare_text_training,
)

QWEN38_TINY_SPEC = TinyModelSpec(
    name="qwen38",
    engine_kind="veomni",
    is_available=_qwen38_available,
    build_config=_qwen38_build_config,
    build_hf_model=_qwen38_build_hf_model,
    init_weights=_qwen38_init_weights,
    save_hf_checkpoint=_qwen38_save_ckpt,
    install_training_hooks=_qwen38_install_hooks,
    build_multimodal_batch=_qwen35_multimodal_batch,
    export_dual_weight_iterators=_export_canonical_and_split_expert_weights,
    vllm_engine_kwargs=_qwen38_vllm_kwargs,
    compute_training_logprobs=_qwen35_training_logprobs,
    use_remove_padding=True,
    scoring_kwarg="_qwen38_scoring",
    scoring_result_key="qwen38_scores",
    scoring_uses_vocab_mask=True,
    prepare_text_training=_qwen38_prepare_text_training,
    vllm_plugins=_QWEN4_VLLM_PLUGINS,
)

QWEN4_35B_TINY_SPEC = TinyModelSpec(
    name="qwen4_35b",
    engine_kind="veomni",
    is_available=_qwen38_available,
    build_config=_qwen4_35b_build_config,
    build_hf_model=_qwen4_35b_build_hf_model,
    init_weights=_qwen38_init_weights,
    save_hf_checkpoint=_qwen4_35b_save_ckpt,
    install_training_hooks=_qwen4_35b_install_hooks,
    build_multimodal_batch=_qwen4_35b_multimodal_batch,
    export_dual_weight_iterators=_export_canonical_and_split_expert_weights,
    vllm_engine_kwargs=_qwen4_35b_vllm_kwargs,
    compute_training_logprobs=_qwen4_35b_training_logprobs,
    use_remove_padding=True,
    scoring_kwarg="_qwen38_scoring",
    scoring_result_key="qwen38_scores",
    scoring_uses_vocab_mask=True,
    prepare_text_training=_qwen38_prepare_text_training,
    fp32_param_predicate=_is_qwen35_a_log_param,
    vllm_plugins=_QWEN4_VLLM_PLUGINS,
)

GLM5_TINY_SPEC = TinyModelSpec(
    name="glm5",
    engine_kind="veomni",
    is_available=_glm5_available,
    build_config=_glm5_build_config,
    build_hf_model=_glm5_build_hf_model,
    init_weights=_glm5_init_weights,
    save_hf_checkpoint=_glm5_save_ckpt,
    install_training_hooks=_glm5_install_hooks,
    build_multimodal_batch=_glm5_text_batch,
    export_dual_weight_iterators=_glm5_export_dual_weights,
    vllm_engine_kwargs=_glm5_vllm_kwargs,
    compute_training_logprobs=_glm5_training_logprobs,
    use_remove_padding=True,
    scoring_kwarg="_glm5_scoring",
    scoring_result_key="glm5_scores",
    scoring_uses_vocab_mask=True,
    prepare_text_training=_glm5_prepare_text_training,
    is_multimodal=False,
    fp32_param_predicate=_glm5_is_fp32_name,
)

REGISTERED_SPECS: tuple[TinyModelSpec, ...] = (
    QWEN35_TINY_SPEC,
    GEMMA4_TINY_SPEC,
    QWEN38_TINY_SPEC,
    QWEN4_35B_TINY_SPEC,
    GLM5_TINY_SPEC,
)
