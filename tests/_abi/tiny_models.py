# Copyright (c) 2026 ByteDance Ltd. and/or its affiliates
# SPDX-License-Identifier: MIT

"""Declarative tiny-model registry and dual-key weight exporters for Layer 2 E2E checks."""

from __future__ import annotations

import importlib.util
import json
import shutil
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
    native_launch_abs_slack: int | None = None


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
        for prefix, mod in (
            model.named_modules() if hasattr(model, "named_modules") else ()
        )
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


def _save_synthetic_byte_bpe_tokenizer(
    dest_dir: Path,
    special_id_map: dict[int, str],
    *,
    eos_token: str,
    pad_token: str,
    bos_token: str | None = None,
    unk_token: str | None = None,
    chat_template: str | None = None,
    extra_tokenizer_config: dict[str, Any] | None = None,
) -> None:
    """Emit a self-contained lossless byte-level BPE tokenizer with exact special token IDs."""
    from tokenizers import Tokenizer
    from tokenizers.decoders import ByteLevel as ByteLevelDecoder
    from tokenizers.models import BPE
    from tokenizers.pre_tokenizers import ByteLevel
    from transformers import PreTrainedTokenizerFast

    vocab: dict[str, int] = {}
    nxt = 0
    for ch in ByteLevel.alphabet():
        while nxt in special_id_map:
            nxt += 1
        vocab[ch] = nxt
        nxt += 1
    for tid, tok_str in sorted(special_id_map.items()):
        vocab[tok_str] = int(tid)

    tok_backend = Tokenizer(BPE(vocab=vocab, merges=[]))
    tok_backend.pre_tokenizer = ByteLevel(add_prefix_space=False)
    tok_backend.decoder = ByteLevelDecoder()
    raw = json.loads(tok_backend.to_str())
    raw["added_tokens"] = [
        {
            "id": int(tid),
            "content": tok_str,
            "single_word": False,
            "lstrip": False,
            "rstrip": False,
            "normalized": False,
            "special": True,
        }
        for tid, tok_str in sorted(special_id_map.items())
    ]
    rebuilt = Tokenizer.from_str(json.dumps(raw))
    kwargs: dict[str, Any] = {
        "tokenizer_object": rebuilt,
        "eos_token": eos_token,
        "pad_token": pad_token,
    }
    if bos_token is not None:
        kwargs["bos_token"] = bos_token
    if unk_token is not None:
        kwargs["unk_token"] = unk_token
    if chat_template is not None:
        kwargs["chat_template"] = chat_template
    tok = PreTrainedTokenizerFast(**kwargs)
    tok.save_pretrained(dest_dir)
    if extra_tokenizer_config:
        tc_path = dest_dir / "tokenizer_config.json"
        tc = json.loads(tc_path.read_text(encoding="utf-8"))
        tc.update(extra_tokenizer_config)
        tc_path.write_text(json.dumps(tc, indent=2) + "\n", encoding="utf-8")


def _ensure_qwen_vl_processor_files(ckpt_dir: Path, cfg: Any) -> None:
    """Guarantee valid Qwen3VLProcessor preprocessor + tokenizer files under transformers 5.27+."""
    vision_cfg = getattr(cfg, "vision_config", None)
    patch_size = int(getattr(vision_cfg, "patch_size", 16) or 16)
    temporal_patch_size = int(getattr(vision_cfg, "temporal_patch_size", 2) or 2)
    merge_size = int(getattr(vision_cfg, "spatial_merge_size", 2) or 2)

    preproc_path = ckpt_dir / "preprocessor_config.json"
    if not preproc_path.is_file():
        preproc_path.write_text(
            json.dumps(
                {
                    "size": {"longest_edge": 16777216, "shortest_edge": 65536},
                    "patch_size": patch_size,
                    "temporal_patch_size": temporal_patch_size,
                    "merge_size": merge_size,
                    "image_mean": [0.5, 0.5, 0.5],
                    "image_std": [0.5, 0.5, 0.5],
                    "processor_class": "Qwen3VLProcessor",
                    "image_processor_type": "Qwen2VLImageProcessorFast",
                },
                indent=2,
            )
            + "\n",
            encoding="utf-8",
        )

    video_preproc_path = ckpt_dir / "video_preprocessor_config.json"
    if not video_preproc_path.is_file():
        video_preproc_path.write_text(
            json.dumps(
                {
                    "size": {"longest_edge": 25165824, "shortest_edge": 4096},
                    "patch_size": patch_size,
                    "temporal_patch_size": temporal_patch_size,
                    "merge_size": merge_size,
                    "image_mean": [0.5, 0.5, 0.5],
                    "image_std": [0.5, 0.5, 0.5],
                    "processor_class": "Qwen3VLProcessor",
                    "video_processor_type": "Qwen3VLVideoProcessor",
                },
                indent=2,
            )
            + "\n",
            encoding="utf-8",
        )

    has_tokenizer = (
        (ckpt_dir / "tokenizer.json").is_file()
        or (ckpt_dir / "tiktoken.model").is_file()
    )
    if not has_tokenizer:
        text_cfg = getattr(cfg, "text_config", cfg)
        eos_id = int(getattr(text_cfg, "eos_token_id", None) or 248044)
        vstart_id = int(getattr(cfg, "vision_start_token_id", None) or 248053)
        vend_id = int(getattr(cfg, "vision_end_token_id", None) or 248054)
        img_id = int(getattr(cfg, "image_token_id", None) or 248056)
        vid_id = int(getattr(cfg, "video_token_id", None) or 248057)
        special_ids = {
            eos_id: "<|endoftext|>",
            eos_id + 1: "<|im_start|>",
            eos_id + 2: "<|im_end|>",
            vstart_id: "<|vision_start|>",
            vend_id: "<|vision_end|>",
            img_id: "<|image_pad|>",
            vid_id: "<|video_pad|>",
        }
        chat_template = (
            "{%- for message in messages -%}"
            "<|im_start|>{{ message['role'] }} "
            "{%- if message['content'] is string -%}{{ message['content'] }}"
            "{%- else -%}"
            "{%- for item in message['content'] -%}"
            "{%- if item['type'] == 'image' -%}<|vision_start|><|image_pad|><|vision_end|>"
            "{%- elif item['type'] == 'text' -%}{{ item['text'] }}"
            "{%- endif -%}"
            "{%- endfor -%}"
            "{%- endif -%}<|im_end|>"
            "{%- endfor -%}"
            "{%- if add_generation_prompt -%}<|im_start|>assistant {%- endif -%}"
        )
        _save_synthetic_byte_bpe_tokenizer(
            ckpt_dir,
            special_ids,
            eos_token="<|endoftext|>",
            pad_token="<|endoftext|>",
            chat_template=chat_template,
        )


def _ensure_gemma4_processor_files(ckpt_dir: Path, cfg: Any) -> None:
    """Guarantee valid Gemma4Processor processor/preprocessor + tokenizer files under transformers 5.27+."""
    vision_cfg = getattr(cfg, "vision_config", None)
    patch_size = int(getattr(vision_cfg, "patch_size", 16) or 16)
    pooling_kernel_size = int(getattr(vision_cfg, "pooling_kernel_size", 3) or 3)
    image_seq_length = int(getattr(vision_cfg, "default_output_length", 280) or 280)

    image_proc_cfg = {
        "do_convert_rgb": True,
        "do_normalize": False,
        "do_rescale": True,
        "do_resize": True,
        "image_mean": [0.0, 0.0, 0.0],
        "image_processor_type": "Gemma4ImageProcessor",
        "image_seq_length": image_seq_length,
        "image_std": [1.0, 1.0, 1.0],
        "max_soft_tokens": image_seq_length,
        "patch_size": patch_size,
        "pooling_kernel_size": pooling_kernel_size,
        "resample": 3,
        "rescale_factor": 0.00392156862745098,
    }
    proc_cfg_path = ckpt_dir / "processor_config.json"
    if not proc_cfg_path.is_file():
        proc_cfg = {
            "audio_ms_per_token": 40,
            "audio_seq_length": 750,
            "feature_extractor": {
                "dither": 0.0,
                "feature_extractor_type": "Gemma4AudioFeatureExtractor",
                "feature_size": 128,
                "fft_length": 512,
                "fft_overdrive": False,
                "frame_length": 320,
                "hop_length": 160,
                "input_scale_factor": 1.0,
                "max_frequency": 8000.0,
                "mel_floor": 0.001,
                "min_frequency": 0.0,
                "padding_side": "right",
                "padding_value": 0.0,
                "per_bin_mean": None,
                "per_bin_stddev": None,
                "preemphasis": 0.0,
                "preemphasis_htk_flavor": True,
                "return_attention_mask": True,
                "sampling_rate": 16000,
            },
            "image_processor": image_proc_cfg,
            "image_seq_length": image_seq_length,
            "processor_class": "Gemma4Processor",
            "video_processor": {
                "do_convert_rgb": True,
                "do_normalize": True,
                "do_rescale": True,
                "do_resize": True,
                "do_sample_frames": True,
                "image_mean": [0.0, 0.0, 0.0],
                "image_std": [1.0, 1.0, 1.0],
                "max_soft_tokens": 70,
                "num_frames": 32,
                "patch_size": patch_size,
                "pooling_kernel_size": pooling_kernel_size,
                "resample": 3,
                "rescale_factor": 0.00392156862745098,
                "return_metadata": False,
                "video_processor_type": "Gemma4VideoProcessor",
            },
        }
        proc_cfg_path.write_text(json.dumps(proc_cfg, indent=2) + "\n", encoding="utf-8")

    preproc_path = ckpt_dir / "preprocessor_config.json"
    if not preproc_path.is_file():
        preproc_path.write_text(json.dumps(image_proc_cfg, indent=2) + "\n", encoding="utf-8")

    if not (ckpt_dir / "tokenizer.json").is_file():
        g_img = int(getattr(cfg, "image_token_id", None) or 258880)
        g_boi = int(getattr(cfg, "boi_token_id", None) or 255999)
        g_eoi = int(getattr(cfg, "eoi_token_id", None) or 258882)
        g_aud = int(getattr(cfg, "audio_token_id", None) or 258881)
        g_boa = int(getattr(cfg, "boa_token_id", None) or 256000)
        g_eoa = int(getattr(cfg, "eoa_token_id", None) or 258883)
        special_ids = {
            0: "<pad>",
            1: "<eos>",
            2: "<bos>",
            3: "<unk>",
            105: "<|turn>",
            106: "<turn|>",
            g_boi: "<|image>",
            g_img: "<|image|>",
            g_eoi: "<image|>",
            g_boa: "<|audio>",
            g_aud: "<|audio|>",
            g_eoa: "<audio|>",
        }
        chat_template = (
            "<bos>"
            "{%- for message in messages -%}"
            "<|turn>{{ message['role'] }} "
            "{%- if message['content'] is string -%}{{ message['content'] }}"
            "{%- else -%}"
            "{%- for item in message['content'] -%}"
            "{%- if item['type'] == 'image' -%}<|image><|image|><image|>"
            "{%- elif item['type'] == 'text' -%}{{ item['text'] }}"
            "{%- endif -%}"
            "{%- endfor -%}"
            "{%- endif -%}<turn|>"
            "{%- endfor -%}"
            "{%- if add_generation_prompt -%}<|turn>model {%- endif -%}"
        )
        _save_synthetic_byte_bpe_tokenizer(
            ckpt_dir,
            special_ids,
            eos_token="<eos>",
            pad_token="<pad>",
            bos_token="<bos>",
            unk_token="<unk>",
            chat_template=chat_template,
            extra_tokenizer_config={
                "boi_token": "<|image>",
                "eoi_token": "<image|>",
                "image_token": "<|image|>",
                "boa_token": "<|audio>",
                "eoa_token": "<audio|>",
                "audio_token": "<|audio|>",
            },
        )

    # Align vLLM NativeGemma4InvariantMultimodal token suppression with HF training's
    # unconditional <|image|>/<|video|> suppression so random N(0, 0.02) tiny weights
    # cannot produce a 1-ULP (2^-23) softmax denominator diff.
    gen_cfg_path = ckpt_dir / "generation_config.json"
    gen_cfg: dict[str, Any] = {}
    if gen_cfg_path.is_file():
        gen_cfg = json.loads(gen_cfg_path.read_text(encoding="utf-8"))
    suppress = list(gen_cfg.get("suppress_tokens") or [])
    for tok_id in (258880, 258884):
        if tok_id not in suppress:
            suppress.append(tok_id)
    gen_cfg["suppress_tokens"] = suppress
    gen_cfg_path.write_text(json.dumps(gen_cfg, indent=2) + "\n", encoding="utf-8")


def _save_bf16_ckpt_with_tokenizer(
    model: nn.Module,
    cfg: Any,
    ckpt_dir: Path,
    *,
    preserve_fp32_predicate: Callable[[str], bool],
    snapshot_candidates: tuple[Path, ...],
    copy_files: tuple[str, ...],
    require_file: str | None = None,
    omit_tied_lm_head: bool = False,
) -> None:
    ckpt_dir.mkdir(parents=True, exist_ok=True)
    cfg.save_pretrained(ckpt_dir)
    clean_sd = _build_clean_checkpoint_state_dict(
        model, preserve_fp32_predicate=preserve_fp32_predicate
    )
    if omit_tied_lm_head:
        text_cfg = getattr(cfg, "text_config", cfg)
        if bool(getattr(text_cfg, "tie_word_embeddings", False)):
            clean_sd.pop("lm_head.weight", None)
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
        snapshot_candidates=(
            Path("./models/Qwen3.5-35B-A3B"),
        ),
        copy_files=(
            "tokenizer.json",
            "tokenizer_config.json",
            "vocab.json",
            "merges.txt",
            "preprocessor_config.json",
            "processor_config.json",
            "video_preprocessor_config.json",
            "chat_template.jinja",
        ),
    )
    _ensure_qwen_vl_processor_files(ckpt_dir, cfg)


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
    from invariant_kernel.integrations.vllm.qwen3_5.cache_config import (
        supports_mamba_cache_mode,
    )

    kwargs: dict[str, Any] = {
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
        "mamba_ssm_cache_dtype": "float32",
        "compilation_config": qwen35_invariant_compilation_config({"cudagraph_capture_sizes": [1, 2, 4]}),
    }
    if supports_mamba_cache_mode():
        kwargs["mamba_cache_mode"] = "align"
    return kwargs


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
# Gemma 4 tiny spec (1 sliding_attention + 1 full_attention + 27L frozen ViT)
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
        # Keep the official 27-layer frozen vision tower (~1.09 GiB BF16, 0 grads)
        # so both vLLM/HF `gemma4_vision.py` (27 FA4 layers) and
        # `gemma4_vision_rms.py` (189 vision RMSNorms) remain 100% strict.
        num_hidden_layers=27,
        num_attention_heads=16,
        num_key_value_heads=16,
        head_dim=72,
        default_output_length=280,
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
    cfg.architectures = ["Gemma4ForConditionalGeneration"]
    _save_bf16_ckpt_with_tokenizer(
        model,
        cfg,
        ckpt_dir,
        preserve_fp32_predicate=lambda _k: False,
        snapshot_candidates=(
            Path("./models/gemma-4-26B-A4B-it"),
        ),
        copy_files=(
            "tokenizer.json",
            "tokenizer_config.json",
            "preprocessor_config.json",
            "processor_config.json",
            "chat_template.jinja",
            "generation_config.json",
        ),
        omit_tied_lm_head=True,
    )
    _ensure_gemma4_processor_files(ckpt_dir, cfg)
    # PreTrainedModel.save_pretrained() overwrites config.architectures with the
    # training wrapper class name (Gemma4ForConditionalGenerationWithSparseSFTLoss);
    # re-pin and persist config.json so vLLM resolves Gemma4ForConditionalGeneration.
    cfg.architectures = ["Gemma4ForConditionalGeneration"]
    cfg.save_pretrained(ckpt_dir)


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
    from invariant_kernel.integrations.transformers.gemma4.gemma4_vision_rms import (
        install_gemma4_frozen_hf_vision_rms,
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
    install_gemma4_frozen_hf_vision_rms(model)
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
        # Keep pixel_values in FP32 before Gemma4VisionPatchEmbedder's `2 * (pixel_values - 0.5)`
        # to match vLLM's `preserve_float32_fields=("pixel_values",)` contract.
        out["pixel_values"] = inputs["pixel_values"].to(device=device)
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
        "mm_processor_cache_gb": 0,
        "limit_mm_per_prompt": {"image": 1, "video": 0},
        "compilation_config": gemma4_invariant_compilation_config(
            {"cudagraph_capture_sizes": [1, 2, 4]}
        ),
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
            "ple_conv_kernel_size": 4,
        }
    )
    vision_config.update(
        {
            "model_type": "qwen4_exp_vision",
            "out_hidden_size": 2560,
            "hidden_act": "gelu_pytorch_tanh",
            "deepstack_visual_indexes": [],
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
    from veomni.models.transformers.qwen4_exp.checkpoint_tensor_converter import (
        create_qwen4_exp_checkpoint_tensor_converter,
    )

    converter = create_qwen4_exp_checkpoint_tensor_converter(model)
    ple_shard_names = tuple(converter.checkpoint_row_counts())

    def _pad_ple_shards_pre_hook(
        _module: nn.Module,
        state_dict: dict[str, torch.Tensor],
        prefix: str,
        *_args: Any,
    ) -> None:
        for rel_name in ple_shard_names:
            key = f"{prefix}{rel_name}"
            tensor = state_dict.get(key)
            if tensor is None:
                continue
            converted = converter.convert(rel_name, tensor)
            if converted is not None:
                state_dict[key] = converted.tensor

    model.register_load_state_dict_pre_hook(_pad_ple_shards_pre_hook)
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

        return install_qwen4_veomni_forward(
            model, strict=False, install_vision=True, tp_size=1
        )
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
        "max_num_seqs": 4,
        "enable_sleep_mode": True,
        "enforce_eager": False,
        "mm_processor_cache_gb": 0,
        "kernel_config": {"moe_backend": "triton"},
    }
    if qwen4_35b:
        from invariant_kernel.integrations.vllm.qwen3_8.qwen4_moe_bridge import (
            install_vllm_qwen4_moe_bridge,
        )

        install_vllm_qwen4_moe_bridge()
        kwargs["trust_remote_code"] = True
        kwargs["compilation_config"] = qwen4_35b_invariant_compilation_config(
            {"cudagraph_capture_sizes": [1, 2, 4]}
        )
    else:
        kwargs["compilation_config"] = qwen38_invariant_compilation_config(
            {"cudagraph_capture_sizes": [1, 2, 4]}
        )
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
    _save_bf16_ckpt_with_tokenizer(
        model,
        cfg,
        ckpt_dir,
        preserve_fp32_predicate=_is_qwen35_a_log_param,
        snapshot_candidates=(
            Path("./models/Qwen3.8-Flash-Next"),
            Path("./models/Qwen3.5-35B-A3B"),
        ),
        copy_files=(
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
        omit_tied_lm_head=True,
    )
    _ensure_qwen_vl_processor_files(ckpt_dir, cfg)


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
        omit_tied_lm_head=True,
    )
    _ensure_qwen_vl_processor_files(ckpt_dir, cfg)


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


# ---------------------------------------------------------------------------
# Inkling-2 tiny spec (6L = 2 AttnRes blocks of 3 [4 local SWA + 2 full] + 1L ViT)
# ---------------------------------------------------------------------------

_INKLING2_FALLBACK_PROMPT_TOKEN_IDS: tuple[int, ...] = tuple(37 * i for i in range(1, 33))


def _inkling2_is_fp32_name(name: str) -> bool:
    from invariant_kernel.integrations.transformers.inkling2.modeling import (
        is_inkling2_fp32_buffer_name,
        is_inkling2_fp32_param_name,
    )

    return is_inkling2_fp32_param_name(name) or is_inkling2_fp32_buffer_name(name)


def _inkling2_available() -> bool:
    try:
        return (
            importlib.util.find_spec("transformers.models.inkling2") is not None
            and importlib.util.find_spec("transformers.models.inkling2.configuration_inkling2")
            is not None
            and importlib.util.find_spec("veomni") is not None
        )
    except (ImportError, ModuleNotFoundError):
        return False


def _inkling2_build_config() -> Any:
    from transformers.models.inkling2.configuration_inkling2 import (
        Inkling2Config,
        Inkling2TextConfig,
        Inkling2VisionConfig,
    )

    text_cfg = Inkling2TextConfig(
        vocab_size=200058,
        unpadded_vocab_size=200058,
        hidden_size=512,
        num_hidden_layers=6,
        num_attention_heads=4,
        num_key_value_heads=2,
        head_dim=128,
        swa_num_attention_heads=4,
        swa_num_key_value_heads=2,
        swa_head_dim=128,
        sliding_window_size=1024,
        d_rel=16,
        rel_extent=1024,
        log_scaling_n_floor=8192,
        log_scaling_alpha=0.1,
        layer_types=[
            "hybrid_sliding",
            "hybrid_sliding",
            "hybrid",
            "hybrid_sliding",
            "hybrid_sliding",
            "hybrid",
        ],
        max_position_embeddings=1048576,
        rms_norm_eps=1e-6,
        conv_kernel_size=4,
        hidden_act="silu",
        moe_intermediate_size=256,
        n_routed_experts=16,
        num_experts_per_tok=8,
        route_scale=8.0,
        eos_token_id=4091,
        qk_l2_clip_threshold=22.627416997969522,
        rel_l2_clip_threshold=8.0,
        n_layers_per_attn_res_block=3,
        mlp_gate_softcap=4.0,
        mlp_up_softcap=25.0,
        final_logit_softcapping=30.0,
        scoring_func="sigmoid",
        use_cache=False,
    )
    vision_cfg = Inkling2VisionConfig(
        hidden_size=64,
        num_hidden_layers=1,
        num_attention_heads=4,
        patch_size=20,
        spatial_merge_size=2,
        posemb_grid_size=8,
        projection_hidden_dim=128,
        projector_bias=False,
        text_hidden_size=512,
        mlp_ratio=4.0,
        layer_norm_eps=1e-5,
    )
    return Inkling2Config(
        architectures=["Inkling2ForConditionalGeneration"],
        dtype="bfloat16",
        text_config=text_cfg,
        vision_config=vision_cfg,
        image_token_id=4090,
    )


def _inkling2_build_hf_model(cfg: Any) -> nn.Module:
    from invariant_kernel.integrations.veomni.inkling2_modeling import (
        register_inkling2_veomni_modeling,
    )

    register_inkling2_veomni_modeling()
    if importlib.util.find_spec("veomni") is not None:
        from veomni.arguments import OpsImplementationConfig
        from veomni.models.auto import build_foundation_model

        ops_cfg = OpsImplementationConfig(
            attn_implementation="eager",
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
        return build_foundation_model(
            config_path=cfg,
            weights_path=None,
            torch_dtype="bfloat16",
            attn_implementation="eager",
            ops_implementation=ops_cfg,
            init_device=str(torch.get_default_device()),
        )

    from transformers.models.inkling2.modeling_inkling2 import Inkling2ForConditionalGeneration

    return Inkling2ForConditionalGeneration(cfg)


def _inkling2_init_weights(model: nn.Module, seed: int) -> None:
    torch.manual_seed(seed)
    with torch.no_grad():
        for name, param in model.named_parameters():
            if not torch.is_floating_point(param):
                continue
            if _inkling2_is_fp32_name(name):
                param.data = torch.empty(
                    param.shape, device=param.device, dtype=torch.float32
                ).normal_(mean=0.0, std=0.02)
            elif name.endswith("bias"):
                param.data.zero_()
            elif "norm" in name and param.ndim == 1:
                param.data.uniform_(0.85, 1.15)
            elif name.endswith((".lambda_1", ".lambda_2")):
                param.data.fill_(0.1)
            elif name.endswith(".scale"):
                param.data.fill_(1.0)
            else:
                param.data.normal_(mean=0.0, std=0.02)
        for name, buf in model.named_buffers():
            if name.endswith(".e_score_correction_bias"):
                buf.data = torch.zeros(buf.shape, device=buf.device, dtype=torch.float32)


def _inkling2_save_ckpt(model: nn.Module, cfg: Any, ckpt_dir: Path) -> None:
    _save_bf16_ckpt_with_tokenizer(
        model,
        cfg,
        ckpt_dir,
        preserve_fp32_predicate=_inkling2_is_fp32_name,
        snapshot_candidates=(
        ),
        copy_files=(
            "tokenizer.json",
            "tokenizer_config.json",
            "processor_config.json",
            "chat_template.jinja",
            "special_tokens_map.json",
            "generation_config.json",
        ),
        require_file="tokenizer_config.json",
    )
    cfg_path = ckpt_dir / "config.json"
    if cfg_path.is_file():
        data = json.loads(cfg_path.read_text(encoding="utf-8"))
        if data.get("architectures") != ["Inkling2ForConditionalGeneration"]:
            data["architectures"] = ["Inkling2ForConditionalGeneration"]
            cfg_path.write_text(json.dumps(data, indent=2) + "\n", encoding="utf-8")


def _inkling2_install_hooks(model: nn.Module, engine_kind: str) -> dict[str, Any]:
    if engine_kind == "veomni":
        from invariant_kernel.integrations.veomni.inkling2 import (
            install_inkling2_veomni_forward,
        )

        return install_inkling2_veomni_forward(model, strict=False, fp8_w8a8=False)
    from invariant_kernel.integrations.transformers.inkling2.modeling import (
        install_inkling2_hf_forward,
    )

    return install_inkling2_hf_forward(model, strict=False)


def _inkling2_batch(ckpt_dir: Path, device: torch.device) -> dict[str, Any]:
    if (ckpt_dir / "tokenizer.json").is_file():
        from transformers import AutoTokenizer

        tokenizer = AutoTokenizer.from_pretrained(ckpt_dir, trust_remote_code=False)
        prompt = "Briefly explain block attention residuals."
        inputs = tokenizer(prompt, return_tensors="pt")
        input_ids = inputs["input_ids"].to(device)
        attention_mask = inputs["attention_mask"].to(device)
        return {
            "prompt": prompt,
            "prompt_token_ids": input_ids[0].tolist(),
            "input_ids": input_ids,
            "attention_mask": attention_mask,
        }

    ids_list = list(_INKLING2_FALLBACK_PROMPT_TOKEN_IDS)
    input_ids = torch.tensor([ids_list], device=device, dtype=torch.long)
    return {
        "prompt": None,
        "prompt_token_ids": ids_list,
        "input_ids": input_ids,
        "attention_mask": torch.ones_like(input_ids),
    }


def _inkling2_export_dual_weights(
    model: nn.Module,
) -> tuple[list[tuple[str, torch.Tensor]], list[tuple[str, torch.Tensor]]]:
    return _export_canonical_and_split_expert_weights(
        model, preserve_fp32_predicate=_inkling2_is_fp32_name
    )


def _inkling2_vllm_kwargs(ckpt_dir: Path) -> dict[str, Any]:
    from invariant_kernel.integrations.vllm import compilation as compilation_mod

    comp_fn = getattr(compilation_mod, "inkling2_invariant_compilation_config", None)
    if comp_fn is not None:
        comp_cfg = comp_fn({"cudagraph_capture_sizes": [1, 2, 4]})
    else:
        comp_cfg = {
            "mode": 3,
            "backend": "inductor",
            "cudagraph_mode": "FULL_AND_PIECEWISE",
            "cudagraph_capture_sizes": [1, 2, 4],
            "splitting_ops": [
                "vllm::unified_attention_with_output",
                "vllm::unified_kv_cache_update",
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
        "mm_processor_cache_gb": 0,
        "logprobs_mode": "processed_logprobs",
        "compilation_config": comp_cfg,
    }
    if not (ckpt_dir / "tokenizer.json").is_file():
        kwargs["skip_tokenizer_init"] = True
        kwargs["tokenizer_mode"] = "hf"
    return kwargs


def _inkling2_training_logprobs(
    model: nn.Module,
    batch: dict[str, Any],
    full_ids: torch.Tensor,
    device: torch.device,
) -> torch.Tensor:
    del batch
    from invariant_kernel.integrations.transformers.inkling2.chunked_output import (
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
            _inkling2_scoring=req,
        )["inkling2_scores"]["log_probs"]


def _inkling2_prepare_text_training(model: nn.Module) -> None:
    from invariant_kernel.integrations.veomni.inkling2_modeling import (
        freeze_inkling2_vision_tower,
    )

    freeze_inkling2_vision_tower(model)
    model.train()
    model.gradient_checkpointing_enable(
        gradient_checkpointing_kwargs={"use_reentrant": False}
    )


# ---------------------------------------------------------------------------
# DeepSeek-V4.1-Flash tiny spec (6L [0,0,2,2,1,1] + L1 Engram + 1L ViT + Aligner)
# ---------------------------------------------------------------------------

_DEEPSEEK_V41_FALLBACK_PROMPT_TOKEN_IDS: tuple[int, ...] = tuple(37 * i for i in range(1, 33))


def _deepseek_v41_is_fp32_name(name: str) -> bool:
    from invariant_kernel.integrations.transformers.deepseek_v41.modeling import (
        is_deepseek_v41_fp32_buffer_name,
        is_deepseek_v41_fp32_param_name,
    )

    return is_deepseek_v41_fp32_param_name(name) or is_deepseek_v41_fp32_buffer_name(name)


def _deepseek_v41_available() -> bool:
    try:
        return (
            importlib.util.find_spec("veomni") is not None
            and importlib.util.find_spec("vllm") is not None
            and importlib.util.find_spec("invariant_kernel.integrations.veomni.deepseek_v41")
            is not None
            and importlib.util.find_spec(
                "invariant_kernel.integrations.transformers.deepseek_v41.chunked_output"
            )
            is not None
            and importlib.util.find_spec("invariant_kernel.integrations.vllm.deepseek_v41")
            is not None
        )
    except (ImportError, ModuleNotFoundError):
        return False


def _deepseek_v41_build_config() -> Any:
    """Build 6-layer Tier-A DeepSeek-V4.1-Flash config exercising every architectural mechanism."""
    from types import SimpleNamespace

    from invariant_kernel.kernels.deepseek_v41.spec import DEEPSEEK_V41_FLASH_SPEC

    text_cfg_dict: dict[str, Any] = {
        "model_type": "deepseek_v41_text",
        "vocab_size": DEEPSEEK_V41_FLASH_SPEC.vocab_size,
        "hidden_size": DEEPSEEK_V41_FLASH_SPEC.hidden_size,
        "moe_intermediate_size": 256,
        "num_hidden_layers": 6,
        "num_attention_heads": DEEPSEEK_V41_FLASH_SPEC.num_attention_heads,
        "num_key_value_heads": DEEPSEEK_V41_FLASH_SPEC.num_key_value_heads,
        "head_dim": DEEPSEEK_V41_FLASH_SPEC.head_dim,
        "qk_rope_head_dim": DEEPSEEK_V41_FLASH_SPEC.qk_rope_head_dim,
        "q_lora_rank": DEEPSEEK_V41_FLASH_SPEC.q_lora_rank,
        "o_lora_rank": DEEPSEEK_V41_FLASH_SPEC.o_lora_rank,
        "o_groups": DEEPSEEK_V41_FLASH_SPEC.o_groups,
        "hidden_act": "silu",
        "swiglu_limit": DEEPSEEK_V41_FLASH_SPEC.swiglu_limit,
        "rms_norm_eps": DEEPSEEK_V41_FLASH_SPEC.rms_norm_eps,
        "attention_bias": False,
        "attention_dropout": 0.0,
        "initializer_range": 0.02,
        "use_cache": False,
        "tie_word_embeddings": False,
        "max_position_embeddings": 1048576,
        "rope_theta": DEEPSEEK_V41_FLASH_SPEC.rope_theta,
        "rope_scaling": {
            "rope_type": "yarn",
            "factor": int(DEEPSEEK_V41_FLASH_SPEC.rope_factor),
            "beta_fast": int(DEEPSEEK_V41_FLASH_SPEC.beta_fast),
            "beta_slow": int(DEEPSEEK_V41_FLASH_SPEC.beta_slow),
            "original_max_position_embeddings": DEEPSEEK_V41_FLASH_SPEC.original_seq_len,
        },
        "n_routed_experts": 16,
        "n_shared_experts": 1,
        "num_experts_per_tok": DEEPSEEK_V41_FLASH_SPEC.num_experts_per_tok,
        "scoring_func": DEEPSEEK_V41_FLASH_SPEC.scoring_func,
        "topk_method": DEEPSEEK_V41_FLASH_SPEC.topk_method,
        "norm_topk_prob": DEEPSEEK_V41_FLASH_SPEC.norm_topk_prob,
        "routed_scaling_factor": DEEPSEEK_V41_FLASH_SPEC.routed_scaling_factor,
        "sliding_window": DEEPSEEK_V41_FLASH_SPEC.sliding_window,
        "compress_ratios": [0, 0, 2, 2, 1, 1],
        "compress_rope_theta": DEEPSEEK_V41_FLASH_SPEC.compress_rope_theta,
        "kv_source_layer_ids": [2, 4],
        "index_source_layer_ids": [2, 4, 5],
        "index_n_heads": DEEPSEEK_V41_FLASH_SPEC.index_n_heads,
        "index_head_dim": DEEPSEEK_V41_FLASH_SPEC.index_head_dim,
        "index_topk": DEEPSEEK_V41_FLASH_SPEC.index_topk,
        "candidate_source_layer_id": 4,
        "candidate_topk_blocks": DEEPSEEK_V41_FLASH_SPEC.candidate_topk_blocks,
        "candidate_block_size": DEEPSEEK_V41_FLASH_SPEC.candidate_block_size,
        "hc_mult": DEEPSEEK_V41_FLASH_SPEC.hc_mult,
        "hc_sinkhorn_iters": DEEPSEEK_V41_FLASH_SPEC.hc_sinkhorn_iters,
        "hc_eps": DEEPSEEK_V41_FLASH_SPEC.hc_eps,
        "engram_layer_ids": [1],
        "engram_num_embeddings": [4618],
        "engram_max_ngram_size": DEEPSEEK_V41_FLASH_SPEC.engram_max_ngram_size,
        "engram_vocab_size": 128,
        "engram_n_heads": DEEPSEEK_V41_FLASH_SPEC.engram_n_heads,
        "engram_head_dim": DEEPSEEK_V41_FLASH_SPEC.engram_head_dim,
        "engram_pad_token_id": DEEPSEEK_V41_FLASH_SPEC.engram_pad_id,
        "engram_compressed_vocab_size": DEEPSEEK_V41_FLASH_SPEC.engram_compressed_vocab_size,
        "num_nextn_predict_layers": 0,
    }
    vision_cfg_dict: dict[str, Any] = {
        "model_type": "deepseek_v41_vision",
        "num_hidden_layers": 1,
        "hidden_size": DEEPSEEK_V41_FLASH_SPEC.vision_dim,
        "num_attention_heads": DEEPSEEK_V41_FLASH_SPEC.vision_heads,
        "intermediate_size": DEEPSEEK_V41_FLASH_SPEC.vision_inter,
        "patch_size": DEEPSEEK_V41_FLASH_SPEC.patch_size,
        "rope_theta": DEEPSEEK_V41_FLASH_SPEC.vision_rope_theta,
        "downsample_ratio": DEEPSEEK_V41_FLASH_SPEC.downsample_ratio,
        "max_image_tokens": DEEPSEEK_V41_FLASH_SPEC.vision_max_n_token,
        "min_pixels": DEEPSEEK_V41_FLASH_SPEC.vision_min_pixels,
        "max_wh_ratio": None,
    }

    try:
        from invariant_kernel.integrations.transformers.deepseek_v41.modeling import (
            DeepseekV41Config,
        )

        return DeepseekV41Config(
            architectures=["DeepseekV41ForCausalLM"],
            model_type="deepseek_v41",
            dtype="bfloat16",
            bos_token_id=0,
            eos_token_id=1,
            pad_token_id=2,
            image_token_id=DEEPSEEK_V41_FLASH_SPEC.image_token_id,
            text_config=text_cfg_dict,
            vision_config=vision_cfg_dict,
        )
    except Exception:
        pass

    from transformers import PretrainedConfig

    class _DeepseekV41TinyConfig(PretrainedConfig):
        model_type = "deepseek_v41"

        def __init__(self, **kwargs: Any) -> None:
            text_raw = kwargs.pop("text_config", text_cfg_dict)
            vision_raw = kwargs.pop("vision_config", vision_cfg_dict)
            super().__init__(**kwargs)
            self.text_config = (
                SimpleNamespace(**text_raw) if isinstance(text_raw, dict) else text_raw
            )
            self.vision_config = (
                SimpleNamespace(**vision_raw) if isinstance(vision_raw, dict) else vision_raw
            )

        def to_dict(self) -> dict[str, Any]:
            out = super().to_dict()
            out["text_config"] = (
                dict(vars(self.text_config))
                if not isinstance(self.text_config, dict)
                else dict(self.text_config)
            )
            out["vision_config"] = (
                dict(vars(self.vision_config))
                if not isinstance(self.vision_config, dict)
                else dict(self.vision_config)
            )
            return out

    return _DeepseekV41TinyConfig(
        architectures=["DeepseekV41ForCausalLM"],
        dtype="bfloat16",
        bos_token_id=0,
        eos_token_id=1,
        pad_token_id=2,
        image_token_id=DEEPSEEK_V41_FLASH_SPEC.image_token_id,
        text_config=text_cfg_dict,
        vision_config=vision_cfg_dict,
    )


def _deepseek_v41_build_hf_model(cfg: Any) -> nn.Module:
    from invariant_kernel.integrations.veomni.deepseek_v41 import (
        build_deepseek_v41_veomni_eager_ops_config,
        register_deepseek_v41_veomni_modeling,
    )

    register_deepseek_v41_veomni_modeling()
    if importlib.util.find_spec("veomni") is not None:
        from veomni.models.auto import build_foundation_model

        ops_cfg = build_deepseek_v41_veomni_eager_ops_config()
        return build_foundation_model(
            config_path=cfg,
            weights_path=None,
            torch_dtype="bfloat16",
            attn_implementation="eager",
            ops_implementation=ops_cfg,
            init_device=str(torch.get_default_device()),
        )

    from invariant_kernel.integrations.transformers.deepseek_v41.modeling import (
        DeepseekV41ForCausalLM,
    )

    return DeepseekV41ForCausalLM(cfg)


def _deepseek_v41_init_weights(model: nn.Module, seed: int) -> None:
    torch.manual_seed(seed)
    with torch.no_grad():
        for name, param in model.named_parameters():
            if not torch.is_floating_point(param):
                continue
            if ".engram.embed." in name:
                if param.dtype is torch.float8_e8m0fnu:
                    param.data.fill_(1.0)
                elif param.dtype is torch.float8_e4m3fn:
                    param.data.copy_(
                        (torch.randn(param.shape, device=param.device, dtype=torch.float32) * 0.05).to(
                            torch.float8_e4m3fn
                        )
                    )
                else:
                    param.data.normal_(mean=0.0, std=0.02)
            elif _deepseek_v41_is_fp32_name(name):
                param.data = torch.empty(
                    param.shape, device=param.device, dtype=torch.float32
                ).normal_(mean=0.0, std=0.02)
            elif name.endswith("bias") or name.endswith("bias_vl"):
                param.data.zero_()
            elif "norm" in name and param.ndim == 1:
                param.data.uniform_(0.85, 1.15)
            else:
                param.data.normal_(mean=0.0, std=0.02)
        for name, buf in model.named_buffers():
            if name.endswith((".e_score_correction_bias", ".e_score_correction_bias_vl", ".gate.bias", ".gate.bias_vl")):
                buf.data = torch.zeros(buf.shape, device=buf.device, dtype=torch.float32)
            elif name.endswith(".engram.embed.weight"):
                buf.data.copy_(
                    (torch.randn(buf.shape, device=buf.device, dtype=torch.float32) * 0.05).to(
                        torch.float8_e4m3fn
                    )
                )
            elif name.endswith(".engram.embed.scale"):
                exps = torch.randint(125, 129, buf.shape, device=buf.device, dtype=torch.uint8)
                buf.data.view(torch.uint8).copy_(exps)


def _deepseek_v41_normalize_export_key(key: str) -> str:
    if key.startswith(("model.vision.", "model.aligner.")) or key in (
        "model.image_start",
        "model.image_newline",
        "model.image_end",
    ):
        return key[len("model.") :]
    return key


def _deepseek_v41_save_ckpt(model: nn.Module, cfg: Any, ckpt_dir: Path) -> None:
    ckpt_dir.mkdir(parents=True, exist_ok=True)
    cfg.save_pretrained(ckpt_dir)
    preserve_pred = lambda k: _deepseek_v41_is_fp32_name(k) or ".engram.embed." in k
    clean_sd: dict[str, torch.Tensor] = {}
    for k, v in model.state_dict().items():
        t = v.full_tensor() if hasattr(v, "full_tensor") else v
        t = t.detach().cpu()
        if t.is_floating_point() and not preserve_pred(k):
            t = t.to(torch.bfloat16)
        clean_sd[_deepseek_v41_normalize_export_key(k)] = t.contiguous()
    model.save_pretrained(ckpt_dir, state_dict=clean_sd)
    snapshot_candidates = (
    )
    for candidate in snapshot_candidates:
        if (candidate / "tokenizer.json").is_file():
            for fname in ("tokenizer.json", "tokenizer_config.json", "chat_template.jinja"):
                src = candidate / fname
                if src.is_file():
                    shutil.copy2(src, ckpt_dir / fname)
            break
    cfg_path = ckpt_dir / "config.json"
    if cfg_path.is_file():
        data = json.loads(cfg_path.read_text(encoding="utf-8"))
        if data.get("architectures") != ["DeepseekV41ForCausalLM"]:
            data["architectures"] = ["DeepseekV41ForCausalLM"]
            cfg_path.write_text(json.dumps(data, indent=2) + "\n", encoding="utf-8")


def _deepseek_v41_install_hooks(model: nn.Module, engine_kind: str) -> dict[str, Any]:
    from invariant_kernel.integrations.transformers.deepseek_v41.modeling import (
        attach_deepseek_v41_engram_token_map,
    )

    for candidate in (
    ):
        if (candidate / "tokenizer.json").is_file():
            attach_deepseek_v41_engram_token_map(model, candidate)
            break
    if engine_kind == "veomni":
        from invariant_kernel.integrations.veomni.deepseek_v41 import (
            install_deepseek_v41_veomni_forward,
        )

        return install_deepseek_v41_veomni_forward(model, strict=False, fp8_w8a8=False)
    from invariant_kernel.integrations.transformers.deepseek_v41.modeling import (
        install_deepseek_v41_hf_forward,
    )

    return install_deepseek_v41_hf_forward(model, strict=False)


def _deepseek_v41_batch(ckpt_dir: Path, device: torch.device) -> dict[str, Any]:
    if (ckpt_dir / "tokenizer.json").is_file():
        from invariant_kernel.integrations.transformers.deepseek_v41.vision_render import (
            load_deepseek_v41_tokenizer,
        )

        tokenizer = load_deepseek_v41_tokenizer(ckpt_dir)
        prompt = "Briefly explain compressed sparse attention with two-level indexing."
        ids = tokenizer.encode(prompt, add_special_tokens=True)
        input_ids = torch.tensor([ids], device=device, dtype=torch.long)
        return {
            "prompt": prompt,
            "prompt_token_ids": list(ids),
            "input_ids": input_ids,
            "attention_mask": torch.ones_like(input_ids),
        }

    ids_list = list(_DEEPSEEK_V41_FALLBACK_PROMPT_TOKEN_IDS)
    input_ids = torch.tensor([ids_list], device=device, dtype=torch.long)
    return {
        "prompt": None,
        "prompt_token_ids": ids_list,
        "input_ids": input_ids,
        "attention_mask": torch.ones_like(input_ids),
    }


def _deepseek_v41_export_dual_weights(
    model: nn.Module,
) -> tuple[list[tuple[str, torch.Tensor]], list[tuple[str, torch.Tensor]]]:
    return _export_canonical_and_split_expert_weights(
        model,
        preserve_fp32_predicate=lambda k: _deepseek_v41_is_fp32_name(k) or ".engram.embed." in k,
    )


def _deepseek_v41_vllm_kwargs(ckpt_dir: Path) -> dict[str, Any]:
    from invariant_kernel.integrations.verl.deepseek_v41 import (
        DEEPSEEK_V41_SLEEP_PRESERVE_PATTERNS,
        build_deepseek_v41_compilation_config,
    )

    comp_cfg = build_deepseek_v41_compilation_config({"cudagraph_capture_sizes": [1, 2, 4]})
    kwargs: dict[str, Any] = {
        "model": str(ckpt_dir),
        "dtype": "bfloat16",
        "kv_cache_dtype": "bfloat16",
        "load_format": "auto",
        "tensor_parallel_size": 1,
        "gpu_memory_utilization": 0.35,
        "max_model_len": 512,
        "max_num_seqs": 4,
        "enable_sleep_mode": True,
        "enforce_eager": False,
        "enable_prefix_caching": False,
        "mm_processor_cache_gb": 0,
        "logprobs_mode": "processed_logprobs",
        "compilation_config": comp_cfg,
        "sleep_preserve_parameter_names": list(DEEPSEEK_V41_SLEEP_PRESERVE_PATTERNS),
    }
    if not (ckpt_dir / "tokenizer.json").is_file():
        kwargs["skip_tokenizer_init"] = True
        kwargs["tokenizer_mode"] = "hf"
    return kwargs


def _deepseek_v41_training_logprobs(
    model: nn.Module,
    batch: dict[str, Any],
    full_ids: torch.Tensor,
    device: torch.device,
) -> torch.Tensor:
    del batch
    from invariant_kernel.integrations.transformers.deepseek_v41.chunked_output import (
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
            _deepseek_v41_scoring=req,
        )["deepseek_v41_scores"]["log_probs"]


def _deepseek_v41_prepare_text_training(model: nn.Module) -> None:
    from invariant_kernel.integrations.verl.deepseek_v41 import (
        is_deepseek_v41_frozen_param_name,
    )

    for name, param in model.named_parameters():
        if is_deepseek_v41_frozen_param_name(name):
            param.requires_grad_(False)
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
    # Genuine grad_ckpt recompute doubles the 2-seq cu_seqlens int/long index copy/fill ops
    # in Context B (+21 total, 0 math/GEMM/Attn/MoE/GDN eager kernels; N_A=74 -> N_B=95).
    native_launch_abs_slack=16,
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
    compute_training_logprobs=_qwen4_35b_training_logprobs,
    use_remove_padding=True,
    scoring_kwarg="_qwen38_scoring",
    scoring_result_key="qwen38_scores",
    scoring_uses_vocab_mask=True,
    prepare_text_training=_qwen38_prepare_text_training,
    fp32_param_predicate=_is_qwen35_a_log_param,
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

INKLING2_TINY_SPEC = TinyModelSpec(
    name="inkling2",
    engine_kind="veomni",
    is_available=_inkling2_available,
    build_config=_inkling2_build_config,
    build_hf_model=_inkling2_build_hf_model,
    init_weights=_inkling2_init_weights,
    save_hf_checkpoint=_inkling2_save_ckpt,
    install_training_hooks=_inkling2_install_hooks,
    build_multimodal_batch=_inkling2_batch,
    export_dual_weight_iterators=_inkling2_export_dual_weights,
    vllm_engine_kwargs=_inkling2_vllm_kwargs,
    compute_training_logprobs=_inkling2_training_logprobs,
    use_remove_padding=True,
    scoring_kwarg="_inkling2_scoring",
    scoring_result_key="inkling2_scores",
    scoring_uses_vocab_mask=True,
    prepare_text_training=_inkling2_prepare_text_training,
    is_multimodal=False,
    fp32_param_predicate=_inkling2_is_fp32_name,
)

DEEPSEEK_V41_TINY_SPEC = TinyModelSpec(
    name="deepseek_v41",
    engine_kind="veomni",
    is_available=_deepseek_v41_available,
    build_config=_deepseek_v41_build_config,
    build_hf_model=_deepseek_v41_build_hf_model,
    init_weights=_deepseek_v41_init_weights,
    save_hf_checkpoint=_deepseek_v41_save_ckpt,
    install_training_hooks=_deepseek_v41_install_hooks,
    build_multimodal_batch=_deepseek_v41_batch,
    export_dual_weight_iterators=_deepseek_v41_export_dual_weights,
    vllm_engine_kwargs=_deepseek_v41_vllm_kwargs,
    compute_training_logprobs=_deepseek_v41_training_logprobs,
    use_remove_padding=True,
    scoring_kwarg="_deepseek_v41_scoring",
    scoring_result_key="deepseek_v41_scores",
    scoring_uses_vocab_mask=True,
    prepare_text_training=_deepseek_v41_prepare_text_training,
    is_multimodal=False,
    fp32_param_predicate=_deepseek_v41_is_fp32_name,
)

REGISTERED_SPECS: tuple[TinyModelSpec, ...] = (
    QWEN35_TINY_SPEC,
    GEMMA4_TINY_SPEC,
    QWEN38_TINY_SPEC,
    QWEN4_35B_TINY_SPEC,
    GLM5_TINY_SPEC,
    INKLING2_TINY_SPEC,
    DEEPSEEK_V41_TINY_SPEC,
)
