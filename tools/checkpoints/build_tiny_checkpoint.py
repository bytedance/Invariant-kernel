#!/usr/bin/env python3
# Copyright (c) 2026 ByteDance Ltd. and/or its affiliates
# SPDX-License-Identifier: MIT

"""Model-agnostic Tiny & Full-Width-Shallow HF checkpoint builder.

Supports two tiers of pre-scale validation without hardcoded model names:
  1. Tier A (1-GPU Tiny): `--from-tiny-spec <name>` dynamically discovered from
     `tests/_abi/tiny_models.py:REGISTERED_SPECS`, OR `--from-config <path> --num-layers <N>
     --num-experts <E>`.
  2. Tier B (8-GPU Full-Width-Shallow Tiny): `--from-config <official_config_or_dir>
     --num-layers 4..6` leaving hidden width, heads, and expert count unchanged.
"""

from __future__ import annotations

import argparse
import copy
import importlib.util
import json
import math
from pathlib import Path
import shutil
import sys
from typing import Any

_REPO_ROOT = Path(__file__).resolve().parents[2]
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

from tools._common import write_json  # noqa: E402

_EXPERT_COUNT_KEYS: tuple[str, ...] = (
    "n_routed_experts",
    "num_experts",
    "num_local_experts",
)
_IGNORED_PER_LAYER_KEYS: frozenset[str] = frozenset({"architectures", "auto_map"})
_ASSET_COPY_PATTERNS: tuple[str, ...] = (
    "tokenizer*",
    "vocab*",
    "merges.txt",
    "special_tokens_map.json",
    "added_tokens.json",
    "preprocessor_config.json",
    "processor_config.json",
    "video_preprocessor_config.json",
    "chat_template*",
    "*.jinja",
    "generation_config.json",
)
_ASSET_COPY_SUBDIRS: tuple[str, ...] = ("tiktoken", "encoding")


def _load_tiny_specs() -> dict[str, Any]:
    """Dynamically load `REGISTERED_SPECS` from `tests/_abi/tiny_models.py`."""
    tiny_path = _REPO_ROOT / "tests" / "_abi" / "tiny_models.py"
    spec = importlib.util.spec_from_file_location("_tiny_models_registry", tiny_path)
    if spec is None or spec.loader is None:
        raise RuntimeError(f"Cannot load tiny-model registry from {tiny_path}")
    module = importlib.util.module_from_spec(spec)
    sys.modules["_tiny_models_registry"] = module
    spec.loader.exec_module(module)
    registered = getattr(module, "REGISTERED_SPECS", ())
    return {item.name: item for item in registered}


def _largest_divisor_at_most(total: int, upper: int) -> int:
    limit = max(1, min(total, upper))
    for cand in range(limit, 0, -1):
        if total % cand == 0:
            return cand
    return 1


def _shrink_backbone_dict(
    backbone: dict[str, Any],
    *,
    num_layers: int | None,
    num_experts: int | None,
    vocab_size: int | None,
    hidden_size: int | None = None,
    intermediate_size: int | None = None,
    num_attention_heads: int | None = None,
    num_kv_heads: int | None = None,
    attn_res_block_size: int | None = None,
    layer_ids: list[int] | None = None,
) -> dict[str, Any]:
    """Shrink a model or `text_config` dictionary without model-name branches."""
    out = copy.deepcopy(backbone)
    orig_layers = out.get("num_hidden_layers")
    orig_mtp = int(out.get("num_nextn_predict_layers", 0) or 0)

    selected_layer_ids: list[int] | None = None
    if layer_ids is not None:
        if not layer_ids:
            raise ValueError("--layer-ids must be non-empty")
        if len(set(layer_ids)) != len(layer_ids):
            raise ValueError(f"--layer-ids must not contain duplicates: {layer_ids}")
        if isinstance(orig_layers, int) and any(
            idx < 0 or idx >= orig_layers for idx in layer_ids
        ):
            raise ValueError(
                f"--layer-ids {layer_ids} out of range for num_hidden_layers={orig_layers}"
            )
        selected_layer_ids = [int(i) for i in layer_ids]
        num_layers = len(selected_layer_ids)

    if num_layers is not None:
        if num_layers < 1:
            raise ValueError(f"--num-layers must be >= 1, got {num_layers}")
        orig_mlp_types = out.get("mlp_layer_types")
        had_sparse_mlp = (
            isinstance(orig_mlp_types, list)
            and any(v == "sparse" for v in orig_mlp_types)
        )
        new_fkd: int | None = None
        if isinstance(out.get("first_k_dense_replace"), int):
            old_fkd = int(out["first_k_dense_replace"])
            if old_fkd >= num_layers:
                new_fkd = max(0, num_layers - 1) if num_layers >= 2 else 0
            else:
                new_fkd = old_fkd
            out["first_k_dense_replace"] = new_fkd

        old_to_new: dict[int, int] | None = (
            {old_idx: new_idx for new_idx, old_idx in enumerate(selected_layer_ids)}
            if selected_layer_ids is not None
            else (
                {idx: idx for idx in range(min(num_layers, orig_layers))}
                if isinstance(orig_layers, int) and orig_layers > 0
                else None
            )
        )

        if isinstance(orig_layers, int) and orig_layers > 0:
            orig_engram_ids = out.get("engram_layer_ids")
            orig_engram_embs = out.get("engram_num_embeddings")
            for key, val in list(out.items()):
                if key in _IGNORED_PER_LAYER_KEYS:
                    continue
                if (
                    isinstance(val, list)
                    and key != "ple_layer_ids"
                    and (
                        len(val) == orig_layers
                        or (orig_mtp > 0 and len(val) == orig_layers + orig_mtp)
                    )
                ):
                    if selected_layer_ids is not None:
                        out[key] = [val[old_idx] for old_idx in selected_layer_ids]
                    elif num_layers <= len(val):
                        out[key] = list(val[:num_layers])
                    else:
                        reps = math.ceil(num_layers / len(val))
                        out[key] = (list(val) * reps)[:num_layers]
                elif isinstance(val, str) and len(val) == orig_layers and key.endswith("_pattern"):
                    if selected_layer_ids is not None:
                        out[key] = "".join(val[old_idx] for old_idx in selected_layer_ids)
                    elif num_layers <= len(val):
                        out[key] = val[:num_layers]
                    else:
                        reps = math.ceil(num_layers / len(val))
                        out[key] = (val * reps)[:num_layers]
                elif key == "dspark_target_layer_ids" and isinstance(val, list):
                    out[key] = []
                elif key.endswith("_layer_ids") and isinstance(val, list):
                    assert old_to_new is not None
                    out[key] = [
                        old_to_new[idx]
                        for idx in val
                        if isinstance(idx, int) and idx in old_to_new
                    ]

            if (
                isinstance(orig_engram_ids, list)
                and isinstance(orig_engram_embs, list)
                and len(orig_engram_ids) == len(orig_engram_embs)
                and old_to_new is not None
            ):
                out["engram_num_embeddings"] = [
                    orig_engram_embs[pos]
                    for pos, idx in enumerate(orig_engram_ids)
                    if isinstance(idx, int) and idx in old_to_new
                ]

            if isinstance(out.get("candidate_source_layer_id"), int) and old_to_new is not None:
                cand_src = int(out["candidate_source_layer_id"])
                out["candidate_source_layer_id"] = old_to_new.get(cand_src, -1)

            if "num_nextn_predict_layers" in out:
                out["num_nextn_predict_layers"] = 0

        if had_sparse_mlp and isinstance(out.get("mlp_layer_types"), list):
            if all(v == "dense" for v in out["mlp_layer_types"]):
                split = new_fkd if new_fkd is not None else max(0, num_layers - 1)
                out["mlp_layer_types"] = [
                    "dense" if i < split else "sparse" for i in range(num_layers)
                ]
        out["num_hidden_layers"] = int(num_layers)

    if attn_res_block_size is not None:
        if attn_res_block_size < 1:
            raise ValueError(f"--attn-res-block-size must be >= 1, got {attn_res_block_size}")
        if "n_layers_per_attn_res_block" in out:
            out["n_layers_per_attn_res_block"] = int(attn_res_block_size)
        eff_layers = int(out.get("num_hidden_layers", 0) or 0)
        if isinstance(out.get("local_layer_ids"), list) and eff_layers > 0:
            out["local_layer_ids"] = [
                i for i in range(eff_layers) if (i + 1) % int(attn_res_block_size) != 0
            ]

    if num_experts is not None:
        if num_experts < 1:
            raise ValueError(f"--num-experts must be >= 1, got {num_experts}")
        for key in _EXPERT_COUNT_KEYS:
            if isinstance(out.get(key), int):
                out[key] = int(num_experts)
        if isinstance(out.get("num_experts_per_tok"), int):
            out["num_experts_per_tok"] = min(int(out["num_experts_per_tok"]), int(num_experts))
        if isinstance(out.get("n_group"), int) and int(out["n_group"]) > 0:
            new_groups = _largest_divisor_at_most(int(num_experts), int(out["n_group"]))
            out["n_group"] = new_groups
            if isinstance(out.get("topk_group"), int):
                out["topk_group"] = min(int(out["topk_group"]), new_groups)

    if hidden_size is not None:
        if hidden_size < 1:
            raise ValueError(f"--hidden-size must be >= 1, got {hidden_size}")
        if "hidden_size" in out:
            out["hidden_size"] = int(hidden_size)

    if intermediate_size is not None:
        if intermediate_size < 1:
            raise ValueError(f"--intermediate-size must be >= 1, got {intermediate_size}")
        for key in ("intermediate_size", "moe_intermediate_size"):
            if isinstance(out.get(key), int):
                out[key] = int(intermediate_size)

    if num_attention_heads is not None:
        if num_attention_heads < 1:
            raise ValueError(f"--num-attention-heads must be >= 1, got {num_attention_heads}")
        for key in ("num_attention_heads", "swa_num_attention_heads"):
            if isinstance(out.get(key), int):
                out[key] = int(num_attention_heads)
        for kv_key in ("num_key_value_heads", "swa_num_key_value_heads"):
            if isinstance(out.get(kv_key), int) and out[kv_key] > int(num_attention_heads):
                out[kv_key] = _largest_divisor_at_most(int(num_attention_heads), int(out[kv_key]))

    if num_kv_heads is not None:
        if num_kv_heads < 1:
            raise ValueError(f"--num-kv-heads must be >= 1, got {num_kv_heads}")
        for kv_key in ("num_key_value_heads", "swa_num_key_value_heads"):
            if isinstance(out.get(kv_key), int):
                out[kv_key] = int(num_kv_heads)

    if vocab_size is not None:
        if vocab_size < 1:
            raise ValueError(f"--vocab-size must be >= 1, got {vocab_size}")
        if "vocab_size" in out:
            out["vocab_size"] = int(vocab_size)
        if isinstance(out.get("unpadded_vocab_size"), int):
            out["unpadded_vocab_size"] = min(int(out["unpadded_vocab_size"]), int(vocab_size))

    return out


def shrink_config_dict(
    raw_cfg: dict[str, Any],
    *,
    num_layers: int | None = None,
    num_experts: int | None = None,
    vision_layers: int | None = None,
    vocab_size: int | None = None,
    hidden_size: int | None = None,
    intermediate_size: int | None = None,
    num_attention_heads: int | None = None,
    num_kv_heads: int | None = None,
    attn_res_block_size: int | None = None,
    vision_hidden_size: int | None = None,
    layer_ids: list[int] | None = None,
    strip_quantization: bool = False,
) -> dict[str, Any]:
    """Return a shrunken Hugging Face config dictionary (flat or multimodal)."""
    cfg = copy.deepcopy(raw_cfg)
    if isinstance(cfg.get("text_config"), dict):
        cfg["text_config"] = _shrink_backbone_dict(
            cfg["text_config"],
            num_layers=num_layers,
            num_experts=num_experts,
            vocab_size=vocab_size,
            hidden_size=hidden_size,
            intermediate_size=intermediate_size,
            num_attention_heads=num_attention_heads,
            num_kv_heads=num_kv_heads,
            attn_res_block_size=attn_res_block_size,
            layer_ids=layer_ids,
        )
        if vocab_size is not None and "vocab_size" in cfg:
            cfg["vocab_size"] = int(vocab_size)
        if vocab_size is not None and isinstance(cfg.get("eos_token_id"), int):
            if int(cfg["eos_token_id"]) >= int(vocab_size):
                cfg["eos_token_id"] = int(vocab_size) - 1
        if hidden_size is not None and isinstance(cfg.get("vision_config"), dict):
            vc_sync = cfg["vision_config"]
            if "text_hidden_size" in vc_sync or "projection_hidden_dim" in vc_sync:
                vc_sync["text_hidden_size"] = int(hidden_size)
    else:
        cfg = _shrink_backbone_dict(
            cfg,
            num_layers=num_layers,
            num_experts=num_experts,
            vocab_size=vocab_size,
            hidden_size=hidden_size,
            intermediate_size=intermediate_size,
            num_attention_heads=num_attention_heads,
            num_kv_heads=num_kv_heads,
            attn_res_block_size=attn_res_block_size,
            layer_ids=layer_ids,
        )

    if isinstance(cfg.get("vision_config"), dict):
        vc = cfg["vision_config"]
        if vision_layers is not None:
            if vision_layers < 1:
                raise ValueError(f"--vision-layers must be >= 1, got {vision_layers}")
            for key in ("depth", "num_hidden_layers"):
                if isinstance(vc.get(key), int):
                    vc[key] = int(vision_layers)
        if vision_hidden_size is not None:
            if vision_hidden_size < 1:
                raise ValueError(f"--vision-hidden-size must be >= 1, got {vision_hidden_size}")
            orig_vh = int(vc.get("hidden_size", vision_hidden_size) or vision_hidden_size)
            vc["hidden_size"] = int(vision_hidden_size)
            if isinstance(vc.get("intermediate_size"), int):
                ratio = max(1, round(int(vc["intermediate_size"]) / max(orig_vh, 1)))
                vc["intermediate_size"] = int(vision_hidden_size) * ratio
            if isinstance(vc.get("projection_hidden_dim"), int):
                vc["projection_hidden_dim"] = min(
                    int(vc["projection_hidden_dim"]), int(vision_hidden_size) * 4
                )
            if isinstance(vc.get("num_attention_heads"), int):
                orig_heads = int(vc["num_attention_heads"])
                # Preserve axial 2D RoPE divisibility (head_dim % 4 == 0).
                max_heads = max(1, int(vision_hidden_size) // 4)
                cand = _largest_divisor_at_most(int(vision_hidden_size), min(orig_heads, max_heads))
                while cand > 1 and (int(vision_hidden_size) // cand) % 4 != 0:
                    cand -= 1
                    while cand > 1 and int(vision_hidden_size) % cand != 0:
                        cand -= 1
                vc["num_attention_heads"] = max(1, cand)

    if strip_quantization:
        cfg.pop("quantization_config", None)
        cfg.pop("mtp_config", None)
        if isinstance(cfg.get("text_config"), dict):
            cfg["text_config"].pop("quantization_config", None)
            cfg["text_config"].pop("mtp_config", None)
    return cfg


def _resolve_config_and_source_dir(from_config: Path) -> tuple[dict[str, Any], Path]:
    resolved = from_config.resolve()
    if resolved.is_dir():
        cfg_file = resolved / "config.json"
        if not cfg_file.is_file():
            raise FileNotFoundError(f"Missing config.json inside directory {resolved}")
        return json.loads(cfg_file.read_text(encoding="utf-8")), resolved
    if not resolved.is_file():
        raise FileNotFoundError(f"Config path does not exist: {resolved}")
    return json.loads(resolved.read_text(encoding="utf-8")), resolved.parent


def _instantiate_hf_model(
    cfg_obj: Any,
    *,
    architectures: list[str] | None = None,
    trust_remote_code: bool = False,
) -> Any:
    import transformers

    for arch_name in architectures or ():
        cls = getattr(transformers, arch_name, None)
        if cls is not None and hasattr(cls, "_from_config"):
            return cls._from_config(cfg_obj)
    for auto_name in ("AutoModelForCausalLM", "AutoModelForImageTextToText", "AutoModel"):
        auto_cls = getattr(transformers, auto_name, None)
        if auto_cls is None:
            continue
        try:
            return auto_cls.from_config(cfg_obj, trust_remote_code=trust_remote_code)
        except Exception:  # noqa: BLE001
            continue
    raise RuntimeError(
        f"Unable to instantiate Hugging Face model from config class {type(cfg_obj).__name__}"
    )


def _build_hf_config_obj(
    cfg_dict: dict[str, Any],
    *,
    source_dir: Path | None,
    trust_remote_code: bool,
) -> Any:
    from transformers import AutoConfig

    model_type = cfg_dict.get("model_type")
    if model_type:
        try:
            return AutoConfig.for_model(**cfg_dict)
        except Exception:  # noqa: BLE001
            pass
    if source_dir is not None and (source_dir / "config.json").is_file():
        base_cfg = AutoConfig.from_pretrained(source_dir, trust_remote_code=trust_remote_code)
        cfg_cls = type(base_cfg)
        try:
            return cfg_cls.from_dict(cfg_dict)
        except Exception:  # noqa: BLE001
            return cfg_cls(**cfg_dict)
    raise RuntimeError(f"Cannot resolve AutoConfig for model_type={model_type!r}")


def _try_exact_meta_footprint(
    cfg_dict: dict[str, Any],
    *,
    source_dir: Path | None = None,
    trust_remote_code: bool = False,
) -> dict[str, Any] | None:
    """Compute exact parameter count & BF16/MXFP8 footprint via meta-device instantiation."""
    try:
        import torch

        cfg_obj = _build_hf_config_obj(
            cfg_dict,
            source_dir=source_dir,
            trust_remote_code=trust_remote_code,
        )
        with torch.device("meta"):
            model = _instantiate_hf_model(
                cfg_obj,
                architectures=cfg_dict.get("architectures"),
                trust_remote_code=trust_remote_code,
            )
        total_params = sum(p.numel() for p in model.parameters())
        expert_params = sum(
            p.numel()
            for name, p in model.named_parameters()
            if ".mlp.experts." in name and p.ndim == 3
        )
        return _format_footprint(total_params, exact=True, expert_params=expert_params)
    except Exception:  # noqa: BLE001
        return None


def _estimate_footprint_from_config(
    cfg_dict: dict[str, Any],
    *,
    source_dir: Path | None = None,
    trust_remote_code: bool = False,
) -> dict[str, Any]:
    """Estimate parameter count & BF16/MXFP8/AdamW memory via meta model or config fallback."""
    meta_fp = _try_exact_meta_footprint(
        cfg_dict, source_dir=source_dir, trust_remote_code=trust_remote_code
    )
    if meta_fp is not None:
        return meta_fp

    text = cfg_dict.get("text_config") if isinstance(cfg_dict.get("text_config"), dict) else cfg_dict
    h = int(text.get("hidden_size", 0) or 0)
    n_layers = int(text.get("num_hidden_layers", 0) or 0)
    vocab = int(text.get("vocab_size", cfg_dict.get("vocab_size", 0)) or 0)
    unpadded_vocab = int(text.get("unpadded_vocab_size", vocab) or vocab)
    inter = int(text.get("intermediate_size", h * 4) or 0)
    moe_inter = int(text.get("moe_intermediate_size", inter) or 0)
    n_exp = 0
    for k in _EXPERT_COUNT_KEYS:
        if isinstance(text.get(k), int):
            n_exp = int(text[k])
            break
    n_shared = int(text.get("n_shared_experts", 0) or 0)
    mlp_types = text.get("mlp_layer_types")
    if isinstance(mlp_types, list) and len(mlp_types) == n_layers:
        n_sparse = sum(1 for v in mlp_types if v == "sparse")
        n_dense = n_layers - n_sparse
    elif n_exp > 0:
        n_dense = min(int(text.get("first_k_dense_replace", 0) or 0), n_layers)
        n_sparse = n_layers - n_dense
    else:
        n_dense = n_layers
        n_sparse = 0

    embed_params = vocab * h if cfg_dict.get("tie_word_embeddings") else (vocab + unpadded_vocab) * h
    attn_per_layer = 4 * h * h
    dense_mlp = 3 * h * inter
    sparse_mlp = (n_exp + n_shared) * 3 * h * moe_inter if n_exp > 0 else dense_mlp
    expert_params = n_sparse * n_exp * 3 * h * moe_inter if n_exp > 0 else 0

    vision_params = 0
    vc = cfg_dict.get("vision_config")
    if isinstance(vc, dict):
        vh = int(vc.get("hidden_size", 0) or 0)
        vl = int(vc.get("num_hidden_layers", vc.get("depth", 0)) or 0)
        vi = int(vc.get("intermediate_size") or round(vh * float(vc.get("mlp_ratio", 4.0))))
        vproj = int(vc.get("projection_hidden_dim", 0) or 0)
        vth = int(vc.get("text_hidden_size", h) or h)
        merge = int(vc.get("spatial_merge_size") or vc.get("adapter_merge_size", 2) or 2)
        vision_params = vl * (4 * vh * vh + 2 * vh * vi)
        if vproj > 0:
            vision_params += (merge * merge * vh) * vproj + vproj * vth

    total_params = (
        embed_params
        + n_layers * attn_per_layer
        + n_dense * dense_mlp
        + n_sparse * sparse_mlp
        + vision_params
    )
    return _format_footprint(total_params, exact=False, expert_params=expert_params)


def _format_footprint(
    total_params: int,
    *,
    exact: bool,
    expert_params: int = 0,
) -> dict[str, Any]:
    bf16_gib = round((total_params * 2) / (1024**3), 3)
    adamw_fp32_gib = round((total_params * 16) / (1024**3), 3)
    non_expert_bytes = (total_params - expert_params) * 2
    expert_mxfp8_bytes = expert_params + (expert_params // 32)
    mxfp8_gib = round((non_expert_bytes + expert_mxfp8_bytes) / (1024**3), 3)
    return {
        "total_params": int(total_params),
        "total_params_billions": round(total_params / 1e9, 4),
        "weights_bf16_gib": bf16_gib,
        "weights_mxfp8_gib": mxfp8_gib,
        "adamw_fp32_state_gib_est": adamw_fp32_gib,
        "exact_meta_count": exact,
    }


def _copy_tokenizer_assets(source_dir: Path | None, output_dir: Path) -> list[str]:
    if source_dir is None or not source_dir.is_dir() or source_dir.resolve() == output_dir.resolve():
        return []
    copied: list[str] = []
    for pattern in _ASSET_COPY_PATTERNS:
        for src_file in sorted(source_dir.glob(pattern)):
            if src_file.is_file():
                dst = output_dir / src_file.name
                if not dst.exists():
                    shutil.copy2(src_file, dst)
                    copied.append(src_file.name)
    for subdir in _ASSET_COPY_SUBDIRS:
        src_sub = source_dir / subdir
        if src_sub.is_dir():
            dst_sub = output_dir / subdir
            if not dst_sub.exists():
                shutil.copytree(src_sub, dst_sub)
                copied.append(f"{subdir}/")
    return copied


def _init_weights_deterministically(model: Any, *, seed: int, dtype_name: str) -> None:
    import torch

    dtype_map = {"bfloat16": torch.bfloat16, "float16": torch.float16, "float32": torch.float32}
    target_dtype = dtype_map[dtype_name]
    gen = torch.Generator(device="cpu").manual_seed(seed)
    fp32_keep_suffixes = (".A_log", ".query", ".e_score_correction_bias", ".conv1d.weight")
    with torch.no_grad():
        for name, param in model.named_parameters():
            if param.device.type == "meta":
                continue
            orig_dtype = param.dtype
            if name.endswith((".bias", ".query", ".static_weight")):
                param.zero_()
            elif name.endswith((".lambda_1", ".lambda_2")):
                param.fill_(0.1)
            elif name.endswith(".scale") or ("norm" in name.lower() and param.ndim == 1):
                param.fill_(1.0)
            else:
                param.copy_(
                    torch.randn(param.shape, generator=gen, dtype=torch.float32).mul_(0.02)
                )
            keep_fp32 = name.endswith(fp32_keep_suffixes) or (
                orig_dtype is torch.float32 and name.endswith(".mlp.gate.weight")
            )
            if not keep_fp32:
                param.data = param.data.to(dtype=target_dtype)
    if hasattr(model, "tie_weights"):
        try:
            model.tie_weights()
        except Exception:  # noqa: BLE001
            pass


def _save_inkling2_mxfp8_checkpoint(
    model: Any,
    cfg_dict: dict[str, Any],
    output_dir: Path,
) -> None:
    """Export an initialized Inkling-2 model in authentic Thinking Machines MXFP8 release format."""
    import re
    import torch
    from safetensors.torch import save_file

    src_root = _REPO_ROOT / "src"
    if str(src_root) not in sys.path:
        sys.path.insert(0, str(src_root))

    from invariant_kernel.integrations.veomni.inkling2_modeling import (
        quantize_bf16_to_mxfp8,
        revert_inkling2_checkpoint_key,
    )

    text_cfg = cfg_dict.get("text_config") if isinstance(cfg_dict.get("text_config"), dict) else cfg_dict
    vocab_size = int(text_cfg.get("vocab_size", 0) or 0)
    num_layers = int(text_cfg.get("num_hidden_layers", 1) or 1)

    raw_state: dict[str, torch.Tensor] = {}
    fp32_tensors: list[str] = []
    bf16_tensors: list[str] = []
    mxfp8_tensors: list[str] = []
    unembed_tensors: list[str] = []

    for hf_key, tensor in model.state_dict().items():
        t = tensor.detach().cpu()
        raw_key = revert_inkling2_checkpoint_key(hf_key)
        if hf_key == "lm_head.weight":
            if vocab_size > t.shape[0]:
                pad = torch.zeros((vocab_size - t.shape[0], *t.shape[1:]), dtype=t.dtype)
                t = torch.cat([t, pad], dim=0)
            raw_state[raw_key] = t.contiguous()
            unembed_tensors.append(raw_key)
        elif raw_key.endswith(".mlp.experts.w13_weight"):
            q, s = quantize_bf16_to_mxfp8(t, interleave_dim1_output=True)
            raw_state[raw_key] = q
            raw_state[f"{raw_key}_scale"] = s
            mxfp8_tensors.append(raw_key)
        elif raw_key.endswith(".mlp.experts.w2_weight"):
            q, s = quantize_bf16_to_mxfp8(t, interleave_dim1_output=False)
            raw_state[raw_key] = q
            raw_state[f"{raw_key}_scale"] = s
            mxfp8_tensors.append(raw_key)
        elif raw_key.endswith(".mlp.gate.weight"):
            raw_state[raw_key] = t.to(torch.bfloat16).contiguous()
            bf16_tensors.append(raw_key)
        elif raw_key.startswith("model.llm.attn_res.") or raw_key.endswith(".mlp.gate.bias"):
            raw_state[raw_key] = t.to(torch.float32).contiguous()
            fp32_tensors.append(raw_key)
        else:
            raw_state[raw_key] = t.contiguous()
            bf16_tensors.append(raw_key)

    # Co-locate each decoder layer's expert weight+scale pairs in one shard (matching the
    # official 48-shard release layout so fast_stream_load prefetches across shards cleanly).
    layer_re = re.compile(r"^model\.llm\.layers\.(\d+)\.")
    buckets: dict[int, dict[str, torch.Tensor]] = {}
    for raw_key in sorted(raw_state):
        m = layer_re.match(raw_key)
        bucket_id = int(m.group(1)) if m is not None else max(0, num_layers - 1)
        buckets.setdefault(bucket_id, {})[raw_key] = raw_state[raw_key]

    ordered_buckets = [buckets[k] for k in sorted(buckets)]
    num_shards = len(ordered_buckets)
    weight_map: dict[str, str] = {}
    total_size = 0
    for idx, shard_tensors in enumerate(ordered_buckets, start=1):
        shard_name = f"model-{idx:05d}-of-{num_shards:05d}.safetensors"
        save_file(shard_tensors, str(output_dir / shard_name))
        for k, v in shard_tensors.items():
            weight_map[k] = shard_name
            total_size += v.numel() * v.element_size()

    write_json(
        output_dir / "model.safetensors.index.json",
        {
            "metadata": {"total_size": int(total_size)},
            "weight_map": dict(sorted(weight_map.items())),
        },
    )

    # Authentic Inkling-2 hf_quant_config.json schema read by vllm.models.inkling2.quant_config.
    hf_quant_cfg = {
        "model": {
            "parameter_groups": [
                {
                    "compute_dtype": "float32",
                    "output_dtype": "float32",
                    "required_activation_quantization": None,
                    "tensors": sorted(fp32_tensors),
                    "weight_block_shape": [],
                    "weight_transform": "cast",
                },
                {
                    "compute_dtype": "bfloat16",
                    "output_dtype": "bfloat16",
                    "required_activation_quantization": None,
                    "tensors": sorted(bf16_tensors),
                    "weight_block_shape": [],
                    "weight_transform": "cast",
                },
                {
                    "compute_dtype": "mxfp8",
                    "output_dtype": "bfloat16",
                    "required_activation_quantization": "mxfp8_nearest",
                    "tensors": sorted(mxfp8_tensors),
                    "weight_block_shape": [32, 32],
                    "weight_transform": "mxfp8_nearest",
                },
                {
                    "compute_dtype": "bfloat16",
                    "fwd_output_dtype": "float32",
                    "output_dtype": "bfloat16",
                    "required_activation_quantization": None,
                    "tensors": sorted(unembed_tensors),
                    "weight_block_shape": [],
                    "weight_transform": "cast",
                },
            ]
        },
        "quant_method": "inkling2",
    }
    write_json(output_dir / "hf_quant_config.json", hf_quant_cfg)

    cfg_out = copy.deepcopy(cfg_dict)
    cfg_out.pop("mtp_config", None)
    cfg_out["quantization_config"] = {
        "quant_method": "fp8",
        "activation_scheme": "dynamic",
        "weight_block_size": [1, 32],
        "scale_fmt": "ue8m0",
        "modules_to_not_convert": [
            "model.llm.unembed",
            "model.visual",
            "model.llm.layers.*.attn.*",
        ],
    }
    (output_dir / "config.json").write_text(json.dumps(cfg_out, indent=2) + "\n", encoding="utf-8")


def _read_safetensors_header(path: Path) -> tuple[int, dict[str, Any]]:
    """Read only the JSON header of a ``.safetensors`` file without loading tensor payloads."""
    import struct

    with path.open("rb") as fh:
        raw_len = fh.read(8)
        if len(raw_len) != 8:
            raise ValueError(f"Truncated safetensors header length in {path}")
        hdr_len = int(struct.unpack("<Q", raw_len)[0])
        hdr = json.loads(fh.read(hdr_len).decode("utf-8"))
    return 8 + hdr_len, hdr


def _write_sliced_safetensors_shard(
    out_path: Path,
    entries: list[tuple[str, Path, int, int, int, str, list[int]]],
) -> int:
    """Stream raw tensor byte slices into ``out_path`` preserving exact dtypes and bits.

    Each entry is ``(new_key, src_path, data_base, start_off, end_off, dtype_str, shape)``.
    """
    import struct

    header: dict[str, Any] = {}
    cursor = 0
    for new_key, _src, _base, s_off, e_off, dtype_str, shape in entries:
        nbytes = int(e_off - s_off)
        header[new_key] = {
            "dtype": dtype_str,
            "shape": shape,
            "data_offsets": [cursor, cursor + nbytes],
        }
        cursor += nbytes

    hdr_bytes = json.dumps(header, separators=(",", ":")).encode("utf-8")
    pad = (-len(hdr_bytes)) % 8
    if pad:
        hdr_bytes += b" " * pad

    buf_size = 16 * 1024 * 1024
    # Group consecutive reads from the same source file to minimize open/close syscalls.
    open_files: dict[Path, Any] = {}
    try:
        with out_path.open("wb") as out_fh:
            out_fh.write(struct.pack("<Q", len(hdr_bytes)))
            out_fh.write(hdr_bytes)
            for _new_key, src_path, data_base, s_off, e_off, _dtype_str, _shape in entries:
                src_fh = open_files.get(src_path)
                if src_fh is None:
                    src_fh = src_path.open("rb")
                    open_files[src_path] = src_fh
                src_fh.seek(data_base + s_off)
                remaining = int(e_off - s_off)
                while remaining > 0:
                    chunk = src_fh.read(min(buf_size, remaining))
                    if not chunk:
                        raise EOFError(f"Unexpected EOF reading {src_path}")
                    out_fh.write(chunk)
                    remaining -= len(chunk)
    finally:
        for fh in open_files.values():
            fh.close()
    return cursor


def slice_safetensors_checkpoint(
    source_dir: Path,
    output_dir: Path,
    cfg_dict: dict[str, Any],
    *,
    layer_ids: list[int],
    drop_mtp: bool = True,
    copy_unchanged_shards: bool = False,
) -> dict[str, Any]:
    """Slice an official sharded safetensors checkpoint directly into a shallower Tier-B checkpoint.

    Preserves authentic tensor dtypes (including MXFP4 packed ``I8``, ``F8_E4M3``, ``F8_E8M0``,
    ``BF16``, and ``F32``) losslessly via raw byte-range streaming without requiring
    ``transformers.AutoModel`` registration.
    """
    import os
    import re

    index_path = source_dir / "model.safetensors.index.json"
    if not index_path.is_file():
        raise FileNotFoundError(f"Missing model.safetensors.index.json in {source_dir}")
    idx_data = json.loads(index_path.read_text(encoding="utf-8"))
    weight_map: dict[str, str] = idx_data["weight_map"]

    old_to_new = {int(old): new for new, old in enumerate(layer_ids)}
    layer_re = re.compile(r"^((?:model\.(?:llm\.)?)?layers\.)(\d+)(\..+)$")
    mtp_re = re.compile(r"^(?:model\.(?:llm\.)?)?mtp\.")

    shard_to_keys: dict[str, list[str]] = {}
    for k, sh in weight_map.items():
        shard_to_keys.setdefault(sh, []).append(k)

    # Identify pass-through shards (every key in the shard is kept with identical name — e.g.
    # 94.5 GiB layers.1.engram.* shard when layer 1 maps to layer 1).
    passthrough_shards: list[tuple[str, list[str]]] = []
    stream_buckets: dict[str, list[tuple[str, str, str]]] = {}  # bucket_id -> [(new_key, old_key, src_shard)]

    for sh in sorted(shard_to_keys):
        orig_keys = sorted(shard_to_keys[sh])
        mapped: list[tuple[str, str, str]] = []
        all_identical = True
        for k in orig_keys:
            if drop_mtp and mtp_re.match(k):
                all_identical = False
                continue
            m = layer_re.match(k)
            if m is not None:
                old_lid = int(m.group(2))
                if old_lid not in old_to_new:
                    all_identical = False
                    continue
                new_lid = old_to_new[old_lid]
                new_k = f"{m.group(1)}{new_lid}{m.group(3)}"
                if new_k != k:
                    all_identical = False
                bucket = f"layer_{new_lid:04d}"
                mapped.append((new_k, k, bucket))
            else:
                mapped.append((k, k, "0000_non_layer"))
        if not mapped:
            continue
        if all_identical and len(mapped) == len(orig_keys) and len(orig_keys) <= 16 and (source_dir / sh).stat().st_size >= 1024**3:
            passthrough_shards.append((sh, orig_keys))
        else:
            for new_k, old_k, bucket in mapped:
                stream_buckets.setdefault(bucket, []).append((new_k, old_k, sh))

    output_dir.mkdir(parents=True, exist_ok=True)
    # Remove any stale safetensors shards in output_dir before writing.
    for old_sh in output_dir.glob("model-*-of-*.safetensors"):
        old_sh.unlink()

    # Load headers once for every touched source shard.
    touched_src_shards = {
        sh for items in stream_buckets.values() for (_, _, sh) in items
    } | {sh for sh, _ in passthrough_shards}
    src_headers: dict[str, tuple[int, dict[str, Any]]] = {
        sh: _read_safetensors_header(source_dir / sh) for sh in sorted(touched_src_shards)
    }

    ordered_stream_buckets = sorted(stream_buckets.keys())
    num_shards = len(ordered_stream_buckets) + len(passthrough_shards)
    out_weight_map: dict[str, str] = {}
    total_tensor_bytes = 0
    total_params = 0
    shard_idx = 0

    dtype_elem_sizes = {
        "BOOL": 1, "U8": 1, "I8": 1, "F8_E4M3": 1, "F8_E5M2": 1, "F8_E8M0": 1,
        "I16": 2, "U16": 2, "F16": 2, "BF16": 2,
        "I32": 4, "U32": 4, "F32": 4, "I64": 8, "U64": 8, "F64": 8,
    }

    for bucket in ordered_stream_buckets:
        shard_idx += 1
        out_shard_name = f"model-{shard_idx:05d}-of-{num_shards:05d}.safetensors"
        entries: list[tuple[str, Path, int, int, int, str, list[int]]] = []
        for new_k, old_k, src_sh in sorted(stream_buckets[bucket], key=lambda item: (item[2], item[0])):
            data_base, hdr = src_headers[src_sh]
            meta = hdr[old_k]
            s_off, e_off = meta["data_offsets"]
            entries.append(
                (new_k, source_dir / src_sh, data_base, int(s_off), int(e_off), str(meta["dtype"]), list(meta["shape"]))
            )
            out_weight_map[new_k] = out_shard_name
            numel = 1
            for dim in meta["shape"]:
                numel *= int(dim)
            total_params += numel
        total_tensor_bytes += _write_sliced_safetensors_shard(output_dir / out_shard_name, entries)

    passthrough_used: list[dict[str, str]] = []
    for src_sh, keys in passthrough_shards:
        shard_idx += 1
        out_shard_name = f"model-{shard_idx:05d}-of-{num_shards:05d}.safetensors"
        src_path = source_dir / src_sh
        dst_path = output_dir / out_shard_name
        link_mode = "copy"
        if not copy_unchanged_shards:
            try:
                os.link(src_path, dst_path)
                link_mode = "hardlink"
            except OSError:
                shutil.copy2(src_path, dst_path)
        else:
            shutil.copy2(src_path, dst_path)
        passthrough_used.append({"source": src_sh, "target": out_shard_name, "mode": link_mode})
        _base, hdr = src_headers[src_sh]
        for k in keys:
            meta = hdr[k]
            s_off, e_off = meta["data_offsets"]
            total_tensor_bytes += int(e_off - s_off)
            numel = 1
            for dim in meta["shape"]:
                numel *= int(dim)
            total_params += numel
            out_weight_map[k] = out_shard_name

    # Avoid unused-variable lint on dtype table (kept for documentation clarity).
    _ = dtype_elem_sizes

    write_json(
        output_dir / "model.safetensors.index.json",
        {
            "metadata": {"total_size": int(total_tensor_bytes)},
            "weight_map": dict(sorted(out_weight_map.items())),
        },
    )
    (output_dir / "config.json").write_text(
        json.dumps(cfg_dict, indent=2) + "\n",
        encoding="utf-8",
    )
    return {
        "total_params": int(total_params),
        "total_params_billions": round(total_params / 1e9, 4),
        "total_tensors": len(out_weight_map),
        "total_shards": num_shards,
        "total_tensor_bytes": int(total_tensor_bytes),
        "weights_native_gib": round(total_tensor_bytes / (1024**3), 3),
        "passthrough_shards": passthrough_used,
        "exact_meta_count": True,
    }


def _parse_layer_ids_arg(raw: str | None) -> list[int] | None:
    if raw is None or not raw.strip():
        return None
    parts = [tok.strip() for tok in raw.split(",") if tok.strip()]
    return [int(tok) for tok in parts]


def build_tiny_checkpoint(args: argparse.Namespace) -> dict[str, Any]:
    """Build or dry-run a model-agnostic tiny/shallow checkpoint."""
    specs = _load_tiny_specs()
    if args.list_specs:
        return {"registered_tiny_specs": sorted(specs)}

    output_dir = Path(args.output_dir).resolve()
    copied_assets: list[str] = []
    mode: str

    if args.from_tiny_spec:
        spec_name = args.from_tiny_spec
        if spec_name not in specs:
            raise KeyError(
                f"Unknown tiny spec {spec_name!r}; available: {sorted(specs)}"
            )
        spec = specs[spec_name]
        if not spec.is_available():
            raise RuntimeError(f"Dependencies for tiny spec {spec_name!r} are not installed")
        mode = f"tiny_spec:{spec_name}"
        cfg_obj = spec.build_config()
        if any(
            v is not None
            for v in (
                args.num_layers,
                args.num_experts,
                args.vision_layers,
                args.vocab_size,
                args.hidden_size,
                args.intermediate_size,
                args.num_attention_heads,
                args.num_kv_heads,
                args.attn_res_block_size,
                args.vision_hidden_size,
            )
        ):
            shrunk = shrink_config_dict(
                cfg_obj.to_dict(),
                num_layers=args.num_layers,
                num_experts=args.num_experts,
                vision_layers=args.vision_layers,
                vocab_size=args.vocab_size,
                hidden_size=args.hidden_size,
                intermediate_size=args.intermediate_size,
                num_attention_heads=args.num_attention_heads,
                num_kv_heads=args.num_kv_heads,
                attn_res_block_size=args.attn_res_block_size,
                vision_hidden_size=args.vision_hidden_size,
                strip_quantization=(args.format == "bf16"),
            )
            cfg_obj = type(cfg_obj).from_dict(shrunk)
        cfg_dict = cfg_obj.to_dict()
        if args.dry_run:
            footprint = _estimate_footprint_from_config(cfg_dict)
            if not args.output_dir:
                return {"ok": True, "dry_run": True, "mode": mode, "footprint": footprint, "config": cfg_dict}
        else:
            model = spec.build_hf_model(cfg_obj)
            spec.init_weights(model, args.seed)
            total_params = sum(p.numel() for p in model.parameters())
            expert_params = sum(
                p.numel() for n, p in model.named_parameters() if ".mlp.experts." in n and p.ndim == 3
            )
            footprint = _format_footprint(total_params, exact=True, expert_params=expert_params)
            output_dir.mkdir(parents=True, exist_ok=True)
            spec.save_hf_checkpoint(model, cfg_obj, output_dir)
    else:
        raw_cfg, src_dir = _resolve_config_and_source_dir(Path(args.from_config))
        source_dir = Path(args.source_dir).resolve() if args.source_dir else src_dir
        layer_ids = _parse_layer_ids_arg(getattr(args, "layer_ids", None))
        slice_from_ckpt = bool(getattr(args, "slice_from_checkpoint", False))
        mode = f"slice_checkpoint:{args.from_config}" if slice_from_ckpt else f"from_config:{args.from_config}"
        cfg_dict = shrink_config_dict(
            raw_cfg,
            num_layers=args.num_layers,
            num_experts=args.num_experts,
            vision_layers=args.vision_layers,
            vocab_size=args.vocab_size,
            hidden_size=args.hidden_size,
            intermediate_size=args.intermediate_size,
            num_attention_heads=args.num_attention_heads,
            num_kv_heads=args.num_kv_heads,
            attn_res_block_size=args.attn_res_block_size,
            vision_hidden_size=args.vision_hidden_size,
            layer_ids=layer_ids,
            strip_quantization=(args.format == "bf16" and not slice_from_ckpt),
        )
        if args.dry_run:
            footprint = _estimate_footprint_from_config(
                cfg_dict,
                source_dir=source_dir,
                trust_remote_code=args.trust_remote_code,
            )
        elif slice_from_ckpt:
            eff_layer_ids = (
                layer_ids
                if layer_ids is not None
                else list(
                    range(
                        int(
                            (
                                cfg_dict.get("text_config")
                                if isinstance(cfg_dict.get("text_config"), dict)
                                else cfg_dict
                            ).get("num_hidden_layers", args.num_layers or 1)
                        )
                    )
                )
            )
            footprint = slice_safetensors_checkpoint(
                source_dir,
                output_dir,
                cfg_dict,
                layer_ids=eff_layer_ids,
                drop_mtp=True,
                copy_unchanged_shards=bool(getattr(args, "copy_shards", False)),
            )
            copied_assets = _copy_tokenizer_assets(source_dir, output_dir)
        else:
            cfg_obj = _build_hf_config_obj(
                cfg_dict,
                source_dir=source_dir,
                trust_remote_code=args.trust_remote_code,
            )
            model = _instantiate_hf_model(
                cfg_obj,
                architectures=cfg_dict.get("architectures"),
                trust_remote_code=args.trust_remote_code,
            )
            _init_weights_deterministically(model, seed=args.seed, dtype_name=args.dtype)
            total_params = sum(p.numel() for p in model.parameters())
            expert_params = sum(
                p.numel() for n, p in model.named_parameters() if ".mlp.experts." in n and p.ndim == 3
            )
            footprint = _format_footprint(total_params, exact=True, expert_params=expert_params)
            output_dir.mkdir(parents=True, exist_ok=True)
            cfg_dict_to_save = cfg_obj.to_dict()
            if args.format == "mxfp8":
                if cfg_dict.get("model_type") not in ("inkling2", "inkling2_text"):
                    raise ValueError(
                        f"--format mxfp8 is currently supported for inkling2/inkling2_text, got {cfg_dict.get('model_type')!r}"
                    )
                _save_inkling2_mxfp8_checkpoint(model, cfg_dict, output_dir)
            else:
                cfg_dict_to_save.pop("quantization_config", None)
                cfg_dict_to_save.pop("mtp_config", None)
                if isinstance(cfg_dict_to_save.get("text_config"), dict):
                    cfg_dict_to_save["text_config"].pop("quantization_config", None)
                    cfg_dict_to_save["text_config"].pop("mtp_config", None)
                model.save_pretrained(output_dir, safe_serialization=True, max_shard_size="4GB")
                (output_dir / "config.json").write_text(
                    json.dumps(cfg_dict_to_save, indent=2) + "\n",
                    encoding="utf-8",
                )
            copied_assets = _copy_tokenizer_assets(source_dir, output_dir)

    manifest = {
        "schema_version": 1,
        "ok": True,
        "dry_run": bool(args.dry_run),
        "mode": mode,
        "output_dir": str(output_dir),
        "seed": args.seed,
        "dtype": args.dtype,
        "format": args.format,
        "model_type": cfg_dict.get("model_type"),
        "architectures": cfg_dict.get("architectures"),
        "overrides": {
            "num_layers": args.num_layers,
            "layer_ids": _parse_layer_ids_arg(getattr(args, "layer_ids", None)),
            "slice_from_checkpoint": bool(getattr(args, "slice_from_checkpoint", False)),
            "num_experts": args.num_experts,
            "vision_layers": args.vision_layers,
            "vocab_size": args.vocab_size,
            "hidden_size": args.hidden_size,
            "intermediate_size": args.intermediate_size,
            "num_attention_heads": args.num_attention_heads,
            "num_kv_heads": args.num_kv_heads,
            "attn_res_block_size": args.attn_res_block_size,
            "vision_hidden_size": args.vision_hidden_size,
        },
        "copied_assets": copied_assets,
        "footprint": footprint,
    }
    if not args.dry_run:
        write_json(output_dir / "tiny_checkpoint_manifest.json", manifest)
    elif args.json_out:
        write_json(Path(args.json_out), manifest)
    return manifest


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Build a model-agnostic Tier-A (1-GPU) or Tier-B (8-GPU full-width-shallow) tiny checkpoint."
    )
    src_grp = parser.add_mutually_exclusive_group(required=True)
    src_grp.add_argument(
        "--list-specs",
        action="store_true",
        help="List tiny specs dynamically registered in tests/_abi/tiny_models.py and exit.",
    )
    src_grp.add_argument(
        "--from-tiny-spec",
        type=str,
        help="Build from a spec name registered in tests/_abi/tiny_models.py:REGISTERED_SPECS.",
    )
    src_grp.add_argument(
        "--from-config",
        type=str,
        help="Path to an official config.json or model directory to shrink generically.",
    )
    parser.add_argument("--output-dir", type=str, default="", help="Target output directory.")
    parser.add_argument("--source-dir", type=str, default="", help="Optional tokenizer/processor source dir.")
    parser.add_argument("--num-layers", type=int, default=None, help="Override backbone transformer layer count.")
    parser.add_argument(
        "--layer-ids",
        type=str,
        default=None,
        help="Optional comma-separated source layer indices to select and remap to 0..N-1 (e.g. 0,1,2,3,20,24).",
    )
    parser.add_argument(
        "--slice-from-checkpoint",
        action="store_true",
        help="Directly slice sharded safetensors weights from --from-config/--source-dir without AutoModel instantiation.",
    )
    parser.add_argument(
        "--copy-shards",
        action="store_true",
        help="With --slice-from-checkpoint, copy unchanged large shards instead of hardlinking.",
    )
    parser.add_argument("--num-experts", type=int, default=None, help="Optional expert count shrink (omit for 8-GPU full-width-shallow).")
    parser.add_argument("--vision-layers", type=int, default=None, help="Optional vision tower depth shrink.")
    parser.add_argument("--vocab-size", type=int, default=None, help="Optional vocab size override.")
    parser.add_argument("--hidden-size", type=int, default=None, help="Optional text hidden_size override (also syncs vision text_hidden_size).")
    parser.add_argument("--intermediate-size", type=int, default=None, help="Optional MLP / MoE intermediate_size override.")
    parser.add_argument("--num-attention-heads", type=int, default=None, help="Optional attention head count override.")
    parser.add_argument("--num-kv-heads", type=int, default=None, help="Optional KV head count override.")
    parser.add_argument("--attn-res-block-size", type=int, default=None, help="Optional AttnRes block size override (regenerates local_layer_ids).")
    parser.add_argument("--vision-hidden-size", type=int, default=None, help="Optional vision tower hidden_size override.")
    parser.add_argument("--format", choices=("bf16", "mxfp8"), default="bf16", help="Output checkpoint weight format.")
    parser.add_argument("--dtype", choices=("bfloat16", "float16", "float32"), default="bfloat16")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--trust-remote-code", action="store_true")
    parser.add_argument("--dry-run", action="store_true", help="Estimate footprint and validate config without writing weights.")
    parser.add_argument("--json-out", type=str, default="", help="Optional path to write dry-run manifest JSON.")
    args = parser.parse_args(argv)
    if not args.list_specs and not args.dry_run and not args.output_dir:
        parser.error("--output-dir is required unless --list-specs or --dry-run is set")
    return args


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    result = build_tiny_checkpoint(args)
    print(json.dumps(result, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
