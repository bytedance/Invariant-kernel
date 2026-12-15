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
) -> dict[str, Any]:
    """Shrink a model or `text_config` dictionary without model-name branches."""
    out = copy.deepcopy(backbone)
    orig_layers = out.get("num_hidden_layers")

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

        if isinstance(orig_layers, int) and orig_layers > 0:
            for key, val in list(out.items()):
                if key in _IGNORED_PER_LAYER_KEYS:
                    continue
                if isinstance(val, list) and len(val) == orig_layers and key != "ple_layer_ids":
                    if num_layers <= len(val):
                        out[key] = list(val[:num_layers])
                    else:
                        reps = math.ceil(num_layers / len(val))
                        out[key] = (list(val) * reps)[:num_layers]
                elif isinstance(val, str) and len(val) == orig_layers and key.endswith("_pattern"):
                    if num_layers <= len(val):
                        out[key] = val[:num_layers]
                    else:
                        reps = math.ceil(num_layers / len(val))
                        out[key] = (val * reps)[:num_layers]
                elif key.endswith("_layer_ids") and isinstance(val, list):
                    out[key] = [
                        idx for idx in val if isinstance(idx, int) and 0 <= idx < num_layers
                    ]

        if had_sparse_mlp and isinstance(out.get("mlp_layer_types"), list):
            if all(v == "dense" for v in out["mlp_layer_types"]):
                split = new_fkd if new_fkd is not None else max(0, num_layers - 1)
                out["mlp_layer_types"] = [
                    "dense" if i < split else "sparse" for i in range(num_layers)
                ]
        out["num_hidden_layers"] = int(num_layers)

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

    if vocab_size is not None:
        if vocab_size < 1:
            raise ValueError(f"--vocab-size must be >= 1, got {vocab_size}")
        if "vocab_size" in out:
            out["vocab_size"] = int(vocab_size)

    return out


def shrink_config_dict(
    raw_cfg: dict[str, Any],
    *,
    num_layers: int | None = None,
    num_experts: int | None = None,
    vision_layers: int | None = None,
    vocab_size: int | None = None,
) -> dict[str, Any]:
    """Return a shrunken Hugging Face config dictionary (flat or multimodal)."""
    cfg = copy.deepcopy(raw_cfg)
    if isinstance(cfg.get("text_config"), dict):
        cfg["text_config"] = _shrink_backbone_dict(
            cfg["text_config"],
            num_layers=num_layers,
            num_experts=num_experts,
            vocab_size=vocab_size,
        )
        if vocab_size is not None and "vocab_size" in cfg:
            cfg["vocab_size"] = int(vocab_size)
    else:
        cfg = _shrink_backbone_dict(
            cfg,
            num_layers=num_layers,
            num_experts=num_experts,
            vocab_size=vocab_size,
        )

    if vision_layers is not None:
        if vision_layers < 1:
            raise ValueError(f"--vision-layers must be >= 1, got {vision_layers}")
        if isinstance(cfg.get("vision_config"), dict):
            vc = cfg["vision_config"]
            for key in ("depth", "num_hidden_layers"):
                if isinstance(vc.get(key), int):
                    vc[key] = int(vision_layers)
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


def _estimate_footprint_from_config(cfg_dict: dict[str, Any]) -> dict[str, Any]:
    """Estimate parameter count & BF16/AdamW memory purely from config or meta model."""
    text = cfg_dict.get("text_config") if isinstance(cfg_dict.get("text_config"), dict) else cfg_dict
    h = int(text.get("hidden_size", 0) or 0)
    n_layers = int(text.get("num_hidden_layers", 0) or 0)
    vocab = int(text.get("vocab_size", cfg_dict.get("vocab_size", 0)) or 0)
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

    embed_params = vocab * h * (1 if cfg_dict.get("tie_word_embeddings") else 2)
    attn_per_layer = 4 * h * h
    dense_mlp = 3 * h * inter
    sparse_mlp = (n_exp + n_shared) * 3 * h * moe_inter if n_exp > 0 else dense_mlp
    total_params = embed_params + n_layers * attn_per_layer + n_dense * dense_mlp + n_sparse * sparse_mlp
    return _format_footprint(total_params, exact=False)


def _format_footprint(total_params: int, *, exact: bool) -> dict[str, Any]:
    bf16_gib = round((total_params * 2) / (1024**3), 3)
    adamw_fp32_gib = round((total_params * 16) / (1024**3), 3)
    return {
        "total_params": int(total_params),
        "total_params_billions": round(total_params / 1e9, 4),
        "weights_bf16_gib": bf16_gib,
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
    return copied


def _init_weights_deterministically(model: Any, *, seed: int, dtype_name: str) -> None:
    import torch

    dtype_map = {"bfloat16": torch.bfloat16, "float16": torch.float16, "float32": torch.float32}
    target_dtype = dtype_map[dtype_name]
    gen = torch.Generator(device="cpu").manual_seed(seed)
    with torch.no_grad():
        for name, param in model.named_parameters():
            if param.device.type == "meta":
                continue
            if name.endswith(".bias"):
                param.zero_()
            elif "norm" in name.lower() and param.ndim == 1:
                param.fill_(1.0)
            else:
                param.copy_(
                    torch.randn(param.shape, generator=gen, dtype=torch.float32).mul_(0.02)
                )
            if not name.endswith(".A_log"):
                param.data = param.data.to(dtype=target_dtype)
    if hasattr(model, "tie_weights"):
        try:
            model.tie_weights()
        except Exception:  # noqa: BLE001
            pass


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
            for v in (args.num_layers, args.num_experts, args.vision_layers, args.vocab_size)
        ):
            shrunk = shrink_config_dict(
                cfg_obj.to_dict(),
                num_layers=args.num_layers,
                num_experts=args.num_experts,
                vision_layers=args.vision_layers,
                vocab_size=args.vocab_size,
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
            footprint = _format_footprint(total_params, exact=True)
            output_dir.mkdir(parents=True, exist_ok=True)
            spec.save_hf_checkpoint(model, cfg_obj, output_dir)
    else:
        raw_cfg, src_dir = _resolve_config_and_source_dir(Path(args.from_config))
        source_dir = Path(args.source_dir).resolve() if args.source_dir else src_dir
        mode = f"from_config:{args.from_config}"
        cfg_dict = shrink_config_dict(
            raw_cfg,
            num_layers=args.num_layers,
            num_experts=args.num_experts,
            vision_layers=args.vision_layers,
            vocab_size=args.vocab_size,
        )
        if args.dry_run:
            footprint = _estimate_footprint_from_config(cfg_dict)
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
            footprint = _format_footprint(total_params, exact=True)
            output_dir.mkdir(parents=True, exist_ok=True)
            model.save_pretrained(output_dir, safe_serialization=True, max_shard_size="4GB")
            cfg_dict_to_save = cfg_obj.to_dict()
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
        "model_type": cfg_dict.get("model_type"),
        "architectures": cfg_dict.get("architectures"),
        "overrides": {
            "num_layers": args.num_layers,
            "num_experts": args.num_experts,
            "vision_layers": args.vision_layers,
            "vocab_size": args.vocab_size,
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
    parser.add_argument("--num-experts", type=int, default=None, help="Optional expert count shrink (omit for 8-GPU full-width-shallow).")
    parser.add_argument("--vision-layers", type=int, default=None, help="Optional vision tower depth shrink.")
    parser.add_argument("--vocab-size", type=int, default=None, help="Optional vocab size override.")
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
