#!/usr/bin/env python3
# Copyright (c) 2026 ByteDance Ltd. and/or its affiliates
# SPDX-License-Identifier: MIT

"""Streaming shard-by-shard MXFP8 -> BF16 converter for Inkling-2 checkpoints.

Reads ``thinkingmachines/Inkling-2-Small-MXFP8`` (or any MXFP8 Inkling-2 checkpoint)
shard by shard, pairs ``(w13_weight, w13_weight_scale)`` and ``(w2_weight, w2_weight_scale)``,
dequantizes bit-exactly using ``float8_e8m0fnu`` UE8M0 scales (bias=127), drops ``mtp.*``,
strips ``quantization_config`` / ``mtp_config``, and emits either:

- ``--output-format hf`` (default): canonical Hugging Face / VeOmni keys
  (``model.language_model.*``, ``model.vision_tower.*``, deinterleaved ``gate_up_proj``,
  ``down_proj``, unpadded ``lm_head.weight`` ``[unpadded_vocab_size, H]``).
- ``--output-format raw``: Thinking Machines release keys with BF16 expert weights
  (interleaved ``w13_weight``, ``w2_weight``, padded ``unembed.weight``).

Optionally accepts ``--max-layers N`` to materialize a shallow real-weight checkpoint
(e.g. ``--max-layers 6`` for 1 full AttnRes block) while skipping higher-layer shards
unread.
"""

from __future__ import annotations

import argparse
from concurrent.futures import ThreadPoolExecutor, as_completed
import json
from pathlib import Path
import shutil
import sys
from typing import Any

import torch
from safetensors import safe_open
from safetensors.torch import save_file

_REPO_ROOT = Path(__file__).resolve().parents[2]
_SRC_ROOT = _REPO_ROOT / "src"
for _p in (str(_SRC_ROOT), str(_REPO_ROOT)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from invariant_kernel.integrations.veomni.inkling2_modeling import (  # noqa: E402
    _extract_layer_index,
    convert_inkling2_checkpoint_key,
    is_inkling2_mtp_key,
)
from invariant_kernel.kernels.common.fp8.mxfp8 import (  # noqa: E402
    dequantize_mxfp8_to_bf16,
)
from tools._common import write_json  # noqa: E402

_METADATA_PATTERNS: tuple[str, ...] = (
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
    "README.md",
)
_METADATA_SUBDIRS: tuple[str, ...] = ("tiktoken",)


def _resolve_input_shards(input_dir: Path) -> tuple[dict[str, str], dict[str, Path]]:
    idx_path = input_dir / "model.safetensors.index.json"
    if idx_path.is_file():
        weight_map: dict[str, str] = json.loads(idx_path.read_text(encoding="utf-8"))["weight_map"]
        files = {fname: input_dir / fname for fname in set(weight_map.values())}
        return weight_map, files
    single = input_dir / "model.safetensors"
    if single.is_file():
        with safe_open(str(single), framework="pt", device="cpu") as fh:
            keys = list(fh.keys())
        return dict.fromkeys(keys, single.name), {single.name: single}
    raise FileNotFoundError(f"No model.safetensors[.index.json] found under {input_dir}")


def _should_keep_key(raw_key: str, *, max_layers: int | None) -> bool:
    if is_inkling2_mtp_key(raw_key):
        return False
    if max_layers is None:
        return True
    mapped = convert_inkling2_checkpoint_key(raw_key)
    layer_idx = _extract_layer_index(mapped)
    return layer_idx is None or layer_idx < max_layers


def _prepare_output_config(raw_cfg: dict[str, Any], *, max_layers: int | None) -> dict[str, Any]:
    cfg = json.loads(json.dumps(raw_cfg))
    cfg.pop("quantization_config", None)
    cfg.pop("mtp_config", None)
    text_cfg = cfg.get("text_config") if isinstance(cfg.get("text_config"), dict) else cfg
    text_cfg.pop("quantization_config", None)
    text_cfg.pop("mtp_config", None)
    if max_layers is not None:
        orig_layers = int(text_cfg.get("num_hidden_layers", max_layers))
        text_cfg["num_hidden_layers"] = int(max_layers)
        if isinstance(text_cfg.get("local_layer_ids"), list):
            text_cfg["local_layer_ids"] = [
                int(i) for i in text_cfg["local_layer_ids"] if int(i) < max_layers
            ]
        if isinstance(text_cfg.get("layer_types"), list) and len(text_cfg["layer_types"]) == orig_layers:
            text_cfg["layer_types"] = list(text_cfg["layer_types"][:max_layers])
    return cfg


def _copy_metadata_assets(input_dir: Path, output_dir: Path) -> list[str]:
    copied: list[str] = []
    if input_dir.resolve() == output_dir.resolve():
        return copied
    for pattern in _METADATA_PATTERNS:
        for src in sorted(input_dir.glob(pattern)):
            if src.is_file():
                dst = output_dir / src.name
                shutil.copy2(src, dst)
                copied.append(src.name)
    for subdir in _METADATA_SUBDIRS:
        src_dir = input_dir / subdir
        if src_dir.is_dir():
            dst_dir = output_dir / subdir
            shutil.copytree(src_dir, dst_dir, dirs_exist_ok=True)
            copied.append(f"{subdir}/")
    return copied


def _convert_one_shard(
    shard_name: str,
    shard_keys: list[str],
    *,
    input_files: dict[str, Path],
    key_to_file: dict[str, str],
    output_dir: Path,
    output_format: str,
    unpadded_vocab_size: int,
    compute_device: str,
) -> tuple[str, dict[str, str], int, int]:
    """Convert one input shard and write the BF16 shard directly to ``output_dir``."""
    out_tensors: dict[str, torch.Tensor] = {}
    scale_keys = {k for k in shard_keys if k.endswith(("_weight_scale", "_scale_inv"))}
    dequantized_pairs = 0

    src_path = input_files[shard_name]
    with safe_open(str(src_path), framework="pt", device="cpu") as fh:
        for raw_key in shard_keys:
            if raw_key in scale_keys:
                continue

            is_w13 = raw_key.endswith(".mlp.experts.w13_weight")
            is_w2 = raw_key.endswith(".mlp.experts.w2_weight")
            tensor = fh.get_tensor(raw_key)

            if (is_w13 or is_w2) and tensor.dtype is torch.float8_e4m3fn:
                scale_key = f"{raw_key}_scale"
                scale_file = key_to_file.get(scale_key)
                if scale_file is None:
                    raise RuntimeError(f"Missing scale key {scale_key!r} for MXFP8 weight {raw_key!r}")
                if scale_file == shard_name:
                    scale_tensor = fh.get_tensor(scale_key)
                else:
                    with safe_open(str(input_files[scale_file]), framework="pt", device="cpu") as sfh:
                        scale_tensor = sfh.get_tensor(scale_key)
                tensor = dequantize_mxfp8_to_bf16(
                    tensor,
                    scale_tensor,
                    deinterleave_dim1=(output_format == "hf" and is_w13),
                    out_dtype=torch.bfloat16,
                    compute_device=compute_device,
                )
                dequantized_pairs += 1
            elif output_format == "hf" and is_w13:
                from invariant_kernel.integrations.veomni.inkling2_modeling import deinterleave_dim1

                tensor = deinterleave_dim1(tensor)

            if output_format == "hf":
                out_key = convert_inkling2_checkpoint_key(raw_key)
                if raw_key == "model.llm.unembed.weight" and tensor.shape[0] > unpadded_vocab_size:
                    tensor = tensor[:unpadded_vocab_size].contiguous()
            else:
                out_key = raw_key

            out_tensors[out_key] = tensor.contiguous()

    out_path = output_dir / shard_name
    save_file(out_tensors, str(out_path))
    n_bytes = sum(t.numel() * t.element_size() for t in out_tensors.values())
    shard_map = {k: shard_name for k in out_tensors}
    return shard_name, shard_map, n_bytes, dequantized_pairs


def convert_inkling2_mxfp8_checkpoint(args: argparse.Namespace) -> dict[str, Any]:
    """Convert an Inkling-2 MXFP8 checkpoint to BF16 shards (or validate in ``--dry-run``)."""
    input_dir = Path(args.input_dir).resolve()
    output_dir = Path(args.output_dir).resolve() if args.output_dir else None

    cfg_path = input_dir / "config.json"
    if not cfg_path.is_file():
        raise FileNotFoundError(f"Missing config.json in {input_dir}")
    raw_cfg = json.loads(cfg_path.read_text(encoding="utf-8"))
    out_cfg = _prepare_output_config(raw_cfg, max_layers=args.max_layers)
    text_cfg = out_cfg.get("text_config") if isinstance(out_cfg.get("text_config"), dict) else out_cfg
    unpadded_vocab_size = int(
        text_cfg.get("unpadded_vocab_size", text_cfg.get("vocab_size", 200058))
    )

    key_to_file, input_files = _resolve_input_shards(input_dir)
    kept_by_shard: dict[str, list[str]] = {}
    skipped_keys = 0
    for raw_key, fname in key_to_file.items():
        if not _should_keep_key(raw_key, max_layers=args.max_layers):
            skipped_keys += 1
            continue
        kept_by_shard.setdefault(fname, []).append(raw_key)

    ordered_shards = sorted(kept_by_shard)
    if args.dry_run:
        return {
            "ok": True,
            "dry_run": True,
            "input_dir": str(input_dir),
            "output_dir": str(output_dir) if output_dir else "",
            "output_format": args.output_format,
            "max_layers": args.max_layers,
            "input_shards_total": len(input_files),
            "shards_to_convert": len(ordered_shards),
            "keys_kept_raw": sum(len(v) for v in kept_by_shard.values()),
            "keys_skipped": skipped_keys,
        }

    assert output_dir is not None
    output_dir.mkdir(parents=True, exist_ok=True)
    for shard_name in ordered_shards:
        if not input_files[shard_name].is_file():
            raise FileNotFoundError(f"Missing input shard file: {input_files[shard_name]}")

    # Sequential on CUDA to avoid multi-thread GPU contention; parallel worker threads on CPU.
    max_workers = 1 if str(args.device).startswith("cuda") else max(1, int(args.workers))
    new_weight_map: dict[str, str] = {}
    total_bytes = 0
    total_dequantized_pairs = 0

    if max_workers == 1 or len(ordered_shards) <= 1:
        for shard_name in ordered_shards:
            _, smap, nbytes, npairs = _convert_one_shard(
                shard_name,
                kept_by_shard[shard_name],
                input_files=input_files,
                key_to_file=key_to_file,
                output_dir=output_dir,
                output_format=args.output_format,
                unpadded_vocab_size=unpadded_vocab_size,
                compute_device=args.device,
            )
            new_weight_map.update(smap)
            total_bytes += nbytes
            total_dequantized_pairs += npairs
    else:
        with ThreadPoolExecutor(max_workers=max_workers) as pool:
            futs = [
                pool.submit(
                    _convert_one_shard,
                    shard_name,
                    kept_by_shard[shard_name],
                    input_files=input_files,
                    key_to_file=key_to_file,
                    output_dir=output_dir,
                    output_format=args.output_format,
                    unpadded_vocab_size=unpadded_vocab_size,
                    compute_device=args.device,
                )
                for shard_name in ordered_shards
            ]
            for fut in as_completed(futs):
                _, smap, nbytes, npairs = fut.result()
                new_weight_map.update(smap)
                total_bytes += nbytes
                total_dequantized_pairs += npairs

    sorted_weight_map = dict(sorted(new_weight_map.items()))
    index_payload = {
        "metadata": {"total_size": int(total_bytes)},
        "weight_map": sorted_weight_map,
    }
    write_json(output_dir / "model.safetensors.index.json", index_payload)
    write_json(output_dir / "config.json", out_cfg)
    copied_assets = _copy_metadata_assets(input_dir, output_dir)

    manifest = {
        "schema_version": 1,
        "ok": True,
        "dry_run": False,
        "input_dir": str(input_dir),
        "output_dir": str(output_dir),
        "output_format": args.output_format,
        "device": args.device,
        "max_layers": args.max_layers,
        "shards_written": len(ordered_shards),
        "tensors_written": len(sorted_weight_map),
        "mxfp8_pairs_dequantized": total_dequantized_pairs,
        "keys_skipped": skipped_keys,
        "total_bytes": int(total_bytes),
        "total_gib": round(total_bytes / (1024**3), 4),
        "copied_assets": copied_assets,
    }
    write_json(output_dir / "dequant_manifest.json", manifest)
    return manifest


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Streaming shard-by-shard MXFP8 -> BF16 converter for Inkling-2 checkpoints."
    )
    parser.add_argument("--input-dir", type=str, required=True, help="Input MXFP8 checkpoint directory.")
    parser.add_argument("--output-dir", type=str, default="", help="Output BF16 checkpoint directory.")
    parser.add_argument(
        "--output-format",
        choices=("hf", "raw"),
        default="hf",
        help="Emit canonical Hugging Face/VeOmni keys ('hf') or Thinking Machines raw keys ('raw').",
    )
    parser.add_argument("--device", type=str, default="cpu", help="Dequantization device ('cpu' or 'cuda').")
    parser.add_argument("--workers", type=int, default=4, help="Shard worker threads when --device=cpu.")
    parser.add_argument(
        "--max-layers",
        type=int,
        default=None,
        help="Optional layer truncation (e.g. 6 for a real-weight 1-AttnRes-block Tier-B checkpoint).",
    )
    parser.add_argument("--dry-run", action="store_true", help="Plan conversion without reading shard payloads.")
    args = parser.parse_args(argv)
    if not args.dry_run and not args.output_dir:
        parser.error("--output-dir is required unless --dry-run is set")
    return args


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    result = convert_inkling2_mxfp8_checkpoint(args)
    print(json.dumps(result, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
