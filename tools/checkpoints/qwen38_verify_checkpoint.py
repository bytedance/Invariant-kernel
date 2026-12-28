#!/usr/bin/env python3
# Copyright (c) 2026 ByteDance Ltd. and/or its affiliates
# SPDX-License-Identifier: MIT

"""Verify the exact official Qwen3.8-Flash-Next snapshot before GPU use.

The report binds the resolved Hub revision, every repository file size and
content object, all 131 safetensor shards, the weight index, and the model
configuration needed by the native multimodal baseline.  It is a local
development preflight, not model admission.
"""

from __future__ import annotations

import argparse
import json
import sys
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path
from typing import Any

_REPO_ROOT = Path(__file__).resolve().parents[2]
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

from tools._common import (  # noqa: E402
    git_blob_sha1 as _git_blob_sha1,
    sha256_file as _sha256,
    write_json as _common_write_json,
)


MODEL_ID = "Qwen/Qwen3.8-Flash-Next"
MODEL_REVISION = "de4b8e4d43b917e7706784d8bb445c9af86a3540"
EXPECTED_SNAPSHOT_BYTES = 360_023_351_514
EXPECTED_WEIGHT_SHARDS = 131
EXPECTED_ARCHITECTURE = "Qwen4ExpForConditionalGeneration"


def _write_json(path: Path, value: dict[str, Any]) -> None:
    _common_write_json(path.resolve(), value, sort_keys=True)


def _parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--hash-workers", type=int, default=4)
    return parser.parse_args()


def _metadata(item: Any) -> dict[str, Any]:
    lfs = getattr(item, "lfs", None)
    size = getattr(item, "size", None)
    if size is None and lfs is not None:
        size = getattr(lfs, "size", None)
    return {
        "path": str(item.rfilename),
        "size": int(size) if size is not None else None,
        "blob_id": getattr(item, "blob_id", None),
        "lfs_sha256": getattr(lfs, "sha256", None) if lfs is not None else None,
    }


def _verify_file(root: Path, item: dict[str, Any]) -> dict[str, Any]:
    path = root / item["path"]
    if not path.is_file():
        raise RuntimeError(f"checkpoint file is missing: {path}")
    size = path.stat().st_size
    if item["size"] is None or size != item["size"]:
        raise RuntimeError(
            f"checkpoint size mismatch for {item['path']}: {size} != {item['size']}"
        )
    if item["lfs_sha256"] is not None:
        kind = "sha256"
        actual = _sha256(path)
        expected = str(item["lfs_sha256"])
    else:
        kind = "git_blob_sha1"
        actual = _git_blob_sha1(path)
        expected = str(item["blob_id"])
    if actual != expected:
        raise RuntimeError(
            f"checkpoint content mismatch for {item['path']}: {actual} != {expected}"
        )
    return {
        **item,
        "content_identity_kind": kind,
        "content_identity": actual,
    }


def main() -> int:
    from huggingface_hub import HfApi

    args = _parse_args()
    root = args.checkpoint.resolve()
    if not root.is_dir():
        raise RuntimeError(f"checkpoint directory is missing: {root}")
    if not 1 <= args.hash_workers <= 16:
        raise RuntimeError("--hash-workers must be in [1, 16]")

    info = HfApi().model_info(
        MODEL_ID,
        revision=MODEL_REVISION,
        files_metadata=True,
    )
    if info.sha != MODEL_REVISION:
        raise RuntimeError(f"Hub revision changed: {info.sha} != {MODEL_REVISION}")
    expected = sorted((_metadata(item) for item in info.siblings), key=lambda x: x["path"])
    if any(item["size"] is None for item in expected):
        missing = [item["path"] for item in expected if item["size"] is None]
        raise RuntimeError(f"Hub omitted file sizes: {missing}")
    snapshot_bytes = sum(int(item["size"]) for item in expected)
    if snapshot_bytes != EXPECTED_SNAPSHOT_BYTES:
        raise RuntimeError(
            f"snapshot byte total mismatch: {snapshot_bytes} != {EXPECTED_SNAPSHOT_BYTES}"
        )
    shards = [
        item["path"]
        for item in expected
        if item["path"].startswith("model-")
        and item["path"].endswith(".safetensors")
    ]
    if len(shards) != EXPECTED_WEIGHT_SHARDS:
        raise RuntimeError(
            f"weight shard count mismatch: {len(shards)} != {EXPECTED_WEIGHT_SHARDS}"
        )

    verified: list[dict[str, Any]] = []
    with ThreadPoolExecutor(max_workers=args.hash_workers) as executor:
        futures = {executor.submit(_verify_file, root, item): item for item in expected}
        for completed, future in enumerate(as_completed(futures), start=1):
            record = future.result()
            verified.append(record)
            print(
                f"verified {completed}/{len(expected)} {record['path']}",
                flush=True,
            )
    verified.sort(key=lambda item: item["path"])

    config_path = root / "config.json"
    index_path = root / "model.safetensors.index.json"
    config = json.loads(config_path.read_text(encoding="utf-8"))
    index = json.loads(index_path.read_text(encoding="utf-8"))
    if config.get("architectures") != [EXPECTED_ARCHITECTURE]:
        raise RuntimeError("checkpoint architecture is not the multimodal entrypoint")
    if config.get("language_model_only") is not False:
        raise RuntimeError("checkpoint unexpectedly disables the vision tower")
    if config.get("text_config", {}).get("ple_layer_ids") != [2]:
        raise RuntimeError("checkpoint native PLE layer contract changed")
    indexed_shards = sorted(set(index.get("weight_map", {}).values()))
    if indexed_shards != shards:
        raise RuntimeError("weight-index shard set differs from Hub metadata")

    payload = {
        "schema_version": 1,
        "kind": "qwen38_exact_checkpoint_preflight",
        "admission": False,
        "ok": True,
        "model": {
            "identity": MODEL_ID,
            "revision": MODEL_REVISION,
            "local_root": str(root),
            "snapshot_bytes": snapshot_bytes,
            "weight_shards": len(shards),
            "num_hidden_layers": (
                config.get("text_config", {}).get("num_hidden_layers")
                if isinstance(config.get("text_config"), dict)
                else config.get("num_hidden_layers")
            ),
            "architecture": EXPECTED_ARCHITECTURE,
            "language_model_only": False,
            "ple_layer_ids": [2],
            "mtp_weights_present_but_runtime_default_off": any(
                str(name).startswith("mtp.") for name in index["weight_map"]
            ),
        },
        "files": verified,
    }
    _write_json(args.output, payload)
    print(json.dumps({"ok": True, "output": str(args.output.resolve())}))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
