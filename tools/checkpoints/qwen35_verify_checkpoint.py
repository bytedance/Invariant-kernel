#!/usr/bin/env python3
# Copyright (c) 2026 ByteDance Ltd. and/or its affiliates
# SPDX-License-Identifier: MIT

"""Verify all Qwen3.5 runtime checkpoint bytes against the fixed official revision."""
import argparse
from concurrent.futures import ThreadPoolExecutor
import json
from pathlib import Path
import sys

_REPO_ROOT = Path(__file__).resolve().parents[2]
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

from tools._common import sha256_file, write_json  # noqa: E402
from tools.checkpoints.qwen38_verify_checkpoint import _metadata, _verify_file  # noqa: E402

MODEL_ID = "Qwen/Qwen3.5-35B-A3B"
REVISION = "59d61f3ce65a6d9863b86d2e96597125219dc754"


def verify(root, output, metadata_file=None):
    root = root.resolve()
    if metadata_file is None:
        from huggingface_hub import HfApi
        info = HfApi().model_info(MODEL_ID, revision=REVISION, files_metadata=True)
        assert info.sha == REVISION
        source = dict(model=MODEL_ID, revision=REVISION,
                      files=[_metadata(item) for item in info.siblings])
        write_json(output.with_suffix(".hub.json"), source)
    else:
        source = json.loads(metadata_file.read_text())
        assert source["model"] == MODEL_ID and source["revision"] == REVISION
    expected = [item for item in source["files"] if item["path"].endswith(
        (".safetensors", ".json", ".jinja")) or item["path"] == "merges.txt"]
    index = json.loads((root / "model.safetensors.index.json").read_text())
    shards = {item["path"] for item in expected if item["path"].endswith(".safetensors")}
    assert len(shards) == 14 and set(index["weight_map"].values()) == shards
    assert index["metadata"]["total_size"] == 71903655008
    config = json.loads((root / "config.json").read_text())
    assert config["model_type"] == "qwen3_5_moe"
    assert config["architectures"] == ["Qwen3_5MoeForConditionalGeneration"]
    with ThreadPoolExecutor(max_workers=4) as pool:
        records = list(pool.map(lambda item: _verify_file(root, item), expected))
    for item in records:
        path = root / item["path"]
        if item["lfs_sha256"] is None:
            item["sha256"] = sha256_file(path)
        else:
            item["sha256"] = item["lfs_sha256"]
        stat = path.stat()
        item["stat"] = dict(size=stat.st_size, mtime_ns=stat.st_mtime_ns, inode=stat.st_ino)
    text_cfg = config.get("text_config") if isinstance(config.get("text_config"), dict) else config
    num_hidden_layers = text_cfg.get("num_hidden_layers")
    payload = dict(model=MODEL_ID, revision=REVISION, ok=True, admission=False,
                   local_root=str(root), files=records, parameter_key_count=len(index["weight_map"]),
                   weight_shards=len(shards), num_hidden_layers=num_hidden_layers)
    write_json(output, payload)
    return payload


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--metadata", type=Path)
    args = parser.parse_args()
    args.output.parent.mkdir(parents=True, exist_ok=True)
    result = verify(args.checkpoint, args.output, args.metadata)
    print(json.dumps(dict(ok=result["ok"], files=len(result["files"]), output=str(args.output))))
