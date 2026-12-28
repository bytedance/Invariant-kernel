#!/usr/bin/env python3
# Copyright (c) 2026 ByteDance Ltd. and/or its affiliates
# SPDX-License-Identifier: MIT

"""Unified CLI for preparing RL model checkpoints and VeRL-format datasets.

Supports two primary asset subcommands (plus ``list``):

- ``model``: downloads official Hugging Face checkpoints via
  ``huggingface_hub.snapshot_download`` (or stages/verifies from an existing
  local/NAS mirror via ``--local-source``), with resume support, optional
  revision pinning, and full SHA-256 / git-blob SHA-1 integrity verification.
- ``dataset``: downloads and converts RL & offline-evaluation datasets
  (``geo3k``, ``dapo17k``, ``deepmath65``, ``mmr1_rl``, ``aime24``, ``aime25``,
  ``math500``) into canonical VeRL parquet format with SHA-256 receipts and
  ``pyarrow`` + ``datasets`` schema validation.

Pure CPU + network utility; never touches GPUs.
"""

from __future__ import annotations

import argparse
import collections
from concurrent.futures import ThreadPoolExecutor, as_completed
from dataclasses import dataclass, field
from datetime import datetime, timezone
import hashlib
import importlib.util
import io
import json
import math
import os
from pathlib import Path
import random
import shutil
import sys
import time
from typing import Any, Callable, Sequence
import urllib.error
import urllib.request


DEFAULT_MODELS_ROOT = Path("./models")
DEFAULT_DATASETS_ROOT = Path("./data")
HASH_CHUNK_BYTES = 8 << 20  # 8 MiB
COPY_CHUNK_BYTES = 8 << 20
MODEL_MANIFEST_FILENAME = ".asset_manifest.json"
DATASET_MANIFEST_FILENAME = "manifest.json"

_VERL_TEXT_COLUMNS: tuple[str, ...] = ("data_source", "prompt", "ability", "reward_model", "extra_info")
_VERL_MM_COLUMNS: tuple[str, ...] = ("images", *_VERL_TEXT_COLUMNS)


if importlib.util.find_spec("invariant_kernel") is None:
    _src_root = str(Path(__file__).resolve().parents[1] / "src")
    if _src_root not in sys.path:
        sys.path.insert(0, _src_root)

from invariant_kernel.models.gemma4_26b_a4b.checkpoint import CHECKPOINT_FILE_SHA256


# =============================================================================
# Model Presets & Constants
# =============================================================================

GEMMA4_26B_A4B_IT_FILE_SHA256: dict[str, str] = dict(CHECKPOINT_FILE_SHA256)


@dataclass(frozen=True)
class ModelPreset:
    name: str
    repo_id: str
    default_dir_name: str
    default_revision: str
    description: str
    expected_model_type: str | None = None
    expected_architectures: tuple[str, ...] = ()
    expected_weight_shards: int | None = None
    expected_total_weight_bytes: int | None = None
    expected_file_sha256: dict[str, str] = field(default_factory=dict)


MODEL_PRESETS: dict[str, ModelPreset] = {
    "qwen35": ModelPreset(
        name="qwen35",
        repo_id="Qwen/Qwen3.5-35B-A3B",
        default_dir_name="Qwen3.5-35B-A3B",
        default_revision="59d61f3ce65a6d9863b86d2e96597125219dc754",
        description="Official Qwen3.5-35B-A3B multimodal MoE checkpoint (14 shards, 71.9 GB).",
        expected_model_type="qwen3_5_moe",
        expected_architectures=("Qwen3_5MoeForConditionalGeneration",),
        expected_weight_shards=14,
        expected_total_weight_bytes=71_903_655_008,
        expected_file_sha256={
            "config.json": "5e4d7f74fec2f360eb9cfbfcd6ec0c4c76e684d3a11caaed259d9fd9bfbc7944",
            "model.safetensors.index.json": "d8d0b7ca4e61ae107e3e87a3ff21136b3ac7c789e64bb24267227ca804e04205",
        },
    ),
    "gemma4": ModelPreset(
        name="gemma4",
        repo_id="google/gemma-4-26B-A4B-it",
        default_dir_name="gemma-4-26B-A4B-it",
        default_revision="4d7ae4984b7db7de8f8457170b3f1a419ee76d52",
        description="Official Gemma 4 26B-A4B-it multimodal MoE checkpoint (2 shards).",
        expected_model_type="gemma4",
        expected_architectures=("Gemma4ForConditionalGeneration",),
        expected_weight_shards=2,
        expected_file_sha256=dict(GEMMA4_26B_A4B_IT_FILE_SHA256),
    ),
    "qwen38": ModelPreset(
        name="qwen38",
        repo_id="Qwen/Qwen3.8-Flash-Next",
        default_dir_name="Qwen3.8-Flash-Next",
        default_revision="de4b8e4d43b917e7706784d8bb445c9af86a3540",
        description="Official Qwen3.8-Flash-Next multimodal MoE checkpoint (131 shards, 360.0 GB).",
        expected_model_type="qwen4_exp",
        expected_architectures=("Qwen4ExpForConditionalGeneration",),
        expected_weight_shards=131,
    ),
    "qwen4_35b": ModelPreset(
        name="qwen4_35b",
        repo_id="Qwen/Qwen4-35B-A3B",
        default_dir_name="Qwen4-35B-A3B",
        default_revision="849378c8db0d4537b7c6731738147378729d8920",
        description="Official Qwen4-35B-A3B multimodal MoE + QSA + GR + PLE checkpoint (33 shards, 113.6 GB).",
        expected_model_type="qwen4_moe",
        expected_architectures=("Qwen4MoeForConditionalGeneration",),
        expected_weight_shards=33,
        expected_total_weight_bytes=113_646_523_896,
        expected_file_sha256={
            "config.json": "14f1a7430d1af641c545ad54bff3c0541994dc5a8061cd58245ff6f484a0b1ba",
            "model.safetensors.index.json": "0e83dee470bca51ebfd44394ac57cd7136e3ce497660af7c47c171348242e947",
        },
    ),
    "glm5": ModelPreset(
        name="glm5",
        repo_id="zai-org/GLM-5.3-BF16",
        default_dir_name="GLM-5.3-BF16",
        default_revision="abf42e6c0e53bc29a875511301e7b7fcd220315b",
        description="Official GLM-5.3 BF16 MoE + MLA/DSA IndexShare checkpoint (282 shards, 1506.7 GB).",
        expected_model_type="glm_moe_dsa",
        expected_architectures=("GlmMoeDsaForCausalLM",),
        expected_weight_shards=282,
        expected_total_weight_bytes=1_506_659_919_872,
        expected_file_sha256={
            "config.json": "ca8f2f47b07919a514c0ca223dc2ea2bc7445afaa5ac76c013a3784e096426ca",
            "model.safetensors.index.json": "5fd47a926aefce0f2c917f42523e5e0f3c87e23e389e767c3681536a62f5cf5e",
        },
    ),
    "inkling2": ModelPreset(
        name="inkling2",
        repo_id="thinkingmachines/Inkling-2-Small-MXFP8",
        default_dir_name="Inkling-2-Small-MXFP8",
        default_revision="main",
        description="Official Inkling-2-Small MXFP8 594B-A19B MoE + Hybrid SWA/Full + ViT checkpoint.",
        expected_model_type="inkling2",
        expected_architectures=("Inkling2ForConditionalGeneration",),
    ),
    "deepseek_v41": ModelPreset(
        name="deepseek_v41",
        repo_id="deepseek-ai/DeepSeek-V4.1-Flash-1214",
        default_dir_name="DeepSeek-V4.1-Flash-1214",
        default_revision="1589ebaad349c28fa53ee02584ff0b48c1728522",
        description="Official DeepSeek-V4.1-Flash 749B MoE + CSA2 Sparse MQA + Engram + ViT checkpoint (48 shards, 475.3 GiB).",
        expected_model_type="deepseek_v41",
        expected_architectures=("DeepseekV41ForCausalLM",),
        expected_weight_shards=48,
        expected_total_weight_bytes=510_286_023_000,
        expected_file_sha256={
            "config.json": "8be45ce0476004a3f529fd896115a4a2e800a129ad2d3ec05b16050f52e21879",
            "model.safetensors.index.json": "defec104573adef334cdd62afa003f4b939dbfdd5b027c1b429b040a6972e05e",
        },
    ),
}


# =============================================================================
# Dataset Constants
# =============================================================================

GEO3K_REPO_ID = "hiyouga/geometry3k"
GEO3K_DEFAULT_REVISION = "fd21e533e1e50d0662a2bf7b223e60511bd5f8b7"
GEO3K_VERL_DEFAULT_INSTRUCTION = (
    r"You FIRST think about the reasoning process as an internal monologue and then "
    r"provide the final answer. The reasoning process MUST BE enclosed within "
    r"<think> </think> tags. The final answer MUST BE put in \boxed{}."
)
GEO3K_CONCISE_BOXED_INSTRUCTION = r"Answer concisely. Put the final answer in \boxed{}."
GEO3K_PROMPT_STYLES: dict[str, str] = {
    "verl-default": GEO3K_VERL_DEFAULT_INSTRUCTION,
    "concise-boxed": GEO3K_CONCISE_BOXED_INSTRUCTION,
}

# Exact pinned mirrors matching experiments/default_fsdp/dapo_prepare.py.
DAPO_REAL_REPO = "DeepExperience/REAL"
DAPO_REAL_REVISION = "d5fe82c87dcc04cf0e7968a5b748924472335c5e"
DAPO_REAL_PATH = "datasets/dapo17k/data/dapo-math-17k.parquet"
DAPO_REAL_URL = f"https://raw.githubusercontent.com/{DAPO_REAL_REPO}/{DAPO_REAL_REVISION}/{DAPO_REAL_PATH}"
DAPO_REAL_SHA256 = "62d2f34c7ee12b137eb9336ad3a2cd5ec5b0ed2e7e84916b9987eafa13a65669"

DAPO_SPPO_REPO = "sustech-nlp/SPPO"
DAPO_SPPO_REVISION = "55e8a7236dabbd7c421ab987eebeb1a067b4c436"
DAPO_SPPO_PATH = "data/dapo-math-17k_dedup.parquet"
DAPO_SPPO_URL = f"https://raw.githubusercontent.com/{DAPO_SPPO_REPO}/{DAPO_SPPO_REVISION}/{DAPO_SPPO_PATH}"
DAPO_SPPO_SHA256 = "2acfe7866e693beaf18369c05c5e414d3b099ebb6fe04ed01a70043cc19581e0"
DAPO_REAL_SUFFIX = "\n\nLet's think step by step and output the final answer within \\boxed{}."
DAPO_SPPO_SUFFIX = "Please output the final answer within \\boxed{}."
DAPO_EXPECTED_RAW_ROWS = 17_398
DAPO_EXPECTED_CONFLICTS = 5

DEEPMATH_REPO_ID = "zwhe99/DeepMath-103K"
DEEPMATH_DEFAULT_REVISION = "5cf055d1fe3d7a2eb19719ac020211469736ae44"
DEEPMATH_DIFFICULTY_LO = 6.5
DEEPMATH_DIFFICULTY_HI = 8.0
DEEPMATH_MAX_ANSWER_CHARS = 50
DEEPMATH_MAX_QUESTION_CHARS = 2000
DEEPMATH_PROMPT_SUFFIX = "\n\nLet's think step by step and output the final answer within \\boxed{}."
DEFAULT_DATASET_SEED = 0
DEEPMATH_DEFAULT_VAL_SIZE = 512
DEEPMATH_DEFAULT_SEED = DEFAULT_DATASET_SEED

MMR1_RL_REPO_ID = "MMR1/MMR1-RL"
MMR1_RL_DEFAULT_REVISION = "b9712c8ed8e49895e984e18fa2acfa861d24a256"
MMR1_RL_PROMPT_SUFFIX = "\n\nLet's think step by step and output the final answer within \\boxed{}."
MMR1_RL_DEFAULT_MAX_PIXELS = 1_572_864  # 1536 * 32 * 32; <= 1536 Qwen3.5 visual tokens
MMR1_RL_IMAGE_FACTOR = 32
MMR1_RL_DEFAULT_SEED = DEFAULT_DATASET_SEED
MMR1_RL_INPUT_CHECK_ROWS = 64
MMR1_RL_DEFAULT_FILTER_POLICY = "rule-gradable"
MMR1_RL_FILTER_POLICIES: tuple[str, ...] = ("rule-gradable", "all")
MMR1_RL_DEFAULT_MAX_TRAIN_ROWS = 2560  # 40 steps/epoch @ bsz=64 -> 2.5 epochs in 100 steps; 0 disables

MATH_EVAL_PROMPT_SUFFIX = "\n\nLet's think step by step and output the final answer within \\boxed{}."
AIME24_REPO_ID = "HuggingFaceH4/aime_2024"
AIME24_DEFAULT_REVISION = "2fe88a2f1091d5048c0f36abc874fb997b3dd99a"
AIME25_REPO_ID = "math-ai/aime25"
AIME25_DEFAULT_REVISION = "563bb8404243c5f09de6ec262f2db674fe5bce9b"
MATH500_REPO_ID = "HuggingFaceH4/MATH-500"
MATH500_DEFAULT_REVISION = "6e4ed1a2a79af7d8630a6b768ec859cb5af4d3be"


@dataclass(frozen=True)
class DatasetPreset:
    name: str
    source: str
    default_revision: str
    description: str


@dataclass(frozen=True)
class DatasetAssetSpec:
    """Declarative specification driving verification, caching, download, and conversion for a dataset preset."""

    name: str
    display_name: str
    source: str
    default_revision: str
    description: str
    required_files: tuple[str, ...]
    required_columns: tuple[str, ...]
    builder: Callable[..., dict[str, Any]]
    repo_id: str | None = None
    allow_patterns: tuple[str, ...] = ()
    allow_file_local_source: bool = False
    expected_rows: int | None = None
    validate_opts: Callable[[dict[str, Any]], None] | None = None
    verify_existing: Callable[[dict[str, Any], Path, dict[str, Any], Callable[[str], None]], None] | None = None
    cache_matches: Callable[[dict[str, Any], dict[str, Any], str], bool] | None = None


# =============================================================================
# Common Utilities (hashing, atomic I/O, transfer diagnostics)
# =============================================================================


def utc_now_iso() -> str:
    return datetime.now(timezone.utc).isoformat()


def sha256_file(path: Path, chunk_bytes: int = HASH_CHUNK_BYTES) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(chunk_bytes), b""):
            digest.update(chunk)
    return digest.hexdigest()


def git_blob_sha1_file(path: Path, chunk_bytes: int = HASH_CHUNK_BYTES) -> str:
    size = path.stat().st_size
    digest = hashlib.sha1(usedforsecurity=False)
    digest.update(f"blob {size}\0".encode("ascii"))
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(chunk_bytes), b""):
            digest.update(chunk)
    return digest.hexdigest()


def write_json_atomic(path: Path, payload: dict[str, Any]) -> None:
    path = path.resolve()
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(payload, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    os.replace(tmp, path)


def configure_hf_transfer() -> str:
    """Enable fast Hugging Face transfers safely without breaking missing optional extras."""
    has_hf_transfer = importlib.util.find_spec("hf_transfer") is not None
    has_hf_xet = importlib.util.find_spec("hf_xet") is not None
    if has_hf_transfer:
        os.environ.setdefault("HF_HUB_ENABLE_HF_TRANSFER", "1")
        if os.environ.get("HF_HUB_ENABLE_HF_TRANSFER") not in {"0", "false", "False"}:
            return "hf_transfer"
    elif os.environ.get("HF_HUB_ENABLE_HF_TRANSFER") in {"1", "true", "True"}:
        os.environ["HF_HUB_ENABLE_HF_TRANSFER"] = "0"
    return "hf_xet" if has_hf_xet else "standard"


def format_hf_error(action: str, repo_id: str, exc: Exception, endpoint: str | None) -> str:
    """Produce actionable diagnostics for Hugging Face auth, mirror, or 429 failures."""
    effective_endpoint = endpoint or os.environ.get("HF_ENDPOINT") or "https://huggingface.co"
    status = getattr(getattr(exc, "response", None), "status_code", None)
    if status in (401, 403):
        hint = (
            "Authentication or gated-repo acceptance required: export HF_TOKEN=<token> "
            "(or pass --token) after accepting the model/dataset license on Hugging Face."
        )
    elif status == 429 or "429" in str(exc):
        hint = (
            "Hugging Face Hub rate-limited (HTTP 429) on unauthenticated requests: "
            "set HF_TOKEN, configure a mirror via HF_ENDPOINT / --endpoint, "
            "or stage from an existing verified mirror via --local-source."
        )
    else:
        hint = (
            "Check network/proxy connectivity, HF_ENDPOINT / --endpoint, or pass "
            "--local-source to stage from a local/NAS mirror."
        )
    return f"Failed to {action} '{repo_id}' from {effective_endpoint} ({type(exc).__name__}: {exc}). {hint}"


def download_url_with_resume(
    url: str,
    dest: Path,
    *,
    expected_sha256: str | None = None,
    retries: int = 4,
    timeout: float = 60.0,
    force: bool = False,
) -> Path:
    """Download a single URL to ``dest`` atomically with HTTP Range resume and SHA-256 check."""
    dest = dest.resolve()
    dest.parent.mkdir(parents=True, exist_ok=True)
    if dest.is_file() and not force:
        if expected_sha256 is None or sha256_file(dest) == expected_sha256:
            return dest
        dest.unlink()

    part = dest.with_suffix(dest.suffix + ".part")
    if force and part.exists():
        part.unlink()

    last_err: Exception | None = None
    for attempt in range(1, retries + 1):
        try:
            existing_bytes = part.stat().st_size if part.is_file() else 0
            headers = {"User-Agent": "invariant-kernel-prepare-assets/1.0"}
            if existing_bytes > 0:
                headers["Range"] = f"bytes={existing_bytes}-"
            req = urllib.request.Request(url, headers=headers)
            with urllib.request.urlopen(req, timeout=timeout) as resp:
                mode = "ab" if existing_bytes > 0 and getattr(resp, "status", 200) == 206 else "wb"
                with part.open(mode) as out_stream:
                    while chunk := resp.read(1 << 20):
                        out_stream.write(chunk)
            if expected_sha256 is not None:
                actual = sha256_file(part)
                if actual != expected_sha256:
                    part.unlink(missing_ok=True)
                    raise RuntimeError(
                        f"SHA-256 mismatch for {dest.name} from {url}: actual={actual} != expected={expected_sha256}"
                    )
            os.replace(part, dest)
            return dest
        except urllib.error.HTTPError as exc:
            if exc.code == 416 and part.is_file():
                if expected_sha256 is not None and sha256_file(part) == expected_sha256:
                    os.replace(part, dest)
                    return dest
                part.unlink(missing_ok=True)
            last_err = exc
        except (urllib.error.URLError, TimeoutError, OSError) as exc:
            last_err = exc
        if attempt < retries:
            time.sleep(min(2.0**attempt, 15.0))
    raise RuntimeError(f"Failed to download {url} after {retries} attempts: {last_err}") from last_err


def _copy_file_atomic_if_needed(
    src: Path,
    dst: Path,
    *,
    expected_size: int | None = None,
    expected_sha256: str | None = None,
    expected_blob_sha1: str | None = None,
    force: bool = False,
) -> tuple[str, bool]:
    """Copy ``src`` to ``dst`` atomically, skipping when ``dst`` already verifies cleanly."""
    dst.parent.mkdir(parents=True, exist_ok=True)
    if dst.is_file() and not force:
        if expected_size is None or dst.stat().st_size == expected_size:
            if expected_sha256 is not None and sha256_file(dst) == expected_sha256:
                return dst.name, False
            if expected_blob_sha1 is not None and git_blob_sha1_file(dst) == expected_blob_sha1:
                return dst.name, False
            if expected_sha256 is None and expected_blob_sha1 is None and dst.stat().st_size == src.stat().st_size:
                return dst.name, False

    tmp = dst.with_name(dst.name + ".part")
    with src.open("rb") as fin, tmp.open("wb") as fout:
        shutil.copyfileobj(fin, fout, length=COPY_CHUNK_BYTES)
    os.replace(tmp, dst)
    return dst.name, True


def _format_gib(num_bytes: int) -> str:
    for shift, unit in ((30, "GiB"), (20, "MiB"), (10, "KiB")):
        if num_bytes >= (1 << shift):
            return f"{num_bytes / (1 << shift):.2f} {unit}"
    return f"{num_bytes} B"


# =============================================================================
# Model Preparation & Verification
# =============================================================================


def _sibling_metadata(item: Any) -> dict[str, Any]:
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


def _verify_single_hub_file(root: Path, item: dict[str, Any]) -> dict[str, Any]:
    path = root / item["path"]
    if not path.is_file():
        raise RuntimeError(f"Model file is missing: {path}")
    size = path.stat().st_size
    if item["size"] is not None and size != item["size"]:
        raise RuntimeError(f"Size mismatch for {item['path']}: actual={size} != expected={item['size']}")
    file_sha256 = sha256_file(path)
    if item["lfs_sha256"] is not None:
        kind, expected, actual = "sha256", str(item["lfs_sha256"]), file_sha256
    elif item["blob_id"] is not None:
        kind, expected, actual = "git_blob_sha1", str(item["blob_id"]), git_blob_sha1_file(path)
    else:
        kind, expected, actual = "sha256_recorded", file_sha256, file_sha256
    if actual != expected:
        raise RuntimeError(f"Digest mismatch ({kind}) for {item['path']}: actual={actual} != expected={expected}")
    return {
        "path": item["path"],
        "size": size,
        "sha256": file_sha256,
        "content_identity_kind": kind,
        "content_identity": actual,
    }


def _verify_model_structure(
    output_dir: Path,
    preset: ModelPreset | None,
    resolved_revision: str | None,
) -> dict[str, Any]:
    """Verify config.json, safetensors index completeness, and preset SHA-256 pins."""
    summary: dict[str, Any] = {}
    check_pinned = preset is not None and (resolved_revision is None or resolved_revision == preset.default_revision)

    config_path = output_dir / "config.json"
    if config_path.is_file():
        config = json.loads(config_path.read_text(encoding="utf-8"))
        summary["model_type"] = config.get("model_type")
        summary["architectures"] = config.get("architectures")
        if check_pinned and preset is not None:
            if preset.expected_model_type and config.get("model_type") != preset.expected_model_type:
                raise RuntimeError(
                    f"config.json model_type mismatch: {config.get('model_type')!r} != {preset.expected_model_type!r}"
                )
            if preset.expected_architectures and list(config.get("architectures") or []) != list(preset.expected_architectures):
                raise RuntimeError(
                    f"config.json architectures mismatch: {config.get('architectures')!r} != {list(preset.expected_architectures)!r}"
                )

    index_path = output_dir / "model.safetensors.index.json"
    if index_path.is_file():
        index = json.loads(index_path.read_text(encoding="utf-8"))
        weight_map = index.get("weight_map") or {}
        shards = sorted(set(weight_map.values()))
        missing_shards = [s for s in shards if not (output_dir / s).is_file()]
        if missing_shards:
            raise RuntimeError(f"model.safetensors.index.json references missing shard(s): {missing_shards}")
        summary["weight_shards"] = len(shards)
        summary["parameter_key_count"] = len(weight_map)
        total_weight_bytes = (index.get("metadata") or {}).get("total_size")
        if total_weight_bytes is not None:
            summary["index_total_size"] = int(total_weight_bytes)
        if check_pinned and preset is not None:
            if preset.expected_weight_shards is not None and len(shards) != preset.expected_weight_shards:
                raise RuntimeError(f"Weight shard count mismatch: {len(shards)} != {preset.expected_weight_shards}")
            if (
                preset.expected_total_weight_bytes is not None
                and total_weight_bytes is not None
                and int(total_weight_bytes) != preset.expected_total_weight_bytes
            ):
                raise RuntimeError(f"Index total_size mismatch: {total_weight_bytes} != {preset.expected_total_weight_bytes}")
    else:
        summary["weight_shards"] = len(sorted(p.name for p in output_dir.glob("*.safetensors")))

    if check_pinned and preset is not None and preset.expected_file_sha256:
        for rel_name, wanted_sha in preset.expected_file_sha256.items():
            fpath = output_dir / rel_name
            if not fpath.is_file():
                raise RuntimeError(f"Pinned checkpoint file is missing: {fpath}")
            actual_sha = sha256_file(fpath)
            if actual_sha != wanted_sha:
                raise RuntimeError(f"Pinned SHA-256 mismatch for {rel_name}: actual={actual_sha} != expected={wanted_sha}")
    return summary


def resolve_model_spec(
    preset_name: str | None,
    repo_id: str | None,
    name: str | None,
    root_dir: Path,
    output_dir: Path | None,
    revision: str | None,
) -> tuple[ModelPreset | None, str, str | None, Path]:
    if preset_name is None and not repo_id:
        raise ValueError(
            "Provide either a model preset (e.g. 'qwen35', 'gemma4', 'qwen38', 'qwen4_35b', 'glm5', 'inkling2', 'deepseek_v41') or --repo-id."
        )
    preset = MODEL_PRESETS[preset_name] if preset_name is not None else None
    resolved_repo_id = repo_id or (preset.repo_id if preset is not None else "")
    if preset is not None and repo_id is not None and repo_id != preset.repo_id:
        preset = None
    resolved_revision = revision if revision is not None else (preset.default_revision if preset is not None else None)
    dir_name = name or (preset.default_dir_name if preset is not None else resolved_repo_id.rstrip("/").split("/")[-1])
    resolved_output = (output_dir if output_dir is not None else root_dir / dir_name).resolve()
    return preset, resolved_repo_id, resolved_revision, resolved_output


def prepare_model(
    *,
    preset_name: str | None = None,
    repo_id: str | None = None,
    name: str | None = None,
    root_dir: Path = DEFAULT_MODELS_ROOT,
    output_dir: Path | None = None,
    revision: str | None = None,
    local_source: Path | None = None,
    symlink: bool = False,
    endpoint: str | None = None,
    token: str | None = None,
    max_workers: int = 8,
    hash_workers: int = 8,
    allow_patterns: Sequence[str] | None = None,
    ignore_patterns: Sequence[str] | None = None,
    skip_verify: bool = False,
    verify_only: bool = False,
    offline: bool = False,
    manifest_path: Path | None = None,
    force: bool = False,
    log: Callable[[str], None] = print,
) -> dict[str, Any]:
    """Download/stage a Hugging Face model checkpoint and verify its integrity."""
    preset, resolved_repo_id, resolved_revision, resolved_output = resolve_model_spec(
        preset_name, repo_id, name, root_dir, output_dir, revision
    )
    resolved_manifest = manifest_path.resolve() if manifest_path is not None else resolved_output / MODEL_MANIFEST_FILENAME
    transfer_backend = configure_hf_transfer()
    effective_endpoint = endpoint or os.environ.get("HF_ENDPOINT") or None
    effective_token = token or os.environ.get("HF_TOKEN") or None

    hub_siblings: list[dict[str, Any]] | None = None
    resolved_hub_sha: str | None = resolved_revision

    def _fetch_hub_metadata() -> tuple[str | None, list[dict[str, Any]]]:
        from huggingface_hub import HfApi

        api = HfApi(**({"endpoint": effective_endpoint} if effective_endpoint else {}))
        try:
            info = api.model_info(resolved_repo_id, revision=resolved_revision, files_metadata=True, token=effective_token)
        except Exception as exc:
            raise RuntimeError(format_hf_error("query metadata for model", resolved_repo_id, exc, effective_endpoint)) from exc
        siblings = sorted((_sibling_metadata(item) for item in (info.siblings or ())), key=lambda x: x["path"])
        return getattr(info, "sha", resolved_revision), siblings

    source_mode = "verify_only"
    if symlink and local_source is None:
        raise ValueError("--symlink requires --local-source")
    if not verify_only:
        resolved_output.mkdir(parents=True, exist_ok=True)
        if local_source is not None:
            source_mode = "local_source_symlink" if symlink else "local_source"
            src_root = local_source.resolve()
            if not src_root.is_dir():
                raise RuntimeError(f"--local-source directory does not exist: {src_root}")
            if not offline and not symlink:
                resolved_hub_sha, hub_siblings = _fetch_hub_metadata()
                files_to_stage = [item for item in hub_siblings if item["path"] != ".gitattributes"]
            else:
                allowed_suffixes = (".safetensors", ".json", ".jinja", ".txt", ".model", ".md", ".py")
                files_to_stage = [
                    {"path": p.name, "size": p.stat().st_size, "blob_id": None, "lfs_sha256": None}
                    for p in sorted(src_root.iterdir())
                    if p.is_file() and (p.suffix in allowed_suffixes or p.name == "LICENSE")
                ]
            if symlink:
                log(f"[model] Symlinking {len(files_to_stage)} official file(s) from {src_root} -> {resolved_output}")
                linked = skipped = 0
                for item in files_to_stage:
                    src_file = src_root / item["path"]
                    if not src_file.is_file():
                        raise RuntimeError(f"Expected official file missing in --local-source: {src_file}")
                    dst_file = resolved_output / item["path"]
                    dst_file.parent.mkdir(parents=True, exist_ok=True)
                    if dst_file.is_symlink() and not force:
                        try:
                            if dst_file.resolve() == src_file.resolve():
                                skipped += 1
                                continue
                        except OSError:
                            pass
                    tmp_link = dst_file.with_name(f".{dst_file.name}.tmp_link.{os.getpid()}")
                    if tmp_link.exists() or tmp_link.is_symlink():
                        tmp_link.unlink()
                    os.symlink(str(src_file), str(tmp_link))
                    os.replace(tmp_link, dst_file)
                    linked += 1
                log(f"[model] Symlink staging complete: linked={linked}, skipped={skipped}")
            else:
                log(f"[model] Staging {len(files_to_stage)} official file(s) from {src_root} -> {resolved_output} (workers={max_workers})")
                copied = skipped = 0
                with ThreadPoolExecutor(max_workers=max_workers) as pool:
                    futures = {}
                    for item in files_to_stage:
                        src_file = src_root / item["path"]
                        if not src_file.is_file():
                            raise RuntimeError(f"Expected official file missing in --local-source: {src_file}")
                        fut = pool.submit(
                            _copy_file_atomic_if_needed,
                            src_file,
                            resolved_output / item["path"],
                            expected_size=item["size"],
                            expected_sha256=item["lfs_sha256"],
                            expected_blob_sha1=item["blob_id"],
                            force=force,
                        )
                        futures[fut] = item["path"]
                    for idx, fut in enumerate(as_completed(futures), start=1):
                        _, did_copy = fut.result()
                        copied += int(did_copy)
                        skipped += int(not did_copy)
                        log(f"[model] [{idx}/{len(files_to_stage)}] {'copied' if did_copy else 'verified-skip'} {futures[fut]}")
                log(f"[model] Staging complete: copied={copied}, skipped={skipped}")
        else:
            source_mode = "hf_hub"
            from huggingface_hub import snapshot_download

            log(
                f"[model] Downloading {resolved_repo_id} (revision={resolved_revision or 'default'}, "
                f"transfer={transfer_backend}) -> {resolved_output}"
            )
            dl_kwargs: dict[str, Any] = {
                "repo_id": resolved_repo_id,
                "revision": resolved_revision,
                "local_dir": str(resolved_output),
                "max_workers": max_workers,
                "force_download": force,
                "local_files_only": offline,
            }
            if effective_endpoint:
                dl_kwargs["endpoint"] = effective_endpoint
            if effective_token:
                dl_kwargs["token"] = effective_token
            if allow_patterns:
                dl_kwargs["allow_patterns"] = list(allow_patterns)
            if ignore_patterns:
                dl_kwargs["ignore_patterns"] = list(ignore_patterns)
            try:
                snapshot_download(**dl_kwargs)
            except Exception as exc:
                raise RuntimeError(format_hf_error("download model", resolved_repo_id, exc, effective_endpoint)) from exc
    elif not resolved_output.is_dir():
        raise RuntimeError(f"Model directory does not exist for --verify-only: {resolved_output}")

    verified_files: list[dict[str, Any]] = []
    verified_against_hub = False
    structure_summary: dict[str, Any] = {}

    if not skip_verify:
        structure_summary = _verify_model_structure(resolved_output, preset, resolved_hub_sha)
        if symlink or (offline and local_source is not None):
            # Structure verification already validated pinned config/index SHA-256s,
            # shard count, index total_size, and shard presence, and local_source copy
            # already verified exact per-file byte sizes. Avoid re-hashing multi-TB
            # weight shards in offline local-mirror staging; hash metadata files only.
            local_files = sorted(
                p
                for p in resolved_output.rglob("*")
                if p.is_file() and p.name != MODEL_MANIFEST_FILENAME and not p.name.endswith(".part") and ".cache" not in p.parts
            )
            size_kind = "symlink_size" if symlink else "local_size"
            for p in local_files:
                sz = p.stat().st_size
                rec: dict[str, Any] = {
                    "path": p.relative_to(resolved_output).as_posix(),
                    "size": sz,
                    "symlink_target": str(p.resolve()) if p.is_symlink() else None,
                }
                if not p.name.endswith(".safetensors") and sz <= 16 * 1024 * 1024:
                    digest = sha256_file(p)
                    rec["sha256"] = digest
                    rec["content_identity_kind"] = "sha256_local"
                    rec["content_identity"] = digest
                else:
                    rec["content_identity_kind"] = size_kind
                    rec["content_identity"] = str(sz)
                verified_files.append(rec)
            verified_files.sort(key=lambda item: item["path"])
        elif not offline:
            if hub_siblings is None:
                resolved_hub_sha, hub_siblings = _fetch_hub_metadata()
            targets = [
                item
                for item in hub_siblings
                if (
                    (resolved_output / item["path"]).is_file()
                    or item["path"].endswith((".safetensors", ".json", ".jinja", ".py"))
                    or item["path"] in {"merges.txt", "tokenizer.model", "tiktoken.model"}
                )
                and (not item["path"].startswith(".") or (resolved_output / item["path"]).is_file())
            ]
            log(f"[model] Verifying {len(targets)} file(s) against Hugging Face Hub digests...")
            with ThreadPoolExecutor(max_workers=hash_workers) as pool:
                futures = {pool.submit(_verify_single_hub_file, resolved_output, item): item["path"] for item in targets}
                for idx, fut in enumerate(as_completed(futures), start=1):
                    record = fut.result()
                    verified_files.append(record)
                    log(f"[model] verified [{idx}/{len(targets)}] {record['path']}")
            verified_files.sort(key=lambda item: item["path"])
            verified_against_hub = True
        else:
            local_files = sorted(
                p
                for p in resolved_output.rglob("*")
                if p.is_file() and p.name != MODEL_MANIFEST_FILENAME and not p.name.endswith(".part") and ".cache" not in p.parts
            )
            with ThreadPoolExecutor(max_workers=hash_workers) as pool:
                futures = {pool.submit(sha256_file, p): p for p in local_files}
                for fut in as_completed(futures):
                    p = futures[fut]
                    digest = fut.result()
                    verified_files.append(
                        {
                            "path": p.relative_to(resolved_output).as_posix(),
                            "size": p.stat().st_size,
                            "sha256": digest,
                            "content_identity_kind": "sha256_local",
                            "content_identity": digest,
                        }
                    )
            verified_files.sort(key=lambda item: item["path"])

    total_bytes = sum(int(item["size"]) for item in verified_files) if verified_files else sum(
        p.stat().st_size
        for p in resolved_output.rglob("*")
        if p.is_file() and p.name != MODEL_MANIFEST_FILENAME and ".cache" not in p.parts
    )
    payload: dict[str, Any] = {
        "schema_version": 1,
        "kind": "model_asset_manifest",
        "preset": preset.name if preset is not None else None,
        "repo_id": resolved_repo_id,
        "revision": resolved_hub_sha,
        "source_mode": source_mode,
        "local_source": str(local_source.resolve()) if local_source is not None else None,
        "local_dir": str(resolved_output),
        "transfer_backend": transfer_backend,
        "verified": not skip_verify,
        "verified_against_hub": verified_against_hub,
        "total_bytes": total_bytes,
        "total_size_human": _format_gib(total_bytes),
        "file_count": len(verified_files),
        "structure": structure_summary,
        "files": verified_files,
        "created_at": utc_now_iso(),
    }
    write_json_atomic(resolved_manifest, payload)
    log(
        f"[model] Ready: {resolved_output} ({_format_gib(total_bytes)}, "
        f"{len(verified_files)} verified files, manifest={resolved_manifest})"
    )
    return payload


# =============================================================================
# Shared Dataset Helpers (verification, HF download, atomic parquet, manifests)
# =============================================================================


def _verify_parquet_readable(
    path: Path,
    *,
    required_columns: Sequence[str],
    check_datasets_load: bool = True,
) -> dict[str, Any]:
    """Validate that a parquet file is readable by both ``pyarrow`` and ``datasets``."""
    import pyarrow.parquet as pq

    if not path.is_file():
        raise RuntimeError(f"Expected parquet file is missing: {path}")
    table = pq.read_table(path)
    missing = [c for c in required_columns if c not in set(table.column_names)]
    if missing:
        raise RuntimeError(f"{path.name} is missing required column(s): {missing}")
    if check_datasets_load:
        from datasets import load_dataset

        ds_rows = len(load_dataset("parquet", data_files=str(path), split="train"))
        if ds_rows != table.num_rows:
            raise RuntimeError(f"datasets row count mismatch for {path.name}: {ds_rows} != {table.num_rows}")
    return {
        "path": str(path.resolve()),
        "rows": int(table.num_rows),
        "size": int(path.stat().st_size),
        "sha256": sha256_file(path),
        "columns": list(table.column_names),
        "datasets_verified": bool(check_datasets_load),
    }


def _verify_existing_dataset_manifest(
    output_dir: Path,
    expected_preset: str,
    required_files: Sequence[str],
    required_columns: Sequence[str],
) -> dict[str, Any] | None:
    manifest_path = output_dir / DATASET_MANIFEST_FILENAME
    if not manifest_path.is_file():
        return None
    try:
        manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        return None
    if manifest.get("preset") != expected_preset:
        return None
    recorded_files = manifest.get("files") or {}
    verified: dict[str, dict[str, Any]] = {}
    for fname in required_files:
        fpath = output_dir / fname
        if not fpath.is_file():
            return None
        info = _verify_parquet_readable(fpath, required_columns=required_columns)
        recorded = recorded_files.get(fname)
        recorded_sha = recorded.get("sha256") if isinstance(recorded, dict) else recorded
        if recorded_sha and recorded_sha != info["sha256"]:
            raise RuntimeError(f"Existing {fpath} SHA-256 mismatch vs manifest: {info['sha256']} != {recorded_sha}")
        verified[fname] = info
    return {**manifest, "verified_files": verified, "status": "verified"}


def _resolve_hf_dataset_root(
    spec: DatasetAssetSpec,
    *,
    resolved_revision: str,
    local_source: Path | None,
    endpoint: str | None,
    token: str | None,
    max_workers: int,
    log: Callable[[str], None],
) -> Path:
    """Resolve raw dataset files from ``--local-source`` or ``huggingface_hub.snapshot_download``."""
    if local_source is not None:
        raw_root = local_source.resolve()
        ok = raw_root.exists() if spec.allow_file_local_source else raw_root.is_dir()
        if not ok:
            kind = "path" if spec.allow_file_local_source else "directory"
            raise RuntimeError(f"--local-source {kind} does not exist: {raw_root}")
        return raw_root

    assert spec.repo_id is not None
    from huggingface_hub import snapshot_download

    configure_hf_transfer()
    log(f"[dataset:{spec.name}] Downloading raw files from {spec.repo_id} (revision={resolved_revision})")
    dl_kwargs: dict[str, Any] = {
        "repo_id": spec.repo_id,
        "repo_type": "dataset",
        "revision": resolved_revision,
        "allow_patterns": list(spec.allow_patterns),
        "max_workers": max_workers,
    }
    if endpoint:
        dl_kwargs["endpoint"] = endpoint
    if token:
        dl_kwargs["token"] = token
    try:
        return Path(snapshot_download(**dl_kwargs))
    except Exception as exc:
        raise RuntimeError(format_hf_error("download dataset", spec.repo_id, exc, endpoint)) from exc


def _discover_parquet_shards(raw_root: Path, *, patterns: Sequence[str] = ("*.parquet",)) -> list[Path]:
    for pat in patterns:
        for base in (raw_root / "data", raw_root):
            if base.is_dir():
                found = sorted(base.glob(pat))
                if found:
                    return found
    return []


def _append_prompt_suffix(text: str, suffix: str) -> str:
    trimmed = text.rstrip()
    if trimmed.endswith(suffix) or trimmed.endswith(suffix.strip()):
        return trimmed
    return f"{trimmed}{suffix}"


def _write_pylist_parquet_atomic(
    rows: list[dict[str, Any]],
    dst_parquet: Path,
    *,
    required_columns: Sequence[str],
) -> dict[str, Any]:
    import pyarrow as pa
    import pyarrow.parquet as pq

    dst_parquet.parent.mkdir(parents=True, exist_ok=True)
    tmp = dst_parquet.with_suffix(".parquet.tmp")
    pq.write_table(pa.Table.from_pylist(rows), tmp)
    os.replace(tmp, dst_parquet)
    return _verify_parquet_readable(dst_parquet, required_columns=required_columns)


def _write_verl_multimodal_parquet(
    dst_parquet: Path,
    *,
    images: list[list[dict[str, Any]]],
    data_source: str,
    prompts: list[list[dict[str, str]]],
    reward_models: list[dict[str, str]],
    extra_infos: list[dict[str, Any]],
    ability: str = "math",
) -> dict[str, Any]:
    """Atomically write a VeRL multimodal parquet with canonical HF Image Features."""
    from datasets import Dataset, Features, Image, Sequence as HfSequence, Value
    import pyarrow as pa

    n = len(prompts)
    out_table = pa.table(
        {
            "images": pa.array(images, type=pa.list_(pa.struct([("bytes", pa.binary()), ("path", pa.string())]))),
            "data_source": pa.array([data_source] * n, type=pa.string()),
            "prompt": pa.array(prompts, type=pa.list_(pa.struct([("content", pa.string()), ("role", pa.string())]))),
            "ability": pa.array([ability] * n, type=pa.string()),
            "reward_model": pa.array(reward_models, type=pa.struct([("ground_truth", pa.string()), ("style", pa.string())])),
            "extra_info": pa.array(
                extra_infos,
                type=pa.struct([("answer", pa.string()), ("index", pa.int64()), ("question", pa.string()), ("split", pa.string())]),
            ),
        }
    )
    features = Features(
        {
            "images": HfSequence(Image()),
            "data_source": Value("string"),
            "prompt": [{"content": Value("string"), "role": Value("string")}],
            "ability": Value("string"),
            "reward_model": {"ground_truth": Value("string"), "style": Value("string")},
            "extra_info": {"answer": Value("string"), "index": Value("int64"), "question": Value("string"), "split": Value("string")},
        }
    )
    ds = Dataset(out_table).cast(features)
    dst_parquet.parent.mkdir(parents=True, exist_ok=True)
    tmp = dst_parquet.with_suffix(".parquet.tmp")
    ds.to_parquet(str(tmp))
    os.replace(tmp, dst_parquet)
    return _verify_parquet_readable(dst_parquet, required_columns=_VERL_MM_COLUMNS)


def _finalize_dataset_manifest(
    spec: DatasetAssetSpec,
    output_dir: Path,
    *,
    source: dict[str, Any],
    rows: dict[str, int],
    files: dict[str, Any],
    extra: dict[str, Any],
    ready_msg: str,
    log: Callable[[str], None],
) -> dict[str, Any]:
    manifest = {
        "schema_version": 1,
        "kind": "dataset_asset_manifest",
        "preset": spec.name,
        "dataset": spec.display_name,
        "source": source,
        **extra,
        "rows": rows,
        "output_dir": str(output_dir.resolve()),
        "files": files,
        "created_at": utc_now_iso(),
    }
    write_json_atomic(output_dir / DATASET_MANIFEST_FILENAME, manifest)
    log(ready_msg)
    return manifest


# =============================================================================
# Dataset Asset Builders (5 builders backing all 7 declarative presets)
# =============================================================================


def _find_split_parquet(raw_root: Path, split_name: str) -> Path:
    for cand in (
        raw_root / "data" / f"{split_name}-00000-of-00001.parquet",
        raw_root / f"{split_name}-00000-of-00001.parquet",
        raw_root / "data" / f"{split_name}.parquet",
        raw_root / f"{split_name}.parquet",
    ):
        if cand.is_file():
            return cand
    globs = sorted(raw_root.rglob(f"{split_name}*.parquet"))
    if globs:
        return globs[0]
    raise RuntimeError(f"Could not find raw '{split_name}' parquet under {raw_root}")


def _build_geo3k_verl_parquet(src_parquet: Path, dst_parquet: Path, *, split_name: str, instruction: str) -> dict[str, Any]:
    """Convert one raw hiyouga/geometry3k parquet split into VeRL Geo3K format."""
    import pyarrow.parquet as pq

    raw_table = pq.read_table(src_parquet)
    for col in ("images", "problem", "answer"):
        if col not in raw_table.column_names:
            raise RuntimeError(f"Raw Geo3K parquet {src_parquet} missing column '{col}'")

    prompts, reward_models, extra_infos, normalized_images = [], [], [], []
    for idx, (problem, answer, row_imgs) in enumerate(
        zip(
            raw_table.column("problem").to_pylist(),
            raw_table.column("answer").to_pylist(),
            raw_table.column("images").to_pylist(),
            strict=True,
        )
    ):
        problem_str = str(problem)
        if "<image>" not in problem_str:
            problem_str = f"<image>{problem_str}"
        answer_str = str(answer)
        imgs = list(row_imgs or [])
        if not imgs:
            raise RuntimeError(f"Geo3K {split_name} row {idx} has no images")
        norm_row_imgs = []
        for img in imgs:
            if not isinstance(img, dict):
                raise TypeError(f"Unsupported raw Geo3K image record at row {idx}: {type(img)}")
            norm_row_imgs.append({"bytes": img.get("bytes"), "path": img.get("path")})
        normalized_images.append(norm_row_imgs)
        prompts.append([{"role": "user", "content": f"{problem_str} {instruction}"}])
        reward_models.append({"style": "rule", "ground_truth": answer_str})
        extra_infos.append({"split": split_name, "index": idx, "answer": answer_str, "question": problem_str})

    return _write_verl_multimodal_parquet(
        dst_parquet,
        images=normalized_images,
        data_source=GEO3K_REPO_ID,
        prompts=prompts,
        reward_models=reward_models,
        extra_infos=extra_infos,
        ability="math",
    )


def _build_geo3k_asset(
    spec: DatasetAssetSpec,
    *,
    output_dir: Path,
    resolved_revision: str,
    local_source: Path | None,
    endpoint: str | None,
    token: str | None,
    max_workers: int,
    force: bool,
    log: Callable[[str], None],
    opts: dict[str, Any],
) -> dict[str, Any]:
    del force
    prompt_style = opts["prompt_style"]
    instruction = GEO3K_PROMPT_STYLES[prompt_style]
    raw_root = _resolve_hf_dataset_root(
        spec, resolved_revision=resolved_revision, local_source=local_source,
        endpoint=endpoint, token=token, max_workers=max_workers, log=log,
    )
    train_src, test_src = _find_split_parquet(raw_root, "train"), _find_split_parquet(raw_root, "test")
    output_dir.mkdir(parents=True, exist_ok=True)
    log(f"[dataset:geo3k] Converting train & test splits (prompt_style={prompt_style}) -> {output_dir}")
    train_info = _build_geo3k_verl_parquet(train_src, output_dir / "train.parquet", split_name="train", instruction=instruction)
    test_info = _build_geo3k_verl_parquet(test_src, output_dir / "test.parquet", split_name="test", instruction=instruction)
    return _finalize_dataset_manifest(
        spec,
        output_dir,
        source={
            "repo_id": GEO3K_REPO_ID,
            "revision": resolved_revision,
            "local_source": str(local_source.resolve()) if local_source is not None else None,
        },
        rows={"train": train_info["rows"], "test": test_info["rows"]},
        files={"train.parquet": train_info, "test.parquet": test_info},
        extra={"prompt_style": prompt_style, "instruction": instruction},
        ready_msg=(
            f"[dataset:geo3k] Ready: train={train_info['rows']} rows ({_format_gib(train_info['size'])}), "
            f"test={test_info['rows']} rows ({_format_gib(test_info['size'])})"
        ),
        log=log,
    )


def _build_dapo17k_asset(
    spec: DatasetAssetSpec,
    *,
    output_dir: Path,
    resolved_revision: str,
    local_source: Path | None,
    endpoint: str | None,
    token: str | None,
    max_workers: int,
    force: bool,
    log: Callable[[str], None],
    opts: dict[str, Any],
) -> dict[str, Any]:
    """Prepare DAPO-Math-17k aligned identically with experiments/default_fsdp/dapo_prepare.py."""
    del resolved_revision, endpoint, token, max_workers
    import pyarrow.parquet as pq

    policy = opts["policy"]
    output_dir.mkdir(parents=True, exist_ok=True)
    first, second = output_dir / "deduplicated-mirror.parquet", output_dir / "sppo-dedup.parquet"

    if local_source is not None:
        src_root = local_source.resolve()
        if not src_root.is_dir():
            raise RuntimeError(f"--local-source directory does not exist: {src_root}")
        src_first, src_second = src_root / "deduplicated-mirror.parquet", src_root / "sppo-dedup.parquet"
        if not src_first.is_file() or not src_second.is_file():
            raise RuntimeError(f"--local-source must contain deduplicated-mirror.parquet and sppo-dedup.parquet: {src_root}")
        _copy_file_atomic_if_needed(src_first, first, force=force)
        _copy_file_atomic_if_needed(src_second, second, force=force)
        first_sha, second_sha = sha256_file(first), sha256_file(second)
    else:
        log(f"[dataset:dapo17k] Downloading pinned REAL mirror -> {first}")
        download_url_with_resume(DAPO_REAL_URL, first, expected_sha256=DAPO_REAL_SHA256, force=force)
        log(f"[dataset:dapo17k] Downloading pinned SPPO crosscheck mirror -> {second}")
        download_url_with_resume(DAPO_SPPO_URL, second, expected_sha256=DAPO_SPPO_SHA256, force=force)
        first_sha, second_sha = sha256_file(first), sha256_file(second)
        if first_sha != DAPO_REAL_SHA256:
            raise RuntimeError(f"REAL mirror SHA-256 mismatch: {first_sha} != {DAPO_REAL_SHA256}")
        if second_sha != DAPO_SPPO_SHA256:
            raise RuntimeError(f"SPPO mirror SHA-256 mismatch: {second_sha} != {DAPO_SPPO_SHA256}")

    rows = pq.read_table(first).to_pylist()
    other = {x["extra_info"]["index"]: x for x in pq.read_table(second).to_pylist()}
    if len(rows) != len(other):
        raise RuntimeError(f"DAPO mirror row count mismatch: REAL={len(rows)} vs SPPO={len(other)}")
    if local_source is None and len(rows) != DAPO_EXPECTED_RAW_ROWS:
        raise RuntimeError(f"Unexpected DAPO raw row count: {len(rows)} != {DAPO_EXPECTED_RAW_ROWS}")

    groups: dict[str, list[dict[str, Any]]] = collections.defaultdict(list)
    for row in rows:
        prompt = row["prompt"]
        if len(prompt) != 1 or prompt[0]["role"] != "user":
            raise RuntimeError(f"Unexpected DAPO prompt structure: {prompt!r}")
        content = prompt[0]["content"]
        if not content.endswith(DAPO_REAL_SUFFIX):
            raise RuntimeError("DAPO REAL row does not end with expected boxed suffix")
        row_idx = row["extra_info"]["index"]
        if row_idx not in other:
            raise RuntimeError(f"DAPO index {row_idx!r} missing from SPPO crosscheck mirror")
        peer = other[row_idx]
        peer_content = peer["prompt"][0]["content"]
        if not peer_content.endswith(DAPO_SPPO_SUFFIX):
            raise RuntimeError("DAPO SPPO row does not end with expected boxed suffix")
        if " ".join(content.removesuffix(DAPO_REAL_SUFFIX).split()) != " ".join(peer_content.removesuffix(DAPO_SPPO_SUFFIX).split()):
            raise RuntimeError(f"Normalized problem text mismatch at DAPO index {row_idx!r}")
        if row["reward_model"] != peer["reward_model"]:
            raise RuntimeError(f"reward_model mismatch at DAPO index {row_idx!r}")
        groups[content].append(row)
        row.pop("__index_level_0__", None)

    conflicts = [g for g in groups.values() if len({x["reward_model"]["ground_truth"] for x in g}) > 1]
    if local_source is None and len(conflicts) != DAPO_EXPECTED_CONFLICTS:
        raise RuntimeError(f"Unexpected DAPO conflict group count: {len(conflicts)} != {DAPO_EXPECTED_CONFLICTS}")

    if policy == "dedup-exclude-conflicts":
        frozen_rows = [g[0] for g in groups.values() if len({x["reward_model"]["ground_truth"] for x in g}) == 1]
    elif policy == "preserve":
        frozen_rows = rows
    else:
        raise ValueError(f"Unsupported DAPO policy: {policy!r}")

    train_info = _write_pylist_parquet_atomic(frozen_rows, output_dir / "train.parquet", required_columns=spec.required_columns)
    check_info = _write_pylist_parquet_atomic(frozen_rows[:64], output_dir / "input-check.parquet", required_columns=spec.required_columns)
    row_ids_path = output_dir / "row-ids.json"
    row_ids_tmp = row_ids_path.with_suffix(".json.tmp")
    row_ids_tmp.write_text(json.dumps([x["extra_info"]["index"] for x in frozen_rows], indent=2) + "\n", encoding="utf-8")
    os.replace(row_ids_tmp, row_ids_path)

    return _finalize_dataset_manifest(
        spec,
        output_dir,
        source={"repository": DAPO_REAL_REPO, "revision": DAPO_REAL_REVISION, "path": DAPO_REAL_PATH, "sha256": first_sha},
        rows={"raw": len(rows), "train": train_info["rows"], "input_check": check_info["rows"]},
        files={
            "train.parquet": train_info,
            "input-check.parquet": check_info,
            "row-ids.json": {
                "path": str(row_ids_path.resolve()),
                "size": int(row_ids_path.stat().st_size),
                "sha256": sha256_file(row_ids_path),
            },
        },
        extra={
            "policy": policy,
            "crosscheck": {
                "repository": DAPO_SPPO_REPO,
                "revision": DAPO_SPPO_REVISION,
                "path": DAPO_SPPO_PATH,
                "sha256": second_sha,
                "matched_ids_and_answers": len(rows),
                "matched_normalized_problems": len(rows),
            },
            "prompt_policy": "Preserve REAL problem whitespace and its step-by-step boxed-answer suffix.",
            "validation": "input-check.parquet contains up to 64 training rows as a trainer input fixture and is not a held-out evaluation set.",
            "conflicts": [[x["extra_info"]["index"] for x in g] for g in conflicts],
            "steps_per_epoch": len(frozen_rows) // 64,
            "epochs": 3,
            "expected_steps": 3 * (len(frozen_rows) // 64),
            "drop_last_rows_per_epoch": len(frozen_rows) % 64,
        },
        ready_msg=(
            f"[dataset:dapo17k] Ready (policy={policy}): train={train_info['rows']} rows "
            f"({_format_gib(train_info['size'])}), input-check={check_info['rows']} rows, conflicts={len(conflicts)}"
        ),
        log=log,
    )


def _build_deepmath65_asset(
    spec: DatasetAssetSpec,
    *,
    output_dir: Path,
    resolved_revision: str,
    local_source: Path | None,
    endpoint: str | None,
    token: str | None,
    max_workers: int,
    force: bool,
    log: Callable[[str], None],
    opts: dict[str, Any],
) -> dict[str, Any]:
    """Prepare DeepMath-103K difficulty 6.5-8.0 subset in VeRL format."""
    del force
    import pandas as pd
    import pyarrow.parquet as pq

    seed, val_size = opts["seed"], opts["val_size"]
    raw_root = _resolve_hf_dataset_root(
        spec, resolved_revision=resolved_revision, local_source=local_source,
        endpoint=endpoint, token=token, max_workers=max_workers, log=log,
    )
    parquet_files = _discover_parquet_shards(raw_root)
    if not parquet_files:
        raise RuntimeError(f"No raw DeepMath parquet shards found under {raw_root}")

    df = pd.concat(
        [pq.read_table(f, columns=["question", "final_answer", "difficulty"]).to_pandas() for f in parquet_files],
        ignore_index=True,
    )
    rows_raw = len(df)
    df["raw_index"] = df.index
    df["final_answer"] = df["final_answer"].astype(str).str.strip()
    df["question"] = df["question"].astype(str)
    df = df[df["difficulty"].between(DEEPMATH_DIFFICULTY_LO, DEEPMATH_DIFFICULTY_HI)]
    df = df[(df["final_answer"].str.len() > 0) & (df["final_answer"].str.len() <= DEEPMATH_MAX_ANSWER_CHARS)]
    df = df[df["question"].str.len() <= DEEPMATH_MAX_QUESTION_CHARS]
    df = df.drop_duplicates("question").reset_index(drop=True)
    if len(df) <= val_size:
        raise RuntimeError(f"Filtered DeepMath rows ({len(df)}) must exceed --val-size ({val_size})")

    verl_rows = [
        {
            "data_source": "math_dapo_boxed",
            "prompt": [{"content": r.question + DEEPMATH_PROMPT_SUFFIX, "role": "user"}],
            "ability": "MATH",
            "reward_model": {"ground_truth": str(r.final_answer), "style": "rule-lighteval/MATH_v2"},
            "extra_info": {"index": f"deepmath-{int(r.raw_index)}"},
        }
        for r in df.itertuples(index=False)
    ]
    shuffled = pd.DataFrame(verl_rows).sample(frac=1.0, random_state=seed).reset_index(drop=True)
    output_dir.mkdir(parents=True, exist_ok=True)
    split_infos: dict[str, dict[str, Any]] = {}
    for fname, sub_df in (("train.parquet", shuffled.iloc[val_size:].reset_index(drop=True)), ("val.parquet", shuffled.iloc[:val_size].reset_index(drop=True))):
        dst = output_dir / fname
        tmp = dst.with_suffix(".parquet.tmp")
        sub_df.to_parquet(tmp, index=False)
        os.replace(tmp, dst)
        split_infos[fname] = _verify_parquet_readable(dst, required_columns=spec.required_columns)

    train_info, val_info = split_infos["train.parquet"], split_infos["val.parquet"]
    return _finalize_dataset_manifest(
        spec,
        output_dir,
        source={
            "repo_id": DEEPMATH_REPO_ID,
            "revision": resolved_revision,
            "local_source": str(local_source.resolve()) if local_source is not None else None,
        },
        rows={"raw": rows_raw, "filtered": len(df), "train": train_info["rows"], "val": val_info["rows"]},
        files=split_infos,
        extra={
            "filters": {
                "difficulty": [DEEPMATH_DIFFICULTY_LO, DEEPMATH_DIFFICULTY_HI],
                "max_answer_chars": DEEPMATH_MAX_ANSWER_CHARS,
                "max_question_chars": DEEPMATH_MAX_QUESTION_CHARS,
                "dedup": "question",
            },
            "prompt_suffix": DEEPMATH_PROMPT_SUFFIX,
            "seed": seed,
        },
        ready_msg=(
            f"[dataset:deepmath65] Ready: train={train_info['rows']} rows ({_format_gib(train_info['size'])}), "
            f"val={val_info['rows']} rows ({_format_gib(val_info['size'])})"
        ),
        log=log,
    )


def _normalize_mmr1_image(img: Any, *, max_pixels: int, row_idx: int) -> tuple[dict[str, Any], bool]:
    """Inspect a raw MMR1-RL image record and aspect-resize if ``w * h > max_pixels``."""
    from PIL import Image as PILImage

    if not isinstance(img, dict):
        raise TypeError(f"Unsupported raw MMR1-RL image record at row {row_idx}: {type(img)}")
    raw_bytes, raw_path = img.get("bytes"), img.get("path")
    if not raw_bytes:
        raise RuntimeError(f"MMR1-RL row {row_idx} image has empty bytes")

    with PILImage.open(io.BytesIO(raw_bytes)) as pil_img:
        w, h = pil_img.size
        if max_pixels > 0 and w * h > max_pixels:
            factor = MMR1_RL_IMAGE_FACTOR
            beta = math.sqrt((w * h) / max_pixels)
            new_h = max(factor, int(math.floor(h / beta / factor) * factor))
            new_w = max(factor, int(math.floor(w / beta / factor) * factor))
            while new_w * new_h > max_pixels and max(new_w, new_h) > factor:
                if new_w >= new_h:
                    new_w = max(factor, new_w - factor)
                else:
                    new_h = max(factor, new_h - factor)
            buf = io.BytesIO()
            pil_img.convert("RGB").resize((new_w, new_h), PILImage.Resampling.BICUBIC).save(buf, format="PNG")
            new_path = str(Path(raw_path).with_suffix(".png")) if raw_path and Path(raw_path).name else raw_path
            return {"bytes": buf.getvalue(), "path": new_path}, True
    return {"bytes": raw_bytes, "path": raw_path}, False


def _import_mmr1_grader() -> tuple[Callable[[str], tuple[str | None, str | None]], Callable[..., float]]:
    """Import MMR1-RL classifier and rule grader cleanly even without PYTHONPATH=."""
    repo_root = str(Path(__file__).resolve().parents[1])
    if repo_root not in sys.path:
        sys.path.insert(0, repo_root)
    from entry.rl.datasets.mmr1 import acc_reward, classify_and_canonicalize_mmr1_answer

    return classify_and_canonicalize_mmr1_answer, acc_reward


def _validate_mmr1_opts(opts: dict[str, Any]) -> None:
    if opts["max_pixels"] < 0:
        raise ValueError(f"--max-pixels must be >= 0, got {opts['max_pixels']}")
    if opts["filter_policy"] not in MMR1_RL_FILTER_POLICIES:
        raise ValueError(f"Unsupported MMR1-RL --filter-policy {opts['filter_policy']!r}; choose from {MMR1_RL_FILTER_POLICIES}")
    if opts["max_train_rows"] < 0:
        raise ValueError(f"--max-train-rows must be >= 0, got {opts['max_train_rows']}")


def _verify_mmr1_existing(
    existing: dict[str, Any], output_dir: Path, opts: dict[str, Any], log: Callable[[str], None]
) -> None:
    filter_policy, max_train_rows = opts["filter_policy"], opts["max_train_rows"]
    if existing.get("filter_policy") != filter_policy:
        raise RuntimeError(
            f"MMR1-RL dataset in {output_dir} has filter_policy={existing.get('filter_policy')!r} "
            f"(expected {filter_policy!r}); rebuild with --force to apply --filter-policy {filter_policy}"
        )
    if existing.get("max_train_rows") != max_train_rows:
        raise RuntimeError(
            f"MMR1-RL dataset in {output_dir} has max_train_rows={existing.get('max_train_rows')!r} "
            f"(expected {max_train_rows!r}); rebuild with --force to apply --max-train-rows {max_train_rows}"
        )
    log(f"[dataset:mmr1_rl] Verified existing dataset in {output_dir} (filter_policy={filter_policy}, max_train_rows={max_train_rows})")


def _build_mmr1_rl_asset(
    spec: DatasetAssetSpec,
    *,
    output_dir: Path,
    resolved_revision: str,
    local_source: Path | None,
    endpoint: str | None,
    token: str | None,
    max_workers: int,
    force: bool,
    log: Callable[[str], None],
    opts: dict[str, Any],
) -> dict[str, Any]:
    """Prepare MMR1/MMR1-RL multimodal math dataset in canonical VeRL multimodal format."""
    del force
    from PIL import Image as PILImage
    import pyarrow.parquet as pq

    max_pixels, seed = opts["max_pixels"], opts["seed"]
    filter_policy, max_train_rows = opts["filter_policy"], opts["max_train_rows"]

    raw_root = _resolve_hf_dataset_root(
        spec, resolved_revision=resolved_revision, local_source=local_source,
        endpoint=endpoint, token=token, max_workers=max_workers, log=log,
    )
    parquet_files = _discover_parquet_shards(raw_root, patterns=("train-*.parquet", "*.parquet"))
    if not parquet_files:
        raise RuntimeError(f"No raw MMR1-RL parquet shards found under {raw_root}")

    classify_answer, mmr1_acc_reward = _import_mmr1_grader() if filter_policy == "rule-gradable" else (None, None)
    has_mathruler = importlib.util.find_spec("mathruler") is not None

    record_entries: list[tuple[dict[str, Any], str | None]] = []
    category_counts: dict[str, int] = collections.Counter()
    raw_idx = dropped_ungradable = resized_images = 0

    prev_max_image_pixels = PILImage.MAX_IMAGE_PIXELS
    PILImage.MAX_IMAGE_PIXELS = None
    try:
        for shard_path in parquet_files:
            raw_table = pq.read_table(shard_path)
            for col in ("images", "problem", "answer"):
                if col not in raw_table.column_names:
                    raise RuntimeError(f"Raw MMR1-RL parquet {shard_path} missing column '{col}'")
            for problem, answer, row_imgs in zip(
                raw_table.column("problem").to_pylist(),
                raw_table.column("answer").to_pylist(),
                raw_table.column("images").to_pylist(),
                strict=True,
            ):
                current_raw_idx = raw_idx
                raw_idx += 1
                if problem is None or not str(problem).strip():
                    raise RuntimeError(f"MMR1-RL row {current_raw_idx} has empty 'problem'")
                if answer is None or not str(answer).strip():
                    raise RuntimeError(f"MMR1-RL row {current_raw_idx} has empty 'answer'")
                imgs = list(row_imgs or [])
                if not imgs:
                    raise RuntimeError(f"MMR1-RL row {current_raw_idx} has no images")

                problem_str, answer_str = str(problem), str(answer).strip()
                record_category: str | None = None
                if filter_policy == "rule-gradable":
                    assert classify_answer is not None and mmr1_acc_reward is not None
                    cat, canon = classify_answer(answer_str)
                    if cat is None or canon is None or (has_mathruler and mmr1_acc_reward(f"\\boxed{{{canon}}}", canon) != 1.0):
                        dropped_ungradable += 1
                        continue
                    category_counts[cat] += 1
                    record_category, final_answer = cat, canon
                else:
                    final_answer = answer_str

                n_tag = problem_str.count("<image>")
                if n_tag == 0 and len(imgs) == 1:
                    problem_str, n_tag = f"<image>\n{problem_str}", 1
                if n_tag != len(imgs):
                    raise RuntimeError(f"MMR1-RL row {current_raw_idx} has {n_tag} '<image>' tag(s) but {len(imgs)} image(s)")

                norm_row_imgs = []
                for img in imgs:
                    norm_img, did_resize = _normalize_mmr1_image(img, max_pixels=max_pixels, row_idx=current_raw_idx)
                    resized_images += int(did_resize)
                    norm_row_imgs.append(norm_img)

                record_entries.append(
                    (
                        {
                            "images": norm_row_imgs,
                            "prompt": [{"role": "user", "content": _append_prompt_suffix(problem_str, MMR1_RL_PROMPT_SUFFIX)}],
                            "reward_model": {"style": "rule", "ground_truth": final_answer},
                            "extra_info": {"split": "train", "index": current_raw_idx, "answer": final_answer, "question": problem_str},
                        },
                        record_category,
                    )
                )
    finally:
        PILImage.MAX_IMAGE_PIXELS = prev_max_image_pixels

    if not record_entries:
        raise RuntimeError(f"MMR1-RL raw shards under {raw_root} yielded 0 rows (raw={raw_idx}, filter_policy={filter_policy!r})")

    random.Random(seed).shuffle(record_entries)
    filtered_total = len(record_entries)
    filtered_category_counts = dict(sorted(category_counts.items()))
    if max_train_rows > 0 and len(record_entries) > max_train_rows:
        record_entries = record_entries[:max_train_rows]

    records = [rec for rec, _ in record_entries]
    kept_category_counts = dict(sorted(collections.Counter(cat for _, cat in record_entries if cat is not None).items()))

    output_dir.mkdir(parents=True, exist_ok=True)
    log(
        f"[dataset:mmr1_rl] Writing train.parquet & input-check.parquet "
        f"(filter_policy={filter_policy}, raw={raw_idx}, filtered={filtered_total}, kept={len(records)}, "
        f"max_train_rows={max_train_rows}, dropped_ungradable={dropped_ungradable}, "
        f"resized_images={resized_images}, max_pixels={max_pixels}, seed={seed}) -> {output_dir}"
    )

    def _write_mmr1_split(fname: str, subset: list[dict[str, Any]]) -> dict[str, Any]:
        return _write_verl_multimodal_parquet(
            output_dir / fname,
            images=[r["images"] for r in subset],
            data_source=MMR1_RL_REPO_ID,
            prompts=[r["prompt"] for r in subset],
            reward_models=[r["reward_model"] for r in subset],
            extra_infos=[r["extra_info"] for r in subset],
            ability="math",
        )

    train_info = _write_mmr1_split("train.parquet", records)
    check_info = _write_mmr1_split("input-check.parquet", records[: min(MMR1_RL_INPUT_CHECK_ROWS, len(records))])
    return _finalize_dataset_manifest(
        spec,
        output_dir,
        source={
            "repo_id": MMR1_RL_REPO_ID,
            "revision": resolved_revision,
            "local_source": str(local_source.resolve()) if local_source is not None else None,
            "shards": [p.name for p in parquet_files],
        },
        rows={
            "raw": raw_idx,
            "filtered": filtered_total,
            "dropped_ungradable": dropped_ungradable,
            "train": train_info["rows"],
            "input_check": check_info["rows"],
        },
        files={"train.parquet": train_info, "input-check.parquet": check_info},
        extra={
            "filter_policy": filter_policy,
            "max_train_rows": max_train_rows,
            "category_counts": kept_category_counts,
            "filtered_category_counts": filtered_category_counts,
            "dropped_ungradable": dropped_ungradable,
            "max_pixels": max_pixels,
            "seed": seed,
            "resized_images": resized_images,
            "prompt_suffix": MMR1_RL_PROMPT_SUFFIX,
        },
        ready_msg=(
            f"[dataset:mmr1_rl] Ready (filter_policy={filter_policy}, max_train_rows={max_train_rows}): "
            f"train={train_info['rows']} rows ({_format_gib(train_info['size'])}), "
            f"input-check={check_info['rows']} rows, filtered={filtered_total}, "
            f"dropped_ungradable={dropped_ungradable}, resized_images={resized_images}"
        ),
        log=log,
    )


def _load_raw_text_math_rows(raw_root: Path) -> tuple[list[dict[str, Any]], list[str]]:
    """Load raw benchmark records from parquet, JSONL, or JSON files under ``raw_root``."""
    import pyarrow.parquet as pq

    if raw_root.is_file():
        files = [raw_root]
    else:
        files = _discover_parquet_shards(raw_root)
        if not files:
            for base in (raw_root, raw_root / "data"):
                if base.is_dir():
                    files = sorted(p for p in base.glob("*.jsonl") if not p.name.startswith("."))
                    if files:
                        break
        if not files:
            files = sorted(
                p
                for p in raw_root.glob("*.json")
                if p.name not in {DATASET_MANIFEST_FILENAME, MODEL_MANIFEST_FILENAME} and not p.name.startswith(".")
            )
    if not files:
        raise RuntimeError(f"No raw parquet, JSONL, or JSON files found under {raw_root}")

    rows: list[dict[str, Any]] = []
    for fpath in files:
        suffix = fpath.suffix.lower()
        if suffix == ".parquet":
            rows.extend(pq.read_table(fpath).to_pylist())
        elif suffix == ".jsonl":
            for lineno, line in enumerate(fpath.read_text(encoding="utf-8").splitlines(), start=1):
                stripped = line.strip()
                if not stripped:
                    continue
                obj = json.loads(stripped)
                if not isinstance(obj, dict):
                    raise RuntimeError(f"Expected JSON object at {fpath}:{lineno}, got {type(obj).__name__}")
                rows.append(obj)
        elif suffix == ".json":
            payload = json.loads(fpath.read_text(encoding="utf-8"))
            if isinstance(payload, list):
                rows.extend(payload)
            elif isinstance(payload, dict) and isinstance(payload.get("data"), list):
                rows.extend(payload["data"])
            else:
                raise RuntimeError(f"Unsupported JSON payload in {fpath}")
        else:
            raise RuntimeError(f"Unsupported raw dataset file format: {fpath}")

    if not rows:
        raise RuntimeError(f"Raw math benchmark files under {raw_root} contained 0 rows")
    return rows, [f.name for f in files]


def _build_text_math_eval_asset(
    spec: DatasetAssetSpec,
    *,
    output_dir: Path,
    resolved_revision: str,
    local_source: Path | None,
    endpoint: str | None,
    token: str | None,
    max_workers: int,
    force: bool,
    log: Callable[[str], None],
    opts: dict[str, Any],
) -> dict[str, Any]:
    """Download and convert a text math evaluation benchmark to VeRL parquet schema."""
    del force, opts
    assert spec.repo_id is not None
    raw_root = _resolve_hf_dataset_root(
        spec, resolved_revision=resolved_revision, local_source=local_source,
        endpoint=endpoint, token=token, max_workers=max_workers, log=log,
    )
    raw_rows, source_files = _load_raw_text_math_rows(raw_root)

    verl_rows: list[dict[str, Any]] = []
    for idx, raw_row in enumerate(raw_rows):
        problem_raw = raw_row.get("problem") if raw_row.get("problem") is not None else raw_row.get("question")
        if problem_raw is None or not str(problem_raw).strip():
            raise RuntimeError(f"{spec.display_name} row {idx} has empty 'problem'/'question'")
        answer_raw = raw_row.get("answer") if raw_row.get("answer") is not None else raw_row.get("final_answer")
        if answer_raw is None or not str(answer_raw).strip():
            raise RuntimeError(f"{spec.display_name} row {idx} has empty 'answer'/'final_answer'")

        problem_str, answer_str = str(problem_raw).strip(), str(answer_raw).strip()
        raw_id = raw_row.get("unique_id") if raw_row.get("unique_id") is not None else raw_row.get("id")
        verl_rows.append(
            {
                "data_source": spec.repo_id,
                "prompt": [{"role": "user", "content": _append_prompt_suffix(problem_str, MATH_EVAL_PROMPT_SUFFIX)}],
                "ability": "MATH",
                "reward_model": {"ground_truth": answer_str, "style": "rule"},
                "extra_info": {
                    "split": "test",
                    "index": idx,
                    "id": str(raw_id) if raw_id is not None else f"{spec.name}-{idx}",
                    "answer": answer_str,
                    "question": problem_str,
                    "subject": str(raw_row.get("subject") or ""),
                    "level": str(raw_row["level"]) if raw_row.get("level") is not None else "",
                },
            }
        )

    test_info = _write_pylist_parquet_atomic(verl_rows, output_dir / "test.parquet", required_columns=spec.required_columns)
    return _finalize_dataset_manifest(
        spec,
        output_dir,
        source={
            "repo_id": spec.repo_id,
            "revision": resolved_revision,
            "local_source": str(local_source.resolve()) if local_source is not None else None,
            "files": source_files,
        },
        rows={"raw": len(raw_rows), "test": test_info["rows"]},
        files={"test.parquet": test_info},
        extra={"prompt_suffix": MATH_EVAL_PROMPT_SUFFIX},
        ready_msg=f"[dataset:{spec.name}] Ready: test={test_info['rows']} rows ({_format_gib(test_info['size'])})",
        log=log,
    )


def _text_math_eval_spec(
    name: str,
    display_name: str,
    repo_id: str,
    default_revision: str,
    allow_patterns: tuple[str, ...],
    expected_rows: int,
    description: str,
) -> DatasetAssetSpec:
    return DatasetAssetSpec(
        name=name,
        display_name=display_name,
        source=repo_id,
        default_revision=default_revision,
        description=description,
        required_files=("test.parquet",),
        required_columns=_VERL_TEXT_COLUMNS,
        builder=_build_text_math_eval_asset,
        repo_id=repo_id,
        allow_patterns=allow_patterns,
        allow_file_local_source=True,
        expected_rows=expected_rows,
        cache_matches=lambda ex, _opts, rev: (
            (ex.get("source") or {}).get("revision") == rev and ex.get("prompt_suffix") == MATH_EVAL_PROMPT_SUFFIX
        ),
    )


# =============================================================================
# Declarative Dataset Asset Registry & Unified Driver
# =============================================================================

DATASET_ASSET_SPECS: dict[str, DatasetAssetSpec] = {
    "geo3k": DatasetAssetSpec(
        name="geo3k",
        display_name="Geo3K",
        source=GEO3K_REPO_ID,
        default_revision=GEO3K_DEFAULT_REVISION,
        description=(
            "hiyouga/geometry3k converted to VeRL multimodal Geo3K format "
            "(train.parquet: 2,101 rows, test.parquet: 601 rows)."
        ),
        required_files=("train.parquet", "test.parquet"),
        required_columns=_VERL_MM_COLUMNS,
        builder=_build_geo3k_asset,
        repo_id=GEO3K_REPO_ID,
        allow_patterns=("data/train-*.parquet", "data/test-*.parquet"),
        cache_matches=lambda ex, opts, _rev: ex.get("prompt_style") == opts["prompt_style"],
    ),
    "dapo17k": DatasetAssetSpec(
        name="dapo17k",
        display_name="DAPO-Math-17k",
        source=f"{DAPO_REAL_REPO}@{DAPO_REAL_REVISION[:8]} + {DAPO_SPPO_REPO}@{DAPO_SPPO_REVISION[:8]}",
        default_revision=DAPO_REAL_REVISION,
        description=(
            "DAPO-Math-17k cross-checked and frozen identically to "
            "experiments/default_fsdp/dapo_prepare.py (train.parquet + input-check.parquet)."
        ),
        required_files=("train.parquet", "input-check.parquet"),
        required_columns=_VERL_TEXT_COLUMNS,
        builder=_build_dapo17k_asset,
        cache_matches=lambda ex, opts, _rev: ex.get("policy") == opts["policy"],
    ),
    "deepmath65": DatasetAssetSpec(
        name="deepmath65",
        display_name="DeepMath-103K (d6.5-8.0)",
        source=DEEPMATH_REPO_ID,
        default_revision=DEEPMATH_DEFAULT_REVISION,
        description=(
            "zwhe99/DeepMath-103K difficulty 6.5-8.0 subset in VeRL format "
            "(seed 0: 33,893 train / 512 val rows)."
        ),
        required_files=("train.parquet", "val.parquet"),
        required_columns=_VERL_TEXT_COLUMNS,
        builder=_build_deepmath65_asset,
        repo_id=DEEPMATH_REPO_ID,
        allow_patterns=("data/train-*.parquet",),
        cache_matches=lambda ex, opts, _rev: (
            ex.get("seed") == opts["seed"] and (ex.get("rows") or {}).get("val") == opts["val_size"]
        ),
    ),
    "mmr1_rl": DatasetAssetSpec(
        name="mmr1_rl",
        display_name="MMR1-RL",
        source=MMR1_RL_REPO_ID,
        default_revision=MMR1_RL_DEFAULT_REVISION,
        description=(
            "MMR1/MMR1-RL multimodal math RL dataset converted to VeRL multimodal format "
            "(default --filter-policy rule-gradable filters & canonicalizes cleanly rule-gradable "
            "rows; default --max-train-rows 2560 deterministically downsamples after seed shuffle; "
            "train.parquet + 64-row input-check.parquet; oversized images resized <= max_pixels)."
        ),
        required_files=("train.parquet", "input-check.parquet"),
        required_columns=_VERL_MM_COLUMNS,
        builder=_build_mmr1_rl_asset,
        repo_id=MMR1_RL_REPO_ID,
        allow_patterns=("data/train-*.parquet",),
        validate_opts=_validate_mmr1_opts,
        verify_existing=_verify_mmr1_existing,
        cache_matches=lambda ex, opts, rev: (
            ex.get("max_pixels") == opts["max_pixels"]
            and ex.get("seed") == opts["seed"]
            and ex.get("filter_policy") == opts["filter_policy"]
            and ex.get("max_train_rows") == opts["max_train_rows"]
            and (ex.get("source") or {}).get("revision") == rev
        ),
    ),
    "aime24": _text_math_eval_spec(
        "aime24",
        "AIME-2024",
        AIME24_REPO_ID,
        AIME24_DEFAULT_REVISION,
        ("data/*.parquet", "*.parquet"),
        30,
        "HuggingFaceH4/aime_2024 (30 AIME 2024 problems) converted to VeRL math eval parquet (test.parquet).",
    ),
    "aime25": _text_math_eval_spec(
        "aime25",
        "AIME-2025",
        AIME25_REPO_ID,
        AIME25_DEFAULT_REVISION,
        ("test.jsonl", "*.jsonl", "data/*.parquet", "*.parquet"),
        30,
        "math-ai/aime25 (30 AIME 2025 problems) converted to VeRL math eval parquet (test.parquet).",
    ),
    "math500": _text_math_eval_spec(
        "math500",
        "MATH-500",
        MATH500_REPO_ID,
        MATH500_DEFAULT_REVISION,
        ("test.jsonl", "*.jsonl", "data/*.parquet", "*.parquet"),
        500,
        "HuggingFaceH4/MATH-500 (500 MATH benchmark test problems) converted to VeRL math eval parquet (test.parquet).",
    ),
}

DATASET_PRESETS: dict[str, DatasetPreset] = {
    name: DatasetPreset(
        name=spec.name,
        source=spec.source,
        default_revision=spec.default_revision,
        description=spec.description,
    )
    for name, spec in DATASET_ASSET_SPECS.items()
}


def prepare_dataset(
    preset_name: str,
    *,
    root_dir: Path = DEFAULT_DATASETS_ROOT,
    output_dir: Path | None = None,
    revision: str | None = None,
    local_source: Path | None = None,
    prompt_style: str = "verl-default",
    policy: str = "dedup-exclude-conflicts",
    seed: int | None = None,
    val_size: int = DEEPMATH_DEFAULT_VAL_SIZE,
    max_pixels: int = MMR1_RL_DEFAULT_MAX_PIXELS,
    filter_policy: str = MMR1_RL_DEFAULT_FILTER_POLICY,
    max_train_rows: int = MMR1_RL_DEFAULT_MAX_TRAIN_ROWS,
    endpoint: str | None = None,
    token: str | None = None,
    max_workers: int = 4,
    force: bool = False,
    verify_only: bool = False,
    log: Callable[[str], None] = print,
) -> dict[str, Any]:
    """Dispatch dataset download/conversion/verification for a built-in preset."""
    spec = DATASET_ASSET_SPECS.get(preset_name)
    if spec is None:
        raise ValueError(f"Unknown dataset preset {preset_name!r}; choose from {sorted(DATASET_PRESETS)}")

    resolved_output = (output_dir if output_dir is not None else root_dir / preset_name).resolve()
    effective_endpoint = endpoint or os.environ.get("HF_ENDPOINT") or None
    effective_token = token or os.environ.get("HF_TOKEN") or None
    resolved_revision = revision or spec.default_revision
    opts: dict[str, Any] = {
        "prompt_style": prompt_style,
        "policy": policy,
        "seed": DEFAULT_DATASET_SEED if seed is None else seed,
        "val_size": val_size,
        "max_pixels": max_pixels,
        "filter_policy": filter_policy,
        "max_train_rows": max_train_rows,
    }
    if spec.validate_opts is not None:
        spec.validate_opts(opts)

    if verify_only:
        existing = _verify_existing_dataset_manifest(
            resolved_output, spec.name, spec.required_files, spec.required_columns
        )
        if existing is None:
            raise RuntimeError(f"{spec.display_name} dataset verification failed in {resolved_output}")
        if spec.verify_existing is not None:
            spec.verify_existing(existing, resolved_output, opts, log)
        else:
            log(f"[dataset:{spec.name}] Verified existing dataset in {resolved_output}")
        return existing

    if not force:
        existing = _verify_existing_dataset_manifest(
            resolved_output, spec.name, spec.required_files, spec.required_columns
        )
        if existing is not None and (spec.cache_matches is None or spec.cache_matches(existing, opts, resolved_revision)):
            log(f"[dataset:{spec.name}] Already prepared & verified in {resolved_output} (use --force to rebuild)")
            return existing

    return spec.builder(
        spec,
        output_dir=resolved_output,
        resolved_revision=resolved_revision,
        local_source=local_source,
        endpoint=effective_endpoint,
        token=effective_token,
        max_workers=max_workers,
        force=force,
        log=log,
        opts=opts,
    )


# =============================================================================
# CLI Definition
# =============================================================================


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="prepare_rl_assets.py",
        description=(
            "Unified RL model checkpoint and VeRL dataset preparation CLI with "
            "resume support and SHA-256 / schema integrity verification."
        ),
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog=(
            "Examples:\n"
            "  python tools/prepare_rl_assets.py list\n"
            "  python tools/prepare_rl_assets.py model qwen35\n"
            "  python tools/prepare_rl_assets.py model gemma4 --revision 4d7ae4984b7db7de8f8457170b3f1a419ee76d52\n"
            "  python tools/prepare_rl_assets.py model --repo-id Qwen/Qwen3-8B --output-dir ./models/Qwen3-8B\n"
            "  python tools/prepare_rl_assets.py dataset geo3k\n"
            "  python tools/prepare_rl_assets.py dataset dapo17k --policy dedup-exclude-conflicts\n"
            "  python tools/prepare_rl_assets.py dataset deepmath65\n"
            "  python tools/prepare_rl_assets.py dataset mmr1_rl\n"
            "  python tools/prepare_rl_assets.py dataset aime24\n"
            "  python tools/prepare_rl_assets.py dataset aime25\n"
            "  python tools/prepare_rl_assets.py dataset math500\n"
        ),
    )
    subparsers = parser.add_subparsers(dest="command", required=True)
    subparsers.add_parser("list", help="List built-in model and dataset presets.")

    p_model = subparsers.add_parser("model", help="Download or stage an official model checkpoint and verify SHA digests.")
    p_model.add_argument("preset", nargs="?", choices=sorted(MODEL_PRESETS), default=None, help="Built-in model preset (optional when --repo-id is specified).")
    p_model.add_argument("--repo-id", default=None, help="Arbitrary Hugging Face model repo ID (e.g. Qwen/Qwen3.5-35B-A3B).")
    p_model.add_argument("--name", default=None, help="Override target subdirectory name under --root-dir.")
    p_model.add_argument("--root-dir", type=Path, default=DEFAULT_MODELS_ROOT, help=f"Base models directory (default: {DEFAULT_MODELS_ROOT}).")
    p_model.add_argument("--output-dir", type=Path, default=None, help="Explicit output directory (overrides --root-dir/<name>).")
    p_model.add_argument("--revision", default=None, help="Hugging Face commit SHA, branch, or tag (defaults to preset pin).")
    p_model.add_argument("--local-source", type=Path, default=None, help="Stage official checkpoint files from an existing local/NAS directory instead of Hub download.")
    p_model.add_argument("--symlink", action="store_true", help="Symlink checkpoint files from --local-source instead of copying (zero local NVMe footprint for large NAS checkpoints; validates pinned metadata SHA-256 & shard structure).")
    p_model.add_argument("--endpoint", default=None, help="Override Hugging Face Hub endpoint URL (defaults to HF_ENDPOINT or huggingface.co).")
    p_model.add_argument("--token", default=None, help="Hugging Face auth token (defaults to HF_TOKEN or cached login).")
    p_model.add_argument("--max-workers", type=int, default=8, help="Parallel download/copy workers (default: 8).")
    p_model.add_argument("--hash-workers", type=int, default=8, help="Parallel SHA verification workers (default: 8).")
    p_model.add_argument("--allow-pattern", action="append", default=None, help="Repeatable allow_patterns glob passed to snapshot_download.")
    p_model.add_argument("--ignore-pattern", action="append", default=None, help="Repeatable ignore_patterns glob passed to snapshot_download.")
    p_model.add_argument("--skip-verify", action="store_true", help="Skip post-download SHA verification (not recommended).")
    p_model.add_argument("--verify-only", action="store_true", help="Verify an existing checkpoint directory without downloading.")
    p_model.add_argument("--offline", action="store_true", help="Avoid Hugging Face Hub network calls (use local files + preset SHA pins).")
    p_model.add_argument("--manifest", type=Path, default=None, help=f"Manifest JSON output path (default: <output-dir>/{MODEL_MANIFEST_FILENAME}).")
    p_model.add_argument("--force", action="store_true", help="Force re-download/re-copy of existing files.")

    p_dataset = subparsers.add_parser("dataset", help="Download and prepare a VeRL-format parquet dataset.")
    p_dataset.add_argument("preset", choices=sorted(DATASET_PRESETS), help="Built-in dataset preset.")
    p_dataset.add_argument("--root-dir", type=Path, default=DEFAULT_DATASETS_ROOT, help=f"Base datasets directory (default: {DEFAULT_DATASETS_ROOT}).")
    p_dataset.add_argument("--output-dir", type=Path, default=None, help="Explicit output directory (overrides --root-dir/<preset>).")
    p_dataset.add_argument("--revision", default=None, help="Optional Hugging Face dataset revision override.")
    p_dataset.add_argument("--local-source", type=Path, default=None, help="Use pre-downloaded raw source parquets from a local directory instead of downloading.")
    p_dataset.add_argument("--prompt-style", choices=sorted(GEO3K_PROMPT_STYLES), default="verl-default", help="Geo3K prompt suffix style (default: verl-default).")
    p_dataset.add_argument("--policy", choices=("dedup-exclude-conflicts", "preserve"), default="dedup-exclude-conflicts", help="DAPO-17k duplicate/conflict policy aligned with dapo_prepare.py (default: dedup-exclude-conflicts).")
    p_dataset.add_argument("--seed", type=int, default=None, help=f"Deterministic shuffle seed for DeepMath-65 / MMR1-RL (default: {DEFAULT_DATASET_SEED}).")
    p_dataset.add_argument("--val-size", type=int, default=DEEPMATH_DEFAULT_VAL_SIZE, help=f"DeepMath-65 validation row count (default: {DEEPMATH_DEFAULT_VAL_SIZE}).")
    p_dataset.add_argument(
        "--max-pixels",
        type=int,
        default=MMR1_RL_DEFAULT_MAX_PIXELS,
        help=(
            f"MMR1-RL maximum image pixel budget (w * h); oversized images are aspect-resized "
            f"to multiples of {MMR1_RL_IMAGE_FACTOR} (0 disables; default: {MMR1_RL_DEFAULT_MAX_PIXELS})."
        ),
    )
    p_dataset.add_argument(
        "--filter-policy",
        choices=MMR1_RL_FILTER_POLICIES,
        default=MMR1_RL_DEFAULT_FILTER_POLICY,
        help=(
            "MMR1-RL answer filter policy: 'rule-gradable' keeps & canonicalizes only strictly "
            f"rule-gradable rows; 'all' keeps all raw rows (default: {MMR1_RL_DEFAULT_FILTER_POLICY})."
        ),
    )
    p_dataset.add_argument(
        "--max-train-rows",
        type=int,
        default=MMR1_RL_DEFAULT_MAX_TRAIN_ROWS,
        help=(
            "MMR1-RL deterministic maximum train rows kept after seed shuffle "
            f"(0 disables downsampling; default: {MMR1_RL_DEFAULT_MAX_TRAIN_ROWS})."
        ),
    )
    p_dataset.add_argument("--endpoint", default=None, help="Override Hugging Face Hub endpoint URL (defaults to HF_ENDPOINT or huggingface.co).")
    p_dataset.add_argument("--token", default=None, help="Hugging Face auth token (defaults to HF_TOKEN or cached login).")
    p_dataset.add_argument("--max-workers", type=int, default=4, help="Parallel download workers (default: 4).")
    p_dataset.add_argument("--verify-only", action="store_true", help="Verify existing prepared parquet files & manifest without rebuilding.")
    p_dataset.add_argument("--force", action="store_true", help="Rebuild and overwrite existing dataset files.")
    return parser


def _print_presets() -> None:
    print("Model presets:")
    for key, spec in sorted(MODEL_PRESETS.items()):
        print(f"  {key:<10s} repo={spec.repo_id}  rev={spec.default_revision[:12]}  default_dir={DEFAULT_MODELS_ROOT / spec.default_dir_name}")
        print(f"             {spec.description}")
    print("\nDataset presets:")
    for key, spec in sorted(DATASET_PRESETS.items()):
        print(f"  {key:<10s} source={spec.source}  default_dir={DEFAULT_DATASETS_ROOT / key}")
        print(f"             {spec.description}")


def main(argv: Sequence[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)

    if args.command == "list":
        _print_presets()
        return 0

    if args.command == "model":
        if args.preset is None and not args.repo_id:
            parser.error(
                "model requires either a preset name (qwen35, gemma4, qwen38, qwen4_35b, glm5, inkling2, deepseek_v41) or --repo-id"
            )
        result = prepare_model(
            preset_name=args.preset,
            repo_id=args.repo_id,
            name=args.name,
            root_dir=args.root_dir,
            output_dir=args.output_dir,
            revision=args.revision,
            local_source=args.local_source,
            symlink=args.symlink,
            endpoint=args.endpoint,
            token=args.token,
            max_workers=args.max_workers,
            hash_workers=args.hash_workers,
            allow_patterns=args.allow_pattern,
            ignore_patterns=args.ignore_pattern,
            skip_verify=args.skip_verify,
            verify_only=args.verify_only,
            offline=args.offline,
            manifest_path=args.manifest,
            force=args.force,
        )
        print(
            json.dumps(
                {
                    "ok": True,
                    "command": "model",
                    "repo_id": result["repo_id"],
                    "revision": result["revision"],
                    "local_dir": result["local_dir"],
                    "total_bytes": result["total_bytes"],
                    "file_count": result["file_count"],
                    "verified_against_hub": result["verified_against_hub"],
                },
                sort_keys=True,
            )
        )
        return 0

    if args.command == "dataset":
        result = prepare_dataset(
            args.preset,
            root_dir=args.root_dir,
            output_dir=args.output_dir,
            revision=args.revision,
            local_source=args.local_source,
            prompt_style=args.prompt_style,
            policy=args.policy,
            seed=args.seed,
            val_size=args.val_size,
            max_pixels=args.max_pixels,
            filter_policy=args.filter_policy,
            max_train_rows=args.max_train_rows,
            endpoint=args.endpoint,
            token=args.token,
            max_workers=args.max_workers,
            force=args.force,
            verify_only=args.verify_only,
        )
        print(
            json.dumps(
                {
                    "ok": True,
                    "command": "dataset",
                    "preset": args.preset,
                    "output_dir": result["output_dir"],
                    "rows": result["rows"],
                },
                sort_keys=True,
            )
        )
        return 0

    parser.error(f"Unknown command: {args.command}")
    return 2


if __name__ == "__main__":
    raise SystemExit(main())
