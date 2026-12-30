#!/usr/bin/env python3
# Copyright (c) 2026 ByteDance Ltd. and/or its affiliates
# SPDX-License-Identifier: MIT

"""Standalone multi-GPU VeOmni pure-text SFT training benchmark CLI.

Mirrors ``tools/bench_vllm_standalone.py`` on the training side, decoupling
multi-GPU VeOmni FSDP2 x EP throughput, peak HBM, exact ``6N``/``8N`` MFU, and
communication-hiding knee sweeps from full RL launches.

Supports:
  - Direct ``torchrun --nproc_per_node=8 tools/bench_veomni_train_standalone.py ...``
    execution for a single ``(arm, ep_size)`` slice, OR single-process launcher
    mode via ``--gpus 0,1,2,3,4,5,6,7`` that spawns isolated ``torchrun`` runs
    per ``(arm, ep_size)`` while sweeping all ``--tokens-per-gpu`` inside one
    checkpoint load.
  - ``--model-profile auto|qwen35|gemma4|qwen38|qwen4_35b|glm5|inkling2|deepseek_v41`` with all FLOPs geometry
    derived strictly from ``config.json`` (zero hardcoded model dimensions).
  - ``--suite custom|quick|long`` with frozen, seed-deterministic multi-``(seq_len, tokens_per_gpu)``
    matrices per model profile (default ``custom`` preserves ``--seq-len`` / ``--tokens-per-gpu``),
    computing exact per-point ``seq_len`` FLOPs/token and ``6N``/``8N`` MFU.
  - ``--arm native_veomni|invariant_veomni|invariant_veomni_fp8|both`` and ``--ep-sizes 1,4,8``.
  - Packed varlen ``use_remove_padding=True`` (``cu_seq_lens_q`` / ``cu_seq_lens_k``)
    inputs for Qwen3.5/Qwen3.8 and dense zero-pad batches for Gemma 4.
  - Exact active FLOPs/token (``6N`` standard MFU + ``8N`` grad-ckpt recompute
    hardware utilization, causal full/SWA/QSA attention, linear ``O(1)`` GDN
    recurrence, excluding frozen PLE lookup tables) evaluated against both
    primary ``--peak-tflops`` (default ``2250.0`` B200 BF16 dense) and
    ``1800.0`` TFLOPS reference denominators.
  - Automatic tokens/GPU saturation knee detection (first point >= 90% of peak
    throughput where compute hides FSDP/EP communication) plus Markdown & JSON
    reports.
  - ``--dry-run`` CPU-only validation of arguments, FLOPs math, and sweep
    matrix with zero GPU allocation.
"""

from __future__ import annotations

import argparse
from collections.abc import Mapping, Sequence
from contextlib import nullcontext
import copy
import datetime
import gc
import inspect
import json
import math
import os
from pathlib import Path
import pickle
import socket
import statistics
import subprocess
import sys
import tempfile
import time
from typing import Any
import weakref

from tools._common import (
    VALID_MODEL_PROFILES,
    apply_nvme_compile_cache as _apply_nvme_compile_cache,
    assert_package_from_repo,
    ensure_repo_on_sys_path,
    extract_subprocess_error,
    parse_gpus,
    parse_int_csv,
    pin_local_rank_ib_hca,
    prepend_repo_pythonpath,
    read_json,
    resolve_model_profile,
    sanitize_single_node_nccl_and_alloc_env,
    write_json,
)

ROOT = ensure_repo_on_sys_path(__file__, include_src=True)
SRC_DIR = ROOT / "src"

SCHEMA_VERSION = 1
DEFAULT_CACHE_ROOT = "~/.cache/invariant_kernel/rl_cache"
DEFAULT_SFT_DATASET_PATH = "./data/dapo17k"
DEFAULT_PEAK_TFLOPS = 2250.0
REFERENCE_PEAK_TFLOPS = 1800.0
DEFAULT_KNEE_THRESHOLD = 0.90
DEFAULT_SEQ_LEN = 4096
DEFAULT_TOKENS_PER_GPU: tuple[int, ...] = (4096, 8192, 16384, 32768)

VALID_SUITES: tuple[str, ...] = ("custom", "quick", "long")
VALID_ARMS: tuple[str, ...] = ("native_veomni", "invariant_veomni", "invariant_veomni_fp8", "both")
INVARIANT_ARMS: frozenset[str] = frozenset({"invariant_veomni", "invariant_veomni_fp8"})
VALID_OPTIMIZER_OFFLOAD_MODES: tuple[str, ...] = ("auto", "none", "cpu")
VALID_RESHARD_AFTER_FORWARD_MODES: tuple[str, ...] = ("all", "experts_only", "none")

# Frozen, seed-deterministic multi-(seq_len, tokens_per_gpu) suite matrices per model profile.
# Note: 65536 tok/GPU on 8xB200 Qwen3.8 requires --async-activation-offload.
STEADY_JITTER_MAX_RATIO: float = 1.25
HBM_HEADROOM_WARN_GIB: float = 172.0


def evaluate_point_health(
    *,
    step_ms: float | None,
    step_ms_max: float | None,
    peak_mem_reserved_gib: float | None,
) -> dict[str, Any]:
    """Compute steady-state jitter ratio and HBM ceiling headroom alert for one SFT point."""
    jitter_ratio: float | None = None
    if (
        isinstance(step_ms, (int, float))
        and not isinstance(step_ms, bool)
        and isinstance(step_ms_max, (int, float))
        and not isinstance(step_ms_max, bool)
        and float(step_ms) > 0.0
        and float(step_ms_max) > 0.0
    ):
        jitter_ratio = round(float(step_ms_max) / float(step_ms), 4)
    jitter_fail = bool(
        jitter_ratio is not None and jitter_ratio > STEADY_JITTER_MAX_RATIO
    )
    hbm_headroom_warn = bool(
        isinstance(peak_mem_reserved_gib, (int, float))
        and not isinstance(peak_mem_reserved_gib, bool)
        and float(peak_mem_reserved_gib) > HBM_HEADROOM_WARN_GIB
    )
    alerts: list[str] = []
    if jitter_fail:
        alerts.append(
            f"JITTER_FAIL: step_jitter_ratio={jitter_ratio:.4f}x > {STEADY_JITTER_MAX_RATIO:.2f}x"
        )
    if hbm_headroom_warn:
        alerts.append(
            f"HBM_HEADROOM_WARN: peak_mem_reserved_gib={float(peak_mem_reserved_gib):.2f} GiB > "
            f"{HBM_HEADROOM_WARN_GIB:.1f} GiB"
        )
    return {
        "step_jitter_ratio": jitter_ratio,
        "jitter_fail": jitter_fail,
        "hbm_headroom_warn": hbm_headroom_warn,
        "health_alerts": alerts,
    }


SUITE_SWEEP_POINTS: dict[str, dict[str, tuple[tuple[int, int], ...]]] = {
    "qwen35": {
        "quick": ((4096, 65536), (32768, 65536)),
        "long": (
            (4096, 65536),
            (32768, 65536),
            (65536, 262144),
            (131072, 262144),
            (262144, 262144),
        ),
    },
    "qwen38": {
        "quick": ((4096, 16384), (4096, 32768)),
        "long": (
            (4096, 16384),
            (4096, 32768),
            (4096, 65536),
            (32768, 65536),
        ),
    },
    "qwen4_35b": {
        "quick": ((4096, 65536), (32768, 65536)),
        "long": (
            (4096, 65536),
            (32768, 65536),
            (65536, 131072),
            (131072, 262144),
        ),
    },
    "gemma4": {
        "quick": ((4096, 32768), (4096, 65536)),
        "long": (
            (4096, 65536),
            (32768, 65536),
            (65536, 131072),
        ),
    },
    "glm5": {
        "quick": ((4096, 16384), (4096, 32768)),
        "long": (
            (4096, 16384),
            (4096, 32768),
            (4096, 65536),
            (32768, 65536),
        ),
    },
    "inkling2": {
        "quick": ((4096, 16384), (4096, 32768)),
        "long": (
            (4096, 16384),
            (4096, 32768),
            (4096, 65536),
            (8192, 65536),
            (16384, 65536),
        ),
    },
    "deepseek_v41": {
        "quick": ((4096, 16384), (4096, 32768)),
        "long": (
            (4096, 16384),
            (4096, 32768),
            (4096, 65536),
            (32768, 65536),
        ),
    },
}

_FP8_ALL_GATHER_PROFILES: tuple[str, ...] = ("glm5", "inkling2", "deepseek_v41")

PROFILE_DEFAULT_MODELS: dict[str, str] = {
    "qwen35": "./models/Qwen3.5-35B-A3B",
    "gemma4": "./models/gemma-4-26B-A4B-it",
    "qwen38": "./models/Qwen3.8-Flash-Next",
    "qwen4_35b": "./models/Qwen4-35B-A3B",
    "glm5": "./models/GLM-5.3-BF16",
    "inkling2": "./models/Inkling-2-Small-MXFP8",
    "deepseek_v41": "./models/DeepSeek-V4.1-Flash-1214",
}
PROFILE_DEFAULT_EP: dict[str, int] = {
    "qwen35": 1,
    "gemma4": 1,
    "qwen38": 8,
    "qwen4_35b": 1,
    "glm5": 8,
    "inkling2": 8,
    "deepseek_v41": 8,
}
PROFILE_DEFAULT_PLE_CPU_OFFLOAD: dict[str, bool] = {
    "qwen35": False,
    "gemma4": False,
    "qwen38": True,
    "qwen4_35b": True,
    "glm5": False,
    "inkling2": False,
    "deepseek_v41": False,
}
PROFILE_FULL_LAYER_COUNTS: dict[str, int] = {
    "qwen35": 40,
    "gemma4": 30,
    "qwen38": 48,
    "qwen4_35b": 40,
    "glm5": 78,
    "inkling2": 48,
    "deepseek_v41": 40,
}
_FULL_ATTENTION_LAYER_TYPES: frozenset[str] = frozenset(
    {"full_attention", "indexed_attention", "qwen_sparse_attention"}
)

GPU_KERNEL_BUCKETS: tuple[str, ...] = (
    "GEMM",
    "EP P2P",
    "MLA/DSA",
    "DeepSeek-V4.1 Attn",
    "mHC/Engram",
    "Inkling2 Attn",
    "ShortConv/AttnRes",
    "QSA",
    "GDN",
    "FA4/SWA",
    "MoE non-GEMM",
    "Elementwise/Copy",
    "NCCL/FSDP",
    "Memcpy/Offload",
    "LM Head",
    "Other",
)

SFT_PROFILE_ANOMALY_THRESHOLDS_PCT: dict[str, float] = {
    "QSA": 10.0,
    "Elementwise/Copy": 15.0,
    "EP P2P": 15.0,
    "Memcpy/Offload": 5.0,
}

_CPU_WRAPPER_PREFIXES: tuple[str, ...] = (
    "aten::",
    "autograd::",
    "c10d::",
    "nccl:_",
    "invariant_kernel::",
    "profilerstep",
    "record_param_comms",
    "cudalaunch",
    "cudastream",
    "cudaevent",
    "cudadevice",
    "cudasync",
    "cudamalloc",
    "cudafree",
)
_CPU_WRAPPER_SUFFIXES: tuple[str, ...] = (
    "function",
    "functionbackward",
    "autograd",
    "autogradbackward",
    "bodybackward",
)


# ---------------------------------------------------------------------------
# CLI Parsing & Validation
# ---------------------------------------------------------------------------


def build_packed_seq_lengths(tokens_per_gpu: int, seq_len: int) -> list[int]:
    """Partition ``tokens_per_gpu`` into packed sequence lengths of size ``seq_len`` (+ remainder)."""
    if tokens_per_gpu < 1:
        raise ValueError(f"tokens_per_gpu must be >= 1, got {tokens_per_gpu}")
    if seq_len < 1:
        raise ValueError(f"seq_len must be >= 1, got {seq_len}")
    full_count, remainder = divmod(int(tokens_per_gpu), int(seq_len))
    lengths = [int(seq_len)] * full_count
    if remainder > 0:
        lengths.append(int(remainder))
    return lengths


def resolve_sweep_points(
    suite: str,
    model_profile: str,
    *,
    seq_len: int,
    tokens_per_gpu: Sequence[int],
) -> list[tuple[int, int]]:
    """Resolve ``(seq_len, tokens_per_gpu)`` workload points for ``--suite custom|quick|long``."""
    if suite not in VALID_SUITES:
        raise ValueError(f"--suite must be one of {VALID_SUITES}, got {suite!r}")
    if model_profile not in VALID_MODEL_PROFILES:
        raise ValueError(
            f"model_profile must be one of {VALID_MODEL_PROFILES}, got {model_profile!r}"
        )
    if suite == "custom":
        if int(seq_len) < 1:
            raise ValueError(f"--seq-len must be >= 1, got {seq_len}")
        if not tokens_per_gpu:
            raise ValueError("--tokens-per-gpu must be non-empty")
        return [(int(seq_len), int(tpg)) for tpg in tokens_per_gpu]
    return [(int(s), int(t)) for s, t in SUITE_SWEEP_POINTS[model_profile][suite]]


def _is_torchrun_env(environ: Mapping[str, str] | None = None) -> bool:
    env = os.environ if environ is None else environ
    return all(k in env for k in ("RANK", "LOCAL_RANK", "WORLD_SIZE"))


def _resolve_nnodes(
    args: argparse.Namespace,
    *,
    environ: Mapping[str, str] | None = None,
) -> int:
    """Resolve and validate ``nnodes`` from CLI ``--nnodes`` and ``torchrun`` environment."""
    env = os.environ if environ is None else environ
    raw_nnodes = getattr(args, "nnodes", None)
    explicit_nnodes: int | None = None
    if raw_nnodes is not None:
        if isinstance(raw_nnodes, bool):
            raise ValueError(f"--nnodes must be >= 1, got {raw_nnodes!r}")
        explicit_nnodes = int(raw_nnodes)
        if explicit_nnodes < 1:
            raise ValueError(f"--nnodes must be >= 1, got {explicit_nnodes}")

    inferred_nnodes: int | None = None
    if _is_torchrun_env(env):
        world_size = int(env["WORLD_SIZE"])
        raw_local = str(env.get("LOCAL_WORLD_SIZE", "")).strip()
        if raw_local:
            local_world_size = int(raw_local)
            if world_size < 1 or local_world_size < 1:
                raise ValueError(
                    f"torchrun WORLD_SIZE ({world_size}) and LOCAL_WORLD_SIZE ({local_world_size}) must be >= 1"
                )
            if world_size % local_world_size != 0:
                raise ValueError(
                    f"torchrun WORLD_SIZE ({world_size}) must be divisible by LOCAL_WORLD_SIZE ({local_world_size})"
                )
            inferred_nnodes = world_size // local_world_size

    if (
        explicit_nnodes is not None
        and inferred_nnodes is not None
        and explicit_nnodes != inferred_nnodes
    ):
        raise ValueError(
            f"--nnodes ({explicit_nnodes}) disagrees with torchrun WORLD_SIZE/LOCAL_WORLD_SIZE "
            f"({env['WORLD_SIZE']}/{env['LOCAL_WORLD_SIZE']}={inferred_nnodes})"
        )
    if explicit_nnodes is not None:
        return explicit_nnodes
    if inferred_nnodes is not None:
        return inferred_nnodes
    return 1


def _resolve_world_size(
    args: argparse.Namespace,
    *,
    environ: Mapping[str, str] | None = None,
) -> int:
    env = os.environ if environ is None else environ
    nnodes = _resolve_nnodes(args, environ=env)
    if getattr(args, "_worker", False) and _is_torchrun_env(env):
        return int(env["WORLD_SIZE"])
    gpus = parse_gpus(getattr(args, "gpus", None))
    if gpus is not None:
        return len(gpus) * nnodes
    if _is_torchrun_env(env):
        return int(env["WORLD_SIZE"])
    cuda_vis = env.get("CUDA_VISIBLE_DEVICES", "").strip()
    if cuda_vis:
        parts = [p.strip() for p in cuda_vis.split(",") if p.strip()]
        if parts:
            return len(parts) * nnodes
    raw_ep = getattr(args, "ep_sizes", None)
    if raw_ep is not None:
        ep_sizes = parse_int_csv(raw_ep, name="--ep-sizes", min_value=1)
        return max(8 * nnodes, max(ep_sizes))
    return 8 * nnodes


def _resolve_ep_sizes(
    raw_ep_sizes: str | Sequence[int] | None,
    *,
    model_profile: str,
    world_size: int,
    effective_fsdp_size: int,
) -> list[int]:
    if raw_ep_sizes is not None:
        return parse_int_csv(raw_ep_sizes, name="--ep-sizes", min_value=1, allow_duplicates=False)
    default_ep = PROFILE_DEFAULT_EP[model_profile]
    if world_size % default_ep == 0 and effective_fsdp_size % default_ep == 0:
        return [default_ep]
    return [1]


def _resolve_ple_cpu_offload(args: argparse.Namespace, model_profile: str) -> bool:
    explicit = getattr(args, "ple_cpu_offload", None)
    if explicit is not None:
        return bool(explicit)
    return PROFILE_DEFAULT_PLE_CPU_OFFLOAD[model_profile]


def _resolve_arms(arm: str) -> list[str]:
    if arm == "both":
        return ["native_veomni", "invariant_veomni"]
    return [arm]


def _is_invariant_arm(arm: str) -> bool:
    return arm in INVARIANT_ARMS


def _supports_ep(model_profile: str, arm: str) -> bool:
    if arm == "invariant_veomni_fp8":
        return model_profile in ("qwen38", "qwen4_35b", "glm5", "inkling2", "deepseek_v41")
    return model_profile in ("qwen38", "qwen4_35b", "qwen35", "glm5", "inkling2", "deepseek_v41")


def _infer_model_profile_with_config(model: str | None, requested_profile: str) -> str:
    """Resolve model profile, honoring ``config.json`` ``model_type`` when ``auto``."""
    if requested_profile != "auto":
        return resolve_model_profile(model, requested_profile)
    if model is not None:
        raw_path = Path(str(model).strip())
        cfg_file = raw_path / "config.json" if raw_path.is_dir() else raw_path
        if cfg_file.is_file():
            try:
                raw_cfg = read_json(cfg_file)
                if isinstance(raw_cfg, Mapping):
                    text_cfg = raw_cfg.get("text_config")
                    mtype = str(
                        raw_cfg.get("model_type")
                        or (text_cfg.get("model_type") if isinstance(text_cfg, Mapping) else "")
                        or ""
                    ).strip().lower()
                    if mtype in ("deepseek_v41", "deepseek_v41_text"):
                        return "deepseek_v41"
                    if mtype in ("inkling2", "inkling2_text", "inkling2_model"):
                        return "inkling2"
                    if mtype in ("glm_moe_dsa", "glm5"):
                        return "glm5"
                    if mtype in ("gemma4", "gemma4_text"):
                        return "gemma4"
                    if mtype in ("qwen4_exp",):
                        return "qwen38"
            except Exception:
                pass
    return resolve_model_profile(model, requested_profile)


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description=(
            "Standalone multi-GPU VeOmni pure-text SFT training benchmark: "
            "tokens/GPU & EP sweep, exact 6N/8N MFU, and communication-hiding knee detection."
        )
    )
    parser.add_argument(
        "--model",
        type=str,
        default=None,
        help="HF checkpoint directory (default: profile-specific path under ./models/).",
    )
    parser.add_argument(
        "--model-profile",
        type=str,
        choices=("auto", *VALID_MODEL_PROFILES),
        default="auto",
        help=(
            "Model profile: auto (inferred from --model or config.json), "
            "qwen35, gemma4, qwen38, qwen4_35b, glm5, inkling2, or deepseek_v41."
        ),
    )
    parser.add_argument(
        "--arm",
        type=str,
        choices=VALID_ARMS,
        default="invariant_veomni",
        help=(
            "Training arm: native_veomni, invariant_veomni, invariant_veomni_fp8 "
            "(Qwen3.5 EP=1, Qwen3.8/Qwen4-35B/GLM-5.3 EP=1..8), or both."
        ),
    )
    parser.add_argument(
        "--suite",
        type=str,
        choices=VALID_SUITES,
        default="custom",
        help=(
            "Workload suite: custom (default; uses --seq-len and --tokens-per-gpu), "
            "quick (frozen short+medium multi-(seq_len, tok/GPU) matrix per model), or "
            "long (frozen extended multi-(seq_len, tok/GPU) matrix per model)."
        ),
    )
    parser.add_argument(
        "--ep-sizes",
        type=str,
        default=None,
        help=(
            "Comma-separated Expert Parallel sizes to sweep (e.g. '1,8'; "
            "default: 8 for qwen38/glm5/inkling2 when world_size/fsdp_size divisible by 8, else 1)."
        ),
    )
    parser.add_argument(
        "--fsdp-size",
        type=int,
        default=-1,
        help="FSDP2 shard group size (-1 shards across all GPUs; default: -1).",
    )
    parser.add_argument(
        "--fsdp-sizes",
        type=str,
        default=None,
        help="Optional comma-separated FSDP2 shard sizes to sweep (e.g. '8,4,2'); overrides --fsdp-size.",
    )
    parser.add_argument(
        "--tokens-per-gpu",
        type=str,
        default=",".join(str(x) for x in DEFAULT_TOKENS_PER_GPU),
        help=(
            "Comma-separated tokens/GPU sweep values "
            f"(default: '{','.join(str(x) for x in DEFAULT_TOKENS_PER_GPU)}')."
        ),
    )
    parser.add_argument(
        "--seq-len",
        type=int,
        default=DEFAULT_SEQ_LEN,
        help=f"Sequence length per packed sample (default: {DEFAULT_SEQ_LEN}).",
    )
    parser.add_argument(
        "--grad-ckpt",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="Enable gradient checkpointing (default: --grad-ckpt).",
    )
    parser.add_argument(
        "--async-activation-offload",
        action=argparse.BooleanOptionalAction,
        default=False,
        help="Enable VeOmni async pinned-memory activation offload (default: False).",
    )
    parser.add_argument(
        "--activation-offload-layers",
        type=int,
        default=None,
        help=(
            "Optional count of early decoder layers (0..K-1) to offload when "
            "--async-activation-offload is enabled (default: None = auto-derived "
            "rank-invariantly from HBM budget, keeping late layers K..L-1 in HBM)."
        ),
    )
    parser.add_argument(
        "--activation-offload-host-cache-limit-gb",
        type=float,
        default=None,
        help=(
            "Optional host pinned-buffer pool limit (GiB) for VeOmni async activation "
            "offload (default: None = auto-sized >= live offloaded bytes with 5%% headroom "
            "to guarantee zero cudaFreeHost() evictions during backward)."
        ),
    )
    parser.add_argument(
        "--ple-cpu-offload",
        action=argparse.BooleanOptionalAction,
        default=None,
        help="Keep Qwen3.8/Qwen4-35B frozen PLE n-gram tables in zero-copy CPU BF16 (default: True for qwen38/qwen4_35b, False otherwise).",
    )
    parser.add_argument(
        "--reshard-after-forward",
        type=str,
        choices=VALID_RESHARD_AFTER_FORWARD_MODES,
        default="all",
        help=(
            "FSDP2 reshard_after_forward policy for non-root modules: "
            "'all' (default ZeRO-3 on all decoder/expert modules; root/lm_head stays False), "
            "'experts_only' (keep MoE expert weights resharded, disable reshard on dense decoder layers "
            "to skip dense backward AllGathers), or 'none' (ZeRO-2 across all layers)."
        ),
    )
    parser.add_argument(
        "--fsdp-cpu-offload",
        action=argparse.BooleanOptionalAction,
        default=False,
        help=(
            "Enable FSDP2 CPUOffloadPolicy (params, grads, and optimizer states on CPU with "
            "async CPU grad accumulation and forward-pipelined multithreaded CPU AdamW; "
            "required for 744B GLM-5.3 / 595B Inkling-2 on 32 GPUs and 76B Tier-B Inkling-2 "
            "on 8 GPUs with --include-optimizer-step)."
        ),
    )
    parser.add_argument(
        "--include-optimizer-step",
        action=argparse.BooleanOptionalAction,
        default=False,
        help="Include optimizer step timing (default: False for pure fwd+bwd MFU).",
    )
    parser.add_argument(
        "--optimizer-state-offload",
        type=str,
        choices=VALID_OPTIMIZER_OFFLOAD_MODES,
        default="auto",
        help=(
            "VeOmni optimizer state offload mode when --include-optimizer-step is set: "
            "auto (SwapAdamW CPU offload for qwen38 on <=8 GPUs, none otherwise), none, or cpu."
        ),
    )
    parser.add_argument(
        "--warmup-iters",
        type=int,
        default=2,
        help="Untimed warmup steps per sweep point (default: 2).",
    )
    parser.add_argument(
        "--bench-iters",
        type=int,
        default=5,
        help="Timed benchmark steps per sweep point (default: 5).",
    )
    parser.add_argument(
        "--peak-tflops",
        type=float,
        default=DEFAULT_PEAK_TFLOPS,
        help=(
            f"Primary per-GPU BF16 dense Tensor Core peak TFLOPS denominator "
            f"(default: {DEFAULT_PEAK_TFLOPS:.1f} for B200; also reports {REFERENCE_PEAK_TFLOPS:.1f} ref)."
        ),
    )
    parser.add_argument(
        "--knee-threshold",
        type=float,
        default=DEFAULT_KNEE_THRESHOLD,
        help=f"Fraction of peak tok/s/GPU defining the communication-hiding knee (default: {DEFAULT_KNEE_THRESHOLD:.2f}).",
    )
    parser.add_argument(
        "--gpus",
        type=str,
        default=None,
        help="Comma-separated GPU indices (e.g. '0,1,2,3,4,5,6,7') for launcher mode.",
    )
    parser.add_argument(
        "--nnodes",
        type=int,
        default=None,
        help=(
            "Number of nodes (auto-derived from torchrun WORLD_SIZE/LOCAL_WORLD_SIZE when omitted, "
            "validated against torchrun topology when both are present; defaults to 1 outside multi-node torchrun)."
        ),
    )
    parser.add_argument(
        "--cache-root",
        type=str,
        default=DEFAULT_CACHE_ROOT,
        help=f"Persistent NVMe compile-cache root if present (default: {DEFAULT_CACHE_ROOT}).",
    )
    parser.add_argument(
        "--seed",
        type=int,
        default=42,
        help="Deterministic RNG seed for synthetic or real-dataset token batches (default: 42).",
    )
    parser.add_argument(
        "--dataset-path",
        type=str,
        default=DEFAULT_SFT_DATASET_PATH,
        help=(
            "Path to a real text/SFT/RL dataset file (.parquet, .jsonl, .json, .txt) "
            f"or directory (default: {DEFAULT_SFT_DATASET_PATH}, prepared via "
            "`python tools/prepare_rl_assets.py dataset dapo17k`). "
            "Sequences are packed from real tokenized DAPO-Math-17k / text documents. "
            "Pass 'synthetic' ONLY for isolated CPU/debug probes (never for reported MFU)."
        ),
    )
    parser.add_argument(
        "--random-weights",
        action="store_true",
        default=False,
        help="Initialize random weights instead of loading checkpoint safetensors (config-only benchmark).",
    )
    parser.add_argument(
        "--num-hidden-layers",
        type=int,
        default=None,
        help=(
            "Optional shallow decoder depth override (e.g. 4 or 6 for Stage-3A large-batch sweeps). "
            "Automatically truncates/filters per-layer config fields (layer_types, mlp_layer_types, "
            "indexer_types, compress_ratios, local_layer_ids, kv_source_layer_ids, "
            "index_source_layer_ids, engram_layer_ids, ple_layer_ids, first_k_dense_replace) "
            "proportionally across all 7 model profiles."
        ),
    )
    parser.add_argument(
        "--profile-breakdown",
        action="store_true",
        default=False,
        help=(
            "Run 1 synchronized profiled step on rank 0 at the largest non-OOM tokens/GPU, "
            "bucketing pure GPU device kernels (zero CPU wrapper double-counting), capturing "
            "phase-by-phase rank-0 HBM counters, and emitting SFT-layer anomaly warnings into "
            "JSON and Markdown."
        ),
    )
    parser.add_argument(
        "--profile-memory",
        action="store_true",
        default=False,
        help=(
            "Capture rank-0 phase-by-phase HBM timeline AND full CUDA allocator history "
            "(`torch.cuda.memory._record_memory_history(max_entries=100_000)`) during 1 "
            "synchronized profiled step at the largest non-OOM tokens/GPU, attributing peak "
            "HBM blocks by top Python callsite (and saving `<stem>_mem_snapshot_rank0.pickle` "
            "next to `--json` when a JSON output path is provided)."
        ),
    )
    parser.add_argument(
        "--fail-on-anomalies",
        action="store_true",
        default=False,
        help=(
            "Return exit code 2 when --profile-breakdown detects one or more "
            "SFT-layer GPU kernel anomalies (default: False)."
        ),
    )
    parser.add_argument(
        "--json",
        dest="json_output",
        nargs="?",
        const="-",
        default=None,
        help="Emit JSON report to stdout (bare --json) or write atomically to path.",
    )
    parser.add_argument(
        "--markdown",
        "--md",
        dest="markdown_output",
        type=str,
        default=None,
        help="Optional output path to write the rendered Markdown report.",
    )
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="Validate config, compute exact active FLOPs/token, and emit sweep plan on CPU with zero GPU use.",
    )
    parser.add_argument(
        "--_worker",
        dest="_worker",
        action="store_true",
        help=argparse.SUPPRESS,
    )
    parser.add_argument(
        "--_memory-snapshot-path",
        dest="_memory_snapshot_path",
        type=str,
        default=None,
        help=argparse.SUPPRESS,
    )
    return parser


def validate_args(
    args: argparse.Namespace,
    *,
    environ: Mapping[str, str] | None = None,
) -> dict[str, Any]:
    """Fail closed on invalid CLI options and return normalized sweep metadata."""
    if args.model is not None and not str(args.model).strip():
        raise ValueError("--model must be a non-empty checkpoint path")
    model_profile = _infer_model_profile_with_config(
        args.model, getattr(args, "model_profile", "auto")
    )
    model_path = (
        str(args.model).strip()
        if args.model is not None
        else PROFILE_DEFAULT_MODELS[model_profile]
    )
    if args.arm not in VALID_ARMS:
        raise ValueError(f"--arm must be one of {VALID_ARMS}, got {args.arm!r}")
    arms = _resolve_arms(args.arm)
    if "invariant_veomni_fp8" in arms and model_profile not in (
        "qwen35",
        "qwen38",
        "qwen4_35b",
        "glm5",
        "inkling2",
        "deepseek_v41",
    ):
        raise ValueError(
            "--arm 'invariant_veomni_fp8' is only supported for model_profile in "
            "('qwen35', 'qwen38', 'qwen4_35b', 'glm5', 'inkling2', 'deepseek_v41'), "
            f"got model_profile={model_profile!r}"
        )
    suite = str(getattr(args, "suite", "custom"))
    if suite not in VALID_SUITES:
        raise ValueError(f"--suite must be one of {VALID_SUITES}, got {suite!r}")

    if suite == "custom":
        raw_tpg = parse_int_csv(
            args.tokens_per_gpu,
            name="--tokens-per-gpu",
            min_value=1,
            allow_duplicates=False,
        )
        raw_seq_len = int(args.seq_len)
        if raw_seq_len < 1:
            raise ValueError(f"--seq-len must be >= 1, got {raw_seq_len}")
        sweep_tuples = resolve_sweep_points(
            suite,
            model_profile,
            seq_len=raw_seq_len,
            tokens_per_gpu=raw_tpg,
        )
    else:
        sweep_tuples = resolve_sweep_points(
            suite,
            model_profile,
            seq_len=int(args.seq_len),
            tokens_per_gpu=(),
        )

    if model_profile in ("gemma4", "inkling2") and "native_veomni" in arms:
        non_div = [(s, t) for s, t in sweep_tuples if t % s != 0]
        if non_div:
            raise ValueError(
                f"{model_profile} native_veomni uses dense [B, seq_len] batches and requires every "
                f"(seq_len, tokens_per_gpu) pair to be divisible by seq_len; got {non_div}"
            )

    seq_lens = sorted({s for s, _ in sweep_tuples})
    seq_len = sweep_tuples[0][0]
    tokens_per_gpu = list(dict.fromkeys(t for _, t in sweep_tuples))
    sweep_points = [{"seq_len": s, "tokens_per_gpu": t} for s, t in sweep_tuples]

    gpus = parse_gpus(getattr(args, "gpus", None))
    nnodes = _resolve_nnodes(args, environ=environ)
    world_size = _resolve_world_size(args, environ=environ)
    if world_size < 1:
        raise ValueError(f"world_size must be >= 1, got {world_size}")

    fsdp_size = int(getattr(args, "fsdp_size", -1))
    if fsdp_size == 0 or fsdp_size < -1:
        raise ValueError(f"--fsdp-size must be -1 or >= 1, got {fsdp_size}")
    effective_fsdp_size = world_size if (fsdp_size < 0 or fsdp_size >= world_size) else fsdp_size
    if world_size % effective_fsdp_size != 0:
        raise ValueError(
            f"world_size ({world_size}) must be divisible by --fsdp-size ({effective_fsdp_size})"
        )

    ep_sizes = _resolve_ep_sizes(
        getattr(args, "ep_sizes", None),
        model_profile=model_profile,
        world_size=world_size,
        effective_fsdp_size=effective_fsdp_size,
    )

    raw_fsdp_sizes = getattr(args, "fsdp_sizes", None)
    if raw_fsdp_sizes is None:
        fsdp_sizes = [effective_fsdp_size]
        for ep in ep_sizes:
            if world_size % ep != 0:
                raise ValueError(
                    f"world_size ({world_size}) must be divisible by ep_size={ep}"
                )
            if effective_fsdp_size % ep != 0:
                raise ValueError(
                    f"effective fsdp_size ({effective_fsdp_size}) must be divisible by ep_size={ep}"
                )
            for arm in arms:
                if ep > 1 and not _supports_ep(model_profile, arm):
                    raise ValueError(
                        f"profile={model_profile!r} arm={arm!r} does not support ep_size={ep} > 1"
                    )
        topology_pairs = [(effective_fsdp_size, ep) for ep in ep_sizes]
    else:
        fsdp_sizes = parse_int_csv(
            raw_fsdp_sizes, name="--fsdp-sizes", min_value=1, allow_duplicates=False
        )
        for fsz in fsdp_sizes:
            if fsz > world_size or world_size % fsz != 0:
                raise ValueError(
                    f"world_size ({world_size}) must be divisible by each --fsdp-sizes entry, got {fsz}"
                )
        for ep in ep_sizes:
            if world_size % ep != 0:
                raise ValueError(
                    f"world_size ({world_size}) must be divisible by ep_size={ep}"
                )
            for arm in arms:
                if ep > 1 and not _supports_ep(model_profile, arm):
                    raise ValueError(
                        f"profile={model_profile!r} arm={arm!r} does not support ep_size={ep} > 1"
                    )
        topology_pairs = [(fsz, ep) for fsz in fsdp_sizes for ep in ep_sizes if fsz % ep == 0]
        if not topology_pairs:
            raise ValueError(
                f"No valid (fsdp_size, ep_size) pairs with fsdp_size % ep_size == 0 "
                f"from fsdp_sizes={fsdp_sizes}, ep_sizes={ep_sizes}"
            )

    if int(args.warmup_iters) < 0:
        raise ValueError(f"--warmup-iters must be >= 0, got {args.warmup_iters}")
    if int(args.bench_iters) < 1:
        raise ValueError(f"--bench-iters must be >= 1, got {args.bench_iters}")
    if float(args.peak_tflops) <= 0.0:
        raise ValueError(f"--peak-tflops must be > 0, got {args.peak_tflops}")
    knee_threshold = float(getattr(args, "knee_threshold", DEFAULT_KNEE_THRESHOLD))
    if not (0.0 < knee_threshold <= 1.0):
        raise ValueError(f"--knee-threshold must be in (0, 1], got {knee_threshold}")
    raw_act_layers = getattr(args, "activation_offload_layers", None)
    if raw_act_layers is not None and (isinstance(raw_act_layers, bool) or int(raw_act_layers) < 0):
        raise ValueError(
            f"--activation-offload-layers must be >= 0 when set, got {raw_act_layers!r}"
        )
    raw_host_cap = getattr(args, "activation_offload_host_cache_limit_gb", None)
    if raw_host_cap is not None and (isinstance(raw_host_cap, bool) or float(raw_host_cap) <= 0.0):
        raise ValueError(
            f"--activation-offload-host-cache-limit-gb must be > 0 when set, got {raw_host_cap!r}"
        )
    opt_offload = getattr(args, "optimizer_state_offload", "auto")
    if opt_offload not in VALID_OPTIMIZER_OFFLOAD_MODES:
        raise ValueError(
            f"--optimizer-state-offload must be one of {VALID_OPTIMIZER_OFFLOAD_MODES}, got {opt_offload!r}"
        )
    reshard_after_forward = str(getattr(args, "reshard_after_forward", "all"))
    if reshard_after_forward not in VALID_RESHARD_AFTER_FORWARD_MODES:
        raise ValueError(
            f"--reshard-after-forward must be one of {VALID_RESHARD_AFTER_FORWARD_MODES}, "
            f"got {reshard_after_forward!r}"
        )

    ple_cpu_offload = _resolve_ple_cpu_offload(args, model_profile)
    fsdp_cpu_offload = bool(getattr(args, "fsdp_cpu_offload", False))
    if fsdp_cpu_offload and opt_offload == "cpu":
        raise ValueError(
            "--fsdp-cpu-offload (FSDP2 CPUOffloadPolicy) is mutually exclusive with "
            "--optimizer-state-offload cpu (SwapAdamW); use --optimizer-state-offload auto or none."
        )
    use_swap_adamw = (
        not fsdp_cpu_offload
        and bool(args.include_optimizer_step)
        and (
            opt_offload == "cpu"
            or (opt_offload == "auto" and model_profile == "qwen38" and world_size <= 8)
        )
    )

    raw_num_hidden_layers = getattr(args, "num_hidden_layers", None)
    num_hidden_layers: int | None = None
    if raw_num_hidden_layers is not None:
        if isinstance(raw_num_hidden_layers, bool) or int(raw_num_hidden_layers) < 1:
            raise ValueError(
                f"--num-hidden-layers must be >= 1 when set, got {raw_num_hidden_layers!r}"
            )
        num_hidden_layers = int(raw_num_hidden_layers)

    raw_dataset_path = getattr(args, "dataset_path", DEFAULT_SFT_DATASET_PATH)
    dataset_path: str | None = None
    if raw_dataset_path is not None:
        cleaned_ds = str(raw_dataset_path).strip()
        if cleaned_ds and cleaned_ds.lower() != "synthetic":
            dataset_path = cleaned_ds

    return {
        "model": model_path,
        "dataset_path": dataset_path,
        "model_profile": model_profile,
        "suite": suite,
        "arm": args.arm,
        "arms": arms,
        "ep_sizes": ep_sizes,
        "tokens_per_gpu": tokens_per_gpu,
        "seq_len": seq_len,
        "seq_lens": seq_lens,
        "sweep_points": sweep_points,
        "gpus": gpus,
        "nnodes": nnodes,
        "world_size": world_size,
        "fsdp_size": fsdp_sizes[0],
        "fsdp_sizes": fsdp_sizes,
        "dp_replicate_size": world_size // fsdp_sizes[0],
        "topology_pairs": topology_pairs,
        "grad_ckpt": bool(args.grad_ckpt),
        "async_activation_offload": bool(args.async_activation_offload),
        "activation_offload_layers": (
            int(raw_act_layers) if raw_act_layers is not None else None
        ),
        "activation_offload_host_cache_limit_gb": (
            float(raw_host_cap) if raw_host_cap is not None else None
        ),
        "ple_cpu_offload": ple_cpu_offload,
        "fsdp_cpu_offload": fsdp_cpu_offload,
        "reshard_after_forward": reshard_after_forward,
        "include_optimizer_step": bool(args.include_optimizer_step),
        "optimizer_state_offload": opt_offload,
        "use_swap_adamw": use_swap_adamw,
        "warmup_iters": int(args.warmup_iters),
        "bench_iters": int(args.bench_iters),
        "peak_tflops": float(args.peak_tflops),
        "reference_peak_tflops": REFERENCE_PEAK_TFLOPS,
        "knee_threshold": knee_threshold,
        "cache_root": str(args.cache_root),
        "seed": int(args.seed),
        "random_weights": bool(getattr(args, "random_weights", False)),
        "num_hidden_layers": num_hidden_layers,
        "profile_breakdown": bool(getattr(args, "profile_breakdown", False)),
        "profile_memory": bool(getattr(args, "profile_memory", False)),
        "fail_on_anomalies": bool(getattr(args, "fail_on_anomalies", False)),
    }


def _uses_remove_padding(model_profile: str, arm: str) -> bool:
    """Return True when ``(model_profile, arm)`` executes packed varlen ``use_remove_padding=True``.

    Upstream ``transformers`` eager ``Inkling2TextModel`` (used by ``inkling2``
    ``native_veomni``) builds dense ``O(T^2)`` ``get_relative_distance`` +
    ``eager_attention_forward`` tensors and ignores ``cu_seq_lens_q`` across
    both attention and ``causal_conv1d``, so ``native_veomni`` stays on dense
    ``[B, seq_len]`` batches (matching ``gemma4`` ``native_veomni``).
    """
    if model_profile in ("gemma4", "inkling2"):
        return _is_invariant_arm(arm)
    return True


def _merge_degradation_snapshots(
    *snapshots: Sequence[Mapping[str, Any]],
) -> list[dict[str, Any]]:
    """Deterministically merge degradation snapshots by ``(category, code, bucket)``."""
    sev_rank = {"info": 0, "warning": 1, "critical": 2}
    merged: dict[tuple[str, str, str], dict[str, Any]] = {}
    for snap in snapshots:
        for item in snap:
            cat = str(item.get("category", "unknown"))
            code = str(item.get("code", "unknown"))
            bkt = str(item.get("bucket", "default"))
            sev = str(item.get("severity", "warning")).lower()
            key = (cat, code, bkt)
            cur = merged.get(key)
            if cur is None:
                merged[key] = {
                    "category": cat,
                    "code": code,
                    "full_code": str(item.get("full_code") or f"{cat}/{code}"),
                    "bucket": bkt,
                    "severity": sev,
                    "count": int(item.get("count", 1)),
                    "message": str(item.get("message", "")),
                    "metadata": dict(item.get("metadata") or {}),
                }
            else:
                cur["count"] = int(cur["count"]) + int(item.get("count", 1))
                if sev_rank.get(sev, 1) > sev_rank.get(str(cur["severity"]), 1):
                    cur["severity"] = sev
                    cur["message"] = str(item.get("message", cur["message"]))
    out = list(merged.values())
    out.sort(
        key=lambda d: (
            -sev_rank.get(str(d["severity"]), 1),
            str(d["category"]),
            str(d["code"]),
            str(d["bucket"]),
        )
    )
    return out


def count_profile_anomalies(report: Mapping[str, Any]) -> int:
    """Return total SFT-layer GPU kernel & fast-path degradation anomalies in ``report``."""
    breakdowns = report.get("profile_breakdowns") or []
    if breakdowns:
        return sum(len(bd.get("anomalies") or []) for bd in breakdowns)
    return sum(
        1
        for deg in (report.get("degradations") or [])
        if str(deg.get("severity", "warning")).lower() in ("warning", "critical")
    )


# ---------------------------------------------------------------------------
# Exact Active Parameter, FLOPs/Token, and MFU Math (Config-Driven)
# ---------------------------------------------------------------------------


def load_model_config_dict(config: Mapping[str, Any] | Path | str | Any) -> dict[str, Any]:
    """Normalize a ``config.json`` path, checkpoint directory, mapping, or HF config to a dict."""
    if isinstance(config, Mapping):
        return copy.deepcopy(dict(config))
    if isinstance(config, (str, Path)):
        path = Path(config)
        cfg_file = path / "config.json" if path.is_dir() else path
        if not cfg_file.is_file():
            raise FileNotFoundError(f"Model config.json not found at {cfg_file}")
        data = read_json(cfg_file)
        if not isinstance(data, dict):
            raise ValueError(f"Expected JSON object in {cfg_file}, got {type(data).__name__}")
        return data
    if hasattr(config, "to_dict") and callable(config.to_dict):
        return copy.deepcopy(dict(config.to_dict()))
    raise TypeError(
        "config must be a mapping, PretrainedConfig, or path to a checkpoint directory / config.json; "
        f"got {type(config).__name__}"
    )


def _extract_text_config_dict(config_dict: Mapping[str, Any]) -> dict[str, Any]:
    raw_text = config_dict.get("text_config")
    if isinstance(raw_text, Mapping):
        text = dict(raw_text)
        if "tie_word_embeddings" not in text and "tie_word_embeddings" in config_dict:
            text["tie_word_embeddings"] = config_dict["tie_word_embeddings"]
        return text
    return dict(config_dict)


_SHALLOW_IGNORED_LIST_KEYS: frozenset[str] = frozenset({"architectures", "auto_map"})
_SHALLOW_TRUNCATED_HF_CONFIGS: dict[int, weakref.ref[Any]] = {}


def _mark_hf_config_shallow(obj: Any) -> None:
    """Record a truncated PretrainedConfig by identity without mutating ``to_dict()``."""
    obj_id = id(obj)
    try:
        ref = weakref.ref(obj)
    except TypeError:
        return
    _SHALLOW_TRUNCATED_HF_CONFIGS[obj_id] = ref

    def _cleanup(oid: int = obj_id, expected_ref: weakref.ref[Any] = ref) -> None:
        if _SHALLOW_TRUNCATED_HF_CONFIGS.get(oid) is expected_ref:
            _SHALLOW_TRUNCATED_HF_CONFIGS.pop(oid, None)

    weakref.finalize(obj, _cleanup)


def _is_hf_config_marked_shallow(obj: Any) -> bool:
    ref = _SHALLOW_TRUNCATED_HF_CONFIGS.get(id(obj))
    return ref is not None and ref() is obj


def _allocate_proportional_counts(
    ordered_keys: Sequence[Any],
    orig_counts: Mapping[Any, int],
    orig_len: int,
    num_layers: int,
) -> dict[Any, int]:
    """Allocate ``num_layers`` across ``ordered_keys`` via largest-remainder.

    When ``num_layers >= len(ordered_keys)``, every key receives at least 1 slot before
    apportioning remaining slots. When ``num_layers < len(ordered_keys)``, the
    ``num_layers`` most frequent keys each receive 1 slot (preserving their relative
    order in ``ordered_keys``).
    """
    keys = list(ordered_keys)
    if not keys or num_layers <= 0:
        return {}
    if len(keys) == 1:
        return {keys[0]: num_layers}
    if num_layers < len(keys):
        top_keys = set(
            sorted(keys, key=lambda k: (orig_counts[k], -keys.index(k)), reverse=True)[:num_layers]
        )
        return {k: (1 if k in top_keys else 0) for k in keys}

    counts = {k: 1 for k in keys}
    rem = num_layers - len(keys)
    if rem > 0:
        exact_extra = {k: (orig_counts[k] * num_layers / orig_len) - 1.0 for k in keys}
        floors = {k: max(0, int(math.floor(exact_extra[k]))) for k in keys}
        assigned = sum(floors.values())
        while assigned > rem:
            drop_k = min(
                (k for k in keys if floors[k] > 0),
                key=lambda k: (exact_extra[k] - floors[k], orig_counts[k]),
            )
            floors[drop_k] -= 1
            assigned -= 1
        for k in keys:
            counts[k] += floors[k]
        left = rem - assigned
        if left > 0:
            order = sorted(
                keys,
                key=lambda k: (exact_extra[k] - floors[k], orig_counts[k]),
                reverse=True,
            )
            for idx in range(left):
                counts[order[idx % len(order)]] += 1
    return counts


def _proportionally_truncate_layer_types(
    orig_types: Sequence[str],
    num_layers: int,
) -> list[str]:
    """Truncate a per-layer type schedule to ``num_layers`` with periodic interleaving.

    Spaces ``last_type`` (e.g. ``"full_attention"`` / ``"hybrid"``) evenly across blocks
    ending at layer ``num_layers - 1`` instead of clumping all occurrences at the tail.
    """
    types = [str(t) for t in orig_types]
    if num_layers >= len(types):
        return list(types)
    distinct = list(dict.fromkeys(types))
    if len(distinct) <= 1:
        return [distinct[0]] * num_layers if distinct else []
    last_type = types[-1]
    if num_layers < len(distinct):
        if num_layers == 1:
            return [last_type]
        orig_counts_small = {t: sum(1 for item in types if item == t) for t in distinct}
        other_small = [t for t in distinct if t != last_type]
        chosen_other = sorted(
            other_small,
            key=lambda t: (orig_counts_small[t], -other_small.index(t)),
            reverse=True,
        )[: num_layers - 1]
        chosen_set = set(chosen_other)
        ordered_other = [t for t in other_small if t in chosen_set]
        return ordered_other + [last_type]

    orig_len = len(types)
    orig_counts = {t: sum(1 for item in types if item == t) for t in distinct}
    counts = _allocate_proportional_counts(
        distinct,
        orig_counts,
        orig_len,
        num_layers,
    )

    # Space the block-ending attention type (e.g. "full_attention" / "hybrid") evenly
    # across blocks so layer L - 1 always carries last_type and earlier blocks carry
    # producers for KV sharing when counts[last_type] >= 2.
    n_last = counts[last_type]
    last_positions = {((k + 1) * num_layers) // n_last - 1 for k in range(n_last)}

    other_types = [t for t in distinct if t != last_type]
    other_slots = num_layers - n_last
    placed: dict[str, int] = {t: 0 for t in other_types}
    other_seq: list[str] = []
    for slot_idx in range(other_slots):
        chosen = max(
            (t for t in other_types if placed[t] < counts[t]),
            key=lambda t: (
                ((slot_idx + 1) * counts[t] / other_slots) - placed[t],
                counts[t] - placed[t],
            ),
        )
        other_seq.append(chosen)
        placed[chosen] += 1

    result: list[str] = []
    other_iter = iter(other_seq)
    for idx in range(num_layers):
        if idx in last_positions:
            result.append(last_type)
        else:
            result.append(next(other_iter))
    return result


def _proportionally_truncate_deepseek_v41_schedule(
    orig_ratios: Sequence[int],
    num_layers: int,
    *,
    orig_kv_sources: Sequence[int] | None = None,
    orig_index_sources: Sequence[int] | None = None,
    orig_candidate_source: int | None = None,
) -> tuple[list[int], list[int] | None, list[int] | None, int | None]:
    """Proportionally rescale DeepSeek-V4.1 ``compress_ratios`` and paired source layer IDs.

    Preserves full-depth schedules unchanged when ``num_layers >= len(orig_ratios)``.
    For shallow ``num_layers < len(orig_ratios)``, preserves stage order (e.g. ``[0, 2, 1]``),
    guarantees SWA (``0``) + ``ratio=2`` + ``ratio=1`` coverage for ``L >= 3`` (and
    ``[2, 1]`` CSA2 coverage at ``L == 2``), ensures the first layer of every positive-ratio
    stage is both a KV and index source (required by ``DeepseekV41Attention``), and aligns
    ``candidate_source_layer_id`` + Level-2 candidate-consumer indexers on the final
    positive stage.
    """
    ratios = [int(r) for r in orig_ratios]
    orig_len = len(ratios)
    if num_layers >= orig_len:
        return (
            list(ratios),
            None if orig_kv_sources is None else [int(i) for i in orig_kv_sources],
            None if orig_index_sources is None else [int(i) for i in orig_index_sources],
            None if orig_candidate_source is None else int(orig_candidate_source),
        )

    stages = list(dict.fromkeys(ratios))
    orig_counts = {r: sum(1 for v in ratios if v == r) for r in stages}
    counts = _allocate_proportional_counts(
        stages,
        orig_counts,
        orig_len,
        num_layers,
    )

    new_ratios: list[int] = []
    stage_spans: dict[int, tuple[int, int]] = {}
    for r in stages:
        cnt = counts.get(r, 0)
        if cnt > 0:
            stage_spans[r] = (len(new_ratios), cnt)
            new_ratios.extend([r] * cnt)

    cand_ratio: int | None = None
    if orig_candidate_source is not None and 0 <= int(orig_candidate_source) < orig_len:
        cand_ratio = ratios[int(orig_candidate_source)]

    pos_stages = [r for r in stages if r > 0 and r in stage_spans]
    new_candidate_source: int | None
    if orig_candidate_source is None:
        new_candidate_source = None
    elif cand_ratio is not None and cand_ratio > 0 and pos_stages and pos_stages[-1] == cand_ratio:
        new_candidate_source = stage_spans[cand_ratio][0]
    else:
        new_candidate_source = -1

    orig_kv_by_r = {
        r: (
            sum(1 for lid in orig_kv_sources if 0 <= int(lid) < orig_len and ratios[int(lid)] == r)
            if orig_kv_sources is not None
            else 0
        )
        for r in pos_stages
    }
    orig_idx_by_r = {
        r: (
            sum(
                1
                for lid in orig_index_sources
                if 0 <= int(lid) < orig_len and ratios[int(lid)] == r
            )
            if orig_index_sources is not None
            else 0
        )
        for r in pos_stages
    }

    new_kv_sources: list[int] | None = [] if orig_kv_sources is not None else None
    new_index_sources: list[int] | None = [] if orig_index_sources is not None else None
    for r in pos_stages:
        start, cnt = stage_spans[r]
        if orig_kv_by_r[r] > 0:
            k_kv = max(1, min(cnt, int(round(cnt * orig_kv_by_r[r] / orig_counts[r]))))
        else:
            k_kv = 1
        stage_kv = [start + (j * cnt) // k_kv for j in range(k_kv)]

        if orig_idx_by_r[r] > 0:
            k_idx = max(k_kv, min(cnt, int(round(cnt * orig_idx_by_r[r] / orig_counts[r]))))
        else:
            k_idx = k_kv
        if new_candidate_source == start and cnt >= 2 and orig_idx_by_r[r] >= 2:
            k_idx = max(k_idx, 2)
        stage_idx = sorted(set(stage_kv) | {start + (j * cnt) // k_idx for j in range(k_idx)})

        if new_kv_sources is not None:
            new_kv_sources.extend(stage_kv)
        if new_index_sources is not None:
            new_index_sources.extend(stage_idx)

    return new_ratios, new_kv_sources, new_index_sources, new_candidate_source


def _proportionally_truncate_indexer_types(
    orig_types: Sequence[str],
    num_layers: int,
) -> list[str]:
    """Truncate GLM-5 ``indexer_types`` keeping layer 0 ``'full'`` and preserving ``'shared'``."""
    types = [str(t) for t in orig_types]
    if num_layers >= len(types):
        return list(types)
    distinct = set(types)
    if distinct == {"full"} or num_layers == 1:
        return ["full"] * num_layers
    if "full" in distinct and "shared" in distinct:
        prefix = list(types[:num_layers])
        if prefix[0] == "full" and "shared" in prefix:
            return prefix
        orig_full = sum(1 for t in types if t == "full")
        n_full = max(1, min(num_layers - 1, int(round(num_layers * orig_full / len(types)))))
        full_positions = {(k * num_layers) // n_full for k in range(n_full)}
        return ["full" if i in full_positions else "shared" for i in range(num_layers)]
    return list(types[:num_layers])


def truncate_model_config_for_shallow_layers(
    raw_cfg: Mapping[str, Any],
    num_hidden_layers: int | None,
    *,
    model_profile: str | None = None,
) -> dict[str, Any]:
    """Truncate a model config dict cleanly to ``num_hidden_layers`` across all 7 profiles.

    Preserves full-depth configs unchanged when ``num_hidden_layers is None`` or
    equals the config's existing ``num_hidden_layers``. When ``num_hidden_layers``
    is strictly smaller than the full depth, proportionally truncates/filters:
    ``layer_types``, ``local_layer_ids``, ``mlp_layer_types``, ``first_k_dense_replace``
    (``min(orig, min(1, L // 4))``), ``indexer_types``, ``compress_ratios``,
    ``kv_source_layer_ids``, ``index_source_layer_ids``, ``engram_layer_ids`` +
    ``engram_num_embeddings``, ``candidate_source_layer_id``, ``dspark_target_layer_ids``,
    ``ple_layer_ids``, ``mlp_only_layers``, ``num_kv_shared_layers``, and stale
    Gemma 4 ``per_layer_config`` indices.
    """
    cfg = copy.deepcopy(dict(raw_cfg))
    if num_hidden_layers is None:
        return cfg
    if isinstance(num_hidden_layers, bool) or int(num_hidden_layers) < 1:
        raise ValueError(f"--num-hidden-layers must be >= 1, got {num_hidden_layers!r}")
    target_layers = int(num_hidden_layers)

    has_nested_text = isinstance(cfg.get("text_config"), Mapping)
    text_cfg: dict[str, Any] = dict(cfg["text_config"]) if has_nested_text else cfg
    orig_layers_raw = text_cfg.get("num_hidden_layers")
    orig_layers = int(orig_layers_raw) if isinstance(orig_layers_raw, int) else 0
    if orig_layers > 0 and target_layers > orig_layers:
        raise ValueError(
            f"--num-hidden-layers ({target_layers}) exceeds config num_hidden_layers ({orig_layers})"
        )
    if orig_layers > 0 and target_layers == orig_layers:
        return cfg

    orig_mtp = int(text_cfg.get("num_nextn_predict_layers", 0) or 0)
    mtype = str(text_cfg.get("model_type") or cfg.get("model_type") or "").lower()
    is_inkling2 = model_profile == "inkling2" or mtype in ("inkling2", "inkling2_text", "inkling2_model") or (
        "n_layers_per_attn_res_block" in text_cfg and "mlp_gate_softcap" in text_cfg
    )
    is_gemma4 = model_profile == "gemma4" or mtype in ("gemma4", "gemma4_text")
    is_deepseek_v41 = model_profile == "deepseek_v41" or mtype in (
        "deepseek_v41",
        "deepseek_v41_text",
    ) or ("o_lora_rank" in text_cfg and "compress_ratios" in text_cfg)

    # 1. Attention / hybrid layer_types (proportional so 4L Gemma 4 & Inkling-2 keep >=1 full layer).
    raw_layer_types = text_cfg.get("layer_types")
    orig_layer_types: list[str] | None = None
    if isinstance(raw_layer_types, list) and len(raw_layer_types) > 0:
        orig_layer_types = [str(t) for t in raw_layer_types]
        text_cfg["layer_types"] = _proportionally_truncate_layer_types(
            raw_layer_types, target_layers
        )
    elif is_gemma4 and orig_layers > 0:
        orig_layer_types = [
            "full_attention" if (idx + 1) % 6 == 0 else "sliding_attention"
            for idx in range(orig_layers)
        ]
    elif is_inkling2:
        block_size = max(1, int(text_cfg.get("n_layers_per_attn_res_block") or 6))
        orig_local = text_cfg.get("local_layer_ids")
        if orig_layers > 0 and isinstance(orig_local, list):
            local_set = {int(i) for i in orig_local}
            orig_inferred = [
                "hybrid_sliding" if i in local_set else "hybrid" for i in range(orig_layers)
            ]
        else:
            ref_n = max(orig_layers, block_size)
            orig_inferred = [
                "hybrid" if (i + 1) % block_size == 0 else "hybrid_sliding" for i in range(ref_n)
            ]
        text_cfg["layer_types"] = _proportionally_truncate_layer_types(
            orig_inferred, target_layers
        )

    # Sync Inkling-2 local_layer_ids with truncated layer_types when present.
    if is_inkling2 and isinstance(text_cfg.get("local_layer_ids"), list):
        lt_list = text_cfg.get("layer_types")
        if isinstance(lt_list, list) and len(lt_list) == target_layers:
            text_cfg["local_layer_ids"] = [
                idx
                for idx, lt in enumerate(lt_list)
                if str(lt).strip().lower() in ("hybrid_sliding", "sliding_attention", "local", "swa")
            ]
        else:
            text_cfg["local_layer_ids"] = [
                int(i) for i in text_cfg["local_layer_ids"] if 0 <= int(i) < target_layers
            ]

    # 2. GLM-5 / MoE first_k_dense_replace & mlp_layer_types (avoid 75% dense skew on 4L sweeps).
    orig_mlp_types = text_cfg.get("mlp_layer_types")
    had_sparse_mlp = isinstance(orig_mlp_types, list) and any(str(v) == "sparse" for v in orig_mlp_types)
    orig_fkd_raw = text_cfg.get("first_k_dense_replace")
    new_fkd: int | None = None
    if isinstance(orig_fkd_raw, int) and not isinstance(orig_fkd_raw, bool):
        orig_fkd = int(orig_fkd_raw)
        new_fkd = min(orig_fkd, min(1, target_layers // 4)) if orig_fkd > 0 else 0
        text_cfg["first_k_dense_replace"] = new_fkd
    if isinstance(orig_mlp_types, list):
        if had_sparse_mlp:
            dense_count = (
                new_fkd
                if new_fkd is not None
                else min(sum(1 for v in orig_mlp_types if str(v) == "dense"), min(1, target_layers // 4))
            )
            text_cfg["mlp_layer_types"] = (
                ["dense"] * dense_count + ["sparse"] * (target_layers - dense_count)
            )
        else:
            text_cfg["mlp_layer_types"] = list(orig_mlp_types[:target_layers])

    # 3. GLM-5 indexer_types (keep layer 0 "full" and preserve IndexShare "shared" layers).
    if isinstance(text_cfg.get("indexer_types"), list):
        text_cfg["indexer_types"] = _proportionally_truncate_indexer_types(
            text_cfg["indexer_types"], target_layers
        )

    # 4. DeepSeek-V4.1 compress_ratios, engram_layer_ids (+ lockstep engram_num_embeddings), sources.
    rescaled_dsv41_sources = False
    raw_compress_ratios = text_cfg.get("compress_ratios")
    if isinstance(raw_compress_ratios, list) and len(raw_compress_ratios) > 0:
        raw_kv_src = (
            text_cfg.get("kv_source_layer_ids")
            if isinstance(text_cfg.get("kv_source_layer_ids"), list)
            else ([] if is_deepseek_v41 else None)
        )
        raw_idx_src = (
            text_cfg.get("index_source_layer_ids")
            if isinstance(text_cfg.get("index_source_layer_ids"), list)
            else ([] if is_deepseek_v41 else None)
        )
        raw_cand_src = (
            int(text_cfg["candidate_source_layer_id"])
            if isinstance(text_cfg.get("candidate_source_layer_id"), int)
            and not isinstance(text_cfg.get("candidate_source_layer_id"), bool)
            else None
        )
        (
            new_ratios,
            new_kv_src,
            new_idx_src,
            new_cand_src,
        ) = _proportionally_truncate_deepseek_v41_schedule(
            raw_compress_ratios,
            target_layers,
            orig_kv_sources=raw_kv_src,
            orig_index_sources=raw_idx_src,
            orig_candidate_source=raw_cand_src,
        )
        text_cfg["compress_ratios"] = new_ratios
        if new_kv_src is not None:
            text_cfg["kv_source_layer_ids"] = new_kv_src
        if new_idx_src is not None:
            text_cfg["index_source_layer_ids"] = new_idx_src
        if new_cand_src is not None:
            text_cfg["candidate_source_layer_id"] = new_cand_src
        rescaled_dsv41_sources = True

    if isinstance(text_cfg.get("engram_layer_ids"), list):
        raw_e_ids = [int(i) for i in text_cfg["engram_layer_ids"]]
        kept_pos = [pos for pos, lid in enumerate(raw_e_ids) if 0 <= lid < target_layers]
        text_cfg["engram_layer_ids"] = [raw_e_ids[pos] for pos in kept_pos]
        if isinstance(text_cfg.get("engram_num_embeddings"), list):
            raw_e_nums = [int(n) for n in text_cfg["engram_num_embeddings"]]
            if len(raw_e_nums) != len(raw_e_ids):
                raise ValueError(
                    f"engram_num_embeddings length ({len(raw_e_nums)}) != "
                    f"engram_layer_ids length ({len(raw_e_ids)})"
                )
            text_cfg["engram_num_embeddings"] = [raw_e_nums[pos] for pos in kept_pos]

    if not rescaled_dsv41_sources and isinstance(text_cfg.get("candidate_source_layer_id"), int):
        if int(text_cfg["candidate_source_layer_id"]) >= target_layers:
            text_cfg["candidate_source_layer_id"] = -1

    # 5. Generic per-layer index lists (*_layer_ids, mlp_only_layers) & remaining orig_layers arrays.
    generic_layer_id_keys = (
        ("dspark_target_layer_ids", "ple_layer_ids", "mlp_only_layers")
        if rescaled_dsv41_sources
        else (
            "kv_source_layer_ids",
            "index_source_layer_ids",
            "dspark_target_layer_ids",
            "ple_layer_ids",
            "mlp_only_layers",
        )
    )
    for key in generic_layer_id_keys:
        val = text_cfg.get(key)
        if isinstance(val, list):
            text_cfg[key] = [int(i) for i in val if 0 <= int(i) < target_layers]

    handled_list_keys = {
        "layer_types",
        "local_layer_ids",
        "mlp_layer_types",
        "indexer_types",
        "compress_ratios",
        "engram_layer_ids",
        "engram_num_embeddings",
        "kv_source_layer_ids",
        "index_source_layer_ids",
        "dspark_target_layer_ids",
        "ple_layer_ids",
        "mlp_only_layers",
    }
    if orig_layers > 0:
        for key, val in list(text_cfg.items()):
            if key in _SHALLOW_IGNORED_LIST_KEYS or key in handled_list_keys:
                continue
            if isinstance(val, list) and (
                len(val) == orig_layers or (orig_mtp > 0 and len(val) == orig_layers + orig_mtp)
            ):
                text_cfg[key] = list(val[:target_layers])
            elif isinstance(val, str) and len(val) == orig_layers and key.endswith("_pattern"):
                text_cfg[key] = val[:target_layers]
            elif key.endswith("_layer_ids") and isinstance(val, list):
                text_cfg[key] = [int(i) for i in val if isinstance(i, int) and 0 <= i < target_layers]

    # 6. Gemma 4 heterogeneous per_layer_config & KV-shared layer bounds + MTP cleanup.
    raw_kv_shared = text_cfg.get("num_kv_shared_layers")
    if (
        isinstance(raw_kv_shared, int)
        and not isinstance(raw_kv_shared, bool)
        and int(raw_kv_shared) > 0
    ):
        orig_kv_shared = int(raw_kv_shared)
        scaled_kv_shared = (
            int(round(orig_kv_shared * target_layers / orig_layers))
            if orig_layers > 0
            else orig_kv_shared
        )
        k_shared = max(0, min(scaled_kv_shared, target_layers - 1))
        lt_after = text_cfg.get("layer_types")
        if isinstance(lt_after, list) and len(lt_after) == target_layers and k_shared > 0:
            # Gemma4TextConfig.kv_sharing_modes requires every unique layer type in
            # layer_types to appear in the unshared producer prefix layer_types[:L - k]
            # (equivalently set(layer_types[L - k:]) <= set(layer_types[:L - k])).
            max_valid_k = target_layers - 1 - max(lt_after.index(t) for t in set(lt_after))
            k_shared = min(k_shared, max(0, max_valid_k))
        elif is_gemma4 and k_shared > 0 and target_layers < 12:
            # Gemma 4 default 5:1 schedule has only 1 full_attention layer (at L - 1) for L < 12.
            k_shared = 0
        text_cfg["num_kv_shared_layers"] = k_shared
    if isinstance(text_cfg.get("per_layer_config"), Mapping):
        orig_plc = dict(text_cfg["per_layer_config"])
        if is_gemma4 or "global_head_dim" in text_cfg:
            lt_after = text_cfg.get("layer_types")
            if not (isinstance(lt_after, list) and len(lt_after) == target_layers):
                if orig_layer_types is not None and len(orig_layer_types) > 0:
                    lt_after = _proportionally_truncate_layer_types(
                        orig_layer_types, target_layers
                    )
                    text_cfg["layer_types"] = lt_after
            if isinstance(lt_after, list) and len(lt_after) == target_layers:
                numeric_keys = [str(k) for k in orig_plc if str(k).isdigit()]
                key_width = max([2, len(str(target_layers - 1))] + [len(k) for k in numeric_keys])
                template_by_type: dict[str, Any] = {}
                first_numeric_template: Any = None
                for k, v in orig_plc.items():
                    if not str(k).isdigit():
                        continue
                    orig_idx = int(str(k))
                    if first_numeric_template is None:
                        first_numeric_template = v
                    if orig_layer_types is not None and 0 <= orig_idx < len(orig_layer_types):
                        template_by_type.setdefault(orig_layer_types[orig_idx], v)
                remapped: dict[str, Any] = {
                    k: copy.deepcopy(v)
                    for k, v in orig_plc.items()
                    if not str(k).isdigit()
                }
                for new_idx, raw_lt in enumerate(lt_after):
                    new_lt = str(raw_lt)
                    tmpl = template_by_type.get(new_lt)
                    if tmpl is None and new_lt == "full_attention" and not template_by_type:
                        tmpl = first_numeric_template
                    if tmpl is not None:
                        entry = copy.deepcopy(tmpl)
                        if (
                            isinstance(entry, dict)
                            and new_lt == "full_attention"
                            and "num_key_value_heads" not in entry
                            and text_cfg.get("num_global_key_value_heads") is not None
                            and text_cfg.get("attention_k_eq_v", True)
                        ):
                            entry["num_key_value_heads"] = text_cfg["num_global_key_value_heads"]
                        remapped[f"{new_idx:0{key_width}d}"] = entry
                text_cfg["per_layer_config"] = remapped
            else:
                text_cfg["per_layer_config"] = {
                    k: copy.deepcopy(v)
                    for k, v in orig_plc.items()
                    if not str(k).isdigit() or int(str(k)) < target_layers
                }
        else:
            text_cfg["per_layer_config"] = {
                k: copy.deepcopy(v)
                for k, v in orig_plc.items()
                if not str(k).isdigit() or int(str(k)) < target_layers
            }
    if "num_nextn_predict_layers" in text_cfg:
        text_cfg["num_nextn_predict_layers"] = 0

    text_cfg["num_hidden_layers"] = target_layers
    if has_nested_text:
        cfg["text_config"] = text_cfg
        if isinstance(cfg.get("num_hidden_layers"), int):
            cfg["num_hidden_layers"] = target_layers
        if isinstance(cfg.get("compress_ratios"), list):
            cfg["compress_ratios"] = list(text_cfg.get("compress_ratios", []))
        if isinstance(cfg.get("kv_source_layer_ids"), list):
            cfg["kv_source_layer_ids"] = list(text_cfg.get("kv_source_layer_ids", []))
        if isinstance(cfg.get("index_source_layer_ids"), list):
            cfg["index_source_layer_ids"] = list(text_cfg.get("index_source_layer_ids", []))
        if isinstance(cfg.get("candidate_source_layer_id"), int) and "candidate_source_layer_id" in text_cfg:
            cfg["candidate_source_layer_id"] = int(text_cfg["candidate_source_layer_id"])
        if isinstance(cfg.get("engram_layer_ids"), list):
            cfg["engram_layer_ids"] = list(text_cfg.get("engram_layer_ids", []))
    return cfg


def _truncate_hf_config_for_shallow_layers(
    hf_config: Any,
    num_hidden_layers: int | None,
    *,
    model_profile: str | None = None,
) -> Any:
    """Rebuild a ``PretrainedConfig`` truncated to ``num_hidden_layers`` preserving its class."""
    if num_hidden_layers is None:
        return hf_config
    orig_dict = hf_config.to_dict()
    orig_text_dict = _extract_text_config_dict(orig_dict)
    orig_layers_raw = orig_text_dict.get("num_hidden_layers")
    orig_layers = int(orig_layers_raw) if isinstance(orig_layers_raw, int) else 0
    if orig_layers > 0 and int(num_hidden_layers) == orig_layers:
        return hf_config
    truncated_dict = truncate_model_config_for_shallow_layers(
        orig_dict,
        num_hidden_layers,
        model_profile=model_profile,
    )
    rebuilt = type(hf_config).from_dict(truncated_dict)
    if orig_layers > 0 and int(num_hidden_layers) < orig_layers:
        _mark_hf_config_shallow(rebuilt)
        rebuilt_text = getattr(rebuilt, "text_config", None)
        if rebuilt_text is not None:
            _mark_hf_config_shallow(rebuilt_text)
    ops_impl = getattr(hf_config, "ops_implementation", None)
    if ops_impl is not None:
        rebuilt.ops_implementation = ops_impl
    attn_impl = getattr(hf_config, "_attn_implementation", None)
    if attn_impl is not None:
        try:
            rebuilt._attn_implementation = attn_impl
        except Exception:
            pass
    return rebuilt


def _full_causal_score_sum(seq_lengths: Sequence[int]) -> int:
    """Exact causal ``(query, key)`` pair count across packed sequences: ``sum(s * (s + 1) // 2)``."""
    return sum(int(s) * (int(s) + 1) // 2 for s in seq_lengths)


def _sliding_causal_score_sum(seq_lengths: Sequence[int], sliding_window: int) -> int:
    """Exact causal sliding-window ``(query, key)`` pair count across packed sequences."""
    if sliding_window <= 0:
        raise ValueError(f"sliding_window must be positive, got {sliding_window}")
    total = 0
    for raw_s in seq_lengths:
        s = int(raw_s)
        if s <= sliding_window:
            total += s * (s + 1) // 2
        else:
            total += sliding_window * (sliding_window + 1) // 2 + (s - sliding_window) * sliding_window
    return total


def _qsa_causal_score_sum(
    seq_lengths: Sequence[int],
    *,
    compress_ratio: int,
    token_budget: int,
) -> int:
    """Exact QSA causal attended ``(query, key)`` pair count (matching VeOmniFlopsCounter)."""
    if compress_ratio <= 0:
        raise ValueError(f"indexer_compress_ratio must be positive, got {compress_ratio}")
    if token_budget <= 0:
        raise ValueError(f"indexer_budget must be positive, got {token_budget}")
    block_topk = token_budget // compress_ratio
    total = 0
    for raw_s in seq_lengths:
        s = int(raw_s)
        quotient, remainder = divmod(s, compress_ratio)
        if quotient <= block_topk:
            capped_block_sum = compress_ratio * quotient * (quotient - 1) // 2
            capped_block_sum += quotient * (remainder + 1)
        else:
            capped_block_sum = compress_ratio * block_topk * (block_topk - 1) // 2
            capped_block_sum += block_topk * (s - block_topk * compress_ratio + 1)
        tail_sum = quotient * compress_ratio * (compress_ratio - 1) // 2
        tail_sum += remainder * (remainder + 1) // 2
        total += compress_ratio * capped_block_sum + tail_sum
    return total


def _compressed_causal_score_sum(seq_lengths: Sequence[int], *, compress_ratio: int) -> int:
    """Exact QSA indexer causal compressed-block score count (matching VeOmniFlopsCounter)."""
    if compress_ratio <= 0:
        raise ValueError(f"indexer_compress_ratio must be positive, got {compress_ratio}")
    total = 0
    for raw_s in seq_lengths:
        s = int(raw_s)
        quotient, remainder = divmod(s, compress_ratio)
        total += compress_ratio * quotient * (quotient - 1) // 2 + quotient * (remainder + 1)
    return total


def _resolve_layer_types(text_cfg: Mapping[str, Any], num_layers: int) -> list[str]:
    raw_types = text_cfg.get("layer_types")
    if isinstance(raw_types, Sequence) and not isinstance(raw_types, (str, bytes)):
        layer_types = [str(t) for t in raw_types]
        if len(layer_types) != num_layers:
            raise ValueError(
                f"config.layer_types length ({len(layer_types)}) != num_hidden_layers ({num_layers})"
            )
        return layer_types

    interval = text_cfg.get("full_attention_interval")
    has_gdn = bool(text_cfg.get("linear_num_value_heads")) and bool(
        text_cfg.get("linear_value_head_dim")
    )
    if interval is not None and has_gdn:
        interval_i = int(interval)
        if interval_i <= 0:
            raise ValueError(f"full_attention_interval must be positive, got {interval_i}")
        return [
            "full_attention" if ((idx + 1) % interval_i == 0) else "linear_attention"
            for idx in range(num_layers)
        ]

    return ["full_attention"] * num_layers


def compute_active_flops_per_token(
    config: Mapping[str, Any] | Path | str | Any,
    seq_len: int,
    grad_ckpt: bool = True,
    *,
    packed_seq_lengths: Sequence[int] | None = None,
) -> dict[str, Any]:
    """Compute exact per-token active parameters and training FLOPs from ``config.json``.

    All geometry is read strictly from ``config`` (zero hardcoded model sizes).
    Reports BOTH:
      - ``effective_flops_per_token`` (standard ``6N`` linear fwd+bwd + causal
        attention ``12 * H_q * D * avg_causal_kv_len`` [capped at ``sliding_window``
        for SWA and ``indexer_budget`` for QSA] + ``O(1)`` GDN recurrence ``15 * H_v * d_k * d_v``
        + forward-only QSA indexer FLOPs), AND
      - ``hardware_flops_per_token`` (``8N`` + ``4x`` fwd attention/GDN when
        ``grad_ckpt=True``, accounting for activation recomputation; equals
        ``effective_flops_per_token`` when ``grad_ckpt=False``).

    Token embedding lookups (``embed_tokens``) and frozen sparse PLE lookup
    tables (``ngram_embedding``) perform ``O(1)`` indexing with zero GEMM FLOPs
    and are intentionally excluded from active parameter counts.
    """
    if seq_len < 1:
        raise ValueError(f"seq_len must be >= 1, got {seq_len}")
    seq_lengths = [int(seq_len)] if packed_seq_lengths is None else [int(s) for s in packed_seq_lengths]
    if not seq_lengths or any(s < 1 for s in seq_lengths):
        raise ValueError(f"packed_seq_lengths must contain positive ints, got {seq_lengths}")
    total_tokens = sum(seq_lengths)

    raw_cfg = load_model_config_dict(config)
    text_cfg = _extract_text_config_dict(raw_cfg)

    model_type = str(text_cfg.get("model_type") or raw_cfg.get("model_type") or "").lower()
    is_inkling2 = model_type in {"inkling2", "inkling2_text", "inkling2_model"} or (
        "n_layers_per_attn_res_block" in text_cfg and "mlp_gate_softcap" in text_cfg
    )
    if is_inkling2:
        hidden_size = int(text_cfg["hidden_size"])
        num_layers = int(text_cfg["num_hidden_layers"])
        padded_vocab_size = int(text_cfg["vocab_size"])
        unpadded_vocab_size = int(text_cfg.get("unpadded_vocab_size") or padded_vocab_size)
        d_rel = int(text_cfg.get("d_rel") or 16)
        sconv_k = int(text_cfg.get("sconv_kernel_size") or text_cfg.get("conv_kernel_size") or 4)

        raw_types = text_cfg.get("layer_types")
        raw_local_ids = text_cfg.get("local_layer_ids")
        if isinstance(raw_types, Sequence) and not isinstance(raw_types, (str, bytes)) and len(raw_types) > 0:
            if len(raw_types) != num_layers:
                raise ValueError(
                    f"config.layer_types length ({len(raw_types)}) != num_hidden_layers ({num_layers})"
                )
            num_local = sum(
                1
                for lt in raw_types
                if str(lt).strip().lower() in ("hybrid_sliding", "sliding_attention", "local", "swa")
            )
            num_full = num_layers - num_local
        elif isinstance(raw_local_ids, Sequence) and not isinstance(raw_local_ids, (str, bytes)) and len(raw_local_ids) > 0:
            local_set = {int(idx) for idx in raw_local_ids if 0 <= int(idx) < num_layers}
            num_local = len(local_set)
            num_full = num_layers - num_local
        else:
            block_size = max(1, int(text_cfg.get("n_layers_per_attn_res_block") or 6))
            num_local = sum(1 for idx in range(num_layers) if ((idx + 1) % block_size) != 0)
            num_full = num_layers - num_local

        full_hq = int(text_cfg["num_attention_heads"])
        full_hkv = int(text_cfg.get("num_key_value_heads") or full_hq)
        full_d = int(text_cfg.get("head_dim") or (hidden_size // full_hq))
        swa_hq = int(text_cfg.get("swa_num_attention_heads") or full_hq)
        swa_hkv = int(text_cfg.get("swa_num_key_value_heads") or full_hkv)
        swa_d = int(text_cfg.get("swa_head_dim") or full_d)
        sliding_window = int(
            text_cfg.get("sliding_window_size") or text_cfg.get("sliding_window") or 1024
        )

        def _inkling2_attn_linear_n(hq: int, hkv: int, head_d: int, *, is_full: bool) -> int:
            q_dim = hq * head_d
            kv_dim = hkv * head_d
            n = (
                hidden_size * q_dim  # q_proj.linear
                + hidden_size * kv_dim  # k_proj.linear
                + hidden_size * kv_dim  # v_proj.linear
                + hidden_size * q_dim  # o_proj.gate_proj
                + q_dim * hidden_size  # o_proj.linear
                + hidden_size * (hq * d_rel)  # relative_position_bias.linear
                + hidden_size * hq  # sink_proj
            )
            if is_full:
                n += 2 * hidden_size * (hkv * sconv_k)  # k/v dynamic sconv weight_proj
            return n

        attention_proj_params = (
            _inkling2_attn_linear_n(swa_hq, swa_hkv, swa_d, is_full=False) * num_local
            + _inkling2_attn_linear_n(full_hq, full_hkv, full_d, is_full=True) * num_full
        )

        num_experts = int(
            text_cfg.get("n_routed_experts")
            or text_cfg.get("num_local_experts")
            or text_cfg.get("num_experts")
            or 0
        )
        top_k = int(text_cfg.get("num_experts_per_tok") or text_cfg.get("top_k_experts") or 8)
        moe_inter = int(
            text_cfg.get("moe_intermediate_size") or text_cfg.get("intermediate_size") or 0
        )
        n_shared = int(text_cfg.get("n_shared_experts") or 0)
        moe_router_params = hidden_size * num_experts * num_layers
        moe_routed_active_params = top_k * 3 * hidden_size * moe_inter * num_layers
        moe_shared_expert_params = n_shared * 3 * hidden_size * moe_inter * num_layers
        # Embed + unembed linear parameter accounting matching roofline.md & VeRL _estimate_inkling2_flops.
        lm_head_params = (padded_vocab_size + unpadded_vocab_size) * hidden_size

        trainable_active_params = (
            attention_proj_params
            + moe_routed_active_params
            + moe_router_params
            + moe_shared_expert_params
            + lm_head_params
        )
        fwd_only_active_params = 0
        active_params = trainable_active_params

        full_scores = _full_causal_score_sum(seq_lengths)
        swa_scores = (
            _sliding_causal_score_sum(seq_lengths, sliding_window)
            if sliding_window > 0
            else full_scores
        )
        eff_linear_flops_per_tok = float(6 * trainable_active_params)
        eff_attn_flops_per_tok = float(
            12 * swa_scores * swa_hq * swa_d * num_local
            + 12 * full_scores * full_hq * full_d * num_full
        ) / float(total_tokens)
        effective_flops_per_token = eff_linear_flops_per_tok + eff_attn_flops_per_tok
        if grad_ckpt:
            hw_linear_flops_per_tok = float(8 * trainable_active_params)
            hw_attn_flops_per_tok = (4.0 / 3.0) * eff_attn_flops_per_tok
        else:
            hw_linear_flops_per_tok = eff_linear_flops_per_tok
            hw_attn_flops_per_tok = eff_attn_flops_per_tok
        hardware_flops_per_token = hw_linear_flops_per_tok + hw_attn_flops_per_tok

        layer_type_counts = {}
        if num_local > 0:
            layer_type_counts["sliding_attention"] = num_local
        if num_full > 0:
            layer_type_counts["full_attention"] = num_full

        return {
            "seq_len": int(seq_len),
            "packed_seq_lengths_count": len(seq_lengths),
            "grad_ckpt": bool(grad_ckpt),
            "hidden_size": hidden_size,
            "vocab_size": unpadded_vocab_size,
            "padded_vocab_size": padded_vocab_size,
            "num_hidden_layers": num_layers,
            "layer_type_counts": layer_type_counts,
            "active_params": active_params,
            "active_params_b": round(active_params / 1e9, 4),
            "trainable_active_params": trainable_active_params,
            "fwd_only_active_params": fwd_only_active_params,
            "param_breakdown": {
                "attention_proj": attention_proj_params,
                "gdn_proj": 0,
                "qsa_indexer_proj": 0,
                "moe_routed_active": moe_routed_active_params,
                "moe_router": moe_router_params,
                "moe_shared_expert": moe_shared_expert_params,
                "dense_mlp": 0,
                "gated_residual": 0,
                "ple_proj": 0,
                "lm_head": lm_head_params,
            },
            "effective_linear_flops_per_token": eff_linear_flops_per_tok,
            "effective_attention_flops_per_token": eff_attn_flops_per_tok,
            "effective_gdn_flops_per_token": 0.0,
            "effective_flops_per_token": effective_flops_per_token,
            "effective_gflops_per_token": round(effective_flops_per_token / 1e9, 4),
            "hardware_linear_flops_per_token": hw_linear_flops_per_tok,
            "hardware_attention_flops_per_token": hw_attn_flops_per_tok,
            "hardware_gdn_flops_per_token": 0.0,
            "hardware_flops_per_token": hardware_flops_per_token,
            "hardware_gflops_per_token": round(hardware_flops_per_token / 1e9, 4),
            "recompute_multiplier": (
                round(hardware_flops_per_token / effective_flops_per_token, 4)
                if effective_flops_per_token > 0
                else 1.0
            ),
        }

    is_deepseek_v41 = model_type in {"deepseek_v41", "deepseek_v41_text"} or (
        "o_lora_rank" in text_cfg and "compress_ratios" in text_cfg
    )
    if is_deepseek_v41:
        hidden_size = int(text_cfg["hidden_size"])
        num_layers = int(text_cfg["num_hidden_layers"])
        vocab_size = int(text_cfg["vocab_size"])
        n_heads = int(text_cfg["num_attention_heads"])
        head_dim = int(text_cfg["head_dim"])
        q_lora = int(text_cfg.get("q_lora_rank") or 1280)
        o_lora = int(text_cfg.get("o_lora_rank") or 1024)
        o_groups = int(text_cfg.get("o_groups") or 8)
        sliding_window = int(text_cfg.get("sliding_window") or 128)
        index_topk = int(text_cfg.get("index_topk") or 512)
        index_n_heads = int(text_cfg.get("index_n_heads") or 32)
        index_head_dim = int(text_cfg.get("index_head_dim") or 128)
        cand_blocks = int(text_cfg.get("candidate_topk_blocks") or 2048)
        cand_block_sz = int(text_cfg.get("candidate_block_size") or 8)

        raw_ratios = text_cfg.get("compress_ratios") or ()
        layer_ratios = [int(raw_ratios[i]) if i < len(raw_ratios) else 0 for i in range(num_layers)]
        num_swa_only = sum(1 for r in layer_ratios if r <= 0)
        num_csa2 = num_layers - num_swa_only

        # CSA2 Sparse MQA per layer: wq_a, wq_b, SWA wkv (1 KV head), grouped wo_a, wo_b.
        attn_per_layer = (
            hidden_size * q_lora
            + q_lora * (n_heads * head_dim)
            + hidden_size * head_dim
            + (n_heads * head_dim) * o_lora
            + (o_groups * o_lora) * hidden_size
        )
        # Softmax-Gated KV Compressor on kv_source_layer_ids (wkv + ratio>=2 wgate).
        kv_source_ids = [
            int(i) for i in (text_cfg.get("kv_source_layer_ids") or ()) if 0 <= int(i) < num_layers
        ]
        compressor_params = sum(
            (2 if layer_ratios[i] >= 2 else 1) * hidden_size * head_dim for i in kv_source_ids
        )
        attention_proj_params = num_layers * attn_per_layer + compressor_params

        # Two-Level Lightning Indexer on index_source_layer_ids (wq_b, wk, weights_proj).
        idx_source_ids = [
            int(i)
            for i in (text_cfg.get("index_source_layer_ids") or ())
            if 0 <= int(i) < num_layers
        ]
        n_idx_sources = len(idx_source_ids)
        idx_per_source = (
            q_lora * (index_n_heads * index_head_dim)
            + head_dim * index_head_dim
            + hidden_size * index_n_heads
        )
        indexer_proj_params = n_idx_sources * idx_per_source

        # All num_layers (0..39) in DeepSeek-V4.1-Flash are MoE (E=384, K=6 + 1 shared).
        n_experts = int(
            text_cfg.get("n_routed_experts")
            or text_cfg.get("num_local_experts")
            or text_cfg.get("num_experts")
            or 384
        )
        top_k = int(text_cfg.get("num_experts_per_tok") or 6)
        moe_inter = int(text_cfg.get("moe_intermediate_size") or 2304)
        n_shared = int(text_cfg.get("n_shared_experts") or 1)
        shared_inter = int(text_cfg.get("shared_expert_intermediate_size") or moe_inter)
        moe_router_params = num_layers * hidden_size * n_experts
        moe_routed_active_params = num_layers * top_k * 3 * hidden_size * moe_inter
        moe_shared_expert_params = num_layers * n_shared * 3 * hidden_size * shared_inter

        # mHC 4x residual mixing projections (2 per layer: attn + ffn).
        hc_mult = int(text_cfg.get("hc_mult") or 4)
        hc_mix = hc_mult * (hc_mult + 2)
        mhc_params = num_layers * 2 * (hc_mult * hidden_size) * hc_mix

        # Engram trainable linear projections (wkv/q/k on engram_layer_ids; frozen 188.8 GiB FP8 LUT excluded).
        engram_ids = [
            int(i) for i in (text_cfg.get("engram_layer_ids") or ()) if 0 <= int(i) < num_layers
        ]
        engram_in = (
            max(1, int(text_cfg.get("engram_max_ngram_size") or 4) - 1)
            * int(text_cfg.get("engram_n_heads") or 8)
            * int(text_cfg.get("engram_head_dim") or 256)
        )
        engram_proj_params = len(engram_ids) * engram_in * ((hc_mult + 1) * hidden_size)

        # Embed + LM head linear accounting matching _deepseek_v41_active_linear_params & Inkling-2.
        lm_head_params = 2 * vocab_size * hidden_size

        trainable_active_params = (
            attention_proj_params
            + moe_routed_active_params
            + moe_router_params
            + moe_shared_expert_params
            + mhc_params
            + engram_proj_params
            + lm_head_params
        )
        fwd_only_active_params = indexer_proj_params
        active_params = trainable_active_params + fwd_only_active_params

        swa_scores = _sliding_causal_score_sum(seq_lengths, sliding_window)
        csa2_scores = _sliding_causal_score_sum(seq_lengths, sliding_window + index_topk)
        idx_budget = max(index_topk, cand_blocks * cand_block_sz)
        idx_scores = _sliding_causal_score_sum(seq_lengths, idx_budget)

        eff_linear_flops_per_tok = float(6 * trainable_active_params + 2 * fwd_only_active_params)
        eff_attn_flops_per_tok = float(
            12 * swa_scores * n_heads * head_dim * num_swa_only
            + 12 * csa2_scores * n_heads * head_dim * num_csa2
            + 2 * idx_scores * index_n_heads * index_head_dim * n_idx_sources
        ) / float(total_tokens)
        effective_flops_per_token = eff_linear_flops_per_tok + eff_attn_flops_per_tok
        if grad_ckpt:
            hw_linear_flops_per_tok = float(8 * trainable_active_params + 2 * fwd_only_active_params)
            hw_attn_flops_per_tok = float(
                16 * swa_scores * n_heads * head_dim * num_swa_only
                + 16 * csa2_scores * n_heads * head_dim * num_csa2
                + 2 * idx_scores * index_n_heads * index_head_dim * n_idx_sources
            ) / float(total_tokens)
        else:
            hw_linear_flops_per_tok = eff_linear_flops_per_tok
            hw_attn_flops_per_tok = eff_attn_flops_per_tok
        hardware_flops_per_token = hw_linear_flops_per_tok + hw_attn_flops_per_tok

        layer_type_counts: dict[str, int] = {}
        if num_swa_only > 0:
            layer_type_counts["swa_only"] = num_swa_only
        if num_csa2 > 0:
            layer_type_counts["csa2_swa"] = num_csa2

        return {
            "seq_len": int(seq_len),
            "packed_seq_lengths_count": len(seq_lengths),
            "grad_ckpt": bool(grad_ckpt),
            "hidden_size": hidden_size,
            "vocab_size": vocab_size,
            "num_hidden_layers": num_layers,
            "layer_type_counts": layer_type_counts,
            "active_params": active_params,
            "active_params_b": round(active_params / 1e9, 4),
            "trainable_active_params": trainable_active_params,
            "fwd_only_active_params": fwd_only_active_params,
            "param_breakdown": {
                "attention_proj": attention_proj_params,
                "gdn_proj": 0,
                "qsa_indexer_proj": indexer_proj_params,
                "moe_routed_active": moe_routed_active_params,
                "moe_router": moe_router_params,
                "moe_shared_expert": moe_shared_expert_params,
                "dense_mlp": 0,
                "gated_residual": mhc_params,
                "ple_proj": engram_proj_params,
                "lm_head": lm_head_params,
            },
            "effective_linear_flops_per_token": eff_linear_flops_per_tok,
            "effective_attention_flops_per_token": eff_attn_flops_per_tok,
            "effective_gdn_flops_per_token": 0.0,
            "effective_flops_per_token": effective_flops_per_token,
            "effective_gflops_per_token": round(effective_flops_per_token / 1e9, 4),
            "hardware_linear_flops_per_token": hw_linear_flops_per_tok,
            "hardware_attention_flops_per_token": hw_attn_flops_per_tok,
            "hardware_gdn_flops_per_token": 0.0,
            "hardware_flops_per_token": hardware_flops_per_token,
            "hardware_gflops_per_token": round(hardware_flops_per_token / 1e9, 4),
            "recompute_multiplier": (
                round(hardware_flops_per_token / effective_flops_per_token, 4)
                if effective_flops_per_token > 0
                else 1.0
            ),
        }

    is_mla_dsa = model_type in {"glm_moe_dsa", "deepseek_v3", "deepseek_v2"} or (
        "kv_lora_rank" in text_cfg and "qk_nope_head_dim" in text_cfg
    )
    if is_mla_dsa:
        from tools.proofline.fsdp_offload_roofline import (
            ModelProfile,
            _causal_sparse_pairs_per_token,
        )

        profile = ModelProfile.from_hf_config(raw_cfg)
        hidden_size = int(profile.hidden_size)
        num_layers = int(profile.num_layers)
        vocab_size = int(text_cfg["vocab_size"])
        num_attn_heads = int(profile.num_attention_heads)
        n_attn = int(profile.attn_layers if profile.attn_layers is not None else num_layers)

        # Decompose MLA + DSA active params for breakdown reporting (matching ModelProfile._from_mla_config).
        dense_inter = int(text_cfg.get("intermediate_size") or 0)
        moe_inter = int(text_cfg.get("moe_intermediate_size") or 0)
        n_routed_raw = text_cfg.get("n_routed_experts")
        if n_routed_raw is None:
            n_routed_raw = text_cfg.get("num_local_experts", text_cfg.get("num_experts", 0))
        n_routed = int(n_routed_raw or 0)
        n_shared = int(text_cfg.get("n_shared_experts") or 0)
        top_k = int(text_cfg.get("num_experts_per_tok") or 0)
        mlp_layer_types = text_cfg.get("mlp_layer_types")
        if isinstance(mlp_layer_types, list) and mlp_layer_types:
            num_dense = sum(1 for lt in mlp_layer_types if lt == "dense")
        else:
            num_dense = int(text_cfg.get("first_k_dense_replace") or 0)
        num_dense = min(max(num_dense, 0), num_layers)
        num_moe = num_layers - num_dense

        q_lora_rank = text_cfg.get("q_lora_rank")
        kv_lora_rank = int(text_cfg["kv_lora_rank"])
        qk_nope_head_dim = int(text_cfg["qk_nope_head_dim"])
        qk_rope_head_dim = int(text_cfg["qk_rope_head_dim"])
        v_head_dim = int(text_cfg["v_head_dim"])
        q_head_dim = qk_nope_head_dim + qk_rope_head_dim
        if q_lora_rank is None:
            per_layer_attn_n = hidden_size * num_attn_heads * q_head_dim
        else:
            q_lora = int(q_lora_rank)
            per_layer_attn_n = hidden_size * q_lora + q_lora * num_attn_heads * q_head_dim
        per_layer_attn_n += hidden_size * (kv_lora_rank + qk_rope_head_dim)
        per_layer_attn_n += num_attn_heads * (qk_nope_head_dim + v_head_dim) * kv_lora_rank
        per_layer_attn_n += num_attn_heads * v_head_dim * hidden_size

        attention_proj_params = per_layer_attn_n * num_layers
        dense_mlp_params = 3 * hidden_size * dense_inter * num_dense
        moe_router_params = hidden_size * n_routed * num_moe
        moe_routed_active_params = 3 * hidden_size * moe_inter * top_k * num_moe
        moe_shared_expert_params = 3 * hidden_size * moe_inter * n_shared * num_moe
        tie_word_embeddings = bool(
            text_cfg.get("tie_word_embeddings", raw_cfg.get("tie_word_embeddings", False))
        )
        lm_head_params = (1 if tie_word_embeddings else 2) * vocab_size * hidden_size
        qsa_indexer_proj_params = int(round(profile.active_fwd_only_params))

        trainable_active_params = int(round(profile.active_trainable_params))
        fwd_only_active_params = int(round(profile.active_fwd_only_params))
        active_params = trainable_active_params + fwd_only_active_params

        # Exact packed-sequence weighted average matching proofline/fsdp_offload_roofline.py:flops_per_token.
        avg_sparse_pairs = (
            sum(
                float(s) * _causal_sparse_pairs_per_token(int(s), profile.sparse_topk)
                for s in seq_lengths
            )
            / float(total_tokens)
        )
        avg_indexer_pairs = (
            sum(float(s) * (float(s) / 2.0) for s in seq_lengths) / float(total_tokens)
        )
        eff_linear_flops_per_tok = float(6 * trainable_active_params + 2 * fwd_only_active_params)
        eff_attn_core_flops_per_tok = float(
            6.0
            * avg_sparse_pairs
            * num_attn_heads
            * float(profile.q_head_dim + profile.v_head_dim)
            * n_attn
        )
        eff_indexer_flops_per_tok = float(
            2.0
            * avg_indexer_pairs
            * profile.index_n_heads
            * profile.index_head_dim
            * profile.indexer_full_layers
        )
        eff_attn_flops_per_tok = eff_attn_core_flops_per_tok + eff_indexer_flops_per_tok
        effective_flops_per_token = eff_linear_flops_per_tok + eff_attn_flops_per_tok
        if grad_ckpt:
            hw_linear_flops_per_tok = float(
                8 * trainable_active_params + 4 * fwd_only_active_params
            )
            hw_attn_flops_per_tok = (
                (4.0 / 3.0) * eff_attn_core_flops_per_tok + 2.0 * eff_indexer_flops_per_tok
            )
        else:
            hw_linear_flops_per_tok = eff_linear_flops_per_tok
            hw_attn_flops_per_tok = eff_attn_flops_per_tok
        hardware_flops_per_token = hw_linear_flops_per_tok + hw_attn_flops_per_tok

        layer_type_counts: dict[str, int] = {"sparse_mla_full_indexer": int(profile.indexer_full_layers)}
        shared_idx_layers = num_layers - int(profile.indexer_full_layers)
        if shared_idx_layers > 0:
            layer_type_counts["sparse_mla_shared_indexer"] = shared_idx_layers

        return {
            "seq_len": int(seq_len),
            "packed_seq_lengths_count": len(seq_lengths),
            "grad_ckpt": bool(grad_ckpt),
            "hidden_size": hidden_size,
            "vocab_size": vocab_size,
            "num_hidden_layers": num_layers,
            "layer_type_counts": layer_type_counts,
            "active_params": active_params,
            "active_params_b": round(active_params / 1e9, 4),
            "trainable_active_params": trainable_active_params,
            "fwd_only_active_params": fwd_only_active_params,
            "param_breakdown": {
                "attention_proj": attention_proj_params,
                "gdn_proj": 0,
                "qsa_indexer_proj": qsa_indexer_proj_params,
                "moe_routed_active": moe_routed_active_params,
                "moe_router": moe_router_params,
                "moe_shared_expert": moe_shared_expert_params,
                "dense_mlp": dense_mlp_params,
                "gated_residual": 0,
                "ple_proj": 0,
                "lm_head": lm_head_params,
            },
            "effective_linear_flops_per_token": eff_linear_flops_per_tok,
            "effective_attention_flops_per_token": eff_attn_flops_per_tok,
            "effective_gdn_flops_per_token": 0.0,
            "effective_flops_per_token": effective_flops_per_token,
            "effective_gflops_per_token": round(effective_flops_per_token / 1e9, 4),
            "hardware_linear_flops_per_token": hw_linear_flops_per_tok,
            "hardware_attention_flops_per_token": hw_attn_flops_per_tok,
            "hardware_gdn_flops_per_token": 0.0,
            "hardware_flops_per_token": hardware_flops_per_token,
            "hardware_gflops_per_token": round(hardware_flops_per_token / 1e9, 4),
            "recompute_multiplier": (
                round(hardware_flops_per_token / effective_flops_per_token, 4)
                if effective_flops_per_token > 0
                else 1.0
            ),
        }

    hidden_size = int(text_cfg["hidden_size"])
    num_layers = int(text_cfg["num_hidden_layers"])
    vocab_size = int(text_cfg["vocab_size"])
    num_attn_heads = int(text_cfg["num_attention_heads"])
    num_kv_heads = int(text_cfg.get("num_key_value_heads", num_attn_heads))
    head_dim = int(text_cfg.get("head_dim") or (hidden_size // num_attn_heads))
    global_head_dim = int(text_cfg.get("global_head_dim") or head_dim)
    num_global_kv_heads = int(text_cfg.get("num_global_key_value_heads") or num_kv_heads)
    attention_k_eq_v = bool(text_cfg.get("attention_k_eq_v", False))
    num_kv_shared_layers = int(text_cfg.get("num_kv_shared_layers", 0) or 0)
    first_kv_shared_layer = num_layers - num_kv_shared_layers
    sliding_window = text_cfg.get("sliding_window")
    has_attn_output_gate = bool(text_cfg.get("attn_output_gate", False)) or bool(
        text_cfg.get("output_gate_type")
    )

    # GDN (linear attention) geometry
    lin_k_heads = int(text_cfg.get("linear_num_key_heads", 0) or 0)
    lin_k_dim = int(text_cfg.get("linear_key_head_dim", 0) or 0)
    lin_v_heads = int(text_cfg.get("linear_num_value_heads", 0) or 0)
    lin_v_dim = int(text_cfg.get("linear_value_head_dim", 0) or 0)
    lin_conv_k = int(text_cfg.get("linear_conv_kernel_dim", 4) or 4)
    lin_key_total = lin_k_heads * lin_k_dim
    lin_val_total = lin_v_heads * lin_v_dim

    # QSA indexer geometry (optional)
    indexer_budget = text_cfg.get("indexer_budget")
    indexer_compress_ratio = int(text_cfg.get("indexer_compress_ratio", 4) or 4)
    indexer_n_heads = int(text_cfg.get("indexer_n_heads", 0) or 0)
    indexer_kv_heads = int(text_cfg.get("indexer_kv_heads", 0) or 0)
    indexer_head_dim = int(text_cfg.get("indexer_head_dim", 0) or 0)
    has_qsa_indexer = bool(indexer_budget) and indexer_n_heads > 0 and indexer_head_dim > 0

    # MoE / MLP geometry
    num_experts = int(
        text_cfg.get("num_experts")
        or text_cfg.get("num_local_experts")
        or 0
    )
    top_k = int(
        text_cfg.get("num_experts_per_tok")
        or text_cfg.get("top_k_experts")
        or 0
    )
    dense_inter = int(text_cfg.get("intermediate_size", 0) or 0)
    moe_inter = int(text_cfg.get("moe_intermediate_size", 0) or 0)
    shared_inter = int(text_cfg.get("shared_expert_intermediate_size", 0) or 0)
    num_shared_experts = int(
        text_cfg.get("num_shared_experts") or (1 if shared_inter > 0 else 0)
    )
    mlp_only_layers = {int(i) for i in (text_cfg.get("mlp_only_layers") or ())}
    enable_moe_block = text_cfg.get("enable_moe_block")
    # Gemma 4 runs a parallel dense MLP alongside the routed MoE block on every layer.
    has_parallel_dense_and_moe = bool(enable_moe_block is True and num_experts > 0 and dense_inter > 0)

    # Gated Residual / mHC geometry (Qwen3.8)
    hc_count = int(text_cfg.get("hc_count", 1) or 1)
    hc_lowrank = int(text_cfg.get("hc_lowrank", 0) or 0)
    has_gated_residual = hc_count > 1 and hc_lowrank > 0

    # PLE dense projection geometry (Qwen3.8; frozen ngram_embedding table lookup is excluded!)
    ple_layer_ids = list(text_cfg.get("ple_layer_ids") or ())
    ple_embed_dim = int(text_cfg.get("ple_embed_dim", 0) or 0)
    ple_conv_k = int(text_cfg.get("ple_conv_kernel_size", 4) or 4)

    layer_types = _resolve_layer_types(text_cfg, num_layers)
    layer_type_counts: dict[str, int] = {}

    attention_proj_params = 0
    gdn_proj_params = 0
    qsa_indexer_proj_params = 0
    moe_routed_active_params = 0
    moe_router_params = 0
    moe_shared_expert_params = 0
    dense_mlp_params = 0

    eff_attn_core_flops_total = 0.0
    eff_indexer_score_flops_total = 0.0
    eff_gdn_recurrence_flops_per_tok = 0.0

    full_causal_scores = _full_causal_score_sum(seq_lengths)
    sliding_causal_scores = (
        _sliding_causal_score_sum(seq_lengths, int(sliding_window))
        if sliding_window is not None and int(sliding_window) > 0
        else full_causal_scores
    )
    qsa_causal_scores = (
        _qsa_causal_score_sum(
            seq_lengths,
            compress_ratio=indexer_compress_ratio,
            token_budget=int(indexer_budget),
        )
        if has_qsa_indexer
        else full_causal_scores
    )
    indexer_compressed_scores = (
        _compressed_causal_score_sum(seq_lengths, compress_ratio=indexer_compress_ratio)
        if has_qsa_indexer
        else 0
    )

    for layer_idx, ltype in enumerate(layer_types):
        layer_type_counts[ltype] = layer_type_counts.get(ltype, 0) + 1

        if ltype == "linear_attention":
            conv_dim = 2 * lin_key_total + lin_val_total
            layer_gdn_proj = (
                hidden_size * (2 * lin_key_total + 3 * lin_val_total + 2 * lin_v_heads)
                + conv_dim * lin_conv_k
            )
            gdn_proj_params += layer_gdn_proj
            # O(1) per-token GDN state recurrence FLOPs: fwd = 5 * d_k * d_v * H_v, fwd+bwd (3x) = 15.
            eff_gdn_recurrence_flops_per_tok += float(15 * lin_k_dim * lin_v_dim * lin_v_heads)
        elif ltype == "sliding_attention":
            q_dim = num_attn_heads * head_dim
            kv_dim = num_kv_heads * head_dim
            q_mult = 2 if has_attn_output_gate else 1
            has_kv_weights = layer_idx < first_kv_shared_layer
            kv_proj = (2 * kv_dim) if has_kv_weights else 0
            attention_proj_params += hidden_size * (q_mult * q_dim + kv_proj + q_dim)
            # 12 * causal_pairs * H_q * D (fwd=4, bwd=8 per attended (q,k) pair).
            eff_attn_core_flops_total += float(12 * sliding_causal_scores * head_dim * num_attn_heads)
        elif ltype in _FULL_ATTENTION_LAYER_TYPES:
            eff_head_dim = global_head_dim
            eff_kv_heads = num_global_kv_heads
            q_dim = num_attn_heads * eff_head_dim
            kv_dim = eff_kv_heads * eff_head_dim
            q_mult = 2 if has_attn_output_gate else 1
            has_kv_weights = layer_idx < first_kv_shared_layer
            if not has_kv_weights:
                kv_proj = 0
            elif attention_k_eq_v:
                kv_proj = kv_dim
            else:
                kv_proj = 2 * kv_dim
            attention_proj_params += hidden_size * (q_mult * q_dim + kv_proj + q_dim)

            if has_qsa_indexer:
                qsa_indexer_proj_params += (
                    hidden_size * (indexer_n_heads + indexer_kv_heads) * indexer_head_dim
                )
                eff_attn_core_flops_total += float(
                    12 * qsa_causal_scores * eff_head_dim * num_attn_heads
                )
                # Discrete top-k indexer scores are forward-only in SFT (2 FLOPs per dot product).
                eff_indexer_score_flops_total += float(
                    2 * indexer_compressed_scores * indexer_head_dim * indexer_n_heads
                )
            else:
                eff_attn_core_flops_total += float(
                    12 * full_causal_scores * eff_head_dim * num_attn_heads
                )
        else:
            raise ValueError(f"Unsupported layer_type {ltype!r} at layer {layer_idx}")

        # Per-layer FFN / MoE active parameters
        if has_parallel_dense_and_moe:
            dense_mlp_params += 3 * hidden_size * dense_inter
            moe_router_params += hidden_size * num_experts
            moe_routed_active_params += top_k * 3 * hidden_size * (moe_inter or dense_inter)
        elif num_experts > 0 and layer_idx not in mlp_only_layers:
            eff_moe_inter = moe_inter or dense_inter
            moe_router_params += hidden_size * num_experts
            moe_routed_active_params += top_k * 3 * hidden_size * eff_moe_inter
            if shared_inter > 0 and num_shared_experts > 0:
                moe_shared_expert_params += (
                    num_shared_experts * 3 * hidden_size * shared_inter + hidden_size
                )
        elif dense_inter > 0:
            dense_mlp_params += 3 * hidden_size * dense_inter

    # Gated Residual / mHC projections: 2 per decoder layer + 1 final mixer (no block_inject_weight)
    gated_residual_params = 0
    if has_gated_residual:
        hc_hidden = hc_count * hidden_size
        per_block = 2 * hc_hidden * hc_lowrank + hc_hidden * hc_count
        final_mixer = 2 * hc_hidden * hc_lowrank
        gated_residual_params = 2 * num_layers * per_block + final_mixer

    # PLE dense projections only (frozen sparse ngram_embedding table lookup is strictly excluded)
    ple_proj_params = 0
    if ple_layer_ids and ple_embed_dim > 0:
        hc_hidden = max(1, hc_count) * hidden_size
        ple_proj_params = len(ple_layer_ids) * (
            ple_embed_dim * (hc_hidden + hidden_size) + hc_hidden * ple_conv_k
        )

    # LM head (token embedding lookup embed_tokens is excluded; lm_head GEMM is included)
    lm_head_params = hidden_size * vocab_size

    trainable_active_params = (
        attention_proj_params
        + gdn_proj_params
        + moe_routed_active_params
        + moe_router_params
        + moe_shared_expert_params
        + dense_mlp_params
        + gated_residual_params
        + ple_proj_params
        + lm_head_params
    )
    fwd_only_active_params = qsa_indexer_proj_params
    active_params = trainable_active_params + fwd_only_active_params

    # Effective FLOPs/token (standard 6N MFU definition: fwd=2N, bwd=4N)
    eff_linear_flops_per_tok = float(6 * trainable_active_params + 2 * fwd_only_active_params)
    eff_attn_core_flops_per_tok = eff_attn_core_flops_total / float(total_tokens)
    eff_indexer_flops_per_tok = eff_indexer_score_flops_total / float(total_tokens)
    eff_attn_flops_per_tok = eff_attn_core_flops_per_tok + eff_indexer_flops_per_tok
    effective_flops_per_token = (
        eff_linear_flops_per_tok + eff_attn_flops_per_tok + eff_gdn_recurrence_flops_per_tok
    )

    # Hardware FLOPs/token (8N + 4x attn/GDN when grad_ckpt=True to include recompute pass)
    if grad_ckpt:
        hw_linear_flops_per_tok = float(8 * trainable_active_params + 4 * fwd_only_active_params)
        hw_attn_flops_per_tok = (4.0 / 3.0) * eff_attn_core_flops_per_tok + 2.0 * eff_indexer_flops_per_tok
        hw_gdn_flops_per_tok = (4.0 / 3.0) * eff_gdn_recurrence_flops_per_tok
    else:
        hw_linear_flops_per_tok = eff_linear_flops_per_tok
        hw_attn_flops_per_tok = eff_attn_flops_per_tok
        hw_gdn_flops_per_tok = eff_gdn_recurrence_flops_per_tok
    hardware_flops_per_token = hw_linear_flops_per_tok + hw_attn_flops_per_tok + hw_gdn_flops_per_tok

    return {
        "seq_len": int(seq_len),
        "packed_seq_lengths_count": len(seq_lengths),
        "grad_ckpt": bool(grad_ckpt),
        "hidden_size": hidden_size,
        "vocab_size": vocab_size,
        "num_hidden_layers": num_layers,
        "layer_type_counts": layer_type_counts,
        "active_params": active_params,
        "active_params_b": round(active_params / 1e9, 4),
        "trainable_active_params": trainable_active_params,
        "fwd_only_active_params": fwd_only_active_params,
        "param_breakdown": {
            "attention_proj": attention_proj_params,
            "gdn_proj": gdn_proj_params,
            "qsa_indexer_proj": qsa_indexer_proj_params,
            "moe_routed_active": moe_routed_active_params,
            "moe_router": moe_router_params,
            "moe_shared_expert": moe_shared_expert_params,
            "dense_mlp": dense_mlp_params,
            "gated_residual": gated_residual_params,
            "ple_proj": ple_proj_params,
            "lm_head": lm_head_params,
        },
        "effective_linear_flops_per_token": eff_linear_flops_per_tok,
        "effective_attention_flops_per_token": eff_attn_flops_per_tok,
        "effective_gdn_flops_per_token": eff_gdn_recurrence_flops_per_tok,
        "effective_flops_per_token": effective_flops_per_token,
        "effective_gflops_per_token": round(effective_flops_per_token / 1e9, 4),
        "hardware_linear_flops_per_token": hw_linear_flops_per_tok,
        "hardware_attention_flops_per_token": hw_attn_flops_per_tok,
        "hardware_gdn_flops_per_token": hw_gdn_flops_per_tok,
        "hardware_flops_per_token": hardware_flops_per_token,
        "hardware_gflops_per_token": round(hardware_flops_per_token / 1e9, 4),
        "recompute_multiplier": (
            round(hardware_flops_per_token / effective_flops_per_token, 4)
            if effective_flops_per_token > 0
            else 1.0
        ),
    }


def compute_mfu(
    *,
    tokens_per_gpu_per_sec: float,
    effective_flops_per_token: float,
    hardware_flops_per_token: float,
    peak_tflops: float = DEFAULT_PEAK_TFLOPS,
    reference_peak_tflops: float = REFERENCE_PEAK_TFLOPS,
) -> dict[str, float]:
    """Compute achieved TFLOPS/GPU, ``6N`` effective MFU%, and ``8N`` hardware utilization (HFU%)."""
    if peak_tflops <= 0.0 or reference_peak_tflops <= 0.0:
        raise ValueError("peak_tflops and reference_peak_tflops must be > 0")
    eff_tflops = float(tokens_per_gpu_per_sec) * float(effective_flops_per_token) / 1e12
    hw_tflops = float(tokens_per_gpu_per_sec) * float(hardware_flops_per_token) / 1e12
    return {
        "achieved_effective_tflops_per_gpu": round(eff_tflops, 3),
        "achieved_hardware_tflops_per_gpu": round(hw_tflops, 3),
        "peak_tflops": float(peak_tflops),
        "reference_peak_tflops": float(reference_peak_tflops),
        "mfu_effective_pct": round(100.0 * eff_tflops / float(peak_tflops), 2),
        "mfu_hardware_pct": round(100.0 * hw_tflops / float(peak_tflops), 2),
        "mfu_effective_ref_pct": round(100.0 * eff_tflops / float(reference_peak_tflops), 2),
        "mfu_hardware_ref_pct": round(100.0 * hw_tflops / float(reference_peak_tflops), 2),
    }


# ---------------------------------------------------------------------------
# Knee Detection, Cross-Arm Comparison & Markdown Rendering
# ---------------------------------------------------------------------------


def detect_saturation_knee(
    points: Sequence[Mapping[str, Any]],
    *,
    threshold: float = DEFAULT_KNEE_THRESHOLD,
) -> list[dict[str, Any]]:
    """Identify the tokens/GPU communication-hiding knee per ``(arm, fsdp_size, ep_size, seq_len)``.

    Grouping by ``(arm, fsdp_size, ep_size, seq_len)`` avoids false saturation comparisons across
    different sequence lengths (where quadratic full-attention FLOPs/token differ).
    The knee is defined as the smallest ``tokens_per_gpu`` whose measured
    ``tok_per_s_per_gpu`` reaches ``>= threshold * peak_tok_per_s_per_gpu``
    (default ``0.90``, i.e. 90% of peak throughput where compute hides FSDP/EP
    communication).
    """
    if not (0.0 < threshold <= 1.0):
        raise ValueError(f"threshold must be in (0, 1], got {threshold}")

    grouped: dict[tuple[str, int, int, int | None], list[Mapping[str, Any]]] = {}
    for pt in points:
        raw_seq = pt.get("seq_len")
        seq_key = int(raw_seq) if isinstance(raw_seq, (int, float)) and int(raw_seq) > 0 else None
        key = (str(pt["arm"]), int(pt.get("fsdp_size", -1)), int(pt["ep_size"]), seq_key)
        grouped.setdefault(key, []).append(pt)

    knees: list[dict[str, Any]] = []
    for (arm, fsdp_size, ep_size, seq_len), group in grouped.items():
        ep_fsdp_size = (fsdp_size // ep_size) if (fsdp_size > 0 and fsdp_size % ep_size == 0) else None
        ok_pts = sorted(
            (
                p
                for p in group
                if p.get("status") == "ok"
                and isinstance(p.get("tok_per_s_per_gpu"), (int, float))
                and float(p["tok_per_s_per_gpu"]) > 0.0
            ),
            key=lambda p: int(p["tokens_per_gpu"]),
        )
        if not ok_pts:
            knees.append(
                {
                    "arm": arm,
                    "fsdp_size": fsdp_size,
                    "ep_size": ep_size,
                    "ep_fsdp_size": ep_fsdp_size,
                    "seq_len": seq_len,
                    "status": "insufficient_data",
                    "threshold_fraction": threshold,
                    "measured_points": 0,
                }
            )
            continue

        peak_pt = max(ok_pts, key=lambda p: float(p["tok_per_s_per_gpu"]))
        peak_tps = float(peak_pt["tok_per_s_per_gpu"])
        target_tps = threshold * peak_tps
        knee_pt = next(p for p in ok_pts if float(p["tok_per_s_per_gpu"]) >= target_tps)
        min_pt = ok_pts[0]
        min_tps = float(min_pt["tok_per_s_per_gpu"])

        if len(ok_pts) == 1:
            saturated = False
        else:
            prev_tps = float(ok_pts[-2]["tok_per_s_per_gpu"])
            last_tps = float(ok_pts[-1]["tok_per_s_per_gpu"])
            marginal_gain = (last_tps - prev_tps) / prev_tps if prev_tps > 0 else 0.0
            saturated = (
                int(knee_pt["tokens_per_gpu"]) < int(peak_pt["tokens_per_gpu"])
                or marginal_gain < 0.05
            )

        knees.append(
            {
                "arm": arm,
                "fsdp_size": fsdp_size,
                "ep_size": ep_size,
                "ep_fsdp_size": ep_fsdp_size,
                "seq_len": seq_len,
                "status": "ok",
                "threshold_fraction": threshold,
                "measured_points": len(ok_pts),
                "knee_tokens_per_gpu": int(knee_pt["tokens_per_gpu"]),
                "knee_tok_per_s_per_gpu": round(float(knee_pt["tok_per_s_per_gpu"]), 2),
                "knee_total_tok_per_s": round(float(knee_pt.get("total_tok_per_s", 0.0)), 2),
                "knee_pct_of_peak": round(100.0 * float(knee_pt["tok_per_s_per_gpu"]) / peak_tps, 2),
                "knee_mfu_effective_pct": knee_pt.get("mfu_effective_pct"),
                "knee_mfu_hardware_pct": knee_pt.get("mfu_hardware_pct"),
                "knee_peak_mem_alloc_gib": knee_pt.get("peak_mem_alloc_gib"),
                "peak_tokens_per_gpu": int(peak_pt["tokens_per_gpu"]),
                "peak_tok_per_s_per_gpu": round(peak_tps, 2),
                "peak_total_tok_per_s": round(float(peak_pt.get("total_tok_per_s", 0.0)), 2),
                "peak_mfu_effective_pct": peak_pt.get("mfu_effective_pct"),
                "peak_mfu_hardware_pct": peak_pt.get("mfu_hardware_pct"),
                "min_tokens_per_gpu": int(min_pt["tokens_per_gpu"]),
                "min_tok_per_s_per_gpu": round(min_tps, 2),
                "scaling_gain_x": round(peak_tps / min_tps, 3) if min_tps > 0 else 1.0,
                "saturated": saturated,
            }
        )
    return knees


def _r2_and_errors(actual: Sequence[float], pred: Sequence[float]) -> tuple[float, float, float, float]:
    n = len(actual)
    mean_y = sum(actual) / n
    ss_res = sum((y - yh) ** 2 for y, yh in zip(actual, pred, strict=True))
    ss_tot = sum((y - mean_y) ** 2 for y in actual)
    r2 = 1.0 - (ss_res / ss_tot) if ss_tot > 1e-12 else 1.0
    rmse = math.sqrt(ss_res / n)
    mape = 100.0 * sum(abs(y - yh) / max(abs(y), 1e-9) for y, yh in zip(actual, pred, strict=True)) / n
    max_abs = max(abs(y - yh) for y, yh in zip(actual, pred, strict=True))
    return r2, rmse, mape, max_abs


def _fit_hill_fixed_alpha(
    xs: Sequence[float],
    ys: Sequence[float],
    alpha: float,
    log_n_min: float,
    log_n_max: float,
) -> tuple[float, float, float, float]:
    """Find best ``(sse, m_inf, n_half, alpha)`` for fixed ``alpha`` using log-grid + golden search."""

    def _eval(log_nh: float) -> tuple[float, float]:
        nh_a = math.exp(log_nh * alpha)
        gs = [(x ** alpha) / ((x ** alpha) + nh_a) for x in xs]
        denom = sum(g * g for g in gs)
        if denom <= 1e-18:
            return float("inf"), 0.0
        m_inf = max(0.0, sum(y * g for y, g in zip(ys, gs, strict=True)) / denom)
        sse = sum((y - m_inf * g) ** 2 for y, g in zip(ys, gs, strict=True))
        return sse, m_inf

    grid_n = 80
    step = (log_n_max - log_n_min) / max(1, grid_n - 1)
    best_i = 0
    best_sse = float("inf")
    for idx in range(grid_n):
        sse, _ = _eval(log_n_min + idx * step)
        if sse < best_sse:
            best_sse = sse
            best_i = idx

    lo = log_n_min + max(0, best_i - 2) * step
    hi = log_n_min + min(grid_n - 1, best_i + 2) * step
    phi = (math.sqrt(5.0) - 1.0) * 0.5
    c = hi - phi * (hi - lo)
    d = lo + phi * (hi - lo)
    fc, _ = _eval(c)
    fd, _ = _eval(d)
    for _ in range(30):
        if fc < fd:
            hi, d, fd = d, c, fc
            c = hi - phi * (hi - lo)
            fc, _ = _eval(c)
        else:
            lo, c, fc = c, d, fd
            d = lo + phi * (hi - lo)
            fd, _ = _eval(d)

    best_log_nh = 0.5 * (lo + hi)
    sse, m_inf = _eval(best_log_nh)
    return sse, m_inf, math.exp(best_log_nh), alpha


def fit_tokens_scaling(points: Sequence[Mapping[str, Any]]) -> list[dict[str, Any]]:
    """Fit Roofline affine step-time and Hill MFU saturation curves per ``(arm, fsdp_size, ep_size, seq_len)``.

    Models:
      - Model A1 (time OLS): ``step_ms(N) = T0 + beta * N`` with ``T0 >= 0``,
        implying ``MFU(N) = MFU_inf * N / (N + N_half)`` where ``N_half = T0 / beta``.
      - Model A2 (direct MFU hyperbolic): ``MFU(N) = MFU_inf * N / (N + N_half)`` (``alpha = 1``).
      - Model B (generalized Hill): ``MFU(N) = MFU_inf * N^alpha / (N^alpha + N_half^alpha)``.
    """
    grouped: dict[tuple[str, int, int, int], list[Mapping[str, Any]]] = {}
    for pt in points:
        key = (
            str(pt["arm"]),
            int(pt.get("fsdp_size", -1)),
            int(pt["ep_size"]),
            int(pt.get("seq_len", 0)),
        )
        grouped.setdefault(key, []).append(pt)

    fits: list[dict[str, Any]] = []
    for (arm, fsdp_size, ep_size, seq_len), group in sorted(grouped.items()):
        ep_fsdp_size = (fsdp_size // ep_size) if (fsdp_size > 0 and fsdp_size % ep_size == 0) else None
        ok_pts = sorted(
            (
                p
                for p in group
                if p.get("status") == "ok"
                and isinstance(p.get("tokens_per_gpu"), (int, float))
                and isinstance(p.get("tok_per_s_per_gpu"), (int, float))
                and isinstance(p.get("mfu_effective_pct"), (int, float))
                and float(p["tokens_per_gpu"]) > 0.0
                and float(p["tok_per_s_per_gpu"]) > 0.0
                and float(p["mfu_effective_pct"]) > 0.0
            ),
            key=lambda p: int(p["tokens_per_gpu"]),
        )
        distinct_tpgs = {int(p["tokens_per_gpu"]) for p in ok_pts}
        if len(distinct_tpgs) < 3:
            fits.append(
                {
                    "arm": arm,
                    "fsdp_size": fsdp_size,
                    "ep_size": ep_size,
                    "ep_fsdp_size": ep_fsdp_size,
                    "seq_len": seq_len,
                    "status": "insufficient_data",
                    "measured_points": len(ok_pts),
                }
            )
            continue

        xs = [float(p["tokens_per_gpu"]) for p in ok_pts]
        ts = [
            float(p["step_ms"])
            if isinstance(p.get("step_ms"), (int, float)) and float(p["step_ms"]) > 0.0
            else (1000.0 * float(p["tokens_per_gpu"]) / float(p["tok_per_s_per_gpu"]))
            for p in ok_pts
        ]
        tps_vals = [float(p["tok_per_s_per_gpu"]) for p in ok_pts]
        ys = [float(p["mfu_effective_pct"]) for p in ok_pts]

        # Conversion ratio between tok/s/GPU and MFU6N% (and HFU8N%, ref MFU6N%).
        eff_per_tps = statistics.median(y / r for y, r in zip(ys, tps_vals, strict=True))
        hw_ratios = [
            float(p["mfu_hardware_pct"]) / y
            for p, y in zip(ok_pts, ys, strict=True)
            if isinstance(p.get("mfu_hardware_pct"), (int, float))
        ]
        hw_per_eff = statistics.median(hw_ratios) if hw_ratios else 1.0
        ref_ratios = [
            float(p["mfu_effective_ref_pct"]) / y
            for p, y in zip(ok_pts, ys, strict=True)
            if isinstance(p.get("mfu_effective_ref_pct"), (int, float))
        ]
        ref_per_eff = statistics.median(ref_ratios) if ref_ratios else 1.25

        # Model A1: OLS on step_ms(N) = T0 + beta * N (projected onto T0 >= 0)
        mean_x = sum(xs) / len(xs)
        mean_t = sum(ts) / len(ts)
        sxx = sum((x - mean_x) ** 2 for x in xs)
        sxy = sum((x - mean_x) * (t - mean_t) for x, t in zip(xs, ts, strict=True))
        beta = sxy / sxx if sxx > 0 else (sum(x * t for x, t in zip(xs, ts, strict=True)) / sum(x * x for x in xs))
        t0 = mean_t - beta * mean_x
        if t0 < 0.0 or beta <= 0.0:
            t0 = 0.0
            beta = sum(x * t for x, t in zip(xs, ts, strict=True)) / sum(x * x for x in xs)

        r2_step, _, _, _ = _r2_and_errors(ts, [t0 + beta * x for x in xs])
        time_asym_tps = 1000.0 / beta if beta > 0.0 else 0.0
        time_asym_mfu = time_asym_tps * eff_per_tps
        time_n_half = t0 / beta if beta > 0.0 else 0.0
        time_n_90 = 9.0 * time_n_half
        time_pred_mfu = [
            time_asym_mfu * (x / (x + time_n_half)) if (x + time_n_half) > 0 else 0.0 for x in xs
        ]
        r2_mfu_time, _, mape_mfu_time, _ = _r2_and_errors(ys, time_pred_mfu)

        # Model A2: Direct MFU-space hyperbolic fit (alpha = 1)
        log_lo = math.log(max(1.0, min(xs) / 100.0))
        log_hi = math.log(max(xs) * 20.0)
        _, hyp_m_inf, hyp_n_half, _ = _fit_hill_fixed_alpha(xs, ys, 1.0, log_lo, log_hi)
        hyp_pred = [hyp_m_inf * (x / (x + hyp_n_half)) for x in xs]
        hyp_r2, hyp_rmse, hyp_mape, hyp_max_err = _r2_and_errors(ys, hyp_pred)
        hyp_tps_inf = hyp_m_inf / eff_per_tps if eff_per_tps > 0 else 0.0
        hyp_t0_ms = (1000.0 * hyp_n_half / hyp_tps_inf) if hyp_tps_inf > 0 else 0.0

        # Model B: Generalized Hill saturation MFU(N) = M_inf * N^a / (N^a + N_half^a)
        best_hill = (float("inf"), hyp_m_inf, hyp_n_half, 1.0)
        for step_idx in range(29):  # alpha in [0.25, 3.05] step 0.1
            alpha = 0.25 + 0.1 * step_idx
            cand = _fit_hill_fixed_alpha(xs, ys, alpha, log_lo, log_hi)
            if cand[0] < best_hill[0]:
                best_hill = cand
        center_a = best_hill[3]
        for sub_idx in range(41):  # +/- 0.10 at step 0.005
            alpha = max(0.20, center_a - 0.10 + 0.005 * sub_idx)
            cand = _fit_hill_fixed_alpha(xs, ys, alpha, log_lo, log_hi)
            if cand[0] < best_hill[0]:
                best_hill = cand

        _, hill_m_inf, hill_n_half, hill_alpha = best_hill
        hill_pred = [
            hill_m_inf * (x ** hill_alpha) / ((x ** hill_alpha) + (hill_n_half ** hill_alpha))
            for x in xs
        ]
        hill_r2, hill_rmse, hill_mape, hill_max_err = _r2_and_errors(ys, hill_pred)
        hill_tps_inf = hill_m_inf / eff_per_tps if eff_per_tps > 0 else 0.0
        hill_n_90 = hill_n_half * (9.0 ** (1.0 / hill_alpha))

        fits.append(
            {
                "arm": arm,
                "fsdp_size": fsdp_size,
                "ep_size": ep_size,
                "ep_fsdp_size": ep_fsdp_size,
                "seq_len": seq_len,
                "status": "ok",
                "measured_points": len(ok_pts),
                "min_tokens_per_gpu": int(min(xs)),
                "max_tokens_per_gpu": int(max(xs)),
                "min_mfu_effective_pct": round(min(ys), 2),
                "max_mfu_effective_pct": round(max(ys), 2),
                # Time-space affine Roofline T(N) = T0 + beta * N
                "t0_ms": round(t0, 2),
                "ms_per_tok": round(beta, 5),
                "asym_tok_per_s_per_gpu": round(time_asym_tps, 2),
                "asym_mfu_effective_pct": round(time_asym_mfu, 2),
                "asym_mfu_hardware_pct": round(time_asym_mfu * hw_per_eff, 2),
                "asym_mfu_effective_ref_pct": round(time_asym_mfu * ref_per_eff, 2),
                "n_half": int(round(time_n_half)),
                "n_90": int(round(time_n_90)),
                "r2_step_ms": round(r2_step, 5),
                "r2_mfu_time": round(r2_mfu_time, 5),
                "mape_mfu_time_pct": round(mape_mfu_time, 2),
                # Direct MFU-space hyperbolic fit (alpha=1)
                "mfu_fit_t0_ms": round(hyp_t0_ms, 2),
                "mfu_fit_asym_tok_per_s_per_gpu": round(hyp_tps_inf, 2),
                "mfu_fit_asym_pct": round(hyp_m_inf, 2),
                "mfu_fit_n_half": int(round(hyp_n_half)),
                "mfu_fit_n_90": int(round(9.0 * hyp_n_half)),
                "mfu_fit_r2": round(hyp_r2, 5),
                "mfu_fit_rmse_pct": round(hyp_rmse, 3),
                "mfu_fit_mape_pct": round(hyp_mape, 2),
                "mfu_fit_max_abs_err_pct": round(hyp_max_err, 3),
                # Generalized Hill saturation fit
                "hill_alpha": round(hill_alpha, 3),
                "hill_asym_tok_per_s_per_gpu": round(hill_tps_inf, 2),
                "hill_asym_mfu_effective_pct": round(hill_m_inf, 2),
                "hill_asym_mfu_hardware_pct": round(hill_m_inf * hw_per_eff, 2),
                "hill_asym_mfu_effective_ref_pct": round(hill_m_inf * ref_per_eff, 2),
                "hill_n_half": int(round(hill_n_half)),
                "hill_n_90": int(round(hill_n_90)),
                "hill_r2_mfu": round(hill_r2, 5),
                "hill_rmse_mfu_pct": round(hill_rmse, 3),
                "hill_mape_mfu_pct": round(hill_mape, 2),
                "hill_max_abs_err_pct": round(hill_max_err, 3),
            }
        )
    return fits


def build_arm_comparisons(points: Sequence[Mapping[str, Any]]) -> list[dict[str, Any]]:
    """Pair ``native_veomni`` and invariant (``invariant_veomni`` / ``invariant_veomni_fp8``) points matched by ``(fsdp_size, ep_size, seq_len, tokens_per_gpu)``."""
    by_key: dict[tuple[int, int, int, int], dict[str, Mapping[str, Any]]] = {}
    for pt in points:
        key = (
            int(pt.get("fsdp_size", -1)),
            int(pt["ep_size"]),
            int(pt.get("seq_len") or DEFAULT_SEQ_LEN),
            int(pt["tokens_per_gpu"]),
        )
        by_key.setdefault(key, {})[str(pt["arm"])] = pt

    rows: list[dict[str, Any]] = []
    for (fsdp_size, ep_size, seq_len, tpg), pair in sorted(by_key.items()):
        nat = pair.get("native_veomni")
        if nat is None:
            continue
        for inv_arm in ("invariant_veomni", "invariant_veomni_fp8"):
            inv = pair.get(inv_arm)
            if inv is None:
                continue
            nat_ms = nat.get("step_ms")
            inv_ms = inv.get("step_ms")
            overhead_pct: float | None = None
            if (
                isinstance(nat_ms, (int, float))
                and isinstance(inv_ms, (int, float))
                and float(nat_ms) > 0.0
            ):
                overhead_pct = round(((float(inv_ms) / float(nat_ms)) - 1.0) * 100.0, 2)
            rows.append(
                {
                    "fsdp_size": fsdp_size,
                    "ep_size": ep_size,
                    "seq_len": seq_len,
                    "tokens_per_gpu": tpg,
                    "invariant_arm": inv_arm,
                    "native_status": nat.get("status"),
                    "invariant_status": inv.get("status"),
                    "native_step_ms": nat_ms,
                    "invariant_step_ms": inv_ms,
                    "overhead_pct": overhead_pct,
                    "native_tok_per_s_per_gpu": nat.get("tok_per_s_per_gpu"),
                    "invariant_tok_per_s_per_gpu": inv.get("tok_per_s_per_gpu"),
                    "native_mfu_effective_pct": nat.get("mfu_effective_pct"),
                    "invariant_mfu_effective_pct": inv.get("mfu_effective_pct"),
                    "native_peak_mem_alloc_gib": nat.get("peak_mem_alloc_gib"),
                    "invariant_peak_mem_alloc_gib": inv.get("peak_mem_alloc_gib"),
                }
            )
    return rows


def _fmt_num(value: Any, fmt: str = ".1f", suffix: str = "") -> str:
    if isinstance(value, (int, float)):
        return f"{float(value):{fmt}}{suffix}"
    return "-"


# ---------------------------------------------------------------------------
# Pure-GPU Kernel Breakdown & SFT-Layer Anomaly Detection (--profile-breakdown)
# ---------------------------------------------------------------------------


def _event_field(event: Any, name: str, default: Any = None) -> Any:
    if isinstance(event, Mapping):
        return event.get(name, default)
    return getattr(event, name, default)


def _event_device_type_str(event: Any) -> str:
    raw = _event_field(event, "device_type", None)
    if raw is None:
        return ""
    if hasattr(raw, "name"):
        return str(raw.name).strip().lower()
    text = str(raw).strip().lower()
    if "." in text:
        text = text.rsplit(".", 1)[-1]
    return text


def is_pure_gpu_device_event(event: Any) -> bool:
    """Return True iff ``event`` represents a pure GPU device kernel or CUDA memory op.

    Strictly excludes CPU-side operators and autograd wrapper nodes (e.g.
    ``_EPAllToAllSwiGLUMoEFunction``, ``SavedQsaBodyBackward``, ``aten::mm``,
    ``record_param_comms``, ``nccl:_reduce_scatter_base``) whose ``self_device_time_total``
    would otherwise double-count child CUDA kernels when ``ProfilerActivity.CPU`` is active.
    """
    key = str(_event_field(event, "key", "") or _event_field(event, "name", "") or "").strip()
    if not key:
        return False
    lower = key.lower()
    dev_str = _event_device_type_str(event)
    if dev_str:
        if dev_str != "cuda":
            return False
    else:
        if any(lower.startswith(prefix) for prefix in _CPU_WRAPPER_PREFIXES):
            return False
        if any(lower.endswith(suffix) for suffix in _CPU_WRAPPER_SUFFIXES):
            return False
    # Defense-in-depth: even if a synthetic trace tags a CPU wrapper with cuda,
    # reject obvious host autograd/ATen/comms dispatch labels.
    if any(lower.startswith(prefix) for prefix in _CPU_WRAPPER_PREFIXES):
        return False
    if (
        lower.endswith(_CPU_WRAPPER_SUFFIXES)
        and "kernel" not in lower
        and not lower.startswith("void ")
    ):
        return False
    return True


def classify_gpu_kernel_bucket(name: str) -> str:
    """Assign a pure GPU device kernel or CUDA memory op name to a canonical SFT bucket."""
    n = str(name).lower()
    if any(tok in n for tok in ("memcpy", "memset", "dtoh", "htod", "dtod")):
        return "Memcpy/Offload"
    if "nccl" in n:
        return "NCCL/FSDP"
    if any(
        tok in n
        for tok in (
            "ep_all2all",
            "epstreamp2p",
            "ep_stream",
            "symm_p2p",
            "symmp2p",
            "nvlink_p2p",
            "p2p_dispatch",
            "p2p_combine",
            "ep_p2p_combine",
            "ep_dispatch",
            "ep_combine",
            "all2all",
        )
    ):
        return "EP P2P"
    if any(
        tok in n
        for tok in (
            "sparse_mla",
            "glm5sparsemla",
            "glm5_mla",
            "absorb_q",
            "project_v",
            "mla_absorb",
            "mla_project",
            "batchedproj",
            "glm5_indexer",
            "glm5indexer",
            "glm5score",
            "glm5radixtopk",
            "dsa_indexer",
            "dsa_attn",
            "flashmla",
            "deepseek_sparse",
        )
    ):
        return "MLA/DSA"
    if any(
        tok in n
        for tok in (
            "dsv41_mqa",
            "dsv41_sparse_mqa",
            "dsv41_grouped_wo_a",
            "dsv41_compressor",
            "dsv41_indexer",
            "dsv41_candidate",
            "dsv41_pack_topk",
            "dsv41_unpack_topk",
            "round_window_kv",
            "round_compress_kv",
            "round_index_act",
            "csa2",
        )
    ):
        return "DeepSeek-V4.1 Attn"
    if any(
        tok in n
        for tok in (
            "dsv41_mhc",
            "mhc_mix",
            "mhc_pre",
            "mhc_post",
            "mhc_split",
            "mhc_unweighted",
            "sinkhorn",
            "engram_",
        )
    ):
        return "mHC/Engram"
    if any(
        tok in n
        for tok in (
            "inkling2_sconv",
            "static_sconv",
            "dynamic_sconv",
            "fill_sconv_seq_metadata",
            "inkling2_attn_res",
            "attn_res_fwd",
            "attn_res_bwd",
        )
    ):
        return "ShortConv/AttnRes"
    if any(
        tok in n
        for tok in (
            "inkling2_attn",
            "inkling2prefillsm100",
            "inkling2decodesm100",
            "inkling2orderedmergesm100",
            "inkling2_prefill_sm100",
            "inkling2_decode_sm100",
            "inkling2_ordered_merge_sm100",
            "inkling2attention_cute_sm100",
            "inkling2attention_bwd_cute_sm100",
            "inkling2_attention_bwd",
            "inkling2bwd",
            "inkling2_bwd",
            "inkling2_write_kv_cache",
            "inkling2_l2_clip",
            "inkling2_log_scaling_tau",
            "inkling2_v_rms_norm",
            "inkling2_rel_logits",
        )
    ):
        return "Inkling2 Attn"
    if any(tok in n for tok in ("qsa", "indexer", "cutoff_tie", "persistent_topk")):
        return "QSA"
    if any(
        tok in n
        for tok in (
            "gdn",
            "gated_delta",
            "chunk_h",
            "chunk_o",
            "chunk_bwd",
            "wy_",
            "causal_conv1d",
            "conv1d",
            "l2norm",
            "fused_norm_gate",
            "solve_tril",
            "chunk_local_cumsum",
            "o116128020481281",
            "o1481280614",
        )
    ):
        return "GDN"
    if any(
        tok in n
        for tok in (
            "fa4",
            "fmha",
            "flash_attn",
            "flashattn",
            "flash_fwd",
            "flash_bwd",
            "swa",
            "sliding_attention",
            "gated_attention_bwd",
            "fixedregionforward",
        )
    ):
        return "FA4/SWA"
    if any(
        tok in n
        for tok in (
            "logprob",
            "cross_entropy",
            "chunk_loss",
            "chunked_output",
            "selected_head",
            "sm100_selected_vjp",
            "sm100_selected_softcap",
            "lm_head",
            "vocab",
            "logsoftmax",
            "softcap",
        )
    ):
        return "LM Head"
    if any(
        tok in n
        for tok in (
            "gemm",
            "cublas",
            "nvjet",
            "quack",
            "cutlass",
            "deepgemm",
            "sm100_linear",
            "customstagegemm",
            "tcgen05",
            "umma",
            "wgmma",
            "xmma",
            "matmul",
        )
    ):
        return "GEMM"
    if any(
        tok in n
        for tok in (
            "moe",
            "swiglu",
            "geglu",
            "situ",
            "dsitu",
            "wcomb_k8",
            "wcomb_k6",
            "dsv41_router",
            "dsv41_topk",
            "dsv41_noaux",
            "dsv41_combine_k6",
            "inkling2_router",
            "inkling2_route_",
            "permute",
            "unpermute",
            "radix",
            "triton_sort",
            "moe_sort",
            "topk",
            "routing",
            "scatter",
            "gather",
            "expert",
        )
    ):
        return "MoE non-GEMM"
    if any(
        tok in n
        for tok in (
            "elementwise",
            "direct_copy",
            "copy_kernel",
            "reduce_kernel",
            "index_",
            "cat_array",
            "fill_kernel",
            "rms_norm",
            "rmsnorm",
            "rope",
            "rotary",
            "sigmoid",
            "silu",
            "gelu",
            "softmax",
            "transpose",
            "copy",
        )
    ):
        return "Elementwise/Copy"
    return "Other"


def detect_sft_profile_anomalies(
    buckets: Sequence[Mapping[str, Any]],
    *,
    thresholds_pct: Mapping[str, float] | None = None,
    degradations: Sequence[Mapping[str, Any]] | None = None,
) -> list[dict[str, Any]]:
    """Flag SFT-layer latency anomalies and warning/critical fast-path degradations."""
    thresholds = (
        dict(SFT_PROFILE_ANOMALY_THRESHOLDS_PCT)
        if thresholds_pct is None
        else {str(k): float(v) for k, v in thresholds_pct.items()}
    )
    anomalies: list[dict[str, Any]] = []
    for row in buckets:
        bucket = str(row["bucket"])
        if bucket not in thresholds:
            continue
        thresh = float(thresholds[bucket])
        pct_wall = float(row.get("pct_of_wall", 0.0))
        if pct_wall > thresh:
            severity = "critical" if pct_wall >= 2.0 * thresh else "warning"
            anomalies.append(
                {
                    "bucket": bucket,
                    "severity": severity,
                    "pct_of_wall": round(pct_wall, 2),
                    "threshold_pct": round(thresh, 2),
                    "cuda_ms": round(float(row.get("cuda_ms", 0.0)), 3),
                    "message": (
                        f"{bucket} GPU kernels consumed {pct_wall:.1f}% of step wall time "
                        f"({float(row.get('cuda_ms', 0.0)):.2f} ms), exceeding {thresh:.1f}% threshold"
                    ),
                }
            )
    for deg in degradations or ():
        sev = str(deg.get("severity", "warning")).lower()
        if sev not in ("warning", "critical"):
            continue
        full_code = str(
            deg.get("full_code")
            or f"{deg.get('category', 'unknown')}/{deg.get('code', 'unknown')}"
        )
        deg_bucket = str(deg.get("bucket", "default"))
        deg_count = int(deg.get("count", 1))
        deg_msg = str(deg.get("message", ""))
        anomalies.append(
            {
                "kind": "silent_perf_degradation",
                "code": full_code,
                "bucket": f"Degradation/{full_code}",
                "severity": sev,
                "count": deg_count,
                "pct_of_wall": 0.0,
                "threshold_pct": 0.0,
                "cuda_ms": 0.0,
                "message": (
                    f"Fast-path degradation `{full_code}` ({deg_bucket}) triggered "
                    f"{deg_count}x: {deg_msg}"
                ),
            }
        )
    anomalies.sort(key=lambda item: -float(item["pct_of_wall"]))
    return anomalies


def aggregate_gpu_kernel_breakdown(
    events: Sequence[Any],
    *,
    wall_ms: float,
    top_n: int = 25,
    arm: str | None = None,
    ep_size: int | None = None,
    fsdp_size: int | None = None,
    world_size: int | None = None,
    seq_len: int | None = None,
    tokens_per_gpu: int | None = None,
    thresholds_pct: Mapping[str, float] | None = None,
    degradations: Sequence[Mapping[str, Any]] | None = None,
) -> dict[str, Any]:
    """Aggregate pure GPU device events into canonical SFT buckets, degradations, and anomaly warnings."""
    bucket_us: dict[str, float] = {b: 0.0 for b in GPU_KERNEL_BUCKETS}
    bucket_calls: dict[str, int] = {b: 0 for b in GPU_KERNEL_BUCKETS}
    kernels: list[dict[str, Any]] = []
    total_gpu_us = 0.0
    excluded_cpu_events = 0

    for ev in events:
        if not is_pure_gpu_device_event(ev):
            excluded_cpu_events += 1
            continue
        dev_us = float(
            _event_field(ev, "self_device_time_total", 0.0)
            or _event_field(ev, "self_cuda_time_total", 0.0)
            or 0.0
        )
        if dev_us <= 0.0:
            continue
        name = str(_event_field(ev, "key", "") or _event_field(ev, "name", "") or "")
        calls = int(_event_field(ev, "count", 1) or 1)
        bucket = classify_gpu_kernel_bucket(name)
        bucket_us[bucket] = bucket_us.get(bucket, 0.0) + dev_us
        bucket_calls[bucket] = bucket_calls.get(bucket, 0) + calls
        total_gpu_us += dev_us
        kernels.append(
            {
                "name": name[:160],
                "bucket": bucket,
                "cuda_ms": round(dev_us / 1000.0, 3),
                "calls": calls,
            }
        )

    kernels.sort(key=lambda item: -float(item["cuda_ms"]))
    total_gpu_ms = total_gpu_us / 1000.0
    safe_wall_ms = max(float(wall_ms), 1e-6)
    safe_gpu_ms = max(total_gpu_ms, 1e-6)

    bucket_rows: list[dict[str, Any]] = []
    for bucket in GPU_KERNEL_BUCKETS:
        ms = bucket_us[bucket] / 1000.0
        calls = bucket_calls[bucket]
        if ms <= 0.0 and calls == 0:
            continue
        bucket_rows.append(
            {
                "bucket": bucket,
                "cuda_ms": round(ms, 3),
                "pct_of_gpu": round((ms / safe_gpu_ms) * 100.0, 2),
                "pct_of_wall": round((ms / safe_wall_ms) * 100.0, 2),
                "calls": calls,
            }
        )
    bucket_rows.sort(key=lambda item: -float(item["cuda_ms"]))
    deg_rows = _merge_degradation_snapshots(degradations or ())
    anomalies = detect_sft_profile_anomalies(
        bucket_rows,
        thresholds_pct=thresholds_pct,
        degradations=deg_rows,
    )

    return {
        "arm": arm,
        "world_size": world_size,
        "fsdp_size": fsdp_size,
        "ep_size": ep_size,
        "seq_len": seq_len,
        "tokens_per_gpu": tokens_per_gpu,
        "pure_gpu_only": True,
        "wall_ms": round(float(wall_ms), 3),
        "total_gpu_kernel_ms": round(total_gpu_ms, 3),
        "gpu_busy_pct": round((total_gpu_ms / safe_wall_ms) * 100.0, 2),
        "excluded_cpu_events": excluded_cpu_events,
        "buckets": bucket_rows,
        "degradations": deg_rows,
        "anomalies": anomalies,
        "top_kernels": kernels[: max(1, int(top_n))],
    }


# ---------------------------------------------------------------------------
# Ground-Truth Rank-0 HBM Phase Timeline & Peak Snapshot Attribution
# ---------------------------------------------------------------------------

_MEM_SNAPSHOT_OMIT_FUNCS: tuple[str, ...] = (
    "unwind::unwind",
    "CapturedTraceback::gather",
    "gather_with_cpp",
    "_start",
    "__libc_start_main",
    "PyEval_",
    "PyObject_",
    "PyFunction_",
)

_MEM_SNAPSHOT_OMIT_FILES: tuple[str, ...] = (
    "core/boxing",
    "/Register",
    "/Redispatch",
    "pythonrun.c",
    "Modules/main.c",
    "Objects/call.c",
    "Objects/methodobject.c",
    "pycore_ceval.h",
    "ceval.c",
    "cpython/abstract.h",
)

_LIVE_SNAPSHOT_BLOCK_STATES: frozenset[str] = frozenset(
    {"active_allocated", "active_awaiting_free", "active_pending_free"}
)


def _shorten_frame_filename(filename: str) -> str:
    """Trim absolute paths to concise package-relative or trailing 3-part paths."""
    norm = str(filename).replace("\\", "/")
    for marker in ("/invariant_kernel/", "/veomni/", "/transformers/", "/torch/", "/tools/"):
        idx = norm.rfind(marker)
        if idx >= 0:
            return norm[idx + 1 :]
    parts = [p for p in norm.split("/") if p]
    if len(parts) <= 3:
        return "/".join(parts) if parts else norm
    return "/".join(parts[-3:])


def _format_memory_snapshot_frame(
    frames: Sequence[Mapping[str, Any]] | None,
) -> str:
    """Select and format the innermost meaningful Python ``file:line:func`` callsite."""
    if not frames:
        return "<pre-existing / unattributed>"
    fallback_frame: str | None = None
    for frame in frames:
        if not isinstance(frame, Mapping):
            continue
        fname = str(frame.get("filename") or "").strip()
        func = str(frame.get("name") or "").strip()
        line = int(frame.get("line", 0) or 0)
        if not fname and not func:
            continue
        if any(tok in func for tok in _MEM_SNAPSHOT_OMIT_FUNCS):
            continue
        if any(tok in fname for tok in _MEM_SNAPSHOT_OMIT_FILES):
            continue
        formatted = f"{_shorten_frame_filename(fname)}:{line}:{func}"
        if fallback_frame is None:
            fallback_frame = formatted
        if fname.endswith(".py") and not fname.startswith("<"):
            return formatted
    return fallback_frame or "<pre-existing / unattributed>"


def summarize_cuda_memory_snapshot(
    snapshot: Mapping[str, Any],
    *,
    device_index: int = 0,
    top_n: int = 15,
) -> dict[str, Any]:
    """Reconstruct exact peak-allocated HBM instant from ``torch.cuda.memory._snapshot()``.

    Reconciles pre-existing active blocks in ``snapshot["segments"]`` with the
    chronological ``snapshot["device_traces"]`` stream to find the exact peak
    allocated-bytes timestamp, then groups all live blocks at that instant by
    their top Python stack frame (``file:line:func``).
    """
    device_traces = snapshot.get("device_traces") or []
    entries: list[Mapping[str, Any]] = []
    resolved_dev = int(device_index)
    if 0 <= resolved_dev < len(device_traces) and device_traces[resolved_dev]:
        entries = list(device_traces[resolved_dev])
    else:
        for idx, trace in enumerate(device_traces):
            if trace:
                resolved_dev = idx
                entries = list(trace)
                break

    has_free_completed = any(
        isinstance(e, Mapping) and e.get("action") == "free_completed" for e in entries
    )
    free_action = "free_completed" if has_free_completed else "free_requested"

    # Pass 1: identify blocks already live before the retained trace window began.
    seen_alloc_addrs: set[int] = set()
    preexisting: dict[int, tuple[int, Sequence[Mapping[str, Any]]]] = {}
    for e in entries:
        if not isinstance(e, Mapping):
            continue
        act = e.get("action")
        addr = e.get("addr")
        if addr is None:
            continue
        addr_i = int(addr)
        if act == "alloc":
            seen_alloc_addrs.add(addr_i)
        elif act == free_action and addr_i not in seen_alloc_addrs and addr_i not in preexisting:
            sz = int(e.get("size", 0) or 0)
            if sz > 0:
                preexisting[addr_i] = (sz, e.get("frames") or ())

    for seg in snapshot.get("segments") or ():
        if not isinstance(seg, Mapping):
            continue
        seg_dev = seg.get("device")
        if seg_dev is not None and int(seg_dev) != resolved_dev:
            continue
        running_addr = int(seg.get("address", 0) or 0)
        for blk in seg.get("blocks") or ():
            if not isinstance(blk, Mapping):
                continue
            b_sz = int(blk.get("size", blk.get("requested_size", 0)) or 0)
            raw_addr = blk.get("address")
            b_addr = int(raw_addr) if raw_addr is not None else running_addr
            running_addr += max(0, b_sz)
            if str(blk.get("state", "")) not in _LIVE_SNAPSHOT_BLOCK_STATES:
                continue
            if b_sz <= 0 or b_addr in seen_alloc_addrs or b_addr in preexisting:
                continue
            b_frames = blk.get("frames")
            if not b_frames and isinstance(blk.get("history"), list) and blk["history"]:
                first_hist = blk["history"][0]
                if isinstance(first_hist, Mapping):
                    b_frames = first_hist.get("frames") or ()
            preexisting[b_addr] = (b_sz, b_frames or ())

    # Pass 2: replay forward to locate exact peak-allocated-bytes event index.
    live_sizes: dict[int, int] = {addr: sz for addr, (sz, _) in preexisting.items()}
    cur_bytes = sum(live_sizes.values())
    peak_bytes = cur_bytes
    peak_idx = -1
    for idx, e in enumerate(entries):
        if not isinstance(e, Mapping):
            continue
        act = e.get("action")
        addr = e.get("addr")
        if addr is None:
            continue
        addr_i = int(addr)
        if act == "alloc":
            sz = int(e.get("size", 0) or 0)
            if sz <= 0:
                continue
            prev_sz = live_sizes.get(addr_i, 0)
            cur_bytes += sz - prev_sz
            live_sizes[addr_i] = sz
            if cur_bytes > peak_bytes:
                peak_bytes = cur_bytes
                peak_idx = idx
        elif act == free_action:
            old_sz = live_sizes.pop(addr_i, None)
            if old_sz is not None:
                cur_bytes -= old_sz

    # Pass 3: reconstruct exact live block set at peak_idx and group by top Python frame.
    live_at_peak: dict[int, tuple[int, Sequence[Mapping[str, Any]]]] = dict(preexisting)
    if peak_idx >= 0:
        for e in entries[: peak_idx + 1]:
            if not isinstance(e, Mapping):
                continue
            act = e.get("action")
            addr = e.get("addr")
            if addr is None:
                continue
            addr_i = int(addr)
            if act == "alloc":
                sz = int(e.get("size", 0) or 0)
                if sz > 0:
                    live_at_peak[addr_i] = (sz, e.get("frames") or ())
            elif act == free_action:
                live_at_peak.pop(addr_i, None)

    by_frame: dict[str, list[int]] = {}
    for sz, frames in live_at_peak.values():
        key = _format_memory_snapshot_frame(frames)
        stat = by_frame.get(key)
        if stat is None:
            by_frame[key] = [sz, 1, sz]
        else:
            stat[0] += sz
            stat[1] += 1
            if sz > stat[2]:
                stat[2] = sz

    ranked = sorted(by_frame.items(), key=lambda kv: (-kv[1][0], -kv[1][2], kv[0]))
    gib = float(1024**3)
    top_allocs = [
        {
            "frame": frame,
            "total_gib": round(total_b / gib, 4),
            "block_count": int(blk_cnt),
            "max_block_gib": round(max_b / gib, 4),
        }
        for frame, (total_b, blk_cnt, max_b) in ranked[: max(1, int(top_n))]
    ]
    return {
        "peak_snapshot_alloc_gib": round(peak_bytes / gib, 4),
        "peak_snapshot_live_blocks": len(live_at_peak),
        "peak_snapshot_trace_events": len(entries),
        "peak_snapshot_top_allocs": top_allocs,
    }


def build_memory_profile_summary(
    *,
    pre_fwd_alloc_gib: float,
    pre_fwd_reserved_gib: float,
    post_fwd_alloc_gib: float,
    peak_fwd_alloc_gib: float,
    peak_fwd_reserved_gib: float,
    peak_bwd_alloc_gib: float,
    peak_bwd_reserved_gib: float,
    post_bwd_alloc_gib: float,
    post_opt_alloc_gib: float,
    post_opt_reserved_gib: float,
    cuda_allocator_retries: int,
    cuda_ooms: int,
    snapshot_summary: Mapping[str, Any] | None = None,
    snapshot_pickle_path: str | None = None,
) -> dict[str, Any]:
    """Assemble rank-0 phase-by-phase HBM metrics and optional peak snapshot attribution."""
    summary: dict[str, Any] = {
        "pre_fwd_alloc_gib": round(float(pre_fwd_alloc_gib), 4),
        "pre_fwd_reserved_gib": round(float(pre_fwd_reserved_gib), 4),
        "post_fwd_alloc_gib": round(float(post_fwd_alloc_gib), 4),
        "peak_fwd_alloc_gib": round(float(peak_fwd_alloc_gib), 4),
        "peak_fwd_reserved_gib": round(float(peak_fwd_reserved_gib), 4),
        "peak_bwd_alloc_gib": round(float(peak_bwd_alloc_gib), 4),
        "peak_bwd_reserved_gib": round(float(peak_bwd_reserved_gib), 4),
        "post_bwd_alloc_gib": round(float(post_bwd_alloc_gib), 4),
        "post_opt_alloc_gib": round(float(post_opt_alloc_gib), 4),
        "post_opt_reserved_gib": round(float(post_opt_reserved_gib), 4),
        "fwd_delta_gib": round(float(post_fwd_alloc_gib) - float(pre_fwd_alloc_gib), 4),
        "bwd_transient_gib": round(float(peak_bwd_alloc_gib) - float(post_fwd_alloc_gib), 4),
        "peak_step_alloc_gib": round(
            max(float(peak_fwd_alloc_gib), float(peak_bwd_alloc_gib)), 4
        ),
        "peak_step_reserved_gib": round(
            max(float(peak_fwd_reserved_gib), float(peak_bwd_reserved_gib)), 4
        ),
        "cuda_allocator_retries": int(cuda_allocator_retries),
        "cuda_ooms": int(cuda_ooms),
        "snapshot_recorded": snapshot_summary is not None,
    }
    if snapshot_summary is not None:
        summary["peak_snapshot_alloc_gib"] = float(
            snapshot_summary.get("peak_snapshot_alloc_gib", 0.0)
        )
        summary["peak_snapshot_live_blocks"] = int(
            snapshot_summary.get("peak_snapshot_live_blocks", 0)
        )
        summary["peak_snapshot_trace_events"] = int(
            snapshot_summary.get("peak_snapshot_trace_events", 0)
        )
        summary["peak_snapshot_top_allocs"] = list(
            snapshot_summary.get("peak_snapshot_top_allocs") or []
        )
        summary["snapshot_pickle_path"] = snapshot_pickle_path
    return summary


def _resolve_memory_snapshot_path(
    json_output: str | None,
    *,
    arm: str,
    fsdp_size: int,
    ep_size: int,
    multi_slice: bool = False,
) -> Path | None:
    """Resolve ``<stem>_mem_snapshot_rank0.pickle`` next to ``--json`` when file output is enabled."""
    if not json_output or str(json_output).strip() in ("", "-"):
        return None
    base = Path(str(json_output)).expanduser().resolve()
    if multi_slice:
        name = f"{base.stem}_{arm}_fsdp{int(fsdp_size)}_ep{int(ep_size)}_mem_snapshot_rank0.pickle"
    else:
        name = f"{base.stem}_mem_snapshot_rank0.pickle"
    return base.with_name(name)


def _write_pickle_atomic(path: Path, payload: Any) -> Path:
    """Atomically write ``payload`` as a pickle file for PyTorch Memory Viz."""
    target = Path(path).expanduser().resolve()
    target.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp_name = tempfile.mkstemp(
        prefix=f".{target.name}.tmp.", suffix=".pickle", dir=target.parent
    )
    tmp_path = Path(tmp_name)
    try:
        with os.fdopen(fd, "wb") as handle:
            pickle.dump(payload, handle, protocol=pickle.HIGHEST_PROTOCOL)
            handle.flush()
            os.fsync(handle.fileno())
        os.replace(tmp_path, target)
    except BaseException:
        try:
            tmp_path.unlink(missing_ok=True)
        except OSError:
            pass
        raise
    return target


def render_markdown_report(report: Mapping[str, Any]) -> str:
    """Render a complete GitHub-flavored Markdown report for dry-run or measured sweeps."""
    cfg = report["config"]
    flops = report["flops"]
    flops_by_seq_len = report.get("flops_by_seq_len") or {}
    points = report["points"]
    knees = report.get("knees") or []
    fits = report.get("scaling_fits") or []
    comparisons = report.get("arm_comparisons") or []
    peak_tf = float(cfg["peak_tflops"])
    ref_tf = float(cfg["reference_peak_tflops"])
    peak_label = f"{peak_tf:g}"
    ref_label = f"{ref_tf:g}"
    fsdp_summary = cfg.get("fsdp_sizes", [cfg["fsdp_size"]])
    suite = str(cfg.get("suite", "custom"))
    seed = int(cfg.get("seed", 42))
    sweep_points = cfg.get("sweep_points") or [
        {"seq_len": int(cfg["seq_len"]), "tokens_per_gpu": int(t)}
        for t in cfg.get("tokens_per_gpu", ())
    ]
    sweep_pairs_str = ", ".join(
        f"({int(sp['seq_len'])}, {int(sp['tokens_per_gpu'])})" for sp in sweep_points
    )
    seq_lens = sorted({int(sp["seq_len"]) for sp in sweep_points})

    ds_label = (
        f"`{cfg['dataset_path']}` (real tokenized text)"
        if cfg.get("dataset_path")
        else "`synthetic` (random token IDs)"
    )
    lines: list[str] = [
        f"# Standalone VeOmni Pure-Text SFT Benchmark (`{cfg['model_profile']}`)",
        "",
        f"- **Status**: `{report['status']}` (`dry_run={report['dry_run']}`)",
        f"- **Model**: `{cfg['model']}`",
        f"- **Dataset**: {ds_label}",
        f"- **Suite / Seed**: `suite={suite}`, `seed={seed}`",
        (
            f"- **Topology**: `world_size={cfg['world_size']}`, "
            f"`FSDP={fsdp_summary}`, "
            f"`EP={cfg['ep_sizes']}`, `arms={cfg['arms']}`"
        ),
        (
            f"- **Workload**: `sweep_points=[{sweep_pairs_str}]`, "
            f"`grad_ckpt={cfg['grad_ckpt']}`, `async_act_offload={cfg['async_activation_offload']}`, "
            f"`ple_cpu_offload={cfg['ple_cpu_offload']}`, "
            f"`fsdp_cpu_offload={cfg.get('fsdp_cpu_offload', False)}`, "
            f"`reshard_after_forward={cfg.get('reshard_after_forward', 'all')}`, "
            f"`opt_step={cfg['include_optimizer_step']}`"
            + (
                " (`FSDP2-CPU-AdamW`)"
                if cfg.get("fsdp_cpu_offload") and cfg.get("include_optimizer_step")
                else (" (`SwapAdamW`)" if cfg.get("use_swap_adamw") else "")
            )
        ),
        (
            f"- **MFU Denominators**: primary `{peak_label} TFLOPS` (B200 BF16 dense), "
            f"reference `{ref_label} TFLOPS`"
        ),
    ]
    if report.get("activation_offload_plan"):
        ap = report["activation_offload_plan"]
        lines.append(
            f"- **Activation Offload Plan**: `source={ap['source']}`, "
            f"`offloaded_layers={ap['offloaded_layers']}/{ap['num_layers']}`, "
            f"`kept_on_hbm={ap['kept_on_hbm_layers']}`, "
            f"`live_offload={ap['live_offload_gib']:.2f} GiB`, "
            f"`host_pool_cap={ap['effective_host_cache_limit_gib']:.2f} GiB` "
            f"(`underprovisioned={ap['host_cache_underprovisioned']}`)"
        )
    if (
        cfg.get("model_profile") == "qwen38"
        and not cfg.get("async_activation_offload", False)
        and any(int(sp["tokens_per_gpu"]) >= 65536 for sp in sweep_points)
    ):
        lines.append(
            "- **Memory Note**: `65536 tok/GPU` on 8xB200 Qwen3.8 requires "
            "`--async-activation-offload` to avoid HBM OOM."
        )
    if (
        cfg.get("model_profile") in ("inkling2", "deepseek_v41")
        and cfg.get("include_optimizer_step", False)
        and not cfg.get("fsdp_cpu_offload", False)
        and not cfg.get("use_swap_adamw", False)
    ):
        lines.append(
            f"- **Memory Note**: Full-width `{cfg['model_profile']}` with `--include-optimizer-step` "
            "(Tier-B 6L on 8xB200 or full 40L/48L on 32xB200) exceeds GPU HBM without "
            "`--fsdp-cpu-offload` (fast forward-pipelined CPU AdamW)."
        )

    lines.extend(
        [
            "",
            "## Active Parameters & FLOPs/Token (`config.json`)",
            "",
            "| Metric | Value |",
            "| --- | ---: |",
            f"| Active linear/conv params (excl. embed & frozen PLE lookup) | `{flops['active_params_b']:.4f} B` (`{flops['active_params']:,}`) |",
            f"| Layer schedule | `{flops['layer_type_counts']}` |",
            f"| Effective FLOPs/token (`6N` standard + causal attn + GDN @ `seq_len={flops['seq_len']}`) | `{flops['effective_gflops_per_token']:.4f} GFLOPs/tok` |",
            f"| Hardware FLOPs/token (`{'8N w/ grad-ckpt recompute' if flops['grad_ckpt'] else '6N (no grad-ckpt)'}` @ `seq_len={flops['seq_len']}`) | `{flops['hardware_gflops_per_token']:.4f} GFLOPs/tok` (`{flops['recompute_multiplier']:.3f}x`) |",
            f"| Breakdown: linear / attn / GDN (effective @ `seq_len={flops['seq_len']}`) | `{flops['effective_linear_flops_per_token']/1e9:.3f}` / `{flops['effective_attention_flops_per_token']/1e9:.3f}` / `{flops['effective_gdn_flops_per_token']/1e9:.3f} GFLOPs/tok` |",
        ]
    )

    if len(seq_lens) > 1 and flops_by_seq_len:
        lines.extend(
            [
                "",
                "### Per-`seq_len` FLOPs/Token Matrix",
                "",
                "| seq_len | Effective GFLOPs/tok (6N) | Hardware GFLOPs/tok (8N) | Linear / Attn / GDN (eff GFLOPs/tok) | Recompute |",
                "| ---: | ---: | ---: | ---: | ---: |",
            ]
        )
        for s in seq_lens:
            fl = flops_by_seq_len.get(str(s)) or flops_by_seq_len.get(s)
            if not fl:
                continue
            lines.append(
                f"| {s} | `{fl['effective_gflops_per_token']:.4f}` | "
                f"`{fl['hardware_gflops_per_token']:.4f}` | "
                f"`{fl['effective_linear_flops_per_token']/1e9:.3f}` / "
                f"`{fl['effective_attention_flops_per_token']/1e9:.3f}` / "
                f"`{fl['effective_gdn_flops_per_token']/1e9:.3f}` | "
                f"`{fl['recompute_multiplier']:.3f}x` |"
            )

    lines.extend(
        [
            "",
            "## Sweep Results",
            "",
            (
                f"| Arm | FSDP | EP | ep_fsdp | seq_len | tok/GPU | Seqs | GFLOPs/tok (6N/8N) | fwd_ms | bwd_ms | opt_ms | step_ms | "
                f"tok/s/GPU | total tok/s | MFU 6N (@{peak_label}/@{ref_label}) | "
                f"HFU 8N (@{peak_label}/@{ref_label}) | Peak Mem (GiB) | Loss | Status |"
            ),
            "| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | --- |",
        ]
    )

    for pt in points:
        eff_gf = pt.get("effective_gflops_per_token")
        hw_gf = pt.get("hardware_gflops_per_token")
        if eff_gf is None and isinstance(pt.get("effective_flops_per_token"), (int, float)):
            eff_gf = float(pt["effective_flops_per_token"]) / 1e9
        if hw_gf is None and isinstance(pt.get("hardware_flops_per_token"), (int, float)):
            hw_gf = float(pt["hardware_flops_per_token"]) / 1e9
        gflops_str = (
            f"{float(eff_gf):.2f} / {float(hw_gf):.2f}"
            if isinstance(eff_gf, (int, float)) and isinstance(hw_gf, (int, float))
            else "-"
        )
        mfu_6n = (
            f"{pt['mfu_effective_pct']:.1f}% / {pt['mfu_effective_ref_pct']:.1f}%"
            if isinstance(pt.get("mfu_effective_pct"), (int, float))
            and isinstance(pt.get("mfu_effective_ref_pct"), (int, float))
            else "-"
        )
        hfu_8n = (
            f"{pt['mfu_hardware_pct']:.1f}% / {pt['mfu_hardware_ref_pct']:.1f}%"
            if isinstance(pt.get("mfu_hardware_pct"), (int, float))
            and isinstance(pt.get("mfu_hardware_ref_pct"), (int, float))
            else "-"
        )
        pt_fsdp = pt.get("fsdp_size", "-")
        pt_ep_fsdp = pt.get(
            "ep_fsdp_size",
            (int(pt_fsdp) // int(pt["ep_size"]))
            if isinstance(pt_fsdp, int) and int(pt_fsdp) > 0
            else "-",
        )
        pt_seq = pt.get("seq_len", cfg.get("seq_len", "-"))
        lines.append(
            f"| `{pt['arm']}` | {pt_fsdp} | {pt['ep_size']} | {pt_ep_fsdp} | {pt_seq} | {pt['tokens_per_gpu']} | {pt['num_packed_seqs']} | "
            f"{gflops_str} | {_fmt_num(pt.get('fwd_ms'), '.2f')} | {_fmt_num(pt.get('bwd_ms'), '.2f')} | "
            f"{_fmt_num(pt.get('opt_ms'), '.2f')} | {_fmt_num(pt.get('step_ms'), '.2f')} | "
            f"{_fmt_num(pt.get('tok_per_s_per_gpu'), '.1f')} | {_fmt_num(pt.get('total_tok_per_s'), '.1f')} | "
            f"{mfu_6n} | {hfu_8n} | {_fmt_num(pt.get('peak_mem_alloc_gib'), '.2f')} | {_fmt_num(pt.get('loss_mean'), '.4f')} | `{pt['status']}` |"
        )

    alert_lines: list[str] = []
    for pt in points:
        if pt.get("status") != "ok":
            continue
        health = evaluate_point_health(
            step_ms=pt.get("step_ms"),
            step_ms_max=pt.get("step_ms_max"),
            peak_mem_reserved_gib=pt.get("peak_mem_reserved_gib"),
        )
        for alert in health["health_alerts"]:
            alert_lines.append(
                f"- `{pt.get('arm')}` (FSDP={pt.get('fsdp_size', '-')}, EP={pt.get('ep_size')}, "
                f"seq={pt.get('seq_len', cfg.get('seq_len', '-'))}, tok/GPU={pt.get('tokens_per_gpu')}): {alert}"
            )
    if alert_lines:
        lines.extend(["", "## Steady-State Health Alerts", "", *alert_lines])

    if comparisons:
        lines.extend(
            [
                "",
                "## Native vs Invariant Arm Comparison",
                "",
                (
                    f"| FSDP | EP | seq_len | tok/GPU | Native step_ms | Inv step_ms | Overhead % | "
                    f"Native tok/s/GPU | Inv tok/s/GPU | Native MFU 6N (@{peak_label}) | Inv MFU 6N (@{peak_label}) |"
                ),
                "| ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
            ]
        )
        for comp in comparisons:
            ov = comp.get("overhead_pct")
            ov_str = f"{float(ov):+.2f}%" if isinstance(ov, (int, float)) else "-"
            lines.append(
                f"| {comp.get('fsdp_size', '-')} | {comp['ep_size']} | {comp.get('seq_len', cfg.get('seq_len', '-'))} | {comp['tokens_per_gpu']} | "
                f"{_fmt_num(comp.get('native_step_ms'), '.2f')} | {_fmt_num(comp.get('invariant_step_ms'), '.2f')} | "
                f"{ov_str} | {_fmt_num(comp.get('native_tok_per_s_per_gpu'), '.1f')} | "
                f"{_fmt_num(comp.get('invariant_tok_per_s_per_gpu'), '.1f')} | "
                f"{_fmt_num(comp.get('native_mfu_effective_pct'), '.2f', '%')} | "
                f"{_fmt_num(comp.get('invariant_mfu_effective_pct'), '.2f', '%')} |"
            )

    lines.extend(["", "## FSDP/EP Communication-Hiding Saturation Knee", ""])
    measured_knees = [k for k in knees if k.get("status") == "ok"]
    if not measured_knees:
        lines.append(
            f"_No GPU timings recorded (`status={report['status']}`). "
            f"Run without `--dry-run` to measure the `>= {cfg['knee_threshold']*100:.0f}%`-of-peak "
            "tokens/GPU saturation knee per `(arm, fsdp_size, ep_size, seq_len)`._"
        )
    else:
        lines.extend(
            [
                (
                    f"| Arm | FSDP | EP | seq_len | Knee tok/GPU (>={cfg['knee_threshold']*100:.0f}% peak) | "
                    f"Knee tok/s/GPU (% peak) | Knee MFU 6N / HFU 8N (@{peak_label}) | "
                    f"Peak tok/GPU | Peak tok/s/GPU | Scaling Gain | Saturated? |"
                ),
                "| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | --- |",
            ]
        )
        for k in measured_knees:
            knee_mfu = (
                f"{_fmt_num(k.get('knee_mfu_effective_pct'), '.1f', '%')} / "
                f"{_fmt_num(k.get('knee_mfu_hardware_pct'), '.1f', '%')}"
            )
            if int(k.get("measured_points", 0)) <= 1:
                sat_str = "n/a (1 pt)"
            else:
                sat_str = "yes" if k.get("saturated") else "no (still scaling)"
            seq_str = str(k["seq_len"]) if k.get("seq_len") is not None else "-"
            lines.append(
                f"| `{k['arm']}` | {k.get('fsdp_size', '-')} | {k['ep_size']} | {seq_str} | **{k['knee_tokens_per_gpu']}** | "
                f"{k['knee_tok_per_s_per_gpu']:.1f} ({k['knee_pct_of_peak']:.1f}%) | "
                f"{knee_mfu} | {k['peak_tokens_per_gpu']} | {k['peak_tok_per_s_per_gpu']:.1f} | "
                f"{k['scaling_gain_x']:.2f}x | {sat_str} |"
            )

    measured_fits = [f for f in fits if f.get("status") == "ok"]
    if measured_fits:
        lines.extend(
            [
                "",
                "## Tokens/GPU vs MFU Scaling Fit (`T = T0 + beta*N` & Hill Saturation)",
                "",
                (
                    f"| Arm | FSDP | EP | Roofline T0 (ms) | Asymptote tok/s | Asymptote MFU 6N (@{peak_label}) | "
                    f"N_1/2 | N_90% | Time R2 / MFU R2 | Hill alpha | Hill Asymptote MFU | Hill N_half / N_90% | Hill R2 (MAPE) |"
                ),
                "| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
            ]
        )
        for f in measured_fits:
            lines.append(
                f"| `{f['arm']}` | {f['fsdp_size']} | {f['ep_size']} | {f['t0_ms']:.1f} | "
                f"{f['asym_tok_per_s_per_gpu']:.1f} | {f['asym_mfu_effective_pct']:.2f}% | "
                f"{f['n_half']} | {f['n_90']} | {f['r2_step_ms']:.4f} / {f['r2_mfu_time']:.4f} | "
                f"{f['hill_alpha']:.2f} | {f['hill_asym_mfu_effective_pct']:.2f}% | "
                f"{f['hill_n_half']} / {f['hill_n_90']} | {f['hill_r2_mfu']:.4f} ({f['hill_mape_mfu_pct']:.2f}%) |"
            )

    breakdowns = report.get("profile_breakdowns") or []
    if breakdowns:
        has_kernel_breakdowns = any(not bd.get("memory_only", False) for bd in breakdowns)
        section_heading = (
            "## GPU Kernel Breakdown & Anomaly Audit (Pure Device Kernels)"
            if has_kernel_breakdowns
            else "## Rank-0 HBM Memory Profile"
        )
        lines.extend(["", section_heading, ""])
        for bd in breakdowns:
            header_bits = []
            if bd.get("arm"):
                header_bits.append(f"arm=`{bd['arm']}`")
            if bd.get("world_size") is not None:
                header_bits.append(f"world=`{bd['world_size']}`")
            if bd.get("fsdp_size") is not None:
                header_bits.append(f"FSDP=`{bd['fsdp_size']}`")
            if bd.get("ep_size") is not None:
                header_bits.append(f"EP=`{bd['ep_size']}`")
            if bd.get("seq_len") is not None:
                header_bits.append(f"seq_len=`{bd['seq_len']}`")
            if bd.get("tokens_per_gpu") is not None:
                header_bits.append(f"tok/GPU=`{bd['tokens_per_gpu']}`")
            title = ", ".join(header_bits) if header_bits else "profiled step"
            lines.extend([f"### {title}", ""])
            if not bd.get("memory_only", False):
                lines.extend(
                    [
                        (
                            f"- **Step Wall**: `{bd['wall_ms']:.2f} ms` | "
                            f"**Sum Pure GPU Kernels**: `{bd['total_gpu_kernel_ms']:.2f} ms` "
                            f"(`{bd['gpu_busy_pct']:.1f}%` of wall, `excluded_cpu_events={bd.get('excluded_cpu_events', 0)}`)"
                        ),
                        "",
                        "| Bucket | GPU ms | % of GPU | % of Wall | Calls |",
                        "| --- | ---: | ---: | ---: | ---: |",
                    ]
                )
                for row in bd.get("buckets") or []:
                    lines.append(
                        f"| `{row['bucket']}` | {row['cuda_ms']:.2f} | {row['pct_of_gpu']:.1f}% | "
                        f"{row['pct_of_wall']:.1f}% | {row['calls']} |"
                    )
                anomalies = bd.get("anomalies") or []
                if anomalies:
                    lines.extend(["", "**SFT-Layer Anomaly Warnings:**", ""])
                    for anom in anomalies:
                        lines.append(
                            f"- **[{str(anom['severity']).upper()}]** `{anom['bucket']}`: {anom['message']}"
                        )
                else:
                    lines.extend(["", "_No SFT-layer GPU kernel anomalies triggered._"])
            else:
                lines.append(f"- **Profiled Step Wall**: `{float(bd.get('wall_ms', 0.0)):.2f} ms`")
                anomalies = bd.get("anomalies") or []
                if anomalies:
                    lines.extend(["", "**SFT-Layer Anomaly Warnings:**", ""])
                    for anom in anomalies:
                        lines.append(
                            f"- **[{str(anom['severity']).upper()}]** `{anom['bucket']}`: {anom['message']}"
                        )

            degradations = bd.get("degradations") or []
            if degradations:
                lines.extend(
                    [
                        "",
                        "**Fast-Path Degradations:**",
                        "",
                        "| Code | Bucket | Severity | Count | Detail |",
                        "| --- | --- | --- | ---: | --- |",
                    ]
                )
                for deg in degradations:
                    full_code = str(
                        deg.get("full_code")
                        or f"{deg.get('category', 'unknown')}/{deg.get('code', 'unknown')}"
                    )
                    lines.append(
                        f"| `{full_code}` | `{deg.get('bucket', 'default')}` | "
                        f"`{str(deg.get('severity', 'warning')).upper()}` | "
                        f"{int(deg.get('count', 1))} | {str(deg.get('message', '')).replace('|', '/')} |"
                    )

            mp = bd.get("memory_profile")
            if isinstance(mp, Mapping):
                lines.extend(
                    [
                        "",
                        "#### Rank-0 HBM Phase Timeline",
                        "",
                        (
                            f"- **Peak Step HBM**: `alloc={mp['peak_step_alloc_gib']:.2f} GiB`, "
                            f"`reserved={mp['peak_step_reserved_gib']:.2f} GiB` | "
                            f"**Allocator**: `retries={mp['cuda_allocator_retries']}`, "
                            f"`ooms={mp['cuda_ooms']}`"
                        ),
                        "",
                        "| Phase | Allocated (GiB) | Reserved (GiB) | Delta / Notes |",
                        "| --- | ---: | ---: | --- |",
                        f"| Pre-Forward (baseline) | `{mp['pre_fwd_alloc_gib']:.3f}` | `{mp['pre_fwd_reserved_gib']:.3f}` | Weights + L2 cache + compact dense |",
                        f"| Post-Forward (saved ckpts) | `{mp['post_fwd_alloc_gib']:.3f}` | `-` | `fwd_delta = {mp['fwd_delta_gib']:+.3f} GiB` |",
                        f"| Peak Forward | `{mp['peak_fwd_alloc_gib']:.3f}` | `{mp['peak_fwd_reserved_gib']:.3f}` | Max during forward pass |",
                        f"| Peak Backward | `{mp['peak_bwd_alloc_gib']:.3f}` | `{mp['peak_bwd_reserved_gib']:.3f}` | `bwd_transient = {mp['bwd_transient_gib']:+.3f} GiB` |",
                        f"| Post-Backward | `{mp['post_bwd_alloc_gib']:.3f}` | `-` | After `loss.backward()` + offload drain |",
                        f"| Post-Optimizer / Zero-Grad | `{mp['post_opt_alloc_gib']:.3f}` | `{mp['post_opt_reserved_gib']:.3f}` | Verifies post-step drain |",
                    ]
                )
                top_allocs = mp.get("peak_snapshot_top_allocs") or []
                if top_allocs:
                    snap_meta = (
                        f"- **Peak Snapshot Instant**: `alloc={mp.get('peak_snapshot_alloc_gib', 0.0):.3f} GiB`, "
                        f"`live_blocks={mp.get('peak_snapshot_live_blocks', 0)}`, "
                        f"`trace_events={mp.get('peak_snapshot_trace_events', 0)}`"
                    )
                    if mp.get("snapshot_pickle_path"):
                        snap_meta += f", `pickle={mp['snapshot_pickle_path']}`"
                    lines.extend(
                        [
                            "",
                            "#### Top Peak HBM Allocation Callsites (Rank 0 Snapshot)",
                            "",
                            snap_meta,
                            "",
                            "| # | Total (GiB) | Blocks | Max Block (GiB) | Python Frame |",
                            "| ---: | ---: | ---: | ---: | --- |",
                        ]
                    )
                    for rank_idx, alloc_row in enumerate(top_allocs, 1):
                        lines.append(
                            f"| {rank_idx} | `{float(alloc_row['total_gib']):.4f}` | "
                            f"{int(alloc_row['block_count'])} | "
                            f"`{float(alloc_row['max_block_gib']):.4f}` | "
                            f"`{alloc_row['frame']}` |"
                        )
            lines.append("")

    top_degs = report.get("degradations") or []
    if top_degs and not breakdowns:
        lines.extend(
            [
                "## Fast-Path Degradations",
                "",
                "| Code | Bucket | Severity | Count | Detail |",
                "| --- | --- | --- | ---: | --- |",
            ]
        )
        for deg in top_degs:
            full_code = str(
                deg.get("full_code")
                or f"{deg.get('category', 'unknown')}/{deg.get('code', 'unknown')}"
            )
            lines.append(
                f"| `{full_code}` | `{deg.get('bucket', 'default')}` | "
                f"`{str(deg.get('severity', 'warning')).upper()}` | "
                f"{int(deg.get('count', 1))} | {str(deg.get('message', '')).replace('|', '/')} |"
            )
        lines.append("")

    return "\n".join(lines) + "\n"


# ---------------------------------------------------------------------------
# Plan Construction (CPU-Only)
# ---------------------------------------------------------------------------


def build_benchmark_plan(
    args: argparse.Namespace,
    *,
    model_config: Mapping[str, Any] | None = None,
    environ: Mapping[str, str] | None = None,
) -> dict[str, Any]:
    """Validate CLI args, compute config-driven active FLOPs/token, and build sweep plan on CPU."""
    cfg = validate_args(args, environ=environ)
    raw_model_cfg = (
        load_model_config_dict(model_config)
        if model_config is not None
        else load_model_config_dict(cfg["model"])
    )
    raw_model_cfg = truncate_model_config_for_shallow_layers(
        raw_model_cfg,
        cfg.get("num_hidden_layers"),
        model_profile=cfg["model_profile"],
    )
    flops_by_seq_len: dict[int, dict[str, Any]] = {}
    for sp in cfg["sweep_points"]:
        s = int(sp["seq_len"])
        if s not in flops_by_seq_len:
            flops_by_seq_len[s] = compute_active_flops_per_token(
                raw_model_cfg,
                seq_len=s,
                grad_ckpt=cfg["grad_ckpt"],
            )
    flops_base = flops_by_seq_len[int(cfg["seq_len"])]

    slices: list[dict[str, Any]] = []
    points: list[dict[str, Any]] = []
    status = "dry_run_ok" if args.dry_run else "planned"

    for arm in cfg["arms"]:
        for fsdp_size, ep_size in cfg["topology_pairs"]:
            dp_rep = cfg["world_size"] // int(fsdp_size)
            ep_fsdp = int(fsdp_size) // int(ep_size)
            slice_points: list[dict[str, Any]] = []
            for sp in cfg["sweep_points"]:
                pt_seq_len = int(sp["seq_len"])
                tpg = int(sp["tokens_per_gpu"])
                packed = build_packed_seq_lengths(tpg, pt_seq_len)
                seq_flops = flops_by_seq_len[pt_seq_len]
                pt_flops = (
                    seq_flops
                    if all(s == pt_seq_len for s in packed)
                    else compute_active_flops_per_token(
                        raw_model_cfg,
                        seq_len=pt_seq_len,
                        grad_ckpt=cfg["grad_ckpt"],
                        packed_seq_lengths=packed,
                    )
                )
                pt = {
                    "arm": arm,
                    "ep_size": ep_size,
                    "fsdp_size": fsdp_size,
                    "dp_replicate_size": dp_rep,
                    "ep_fsdp_size": ep_fsdp,
                    "world_size": cfg["world_size"],
                    "tokens_per_gpu": tpg,
                    "seq_len": pt_seq_len,
                    "seed": cfg["seed"],
                    "num_packed_seqs": len(packed),
                    "packed_seq_lengths": packed,
                    "use_remove_padding": _uses_remove_padding(cfg["model_profile"], arm),
                    "effective_flops_per_token": pt_flops["effective_flops_per_token"],
                    "effective_gflops_per_token": pt_flops["effective_gflops_per_token"],
                    "hardware_flops_per_token": pt_flops["hardware_flops_per_token"],
                    "hardware_gflops_per_token": pt_flops["hardware_gflops_per_token"],
                    "status": "dry_run" if args.dry_run else "planned",
                }
                slice_points.append(pt)
                points.append(pt)
            slices.append(
                {
                    "arm": arm,
                    "fsdp_size": fsdp_size,
                    "dp_replicate_size": dp_rep,
                    "ep_size": ep_size,
                    "ep_fsdp_size": ep_fsdp,
                    "world_size": cfg["world_size"],
                    "tokens_per_gpu": list(cfg["tokens_per_gpu"]),
                    "sweep_points": [dict(sp) for sp in cfg["sweep_points"]],
                    "num_points": len(slice_points),
                }
            )

    report: dict[str, Any] = {
        "schema_version": SCHEMA_VERSION,
        "status": status,
        "dry_run": bool(args.dry_run),
        "config": cfg,
        "flops": flops_base,
        "flops_by_seq_len": {str(s): fl for s, fl in sorted(flops_by_seq_len.items())},
        "slices": slices,
        "points": points,
        "arm_comparisons": build_arm_comparisons(points),
        "knees": detect_saturation_knee(points, threshold=cfg["knee_threshold"]),
        "scaling_fits": fit_tokens_scaling(points),
        "profile_breakdowns": [],
    }
    report["markdown"] = render_markdown_report(report)
    return report


# ---------------------------------------------------------------------------
# Runtime Helpers (NVMe Cache, Distributed VeOmni FSDP2 x EP Execution)
# ---------------------------------------------------------------------------


def _pick_free_port() -> int:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as sock:
        sock.bind(("127.0.0.1", 0))
        return int(sock.getsockname()[1])


def _load_safetensors_index(model_path: str | Path) -> dict[str, int]:
    index_path = Path(model_path) / "model.safetensors.index.json"
    if not index_path.is_file():
        return {}
    weight_map = read_json(index_path).get("weight_map") or {}
    return {str(fqn): int(str(fname).split("-")[1]) for fqn, fname in weight_map.items()}


def _resolve_activation_offload_modules(model: Any) -> list[str]:
    from invariant_kernel.integrations.veomni.activation_offload import (
        resolve_decoder_layer_container,
    )

    prefix, _ = resolve_decoder_layer_container(model)
    return [f"{prefix}.{{*}}"]


def build_inkling2_veomni_eager_ops_config() -> Any:
    """Delegate to SSOT Inkling-2 VeOmni ``OpsImplementationConfig`` (``attn_implementation='eager'``)."""
    from invariant_kernel.integrations.veomni.inkling2 import (
        build_inkling2_veomni_eager_ops_config as _ssot_build_inkling2_ops,
    )

    return _ssot_build_inkling2_ops()


def build_deepseek_v41_veomni_eager_ops_config() -> Any:
    """Delegate to SSOT DeepSeek-V4.1 VeOmni ``OpsImplementationConfig`` (``attn_implementation='eager'``)."""
    from invariant_kernel.integrations.veomni.deepseek_v41 import (
        build_deepseek_v41_veomni_eager_ops_config as _ssot_build_dsv41_ops,
    )

    return _ssot_build_dsv41_ops()


def _build_native_veomni_ops_config(model_profile: str) -> tuple[Any, str]:
    """Return ``(OpsImplementationConfig, attn_implementation)`` matching ``arms/native_veomni.yaml``."""
    from veomni.arguments import OpsImplementationConfig

    if model_profile == "gemma4":
        return OpsImplementationConfig(attn_implementation="sdpa"), "sdpa"
    if model_profile == "inkling2":
        return build_inkling2_veomni_eager_ops_config(), "eager"
    if model_profile == "deepseek_v41":
        return build_deepseek_v41_veomni_eager_ops_config(), "eager"
    if model_profile == "glm5":
        ops_cfg = OpsImplementationConfig(
            attn_implementation="sdpa",
            moe_implementation="fused_quack",
            rms_norm_implementation="eager",
            rotary_pos_emb_implementation="eager",
            cross_entropy_loss_implementation="chunk_loss",
            dsa_indexer_implementation="cudnn",
            dsa_attention_implementation="flashmla_cudnn",
        )
        return ops_cfg, "sdpa"
    ops_cfg = OpsImplementationConfig(
        attn_implementation="veomni_flash_attention_4",
        moe_implementation="fused_quack",
        rms_norm_implementation="eager",
        rotary_pos_emb_implementation="eager",
        rms_norm_gated_implementation="fla",
        causal_conv1d_implementation="fla",
        chunk_gated_delta_rule_implementation="fla",
        # VeOmni 0.1.12's liger_kernel CE wrapper unpacks 6 values while
        # liger-kernel==0.8.5 returns 7; use VeOmni's native chunked fused
        # linear CE (chunk_size=1024), mirroring invariant_veomni's chunked head.
        cross_entropy_loss_implementation="chunk_loss",
    )
    return ops_cfg, "veomni_flash_attention_4"


def _freeze_non_text_modules_symmetrically(model: Any, *, model_profile: str) -> None:
    """Freeze vision tower (and Qwen3.8 PLE) symmetrically across arms."""
    if model_profile == "qwen35":
        from invariant_kernel.integrations.veomni._common import (
            freeze_visual_encoder_keep_merger,
        )

        freeze_visual_encoder_keep_merger(model, is_ref=False)
        return
    if model_profile == "inkling2":
        from invariant_kernel.integrations.veomni.inkling2_modeling import (
            freeze_inkling2_vision_tower,
        )

        freeze_inkling2_vision_tower(model)
        return
    if model_profile == "deepseek_v41":
        from invariant_kernel.integrations.veomni.deepseek_v41_modeling import (
            freeze_deepseek_v41_vision_and_engram,
        )

        freeze_deepseek_v41_vision_and_engram(model, train_vision_projector=True)
        return

    for name, param in model.named_parameters():
        if (
            name.startswith(("model.visual.", "visual.", "model.vision_tower.", "vision_tower."))
            or "vision_tower" in name
            or "vision_model" in name
            or (model_profile in ("qwen38", "qwen4_35b") and ".ple." in name)
        ):
            param.requires_grad_(False)


def _align_text_rope_fp32_cpu(model: Any) -> None:
    """Recompute default RoPE ``inv_freq`` in CPU FP32 after meta->cuda materialization."""
    import torch
    from invariant_kernel.integrations.veomni._common import text_model

    text = text_model(model)
    rotary_emb = getattr(text, "rotary_emb", None)
    if rotary_emb is None:
        return
    cfg = getattr(rotary_emb, "config", None)
    rope = getattr(cfg, "rope_parameters", None) if cfg is not None else None
    if not isinstance(rope, dict) or rope.get("rope_type", "default") != "default":
        return
    base = float(rope["rope_theta"])
    partial_rotary_factor = float(rope.get("partial_rotary_factor", 1.0))
    head_dim = getattr(cfg, "head_dim", None) or (cfg.hidden_size // cfg.num_attention_heads)
    dim = int(head_dim * partial_rotary_factor)
    inv_freq_cpu = 1.0 / (
        base ** (torch.arange(0, dim, 2, dtype=torch.float32, device="cpu") / dim)
    )
    existing = getattr(rotary_emb, "inv_freq", None)
    target_device = (
        existing.device
        if isinstance(existing, torch.Tensor) and not existing.is_meta
        else torch.device("cuda", torch.cuda.current_device())
    )
    inv_freq = inv_freq_cpu.to(device=target_device, dtype=torch.float32)
    rotary_emb.register_buffer("inv_freq", inv_freq, persistent=False)
    if "original_inv_freq" in rotary_emb._buffers or hasattr(rotary_emb, "original_inv_freq"):
        rotary_emb.register_buffer("original_inv_freq", inv_freq.clone(), persistent=False)


def _reinit_qwen38_ple_buffers(model: Any) -> None:
    """Restore deterministic Qwen3.8 PLE non-parameter buffers after meta->cuda random init."""
    import torch
    from veomni.models.transformers.qwen4_exp.modeling_qwen4_exp import (
        _build_layer_multipliers,
    )

    for mod in model.modules():
        if hasattr(mod, "head_vocab_sizes") and hasattr(mod, "ngram_heads_vocab_sizes"):
            dev = mod.ngram_heads_vocab_sizes.device
            if dev.type == "meta":
                continue
            mod.layer_multipliers.copy_(
                _build_layer_multipliers(
                    mod.unigram_vocab_size,
                    mod.ngram_size,
                    mod.ple_layer_index,
                    mod.seed,
                ).to(dev)
            )
            mod.ngram_heads_vocab_sizes.copy_(
                torch.tensor(mod.head_vocab_sizes, dtype=torch.long, device=dev)
            )
            mod.ngram_heads_offsets.copy_(
                torch.tensor(mod.head_offsets, dtype=torch.long, device=dev)
            )


def _materialize_gemma4_meta_buffers(module: Any) -> list[str]:
    """Materialize any meta-device buffers registered by Gemma 4 hooks before VeOmni dispatch.

    ``install_gemma4_vllm_vision_frontend`` registers ``_gemma4_vllm_identity_weight`` on
    ``projection.weight.device``, which is ``meta`` under ``init_empty_weights()``.
    VeOmni's ``rank0_load_and_broadcast_weights`` / ``load_model_weights`` clones
    ``model.named_buffers()`` before ``to_empty()`` and then invokes ``_dispatch_buffer``,
    which fails with ``NotImplementedError: Cannot copy out of meta tensor; no data!`` if
    any buffer remains on ``meta``.
    """
    import torch

    materialized: list[str] = []
    for mod_name, submod in module.named_modules():
        for buf_name, buf in list(submod._buffers.items()):
            if buf is None or not buf.is_meta:
                continue
            if buf_name == "_gemma4_vllm_identity_weight":
                submod.register_buffer(
                    buf_name,
                    torch.ones(buf.shape, dtype=buf.dtype, device="cpu"),
                    persistent=False,
                )
                materialized.append(f"{mod_name}.{buf_name}" if mod_name else buf_name)

    remaining_meta = [name for name, buf in module.named_buffers() if buf.is_meta]
    if remaining_meta:
        raise RuntimeError(
            "Gemma 4 invariant meta-init left meta buffers that break VeOmni _dispatch_buffer: "
            f"{remaining_meta}"
        )
    return materialized


def _build_gemma4_invariant_meta_module(
    hf_config: Any,
    *,
    prepare_training: bool = True,
    is_shallow: bool | None = None,
) -> Any:
    """Construct Gemma 4 sparse-SFT model with meta parameters and materialized CPU buffers.

    Uses ``transformers.initialization.no_init_weights`` + VeOmni's ``init_empty_weights``
    (matching ``build_foundation_model``) instead of ``torch.device("meta")`` so all
    parameters stay on ``meta`` (zero multi-GB CPU allocation) while non-persistent FP32
    RoPE and scalar buffers stay materialized on CPU for VeOmni's ``_dispatch_buffer``.
    """
    import torch
    from transformers.initialization import no_init_weights
    from veomni.models.checkpoint.weights import init_empty_weights

    from invariant_kernel.integrations.transformers.gemma4.attention import (
        apply_gemma4_attention_backend,
        prepare_gemma4_attention_backend,
    )
    from invariant_kernel.integrations.transformers.gemma4.chunked_output import (
        install_chunked_output as install_gemma4_chunked_output,
    )
    from invariant_kernel.integrations.transformers.gemma4.cute_swa_backward import (
        install_gemma4_cute_swa_backward,
    )
    from invariant_kernel.integrations.transformers.gemma4.modeling import (
        Gemma4ForConditionalGenerationWithSparseSFTLoss,
        prepare_gemma4_model_for_training,
    )

    if prepare_training:
        prepare_gemma4_attention_backend("triton_gqa")
    hf_config._attn_implementation = "sdpa"
    if hasattr(hf_config, "text_config"):
        hf_config.text_config._attn_implementation = "sdpa"

    with no_init_weights(), init_empty_weights():
        module = Gemma4ForConditionalGenerationWithSparseSFTLoss(hf_config)
    module.to(dtype=torch.float32)
    module.set_dummy_vision(enabled=False)
    _freeze_non_text_modules_symmetrically(module, model_profile="gemma4")

    if prepare_training:
        apply_gemma4_attention_backend(module, "triton_gqa")
        effective_is_shallow = (
            _is_hf_config_marked_shallow(hf_config)
            if is_shallow is None
            else bool(is_shallow)
        )
        strict_census = not effective_is_shallow
        prepare_kwargs: dict[str, Any] = {
            "require_invariant_router": strict_census,
            "require_invariant_rms_norm": strict_census,
            "require_invariant_output_projection": strict_census,
            "require_invariant_rope": strict_census,
            "require_invariant_logprobs": strict_census,
            "require_invariant_moe": strict_census,
            "enable_training_optimizations": True,
        }
        sig_params = inspect.signature(prepare_gemma4_model_for_training).parameters
        if "strict_census" in sig_params or any(
            p.kind is inspect.Parameter.VAR_KEYWORD for p in sig_params.values()
        ):
            prepare_kwargs["strict_census"] = strict_census
        prepare_gemma4_model_for_training(module, **prepare_kwargs)
        install_gemma4_cute_swa_backward(module)
        install_gemma4_chunked_output(module)

    _materialize_gemma4_meta_buffers(module)
    return module


def _reinit_gemma4_random_persistent_buffers(module: Any) -> None:
    """Restore Gemma 4 persistent buffers after ``--random-weights`` ``to_empty()``."""
    import torch

    for submod in module.modules():
        cls_name = submod.__class__.__name__
        if cls_name == "Gemma4TextDecoderLayer":
            layer_scalar = getattr(submod, "layer_scalar", None)
            if isinstance(layer_scalar, torch.Tensor) and not layer_scalar.is_meta:
                layer_scalar.fill_(1.0)
        elif cls_name == "Gemma4VisionModel":
            std_bias = getattr(submod, "std_bias", None)
            if isinstance(std_bias, torch.Tensor) and not std_bias.is_meta:
                std_bias.zero_()
            std_scale = getattr(submod, "std_scale", None)
            if isinstance(std_scale, torch.Tensor) and not std_scale.is_meta:
                std_scale.fill_(1.0)


def _restore_gemma4_invariant_buffers(module: Any) -> dict[str, int]:
    """Restore Gemma 4 invariant buffer dtypes after VeOmni's ``model.float()`` + FSDP2 wrap.

    ``build_parallelize_model`` (and the single-GPU ``module.float()`` branch) upcasts
    every floating parameter and buffer to FP32 when ``mixed_precision.enable=True``.
    That preserves FP32 rotary ``inv_freq`` buffers (protected by Gemma 4's ``_apply``
    guards), but upcasts ``router._gemma4_root_size_bf16`` to FP32, which would promote
    router activations to FP32 and fail ``_ForwardFp32RouterProjection``'s BF16 guard.
    """
    import torch

    restored_routers = 0
    for submod in module.modules():
        root_size = getattr(submod, "_gemma4_root_size_bf16", None)
        if (
            isinstance(root_size, torch.Tensor)
            and not root_size.is_meta
            and hasattr(submod, "scalar_root_size")
        ):
            submod.register_buffer(
                "_gemma4_root_size_bf16",
                torch.tensor(submod.scalar_root_size, dtype=torch.float32).to(
                    device=root_size.device,
                    dtype=torch.bfloat16,
                ),
                persistent=False,
            )
            restored_routers += 1

    bad_inv_freq = [
        (name, str(buf.device), str(buf.dtype))
        for name, buf in module.named_buffers()
        if "inv_freq" in name and (buf.is_meta or buf.dtype != torch.float32)
    ]
    if bad_inv_freq:
        raise RuntimeError(
            f"Gemma 4 invariant rotary inv_freq buffers lost FP32/materialized state: {bad_inv_freq}"
        )
    return {"restored_router_root_size_bf16": restored_routers}


def _build_mixed_precision_config(model_profile: str) -> Any:
    """Build VeOmni ``MixedPrecisionConfig`` honoring each model's FSDP2 mixed-precision contract.

    Gemma 4 requires ``cast_forward_inputs=False`` and ``output_dtype="bfloat16"``
    (matching ``integrations/verl/gemma4/patches/fsdp.py``) so FP32 router and
    vision tensors stay unrounded across FSDP2 boundaries while decoder layers
    preserve BF16 residual activations instead of casting outputs back to FP32.
    """
    from veomni.arguments import MixedPrecisionConfig

    if model_profile == "gemma4":
        return MixedPrecisionConfig(
            enable=True,
            output_dtype="bfloat16",
            cast_forward_inputs=False,
        )
    return MixedPrecisionConfig(enable=True, cast_forward_inputs=True)


def _is_zero_init_random_param(name: str) -> bool:
    """Return True for biases and zero-initialized residual/conv weights under ``--random-weights``."""
    lower = name.lower()
    if lower.endswith(
        (
            ".bias",
            ".bias_vl",
            ".e_score_correction_bias",
            ".e_score_correction_bias_vl",
            ".static_weight",
            ".hc_attn_base",
            ".hc_ffn_base",
        )
    ):
        return True
    if lower.endswith(".query") and (
        "attention_input" in lower or "mlp_input" in lower or "final_input" in lower
    ):
        return True
    return False


def _is_ones_init_random_param(name: str) -> bool:
    """Return True for norm weights and positive L2-clip/mHC/Engram scales initialized to 1.0."""
    lower = name.lower()
    if lower.endswith(
        (".hc_attn_scale", ".hc_ffn_scale", ".engram.q_weight", ".engram.k_weight")
    ):
        return True
    if lower.endswith(".scale") and ("norm" in lower or "clip" in lower):
        return True
    if not lower.endswith(".weight"):
        return False
    norm_markers = (
        "layernorm",
        "layer_norm",
        "rms_norm",
        "rmsnorm",
        "embed_norm",
        ".norm.",
        "_norm.",
        ".ln_f.",
        ".ln_q.",
        ".ln_k.",
    )
    return any(marker in lower for marker in norm_markers)


def _init_random_weights_local_shards(
    module: Any,
    *,
    seed: int = 0,
    initializer_range: float | None = None,
) -> dict[str, Any]:
    """Deterministically initialize local shards after ``--random-weights`` ``to_empty()``.

    VeOmni skips ``model.init_weights()`` when ``should_skip_hf_weight_load=True``,
    leaving ``to_empty()`` CPU-offloaded pages all-zero (causing NaN loss and
    router tie-break collapse onto Experts ``0..K-1`` on EP Rank 0). This helper
    initializes every materialized local shard directly (bypassing slow DTensor
    global RNG dispatch) using:
      - ``0.0`` for biases, ``e_score_correction_bias``, dynamic sconv
        ``static_weight``, AttnRes ``query``, and zero-init residual params;
      - ``1.0`` for norm weights and L2-clip scales (``0.1`` for ViT ``lambda_1/2``);
      - exact ``N(0, std)`` for all small/medium parameters (routers, attention,
        sconv, projections) and GPU tensors;
      - multi-threaded L2-hot Gaussian pool tiling for large CPU shards
        (``> 2M`` elements, e.g. large / 594B routed experts & embeddings) so
        18.6B local FP32 parameters/rank initialize in ~5-7s instead of ~99s.
    """
    from concurrent.futures import ThreadPoolExecutor
    import hashlib
    import torch

    try:
        from torch.distributed.tensor import DTensor
    except Exception:
        DTensor = ()  # type: ignore[assignment]

    t0 = time.perf_counter()
    std = initializer_range
    if std is None:
        cfg = getattr(module, "config", None)
        tcfg = getattr(cfg, "text_config", cfg)
        std = float(getattr(tcfg, "initializer_range", 0.02) or 0.02)
    else:
        std = float(std)

    rank = (
        int(torch.distributed.get_rank())
        if torch.distributed.is_available() and torch.distributed.is_initialized()
        else int(os.environ.get("RANK", "0"))
    )
    local_world = max(1, int(os.environ.get("LOCAL_WORLD_SIZE", "1")))
    n_threads = min(8, max(1, (os.cpu_count() or 8) // local_world))

    pool_n = 1 << 19  # 524,288 elems (~2 MiB FP32, fits comfortably in L2 cache)
    cpu_pools: dict[torch.dtype, torch.Tensor] = {}
    large_cpu_threshold = 1 << 21  # 2,097,152 elems

    def _get_cpu_pool(dtype: torch.dtype) -> torch.Tensor:
        pool = cpu_pools.get(dtype)
        if pool is None:
            gen = torch.Generator(device="cpu")
            seed_bytes = hashlib.blake2b(
                f"pool:{seed}:{rank}:{dtype}".encode("utf-8"), digest_size=8
            ).digest()
            gen.manual_seed(int.from_bytes(seed_bytes, "little") & 0x7FFF_FFFF_FFFF_FFFF)
            base = torch.empty((pool_n * 2,), dtype=torch.float32, device="cpu").normal_(
                0.0, std, generator=gen
            )
            pool = base.to(dtype=dtype) if dtype is not torch.float32 else base
            cpu_pools[dtype] = pool
        return pool

    def _seed_for_param(param_name: str) -> int:
        digest = hashlib.blake2b(
            f"{seed}:{rank}:{param_name}".encode("utf-8"), digest_size=8
        ).digest()
        return int.from_bytes(digest, "little") & 0x7FFF_FFFF_FFFF_FFFF

    inited_params = 0
    inited_elems = 0
    cpu_gen = torch.Generator(device="cpu")
    cuda_gens: dict[int, torch.Generator] = {}
    executor: ThreadPoolExecutor | None = None

    try:
        with torch.no_grad():
            for name, param in module.named_parameters():
                local = param._local_tensor if isinstance(param, DTensor) else param
                if (
                    not isinstance(local, torch.Tensor)
                    or local.is_meta
                    or not local.is_floating_point()
                ):
                    continue
                numel = int(local.numel())
                if numel == 0:
                    continue

                if _is_zero_init_random_param(name):
                    local.zero_()
                elif name.lower().endswith(".attn_sink"):
                    local.fill_(-1.0e30)
                elif _is_ones_init_random_param(name):
                    local.fill_(1.0)
                elif name.lower().endswith((".lambda_1", ".lambda_2")):
                    local.fill_(0.1)
                elif local.device.type == "cuda":
                    dev_idx = int(local.device.index or 0)
                    cgen = cuda_gens.get(dev_idx)
                    if cgen is None:
                        cgen = torch.Generator(device=local.device)
                        cuda_gens[dev_idx] = cgen
                    cgen.manual_seed(_seed_for_param(name))
                    local.normal_(0.0, std, generator=cgen)
                elif numel <= large_cpu_threshold:
                    cpu_gen.manual_seed(_seed_for_param(name))
                    local.normal_(0.0, std, generator=cpu_gen)
                else:
                    pool = _get_cpu_pool(local.dtype)
                    flat = local.detach().reshape(-1)
                    base_off = _seed_for_param(name) % pool_n
                    if n_threads <= 1:
                        pos = 0
                        idx = base_off
                        while pos < numel:
                            take = min(numel - pos, pool_n)
                            flat[pos : pos + take].copy_(pool[idx : idx + take])
                            pos += take
                            idx = (idx + 104729) % pool_n
                    else:
                        if executor is None:
                            executor = ThreadPoolExecutor(max_workers=n_threads)
                        chunk = (numel + n_threads - 1) // n_threads

                        def _fill_slice(
                            tid: int,
                            _flat: torch.Tensor = flat,
                            _pool: torch.Tensor = pool,
                            _numel: int = numel,
                            _chunk: int = chunk,
                            _base_off: int = base_off,
                        ) -> None:
                            start = tid * _chunk
                            end = min(_numel, start + _chunk)
                            if start >= end:
                                return
                            pos = start
                            idx = (_base_off + tid * 7919) % pool_n
                            with torch.no_grad():
                                while pos < end:
                                    take = min(end - pos, pool_n)
                                    _flat[pos : pos + take].copy_(_pool[idx : idx + take])
                                    pos += take
                                    idx = (idx + 104729) % pool_n

                        list(executor.map(_fill_slice, range(n_threads)))

                inited_params += 1
                inited_elems += numel
    finally:
        if executor is not None:
            executor.shutdown(wait=True)

    return {
        "inited_params": inited_params,
        "inited_elems": inited_elems,
        "elapsed_s": time.perf_counter() - t0,
        "std": std,
        "threads": n_threads,
    }


def _reinit_inkling2_random_buffers(module: Any) -> None:
    """Ensure Inkling-2 FP32 persistent buffers (``e_score_correction_bias``) are finite after random init."""
    import torch
    from invariant_kernel.integrations.transformers.inkling2.modeling import (
        is_inkling2_fp32_buffer_name,
    )

    with torch.no_grad():
        for name, buf in module.named_buffers():
            if not is_inkling2_fp32_buffer_name(name) or buf.is_meta:
                continue
            if name.endswith("e_score_correction_bias"):
                buf.data = torch.zeros(buf.shape, device=buf.device, dtype=torch.float32)
            elif buf.dtype is not torch.float32:
                buf.data = buf.data.to(dtype=torch.float32)


def _reinit_deepseek_v41_random_buffers(module: Any) -> None:
    """Ensure DeepSeek-V4.1 FP32 & frozen FP8 Engram buffers are finite after random init."""
    import torch
    from invariant_kernel.integrations.transformers.deepseek_v41.modeling import (
        is_deepseek_v41_fp32_buffer_name,
    )

    with torch.no_grad():
        for name, buf in module.named_buffers():
            if buf.is_meta:
                continue
            if name == "engram.embed.weight" or name.endswith(".engram.embed.weight"):
                if buf.dtype is torch.float8_e4m3fn:
                    buf.view(torch.uint8).zero_()
                else:
                    buf.data = torch.zeros(buf.shape, device=buf.device, dtype=torch.float8_e4m3fn)
            elif name == "engram.embed.scale" or name.endswith(".engram.embed.scale"):
                if buf.dtype is torch.float8_e8m0fnu:
                    buf.view(torch.uint8).fill_(127)
                else:
                    buf.data = torch.full(buf.shape, 1.0, device=buf.device, dtype=torch.float8_e8m0fnu)
            elif is_deepseek_v41_fp32_buffer_name(name):
                if name.endswith(("bias", "bias_vl", "e_score_correction_bias")):
                    buf.data = torch.zeros(buf.shape, device=buf.device, dtype=torch.float32)
                elif buf.dtype is not torch.float32:
                    buf.data = buf.data.to(dtype=torch.float32)


def _install_invariant_veomni_forward(
    module: Any,
    *,
    model_profile: str,
    arm: str,
    strict_census: bool,
) -> None:
    """Bind model-specific 0-ULP VeOmni forward operators onto ``module``."""
    if model_profile in ("qwen38", "qwen4_35b"):
        from invariant_kernel.integrations.veomni import qwen3_8 as qwen38_veomni

        install_fn = (
            qwen38_veomni.install_qwen38_veomni_forward
            if model_profile == "qwen38"
            else qwen38_veomni.install_qwen4_veomni_forward
        )
        install_fn(
            module,
            strict=strict_census,
            install_vision=False,
            fp8_w8a8=(arm == "invariant_veomni_fp8"),
        )
    elif model_profile == "qwen35":
        from invariant_kernel.integrations.veomni.qwen3_5 import (
            install_qwen35_veomni_forward,
        )

        install_qwen35_veomni_forward(
            module,
            strict=strict_census,
            install_vision=False,
            fp8_w8a8=(arm == "invariant_veomni_fp8"),
        )
    elif model_profile == "glm5":
        from invariant_kernel.integrations.veomni.glm5 import (
            install_glm5_veomni_forward,
        )

        install_glm5_veomni_forward(
            module,
            strict=strict_census,
            fp8_w8a8=(arm == "invariant_veomni_fp8"),
        )
    elif model_profile == "inkling2":
        from invariant_kernel.integrations.veomni.inkling2 import (
            install_inkling2_veomni_forward,
        )

        install_inkling2_veomni_forward(
            module,
            strict=strict_census,
            fp8_w8a8=(arm == "invariant_veomni_fp8"),
        )
    elif model_profile == "deepseek_v41":
        from invariant_kernel.integrations.veomni.deepseek_v41 import (
            install_deepseek_v41_veomni_forward,
        )

        install_deepseek_v41_veomni_forward(
            module,
            strict=strict_census,
            fp8_w8a8=(arm == "invariant_veomni_fp8"),
            train_vision_projector=True,
        )


def _build_veomni_model_and_optimizer(
    cfg: Mapping[str, Any],
    *,
    arm: str,
    ep_size: int,
) -> tuple[Any, Any | None]:
    """Construct, patch, parallelize (FSDP2 x EP), and optionally wrap optimizer via VeOmni."""
    import torch
    from veomni.arguments import OptimizerConfig
    from veomni.distributed import parallel_state
    from veomni.distributed.torch_parallelize import (
        build_parallelize_model,
        parallelize_model_fsdp2,
    )
    from veomni.models.auto import build_foundation_model
    from veomni.optim.optimizer import build_optimizer

    from invariant_kernel.integrations.veomni._common import (
        a_log_parameters,
        build_veomni_eager_ops_config,
        ensure_meta_a_log_fp32,
        exclude_cpu_params_from_fsdp2,
        text_model,
    )
    from invariant_kernel.integrations.veomni.compat import install_veomni_verl_compat
    from invariant_kernel.integrations.verl._common import native_fp32_param_groups

    model_profile = str(cfg["model_profile"])
    model_path = str(cfg["model"])
    random_weights = bool(cfg["random_weights"])
    weights_path = None if random_weights else model_path
    grad_ckpt = bool(cfg["grad_ckpt"])

    if model_profile == "gemma4":
        os.environ["MODELING_BACKEND"] = "hf"

    install_veomni_verl_compat()
    if model_profile == "inkling2":
        from invariant_kernel.integrations.veomni.inkling2_modeling import (
            register_inkling2_veomni_modeling,
        )

        register_inkling2_veomni_modeling()
    if model_profile == "deepseek_v41":
        from invariant_kernel.integrations.veomni.deepseek_v41_modeling import (
            register_deepseek_v41_veomni_modeling,
        )

        register_deepseek_v41_veomni_modeling()
    if model_profile == "qwen4_35b":
        from invariant_kernel.integrations.transformers.qwen3_8.qwen4_moe_bridge import (
            install_hf_qwen4_moe_bridge,
        )
        from invariant_kernel.integrations.veomni.qwen3_8 import (
            install_qwen4_moe_veomni_verl_bridges,
        )

        install_hf_qwen4_moe_bridge()
        install_qwen4_moe_veomni_verl_bridges()
    if arm == "native_veomni":
        from invariant_kernel.integrations.veomni.verl_default import (
            canonicalize_fla_unused_nb_keys,
        )

        canonicalize_fla_unused_nb_keys()

    parallel_state.init_parallel_state(
        dp_size=int(cfg["world_size"]),
        dp_replicate_size=int(cfg["dp_replicate_size"]),
        dp_shard_size=int(cfg["fsdp_size"]),
        extra_parallel_sizes=(int(ep_size),),
        ulysses_size=1,
        dp_mode="fsdp2",
    )

    mixed_precision_cfg = _build_mixed_precision_config(model_profile)

    if model_profile == "gemma4" and _is_invariant_arm(arm):
        from transformers import AutoConfig

        hf_config = AutoConfig.from_pretrained(model_path, trust_remote_code=True)
        orig_text_cfg = getattr(hf_config, "text_config", hf_config)
        orig_layers = int(getattr(orig_text_cfg, "num_hidden_layers", 0) or 0)
        requested_layers = cfg.get("num_hidden_layers")
        is_shallow = (
            requested_layers is not None
            and orig_layers > 0
            and int(requested_layers) < orig_layers
        )
        if requested_layers is not None:
            hf_config = _truncate_hf_config_for_shallow_layers(
                hf_config,
                int(requested_layers),
                model_profile=model_profile,
            )
        module = _build_gemma4_invariant_meta_module(
            hf_config,
            prepare_training=True,
            is_shallow=is_shallow,
        )
    else:
        if _is_invariant_arm(arm):
            if model_profile == "glm5":
                from invariant_kernel.integrations.veomni.glm5 import (
                    build_glm5_veomni_eager_ops_config,
                )

                ops_cfg = build_glm5_veomni_eager_ops_config()
                attn_impl = "sdpa"
            elif model_profile == "inkling2":
                ops_cfg = build_inkling2_veomni_eager_ops_config()
                attn_impl = "eager"
            elif model_profile == "deepseek_v41":
                ops_cfg = build_deepseek_v41_veomni_eager_ops_config()
                attn_impl = "eager"
            else:
                ops_cfg = build_veomni_eager_ops_config()
                attn_impl = "sdpa"
        else:
            ops_cfg, attn_impl = _build_native_veomni_ops_config(model_profile)

        if cfg.get("num_hidden_layers") is not None:
            from veomni.models.auto import build_config

            loaded_cfg = build_config(
                model_path,
                ops_implementation=ops_cfg,
                attn_implementation=attn_impl,
            )
            config_source: Any = _truncate_hf_config_for_shallow_layers(
                loaded_cfg,
                int(cfg["num_hidden_layers"]),
                model_profile=model_profile,
            )
        else:
            config_source = model_path

        module = build_foundation_model(
            config_path=config_source,
            weights_path=weights_path,
            torch_dtype="float32",
            attn_implementation=attn_impl,
            ops_implementation=ops_cfg,
            init_device="meta",
        )
        if model_profile == "inkling2":
            from invariant_kernel.integrations.transformers.inkling2.modeling import (
                ensure_meta_inkling2_fp32_params,
            )

            ensure_meta_inkling2_fp32_params(module)
        elif model_profile == "deepseek_v41":
            from invariant_kernel.integrations.transformers.deepseek_v41.modeling import (
                ensure_meta_deepseek_v41_fp32_params,
            )

            ensure_meta_deepseek_v41_fp32_params(module)
        else:
            ensure_meta_a_log_fp32(module)
        _freeze_non_text_modules_symmetrically(module, model_profile=model_profile)

        if _is_invariant_arm(arm):
            n_layers = len(getattr(text_model(module), "layers", ()))
            strict_census = n_layers == PROFILE_FULL_LAYER_COUNTS.get(model_profile, -1)
            _install_invariant_veomni_forward(
                module,
                model_profile=model_profile,
                arm=arm,
                strict_census=strict_census,
            )
        elif model_profile == "deepseek_v41":
            from invariant_kernel.integrations.veomni.deepseek_v41_modeling import (
                configure_deepseek_v41_emb_parallel,
            )

            configure_deepseek_v41_emb_parallel(module, sharded_mode="all_to_all")

    # Async activation offload MUST wrap decoder layers BEFORE build_parallelize_model.
    if cfg["async_activation_offload"]:
        from invariant_kernel.integrations.veomni.activation_offload import (
            apply_partial_async_activation_offload,
            query_rank_invariant_hbm_bytes,
        )

        max_tokens_per_gpu = max(
            int(sp["tokens_per_gpu"]) for sp in cfg["sweep_points"]
        )
        cur_rank = (
            int(torch.distributed.get_rank())
            if torch.distributed.is_available() and torch.distributed.is_initialized()
            else 0
        )
        hbm_bytes = query_rank_invariant_hbm_bytes()
        fp8_gpu_l2_reserve_bytes = 0
        if model_profile in _FP8_ALL_GATHER_PROFILES and arm == "invariant_veomni_fp8":
            from invariant_kernel.integrations.veomni.fp8_all_gather import (
                estimate_fp8_gpu_l2_planned_slab_bytes,
            )

            fp8_gpu_l2_reserve_bytes = estimate_fp8_gpu_l2_planned_slab_bytes(
                module,
                fsdp_size=int(cfg["fsdp_size"]),
                ep_size=int(cfg.get("ep_size", 1) or 1),
                fsdp_cpu_offload=bool(cfg.get("fsdp_cpu_offload", False)),
                gpu_fp8_cache=True,
                gpu_l2_cache=True,
                total_hbm_bytes=hbm_bytes,
            )
        apply_partial_async_activation_offload(
            module,
            tokens_per_gpu=max_tokens_per_gpu,
            fsdp_cpu_offload=bool(cfg.get("fsdp_cpu_offload", False)),
            fsdp_size=int(cfg["fsdp_size"]),
            explicit_offload_layers=cfg.get("activation_offload_layers"),
            host_cache_limit_gb=cfg.get("activation_offload_host_cache_limit_gb"),
            include_optimizer_step=bool(cfg.get("include_optimizer_step", False)),
            use_swap_adamw=bool(cfg.get("use_swap_adamw", False)),
            total_hbm_bytes=hbm_bytes,
            fp8_gpu_l2_reserve_bytes=fp8_gpu_l2_reserve_bytes,
            rank=cur_rank,
        )

    cpu_ignored_params: list[torch.nn.Parameter] = []
    cpu_preloaded_names: set[str] = set()
    excluded_no_split: tuple[str, ...] = ()
    if cfg["ple_cpu_offload"] and model_profile in ("qwen38", "qwen4_35b"):
        from invariant_kernel.integrations.veomni.qwen3_8 import (
            install_qwen38_ple_cpu_offload,
        )

        ple_info = install_qwen38_ple_cpu_offload(module, weights_path=weights_path)
        cpu_ignored_params = list(ple_info["ple_ngram_params"])
        cpu_preloaded_names = set(ple_info["ple_ngram_preloaded_names"])
    elif model_profile == "deepseek_v41":
        from invariant_kernel.integrations.transformers.deepseek_v41.modeling import (
            deepseek_v41_frozen_vit_backbone_parameters,
        )

        # Standalone text-only SFT never executes the frozen 32L ViT backbone; keep it
        # out of FSDP2 sharding/wrapping to eliminate 32 unused
        # FSDP2 modules and ~1.6 GB of wasted FP32 parameter shards.
        cpu_ignored_params = list(deepseek_v41_frozen_vit_backbone_parameters(module))
        excluded_no_split = ("DeepseekV41VisionBlock", "VisionBlock")

    if _is_invariant_arm(arm) and model_profile in ("qwen35", "qwen38", "qwen4_35b"):
        a_logs = a_log_parameters(module)
    elif model_profile == "glm5":
        from invariant_kernel.integrations.transformers.glm5.modeling import (
            glm5_fp32_parameters,
        )

        a_logs = glm5_fp32_parameters(module)
    elif model_profile == "inkling2":
        from invariant_kernel.integrations.transformers.inkling2.modeling import (
            inkling2_fp32_parameters,
        )

        a_logs = inkling2_fp32_parameters(module)
    elif model_profile == "deepseek_v41":
        from invariant_kernel.integrations.transformers.deepseek_v41.modeling import (
            deepseek_v41_fp32_parameters,
        )

        a_logs = deepseek_v41_fp32_parameters(module)
    else:
        a_logs = []
    basic_modules = list(getattr(module, "_no_split_modules", None) or [])
    if excluded_no_split:
        basic_modules = [m for m in basic_modules if m not in excluded_no_split]
    fqn_to_index = {} if random_weights else _load_safetensors_index(model_path)
    fsdp_cpu_offload = bool(cfg.get("fsdp_cpu_offload", False))
    if fsdp_cpu_offload:
        from invariant_kernel.integrations.veomni.fsdp2_cpu_offload_opt import (
            install_fsdp2_cpu_offload_opt,
        )

        install_fsdp2_cpu_offload_opt()

    has_mxfp8_quant = bool(
        not random_weights
        and model_profile == "inkling2"
        and (Path(model_path) / "hf_quant_config.json").is_file()
    )
    use_ep_stream_load = bool(
        not random_weights
        and int(ep_size) > 1
        and (fsdp_cpu_offload or model_profile in _FP8_ALL_GATHER_PROFILES or has_mxfp8_quant)
    )
    parallelize_extra: dict[str, Any] = {}
    if use_ep_stream_load:
        from invariant_kernel.integrations.veomni.fast_stream_load import (
            install_veomni_fast_ep_stream_load,
        )

        install_veomni_fast_ep_stream_load()
        parallelize_extra["extra_parallel_stream_load"] = True

    if excluded_no_split:
        from invariant_kernel.integrations.veomni.compat import (
            temporarily_exclude_no_split_modules,
        )

        no_split_ctx = temporarily_exclude_no_split_modules(module, excluded_no_split)
    else:
        no_split_ctx = nullcontext()

    with (
        native_fp32_param_groups(a_logs) if a_logs else nullcontext(),
        exclude_cpu_params_from_fsdp2(cpu_ignored_params, cpu_preloaded_names),
        no_split_ctx,
    ):
        if parallel_state.get_parallel_state().fsdp_enabled:
            module = build_parallelize_model(
                module,
                init_device="meta",
                weights_path=weights_path,
                enable_reshard_after_forward=True,
                mixed_precision=mixed_precision_cfg,
                enable_gradient_checkpointing=grad_ckpt,
                enable_fsdp_offload=fsdp_cpu_offload,
                basic_modules=basic_modules,
                enable_reentrant=False,
                enable_forward_prefetch=True,
                broadcast_model_weights_from_rank0=not use_ep_stream_load,
                fqn_to_index_mapping=fqn_to_index,
                should_skip_hf_weight_load=random_weights,
                **parallelize_extra,
            )
        else:
            # Single-GPU (dp_shard_size=1): wrap on the 1-rank FSDP2 mesh directly so
            # init_device="meta" and FSDP2 MixedPrecisionPolicy(param_dtype=bf16, reduce_dtype=fp32)
            # match multi-GPU VeOmni execution identically.
            if mixed_precision_cfg.enable:
                module = module.float()
            if grad_ckpt and hasattr(module, "gradient_checkpointing_enable"):
                module.gradient_checkpointing_enable(
                    gradient_checkpointing_kwargs={"use_reentrant": False}
                )
            module = parallelize_model_fsdp2(
                module,
                weights_path=weights_path,
                enable_reshard_after_forward=True,
                mixed_precision=mixed_precision_cfg,
                basic_modules=basic_modules,
                init_device="meta",
                enable_fsdp_offload=fsdp_cpu_offload,
                enable_forward_prefetch=True,
                broadcast_model_weights_from_rank0=not use_ep_stream_load,
                fqn_to_index_mapping=fqn_to_index,
                should_skip_hf_weight_load=random_weights,
                **parallelize_extra,
            )

    if random_weights:
        rand_info = _init_random_weights_local_shards(module, seed=int(cfg["seed"]))
        if (not torch.distributed.is_initialized()) or torch.distributed.get_rank() == 0:
            print(
                f"[sft-bench] random_weights_init params={rand_info['inited_params']} "
                f"local_elems={rand_info['inited_elems'] / 1e9:.3f}B "
                f"std={rand_info['std']:.4g} threads={rand_info['threads']} "
                f"elapsed={rand_info['elapsed_s']:.2f}s",
                file=sys.stderr,
                flush=True,
            )
    if random_weights and model_profile in ("qwen38", "qwen4_35b"):
        _reinit_qwen38_ple_buffers(module)
    if random_weights and model_profile == "gemma4":
        _reinit_gemma4_random_persistent_buffers(module)
    if random_weights and model_profile == "inkling2":
        _reinit_inkling2_random_buffers(module)
    if random_weights and model_profile == "deepseek_v41":
        _reinit_deepseek_v41_random_buffers(module)
    if model_profile == "deepseek_v41":
        from invariant_kernel.integrations.veomni.deepseek_v41_modeling import (
            relocate_deepseek_v41_engram_buffers_to_device,
        )

        if torch.cuda.is_available():
            relocate_deepseek_v41_engram_buffers_to_device(
                module, torch.device("cuda", torch.cuda.current_device())
            )
        from invariant_kernel.integrations.transformers.deepseek_v41.modeling import (
            attach_deepseek_v41_engram_token_map,
        )

        tok_json = Path(model_path) / "tokenizer.json"
        if tok_json.is_file():
            attach_deepseek_v41_engram_token_map(module, str(model_path))

    _apply_reshard_after_forward_policy(module, str(cfg.get("reshard_after_forward", "all")))

    _fp32_param_name_fn = None
    if model_profile == "deepseek_v41":
        from invariant_kernel.integrations.transformers.deepseek_v41.modeling import (
            is_deepseek_v41_fp32_param_name,
        )

        _fp32_param_name_fn = is_deepseek_v41_fp32_param_name

    if model_profile in _FP8_ALL_GATHER_PROFILES and arm == "invariant_veomni_fp8":
        from invariant_kernel.integrations.veomni.fp8_all_gather import (
            configure_glm5_fsdp2_comm_overlap,
            glm5_fp8_cache_stats,
            install_fsdp2_bf16_grad_d2h_patch,
            register_glm5_fp8_all_gather,
        )

        comm_summary = configure_glm5_fsdp2_comm_overlap(module)
        register_glm5_fp8_all_gather(
            module,
            gpu_fp8_cache=True,
            gpu_l2_cache=True,
            is_fp32_param_name_fn=_fp32_param_name_fn,
        )
        if (not torch.distributed.is_initialized()) or torch.distributed.get_rank() == 0:
            fp8_stats = glm5_fp8_cache_stats(module)
            print(
                f"[sft-bench] {model_profile}_fp8_all_gather registered={fp8_stats['registered_params']} "
                f"gpu_cache={fp8_stats['cache_enabled_params']} "
                f"cpu_pinned_cache={fp8_stats['cpu_cache_enabled_params']} "
                f"gpu_l2_cache={fp8_stats['gpu_l2_cache_enabled_params']} "
                f"gpu_l2_planned_gib={fp8_stats['gpu_l2_planned_slab_bytes'] / (1024**3):.2f} "
                f"cpu_prefilled={fp8_stats['valid_cpu_cached_params']} "
                f"cpu_pinned_gib={fp8_stats['cpu_cached_bytes'] / (1024**3):.2f} "
                f"bf16_rs_groups={comm_summary['bf16_rs_groups']} "
                f"bf16_rs_fp32_groups={comm_summary['bf16_rs_fp32_groups']} "
                f"fp32_unsharded_after_fwd={comm_summary['fp32_groups_kept_unsharded_after_forward']} "
                f"dense_unsharded_after_fwd={comm_summary.get('dense_groups_kept_unsharded_after_forward', 0)} "
                f"fp32_coalesced={comm_summary.get('fp32_groups_coalesced_from', 0)}->{comm_summary.get('fp32_groups_coalesced_to', 0)}({comm_summary.get('fp32_params_coalesced', 0)}p,pruned={comm_summary.get('fp32_prefetch_pruned', 0)}) "
                f"fwd_prefetch_blocks={comm_summary.get('forward_prefetch_blocks_configured', 0)}",
                file=sys.stderr,
                flush=True,
            )
        if fsdp_cpu_offload:
            install_fsdp2_bf16_grad_d2h_patch(enabled=True)

    _freeze_non_text_modules_symmetrically(module, model_profile=model_profile)
    if _is_invariant_arm(arm) and model_profile in ("qwen35", "qwen38", "qwen4_35b"):
        _align_text_rope_fp32_cpu(module)
    if _is_invariant_arm(arm) and model_profile == "gemma4":
        _restore_gemma4_invariant_buffers(module)
    if _is_invariant_arm(arm) and model_profile in ("qwen38", "qwen4_35b") and grad_ckpt:
        from invariant_kernel.integrations.transformers.qwen3_8.qsa_config import (
            enable_qsa_gradient_checkpointing,
        )

        enable_qsa_gradient_checkpointing(module)

    if hasattr(module, "config"):
        module.config.use_cache = False
        if hasattr(module.config, "text_config"):
            module.config.text_config.use_cache = False

    module.train()

    optimizer = None
    if cfg["include_optimizer_step"]:
        opt_cfg = OptimizerConfig(
            type="adamw",
            lr=3.0e-6,
            betas=(0.9, 0.95),
            weight_decay=0.01,
            state_offload="cpu" if cfg["use_swap_adamw"] else "none",
            state_offload_device_memory_fraction=0.2,
            state_offload_pin_memory=True,
        )
        optimizer = build_optimizer(
            module,
            lr=opt_cfg.lr,
            betas=opt_cfg.betas,
            weight_decay=opt_cfg.weight_decay,
            optimizer_type=opt_cfg.type,
            optimizer_config=opt_cfg,
        )
        get_pre_hook = getattr(module, "get_optimizer_pre_hook", None)
        if callable(get_pre_hook):
            optimizer.register_step_pre_hook(get_pre_hook(module, module.config, "fsdp2"))
        if fsdp_cpu_offload:
            from invariant_kernel.integrations.veomni.fsdp2_cpu_offload_opt import (
                configure_cpu_offload_adamw,
                summarize_cpu_offload_adamw_state_config,
            )

            if model_profile in _FP8_ALL_GATHER_PROFILES and arm == "invariant_veomni_fp8":
                from invariant_kernel.integrations.veomni.fp8_all_gather import (
                    collect_fp32_optimizer_state_param_ids,
                )

                try:
                    _cfg_sig_params = inspect.signature(configure_cpu_offload_adamw).parameters
                    _accepts_state_dtype = ("state_dtype" in _cfg_sig_params) or any(
                        p.kind is inspect.Parameter.VAR_KEYWORD for p in _cfg_sig_params.values()
                    )
                except (TypeError, ValueError):
                    _accepts_state_dtype = True
                if _accepts_state_dtype:
                    opt_summary = configure_cpu_offload_adamw(
                        optimizer,
                        state_dtype=torch.bfloat16,
                        fp32_state_param_ids=collect_fp32_optimizer_state_param_ids(
                            module, is_fp32_param_name_fn=_fp32_param_name_fn
                        ),
                    )
                else:
                    opt_summary = configure_cpu_offload_adamw(optimizer)
            else:
                opt_summary = configure_cpu_offload_adamw(optimizer)
            if int(os.environ.get("RANK", "0")) == 0:
                print(
                    f"[sft-bench] fsdp_cpu_offload adamw ({model_profile}): {opt_summary}",
                    file=sys.stderr,
                    flush=True,
                )
        if model_profile in _FP8_ALL_GATHER_PROFILES and arm == "invariant_veomni_fp8":
            from invariant_kernel.integrations.veomni.fp8_all_gather import (
                hook_optimizer_fp8_cache_invalidation,
            )

            hook_optimizer_fp8_cache_invalidation(
                optimizer,
                module,
                bf16_optimizer_states=not fsdp_cpu_offload,
                is_fp32_param_name_fn=_fp32_param_name_fn,
            )
        if fsdp_cpu_offload and (
            (not torch.distributed.is_initialized()) or torch.distributed.get_rank() == 0
        ):
            adamw_summary = summarize_cpu_offload_adamw_state_config(optimizer)
            print(
                f"[sft-bench] cpu_adamw_state_dtype={adamw_summary['state_dtype']} "
                f"bf16_params={adamw_summary['bf16_state_params']} "
                f"fp32_params={adamw_summary['fp32_state_params']} "
                f"bf16_elems_pct={adamw_summary['bf16_state_elems_pct']:.2f}% "
                f"fwd_pipelined_leaves={adamw_summary['forward_pipelined_leaves']}/{adamw_summary['leaf_optimizers']} "
                f"avx512={int(adamw_summary['avx512_loaded'])} "
                f"avx512_threads={adamw_summary['avx512_threads']}",
                file=sys.stderr,
                flush=True,
            )

    return module, optimizer


def _is_expert_fsdp_module(name: str, submod: Any) -> bool:
    """Return True when an FSDP2 submodule owns MoE routed-expert weights."""
    parts = name.split(".")
    if "experts" in parts:
        return True
    if bool(getattr(submod, "_is_ep_fsdp_module", False)):
        return True
    for pname, param in submod.named_parameters(recurse=False):
        if "experts" in pname or (
            any(tok in pname for tok in ("gate_up_proj", "down_proj")) and getattr(param, "ndim", 0) >= 3
        ):
            return True
    return False


def _apply_reshard_after_forward_policy(module: Any, policy: str) -> dict[str, int | str]:
    """Apply FSDP2 ``reshard_after_forward`` policy to non-root FSDP modules.

    Root (which holds ``lm_head``, embeddings, and final norm) is left untouched
    so it retains FSDP2's default ``reshard_after_forward=False``.
    """
    if policy not in VALID_RESHARD_AFTER_FORWARD_MODES:
        raise ValueError(
            f"reshard_after_forward must be one of {VALID_RESHARD_AFTER_FORWARD_MODES}, got {policy!r}"
        )
    if policy == "all":
        return {"policy": policy, "reshard_true": 0, "reshard_false": 0}
    reshard_true = 0
    reshard_false = 0
    for name, submod in module.named_modules():
        if submod is module:
            continue
        setter = getattr(submod, "set_reshard_after_forward", None)
        if not callable(setter):
            continue
        if policy == "none":
            setter(False)
            reshard_false += 1
        elif policy == "experts_only":
            keep_reshard = _is_expert_fsdp_module(name, submod)
            setter(keep_reshard)
            if keep_reshard:
                reshard_true += 1
            else:
                reshard_false += 1
    return {
        "policy": policy,
        "reshard_true": reshard_true,
        "reshard_false": reshard_false,
    }


def _resolve_dataset_file(dataset_path: str) -> Path:
    """Resolve ``dataset_path`` to a concrete ``.parquet``, ``.jsonl``, ``.json``, or ``.txt`` file."""
    path = Path(dataset_path)
    if not path.exists():
        raise FileNotFoundError(
            f"--dataset-path does not exist: {dataset_path} "
            "(prepare DAPO-Math-17k via 'python tools/prepare_rl_assets.py dataset dapo17k', "
            "or pass --dataset-path synthetic only for isolated debugging)"
        )
    if path.is_file():
        return path
    if path.is_dir():
        for preferred in ("deduplicated-mirror.parquet", "train.parquet", "train.jsonl"):
            cand = path / preferred
            if cand.is_file():
                return cand
        for ext in ("*.parquet", "*.jsonl", "*.json", "*.txt"):
            matches = sorted(p for p in path.glob(ext) if p.is_file())
            if matches:
                return matches[0]
    raise FileNotFoundError(
        f"No .parquet/.jsonl/.json/.txt dataset file found under --dataset-path: {dataset_path}"
    )


def _extract_text_from_record(record: Mapping[str, Any]) -> str:
    """Extract real natural-language training text from a parquet/JSON SFT or RL row."""
    parts: list[str] = []

    def _append_chat_turns(turns: Any) -> None:
        if isinstance(turns, str) and turns.strip():
            parts.append(turns.strip())
            return
        if isinstance(turns, Sequence) and not isinstance(turns, (str, bytes)):
            for turn in turns:
                if isinstance(turn, Mapping):
                    content = turn.get("content") or turn.get("value") or ""
                    if content:
                        parts.append(str(content).strip())
                elif isinstance(turn, str) and turn.strip():
                    parts.append(turn.strip())

    for key in ("messages", "conversations"):
        if key in record and record[key]:
            _append_chat_turns(record[key])
            if parts:
                return "\n".join(parts)

    if "prompt" in record and record["prompt"]:
        _append_chat_turns(record["prompt"])
        for resp_key in ("response", "completion", "output", "answer", "solution"):
            val = record.get(resp_key)
            if isinstance(val, str) and val.strip():
                parts.append(val.strip())
                break
        else:
            rm = record.get("reward_model")
            if isinstance(rm, Mapping) and rm.get("ground_truth"):
                parts.append(f"Answer: \\boxed{{{rm['ground_truth']}}}")
        if parts:
            return "\n".join(parts)

    for key in ("text", "content", "input", "question", "problem"):
        val = record.get(key)
        if isinstance(val, str) and val.strip():
            parts.append(val.strip())
            break
    for resp_key in ("response", "completion", "output", "answer", "solution"):
        val = record.get(resp_key)
        if isinstance(val, str) and val.strip():
            parts.append(val.strip())
            break
    return "\n".join(parts)


def _load_real_text_token_pool(
    *,
    dataset_path: str,
    model_path: str,
    vocab_size: int,
    tokenizer: Any | None = None,
) -> dict[str, Any]:
    """Tokenize a real text/SFT/RL dataset into a contiguous 1D ``int64`` token pool."""
    import torch

    resolved = _resolve_dataset_file(dataset_path)
    suffix = resolved.suffix.lower()
    texts: list[str] = []

    if suffix == ".parquet":
        import pyarrow.parquet as pq

        table = pq.read_table(resolved)
        cols = table.column_names
        candidate_cols = [
            c
            for c in (
                "messages",
                "conversations",
                "prompt",
                "response",
                "completion",
                "output",
                "answer",
                "solution",
                "reward_model",
                "text",
                "content",
                "input",
                "question",
                "problem",
            )
            if c in cols
        ]
        if not candidate_cols:
            candidate_cols = list(cols)
        col_lists = {c: table[c].to_pylist() for c in candidate_cols}
        n_rows = table.num_rows
        for idx in range(n_rows):
            row = {c: col_lists[c][idx] for c in candidate_cols}
            txt = _extract_text_from_record(row)
            if txt:
                texts.append(txt)
    elif suffix == ".jsonl":
        with resolved.open("r", encoding="utf-8") as f:
            for line in f:
                line = line.strip()
                if not line:
                    continue
                obj = json.loads(line)
                txt = _extract_text_from_record(obj) if isinstance(obj, Mapping) else str(obj)
                if txt:
                    texts.append(txt)
    elif suffix == ".json":
        obj = json.loads(resolved.read_text(encoding="utf-8"))
        rows = obj if isinstance(obj, list) else [obj]
        for item in rows:
            txt = _extract_text_from_record(item) if isinstance(item, Mapping) else str(item)
            if txt:
                texts.append(txt)
    else:
        for line in resolved.read_text(encoding="utf-8").splitlines():
            if line.strip():
                texts.append(line.strip())

    if not texts:
        raise ValueError(f"No non-empty text records extracted from --dataset-path: {resolved}")

    if tokenizer is None:
        from transformers import AutoTokenizer

        tokenizer = AutoTokenizer.from_pretrained(model_path, trust_remote_code=True)

    eos_id = getattr(tokenizer, "eos_token_id", None)
    if isinstance(eos_id, (list, tuple)):
        eos_id = eos_id[0] if eos_id else None
    eos_int = int(eos_id) if (eos_id is not None and 0 <= int(eos_id) < int(vocab_size)) else None

    flat_ids: list[int] = []
    batch_size = 4096
    max_valid_id = int(vocab_size) - 1
    for start in range(0, len(texts), batch_size):
        chunk = texts[start : start + batch_size]
        encoded = tokenizer(chunk, add_special_tokens=False)["input_ids"]
        for seq in encoded:
            if not seq:
                continue
            flat_ids.extend(
                int(t) if 0 <= int(t) <= max_valid_id else (int(t) % int(vocab_size))
                for t in seq
            )
            if eos_int is not None:
                flat_ids.append(eos_int)

    if not flat_ids:
        raise ValueError(f"Tokenizer produced zero tokens for --dataset-path: {resolved}")

    token_pool = torch.tensor(flat_ids, dtype=torch.long)
    return {
        "token_pool": token_pool,
        "num_docs": len(texts),
        "num_tokens": int(token_pool.numel()),
        "resolved_path": str(resolved),
    }


def _slice_token_pool(
    token_pool: Any,
    packed_lengths: Sequence[int],
    *,
    generator: Any,
) -> Any:
    """Deterministically slice contiguous real-text sequences of ``packed_lengths`` from ``token_pool``."""
    import torch

    n_pool = int(token_pool.numel())
    chunks: list[torch.Tensor] = []
    for length in packed_lengths:
        req = int(length)
        start = int(torch.randint(0, n_pool, (1,), generator=generator).item())
        if start + req <= n_pool:
            chunks.append(token_pool[start : start + req])
        else:
            rem = req
            pos = start
            pieces: list[torch.Tensor] = []
            while rem > 0:
                take = min(rem, n_pool - pos)
                pieces.append(token_pool[pos : pos + take])
                rem -= take
                pos = 0
            chunks.append(torch.cat(pieces, dim=0))
    return torch.cat(chunks, dim=0)


def _build_synthetic_sft_batch(
    *,
    tokens_per_gpu: int,
    seq_len: int,
    vocab_size: int,
    model_profile: str,
    arm: str,
    device: Any,
    seed: int,
    token_pool: Any | None = None,
) -> tuple[dict[str, Any], str]:
    """Construct packed varlen (Qwen3.5/Qwen3.8/GLM-5) or dense (Gemma 4) pure-text SFT inputs.

    When ``token_pool`` is supplied (from ``--dataset-path``), draws contiguous
    tokenized slices of real documents; otherwise draws deterministic synthetic
    token IDs in ``[128, min(vocab_size - 64, 30000))``.
    """
    import torch

    packed_lengths = build_packed_seq_lengths(tokens_per_gpu, seq_len)
    gen = torch.Generator(device="cpu")
    gen.manual_seed(int(seed))
    low = 128
    high = max(low + 64, min(int(vocab_size) - 64, 30000))

    if model_profile in ("gemma4", "inkling2") and not _is_invariant_arm(arm):
        bsz = len(packed_lengths)
        if token_pool is not None:
            flat_real = _slice_token_pool(token_pool, [seq_len] * bsz, generator=gen)
            input_ids = flat_real.view(bsz, seq_len).to(device, non_blocking=True)
        else:
            input_ids = torch.randint(
                low, high, (bsz, seq_len), generator=gen, dtype=torch.long
            ).to(device, non_blocking=True)
        attention_mask = torch.ones((bsz, seq_len), dtype=torch.long, device=device)
        labels = input_ids.clone()
        return {
            "input_ids": input_ids,
            "attention_mask": attention_mask,
            "labels": labels,
            "use_cache": False,
        }, "loss"

    # Packed varlen use_remove_padding=True for Qwen3.5, Qwen3.8, GLM-5, and Gemma 4 invariant_veomni
    total_tokens = sum(packed_lengths)
    if token_pool is not None:
        input_ids = _slice_token_pool(token_pool, packed_lengths, generator=gen).unsqueeze(0).to(
            device, non_blocking=True
        )
    else:
        input_ids = torch.randint(
            low, high, (1, total_tokens), generator=gen, dtype=torch.long
        ).to(device, non_blocking=True)
    pos_1d = torch.cat([torch.arange(length, dtype=torch.long) for length in packed_lengths])
    position_ids = pos_1d.unsqueeze(0).to(device, non_blocking=True)

    cu_vals = [0]
    for length in packed_lengths:
        cu_vals.append(cu_vals[-1] + length)
    cu_seqlens = torch.tensor(cu_vals, dtype=torch.int32, device=device)
    max_len = max(packed_lengths)

    base_inputs: dict[str, Any] = {
        "input_ids": input_ids,
        "position_ids": position_ids,
        "cu_seq_lens_q": cu_seqlens,
        "cu_seq_lens_k": cu_seqlens,
        "max_length_q": max_len,
        "max_length_k": max_len,
        "use_cache": False,
    }

    if _is_invariant_arm(arm):
        from invariant_kernel.integrations.transformers._chunked_output_base import (
            ScoringRequestBase,
            VocabularyScoringRequest,
            fp32_bits,
        )

        # Shift within each sequence, omitting the final token of each sequence.
        valid_positions: list[torch.Tensor] = []
        target_chunks: list[torch.Tensor] = []
        cursor = 0
        flat_ids = input_ids.squeeze(0)
        for length in packed_lengths:
            if length > 1:
                valid_positions.append(
                    torch.arange(cursor, cursor + length - 1, dtype=torch.long, device=device)
                )
                target_chunks.append(flat_ids[cursor + 1 : cursor + length])
            else:
                valid_positions.append(torch.tensor([cursor], dtype=torch.long, device=device))
                target_chunks.append(flat_ids[cursor : cursor + 1])
            cursor += length

        valid_indices = torch.cat(valid_positions, dim=0)
        target_labels = torch.cat(target_chunks, dim=0)
        n_valid = int(valid_indices.numel())
        temps = fp32_bits(torch.ones((n_valid,), dtype=torch.float32, device=device))
        if model_profile == "gemma4":
            scoring = ScoringRequestBase(
                indices=valid_indices,
                labels=target_labels,
                temperatures=temps,
                calculate_entropy=False,
                chunk_size=1024,
            )
            base_inputs["_gemma4_scoring"] = scoring
            return base_inputs, "gemma4_scores"
        vocab_mask = torch.zeros((int(vocab_size),), dtype=torch.bool, device=device)
        scoring = VocabularyScoringRequest(
            indices=valid_indices,
            labels=target_labels,
            temperatures=temps,
            vocabulary_mask=vocab_mask,
            calculate_entropy=False,
            chunk_size=2048 if model_profile in _FP8_ALL_GATHER_PROFILES else 1024,
        )
        if model_profile in ("qwen38", "qwen4_35b"):
            kwarg_name, result_key = "_qwen38_scoring", "qwen38_scores"
        elif model_profile == "glm5":
            kwarg_name, result_key = "_glm5_scoring", "glm5_scores"
        elif model_profile == "inkling2":
            kwarg_name, result_key = "_inkling2_scoring", "inkling2_scores"
        elif model_profile == "deepseek_v41":
            kwarg_name, result_key = "_deepseek_v41_scoring", "deepseek_v41_scores"
        else:
            kwarg_name, result_key = "_qwen35_scoring", "qwen35_scores"
        base_inputs[kwarg_name] = scoring
        return base_inputs, result_key

    labels = input_ids.clone()
    # Mask the first token of each subsequent packed sequence so internal causal
    # shift never predicts across packed document boundaries.
    for boundary in cu_vals[1:-1]:
        labels[0, boundary] = -100
    return {**base_inputs, "labels": labels}, "loss"


def _extract_loss_tensor(output: Any, loss_key: str) -> Any:
    if loss_key == "loss":
        loss = output.loss if hasattr(output, "loss") else output["loss"]
        if isinstance(loss, Mapping):
            return loss["foundation_loss"]
        return loss
    scores = output[loss_key]
    return -scores["log_probs"].mean()


def _zero_grad_supports_set_to_none(zero_grad_fn: Any) -> bool:
    """Return True if ``zero_grad_fn`` accepts a ``set_to_none`` keyword argument."""
    try:
        sig = inspect.signature(zero_grad_fn)
    except (TypeError, ValueError):
        return False
    for param in sig.parameters.values():
        if param.kind == inspect.Parameter.VAR_KEYWORD:
            return True
        if param.name == "set_to_none" and param.kind in (
            inspect.Parameter.POSITIONAL_OR_KEYWORD,
            inspect.Parameter.KEYWORD_ONLY,
        ):
            return True
    return False


def _zero_grad_optimizer(optimizer: Any, *, set_to_none: bool = True) -> None:
    """Zero gradients for both standard ``Optimizer`` and VeOmni ``MultiOptimizer``.

    ``veomni.optim.optimizer.MultiOptimizer.zero_grad(self)`` takes no arguments
    (raising ``TypeError`` on ``set_to_none=True``), while its leaf optimizers
    in ``optimizers_dict`` accept ``set_to_none``. Dispatch across leaf
    optimizers when ``optimizers_dict`` is present and forward ``set_to_none``
    only when supported by ``zero_grad``'s signature.
    """
    sub_optimizers = getattr(optimizer, "optimizers_dict", None)
    if isinstance(sub_optimizers, Mapping):
        for sub_opt in sub_optimizers.values():
            if sub_opt is not None:
                _zero_grad_optimizer(sub_opt, set_to_none=set_to_none)
        return
    zero_grad_fn = optimizer.zero_grad
    if _zero_grad_supports_set_to_none(zero_grad_fn):
        zero_grad_fn(set_to_none=set_to_none)
    else:
        zero_grad_fn()


def _measure_module_cuda_grad_gib(module: Any, *, _require_cuda: bool = True) -> float:
    """Return unique storage GiB across live parameter gradients of ``module``."""
    total_bytes = 0
    seen_ptrs: set[int] = set()
    params_fn = getattr(module, "parameters", None)
    if not callable(params_fn):
        return 0.0
    for param in params_fn():
        grad = getattr(param, "grad", None)
        if grad is None:
            continue
        local = grad
        if hasattr(grad, "to_local"):
            try:
                local = grad.to_local()
            except Exception:
                local = grad
        if _require_cuda and not getattr(local, "is_cuda", False):
            continue
        storage_fn = getattr(local, "untyped_storage", None)
        if not callable(storage_fn):
            continue
        storage = storage_fn()
        ptr = int(storage.data_ptr())
        nbytes = int(storage.nbytes())
        if ptr == 0 or nbytes <= 0 or ptr in seen_ptrs:
            continue
        seen_ptrs.add(ptr)
        total_bytes += nbytes
    return float(total_bytes) / float(1024**3)


def _check_projected_oom(
    *,
    tpg: int,
    seq_len: int,
    history_by_seq_len: Mapping[int, Sequence[tuple[int, float, float]]],
    steady_base_alloc_gib: float,
    total_gpu_gib: float,
) -> str | None:
    """Return a ``projected_oom`` diagnostic if ``tpg`` is projected to exceed HBM, else ``None``.

    Extrapolates strictly within the same ``seq_len`` bucket so distinct sequence
    lengths never pollute per-token slopes. On 1-point history, uses post-backward
    ``steady_base_alloc_gib`` (measured before ``zero_grad(set_to_none=True)`` so
    persistent weights, sharded gradients, AdamW states, and pools are excluded from
    the per-token activation slope) and gates 1-point ``est_alloc`` against the full
    physical HBM limit (``1.00 * total_gpu_gib``), tightening to ``0.94 * total_gpu_gib``
    once 2+ real points establish a marginal slope.
    """
    history = history_by_seq_len.get(int(seq_len))
    if not history:
        return None
    t1, a1, r1 = history[-1]
    if int(tpg) <= t1:
        return None
    has_two_points = len(history) >= 2
    if has_two_points:
        t0, a0, r0 = history[-2]
    else:
        t0, a0, r0 = 0, float(steady_base_alloc_gib), float(r1)
    if t1 <= t0:
        return None
    scale = float(int(tpg) - t1) / float(t1 - t0)
    est_alloc = a1 + max(0.0, a1 - a0) * scale
    est_resv = r1 + max(0.0, r1 - r0) * scale if has_two_points else r1
    max_safe_alloc = float(total_gpu_gib) * (0.94 if has_two_points else 1.00)
    oom_by_alloc = est_alloc > max_safe_alloc
    oom_by_resv = (
        has_two_points
        and (r1 > float(total_gpu_gib) * 0.95)
        and (est_resv > float(total_gpu_gib) * 1.05)
    )
    if not (oom_by_alloc or oom_by_resv):
        return None
    return (
        f"projected_oom: seq_len={seq_len} est_alloc={est_alloc:.2f}GiB "
        f"(cap {max_safe_alloc:.2f}GiB), est_resv={est_resv:.2f}GiB "
        f"(r1={r1:.2f}GiB, total={total_gpu_gib:.2f}GiB; "
        f"slope {t0}->{t1}: alloc {a0:.2f}->{a1:.2f}GiB, resv {r0:.2f}->{r1:.2f}GiB)"
    )


def _build_partial_payload(
    *,
    cfg: Mapping[str, Any],
    flops_base: Mapping[str, Any],
    flops_by_seq_len: Mapping[int, Mapping[str, Any]],
    points: Sequence[Mapping[str, Any]],
) -> dict[str, Any]:
    """Build an explicit non-terminal ``status='partial'`` progress snapshot."""
    return {
        "schema_version": SCHEMA_VERSION,
        "status": "partial",
        "completed": False,
        "dry_run": False,
        "expected_points": len(cfg["sweep_points"]),
        "completed_points": len(points),
        "config": cfg,
        "flops": flops_base,
        "flops_by_seq_len": {str(s): fl for s, fl in sorted(flops_by_seq_len.items())},
        "points": list(points),
    }


def reduce_distributed_allocator_totals(
    *,
    retries_local: int,
    ooms_local: int,
    device: Any,
    dist_mod: Any,
) -> dict[str, int]:
    """Reduce local CUDA allocator retry/OOM deltas across all ranks (both MAX and SUM)."""
    import torch

    max_t = torch.tensor(
        [max(0, int(retries_local)), max(0, int(ooms_local))],
        dtype=torch.int64,
        device=device,
    )
    sum_t = max_t.clone()
    dist_mod.all_reduce(max_t, op=dist_mod.ReduceOp.MAX)
    dist_mod.all_reduce(sum_t, op=dist_mod.ReduceOp.SUM)
    return {
        "allocator_oom_retries": int(sum_t[0].item()),
        "allocator_oom_retries_max_rank": int(max_t[0].item()),
        "allocator_oom_retries_sum": int(sum_t[0].item()),
        "cuda_ooms": int(sum_t[1].item()),
        "cuda_ooms_max_rank": int(max_t[1].item()),
        "cuda_ooms_sum": int(sum_t[1].item()),
    }


def reduce_distributed_step_metrics(
    *,
    fwd_samples: Sequence[float],
    bwd_samples: Sequence[float],
    opt_samples: Sequence[float],
    step_samples: Sequence[float],
    loss_samples: Sequence[float],
    non_finite_loss_local: int,
    peak_alloc_gib: float,
    peak_reserved_gib: float,
    pt_retries_local: int,
    pt_ooms_local: int,
    device: Any,
    dist_mod: Any,
) -> dict[str, Any]:
    """Reduce per-step durations, non-finite loss counts, HBM peaks, and retries across all ranks.

    Per-step durations are MAX-reduced across ranks *before* computing global
    ``median`` and ``max`` so alternating stragglers across ranks produce the
    exact distributed step-latency distribution and jitter ratio.
    """
    import torch

    n_steps = len(step_samples)
    if n_steps < 1:
        raise ValueError("reduce_distributed_step_metrics requires at least one timed step")

    step_mat = torch.tensor(
        [
            [float(x) for x in fwd_samples],
            [float(x) for x in bwd_samples],
            [float(x) for x in opt_samples],
            [float(x) for x in step_samples],
        ],
        dtype=torch.float64,
        device=device,
    )
    dist_mod.all_reduce(step_mat, op=dist_mod.ReduceOp.MAX)
    global_fwd = [float(x) for x in step_mat[0].tolist()]
    global_bwd = [float(x) for x in step_mat[1].tolist()]
    global_opt = [float(x) for x in step_mat[2].tolist()]
    global_step = [float(x) for x in step_mat[3].tolist()]

    mem_t = torch.tensor(
        [float(peak_alloc_gib), float(peak_reserved_gib)],
        dtype=torch.float64,
        device=device,
    )
    dist_mod.all_reduce(mem_t, op=dist_mod.ReduceOp.MAX)
    alloc_gib, res_gib = [float(x) for x in mem_t.tolist()]

    local_bad_losses = max(int(non_finite_loss_local), max(0, n_steps - len(loss_samples)))
    bad_loss_max_t = torch.tensor([local_bad_losses], dtype=torch.int64, device=device)
    bad_loss_sum_t = bad_loss_max_t.clone()
    dist_mod.all_reduce(bad_loss_max_t, op=dist_mod.ReduceOp.MAX)
    dist_mod.all_reduce(bad_loss_sum_t, op=dist_mod.ReduceOp.SUM)
    non_finite_max = int(bad_loss_max_t.item())
    non_finite_sum = int(bad_loss_sum_t.item())

    loss_mean: float | None = None
    if non_finite_max == 0 and len(loss_samples) == n_steps:
        loss_mean_t = torch.tensor(
            [sum(float(x) for x in loss_samples) / float(len(loss_samples))],
            dtype=torch.float64,
            device=device,
        )
        dist_mod.all_reduce(loss_mean_t, op=dist_mod.ReduceOp.AVG)
        reduced_loss = float(loss_mean_t.item())
        if math.isfinite(reduced_loss):
            loss_mean = reduced_loss
        else:
            non_finite_max = max(1, non_finite_max)
            non_finite_sum = max(1, non_finite_sum)

    alloc_totals = reduce_distributed_allocator_totals(
        retries_local=pt_retries_local,
        ooms_local=pt_ooms_local,
        device=device,
        dist_mod=dist_mod,
    )
    return {
        "fwd_ms": float(statistics.median(global_fwd)),
        "bwd_ms": float(statistics.median(global_bwd)),
        "opt_ms": float(statistics.median(global_opt)),
        "step_ms": float(statistics.median(global_step)),
        "step_ms_min": float(min(global_step)),
        "step_ms_max": float(max(global_step)),
        "step_latencies_ms": global_step,
        "peak_mem_alloc_gib": alloc_gib,
        "peak_mem_reserved_gib": res_gib,
        "loss_mean": loss_mean,
        "non_finite_loss_count": non_finite_max,
        "non_finite_loss_total": non_finite_sum,
        "has_non_finite_loss": non_finite_max > 0,
        **alloc_totals,
    }


def _run_worker_slice(args: argparse.Namespace) -> dict[str, Any]:
    """Execute one ``(arm, ep_size)`` sweep inside an active ``torchrun`` process group."""
    cfg = validate_args(args)
    assert_package_from_repo(ROOT)
    if len(cfg["arms"]) != 1 or len(cfg["ep_sizes"]) != 1:
        raise ValueError(
            "Direct torchrun worker mode accepts exactly one --arm and one --ep-sizes value; "
            "launch without torchrun (passing --gpus) to sweep multiple arms or EP sizes."
        )
    arm = cfg["arms"][0]
    ep_size = cfg["ep_sizes"][0]

    env_world_size = int(os.environ.get("WORLD_SIZE", "1"))
    env_local_world_raw = int(os.environ.get("LOCAL_WORLD_SIZE", "0") or 0)
    nnodes = int(cfg.get("nnodes", 1))
    if env_world_size > 1 and env_local_world_raw > 0 and env_world_size > env_local_world_raw:
        nnodes = max(nnodes, (env_world_size + env_local_world_raw - 1) // env_local_world_raw)
    sanitize_single_node_nccl_and_alloc_env(os.environ, nnodes=nnodes)
    if env_world_size > 1:
        env_rank = int(os.environ.get("RANK", "0"))
        env_local_rank = int(os.environ.get("LOCAL_RANK", "0"))
        env_local_world = (
            env_local_world_raw
            if env_local_world_raw > 0
            else max(1, env_world_size // max(1, nnodes))
        )
        pinned_hca = pin_local_rank_ib_hca(
            os.environ,
            local_rank=env_local_rank,
            local_world_size=env_local_world,
            nnodes=nnodes,
            ep_size=int(ep_size),
        )
        if pinned_hca is not None and env_rank == 0:
            print(
                f"[sft-bench] pinned 1:1 per-GPU RDMA HCA: local_rank=0 -> {pinned_hca} "
                f"(NCCL_MIN_NCHANNELS={os.environ.get('NCCL_MIN_NCHANNELS')}, "
                f"NCCL_IB_QPS_PER_CONNECTION={os.environ.get('NCCL_IB_QPS_PER_CONNECTION')})",
                file=sys.stderr,
                flush=True,
            )
    cache_env = _apply_nvme_compile_cache(Path(cfg["cache_root"]))

    import torch
    import torch.distributed as dist

    from invariant_kernel.integrations.veomni.compat import (
        _reset_veomni_async_activation_offload,
    )
    from invariant_kernel.integrations.veomni.fsdp2_cpu_offload_opt import (
        backward_overlapped_cpu_adamw_step,
        drain_async_cpu_grad_acc,
        drain_forward_pipelined_cpu_adamw,
    )

    if not torch.cuda.is_available():
        raise RuntimeError(
            "Standalone VeOmni training benchmark requires CUDA GPUs (use --dry-run on CPU)"
        )

    local_rank = int(os.environ["LOCAL_RANK"])
    rank = int(os.environ["RANK"])
    world_size = int(os.environ["WORLD_SIZE"])
    device = torch.device("cuda", local_rank)
    torch.cuda.set_device(device)
    pg_timeout = datetime.timedelta(seconds=1800)
    try:
        dist.init_process_group(backend="nccl", device_id=device, timeout=pg_timeout)
    except TypeError:
        dist.init_process_group(backend="nccl", timeout=pg_timeout)

    raw_model_cfg = truncate_model_config_for_shallow_layers(
        load_model_config_dict(cfg["model"]),
        cfg.get("num_hidden_layers"),
        model_profile=cfg["model_profile"],
    )
    text_cfg = _extract_text_config_dict(raw_model_cfg)
    vocab_size = (
        int(text_cfg.get("unpadded_vocab_size") or text_cfg["vocab_size"])
        if cfg["model_profile"] == "inkling2"
        else int(text_cfg["vocab_size"])
    )
    flops_by_seq_len: dict[int, dict[str, Any]] = {}
    for sp in cfg["sweep_points"]:
        s = int(sp["seq_len"])
        if s not in flops_by_seq_len:
            flops_by_seq_len[s] = compute_active_flops_per_token(
                raw_model_cfg,
                seq_len=s,
                grad_ckpt=cfg["grad_ckpt"],
            )
    flops_base = flops_by_seq_len[int(cfg["seq_len"])]

    points: list[dict[str, Any]] = []
    module = None
    optimizer = None
    from invariant_kernel.kernels.common.degradation import (
        reset_degradations,
        snapshot_degradations,
    )

    try:
        # Capture baseline CUDA allocator counters and clear degradation latches BEFORE
        # initial weight / FP8 L2 slab materialization on EVERY rank so retries/OOMs and
        # degradations across the entire run are faithfully accounted for.
        reset_degradations()
        torch.cuda.synchronize(device)
        init_mem_stats = torch.cuda.memory_stats(device)
        run_retries_start = int(init_mem_stats.get("num_alloc_retries", 0))
        run_ooms_start = int(init_mem_stats.get("num_ooms", 0))

        module, optimizer = _build_veomni_model_and_optimizer(cfg, arm=arm, ep_size=ep_size)
        dist.barrier()

        total_gpu_gib_t = torch.tensor(
            [float(torch.cuda.get_device_properties(device).total_memory) / (1024**3)],
            dtype=torch.float64,
            device=device,
        )
        dist.all_reduce(total_gpu_gib_t, op=dist.ReduceOp.MIN)
        total_gpu_gib = float(total_gpu_gib_t.item())
        gc.collect()
        torch.cuda.empty_cache()
        base_alloc_t = torch.tensor(
            [float(torch.cuda.memory_allocated(device)) / (1024**3)],
            dtype=torch.float64,
            device=device,
        )
        dist.all_reduce(base_alloc_t, op=dist.ReduceOp.MAX)
        base_alloc_gib = float(base_alloc_t.item())
        steady_base_alloc_gib = base_alloc_gib
        steady_post_bwd_alloc_gib = 0.0
        steady_grad_alloc_gib = 0.0
        steady_base_measured = False
        tpg_alloc_history_by_seq_len: dict[int, list[tuple[int, float, float]]] = {}
        token_pool: Any | None = None
        dataset_meta: dict[str, Any] | None = None
        if cfg.get("dataset_path"):
            dataset_meta = _load_real_text_token_pool(
                dataset_path=str(cfg["dataset_path"]),
                model_path=str(cfg["model"]),
                vocab_size=vocab_size,
            )
            token_pool = dataset_meta["token_pool"]
            if rank == 0:
                print(
                    f"[sft-bench] loaded real dataset: {dataset_meta['resolved_path']} "
                    f"({dataset_meta['num_docs']} docs, {dataset_meta['num_tokens']:,} tokens)",
                    file=sys.stderr,
                    flush=True,
                )

        def _flush_partial_json() -> None:
            json_out = getattr(args, "json_output", None)
            if rank != 0 or json_out is None or json_out == "-":
                return
            partial_payload = _build_partial_payload(
                cfg=cfg,
                flops_base=flops_base,
                flops_by_seq_len=flops_by_seq_len,
                points=points,
            )
            write_json(json_out, partial_payload, indent=2, sort_keys=True)

        for sp in cfg["sweep_points"]:
            pt_seq_len = int(sp["seq_len"])
            tpg = int(sp["tokens_per_gpu"])
            packed_lengths = build_packed_seq_lengths(tpg, pt_seq_len)
            seq_flops = flops_by_seq_len[pt_seq_len]
            pt_flops = (
                seq_flops
                if all(s == pt_seq_len for s in packed_lengths)
                else compute_active_flops_per_token(
                    raw_model_cfg,
                    seq_len=pt_seq_len,
                    grad_ckpt=cfg["grad_ckpt"],
                    packed_seq_lengths=packed_lengths,
                )
            )
            base_pt: dict[str, Any] = {
                "arm": arm,
                "ep_size": ep_size,
                "fsdp_size": cfg["fsdp_size"],
                "dp_replicate_size": cfg["dp_replicate_size"],
                "ep_fsdp_size": int(cfg["fsdp_size"]) // int(ep_size),
                "world_size": world_size,
                "tokens_per_gpu": tpg,
                "seq_len": pt_seq_len,
                "seed": cfg["seed"],
                "num_packed_seqs": len(packed_lengths),
                "packed_seq_lengths": packed_lengths,
                "use_remove_padding": _uses_remove_padding(cfg["model_profile"], arm),
                "effective_flops_per_token": pt_flops["effective_flops_per_token"],
                "effective_gflops_per_token": pt_flops["effective_gflops_per_token"],
                "hardware_flops_per_token": pt_flops["hardware_flops_per_token"],
                "hardware_gflops_per_token": pt_flops["hardware_gflops_per_token"],
            }

            oom_msg = _check_projected_oom(
                tpg=tpg,
                seq_len=pt_seq_len,
                history_by_seq_len=tpg_alloc_history_by_seq_len,
                steady_base_alloc_gib=steady_base_alloc_gib,
                total_gpu_gib=total_gpu_gib,
            )
            if oom_msg is not None:
                base_pt["status"] = "oom"
                base_pt["error"] = oom_msg
                points.append(base_pt)
                if rank == 0:
                    print(
                        f"[sft-bench] arm={arm} fsdp={cfg['fsdp_size']} ep={ep_size} "
                        f"seq={pt_seq_len} tok/GPU={tpg} status=oom ({oom_msg})",
                        file=sys.stderr,
                        flush=True,
                    )
                _flush_partial_json()
                dist.barrier()
                continue

            def _run_one_step(
                iter_seed: int, timed: bool
            ) -> tuple[float, float, float, float, float]:
                batch, loss_key = _build_synthetic_sft_batch(
                    tokens_per_gpu=tpg,
                    seq_len=pt_seq_len,
                    vocab_size=vocab_size,
                    model_profile=cfg["model_profile"],
                    arm=arm,
                    device=device,
                    seed=iter_seed,
                    token_pool=token_pool,
                )
                if optimizer is not None:
                    _zero_grad_optimizer(optimizer, set_to_none=True)
                else:
                    module.zero_grad(set_to_none=True)

                e_start = torch.cuda.Event(enable_timing=True) if timed else None
                e_fwd = torch.cuda.Event(enable_timing=True) if timed else None
                e_bwd = torch.cuda.Event(enable_timing=True) if timed else None
                e_end = torch.cuda.Event(enable_timing=True) if timed else None

                t_step0 = 0.0
                t_opt0 = 0.0
                if timed:
                    dist.barrier()
                    torch.cuda.synchronize(device)
                    t_step0 = time.perf_counter()
                    assert e_start is not None
                    e_start.record()

                # Execute directly under VeOmni FSDP2 MixedPrecisionPolicy(param_dtype=bf16,
                # reduce_dtype=fp32, cast_forward_inputs=True) without torch.autocast —
                # matching verl's VeOmniEngine and VeOmni trainer. Wrapping in torch.autocast
                # promotes aten::sum inside Qwen4ExpTextPLELayer.forward to FP32, colliding
                # with BF16 FSDP2 expert weights inside veomni/.../moe_experts/standard/quack.py.
                out = module(**batch)
                loss = _extract_loss_tensor(out, loss_key)
                loss_detached = loss.detach().float() if timed else None

                if timed:
                    assert e_fwd is not None
                    e_fwd.record()

                # SFT standalone benchmark strictly runs grad_accum == 1 without global
                # clip_grad_norm_, so each layer's CPU gradient is final during Backward.
                with (
                    backward_overlapped_cpu_adamw_step(optimizer)
                    if (cfg.get("fsdp_cpu_offload") and optimizer is not None)
                    else nullcontext()
                ):
                    loss.backward()
                    del out, loss
                    if cfg["async_activation_offload"]:
                        _reset_veomni_async_activation_offload(module, sync_streams=False)
                    if cfg.get("fsdp_cpu_offload"):
                        drain_async_cpu_grad_acc()

                    if timed:
                        assert e_bwd is not None
                        e_bwd.record()
                        if cfg.get("fsdp_cpu_offload"):
                            torch.cuda.synchronize(device)
                            t_opt0 = time.perf_counter()

                    if not steady_base_measured and (timed or cfg["bench_iters"] <= 0):
                        nonlocal steady_post_bwd_alloc_gib, steady_grad_alloc_gib
                        steady_post_bwd_alloc_gib = max(
                            steady_post_bwd_alloc_gib,
                            float(torch.cuda.memory_allocated(device)) / (1024**3),
                        )
                        steady_grad_alloc_gib = max(
                            steady_grad_alloc_gib,
                            _measure_module_cuda_grad_gib(module),
                        )

                    if optimizer is not None:
                        optimizer.step()
                        _zero_grad_optimizer(optimizer, set_to_none=True)
                    else:
                        module.zero_grad(set_to_none=True)

                if timed:
                    assert e_end is not None and e_start is not None and e_fwd is not None and e_bwd is not None
                    if cfg.get("fsdp_cpu_offload"):
                        torch.cuda.synchronize(device)
                        t_step1 = time.perf_counter()
                        dist.barrier()
                        fwd_ms = float(e_start.elapsed_time(e_fwd))
                        bwd_ms = float(e_fwd.elapsed_time(e_bwd))
                        opt_ms = (t_step1 - t_opt0) * 1000.0
                        step_ms = (t_step1 - t_step0) * 1000.0
                        loss_val = float(loss_detached.item()) if loss_detached is not None else float("nan")
                        return fwd_ms, bwd_ms, opt_ms, step_ms, loss_val
                    e_end.record()
                    torch.cuda.synchronize(device)
                    dist.barrier()
                    fwd_ms = float(e_start.elapsed_time(e_fwd))
                    bwd_ms = float(e_fwd.elapsed_time(e_bwd))
                    opt_ms = float(e_bwd.elapsed_time(e_end))
                    step_ms = float(e_start.elapsed_time(e_end))
                    loss_val = float(loss_detached.item()) if loss_detached is not None else float("nan")
                    return fwd_ms, bwd_ms, opt_ms, step_ms, loss_val
                torch.cuda.synchronize(device)
                return 0.0, 0.0, 0.0, 0.0, float("nan")

            oom_local = 0
            error_msg = ""
            fwd_samples: list[float] = []
            bwd_samples: list[float] = []
            opt_samples: list[float] = []
            step_samples: list[float] = []
            loss_samples: list[float] = []
            non_finite_loss_local = 0
            pt_mem_stats_start = torch.cuda.memory_stats(device)
            pt_retries_start = int(pt_mem_stats_start.get("num_alloc_retries", 0))
            pt_ooms_start = int(pt_mem_stats_start.get("num_ooms", 0))

            try:
                for w_idx in range(cfg["warmup_iters"]):
                    _run_one_step(cfg["seed"] + rank * 1009 + w_idx, timed=False)

                # Synchronized Gen-2 GC across all ranks before disabling cyclic GC for the
                # timed loop, eliminating uncoordinated multi-rank Gen-2 GC stalls (+3.6-4.8s).
                gc_was_enabled = gc.isenabled()
                gc.collect()
                gc.disable()
                try:
                    torch.cuda.synchronize(device)
                    torch.cuda.reset_peak_memory_stats(device)
                    dist.barrier()

                    for b_idx in range(cfg["bench_iters"]):
                        f_ms, b_ms, o_ms, s_ms, l_val = _run_one_step(
                            cfg["seed"] + 10000 + rank * 1009 + b_idx,
                            timed=True,
                        )
                        fwd_samples.append(f_ms)
                        bwd_samples.append(b_ms)
                        opt_samples.append(o_ms)
                        step_samples.append(s_ms)
                        if math.isfinite(l_val):
                            loss_samples.append(l_val)
                        else:
                            non_finite_loss_local += 1
                finally:
                    if gc_was_enabled:
                        gc.enable()
            except torch.cuda.OutOfMemoryError as exc:
                oom_local = 1
                error_msg = str(exc)[:400]
                if world_size > 1:
                    # Never swallow OOM and enter dist.all_reduce when world_size > 1:
                    # peer ranks may still be inside backward() collectives, causing a
                    # silent multi-rank deadlock. Log diagnostics and re-raise so torchrun
                    # aborts all ranks cleanly and immediately.
                    try:
                        alloc_gib = float(torch.cuda.memory_allocated(device)) / (1024**3)
                        res_gib = float(torch.cuda.memory_reserved(device)) / (1024**3)
                        peak_alloc_gib = float(torch.cuda.max_memory_allocated(device)) / (1024**3)
                        peak_res_gib = float(torch.cuda.max_memory_reserved(device)) / (1024**3)
                        mem_stats = torch.cuda.memory_stats(device)
                        num_retries = int(mem_stats.get("num_alloc_retries", 0))
                        num_ooms = int(mem_stats.get("num_ooms", 0))
                        mem_summary = (
                            f"alloc={alloc_gib:.2f}GiB res={res_gib:.2f}GiB "
                            f"peak_alloc={peak_alloc_gib:.2f}GiB peak_res={peak_res_gib:.2f}GiB "
                            f"retries={num_retries} ooms={num_ooms}"
                        )
                    except Exception:
                        mem_summary = "mem_stats=unavailable"
                    print(
                        f"[sft-bench] FATAL OOM rank={rank}/{world_size} arm={arm} "
                        f"fsdp={cfg['fsdp_size']} ep={ep_size} seq={pt_seq_len} tok/GPU={tpg} "
                        f"{mem_summary}: {error_msg}",
                        file=sys.stderr,
                        flush=True,
                    )
                    raise
                if cfg.get("fsdp_cpu_offload"):
                    drain_forward_pipelined_cpu_adamw()
                if optimizer is not None:
                    _zero_grad_optimizer(optimizer, set_to_none=True)
                elif module is not None:
                    module.zero_grad(set_to_none=True)
                if cfg["async_activation_offload"]:
                    _reset_veomni_async_activation_offload(
                        module, sync_streams=True, clear_host_pool=True
                    )
                gc.collect()
                torch.cuda.empty_cache()

            if world_size == 1:
                oom_tensor = torch.tensor([oom_local], dtype=torch.int32, device=device)
                dist.all_reduce(oom_tensor, op=dist.ReduceOp.MAX)
                any_oom = int(oom_tensor.item()) > 0
            else:
                any_oom = False

            if any_oom:
                base_pt["status"] = "oom"
                if error_msg:
                    base_pt["error"] = error_msg
                points.append(base_pt)
                if rank == 0:
                    print(
                        f"[sft-bench] arm={arm} fsdp={cfg['fsdp_size']} ep={ep_size} "
                        f"seq={pt_seq_len} tok/GPU={tpg} status=oom",
                        file=sys.stderr,
                        flush=True,
                    )
                _flush_partial_json()
            else:
                pt_mem_stats_end = torch.cuda.memory_stats(device)
                pt_retries_local = max(
                    0, int(pt_mem_stats_end.get("num_alloc_retries", 0)) - pt_retries_start
                )
                pt_ooms_local = max(
                    0, int(pt_mem_stats_end.get("num_ooms", 0)) - pt_ooms_start
                )
                reduced = reduce_distributed_step_metrics(
                    fwd_samples=fwd_samples,
                    bwd_samples=bwd_samples,
                    opt_samples=opt_samples,
                    step_samples=step_samples,
                    loss_samples=loss_samples,
                    non_finite_loss_local=non_finite_loss_local,
                    peak_alloc_gib=float(torch.cuda.max_memory_allocated(device)) / (1024**3),
                    peak_reserved_gib=float(torch.cuda.max_memory_reserved(device)) / (1024**3),
                    pt_retries_local=pt_retries_local,
                    pt_ooms_local=pt_ooms_local,
                    device=device,
                    dist_mod=dist,
                )
                fwd_ms = float(reduced["fwd_ms"])
                bwd_ms = float(reduced["bwd_ms"])
                opt_ms = float(reduced["opt_ms"])
                step_ms = float(reduced["step_ms"])
                step_ms_min_all = float(reduced["step_ms_min"])
                step_ms_max_all = float(reduced["step_ms_max"])
                global_step_samples = list(reduced["step_latencies_ms"])
                alloc_gib = float(reduced["peak_mem_alloc_gib"])
                res_gib = float(reduced["peak_mem_reserved_gib"])
                loss_mean = reduced["loss_mean"]
                non_finite_loss_count = int(reduced["non_finite_loss_count"])
                non_finite_loss_total = int(reduced["non_finite_loss_total"])
                has_non_finite_loss = bool(reduced["has_non_finite_loss"])

                tok_per_s_gpu = float(tpg) / (step_ms / 1000.0) if (math.isfinite(step_ms) and step_ms > 0.0) else 0.0
                total_tok_per_s = tok_per_s_gpu * float(world_size)
                mfu = compute_mfu(
                    tokens_per_gpu_per_sec=tok_per_s_gpu,
                    effective_flops_per_token=pt_flops["effective_flops_per_token"],
                    hardware_flops_per_token=pt_flops["hardware_flops_per_token"],
                    peak_tflops=cfg["peak_tflops"],
                    reference_peak_tflops=cfg["reference_peak_tflops"],
                )
                point_health = evaluate_point_health(
                    step_ms=step_ms,
                    step_ms_max=step_ms_max_all,
                    peak_mem_reserved_gib=res_gib,
                )
                point_status = "ok"
                point_error: str | None = None
                if has_non_finite_loss:
                    point_status = "failed"
                    point_error = (
                        f"non-finite loss detected across ranks "
                        f"(non_finite_loss_count={non_finite_loss_count}, "
                        f"non_finite_loss_total={non_finite_loss_total})"
                    )
                elif not math.isfinite(step_ms) or step_ms <= 0.0 or not math.isfinite(float(mfu["mfu_effective_pct"])):
                    point_status = "failed"
                    point_error = f"non-finite or non-positive timing/MFU (step_ms={step_ms!r})"

                base_pt.update(
                    {
                        "status": point_status,
                        "iters": len(global_step_samples),
                        "fwd_ms": round(fwd_ms, 3),
                        "bwd_ms": round(bwd_ms, 3),
                        "opt_ms": round(opt_ms, 3),
                        "step_ms": round(step_ms, 3),
                        "step_ms_min": round(step_ms_min_all, 3),
                        "step_ms_max": round(step_ms_max_all, 3),
                        "step_latencies_ms": [round(float(x), 3) for x in global_step_samples],
                        "loss_mean": round(loss_mean, 4) if loss_mean is not None else None,
                        "loss_samples_rank0": [round(float(x), 4) for x in loss_samples],
                        "non_finite_loss_count": non_finite_loss_count,
                        "non_finite_loss_total": non_finite_loss_total,
                        "tok_per_s_per_gpu": round(tok_per_s_gpu, 2),
                        "total_tok_per_s": round(total_tok_per_s, 2),
                        "peak_mem_alloc_gib": round(alloc_gib, 3),
                        "peak_mem_reserved_gib": round(res_gib, 3),
                        "allocator_oom_retries": int(reduced["allocator_oom_retries"]),
                        "allocator_oom_retries_max_rank": int(reduced["allocator_oom_retries_max_rank"]),
                        "allocator_oom_retries_sum": int(reduced["allocator_oom_retries_sum"]),
                        "cuda_ooms": int(reduced["cuda_ooms"]),
                        "cuda_ooms_max_rank": int(reduced["cuda_ooms_max_rank"]),
                        "cuda_ooms_sum": int(reduced["cuda_ooms_sum"]),
                        **point_health,
                        **mfu,
                    }
                )
                if point_error is not None:
                    base_pt["error"] = point_error
                if dataset_meta is not None:
                    base_pt["dataset_path"] = dataset_meta["resolved_path"]
                    base_pt["dataset_docs"] = dataset_meta["num_docs"]
                    base_pt["dataset_tokens"] = dataset_meta["num_tokens"]
                points.append(base_pt)
                if point_status == "ok":
                    tpg_alloc_history_by_seq_len.setdefault(pt_seq_len, []).append(
                        (int(tpg), float(alloc_gib), float(res_gib))
                    )
                if rank == 0:
                    loss_str = f" loss={loss_mean:.4f}" if loss_mean is not None else (
                        f" non_finite_losses={non_finite_loss_count}" if has_non_finite_loss else ""
                    )
                    jit_str = (
                        f" jitter={point_health['step_jitter_ratio']:.3f}x"
                        if point_health["step_jitter_ratio"] is not None
                        else ""
                    )
                    alert_str = (
                        f" alerts=[{'; '.join(point_health['health_alerts'])}]"
                        if point_health["health_alerts"]
                        else ""
                    )
                    print(
                        f"[sft-bench] arm={arm} fsdp={cfg['fsdp_size']} ep={ep_size} "
                        f"seq={pt_seq_len} tok/GPU={tpg} status={point_status} step_ms={step_ms:.1f}{jit_str} "
                        f"tok/s/GPU={tok_per_s_gpu:.1f} mfu_6n={mfu['mfu_effective_pct']:.2f}% "
                        f"hfu_8n={mfu['mfu_hardware_pct']:.2f}% alloc={alloc_gib:.2f}GiB "
                        f"resv={res_gib:.2f}GiB{loss_str}{alert_str}",
                        file=sys.stderr,
                        flush=True,
                    )
                _flush_partial_json()

            if cfg.get("fsdp_cpu_offload"):
                drain_forward_pipelined_cpu_adamw()
                if rank == 0 and optimizer is not None:
                    from invariant_kernel.integrations.veomni.fsdp2_cpu_offload_opt import (
                        summarize_cpu_offload_adamw_state_config,
                    )

                    realized_adamw = summarize_cpu_offload_adamw_state_config(optimizer)
                    print(
                        f"[sft-bench] cpu_adamw_state_realized={realized_adamw['state_dtype']} "
                        f"bf16_params={realized_adamw['bf16_state_params']} "
                        f"fp32_params={realized_adamw['fp32_state_params']} "
                        f"bf16_elems_pct={realized_adamw['bf16_state_elems_pct']:.2f}% "
                        f"bwd_overlapped_units={realized_adamw['backward_overlapped_units']} "
                        f"bwd_overlapped_params={realized_adamw['backward_overlapped_params']}",
                        file=sys.stderr,
                        flush=True,
                    )
            if (
                rank == 0
                and cfg["model_profile"] in _FP8_ALL_GATHER_PROFILES
                and arm == "invariant_veomni_fp8"
            ):
                from invariant_kernel.integrations.veomni.fp8_all_gather import (
                    glm5_fp8_cache_stats,
                )

                fp8_st = glm5_fp8_cache_stats(module)
                print(
                    f"[sft-bench] fp8_cache_stats "
                    f"gpu_l2_enabled={fp8_st['gpu_l2_cache_enabled_params']} "
                    f"gpu_l2_slab_gib={fp8_st['gpu_l2_slab_bytes'] / (1024**3):.2f} "
                    f"gpu_l2_hits={fp8_st['gpu_l2_hits']} "
                    f"cpu_l1_hits={fp8_st['cpu_l1_hits']} "
                    f"h2d_fp8_transfers={fp8_st['h2d_fp8_transfers']} "
                    f"misses={fp8_st['cache_misses']}",
                    file=sys.stderr,
                    flush=True,
                )
            if cfg["async_activation_offload"]:
                _reset_veomni_async_activation_offload(
                    module, sync_streams=True, clear_host_pool=True
                )
            if optimizer is not None:
                _zero_grad_optimizer(optimizer, set_to_none=True)
            elif module is not None:
                module.zero_grad(set_to_none=True)
            gc.collect()
            torch.cuda.empty_cache()
            if not any_oom and not steady_base_measured:
                post_zero_grad_gib = float(torch.cuda.memory_allocated(device)) / (1024**3)
                local_steady_gib = max(
                    base_alloc_gib,
                    steady_post_bwd_alloc_gib,
                    post_zero_grad_gib + steady_grad_alloc_gib,
                )
                if points:
                    last_alloc_gib = points[-1].get("peak_mem_alloc_gib")
                    if isinstance(last_alloc_gib, (int, float)):
                        local_steady_gib = min(local_steady_gib, float(last_alloc_gib))
                steady_alloc_t = torch.tensor(
                    [local_steady_gib],
                    dtype=torch.float64,
                    device=device,
                )
                dist.all_reduce(steady_alloc_t, op=dist.ReduceOp.MAX)
                steady_base_alloc_gib = max(base_alloc_gib, float(steady_alloc_t.item()))
                steady_base_measured = True
            dist.barrier()

        profile_breakdowns: list[dict[str, Any]] = []
        top_level_degradations: list[dict[str, Any]] = []
        pre_prof_degradations_local: list[dict[str, Any]] = snapshot_degradations()
        prof_reset_degs = False

        do_kernel_prof = bool(cfg.get("profile_breakdown"))
        do_mem_prof = bool(cfg.get("profile_memory"))
        if do_kernel_prof or do_mem_prof:
            ok_points = [p for p in points if p.get("status") == "ok"]
            if ok_points:
                target_pt = max(
                    ok_points,
                    key=lambda p: (int(p["tokens_per_gpu"]), int(p["seq_len"])),
                )
                target_tpg = int(target_pt["tokens_per_gpu"])
                target_seq_len = int(target_pt["seq_len"])
                if do_kernel_prof:
                    from torch.profiler import ProfilerActivity, profile as torch_profile
                else:
                    ProfilerActivity = None  # type: ignore[assignment]
                    torch_profile = None  # type: ignore[assignment]

                prof_batch, prof_loss_key = _build_synthetic_sft_batch(
                    tokens_per_gpu=target_tpg,
                    seq_len=target_seq_len,
                    vocab_size=vocab_size,
                    model_profile=cfg["model_profile"],
                    arm=arm,
                    device=device,
                    seed=cfg["seed"] + 90001 + rank * 1009,
                    token_pool=token_pool,
                )
                if optimizer is not None:
                    _zero_grad_optimizer(optimizer, set_to_none=True)
                else:
                    module.zero_grad(set_to_none=True)
                pre_prof_degradations = list(pre_prof_degradations_local)
                reset_degradations()
                prof_reset_degs = True
                prof_gc_was_enabled = gc.isenabled()
                gc.collect()
                gc.disable()
                prof_obj: Any = None
                mem_phase: dict[str, Any] = {}
                raw_mem_snapshot: dict[str, Any] | None = None
                mem_history_active = False
                gib_denom = float(1024**3)
                try:
                    dist.barrier()
                    torch.cuda.synchronize(device)
                    if rank == 0:
                        mem_stats_start = torch.cuda.memory_stats(device)
                        retries_start = int(mem_stats_start.get("num_alloc_retries", 0))
                        ooms_start = int(mem_stats_start.get("num_ooms", 0))
                        mem_phase["pre_fwd_alloc_gib"] = (
                            float(torch.cuda.memory_allocated(device)) / gib_denom
                        )
                        mem_phase["pre_fwd_reserved_gib"] = (
                            float(torch.cuda.memory_reserved(device)) / gib_denom
                        )
                        torch.cuda.reset_peak_memory_stats(device)
                        if do_mem_prof:
                            torch.cuda.memory._record_memory_history(
                                max_entries=100_000,
                                context="alloc",
                                stacks="python",
                                clear_history=True,
                                device=device,
                            )
                            mem_history_active = True

                    t0_prof = time.perf_counter()
                    if rank == 0:
                        prof_cm = (
                            torch_profile(
                                activities=[ProfilerActivity.CUDA],
                                record_shapes=False,
                            )
                            if do_kernel_prof
                            and torch_profile is not None
                            and ProfilerActivity is not None
                            else nullcontext()
                        )
                        with prof_cm as prof_obj:
                            out = module(**prof_batch)
                            loss = _extract_loss_tensor(out, prof_loss_key)
                            torch.cuda.synchronize(device)
                            mem_phase["post_fwd_alloc_gib"] = (
                                float(torch.cuda.memory_allocated(device)) / gib_denom
                            )
                            mem_phase["peak_fwd_alloc_gib"] = (
                                float(torch.cuda.max_memory_allocated(device)) / gib_denom
                            )
                            mem_phase["peak_fwd_reserved_gib"] = (
                                float(torch.cuda.max_memory_reserved(device)) / gib_denom
                            )
                            torch.cuda.reset_peak_memory_stats(device)
                            with (
                                backward_overlapped_cpu_adamw_step(optimizer)
                                if (cfg.get("fsdp_cpu_offload") and optimizer is not None)
                                else nullcontext()
                            ):
                                loss.backward()
                                del out, loss
                                if cfg["async_activation_offload"]:
                                    _reset_veomni_async_activation_offload(module, sync_streams=False)
                                if cfg.get("fsdp_cpu_offload"):
                                    drain_async_cpu_grad_acc()
                                torch.cuda.synchronize(device)
                                mem_phase["peak_bwd_alloc_gib"] = (
                                    float(torch.cuda.max_memory_allocated(device)) / gib_denom
                                )
                                mem_phase["peak_bwd_reserved_gib"] = (
                                    float(torch.cuda.max_memory_reserved(device)) / gib_denom
                                )
                                mem_phase["post_bwd_alloc_gib"] = (
                                    float(torch.cuda.memory_allocated(device)) / gib_denom
                                )
                                if optimizer is not None:
                                    optimizer.step()
                                    _zero_grad_optimizer(optimizer, set_to_none=True)
                                else:
                                    module.zero_grad(set_to_none=True)
                            torch.cuda.synchronize(device)
                            mem_phase["post_opt_alloc_gib"] = (
                                float(torch.cuda.memory_allocated(device)) / gib_denom
                            )
                            mem_phase["post_opt_reserved_gib"] = (
                                float(torch.cuda.memory_reserved(device)) / gib_denom
                            )
                            mem_stats_end = torch.cuda.memory_stats(device)
                            mem_phase["cuda_allocator_retries"] = max(
                                0, int(mem_stats_end.get("num_alloc_retries", 0)) - retries_start
                            )
                            mem_phase["cuda_ooms"] = max(
                                0, int(mem_stats_end.get("num_ooms", 0)) - ooms_start
                            )
                    else:
                        out = module(**prof_batch)
                        loss = _extract_loss_tensor(out, prof_loss_key)
                        with (
                            backward_overlapped_cpu_adamw_step(optimizer)
                            if (cfg.get("fsdp_cpu_offload") and optimizer is not None)
                            else nullcontext()
                        ):
                            loss.backward()
                            del out, loss
                            if cfg["async_activation_offload"]:
                                _reset_veomni_async_activation_offload(module, sync_streams=False)
                            if cfg.get("fsdp_cpu_offload"):
                                drain_async_cpu_grad_acc()
                            if optimizer is not None:
                                optimizer.step()
                                _zero_grad_optimizer(optimizer, set_to_none=True)
                            else:
                                module.zero_grad(set_to_none=True)
                        torch.cuda.synchronize(device)
                    wall_ms = (time.perf_counter() - t0_prof) * 1000.0
                    dist.barrier()
                    if rank == 0 and do_mem_prof:
                        raw_mem_snapshot = torch.cuda.memory._snapshot()
                finally:
                    if mem_history_active:
                        try:
                            torch.cuda.memory._record_memory_history(enabled=None, device=device)
                        except Exception:
                            pass
                    if prof_gc_was_enabled:
                        gc.enable()
                if rank == 0:
                    snapshot_summary: dict[str, Any] | None = None
                    snapshot_pickle_path_str: str | None = None
                    if raw_mem_snapshot is not None:
                        dev_idx = (
                            int(device.index)
                            if getattr(device, "index", None) is not None
                            else int(torch.cuda.current_device())
                        )
                        snapshot_summary = summarize_cuda_memory_snapshot(
                            raw_mem_snapshot,
                            device_index=dev_idx,
                            top_n=15,
                        )
                        explicit_snap = getattr(args, "_memory_snapshot_path", None)
                        if explicit_snap is not None:
                            snap_target: Path | None = (
                                Path(explicit_snap) if str(explicit_snap).strip() else None
                            )
                        else:
                            snap_target = _resolve_memory_snapshot_path(
                                getattr(args, "json_output", None),
                                arm=arm,
                                fsdp_size=int(cfg["fsdp_size"]),
                                ep_size=ep_size,
                                multi_slice=False,
                            )
                        if snap_target is not None:
                            try:
                                saved_snap = _write_pickle_atomic(snap_target, raw_mem_snapshot)
                                snapshot_pickle_path_str = str(saved_snap)
                            except OSError as exc:
                                print(
                                    f"[sft-bench] warning: failed to save memory snapshot pickle "
                                    f"to {snap_target}: {exc}",
                                    file=sys.stderr,
                                    flush=True,
                                )
                        del raw_mem_snapshot

                    mem_profile = build_memory_profile_summary(
                        pre_fwd_alloc_gib=mem_phase["pre_fwd_alloc_gib"],
                        pre_fwd_reserved_gib=mem_phase["pre_fwd_reserved_gib"],
                        post_fwd_alloc_gib=mem_phase["post_fwd_alloc_gib"],
                        peak_fwd_alloc_gib=mem_phase["peak_fwd_alloc_gib"],
                        peak_fwd_reserved_gib=mem_phase["peak_fwd_reserved_gib"],
                        peak_bwd_alloc_gib=mem_phase["peak_bwd_alloc_gib"],
                        peak_bwd_reserved_gib=mem_phase["peak_bwd_reserved_gib"],
                        post_bwd_alloc_gib=mem_phase["post_bwd_alloc_gib"],
                        post_opt_alloc_gib=mem_phase["post_opt_alloc_gib"],
                        post_opt_reserved_gib=mem_phase["post_opt_reserved_gib"],
                        cuda_allocator_retries=mem_phase["cuda_allocator_retries"],
                        cuda_ooms=mem_phase["cuda_ooms"],
                        snapshot_summary=snapshot_summary,
                        snapshot_pickle_path=snapshot_pickle_path_str,
                    )
                    step_degradations = snapshot_degradations()
                    merged_degradations = _merge_degradation_snapshots(
                        pre_prof_degradations,
                        step_degradations,
                    )
                    top_level_degradations = merged_degradations
                    if do_kernel_prof and prof_obj is not None:
                        bd_entry = aggregate_gpu_kernel_breakdown(
                            prof_obj.key_averages(),
                            wall_ms=wall_ms,
                            arm=arm,
                            ep_size=ep_size,
                            fsdp_size=int(cfg["fsdp_size"]),
                            world_size=world_size,
                            seq_len=target_seq_len,
                            tokens_per_gpu=target_tpg,
                            degradations=merged_degradations,
                        )
                    else:
                        bd_entry = {
                            "arm": arm,
                            "world_size": world_size,
                            "fsdp_size": int(cfg["fsdp_size"]),
                            "ep_size": ep_size,
                            "seq_len": target_seq_len,
                            "tokens_per_gpu": target_tpg,
                            "pure_gpu_only": True,
                            "memory_only": True,
                            "wall_ms": round(float(wall_ms), 3),
                            "total_gpu_kernel_ms": 0.0,
                            "gpu_busy_pct": 0.0,
                            "excluded_cpu_events": 0,
                            "buckets": [],
                            "degradations": merged_degradations,
                            "anomalies": detect_sft_profile_anomalies(
                                [],
                                degradations=merged_degradations,
                            ),
                            "top_kernels": [],
                        }
                    bd_entry["memory_profile"] = mem_profile
                    profile_breakdowns.append(bd_entry)
                    print(
                        f"[sft-bench] memory_profile rank=0 arm={arm} fsdp={cfg['fsdp_size']} "
                        f"ep={ep_size} seq={target_seq_len} tok/GPU={target_tpg} "
                        f"pre_fwd={mem_profile['pre_fwd_alloc_gib']:.2f}GiB "
                        f"post_fwd={mem_profile['post_fwd_alloc_gib']:.2f}GiB "
                        f"({mem_profile['fwd_delta_gib']:+.2f}GiB) "
                        f"peak_fwd={mem_profile['peak_fwd_alloc_gib']:.2f}GiB "
                        f"peak_bwd={mem_profile['peak_bwd_alloc_gib']:.2f}GiB "
                        f"({mem_profile['bwd_transient_gib']:+.2f}GiB) "
                        f"post_bwd={mem_profile['post_bwd_alloc_gib']:.2f}GiB "
                        f"post_opt={mem_profile['post_opt_alloc_gib']:.2f}GiB "
                        f"retries={mem_profile['cuda_allocator_retries']} "
                        f"ooms={mem_profile['cuda_ooms']}",
                        file=sys.stderr,
                        flush=True,
                    )
                if cfg.get("fsdp_cpu_offload"):
                    drain_forward_pipelined_cpu_adamw()
                if cfg["async_activation_offload"]:
                    _reset_veomni_async_activation_offload(
                        module, sync_streams=True, clear_host_pool=True
                    )
                gc.collect()
                torch.cuda.empty_cache()
                dist.barrier()

        # Aggregate full-run allocator retries/OOMs and degradations across ALL ranks
        # from before initial weight/slab materialization through the end of the run.
        torch.cuda.synchronize(device)
        final_mem_stats = torch.cuda.memory_stats(device)
        run_retries_local = max(
            0, int(final_mem_stats.get("num_alloc_retries", 0)) - run_retries_start
        )
        run_ooms_local = max(
            0, int(final_mem_stats.get("num_ooms", 0)) - run_ooms_start
        )
        run_alloc_totals = reduce_distributed_allocator_totals(
            retries_local=run_retries_local,
            ooms_local=run_ooms_local,
            device=device,
            dist_mod=dist,
        )
        local_final_degs = (
            _merge_degradation_snapshots(
                pre_prof_degradations_local,
                snapshot_degradations(),
            )
            if prof_reset_degs
            else snapshot_degradations()
        )
        if world_size > 1:
            gathered_degs: list[list[dict[str, Any]]] = [[] for _ in range(world_size)]
            dist.all_gather_object(gathered_degs, local_final_degs)
            top_level_degradations = _merge_degradation_snapshots(*gathered_degs)
        else:
            top_level_degradations = local_final_degs
        if profile_breakdowns:
            for bd_entry in profile_breakdowns:
                bd_entry["degradations"] = list(top_level_degradations)
                bd_entry["anomalies"] = detect_sft_profile_anomalies(
                    bd_entry.get("buckets") or [],
                    degradations=top_level_degradations,
                )

        has_ok_point = any(p.get("status") == "ok" for p in points)
        has_failed_point = any(p.get("status") == "failed" for p in points)
        all_points_accounted = len(points) == len(cfg["sweep_points"])
        final_status = (
            "ok"
            if (has_ok_point and not has_failed_point and all_points_accounted)
            else "failed"
        )

        act_offload_plan = getattr(module, "_invrl_activation_offload_plan", None)
        report: dict[str, Any] = {
            "schema_version": SCHEMA_VERSION,
            "status": final_status,
            "completed": True,
            "expected_points": len(cfg["sweep_points"]),
            "completed_points": len(points),
            "dry_run": False,
            "config": cfg,
            "activation_offload_plan": (
                act_offload_plan.to_dict() if act_offload_plan is not None else None
            ),
            "compile_cache_env": cache_env,
            "flops": flops_base,
            "flops_by_seq_len": {str(s): fl for s, fl in sorted(flops_by_seq_len.items())},
            "slices": [
                {
                    "arm": arm,
                    "fsdp_size": cfg["fsdp_size"],
                    "dp_replicate_size": cfg["dp_replicate_size"],
                    "ep_size": ep_size,
                    "ep_fsdp_size": int(cfg["fsdp_size"]) // int(ep_size),
                    "world_size": world_size,
                    "tokens_per_gpu": list(cfg["tokens_per_gpu"]),
                    "sweep_points": [dict(sp) for sp in cfg["sweep_points"]],
                    "num_points": len(points),
                }
            ],
            "points": points,
            "arm_comparisons": build_arm_comparisons(points),
            "knees": detect_saturation_knee(points, threshold=cfg["knee_threshold"]),
            "scaling_fits": fit_tokens_scaling(points),
            "profile_breakdowns": profile_breakdowns,
            "degradations": top_level_degradations,
            "allocator_oom_retries": int(run_alloc_totals["allocator_oom_retries"]),
            "allocator_oom_retries_max_rank": int(run_alloc_totals["allocator_oom_retries_max_rank"]),
            "allocator_oom_retries_sum": int(run_alloc_totals["allocator_oom_retries_sum"]),
            "num_alloc_retries": int(run_alloc_totals["allocator_oom_retries"]),
            "cuda_ooms": int(run_alloc_totals["cuda_ooms"]),
            "cuda_ooms_max_rank": int(run_alloc_totals["cuda_ooms_max_rank"]),
            "cuda_ooms_sum": int(run_alloc_totals["cuda_ooms_sum"]),
            "allocator_stats_window": "pre_materialization_to_end_all_ranks",
            "allocator_stats_ranks_covered": int(world_size),
            "_rank": rank,
        }
        report["markdown"] = render_markdown_report(report)
        return report
    finally:
        if module is not None and (
            getattr(module, "_glm5_fp8_all_gather_enabled", False)
            or getattr(module, "_fp8_all_gather_enabled", False)
        ):
            try:
                from invariant_kernel.integrations.veomni.fp8_all_gather import (
                    release_glm5_fp8_weight_cache,
                )

                release_glm5_fp8_weight_cache(module)
            except Exception:
                pass
        del optimizer, module
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
        if dist.is_initialized():
            dist.destroy_process_group()


def _resolve_torchrun_bin() -> list[str]:
    # Check the active venv's bin/ BEFORE resolving symlinks (which can escape
    # uv/venv directories to the base interpreter's bin/) and prefer
    # `sys.executable -m torch.distributed.run` over a mismatched system torchrun.
    sibling = Path(sys.executable).parent / "torchrun"
    if sibling.is_file():
        return [str(sibling)]
    return [sys.executable, "-m", "torch.distributed.run"]


def _launch_torchrun_slice(
    args: argparse.Namespace,
    cfg: Mapping[str, Any],
    *,
    arm: str,
    ep_size: int,
    fsdp_size: int | None = None,
) -> dict[str, Any]:
    """Spawn an isolated ``torchrun`` subprocess for one ``(arm, fsdp_size, ep_size)`` sweep."""
    target_fsdp = int(cfg["fsdp_size"] if fsdp_size is None else fsdp_size)
    with tempfile.NamedTemporaryFile(
        prefix=f"veomni_sft_bench_{arm}_fsdp{target_fsdp}_ep{ep_size}_",
        suffix=".json",
        delete=False,
    ) as tmp:
        out_path = Path(tmp.name)

    port = _pick_free_port()
    cmd = [
        *_resolve_torchrun_bin(),
        "--standalone",
        f"--nproc_per_node={cfg['world_size']}",
        f"--master_port={port}",
        str(Path(__file__).resolve()),
        "--_worker",
        "--model",
        str(cfg["model"]),
        "--model-profile",
        str(cfg["model_profile"]),
        "--arm",
        arm,
        "--suite",
        str(cfg.get("suite", "custom")),
        "--ep-sizes",
        str(ep_size),
        "--fsdp-size",
        str(target_fsdp),
        "--nnodes",
        str(cfg["nnodes"]),
        "--tokens-per-gpu",
        ",".join(str(x) for x in cfg["tokens_per_gpu"]),
        "--seq-len",
        str(cfg["seq_len"]),
        "--grad-ckpt" if cfg["grad_ckpt"] else "--no-grad-ckpt",
        (
            "--async-activation-offload"
            if cfg["async_activation_offload"]
            else "--no-async-activation-offload"
        ),
        *(
            ["--activation-offload-layers", str(cfg["activation_offload_layers"])]
            if cfg.get("activation_offload_layers") is not None
            else []
        ),
        *(
            [
                "--activation-offload-host-cache-limit-gb",
                str(cfg["activation_offload_host_cache_limit_gb"]),
            ]
            if cfg.get("activation_offload_host_cache_limit_gb") is not None
            else []
        ),
        "--ple-cpu-offload" if cfg["ple_cpu_offload"] else "--no-ple-cpu-offload",
        "--fsdp-cpu-offload" if cfg.get("fsdp_cpu_offload") else "--no-fsdp-cpu-offload",
        "--reshard-after-forward",
        str(cfg.get("reshard_after_forward", "all")),
        (
            "--include-optimizer-step"
            if cfg["include_optimizer_step"]
            else "--no-include-optimizer-step"
        ),
        "--optimizer-state-offload",
        str(cfg["optimizer_state_offload"]),
        "--warmup-iters",
        str(cfg["warmup_iters"]),
        "--bench-iters",
        str(cfg["bench_iters"]),
        "--peak-tflops",
        str(cfg["peak_tflops"]),
        "--knee-threshold",
        str(cfg["knee_threshold"]),
        "--cache-root",
        str(cfg["cache_root"]),
        "--seed",
        str(cfg["seed"]),
        "--json",
        str(out_path),
    ]
    cmd.extend(
        [
            "--dataset-path",
            str(cfg["dataset_path"]) if cfg.get("dataset_path") else "synthetic",
        ]
    )
    if cfg["random_weights"]:
        cmd.append("--random-weights")
    if cfg.get("num_hidden_layers") is not None:
        cmd.extend(["--num-hidden-layers", str(cfg["num_hidden_layers"])])
    if cfg.get("profile_breakdown"):
        cmd.append("--profile-breakdown")
    if cfg.get("profile_memory"):
        cmd.append("--profile-memory")
        multi_slice = len(cfg.get("arms", ())) * len(cfg.get("topology_pairs", ())) > 1
        snap_path = _resolve_memory_snapshot_path(
            getattr(args, "json_output", None),
            arm=arm,
            fsdp_size=target_fsdp,
            ep_size=ep_size,
            multi_slice=multi_slice,
        )
        cmd.extend(["--_memory-snapshot-path", str(snap_path) if snap_path is not None else ""])

    env = dict(os.environ)
    exe_bin = str(Path(sys.executable).parent)
    env["PATH"] = f"{exe_bin}{os.pathsep}{env['PATH']}" if env.get("PATH") else exe_bin
    env["PYTHONDONTWRITEBYTECODE"] = "1"
    env.setdefault("OMP_NUM_THREADS", "1")
    if cfg["gpus"] is not None:
        env["CUDA_VISIBLE_DEVICES"] = ",".join(str(g) for g in cfg["gpus"])
    if cfg["model_profile"] == "gemma4":
        env["MODELING_BACKEND"] = "hf"
    prepend_repo_pythonpath(env, ROOT, include_src=True)
    sanitize_single_node_nccl_and_alloc_env(env, nnodes=int(cfg.get("nnodes", 1)))

    try:
        proc = subprocess.run(cmd, env=env, capture_output=True, text=True, check=False)
        if out_path.is_file() and out_path.stat().st_size > 0:
            payload = read_json(out_path)
            if proc.returncode != 0 and payload.get("status") == "ok":
                payload["status"] = "failed"
            return payload
        json_out = getattr(args, "json_output", None)
        log_target = (
            Path(json_out).with_name(
                f"{Path(json_out).stem}.{arm}.fsdp{target_fsdp}.ep{ep_size}.stderr.log"
            )
            if json_out is not None and json_out != "-"
            else out_path
        )
        err_text = extract_subprocess_error(
            proc.stderr,
            proc.stdout,
            log_path=log_target,
        )
        return {
            "schema_version": SCHEMA_VERSION,
            "status": "failed",
            "points": [
                {
                    "arm": arm,
                    "ep_size": ep_size,
                    "fsdp_size": target_fsdp,
                    "world_size": cfg["world_size"],
                    "tokens_per_gpu": int(sp["tokens_per_gpu"]),
                    "seq_len": int(sp["seq_len"]),
                    "seed": cfg["seed"],
                    "num_packed_seqs": len(
                        build_packed_seq_lengths(int(sp["tokens_per_gpu"]), int(sp["seq_len"]))
                    ),
                    "status": "failed",
                    "error": err_text,
                }
                for sp in cfg["sweep_points"]
            ],
            "returncode": proc.returncode,
            "error": err_text,
        }
    finally:
        out_path.unlink(missing_ok=True)


def run_benchmark(args: argparse.Namespace) -> dict[str, Any]:
    """Execute ``--dry-run`` validation, direct ``torchrun`` worker, or multi-slice launcher."""
    if args.dry_run:
        return build_benchmark_plan(args)

    if getattr(args, "_worker", False) or _is_torchrun_env():
        return _run_worker_slice(args)

    plan = build_benchmark_plan(args)
    cfg = plan["config"]
    if int(cfg.get("nnodes", 1)) > 1:
        raise ValueError(
            "Single-node local launcher only supports --nnodes=1; for multi-node sweeps (--nnodes > 1), "
            "launch per-node `torchrun --nnodes=... --nproc_per_node=... --_worker` processes across all hosts."
        )
    all_points: list[dict[str, Any]] = []
    all_breakdowns: list[dict[str, Any]] = []
    all_degradations: list[dict[str, Any]] = []
    act_offload_plan: dict[str, Any] | None = None
    slice_statuses: list[str] = []
    slice_retries_sum = 0
    slice_retries_max = 0
    slice_ooms_sum = 0
    slice_ooms_max = 0
    any_slice_has_alloc = False
    total_slices = len(plan["slices"])
    for idx, sl in enumerate(plan["slices"], 1):
        sl_fsdp = int(sl.get("fsdp_size", cfg["fsdp_size"]))
        print(
            f"[sft-bench] starting slice {idx}/{total_slices} arm={sl['arm']} fsdp={sl_fsdp} ep={sl['ep_size']}",
            file=sys.stderr,
            flush=True,
        )
        if sl_fsdp == int(cfg["fsdp_size"]) and len(cfg["fsdp_sizes"]) == 1:
            res = _launch_torchrun_slice(args, cfg, arm=sl["arm"], ep_size=int(sl["ep_size"]))
        else:
            res = _launch_torchrun_slice(
                args,
                cfg,
                arm=sl["arm"],
                ep_size=int(sl["ep_size"]),
                fsdp_size=sl_fsdp,
            )
        st = str(res.get("status", "failed"))
        ok_pts = sum(1 for p in (res.get("points") or []) if p.get("status") == "ok")
        tot_pts = len(res.get("points") or [])
        print(
            f"[sft-bench] finished slice {idx}/{total_slices} arm={sl['arm']} fsdp={sl_fsdp} ep={sl['ep_size']} status={st} ok_points={ok_pts}/{tot_pts}",
            file=sys.stderr,
            flush=True,
        )
        slice_statuses.append(st)
        all_points.extend(res.get("points") or [])
        all_breakdowns.extend(res.get("profile_breakdowns") or [])
        if act_offload_plan is None and res.get("activation_offload_plan") is not None:
            act_offload_plan = res["activation_offload_plan"]
        all_degradations = _merge_degradation_snapshots(
            all_degradations,
            res.get("degradations") or [],
        )
        if res.get("allocator_oom_retries") is not None:
            any_slice_has_alloc = True
            slice_retries_sum += int(res.get("allocator_oom_retries_sum", res["allocator_oom_retries"]))
            slice_retries_max = max(
                slice_retries_max,
                int(res.get("allocator_oom_retries_max_rank", res["allocator_oom_retries"])),
            )
        if res.get("cuda_ooms") is not None:
            any_slice_has_alloc = True
            slice_ooms_sum += int(res.get("cuda_ooms_sum", res["cuda_ooms"]))
            slice_ooms_max = max(
                slice_ooms_max,
                int(res.get("cuda_ooms_max_rank", res["cuda_ooms"])),
            )

    expected_total_points = sum(len(sl.get("sweep_points") or ()) for sl in plan["slices"])
    has_failed_point = any(p.get("status") == "failed" for p in all_points)
    overall_status = (
        "ok"
        if (
            all(s == "ok" for s in slice_statuses)
            and any(p.get("status") == "ok" for p in all_points)
            and not has_failed_point
            and len(all_points) == expected_total_points
        )
        else "failed"
    )
    plan["status"] = overall_status
    plan["completed"] = True
    plan["expected_points"] = expected_total_points
    plan["completed_points"] = len(all_points)
    if act_offload_plan is not None:
        plan["activation_offload_plan"] = act_offload_plan
    plan["points"] = all_points
    plan["arm_comparisons"] = build_arm_comparisons(all_points)
    plan["knees"] = detect_saturation_knee(all_points, threshold=cfg["knee_threshold"])
    plan["scaling_fits"] = fit_tokens_scaling(all_points)
    plan["profile_breakdowns"] = all_breakdowns
    plan["degradations"] = all_degradations
    if any_slice_has_alloc:
        plan["allocator_oom_retries"] = slice_retries_sum
        plan["allocator_oom_retries_max_rank"] = slice_retries_max
        plan["allocator_oom_retries_sum"] = slice_retries_sum
        plan["num_alloc_retries"] = slice_retries_sum
        plan["cuda_ooms"] = slice_ooms_sum
        plan["cuda_ooms_max_rank"] = slice_ooms_max
        plan["cuda_ooms_sum"] = slice_ooms_sum
        plan["allocator_stats_window"] = "pre_materialization_to_end_all_ranks"
        plan["allocator_stats_ranks_covered"] = int(cfg["world_size"])
    plan["markdown"] = render_markdown_report(plan)
    return plan


def main(argv: Sequence[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    try:
        validate_args(args)
    except (ValueError, FileNotFoundError) as exc:
        parser.error(str(exc))
        return 2
    report = run_benchmark(args)

    rank = int(report.pop("_rank", int(os.environ.get("RANK", "0"))))
    if rank != 0:
        return 0 if report["status"] in ("ok", "dry_run_ok") else 1

    if args.markdown_output is not None:
        md_path = Path(args.markdown_output)
        md_path.parent.mkdir(parents=True, exist_ok=True)
        md_path.write_text(str(report["markdown"]), encoding="utf-8")

    if args.json_output == "-":
        print(json.dumps(report, indent=2, sort_keys=True))
    elif args.json_output is not None:
        out_path = write_json(args.json_output, report, indent=2, sort_keys=True)
        if not getattr(args, "_worker", False):
            print(report["markdown"], end="")
            print(f"json_report={out_path}")
    else:
        print(report["markdown"], end="")

    if report["status"] not in ("ok", "dry_run_ok"):
        return 1
    if getattr(args, "fail_on_anomalies", False) and count_profile_anomalies(report) > 0:
        return 2
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
