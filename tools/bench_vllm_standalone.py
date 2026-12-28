#!/usr/bin/env python3
# Copyright (c) 2026 ByteDance Ltd. and/or its affiliates
# SPDX-License-Identifier: MIT

"""Standalone vLLM rollout benchmark and B=1 vs B=N 0-ULP parity tool.

Decouples vLLM rollout performance profiling and batch-invariance checking from
full 8-GPU RL launches. Supports:
  - ``--model-profile auto|qwen35|gemma4|qwen38|qwen4_35b|glm5|inkling2`` (auto-detected from ``--model``,
    defaulting to ``qwen35``, wiring each model's compilation policy, default
    TP/EP, chunked-prefill policy, cache/scheduler kwargs, and ``VLLM_PLUGINS``)
  - ``--arm native|stock|invariant|invariant_fp8|both`` (``both`` runs ``stock`` and ``invariant``
    side by side, in parallel across 2 GPUs via ``--gpus`` or sequentially on 1 GPU;
    ``invariant_fp8`` enables 0-ULP FP8 W8A8 via model-specific ``additional_config``
    for ``qwen35``, ``qwen38``, ``qwen4_35b``, ``glm5``, and ``inkling2``)
  - ``--suite single|quick|long32k|concurrency`` (single shape, short+4K quick suite, full up-to-32K suite,
    or single-engine concurrency sweep across ``B = (1, 2, 16, 32, 64, 96, 128, 256, 512)`` at ``P=512, G=128``)
  - ``--check-zero-ulp`` (``B=1`` vs ``B=N`` exact token-ID & FP32 logprob bit parity)
  - Exact ``engine_init_s`` wall-time tracking + per-iteration ``steady_iter_latencies_s`` and
    ``steady_jitter_ratio = max(iters) / median(iters)``
  - Fixed-length (``ignore_eos=True``) steady-state ``B=N`` timing
  - Ragged mixed prefill+decode timing (non-128-aligned / ``+1`` lengths)
  - ``--dry-run`` CPU-only argument and configuration validation with zero GPU use
"""

from __future__ import annotations

import argparse
from collections.abc import Mapping, Sequence
from concurrent.futures import ThreadPoolExecutor
import copy
import json
import math
import os
from pathlib import Path
import random
import statistics
import struct
import subprocess
import sys
import tempfile
import time
from typing import Any

ROOT = Path(__file__).resolve().parents[1]
SRC_DIR = ROOT / "src"
for _path in (str(ROOT), str(SRC_DIR)):
    if _path not in sys.path:
        sys.path.insert(0, _path)

from invariant_kernel.integrations.vllm.compilation import (  # noqa: E402
    deepseek_v41_invariant_compilation_config,
    gemma4_invariant_compilation_config,
    glm5_invariant_compilation_config,
    qwen35_invariant_compilation_config,
    qwen38_invariant_compilation_config,
    qwen4_35b_invariant_compilation_config,
)
from tools._common import (  # noqa: E402
    VALID_MODEL_PROFILES,
    apply_nvme_compile_cache as _apply_nvme_compile_cache,
    assert_package_from_repo,
    extract_subprocess_error,
    parse_gpus,
    prepend_repo_pythonpath,
    resolve_model_profile,
    sanitize_single_node_nccl_and_alloc_env,
)

SCHEMA_VERSION = 1
DEFAULT_MODEL = "./models/Qwen3.5-35B-A3B"
DEFAULT_CACHE_ROOT = "~/.cache/invariant_kernel/rl_cache"
DEFAULT_CUDAGRAPH_CAPTURE_SIZES: tuple[int, ...] = (
    1,
    2,
    4,
    8,
    16,
    24,
    32,
    48,
    64,
    96,
    128,
    192,
    256,
    320,
    384,
    512,
    768,
    1024,
    1536,
    2048,
)
VALID_ARMS: tuple[str, ...] = ("native", "stock", "invariant", "invariant_fp8", "both")
VALID_SUITES: tuple[str, ...] = ("single", "quick", "long32k", "concurrency")
CONCURRENCY_SWEEP_BATCH_SIZES: tuple[int, ...] = (1, 2, 16, 32, 64, 96, 128, 256, 512)
CONCURRENCY_SWEEP_PROMPT_LEN: int = 512
CONCURRENCY_SWEEP_GEN_LEN: int = 128
CONCURRENCY_SWEEP_MAX_MODEL_LEN: int = 2048
_QUICK_CASES: tuple[dict[str, int | str], ...] = (
    {"case_id": "bs96_p256_g256", "batch_size": 96, "prompt_len": 256, "gen_len": 256, "max_model_len": 4096},
    {"case_id": "bs64_p512_g4096", "batch_size": 64, "prompt_len": 512, "gen_len": 4096, "max_model_len": 8192},
)
_CONCURRENCY_CASES: tuple[dict[str, int | str], ...] = tuple(
    {
        "case_id": f"bs{bs}_p{CONCURRENCY_SWEEP_PROMPT_LEN}_g{CONCURRENCY_SWEEP_GEN_LEN}",
        "batch_size": bs,
        "prompt_len": CONCURRENCY_SWEEP_PROMPT_LEN,
        "gen_len": CONCURRENCY_SWEEP_GEN_LEN,
        "max_model_len": CONCURRENCY_SWEEP_MAX_MODEL_LEN,
    }
    for bs in CONCURRENCY_SWEEP_BATCH_SIZES
)
SUITE_CASES: dict[str, tuple[dict[str, int | str], ...]] = {
    "quick": _QUICK_CASES,
    "long32k": (
        *_QUICK_CASES,
        {"case_id": "bs32_p512_g16384", "batch_size": 32, "prompt_len": 512, "gen_len": 16384, "max_model_len": 20480},
        {"case_id": "bs16_p512_g32768", "batch_size": 16, "prompt_len": 512, "gen_len": 32768, "max_model_len": 36864},
    ),
    "concurrency": _CONCURRENCY_CASES,
}
VALID_CUDAGRAPH_MODES: tuple[str, ...] = (
    "FULL_AND_PIECEWISE",
    "PIECEWISE",
    "FULL_DECODE_ONLY",
)
PROFILE_DEFAULT_MODELS: dict[str, str] = {
    "qwen35": DEFAULT_MODEL,
    "gemma4": "./models/gemma-4-26B-A4B-it",
    "qwen38": "./models/Qwen3.8-Flash-Next",
    "qwen4_35b": "./models/Qwen4-35B-A3B",
    "glm5": "./models/GLM-5.3-BF16",
    "inkling2": "./models/Inkling-2-Small-MXFP8",
    "deepseek_v41": "./models/DeepSeek-V4.1-Flash-1214",
}
PROFILE_DEFAULT_TP: dict[str, int] = {
    "qwen35": 1,
    "gemma4": 1,
    "qwen38": 4,
    "qwen4_35b": 1,
    "glm5": 8,
    "inkling2": 8,
    "deepseek_v41": 8,
}
PROFILE_ENABLE_CHUNKED_PREFILL: dict[str, bool] = {
    "qwen35": True,
    "gemma4": False,
    "qwen38": True,
    "qwen4_35b": True,
    "glm5": True,
    "inkling2": True,
    "deepseek_v41": True,
}
PROFILE_DEFAULT_CUDAGRAPH_MODE: dict[str, str] = {
    "qwen35": "FULL_AND_PIECEWISE",
    "gemma4": "FULL_AND_PIECEWISE",
    "qwen38": "FULL_AND_PIECEWISE",
    "qwen4_35b": "FULL_AND_PIECEWISE",
    "glm5": "FULL_AND_PIECEWISE",
    "inkling2": "FULL_AND_PIECEWISE",
    "deepseek_v41": "FULL_AND_PIECEWISE",
}


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description=(
            "Standalone vLLM benchmark: B=1 vs B=N 0-ULP parity, "
            "steady-state B=N, and ragged mixed timing."
        )
    )
    parser.add_argument(
        "--model",
        type=str,
        default=None,
        help="HF model path or repo ID (default: profile-specific path under ./models/).",
    )
    parser.add_argument(
        "--model-profile",
        type=str,
        choices=("auto", *VALID_MODEL_PROFILES),
        default="auto",
        help=(
            "Model profile selecting compilation policy, TP default, chunked-prefill, "
            "and vLLM plugin wiring (default: auto-detect from --model, fallback qwen35)."
        ),
    )
    parser.add_argument(
        "--tensor-parallel-size",
        "--tp",
        dest="tensor_parallel_size",
        type=int,
        default=None,
        help="vLLM tensor_parallel_size (default: 8 for glm5/inkling2, 4 for qwen38, 1 for qwen35/gemma4/qwen4_35b).",
    )
    parser.add_argument(
        "--arm",
        type=str,
        choices=VALID_ARMS,
        default="invariant",
        help=(
            "Rollout arm: native/stock (untouched vLLM), invariant (batch-invariant plugin), "
            "invariant_fp8 (FP8 W8A8 batch-invariant plugin for qwen35/qwen38/qwen4_35b/glm5/inkling2), "
            "or both (stock + invariant)."
        ),
    )
    parser.add_argument(
        "--suite",
        type=str,
        choices=VALID_SUITES,
        default="single",
        help=(
            "Workload suite: single (default), quick (bs=96/p=256/g=256 + bs=64/p=512/g=4096), "
            "long32k (+16K/32K), or concurrency (single booted LLM sweeping B=1,2,16,32,64,96,128,256,512 at P=512,G=128)."
        ),
    )
    parser.add_argument(
        "--gpus",
        type=str,
        default=None,
        help="Optional comma-separated GPU indices (e.g. '6,7') for parallel stock || invariant execution.",
    )
    parser.add_argument(
        "--batch-size",
        type=int,
        default=96,
        help="Steady-state and ragged batch concurrency N (default: 96).",
    )
    parser.add_argument(
        "--prompt-len",
        type=int,
        default=1024,
        help="Uniform steady-state prompt length in tokens (default: 1024).",
    )
    parser.add_argument(
        "--gen-len",
        type=int,
        default=256,
        help="Fixed generation length with ignore_eos=True (default: 256).",
    )
    parser.add_argument(
        "--max-model-len",
        type=int,
        default=4096,
        help="vLLM max_model_len (must be >= prompt_len + gen_len; default: 4096).",
    )
    parser.add_argument(
        "--check-zero-ulp",
        action="store_true",
        help="Run B=1 vs B=N exact token-ID and FP32 logprob 0-ULP parity check.",
    )
    parser.add_argument(
        "--parity-samples",
        type=int,
        default=4,
        help="Number of prompts verified individually at B=1 against the B=N batch (default: 4).",
    )
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="Validate CLI arguments and resolved vLLM engine config on CPU with zero GPU use.",
    )
    parser.add_argument(
        "--json",
        dest="json_output",
        nargs="?",
        const="-",
        default=None,
        help="Emit JSON report to stdout (bare --json) or write it to the given path.",
    )
    parser.add_argument(
        "--cudagraph-mode",
        type=str,
        default=None,
        choices=VALID_CUDAGRAPH_MODES,
        help=(
            "CUDA Graph capture mode (default: FULL_AND_PIECEWISE for "
            "qwen35/gemma4/qwen38)."
        ),
    )
    parser.add_argument(
        "--gpu-memory-utilization",
        type=float,
        default=0.75,
        help="vLLM gpu_memory_utilization (default: 0.75).",
    )
    parser.add_argument(
        "--max-num-seqs",
        type=int,
        default=None,
        help="vLLM max_num_seqs (default: max(batch_size, 96)).",
    )
    parser.add_argument(
        "--max-num-batched-tokens",
        type=int,
        default=16384,
        help="vLLM max_num_batched_tokens (default: 16384).",
    )
    parser.add_argument(
        "--warmup-iters",
        type=int,
        default=1,
        help="Number of untimed warmup iterations before steady/ragged timing (default: 1).",
    )
    parser.add_argument(
        "--bench-iters",
        type=int,
        default=3,
        help="Number of timed iterations per workload (default: 3).",
    )
    parser.add_argument(
        "--seed",
        type=int,
        default=42,
        help="Deterministic seed for synthetic prompts and sampling (default: 42).",
    )
    parser.add_argument(
        "--cache-root",
        type=str,
        default=DEFAULT_CACHE_ROOT,
        help=f"Persistent NVMe compile-cache root if present (default: {DEFAULT_CACHE_ROOT}).",
    )
    parser.add_argument(
        "--skip-tokenizer-init",
        action="store_true",
        help=(
            "Pass skip_tokenizer_init=True to vLLM (plus tokenizer_mode='hf' for inkling2 "
            "to bypass InklingRenderer's eager tokenizer lookup) and feed deterministic "
            "TokensPrompt token-ID inputs directly. Also auto-enabled for local inkling2 "
            "checkpoints missing tokenizer.json / tiktoken vocab files."
        ),
    )
    return parser


def _has_local_tokenizer_vocab(model_dir: Path) -> bool:
    """Return True if ``model_dir`` contains at least one non-empty tokenizer vocab file."""
    for fname in ("tokenizer.json", "tokenizer.model", "vocab.json", "tiktoken.model"):
        fpath = model_dir / fname
        if fpath.is_file() and fpath.stat().st_size > 0:
            return True
    tiktoken_dir = model_dir / "tiktoken"
    if tiktoken_dir.is_dir():
        for entry in tiktoken_dir.iterdir():
            if entry.is_file() and entry.stat().st_size > 0:
                return True
    return False


def _should_skip_tokenizer_init(
    model_path: str,
    model_profile: str,
    *,
    explicit: bool,
) -> bool:
    """Resolve whether vLLM should launch with ``skip_tokenizer_init=True``."""
    if explicit:
        return True
    if model_profile != "inkling2":
        return False
    ckpt_dir = Path(model_path)
    if not ckpt_dir.is_dir():
        return False
    return not _has_local_tokenizer_vocab(ckpt_dir)


def _read_vocab_size_from_config(model_path: str) -> int | None:
    """Read ``unpadded_vocab_size`` / ``vocab_size`` from a local checkpoint ``config.json``."""
    cfg_path = Path(model_path) / "config.json"
    if not cfg_path.is_file():
        return None
    try:
        data = json.loads(cfg_path.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return None
    text_cfg = data.get("text_config") if isinstance(data.get("text_config"), Mapping) else data
    for key in ("unpadded_vocab_size", "vocab_size"):
        val = text_cfg.get(key)
        if isinstance(val, int) and val > 0:
            return val
    return None


def _resolve_vocab_upper(
    llm: Any,
    model_path: str,
    *,
    skip_tokenizer_init: bool,
) -> int:
    """Resolve safe upper token-ID bound without calling ``get_tokenizer()`` when skipped."""
    vocab_size: int | None = None
    if not skip_tokenizer_init:
        try:
            tokenizer = llm.get_tokenizer()
            tok_vocab = getattr(tokenizer, "vocab_size", None)
            if isinstance(tok_vocab, int) and tok_vocab > 0:
                vocab_size = tok_vocab
        except (ValueError, AttributeError):
            vocab_size = None

    if vocab_size is None:
        engine = getattr(llm, "llm_engine", None)
        model_cfg = getattr(engine, "model_config", None)
        if model_cfg is not None:
            get_vocab_fn = getattr(model_cfg, "get_vocab_size", None)
            if callable(get_vocab_fn):
                try:
                    cand = int(get_vocab_fn())
                    if cand > 0:
                        vocab_size = cand
                except Exception:
                    vocab_size = None
            if vocab_size is None:
                hf_text = getattr(model_cfg, "hf_text_config", None) or getattr(
                    model_cfg, "hf_config", None
                )
                for key in ("unpadded_vocab_size", "vocab_size"):
                    cand = getattr(hf_text, key, None)
                    if isinstance(cand, int) and cand > 0:
                        vocab_size = cand
                        break

    if vocab_size is None:
        vocab_size = _read_vocab_size_from_config(model_path)
    if vocab_size is None or vocab_size <= 0:
        vocab_size = 32000
    return max(256, min(vocab_size - 64, 30000))


def _canonical_arm(arm: str) -> str:
    return "native" if arm == "stock" else arm


def _resolve_tp_size(args: argparse.Namespace) -> int:
    profile = resolve_model_profile(args.model, getattr(args, "model_profile", "auto"))
    return (
        int(args.tensor_parallel_size)
        if getattr(args, "tensor_parallel_size", None) is not None
        else PROFILE_DEFAULT_TP[profile]
    )


def _suite_cases_for_args(args: argparse.Namespace) -> list[dict[str, int | str]]:
    suite = getattr(args, "suite", "single")
    if suite == "single":
        return [
            {
                "case_id": f"bs{args.batch_size}_p{args.prompt_len}_g{args.gen_len}",
                "batch_size": int(args.batch_size),
                "prompt_len": int(args.prompt_len),
                "gen_len": int(args.gen_len),
                "max_model_len": int(args.max_model_len),
            }
        ]
    return [dict(c) for c in SUITE_CASES[suite]]


def validate_args(args: argparse.Namespace) -> None:
    """Fail closed on invalid benchmark arguments."""
    if args.model is not None and not str(args.model).strip():
        raise ValueError("--model must be a non-empty path or model identifier")
    model_profile = resolve_model_profile(args.model, getattr(args, "model_profile", "auto"))
    if getattr(args, "tensor_parallel_size", None) is not None and args.tensor_parallel_size < 1:
        raise ValueError(
            f"--tensor-parallel-size must be >= 1, got {args.tensor_parallel_size}"
        )
    if args.cudagraph_mode is not None and args.cudagraph_mode not in VALID_CUDAGRAPH_MODES:
        raise ValueError(
            f"--cudagraph-mode must be one of {VALID_CUDAGRAPH_MODES}, got {args.cudagraph_mode!r}"
        )
    if args.arm not in VALID_ARMS:
        raise ValueError(f"--arm must be one of {VALID_ARMS}, got {args.arm!r}")
    if args.arm == "invariant_fp8" and model_profile not in (
        "qwen35",
        "qwen38",
        "qwen4_35b",
        "glm5",
        "inkling2",
        "deepseek_v41",
    ):
        raise ValueError(
            "--arm 'invariant_fp8' is only supported for model_profile in "
            "('qwen35', 'qwen38', 'qwen4_35b', 'glm5', 'inkling2', 'deepseek_v41'), "
            f"got model_profile={model_profile!r}"
        )
    suite = getattr(args, "suite", "single")
    if suite not in VALID_SUITES:
        raise ValueError(f"--suite must be one of {VALID_SUITES}, got {suite!r}")
    gpus = parse_gpus(getattr(args, "gpus", None))
    tp_size = _resolve_tp_size(args)
    if gpus is not None and len(gpus) < tp_size:
        raise ValueError(
            f"--gpus ({','.join(map(str, gpus))}) provides {len(gpus)} GPU(s), "
            f"which is fewer than tensor_parallel_size={tp_size}"
        )
    if args.batch_size < 1:
        raise ValueError(f"--batch-size must be >= 1, got {args.batch_size}")
    if args.prompt_len < 1:
        raise ValueError(f"--prompt-len must be >= 1, got {args.prompt_len}")
    if args.gen_len < 1:
        raise ValueError(f"--gen-len must be >= 1, got {args.gen_len}")
    if suite == "single":
        required_len = args.prompt_len + args.gen_len
        if args.max_model_len < required_len:
            raise ValueError(
                f"--max-model-len ({args.max_model_len}) must be >= "
                f"--prompt-len + --gen-len ({required_len})"
            )
    if args.parity_samples < 1:
        raise ValueError(f"--parity-samples must be >= 1, got {args.parity_samples}")
    if not (0.0 < float(args.gpu_memory_utilization) <= 1.0):
        raise ValueError(
            f"--gpu-memory-utilization must be in (0, 1], got {args.gpu_memory_utilization}"
        )
    max_bs = (
        int(args.batch_size)
        if suite == "single"
        else max(int(c["batch_size"]) for c in SUITE_CASES[suite])
    )
    if args.max_num_seqs is not None and args.max_num_seqs < max_bs:
        raise ValueError(
            f"--max-num-seqs ({args.max_num_seqs}) must be >= max batch_size ({max_bs})"
        )
    if args.max_num_batched_tokens < 1:
        raise ValueError(
            f"--max-num-batched-tokens must be >= 1, got {args.max_num_batched_tokens}"
        )
    if args.warmup_iters < 0:
        raise ValueError(f"--warmup-iters must be >= 0, got {args.warmup_iters}")
    if args.bench_iters < 1:
        raise ValueError(f"--bench-iters must be >= 1, got {args.bench_iters}")


def _capture_sizes_for_batch(
    batch_size: int,
    *,
    extra_sizes: Sequence[int] = (),
) -> list[int]:
    sizes = set(DEFAULT_CUDAGRAPH_CAPTURE_SIZES)
    if int(batch_size) >= 1:
        sizes.add(int(batch_size))
    for sz in extra_sizes:
        if int(sz) >= 1:
            sizes.add(int(sz))
    return sorted(sizes)


def build_engine_config(args: argparse.Namespace) -> dict[str, Any]:
    """Build the validated vLLM ``LLM(...)`` kwargs and runtime environment for ``args``."""
    validate_args(args)
    if args.arm == "both":
        raise ValueError("build_engine_config requires a single arm; use build_benchmark_plan for --arm both")
    model_profile = resolve_model_profile(args.model, getattr(args, "model_profile", "auto"))
    model_path = (
        str(args.model).strip()
        if args.model is not None
        else PROFILE_DEFAULT_MODELS[model_profile]
    )
    tp_size = (
        int(args.tensor_parallel_size)
        if getattr(args, "tensor_parallel_size", None) is not None
        else PROFILE_DEFAULT_TP[model_profile]
    )
    cudagraph_mode = (
        str(args.cudagraph_mode)
        if args.cudagraph_mode is not None
        else PROFILE_DEFAULT_CUDAGRAPH_MODE[model_profile]
    )
    enable_chunked_prefill = PROFILE_ENABLE_CHUNKED_PREFILL[model_profile]
    suite = getattr(args, "suite", "single")
    effective_max_batch = (
        max(int(args.batch_size), max(CONCURRENCY_SWEEP_BATCH_SIZES))
        if suite == "concurrency"
        else int(args.batch_size)
    )
    capture_sizes = _capture_sizes_for_batch(
        effective_max_batch,
        extra_sizes=CONCURRENCY_SWEEP_BATCH_SIZES if suite == "concurrency" else (),
    )
    max_num_seqs = (
        int(args.max_num_seqs)
        if args.max_num_seqs is not None
        else max(effective_max_batch, 96)
    )
    max_num_batched_tokens = max(
        int(args.max_num_batched_tokens),
        int(args.prompt_len),
        effective_max_batch,
    )
    if not enable_chunked_prefill:
        # vLLM SchedulerConfig.verify_max_model_len rejects max_num_batched_tokens < max_model_len
        # when chunked prefill is disabled (gemma4 / qwen38 under --suite long32k).
        max_num_batched_tokens = max(max_num_batched_tokens, int(args.max_model_len))

    engine_kwargs: dict[str, Any] = {
        "model": model_path,
        "tensor_parallel_size": tp_size,
        "dtype": "bfloat16",
        "trust_remote_code": True,
        "max_model_len": int(args.max_model_len),
        "max_num_seqs": max_num_seqs,
        "max_num_batched_tokens": max_num_batched_tokens,
        "gpu_memory_utilization": float(args.gpu_memory_utilization),
        "enable_chunked_prefill": enable_chunked_prefill,
        "enable_prefix_caching": True,
    }
    if model_profile in ("qwen38", "qwen4_35b", "glm5", "inkling2", "deepseek_v41") and tp_size > 1:
        engine_kwargs["enable_expert_parallel"] = True
    if model_profile in ("qwen38", "qwen4_35b"):
        from invariant_kernel.vllm import _inspect_local_checkpoint

        if not _inspect_local_checkpoint(model_path).is_shallow_for(model_profile):
            # Keep frozen PLE n-gram tables (~102.4 GiB on Qwen3.8, ~38.15 GiB on Qwen4-35B)
            # off GPU HBM across both native/stock and invariant arms.
            engine_kwargs["cpu_offload_gb"] = 48 if model_profile == "qwen4_35b" else 32
            engine_kwargs["cpu_offload_params"] = ["ngram_embedding"]
    if model_profile in ("glm5", "inkling2", "deepseek_v41"):
        # Symmetric BF16 KV cache on both native/stock and invariant arms so SM100
        # stock vLLM does not silently override auto -> fp8_e4m3.
        engine_kwargs["kv_cache_dtype"] = "bfloat16"

    skip_tokenizer_init = _should_skip_tokenizer_init(
        model_path,
        model_profile,
        explicit=bool(getattr(args, "skip_tokenizer_init", False)),
    )
    if skip_tokenizer_init:
        engine_kwargs["skip_tokenizer_init"] = True
        if model_profile == "inkling2":
            # Upstream vLLM 0.35 InklingRenderer eagerly calls self.get_tokenizer()
            # in __init__ and fails when skip_tokenizer_init=True; tokenizer_mode="hf"
            # selects HfRenderer, which natively accepts TokensPrompt inputs.
            engine_kwargs["tokenizer_mode"] = "hf"

    canonical_arm = _canonical_arm(args.arm)
    if canonical_arm in ("invariant", "invariant_fp8"):
        if model_profile == "qwen35":
            compilation_config = qwen35_invariant_compilation_config(
                {"cudagraph_capture_sizes": capture_sizes},
                cudagraph_mode=cudagraph_mode,
            )
            from invariant_kernel.integrations.vllm.qwen3_5.cache_config import (
                supports_mamba_cache_mode,
            )

            engine_kwargs.update(
                {
                    "block_size": 128,
                    "mamba_ssm_cache_dtype": "float32",
                    "prefix_match_unit": 128,
                    "compilation_config": compilation_config,
                }
            )
            if supports_mamba_cache_mode():
                engine_kwargs["mamba_cache_mode"] = "align"
            if canonical_arm == "invariant_fp8":
                additional_config = dict(engine_kwargs.get("additional_config") or {})
                additional_config["qwen35_fp8_w8a8"] = True
                engine_kwargs["additional_config"] = additional_config
            runtime_env: dict[str, str] = {
                "VLLM_BATCH_INVARIANT": "1",
                "VLLM_PLUGINS": "invariant_kernel",
            }
        elif model_profile == "gemma4":
            compilation_config = gemma4_invariant_compilation_config(
                {"cudagraph_capture_sizes": capture_sizes},
                cudagraph_mode=cudagraph_mode,
            )
            engine_kwargs["compilation_config"] = compilation_config
            runtime_env = {
                "VLLM_BATCH_INVARIANT": "1",
                "VLLM_PLUGINS": "invariant_kernel",
            }
        elif model_profile in ("qwen38", "qwen4_35b"):
            comp_fn = (
                qwen38_invariant_compilation_config
                if model_profile == "qwen38"
                else qwen4_35b_invariant_compilation_config
            )
            compilation_config = comp_fn(
                {"cudagraph_capture_sizes": capture_sizes},
                cudagraph_mode=cudagraph_mode,
            )
            engine_kwargs.update(
                {
                    "kernel_config": {"moe_backend": "triton"},
                    "compilation_config": compilation_config,
                }
            )
            if canonical_arm == "invariant_fp8":
                fp8_key = "qwen38_fp8_w8a8" if model_profile == "qwen38" else "qwen4_fp8_w8a8"
                additional_config = dict(engine_kwargs.get("additional_config") or {})
                additional_config[fp8_key] = True
                engine_kwargs["additional_config"] = additional_config
            runtime_env = {
                "VLLM_BATCH_INVARIANT": "1",
                "VLLM_USE_BREAKABLE_CUDAGRAPH": "0",
                "VLLM_PLUGINS": (
                    "invariant_kernel_qwen38,"
                    "invariant_kernel_qwen38_gdn,"
                    "invariant_kernel_qwen38_qsa,"
                    "invariant_kernel_qwen38_moe"
                ),
            }
        elif model_profile == "glm5":
            compilation_config = glm5_invariant_compilation_config(
                {"cudagraph_capture_sizes": capture_sizes},
                cudagraph_mode=cudagraph_mode,
            )
            engine_kwargs["compilation_config"] = compilation_config
            if canonical_arm == "invariant_fp8":
                additional_config = dict(engine_kwargs.get("additional_config") or {})
                additional_config["glm5_fp8_w8a8"] = True
                engine_kwargs["additional_config"] = additional_config
            runtime_env = {
                "VLLM_BATCH_INVARIANT": "1",
                "VLLM_PLUGINS": "invariant_kernel",
            }
        elif model_profile == "inkling2":
            from invariant_kernel.integrations.vllm.compilation import (
                inkling2_invariant_compilation_config,
            )

            compilation_config = inkling2_invariant_compilation_config(
                {"cudagraph_capture_sizes": capture_sizes},
                cudagraph_mode=cudagraph_mode,
            )
            engine_kwargs["compilation_config"] = compilation_config
            if canonical_arm == "invariant_fp8":
                additional_config = dict(engine_kwargs.get("additional_config") or {})
                additional_config["inkling2_fp8_w8a8"] = True
                engine_kwargs["additional_config"] = additional_config
            runtime_env = {
                "VLLM_BATCH_INVARIANT": "1",
                "VLLM_PLUGINS": "invariant_kernel",
            }
        elif model_profile == "deepseek_v41":
            compilation_config = deepseek_v41_invariant_compilation_config(
                {"cudagraph_capture_sizes": capture_sizes},
                cudagraph_mode=cudagraph_mode,
            )
            engine_kwargs["compilation_config"] = compilation_config
            if canonical_arm == "invariant_fp8":
                additional_config = dict(engine_kwargs.get("additional_config") or {})
                additional_config["deepseek_v41_fp8_w8a8"] = True
                engine_kwargs["additional_config"] = additional_config
            runtime_env = {
                "VLLM_BATCH_INVARIANT": "1",
                "VLLM_PLUGINS": "invariant_kernel",
            }
        else:
            raise ValueError(f"Unsupported model profile: {model_profile!r}")
    else:
        compilation_config = {
            "cudagraph_mode": cudagraph_mode,
            "cudagraph_capture_sizes": capture_sizes,
        }
        engine_kwargs["compilation_config"] = compilation_config
        runtime_env = {
            "VLLM_BATCH_INVARIANT": "0",
            # Qwen4-35B-A3B (`Qwen4MoeForConditionalGeneration`) needs the zero-arithmetic
            # vLLM PR #71659 architecture alias inside spawned EngineCore workers even on
            # the untouched stock arm (`VLLM_BATCH_INVARIANT=0` skips all operator patches).
            "VLLM_PLUGINS": (
                "invariant_kernel_qwen38" if model_profile == "qwen4_35b" else ""
            ),
        }

    return {
        "arm": args.arm,
        "model": model_path,
        "model_profile": model_profile,
        "engine_kwargs": engine_kwargs,
        "runtime_env": runtime_env,
        "workloads": {
            "zero_ulp_parity": {
                "enabled": bool(args.check_zero_ulp),
                "batch_size": int(args.batch_size),
                "parity_samples": min(int(args.parity_samples), int(args.batch_size)),
                "prompt_len": int(args.prompt_len),
                "gen_len": int(args.gen_len),
            },
            "steady_state": {
                "batch_size": int(args.batch_size),
                "prompt_len": int(args.prompt_len),
                "gen_len": int(args.gen_len),
                "ignore_eos": True,
                "warmup_iters": int(args.warmup_iters),
                "bench_iters": int(args.bench_iters),
            },
            "ragged_mixed": {
                "batch_size": int(args.batch_size),
                "prompt_lengths": build_ragged_prompt_lengths(
                    args.batch_size, args.prompt_len
                ),
                "gen_lengths": build_ragged_gen_lengths(args.batch_size, args.gen_len),
                "ignore_eos": True,
                "warmup_iters": int(args.warmup_iters),
                "bench_iters": int(args.bench_iters),
            },
        },
    }


def build_ragged_prompt_lengths(batch_size: int, max_prompt_len: int) -> list[int]:
    """Construct deterministic non-128-aligned (+1) ragged prompt lengths <= ``max_prompt_len``."""
    base_candidates = (
        max(1, min(max_prompt_len, max(17, max_prompt_len // 8 + 1))),
        max(1, min(max_prompt_len, max(33, max_prompt_len // 4 + 1))),
        max(1, min(max_prompt_len, max(65, max_prompt_len // 2 + 1))),
        max(1, min(max_prompt_len, max(97, (3 * max_prompt_len) // 4 + 1))),
        max_prompt_len,
    )
    return [base_candidates[idx % len(base_candidates)] for idx in range(batch_size)]


def build_ragged_gen_lengths(batch_size: int, max_gen_len: int) -> list[int]:
    """Construct staggered generation lengths so prefill and decode steps overlap."""
    fractions = (0.25, 0.5, 0.75, 1.0)
    return [
        max(1, min(max_gen_len, int(round(max_gen_len * fractions[idx % len(fractions)]))))
        for idx in range(batch_size)
    ]


def _make_synthetic_prompts(
    lengths: Sequence[int],
    *,
    seed: int,
    vocab_upper: int = 30000,
) -> list[dict[str, list[int]]]:
    """Generate distinct deterministic token-ID prompts avoiding accidental prefix-cache hits."""
    rng = random.Random(seed)
    low = 128
    high = max(low + 64, int(vocab_upper))
    return [
        {"prompt_token_ids": [rng.randint(low, high) for _ in range(length)]}
        for length in lengths
    ]


def _completion_logprob_bits(completion: Any) -> list[int]:
    """Extract IEEE-754 FP32 bit patterns for every generated token's log-probability."""
    if completion.logprobs is None:
        raise RuntimeError("vLLM completion returned logprobs=None when --check-zero-ulp was requested")
    bits: list[int] = []
    for token_id, step_logprobs in zip(completion.token_ids, completion.logprobs, strict=True):
        entry = step_logprobs[token_id]
        val = float(entry.logprob)
        bits.append(struct.unpack(">i", struct.pack(">f", val))[0])
    return bits


def _summarize_timings(
    latencies_s: Sequence[float],
    *,
    batch_size: int,
    total_prompt_tokens: int,
    total_gen_tokens: int,
) -> dict[str, Any]:
    med_s = float(statistics.median(latencies_s))
    max_s = float(max(latencies_s))
    jitter_ratio = round(max_s / med_s, 4) if med_s > 0.0 else 0.0
    return {
        "iters": len(latencies_s),
        "latencies_s": [round(t, 6) for t in latencies_s],
        "median_s": round(med_s, 6),
        "min_s": round(float(min(latencies_s)), 6),
        "max_s": round(max_s, 6),
        "jitter_ratio": jitter_ratio,
        "total_prompt_tokens": int(total_prompt_tokens),
        "total_gen_tokens": int(total_gen_tokens),
        "gen_tok_per_s": round(float(total_gen_tokens) / med_s, 3) if med_s > 0 else 0.0,
        "gen_tok_per_s_per_req": (
            round(float(total_gen_tokens) / (med_s * batch_size), 3)
            if med_s > 0 and batch_size > 0
            else 0.0
        ),
        "total_tok_per_s": (
            round(float(total_prompt_tokens + total_gen_tokens) / med_s, 3)
            if med_s > 0
            else 0.0
        ),
    }


def _clone_case_args(
    args: argparse.Namespace,
    *,
    arm: str,
    case: Mapping[str, Any],
    check_zero_ulp: bool,
) -> argparse.Namespace:
    cloned = copy.copy(args)
    cloned.arm = arm
    cloned.suite = "single"
    cloned.batch_size = int(case["batch_size"])
    cloned.prompt_len = int(case["prompt_len"])
    cloned.gen_len = int(case["gen_len"])
    cloned.max_model_len = int(case["max_model_len"])
    cloned.check_zero_ulp = bool(check_zero_ulp)
    return cloned


def _resolve_gpu_plan(args: argparse.Namespace, arms: Sequence[str]) -> dict[str, Any]:
    gpus = parse_gpus(getattr(args, "gpus", None))
    tp_size = _resolve_tp_size(args)
    if gpus is None:
        return {
            "gpus": None,
            "tp_size": tp_size,
            "execution_mode": "sequential",
            "gpu_assignments": {arm: os.environ.get("CUDA_VISIBLE_DEVICES") for arm in arms},
        }
    if len(arms) == 2 and len(gpus) >= 2 * tp_size:
        assignments = {
            arms[0]: ",".join(str(g) for g in gpus[:tp_size]),
            arms[1]: ",".join(str(g) for g in gpus[tp_size : 2 * tp_size]),
        }
        mode = "parallel"
    else:
        shared = ",".join(str(g) for g in gpus[:tp_size])
        assignments = {arm: shared for arm in arms}
        mode = "sequential"
    return {
        "gpus": gpus,
        "tp_size": tp_size,
        "execution_mode": mode,
        "gpu_assignments": assignments,
    }


def _zero_ulp_label(arm_report: Mapping[str, Any] | None) -> str:
    if not isinstance(arm_report, Mapping):
        return "-"
    parity = arm_report.get("zero_ulp_parity")
    if isinstance(parity, Mapping):
        return "PASS" if parity.get("passed") else "FAIL"
    if arm_report.get("dry_run"):
        ws = arm_report.get("workloads", {}).get("zero_ulp_parity", {})
        return "enabled" if ws.get("enabled") else "n/a"
    return "n/a"


def _extract_steady_jitter(arm_report: Mapping[str, Any] | None) -> float | None:
    if not isinstance(arm_report, Mapping):
        return None
    direct = arm_report.get("steady_jitter_ratio")
    if isinstance(direct, (int, float)) and not isinstance(direct, bool):
        return float(direct)
    st = arm_report.get("steady_state")
    if isinstance(st, Mapping):
        jr = st.get("jitter_ratio")
        if isinstance(jr, (int, float)) and not isinstance(jr, bool):
            return float(jr)
        mx, med = st.get("max_s"), st.get("median_s")
        if isinstance(mx, (int, float)) and isinstance(med, (int, float)) and float(med) > 0.0:
            return round(float(mx) / float(med), 4)
    return None


def _compute_case_comparison(
    stock_report: Mapping[str, Any] | None,
    inv_report: Mapping[str, Any] | None,
) -> dict[str, Any] | None:
    if not stock_report and not inv_report:
        return None
    s_steady = (stock_report or {}).get("steady_state") or {}
    i_steady = (inv_report or {}).get("steady_state") or {}
    s_wall = s_steady.get("median_s")
    i_wall = i_steady.get("median_s")
    s_tok = s_steady.get("gen_tok_per_s")
    i_tok = i_steady.get("gen_tok_per_s")
    overhead_pct = (
        round(((float(i_wall) / float(s_wall)) - 1.0) * 100.0, 2)
        if isinstance(s_wall, (int, float)) and isinstance(i_wall, (int, float)) and float(s_wall) > 0
        else None
    )
    return {
        "stock_wall_s": s_wall,
        "invariant_wall_s": i_wall,
        "stock_gen_tok_per_s": s_tok,
        "invariant_gen_tok_per_s": i_tok,
        "overhead_pct": overhead_pct,
        "stock_steady_jitter_ratio": _extract_steady_jitter(stock_report),
        "invariant_steady_jitter_ratio": _extract_steady_jitter(inv_report),
        "stock_engine_init_s": (stock_report or {}).get("engine_init_s"),
        "invariant_engine_init_s": (inv_report or {}).get("engine_init_s"),
        "zero_ulp_status": _zero_ulp_label(inv_report),
    }


def render_comparison_table(cases: Sequence[Mapping[str, Any]], *, arms: Sequence[str]) -> str:
    """Render a unified Markdown comparison table across suite cases and arms."""
    if len(arms) == 2 and "stock" in arms and "invariant" in arms:
        lines = [
            "| Case | Shape (B/P/G) | Stock wall_s | Inv wall_s | Stock gen tok/s | Inv gen tok/s | Overhead % | Inv Jitter (max/med) | Init (s) | 0-ULP |",
            "| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | --- |",
        ]
        for entry in cases:
            shape = f"{entry['batch_size']}/{entry['prompt_len']}/{entry['gen_len']}"
            comp = entry.get("comparison") or {}
            s_wall = comp.get("stock_wall_s")
            i_wall = comp.get("invariant_wall_s")
            s_tok = comp.get("stock_gen_tok_per_s")
            i_tok = comp.get("invariant_gen_tok_per_s")
            ov = comp.get("overhead_pct")
            jit = comp.get("invariant_steady_jitter_ratio")
            init_s = comp.get("invariant_engine_init_s")
            lines.append(
                f"| `{entry['case_id']}` | `{shape}` | "
                f"{f'{s_wall:.3f}' if isinstance(s_wall, (int, float)) else '-'} | "
                f"{f'{i_wall:.3f}' if isinstance(i_wall, (int, float)) else '-'} | "
                f"{f'{s_tok:.1f}' if isinstance(s_tok, (int, float)) else '-'} | "
                f"{f'{i_tok:.1f}' if isinstance(i_tok, (int, float)) else '-'} | "
                f"{f'{ov:+.2f}%' if isinstance(ov, (int, float)) else '-'} | "
                f"{f'{jit:.3f}x' if isinstance(jit, (int, float)) else '-'} | "
                f"{f'{init_s:.1f}' if isinstance(init_s, (int, float)) else '-'} | "
                f"{comp.get('zero_ulp_status', '-')} |"
            )
        return "\n".join(lines)

    arm_name = arms[0]
    lines = [
        f"| Case | Shape (B/P/G) | {arm_name} wall_s | {arm_name} gen tok/s | ragged wall_s | ragged gen tok/s | Jitter (max/med) | Init (s) | 0-ULP |",
        "| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | --- |",
    ]
    for entry in cases:
        shape = f"{entry['batch_size']}/{entry['prompt_len']}/{entry['gen_len']}"
        rep = (entry.get("arms") or {}).get(arm_name) or {}
        st = rep.get("steady_state") or {}
        rg = rep.get("ragged_mixed") or {}
        sw, stk = st.get("median_s"), st.get("gen_tok_per_s")
        rw, rtk = rg.get("median_s"), rg.get("gen_tok_per_s")
        jit = _extract_steady_jitter(rep)
        init_s = rep.get("engine_init_s")
        lines.append(
            f"| `{entry['case_id']}` | `{shape}` | "
            f"{f'{sw:.3f}' if isinstance(sw, (int, float)) else '-'} | "
            f"{f'{stk:.1f}' if isinstance(stk, (int, float)) else '-'} | "
            f"{f'{rw:.3f}' if isinstance(rw, (int, float)) else '-'} | "
            f"{f'{rtk:.1f}' if isinstance(rtk, (int, float)) else '-'} | "
            f"{f'{jit:.3f}x' if isinstance(jit, (int, float)) else '-'} | "
            f"{f'{init_s:.1f}' if isinstance(init_s, (int, float)) else '-'} | "
            f"{_zero_ulp_label(rep)} |"
        )
    return "\n".join(lines)


def _build_concurrency_shared_engine_config(
    args: argparse.Namespace,
    *,
    arm_label: str,
    check_zero_ulp: bool,
) -> dict[str, Any]:
    """Build ONE shared engine config covering the full concurrency sweep up to max B=512."""
    max_bs = max(CONCURRENCY_SWEEP_BATCH_SIZES)
    shared_case = {
        "batch_size": max_bs,
        "prompt_len": CONCURRENCY_SWEEP_PROMPT_LEN,
        "gen_len": CONCURRENCY_SWEEP_GEN_LEN,
        "max_model_len": CONCURRENCY_SWEEP_MAX_MODEL_LEN,
    }
    shared_args = _clone_case_args(
        args, arm=arm_label, case=shared_case, check_zero_ulp=check_zero_ulp
    )
    shared_args.suite = "concurrency"
    return build_engine_config(shared_args)


def build_benchmark_plan(args: argparse.Namespace) -> dict[str, Any]:
    """Build the validated plan across ``--arm`` and ``--suite`` on CPU."""
    validate_args(args)
    suite = getattr(args, "suite", "single")
    arms = ["stock", "invariant"] if args.arm == "both" else [args.arm]
    gpu_plan = _resolve_gpu_plan(args, arms)
    suite_cases = _suite_cases_for_args(args)

    shared_concurrency_configs: dict[str, dict[str, Any]] = {}
    if suite == "concurrency":
        for arm_label in arms:
            use_ulp = bool(args.check_zero_ulp) and (
                args.arm != "both" or arm_label == "invariant"
            )
            shared_concurrency_configs[arm_label] = _build_concurrency_shared_engine_config(
                args, arm_label=arm_label, check_zero_ulp=use_ulp
            )

    planned_cases: list[dict[str, Any]] = []
    for case in suite_cases:
        arm_plans: dict[str, Any] = {}
        for arm_label in arms:
            use_ulp = bool(args.check_zero_ulp) and (
                args.arm != "both" or arm_label == "invariant"
            )
            case_args = _clone_case_args(args, arm=arm_label, case=case, check_zero_ulp=use_ulp)
            plan = build_engine_config(case_args)
            if suite == "concurrency":
                shared_cfg = shared_concurrency_configs[arm_label]
                engine_kwargs = copy.deepcopy(shared_cfg["engine_kwargs"])
                runtime_env = dict(shared_cfg["runtime_env"])
            else:
                engine_kwargs = plan["engine_kwargs"]
                runtime_env = plan["runtime_env"]
            arm_plans[arm_label] = {
                "schema_version": SCHEMA_VERSION,
                "status": "dry_run_ok" if args.dry_run else "planned",
                "dry_run": bool(args.dry_run),
                "arm": plan["arm"],
                "model": plan["model"],
                "model_profile": plan["model_profile"],
                "engine_kwargs": engine_kwargs,
                "runtime_env": runtime_env,
                "workloads": plan["workloads"],
            }
        entry: dict[str, Any] = {
            **case,
            "arms": arm_plans,
        }
        if len(arms) == 2:
            entry["comparison"] = _compute_case_comparison(
                arm_plans.get("stock"), arm_plans.get("invariant")
            )
        planned_cases.append(entry)

    first_arm = planned_cases[0]["arms"][arms[0]]
    out_plan: dict[str, Any] = {
        "schema_version": SCHEMA_VERSION,
        "status": "dry_run_ok" if args.dry_run else "running",
        "dry_run": bool(args.dry_run),
        "arm": args.arm,
        "arms": arms,
        "suite": suite,
        "single_engine_instance": suite == "concurrency",
        "model": first_arm["model"],
        "model_profile": first_arm["model_profile"],
        "tp_size": gpu_plan["tp_size"],
        "gpus": gpu_plan["gpus"],
        "execution_mode": gpu_plan["execution_mode"],
        "gpu_assignments": gpu_plan["gpu_assignments"],
        "cases": planned_cases,
        "comparison_table_md": render_comparison_table(planned_cases, arms=arms),
    }
    return out_plan


def _run_arm_case_subprocess(
    args: argparse.Namespace,
    *,
    arm_label: str,
    case: Mapping[str, Any],
    cuda_visible_devices: str | None,
    check_zero_ulp: bool,
) -> dict[str, Any]:
    """Run one single-arm, single-case benchmark in an isolated child process."""
    with tempfile.NamedTemporaryFile(
        prefix=f"vllm_bench_{arm_label}_{case['case_id']}_",
        suffix=".json",
        delete=False,
    ) as tmp:
        out_path = Path(tmp.name)

    cmd = [
        sys.executable,
        str(Path(__file__).resolve()),
        "--model-profile",
        getattr(args, "model_profile", "auto"),
        "--arm",
        _canonical_arm(arm_label),
        "--suite",
        "single",
        "--batch-size",
        str(case["batch_size"]),
        "--prompt-len",
        str(case["prompt_len"]),
        "--gen-len",
        str(case["gen_len"]),
        "--max-model-len",
        str(case["max_model_len"]),
        "--parity-samples",
        str(args.parity_samples),
        "--gpu-memory-utilization",
        str(args.gpu_memory_utilization),
        "--max-num-batched-tokens",
        str(args.max_num_batched_tokens),
        "--warmup-iters",
        str(args.warmup_iters),
        "--bench-iters",
        str(args.bench_iters),
        "--seed",
        str(args.seed),
        "--cache-root",
        str(args.cache_root),
        "--json",
        str(out_path),
    ]
    if args.model is not None:
        cmd.extend(["--model", str(args.model)])
    if getattr(args, "tensor_parallel_size", None) is not None:
        cmd.extend(["--tensor-parallel-size", str(args.tensor_parallel_size)])
    if args.cudagraph_mode is not None:
        cmd.extend(["--cudagraph-mode", str(args.cudagraph_mode)])
    if args.max_num_seqs is not None:
        cmd.extend(["--max-num-seqs", str(args.max_num_seqs)])
    if check_zero_ulp:
        cmd.append("--check-zero-ulp")
    if getattr(args, "skip_tokenizer_init", False):
        cmd.append("--skip-tokenizer-init")

    env = dict(os.environ)
    env["PYTHONDONTWRITEBYTECODE"] = "1"
    if not env.get("VLLM_WORKER_MULTIPROC_METHOD"):
        env["VLLM_WORKER_MULTIPROC_METHOD"] = "spawn"
    if cuda_visible_devices is not None:
        env["CUDA_VISIBLE_DEVICES"] = cuda_visible_devices
    prepend_repo_pythonpath(env, ROOT, include_src=True)
    sanitize_single_node_nccl_and_alloc_env(env, nnodes=1)

    try:
        proc = subprocess.run(cmd, env=env, capture_output=True, text=True, check=False)
        if out_path.is_file() and out_path.stat().st_size > 0:
            payload = json.loads(out_path.read_text(encoding="utf-8"))
            payload["arm"] = arm_label
            if proc.returncode != 0 and payload.get("status") == "ok":
                payload["status"] = "failed"
            return payload
        json_out = getattr(args, "json_output", None)
        log_target = (
            Path(json_out).with_name(
                f"{Path(json_out).stem}.{arm_label}.{case['case_id']}.stderr.log"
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
            "arm": arm_label,
            "returncode": proc.returncode,
            "error": err_text,
        }
    finally:
        out_path.unlink(missing_ok=True)


def _run_arm_concurrency_subprocess(
    args: argparse.Namespace,
    *,
    arm_label: str,
    cuda_visible_devices: str | None,
    check_zero_ulp: bool,
) -> dict[str, Any]:
    """Run one single-arm ``--suite concurrency`` sweep in ONE child process (one booted LLM)."""
    with tempfile.NamedTemporaryFile(
        prefix=f"vllm_bench_{arm_label}_concurrency_",
        suffix=".json",
        delete=False,
    ) as tmp:
        out_path = Path(tmp.name)

    cmd = [
        sys.executable,
        str(Path(__file__).resolve()),
        "--model-profile",
        getattr(args, "model_profile", "auto"),
        "--arm",
        _canonical_arm(arm_label),
        "--suite",
        "concurrency",
        "--parity-samples",
        str(args.parity_samples),
        "--gpu-memory-utilization",
        str(args.gpu_memory_utilization),
        "--max-num-batched-tokens",
        str(args.max_num_batched_tokens),
        "--warmup-iters",
        str(args.warmup_iters),
        "--bench-iters",
        str(args.bench_iters),
        "--seed",
        str(args.seed),
        "--cache-root",
        str(args.cache_root),
        "--json",
        str(out_path),
    ]
    if args.model is not None:
        cmd.extend(["--model", str(args.model)])
    if getattr(args, "tensor_parallel_size", None) is not None:
        cmd.extend(["--tensor-parallel-size", str(args.tensor_parallel_size)])
    if args.cudagraph_mode is not None:
        cmd.extend(["--cudagraph-mode", str(args.cudagraph_mode)])
    if args.max_num_seqs is not None:
        cmd.extend(["--max-num-seqs", str(args.max_num_seqs)])
    if check_zero_ulp:
        cmd.append("--check-zero-ulp")
    if getattr(args, "skip_tokenizer_init", False):
        cmd.append("--skip-tokenizer-init")

    env = dict(os.environ)
    env["PYTHONDONTWRITEBYTECODE"] = "1"
    if not env.get("VLLM_WORKER_MULTIPROC_METHOD"):
        env["VLLM_WORKER_MULTIPROC_METHOD"] = "spawn"
    if cuda_visible_devices is not None:
        env["CUDA_VISIBLE_DEVICES"] = cuda_visible_devices
    prepend_repo_pythonpath(env, ROOT, include_src=True)
    sanitize_single_node_nccl_and_alloc_env(env, nnodes=1)

    try:
        proc = subprocess.run(cmd, env=env, capture_output=True, text=True, check=False)
        json_out = getattr(args, "json_output", None)
        log_target = (
            Path(json_out).with_name(
                f"{Path(json_out).stem}.{arm_label}.concurrency.stderr.log"
            )
            if json_out is not None and json_out != "-"
            else out_path
        )
        if out_path.is_file() and out_path.stat().st_size > 0:
            payload = json.loads(out_path.read_text(encoding="utf-8"))
            payload["returncode"] = proc.returncode
            if proc.returncode != 0 and not (
                proc.returncode == 1 and payload.get("status") == "parity_failed"
            ):
                payload["status"] = "failed"
                payload.setdefault(
                    "error",
                    extract_subprocess_error(
                        proc.stderr,
                        proc.stdout,
                        log_path=log_target,
                    ),
                )
            return payload
        err_text = extract_subprocess_error(
            proc.stderr,
            proc.stdout,
            log_path=log_target,
        )
        return {
            "schema_version": SCHEMA_VERSION,
            "status": "failed",
            "arm": arm_label,
            "returncode": proc.returncode,
            "error": err_text,
        }
    finally:
        out_path.unlink(missing_ok=True)


def _query_local_degradations() -> list[dict[str, Any]]:
    """Query recorded fast-path degradations in the current process."""
    from invariant_kernel.kernels.common import degradation as deg_mod

    query_fn = getattr(deg_mod, "get_degradations", None) or getattr(
        deg_mod, "snapshot_degradations", None
    )
    if not callable(query_fn):
        raise RuntimeError("degradation module exposes neither get_degradations nor snapshot_degradations")
    return [dict(item) for item in query_fn()]


def _merge_degradation_lists(
    *snapshots: Sequence[Mapping[str, Any]],
) -> list[dict[str, Any]]:
    """Deterministically merge degradation records by ``(category, code, bucket)``."""
    sev_rank = {"info": 0, "warning": 1, "critical": 2}
    merged: dict[tuple[str, str, str], dict[str, Any]] = {}
    for snap in snapshots:
        for item in snap:
            if not isinstance(item, Mapping):
                continue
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


class StandaloneBenchWorkerTelemetryExtension:
    """vLLM worker extension injected for safe string-named ``collective_rpc`` telemetry."""

    def invrl_collect_worker_telemetry(self) -> dict[str, Any]:
        import torch

        device = getattr(self, "device", None)
        if device is None and torch.cuda.is_available():
            device = torch.device("cuda", torch.cuda.current_device())
        peak_reserved_gib: float | None = None
        peak_allocated_gib: float | None = None
        allocator_retries: int | None = None
        cuda_ooms: int | None = None
        if device is not None and torch.cuda.is_available():
            peak_reserved_gib = float(torch.cuda.max_memory_reserved(device)) / float(1024**3)
            peak_allocated_gib = float(torch.cuda.max_memory_allocated(device)) / float(1024**3)
            mem_stats = torch.cuda.memory_stats(device)
            allocator_retries = int(mem_stats.get("num_alloc_retries", 0))
            cuda_ooms = int(mem_stats.get("num_ooms", 0))
        degradations: list[dict[str, Any]] | None
        deg_error: str | None = None
        try:
            degradations = _query_local_degradations()
        except Exception as exc:
            degradations = None
            deg_error = f"{type(exc).__name__}: {exc}"
        rank = getattr(self, "rank", None)
        return {
            "rank": int(rank) if isinstance(rank, int) and not isinstance(rank, bool) else None,
            "peak_mem_reserved_gib": peak_reserved_gib,
            "peak_mem_alloc_gib": peak_allocated_gib,
            "allocator_oom_retries": allocator_retries,
            "cuda_ooms": cuda_ooms,
            "degradations": degradations,
            "degradation_query_error": deg_error,
        }


_WORKER_TELEMETRY_EXT_QUALNAME = (
    "tools.bench_vllm_standalone.StandaloneBenchWorkerTelemetryExtension"
)


def _is_finite_nonneg_number(val: Any) -> bool:
    return (
        isinstance(val, (int, float))
        and not isinstance(val, bool)
        and math.isfinite(float(val))
        and float(val) >= 0.0
    )


def _collect_vllm_worker_telemetry(
    llm: Any,
    *,
    expected_workers: int | None = None,
) -> dict[str, Any]:
    """Collect worker-wide HBM, allocator retries, and degradations via ``collective_rpc``.

    Distinguishes measured zero / empty degradations from unavailable telemetry:
    when worker RPC is unavailable or incomplete, emits ``None`` instead of
    fabricating ``0`` or ``[]``.
    """
    driver_degs: list[dict[str, Any]] = []
    driver_deg_err: str | None = None
    try:
        driver_degs = _query_local_degradations()
    except Exception as exc:
        driver_deg_err = f"{type(exc).__name__}: {exc}"

    rpc_fn = getattr(llm, "collective_rpc", None)
    if not callable(rpc_fn):
        return {
            "peak_mem_reserved_gib": None,
            "peak_mem_alloc_gib": None,
            "allocator_oom_retries": None,
            "cuda_ooms": None,
            "degradations": driver_degs if driver_degs else None,
            "telemetry_available": False,
            "telemetry_source": "unavailable",
            "telemetry_workers_queried": 0,
            "telemetry_error": "LLM instance does not expose collective_rpc for worker telemetry",
        }

    try:
        worker_rows = rpc_fn("invrl_collect_worker_telemetry")
    except Exception as exc:
        return {
            "peak_mem_reserved_gib": None,
            "peak_mem_alloc_gib": None,
            "allocator_oom_retries": None,
            "cuda_ooms": None,
            "degradations": driver_degs if driver_degs else None,
            "telemetry_available": False,
            "telemetry_source": "unavailable",
            "telemetry_workers_queried": 0,
            "telemetry_error": f"{type(exc).__name__}: {exc}",
        }

    if not isinstance(worker_rows, Sequence) or isinstance(worker_rows, (str, bytes)) or not worker_rows:
        return {
            "peak_mem_reserved_gib": None,
            "peak_mem_alloc_gib": None,
            "allocator_oom_retries": None,
            "cuda_ooms": None,
            "degradations": driver_degs if driver_degs else None,
            "telemetry_available": False,
            "telemetry_source": "unavailable",
            "telemetry_workers_queried": 0,
            "telemetry_error": "collective_rpc returned empty worker telemetry list",
        }

    reserved_vals: list[float] = []
    alloc_vals: list[float] = []
    retry_vals: list[int] = []
    oom_vals: list[int] = []
    deg_lists: list[Sequence[Mapping[str, Any]]] = [driver_degs]
    missing_reserved = False
    missing_alloc = False
    missing_retries = False
    missing_ooms = False
    missing_degs = driver_deg_err is not None
    missing_workers = (
        expected_workers is not None
        and not isinstance(expected_workers, bool)
        and int(expected_workers) > 0
        and len(worker_rows) != int(expected_workers)
    )
    errors: list[str] = []
    if driver_deg_err is not None:
        errors.append(f"driver_degradations: {driver_deg_err}")
    if missing_workers:
        errors.append(
            f"worker telemetry count mismatch: expected {int(expected_workers)}, "
            f"got {len(worker_rows)}"
        )

    for idx, row in enumerate(worker_rows):
        if not isinstance(row, Mapping):
            missing_reserved = missing_alloc = missing_retries = missing_ooms = missing_degs = True
            errors.append(f"worker[{idx}] returned non-mapping telemetry")
            continue
        r_gib = row.get("peak_mem_reserved_gib")
        if _is_finite_nonneg_number(r_gib):
            reserved_vals.append(float(r_gib))
        else:
            missing_reserved = True
        a_gib = row.get("peak_mem_alloc_gib")
        if _is_finite_nonneg_number(a_gib):
            alloc_vals.append(float(a_gib))
        else:
            missing_alloc = True
        retries = row.get("allocator_oom_retries")
        if isinstance(retries, int) and not isinstance(retries, bool) and retries >= 0:
            retry_vals.append(int(retries))
        else:
            missing_retries = True
        ooms = row.get("cuda_ooms")
        if isinstance(ooms, int) and not isinstance(ooms, bool) and ooms >= 0:
            oom_vals.append(int(ooms))
        else:
            missing_ooms = True
        w_degs = row.get("degradations")
        if isinstance(w_degs, list):
            deg_lists.append(w_degs)
        else:
            missing_degs = True
            if row.get("degradation_query_error"):
                errors.append(f"worker[{idx}]: {row['degradation_query_error']}")

    merged_degs = _merge_degradation_lists(*deg_lists)
    peak_reserved = (
        round(max(reserved_vals), 3)
        if (reserved_vals and not missing_reserved and not missing_workers)
        else None
    )
    peak_alloc = (
        round(max(alloc_vals), 3)
        if (alloc_vals and not missing_alloc and not missing_workers)
        else None
    )
    if retry_vals and ((not missing_retries and not missing_workers) or sum(retry_vals) > 0):
        total_retries: int | None = sum(retry_vals)
        max_rank_retries: int | None = max(retry_vals)
    else:
        total_retries = None
        max_rank_retries = None
    total_ooms: int | None = (
        sum(oom_vals)
        if (oom_vals and ((not missing_ooms and not missing_workers) or sum(oom_vals) > 0))
        else None
    )
    final_degs: list[dict[str, Any]] | None = (
        merged_degs if (merged_degs or (not missing_degs and not missing_workers)) else None
    )
    available = (
        peak_reserved is not None
        and peak_alloc is not None
        and total_retries is not None
        and total_ooms is not None
        and final_degs is not None
        and not missing_reserved
        and not missing_alloc
        and not missing_retries
        and not missing_ooms
        and not missing_degs
        and not missing_workers
    )
    out: dict[str, Any] = {
        "peak_mem_reserved_gib": peak_reserved,
        "peak_mem_alloc_gib": peak_alloc,
        "allocator_oom_retries": total_retries,
        "allocator_oom_retries_max_rank": max_rank_retries,
        "cuda_ooms": total_ooms,
        "degradations": final_degs,
        "telemetry_available": available,
        "telemetry_source": "vllm_worker_collective_rpc",
        "telemetry_workers_queried": len(worker_rows),
    }
    if expected_workers is not None:
        out["telemetry_workers_expected"] = int(expected_workers)
    if errors:
        out["telemetry_error"] = "; ".join(errors)
    return out


def _aggregate_vllm_telemetry(
    reports: Sequence[Mapping[str, Any]],
    *,
    cumulative: bool = False,
) -> dict[str, Any]:
    """Aggregate worker telemetry across case/arm reports without hiding missing values as zero.

    When ``cumulative=True`` (multiple snapshots of one persistent ``LLM`` engine),
    monotonic counters like ``allocator_oom_retries`` and ``cuda_ooms`` are combined
    via ``max``. When ``cumulative=False`` (independent subprocesses), they are summed.
    """
    if not reports:
        return {
            "peak_mem_reserved_gib": None,
            "peak_mem_alloc_gib": None,
            "allocator_oom_retries": None,
            "cuda_ooms": None,
            "degradations": None,
            "telemetry_available": False,
        }
    reserved_vals: list[float] = []
    alloc_vals: list[float] = []
    retry_vals: list[int] = []
    oom_vals: list[int] = []
    deg_lists: list[Sequence[Mapping[str, Any]]] = []
    any_missing_reserved = False
    any_missing_alloc = False
    any_missing_retries = False
    any_missing_ooms = False
    any_missing_degs = False

    for rep in reports:
        if not isinstance(rep, Mapping):
            any_missing_reserved = any_missing_alloc = any_missing_retries = any_missing_ooms = any_missing_degs = True
            continue
        rv = rep.get("peak_mem_reserved_gib")
        if _is_finite_nonneg_number(rv):
            reserved_vals.append(float(rv))
        else:
            any_missing_reserved = True
        av = rep.get("peak_mem_alloc_gib")
        if _is_finite_nonneg_number(av):
            alloc_vals.append(float(av))
        else:
            any_missing_alloc = True
        rt = rep.get("allocator_oom_retries")
        if isinstance(rt, int) and not isinstance(rt, bool) and rt >= 0:
            retry_vals.append(int(rt))
        else:
            any_missing_retries = True
        om = rep.get("cuda_ooms")
        if isinstance(om, int) and not isinstance(om, bool) and om >= 0:
            oom_vals.append(int(om))
        else:
            any_missing_ooms = True
        dg = rep.get("degradations")
        if isinstance(dg, list):
            deg_lists.append(dg)
        else:
            any_missing_degs = True

    merged_degs = _merge_degradation_lists(*deg_lists)
    peak_reserved = (
        round(max(reserved_vals), 3) if (reserved_vals and not any_missing_reserved) else None
    )
    peak_alloc = round(max(alloc_vals), 3) if (alloc_vals and not any_missing_alloc) else None
    comb = max if cumulative else sum
    if retry_vals and (not any_missing_retries or max(retry_vals) > 0):
        agg_retries: int | None = int(comb(retry_vals))
    else:
        agg_retries = None
    if oom_vals and (not any_missing_ooms or max(oom_vals) > 0):
        agg_ooms: int | None = int(comb(oom_vals))
    else:
        agg_ooms = None
    agg_degs: list[dict[str, Any]] | None = (
        merged_degs if (merged_degs or not any_missing_degs) else None
    )
    return {
        "peak_mem_reserved_gib": peak_reserved,
        "peak_mem_alloc_gib": peak_alloc,
        "allocator_oom_retries": agg_retries,
        "cuda_ooms": agg_ooms,
        "degradations": agg_degs,
        "telemetry_available": (
            peak_reserved is not None
            and agg_retries is not None
            and agg_degs is not None
            and not any_missing_retries
            and not any_missing_degs
        ),
    }


def _measure_case_on_llm(
    llm: Any,
    SamplingParams: Any,
    torch_mod: Any,
    *,
    vocab_upper: int,
    batch_size: int,
    prompt_len: int,
    gen_len: int,
    warmup_iters: int,
    bench_iters: int,
    seed: int,
    check_zero_ulp: bool,
    parity_samples: int,
    ragged_prompt_lengths: Sequence[int],
    ragged_gen_lengths: Sequence[int],
    seed_offset: int = 0,
) -> dict[str, Any]:
    """Run optional 0-ULP parity, steady-state, and ragged timing on a booted ``LLM``."""
    out: dict[str, Any] = {}
    reset_cache = getattr(llm, "reset_prefix_cache", None)

    # 1. Optional B=1 vs B=N exact 0-ULP parity check.
    if check_zero_ulp:
        parity_prompts = _make_synthetic_prompts(
            [prompt_len] * batch_size,
            seed=seed + seed_offset + 1000,
            vocab_upper=vocab_upper,
        )
        parity_params = SamplingParams(
            temperature=0.0,
            top_p=1.0,
            top_k=-1,
            seed=seed,
            max_tokens=gen_len,
            min_tokens=gen_len,
            ignore_eos=True,
            logprobs=1,
        )
        batch_outs = llm.generate(parity_prompts, sampling_params=parity_params)
        n_check = min(int(parity_samples), int(batch_size))
        expected_checked_tokens = int(n_check) * int(gen_len)
        token_mismatches = 0
        logprob_bit_mismatches = 0
        checked_tokens = 0
        truncated_samples = 0
        for idx in range(n_check):
            # Flush prefix cache between B=N and B=1 so B=1 recomputes full
            # prefill rather than reusing cached KV/Mamba blocks from B=N.
            if callable(reset_cache):
                reset_cache()
            single_out = llm.generate(
                [parity_prompts[idx]], sampling_params=parity_params
            )[0].outputs[0]
            batch_out = batch_outs[idx].outputs[0]
            s_ids = list(single_out.token_ids)
            b_ids = list(batch_out.token_ids)
            s_bits = _completion_logprob_bits(single_out)
            b_bits = _completion_logprob_bits(batch_out)
            if len(s_ids) != int(gen_len) or len(b_ids) != int(gen_len):
                truncated_samples += 1
            checked_tokens += len(s_ids)
            token_mismatches += sum(
                1 for a, b in zip(s_ids, b_ids, strict=False) if a != b
            ) + abs(len(s_ids) - len(b_ids))
            logprob_bit_mismatches += sum(
                1 for a, b in zip(s_bits, b_bits, strict=False) if a != b
            ) + abs(len(s_bits) - len(b_bits))
        tokens_complete = (
            checked_tokens > 0
            and checked_tokens == expected_checked_tokens
            and truncated_samples == 0
        )
        out["zero_ulp_parity"] = {
            "passed": (
                token_mismatches == 0
                and logprob_bit_mismatches == 0
                and tokens_complete
            ),
            "batch_size": int(batch_size),
            "gen_len": int(gen_len),
            "samples_checked": n_check,
            "tokens_checked": checked_tokens,
            "expected_checked_tokens": expected_checked_tokens,
            "truncated_samples": truncated_samples,
            "token_id_mismatches": token_mismatches,
            "logprob_bit_mismatches": logprob_bit_mismatches,
        }

    # 2. Steady-state uniform B=N timing (ignore_eos=True, fresh prompts per iter).
    steady_params = SamplingParams(
        temperature=0.0,
        top_p=1.0,
        top_k=-1,
        seed=seed,
        max_tokens=gen_len,
        min_tokens=gen_len,
        ignore_eos=True,
    )
    for w_idx in range(warmup_iters):
        w_prompts = _make_synthetic_prompts(
            [prompt_len] * batch_size,
            seed=seed + seed_offset + 2000 + w_idx,
            vocab_upper=vocab_upper,
        )
        llm.generate(w_prompts, sampling_params=steady_params)
    torch_mod.cuda.synchronize()

    steady_latencies: list[float] = []
    gen_toks = 0
    for it in range(bench_iters):
        prompts = _make_synthetic_prompts(
            [prompt_len] * batch_size,
            seed=seed + seed_offset + 3000 + it,
            vocab_upper=vocab_upper,
        )
        torch_mod.cuda.synchronize()
        t0 = time.perf_counter()
        outs = llm.generate(prompts, sampling_params=steady_params)
        torch_mod.cuda.synchronize()
        steady_latencies.append(time.perf_counter() - t0)
        gen_toks = sum(len(o.outputs[0].token_ids) for o in outs)
    steady_summary = _summarize_timings(
        steady_latencies,
        batch_size=batch_size,
        total_prompt_tokens=batch_size * prompt_len,
        total_gen_tokens=gen_toks,
    )
    out["steady_state"] = steady_summary
    out["steady_iter_latencies_s"] = list(steady_summary["latencies_s"])
    out["steady_jitter_ratio"] = steady_summary["jitter_ratio"]

    # 3. Ragged mixed prefill + staggered decode timing.
    ragged_params = [
        SamplingParams(
            temperature=0.0,
            top_p=1.0,
            top_k=-1,
            seed=seed,
            max_tokens=gl,
            min_tokens=gl,
            ignore_eos=True,
        )
        for gl in ragged_gen_lengths
    ]
    for w_idx in range(warmup_iters):
        w_prompts = _make_synthetic_prompts(
            ragged_prompt_lengths,
            seed=seed + seed_offset + 4000 + w_idx,
            vocab_upper=vocab_upper,
        )
        llm.generate(w_prompts, sampling_params=ragged_params)
    torch_mod.cuda.synchronize()

    ragged_latencies: list[float] = []
    ragged_gen_toks = 0
    for it in range(bench_iters):
        prompts = _make_synthetic_prompts(
            ragged_prompt_lengths,
            seed=seed + seed_offset + 5000 + it,
            vocab_upper=vocab_upper,
        )
        torch_mod.cuda.synchronize()
        t0 = time.perf_counter()
        outs = llm.generate(prompts, sampling_params=ragged_params)
        torch_mod.cuda.synchronize()
        ragged_latencies.append(time.perf_counter() - t0)
        ragged_gen_toks = sum(len(o.outputs[0].token_ids) for o in outs)
    out["ragged_mixed"] = _summarize_timings(
        ragged_latencies,
        batch_size=batch_size,
        total_prompt_tokens=sum(ragged_prompt_lengths),
        total_gen_tokens=ragged_gen_toks,
    )
    parity_ok = out.get("zero_ulp_parity", {}).get("passed", True)
    out["status"] = "ok" if parity_ok else "parity_failed"
    return out


def _boot_llm_with_env(
    args: argparse.Namespace,
    *,
    model_profile: str,
    engine_kwargs: Mapping[str, Any],
    runtime_env: Mapping[str, str],
) -> tuple[Any, Any, Any, float, dict[str, str]]:
    """Prepare runtime env, boot ONE ``LLM(...)`` instance, and return exact ``engine_init_s``."""
    assert_package_from_repo(ROOT)
    if not os.environ.get("VLLM_WORKER_MULTIPROC_METHOD"):
        os.environ["VLLM_WORKER_MULTIPROC_METHOD"] = "spawn"

    gpus = parse_gpus(getattr(args, "gpus", None))
    if gpus is not None:
        tp_size = int(engine_kwargs["tensor_parallel_size"])
        os.environ["CUDA_VISIBLE_DEVICES"] = ",".join(str(g) for g in gpus[:tp_size])

    for key, val in runtime_env.items():
        os.environ[key] = val
    prepend_repo_pythonpath(os.environ, ROOT, include_src=True)
    sanitize_single_node_nccl_and_alloc_env(os.environ, nnodes=1)
    cache_env = _apply_nvme_compile_cache(Path(args.cache_root))

    import torch

    if not torch.cuda.is_available():
        raise RuntimeError(
            "Standalone vLLM benchmark requires a CUDA GPU (use --dry-run on CPU)"
        )

    if model_profile == "qwen4_35b":
        from invariant_kernel.integrations.vllm.qwen3_8.qwen4_moe_bridge import (
            install_vllm_qwen4_moe_bridge,
        )

        install_vllm_qwen4_moe_bridge()

    from vllm import LLM, SamplingParams

    boot_kwargs = dict(engine_kwargs)
    existing_ext = boot_kwargs.get("worker_extension_cls")
    if existing_ext is not None and existing_ext != _WORKER_TELEMETRY_EXT_QUALNAME:
        raise ValueError(
            "Standalone vLLM benchmark requires worker_extension_cls="
            f"{_WORKER_TELEMETRY_EXT_QUALNAME!r} for worker telemetry, "
            f"but engine_kwargs already specified worker_extension_cls={existing_ext!r}"
        )
    boot_kwargs["worker_extension_cls"] = _WORKER_TELEMETRY_EXT_QUALNAME
    t_init0 = time.perf_counter()
    llm = LLM(**boot_kwargs)
    torch.cuda.synchronize()
    engine_init_s = round(time.perf_counter() - t_init0, 3)
    return llm, SamplingParams, torch, engine_init_s, cache_env


def _run_single_arm_single_case(args: argparse.Namespace) -> dict[str, Any]:
    """Execute validation (``--dry-run``) or one single-arm, single-shape benchmark."""
    plan = build_engine_config(args)
    report: dict[str, Any] = {
        "schema_version": SCHEMA_VERSION,
        "status": "dry_run_ok" if args.dry_run else "running",
        "dry_run": bool(args.dry_run),
        "arm": plan["arm"],
        "model": plan["model"],
        "model_profile": plan["model_profile"],
        "engine_kwargs": plan["engine_kwargs"],
        "runtime_env": plan["runtime_env"],
        "workloads": plan["workloads"],
    }
    if args.dry_run:
        return report

    llm, SamplingParams, torch, engine_init_s, cache_env = _boot_llm_with_env(
        args,
        model_profile=plan["model_profile"],
        engine_kwargs=plan["engine_kwargs"],
        runtime_env=plan["runtime_env"],
    )
    report["compile_cache_env"] = cache_env
    report["engine_init_s"] = engine_init_s
    try:
        vocab_upper = _resolve_vocab_upper(
            llm,
            plan["model"],
            skip_tokenizer_init=bool(plan["engine_kwargs"].get("skip_tokenizer_init", False)),
        )
        measured = _measure_case_on_llm(
            llm,
            SamplingParams,
            torch,
            vocab_upper=vocab_upper,
            batch_size=int(args.batch_size),
            prompt_len=int(args.prompt_len),
            gen_len=int(args.gen_len),
            warmup_iters=int(args.warmup_iters),
            bench_iters=int(args.bench_iters),
            seed=int(args.seed),
            check_zero_ulp=bool(args.check_zero_ulp),
            parity_samples=int(args.parity_samples),
            ragged_prompt_lengths=plan["workloads"]["ragged_mixed"]["prompt_lengths"],
            ragged_gen_lengths=plan["workloads"]["ragged_mixed"]["gen_lengths"],
        )
        tp_expected = int(plan["engine_kwargs"].get("tensor_parallel_size", 1) or 1)
        telemetry = _collect_vllm_worker_telemetry(llm, expected_workers=tp_expected)
        report.update(measured)
        report.update(telemetry)
    finally:
        del llm

    return report


def _run_single_arm_concurrency_sweep(args: argparse.Namespace) -> dict[str, Any]:
    """Execute ``--suite concurrency`` across B=1..512 inside ONE booted ``LLM`` instance."""
    plan = build_benchmark_plan(args)
    if args.dry_run:
        return plan

    arm_label = plan["arms"][0]
    first_arm_cfg = plan["cases"][0]["arms"][arm_label]
    llm, SamplingParams, torch, engine_init_s, cache_env = _boot_llm_with_env(
        args,
        model_profile=first_arm_cfg["model_profile"],
        engine_kwargs=first_arm_cfg["engine_kwargs"],
        runtime_env=first_arm_cfg["runtime_env"],
    )
    plan["compile_cache_env"] = cache_env
    plan["engine_init_s"] = engine_init_s
    plan["engine_init_s_by_arm"] = {arm_label: engine_init_s}

    case_telemetries: list[dict[str, Any]] = []
    try:
        vocab_upper = _resolve_vocab_upper(
            llm,
            first_arm_cfg["model"],
            skip_tokenizer_init=bool(
                first_arm_cfg["engine_kwargs"].get("skip_tokenizer_init", False)
            ),
        )
        reset_cache = getattr(llm, "reset_prefix_cache", None)
        for case_idx, entry in enumerate(plan["cases"]):
            if callable(reset_cache):
                reset_cache()
            arm_plan = entry["arms"][arm_label]
            measured = _measure_case_on_llm(
                llm,
                SamplingParams,
                torch,
                vocab_upper=vocab_upper,
                batch_size=int(entry["batch_size"]),
                prompt_len=int(entry["prompt_len"]),
                gen_len=int(entry["gen_len"]),
                warmup_iters=int(args.warmup_iters),
                bench_iters=int(args.bench_iters),
                seed=int(args.seed),
                check_zero_ulp=bool(args.check_zero_ulp),
                parity_samples=int(args.parity_samples),
                ragged_prompt_lengths=arm_plan["workloads"]["ragged_mixed"]["prompt_lengths"],
                ragged_gen_lengths=arm_plan["workloads"]["ragged_mixed"]["gen_lengths"],
                seed_offset=case_idx * 10000,
            )
            tp_expected = int(first_arm_cfg["engine_kwargs"].get("tensor_parallel_size", 1) or 1)
            case_tel = _collect_vllm_worker_telemetry(llm, expected_workers=tp_expected)
            case_telemetries.append(case_tel)
            arm_plan["compile_cache_env"] = cache_env
            arm_plan["engine_init_s"] = engine_init_s
            arm_plan.update(measured)
            arm_plan.update(case_tel)
        tp_expected = int(first_arm_cfg["engine_kwargs"].get("tensor_parallel_size", 1) or 1)
        final_tel = _collect_vllm_worker_telemetry(llm, expected_workers=tp_expected)
        case_telemetries.append(final_tel)
    finally:
        del llm

    plan.update(_aggregate_vllm_telemetry(case_telemetries, cumulative=True))
    statuses = [entry["arms"][arm_label].get("status") for entry in plan["cases"]]
    if all(s == "ok" for s in statuses):
        plan["status"] = "ok"
    elif any(s == "parity_failed" for s in statuses) and all(
        s in ("ok", "parity_failed") for s in statuses
    ):
        plan["status"] = "parity_failed"
    else:
        plan["status"] = "failed"
    plan["comparison_table_md"] = render_comparison_table(plan["cases"], arms=plan["arms"])
    return plan


def run_benchmark(args: argparse.Namespace) -> dict[str, Any]:
    """Execute validation (``--dry-run``), single-shape, or multi-arm/suite vLLM benchmarks."""
    suite = getattr(args, "suite", "single")
    if args.arm != "both" and suite == "single":
        return _run_single_arm_single_case(args)
    if args.arm != "both" and suite == "concurrency":
        return _run_single_arm_concurrency_sweep(args)

    plan = build_benchmark_plan(args)
    if args.dry_run:
        return plan

    arms = plan["arms"]
    gpu_assignments = plan["gpu_assignments"]
    cases = plan["cases"]

    sweep_failures: list[str] = []
    arm_sweep_status: dict[str, str] = {}
    arm_sweep_returncode: dict[str, int | None] = {}
    telemetry_sources: list[Mapping[str, Any]] = []

    if suite == "concurrency":
        def _run_arm_conc(arm_label: str) -> dict[str, Any]:
            use_ulp = bool(args.check_zero_ulp) and (
                args.arm != "both" or arm_label == "invariant"
            )
            return _run_arm_concurrency_subprocess(
                args,
                arm_label=arm_label,
                cuda_visible_devices=gpu_assignments.get(arm_label),
                check_zero_ulp=use_ulp,
            )

        arm_sweeps: dict[str, dict[str, Any]] = {}
        if plan["execution_mode"] == "parallel" and len(arms) == 2:
            with ThreadPoolExecutor(max_workers=2) as pool:
                futs = {arm_label: pool.submit(_run_arm_conc, arm_label) for arm_label in arms}
                for arm_label, fut in futs.items():
                    arm_sweeps[arm_label] = fut.result()
        else:
            for arm_label in arms:
                arm_sweeps[arm_label] = _run_arm_conc(arm_label)

        engine_init_by_arm: dict[str, float | None] = {}
        planned_cids = {entry["case_id"] for entry in cases}
        for arm_label in arms:
            sweep = arm_sweeps[arm_label]
            sw_status = str(sweep.get("status") or "failed")
            sw_rc = sweep.get("returncode")
            arm_sweep_status[arm_label] = sw_status
            arm_sweep_returncode[arm_label] = sw_rc
            engine_init_by_arm[arm_label] = sweep.get("engine_init_s")
            telemetry_sources.append(sweep)

            by_cid: dict[str, dict[str, Any]] = {}
            duplicate_cids: list[str] = []
            for c_entry in sweep.get("cases") or ():
                if isinstance(c_entry, Mapping) and isinstance(c_entry.get("case_id"), str):
                    cid_key = c_entry["case_id"]
                    c_arms = c_entry.get("arms") or {}
                    c_rep = c_arms.get(_canonical_arm(arm_label)) or c_arms.get(arm_label)
                    if isinstance(c_rep, Mapping):
                        if cid_key in by_cid:
                            duplicate_cids.append(cid_key)
                        rec = dict(c_rep)
                        rec["arm"] = arm_label
                        by_cid[cid_key] = rec
            if duplicate_cids:
                sweep_failures.append(
                    f"arm={arm_label}: duplicate concurrency cases {sorted(set(duplicate_cids))}"
                )
            unexpected_cids = sorted(set(by_cid) - planned_cids)
            if unexpected_cids:
                sweep_failures.append(
                    f"arm={arm_label}: unexpected concurrency cases {unexpected_cids}"
                )
            for entry in cases:
                cid = entry["case_id"]
                if cid in by_cid:
                    entry["arms"][arm_label] = by_cid[cid]
                else:
                    # Missing cases ALWAYS fail and never inherit a partial sweep's "ok" status.
                    entry["arms"][arm_label] = {
                        "schema_version": SCHEMA_VERSION,
                        "status": "failed",
                        "arm": arm_label,
                        "error": sweep.get("error") or f"missing concurrency sweep case result for {cid}",
                    }
                    sweep_failures.append(f"arm={arm_label}: missing concurrency case {cid}")
            if sw_status == "failed" or (
                sw_rc is not None and int(sw_rc) != 0 and not (int(sw_rc) == 1 and sw_status == "parity_failed")
            ):
                sweep_failures.append(
                    f"arm={arm_label}: child concurrency sweep failed (status={sw_status!r}, rc={sw_rc!r})"
                    + (f": {sweep.get('error')}" if sweep.get("error") else "")
                )
            elif sw_status not in ("ok", "parity_failed"):
                sweep_failures.append(f"arm={arm_label}: unexpected sweep status={sw_status!r}")
        for entry in cases:
            if len(arms) == 2:
                entry["comparison"] = _compute_case_comparison(
                    entry["arms"].get("stock"), entry["arms"].get("invariant")
                )
        plan["engine_init_s_by_arm"] = engine_init_by_arm
        plan["arm_sweep_status"] = arm_sweep_status
        plan["arm_sweep_returncode"] = arm_sweep_returncode
    else:
        def _run_arm_sequence(arm_label: str) -> dict[str, dict[str, Any]]:
            out: dict[str, dict[str, Any]] = {}
            use_ulp = bool(args.check_zero_ulp) and (
                args.arm != "both" or arm_label == "invariant"
            )
            for c in cases:
                out[c["case_id"]] = _run_arm_case_subprocess(
                    args,
                    arm_label=arm_label,
                    case=c,
                    cuda_visible_devices=gpu_assignments.get(arm_label),
                    check_zero_ulp=use_ulp,
                )
            return out

        arm_results: dict[str, dict[str, dict[str, Any]]] = {}
        if plan["execution_mode"] == "parallel" and len(arms) == 2:
            with ThreadPoolExecutor(max_workers=2) as pool:
                futs = {arm_label: pool.submit(_run_arm_sequence, arm_label) for arm_label in arms}
                for arm_label, fut in futs.items():
                    arm_results[arm_label] = fut.result()
        else:
            for arm_label in arms:
                arm_results[arm_label] = _run_arm_sequence(arm_label)

        for entry in cases:
            cid = entry["case_id"]
            entry["arms"] = {arm_label: arm_results[arm_label][cid] for arm_label in arms}
            for arm_label in arms:
                telemetry_sources.append(entry["arms"][arm_label])
            if len(arms) == 2:
                entry["comparison"] = _compute_case_comparison(
                    entry["arms"].get("stock"), entry["arms"].get("invariant")
                )
        plan["engine_init_s_by_arm"] = {
            arm_label: next(
                (
                    entry["arms"][arm_label].get("engine_init_s")
                    for entry in cases
                    if entry["arms"][arm_label].get("engine_init_s") is not None
                ),
                None,
            )
            for arm_label in arms
        }

    plan.update(_aggregate_vllm_telemetry(telemetry_sources))

    statuses = [
        entry["arms"][arm_label].get("status")
        for entry in cases
        for arm_label in arms
    ]
    if sweep_failures:
        overall_status = "failed"
        plan["sweep_failures"] = sweep_failures
    elif all(s == "ok" for s in statuses) and all(
        arm_sweep_status.get(a, "ok") == "ok" for a in arms
    ):
        overall_status = "ok"
    elif (
        any(s == "parity_failed" for s in statuses)
        or any(arm_sweep_status.get(a) == "parity_failed" for a in arms)
    ) and all(s in ("ok", "parity_failed") for s in statuses):
        overall_status = "parity_failed"
    else:
        overall_status = "failed"

    plan["status"] = overall_status
    plan["comparison_table_md"] = render_comparison_table(cases, arms=arms)
    return plan


def _format_summary(report: Mapping[str, Any]) -> str:
    if "cases" in report:
        init_map = report.get("engine_init_s_by_arm")
        init_line = (
            f"  engine_init_s={init_map}"
            if isinstance(init_map, Mapping) and any(v is not None for v in init_map.values())
            else None
        )
        lines = [
            (
                f"Standalone vLLM benchmark ({report['arm']}, suite={report.get('suite', 'single')}, "
                f"profile={report.get('model_profile', 'qwen35')}) — status={report['status']}"
            ),
            (
                f"  model={report['model']}  tp={report.get('tp_size')}  "
                f"mode={report.get('execution_mode', 'sequential')}  "
                f"gpus={report.get('gpu_assignments')}"
            ),
        ]
        if init_line is not None:
            lines.append(init_line)
        lines.extend(["", str(report.get("comparison_table_md", ""))])
        return "\n".join(lines)
    lines = [
        f"Standalone vLLM benchmark ({report['arm']}, profile={report.get('model_profile', 'qwen35')}) — status={report['status']}",
        (
            f"  model={report['model']}  tp={report['engine_kwargs']['tensor_parallel_size']}  "
            f"max_model_len={report['engine_kwargs']['max_model_len']}"
        ),
        f"  cudagraph_mode={report['engine_kwargs']['compilation_config'].get('cudagraph_mode')}",
    ]
    if report.get("engine_init_s") is not None:
        lines.append(f"  engine_init_s={float(report['engine_init_s']):.3f}s")
    if report.get("dry_run"):
        ws = report["workloads"]
        lines.append(
            f"  steady_state: B={ws['steady_state']['batch_size']} "
            f"P={ws['steady_state']['prompt_len']} G={ws['steady_state']['gen_len']}"
        )
        lines.append(
            f"  zero_ulp_parity: enabled={ws['zero_ulp_parity']['enabled']} "
            f"(samples={ws['zero_ulp_parity']['parity_samples']})"
        )
        return "\n".join(lines)
    if "zero_ulp_parity" in report:
        p = report["zero_ulp_parity"]
        lines.append(
            f"  B=1 vs B={p['batch_size']} 0-ULP parity: "
            f"{'PASS' if p['passed'] else 'FAIL'} "
            f"(token_mismatches={p['token_id_mismatches']}, "
            f"logprob_bit_mismatches={p['logprob_bit_mismatches']}/{p['tokens_checked']})"
        )
    if "steady_state" in report:
        s = report["steady_state"]
        jit = s.get("jitter_ratio", report.get("steady_jitter_ratio"))
        jit_str = f" jitter={float(jit):.3f}x" if isinstance(jit, (int, float)) else ""
        lines.append(
            f"  steady_state: median={s['median_s']:.4f}s "
            f"gen_tok/s={s['gen_tok_per_s']:.1f} "
            f"per_req={s['gen_tok_per_s_per_req']:.2f} tok/s{jit_str}"
        )
    if "ragged_mixed" in report:
        r = report["ragged_mixed"]
        lines.append(
            f"  ragged_mixed: median={r['median_s']:.4f}s "
            f"gen_tok/s={r['gen_tok_per_s']:.1f} "
            f"total_tok/s={r['total_tok_per_s']:.1f}"
        )
    return "\n".join(lines)


def main(argv: Sequence[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    if not args.dry_run and not os.environ.get("VLLM_WORKER_MULTIPROC_METHOD"):
        os.environ["VLLM_WORKER_MULTIPROC_METHOD"] = "spawn"
    try:
        report = run_benchmark(args)
    except ValueError as exc:
        parser.error(str(exc))
        return 2

    if args.json_output == "-":
        print(json.dumps(report, indent=2, sort_keys=True))
    elif args.json_output is not None:
        out_path = Path(args.json_output)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        tmp_path = out_path.with_suffix(out_path.suffix + ".tmp")
        tmp_path.write_text(json.dumps(report, indent=2, sort_keys=True) + "\n", encoding="utf-8")
        tmp_path.replace(out_path)
        print(_format_summary(report))
        print(f"  json_report={out_path}")
    else:
        print(_format_summary(report))

    return 0 if report["status"] in ("ok", "dry_run_ok") else 1


if __name__ == "__main__":
    raise SystemExit(main())
