#!/usr/bin/env python3
# Copyright (c) 2026 ByteDance Ltd. and/or its affiliates
# SPDX-License-Identifier: MIT

"""Offline multi-GPU checkpoint evaluation and multi-arm comparison CLI.

Supports evaluating either Hugging Face model directories or VeRL FSDP2 actor
checkpoints (auto-detecting sharded FSDP2 checkpoints and invoking
``python -m verl.model_merger merge`` when needed) on built-in benchmarks
(``aime24``, ``aime25``, ``math500``, ``geo3k_test``) or arbitrary VeRL-format
``.parquet`` files across multiple data-parallel vLLM 0.32 shards.

Subcommands:
  - ``eval``: shard dataset across ``--gpus`` (grouping by ``--tp``), launch
    one vLLM 0.32 worker per shard (``--arm native|invariant``,
    ``--model-profile auto|qwen35|gemma4|qwen38``), grade rollouts via
    ``entry/rl/datasets/geo3k.py::compute_boxed_score``, aggregate ``avg@K``,
    exact unbiased ``pass@K``, majority-voted ``cons@K``, length statistics,
    and clip ratio, and emit a structured JSON report.
  - ``compare``: render a side-by-side Markdown comparison table across
    multiple evaluation JSON reports.
"""

from __future__ import annotations

import argparse
from collections import Counter
from collections.abc import Callable, Mapping, Sequence
from concurrent.futures import ThreadPoolExecutor
from dataclasses import asdict, dataclass
from datetime import datetime, timezone
import inspect
import io
import json
import math
import os
from pathlib import Path
import statistics
import subprocess
import sys
import tempfile
import time
from typing import Any

ROOT = Path(__file__).resolve().parents[2]
SRC_DIR = ROOT / "src"
for _entry in (str(SRC_DIR), str(ROOT)):
    if _entry not in sys.path:
        sys.path.insert(0, _entry)

from invariant_kernel.integrations.vllm.compilation import (  # noqa: E402
    gemma4_invariant_compilation_config,
    qwen35_invariant_compilation_config,
    qwen38_invariant_compilation_config,
)
from entry.rl.datasets.geo3k import compute_boxed_score  # noqa: E402
from tools._common import read_json, write_json  # noqa: E402
from tools.bench_vllm_standalone import (  # noqa: E402
    DEFAULT_CACHE_ROOT,
    DEFAULT_CUDAGRAPH_CAPTURE_SIZES,
    PROFILE_DEFAULT_CUDAGRAPH_MODE,
    PROFILE_DEFAULT_TP,
    PROFILE_ENABLE_CHUNKED_PREFILL,
    VALID_CUDAGRAPH_MODES,
    VALID_MODEL_PROFILES,
    parse_gpus,
    resolve_model_profile,
)

SCHEMA_VERSION = 1
DEFAULT_DATASETS_ROOT = Path("./data")
DEFAULT_PASS_KS: tuple[int, ...] = (1, 4, 8, 16, 32)
VALID_EVAL_ARMS: tuple[str, ...] = ("native", "invariant")
_HF_SINGLE_WEIGHT_FILES: tuple[str, ...] = ("model.safetensors", "pytorch_model.bin")
_HF_INDEX_FILES: tuple[str, ...] = (
    "model.safetensors.index.json",
    "pytorch_model.bin.index.json",
)


@dataclass(frozen=True)
class BenchmarkPreset:
    name: str
    rel_parquet: str
    multimodal: bool
    default_n_samples: int
    default_max_tokens: int
    default_enable_thinking: bool
    description: str


BENCHMARK_PRESETS: dict[str, BenchmarkPreset] = {
    "geo3k_test": BenchmarkPreset(
        name="geo3k_test",
        rel_parquet="geo3k/test.parquet",
        multimodal=True,
        default_n_samples=4,
        default_max_tokens=2048,
        default_enable_thinking=False,
        description="Geo3K multimodal geometry test split (601 rows).",
    ),
    "math500": BenchmarkPreset(
        name="math500",
        rel_parquet="math500/test.parquet",
        multimodal=False,
        default_n_samples=4,
        default_max_tokens=32768,
        default_enable_thinking=True,
        description="MATH-500 competition math test split (500 rows).",
    ),
    "aime24": BenchmarkPreset(
        name="aime24",
        rel_parquet="aime24/test.parquet",
        multimodal=False,
        default_n_samples=32,
        default_max_tokens=32768,
        default_enable_thinking=True,
        description="AIME 2024 competition math benchmark (30 rows).",
    ),
    "aime25": BenchmarkPreset(
        name="aime25",
        rel_parquet="aime25/test.parquet",
        multimodal=False,
        default_n_samples=32,
        default_max_tokens=32768,
        default_enable_thinking=True,
        description="AIME 2025 competition math benchmark (30 rows).",
    ),
}


@dataclass(frozen=True)
class CheckpointResolution:
    input_path: str
    kind: str  # "hf_model" | "verl_fsdp" | "verl_fsdp_with_hf" | "hf_model_unverified"
    resolved_model_dir: str
    actor_dir: str | None
    needs_merge: bool
    merge_command: list[str] | None


# =============================================================================
# Checkpoint Detection & VeRL FSDP2 Merging
# =============================================================================


def _is_nonempty_file(path: Path) -> bool:
    return path.is_file() and path.stat().st_size > 0


def is_complete_hf_model_dir(path: Path) -> bool:
    """Return True when ``path`` looks like a complete loadable HF checkpoint directory."""
    if not path.is_dir() or not _is_nonempty_file(path / "config.json"):
        return False
    if any(_is_nonempty_file(path / fname) for fname in _HF_SINGLE_WEIGHT_FILES):
        return True
    for index_name in _HF_INDEX_FILES:
        index_path = path / index_name
        if not _is_nonempty_file(index_path):
            continue
        try:
            payload = json.loads(index_path.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError):
            continue
        weight_map = payload.get("weight_map") if isinstance(payload, dict) else None
        if isinstance(weight_map, dict) and weight_map:
            shards = set(weight_map.values())
            if all(_is_nonempty_file(path / shard) for shard in shards):
                return True
    return any(_is_nonempty_file(p) for p in path.glob("*.safetensors"))


def is_verl_fsdp_actor_dir(path: Path) -> bool:
    """Return True when ``path`` is a VeRL FSDP/FSDP2 actor checkpoint directory."""
    if not path.is_dir():
        return False
    if (path / "fsdp_config.json").is_file():
        return True
    return any(path.glob("model_world_size_*_rank_*.pt"))


def build_verl_merge_command(
    actor_dir: Path,
    target_dir: Path,
    *,
    python_executable: str | None = None,
    use_cpu_initialization: bool = False,
) -> list[str]:
    """Build the ``python -m verl.model_merger merge`` argv list for an FSDP actor dir."""
    cmd = [
        python_executable or sys.executable,
        "-m",
        "verl.model_merger",
        "merge",
        "--backend",
        "fsdp",
        "--local_dir",
        str(actor_dir.resolve()),
        "--target_dir",
        str(target_dir.resolve()),
        "--trust-remote-code",
    ]
    if use_cpu_initialization:
        cmd.append("--use_cpu_initialization")
    return cmd


def inspect_checkpoint(
    checkpoint_path: Path | str,
    *,
    merged_dir: Path | str | None = None,
    force_merge: bool = False,
    use_cpu_initialization: bool = False,
    python_executable: str | None = None,
) -> CheckpointResolution:
    """Auto-detect whether ``checkpoint_path`` is an HF model dir or VeRL FSDP2 actor checkpoint."""
    raw_path = Path(checkpoint_path)
    resolved_input = raw_path.resolve()

    if is_complete_hf_model_dir(resolved_input):
        return CheckpointResolution(
            input_path=str(resolved_input),
            kind="hf_model",
            resolved_model_dir=str(resolved_input),
            actor_dir=None,
            needs_merge=False,
            merge_command=None,
        )

    actor_dir: Path | None = None
    if is_verl_fsdp_actor_dir(resolved_input):
        actor_dir = resolved_input
    elif (resolved_input / "actor").is_dir() and (
        is_verl_fsdp_actor_dir(resolved_input / "actor")
        or is_complete_hf_model_dir(resolved_input / "actor" / "huggingface")
    ):
        actor_dir = (resolved_input / "actor").resolve()
    elif is_complete_hf_model_dir(resolved_input / "huggingface"):
        hf_sub = (resolved_input / "huggingface").resolve()
        return CheckpointResolution(
            input_path=str(resolved_input),
            kind="verl_fsdp_with_hf",
            resolved_model_dir=str(hf_sub),
            actor_dir=str(resolved_input),
            needs_merge=False,
            merge_command=None,
        )

    if actor_dir is not None:
        hf_sub = (actor_dir / "huggingface").resolve()
        if merged_dir is None and not force_merge and is_complete_hf_model_dir(hf_sub):
            return CheckpointResolution(
                input_path=str(resolved_input),
                kind="verl_fsdp_with_hf",
                resolved_model_dir=str(hf_sub),
                actor_dir=str(actor_dir),
                needs_merge=False,
                merge_command=None,
            )
        target_dir = (
            Path(merged_dir).resolve()
            if merged_dir is not None
            else (actor_dir / "merged_hf").resolve()
        )
        already_merged = is_complete_hf_model_dir(target_dir) and not force_merge
        merge_cmd = build_verl_merge_command(
            actor_dir,
            target_dir,
            python_executable=python_executable,
            use_cpu_initialization=use_cpu_initialization,
        )
        return CheckpointResolution(
            input_path=str(resolved_input),
            kind="verl_fsdp",
            resolved_model_dir=str(target_dir),
            actor_dir=str(actor_dir),
            needs_merge=not already_merged,
            merge_command=merge_cmd,
        )

    return CheckpointResolution(
        input_path=str(resolved_input),
        kind="hf_model_unverified",
        resolved_model_dir=str(resolved_input),
        actor_dir=None,
        needs_merge=False,
        merge_command=None,
    )


_VEOMNI_MESH_DIM_ALIASES: dict[tuple[str, ...], tuple[str, ...]] = {
    ("dp_shard",): ("fsdp",),
    ("dp_replicate", "dp_shard"): ("ddp", "fsdp"),
    ("dp", "fsdp"): ("ddp", "fsdp"),
}


def normalize_fsdp_mesh_dim_names(mesh_dim_names: tuple[str, ...]) -> tuple[str, ...]:
    """Normalize VeOmni FSDP2 device-mesh dim names to VeRL ``FSDPModelMerger`` names."""
    key = tuple(mesh_dim_names)
    return _VEOMNI_MESH_DIM_ALIASES.get(key, key)


def merge_verl_fsdp_to_hf(
    actor_dir: Path | str,
    target_dir: Path | str,
    *,
    use_cpu_initialization: bool = False,
) -> None:
    """Merge VeRL / VeOmni FSDP2 actor shards into a standalone Hugging Face directory."""
    from verl.model_merger.base_model_merger import ModelMergerConfig
    from verl.model_merger.fsdp_model_merger import FSDPModelMerger

    actor_path = Path(actor_dir).resolve()
    target_path = Path(target_dir).resolve()
    hf_config_dir = actor_path / "huggingface"

    class _VeOmniAwareFSDPModelMerger(FSDPModelMerger):
        def _extract_device_mesh_info(self, state_dict, world_size):
            mesh, mesh_dim_names = super()._extract_device_mesh_info(state_dict, world_size)
            normalized = normalize_fsdp_mesh_dim_names(tuple(mesh_dim_names))
            if normalized != tuple(mesh_dim_names):
                print(
                    f"[checkpoint] Normalized VeOmni FSDP2 mesh_dim_names "
                    f"{tuple(mesh_dim_names)} -> {normalized}"
                )
            return mesh, normalized

    cfg = ModelMergerConfig(
        operation="merge",
        backend="fsdp",
        local_dir=str(actor_path),
        target_dir=str(target_path),
        hf_model_config_path=str(hf_config_dir),
        trust_remote_code=True,
        use_cpu_initialization=bool(use_cpu_initialization),
    )
    merger = _VeOmniAwareFSDPModelMerger(cfg)
    merger.merge_and_save()
    merger.cleanup()


def ensure_hf_checkpoint(
    resolution: CheckpointResolution,
    *,
    auto_merge: bool = True,
    log: Callable[[str], None] = print,
) -> Path:
    """Materialize a loadable HF checkpoint directory (invoking VeOmni-aware ``FSDPModelMerger`` if needed)."""
    target = Path(resolution.resolved_model_dir)
    if resolution.needs_merge:
        if not auto_merge:
            raise RuntimeError(
                f"VeRL FSDP checkpoint at {resolution.actor_dir} has not been merged to HF format "
                f"and --no-auto-merge was set. Run:\n  {' '.join(resolution.merge_command or ())}"
            )
        if not resolution.merge_command or not resolution.actor_dir:
            raise RuntimeError(f"Missing merge command for checkpoint {resolution.input_path}")
        target.mkdir(parents=True, exist_ok=True)
        log(
            f"[checkpoint] Merging VeRL/VeOmni FSDP actor checkpoint {resolution.actor_dir} -> {target}"
        )
        env = dict(os.environ)
        env["PYTHONDONTWRITEBYTECODE"] = "1"
        use_cpu_init = "--use_cpu_initialization" in resolution.merge_command
        python_exe = resolution.merge_command[0]
        merge_script = (
            "import sys; "
            "from tools.release.eval_checkpoint import merge_verl_fsdp_to_hf; "
            "merge_verl_fsdp_to_hf(sys.argv[1], sys.argv[2], use_cpu_initialization=(sys.argv[3] == '1'))"
        )
        proc = subprocess.run(
            [
                python_exe,
                "-c",
                merge_script,
                str(Path(resolution.actor_dir).resolve()),
                str(target.resolve()),
                "1" if use_cpu_init else "0",
            ],
            env=env,
            check=False,
        )
        if proc.returncode != 0:
            raise RuntimeError(
                f"VeOmni-aware verl.model_merger failed with exit code {proc.returncode} "
                f"for {resolution.actor_dir} -> {target}"
            )
        if not is_complete_hf_model_dir(target):
            raise RuntimeError(
                f"verl.model_merger exited 0 but {target} is not a complete HF checkpoint directory"
            )
        return target

    if not target.is_dir():
        raise FileNotFoundError(f"Checkpoint directory does not exist: {target}")
    if not is_complete_hf_model_dir(target):
        raise RuntimeError(
            f"Directory {target} is neither a complete HF checkpoint (missing config.json/weights) "
            "nor a recognized VeRL FSDP2 actor checkpoint."
        )
    return target


def resolve_checkpoint_model_profile(
    checkpoint_path: Path | str,
    requested_profile: str,
    resolution: CheckpointResolution | None = None,
) -> str:
    """Resolve model profile from explicit flag, ``config.json`` metadata, or path name."""
    if requested_profile != "auto":
        return resolve_model_profile(str(checkpoint_path), requested_profile)

    ckpt = Path(checkpoint_path)
    candidates: list[Path] = []
    if resolution is not None:
        candidates.append(Path(resolution.resolved_model_dir) / "config.json")
        if resolution.actor_dir is not None:
            candidates.append(Path(resolution.actor_dir) / "huggingface" / "config.json")
    candidates.extend(
        [
            ckpt / "config.json",
            ckpt / "huggingface" / "config.json",
            ckpt / "actor" / "huggingface" / "config.json",
        ]
    )
    for cfg_path in candidates:
        if not cfg_path.is_file():
            continue
        try:
            cfg = json.loads(cfg_path.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError):
            continue
        if not isinstance(cfg, dict):
            continue
        model_type = str(cfg.get("model_type") or "").lower()
        archs = " ".join(str(a).lower() for a in (cfg.get("architectures") or ()))
        combined = f"{model_type} {archs}"
        if "gemma4" in combined or "gemma_4" in combined:
            return "gemma4"
        if "qwen4_exp" in combined or "qwen4exp" in combined or "qwen3_8" in combined:
            return "qwen38"
        if "qwen3_5" in combined or "qwen35" in combined:
            return "qwen35"

    return resolve_model_profile(str(checkpoint_path), "auto")


# =============================================================================
# Scoring, Boxed Extraction & Statistical Estimators
# =============================================================================


def extract_boxed_answer(text: str) -> str | None:
    """Extract the content of the last closed ``\\boxed{...}`` expression, or ``None``.

    Matches ``mathruler.grader.extract_boxed_content`` brace-matching rules while
    returning ``None`` instead of the literal string ``"None"`` when no boxed
    answer is present or the boxed content is empty.
    """
    if not text:
        return None
    s = str(text)
    marker = r"\boxed{"
    start_pos = s.rfind(marker)
    if start_pos == -1:
        return None
    content = s[start_pos + len(marker) :]
    depth = 0
    end_pos = -1
    for i, ch in enumerate(content):
        if ch == "{":
            depth += 1
        elif ch == "}":
            depth -= 1
            if depth == -1:
                end_pos = i
                break
    if end_pos == -1:
        return None
    extracted = content[:end_pos].strip()
    return extracted if extracted else None


def canonicalize_boxed_answer(answer: str) -> str:
    """Canonicalize an extracted boxed answer string for majority-vote grouping."""
    stripped = str(answer).strip()
    if not stripped:
        return ""
    try:
        from mathruler.grader import normalize_answer

        normalized = normalize_answer(stripped)
        if normalized is not None and str(normalized).strip():
            return str(normalized).strip()
    except Exception:
        pass
    return " ".join(stripped.split())


def majority_vote_answer(
    extracted_answers: Sequence[str | None],
    *,
    canonicalizer: Callable[[str], str] | None = None,
) -> tuple[str | None, int]:
    """Return ``(winning_raw_answer, vote_count)`` over non-empty boxed answers.

    Ties break deterministically in first-seen order.
    """
    norm_fn = canonicalizer or canonicalize_boxed_answer
    counts: Counter[str] = Counter()
    first_raw: dict[str, str] = {}
    for raw in extracted_answers:
        if raw is None:
            continue
        cleaned = str(raw).strip()
        if not cleaned:
            continue
        key = norm_fn(cleaned)
        if not key:
            continue
        if key not in first_raw:
            first_raw[key] = cleaned
        counts[key] += 1
    if not counts:
        return None, 0
    winner_key, winner_votes = counts.most_common(1)[0]
    return first_raw[winner_key], int(winner_votes)


def unbiased_pass_at_k(n: int, c: int, k: int) -> float:
    """Exact unbiased Chen et al. (2021) combinatorial estimator ``1 - C(n-c, k) / C(n, k)``."""
    if n < 1:
        raise ValueError(f"n must be >= 1, got {n}")
    if not (0 <= c <= n):
        raise ValueError(f"c must be in [0, {n}], got {c}")
    if not (1 <= k <= n):
        raise ValueError(f"k must be in [1, {n}], got {k}")
    if n - c < k:
        return 1.0
    return 1.0 - (math.comb(n - c, k) / math.comb(n, k))


def pass_k_values(n_samples: int) -> tuple[int, ...]:
    """Return sorted evaluation ``k`` values in ``{1, 4, 8, 16, 32}`` <= ``n_samples`` (plus ``n_samples``)."""
    if n_samples < 1:
        raise ValueError(f"n_samples must be >= 1, got {n_samples}")
    ks = {k for k in DEFAULT_PASS_KS if k <= n_samples}
    ks.add(int(n_samples))
    return tuple(sorted(ks))


def percentile(values: Sequence[float | int], pct: float) -> float:
    """Linear-interpolation percentile matching ``numpy.percentile(..., method='linear')``."""
    if not (0.0 <= pct <= 100.0):
        raise ValueError(f"pct must be in [0, 100], got {pct}")
    if not values:
        return 0.0
    ordered = sorted(float(v) for v in values)
    if len(ordered) == 1:
        return ordered[0]
    rank = (pct / 100.0) * (len(ordered) - 1)
    lo = int(math.floor(rank))
    hi = int(math.ceil(rank))
    if lo == hi:
        return ordered[lo]
    weight = rank - lo
    return ordered[lo] * (1.0 - weight) + ordered[hi] * weight


def grade_response(
    *,
    data_source: str,
    response_text: str,
    ground_truth: str,
    grader: Callable[..., Mapping[str, float]] = compute_boxed_score,
) -> dict[str, Any]:
    """Score one response with ``entry/rl/datasets/geo3k.py::compute_boxed_score`` and extract boxed answer."""
    scored = grader(
        data_source=data_source,
        solution_str=str(response_text),
        ground_truth=str(ground_truth),
    )
    extracted = extract_boxed_answer(response_text)
    return {
        "acc": float(scored["acc"]),
        "format": float(scored.get("format", 1.0 if extracted is not None else 0.0)),
        "score": float(scored.get("score", scored["acc"])),
        "extracted_answer": extracted,
    }


def aggregate_benchmark_metrics(
    problem_records: Sequence[Mapping[str, Any]],
    *,
    n_samples: int,
    max_tokens: int,
    benchmark: str = "",
    grader: Callable[..., Mapping[str, float]] = compute_boxed_score,
    canonicalizer: Callable[[str], str] | None = None,
) -> dict[str, Any]:
    """Compute ``avg@K``, unbiased ``pass@K``, ``cons@K``, length stats, and ``clip_ratio``."""
    num_problems = len(problem_records)
    if num_problems == 0:
        raise ValueError(f"Cannot aggregate benchmark {benchmark!r} with 0 problem records")

    per_problem_accs: list[float] = []
    per_problem_counts: list[tuple[int, int]] = []
    cons_hits: list[float] = []
    all_lengths: list[int] = []
    all_clipped: list[bool] = []
    all_extracted: list[bool] = []
    total_correct = 0
    total_rollouts = 0

    for record in problem_records:
        samples = list(record.get("samples") or ())
        if not samples:
            raise ValueError(
                f"Problem record row_index={record.get('row_index')} has 0 samples"
            )
        n_i = len(samples)
        c_i = sum(1 for s in samples if float(s.get("acc", 0.0)) >= 0.5)
        total_correct += c_i
        total_rollouts += n_i
        per_problem_accs.append(c_i / n_i)
        per_problem_counts.append((n_i, c_i))

        extracted_list = [s.get("extracted_answer") for s in samples]
        for s in samples:
            resp_len = int(s.get("response_len", 0))
            all_lengths.append(resp_len)
            clipped_flag = s.get("clipped")
            if clipped_flag is None:
                clipped_flag = (
                    s.get("finish_reason") == "length"
                    or (max_tokens > 0 and resp_len >= max_tokens)
                )
            all_clipped.append(bool(clipped_flag))
            all_extracted.append(
                s.get("extracted_answer") is not None
                and bool(str(s.get("extracted_answer")).strip())
            )

        if "cons_correct" in record and record["cons_correct"] is not None:
            cons_hits.append(1.0 if bool(record["cons_correct"]) else 0.0)
        else:
            winner, _votes = majority_vote_answer(
                extracted_list, canonicalizer=canonicalizer
            )
            if winner is None:
                cons_hits.append(0.0)
            else:
                gt = str(record.get("ground_truth", ""))
                ds = str(record.get("data_source", benchmark))
                res = grader(
                    data_source=ds,
                    solution_str=f"\\boxed{{{winner}}}",
                    ground_truth=gt,
                )
                cons_hits.append(1.0 if float(res["acc"]) >= 0.5 else 0.0)

    avg_at_k = total_correct / total_rollouts
    avg_at_k_se = (
        statistics.stdev(per_problem_accs) / math.sqrt(num_problems)
        if num_problems > 1
        else 0.0
    )
    if all(n_i > 1 for n_i, _ in per_problem_counts):
        var_sum = sum(
            (c_i / n_i) * (1.0 - (c_i / n_i)) / (n_i - 1)
            for n_i, c_i in per_problem_counts
        )
        avg_at_k_sampling_se = math.sqrt(var_sum) / num_problems
    else:
        avg_at_k_sampling_se = 0.0

    min_n = min(n_i for n_i, _ in per_problem_counts)
    eval_ks = pass_k_values(min(int(n_samples), min_n))
    pass_at_k: dict[str, float] = {}
    for k in eval_ks:
        pass_at_k[str(k)] = (
            sum(unbiased_pass_at_k(n_i, c_i, k) for n_i, c_i in per_problem_counts)
            / num_problems
        )

    cons_at_k = sum(cons_hits) / num_problems
    mean_response_len = sum(all_lengths) / len(all_lengths)
    p95_response_len = percentile(all_lengths, 95.0)
    total_clipped = sum(1 for c in all_clipped if c)
    clip_ratio = total_clipped / len(all_clipped)
    boxed_rate = sum(1 for ok in all_extracted if ok) / len(all_extracted)

    return {
        "benchmark": benchmark,
        "num_problems": num_problems,
        "n_samples": int(n_samples),
        "total_rollouts": total_rollouts,
        "max_tokens": int(max_tokens),
        "avg_at_k": avg_at_k,
        "avg_at_k_se": avg_at_k_se,
        "avg_at_k_sampling_se": avg_at_k_sampling_se,
        "pass_at_k": pass_at_k,
        "cons_at_k": cons_at_k,
        "mean_response_len": mean_response_len,
        "p95_response_len": p95_response_len,
        "clip_ratio": clip_ratio,
        "total_clipped": total_clipped,
        "boxed_extraction_rate": boxed_rate,
    }


# =============================================================================
# Sharding & Shard Merge Helpers
# =============================================================================


def build_gpu_shards(gpus: Sequence[int], tp_size: int) -> list[list[int]]:
    """Partition ``gpus`` into disjoint tensor-parallel shards of size ``tp_size``."""
    if tp_size < 1:
        raise ValueError(f"--tp must be >= 1, got {tp_size}")
    if len(gpus) < tp_size:
        raise ValueError(
            f"--gpus ({','.join(map(str, gpus))}) provides {len(gpus)} GPU(s), "
            f"which is fewer than --tp {tp_size}"
        )
    if len(gpus) % tp_size != 0:
        raise ValueError(
            f"Number of GPUs ({len(gpus)}) must be divisible by --tp ({tp_size})"
        )
    return [list(gpus[i : i + tp_size]) for i in range(0, len(gpus), tp_size)]


def shard_indices(num_items: int, num_shards: int) -> list[list[int]]:
    """Assign ``0..num_items-1`` round-robin across ``num_shards`` for balanced lengths/difficulty."""
    if num_items < 0:
        raise ValueError(f"num_items must be >= 0, got {num_items}")
    if num_shards < 1:
        raise ValueError(f"num_shards must be >= 1, got {num_shards}")
    return [[idx for idx in range(s, num_items, num_shards)] for s in range(num_shards)]


def merge_shard_records(
    shard_payloads: Sequence[Mapping[str, Any]],
    *,
    expected_num_problems: int | None = None,
) -> list[dict[str, Any]]:
    """Merge per-shard problem records, verifying disjoint completeness and sorting by ``row_index``."""
    merged: dict[int, dict[str, Any]] = {}
    for shard_idx, payload in enumerate(shard_payloads):
        for rec in payload.get("records") or ():
            row_idx = int(rec["row_index"])
            if row_idx in merged:
                raise ValueError(
                    f"Duplicate row_index={row_idx} encountered across shards (shard {shard_idx})"
                )
            merged[row_idx] = dict(rec)

    ordered = [merged[idx] for idx in sorted(merged)]
    if expected_num_problems is not None:
        if len(ordered) != expected_num_problems:
            expected_set = set(range(expected_num_problems))
            missing = sorted(expected_set - set(merged))
            raise ValueError(
                f"Merged shard record count {len(ordered)} != expected {expected_num_problems}; "
                f"missing indices (first 10): {missing[:10]}"
            )
    return ordered


# =============================================================================
# Engine Configuration & Dataset Loading
# =============================================================================


def build_vllm_engine_plan(
    *,
    model_path: str,
    arm: str,
    model_profile: str,
    tp_size: int,
    max_model_len: int,
    max_num_seqs: int,
    max_num_batched_tokens: int,
    gpu_memory_utilization: float,
    cudagraph_mode: str | None,
    multimodal: bool,
    cache_root: Path | None = None,
) -> dict[str, Any]:
    """Build vLLM 0.32 ``LLM(...)`` kwargs and worker environment for one evaluation shard."""
    if arm not in VALID_EVAL_ARMS:
        raise ValueError(f"--arm must be one of {VALID_EVAL_ARMS}, got {arm!r}")
    if model_profile not in VALID_MODEL_PROFILES:
        raise ValueError(
            f"--model-profile must be one of {VALID_MODEL_PROFILES}, got {model_profile!r}"
        )
    if tp_size < 1:
        raise ValueError(f"--tp must be >= 1, got {tp_size}")
    if max_model_len < 1:
        raise ValueError(f"--max-model-len must be >= 1, got {max_model_len}")
    if not (0.0 < float(gpu_memory_utilization) <= 1.0):
        raise ValueError(
            f"--gpu-memory-utilization must be in (0, 1], got {gpu_memory_utilization}"
        )

    resolved_cg_mode = cudagraph_mode or PROFILE_DEFAULT_CUDAGRAPH_MODE[model_profile]
    if resolved_cg_mode not in VALID_CUDAGRAPH_MODES:
        raise ValueError(
            f"--cudagraph-mode must be one of {VALID_CUDAGRAPH_MODES}, got {resolved_cg_mode!r}"
        )
    enable_chunked_prefill = PROFILE_ENABLE_CHUNKED_PREFILL[model_profile]
    eff_batched_tokens = int(max_num_batched_tokens)
    if not enable_chunked_prefill:
        eff_batched_tokens = max(eff_batched_tokens, int(max_model_len))

    capture_sizes = sorted(set(DEFAULT_CUDAGRAPH_CAPTURE_SIZES) | ({max_num_seqs} if max_num_seqs <= 2048 else set()))

    engine_kwargs: dict[str, Any] = {
        "model": str(model_path),
        "tensor_parallel_size": int(tp_size),
        "dtype": "bfloat16",
        "trust_remote_code": True,
        "max_model_len": int(max_model_len),
        "max_num_seqs": int(max_num_seqs),
        "max_num_batched_tokens": eff_batched_tokens,
        "gpu_memory_utilization": float(gpu_memory_utilization),
        "enable_chunked_prefill": enable_chunked_prefill,
        "enable_prefix_caching": True,
    }
    if multimodal:
        engine_kwargs["mm_processor_cache_gb"] = 0
    if model_profile == "qwen38" and tp_size > 1:
        engine_kwargs["enable_expert_parallel"] = True

    runtime_env: dict[str, str] = {
        "VLLM_WORKER_MULTIPROC_METHOD": "spawn",
        "NCCL_NET": "Socket",
        "NCCL_IB_DISABLE": "1",
        "TOKENIZERS_PARALLELISM": "false",
        "HF_HUB_OFFLINE": "1",
        "TRANSFORMERS_OFFLINE": "1",
        "PYTHONDONTWRITEBYTECODE": "1",
    }

    if arm == "invariant":
        if model_profile == "qwen35":
            from invariant_kernel.integrations.vllm.qwen3_5.cache_config import (
                supports_mamba_cache_mode,
            )

            engine_kwargs.update(
                {
                    "block_size": 128,
                    "mamba_ssm_cache_dtype": "float32",
                    "prefix_match_unit": 128,
                    "compilation_config": qwen35_invariant_compilation_config(
                        {"cudagraph_capture_sizes": capture_sizes},
                        cudagraph_mode=resolved_cg_mode,
                    ),
                }
            )
            if supports_mamba_cache_mode():
                engine_kwargs["mamba_cache_mode"] = "align"
            if multimodal:
                engine_kwargs["mm_device_do_normalize"] = False
            runtime_env.update(
                {
                    "VLLM_BATCH_INVARIANT": "1",
                    "VLLM_PLUGINS": "invariant_kernel",
                }
            )
        elif model_profile == "gemma4":
            engine_kwargs["compilation_config"] = gemma4_invariant_compilation_config(
                {"cudagraph_capture_sizes": capture_sizes},
                cudagraph_mode=resolved_cg_mode,
            )
            runtime_env.update(
                {
                    "VLLM_BATCH_INVARIANT": "1",
                    "VLLM_PLUGINS": "invariant_kernel",
                }
            )
        elif model_profile == "qwen38":
            engine_kwargs.update(
                {
                    "kernel_config": {"moe_backend": "triton"},
                    "compilation_config": qwen38_invariant_compilation_config(
                        {"cudagraph_capture_sizes": capture_sizes},
                        cudagraph_mode=resolved_cg_mode,
                    ),
                }
            )
            runtime_env.update(
                {
                    "VLLM_BATCH_INVARIANT": "1",
                    "VLLM_PLUGINS": (
                        "invariant_kernel_qwen38,"
                        "invariant_kernel_qwen38_gdn,"
                        "invariant_kernel_qwen38_qsa,"
                        "invariant_kernel_qwen38_moe"
                    ),
                }
            )
    else:
        engine_kwargs["compilation_config"] = {
            "cudagraph_mode": resolved_cg_mode,
            "cudagraph_capture_sizes": capture_sizes,
        }
        runtime_env.update(
            {
                "VLLM_BATCH_INVARIANT": "0",
                "VLLM_PLUGINS": "",
            }
        )

    if cache_root is not None:
        cache_root = Path(cache_root).expanduser()
    if cache_root is not None and cache_root.is_dir():
        from tools.precompile_kernels import resolve_cache_paths

        cache_paths = resolve_cache_paths(
            aot_dir=cache_root / "cute_aot",
            cache_root=cache_root,
            environ={},
        )
        for key, val in cache_paths.env_vars.items():
            runtime_env.setdefault(key, val)

    return {
        "engine_kwargs": engine_kwargs,
        "runtime_env": runtime_env,
    }


def _parse_benchmark_list(raw_benchmarks: Sequence[str] | None) -> list[str]:
    if not raw_benchmarks:
        return []
    names: list[str] = []
    for item in raw_benchmarks:
        for tok in str(item).split(","):
            name = tok.strip()
            if not name:
                continue
            if name == "all":
                for preset_name in ("aime24", "aime25", "math500", "geo3k_test"):
                    if preset_name not in names:
                        names.append(preset_name)
                continue
            if name not in BENCHMARK_PRESETS:
                raise ValueError(
                    f"Unknown benchmark preset {name!r}; choose from "
                    f"{sorted(BENCHMARK_PRESETS)} or 'all'"
                )
            if name not in names:
                names.append(name)
    return names


def _resolve_benchmarks(args: argparse.Namespace) -> list[dict[str, Any]]:
    datasets_root = Path(args.datasets_root)
    presets = _parse_benchmark_list(args.benchmarks)
    specs: list[dict[str, Any]] = []

    for preset_name in presets:
        preset = BENCHMARK_PRESETS[preset_name]
        specs.append(
            {
                "name": preset.name,
                "dataset_path": str((datasets_root / preset.rel_parquet).resolve()),
                "multimodal": preset.multimodal,
                "default_n_samples": preset.default_n_samples,
                "default_max_tokens": preset.default_max_tokens,
                "default_enable_thinking": preset.default_enable_thinking,
            }
        )

    if args.dataset_path is not None:
        ds_path = Path(args.dataset_path).expanduser().resolve()
        default_name = (
            f"{ds_path.parent.name}_{ds_path.stem}"
            if ds_path.stem in {"test", "val", "train"} and ds_path.parent.name
            else ds_path.stem
        )
        custom_name = args.dataset_name or default_name
        is_mm = _parquet_has_images(ds_path) if ds_path.is_file() else False
        specs.append(
            {
                "name": custom_name,
                "dataset_path": str(ds_path),
                "multimodal": is_mm,
                "default_n_samples": 4,
                "default_max_tokens": 2048 if is_mm else 32768,
                "default_enable_thinking": not is_mm,
            }
        )

    if not specs:
        raise ValueError(
            "Specify at least one benchmark via --benchmarks (aime24, aime25, math500, geo3k_test, all) "
            "or a custom VeRL parquet via --dataset-path."
        )
    return specs


def _parquet_has_images(parquet_path: Path) -> bool:
    import pyarrow.parquet as pq

    schema = pq.read_schema(parquet_path)
    return "images" in schema.names


def _resolve_gpus_for_eval(raw_gpus: str | None, tp_size: int) -> list[int]:
    if raw_gpus is not None:
        parsed = parse_gpus(raw_gpus)
        assert parsed is not None
        return parsed
    env_vis = os.environ.get("CUDA_VISIBLE_DEVICES", "").strip()
    if env_vis:
        parsed = parse_gpus(env_vis)
        if parsed:
            return parsed
    return list(range(tp_size))


def build_eval_plan(args: argparse.Namespace) -> dict[str, Any]:
    """Validate CLI arguments and build a full CPU-safe evaluation plan."""
    if not str(args.checkpoint).strip():
        raise ValueError("--checkpoint must be a non-empty directory path")
    if args.arm not in VALID_EVAL_ARMS:
        raise ValueError(f"--arm must be one of {VALID_EVAL_ARMS}, got {args.arm!r}")
    if args.temperature < 0.0:
        raise ValueError(f"--temperature must be >= 0.0, got {args.temperature}")
    if not (0.0 < args.top_p <= 1.0):
        raise ValueError(f"--top-p must be in (0, 1], got {args.top_p}")
    if args.n_samples is not None and args.n_samples < 1:
        raise ValueError(f"--n-samples must be >= 1, got {args.n_samples}")
    if args.max_tokens is not None and args.max_tokens < 1:
        raise ValueError(f"--max-tokens must be >= 1, got {args.max_tokens}")
    if args.max_samples is not None and args.max_samples < 1:
        raise ValueError(f"--max-samples must be >= 1, got {args.max_samples}")
    if args.max_num_seqs < 1:
        raise ValueError(f"--max-num-seqs must be >= 1, got {args.max_num_seqs}")
    if args.max_num_batched_tokens < 1:
        raise ValueError(
            f"--max-num-batched-tokens must be >= 1, got {args.max_num_batched_tokens}"
        )

    resolution = inspect_checkpoint(
        args.checkpoint,
        merged_dir=args.merged_dir,
        force_merge=args.force_merge,
        use_cpu_initialization=args.merge_use_cpu_init,
    )
    model_profile = resolve_checkpoint_model_profile(
        args.checkpoint, args.model_profile, resolution=resolution
    )
    tp_size = int(args.tp) if args.tp is not None else PROFILE_DEFAULT_TP[model_profile]
    gpus = _resolve_gpus_for_eval(args.gpus, tp_size)
    shards = build_gpu_shards(gpus, tp_size)

    benchmark_specs = _resolve_benchmarks(args)
    cache_root = Path(args.cache_root).expanduser() if args.cache_root else None

    planned_benchmarks: dict[str, dict[str, Any]] = {}
    for spec in benchmark_specs:
        if args.n_samples is not None:
            n_samples = int(args.n_samples)
        elif float(args.temperature) == 0.0:
            n_samples = 1
        else:
            n_samples = int(spec["default_n_samples"])

        if float(args.temperature) == 0.0 and n_samples > 1:
            raise ValueError(
                f"Benchmark {spec['name']!r}: --temperature 0.0 (greedy) requires --n-samples 1, "
                f"got --n-samples {n_samples}"
            )

        max_tokens = (
            int(args.max_tokens)
            if args.max_tokens is not None
            else int(spec["default_max_tokens"])
        )
        enable_thinking = (
            bool(args.enable_thinking)
            if args.enable_thinking is not None
            else bool(spec["default_enable_thinking"])
        )
        default_prompt_headroom = 6144 if spec["multimodal"] else 4096
        max_model_len = (
            int(args.max_model_len)
            if args.max_model_len is not None
            else max_tokens + default_prompt_headroom
        )
        if max_model_len <= max_tokens:
            raise ValueError(
                f"Benchmark {spec['name']!r}: --max-model-len ({max_model_len}) "
                f"must exceed --max-tokens ({max_tokens})"
            )

        engine_plan = build_vllm_engine_plan(
            model_path=resolution.resolved_model_dir,
            arm=args.arm,
            model_profile=model_profile,
            tp_size=tp_size,
            max_model_len=max_model_len,
            max_num_seqs=int(args.max_num_seqs),
            max_num_batched_tokens=int(args.max_num_batched_tokens),
            gpu_memory_utilization=float(args.gpu_memory_utilization),
            cudagraph_mode=args.cudagraph_mode,
            multimodal=bool(spec["multimodal"]),
            cache_root=cache_root,
        )

        planned_benchmarks[spec["name"]] = {
            "benchmark": spec["name"],
            "dataset_path": spec["dataset_path"],
            "multimodal": bool(spec["multimodal"]),
            "n_samples": n_samples,
            "temperature": float(args.temperature),
            "top_p": float(args.top_p),
            "max_tokens": max_tokens,
            "max_model_len": max_model_len,
            "enable_thinking": enable_thinking,
            "seed": int(args.seed),
            "max_samples": args.max_samples,
            "engine_kwargs": engine_plan["engine_kwargs"],
            "runtime_env": engine_plan["runtime_env"],
        }

    arm_label = args.arm_label or f"{args.arm}:{Path(resolution.input_path).name}"
    return {
        "schema_version": SCHEMA_VERSION,
        "status": "dry_run_ok" if args.dry_run else "running",
        "dry_run": bool(args.dry_run),
        "arm": args.arm,
        "arm_label": arm_label,
        "model_profile": model_profile,
        "checkpoint": asdict(resolution),
        "gpus": gpus,
        "tp": tp_size,
        "num_shards": len(shards),
        "shards": shards,
        "benchmarks": planned_benchmarks,
        "created_at": datetime.now(timezone.utc).isoformat(),
    }


def load_verl_dataset_rows(
    parquet_path: Path | str,
    *,
    max_samples: int | None = None,
) -> list[dict[str, Any]]:
    """Read VeRL-format evaluation rows from ``parquet_path``."""
    import pyarrow.parquet as pq

    path = Path(parquet_path)
    if not path.is_file():
        raise FileNotFoundError(f"Evaluation dataset parquet not found: {path}")
    table = pq.read_table(path)
    for col in ("prompt", "reward_model"):
        if col not in table.column_names:
            raise RuntimeError(
                f"Evaluation parquet {path} missing required VeRL column '{col}' "
                f"(found columns: {table.column_names})"
            )
    if max_samples is not None:
        table = table.slice(0, min(int(max_samples), table.num_rows))
    rows = table.to_pylist()
    if not rows:
        raise RuntimeError(f"Evaluation parquet {path} contains 0 rows")
    return rows


def _to_multimodal_messages(
    raw_messages: list[dict[str, Any]],
    num_images: int,
) -> list[dict[str, Any]]:
    """Convert ``<image>`` string placeholders into structured multimodal chat messages."""
    converted: list[dict[str, Any]] = []
    remaining_images = int(num_images)
    for msg in raw_messages:
        role = str(msg.get("role", "user"))
        content = msg.get("content", "")
        if isinstance(content, list):
            converted.append({"role": role, "content": content})
            continue
        text = str(content)
        if "<image>" in text:
            parts = text.split("<image>")
            blocks: list[dict[str, Any]] = []
            for idx, part in enumerate(parts):
                if idx > 0:
                    blocks.append({"type": "image"})
                    remaining_images -= 1
                if part:
                    blocks.append({"type": "text", "text": part})
            converted.append({"role": role, "content": blocks})
        else:
            converted.append({"role": role, "content": text})

    if remaining_images > 0 and converted:
        # Prepend any implicit image placeholders to the first user message.
        first_user = next(
            (m for m in converted if m.get("role") == "user"), converted[0]
        )
        prefix = [{"type": "image"} for _ in range(remaining_images)]
        existing = first_user["content"]
        if isinstance(existing, list):
            first_user["content"] = prefix + existing
        else:
            first_user["content"] = prefix + [{"type": "text", "text": str(existing)}]
    return converted


def _apply_chat_template_safe(
    renderer: Any,
    messages: list[dict[str, Any]],
    *,
    enable_thinking: bool,
) -> str:
    """Render chat messages with ``enable_thinking`` when supported by the tokenizer/processor."""
    fn = renderer.apply_chat_template
    kwargs: dict[str, Any] = {
        "tokenize": False,
        "add_generation_prompt": True,
    }
    try:
        sig = inspect.signature(fn)
        accepts_var_kw = any(
            p.kind == inspect.Parameter.VAR_KEYWORD for p in sig.parameters.values()
        )
        if accepts_var_kw or "enable_thinking" in sig.parameters:
            kwargs["enable_thinking"] = enable_thinking
    except (TypeError, ValueError):
        kwargs["enable_thinking"] = enable_thinking
    try:
        return str(fn(messages, **kwargs))
    except TypeError:
        kwargs.pop("enable_thinking", None)
        return str(fn(messages, **kwargs))


def _decode_row_images(raw_images: Any) -> list[Any]:
    """Decode VeRL parquet image structs (bytes/path) into RGB ``PIL.Image`` objects."""
    from PIL import Image as PILImage

    decoded: list[Any] = []
    for item in raw_images or ():
        if isinstance(item, dict):
            raw_bytes = item.get("bytes")
            raw_path = item.get("path")
            if raw_bytes:
                with PILImage.open(io.BytesIO(bytes(raw_bytes))) as im:
                    decoded.append(im.convert("RGB"))
            elif raw_path and Path(str(raw_path)).is_file():
                with PILImage.open(str(raw_path)) as im:
                    decoded.append(im.convert("RGB"))
            else:
                raise RuntimeError(f"Unsupported image struct without bytes or readable path: {item!r}")
        elif hasattr(item, "convert"):
            decoded.append(item.convert("RGB"))
        else:
            raise TypeError(f"Unsupported image record type: {type(item).__name__}")
    return decoded


def _prepare_vllm_inputs_for_rows(
    rows: Sequence[Mapping[str, Any]],
    *,
    renderer: Any,
    enable_thinking: bool,
    multimodal: bool,
) -> list[dict[str, Any]]:
    """Build vLLM ``LLM.generate(...)`` request dicts from VeRL parquet rows."""
    requests: list[dict[str, Any]] = []
    for row in rows:
        raw_prompt = row["prompt"]
        if isinstance(raw_prompt, str):
            messages = [{"role": "user", "content": raw_prompt}]
        else:
            messages = [dict(m) for m in raw_prompt]

        raw_imgs = row.get("images") if multimodal else None
        if multimodal and raw_imgs:
            pil_images = _decode_row_images(raw_imgs)
            mm_messages = _to_multimodal_messages(messages, len(pil_images))
            rendered = _apply_chat_template_safe(
                renderer, mm_messages, enable_thinking=enable_thinking
            )
            requests.append(
                {
                    "prompt": rendered,
                    "multi_modal_data": {
                        "image": pil_images[0] if len(pil_images) == 1 else pil_images
                    },
                }
            )
        else:
            rendered = _apply_chat_template_safe(
                renderer, messages, enable_thinking=enable_thinking
            )
            requests.append({"prompt": rendered})
    return requests


# =============================================================================
# Shard Worker & Multi-GPU Execution
# =============================================================================


def _run_shard_worker(spec_path: Path) -> int:
    """Execute one vLLM 0.32 data-parallel evaluation shard inside an isolated worker process."""
    spec = read_json(spec_path)
    for key, val in (spec.get("runtime_env") or {}).items():
        os.environ[key] = str(val)

    import torch

    if not torch.cuda.is_available():
        raise RuntimeError(
            "vLLM evaluation shard worker requires an available CUDA GPU "
            f"(CUDA_VISIBLE_DEVICES={os.environ.get('CUDA_VISIBLE_DEVICES')!r})"
        )

    from vllm import LLM, SamplingParams

    dataset_path = Path(spec["dataset_path"])
    row_indices: list[int] = [int(i) for i in spec["row_indices"]]
    all_rows = load_verl_dataset_rows(dataset_path, max_samples=spec.get("max_samples"))
    shard_rows = [all_rows[i] for i in row_indices]
    multimodal = bool(spec["multimodal"])
    enable_thinking = bool(spec["enable_thinking"])
    n_samples = int(spec["n_samples"])
    temperature = float(spec["temperature"])
    top_p = float(spec["top_p"])
    max_tokens = int(spec["max_tokens"])
    base_seed = int(spec["seed"])
    benchmark_name = str(spec["benchmark"])
    save_generations = bool(spec.get("save_generations", False))

    t0 = time.perf_counter()
    llm = LLM(**spec["engine_kwargs"])
    try:
        if multimodal:
            try:
                from transformers import AutoProcessor

                renderer = AutoProcessor.from_pretrained(
                    spec["engine_kwargs"]["model"],
                    trust_remote_code=True,
                    local_files_only=True,
                )
            except Exception:
                renderer = llm.get_tokenizer()
        else:
            renderer = llm.get_tokenizer()

        vllm_inputs = _prepare_vllm_inputs_for_rows(
            shard_rows,
            renderer=renderer,
            enable_thinking=enable_thinking,
            multimodal=multimodal,
        )
        sampling_params_list = [
            SamplingParams(
                n=n_samples,
                temperature=temperature,
                top_p=top_p if temperature > 0.0 else 1.0,
                max_tokens=max_tokens,
                seed=base_seed + row_idx,
            )
            for row_idx in row_indices
        ]
        outputs = llm.generate(vllm_inputs, sampling_params=sampling_params_list)
    finally:
        del llm

    elapsed_s = time.perf_counter() - t0
    records: list[dict[str, Any]] = []
    for row_idx, row, req_out in zip(row_indices, shard_rows, outputs, strict=True):
        reward_model = row.get("reward_model") or {}
        ground_truth = str(reward_model.get("ground_truth", ""))
        data_source = str(row.get("data_source") or benchmark_name)
        sample_records: list[dict[str, Any]] = []
        for comp in req_out.outputs:
            text = str(comp.text)
            resp_len = len(comp.token_ids)
            finish_reason = getattr(comp, "finish_reason", None)
            clipped = finish_reason == "length" or resp_len >= max_tokens
            graded = grade_response(
                data_source=data_source,
                response_text=text,
                ground_truth=ground_truth,
            )
            entry: dict[str, Any] = {
                "response_len": resp_len,
                "finish_reason": finish_reason,
                "clipped": clipped,
                "acc": graded["acc"],
                "format": graded["format"],
                "score": graded["score"],
                "extracted_answer": graded["extracted_answer"],
            }
            if save_generations:
                entry["response_text"] = text
            sample_records.append(entry)

        winner, winner_votes = majority_vote_answer(
            [s["extracted_answer"] for s in sample_records]
        )
        cons_correct = False
        if winner is not None:
            cons_res = compute_boxed_score(
                data_source=data_source,
                solution_str=f"\\boxed{{{winner}}}",
                ground_truth=ground_truth,
            )
            cons_correct = float(cons_res["acc"]) >= 0.5

        records.append(
            {
                "row_index": row_idx,
                "data_source": data_source,
                "ground_truth": ground_truth,
                "cons_answer": winner,
                "cons_votes": winner_votes,
                "cons_correct": cons_correct,
                "samples": sample_records,
            }
        )

    write_json(
        spec["output_path"],
        {
            "shard_id": int(spec["shard_id"]),
            "gpus": spec["gpus"],
            "elapsed_s": round(elapsed_s, 3),
            "num_problems": len(records),
            "records": records,
        },
    )
    return 0


def _launch_shard_subprocess(
    *,
    shard_id: int,
    shard_gpus: Sequence[int],
    spec_payload: Mapping[str, Any],
    work_dir: Path,
) -> dict[str, Any]:
    spec_path = work_dir / f"shard_{shard_id}_spec.json"
    out_path = work_dir / f"shard_{shard_id}_out.json"
    payload = dict(spec_payload)
    payload["shard_id"] = shard_id
    payload["gpus"] = list(shard_gpus)
    payload["output_path"] = str(out_path)
    write_json(spec_path, payload)

    env = dict(os.environ)
    env.update({k: str(v) for k, v in (payload.get("runtime_env") or {}).items()})
    env["CUDA_VISIBLE_DEVICES"] = ",".join(str(g) for g in shard_gpus)
    pythonpath_entries = [str(SRC_DIR), str(ROOT)]
    if env.get("PYTHONPATH"):
        pythonpath_entries.append(env["PYTHONPATH"])
    env["PYTHONPATH"] = os.pathsep.join(pythonpath_entries)

    cmd = [
        sys.executable,
        str(Path(__file__).resolve()),
        "_worker",
        "--spec",
        str(spec_path),
    ]
    proc = subprocess.run(cmd, env=env, capture_output=True, text=True, check=False)
    if proc.returncode != 0 or not out_path.is_file():
        tail = (proc.stderr or proc.stdout or "no output")[-2000:]
        raise RuntimeError(
            f"Evaluation shard {shard_id} (GPUs={list(shard_gpus)}) failed "
            f"(exit={proc.returncode}):\n{tail}"
        )
    return read_json(out_path)


def run_eval(
    args: argparse.Namespace,
    *,
    log: Callable[[str], None] = print,
) -> dict[str, Any]:
    """Execute ``--dry-run`` validation or live multi-GPU offline checkpoint evaluation."""
    plan = build_eval_plan(args)
    if args.dry_run:
        return plan

    resolution = CheckpointResolution(**plan["checkpoint"])
    resolved_model_dir = ensure_hf_checkpoint(
        resolution,
        auto_merge=not args.no_auto_merge,
        log=log,
    )

    shards: list[list[int]] = plan["shards"]
    benchmark_results: dict[str, dict[str, Any]] = {}
    t_all = time.perf_counter()

    for bench_name, bench_plan in plan["benchmarks"].items():
        ds_path = Path(bench_plan["dataset_path"])
        rows = load_verl_dataset_rows(ds_path, max_samples=bench_plan.get("max_samples"))
        index_shards = shard_indices(len(rows), len(shards))
        active = [
            (sid, shard_gpus, idxs)
            for sid, (shard_gpus, idxs) in enumerate(zip(shards, index_shards, strict=True))
            if idxs
        ]
        log(
            f"[eval:{bench_name}] Evaluating {len(rows)} problem(s) x K={bench_plan['n_samples']} "
            f"across {len(active)} shard(s) (tp={plan['tp']}, arm={plan['arm']}, "
            f"profile={plan['model_profile']})"
        )

        engine_kwargs = dict(bench_plan["engine_kwargs"])
        engine_kwargs["model"] = str(resolved_model_dir)
        t_bench = time.perf_counter()

        with tempfile.TemporaryDirectory(prefix=f"eval_ckpt_{bench_name}_") as tmp_dir:
            work_dir = Path(tmp_dir)
            shard_payloads: list[dict[str, Any]] = []
            with ThreadPoolExecutor(max_workers=len(active)) as pool:
                futures = {
                    pool.submit(
                        _launch_shard_subprocess,
                        shard_id=sid,
                        shard_gpus=shard_gpus,
                        spec_payload={
                            "benchmark": bench_name,
                            "dataset_path": str(ds_path),
                            "max_samples": bench_plan.get("max_samples"),
                            "row_indices": idxs,
                            "multimodal": bench_plan["multimodal"],
                            "n_samples": bench_plan["n_samples"],
                            "temperature": bench_plan["temperature"],
                            "top_p": bench_plan["top_p"],
                            "max_tokens": bench_plan["max_tokens"],
                            "enable_thinking": bench_plan["enable_thinking"],
                            "seed": bench_plan["seed"],
                            "save_generations": bool(args.save_generations),
                            "engine_kwargs": engine_kwargs,
                            "runtime_env": bench_plan["runtime_env"],
                        },
                        work_dir=work_dir,
                    ): sid
                    for sid, shard_gpus, idxs in active
                }
                for fut in futures:
                    shard_payloads.append(fut.result())

        merged_records = merge_shard_records(
            shard_payloads, expected_num_problems=len(rows)
        )
        metrics = aggregate_benchmark_metrics(
            merged_records,
            n_samples=bench_plan["n_samples"],
            max_tokens=bench_plan["max_tokens"],
            benchmark=bench_name,
        )
        metrics["wall_s"] = round(time.perf_counter() - t_bench, 3)
        metrics["dataset_path"] = str(ds_path)
        metrics["temperature"] = bench_plan["temperature"]
        metrics["top_p"] = bench_plan["top_p"]
        metrics["enable_thinking"] = bench_plan["enable_thinking"]
        metrics["seed"] = bench_plan["seed"]
        if args.save_generations:
            metrics["records"] = merged_records
        benchmark_results[bench_name] = metrics
        log(
            f"[eval:{bench_name}] avg@{metrics['n_samples']}={metrics['avg_at_k']*100:.2f}% "
            f"(±{metrics['avg_at_k_se']*100:.2f}%), cons@{metrics['n_samples']}={metrics['cons_at_k']*100:.2f}%, "
            f"mean_len={metrics['mean_response_len']:.1f}, clip={metrics['clip_ratio']*100:.2f}% "
            f"({metrics['wall_s']:.1f}s)"
        )

    report: dict[str, Any] = {
        "schema_version": SCHEMA_VERSION,
        "status": "ok",
        "dry_run": False,
        "arm": plan["arm"],
        "arm_label": plan["arm_label"],
        "model_profile": plan["model_profile"],
        "checkpoint": {
            **plan["checkpoint"],
            "resolved_model_dir": str(resolved_model_dir),
            "needs_merge": False,
        },
        "gpus": plan["gpus"],
        "tp": plan["tp"],
        "num_shards": plan["num_shards"],
        "total_wall_s": round(time.perf_counter() - t_all, 3),
        "benchmarks": benchmark_results,
        "created_at": datetime.now(timezone.utc).isoformat(),
    }
    report["summary_table_md"] = render_comparison_markdown(
        [report], arm_names=[report["arm_label"]]
    )
    return report


# =============================================================================
# Multi-Arm Comparison Markdown Rendering
# =============================================================================


def _format_pct(value: Any) -> str:
    if not isinstance(value, (int, float)):
        return "-"
    return f"{float(value) * 100.0:.2f}%"


def _resolve_arm_labels(
    reports: Sequence[Mapping[str, Any]],
    *,
    report_paths: Sequence[Path | str] | None = None,
    arm_names: Sequence[str] | None = None,
) -> list[str]:
    if arm_names is not None:
        if len(arm_names) != len(reports):
            raise ValueError(
                f"--arm-names count ({len(arm_names)}) must match --reports count ({len(reports)})"
            )
        return [str(name) for name in arm_names]

    raw_labels: list[str] = []
    for idx, rep in enumerate(reports):
        label = rep.get("arm_label") or rep.get("label") or rep.get("arm")
        if not label and report_paths is not None:
            label = Path(report_paths[idx]).stem
        raw_labels.append(str(label or f"arm_{idx + 1}"))

    counts = Counter(raw_labels)
    resolved: list[str] = []
    seen: Counter[str] = Counter()
    for idx, label in enumerate(raw_labels):
        if counts[label] > 1:
            if report_paths is not None:
                resolved.append(f"{label} ({Path(report_paths[idx]).stem})")
            else:
                seen[label] += 1
                resolved.append(f"{label}#{seen[label]}")
        else:
            resolved.append(label)
    return resolved


def render_comparison_markdown(
    reports: Sequence[Mapping[str, Any]],
    *,
    report_paths: Sequence[Path | str] | None = None,
    arm_names: Sequence[str] | None = None,
    show_pass_curve: bool = False,
) -> str:
    """Render a side-by-side Markdown comparison table across one or more evaluation reports."""
    if not reports:
        raise ValueError("render_comparison_markdown requires at least one report")

    labels = _resolve_arm_labels(
        reports, report_paths=report_paths, arm_names=arm_names
    )

    benchmark_order: list[str] = []
    for rep in reports:
        for bname in (rep.get("benchmarks") or {}).keys():
            if bname not in benchmark_order:
                benchmark_order.append(str(bname))

    lines = [
        "| Arm | Benchmark | avg@K | cons@K | pass@K | mean_len | clip_ratio |",
        "| --- | --- | ---: | ---: | ---: | ---: | ---: |",
    ]

    for bname in benchmark_order:
        for label, rep in zip(labels, reports, strict=True):
            bmap = rep.get("benchmarks") or {}
            metrics = bmap.get(bname)
            if not isinstance(metrics, Mapping):
                lines.append(f"| `{label}` | `{bname}` | - | - | - | - | - |")
                continue

            k_val = int(metrics.get("n_samples", 1))
            avg = metrics.get("avg_at_k")
            se = metrics.get("avg_at_k_se")
            if isinstance(avg, (int, float)):
                avg_str = (
                    f"{float(avg) * 100.0:.2f}% ± {float(se) * 100.0:.2f}%"
                    if isinstance(se, (int, float))
                    else f"{float(avg) * 100.0:.2f}%"
                )
            else:
                avg_str = "-"

            cons_str = _format_pct(metrics.get("cons_at_k"))

            pass_map = metrics.get("pass_at_k") or {}
            if isinstance(pass_map, Mapping) and pass_map:
                numeric_ks = sorted(int(k) for k in pass_map)
                top_k = k_val if str(k_val) in pass_map else numeric_ks[-1]
                pass_val = pass_map.get(str(top_k))
                pass_str = (
                    f"{float(pass_val) * 100.0:.2f}% (k={top_k})"
                    if isinstance(pass_val, (int, float))
                    else "-"
                )
            else:
                pass_str = "-"

            mean_len = metrics.get("mean_response_len")
            mean_len_str = f"{float(mean_len):.1f}" if isinstance(mean_len, (int, float)) else "-"
            clip_str = _format_pct(metrics.get("clip_ratio"))

            lines.append(
                f"| `{label}` | `{bname}` (K={k_val}) | {avg_str} | {cons_str} | "
                f"{pass_str} | {mean_len_str} | {clip_str} |"
            )

    if show_pass_curve:
        all_ks = sorted(
            {
                int(k)
                for rep in reports
                for metrics in (rep.get("benchmarks") or {}).values()
                if isinstance(metrics, Mapping)
                for k in (metrics.get("pass_at_k") or {})
            }
        )
        if all_ks:
            lines.append("")
            k_headers = " | ".join(f"pass@{k}" for k in all_ks)
            k_align = " | ".join("---:" for _ in all_ks)
            lines.append(f"| Arm | Benchmark | {k_headers} |")
            lines.append(f"| --- | --- | {k_align} |")
            for bname in benchmark_order:
                for label, rep in zip(labels, reports, strict=True):
                    metrics = (rep.get("benchmarks") or {}).get(bname) or {}
                    pass_map = metrics.get("pass_at_k") or {}
                    vals = " | ".join(_format_pct(pass_map.get(str(k))) for k in all_ks)
                    lines.append(f"| `{label}` | `{bname}` | {vals} |")

    return "\n".join(lines)


def compare_reports(
    report_paths: Sequence[Path | str],
    *,
    arm_names: Sequence[str] | None = None,
    show_pass_curve: bool = False,
) -> tuple[str, dict[str, Any]]:
    """Load multiple evaluation JSON reports and produce Markdown + structured summary."""
    paths = [Path(p) for p in report_paths]
    reports = [read_json(p) for p in paths]
    labels = _resolve_arm_labels(reports, report_paths=paths, arm_names=arm_names)
    markdown = render_comparison_markdown(
        reports,
        report_paths=paths,
        arm_names=labels,
        show_pass_curve=show_pass_curve,
    )
    payload = {
        "schema_version": SCHEMA_VERSION,
        "arms": labels,
        "report_paths": [str(p.resolve()) for p in paths],
        "comparison_table_md": markdown,
    }
    return markdown, payload


# =============================================================================
# CLI Definition
# =============================================================================


def _add_eval_arguments(p_eval: argparse.ArgumentParser) -> None:
    """Attach offline evaluation arguments to the ``eval`` subparser."""
    p_eval.add_argument(
        "--checkpoint",
        "--model",
        dest="checkpoint",
        type=str,
        required=True,
        help="Path to an HF model directory or VeRL FSDP2 actor checkpoint (or global_step_N dir).",
    )
    p_eval.add_argument(
        "--benchmarks",
        "--benchmark",
        dest="benchmarks",
        nargs="+",
        default=None,
        help=(
            "One or more built-in benchmark presets "
            f"({', '.join(sorted(BENCHMARK_PRESETS))}, or 'all'; comma- or space-separated)."
        ),
    )
    p_eval.add_argument(
        "--dataset-path",
        type=Path,
        default=None,
        help="Arbitrary VeRL-format .parquet evaluation dataset path.",
    )
    p_eval.add_argument(
        "--dataset-name",
        type=str,
        default=None,
        help="Optional label for --dataset-path in reports (defaults to parquet stem).",
    )
    p_eval.add_argument(
        "--datasets-root",
        type=Path,
        default=DEFAULT_DATASETS_ROOT,
        help=f"Root directory for built-in dataset presets (default: {DEFAULT_DATASETS_ROOT}).",
    )
    p_eval.add_argument(
        "--arm",
        type=str,
        choices=VALID_EVAL_ARMS,
        default="invariant",
        help="vLLM rollout arm: native (stock vLLM) or invariant (batch-invariant plugin).",
    )
    p_eval.add_argument(
        "--arm-label",
        type=str,
        default=None,
        help="Optional human-readable arm label stored in the JSON report for `compare`.",
    )
    p_eval.add_argument(
        "--model-profile",
        type=str,
        choices=("auto", *VALID_MODEL_PROFILES),
        default="auto",
        help="Model profile (default: auto-detect from config.json or checkpoint path).",
    )
    p_eval.add_argument(
        "--gpus",
        type=str,
        default=None,
        help="Comma-separated GPU indices for data-parallel sharding (e.g. '0,1,2,3,4,5,6,7').",
    )
    p_eval.add_argument(
        "--tp",
        "--tensor-parallel-size",
        dest="tp",
        type=int,
        default=None,
        help="vLLM tensor_parallel_size per shard (default: 1 for qwen35/gemma4, 4 for qwen38).",
    )
    p_eval.add_argument(
        "--n-samples",
        type=int,
        default=None,
        help="Rollouts per problem K (default: 32 for aime24/aime25, 4 for math500/geo3k_test; 1 if temperature=0).",
    )
    p_eval.add_argument(
        "--temperature",
        type=float,
        default=1.0,
        help="Sampling temperature (default: 1.0; use 0.0 for greedy decoding).",
    )
    p_eval.add_argument(
        "--top-p",
        type=float,
        default=0.95,
        help="Nucleus sampling top_p (default: 0.95).",
    )
    p_eval.add_argument(
        "--max-tokens",
        type=int,
        default=None,
        help="Maximum generated tokens per rollout (default: 32768 for math thinking, 2048 for geo3k_test).",
    )
    p_eval.add_argument(
        "--max-model-len",
        type=int,
        default=None,
        help="Optional vLLM max_model_len override (default: max_tokens + prompt headroom).",
    )
    p_eval.add_argument(
        "--enable-thinking",
        action=argparse.BooleanOptionalAction,
        default=None,
        help="Enable/disable chat-template thinking mode (default: true for math presets, false for geo3k_test).",
    )
    p_eval.add_argument(
        "--seed",
        type=int,
        default=42,
        help="Base deterministic sampling seed (default: 42; prompt i uses seed + i).",
    )
    p_eval.add_argument(
        "--max-samples",
        type=int,
        default=None,
        help="Optional cap on the number of dataset problems evaluated (for quick smoke runs).",
    )
    p_eval.add_argument(
        "--gpu-memory-utilization",
        type=float,
        default=0.85,
        help="vLLM gpu_memory_utilization per shard (default: 0.85).",
    )
    p_eval.add_argument(
        "--max-num-seqs",
        type=int,
        default=64,
        help="vLLM max_num_seqs per shard (default: 64).",
    )
    p_eval.add_argument(
        "--max-num-batched-tokens",
        type=int,
        default=16384,
        help="vLLM max_num_batched_tokens per shard (default: 16384).",
    )
    p_eval.add_argument(
        "--cudagraph-mode",
        type=str,
        choices=VALID_CUDAGRAPH_MODES,
        default=None,
        help="Optional CUDA Graph capture mode override.",
    )
    p_eval.add_argument(
        "--merged-dir",
        type=Path,
        default=None,
        help="Target directory for merged HF weights when --checkpoint is a VeRL FSDP2 checkpoint.",
    )
    p_eval.add_argument(
        "--no-auto-merge",
        action="store_true",
        help="Fail instead of automatically running `python -m verl.model_merger merge` on FSDP2 checkpoints.",
    )
    p_eval.add_argument(
        "--force-merge",
        action="store_true",
        help="Re-run `verl.model_merger merge` even if --merged-dir already contains HF weights.",
    )
    p_eval.add_argument(
        "--merge-use-cpu-init",
        action="store_true",
        help="Pass --use_cpu_initialization to `verl.model_merger merge`.",
    )
    p_eval.add_argument(
        "--cache-root",
        type=str,
        default=DEFAULT_CACHE_ROOT,
        help=f"Persistent NVMe compile-cache root if present (default: {DEFAULT_CACHE_ROOT}).",
    )
    p_eval.add_argument(
        "--save-generations",
        action="store_true",
        help="Include full per-sample generated text and per-problem records in the JSON output.",
    )
    p_eval.add_argument(
        "--dry-run",
        action="store_true",
        help="Validate configuration, checkpoint detection, and shard/engine plan on CPU with zero GPU use.",
    )
    p_eval.add_argument(
        "--output",
        type=Path,
        default=None,
        help="Output JSON report path (writes atomically when provided).",
    )


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="eval_checkpoint.py",
        description=(
            "Offline multi-GPU checkpoint evaluation and multi-arm comparison CLI."
        ),
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog=(
            "Examples:\n"
            "  python tools/release/eval_checkpoint.py eval \\\n"
            "      --checkpoint ./outputs/exp/global_step_200/actor \\\n"
            "      --benchmarks aime24 aime25 math500 --arm invariant \\\n"
            "      --gpus 0,1,2,3,4,5,6,7 --tp 1 --output /tmp/inv_step200.json\n"
            "  python tools/release/eval_checkpoint.py compare \\\n"
            "      --reports /tmp/native.json /tmp/invariant.json\n"
        ),
    )
    subparsers = parser.add_subparsers(dest="command", required=True)

    # eval
    p_eval = subparsers.add_parser(
        "eval",
        help="Evaluate an HF or VeRL FSDP2 checkpoint across one or more benchmarks.",
    )
    _add_eval_arguments(p_eval)

    # compare
    p_cmp = subparsers.add_parser(
        "compare",
        help="Render a side-by-side Markdown comparison table across evaluation JSON reports.",
    )
    p_cmp.add_argument(
        "--reports",
        nargs="+",
        type=Path,
        required=True,
        help="Two or more (or one) evaluation JSON report paths.",
    )
    p_cmp.add_argument(
        "--arm-names",
        nargs="+",
        default=None,
        help="Optional explicit arm display names matching --reports order.",
    )
    p_cmp.add_argument(
        "--show-pass-curve",
        action="store_true",
        help="Append a secondary multi-k pass@k breakdown table.",
    )
    p_cmp.add_argument(
        "--output",
        type=Path,
        default=None,
        help="Optional Markdown file path to save the rendered comparison table.",
    )
    p_cmp.add_argument(
        "--json-output",
        type=Path,
        default=None,
        help="Optional JSON file path to save the structured comparison summary.",
    )

    # internal shard worker (hidden from top-level usage clutter)
    p_worker = subparsers.add_parser("_worker", help=argparse.SUPPRESS)
    p_worker.add_argument("--spec", type=Path, required=True)

    return parser


def main(argv: Sequence[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)

    if args.command == "_worker":
        return _run_shard_worker(args.spec)

    if args.command == "eval":
        try:
            report = run_eval(args)
        except ValueError as exc:
            parser.error(str(exc))
            return 2

        if args.output is not None:
            write_json(args.output, report)

        if args.dry_run:
            print(json.dumps(report, indent=2, sort_keys=True))
        else:
            print(report.get("summary_table_md", ""))
            if args.output is not None:
                print(f"\nReport saved to: {args.output}")
        return 0

    if args.command == "compare":
        try:
            markdown, payload = compare_reports(
                args.reports,
                arm_names=args.arm_names,
                show_pass_curve=args.show_pass_curve,
            )
        except ValueError as exc:
            parser.error(str(exc))
            return 2

        print(markdown)
        if args.output is not None:
            out_path = Path(args.output)
            out_path.parent.mkdir(parents=True, exist_ok=True)
            tmp = out_path.with_suffix(out_path.suffix + f".tmp.{os.getpid()}")
            tmp.write_text(markdown + "\n", encoding="utf-8")
            os.replace(tmp, out_path)
        if args.json_output is not None:
            write_json(args.json_output, payload)
        return 0

    parser.error(f"Unknown command: {args.command}")
    return 2


if __name__ == "__main__":
    raise SystemExit(main())
