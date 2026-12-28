#!/usr/bin/env python3
# Copyright (c) 2026 ByteDance Ltd. and/or its affiliates
# SPDX-License-Identifier: MIT

"""Automated 4-wave pre-release qualification orchestrator across all 7 models.

Builds a deterministic, portable 4-wave SM100 release qualification plan covering
every registered model (Gemma 4, Qwen3.5, Qwen3.8, Qwen4-35B-A3B, GLM-5.3,
Inkling-2-Small, DeepSeek-V4.1-Flash):

- Wave 1: Layer 1 GPU pytest + 7/7 tiny-model E2E lifecycle + 7-model kernel
  benchmarks (`--tier fast` + `--canary-plus1`; never `--tier full`).
- Wave 2: Standalone vLLM `0-ULP` qualification (`--check-zero-ulp`, `--arm both`
  on BF16/hybrid 8-GPU models and `--arm invariant_fp8` on FP8-native giant models,
  aligned to canonical `docs/benchmarks/history/<model>.jsonl` suites).
- Wave 3: 8-GPU models (`gemma4`, `qwen35`, `qwen38`, `qwen4_35b`) standalone
  VeOmni SFT (20 steps) + VeRL RL (20 steps), suitable for multi-node fan-out.
- Wave 4: 32-GPU giant models (`glm5`, `inkling2`, `deepseek_v41`) standalone
  VeOmni SFT (20 steps, `--fsdp-cpu-offload`) + VeRL RL (10 steps).

Explicitly scans `--models-root` (default `./models`) and marks any absent
checkpoint `MISSING_CHECKPOINT` (never silently skips). Supports `--dry-run`,
`--json`, `--markdown`, offline multi-node `--scorecard-dir` aggregation,
automatic append-only history comparison against
`docs/benchmarks/history/<model>.jsonl` (`--history-dir`, `--compare-mode`,
`--compare-date`, `--compare-version`, `--compare-commit`, tagging `IMPROVED` /
`FLAT` / `REGRESSION` / `WORKLOAD_MISMATCH`), `--append-history` recording, and
single-node `--execute` local runs with hard exit gates (`0-ULP`,
`degradations=[]`, `allocator_oom_retries == 0`, SFT `6N MFU >= 18.0% @2250`
with explicit `qwen38` / `qwen4_35b` allowlist floors, and zero unacknowledged
regressions vs Prev Best).
"""

from __future__ import annotations

import argparse
from dataclasses import dataclass
from datetime import datetime, timezone
import hashlib
import json
import math
import os
from pathlib import Path
import re
import shlex
import statistics
import subprocess
import sys
import time
from typing import Any, Mapping, Sequence
import xml.etree.ElementTree as ET

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from tools import impact_test_selector as its  # noqa: E402
from tools._common import sanitize_single_node_nccl_and_alloc_env  # noqa: E402

SCHEMA_VERSION = 1
DEFAULT_MODELS_ROOT = Path("./models")
DEFAULT_DATASET_PATH = Path("./data/dapo17k")
DEFAULT_OUTPUT_DIR = Path("./outputs/release_qualification")
DEFAULT_HISTORY_DIR = REPO_ROOT / "docs" / "benchmarks" / "history"

# Public SSOT for Stage-3B / release SFT 6N MFU (@2,250 TFLOPS) hard gate and
# explicit hardware-bound allowlist (Decision 0018, 2026-12-28 amendment).
# Kept self-contained in this public module for open-source portability.
DEFAULT_SFT_MFU_MIN_PCT: float = 18.0
SFT_MFU_ALLOWLIST: dict[str, dict[str, Any]] = {
    "qwen38": {
        "min_mfu_pct": 10.0,
        "rationale": (
            "Single-node 8xB200 180B (512E/10K, 6.67B active) FSDP=8/EP=8 is "
            "NVLink5 EP P2P + 48L FSDP communication-bound (10.3%-13.64% 6N MFU)."
        ),
    },
    "qwen4_35b": {
        "min_mfu_pct": 14.5,
        "rationale": (
            "Single-node 8xB200 35B-A3B (3.32B active, 30 GDN + 10 QSA + PLE) "
            "FSDP=8/EP=1 is FSDP + GDN-SIMT-bound (15.02%-17.49% 6N MFU)."
        ),
    },
}


def resolve_sft_mfu_gate(model_id: str) -> tuple[float, dict[str, Any] | None]:
    """Return ``(min_mfu_pct, allowlist_entry_or_none)`` for ``model_id``."""
    key = model_id.strip().lower()
    entry = SFT_MFU_ALLOWLIST.get(key)
    if entry is not None:
        return float(entry["min_mfu_pct"]), dict(entry)
    return float(DEFAULT_SFT_MFU_MIN_PCT), None


STATUS_PLANNED = "PLANNED"
STATUS_PASS = "PASS"
STATUS_FAIL = "FAIL"
STATUS_MISSING_CHECKPOINT = "MISSING_CHECKPOINT"
STATUS_INVALID_CHECKPOINT = "INVALID_CHECKPOINT"

RELEASE_SFT_PEAK_TFLOPS: float = 2250.0
RELEASE_SFT_WARMUP_ITERS: int = 2
RELEASE_SFT_BENCH_ITERS: int = 18
RELEASE_SFT_TOTAL_STEPS: int = RELEASE_SFT_WARMUP_ITERS + RELEASE_SFT_BENCH_ITERS

VERDICT_IMPROVED = "IMPROVED"
VERDICT_FLAT = "FLAT"
VERDICT_REGRESSION = "REGRESSION"
VERDICT_WORKLOAD_MISMATCH = "WORKLOAD_MISMATCH"

VALID_HISTORY_STAGES: tuple[str, ...] = ("kernel", "inference", "sft", "rl")
STAGE_ALIASES: dict[str, str] = {"vllm": "inference"}
REQUIRED_HISTORY_FIELDS: tuple[str, ...] = (
    "date",
    "version",
    "commit",
    "model",
    "stage",
    "workload",
    "metrics",
    "experiment_ref",
    "comment",
)
_DATE_RE = re.compile(r"^\d{4}-\d{2}-\d{2}$")
AUTO_HISTORY_BEGIN = "<!-- BEGIN AUTO-HISTORY -->"
AUTO_HISTORY_END = "<!-- END AUTO-HISTORY -->"
_INTERNAL_PATH_TOKENS: tuple[str, ...] = (
    "/opt/" + "tiger/",
    "/mnt/" + "bn/",
    "/mnt/" + "hdfs/",
    "/home/" + "tiger/",
    "code." + "byted" + ".org",
    "bytedance" + ".net",
)

JSON_ARTIFACT_JOB_KINDS: frozenset[str] = frozenset(
    {
        "kernel_benchmark_fast",
        "kernel_benchmark_canary_plus1",
        "vllm_standalone",
        "sft_standalone",
        "rl_smoke",
    }
)
PYTEST_ARTIFACT_JOB_KINDS: frozenset[str] = frozenset(
    {
        "layer1_gpu_pytest",
        "tiny_lifecycle",
    }
)
REQUIRED_ARTIFACT_JOB_KINDS: frozenset[str] = (
    JSON_ARTIFACT_JOB_KINDS | PYTEST_ARTIFACT_JOB_KINDS
)

_RL_STEP_TIME_RE = re.compile(
    r"(?:^|[\s|,])['\"]?timing_s/step['\"]?\s*[:=]\s*([-+0-9.eE]+)",
    flags=re.MULTILINE,
)
_RL_PEAK_HBM_RE = re.compile(
    r"(?:^|[\s|,])['\"]?(?:perf/max_memory_allocated_gb|peak_hbm_gib|max_memory_allocated_gib)['\"]?\s*[:=]\s*([-+0-9.eE]+)",
    flags=re.MULTILINE,
)
_RL_PEAK_HBM_RESERVED_RE = re.compile(
    r"(?:^|[\s|,])['\"]?(?:perf/max_memory_reserved_gb|peak_mem_reserved_gib|max_memory_reserved_gib)['\"]?\s*[:=]\s*([-+0-9.eE]+)",
    flags=re.MULTILINE,
)
_RL_DIFF_MAX_RE = re.compile(
    r"(?:^|[\s|,])['\"]?(?:training/rollout_probs_diff_max|rollout_probs_diff_max)['\"]?\s*[:=]\s*"
    r"([+-]?(?:[0-9]+(?:\.[0-9]*)?|\.[0-9]+)(?:[eE][+-]?[0-9]+)?|[+-]?(?:nan|inf|infinity))\b",
    flags=re.MULTILINE | re.IGNORECASE,
)
_RL_STEP_MISMATCH_RE = re.compile(r"_RL_GATE1_STEP_MISMATCH\b")
_CASE_GEN_LEN_RE = re.compile(r"(?:^|_)g(\d+)(?:$|_)")
_TIERB_DIR_TOKENS: tuple[str, ...] = ("tiny", "tierb", "tier-b", "tier_b")

KERNEL_CANARY_PLUS1_HARD_MAX_RATIO: float = 1.25
KERNEL_GEOMEAN_REGRESSION_REL_PCT: float = 5.0
SFT_MFU_REGRESSION_DROP_PP: float = 1.0
SFT_MFU_REGRESSION_DROP_REL_PCT: float = 5.0
VLLM_TOK_S_REGRESSION_DROP_REL_PCT: float = 5.0
RL_STEP_S_REGRESSION_SLOWDOWN_REL_PCT: float = 10.0
PEAK_HBM_REGRESSION_JUMP_REL_PCT: float = 8.0
SFT_STEP_MS_IMPROVED_REL_PCT: float = 5.0

STEADY_JITTER_MAX_RATIO: float = 1.25
HBM_HEADROOM_WARN_GIB: float = 172.0
VLLM_ENGINE_INIT_WARN_S: float = 600.0
VLLM_ENGINE_INIT_REGRESSION_REL_PCT: float = 25.0

ALERT_JITTER_FAIL = "JITTER_FAIL"
ALERT_HBM_HEADROOM_WARN = "HBM_HEADROOM_WARN"
ALERT_ENGINE_INIT_WARN = "ENGINE_INIT_WARN"


def canonicalize_history_stage(stage: str) -> str:
    """Normalize stage name into canonical ``('kernel', 'inference', 'sft', 'rl')``."""
    raw = str(stage).strip().lower()
    return STAGE_ALIASES.get(raw, raw)

WAVE_NAMES: dict[int, str] = {
    1: "wave1_gpu_pytest_lifecycle_and_kbench",
    2: "wave2_vllm_standalone_0ulp",
    3: "wave3_8gpu_sft_and_rl",
    4: "wave4_32gpu_giant_sft_and_rl",
}


@dataclass(frozen=True)
class ReleaseModelSpec:
    """Declarative release qualification metadata for one supported model."""

    model_id: str
    display_name: str
    impact_family: str
    tiny_spec_name: str
    topology_class: str  # "8gpu" or "32gpu_giant"
    checkpoint_dir_names: tuple[str, ...]
    campaign_config: str
    vllm_tp: int
    vllm_arm: str
    vllm_suite: str
    vllm_extra_args: tuple[str, ...]
    sft_nnodes: int
    sft_nproc_per_node: int
    sft_steps: int
    sft_arm: str
    sft_ep_size: int
    sft_seq_len: int
    sft_tokens_per_gpu: int
    sft_fsdp_cpu_offload: bool
    sft_extra_args: tuple[str, ...]
    rl_recipe: str
    rl_arm: str
    rl_nnodes: int
    rl_steps: int
    expected_num_hidden_layers: int | None = None
    checkpoint_verifier: str | None = None
    checkpoint_revision: str | None = None
    sft_warmup_iters: int = RELEASE_SFT_WARMUP_ITERS
    sft_bench_iters: int = RELEASE_SFT_BENCH_ITERS
    sft_include_optimizer_step: bool = True
    is_tierb: bool = False
    workload_tier_tag: str | None = None
    history_model_id: str | None = None
    rl_extra_overrides: tuple[str, ...] = ()

    @property
    def bench_model_profile(self) -> str:
        return self.history_model_id or self.model_id


RELEASE_MODELS: tuple[ReleaseModelSpec, ...] = (
    ReleaseModelSpec(
        model_id="gemma4",
        display_name="Gemma-4-26B-A4B-it",
        impact_family="gemma4",
        tiny_spec_name="gemma4",
        topology_class="8gpu",
        checkpoint_dir_names=("gemma-4-26B-A4B-it", "gemma4-26b-a4b-it"),
        campaign_config="tools/kernel_benchmark/campaigns/gemma4.toml",
        vllm_tp=1,
        vllm_arm="both",
        vllm_suite="quick",
        vllm_extra_args=(),
        sft_nnodes=1,
        sft_nproc_per_node=8,
        sft_steps=RELEASE_SFT_TOTAL_STEPS,
        sft_arm="invariant_veomni",
        sft_ep_size=1,
        sft_seq_len=4096,
        sft_tokens_per_gpu=65536,
        sft_fsdp_cpu_offload=False,
        sft_extra_args=(),
        rl_recipe="configs/rl/recipes/gemma4_geo3k.yaml",
        rl_arm="invariant_hf",
        rl_nnodes=1,
        rl_steps=20,
        expected_num_hidden_layers=30,
    ),
    ReleaseModelSpec(
        model_id="qwen35",
        display_name="Qwen3.5-35B-A3B",
        impact_family="qwen35",
        tiny_spec_name="qwen35",
        topology_class="8gpu",
        checkpoint_dir_names=("Qwen3.5-35B-A3B",),
        campaign_config="tools/kernel_benchmark/campaigns/qwen35.toml",
        vllm_tp=1,
        vllm_arm="both",
        vllm_suite="quick",
        vllm_extra_args=(),
        sft_nnodes=1,
        sft_nproc_per_node=8,
        sft_steps=RELEASE_SFT_TOTAL_STEPS,
        sft_arm="invariant_veomni_fp8",
        sft_ep_size=1,
        sft_seq_len=32768,
        sft_tokens_per_gpu=65536,
        sft_fsdp_cpu_offload=False,
        sft_extra_args=(),
        rl_recipe="configs/rl/recipes/qwen35_geo3k_fp8.yaml",
        rl_arm="invariant_veomni_fp8",
        rl_nnodes=1,
        rl_steps=20,
        expected_num_hidden_layers=40,
        checkpoint_verifier="tools/checkpoints/qwen35_verify_checkpoint.py",
        checkpoint_revision="59d61f3ce65a6d9863b86d2e96597125219dc754",
    ),
    ReleaseModelSpec(
        model_id="qwen38",
        display_name="Qwen3.8-Flash-Next",
        impact_family="qwen38",
        tiny_spec_name="qwen38",
        topology_class="8gpu",
        checkpoint_dir_names=("Qwen3.8-Flash-Next",),
        campaign_config="tools/kernel_benchmark/campaigns/qwen38.toml",
        vllm_tp=4,
        vllm_arm="both",
        vllm_suite="quick",
        vllm_extra_args=(),
        sft_nnodes=1,
        sft_nproc_per_node=8,
        sft_steps=RELEASE_SFT_TOTAL_STEPS,
        sft_arm="invariant_veomni_fp8",
        sft_ep_size=8,
        sft_seq_len=4096,
        sft_tokens_per_gpu=32768,
        sft_fsdp_cpu_offload=False,
        sft_extra_args=(),
        rl_recipe="configs/rl/recipes/qwen38_dapo_8gpu.yaml",
        rl_arm="invariant_veomni",
        rl_nnodes=1,
        rl_steps=20,
        expected_num_hidden_layers=48,
        checkpoint_verifier="tools/checkpoints/qwen38_verify_checkpoint.py",
        checkpoint_revision="de4b8e4d43b917e7706784d8bb445c9af86a3540",
    ),
    ReleaseModelSpec(
        model_id="qwen4_35b",
        display_name="Qwen4-35B-A3B",
        impact_family="qwen4",
        tiny_spec_name="qwen4_35b",
        topology_class="8gpu",
        checkpoint_dir_names=("Qwen4-35B-A3B",),
        campaign_config="tools/kernel_benchmark/campaigns/qwen4_35b.toml",
        vllm_tp=1,
        vllm_arm="both",
        vllm_suite="quick",
        vllm_extra_args=(),
        sft_nnodes=1,
        sft_nproc_per_node=8,
        sft_steps=RELEASE_SFT_TOTAL_STEPS,
        sft_arm="invariant_veomni_fp8",
        sft_ep_size=1,
        sft_seq_len=4096,
        sft_tokens_per_gpu=65536,
        sft_fsdp_cpu_offload=False,
        sft_extra_args=(),
        rl_recipe="configs/rl/recipes/qwen4_35b_geo3k_fp8.yaml",
        rl_arm="invariant_veomni_fp8",
        rl_nnodes=1,
        rl_steps=20,
        expected_num_hidden_layers=40,
    ),
    ReleaseModelSpec(
        model_id="glm5",
        display_name="GLM-5.3",
        impact_family="glm5",
        tiny_spec_name="glm5",
        topology_class="32gpu_giant",
        checkpoint_dir_names=("GLM-5.3-BF16", "GLM-5.3"),
        campaign_config="tools/kernel_benchmark/campaigns/glm5.toml",
        vllm_tp=8,
        vllm_arm="invariant_fp8",
        vllm_suite="single",
        vllm_extra_args=(
            "--batch-size",
            "32",
            "--prompt-len",
            "2048",
            "--gen-len",
            "256",
            "--max-model-len",
            "8192",
        ),
        sft_nnodes=4,
        sft_nproc_per_node=8,
        sft_steps=RELEASE_SFT_TOTAL_STEPS,
        sft_arm="invariant_veomni_fp8",
        sft_ep_size=8,
        sft_seq_len=32768,
        sft_tokens_per_gpu=65536,
        sft_fsdp_cpu_offload=True,
        sft_extra_args=(),
        rl_recipe="configs/rl/recipes/glm5_dapo_fp8_32gpu.yaml",
        rl_arm="invariant_veomni_fp8",
        rl_nnodes=4,
        rl_steps=10,
        expected_num_hidden_layers=78,
    ),
    ReleaseModelSpec(
        model_id="inkling2",
        display_name="Inkling-2-Small",
        impact_family="inkling2",
        tiny_spec_name="inkling2",
        topology_class="32gpu_giant",
        checkpoint_dir_names=("Inkling-2-Small-MXFP8", "Inkling-2-Small"),
        campaign_config="tools/kernel_benchmark/campaigns/inkling2.toml",
        vllm_tp=8,
        vllm_arm="invariant_fp8",
        vllm_suite="quick",
        vllm_extra_args=(),
        sft_nnodes=4,
        sft_nproc_per_node=8,
        sft_steps=RELEASE_SFT_TOTAL_STEPS,
        sft_arm="invariant_veomni_fp8",
        sft_ep_size=8,
        sft_seq_len=32768,
        sft_tokens_per_gpu=131072,
        sft_fsdp_cpu_offload=True,
        sft_extra_args=(),
        rl_recipe="configs/rl/recipes/inkling2_small_geo3k_fp8_32gpu.yaml",
        rl_arm="invariant_veomni_fp8",
        rl_nnodes=4,
        rl_steps=10,
        expected_num_hidden_layers=48,
    ),
    ReleaseModelSpec(
        model_id="deepseek_v41",
        display_name="DeepSeek-V4.1-Flash",
        impact_family="deepseek_v41",
        tiny_spec_name="deepseek_v41",
        topology_class="32gpu_giant",
        checkpoint_dir_names=("DeepSeek-V4.1-Flash-1214", "DeepSeek-V4.1-Flash"),
        campaign_config="tools/kernel_benchmark/campaigns/deepseek_v41.toml",
        vllm_tp=8,
        vllm_arm="invariant_fp8",
        vllm_suite="quick",
        vllm_extra_args=(),
        sft_nnodes=4,
        sft_nproc_per_node=8,
        sft_steps=RELEASE_SFT_TOTAL_STEPS,
        sft_arm="invariant_veomni_fp8",
        sft_ep_size=8,
        sft_seq_len=16384,
        sft_tokens_per_gpu=65536,
        sft_fsdp_cpu_offload=True,
        sft_extra_args=("--async-activation-offload",),
        rl_recipe="configs/rl/recipes/deepseek_v41_dapo_fp8_32gpu.yaml",
        rl_arm="invariant_veomni_fp8",
        rl_nnodes=4,
        rl_steps=10,
        expected_num_hidden_layers=40,
    ),
)

# Reduced-layer Tier-B proxy profiles are registered strictly outside the default
# 7 full-model release schedule so they can never silently enter a full-model gate.
TIERB_MODELS: tuple[ReleaseModelSpec, ...] = (
    ReleaseModelSpec(
        model_id="glm5_tiny_tierb",
        display_name="GLM-5.3-tiny-tierB (7L Proxy)",
        impact_family="glm5",
        tiny_spec_name="glm5",
        topology_class="8gpu",
        checkpoint_dir_names=("GLM-5.3-tiny-tierB",),
        campaign_config="tools/kernel_benchmark/campaigns/glm5.toml",
        vllm_tp=8,
        vllm_arm="both",
        vllm_suite="single",
        vllm_extra_args=(
            "--batch-size",
            "32",
            "--prompt-len",
            "512",
            "--gen-len",
            "128",
            "--max-model-len",
            "4096",
        ),
        sft_nnodes=1,
        sft_nproc_per_node=8,
        sft_steps=RELEASE_SFT_TOTAL_STEPS,
        sft_arm="invariant_veomni_fp8",
        sft_ep_size=8,
        sft_seq_len=32768,
        sft_tokens_per_gpu=65536,
        sft_fsdp_cpu_offload=False,
        sft_extra_args=(),
        rl_recipe="configs/rl/recipes/glm5_dapo_fp8_32gpu.yaml",
        rl_arm="invariant_veomni_fp8",
        rl_nnodes=1,
        rl_steps=10,
        expected_num_hidden_layers=7,
        is_tierb=True,
        workload_tier_tag="tierb_7l",
        history_model_id="glm5",
        rl_extra_overrides=(
            "trainer.nnodes=1",
            "trainer.n_gpus_per_node=8",
            "actor_rollout_ref.actor.veomni.fsdp_size=8",
            "actor_rollout_ref.actor.veomni.expert_parallel_size=8",
            "actor_rollout_ref.ref.veomni.fsdp_size=8",
            "actor_rollout_ref.ref.veomni.expert_parallel_size=8",
        ),
    ),
)

RELEASE_MODELS_BY_ID: dict[str, ReleaseModelSpec] = {m.model_id: m for m in RELEASE_MODELS}
TIERB_MODELS_BY_ID: dict[str, ReleaseModelSpec] = {m.model_id: m for m in TIERB_MODELS}
ALL_RELEASE_SPECS_BY_ID: dict[str, ReleaseModelSpec] = {
    **RELEASE_MODELS_BY_ID,
    **TIERB_MODELS_BY_ID,
}


def _parse_gpu_list(raw: Sequence[int] | str) -> list[int]:
    if isinstance(raw, str):
        tokens = [t.strip() for t in raw.split(",") if t.strip()]
        if not tokens:
            raise ValueError(f"Expected non-empty GPU list, got {raw!r}")
        parsed: list[int] = []
        for tok in tokens:
            if not tok.isdigit():
                raise ValueError(f"Invalid GPU index {tok!r} in {raw!r}")
            parsed.append(int(tok))
    else:
        parsed = []
        for item in raw:
            if isinstance(item, bool) or not isinstance(item, int) or item < 0:
                raise ValueError(f"Invalid GPU index {item!r}; expected non-negative int")
            parsed.append(int(item))
        if not parsed:
            raise ValueError("Expected non-empty GPU list")
    if len(set(parsed)) != len(parsed):
        raise ValueError(f"Duplicate GPU indices in {parsed!r}")
    return parsed


def resolve_authorized_gpus(
    gpus: Sequence[int] | str | None = None,
    *,
    env: Mapping[str, str] | None = None,
    allow_unassigned: bool = False,
) -> list[int]:
    """Resolve and validate the authorized physical GPU allocation for Wave 1 campaigns.

    Enforces exclusive device ownership (P0-1 / R2-P1-1): never silently infers physical
    GPU ``[0]`` when neither ``--gpus`` nor a non-empty ``CUDA_VISIBLE_DEVICES`` is set
    (unless ``allow_unassigned=True`` for offline/dry-run planning), and rejects explicit
    ``--gpus`` requests outside an already restricted ``CUDA_VISIBLE_DEVICES`` mask.
    """
    env_map = os.environ if env is None else env
    raw_cvd = str(env_map.get("CUDA_VISIBLE_DEVICES", "") or "").strip()
    env_gpus: list[int] | None = None
    if raw_cvd:
        cvd_tokens = [t.strip() for t in raw_cvd.split(",") if t.strip()]
        if cvd_tokens and all(tok.isdigit() for tok in cvd_tokens):
            env_gpus = [int(tok) for tok in cvd_tokens]

    req_gpus: list[int] | None = None
    if gpus is not None and (not isinstance(gpus, str) or gpus.strip()):
        req_gpus = _parse_gpu_list(gpus)
    elif isinstance(gpus, str) and gpus == "":
        req_gpus = None

    if req_gpus is not None and env_gpus is not None:
        outside = [g for g in req_gpus if g not in set(env_gpus)]
        if outside:
            raise ValueError(
                f"Requested GPUs {req_gpus} exceed authorized CUDA_VISIBLE_DEVICES={env_gpus} "
                f"(unauthorized: {outside})"
            )
        return req_gpus
    if req_gpus is not None:
        return req_gpus
    if env_gpus is not None:
        return env_gpus
    if allow_unassigned:
        return [0]
    raise ValueError(
        "GPU authorization required: specify --gpus <csv> or a non-empty CUDA_VISIBLE_DEVICES "
        "(refusing to silently claim GPU 0)"
    )


def parse_model_dir_overrides(raw_overrides: Sequence[str] | None) -> dict[str, Path]:
    """Parse ``--model-dir model_id=/path/to/ckpt`` arguments."""
    out: dict[str, Path] = {}
    for item in raw_overrides or ():
        if "=" not in item:
            raise ValueError(f"Expected --model-dir in 'model_id=path' format, got {item!r}")
        key, val = item.split("=", 1)
        key = key.strip()
        val = val.strip()
        if key not in ALL_RELEASE_SPECS_BY_ID:
            raise ValueError(
                f"Unknown model_id {key!r} in --model-dir; valid: {', '.join(ALL_RELEASE_SPECS_BY_ID)}"
            )
        if not val:
            raise ValueError(f"Empty path for --model-dir {key!r}")
        out[key] = Path(val)
    return out


def parse_checkpoint_receipt_overrides(raw_overrides: Sequence[str] | None) -> dict[str, Path]:
    """Parse ``--checkpoint-receipt model_id=/path/to/receipt.json`` arguments."""
    out: dict[str, Path] = {}
    for item in raw_overrides or ():
        if "=" not in item:
            raise ValueError(
                f"Expected --checkpoint-receipt in 'model_id=path' format, got {item!r}"
            )
        key, val = item.split("=", 1)
        key = key.strip()
        val = val.strip()
        if key not in ALL_RELEASE_SPECS_BY_ID:
            raise ValueError(
                f"Unknown model_id {key!r} in --checkpoint-receipt; valid: {', '.join(ALL_RELEASE_SPECS_BY_ID)}"
            )
        if not val:
            raise ValueError(f"Empty path for --checkpoint-receipt {key!r}")
        out[key] = Path(val)
    return out


def verify_checkpoint_dir(
    cand: Path,
    spec: ReleaseModelSpec,
    *,
    receipt_path: Path | None = None,
) -> tuple[bool, list[str], dict[str, Any]]:
    """Verify exact checkpoint identity: config depth, weight shards, and verification receipt."""
    errors: list[str] = []
    meta: dict[str, Any] = {
        "verified": False,
        "num_hidden_layers": None,
        "weight_shard_count": 0,
        "verification_receipt": None,
        "checkpoint_verifier": spec.checkpoint_verifier,
    }
    if not cand.is_dir():
        return False, [f"checkpoint directory does not exist: {cand}"], meta

    name_lower = cand.name.lower()
    if not spec.is_tierb and any(tok in name_lower for tok in _TIERB_DIR_TOKENS):
        errors.append(
            f"reduced-layer/Tier-B directory {cand.name!r} is forbidden for full-model spec "
            f"{spec.model_id!r}; use an explicit Tier-B profile instead"
        )

    cfg_path = cand / "config.json"
    if not cfg_path.is_file():
        errors.append(f"missing config.json in {cand}")
        cfg_data: Mapping[str, Any] = {}
    else:
        try:
            parsed_cfg = json.loads(cfg_path.read_text(encoding="utf-8"))
            if not isinstance(parsed_cfg, Mapping):
                errors.append(f"config.json in {cand} must be a JSON object")
                cfg_data = {}
            else:
                cfg_data = parsed_cfg
        except (OSError, json.JSONDecodeError) as exc:
            errors.append(f"invalid config.json in {cand}: {exc}")
            cfg_data = {}

    text_cfg = cfg_data.get("text_config")
    layer_src = text_cfg if isinstance(text_cfg, Mapping) else cfg_data
    actual_layers_raw = layer_src.get("num_hidden_layers")
    if actual_layers_raw is None:
        actual_layers_raw = cfg_data.get("num_hidden_layers")
    if isinstance(actual_layers_raw, int) and not isinstance(actual_layers_raw, bool):
        meta["num_hidden_layers"] = int(actual_layers_raw)
    if spec.expected_num_hidden_layers is not None:
        if meta["num_hidden_layers"] is None:
            errors.append(
                f"config.json in {cand} missing num_hidden_layers "
                f"(expected {spec.expected_num_hidden_layers} for {spec.model_id})"
            )
        elif meta["num_hidden_layers"] != spec.expected_num_hidden_layers:
            errors.append(
                f"checkpoint depth mismatch in {cand}: num_hidden_layers="
                f"{meta['num_hidden_layers']} != expected {spec.expected_num_hidden_layers} "
                f"for {spec.model_id}"
            )

    # Verify weight shards exist and are non-empty (config.json-only dirs fail closed).
    index_path = cand / "model.safetensors.index.json"
    verified_shards: list[str] = []
    if index_path.is_file():
        try:
            idx_data = json.loads(index_path.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError) as exc:
            errors.append(f"invalid model.safetensors.index.json in {cand}: {exc}")
            idx_data = {}
        weight_map = idx_data.get("weight_map") if isinstance(idx_data, Mapping) else None
        if not isinstance(weight_map, Mapping) or not weight_map:
            errors.append(f"model.safetensors.index.json in {cand} has empty weight_map")
        else:
            referenced = sorted({str(v) for v in weight_map.values()})
            missing_shards: list[str] = []
            empty_shards: list[str] = []
            for shard_name in referenced:
                sp = cand / shard_name
                if not sp.is_file():
                    missing_shards.append(shard_name)
                elif sp.stat().st_size <= 0:
                    empty_shards.append(shard_name)
                else:
                    verified_shards.append(shard_name)
            if missing_shards:
                errors.append(
                    f"missing {len(missing_shards)} indexed safetensors shard(s) in {cand}: "
                    f"{missing_shards[:4]}"
                )
            if empty_shards:
                errors.append(
                    f"empty safetensors shard(s) in {cand}: {empty_shards[:4]}"
                )
    else:
        st_files = [
            p.name
            for p in sorted(cand.glob("*.safetensors"))
            if p.is_file() and p.stat().st_size > 0
        ]
        if not st_files:
            errors.append(
                f"no non-empty .safetensors weight shards found in {cand} "
                "(config.json alone cannot satisfy checkpoint verification)"
            )
        else:
            verified_shards = st_files
    meta["weight_shard_count"] = len(verified_shards)
    shard_manifest_entries: list[dict[str, Any]] = []
    for sname in sorted(verified_shards):
        spath = cand / sname
        try:
            ssize = int(spath.stat().st_size)
        except OSError:
            ssize = -1
        shard_manifest_entries.append({"name": sname, "size": ssize})
    manifest_digest = hashlib.sha256(
        json.dumps(shard_manifest_entries, sort_keys=True, separators=(",", ":")).encode("utf-8")
    ).hexdigest()
    meta["weight_manifest_sha256"] = manifest_digest

    # Verify exact checkpoint verification receipt (compatible with tools/checkpoints/*_verify_checkpoint.py).
    resolved_receipt: Path | None = None
    if receipt_path is not None:
        resolved_receipt = receipt_path
    else:
        for rname in ("checkpoint_verified.json", "verification_receipt.json"):
            rcand = cand / rname
            if rcand.is_file():
                resolved_receipt = rcand
                break

    if resolved_receipt is None or not resolved_receipt.is_file():
        verifier_hint = (
            f" (run `python {spec.checkpoint_verifier} --checkpoint {cand} "
            f"--output {cand / 'checkpoint_verified.json'}`)"
            if spec.checkpoint_verifier
            else f" (expected {cand / 'checkpoint_verified.json'} or --checkpoint-receipt)"
        )
        errors.append(f"missing checkpoint verification receipt for {spec.model_id}{verifier_hint}")
    else:
        meta["verification_receipt"] = str(resolved_receipt)
        try:
            rec_data = json.loads(resolved_receipt.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError) as exc:
            errors.append(f"invalid checkpoint verification receipt {resolved_receipt}: {exc}")
            rec_data = None
        if not isinstance(rec_data, Mapping):
            errors.append(f"checkpoint verification receipt {resolved_receipt} must be a JSON object")
        else:
            if rec_data.get("ok") is not True:
                errors.append(
                    f"checkpoint verification receipt {resolved_receipt} did not report ok=True"
                )
            rec_model_obj = rec_data.get("model") if isinstance(rec_data.get("model"), Mapping) else {}
            rec_root = rec_data.get("local_root") or rec_model_obj.get("local_root")
            if rec_root is None or not str(rec_root).strip():
                errors.append(
                    f"checkpoint verification receipt {resolved_receipt} missing required local_root"
                )
            else:
                try:
                    if Path(str(rec_root)).resolve() != cand.resolve():
                        errors.append(
                            f"checkpoint verification receipt local_root={rec_root!r} does not match "
                            f"checkpoint path {cand.resolve()}"
                        )
                except OSError:
                    errors.append(
                        f"checkpoint verification receipt local_root={rec_root!r} could not be resolved"
                    )
            rec_rev = rec_data.get("revision") or rec_model_obj.get("revision")
            if spec.checkpoint_revision is not None:
                if rec_rev is None:
                    errors.append(
                        f"checkpoint verification receipt {resolved_receipt} missing pinned revision "
                        f"{spec.checkpoint_revision!r} for {spec.model_id}"
                    )
                elif str(rec_rev) != spec.checkpoint_revision:
                    errors.append(
                        f"checkpoint revision mismatch for {spec.model_id}: "
                        f"receipt={rec_rev!r} != expected {spec.checkpoint_revision!r}"
                    )
            rec_files = rec_data.get("files") if isinstance(rec_data.get("files"), list) else None
            verified_config_in_files = False
            derived_shards_from_files: int | None = None
            if rec_files is not None and rec_files:
                file_shard_names: set[str] = set()
                for fitem in rec_files:
                    if not isinstance(fitem, Mapping):
                        errors.append(
                            f"checkpoint verification receipt {resolved_receipt} contains non-mapping file record"
                        )
                        continue
                    rel_path = fitem.get("path")
                    if not isinstance(rel_path, str) or not rel_path.strip():
                        errors.append(
                            f"checkpoint verification receipt {resolved_receipt} file record missing path"
                        )
                        continue
                    fpath = cand / rel_path
                    if not fpath.is_file():
                        errors.append(
                            f"checkpoint file {rel_path!r} listed in receipt is missing from disk"
                        )
                        continue
                    stat_obj = fitem.get("stat") if isinstance(fitem.get("stat"), Mapping) else {}
                    exp_size = fitem.get("size") if fitem.get("size") is not None else stat_obj.get("size")
                    actual_size = int(fpath.stat().st_size)
                    if isinstance(exp_size, int) and not isinstance(exp_size, bool) and actual_size != exp_size:
                        errors.append(
                            f"checkpoint file {rel_path!r} size mismatch: disk={actual_size} != receipt={exp_size}"
                        )
                    exp_sha: str | None = None
                    if isinstance(fitem.get("sha256"), str) and fitem["sha256"].strip():
                        exp_sha = fitem["sha256"].strip()
                    elif isinstance(fitem.get("lfs_sha256"), str) and fitem["lfs_sha256"].strip():
                        exp_sha = fitem["lfs_sha256"].strip()
                    elif (
                        str(fitem.get("content_identity_kind", "")).strip().lower() == "sha256"
                        and isinstance(fitem.get("content_identity"), str)
                        and fitem["content_identity"].strip()
                    ):
                        exp_sha = fitem["content_identity"].strip()
                    if exp_sha is not None:
                        h = hashlib.sha256()
                        with fpath.open("rb") as fh:
                            for chunk in iter(lambda: fh.read(1024 * 1024), b""):
                                h.update(chunk)
                        actual_sha = h.hexdigest()
                        if actual_sha != exp_sha:
                            errors.append(
                                f"checkpoint file {rel_path!r} sha256 mismatch: "
                                f"disk={actual_sha!r} != receipt={exp_sha!r}"
                            )
                    if rel_path.endswith(".safetensors"):
                        file_shard_names.add(rel_path)
                    if rel_path == "config.json" and (exp_sha is not None or isinstance(exp_size, int)):
                        verified_config_in_files = True
                if file_shard_names:
                    derived_shards_from_files = len(file_shard_names)
                    missing_from_receipt = sorted(set(verified_shards) - file_shard_names)
                    if missing_from_receipt:
                        errors.append(
                            f"checkpoint receipt files[*] missing weight shard(s): {missing_from_receipt[:4]}"
                        )

            rec_layers = rec_data.get("num_hidden_layers")
            if rec_layers is None:
                rec_layers = rec_model_obj.get("num_hidden_layers")
            if spec.expected_num_hidden_layers is not None:
                if rec_layers is None or isinstance(rec_layers, bool):
                    if not (
                        verified_config_in_files
                        and meta["num_hidden_layers"] == spec.expected_num_hidden_layers
                    ):
                        errors.append(
                            f"checkpoint verification receipt {resolved_receipt} missing required "
                            f"num_hidden_layers (expected {spec.expected_num_hidden_layers})"
                        )
                elif int(rec_layers) != spec.expected_num_hidden_layers:
                    errors.append(
                        f"checkpoint verification receipt num_hidden_layers={rec_layers} != "
                        f"expected {spec.expected_num_hidden_layers}"
                    )
            rec_shards = rec_model_obj.get("weight_shards")
            if rec_shards is None:
                rec_shards = rec_data.get("weight_shards")
            if rec_shards is None and derived_shards_from_files is not None:
                rec_shards = derived_shards_from_files
            if rec_shards is None or isinstance(rec_shards, bool) or not isinstance(rec_shards, int):
                errors.append(
                    f"checkpoint verification receipt {resolved_receipt} missing required "
                    f"integer weight_shards (observed {len(verified_shards)})"
                )
            elif verified_shards and int(rec_shards) != len(verified_shards):
                errors.append(
                    f"checkpoint verification receipt weight_shards={rec_shards} != "
                    f"observed {len(verified_shards)}"
                )
            rec_manifest_sha = (
                rec_data.get("weight_manifest_sha256")
                or rec_model_obj.get("weight_manifest_sha256")
            )
            if rec_manifest_sha is not None and str(rec_manifest_sha).strip() != manifest_digest:
                errors.append(
                    f"checkpoint verification receipt weight_manifest_sha256={rec_manifest_sha!r} "
                    f"!= observed shard manifest digest {manifest_digest!r}"
                )
            rec_shard_hashes = rec_data.get("shard_sha256") or rec_model_obj.get("shard_sha256")
            if isinstance(rec_shard_hashes, Mapping) and rec_shard_hashes:
                for sname, expected_sha in rec_shard_hashes.items():
                    sp = cand / str(sname)
                    if not sp.is_file():
                        errors.append(f"checkpoint shard {sname!r} in receipt missing from disk")
                    else:
                        actual_sha = hashlib.sha256(sp.read_bytes()).hexdigest()
                        if actual_sha != str(expected_sha).strip():
                            errors.append(
                                f"checkpoint shard {sname!r} sha256 mismatch: "
                                f"disk={actual_sha!r} != receipt={expected_sha!r}"
                            )

    ok = len(errors) == 0
    meta["verified"] = ok
    return ok, errors, meta


def scan_checkpoints(
    models_root: Path,
    *,
    models: Sequence[str] | None = None,
    model_dir_overrides: Mapping[str, Path] | None = None,
    checkpoint_receipts: Mapping[str, Path] | None = None,
) -> dict[str, dict[str, Any]]:
    """Scan ``models_root`` and verify exact checkpoint identity (config depth, shards, receipt)."""
    selected = list(RELEASE_MODELS_BY_ID) if not models else list(models)
    overrides = dict(model_dir_overrides or {})
    receipts = dict(checkpoint_receipts or {})
    inventory: dict[str, dict[str, Any]] = {}
    for mid in selected:
        if mid not in ALL_RELEASE_SPECS_BY_ID:
            raise ValueError(
                f"Unknown model_id {mid!r}; valid: {', '.join(ALL_RELEASE_SPECS_BY_ID)}"
            )
        spec = ALL_RELEASE_SPECS_BY_ID[mid]
        candidates: list[Path] = []
        if mid in overrides:
            candidates.append(overrides[mid])
        else:
            candidates.extend(models_root / name for name in spec.checkpoint_dir_names)

        found_verified: Path | None = None
        first_existing: Path | None = None
        first_errors: list[str] = []
        best_meta: dict[str, Any] = {
            "verified": False,
            "num_hidden_layers": None,
            "weight_shard_count": 0,
            "verification_receipt": None,
            "checkpoint_verifier": spec.checkpoint_verifier,
        }
        for cand in candidates:
            if not cand.is_dir():
                continue
            ok, errs, meta = verify_checkpoint_dir(
                cand, spec, receipt_path=receipts.get(mid)
            )
            if ok:
                found_verified = cand
                best_meta = meta
                first_errors = []
                break
            if first_existing is None:
                first_existing = cand
                first_errors = errs
                best_meta = meta

        if found_verified is not None:
            status = "PRESENT"
            ckpt_path: str | None = str(found_verified)
        elif first_existing is not None:
            status = STATUS_INVALID_CHECKPOINT
            ckpt_path = None
        else:
            status = STATUS_MISSING_CHECKPOINT
            ckpt_path = None

        inventory[mid] = {
            "model_id": mid,
            "display_name": spec.display_name,
            "topology_class": spec.topology_class,
            "is_tierb": spec.is_tierb,
            "expected_num_hidden_layers": spec.expected_num_hidden_layers,
            "status": status,
            "verified": bool(found_verified is not None),
            "checkpoint_path": ckpt_path,
            "candidate_path": str(first_existing) if first_existing is not None else ckpt_path,
            "verification_errors": first_errors,
            "weight_shard_count": best_meta["weight_shard_count"],
            "num_hidden_layers": best_meta["num_hidden_layers"],
            "verification_receipt": best_meta["verification_receipt"],
            "checkpoint_verifier": spec.checkpoint_verifier,
            "searched_paths": [str(c) for c in candidates],
        }
    return inventory


_SHELL_EXPAND_TEMPLATE_RE = re.compile(r"^[A-Za-z0-9_./:=+-]*\$\{[A-Za-z_][A-Za-z0-9_]*[^\"'`\\$]*\}[A-Za-z0-9_./:=+:${}-]*$")


def _join_cmd(argv: Sequence[str]) -> str:
    parts: list[str] = []
    for part in argv:
        if "${" in part and _SHELL_EXPAND_TEMPLATE_RE.match(part):
            parts.append(f'"{part}"')
        else:
            parts.append(shlex.quote(part))
    return " ".join(parts)


_KERNEL_MATRIX_CACHE: dict[tuple[str, int], dict[str, Any]] = {}


def resolve_expected_kernel_campaign_matrix(
    campaign_config: str | Path,
    *,
    repo_root: Path = REPO_ROOT,
) -> dict[str, Any]:
    """Enumerate expected Wave 1 fast families, supported cells, canary pairs, and matrix fingerprint."""
    cfg_path = Path(campaign_config)
    if not cfg_path.is_absolute():
        cfg_path = Path(repo_root).resolve() / cfg_path
    resolved = cfg_path.resolve()
    mtime_ns = resolved.stat().st_mtime_ns if resolved.is_file() else -1
    cache_key = (str(resolved), mtime_ns)
    cached = _KERNEL_MATRIX_CACHE.get(cache_key)
    if cached is not None:
        return cached

    from tools.kernel_benchmark import campaign as kbc

    cfg = kbc.load_config(resolved, tier="fast")
    enabled_fams = kbc.pick_families(cfg)

    expected_families: list[str] = []
    expected_short_families: list[str] = []
    expected_cells_by_family: dict[str, list[str]] = {}
    expected_canary_pairs_by_family: dict[str, list[str]] = {}
    family_fingerprints: list[dict[str, Any]] = []

    for fam in enabled_fams:
        fname = str(fam["name"])
        model_slug = str(fam["model"])
        short_name = _normalize_kernel_family_short_name(fname, model_slug)
        expected_families.append(fname)
        expected_short_families.append(short_name)

        supported_cells = [
            c for c in kbc.select_cells(fam) if c.get("support") != "not_applicable"
        ]
        cell_ids = sorted(str(c["cell_id"]) for c in supported_cells)
        expected_cells_by_family[fname] = cell_ids

        pairs = kbc.canary_plus1_pairs(fam)
        pair_ids = sorted(str(p["pair_id"]) for p in pairs)
        expected_canary_pairs_by_family[fname] = pair_ids

        baselines = sorted(
            {
                str(c.get("baseline") or c.get("candidate") or "")
                for c in supported_cells
            }
        )
        family_fingerprints.append(
            {
                "name": fname,
                "family": str(fam["family"]),
                "model": model_slug,
                "baselines": baselines,
                "cell_count": len(cell_ids),
                "cells_sha256": hashlib.sha256("\n".join(cell_ids).encode("utf-8")).hexdigest()[:12],
                "canary_pair_count": len(pair_ids),
                "canary_sha256": hashlib.sha256("\n".join(pair_ids).encode("utf-8")).hexdigest()[:12],
            }
        )

    expected_total_cells = sum(len(v) for v in expected_cells_by_family.values())
    expected_total_canary_pairs = sum(len(v) for v in expected_canary_pairs_by_family.values())
    fp_payload = {
        "schema": 1,
        "tier": "fast",
        "fast_concurrencies": [int(c) for c in kbc.FAST_CONCURRENCIES],
        "canary_plus1_prefill_pairs": [list(p) for p in kbc.CANARY_PLUS1_PREFILL_PAIRS],
        "canary_plus1_decode_pairs": [[list(a), list(b)] for a, b in kbc.CANARY_PLUS1_DECODE_PAIRS],
        "families": family_fingerprints,
    }
    matrix_fingerprint = hashlib.sha256(
        json.dumps(fp_payload, sort_keys=True, separators=(",", ":")).encode("utf-8")
    ).hexdigest()[:8]
    canonical_workload = (
        f"tier=fast|canary_plus1|fams={len(expected_families)}"
        f"|cells={expected_total_cells}|fp={matrix_fingerprint}"
    )

    result = {
        "campaign_config": str(resolved),
        "expected_families": expected_families,
        "expected_short_families": expected_short_families,
        "expected_cells_by_family": expected_cells_by_family,
        "expected_total_cells": expected_total_cells,
        "expected_canary_pairs_by_family": expected_canary_pairs_by_family,
        "expected_total_canary_pairs": expected_total_canary_pairs,
        "matrix_fingerprint": matrix_fingerprint,
        "canonical_workload": canonical_workload,
    }
    _KERNEL_MATRIX_CACHE[cache_key] = result
    return result


def parse_pytest_junit_xml(
    xml_path: Path,
    *,
    expected_min_executed: int = 1,
    expected_tests: Sequence[str] = (),
    allow_skipped: bool = True,
) -> dict[str, Any]:
    """Parse pytest ``--junitxml`` output into a fail-closed machine-readable qualification receipt."""
    try:
        tree = ET.parse(xml_path)
        root = tree.getroot()
    except (OSError, ET.ParseError) as exc:
        return {
            "schema_version": SCHEMA_VERSION,
            "kind": "pytest_report",
            "status": "fail",
            "parse_error": str(exc),
            "total": 0,
            "executed": 0,
            "passed": 0,
            "failed": 0,
            "errors": 1,
            "skipped": 0,
            "executed_testcases": [],
            "skipped_testcases": [],
            "failed_testcases": [],
            "missing_expected_tests": list(expected_tests),
        }

    testcases = list(root.iter("testcase"))
    total = len(testcases)
    failed_cases: list[str] = []
    error_cases: list[str] = []
    skipped_cases: list[str] = []
    executed_cases: list[str] = []
    passed_cases: list[str] = []

    for tc in testcases:
        cname = str(tc.attrib.get("classname") or "").strip()
        tname = str(tc.attrib.get("name") or "").strip()
        full_id = f"{cname}::{tname}" if cname else tname
        if tc.find("skipped") is not None:
            skipped_cases.append(full_id)
            continue
        executed_cases.append(full_id)
        if tc.find("failure") is not None:
            failed_cases.append(full_id)
        elif tc.find("error") is not None:
            error_cases.append(full_id)
        else:
            passed_cases.append(full_id)

    executed = len(executed_cases)
    passed = len(passed_cases)
    failed = len(failed_cases)
    errors = len(error_cases)
    skipped = len(skipped_cases)

    missing_expected: list[str] = []
    for req in expected_tests:
        if not any(req in tc_id for tc_id in passed_cases):
            missing_expected.append(str(req))

    ok = (
        executed >= max(1, int(expected_min_executed))
        and failed == 0
        and errors == 0
        and passed == executed
        and not missing_expected
        and (allow_skipped or skipped == 0)
    )
    return {
        "schema_version": SCHEMA_VERSION,
        "kind": "pytest_report",
        "status": "ok" if ok else "fail",
        "total": total,
        "executed": executed,
        "passed": passed,
        "failed": failed,
        "errors": errors,
        "skipped": skipped,
        "executed_testcases": executed_cases,
        "skipped_testcases": skipped_cases,
        "failed_testcases": failed_cases + error_cases,
        "missing_expected_tests": missing_expected,
    }


def build_release_qualification_plan(
    *,
    repo_root: Path = REPO_ROOT,
    models_root: Path = DEFAULT_MODELS_ROOT,
    dataset_path: Path = DEFAULT_DATASET_PATH,
    output_dir: Path = DEFAULT_OUTPUT_DIR,
    models: Sequence[str] | None = None,
    waves: Sequence[int] | None = None,
    model_dir_overrides: Mapping[str, Path] | None = None,
    checkpoint_receipts: Mapping[str, Path] | None = None,
    gpus: Sequence[int] | str | None = None,
    require_gpu_authorization: bool = False,
    python_bin: str = "python",
) -> dict[str, Any]:
    """Build the complete 4-wave release qualification schedule and checkpoint inventory."""
    root = repo_root.resolve()
    selected_ids = list(RELEASE_MODELS_BY_ID) if not models else list(models)
    for mid in selected_ids:
        if mid not in ALL_RELEASE_SPECS_BY_ID:
            raise ValueError(
                f"Unknown model_id {mid!r}; valid: {', '.join(ALL_RELEASE_SPECS_BY_ID)}"
            )
    selected_waves = [1, 2, 3, 4] if not waves else sorted(set(int(w) for w in waves))
    for w in selected_waves:
        if w not in WAVE_NAMES:
            raise ValueError(f"Invalid wave {w!r}; valid waves are 1, 2, 3, 4")

    gpu_auth_mode = "explicit"
    try:
        assigned_gpus = resolve_authorized_gpus(gpus, allow_unassigned=False)
    except ValueError:
        if require_gpu_authorization:
            raise
        assigned_gpus = resolve_authorized_gpus(gpus, allow_unassigned=True)
        gpu_auth_mode = "dry_run_placeholder"
    assigned_gpus_csv = ",".join(str(g) for g in assigned_gpus)

    inventory = scan_checkpoints(
        models_root,
        models=selected_ids,
        model_dir_overrides=model_dir_overrides,
        checkpoint_receipts=checkpoint_receipts,
    )
    impact = its.analyze_all_models(root)
    jobs: list[dict[str, Any]] = []
    incompatible_selections: list[dict[str, Any]] = []

    def _rel_to_output(path: Path) -> str:
        try:
            return path.relative_to(output_dir).as_posix()
        except ValueError:
            return path.name

    def _add_job(
        *,
        job_id: str,
        wave: int,
        kind: str,
        model_id: str,
        gpus_required: int,
        nnodes: int,
        requires_checkpoint: bool,
        command: list[str],
        artifact_json: Path,
        extra: dict[str, Any] | None = None,
    ) -> None:
        ckpt_info = inventory.get(model_id)
        ckpt_status = ckpt_info["status"] if ckpt_info else STATUS_MISSING_CHECKPOINT
        job_status = STATUS_PLANNED
        checkpoint_errors: list[str] = []
        if requires_checkpoint:
            if ckpt_status == STATUS_MISSING_CHECKPOINT:
                job_status = STATUS_MISSING_CHECKPOINT
            elif ckpt_status != "PRESENT":
                job_status = STATUS_FAIL
                checkpoint_errors = list(ckpt_info.get("verification_errors") or ()) or [
                    f"checkpoint verification failed (status={ckpt_status})"
                ]
        entry: dict[str, Any] = {
            "job_id": job_id,
            "wave": wave,
            "wave_name": WAVE_NAMES[wave],
            "kind": kind,
            "model_id": model_id,
            "gpus_required": int(gpus_required),
            "nnodes": int(nnodes),
            "requires_checkpoint": bool(requires_checkpoint),
            "checkpoint_path": ckpt_info["checkpoint_path"] if ckpt_info else None,
            "status": job_status,
            "command_argv": list(command),
            "command": _join_cmd(command),
            "artifact_json": str(artifact_json),
            "artifact_relpath": _rel_to_output(artifact_json),
        }
        if checkpoint_errors:
            entry["checkpoint_errors"] = checkpoint_errors
        if extra:
            entry.update(extra)
        jobs.append(entry)

    # ------------------------------------------------------------------
    # Wave 1: Layer 1 GPU pytest + 7/7 tiny lifecycle + 7-model kbench
    #         (--tier fast + --canary-plus1; NEVER --tier full; explicit --gpus)
    # ------------------------------------------------------------------
    if 1 in selected_waves:
        non_lifecycle_marked = [
            f
            for f in impact.layer1_marked_gpu_files
            if f != "tests/verl/test_e2e_tiny_model_lifecycle.py"
        ]
        if non_lifecycle_marked:
            marked_junit = output_dir / "wave1" / "layer1_gpu_pytest_marked.junit.xml"
            _add_job(
                job_id="w1_layer1_gpu_pytest_marked",
                wave=1,
                kind="layer1_gpu_pytest",
                model_id="all",
                gpus_required=1,
                nnodes=1,
                requires_checkpoint=False,
                command=[
                    python_bin,
                    "-m",
                    "pytest",
                    "-m",
                    "gpu and not full and not e2e",
                    f"--junitxml={marked_junit}",
                    *non_lifecycle_marked,
                ],
                artifact_json=output_dir / "wave1" / "layer1_gpu_pytest_marked.json",
                extra={
                    "junit_xml": str(marked_junit),
                    "junit_xml_relpath": _rel_to_output(marked_junit),
                    "expected_min_executed": 1,
                    "expected_tests": [],
                },
            )
        if impact.layer1_cuda_guarded_files:
            guarded_junit = output_dir / "wave1" / "layer1_gpu_pytest_guarded.junit.xml"
            _add_job(
                job_id="w1_layer1_gpu_pytest_guarded",
                wave=1,
                kind="layer1_gpu_pytest",
                model_id="all",
                gpus_required=1,
                nnodes=1,
                requires_checkpoint=False,
                command=[
                    python_bin,
                    "-m",
                    "pytest",
                    "-m",
                    "not full and not e2e",
                    f"--junitxml={guarded_junit}",
                    *impact.layer1_cuda_guarded_files,
                ],
                artifact_json=output_dir / "wave1" / "layer1_gpu_pytest_guarded.json",
                extra={
                    "junit_xml": str(guarded_junit),
                    "junit_xml_relpath": _rel_to_output(guarded_junit),
                    "expected_min_executed": 1,
                    "expected_tests": [],
                },
            )

        for mid in selected_ids:
            spec = ALL_RELEASE_SPECS_BY_ID[mid]
            lc_junit = output_dir / "wave1" / f"lifecycle_{mid}.junit.xml"
            expected_lc_tests = [
                f"test_e2e_tiny_model_lifecycle[{spec.tiny_spec_name}]",
                f"test_tiny_model_no_silent_eager_fallback[{spec.tiny_spec_name}]",
            ]
            _add_job(
                job_id=f"w1_lifecycle_{mid}",
                wave=1,
                kind="tiny_lifecycle",
                model_id=mid,
                gpus_required=1,
                nnodes=1,
                requires_checkpoint=False,
                command=[
                    python_bin,
                    "-m",
                    "pytest",
                    "-m",
                    "gpu and full",
                    f"--junitxml={lc_junit}",
                    "tests/verl/test_e2e_tiny_model_lifecycle.py",
                    "-k",
                    spec.tiny_spec_name,
                ],
                artifact_json=output_dir / "wave1" / f"lifecycle_{mid}.json",
                extra={
                    "junit_xml": str(lc_junit),
                    "junit_xml_relpath": _rel_to_output(lc_junit),
                    "expected_min_executed": 2,
                    "expected_tests": expected_lc_tests,
                },
            )

        for mid in selected_ids:
            spec = ALL_RELEASE_SPECS_BY_ID[mid]
            k_matrix = resolve_expected_kernel_campaign_matrix(
                spec.campaign_config, repo_root=root
            )
            fast_root = output_dir / "wave1" / f"kbench_fast_{mid}"
            _add_job(
                job_id=f"w1_kbench_fast_{mid}",
                wave=1,
                kind="kernel_benchmark_fast",
                model_id=mid,
                gpus_required=len(assigned_gpus),
                nnodes=1,
                requires_checkpoint=False,
                command=[
                    python_bin,
                    "-m",
                    "tools.kernel_benchmark",
                    "campaign",
                    "--config",
                    spec.campaign_config,
                    "--tier",
                    "fast",
                    "--gpus",
                    assigned_gpus_csv,
                    "--runs-dir",
                    str(fast_root / "runs"),
                    "--manifests-dir",
                    str(fast_root / "manifests"),
                    "--results-dir",
                    str(fast_root / "results"),
                    "--report-output",
                    str(fast_root / "report.md"),
                ],
                artifact_json=fast_root / "results" / "summary.json",
                extra={
                    "runs_dir": str(fast_root / "runs"),
                    "assigned_gpus": list(assigned_gpus),
                    "campaign_config": spec.campaign_config,
                    "expected_families": list(k_matrix["expected_families"]),
                    "expected_total_cells": int(k_matrix["expected_total_cells"]),
                    "matrix_fingerprint": str(k_matrix["matrix_fingerprint"]),
                    "expected_workload": str(k_matrix["canonical_workload"]),
                },
            )
            plus1_root = output_dir / "wave1" / f"kbench_plus1_{mid}"
            _add_job(
                job_id=f"w1_kbench_plus1_{mid}",
                wave=1,
                kind="kernel_benchmark_canary_plus1",
                model_id=mid,
                gpus_required=len(assigned_gpus),
                nnodes=1,
                requires_checkpoint=False,
                command=[
                    python_bin,
                    "-m",
                    "tools.kernel_benchmark",
                    "campaign",
                    "--config",
                    spec.campaign_config,
                    "--canary-plus1",
                    "--gpus",
                    assigned_gpus_csv,
                    "--runs-dir",
                    str(plus1_root / "runs"),
                    "--manifests-dir",
                    str(plus1_root / "manifests"),
                    "--results-dir",
                    str(plus1_root / "results"),
                    "--report-output",
                    str(plus1_root / "report.md"),
                ],
                artifact_json=plus1_root / "results" / "summary.json",
                extra={
                    "runs_dir": str(plus1_root / "runs"),
                    "assigned_gpus": list(assigned_gpus),
                    "campaign_config": spec.campaign_config,
                    "expected_families": list(k_matrix["expected_families"]),
                    "expected_total_pairs": int(k_matrix["expected_total_canary_pairs"]),
                    "matrix_fingerprint": str(k_matrix["matrix_fingerprint"]),
                    "expected_workload": str(k_matrix["canonical_workload"]),
                },
            )

    # ------------------------------------------------------------------
    # Wave 2: Standalone vLLM 0-ULP (canonical suite + mandatory B=1..512 concurrency suite)
    # ------------------------------------------------------------------
    if 2 in selected_waves:
        from tools.bench_vllm_standalone import SUITE_CASES as _VLLM_SUITE_CASES

        concurrency_cases = [str(c["case_id"]) for c in _VLLM_SUITE_CASES["concurrency"]]
        for mid in selected_ids:
            spec = ALL_RELEASE_SPECS_BY_ID[mid]
            ckpt = inventory[mid]["checkpoint_path"] or str(
                models_root / spec.checkpoint_dir_names[0]
            )
            out_json = output_dir / "wave2" / f"vllm_{mid}.json"
            cmd = [
                python_bin,
                "tools/bench_vllm_standalone.py",
                "--model-profile",
                spec.bench_model_profile,
                "--model",
                ckpt,
                "--arm",
                spec.vllm_arm,
                "--suite",
                spec.vllm_suite,
                "--tp",
                str(spec.vllm_tp),
                "--check-zero-ulp",
                "--json",
                str(out_json),
                *spec.vllm_extra_args,
            ]

            if spec.vllm_suite in _VLLM_SUITE_CASES:
                planned_cases = [str(c["case_id"]) for c in _VLLM_SUITE_CASES[spec.vllm_suite]]
            else:
                extra_list = list(spec.vllm_extra_args)

                def _arg_val(flag: str, default: int) -> int:
                    if flag in extra_list:
                        idx = extra_list.index(flag)
                        if idx + 1 < len(extra_list):
                            return int(extra_list[idx + 1])
                    return default

                planned_cases = [
                    f"bs{_arg_val('--batch-size', 96)}_p{_arg_val('--prompt-len', 1024)}_g{_arg_val('--gen-len', 256)}"
                ]
            _add_job(
                job_id=f"w2_vllm_{mid}",
                wave=2,
                kind="vllm_standalone",
                model_id=mid,
                gpus_required=spec.vllm_tp,
                nnodes=1,
                requires_checkpoint=True,
                command=cmd,
                artifact_json=out_json,
                extra={
                    "tp": spec.vllm_tp,
                    "arm": spec.vllm_arm,
                    "vllm_suite": spec.vllm_suite,
                    "vllm_cases": planned_cases,
                },
            )

            # Mandatory independent B=1..512 shared-engine concurrency sweep job (P1-14).
            conc_json = output_dir / "wave2" / f"vllm_{mid}_concurrency.json"
            conc_cmd = [
                python_bin,
                "tools/bench_vllm_standalone.py",
                "--model-profile",
                spec.bench_model_profile,
                "--model",
                ckpt,
                "--arm",
                spec.vllm_arm,
                "--suite",
                "concurrency",
                "--tp",
                str(spec.vllm_tp),
                "--check-zero-ulp",
                "--json",
                str(conc_json),
            ]
            _add_job(
                job_id=f"w2_vllm_{mid}_concurrency",
                wave=2,
                kind="vllm_standalone",
                model_id=mid,
                gpus_required=spec.vllm_tp,
                nnodes=1,
                requires_checkpoint=True,
                command=conc_cmd,
                artifact_json=conc_json,
                extra={
                    "tp": spec.vllm_tp,
                    "arm": spec.vllm_arm,
                    "vllm_suite": "concurrency",
                    "vllm_cases": list(concurrency_cases),
                },
            )

    # ------------------------------------------------------------------
    # Wave 3 (8-GPU models) & Wave 4 (32-GPU giant models): SFT + RL
    # ------------------------------------------------------------------
    for wave_num, topo_class in ((3, "8gpu"), (4, "32gpu_giant")):
        if wave_num not in selected_waves:
            continue
        for mid in selected_ids:
            spec = ALL_RELEASE_SPECS_BY_ID[mid]
            if spec.topology_class != topo_class:
                incompatible_selections.append(
                    {
                        "model_id": mid,
                        "wave": wave_num,
                        "model_topology": spec.topology_class,
                        "wave_topology": topo_class,
                        "reason": (
                            f"model {mid!r} ({spec.topology_class}) has no applicable jobs "
                            f"in Wave {wave_num} ({topo_class})"
                        ),
                    }
                )
                continue
            ckpt = inventory[mid]["checkpoint_path"] or str(
                models_root / spec.checkpoint_dir_names[0]
            )
            sft_json = output_dir / f"wave{wave_num}" / f"sft_{mid}.json"
            sft_cmd = [
                "torchrun",
                f"--nnodes={spec.sft_nnodes}",
                f"--nproc_per_node={spec.sft_nproc_per_node}",
            ]
            if spec.sft_nnodes > 1:
                sft_cmd.extend(
                    [
                        "--node_rank=${NODE_RANK:?NODE_RANK required for multi-node launch}",
                        "--rdzv_backend=c10d",
                        "--rdzv_endpoint=${MASTER_ADDR:?MASTER_ADDR required}:${MASTER_PORT:-29500}",
                    ]
                )
            sft_cmd.extend(
                [
                    "tools/bench_veomni_train_standalone.py",
                    "--model-profile",
                    spec.bench_model_profile,
                    "--model",
                    ckpt,
                    "--arm",
                    spec.sft_arm,
                    "--nnodes",
                    str(spec.sft_nnodes),
                    "--ep-sizes",
                    str(spec.sft_ep_size),
                    "--seq-len",
                    str(spec.sft_seq_len),
                    "--tokens-per-gpu",
                    str(spec.sft_tokens_per_gpu),
                    "--dataset-path",
                    str(dataset_path),
                    "--warmup-iters",
                    str(spec.sft_warmup_iters),
                    "--bench-iters",
                    str(spec.sft_bench_iters),
                    "--include-optimizer-step"
                    if spec.sft_include_optimizer_step
                    else "--no-include-optimizer-step",
                    "--profile-breakdown",
                    "--profile-memory",
                    "--json",
                    str(sft_json),
                ]
            )
            if spec.sft_fsdp_cpu_offload:
                sft_cmd.append("--fsdp-cpu-offload")
            if spec.sft_extra_args:
                sft_cmd.extend(spec.sft_extra_args)
            sft_job_id = f"w{wave_num}_sft_{mid}"
            sft_extra: dict[str, Any] = {
                "steps": spec.sft_steps,
                "warmup_iters": spec.sft_warmup_iters,
                "bench_iters": spec.sft_bench_iters,
                "include_optimizer_step": spec.sft_include_optimizer_step,
                "arm": spec.sft_arm,
                "ep_size": spec.sft_ep_size,
                "seq_len": spec.sft_seq_len,
                "tokens_per_gpu": spec.sft_tokens_per_gpu,
                "fsdp_cpu_offload": spec.sft_fsdp_cpu_offload,
            }
            if spec.sft_nnodes > 1:
                sft_extra["multinode_launch_contract"] = {
                    "required_env": ["NODE_RANK", "MASTER_ADDR"],
                    "optional_env": ["MASTER_PORT"],
                    "rdzv_backend": "c10d",
                }
            _add_job(
                job_id=sft_job_id,
                wave=wave_num,
                kind="sft_standalone",
                model_id=mid,
                gpus_required=spec.sft_nnodes * spec.sft_nproc_per_node,
                nnodes=spec.sft_nnodes,
                requires_checkpoint=True,
                command=sft_cmd,
                artifact_json=sft_json,
                extra=sft_extra,
            )

            rl_out_dir = output_dir / f"wave{wave_num}" / f"rl_{mid}"
            rl_json = rl_out_dir / "rl_gate1_artifact.json"
            rl_cmd = [
                python_bin,
                "-m",
                "entry.rl.main",
                "launch",
                "--recipe",
                spec.rl_recipe,
                "--arm",
                spec.rl_arm,
                "--model-path",
                ckpt,
                "--output-dir",
                str(rl_out_dir),
                "--gate1-artifact",
                str(rl_json),
                "--set",
                f"trainer.total_training_steps={spec.rl_steps}",
            ]
            for ov in spec.rl_extra_overrides:
                rl_cmd.extend(["--set", ov])
            _add_job(
                job_id=f"w{wave_num}_rl_{mid}",
                wave=wave_num,
                kind="rl_smoke",
                model_id=mid,
                gpus_required=spec.rl_nnodes * 8,
                nnodes=spec.rl_nnodes,
                requires_checkpoint=True,
                command=rl_cmd,
                artifact_json=rl_json,
                extra={
                    "steps": spec.rl_steps,
                    "arm": spec.rl_arm,
                    "recipe": spec.rl_recipe,
                    "depends_on": [sft_job_id],
                },
            )

    missing_models = [
        mid for mid, info in inventory.items() if info["status"] == STATUS_MISSING_CHECKPOINT
    ]
    invalid_models = [
        mid for mid, info in inventory.items() if info["status"] == STATUS_INVALID_CHECKPOINT
    ]
    return {
        "schema_version": SCHEMA_VERSION,
        "generated_at_utc": datetime.now(timezone.utc).isoformat(),
        "repo_root": str(root),
        "models_root": str(models_root),
        "dataset_path": str(dataset_path),
        "output_dir": str(output_dir),
        "assigned_gpus": list(assigned_gpus),
        "gpu_authorization": gpu_auth_mode,
        "selected_models": selected_ids,
        "selected_waves": selected_waves,
        "empty_plan": len(jobs) == 0,
        "incompatible_selections": incompatible_selections,
        "hard_exit_gates": {
            "zero_ulp_required": True,
            "degradations_must_be_empty": True,
            "allocator_oom_retries_must_be_zero": True,
            "steady_jitter_max_ratio": STEADY_JITTER_MAX_RATIO,
            "hbm_headroom_warn_gib": HBM_HEADROOM_WARN_GIB,
            "vllm_engine_init_warn_s": VLLM_ENGINE_INIT_WARN_S,
            "vllm_engine_init_regression_rel_pct": VLLM_ENGINE_INIT_REGRESSION_REL_PCT,
            "no_tier_full_in_wave1": True,
            "sft_mfu_6n_2250_min_pct": DEFAULT_SFT_MFU_MIN_PCT,
            "sft_warmup_iters": RELEASE_SFT_WARMUP_ITERS,
            "sft_bench_iters": RELEASE_SFT_BENCH_ITERS,
            "sft_total_steps": RELEASE_SFT_TOTAL_STEPS,
            "sft_include_optimizer_step": True,
            "sft_mfu_allowlist": {
                k: {
                    "min_mfu_pct": float(v["min_mfu_pct"]),
                    "rationale": str(v["rationale"]),
                }
                for k, v in SFT_MFU_ALLOWLIST.items()
            },
            "history_regression_thresholds": {
                "kernel_canary_plus1_max_ratio": KERNEL_CANARY_PLUS1_HARD_MAX_RATIO,
                "kernel_geomean_regression_rel_pct": KERNEL_GEOMEAN_REGRESSION_REL_PCT,
                "sft_mfu_drop_pp": SFT_MFU_REGRESSION_DROP_PP,
                "sft_mfu_drop_rel_pct": SFT_MFU_REGRESSION_DROP_REL_PCT,
                "vllm_tok_s_drop_rel_pct": VLLM_TOK_S_REGRESSION_DROP_REL_PCT,
                "rl_med_step_s_slowdown_rel_pct": RL_STEP_S_REGRESSION_SLOWDOWN_REL_PCT,
                "peak_hbm_jump_rel_pct": PEAK_HBM_REGRESSION_JUMP_REL_PCT,
            },
        },
        "checkpoint_inventory": inventory,
        "missing_checkpoints": missing_models,
        "invalid_checkpoints": invalid_models,
        "wave_summary": {
            WAVE_NAMES[w]: {
                "wave": w,
                "total_jobs": sum(1 for j in jobs if j["wave"] == w),
                "planned_jobs": sum(
                    1 for j in jobs if j["wave"] == w and j["status"] == STATUS_PLANNED
                ),
                "missing_checkpoint_jobs": sum(
                    1
                    for j in jobs
                    if j["wave"] == w and j["status"] == STATUS_MISSING_CHECKPOINT
                ),
                "invalid_checkpoint_jobs": sum(
                    1
                    for j in jobs
                    if j["wave"] == w and j.get("checkpoint_errors")
                ),
            }
            for w in selected_waves
        },
        "jobs": jobs,
    }


def _is_finite_number(val: Any) -> bool:
    return (
        isinstance(val, (int, float))
        and not isinstance(val, bool)
        and math.isfinite(float(val))
    )


def _validate_vllm_parity_obj(
    p_obj: Mapping[str, Any] | None,
    *,
    case_id: str | None = None,
) -> tuple[bool | None, list[str]]:
    """Fail-closed validation of one vLLM ``zero_ulp_parity`` dict (P0-4 / R2-P0-3)."""
    if not isinstance(p_obj, Mapping):
        return None, ["missing zero_ulp_parity object"]
    reasons: list[str] = []
    passed = p_obj.get("passed")
    if passed is not True:
        reasons.append(f"zero_ulp_parity.passed={passed!r} (must be True)")

    tok_mism = p_obj.get("token_id_mismatches")
    if tok_mism is not None:
        if isinstance(tok_mism, bool) or not isinstance(tok_mism, int) or tok_mism != 0:
            reasons.append(f"zero_ulp_parity.token_id_mismatches={tok_mism!r} != 0")

    lp_mism = p_obj.get("logprob_bit_mismatches")
    if lp_mism is not None:
        if isinstance(lp_mism, bool) or not isinstance(lp_mism, int) or lp_mism != 0:
            reasons.append(f"zero_ulp_parity.logprob_bit_mismatches={lp_mism!r} != 0")

    samples = p_obj.get("samples_checked")
    if samples is None or isinstance(samples, bool) or not isinstance(samples, int) or samples <= 0:
        reasons.append(f"zero_ulp_parity.samples_checked={samples!r} must be a positive int")

    trunc = p_obj.get("truncated_samples")
    if trunc is not None:
        if isinstance(trunc, bool) or not isinstance(trunc, int) or trunc != 0:
            reasons.append(f"zero_ulp_parity.truncated_samples={trunc!r} != 0")

    checked = p_obj.get("tokens_checked")
    if checked is None:
        checked = p_obj.get("checked_tokens")
    expected = p_obj.get("expected_checked_tokens")

    if checked is None or isinstance(checked, bool) or not isinstance(checked, int) or checked <= 0:
        reasons.append(
            f"zero_ulp_parity.tokens_checked={checked!r} must be a positive int"
        )

    if expected is not None:
        if isinstance(expected, bool) or not isinstance(expected, int) or expected <= 0:
            reasons.append(f"zero_ulp_parity.expected_checked_tokens={expected!r} must be > 0")
        elif isinstance(checked, int) and not isinstance(checked, bool) and checked != expected:
            reasons.append(
                f"zero_ulp_parity checked_tokens={checked} != expected_checked_tokens={expected}"
            )

    gen_len = p_obj.get("gen_len")
    resolved_gen_len: int | None = None
    if isinstance(gen_len, int) and not isinstance(gen_len, bool) and gen_len > 0:
        resolved_gen_len = int(gen_len)
    elif case_id:
        m_gen = _CASE_GEN_LEN_RE.search(case_id)
        if m_gen is not None:
            resolved_gen_len = int(m_gen.group(1))
    if (
        resolved_gen_len is not None
        and isinstance(samples, int)
        and not isinstance(samples, bool)
        and samples > 0
        and isinstance(checked, int)
        and not isinstance(checked, bool)
    ):
        exact_expected = int(samples) * resolved_gen_len
        if checked != exact_expected:
            reasons.append(
                f"zero_ulp_parity tokens_checked={checked} != samples_checked*gen_len={exact_expected}"
                + (f" for case {case_id!r}" if case_id else "")
            )

    if reasons:
        return False, reasons
    return True, []


def _extract_zero_ulp_ok(payload: Mapping[str, Any]) -> bool | None:
    """Conservatively combine ALL present 0-ULP parity and diff signals (P0-3/P0-4)."""
    if str(payload.get("status", "")).strip().lower() == "parity_failed":
        return False

    checks: list[bool] = []

    if "gate1_passed" in payload:
        checks.append(payload["gate1_passed"] is True)
    if "bitwise_mismatch_token_count" in payload:
        bm = payload["bitwise_mismatch_token_count"]
        checks.append(isinstance(bm, int) and not isinstance(bm, bool) and bm == 0)
    if "zero_ulp_ok" in payload:
        checks.append(payload["zero_ulp_ok"] is True)
    if "zero_ulp_pass" in payload:
        checks.append(payload["zero_ulp_pass"] is True)
    for diff_key in ("trajectory_diff_max", "rollout_probs_diff_max", "diff_max"):
        if diff_key in payload and payload[diff_key] is not None:
            dv = payload[diff_key]
            checks.append(_is_finite_number(dv) and float(dv) == 0.0)
    if "trajectory_mismatch_steps" in payload and payload["trajectory_mismatch_steps"] is not None:
        tms = payload["trajectory_mismatch_steps"]
        if isinstance(tms, int) and not isinstance(tms, bool):
            checks.append(tms == 0)
        elif isinstance(tms, list):
            checks.append(len(tms) == 0)
        else:
            checks.append(False)
    if "mismatches" in payload and payload["mismatches"] is not None:
        mm = payload["mismatches"]
        checks.append(isinstance(mm, int) and not isinstance(mm, bool) and mm == 0)

    # Standalone vLLM single-arm schema: top-level zero_ulp_parity
    top_parity = payload.get("zero_ulp_parity")
    if isinstance(top_parity, Mapping):
        p_ok, _ = _validate_vllm_parity_obj(
            top_parity,
            case_id=str(payload.get("case_id") or "") or None,
        )
        if p_ok is not None:
            checks.append(p_ok)

    # Standalone vLLM --arm both / suite schema
    cases = payload.get("cases")
    if isinstance(cases, list) and cases:
        case_checks: list[bool] = []
        for entry in cases:
            if not isinstance(entry, Mapping):
                case_checks.append(False)
                continue
            arms_map = entry.get("arms")
            if not isinstance(arms_map, Mapping):
                case_checks.append(False)
                continue
            inv_arm_rep: Mapping[str, Any] | None = None
            for pref in ("invariant_fp8", "invariant"):
                if isinstance(arms_map.get(pref), Mapping):
                    inv_arm_rep = arms_map[pref]
                    break
            if inv_arm_rep is None:
                case_checks.append(False)
                continue
            if str(inv_arm_rep.get("status", "")).strip().lower() == "parity_failed":
                case_checks.append(False)
                continue
            p_ok, _ = _validate_vllm_parity_obj(
                inv_arm_rep.get("zero_ulp_parity"),
                case_id=str(entry.get("case_id") or "") or None,
            )
            if p_ok is True:
                case_checks.append(True)
            else:
                case_checks.append(False)
        if case_checks:
            checks.append(all(case_checks))

    if not checks:
        return None
    return all(checks)


def _extract_degradations(
    payload: Mapping[str, Any],
    *,
    extra_sources: Sequence[Mapping[str, Any]] = (),
) -> list[Any] | None:
    """Return collected degradations list, or ``None`` when degradation telemetry is absent (P1-9)."""
    out: list[Any] = []
    present = False

    def _consume_deg(src: Mapping[str, Any]) -> None:
        nonlocal present
        if "degradations" in src and isinstance(src.get("degradations"), list):
            present = True
            out.extend(src["degradations"])

    _consume_deg(payload)
    for extra in extra_sources:
        if isinstance(extra, Mapping):
            _consume_deg(extra)

    cases = payload.get("cases")
    if isinstance(cases, list) and cases:
        arm_present_flags: list[bool] = []
        for entry in cases:
            if not isinstance(entry, Mapping):
                continue
            arms_map = entry.get("arms")
            if not isinstance(arms_map, Mapping):
                continue
            inv_arm = None
            for pref in ("invariant_fp8", "invariant"):
                if isinstance(arms_map.get(pref), Mapping):
                    inv_arm = arms_map[pref]
                    break
            if inv_arm is not None:
                if "degradations" in inv_arm and isinstance(inv_arm.get("degradations"), list):
                    arm_present_flags.append(True)
                    out.extend(inv_arm["degradations"])
                else:
                    arm_present_flags.append(False)
        if arm_present_flags:
            if all(arm_present_flags):
                present = True
            elif not ("degradations" in payload and isinstance(payload.get("degradations"), list)):
                # At least one invariant case omitted degradations and top-level did not supply it.
                return None

    points = payload.get("points")
    if isinstance(points, list):
        for pt in points:
            if isinstance(pt, Mapping) and isinstance(pt.get("degradations"), list):
                present = True
                out.extend(pt["degradations"])

    if not present:
        return None
    return out


def _extract_oom_retries(
    payload: Mapping[str, Any],
    *,
    stderr_text: str = "",
    extra_sources: Sequence[Mapping[str, Any]] = (),
) -> int | None:
    """Return allocator OOM retry count, or ``None`` when retry telemetry is completely absent (P1-9)."""
    total = 0
    found = False

    def _consume_retry_fields(src: Mapping[str, Any]) -> bool:
        nonlocal total, found
        local_found = False
        for key in (
            "allocator_oom_retries",
            "oom_retries",
            "num_alloc_retries",
            "cuda_allocator_retries",
        ):
            val = src.get(key)
            if val is not None and not isinstance(val, bool):
                total = max(total, int(val))
                found = True
                local_found = True
        # R2-P1-6: Nonzero cuda_ooms always fails closed, but cuda_ooms=0 alone
        # cannot substitute for missing allocator_oom_retries evidence.
        for oom_key in ("num_ooms", "cuda_ooms", "allocator_ooms"):
            val = src.get(oom_key)
            if val is not None and not isinstance(val, bool) and int(val) > 0:
                total = max(total, int(val))
                found = True
                local_found = True
        return local_found

    _consume_retry_fields(payload)
    for extra in extra_sources:
        if isinstance(extra, Mapping):
            _consume_retry_fields(extra)

    # Check SFT points[*] and profile_breakdowns[*].memory_profile
    points = payload.get("points")
    if isinstance(points, list):
        for pt in points:
            if isinstance(pt, Mapping):
                _consume_retry_fields(pt)

    breakdowns = payload.get("profile_breakdowns")
    if isinstance(breakdowns, list):
        nested_retries = 0
        nested_found = False
        for bd in breakdowns:
            if not isinstance(bd, Mapping):
                continue
            mp = bd.get("memory_profile")
            if isinstance(mp, Mapping):
                retry_v = mp.get("cuda_allocator_retries")
                if retry_v is None:
                    retry_v = mp.get("num_alloc_retries")
                oom_v = mp.get("cuda_ooms")
                if oom_v is None:
                    oom_v = mp.get("num_ooms")
                if retry_v is not None and not isinstance(retry_v, bool):
                    nested_found = True
                    nested_retries += int(retry_v)
                if oom_v is not None and not isinstance(oom_v, bool) and int(oom_v) > 0:
                    nested_found = True
                    nested_retries += int(oom_v)
        if nested_found:
            found = True
            total = max(total, nested_retries)

    # Check vLLM cases[*].arms[*]
    cases = payload.get("cases")
    if isinstance(cases, list) and cases:
        arm_retry_present: list[bool] = []
        for entry in cases:
            if not isinstance(entry, Mapping):
                continue
            arms_map = entry.get("arms")
            if not isinstance(arms_map, Mapping):
                continue
            inv_arm = None
            for pref in ("invariant_fp8", "invariant"):
                if isinstance(arms_map.get(pref), Mapping):
                    inv_arm = arms_map[pref]
                    break
            if inv_arm is not None:
                arm_retry_present.append(_consume_retry_fields(inv_arm))
        if arm_retry_present and not all(arm_retry_present):
            has_top = any(
                payload.get(k) is not None and not isinstance(payload.get(k), bool)
                for k in ("allocator_oom_retries", "oom_retries", "num_alloc_retries", "cuda_allocator_retries")
            )
            if not has_top and total == 0:
                found = False

    # Independent second line of defense: scan captured stderr for CUDA caching-allocator OOM retries.
    if stderr_text:
        stderr_hits = sum(
            1
            for line in stderr_text.splitlines()
            if "CUDACachingAllocator.cpp" in line and ("retry" in line.lower() or "oom" in line.lower())
        )
        if stderr_hits > 0:
            found = True
            total = max(total, stderr_hits)

    return total if found else None


def _is_positive_number(val: Any) -> bool:
    return (
        isinstance(val, (int, float))
        and not isinstance(val, bool)
        and math.isfinite(float(val))
        and float(val) > 0.0
    )


def validate_history_record(
    record: Mapping[str, Any],
    *,
    source_label: str = "history record",
) -> dict[str, Any]:
    """Validate one append-only JSONL performance history record."""
    if not isinstance(record, Mapping):
        raise ValueError(f"{source_label}: expected JSON object, got {type(record).__name__}")
    missing = [k for k in REQUIRED_HISTORY_FIELDS if k not in record]
    if missing:
        raise ValueError(f"{source_label}: missing required field(s): {missing}")

    date_val = str(record["date"]).strip()
    if not _DATE_RE.match(date_val):
        raise ValueError(f"{source_label}: invalid date {date_val!r} (expected YYYY-MM-DD)")

    stage_val = canonicalize_history_stage(str(record["stage"]))
    if stage_val not in VALID_HISTORY_STAGES:
        raise ValueError(
            f"{source_label}: invalid stage {record['stage']!r} (expected one of {VALID_HISTORY_STAGES})"
        )

    for str_key in ("version", "commit", "model", "workload", "experiment_ref", "comment"):
        val = record[str_key]
        if not isinstance(val, str) or not val.strip():
            raise ValueError(f"{source_label}: field {str_key!r} must be a non-empty string")
        val_lower = val.lower()
        for forbidden in _INTERNAL_PATH_TOKENS:
            if forbidden in val_lower:
                raise ValueError(
                    f"{source_label}: field {str_key!r} contains forbidden internal path {forbidden!r}"
                )

    metrics = record["metrics"]
    if not isinstance(metrics, Mapping) or not metrics:
        raise ValueError(f"{source_label}: field 'metrics' must be a non-empty JSON object")
    clean_metrics: dict[str, Any] = {}
    for mk, mv in metrics.items():
        if not isinstance(mv, (int, float, bool)):
            raise ValueError(
                f"{source_label}: metric {mk!r} must be numeric or bool, got {type(mv).__name__}"
            )
        clean_metrics[str(mk)] = mv

    # Enforce stage-required metric keys so incomplete half-records never enter the ledger.
    if stage_val == "kernel":
        has_gm = any(
            k.startswith("gm_") and _is_positive_number(v) for k, v in clean_metrics.items()
        )
        has_canary = _is_positive_number(clean_metrics.get("canary_plus1_max_ratio"))
        if not has_gm or not has_canary:
            raise ValueError(
                f"{source_label}: stage 'kernel' requires at least one positive 'gm_*' metric "
                f"and positive 'canary_plus1_max_ratio' (got keys={sorted(clean_metrics)})"
            )
    elif stage_val == "inference":
        if not _is_positive_number(clean_metrics.get("steady_gen_tok_s")):
            raise ValueError(
                f"{source_label}: stage 'inference' requires positive 'steady_gen_tok_s' "
                f"(got keys={sorted(clean_metrics)})"
            )
    elif stage_val == "sft":
        if not _is_positive_number(clean_metrics.get("mfu_6n_2250")):
            raise ValueError(
                f"{source_label}: stage 'sft' requires positive 'mfu_6n_2250' "
                f"(got keys={sorted(clean_metrics)})"
            )
    elif stage_val == "rl":
        if not _is_positive_number(clean_metrics.get("med_step_s")):
            raise ValueError(
                f"{source_label}: stage 'rl' requires positive 'med_step_s' "
                f"(got keys={sorted(clean_metrics)})"
            )

    gate_eligible_raw = record.get("gate_eligible", True)
    if not isinstance(gate_eligible_raw, bool):
        raise ValueError(
            f"{source_label}: field 'gate_eligible' must be a bool, got {type(gate_eligible_raw).__name__}"
        )
    gate_eligible = bool(gate_eligible_raw)
    ineligible_reason_raw = record.get("gate_ineligible_reason")
    ineligible_reason: str | None = None
    if ineligible_reason_raw is not None:
        if not isinstance(ineligible_reason_raw, str) or not ineligible_reason_raw.strip():
            raise ValueError(
                f"{source_label}: field 'gate_ineligible_reason' must be a non-empty string"
            )
        reason_lower = ineligible_reason_raw.lower()
        for forbidden in _INTERNAL_PATH_TOKENS:
            if forbidden in reason_lower:
                raise ValueError(
                    f"{source_label}: field 'gate_ineligible_reason' contains forbidden internal path {forbidden!r}"
                )
        ineligible_reason = ineligible_reason_raw.strip()
    if not gate_eligible and not ineligible_reason:
        raise ValueError(
            f"{source_label}: records with gate_eligible=False must provide non-empty 'gate_ineligible_reason'"
        )

    # Consistency guard: records violating current hard gates cannot be marked gate_eligible=True.
    if gate_eligible:
        if stage_val == "sft" and int(clean_metrics.get("oom_retries") or 0) != 0:
            raise ValueError(
                f"{source_label}: SFT record with oom_retries={clean_metrics['oom_retries']} != 0 "
                "must set gate_eligible=False"
            )
        if stage_val == "inference" and clean_metrics.get("zero_ulp_ok") is False:
            raise ValueError(
                f"{source_label}: inference record with zero_ulp_ok=False must set gate_eligible=False"
            )
        if stage_val == "rl" and clean_metrics.get("diff_max") is not None and float(clean_metrics["diff_max"]) != 0.0:
            raise ValueError(
                f"{source_label}: RL record with diff_max != 0.0 must set gate_eligible=False"
            )
        if (
            stage_val == "kernel"
            and _is_positive_number(clean_metrics.get("canary_plus1_max_ratio"))
            and float(clean_metrics["canary_plus1_max_ratio"]) > KERNEL_CANARY_PLUS1_HARD_MAX_RATIO
        ):
            raise ValueError(
                f"{source_label}: kernel record with canary_plus1_max_ratio > "
                f"{KERNEL_CANARY_PLUS1_HARD_MAX_RATIO} must set gate_eligible=False"
            )

    out_rec: dict[str, Any] = {
        "date": date_val,
        "version": record["version"].strip(),
        "commit": record["commit"].strip(),
        "model": record["model"].strip(),
        "stage": stage_val,
        "workload": record["workload"].strip(),
        "metrics": clean_metrics,
        "experiment_ref": record["experiment_ref"].strip(),
        "comment": record["comment"].strip(),
        "gate_eligible": gate_eligible,
    }
    if ineligible_reason is not None:
        out_rec["gate_ineligible_reason"] = ineligible_reason
    return out_rec


def load_model_history(
    model_id: str,
    *,
    history_dir: Path = DEFAULT_HISTORY_DIR,
) -> list[dict[str, Any]]:
    """Load append-only JSONL history records for one model from ``<history_dir>/<model>.jsonl``."""
    jsonl_path = Path(history_dir) / f"{model_id}.jsonl"
    if not jsonl_path.is_file():
        return []
    records: list[dict[str, Any]] = []
    for line_no, raw_line in enumerate(jsonl_path.read_text(encoding="utf-8").splitlines(), start=1):
        stripped = raw_line.strip()
        if not stripped:
            continue
        parsed = json.loads(stripped)
        rec = validate_history_record(parsed, source_label=f"{jsonl_path}:{line_no}")
        if rec["model"] != model_id:
            raise ValueError(
                f"{jsonl_path}:{line_no}: record model {rec['model']!r} != file model {model_id!r}"
            )
        records.append(rec)
    return records


def load_history_ledger(
    history_dir: Path | None = None,
    *,
    models: Sequence[str] | None = None,
) -> dict[str, list[dict[str, Any]]]:
    """Load per-model append-only JSONL history ledgers under ``history_dir``."""
    root = DEFAULT_HISTORY_DIR if history_dir is None else Path(history_dir)
    if not root.is_dir():
        raise FileNotFoundError(f"Qualification history directory not found: {root}")
    target_models: list[str]
    if models is not None:
        target_models = list(models)
    else:
        seen = list(RELEASE_MODELS_BY_ID.keys())
        for p in sorted(root.glob("*.jsonl")):
            if p.stem not in seen:
                seen.append(p.stem)
        target_models = seen
    return {mid: load_model_history(mid, history_dir=root) for mid in target_models}


def _normalize_kernel_family_short_name(raw_family: str, model_id: str) -> str:
    """Strip leading ``<model_id>_`` or ``gm_`` prefix from a campaign family name."""
    name = str(raw_family).strip()
    if name.startswith("gm_"):
        name = name[3:]
    prefix = f"{model_id}_"
    if model_id and name.startswith(prefix) and len(name) > len(prefix):
        name = name[len(prefix) :]
    return name


def synthesize_wave1_kernel_payload(
    job: Mapping[str, Any],
    *,
    search_roots: Sequence[Path] = (),
    repo_root: Path = REPO_ROOT,
) -> dict[str, Any] | None:
    """Synthesize a unified Wave 1 payload from real ``kbench`` campaign outputs with 100% TOML coverage.

    Enumerates the complete expected enabled families, supported fast cells, and
    ``+1`` canary pairs directly from the model's campaign TOML (P0-6) and attaches
    the matrix/baseline/decode-ladder fingerprint (P1-20). Any missing family,
    missing supported cell, or missing canary pair fails closed.
    """
    kind = str(job.get("kind", ""))
    if kind not in ("kernel_benchmark_fast", "kernel_benchmark_canary_plus1"):
        return None
    model_id = str(job.get("model_id", ""))
    spec = ALL_RELEASE_SPECS_BY_ID.get(model_id)
    campaign_cfg = job.get("campaign_config") or (spec.campaign_config if spec is not None else None)
    expected_matrix: dict[str, Any] | None = None
    if campaign_cfg:
        expected_matrix = resolve_expected_kernel_campaign_matrix(
            str(campaign_cfg), repo_root=repo_root
        )

    roots: list[Path] = []
    if job.get("runs_dir"):
        roots.append(Path(str(job["runs_dir"])))
    if job.get("artifact_json"):
        art = Path(str(job["artifact_json"]))
        roots.append(art.parent.parent / "runs")
        roots.append(art.parent.parent)
    roots.extend(Path(r) for r in search_roots)

    seen_dirs: set[Path] = set()
    existing_roots: list[Path] = []
    for root in roots:
        try:
            resolved = root.resolve()
        except OSError:
            continue
        if resolved not in seen_dirs and resolved.is_dir():
            seen_dirs.add(resolved)
            existing_roots.append(resolved)

    if not existing_roots:
        return None

    target_name = (
        "fast_l0_summary.json"
        if kind == "kernel_benchmark_fast"
        else "canary_plus1_report.json"
    )
    found_files: list[Path] = []
    seen_files: set[Path] = set()
    for root in existing_roots:
        for cand in sorted(root.rglob(target_name)):
            rc = cand.resolve()
            if rc not in seen_files and rc.is_file():
                seen_files.add(rc)
                found_files.append(rc)

    if not found_files:
        return None

    expected_families = (
        list(expected_matrix["expected_families"]) if expected_matrix is not None else []
    )
    matrix_fp = (
        str(expected_matrix["matrix_fingerprint"]) if expected_matrix is not None else None
    )
    canonical_workload = (
        str(expected_matrix["canonical_workload"])
        if expected_matrix is not None
        else "tier=fast|canary_plus1"
    )

    if kind == "kernel_benchmark_fast":
        family_geomeans: dict[str, float] = {}
        families_detail: dict[str, dict[str, Any]] = {}
        total_cells = 0
        total_done = 0
        total_failed = 0
        all_passed = True
        degradations_all: list[Any] = []
        oom_retries_max = 0

        for fpath in found_files:
            try:
                data = json.loads(fpath.read_text(encoding="utf-8"))
            except json.JSONDecodeError:
                all_passed = False
                total_failed += 1
                continue
            if not isinstance(data, Mapping):
                all_passed = False
                total_failed += 1
                continue

            if isinstance(data.get("degradations"), list):
                degradations_all.extend(data["degradations"])
            if data.get("allocator_oom_retries") is not None and not isinstance(
                data.get("allocator_oom_retries"), bool
            ):
                oom_retries_max = max(oom_retries_max, int(data["allocator_oom_retries"]))

            raw_fam = str(data.get("family") or fpath.parent.name)
            short_fam = _normalize_kernel_family_short_name(raw_fam, model_id)
            src_fp = data.get("matrix_fingerprint")
            fp_mismatch = bool(
                matrix_fp is not None
                and isinstance(src_fp, str)
                and src_fp.strip()
                and src_fp.strip() != matrix_fp
            )
            expected_cell_ids = (
                list(expected_matrix["expected_cells_by_family"].get(raw_fam, ()))
                if expected_matrix is not None
                else []
            )
            expected_cell_set = set(expected_cell_ids)
            cells = data.get("cells") if isinstance(data.get("cells"), list) else []
            ratio_by_cell_id: dict[str, float] = {}
            duplicate_cell_ids: set[str] = set()
            extra_cell_ids: set[str] = set()
            cell_failures = 0
            has_partial_validation = bool(data.get("partial_validation") is True)
            for cell in cells:
                if not isinstance(cell, Mapping):
                    cell_failures += 1
                    continue
                if cell.get("partial_validation") is True or str(cell.get("validation", "")).strip().lower() == "partial":
                    has_partial_validation = True
                    cell_failures += 1
                    continue
                if str(cell.get("status", "")) != "diagnostic_complete" or cell.get("error"):
                    cell_failures += 1
                    continue
                cid = cell.get("cell_id")
                r = cell.get("ratio")
                if isinstance(cid, str) and cid and _is_positive_number(r):
                    if expected_cell_set and cid not in expected_cell_set:
                        # R2-P1-15: Never mix extra non-canonical cells into canonical geomean.
                        extra_cell_ids.add(cid)
                        continue
                    if cid in ratio_by_cell_id:
                        # R3-P0-11: Duplicate cell_ids must fail coverage and never skew geomean.
                        duplicate_cell_ids.add(cid)
                        cell_failures += 1
                        continue
                    ratio_by_cell_id[cid] = float(r)
                else:
                    cell_failures += 1

            complete_cell_ids = set(ratio_by_cell_id.keys())
            ratios = list(ratio_by_cell_id.values())
            missing_cell_ids = (
                sorted(expected_cell_set - complete_cell_ids)
                if expected_cell_set
                else []
            )

            fam_expected = len(expected_cell_ids) if expected_cell_ids else int(
                data.get("expected_cells")
                if data.get("expected_cells") is not None
                else (
                    data.get("expected_total_cells")
                    if data.get("expected_total_cells") is not None
                    else (data.get("total_cells") if data.get("total_cells") is not None else len(cells))
                )
            )
            fam_total = int(data.get("total_cells") if data.get("total_cells") is not None else len(cells))
            fam_done = (
                len(complete_cell_ids)
                if cells
                else int(
                    data.get("done_cells")
                    if data.get("done_cells") is not None
                    else (data.get("collected_cells") or 0)
                )
            )
            fam_failed = max(int(data.get("failed_cells") or 0), cell_failures)
            reported_missing = data.get("missing_cells")
            reported_stale = data.get("stale_cells")
            has_reported_missing = isinstance(reported_missing, list) and len(reported_missing) > 0
            has_reported_stale = isinstance(reported_stale, list) and len(reported_stale) > 0
            fam_cov_complete = bool(
                data.get("coverage_complete", True) is not False
                and data.get("campaign_coverage_complete", True) is not False
                and not fp_mismatch
                and not missing_cell_ids
                and not extra_cell_ids
                and not duplicate_cell_ids
                and not has_reported_missing
                and not has_reported_stale
                and not has_partial_validation
                and fam_done >= fam_expected
                and fam_expected > 0
            )
            fam_passed = bool(
                data.get("passed", True) is not False
                and fam_cov_complete
                and not fp_mismatch
                and not duplicate_cell_ids
                and not has_partial_validation
                and fam_failed == 0
                and fam_done > 0
                and fam_done == fam_total
            )
            if not fam_passed:
                all_passed = False

            total_cells += fam_total
            total_done += fam_done
            total_failed += fam_failed

            gm_val: float | None = None
            if ratios:
                gm_val = round(
                    math.exp(sum(math.log(v) for v in ratios) / len(ratios)),
                    4,
                )
                family_geomeans[short_fam] = gm_val

            families_detail[raw_fam] = {
                "short_family": short_fam,
                "geomean": gm_val,
                "expected_cells": fam_expected,
                "total_cells": fam_total,
                "done_cells": fam_done,
                "failed_cells": fam_failed,
                "missing_cells_count": len(missing_cell_ids),
                "missing_cells_sample": missing_cell_ids[:5],
                "extra_cells_count": len(extra_cell_ids),
                "extra_cells_sample": sorted(extra_cell_ids)[:5],
                "duplicate_cells_count": len(duplicate_cell_ids),
                "matrix_fingerprint_mismatch": fp_mismatch,
                "partial_validation": has_partial_validation,
                "coverage_complete": fam_cov_complete,
                "passed": fam_passed,
            }

        missing_families = [f for f in expected_families if f not in families_detail]
        expected_total_cells = (
            int(expected_matrix["expected_total_cells"])
            if expected_matrix is not None
            else total_cells
        )
        coverage_complete = bool(
            not missing_families
            and families_detail
            and all(bool(d["coverage_complete"]) for d in families_detail.values())
            and total_done >= expected_total_cells
            and expected_total_cells > 0
        )
        ok = bool(
            all_passed
            and coverage_complete
            and total_failed == 0
            and total_done > 0
            and len(family_geomeans) >= len(expected_families)
        )
        any_partial = any(bool(d.get("partial_validation")) for d in families_detail.values())
        any_fp_mismatch = any(
            bool(d.get("matrix_fingerprint_mismatch")) for d in families_detail.values()
        )
        extra_cells_total = sum(int(d.get("extra_cells_count") or 0) for d in families_detail.values())
        return {
            "schema_version": SCHEMA_VERSION,
            "synthesized_from": "fast_l0_summary.json",
            "model_id": model_id,
            "workload": canonical_workload,
            "matrix_fingerprint": None if any_fp_mismatch else matrix_fp,
            "matrix_fingerprint_mismatch": any_fp_mismatch,
            "status": "ok" if ok else "fail",
            "passed": ok,
            "expected_families": expected_families,
            "missing_families": missing_families,
            "total_families": len(families_detail),
            "expected_total_cells": expected_total_cells,
            "total_cells": total_cells,
            "done_cells": total_done,
            "collected_cells": total_done,
            "failed_cells": total_failed,
            "extra_cells_count": extra_cells_total,
            "partial_validation": any_partial,
            "coverage_complete": coverage_complete,
            "family_geomeans": family_geomeans,
            "families": families_detail,
            "degradations": degradations_all,
            "allocator_oom_retries": oom_retries_max,
        }

    # kernel_benchmark_canary_plus1
    families_detail = {}
    max_ratios: list[float] = []
    total_checked = 0
    total_passed_pairs = 0
    total_failed_pairs = 0
    all_passed = True
    degradations_all = []
    oom_retries_max = 0

    for fpath in found_files:
        try:
            data = json.loads(fpath.read_text(encoding="utf-8"))
        except json.JSONDecodeError:
            all_passed = False
            total_failed_pairs += 1
            continue
        if not isinstance(data, Mapping):
            all_passed = False
            total_failed_pairs += 1
            continue

        if isinstance(data.get("degradations"), list):
            degradations_all.extend(data["degradations"])
        if data.get("allocator_oom_retries") is not None and not isinstance(
            data.get("allocator_oom_retries"), bool
        ):
            oom_retries_max = max(oom_retries_max, int(data["allocator_oom_retries"]))

        raw_fam = str(data.get("family") or fpath.parent.name)
        expected_pair_ids = (
            list(expected_matrix["expected_canary_pairs_by_family"].get(raw_fam, ()))
            if expected_matrix is not None
            else []
        )

        fam_max = data.get("max_ratio")
        rows = data.get("results")
        missing_pair_ids: list[str] = []
        row_failed = 0
        if isinstance(rows, list):
            passed_pair_ids: set[str] = set()
            row_ratios: list[float] = []
            for row in rows:
                if not isinstance(row, Mapping):
                    row_failed += 1
                    continue
                pid = row.get("pair_id")
                r = row.get("ratio")
                if row.get("ok") is True and _is_positive_number(r) and isinstance(pid, str) and pid:
                    passed_pair_ids.add(pid)
                    row_ratios.append(float(r))
                else:
                    row_failed += 1
            if expected_pair_ids:
                missing_pair_ids = sorted(set(expected_pair_ids) - passed_pair_ids)
            if not _is_positive_number(fam_max) and row_ratios:
                fam_max = max(row_ratios)

        fam_expected_pairs = (
            len(expected_pair_ids)
            if expected_pair_ids
            else int(data.get("total_pairs") or data.get("checked") or 0)
        )
        fam_checked = int(data.get("checked") or 0)
        fam_passed_pairs = int(data.get("passed_pairs") or 0)
        fam_failed_pairs = max(int(data.get("failed_pairs") or 0), row_failed)
        sub_rc = data.get("subprocess_returncode")
        sub_rc_bad = (
            sub_rc is not None
            and (isinstance(sub_rc, bool) or not isinstance(sub_rc, int) or sub_rc != 0)
        )
        sub_timed_out = bool(
            data.get("subprocess_timed_out") is True or data.get("timed_out") is True
        )
        sub_err_present = bool(data.get("subprocess_error"))
        sub_ok = not (sub_rc_bad or sub_timed_out or sub_err_present)
        if not sub_ok:
            fam_failed_pairs = max(fam_failed_pairs, 1)
        fam_cov_complete = bool(
            sub_ok
            and not missing_pair_ids
            and fam_expected_pairs > 0
            and fam_checked >= fam_expected_pairs
            and fam_passed_pairs >= fam_expected_pairs
        )
        fam_passed = bool(
            sub_ok
            and data.get("passed") is True
            and fam_cov_complete
            and fam_failed_pairs == 0
            and fam_checked > 0
            and _is_positive_number(fam_max)
        )
        if not fam_passed:
            all_passed = False

        total_checked += fam_checked
        total_passed_pairs += fam_passed_pairs
        total_failed_pairs += fam_failed_pairs

        if _is_positive_number(fam_max):
            max_ratios.append(float(fam_max))

        families_detail[raw_fam] = {
            "passed": fam_passed,
            "expected_pairs": fam_expected_pairs,
            "checked": fam_checked,
            "passed_pairs": fam_passed_pairs,
            "failed_pairs": fam_failed_pairs,
            "missing_pairs_count": len(missing_pair_ids),
            "missing_pairs_sample": missing_pair_ids[:5],
            "coverage_complete": fam_cov_complete,
            "max_ratio": round(float(fam_max), 4) if _is_positive_number(fam_max) else None,
        }

    missing_families = [f for f in expected_families if f not in families_detail]
    expected_total_pairs = (
        int(expected_matrix["expected_total_canary_pairs"])
        if expected_matrix is not None
        else total_checked
    )
    coverage_complete = bool(
        not missing_families
        and families_detail
        and all(bool(d["coverage_complete"]) for d in families_detail.values())
        and total_passed_pairs >= expected_total_pairs
        and expected_total_pairs > 0
    )
    overall_max = round(max(max_ratios), 4) if max_ratios else None
    ok = bool(
        all_passed
        and coverage_complete
        and total_failed_pairs == 0
        and total_checked > 0
        and overall_max is not None
    )
    return {
        "schema_version": SCHEMA_VERSION,
        "synthesized_from": "canary_plus1_report.json",
        "model_id": model_id,
        "workload": canonical_workload,
        "matrix_fingerprint": matrix_fp,
        "status": "ok" if ok else "fail",
        "passed": ok,
        "expected_families": expected_families,
        "missing_families": missing_families,
        "total_families": len(families_detail),
        "expected_total_pairs": expected_total_pairs,
        "checked_pairs": total_checked,
        "passed_pairs": total_passed_pairs,
        "failed_pairs": total_failed_pairs,
        "coverage_complete": coverage_complete,
        "canary_plus1_max_ratio": overall_max,
        "families": families_detail,
        "degradations": degradations_all,
        "allocator_oom_retries": oom_retries_max,
    }


def _extract_kernel_metrics(
    payload: Mapping[str, Any],
    *,
    model_id: str = "",
) -> dict[str, float]:
    """Extract ``canary_plus1_max_ratio`` and family geomean ratios (``gm_*``) from kernel summaries."""
    out: dict[str, float] = {}
    for key in ("canary_plus1_max_ratio", "plus1_max_ratio", "max_ratio"):
        v = payload.get(key)
        if isinstance(v, (int, float)) and not isinstance(v, bool):
            out["canary_plus1_max_ratio"] = float(v)
            break

    # Direct flat gm_* keys (e.g. gm_attention, gm_moe, gm_rms_norm)
    for k, v in payload.items():
        if str(k).startswith("gm_") and isinstance(v, (int, float)) and not isinstance(v, bool):
            short = _normalize_kernel_family_short_name(str(k), model_id)
            out[f"gm_{short}"] = float(v)

    # Nested family_geomeans dict: {"attention": 0.33, ...} or {"gm_attention": 0.33}
    fgm = payload.get("family_geomeans")
    if isinstance(fgm, Mapping):
        for fk, fv in fgm.items():
            if isinstance(fv, (int, float)) and not isinstance(fv, bool):
                short = _normalize_kernel_family_short_name(str(fk), model_id)
                out.setdefault(f"gm_{short}", float(fv))

    # Nested families map/list from campaign summary JSONs
    families = payload.get("families")
    canary_maxes: list[float] = []
    if isinstance(families, Mapping):
        for fname, finfo in families.items():
            if not isinstance(finfo, Mapping):
                continue
            for gm_key in ("geomean", "ratio_geomean", "ratio_gm", "gm"):
                gv = finfo.get(gm_key)
                if isinstance(gv, (int, float)) and not isinstance(gv, bool):
                    short = _normalize_kernel_family_short_name(str(fname), model_id)
                    out.setdefault(f"gm_{short}", float(gv))
                    break
            for cm_key in ("canary_plus1_max_ratio", "max_ratio"):
                cv = finfo.get(cm_key)
                if isinstance(cv, (int, float)) and not isinstance(cv, bool):
                    canary_maxes.append(float(cv))
                    break
    elif isinstance(families, list):
        for finfo in families:
            if not isinstance(finfo, Mapping):
                continue
            fname = finfo.get("family") or finfo.get("name")
            if fname:
                for gm_key in ("geomean", "ratio_geomean", "ratio_gm", "gm"):
                    gv = finfo.get(gm_key)
                    if isinstance(gv, (int, float)) and not isinstance(gv, bool):
                        short = _normalize_kernel_family_short_name(str(fname), model_id)
                        out.setdefault(f"gm_{short}", float(gv))
                        break
            for cm_key in ("canary_plus1_max_ratio", "max_ratio"):
                cv = finfo.get(cm_key)
                if isinstance(cv, (int, float)) and not isinstance(cv, bool):
                    canary_maxes.append(float(cv))
                    break

    if "canary_plus1_max_ratio" not in out and canary_maxes:
        out["canary_plus1_max_ratio"] = max(canary_maxes)
    return out


def _resolve_vllm_tp(payload: Mapping[str, Any], job: Mapping[str, Any]) -> int | None:
    engine_kw = payload.get("engine_kwargs")
    ek_tp = engine_kw.get("tensor_parallel_size") if isinstance(engine_kw, Mapping) else None
    spec = ALL_RELEASE_SPECS_BY_ID.get(str(job.get("model_id", "")))
    tp_raw = (
        payload.get("tp")
        or payload.get("tp_size")
        or payload.get("tensor_parallel_size")
        or ek_tp
        or job.get("tp")
        or (spec.vllm_tp if spec is not None else None)
    )
    return int(tp_raw) if tp_raw is not None else None


def _extract_single_case_id_from_payload(
    payload: Mapping[str, Any],
    job: Mapping[str, Any],
) -> str | None:
    """Extract explicit single-case identity from ``payload`` (R2-P0-3: never infer from job)."""
    del job
    if isinstance(payload.get("case_id"), str) and payload["case_id"].strip():
        return payload["case_id"].strip()
    workloads = payload.get("workloads")
    if isinstance(workloads, Mapping):
        ss = workloads.get("steady_state")
        if isinstance(ss, Mapping):
            bs = ss.get("batch_size")
            pl = ss.get("prompt_len")
            gl = ss.get("gen_len")
            if all(isinstance(v, (int, float)) and not isinstance(v, bool) for v in (bs, pl, gl)):
                return f"bs{int(bs)}_p{int(pl)}_g{int(gl)}"
    return None


def _compute_jitter_from_samples(samples: Sequence[Any]) -> float | None:
    vals = [float(x) for x in samples if _is_positive_number(x)]
    if not vals:
        return None
    med = float(statistics.median(vals))
    if med <= 0.0:
        return None
    return round(float(max(vals)) / med, 4)


def _extract_vllm_arm_jitter_and_init(
    arm_rep: Mapping[str, Any] | None,
    *,
    payload: Mapping[str, Any],
    arm_name: str,
) -> tuple[float | None, float | None, float | None]:
    """Extract ``(steady_jitter_ratio, engine_init_s, peak_mem_reserved_gib)`` for one vLLM arm."""
    jitter: float | None = None
    init_s: float | None = None
    reserved_gib: float | None = None

    if isinstance(arm_rep, Mapping):
        if _is_positive_number(arm_rep.get("steady_jitter_ratio")):
            jitter = round(float(arm_rep["steady_jitter_ratio"]), 4)
        st = arm_rep.get("steady_state")
        if jitter is None and isinstance(st, Mapping):
            if _is_positive_number(st.get("jitter_ratio")):
                jitter = round(float(st["jitter_ratio"]), 4)
            elif isinstance(st.get("latencies_s"), Sequence) and not isinstance(st.get("latencies_s"), (str, bytes)):
                jitter = _compute_jitter_from_samples(st["latencies_s"])
            elif _is_positive_number(st.get("max_s")) and _is_positive_number(st.get("median_s")):
                jitter = round(float(st["max_s"]) / float(st["median_s"]), 4)
        if jitter is None and isinstance(arm_rep.get("steady_iter_latencies_s"), Sequence) and not isinstance(
            arm_rep.get("steady_iter_latencies_s"), (str, bytes)
        ):
            jitter = _compute_jitter_from_samples(arm_rep["steady_iter_latencies_s"])

        if _is_positive_number(arm_rep.get("engine_init_s")):
            init_s = round(float(arm_rep["engine_init_s"]), 3)
        for rk in ("peak_mem_reserved_gib", "max_memory_reserved_gib"):
            if _is_positive_number(arm_rep.get(rk)):
                reserved_gib = round(float(arm_rep[rk]), 3)
                break

    if init_s is None:
        init_map = payload.get("engine_init_s_by_arm")
        if isinstance(init_map, Mapping) and _is_positive_number(init_map.get(arm_name)):
            init_s = round(float(init_map[arm_name]), 3)
        elif _is_positive_number(payload.get("engine_init_s")):
            init_s = round(float(payload["engine_init_s"]), 3)

    if reserved_gib is None:
        for rk in ("peak_mem_reserved_gib", "max_memory_reserved_gib"):
            if _is_positive_number(payload.get(rk)):
                reserved_gib = round(float(payload[rk]), 3)
                break

    return jitter, init_s, reserved_gib


def _extract_all_vllm_cases(
    payload: Mapping[str, Any],
    *,
    job: Mapping[str, Any],
) -> list[dict[str, Any]]:
    """Extract all vLLM benchmark case records across multi-case suites and single-case schemas."""
    tp = _resolve_vllm_tp(payload, job)
    spec = ALL_RELEASE_SPECS_BY_ID.get(str(job.get("model_id", "")))
    tier_suffix = f"|tier={spec.workload_tier_tag}" if (spec is not None and spec.workload_tier_tag) else ""
    planned_arm_raw = str(job.get("arm") or "").strip()
    expected_inv_arm: str | None = (
        "invariant"
        if planned_arm_raw in ("both", "invariant")
        else (planned_arm_raw if planned_arm_raw.startswith("invariant") else None)
    )
    default_arm_raw = payload.get("arm") or job.get("arm")
    default_arm = (
        str(default_arm_raw)
        if isinstance(default_arm_raw, str) and default_arm_raw not in ("", "both")
        else "invariant"
    )

    cases = payload.get("cases")
    extracted: list[dict[str, Any]] = []
    if isinstance(cases, list) and cases:
        for entry in cases:
            if not isinstance(entry, Mapping):
                continue
            cid = str(entry["case_id"]) if isinstance(entry.get("case_id"), str) and entry["case_id"] else None
            arms_map = entry.get("arms")
            arm_name = expected_inv_arm or default_arm
            arm_rep: Mapping[str, Any] | None = None
            if isinstance(arms_map, Mapping):
                prefs = (
                    (expected_inv_arm,)
                    if expected_inv_arm is not None
                    else ("invariant_fp8", "invariant")
                )
                for pref in prefs:
                    if isinstance(arms_map.get(pref), Mapping):
                        arm_rep = arms_map[pref]
                        arm_name = pref
                        break
            steady: float | None = None
            ragged: float | None = None
            zero_ulp_ok: bool | None = None
            parity_reasons: list[str] = []
            arm_status: str | None = None
            if arm_rep is not None:
                arm_status = str(arm_rep.get("status", "")).strip().lower() or None
                if isinstance(arm_rep.get("steady_state"), Mapping):
                    v = arm_rep["steady_state"].get("gen_tok_per_s")
                    if _is_finite_number(v):
                        steady = float(v)
                if isinstance(arm_rep.get("ragged_mixed"), Mapping):
                    v = arm_rep["ragged_mixed"].get("gen_tok_per_s")
                    if _is_finite_number(v):
                        ragged = float(v)
                if arm_status == "parity_failed":
                    zero_ulp_ok = False
                    parity_reasons.append(f"arm {arm_name!r} reported status='parity_failed'")
                else:
                    p_ok, p_reasons = _validate_vllm_parity_obj(
                        arm_rep.get("zero_ulp_parity"),
                        case_id=cid,
                    )
                    zero_ulp_ok = p_ok
                    parity_reasons.extend(p_reasons)
            else:
                parity_reasons.append(
                    f"missing expected invariant arm {arm_name!r} in case {cid or '<unnamed>'!r}"
                )
            if steady is None and isinstance(entry.get("comparison"), Mapping):
                v = entry["comparison"].get("invariant_gen_tok_per_s")
                if _is_finite_number(v):
                    steady = float(v)
            jitter, init_s, reserved_gib = _extract_vllm_arm_jitter_and_init(
                arm_rep, payload=payload, arm_name=arm_name
            )
            if jitter is None and isinstance(entry.get("comparison"), Mapping):
                cj = entry["comparison"].get("invariant_steady_jitter_ratio")
                if _is_positive_number(cj):
                    jitter = round(float(cj), 4)
            if init_s is None and isinstance(entry.get("comparison"), Mapping):
                ci = entry["comparison"].get("invariant_engine_init_s")
                if _is_positive_number(ci):
                    init_s = round(float(ci), 3)
            case_tp = tp
            if isinstance(arm_rep, Mapping):
                arm_ek = arm_rep.get("engine_kwargs")
                arm_tp_raw = (
                    arm_rep.get("tp")
                    or arm_rep.get("tp_size")
                    or arm_rep.get("tensor_parallel_size")
                    or (
                        arm_ek.get("tensor_parallel_size")
                        if isinstance(arm_ek, Mapping)
                        else None
                    )
                )
                if isinstance(arm_tp_raw, int) and not isinstance(arm_tp_raw, bool):
                    case_tp = int(arm_tp_raw)
            workload = (
                f"tp={case_tp}|arm={arm_name}|case={cid}{tier_suffix}"
                if (case_tp is not None and cid)
                else (str(payload["workload"]).strip() if isinstance(payload.get("workload"), str) and payload["workload"].strip() else None)
            )
            extracted.append(
                {
                    "case_id": cid,
                    "arm": arm_name,
                    "arm_present": arm_rep is not None,
                    "arm_status": arm_status,
                    "tp": case_tp,
                    "workload": workload,
                    "steady_gen_tok_s": steady,
                    "ragged_gen_tok_s": ragged,
                    "zero_ulp_ok": zero_ulp_ok,
                    "parity_reasons": parity_reasons,
                    "steady_jitter_ratio": jitter,
                    "engine_init_s": init_s,
                    "peak_mem_reserved_gib": reserved_gib,
                }
            )
        if extracted:
            return extracted

    # Flat or single-arm single-case schema (R2-P0-3: require explicit observed arm & case_id).
    steady_raw = payload.get("steady_gen_tok_s")
    if steady_raw is None:
        steady_raw = payload.get("steady_gen_tok_per_s")
    if steady_raw is None and isinstance(payload.get("steady_state"), Mapping):
        steady_raw = payload["steady_state"].get("gen_tok_per_s")

    ragged_raw = payload.get("ragged_gen_tok_s")
    if ragged_raw is None:
        ragged_raw = payload.get("ragged_gen_tok_per_s")
    if ragged_raw is None and isinstance(payload.get("ragged_mixed"), Mapping):
        ragged_raw = payload["ragged_mixed"].get("gen_tok_per_s")

    observed_arm_raw = payload.get("arm")
    observed_arm = (
        str(observed_arm_raw).strip()
        if isinstance(observed_arm_raw, str) and observed_arm_raw.strip()
        else None
    )
    resolved_arm_for_extract = observed_arm or expected_inv_arm or default_arm
    jitter, init_s, reserved_gib = _extract_vllm_arm_jitter_and_init(
        payload, payload=payload, arm_name=resolved_arm_for_extract
    )

    cid = _extract_single_case_id_from_payload(payload, job)
    workload = (
        f"tp={tp}|arm={observed_arm}|case={cid}{tier_suffix}"
        if (tp is not None and cid and observed_arm)
        else None
    )
    top_parity = payload.get("zero_ulp_parity")
    parity_reasons: list[str] = []
    arm_present = True
    if observed_arm is None:
        arm_present = False
        parity_reasons.append("vLLM single-case artifact missing explicit 'arm' field")
    elif observed_arm.lower() in ("stock", "native", "both") or (
        expected_inv_arm is not None and observed_arm != expected_inv_arm
    ):
        arm_present = False
        parity_reasons.append(
            f"vLLM single-case arm={observed_arm!r} does not match expected invariant arm "
            f"{expected_inv_arm or 'invariant*'!r}"
        )
    if cid is None:
        parity_reasons.append("vLLM single-case artifact missing explicit 'case_id' / workloads.steady_state")

    if isinstance(top_parity, Mapping):
        z_ok, p_errs = _validate_vllm_parity_obj(top_parity, case_id=cid)
        parity_reasons.extend(p_errs)
    else:
        z_ok = False
        parity_reasons.append("missing zero_ulp_parity object")
    if not arm_present or cid is None:
        z_ok = False
    top_status = str(payload.get("status", "")).strip().lower() or None
    return [
        {
            "case_id": cid,
            "arm": observed_arm or expected_inv_arm,
            "arm_present": arm_present,
            "arm_status": top_status,
            "tp": tp,
            "workload": workload,
            "steady_gen_tok_s": float(steady_raw) if _is_finite_number(steady_raw) else None,
            "ragged_gen_tok_s": float(ragged_raw) if _is_finite_number(ragged_raw) else None,
            "zero_ulp_ok": z_ok,
            "parity_reasons": parity_reasons,
            "steady_jitter_ratio": jitter,
            "engine_init_s": init_s,
            "peak_mem_reserved_gib": reserved_gib,
        }
    ]


def _extract_vllm_metrics(
    payload: Mapping[str, Any],
    *,
    reference_case: str | None = None,
    job: Mapping[str, Any] | None = None,
) -> tuple[float | None, float | None, str | None, str | None]:
    """Extract ``(steady_gen_tok_s, ragged_gen_tok_s, arm, case_id)`` across vLLM schemas."""
    cases = _extract_all_vllm_cases(payload, job=job or {})
    if not cases:
        return None, None, None, None
    chosen = cases[-1]
    if reference_case:
        for entry in cases:
            if entry.get("case_id") == reference_case:
                chosen = entry
                break
    return (
        chosen["steady_gen_tok_s"],
        chosen["ragged_gen_tok_s"],
        chosen["arm"],
        chosen["case_id"],
    )


def _load_rl_terminal_receipt(rl_out_dir: Path | None) -> dict[str, Any] | None:
    """Load sibling terminal RL completion receipt from ``rl_out_dir`` if present (P0-2)."""
    if rl_out_dir is None or not rl_out_dir.is_dir():
        return None
    for fname in ("rl_terminal_receipt.json", "terminal_receipt.json"):
        cand = rl_out_dir / fname
        if cand.is_file():
            try:
                parsed = json.loads(cand.read_text(encoding="utf-8"))
                if isinstance(parsed, Mapping):
                    return dict(parsed)
            except (OSError, json.JSONDecodeError):
                return {"terminal_status": "invalid_json", "parse_error": str(cand)}
    return None


def _extract_rl_metrics_from_dir(
    rl_out_dir: Path | None,
    *,
    stdout_text: str = "",
    stderr_text: str = "",
) -> dict[str, Any]:
    """Extract RL trajectory timings, HBM, diff_max, step count, and mismatch flags (P0-2/P0-3/P2-2).

    Deduplicates structured step timings by step identity and only uses stdout/log
    fallbacks to fill genuinely missing metric series (preventing P2-2 duplicate
    timing/warmup distortion), while always scanning logs for non-finite diffs and
    ``_RL_GATE1_STEP_MISMATCH`` events.
    """
    step_times_by_step: dict[int, float] = {}
    unkeyed_step_times: list[float] = []
    hbm_vals: list[float] = []
    reserved_vals: list[float] = []
    diff_vals: list[float] = []
    non_finite_diff = False
    step_mismatch_detected = False

    def _consume_record(obj: Mapping[str, Any]) -> None:
        nonlocal non_finite_diff, step_mismatch_detected
        if obj.get("gate1_passed") is False:
            step_mismatch_detected = True
        bm_cnt = obj.get("bitwise_mismatch_token_count")
        if isinstance(bm_cnt, int) and not isinstance(bm_cnt, bool) and bm_cnt > 0:
            step_mismatch_detected = True

        step_id: int | None = None
        for s_key in ("step", "global_step", "training/global_step"):
            sv = obj.get(s_key)
            if isinstance(sv, int) and not isinstance(sv, bool):
                step_id = int(sv)
                break

        sources: list[Mapping[str, Any]] = [obj]
        for sub_key in ("data", "metrics"):
            sub = obj.get(sub_key)
            if isinstance(sub, Mapping):
                sources.append(sub)
                if step_id is None:
                    for s_key in ("step", "global_step", "training/global_step"):
                        sv = sub.get(s_key)
                        if isinstance(sv, int) and not isinstance(sv, bool):
                            step_id = int(sv)
                            break

        step_time_found = False
        for src in sources:
            if not step_time_found:
                for t_key in ("timing_s/step", "med_step_s", "median_step_s", "steady_step_s"):
                    tv = src.get(t_key)
                    if _is_positive_number(tv):
                        if step_id is not None:
                            step_times_by_step[step_id] = float(tv)
                        else:
                            unkeyed_step_times.append(float(tv))
                        step_time_found = True
                        break
            for h_key in ("perf/max_memory_allocated_gb", "peak_hbm_gib", "max_memory_allocated_gib", "peak_mem_alloc_gib"):
                hv = src.get(h_key)
                if _is_positive_number(hv):
                    hbm_vals.append(float(hv))
                    break
            for r_key in ("perf/max_memory_reserved_gb", "peak_mem_reserved_gib", "max_memory_reserved_gib"):
                rv = src.get(r_key)
                if _is_positive_number(rv):
                    reserved_vals.append(float(rv))
                    break
            for d_key in ("training/rollout_probs_diff_max", "rollout_probs_diff_max", "diff_max"):
                if d_key in src and src[d_key] is not None:
                    dv = src[d_key]
                    if _is_finite_number(dv):
                        diff_vals.append(float(dv))
                    else:
                        non_finite_diff = True
                    break

    def _consume_log_text(
        text: str,
        *,
        collect_steps: bool,
        collect_hbm: bool,
        collect_reserved: bool,
        collect_diff: bool,
    ) -> None:
        nonlocal non_finite_diff, step_mismatch_detected
        if not text:
            return
        if _RL_STEP_MISMATCH_RE.search(text):
            step_mismatch_detected = True
        if collect_steps:
            for m in _RL_STEP_TIME_RE.findall(text):
                try:
                    val = float(m)
                except ValueError:
                    continue
                if math.isfinite(val) and val > 0.0:
                    unkeyed_step_times.append(val)
        if collect_hbm:
            for m in _RL_PEAK_HBM_RE.findall(text):
                try:
                    val = float(m)
                except ValueError:
                    continue
                if math.isfinite(val) and val > 0.0:
                    hbm_vals.append(val)
        if collect_reserved:
            for m in _RL_PEAK_HBM_RESERVED_RE.findall(text):
                try:
                    val = float(m)
                except ValueError:
                    continue
                if math.isfinite(val) and val > 0.0:
                    reserved_vals.append(val)
        # Always scan diffs from logs so nonzero or non-finite diffs cannot hide.
        for m in _RL_DIFF_MAX_RE.findall(text):
            try:
                val = float(m)
            except ValueError:
                non_finite_diff = True
                continue
            if not math.isfinite(val):
                non_finite_diff = True
            elif collect_diff or val != 0.0:
                diff_vals.append(val)

    def _ordered_step_times() -> list[float]:
        if step_times_by_step:
            return [step_times_by_step[k] for k in sorted(step_times_by_step)] + list(unkeyed_step_times)
        return list(unkeyed_step_times)

    if rl_out_dir is not None and rl_out_dir.is_dir():
        json_candidates: list[Path] = []
        fl_dir = rl_out_dir / "file_logger"
        if fl_dir.is_dir():
            json_candidates.extend(sorted(fl_dir.rglob("*.jsonl")))
            json_candidates.extend(sorted(fl_dir.rglob("*.json")))
        for fname in ("metrics.jsonl", "trainer_metrics.json", "summary.json"):
            cand = rl_out_dir / fname
            if cand.is_file():
                json_candidates.append(cand)

        seen_paths: set[Path] = set()
        for jpath in json_candidates:
            rp = jpath.resolve()
            if rp in seen_paths or not rp.is_file():
                continue
            seen_paths.add(rp)
            raw_text = rp.read_text(encoding="utf-8", errors="replace")
            if rp.suffix == ".jsonl":
                for line in raw_text.splitlines():
                    stripped = line.strip()
                    if not stripped:
                        continue
                    try:
                        parsed = json.loads(stripped)
                    except json.JSONDecodeError:
                        continue
                    if isinstance(parsed, Mapping):
                        _consume_record(parsed)
            else:
                try:
                    parsed = json.loads(raw_text)
                except json.JSONDecodeError:
                    continue
                if isinstance(parsed, Mapping):
                    _consume_record(parsed)
                elif isinstance(parsed, list):
                    for item in parsed:
                        if isinstance(item, Mapping):
                            _consume_record(item)

        log_candidates: list[Path] = []
        log_candidates.extend(sorted(rl_out_dir.glob("*.log")))
        logs_sub = rl_out_dir / "logs"
        if logs_sub.is_dir():
            log_candidates.extend(sorted(logs_sub.glob("*.log")))
        need_steps = not _ordered_step_times()
        need_hbm = not hbm_vals
        need_reserved = not reserved_vals
        need_diff = not diff_vals
        for lpath in log_candidates:
            if lpath.is_file():
                _consume_log_text(
                    lpath.read_text(encoding="utf-8", errors="replace"),
                    collect_steps=need_steps,
                    collect_hbm=need_hbm,
                    collect_reserved=need_reserved,
                    collect_diff=need_diff,
                )

    need_steps = not _ordered_step_times()
    need_hbm = not hbm_vals
    need_reserved = not reserved_vals
    need_diff = not diff_vals
    if stdout_text:
        _consume_log_text(
            stdout_text,
            collect_steps=need_steps,
            collect_hbm=need_hbm,
            collect_reserved=need_reserved,
            collect_diff=need_diff,
        )
    if stderr_text:
        if _RL_STEP_MISMATCH_RE.search(stderr_text):
            step_mismatch_detected = True

    step_times = _ordered_step_times()
    med_step: float | None = None
    jitter_ratio: float | None = None
    if len(step_times) >= 2:
        steady_steps = step_times[1:]
        med_step = float(statistics.median(steady_steps))
        if med_step > 0.0:
            jitter_ratio = round(float(max(steady_steps)) / med_step, 4)
    elif len(step_times) == 1:
        med_step = float(step_times[0])

    peak_hbm = float(max(hbm_vals)) if hbm_vals else None
    peak_reserved = round(float(max(reserved_vals)), 3) if reserved_vals else None
    diff_max = float(max(diff_vals, key=abs)) if diff_vals else None
    completed_steps_dir: int | None = (
        max(len(step_times_by_step), max(step_times_by_step))
        if step_times_by_step
        else (len(step_times) if step_times else None)
    )
    return {
        "med_step_s": med_step,
        "peak_hbm_gib": peak_hbm,
        "diff_max": diff_max,
        "jitter_ratio": jitter_ratio,
        "peak_mem_reserved_gib": peak_reserved,
        "completed_steps_from_dir": completed_steps_dir,
        "non_finite_diff": non_finite_diff,
        "step_mismatch_detected": step_mismatch_detected,
    }


def _extract_rl_metrics(
    payload: Mapping[str, Any],
    *,
    rl_out_dir: Path | None = None,
    stdout_text: str = "",
    stderr_text: str = "",
    terminal_receipt: Mapping[str, Any] | None = None,
) -> dict[str, Any]:
    """Extract RL trajectory metrics and terminal completion receipt fields (P0-2/P0-3/P2-2).

    Never fabricates ``diff_max=0.0`` when trajectory difference data is absent.
    """
    sources: list[Mapping[str, Any]] = []
    if isinstance(terminal_receipt, Mapping):
        sources.append(terminal_receipt)
    sources.append(payload)

    med_step: float | None = None
    for src in sources:
        for key in ("med_step_s", "median_step_s", "steady_step_s", "step_s"):
            v = src.get(key)
            if _is_positive_number(v):
                med_step = float(v)
                break
        if med_step is not None:
            break

    hbm: float | None = None
    for src in sources:
        for key in ("peak_hbm_gib", "max_memory_allocated_gib", "peak_mem_alloc_gib"):
            v = src.get(key)
            if _is_positive_number(v):
                hbm = float(v)
                break
        if hbm is not None:
            break

    reserved: float | None = None
    for src in sources:
        for key in ("peak_mem_reserved_gib", "max_memory_reserved_gib", "perf/max_memory_reserved_gb"):
            v = src.get(key)
            if _is_positive_number(v):
                reserved = round(float(v), 3)
                break
        if reserved is not None:
            break

    diff_vals: list[float] = []
    non_finite_diff = False
    step_mismatch_detected = False
    for src in sources:
        for key in ("trajectory_diff_max", "diff_max", "rollout_probs_diff_max"):
            if key in src and src[key] is not None:
                v = src[key]
                if _is_finite_number(v):
                    diff_vals.append(float(v))
                else:
                    non_finite_diff = True
        tms = src.get("trajectory_mismatch_steps")
        if tms is not None:
            if isinstance(tms, int) and not isinstance(tms, bool):
                if tms != 0:
                    step_mismatch_detected = True
            elif isinstance(tms, list):
                if len(tms) != 0:
                    step_mismatch_detected = True
            else:
                step_mismatch_detected = True
        if src.get("gate1_passed") is False or src.get("step0_gate1_passed") is False:
            step_mismatch_detected = True
        bm = src.get("bitwise_mismatch_token_count")
        if isinstance(bm, int) and not isinstance(bm, bool) and bm > 0:
            step_mismatch_detected = True
        tmt = src.get("total_mismatch_tokens")
        if isinstance(tmt, int) and not isinstance(tmt, bool) and tmt > 0:
            step_mismatch_detected = True
        tnf = src.get("trajectory_nonfinite_steps")
        if tnf is not None:
            if isinstance(tnf, list) and len(tnf) > 0:
                non_finite_diff = True
            elif isinstance(tnf, int) and not isinstance(tnf, bool) and tnf > 0:
                non_finite_diff = True
            elif not isinstance(tnf, (list, int)):
                non_finite_diff = True

    jitter_ratio: float | None = None
    for src in sources:
        for key in ("step_jitter_ratio", "jitter_ratio"):
            v = src.get(key)
            if _is_positive_number(v):
                jitter_ratio = round(float(v), 4)
                break
        if jitter_ratio is not None:
            break
        steady_seq = src.get("steady_step_latencies_s")
        raw_seq = src.get("step_latencies_s")
        if isinstance(steady_seq, Sequence) and not isinstance(steady_seq, (str, bytes)):
            jitter_ratio = _compute_jitter_from_samples(steady_seq)
        elif isinstance(raw_seq, Sequence) and not isinstance(raw_seq, (str, bytes)):
            vals = [float(x) for x in raw_seq if _is_positive_number(x)]
            if len(vals) >= 2:
                jitter_ratio = _compute_jitter_from_samples(vals[1:])
        else:
            for max_k in ("step_s_max", "max_step_s"):
                mv = src.get(max_k)
                if _is_positive_number(mv) and med_step is not None and med_step > 0.0:
                    jitter_ratio = round(float(mv) / med_step, 4)
                    break
        if jitter_ratio is not None:
            break

    terminal_status: str | None = None
    for src in sources:
        ts = src.get("terminal_status")
        if ts is not None:
            terminal_status = str(ts).strip().lower()
            break

    terminal_returncode: int | None = None
    for src in sources:
        for rk in ("terminal_returncode", "exit_code", "returncode"):
            rv = src.get(rk)
            if isinstance(rv, int) and not isinstance(rv, bool):
                terminal_returncode = int(rv)
                break
        if terminal_returncode is not None:
            break

    completed_steps: int | None = None
    for src in sources:
        cs = src.get("completed_steps")
        if isinstance(cs, int) and not isinstance(cs, bool):
            completed_steps = int(cs)
            break

    target_steps: int | None = None
    for src in sources:
        ts_n = src.get("target_steps")
        if isinstance(ts_n, int) and not isinstance(ts_n, bool):
            target_steps = int(ts_n)
            break

    evaluated_steps: int | None = None
    for src in sources:
        ev_n = src.get("evaluated_steps")
        if isinstance(ev_n, int) and not isinstance(ev_n, bool):
            evaluated_steps = int(ev_n)
            break

    total_valid_tokens: int | None = None
    for src in sources:
        tv_n = src.get("total_valid_tokens")
        if isinstance(tv_n, int) and not isinstance(tv_n, bool):
            total_valid_tokens = int(tv_n)
            break

    trajectory_zero_ulp_ok: bool | None = None
    for src in sources:
        if "trajectory_zero_ulp_ok" in src and isinstance(src.get("trajectory_zero_ulp_ok"), bool):
            if src["trajectory_zero_ulp_ok"] is False:
                trajectory_zero_ulp_ok = False
                break
            if trajectory_zero_ulp_ok is None:
                trajectory_zero_ulp_ok = True

    qualification_ready: bool | None = None
    for src in sources:
        if "qualification_ready" in src and isinstance(src.get("qualification_ready"), bool):
            if src["qualification_ready"] is False:
                qualification_ready = False
                break
            if qualification_ready is None:
                qualification_ready = True

    has_nonfinite_flag = False
    for src in sources:
        if src.get("has_nonfinite_diff") is True:
            has_nonfinite_flag = True
            non_finite_diff = True

    dir_info = _extract_rl_metrics_from_dir(
        rl_out_dir, stdout_text=stdout_text, stderr_text=stderr_text
    )
    if med_step is None:
        med_step = dir_info["med_step_s"]
    if hbm is None:
        hbm = dir_info["peak_hbm_gib"]
    if dir_info["diff_max"] is not None:
        diff_vals.append(float(dir_info["diff_max"]))
    if jitter_ratio is None:
        jitter_ratio = dir_info["jitter_ratio"]
    if reserved is None:
        reserved = dir_info["peak_mem_reserved_gib"]
    if dir_info["non_finite_diff"]:
        non_finite_diff = True
    if dir_info["step_mismatch_detected"]:
        step_mismatch_detected = True

    diff_max = float(max(diff_vals, key=abs)) if diff_vals else None
    return {
        "med_step_s": med_step,
        "peak_hbm_gib": hbm,
        "diff_max": diff_max,
        "jitter_ratio": jitter_ratio,
        "peak_mem_reserved_gib": reserved,
        "terminal_status": terminal_status,
        "terminal_returncode": terminal_returncode,
        "completed_steps": completed_steps,
        "completed_steps_from_dir": dir_info["completed_steps_from_dir"],
        "target_steps": target_steps,
        "evaluated_steps": evaluated_steps,
        "total_valid_tokens": total_valid_tokens,
        "trajectory_zero_ulp_ok": trajectory_zero_ulp_ok,
        "qualification_ready": qualification_ready,
        "has_nonfinite_diff": has_nonfinite_flag or non_finite_diff,
        "non_finite_diff": non_finite_diff,
        "step_mismatch_detected": step_mismatch_detected,
    }


def _extract_sft_health_metrics(
    payload: Mapping[str, Any],
    best_pt: Mapping[str, Any] | None,
    *,
    step_ms_val: float | None,
) -> tuple[float | None, float | None]:
    """Extract ``(jitter_ratio, peak_mem_reserved_gib)`` for the matched SFT point (and breakdowns)."""

    def _point_jitter(src: Mapping[str, Any], fallback_step_ms: float | None) -> float | None:
        step_med = src.get("step_ms_median")
        if not _is_positive_number(step_med):
            step_med = src.get("step_ms")
        if not _is_positive_number(step_med):
            step_med = fallback_step_ms
        step_max = src.get("step_ms_max")
        if _is_positive_number(step_max) and _is_positive_number(step_med):
            return round(float(step_max) / float(step_med), 4)
        lats = src.get("step_latencies_ms")
        if isinstance(lats, Sequence) and not isinstance(lats, (str, bytes)):
            jr = _compute_jitter_from_samples(lats)
            if jr is not None:
                return jr
        for jk in ("step_jitter_ratio", "jitter_ratio"):
            if _is_positive_number(src.get(jk)):
                return round(float(src[jk]), 4)
        return None

    def _point_reserved(src: Mapping[str, Any]) -> float | None:
        for rk in ("peak_mem_reserved_gib", "max_memory_reserved_gib"):
            if _is_positive_number(src.get(rk)):
                return round(float(src[rk]), 3)
        return None

    jitters: list[float] = []
    reserveds: list[float] = []

    if isinstance(best_pt, Mapping):
        pj = _point_jitter(best_pt, step_ms_val)
        if pj is not None:
            jitters.append(pj)
        pr = _point_reserved(best_pt)
        if pr is not None:
            reserveds.append(pr)
    elif isinstance(payload.get("points"), list):
        for pt in payload["points"]:
            if not isinstance(pt, Mapping):
                continue
            if str(pt.get("status", "")).strip().lower() != "ok":
                continue
            pj = _point_jitter(pt, None)
            if pj is not None:
                jitters.append(pj)
            pr = _point_reserved(pt)
            if pr is not None:
                reserveds.append(pr)

    if not jitters:
        pj = _point_jitter(payload, step_ms_val)
        if pj is not None:
            jitters.append(pj)

    if not reserveds:
        pr = _point_reserved(payload)
        if pr is not None:
            reserveds.append(pr)

    if isinstance(payload.get("profile_breakdowns"), list):
        for bd in payload["profile_breakdowns"]:
            if not isinstance(bd, Mapping):
                continue
            mp = bd.get("memory_profile")
            if not isinstance(mp, Mapping):
                continue
            for rk in ("peak_bwd_reserved_gib", "peak_reserved_gib", "peak_mem_reserved_gib"):
                if _is_positive_number(mp.get(rk)):
                    reserveds.append(round(float(mp[rk]), 3))
                    break

    jitter_ratio = round(max(jitters), 4) if jitters else None
    reserved_gib = round(max(reserveds), 3) if reserveds else None
    return jitter_ratio, reserved_gib


def _normalize_sft_mfu_to_2250(
    src: Mapping[str, Any],
    payload: Mapping[str, Any],
) -> tuple[float | None, list[str]]:
    """Compute verified finite 6N MFU normalized strictly to ``2,250 TFLOPS`` (P1-10)."""
    reasons: list[str] = []
    cfg = payload.get("config") if isinstance(payload.get("config"), Mapping) else {}

    for key in (
        "achieved_effective_tflops_per_gpu",
        "mfu_effective_ref_pct",
        "mfu_effective_pct",
        "mfu_6n_2250",
        "mfu_6n_pct",
    ):
        if key in src and src[key] is not None:
            val = src[key]
            if not _is_finite_number(val):
                reasons.append(f"non-finite SFT metric {key}={val!r}")
                return None, reasons

    eff_tflops = src.get("achieved_effective_tflops_per_gpu")
    if eff_tflops is not None:
        if float(eff_tflops) <= 0.0:
            reasons.append(f"non-positive achieved_effective_tflops_per_gpu={eff_tflops!r}")
            return None, reasons
        return round(100.0 * float(eff_tflops) / RELEASE_SFT_PEAK_TFLOPS, 2), reasons

    # Explicit @2250 flat key (or mfu_effective_ref_pct when reference_peak_tflops is known).
    ref_pct = src.get("mfu_effective_ref_pct")
    ref_peak = src.get("reference_peak_tflops")
    if ref_peak is None:
        ref_peak = cfg.get("reference_peak_tflops", payload.get("reference_peak_tflops"))
    if ref_pct is not None and ref_peak is not None:
        if not _is_positive_number(ref_peak):
            reasons.append(f"invalid reference_peak_tflops={ref_peak!r}")
            return None, reasons
        return round(float(ref_pct) * (float(ref_peak) / RELEASE_SFT_PEAK_TFLOPS), 2), reasons

    eff_pct = src.get("mfu_effective_pct")
    if eff_pct is not None:
        pt_peak = src.get("peak_tflops")
        if pt_peak is None:
            pt_peak = cfg.get("peak_tflops", payload.get("peak_tflops"))
        if pt_peak is not None:
            if not _is_positive_number(pt_peak):
                reasons.append(f"invalid peak_tflops={pt_peak!r}")
                return None, reasons
            return round(float(eff_pct) * (float(pt_peak) / RELEASE_SFT_PEAK_TFLOPS), 2), reasons
        return round(float(eff_pct), 2), reasons

    if ref_pct is not None:
        return round(float(ref_pct), 2), reasons

    if src.get("mfu_6n_2250") is not None:
        return round(float(src["mfu_6n_2250"]), 2), reasons

    if src.get("mfu_6n_pct") is not None:
        pt_peak = src.get("peak_tflops") or cfg.get("peak_tflops") or payload.get("peak_tflops")
        if pt_peak is not None:
            if not _is_positive_number(pt_peak):
                reasons.append(f"invalid peak_tflops={pt_peak!r}")
                return None, reasons
            return round(float(src["mfu_6n_pct"]) * (float(pt_peak) / RELEASE_SFT_PEAK_TFLOPS), 2), reasons
        return round(float(src["mfu_6n_pct"]), 2), reasons

    return None, reasons


def _extract_sft_point_metrics(
    payload: Mapping[str, Any],
    *,
    job: Mapping[str, Any] | None = None,
) -> tuple[float | None, float | None, float | None, Mapping[str, Any] | None, list[str]]:
    """Extract ``(mfu_6n_2250, step_ms, peak_hbm_gib, matched_point, point_failure_reasons)`` (P1-10)."""
    job_map = job or {}
    cfg = payload.get("config") if isinstance(payload.get("config"), Mapping) else {}
    point_reasons: list[str] = []

    # Reject random weights, synthetic datasets, or shallow layer overrides on full-model jobs.
    if payload.get("random_weights") is True or cfg.get("random_weights") is True:
        point_reasons.append("SFT report used --random-weights (official checkpoint weights required)")
    ds_path = cfg.get("dataset_path", payload.get("dataset_path"))
    if isinstance(ds_path, str) and ds_path.strip().lower() == "synthetic":
        point_reasons.append("SFT report used synthetic tokens (real dataset required)")
    elif isinstance(cfg, Mapping) and "dataset_path" in cfg and cfg["dataset_path"] is None:
        point_reasons.append("SFT report config.dataset_path is None (real dataset required)")

    spec = ALL_RELEASE_SPECS_BY_ID.get(str(job_map.get("model_id", "")))
    cfg_layers = cfg.get("num_hidden_layers")
    if (
        spec is not None
        and spec.expected_num_hidden_layers is not None
        and cfg_layers is not None
        and int(cfg_layers) != spec.expected_num_hidden_layers
    ):
        point_reasons.append(
            f"SFT report num_hidden_layers={cfg_layers} != expected "
            f"{spec.expected_num_hidden_layers} for {spec.model_id}"
        )

    planned_ckpt = job_map.get("checkpoint_path")
    cfg_model = cfg.get("model")
    if planned_ckpt and isinstance(cfg_model, str) and cfg_model.strip():
        if Path(str(cfg_model)).name != Path(str(planned_ckpt)).name:
            point_reasons.append(
                f"SFT report model={cfg_model!r} does not match planned checkpoint {planned_ckpt!r}"
            )

    planned_warmup = job_map.get("warmup_iters")
    planned_bench = job_map.get("bench_iters")
    if planned_warmup is not None and cfg.get("warmup_iters") is not None:
        if int(cfg["warmup_iters"]) < int(planned_warmup):
            point_reasons.append(
                f"SFT config.warmup_iters={cfg['warmup_iters']} < planned {planned_warmup}"
            )
    if planned_bench is not None and cfg.get("bench_iters") is not None:
        if int(cfg["bench_iters"]) < int(planned_bench):
            point_reasons.append(
                f"SFT config.bench_iters={cfg['bench_iters']} < planned {planned_bench}"
            )

    planned_arm = job_map.get("arm")
    planned_gpus = job_map.get("gpus_required")
    planned_ep = job_map.get("ep_size")
    planned_seq = job_map.get("seq_len")
    planned_tpg = job_map.get("tokens_per_gpu")
    planned_offload = job_map.get("fsdp_cpu_offload")
    planned_opt_step = job_map.get("include_optimizer_step")

    if (
        planned_opt_step is not None
        and "include_optimizer_step" in cfg
        and bool(cfg["include_optimizer_step"]) != bool(planned_opt_step)
    ):
        point_reasons.append(
            f"SFT config.include_optimizer_step={cfg['include_optimizer_step']} != "
            f"planned {planned_opt_step}"
        )

    mfu_val: float | None = None
    step_ms_val = payload.get("step_ms")
    if step_ms_val is None:
        step_ms_val = payload.get("median_step_ms")
    hbm_val = payload.get("peak_hbm_gib")
    if hbm_val is None:
        hbm_val = payload.get("max_memory_allocated_gib")

    matched_pt: Mapping[str, Any] | None = None
    points = payload.get("points")
    if isinstance(points, list):
        if not points:
            point_reasons.append("SFT report points list is empty (0 completed points)")
        matching_candidates: list[Mapping[str, Any]] = []
        for idx, pt in enumerate(points):
            if not isinstance(pt, Mapping):
                point_reasons.append(f"points[{idx}] is not a JSON object")
                continue
            st = str(pt.get("status", "")).strip().lower()
            if st != "ok":
                point_reasons.append(f"points[{idx}] reported status={pt.get('status')!r} (expected 'ok')")
                continue
            nf_loss = pt.get("non_finite_loss_count")
            if isinstance(nf_loss, int) and not isinstance(nf_loss, bool) and nf_loss > 0:
                point_reasons.append(f"points[{idx}] reported non_finite_loss_count={nf_loss}")
                continue
            pt_arm = pt.get("arm") or cfg.get("arm")
            if isinstance(pt_arm, str) and pt_arm.strip().lower().startswith("native"):
                # Native arms can never qualify an invariant release SFT job.
                continue
            if planned_arm and (pt_arm is None or str(pt_arm) != str(planned_arm)):
                continue
            pt_ws = pt.get("world_size") if pt.get("world_size") is not None else cfg.get("world_size")
            if planned_gpus is not None and (pt_ws is None or int(pt_ws) != int(planned_gpus)):
                continue
            pt_fsdp = pt.get("fsdp_size") if pt.get("fsdp_size") is not None else cfg.get("fsdp_size")
            if planned_gpus is not None and pt_fsdp is not None and int(pt_fsdp) != int(planned_gpus):
                continue
            pt_ep = pt.get("ep_size")
            if planned_ep is not None and (pt_ep is None or int(pt_ep) != int(planned_ep)):
                continue
            pt_seq = pt.get("seq_len") if pt.get("seq_len") is not None else cfg.get("seq_len")
            if planned_seq is not None and (pt_seq is None or int(pt_seq) != int(planned_seq)):
                continue
            pt_tpg = pt.get("tokens_per_gpu") if pt.get("tokens_per_gpu") is not None else cfg.get("tokens_per_gpu")
            if planned_tpg is not None and (pt_tpg is None or int(pt_tpg) != int(planned_tpg)):
                continue
            pt_offload = pt.get("fsdp_cpu_offload", cfg.get("fsdp_cpu_offload"))
            if planned_offload is not None and pt_offload is not None and bool(pt_offload) != bool(planned_offload):
                continue
            pt_opt = pt.get("include_optimizer_step", cfg.get("include_optimizer_step"))
            if planned_opt_step is not None:
                if pt_opt is None:
                    continue
                if bool(pt_opt) != bool(planned_opt_step):
                    continue
            matching_candidates.append(pt)

        if points and not matching_candidates:
            point_reasons.append(
                "no passing SFT point matched planned workload "
                f"(arm={planned_arm}, gpus={planned_gpus}, ep={planned_ep}, "
                f"seq={planned_seq}, tok={planned_tpg}, opt_step={planned_opt_step})"
            )
        elif matching_candidates:
            # Select matched point deterministically (preferring exact match; validate every candidate).
            chosen = matching_candidates[0]
            if len(matching_candidates) > 1:
                best_m: float | None = None
                for cand in matching_candidates:
                    cm, _ = _normalize_sft_mfu_to_2250(cand, payload)
                    if cm is not None and (best_m is None or cm > best_m):
                        best_m = cm
                        chosen = cand
            matched_pt = chosen
            if planned_bench is not None and matched_pt.get("iters") is not None:
                if int(matched_pt["iters"]) < int(planned_bench):
                    point_reasons.append(
                        f"matched SFT point completed iters={matched_pt['iters']} < planned bench_iters={planned_bench}"
                    )
            if planned_bench is not None:
                lat_seq = (
                    matched_pt.get("step_latencies_ms")
                    or matched_pt.get("step_times_ms")
                    or matched_pt.get("latencies_ms")
                )
                if isinstance(lat_seq, list) and len(lat_seq) < int(planned_bench):
                    point_reasons.append(
                        f"matched SFT point latency series len={len(lat_seq)} < planned bench_iters={planned_bench}"
                    )
            pt_mfu, mfu_errs = _normalize_sft_mfu_to_2250(matched_pt, payload)
            point_reasons.extend(mfu_errs)
            mfu_val = pt_mfu
            if step_ms_val is None and _is_finite_number(matched_pt.get("step_ms")):
                step_ms_val = float(matched_pt["step_ms"])
            if hbm_val is None and _is_finite_number(matched_pt.get("peak_mem_alloc_gib")):
                hbm_val = float(matched_pt["peak_mem_alloc_gib"])
    else:
        # R2-P1-7 / R2-P1-14: Flat SFT payloads must explicitly declare observed arm,
        # topology, and include_optimizer_step matching the planned release job.
        top_arm = payload.get("arm") or cfg.get("arm")
        if top_arm is None or not str(top_arm).strip():
            if planned_arm:
                point_reasons.append("flat SFT report missing required 'arm' field")
        elif str(top_arm).strip().lower().startswith("native"):
            point_reasons.append(f"SFT report arm={top_arm!r} cannot qualify an invariant job")
        elif planned_arm and str(top_arm) != str(planned_arm):
            point_reasons.append(
                f"SFT report arm={top_arm!r} != planned arm={planned_arm!r}"
            )
        top_ws = payload.get("world_size") if payload.get("world_size") is not None else cfg.get("world_size")
        if planned_gpus is not None:
            if top_ws is None or isinstance(top_ws, bool):
                point_reasons.append(
                    f"flat SFT report missing required 'world_size' (expected {planned_gpus})"
                )
            elif int(top_ws) != int(planned_gpus):
                point_reasons.append(
                    f"flat SFT report world_size={top_ws} != planned gpus={planned_gpus}"
                )
        top_ep = payload.get("ep_size") if payload.get("ep_size") is not None else cfg.get("ep_size")
        if planned_ep is not None:
            if top_ep is None or isinstance(top_ep, bool):
                point_reasons.append(
                    f"flat SFT report missing required 'ep_size' (expected {planned_ep})"
                )
            elif int(top_ep) != int(planned_ep):
                point_reasons.append(
                    f"flat SFT report ep_size={top_ep} != planned ep_size={planned_ep}"
                )
        top_seq = payload.get("seq_len") if payload.get("seq_len") is not None else cfg.get("seq_len")
        if planned_seq is not None:
            if top_seq is None or isinstance(top_seq, bool):
                point_reasons.append(
                    f"flat SFT report missing required 'seq_len' (expected {planned_seq})"
                )
            elif int(top_seq) != int(planned_seq):
                point_reasons.append(
                    f"flat SFT report seq_len={top_seq} != planned seq_len={planned_seq}"
                )
        top_tpg = payload.get("tokens_per_gpu") if payload.get("tokens_per_gpu") is not None else cfg.get("tokens_per_gpu")
        if planned_tpg is not None:
            if top_tpg is None or isinstance(top_tpg, bool):
                point_reasons.append(
                    f"flat SFT report missing required 'tokens_per_gpu' (expected {planned_tpg})"
                )
            elif int(top_tpg) != int(planned_tpg):
                point_reasons.append(
                    f"flat SFT report tokens_per_gpu={top_tpg} != planned tokens_per_gpu={planned_tpg}"
                )
        top_opt = payload.get("include_optimizer_step")
        if top_opt is None:
            top_opt = cfg.get("include_optimizer_step")
        if planned_opt_step is not None:
            if top_opt is None or not isinstance(top_opt, bool):
                point_reasons.append(
                    "flat SFT report missing required boolean 'include_optimizer_step'"
                )
            elif bool(top_opt) != bool(planned_opt_step):
                point_reasons.append(
                    f"flat SFT report include_optimizer_step={top_opt} != planned {planned_opt_step}"
                )
        mfu_val, mfu_errs = _normalize_sft_mfu_to_2250(payload, payload)
        point_reasons.extend(mfu_errs)

    if hbm_val is None and isinstance(payload.get("profile_breakdowns"), list):
        mp_hbms = [
            float(bd["memory_profile"]["peak_bwd_alloc_gib"])
            for bd in payload["profile_breakdowns"]
            if isinstance(bd, Mapping)
            and isinstance(bd.get("memory_profile"), Mapping)
            and _is_positive_number(bd["memory_profile"].get("peak_bwd_alloc_gib"))
        ]
        if mp_hbms:
            hbm_val = max(mp_hbms)

    return (
        float(mfu_val) if _is_finite_number(mfu_val) else None,
        float(step_ms_val) if _is_finite_number(step_ms_val) else None,
        float(hbm_val) if _is_finite_number(hbm_val) else None,
        matched_pt,
        point_reasons,
    )


def derive_canonical_workload(
    job: Mapping[str, Any],
    payload: Mapping[str, Any],
    *,
    vllm_arm: str | None = None,
    vllm_case_id: str | None = None,
    sft_best_point: Mapping[str, Any] | None = None,
    repo_root: Path = REPO_ROOT,
) -> str | None:
    """Derive a canonical apples-to-apples workload key from validated fields (R2-P1-14).

    Never lets an unverified external ``payload["workload"]`` string override canonical
    derivation from observed fields.
    """
    kind = str(job.get("kind", ""))
    model_id = str(job.get("model_id", ""))
    spec = ALL_RELEASE_SPECS_BY_ID.get(model_id)
    tier_suffix = f"|tier={spec.workload_tier_tag}" if (spec is not None and spec.workload_tier_tag) else ""

    if kind in ("kernel_benchmark_fast", "kernel_benchmark_canary_plus1"):
        if isinstance(job.get("expected_workload"), str) and job["expected_workload"].strip():
            return str(job["expected_workload"]).strip()
        campaign_cfg = job.get("campaign_config") or (spec.campaign_config if spec is not None else None)
        if campaign_cfg:
            try:
                matrix = resolve_expected_kernel_campaign_matrix(
                    str(campaign_cfg), repo_root=repo_root
                )
                return str(matrix["canonical_workload"])
            except Exception:
                pass
        return "tier=fast|canary_plus1"

    if kind == "vllm_standalone":
        tp_raw = _resolve_vllm_tp(payload, job)
        raw_arm = payload.get("arm")
        arm = vllm_arm or (
            str(raw_arm).strip()
            if isinstance(raw_arm, str) and raw_arm.strip() not in ("", "both")
            else None
        )
        case_id = vllm_case_id or _extract_single_case_id_from_payload(payload, job)
        if tp_raw is not None and case_id and arm:
            return f"tp={int(tp_raw)}|arm={arm}|case={case_id}{tier_suffix}"
        return None

    if kind == "sft_standalone":
        pt = sft_best_point or {}
        cfg = payload.get("config") if isinstance(payload.get("config"), Mapping) else {}
        seq_len = pt.get("seq_len", payload.get("seq_len", cfg.get("seq_len", job.get("seq_len"))))
        tok_per_gpu = pt.get(
            "tokens_per_gpu",
            payload.get("tokens_per_gpu", cfg.get("tokens_per_gpu", job.get("tokens_per_gpu"))),
        )
        if isinstance(tok_per_gpu, list) and tok_per_gpu:
            tok_per_gpu = tok_per_gpu[0]
        if not isinstance(seq_len, (int, float)) or not isinstance(tok_per_gpu, (int, float)):
            return None
        gpus_raw = (
            pt.get("world_size")
            or payload.get("world_size")
            or cfg.get("world_size")
            or job.get("gpus_required")
            or (spec.sft_nnodes * spec.sft_nproc_per_node if spec is not None else 8)
        )
        fsdp_raw = pt.get("fsdp_size") or payload.get("fsdp_size") or cfg.get("fsdp_size") or gpus_raw
        ep_raw = (
            pt.get("ep_size")
            or payload.get("ep_size")
            or cfg.get("ep_size")
            or job.get("ep_size")
            or (spec.sft_ep_size if spec is not None else 1)
        )
        arm = str(
            pt.get("arm")
            or payload.get("arm")
            or cfg.get("arm")
            or job.get("arm")
            or (spec.sft_arm if spec is not None else "invariant_veomni")
        )
        offload = bool(
            pt.get(
                "fsdp_cpu_offload",
                payload.get(
                    "fsdp_cpu_offload",
                    cfg.get(
                        "fsdp_cpu_offload",
                        job.get(
                            "fsdp_cpu_offload",
                            spec.sft_fsdp_cpu_offload if spec is not None else False,
                        ),
                    ),
                ),
            )
        )
        # R2-P1-14: Require observed include_optimizer_step whenever evaluating an actual
        # payload (never silently inherit the job default when missing). Only allow
        # job fallback for empty plan-preview calls (`payload == {}` and no point).
        include_opt_raw = pt.get(
            "include_optimizer_step",
            payload.get("include_optimizer_step", cfg.get("include_optimizer_step")),
        )
        if not isinstance(include_opt_raw, bool):
            if not payload and sft_best_point is None:
                include_opt_raw = job.get(
                    "include_optimizer_step",
                    spec.sft_include_optimizer_step if spec is not None else None,
                )
        if not isinstance(include_opt_raw, bool):
            return None
        include_opt = bool(include_opt_raw)
        key = (
            f"{int(gpus_raw)}gpu|fsdp={int(fsdp_raw)}|ep={int(ep_raw)}"
            f"|arm={arm}|seq={int(seq_len)}|tok={int(tok_per_gpu)}"
        )
        if offload:
            key += "|offload=fsdp_cpu"
        key += f"|opt_step={'true' if include_opt else 'false'}"
        if tier_suffix:
            key += tier_suffix
        return key

    if kind == "rl_smoke":
        recipe_raw = payload.get("recipe") or job.get("recipe") or (
            spec.rl_recipe if spec is not None else None
        )
        arm = payload.get("arm") or job.get("arm") or (spec.rl_arm if spec is not None else None)
        gpus_raw = (
            payload.get("gpus")
            or payload.get("world_size")
            or job.get("gpus_required")
            or (spec.rl_nnodes * 8 if spec is not None else None)
        )
        if recipe_raw and arm and gpus_raw is not None:
            recipe_stem = Path(str(recipe_raw)).stem
            return f"{int(gpus_raw)}gpu|arm={arm}|recipe={recipe_stem}{tier_suffix}"
        return None

    return None


def select_prev_best_record(
    records: Sequence[Mapping[str, Any]],
    *,
    stage: str,
    workload: str | None,
    compare_mode: str = "best",
    compare_date: str | None = None,
    compare_version: str | None = None,
    compare_commit: str | None = None,
    include_ineligible: bool = False,
) -> tuple[dict[str, Any] | None, list[str], bool]:
    """Select the Prev Best (or latest) matching-workload gate-eligible history record.

    Returns ``(record_or_none, available_workloads, is_workload_mismatch)``.
    Records marked ``gate_eligible=False`` are excluded from certified baseline
    selection unless ``include_ineligible=True`` (P1-21).
    """
    if compare_mode not in ("best", "latest"):
        raise ValueError(f"compare_mode must be 'best' or 'latest', got {compare_mode!r}")

    target_stage = canonicalize_history_stage(stage)
    indexed: list[tuple[int, Mapping[str, Any]]] = []
    for idx, rec in enumerate(records):
        if canonicalize_history_stage(str(rec.get("stage", ""))) != target_stage:
            continue
        if not include_ineligible and rec.get("gate_eligible", True) is False:
            continue
        if compare_date is not None and str(rec.get("date", "")) != compare_date:
            continue
        if compare_version is not None and str(rec.get("version", "")) != compare_version:
            continue
        if compare_commit is not None and not str(rec.get("commit", "")).startswith(compare_commit):
            continue
        indexed.append((idx, rec))

    if not indexed:
        return None, [], False

    available_workloads = sorted({str(r["workload"]) for _, r in indexed})
    if not workload:
        return None, available_workloads, True

    matching = [(idx, r) for idx, r in indexed if str(r["workload"]) == workload]
    if not matching:
        return None, available_workloads, True

    if compare_mode == "latest":
        _, chosen = max(matching, key=lambda pair: (str(pair[1]["date"]), pair[0]))
        return dict(chosen), available_workloads, False

    def _best_sort_key(pair: tuple[int, Mapping[str, Any]]) -> tuple[float, str, int]:
        idx, rec = pair
        m = rec.get("metrics") or {}
        if target_stage == "kernel":
            gm_vals = [
                float(v)
                for k, v in m.items()
                if str(k).startswith("gm_") and isinstance(v, (int, float)) and not isinstance(v, bool)
            ]
            if gm_vals:
                primary = -(sum(gm_vals) / len(gm_vals))
            elif isinstance(m.get("canary_plus1_max_ratio"), (int, float)):
                primary = -float(m["canary_plus1_max_ratio"])
            else:
                primary = float("-inf")
        elif target_stage == "sft":
            primary = float(m.get("mfu_6n_2250", float("-inf")))
        elif target_stage == "inference":
            v = m.get("steady_gen_tok_s")
            if v is None:
                v = m.get("ragged_gen_tok_s")
            primary = float(v) if isinstance(v, (int, float)) else float("-inf")
        else:  # rl
            v = m.get("med_step_s")
            primary = -float(v) if isinstance(v, (int, float)) else float("-inf")
        return (primary, str(rec.get("date", "")), idx)

    _, chosen = max(matching, key=_best_sort_key)
    return dict(chosen), available_workloads, False


def _format_prev_best_diff(
    metric: str,
    prev: float,
    curr: float,
    delta: float,
    delta_pct: float,
    verdict: str,
    unit: str,
    ref_tag: str,
) -> str:
    if unit == "pp":
        return f"{prev:.2f}% ({ref_tag}) -> {curr:.2f}% ({delta:+.2f} pp / {delta_pct:+.1f}% / {verdict})"
    if unit == "tok/s":
        return f"{prev:.1f} ({ref_tag}) -> {curr:.1f} tok/s ({delta:+.1f} / {delta_pct:+.1f}% / {verdict})"
    if unit == "ms":
        return f"{prev:.1f} ({ref_tag}) -> {curr:.1f} ms ({delta:+.1f} ms / {delta_pct:+.1f}% / {verdict})"
    if unit == "s":
        return f"{prev:.2f}s ({ref_tag}) -> {curr:.2f}s ({delta:+.2f}s / {delta_pct:+.1f}% / {verdict})"
    if unit == "GiB":
        return f"{prev:.2f} ({ref_tag}) -> {curr:.2f} GiB ({delta:+.2f} GiB / {delta_pct:+.1f}% / {verdict})"
    if unit == "x":
        return f"{prev:.4f}x ({ref_tag}) -> {curr:.4f}x ({delta:+.4f}x / {delta_pct:+.1f}% / {verdict})"
    return f"{metric}: {prev:.3f} ({ref_tag}) -> {curr:.3f} ({delta:+.3f} / {delta_pct:+.1f}% / {verdict})"


def compare_against_history(
    *,
    model_id: str,
    kind: str,
    workload: str | None,
    metrics: Mapping[str, float | None],
    history_ledger: Mapping[str, Sequence[Mapping[str, Any]]] | None,
    compare_mode: str = "best",
    compare_date: str | None = None,
    compare_version: str | None = None,
    compare_commit: str | None = None,
) -> tuple[dict[str, Any] | None, list[str]]:
    """Compare measured job metrics against Prev Best matching-workload history records."""
    if not history_ledger:
        return None, []
    stage_map = {
        "kernel_benchmark_fast": "kernel",
        "kernel_benchmark_canary_plus1": "kernel",
        "vllm_standalone": "inference",
        "sft_standalone": "sft",
        "rl_smoke": "rl",
    }
    stage = stage_map.get(kind)
    if stage is None:
        return None, []
    model_records = history_ledger.get(model_id)
    if not model_records:
        return None, []

    has_any_metric = any(isinstance(v, (int, float)) for v in metrics.values())
    if not has_any_metric:
        return None, []

    prev_rec, available_workloads, is_mismatch = select_prev_best_record(
        model_records,
        stage=stage,
        workload=workload,
        compare_mode=compare_mode,
        compare_date=compare_date,
        compare_version=compare_version,
        compare_commit=compare_commit,
    )
    if is_mismatch:
        summary = (
            f"{VERDICT_WORKLOAD_MISMATCH} "
            f"(current={workload or '<unspecified>'}; history={available_workloads})"
        )
        return (
            {
                "model_id": model_id,
                "stage": stage,
                "compare_mode": compare_mode,
                "current_workload": workload,
                "available_workloads": available_workloads,
                "prev_best": None,
                "verdict": VERDICT_WORKLOAD_MISMATCH,
                "summary": summary,
                "metrics": {},
            },
            [],
        )
    if prev_rec is None:
        return None, []

    prev_metrics = prev_rec["metrics"]
    ref_tag = f"{prev_rec['date']}@{prev_rec['commit']}"

    compared: dict[str, dict[str, Any]] = {}
    regression_reasons: list[str] = []

    def _eval_one(
        key: str,
        unit: str,
        *,
        higher_is_better: bool,
        reg_rel_pct: float | None,
        imp_rel_pct: float,
        reg_abs_drop: float | None = None,
        imp_abs_gain: float | None = None,
        gate_blocking: bool = True,
    ) -> None:
        curr_raw = metrics.get(key)
        prev_raw = prev_metrics.get(key)
        if not isinstance(curr_raw, (int, float)) or not isinstance(prev_raw, (int, float)):
            return
        prev = float(prev_raw)
        curr = float(curr_raw)
        if prev <= 0.0:
            return
        delta = curr - prev
        delta_pct = (delta / prev) * 100.0

        is_reg = False
        is_imp = False
        if higher_is_better:
            if reg_rel_pct is not None and delta_pct < -reg_rel_pct:
                is_reg = True
            if reg_abs_drop is not None and delta < -reg_abs_drop:
                is_reg = True
            if not is_reg and (
                delta_pct >= imp_rel_pct
                or (imp_abs_gain is not None and delta >= imp_abs_gain)
            ):
                is_imp = True
        else:
            if reg_rel_pct is not None and delta_pct > reg_rel_pct:
                is_reg = True
            if not is_reg and delta_pct <= -imp_rel_pct:
                is_imp = True

        verdict = (
            VERDICT_REGRESSION
            if is_reg
            else (VERDICT_IMPROVED if is_imp else VERDICT_FLAT)
        )
        formatted = _format_prev_best_diff(
            key, prev, curr, delta, delta_pct, verdict, unit, ref_tag
        )
        compared[key] = {
            "prev": round(prev, 4),
            "curr": round(curr, 4),
            "delta": round(delta, 4),
            "delta_pct": round(delta_pct, 2),
            "unit": unit,
            "verdict": verdict,
            "gate_blocking": gate_blocking,
            "prev_ref": ref_tag,
            "formatted": formatted,
        }
        if is_reg and gate_blocking:
            regression_reasons.append(f"Prev Best regression on {key}: {formatted}")

    if stage == "kernel":
        curr_canary = metrics.get("canary_plus1_max_ratio")
        prev_canary = prev_metrics.get("canary_plus1_max_ratio")
        if (
            isinstance(curr_canary, (int, float))
            and isinstance(prev_canary, (int, float))
            and float(prev_canary) > 0.0
        ):
            p_val = float(prev_canary)
            c_val = float(curr_canary)
            delta = c_val - p_val
            delta_pct = (delta / p_val) * 100.0
            is_reg = c_val > KERNEL_CANARY_PLUS1_HARD_MAX_RATIO
            is_imp = (not is_reg) and (delta_pct <= -KERNEL_GEOMEAN_REGRESSION_REL_PCT)
            verdict = (
                VERDICT_REGRESSION
                if is_reg
                else (VERDICT_IMPROVED if is_imp else VERDICT_FLAT)
            )
            formatted = _format_prev_best_diff(
                "canary_plus1_max_ratio",
                p_val,
                c_val,
                delta,
                delta_pct,
                verdict,
                "x",
                ref_tag,
            )
            compared["canary_plus1_max_ratio"] = {
                "prev": round(p_val, 4),
                "curr": round(c_val, 4),
                "delta": round(delta, 4),
                "delta_pct": round(delta_pct, 2),
                "unit": "x",
                "verdict": verdict,
                "gate_blocking": True,
                "prev_ref": ref_tag,
                "formatted": formatted,
            }
            if is_reg:
                regression_reasons.append(
                    f"Prev Best regression on canary_plus1_max_ratio: {formatted}"
                )

        for gm_key in sorted(k for k in metrics if str(k).startswith("gm_")):
            _eval_one(
                gm_key,
                "x",
                higher_is_better=False,
                reg_rel_pct=KERNEL_GEOMEAN_REGRESSION_REL_PCT,
                imp_rel_pct=KERNEL_GEOMEAN_REGRESSION_REL_PCT,
                gate_blocking=True,
            )
    elif stage == "inference":
        _eval_one(
            "steady_gen_tok_s",
            "tok/s",
            higher_is_better=True,
            reg_rel_pct=VLLM_TOK_S_REGRESSION_DROP_REL_PCT,
            imp_rel_pct=VLLM_TOK_S_REGRESSION_DROP_REL_PCT,
            gate_blocking=True,
        )
        _eval_one(
            "ragged_gen_tok_s",
            "tok/s",
            higher_is_better=True,
            reg_rel_pct=VLLM_TOK_S_REGRESSION_DROP_REL_PCT,
            imp_rel_pct=VLLM_TOK_S_REGRESSION_DROP_REL_PCT,
            gate_blocking=True,
        )
        _eval_one(
            "engine_init_s",
            "s",
            higher_is_better=False,
            reg_rel_pct=VLLM_ENGINE_INIT_REGRESSION_REL_PCT,
            imp_rel_pct=VLLM_ENGINE_INIT_REGRESSION_REL_PCT,
            gate_blocking=False,
        )
    elif stage == "sft":
        _eval_one(
            "mfu_6n_2250",
            "pp",
            higher_is_better=True,
            reg_rel_pct=SFT_MFU_REGRESSION_DROP_REL_PCT,
            imp_rel_pct=SFT_MFU_REGRESSION_DROP_REL_PCT,
            reg_abs_drop=SFT_MFU_REGRESSION_DROP_PP,
            imp_abs_gain=SFT_MFU_REGRESSION_DROP_PP,
            gate_blocking=True,
        )
        _eval_one(
            "step_ms",
            "ms",
            higher_is_better=False,
            reg_rel_pct=None,
            imp_rel_pct=SFT_STEP_MS_IMPROVED_REL_PCT,
            gate_blocking=False,
        )
        _eval_one(
            "peak_hbm_gib",
            "GiB",
            higher_is_better=False,
            reg_rel_pct=PEAK_HBM_REGRESSION_JUMP_REL_PCT,
            imp_rel_pct=PEAK_HBM_REGRESSION_JUMP_REL_PCT,
            gate_blocking=True,
        )
    elif stage == "rl":
        _eval_one(
            "med_step_s",
            "s",
            higher_is_better=False,
            reg_rel_pct=RL_STEP_S_REGRESSION_SLOWDOWN_REL_PCT,
            imp_rel_pct=RL_STEP_S_REGRESSION_SLOWDOWN_REL_PCT,
            gate_blocking=True,
        )
        _eval_one(
            "peak_hbm_gib",
            "GiB",
            higher_is_better=False,
            reg_rel_pct=PEAK_HBM_REGRESSION_JUMP_REL_PCT,
            imp_rel_pct=PEAK_HBM_REGRESSION_JUMP_REL_PCT,
            gate_blocking=True,
        )

    if not compared:
        return None, []

    comp_warnings: list[str] = []
    init_cmp = compared.get("engine_init_s")
    if init_cmp is not None and init_cmp["verdict"] == VERDICT_REGRESSION:
        comp_warnings.append(
            f"{ALERT_ENGINE_INIT_WARN}: Prev Best regression on engine_init_s: {init_cmp['formatted']}"
        )

    if any(m["verdict"] == VERDICT_REGRESSION and m["gate_blocking"] for m in compared.values()):
        overall_verdict = VERDICT_REGRESSION
    elif any(m["verdict"] == VERDICT_IMPROVED for m in compared.values()):
        overall_verdict = VERDICT_IMPROVED
    else:
        overall_verdict = VERDICT_FLAT

    summary = "; ".join(f"{k}: {m['formatted']}" for k, m in compared.items())
    return (
        {
            "model_id": model_id,
            "stage": stage,
            "compare_mode": compare_mode,
            "current_workload": workload,
            "available_workloads": available_workloads,
            "prev_best": {
                "date": prev_rec["date"],
                "version": prev_rec["version"],
                "commit": prev_rec["commit"],
                "workload": prev_rec["workload"],
                "experiment_ref": prev_rec["experiment_ref"],
            },
            "verdict": overall_verdict,
            "summary": summary,
            "metrics": compared,
            "warnings": comp_warnings,
        },
        regression_reasons,
    )


def evaluate_job_result(
    job: Mapping[str, Any],
    payload: Mapping[str, Any] | None,
    *,
    returncode: int | None = None,
    stderr_text: str = "",
    stdout_text: str = "",
    rl_out_dir: Path | None = None,
    history_ledger: Mapping[str, Sequence[Mapping[str, Any]]] | None = None,
    compare_mode: str = "best",
    compare_date: str | None = None,
    compare_version: str | None = None,
    compare_commit: str | None = None,
    repo_root: Path = REPO_ROOT,
) -> dict[str, Any]:
    """Evaluate a job's machine-readable artifact against fail-closed release qualification gates."""
    model_id = str(job["model_id"])
    spec = ALL_RELEASE_SPECS_BY_ID.get(model_id)
    history_model_id = spec.history_model_id or model_id if spec is not None else model_id
    kind = str(job["kind"])
    sft_min_mfu, sft_allow = (
        resolve_sft_mfu_gate(history_model_id) if kind == "sft_standalone" else (None, None)
    )

    def _empty_row(
        status: str,
        reasons: list[str],
        oom_retries: int | None = None,
        degradations_count: int | None = None,
    ) -> dict[str, Any]:
        return {
            "job_id": job["job_id"],
            "wave": job["wave"],
            "model_id": model_id,
            "kind": kind,
            "status": status,
            "reasons": reasons,
            "warnings": [],
            "zero_ulp_ok": None,
            "degradations_count": degradations_count,
            "allocator_oom_retries": oom_retries,
            "workload": None,
            "mfu_6n_2250": None,
            "sft_mfu_min_pct": sft_min_mfu,
            "step_ms": None,
            "jitter_ratio": None,
            "peak_hbm_gib": None,
            "peak_mem_reserved_gib": None,
            "engine_init_s": None,
            "steady_gen_tok_s": None,
            "ragged_gen_tok_s": None,
            "med_step_s": None,
            "diff_max": None,
            "completed_steps": None,
            "kernel_metrics": None,
            "vllm_case_results": None,
            "history_verdict": None,
            "history_comparison": None,
        }

    if job.get("status") == STATUS_MISSING_CHECKPOINT:
        return _empty_row(
            STATUS_MISSING_CHECKPOINT, ["checkpoint not found under --models-root"]
        )
    if job.get("checkpoint_errors"):
        return _empty_row(
            STATUS_FAIL,
            [f"checkpoint verification failed: {e}" for e in job["checkpoint_errors"]],
        )

    if payload is None:
        if returncode is not None:
            stderr_oom = _extract_oom_retries({}, stderr_text=stderr_text)
            reasons: list[str] = []
            if returncode != 0:
                reasons.append(f"nonzero exit code {returncode}")
            if stderr_oom is not None and stderr_oom != 0:
                reasons.append(f"allocator_oom_retries={stderr_oom} != 0 (stderr)")
            if kind in REQUIRED_ARTIFACT_JOB_KINDS:
                reasons.append(
                    f"missing expected artifact_json for {kind} "
                    f"(expected {job.get('artifact_json')})"
                )
            return _empty_row(
                STATUS_PASS if not reasons else STATUS_FAIL,
                reasons,
                oom_retries=stderr_oom,
            )
        return _empty_row(STATUS_PLANNED, [])

    reasons = []
    warnings: list[str] = []
    if returncode is not None and returncode != 0:
        reasons.append(f"nonzero exit code {returncode}")
    if payload.get("dry_run") is True:
        reasons.append("artifact reported dry_run=True (not a real GPU qualification run)")

    # Explicit terminal status whitelist (P0-5): reject 'partial', missing, or unknown status.
    status_raw = payload.get("status")
    status_norm = str(status_raw).strip().lower() if status_raw is not None else ""
    if kind == "rl_smoke":
        if status_raw is not None and status_norm != "ok":
            reasons.append(f"artifact reported non-terminal status={status_raw!r} (expected 'ok')")
    else:
        if status_norm != "ok":
            reasons.append(
                f"artifact reported status={status_raw!r} (terminal whitelist requires 'ok')"
            )
    if payload.get("passed") is False:
        reasons.append("artifact reported passed=False")

    # Pytest jobs (P1-3 / R2-P1-2): require complete JUnit counts and explicit executed_testcases.
    if kind in PYTEST_ARTIFACT_JOB_KINDS:
        executed_raw = payload.get("executed")
        passed_raw = payload.get("passed")
        failed_raw = payload.get("failed")
        errors_raw = payload.get("errors")
        skipped_raw = payload.get("skipped")
        expected_min = int(job.get("expected_min_executed") or 1)
        expected_tests = list(job.get("expected_tests") or ())

        if not isinstance(executed_raw, int) or isinstance(executed_raw, bool):
            reasons.append("pytest report missing integer 'executed' count")
        elif executed_raw < expected_min or executed_raw <= 0:
            reasons.append(
                f"pytest report executed={executed_raw} < required minimum {expected_min} "
                f"(skipped={skipped_raw!r})"
            )
        if not isinstance(passed_raw, int) or isinstance(passed_raw, bool):
            reasons.append("pytest report missing integer 'passed' count")
        elif isinstance(executed_raw, int) and not isinstance(executed_raw, bool) and passed_raw < executed_raw:
            reasons.append(f"pytest report passed={passed_raw} < executed={executed_raw}")
        if not isinstance(failed_raw, int) or isinstance(failed_raw, bool):
            reasons.append("pytest report missing integer 'failed' count")
        elif failed_raw > 0:
            reasons.append(f"pytest report failed={failed_raw} > 0")
        if not isinstance(errors_raw, int) or isinstance(errors_raw, bool):
            reasons.append("pytest report missing integer 'errors' count")
        elif errors_raw > 0:
            reasons.append(f"pytest report errors={errors_raw} > 0")
        if not isinstance(skipped_raw, int) or isinstance(skipped_raw, bool):
            reasons.append("pytest report missing integer 'skipped' count")
        if (
            all(isinstance(v, int) and not isinstance(v, bool) for v in (executed_raw, passed_raw, failed_raw, errors_raw))
            and executed_raw != passed_raw + failed_raw + errors_raw
        ):
            reasons.append(
                f"pytest report count inconsistency: executed={executed_raw} != "
                f"passed({passed_raw}) + failed({failed_raw}) + errors({errors_raw})"
            )

        missing_expected = list(payload.get("missing_expected_tests") or ())
        if expected_tests:
            if not isinstance(payload.get("executed_testcases"), list) or not payload["executed_testcases"]:
                reasons.append(
                    "pytest report missing required 'executed_testcases' list for expected test verification"
                )
            else:
                exec_set = [str(x) for x in payload["executed_testcases"]]
                for req in expected_tests:
                    if not any(req in tc for tc in exec_set) and req not in missing_expected:
                        missing_expected.append(req)
        if missing_expected:
            reasons.append(f"pytest report missing expected executed tests: {missing_expected}")
        if kind == "tiny_lifecycle" and isinstance(skipped_raw, int) and not isinstance(skipped_raw, bool) and skipped_raw > 0:
            reasons.append(
                f"tiny_lifecycle had skipped={skipped_raw} > 0 "
                f"(skipped_testcases={payload.get('skipped_testcases')})"
            )

        return {
            **_empty_row(STATUS_PASS if not reasons else STATUS_FAIL, reasons, oom_retries=0, degradations_count=0),
            "pytest_summary": {
                "total": payload.get("total"),
                "executed": executed_raw,
                "passed": passed_raw,
                "failed": failed_raw,
                "errors": errors_raw,
                "skipped": skipped_raw,
            },
        }

    terminal_receipt: dict[str, Any] | None = None
    if kind == "rl_smoke":
        terminal_receipt = _load_rl_terminal_receipt(rl_out_dir)
        if terminal_receipt is not None and terminal_receipt.get("parse_error"):
            reasons.append(f"corrupt RL terminal receipt: {terminal_receipt['parse_error']}")

    extra_tel_sources: tuple[Mapping[str, Any], ...] = (
        (terminal_receipt,) if isinstance(terminal_receipt, Mapping) else ()
    )

    zero_ulp_ok = _extract_zero_ulp_ok(payload)
    if zero_ulp_ok is False:
        reasons.append("0-ULP parity gate failed")

    degradations = _extract_degradations(payload, extra_sources=extra_tel_sources)
    degradations_count: int | None = len(degradations) if degradations is not None else None
    if degradations is None:
        if kind in ("vllm_standalone", "sft_standalone", "rl_smoke"):
            reasons.append("missing required telemetry: degradations")
    elif degradations:
        reasons.append(f"non-empty degradations ({len(degradations)})")

    oom_retries = _extract_oom_retries(
        payload, stderr_text=stderr_text, extra_sources=extra_tel_sources
    )
    if oom_retries is None:
        if kind in ("vllm_standalone", "sft_standalone", "rl_smoke"):
            reasons.append("missing required telemetry: allocator_oom_retries")
    elif oom_retries != 0:
        reasons.append(f"allocator_oom_retries={oom_retries} != 0")

    mfu_val: float | None = None
    step_ms_val: float | None = None
    hbm_val: float | None = None
    sft_best_pt: Mapping[str, Any] | None = None
    if kind == "sft_standalone":
        # R2-P0-4: Require explicit completed=True and positive expected_points == completed_points
        # (and matching len(points) when points are present).
        if payload.get("completed") is not True:
            reasons.append(
                f"SFT artifact reported completed={payload.get('completed')!r} (expected True)"
            )
        exp_pts = payload.get("expected_points")
        comp_pts = payload.get("completed_points")
        if (
            not isinstance(exp_pts, int)
            or isinstance(exp_pts, bool)
            or exp_pts <= 0
        ):
            reasons.append(f"SFT artifact missing/invalid expected_points={exp_pts!r} (must be > 0)")
        if (
            not isinstance(comp_pts, int)
            or isinstance(comp_pts, bool)
            or comp_pts <= 0
        ):
            reasons.append(
                f"SFT artifact missing/invalid completed_points={comp_pts!r} (must be > 0)"
            )
        if (
            isinstance(exp_pts, int)
            and not isinstance(exp_pts, bool)
            and isinstance(comp_pts, int)
            and not isinstance(comp_pts, bool)
            and comp_pts != exp_pts
        ):
            reasons.append(
                f"incomplete SFT run: completed_points={comp_pts} != expected_points={exp_pts}"
            )
        pts_list = payload.get("points")
        if (
            isinstance(exp_pts, int)
            and not isinstance(exp_pts, bool)
            and isinstance(pts_list, list)
            and len(pts_list) != exp_pts
        ):
            reasons.append(
                f"SFT artifact points length {len(pts_list)} != expected_points={exp_pts}"
            )
        top_nf_loss = payload.get("non_finite_loss_count")
        if isinstance(top_nf_loss, int) and not isinstance(top_nf_loss, bool) and top_nf_loss > 0:
            reasons.append(f"SFT artifact reported non_finite_loss_count={top_nf_loss}")
        mfu_val, step_ms_val, hbm_val, sft_best_pt, point_reasons = _extract_sft_point_metrics(
            payload, job=job
        )
        reasons.extend(point_reasons)
    else:
        raw_hbm = payload.get("peak_hbm_gib")
        if raw_hbm is None:
            raw_hbm = payload.get("max_memory_allocated_gib")
        if _is_positive_number(raw_hbm):
            hbm_val = float(raw_hbm)

    jitter_ratio: float | None = None
    peak_mem_reserved_gib: float | None = None
    engine_init_s: float | None = None

    if kind == "sft_standalone":
        jitter_ratio, peak_mem_reserved_gib = _extract_sft_health_metrics(
            payload, sft_best_pt, step_ms_val=step_ms_val
        )
        if jitter_ratio is None:
            reasons.append("missing required telemetry: SFT steady jitter_ratio")
        elif jitter_ratio > STEADY_JITTER_MAX_RATIO:
            reasons.append(
                f"{ALERT_JITTER_FAIL}: SFT steady jitter_ratio={jitter_ratio:.4f}x > "
                f"{STEADY_JITTER_MAX_RATIO:.2f}x"
            )
        if hbm_val is None:
            reasons.append("missing required telemetry: SFT peak_hbm_gib")
        if peak_mem_reserved_gib is None:
            reasons.append("missing required telemetry: SFT peak_mem_reserved_gib")
    else:
        for rk in ("peak_mem_reserved_gib", "max_memory_reserved_gib"):
            if _is_positive_number(payload.get(rk)):
                peak_mem_reserved_gib = round(float(payload[rk]), 3)
                break

    # Hard SFT 6N MFU (@2250) exit gate (18.0% default; explicit floor for allowlist).
    if kind == "sft_standalone" and sft_min_mfu is not None:
        allow_tag = " [allowlist]" if sft_allow is not None else ""
        if mfu_val is None:
            reasons.append(
                f"SFT 6N MFU missing or invalid (hard gate >= {sft_min_mfu:.1f}% @2250{allow_tag})"
            )
        elif not math.isfinite(mfu_val):
            reasons.append(
                f"SFT 6N MFU is non-finite ({mfu_val!r}; hard gate >= {sft_min_mfu:.1f}% @2250{allow_tag})"
            )
        elif mfu_val < sft_min_mfu:
            reasons.append(
                f"SFT 6N MFU {mfu_val:.2f}% < hard gate {sft_min_mfu:.1f}% (@2250{allow_tag})"
            )

    kernel_metrics = (
        _extract_kernel_metrics(payload, model_id=history_model_id)
        if kind in ("kernel_benchmark_fast", "kernel_benchmark_canary_plus1")
        else {}
    )
    if kind in ("kernel_benchmark_fast", "kernel_benchmark_canary_plus1"):
        campaign_cfg = job.get("campaign_config") or (
            spec.campaign_config if spec is not None else None
        )
        expected_matrix = (
            resolve_expected_kernel_campaign_matrix(str(campaign_cfg), repo_root=repo_root)
            if campaign_cfg
            else None
        )
        if payload.get("coverage_complete") is False:
            reasons.append(f"{kind} reported coverage_complete=False")
        if payload.get("campaign_coverage_complete") is False:
            reasons.append(f"{kind} reported campaign_coverage_complete=False")
        if payload.get("partial_validation") is True:
            reasons.append(f"{kind} reported partial_validation=True (incomplete numerical validation)")
        if isinstance(payload.get("families"), Mapping):
            partial_fams = [
                fk for fk, fv in payload["families"].items()
                if isinstance(fv, Mapping) and fv.get("partial_validation") is True
            ]
            if partial_fams:
                reasons.append(f"{kind} families reported partial_validation=True: {partial_fams}")
        missing_fams = list(payload.get("missing_families") or ())
        if missing_fams:
            reasons.append(f"{kind} missing required campaign families: {missing_fams}")

        if expected_matrix is not None:
            exp_fp = str(expected_matrix["matrix_fingerprint"])
            obs_fp = payload.get("matrix_fingerprint")
            if obs_fp is not None and str(obs_fp).strip() != exp_fp:
                reasons.append(
                    f"{kind} matrix_fingerprint={obs_fp!r} != expected {exp_fp!r} (stale matrix)"
                )
            raw_w_str = payload.get("workload")
            if isinstance(raw_w_str, str) and "|fp=" in raw_w_str:
                obs_w_fp = raw_w_str.split("|fp=", 1)[1].split("|", 1)[0].strip()
                if obs_w_fp != exp_fp:
                    reasons.append(
                        f"{kind} workload fingerprint fp={obs_w_fp!r} != expected fp={exp_fp!r}"
                    )

        if kind == "kernel_benchmark_fast":
            failed_cells = int(payload.get("failed_cells") or 0)
            if failed_cells > 0:
                reasons.append(f"kernel fast sweep reported failed_cells={failed_cells}")
            extra_cells = int(payload.get("extra_cells_count") or 0)
            if extra_cells > 0:
                reasons.append(f"kernel fast sweep contains {extra_cells} unexpected extra cell(s)")
            if not any(k.startswith("gm_") for k in kernel_metrics):
                reasons.append("kernel_benchmark_fast artifact missing family geomean gm_* metrics")
            if expected_matrix is not None:
                exp_short = expected_matrix["expected_short_families"]
                missing_gm = [f for f in exp_short if f"gm_{f}" not in kernel_metrics]
                if missing_gm:
                    reasons.append(
                        f"kernel_benchmark_fast missing expected family geomeans: {missing_gm}"
                    )
                exp_total = int(expected_matrix["expected_total_cells"])
                obs_done = payload.get("done_cells")
                if obs_done is None:
                    obs_done = payload.get("collected_cells")
                if obs_done is None or isinstance(obs_done, bool) or not isinstance(obs_done, int):
                    reasons.append(
                        f"kernel_benchmark_fast missing integer done_cells/collected_cells "
                        f"(expected_total_cells={exp_total})"
                    )
                elif int(obs_done) < exp_total:
                    reasons.append(
                        f"kernel_benchmark_fast incomplete cell coverage: "
                        f"done_cells={int(obs_done)} < expected_total_cells={exp_total}"
                    )
        else:  # kernel_benchmark_canary_plus1
            failed_pairs = int(payload.get("failed_pairs") or 0)
            if failed_pairs > 0:
                reasons.append(f"canary_plus1 reported failed_pairs={failed_pairs}")
            if "canary_plus1_max_ratio" not in kernel_metrics:
                reasons.append("kernel_benchmark_canary_plus1 artifact missing canary_plus1_max_ratio")
            if expected_matrix is not None:
                exp_fams = expected_matrix["expected_families"]
                fams_map = payload.get("families")
                if not isinstance(fams_map, Mapping) or not fams_map:
                    reasons.append(
                        "kernel_benchmark_canary_plus1 missing per-family coverage map 'families'"
                    )
                else:
                    obs_fams = set(fams_map.keys())
                    missing_cfams = [f for f in exp_fams if f not in obs_fams]
                    if missing_cfams:
                        reasons.append(
                            f"kernel_benchmark_canary_plus1 missing expected families: {missing_cfams}"
                        )
                    for fname, fdetail in fams_map.items():
                        if isinstance(fdetail, Mapping):
                            if fdetail.get("passed") is False or fdetail.get("coverage_complete") is False:
                                reasons.append(
                                    f"kernel_benchmark_canary_plus1 family {fname!r} incomplete/failed"
                                )
                exp_pairs = int(expected_matrix["expected_total_canary_pairs"])
                obs_passed = payload.get("passed_pairs")
                if obs_passed is None:
                    obs_passed = payload.get("checked_pairs")
                if obs_passed is None or isinstance(obs_passed, bool) or not isinstance(obs_passed, int):
                    reasons.append(
                        f"kernel_benchmark_canary_plus1 missing integer passed_pairs/checked_pairs "
                        f"(expected_total_pairs={exp_pairs})"
                    )
                elif int(obs_passed) < exp_pairs:
                    reasons.append(
                        f"kernel_benchmark_canary_plus1 incomplete pair coverage: "
                        f"passed_pairs={int(obs_passed)} < expected_total_pairs={exp_pairs}"
                    )

    canary_max = kernel_metrics.get("canary_plus1_max_ratio")
    if canary_max is not None:
        if not math.isfinite(canary_max) or canary_max <= 0.0:
            reasons.append(f"canary_plus1_max_ratio={canary_max!r} is non-finite/non-positive")
        elif canary_max > KERNEL_CANARY_PLUS1_HARD_MAX_RATIO:
            reasons.append(
                f"canary_plus1_max_ratio={canary_max:.4f}x > hard gate "
                f"{KERNEL_CANARY_PLUS1_HARD_MAX_RATIO:.2f}x"
            )

    vllm_cases: list[dict[str, Any]] = []
    steady_tok_s: float | None = None
    ragged_tok_s: float | None = None
    vllm_arm: str | None = None
    vllm_case_id: str | None = None
    if kind == "vllm_standalone":
        if payload.get("telemetry_available") is False:
            reasons.append("vLLM report indicates worker telemetry_available=False")
        arm_sweep_status = payload.get("arm_sweep_status")
        if isinstance(arm_sweep_status, Mapping):
            bad_sweeps = {
                k: v for k, v in arm_sweep_status.items()
                if str(v).strip().lower() != "ok"
            }
            if bad_sweeps:
                reasons.append(f"vLLM arm_sweep_status reported failures: {bad_sweeps}")
        elif arm_sweep_status is not None and str(arm_sweep_status).strip().lower() != "ok":
            reasons.append(f"vLLM arm_sweep_status={arm_sweep_status!r} != 'ok'")
        arm_sweep_rc = payload.get("arm_sweep_returncode")
        if isinstance(arm_sweep_rc, Mapping):
            bad_rcs = {
                k: v for k, v in arm_sweep_rc.items()
                if not isinstance(v, int) or isinstance(v, bool) or v != 0
            }
            if bad_rcs:
                reasons.append(f"vLLM arm_sweep_returncode nonzero: {bad_rcs}")
        elif isinstance(arm_sweep_rc, int) and not isinstance(arm_sweep_rc, bool) and arm_sweep_rc != 0:
            reasons.append(f"vLLM arm_sweep_returncode={arm_sweep_rc} != 0")
        sweep_failures = payload.get("sweep_failures")
        if isinstance(sweep_failures, list) and sweep_failures:
            reasons.append(f"vLLM sweep_failures non-empty ({len(sweep_failures)})")
        vllm_cases = _extract_all_vllm_cases(payload, job=job)
        planned_vllm_cases = list(job.get("vllm_cases") or ())
        if not vllm_cases:
            reasons.append("vLLM artifact contains 0 benchmark cases")
            zero_ulp_ok = False
        else:
            # Verify TP consistency when payload specifies TP explicitly.
            planned_tp = job.get("tp")
            payload_tp = (
                payload.get("tp")
                or payload.get("tp_size")
                or payload.get("tensor_parallel_size")
                or (
                    payload.get("engine_kwargs", {}).get("tensor_parallel_size")
                    if isinstance(payload.get("engine_kwargs"), Mapping)
                    else None
                )
            )
            if planned_tp is not None and payload_tp is not None and int(payload_tp) != int(planned_tp):
                reasons.append(f"vLLM payload tp={payload_tp} != planned tp={planned_tp}")

            workers_queried = payload.get("telemetry_workers_queried")
            if (
                planned_tp is not None
                and isinstance(workers_queried, int)
                and not isinstance(workers_queried, bool)
                and workers_queried != int(planned_tp)
            ):
                reasons.append(
                    f"vLLM worker telemetry census mismatch: queried={workers_queried} != planned tp={planned_tp}"
                )

            observed_cids = [c.get("case_id") for c in vllm_cases if c.get("case_id")]
            if planned_vllm_cases:
                missing_cids = [cid for cid in planned_vllm_cases if cid not in set(observed_cids)]
                if missing_cids:
                    reasons.append(f"vLLM artifact missing planned case(s): {missing_cids}")

            # Fail-closed whitelist parity & health check on EVERY case (P0-4 / R2-P0-3 / R2-P1-6).
            all_cases_ulp_true = bool(vllm_cases) and not (
                planned_vllm_cases and any(cid not in set(observed_cids) for cid in planned_vllm_cases)
            )
            missing_jitter_cases: list[str] = []
            missing_tok_cases: list[str] = []
            for c_entry in vllm_cases:
                cid_tag = c_entry.get("case_id") or c_entry.get("workload") or "case"
                if (
                    planned_tp is not None
                    and c_entry.get("tp") is not None
                    and int(c_entry["tp"]) != int(planned_tp)
                ):
                    reasons.append(
                        f"vLLM [{cid_tag}] nested tp={c_entry['tp']} != planned tp={planned_tp}"
                    )
                if not c_entry.get("arm_present", True):
                    all_cases_ulp_true = False
                    reasons.append(f"vLLM [{cid_tag}] missing expected invariant arm {c_entry.get('arm')!r}")
                elif c_entry.get("arm_status") != "ok":
                    all_cases_ulp_true = False
                    reasons.append(
                        f"vLLM [{cid_tag}] arm {c_entry.get('arm')!r} status="
                        f"{c_entry.get('arm_status')!r} (expected 'ok')"
                    )
                if c_entry.get("zero_ulp_ok") is not True:
                    all_cases_ulp_true = False
                    p_details = "; ".join(c_entry.get("parity_reasons") or ()) or "zero_ulp_ok is not True"
                    reasons.append(f"vLLM [{cid_tag}] 0-ULP parity failed/missing: {p_details}")
                if not _is_positive_number(c_entry.get("steady_gen_tok_s")):
                    missing_tok_cases.append(str(cid_tag))
                cj = c_entry.get("steady_jitter_ratio")
                if not _is_positive_number(cj):
                    missing_jitter_cases.append(str(cid_tag))
                elif float(cj) > STEADY_JITTER_MAX_RATIO:
                    reasons.append(
                        f"{ALERT_JITTER_FAIL}: vLLM [{cid_tag}] steady_jitter_ratio="
                        f"{float(cj):.4f}x > {STEADY_JITTER_MAX_RATIO:.2f}x"
                    )
            if missing_tok_cases:
                reasons.append(
                    f"missing required telemetry: positive vLLM steady_gen_tok_s for case(s) {missing_tok_cases}"
                )
            if missing_jitter_cases:
                reasons.append(
                    f"missing required telemetry: vLLM steady_jitter_ratio for case(s) {missing_jitter_cases}"
                )
            zero_ulp_ok = True if all_cases_ulp_true else False

            primary_case = vllm_cases[-1]
            steady_tok_s = primary_case["steady_gen_tok_s"]
            ragged_tok_s = primary_case["ragged_gen_tok_s"]
            vllm_arm = primary_case["arm"]
            vllm_case_id = primary_case["case_id"]
            case_jitters = [
                float(c["steady_jitter_ratio"])
                for c in vllm_cases
                if _is_positive_number(c.get("steady_jitter_ratio"))
            ]
            if case_jitters:
                jitter_ratio = round(max(case_jitters), 4)
            case_inits = [
                float(c["engine_init_s"])
                for c in vllm_cases
                if _is_positive_number(c.get("engine_init_s"))
            ]
            if case_inits:
                engine_init_s = round(max(case_inits), 3)
            case_reserved = [
                float(c["peak_mem_reserved_gib"])
                for c in vllm_cases
                if _is_positive_number(c.get("peak_mem_reserved_gib"))
            ]
            if case_reserved:
                peak_mem_reserved_gib = (
                    round(max(case_reserved), 3)
                    if peak_mem_reserved_gib is None
                    else round(max(peak_mem_reserved_gib, max(case_reserved)), 3)
                )
        if peak_mem_reserved_gib is None:
            reasons.append("missing required telemetry: vLLM peak_mem_reserved_gib")
        if engine_init_s is None:
            reasons.append("missing required telemetry: positive vLLM engine_init_s")
        elif engine_init_s > VLLM_ENGINE_INIT_WARN_S:
            warnings.append(
                f"{ALERT_ENGINE_INIT_WARN}: engine_init_s={engine_init_s:.1f}s > "
                f"{VLLM_ENGINE_INIT_WARN_S:.0f}s"
            )

    med_step_s: float | None = None
    diff_max: float | None = None
    completed_steps: int | None = None
    if kind == "rl_smoke":
        rl_info = _extract_rl_metrics(
            payload,
            rl_out_dir=rl_out_dir,
            stdout_text=stdout_text,
            stderr_text=stderr_text,
            terminal_receipt=terminal_receipt,
        )
        med_step_s = rl_info["med_step_s"]
        if hbm_val is None:
            hbm_val = rl_info["peak_hbm_gib"]
        diff_max = rl_info["diff_max"]
        completed_steps = rl_info["completed_steps"]

        # P0-2 / R2-P0-1: Require run-bound terminal completion receipt
        # (accept canonical gate1.py "completed" as well as legacy "ok").
        if terminal_receipt is None and (
            payload.get("is_terminal_receipt") is False
            or str(payload.get("evidence_scope", "")).strip().lower() == "step0_only"
        ):
            reasons.append(
                "RL artifact is Step-0-only evidence (is_terminal_receipt=False / evidence_scope='step0_only') "
                "without rl_terminal_receipt.json"
            )
        if isinstance(terminal_receipt, Mapping):
            p_run = payload.get("run_id")
            r_run = terminal_receipt.get("run_id")
            if (
                isinstance(p_run, str)
                and p_run.strip()
                and isinstance(r_run, str)
                and r_run.strip()
                and p_run.strip() != r_run.strip()
            ):
                reasons.append(
                    f"RL terminal receipt run_id={r_run!r} does not match Step-0 artifact run_id={p_run!r}"
                )
        term_status = rl_info["terminal_status"]
        term_rc = rl_info["terminal_returncode"]
        if term_status not in ("completed", "ok"):
            reasons.append(
                f"missing/invalid RL terminal completion receipt: terminal_status={term_status!r} "
                "(expected 'completed' or 'ok')"
            )
        if term_rc is not None and term_rc != 0:
            reasons.append(f"RL terminal receipt reported nonzero exit_code={term_rc}")

        planned_steps = job.get("steps")
        receipt_target = rl_info["target_steps"]
        required_steps = max(
            int(planned_steps) if isinstance(planned_steps, int) and not isinstance(planned_steps, bool) else 0,
            int(receipt_target) if isinstance(receipt_target, int) and not isinstance(receipt_target, bool) else 0,
        )
        if required_steps <= 0:
            reasons.append("RL terminal receipt missing positive target_steps")
        elif completed_steps is None:
            reasons.append(
                f"RL terminal receipt missing completed_steps (required >= {required_steps})"
            )
        elif completed_steps < required_steps:
            reasons.append(
                f"incomplete RL training: completed_steps={completed_steps} < target_steps={required_steps}"
            )
        if (
            required_steps > 0
            and rl_info["completed_steps_from_dir"] is not None
            and rl_info["completed_steps_from_dir"] < required_steps
        ):
            reasons.append(
                f"incomplete RL trajectory logs: observed {rl_info['completed_steps_from_dir']} steps "
                f"< target_steps={required_steps}"
            )

        # Delegate canonical gate1.py terminal receipts directly to gate1.validate_rl_terminal_receipt.
        if isinstance(terminal_receipt, Mapping) and (
            terminal_receipt.get("is_terminal_receipt") is True
            or "evidence_scope" in terminal_receipt
            or "qualification_ready" in terminal_receipt
        ):
            from invariant_kernel.integrations.verl.gate1 import (
                validate_rl_terminal_receipt as _validate_gate1_receipt,
            )

            expected_gate1_model = (
                spec.tiny_spec_name
                if spec is not None and spec.tiny_spec_name
                else (str(job.get("model_id")) if job.get("model_id") else None)
            )
            p_run_expected = (
                str(payload["run_id"]).strip()
                if isinstance(payload.get("run_id"), str) and payload["run_id"].strip()
                else None
            )
            expected_ckpt_id = (
                Path(str(job["checkpoint_path"])).name
                if job.get("checkpoint_path") and terminal_receipt.get("checkpoint_id")
                else None
            )
            g1_ok, g1_errors = _validate_gate1_receipt(
                terminal_receipt,
                expected_model=expected_gate1_model,
                expected_target_steps=required_steps if required_steps > 0 else None,
                expected_checkpoint_id=expected_ckpt_id,
                expected_run_id=p_run_expected,
            )
            if not g1_ok:
                for g1_err in g1_errors:
                    reasons.append(f"RL terminal receipt validation failed: {g1_err}")

        # Checkpoint identity check when both job and receipt report checkpoint path/id.
        receipt_ckpt = (
            (terminal_receipt or {}).get("checkpoint_path")
            or (terminal_receipt or {}).get("model_path")
            or (terminal_receipt or {}).get("checkpoint_id")
            or payload.get("checkpoint_path")
            or payload.get("model_path")
            or payload.get("checkpoint_id")
        )
        if job.get("checkpoint_path") and isinstance(receipt_ckpt, str) and receipt_ckpt.strip():
            if Path(receipt_ckpt).name != Path(str(job["checkpoint_path"])).name:
                reasons.append(
                    f"RL receipt checkpoint {receipt_ckpt!r} != planned checkpoint {job['checkpoint_path']!r}"
                )

        # P0-3 / R2-P0-2: Step-0 Gate 1 AND full-trajectory completeness & diff_max == 0.0.
        rl_parity_ok = True
        if payload.get("gate1_passed") is not True:
            rl_parity_ok = False
            reasons.append(f"RL Step-0 gate1_passed={payload.get('gate1_passed')!r} (must be True)")
        bm_tok = payload.get("bitwise_mismatch_token_count")
        if bm_tok is None or isinstance(bm_tok, bool) or not isinstance(bm_tok, int) or bm_tok != 0:
            rl_parity_ok = False
            reasons.append(f"RL Step-0 bitwise_mismatch_token_count={bm_tok!r} (must be 0)")
        if rl_info["trajectory_zero_ulp_ok"] is False:
            rl_parity_ok = False
            reasons.append("RL receipt reported trajectory_zero_ulp_ok=False")
        if rl_info["qualification_ready"] is False:
            rl_parity_ok = False
            reasons.append("RL receipt reported qualification_ready=False")
        if rl_info["has_nonfinite_diff"] is True:
            rl_parity_ok = False
            reasons.append("RL receipt reported has_nonfinite_diff=True")
        if (
            rl_info["evaluated_steps"] is not None
            and required_steps > 0
            and rl_info["evaluated_steps"] < required_steps
        ):
            rl_parity_ok = False
            reasons.append(
                f"incomplete RL trajectory evaluation: evaluated_steps={rl_info['evaluated_steps']} "
                f"< required_steps={required_steps}"
            )
        if (
            rl_info["total_valid_tokens"] is not None
            and rl_info["total_valid_tokens"] <= 0
        ):
            rl_parity_ok = False
            reasons.append(
                f"RL trajectory total_valid_tokens={rl_info['total_valid_tokens']} must be > 0"
            )
        if rl_info["step_mismatch_detected"]:
            rl_parity_ok = False
            reasons.append("RL trajectory reported step-level 0-ULP mismatch event")
        if rl_info["non_finite_diff"]:
            rl_parity_ok = False
            reasons.append("RL trajectory reported non-finite (NaN/Inf) rollout_probs_diff_max")
        if diff_max is None:
            rl_parity_ok = False
            reasons.append("missing RL trajectory diff_max evidence (Step-0 alone cannot certify trajectory)")
        elif not math.isfinite(diff_max) or diff_max != 0.0:
            rl_parity_ok = False
            reasons.append(f"RL trajectory diff_max={diff_max!r} != 0.0 (0-ULP violated)")
        zero_ulp_ok = rl_parity_ok and (zero_ulp_ok is not False)

        # P1-9: Fail-closed RL timing, jitter, and HBM telemetry.
        if med_step_s is None:
            reasons.append("missing required telemetry: RL med_step_s")
        rl_jitter = rl_info["jitter_ratio"]
        if rl_jitter is None:
            reasons.append("missing required telemetry: RL steady jitter_ratio")
        else:
            jitter_ratio = rl_jitter
            if rl_jitter > STEADY_JITTER_MAX_RATIO:
                reasons.append(
                    f"{ALERT_JITTER_FAIL}: RL steady jitter_ratio={rl_jitter:.4f}x > "
                    f"{STEADY_JITTER_MAX_RATIO:.2f}x"
                )
        if hbm_val is None:
            reasons.append("missing required telemetry: RL peak_hbm_gib")
        rl_reserved = rl_info["peak_mem_reserved_gib"]
        if rl_reserved is not None:
            peak_mem_reserved_gib = (
                rl_reserved
                if peak_mem_reserved_gib is None
                else round(max(peak_mem_reserved_gib, rl_reserved), 3)
            )
        if peak_mem_reserved_gib is None:
            reasons.append("missing required telemetry: RL peak_mem_reserved_gib")

    if peak_mem_reserved_gib is not None and peak_mem_reserved_gib > HBM_HEADROOM_WARN_GIB:
        warnings.append(
            f"{ALERT_HBM_HEADROOM_WARN}: peak_mem_reserved_gib={peak_mem_reserved_gib:.2f} GiB > "
            f"{HBM_HEADROOM_WARN_GIB:.1f} GiB"
        )

    workload = derive_canonical_workload(
        job,
        payload,
        vllm_arm=vllm_arm,
        vllm_case_id=vllm_case_id,
        sft_best_point=sft_best_pt,
        repo_root=repo_root,
    )
    # R2-P1-14: Reject conflicting explicit payload["workload"] strings rather than
    # allowing external labels to override canonical workload derivation.
    explicit_payload_workload = payload.get("workload")
    if (
        isinstance(explicit_payload_workload, str)
        and explicit_payload_workload.strip()
        and workload is not None
        and explicit_payload_workload.strip() != workload
    ):
        reasons.append(
            f"supplied workload={explicit_payload_workload.strip()!r} conflicts with "
            f"derived canonical workload={workload!r}"
        )

    history_comparison: dict[str, Any] | None = None
    reg_reasons: list[str] = []

    if kind == "vllm_standalone" and vllm_cases and history_ledger:
        # P2-5: Retain a comparison record for EVERY planned/observed case so partial
        # matches never hide unmatched suite cases behind a clean FLAT/IMPROVED summary.
        matched_entries: list[tuple[dict[str, Any], dict[str, Any], list[str]]] = []
        mismatch_entries: list[tuple[dict[str, Any], dict[str, Any]]] = []
        all_case_comps: list[dict[str, Any]] = []
        for case_entry in vllm_cases:
            c_metrics = {
                "steady_gen_tok_s": case_entry["steady_gen_tok_s"],
                "ragged_gen_tok_s": case_entry["ragged_gen_tok_s"],
                "engine_init_s": case_entry.get("engine_init_s"),
            }
            comp, c_regs = compare_against_history(
                model_id=history_model_id,
                kind=kind,
                workload=case_entry["workload"],
                metrics=c_metrics,
                history_ledger=history_ledger,
                compare_mode=compare_mode,
                compare_date=compare_date,
                compare_version=compare_version,
                compare_commit=compare_commit,
            )
            if comp is None:
                continue
            for w_msg in comp.get("warnings") or ():
                if w_msg not in warnings:
                    warnings.append(w_msg)
            cid_tag = case_entry.get("case_id") or case_entry.get("workload") or "case"
            comp_with_case = {**comp, "case_id": cid_tag}
            all_case_comps.append(comp_with_case)
            if comp["verdict"] == VERDICT_WORKLOAD_MISMATCH:
                mismatch_entries.append((case_entry, comp_with_case))
            else:
                matched_entries.append((case_entry, comp_with_case, c_regs))

        if all_case_comps:
            matched_ids = [
                str(c.get("case_id") or c.get("workload") or "case")
                for c, _, _ in matched_entries
            ]
            unmatched_ids = [
                str(c.get("case_id") or c.get("workload") or "case")
                for c, _ in mismatch_entries
            ]
            if len(matched_entries) == 1 and not mismatch_entries:
                chosen_case, base_comp, reg_reasons = matched_entries[0]
                workload = chosen_case["workload"] or workload
                steady_tok_s = chosen_case["steady_gen_tok_s"]
                ragged_tok_s = chosen_case["ragged_gen_tok_s"]
                history_comparison = {
                    **base_comp,
                    "total_cases": len(vllm_cases),
                    "matched_cases": 1,
                    "unmatched_cases": 0,
                    "matched_case_ids": matched_ids,
                    "unmatched_case_ids": [],
                    "case_comparisons": all_case_comps,
                }
            elif matched_entries:
                combined_metrics: dict[str, dict[str, Any]] = {}
                summary_parts: list[str] = []
                verdicts: list[str] = []
                for chosen_case, comp, c_regs in matched_entries:
                    cid_tag = chosen_case.get("case_id") or chosen_case.get("workload") or "case"
                    verdicts.append(comp["verdict"])
                    for mk, mv in comp["metrics"].items():
                        combined_metrics[f"{cid_tag}.{mk}"] = mv
                    summary_parts.append(f"[{cid_tag}] {comp['summary']}")
                    for rr_msg in c_regs:
                        reg_reasons.append(f"[{cid_tag}] {rr_msg}")
                for u_case, u_comp in mismatch_entries:
                    cid_tag = u_case.get("case_id") or u_case.get("workload") or "case"
                    summary_parts.append(f"[{cid_tag}] {u_comp['summary']}")
                if VERDICT_REGRESSION in verdicts:
                    overall_v = VERDICT_REGRESSION
                elif VERDICT_IMPROVED in verdicts:
                    overall_v = VERDICT_IMPROVED
                else:
                    overall_v = VERDICT_FLAT
                last_case, last_comp, _ = matched_entries[-1]
                workload = last_case["workload"] or workload
                steady_tok_s = last_case["steady_gen_tok_s"]
                ragged_tok_s = last_case["ragged_gen_tok_s"]
                history_comparison = {
                    "model_id": history_model_id,
                    "stage": "inference",
                    "compare_mode": compare_mode,
                    "current_workload": ", ".join(
                        c["workload"] for c in vllm_cases if c.get("workload")
                    ),
                    "available_workloads": last_comp["available_workloads"],
                    "prev_best": last_comp["prev_best"],
                    "verdict": overall_v,
                    "total_cases": len(vllm_cases),
                    "matched_cases": len(matched_entries),
                    "unmatched_cases": len(mismatch_entries),
                    "matched_case_ids": matched_ids,
                    "unmatched_case_ids": unmatched_ids,
                    "summary": "; ".join(summary_parts),
                    "metrics": combined_metrics,
                    "case_comparisons": all_case_comps,
                }
            else:  # all unmatched
                last_case, last_comp = mismatch_entries[-1]
                workload = last_case["workload"] or workload
                summary_parts = [
                    f"[{u_case.get('case_id') or u_case.get('workload') or 'case'}] {u_comp['summary']}"
                    for u_case, u_comp in mismatch_entries
                ]
                history_comparison = {
                    "model_id": history_model_id,
                    "stage": "inference",
                    "compare_mode": compare_mode,
                    "current_workload": ", ".join(
                        c["workload"] for c, _ in mismatch_entries if c.get("workload")
                    ),
                    "available_workloads": last_comp["available_workloads"],
                    "prev_best": None,
                    "verdict": VERDICT_WORKLOAD_MISMATCH,
                    "total_cases": len(vllm_cases),
                    "matched_cases": 0,
                    "unmatched_cases": len(mismatch_entries),
                    "matched_case_ids": [],
                    "unmatched_case_ids": unmatched_ids,
                    "summary": "; ".join(summary_parts),
                    "metrics": {},
                    "case_comparisons": all_case_comps,
                }
    else:
        compare_metrics: dict[str, float | None] = {
            "steady_gen_tok_s": steady_tok_s,
            "ragged_gen_tok_s": ragged_tok_s,
            "engine_init_s": engine_init_s,
            "mfu_6n_2250": mfu_val,
            "step_ms": step_ms_val,
            "peak_hbm_gib": hbm_val,
            "med_step_s": med_step_s,
        }
        compare_metrics.update(kernel_metrics)

        history_comparison, reg_reasons = compare_against_history(
            model_id=history_model_id,
            kind=kind,
            workload=workload,
            metrics=compare_metrics,
            history_ledger=history_ledger,
            compare_mode=compare_mode,
            compare_date=compare_date,
            compare_version=compare_version,
            compare_commit=compare_commit,
        )
        if history_comparison is not None:
            for w_msg in history_comparison.get("warnings") or ():
                if w_msg not in warnings:
                    warnings.append(w_msg)
    reasons.extend(reg_reasons)

    return {
        "job_id": job["job_id"],
        "wave": job["wave"],
        "model_id": model_id,
        "kind": kind,
        "status": STATUS_PASS if not reasons else STATUS_FAIL,
        "reasons": reasons,
        "warnings": warnings,
        "zero_ulp_ok": zero_ulp_ok,
        "degradations_count": degradations_count,
        "allocator_oom_retries": oom_retries,
        "workload": workload,
        "mfu_6n_2250": mfu_val,
        "sft_mfu_min_pct": sft_min_mfu,
        "step_ms": step_ms_val,
        "jitter_ratio": jitter_ratio,
        "peak_hbm_gib": hbm_val,
        "peak_mem_reserved_gib": peak_mem_reserved_gib,
        "engine_init_s": engine_init_s,
        "steady_gen_tok_s": steady_tok_s,
        "ragged_gen_tok_s": ragged_tok_s,
        "med_step_s": med_step_s,
        "diff_max": diff_max,
        "completed_steps": completed_steps,
        "kernel_metrics": kernel_metrics or None,
        "vllm_case_results": vllm_cases or None,
        "history_verdict": (
            history_comparison["verdict"] if history_comparison is not None else None
        ),
        "history_comparison": history_comparison,
    }


def append_history_records(
    scorecard: Mapping[str, Any],
    *,
    history_dir: Path = DEFAULT_HISTORY_DIR,
    date: str | None = None,
    version: str = "v0.2.0",
    commit: str = "unknown",
    experiment_ref: str = "docs/benchmarks/README.md",
    comment: str,
) -> list[dict[str, Any]]:
    """Append verified PASSING Wave 1-4 records to ``<history_dir>/<model>.jsonl`` (append-only).

    Merges per-model Wave 1 ``kernel_benchmark_fast`` + ``kernel_benchmark_canary_plus1``
    results into a single complete ``stage="kernel"`` record and skips incomplete records
    lacking stage-required primary metrics (e.g. half-Wave-1 or Step-0-only RL runs).
    """
    if not isinstance(comment, str) or not comment.strip():
        raise ValueError(
            "append_history_records requires a non-empty 'comment' explaining why metrics changed "
            "or what optimization/release produced this record."
        )
    rec_date = date or datetime.now(timezone.utc).strftime("%Y-%m-%d")
    out_dir = Path(history_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    stage_map = {
        "kernel_benchmark_fast": "kernel",
        "kernel_benchmark_canary_plus1": "kernel",
        "vllm_standalone": "inference",
        "sft_standalone": "sft",
        "rl_smoke": "rl",
    }

    results = list(scorecard.get("results") or ())

    # Track models whose Wave 1 kernel suite had any non-passing job so half-failed
    # fast/canary_plus1 pairs never append to stage="kernel".
    kernel_ineligible_models: set[str] = set()
    for row in results:
        if str(row.get("kind", "")) in ("kernel_benchmark_fast", "kernel_benchmark_canary_plus1"):
            deg_cnt = row.get("degradations_count")
            oom_cnt = row.get("allocator_oom_retries")
            if (
                row.get("status") != STATUS_PASS
                or row.get("zero_ulp_ok") is False
                or (deg_cnt is not None and deg_cnt != 0)
                or (oom_cnt is not None and oom_cnt != 0)
            ):
                kernel_ineligible_models.add(str(row.get("model_id", "")))

    kernel_buckets: dict[tuple[str, str], dict[str, Any]] = {}
    appended: list[dict[str, Any]] = []

    def _emit_record(
        *,
        model_id: str,
        stage: str,
        workload: str,
        metrics: Mapping[str, Any],
        source_tag: str,
    ) -> None:
        spec = ALL_RELEASE_SPECS_BY_ID.get(model_id)
        target_model = spec.history_model_id or model_id if spec is not None else model_id
        raw_record: dict[str, Any] = {
            "date": rec_date,
            "version": version,
            "commit": commit,
            "model": target_model,
            "stage": stage,
            "workload": workload.strip(),
            "metrics": dict(metrics),
            "experiment_ref": experiment_ref,
            "comment": comment.strip(),
            "gate_eligible": not (spec is not None and spec.is_tierb),
        }
        if spec is not None and spec.is_tierb:
            raw_record["gate_ineligible_reason"] = (
                f"reduced Tier-B proxy profile ({spec.model_id}); not a full-model certification"
            )
        clean_rec = validate_history_record(
            raw_record, source_label=f"append_history({source_tag})"
        )
        target_file = out_dir / f"{clean_rec['model']}.jsonl"
        line = json.dumps(clean_rec, separators=(",", ":"), ensure_ascii=True) + "\n"
        with target_file.open("a", encoding="utf-8") as fh:
            fh.write(line)
        appended.append(clean_rec)

    for row in results:
        if row.get("status") != STATUS_PASS:
            continue
        kind = str(row.get("kind", ""))
        stage = stage_map.get(kind)
        if stage is None:
            continue
        if row.get("zero_ulp_ok") is False:
            continue
        if stage in ("inference", "sft", "rl"):
            if row.get("degradations_count") != 0 or row.get("allocator_oom_retries") != 0:
                continue
        else:
            if (row.get("degradations_count") not in (0, None)) or (
                row.get("allocator_oom_retries") not in (0, None)
            ):
                continue

        model_id = str(row["model_id"])
        workload = row.get("workload")

        if stage == "kernel":
            if model_id in kernel_ineligible_models:
                continue
            if not isinstance(workload, str) or not workload.strip():
                continue
            km = row.get("kernel_metrics") or {}
            if not isinstance(km, Mapping):
                continue
            bucket = kernel_buckets.setdefault((model_id, workload.strip()), {})
            for mk, mv in sorted(km.items()):
                if _is_positive_number(mv):
                    bucket[str(mk)] = round(float(mv), 4)
            continue

        if stage == "inference":
            vllm_cases = row.get("vllm_case_results")
            if isinstance(vllm_cases, list) and vllm_cases:
                seen_workloads: set[str] = set()
                for c_entry in vllm_cases:
                    if not isinstance(c_entry, Mapping):
                        continue
                    c_workload = c_entry.get("workload")
                    if not isinstance(c_workload, str) or not c_workload.strip():
                        continue
                    if c_workload.strip() in seen_workloads:
                        continue
                    # Never inherit suite-level parity onto an unchecked/failing case (P0-4).
                    if c_entry.get("zero_ulp_ok") is not True:
                        continue
                    if not _is_positive_number(c_entry.get("steady_gen_tok_s")):
                        continue
                    seen_workloads.add(c_workload.strip())
                    c_metrics: dict[str, Any] = {
                        "steady_gen_tok_s": round(float(c_entry["steady_gen_tok_s"]), 3),
                        "zero_ulp_ok": True,
                    }
                    if _is_positive_number(c_entry.get("ragged_gen_tok_s")):
                        c_metrics["ragged_gen_tok_s"] = round(
                            float(c_entry["ragged_gen_tok_s"]), 3
                        )
                    c_init = (
                        c_entry.get("engine_init_s")
                        if _is_positive_number(c_entry.get("engine_init_s"))
                        else row.get("engine_init_s")
                    )
                    if _is_positive_number(c_init):
                        c_metrics["engine_init_s"] = round(float(c_init), 2)
                    _emit_record(
                        model_id=model_id,
                        stage="inference",
                        workload=c_workload,
                        metrics=c_metrics,
                        source_tag=f"{row['job_id']}:{c_entry.get('case_id') or c_workload}",
                    )
                continue

            if not isinstance(workload, str) or not workload.strip():
                continue
            if row.get("zero_ulp_ok") is not True:
                continue
            if not _is_positive_number(row.get("steady_gen_tok_s")):
                continue
            metrics: dict[str, Any] = {
                "steady_gen_tok_s": round(float(row["steady_gen_tok_s"]), 3),
                "zero_ulp_ok": True,
            }
            if _is_positive_number(row.get("ragged_gen_tok_s")):
                metrics["ragged_gen_tok_s"] = round(float(row["ragged_gen_tok_s"]), 3)
            if _is_positive_number(row.get("engine_init_s")):
                metrics["engine_init_s"] = round(float(row["engine_init_s"]), 2)
            _emit_record(
                model_id=model_id,
                stage="inference",
                workload=workload,
                metrics=metrics,
                source_tag=str(row["job_id"]),
            )
            continue

        if not isinstance(workload, str) or not workload.strip():
            continue

        if stage == "sft":
            if not _is_positive_number(row.get("mfu_6n_2250")):
                continue
            metrics = {"mfu_6n_2250": round(float(row["mfu_6n_2250"]), 2)}
            if _is_positive_number(row.get("step_ms")):
                metrics["step_ms"] = round(float(row["step_ms"]), 2)
            if _is_positive_number(row.get("peak_hbm_gib")):
                metrics["peak_hbm_gib"] = round(float(row["peak_hbm_gib"]), 2)
            metrics["oom_retries"] = int(row["allocator_oom_retries"])
            _emit_record(
                model_id=model_id,
                stage="sft",
                workload=workload,
                metrics=metrics,
                source_tag=str(row["job_id"]),
            )
        elif stage == "rl":
            if row.get("zero_ulp_ok") is not True:
                continue
            if not _is_positive_number(row.get("med_step_s")):
                continue
            if row.get("diff_max") != 0.0:
                continue
            metrics = {"med_step_s": round(float(row["med_step_s"]), 3), "diff_max": 0.0}
            if _is_positive_number(row.get("peak_hbm_gib")):
                metrics["peak_hbm_gib"] = round(float(row["peak_hbm_gib"]), 2)
            _emit_record(
                model_id=model_id,
                stage="rl",
                workload=workload,
                metrics=metrics,
                source_tag=str(row["job_id"]),
            )

    # Emit ONE merged stage="kernel" record per model when BOTH fast gm_* and canary_plus1 are present.
    for (model_id, k_workload), k_metrics in kernel_buckets.items():
        has_gm = any(k.startswith("gm_") and _is_positive_number(v) for k, v in k_metrics.items())
        has_canary = _is_positive_number(k_metrics.get("canary_plus1_max_ratio"))
        if not (has_gm and has_canary):
            continue
        ordered_metrics: dict[str, Any] = {
            "canary_plus1_max_ratio": k_metrics["canary_plus1_max_ratio"]
        }
        for mk in sorted(k for k in k_metrics if k != "canary_plus1_max_ratio"):
            ordered_metrics[mk] = k_metrics[mk]
        _emit_record(
            model_id=model_id,
            stage="kernel",
            workload=k_workload,
            metrics=ordered_metrics,
            source_tag=f"w1_kbench_merged_{model_id}",
        )

    return appended


def _rebase_artifact_relpath(job: Mapping[str, Any], plan_output_dir: Path | None) -> Path | None:
    rel = job.get("artifact_relpath")
    if isinstance(rel, str) and rel.strip():
        return Path(rel.strip())
    art = job.get("artifact_json")
    if art and plan_output_dir is not None:
        try:
            return Path(str(art)).relative_to(plan_output_dir)
        except ValueError:
            pass
    return None


def _resolve_job_artifact_candidates(
    job: Mapping[str, Any],
    scorecard_dir: Path,
    *,
    plan_output_dir: Path | None = None,
) -> list[Path]:
    """Resolve strictly kind-scoped artifact candidates inside ``scorecard_dir`` (P1-2).

    Never crosses job boundaries (e.g. ``rl_gate1_artifact.json`` is restricted
    exclusively to ``kind == 'rl_smoke'``) and never reads outside ``scorecard_dir``.
    """
    jid = str(job["job_id"])
    mid = str(job["model_id"])
    wave = int(job["wave"])
    kind = str(job["kind"])

    candidates: list[Path] = []
    rel_art = _rebase_artifact_relpath(job, plan_output_dir)
    if rel_art is not None:
        candidates.append(scorecard_dir / rel_art)
    candidates.append(scorecard_dir / f"{jid}.json")
    candidates.append(scorecard_dir / f"wave{wave}" / f"{jid}.json")

    if kind == "rl_smoke":
        candidates.extend(
            [
                scorecard_dir / f"wave{wave}" / f"rl_{mid}" / "rl_gate1_artifact.json",
                scorecard_dir / f"rl_{mid}" / "rl_gate1_artifact.json",
                scorecard_dir / jid / "rl_gate1_artifact.json",
            ]
        )
    elif kind == "sft_standalone":
        candidates.extend(
            [
                scorecard_dir / f"wave{wave}" / f"sft_{mid}.json",
                scorecard_dir / f"sft_{mid}.json",
            ]
        )
    elif kind == "vllm_standalone":
        suite = str(job.get("vllm_suite") or "")
        fname = f"vllm_{mid}_concurrency.json" if suite == "concurrency" else f"vllm_{mid}.json"
        candidates.extend(
            [
                scorecard_dir / f"wave{wave}" / fname,
                scorecard_dir / fname,
            ]
        )
    elif kind in PYTEST_ARTIFACT_JOB_KINDS:
        if kind == "tiny_lifecycle":
            candidates.extend(
                [
                    scorecard_dir / f"wave{wave}" / f"lifecycle_{mid}.json",
                    scorecard_dir / f"lifecycle_{mid}.json",
                ]
            )

    deduped: list[Path] = []
    seen: set[Path] = set()
    for cand in candidates:
        if cand not in seen:
            seen.add(cand)
            deduped.append(cand)
    return deduped


def _resolve_rl_out_dir(
    job: Mapping[str, Any],
    scorecard_dir: Path | None,
    *,
    plan_output_dir: Path | None = None,
) -> Path | None:
    """Resolve RL output directory strictly inside ``scorecard_dir`` when aggregating offline (P1-2)."""
    candidates: list[Path] = []
    if scorecard_dir is not None:
        rel_art = _rebase_artifact_relpath(job, plan_output_dir)
        if rel_art is not None and rel_art.parent != Path("."):
            candidates.append(scorecard_dir / rel_art.parent)
        jid = str(job["job_id"])
        mid = str(job["model_id"])
        wave = int(job["wave"])
        candidates.extend(
            [
                scorecard_dir / f"wave{wave}" / f"rl_{mid}",
                scorecard_dir / f"rl_{mid}",
                scorecard_dir / jid,
                scorecard_dir / f"wave{wave}" / jid,
            ]
        )
    elif job.get("artifact_json"):
        candidates.append(Path(str(job["artifact_json"])).parent)
    for cand in candidates:
        if cand.is_dir():
            return cand
    return None


def aggregate_scorecard(
    plan: Mapping[str, Any],
    *,
    scorecard_dir: Path | None = None,
    job_results: Mapping[str, Mapping[str, Any]] | None = None,
    history_ledger: Mapping[str, Sequence[Mapping[str, Any]]] | None = None,
    history_dir: Path | None = None,
    compare_mode: str = "best",
    compare_date: str | None = None,
    compare_version: str | None = None,
    compare_commit: str | None = None,
) -> dict[str, Any]:
    """Aggregate job artifacts or execution results into a unified release scorecard."""
    explicit = dict(job_results or {})
    plan_output_dir = Path(str(plan["output_dir"])) if plan.get("output_dir") else None
    plan_repo_root = Path(str(plan["repo_root"])) if plan.get("repo_root") else REPO_ROOT
    rows: list[dict[str, Any]] = []

    for job in plan["jobs"]:
        jid = job["job_id"]
        if jid in explicit:
            rows.append(dict(explicit[jid]))
            continue
        payload: dict[str, Any] | None = None
        rl_dir: Path | None = None
        if scorecard_dir is not None:
            mid = str(job["model_id"])
            wave = int(job["wave"])
            kind = str(job["kind"])

            # P1-4: For Wave 1 kbench, prefer fresh synthesis from raw per-family summaries
            # inside scorecard_dir rather than trusting a potentially stale summary.json.
            if kind in ("kernel_benchmark_fast", "kernel_benchmark_canary_plus1"):
                k_tag = (
                    f"kbench_fast_{mid}"
                    if kind == "kernel_benchmark_fast"
                    else f"kbench_plus1_{mid}"
                )
                synth_job = {
                    **job,
                    "runs_dir": None,
                    "artifact_json": None,
                }
                payload = synthesize_wave1_kernel_payload(
                    synth_job,
                    search_roots=(
                        scorecard_dir / f"wave{wave}" / k_tag / "runs",
                        scorecard_dir / f"wave{wave}" / k_tag,
                        scorecard_dir / k_tag / "runs",
                        scorecard_dir / k_tag,
                        scorecard_dir / jid,
                        scorecard_dir / f"wave{wave}" / jid,
                    ),
                    repo_root=plan_repo_root,
                )

            if payload is None:
                for cand in _resolve_job_artifact_candidates(
                    job, scorecard_dir, plan_output_dir=plan_output_dir
                ):
                    # R2-P1-3: When offline Wave 1 synthesis returns None (raw per-family
                    # reports absent), never fall back to a stale results/summary.json.
                    if (
                        kind in ("kernel_benchmark_fast", "kernel_benchmark_canary_plus1")
                        and cand.name == "summary.json"
                        and cand.parent.name == "results"
                    ):
                        continue
                    if cand.is_file():
                        try:
                            payload = json.loads(cand.read_text(encoding="utf-8"))
                        except json.JSONDecodeError:
                            payload = {"status": "fail", "parse_error": f"invalid JSON in {cand}"}
                        break

            # P1-3: Offline pytest JUnit XML fallback inside scorecard_dir.
            if payload is None and kind in PYTEST_ARTIFACT_JOB_KINDS:
                junit_cands: list[Path] = []
                if isinstance(job.get("junit_xml_relpath"), str) and job["junit_xml_relpath"]:
                    junit_cands.append(scorecard_dir / str(job["junit_xml_relpath"]))
                junit_cands.extend(
                    [
                        scorecard_dir / f"{jid}.junit.xml",
                        scorecard_dir / f"wave{wave}" / f"{jid}.junit.xml",
                    ]
                )
                for jc in junit_cands:
                    if jc.is_file():
                        payload = parse_pytest_junit_xml(
                            jc,
                            expected_min_executed=int(job.get("expected_min_executed") or 1),
                            expected_tests=list(job.get("expected_tests") or ()),
                            allow_skipped=(kind != "tiny_lifecycle"),
                        )
                        break

            if kind == "rl_smoke":
                rl_dir = _resolve_rl_out_dir(
                    job, scorecard_dir, plan_output_dir=plan_output_dir
                )
        rows.append(
            evaluate_job_result(
                job,
                payload,
                rl_out_dir=rl_dir,
                history_ledger=history_ledger,
                compare_mode=compare_mode,
                compare_date=compare_date,
                compare_version=compare_version,
                compare_commit=compare_commit,
                repo_root=plan_repo_root,
            )
        )

    # P1-12 / R2-P1-8: Enforce declared stage dependencies across both PASS certification
    # and history admission — any prerequisite != PASS (including PLANNED or missing) blocks.
    rows_by_id = {r["job_id"]: r for r in rows}
    for job in plan["jobs"]:
        deps = list(job.get("depends_on") or ())
        if not deps:
            continue
        row = rows_by_id.get(job["job_id"])
        if row is None:
            continue
        for dep_id in deps:
            dep_row = rows_by_id.get(dep_id)
            if row["status"] == STATUS_PASS and (
                dep_row is None or dep_row["status"] != STATUS_PASS
            ):
                dep_status = "MISSING" if dep_row is None else dep_row["status"]
                row["status"] = STATUS_FAIL
                msg = f"BLOCKED: prerequisite {dep_id} did not PASS (status={dep_status})"
                if msg not in row["reasons"]:
                    row["reasons"].append(msg)

    counts = {
        STATUS_PASS: sum(1 for r in rows if r["status"] == STATUS_PASS),
        STATUS_FAIL: sum(1 for r in rows if r["status"] == STATUS_FAIL),
        STATUS_MISSING_CHECKPOINT: sum(
            1 for r in rows if r["status"] == STATUS_MISSING_CHECKPOINT
        ),
        STATUS_PLANNED: sum(1 for r in rows if r["status"] == STATUS_PLANNED),
    }

    history_counts = {
        VERDICT_IMPROVED: sum(
            1 for r in rows if r.get("history_verdict") == VERDICT_IMPROVED
        ),
        VERDICT_FLAT: sum(1 for r in rows if r.get("history_verdict") == VERDICT_FLAT),
        VERDICT_REGRESSION: sum(
            1 for r in rows if r.get("history_verdict") == VERDICT_REGRESSION
        ),
        VERDICT_WORKLOAD_MISMATCH: sum(
            1 for r in rows if r.get("history_verdict") == VERDICT_WORKLOAD_MISMATCH
        ),
    }
    regressions = [
        {
            "job_id": r["job_id"],
            "model_id": r["model_id"],
            "kind": r["kind"],
            "workload": r.get("workload"),
            "summary": r["history_comparison"]["summary"],
        }
        for r in rows
        if r.get("history_verdict") == VERDICT_REGRESSION and r.get("history_comparison")
    ]
    workload_mismatches = [
        {
            "job_id": r["job_id"],
            "model_id": r["model_id"],
            "kind": r["kind"],
            "current_workload": r["history_comparison"]["current_workload"],
            "available_workloads": r["history_comparison"]["available_workloads"],
            "unmatched_case_ids": r["history_comparison"].get("unmatched_case_ids"),
        }
        for r in rows
        if r.get("history_comparison")
        and (
            r.get("history_verdict") == VERDICT_WORKLOAD_MISMATCH
            or int(r["history_comparison"].get("unmatched_cases") or 0) > 0
        )
    ]

    warnings_summary = [
        {
            "job_id": r["job_id"],
            "model_id": r["model_id"],
            "kind": r["kind"],
            "warnings": list(r.get("warnings") or ()),
        }
        for r in rows
        if r.get("warnings")
    ]

    plan_errors: list[str] = []
    if len(rows) == 0:
        # P0-8: Empty qualification plan MUST fail closed (never STATUS_PASS).
        overall = STATUS_FAIL
        incompat = plan.get("incompatible_selections") or []
        detail = (
            "; ".join(str(item.get("reason", "")) for item in incompat)
            if incompat
            else f"selected_models={plan.get('selected_models')}, selected_waves={plan.get('selected_waves')}"
        )
        plan_errors.append(f"empty qualification plan: 0 executable jobs generated ({detail})")
    elif counts[STATUS_FAIL] > 0:
        overall = STATUS_FAIL
    elif counts[STATUS_MISSING_CHECKPOINT] > 0:
        overall = STATUS_MISSING_CHECKPOINT
    elif counts[STATUS_PLANNED] > 0:
        overall = STATUS_PLANNED
    else:
        overall = STATUS_PASS

    return {
        "schema_version": SCHEMA_VERSION,
        "overall_status": overall,
        "empty_plan": len(rows) == 0,
        "plan_errors": plan_errors,
        "counts": counts,
        "total_jobs": len(rows),
        "warnings_count": sum(len(w["warnings"]) for w in warnings_summary),
        "warnings": warnings_summary,
        "checkpoint_inventory": plan["checkpoint_inventory"],
        "missing_checkpoints": plan["missing_checkpoints"],
        "invalid_checkpoints": list(plan.get("invalid_checkpoints") or ()),
        "hard_exit_gates": plan["hard_exit_gates"],
        "history_summary": {
            "history_dir": str(history_dir) if history_dir is not None else None,
            "compare_mode": compare_mode,
            "filters": {
                "date": compare_date,
                "version": compare_version,
                "commit": compare_commit,
            },
            "counts": history_counts,
            "regressions": regressions,
            "workload_mismatches": workload_mismatches,
        },
        "results": rows,
    }


def render_markdown_scorecard(
    plan: Mapping[str, Any],
    scorecard: Mapping[str, Any],
) -> str:
    """Render a concise Markdown 4-wave release qualification schedule & scorecard."""
    allowlist_desc = ", ".join(
        f"`{m} >= {float(cfg['min_mfu_pct']):.1f}%`"
        for m, cfg in SFT_MFU_ALLOWLIST.items()
    )
    h_sum = scorecard.get("history_summary") or {}
    h_counts = h_sum.get("counts") or {}
    h_dir = h_sum.get("history_dir")
    lines: list[str] = [
        "# Release Qualification Scorecard",
        "",
        f"- **Overall status:** `{scorecard['overall_status']}`",
        f"- **Models root:** `{plan['models_root']}`",
        f"- **Dataset path:** `{plan['dataset_path']}`",
        (
            f"- **Job counts:** total={scorecard['total_jobs']}, "
            f"PASS={scorecard['counts'][STATUS_PASS]}, "
            f"FAIL={scorecard['counts'][STATUS_FAIL]}, "
            f"MISSING_CHECKPOINT={scorecard['counts'][STATUS_MISSING_CHECKPOINT]}, "
            f"PLANNED={scorecard['counts'][STATUS_PLANNED]}"
        ),
        (
            f"- **Hard exit gates:** `0-ULP` parity, `degradations=[]`, "
            f"`allocator_oom_retries == 0`, steady `jitter_ratio <= {STEADY_JITTER_MAX_RATIO:.2f}x` "
            f"(`{ALERT_JITTER_FAIL}`), SFT `6N MFU >= {DEFAULT_SFT_MFU_MIN_PCT:.1f}%` "
            f"(`@2250`; allowlist: {allowlist_desc}), and zero unacknowledged regressions vs Prev Best "
            "(Wave 1 uses `--tier fast` + `--canary-plus1`, no `--tier full`)"
        ),
        (
            f"- **Headroom & init alerts:** `{ALERT_HBM_HEADROOM_WARN}` when "
            f"`peak_mem_reserved_gib > {HBM_HEADROOM_WARN_GIB:.1f} GiB`, "
            f"`{ALERT_ENGINE_INIT_WARN}` when vLLM `engine_init_s > {VLLM_ENGINE_INIT_WARN_S:.0f}s` "
            f"(or > +{VLLM_ENGINE_INIT_REGRESSION_REL_PCT:.0f}% vs Prev Best); "
            f"active alerts={int(scorecard.get('warnings_count') or 0)}"
        ),
        (
            f"- **Prev Best history ledger:** `{h_dir or 'disabled'}` "
            f"(mode=`{h_sum.get('compare_mode', 'best')}`, "
            f"IMPROVED={h_counts.get(VERDICT_IMPROVED, 0)}, "
            f"FLAT={h_counts.get(VERDICT_FLAT, 0)}, "
            f"REGRESSION={h_counts.get(VERDICT_REGRESSION, 0)}, "
            f"WORKLOAD_MISMATCH={h_counts.get(VERDICT_WORKLOAD_MISMATCH, 0)})"
        ),
        "",
        "## Checkpoint Inventory",
        "",
        "| Model | Topology | Status | Path |",
        "| --- | --- | --- | --- |",
    ]
    for mid in plan["selected_models"]:
        info = plan["checkpoint_inventory"][mid]
        ckpt_str = f"`{info['checkpoint_path']}`" if info["checkpoint_path"] else "*(missing)*"
        lines.append(
            f"| `{mid}` ({info['display_name']}) | `{info['topology_class']}` | "
            f"`{info['status']}` | {ckpt_str} |"
        )

    lines.extend(
        [
            "",
            "## 4-Wave Qualification Matrix",
            "",
            "| Wave | Job ID | Model | Kind | Status | 0-ULP | Degradations | OOM Retries | Jitter (max/med) | 6N MFU @2250 | Peak HBM (GiB) | Init (s) | Prev Best Verdict | Notes |",
            "| ---: | --- | --- | --- | --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | --- | --- |",
        ]
    )
    compared_rows: list[dict[str, Any]] = []
    for row in scorecard["results"]:
        z_str = "-" if row["zero_ulp_ok"] is None else ("PASS" if row["zero_ulp_ok"] else "FAIL")
        deg_str = "-" if row.get("degradations_count") is None else str(row["degradations_count"])
        oom_str = "-" if row.get("allocator_oom_retries") is None else str(row["allocator_oom_retries"])
        jit_str = "-" if row.get("jitter_ratio") is None else f"{row['jitter_ratio']:.3f}x"
        mfu_str = "-" if row["mfu_6n_2250"] is None else f"{row['mfu_6n_2250']:.2f}%"
        hbm_str = "-" if row["peak_hbm_gib"] is None else f"{row['peak_hbm_gib']:.2f}"
        init_str = "-" if row.get("engine_init_s") is None else f"{row['engine_init_s']:.1f}"
        hv_str = f"`{row['history_verdict']}`" if row.get("history_verdict") else "-"
        note_parts = list(row.get("reasons") or ()) + list(row.get("warnings") or ())
        notes = "; ".join(note_parts) or "-"
        lines.append(
            f"| {row['wave']} | `{row['job_id']}` | `{row['model_id']}` | `{row['kind']}` | "
            f"`{row['status']}` | {z_str} | {deg_str} | "
            f"{oom_str} | {jit_str} | {mfu_str} | {hbm_str} | {init_str} | {hv_str} | {notes} |"
        )
        if row.get("history_comparison"):
            compared_rows.append(row)

    if compared_rows:
        lines.extend(
            [
                "",
                "## Historical Performance Comparison (Prev Best vs Current)",
                "",
                "| Job ID | Model | Stage | Workload | Metric | Prev Best (date@sha) -> Current (Delta / Verdict) |",
                "| --- | --- | --- | --- | --- | --- |",
            ]
        )
        for row in compared_rows:
            comp = row["history_comparison"]
            w_str = f"`{comp.get('current_workload') or '<unspecified>'}`"
            if comp["verdict"] == VERDICT_WORKLOAD_MISMATCH:
                lines.append(
                    f"| `{row['job_id']}` | `{row['model_id']}` | `{comp['stage']}` | "
                    f"{w_str} | `-` | {comp['summary']} |"
                )
            else:
                for m_name, m_info in comp["metrics"].items():
                    lines.append(
                        f"| `{row['job_id']}` | `{row['model_id']}` | `{comp['stage']}` | "
                        f"{w_str} | `{m_name}` | {m_info['formatted']} |"
                    )

    return "\n".join(lines) + "\n"


def execute_local_plan(
    plan: Mapping[str, Any],
    *,
    repo_root: Path = REPO_ROOT,
    output_dir: Path = DEFAULT_OUTPUT_DIR,
    runner: Any | None = None,
    history_ledger: Mapping[str, Sequence[Mapping[str, Any]]] | None = None,
    history_dir: Path | None = None,
    compare_mode: str = "best",
    compare_date: str | None = None,
    compare_version: str | None = None,
    compare_commit: str | None = None,
) -> dict[str, Any]:
    """Execute single-node jobs locally (refusing missing/invalid checkpoints and failed prereqs)."""
    if plan.get("gpu_authorization") == "dry_run_placeholder" and (plan.get("jobs") or ()):
        raise ValueError(
            "Refusing to execute GPU jobs with dry-run placeholder GPU allocation: "
            "pass explicit --gpus <csv> or set CUDA_VISIBLE_DEVICES"
        )
    run_fn = subprocess.run if runner is None else runner
    output_dir.mkdir(parents=True, exist_ok=True)
    results_map: dict[str, dict[str, Any]] = {}
    raw_assigned = plan.get("assigned_gpus")
    assigned_gpus: list[int] = (
        [int(g) for g in raw_assigned]
        if isinstance(raw_assigned, Sequence) and not isinstance(raw_assigned, (str, bytes))
        else []
    )

    for job in plan["jobs"]:
        jid = job["job_id"]
        if job["status"] == STATUS_MISSING_CHECKPOINT or job.get("checkpoint_errors"):
            results_map[jid] = evaluate_job_result(
                job,
                None,
                history_ledger=history_ledger,
                compare_mode=compare_mode,
                compare_date=compare_date,
                compare_version=compare_version,
                compare_commit=compare_commit,
                repo_root=repo_root,
            )
            continue

        # P1-12: Block dependent jobs (e.g. RL) if prerequisite SFT did not PASS.
        failed_deps: list[str] = []
        for dep_id in job.get("depends_on") or ():
            dep_res = results_map.get(dep_id)
            if dep_res is not None and dep_res["status"] != STATUS_PASS:
                failed_deps.append(f"{dep_id} (status={dep_res['status']})")
        if job["kind"] == "rl_smoke" and not failed_deps:
            for prev_id, prev_res in results_map.items():
                if (
                    prev_res.get("kind") == "sft_standalone"
                    and prev_res.get("model_id") == job.get("model_id")
                    and prev_res.get("status") != STATUS_PASS
                ):
                    failed_deps.append(f"{prev_id} (status={prev_res['status']})")
        if failed_deps:
            blocked_row = evaluate_job_result(
                job,
                None,
                history_ledger=history_ledger,
                compare_mode=compare_mode,
                compare_date=compare_date,
                compare_version=compare_version,
                compare_commit=compare_commit,
                repo_root=repo_root,
            )
            blocked_row["status"] = STATUS_FAIL
            blocked_row["blocked_by"] = list(failed_deps)
            blocked_row["reasons"] = [
                f"BLOCKED: prerequisite {', '.join(failed_deps)} did not PASS; refusing to launch {jid}"
            ]
            results_map[jid] = blocked_row
            continue

        if int(job["nnodes"]) > 1:
            row = evaluate_job_result(
                job,
                None,
                history_ledger=history_ledger,
                compare_mode=compare_mode,
                compare_date=compare_date,
                compare_version=compare_version,
                compare_commit=compare_commit,
                repo_root=repo_root,
            )
            row["reasons"] = [
                f"multi-node job (nnodes={job['nnodes']}) requires cluster dispatch"
            ]
            results_map[jid] = row
            continue

        gpus_required = int(job.get("gpus_required") or 0)
        if gpus_required > 0 and gpus_required > len(assigned_gpus):
            row = evaluate_job_result(
                job,
                None,
                history_ledger=history_ledger,
                compare_mode=compare_mode,
                compare_date=compare_date,
                compare_version=compare_version,
                compare_commit=compare_commit,
                repo_root=repo_root,
            )
            row["status"] = STATUS_FAIL
            row["reasons"] = [
                f"insufficient authorized GPUs for local execution: job requires {gpus_required} GPU(s), "
                f"but plan authorizes only {len(assigned_gpus)} ({assigned_gpus})"
            ]
            results_map[jid] = row
            continue

        log_dir = output_dir / f"wave{job['wave']}" / "logs"
        log_dir.mkdir(parents=True, exist_ok=True)
        art = Path(job["artifact_json"])
        art.parent.mkdir(parents=True, exist_ok=True)

        # Remove stale synthesized summary / junit XML / RL receipts before execution (P1-3, P1-4, R3-P1-1).
        if job["kind"] in ("kernel_benchmark_fast", "kernel_benchmark_canary_plus1") and art.is_file():
            art.unlink()
        if job["kind"] == "rl_smoke":
            for stale_rl in (art, art.parent / "rl_terminal_receipt.json"):
                if stale_rl.is_file():
                    stale_rl.unlink()
            for suffix in (".actor.f32le.bin", ".rollout.f32le.bin", ".tokens.i64le.bin"):
                sidecar = art.with_name(f"{art.stem}{suffix}")
                if sidecar.is_file():
                    sidecar.unlink()
        if job["kind"] in PYTEST_ARTIFACT_JOB_KINDS:
            if art.is_file():
                art.unlink()
            if job.get("junit_xml"):
                jxml = Path(str(job["junit_xml"]))
                jxml.parent.mkdir(parents=True, exist_ok=True)
                if jxml.is_file():
                    jxml.unlink()

        child_env = sanitize_single_node_nccl_and_alloc_env(dict(os.environ), nnodes=1)
        if (
            job["kind"] not in ("kernel_benchmark_fast", "kernel_benchmark_canary_plus1")
            and assigned_gpus
        ):
            child_env["CUDA_VISIBLE_DEVICES"] = ",".join(str(g) for g in assigned_gpus)
        t0 = time.monotonic()
        proc = run_fn(
            job["command_argv"],
            cwd=str(repo_root),
            env=child_env,
            capture_output=True,
            text=True,
            check=False,
        )
        elapsed_s = time.monotonic() - t0
        (log_dir / f"{jid}.stdout.log").write_text(proc.stdout or "", encoding="utf-8")
        (log_dir / f"{jid}.stderr.log").write_text(proc.stderr or "", encoding="utf-8")

        payload: dict[str, Any] | None = None
        if job["kind"] in ("kernel_benchmark_fast", "kernel_benchmark_canary_plus1"):
            # P1-4: Always re-synthesize Wave 1 kernel payload from raw per-family summaries.
            payload = synthesize_wave1_kernel_payload(job, repo_root=repo_root)
            if payload is not None:
                art.parent.mkdir(parents=True, exist_ok=True)
                art.write_text(json.dumps(payload, indent=2, sort_keys=True) + "\n", encoding="utf-8")
        elif job["kind"] in PYTEST_ARTIFACT_JOB_KINDS:
            # P1-3: Parse JUnit XML emitted by pytest into a persistent JSON receipt.
            jxml_raw = job.get("junit_xml")
            if jxml_raw and Path(str(jxml_raw)).is_file():
                payload = parse_pytest_junit_xml(
                    Path(str(jxml_raw)),
                    expected_min_executed=int(job.get("expected_min_executed") or 1),
                    expected_tests=list(job.get("expected_tests") or ()),
                    allow_skipped=(job["kind"] != "tiny_lifecycle"),
                )
                art.write_text(json.dumps(payload, indent=2, sort_keys=True) + "\n", encoding="utf-8")
            elif art.is_file():
                try:
                    payload = json.loads(art.read_text(encoding="utf-8"))
                except json.JSONDecodeError:
                    payload = {"status": "fail", "parse_error": f"invalid JSON in {art}"}
        elif art.is_file():
            try:
                payload = json.loads(art.read_text(encoding="utf-8"))
            except json.JSONDecodeError:
                payload = {"status": "fail", "parse_error": f"invalid JSON in {art}"}

        rl_dir = art.parent if job["kind"] == "rl_smoke" else None
        res = evaluate_job_result(
            job,
            payload,
            returncode=int(proc.returncode),
            stderr_text=proc.stderr or "",
            stdout_text=proc.stdout or "",
            rl_out_dir=rl_dir,
            history_ledger=history_ledger,
            compare_mode=compare_mode,
            compare_date=compare_date,
            compare_version=compare_version,
            compare_commit=compare_commit,
            repo_root=repo_root,
        )
        res["elapsed_s"] = round(elapsed_s, 3)
        results_map[jid] = res

    return aggregate_scorecard(
        plan,
        job_results=results_map,
        history_ledger=history_ledger,
        history_dir=history_dir,
        compare_mode=compare_mode,
        compare_date=compare_date,
        compare_version=compare_version,
        compare_commit=compare_commit,
    )


def _escape_md_cell(text: str) -> str:
    return " ".join(str(text).split()).replace("|", "\\|")


def _summarize_comment(comment: str, *, max_len: int = 84) -> str:
    clean = " ".join(str(comment).split())
    if len(clean) <= max_len:
        return clean
    clipped = clean[: max_len - 3].rsplit(" ", 1)[0].rstrip(" ,;:-(")
    if not clipped:
        clipped = clean[: max_len - 3]
    return clipped + "..."


def _select_stage_current_best(
    records: Sequence[Mapping[str, Any]],
    stage: str,
) -> dict[str, Any] | None:
    """Select the single gate-eligible full-model Current Best record for ``stage`` (P1-21 / R2-P2-1).

    Returns ``None`` when no gate-eligible full-model record exists (never falls back to
    ineligible or ``|tier=`` proxy records).
    """
    target_stage = canonicalize_history_stage(stage)
    indexed = [
        (idx, rec)
        for idx, rec in enumerate(records)
        if canonicalize_history_stage(str(rec.get("stage", ""))) == target_stage
    ]
    if not indexed:
        return None
    eligible_full = [
        pair
        for pair in indexed
        if pair[1].get("gate_eligible", True) is not False
        and "|tier=" not in str(pair[1].get("workload", ""))
    ]
    if not eligible_full:
        return None
    indexed = eligible_full

    def _sort_key(pair: tuple[int, Mapping[str, Any]]) -> tuple[float, float, str, int]:
        idx, rec = pair
        m = rec.get("metrics") or {}
        date_s = str(rec.get("date", ""))
        if target_stage == "kernel":
            gm_vals = [
                float(v)
                for k, v in m.items()
                if str(k).startswith("gm_") and _is_positive_number(v)
            ]
            primary = (
                -(math.exp(sum(math.log(v) for v in gm_vals) / len(gm_vals)))
                if gm_vals
                else float("-inf")
            )
            secondary = (
                -float(m["canary_plus1_max_ratio"])
                if _is_positive_number(m.get("canary_plus1_max_ratio"))
                else float("-inf")
            )
        elif target_stage == "inference":
            primary = (
                float(m["steady_gen_tok_s"])
                if _is_positive_number(m.get("steady_gen_tok_s"))
                else float("-inf")
            )
            secondary = (
                float(m["ragged_gen_tok_s"])
                if _is_positive_number(m.get("ragged_gen_tok_s"))
                else float("-inf")
            )
        elif target_stage == "sft":
            primary = (
                float(m["mfu_6n_2250"])
                if _is_positive_number(m.get("mfu_6n_2250"))
                else float("-inf")
            )
            secondary = (
                -float(m["step_ms"])
                if _is_positive_number(m.get("step_ms"))
                else float("-inf")
            )
        else:  # rl
            primary = (
                -float(m["med_step_s"])
                if _is_positive_number(m.get("med_step_s"))
                else float("-inf")
            )
            secondary = (
                -float(m["peak_hbm_gib"])
                if _is_positive_number(m.get("peak_hbm_gib"))
                else float("-inf")
            )
        return (primary, secondary, date_s, idx)

    _, chosen = max(indexed, key=_sort_key)
    return dict(chosen)


def _format_stage_best_cell(stage: str, rec: Mapping[str, Any] | None) -> str:
    if rec is None:
        return "-"
    m = rec["metrics"]
    ref_tag = f"{rec['date']}@{rec['commit']}"
    workload = _escape_md_cell(str(rec["workload"]))
    note = _escape_md_cell(_summarize_comment(str(rec["comment"])))

    if stage == "kernel":
        gm_vals = [
            float(v)
            for k, v in m.items()
            if str(k).startswith("gm_") and _is_positive_number(v)
        ]
        gm_overall = (
            math.exp(sum(math.log(v) for v in gm_vals) / len(gm_vals))
            if gm_vals
            else 0.0
        )
        canary = float(m["canary_plus1_max_ratio"])
        return (
            f"**`{len(gm_vals)}f gm={gm_overall:.4f}x`**, `+1={canary:.4f}x` "
            f"(`{ref_tag}`, `{workload}`) — {note}"
        )
    if stage == "inference":
        steady = float(m["steady_gen_tok_s"])
        parts = [f"**`{steady:,.1f}`** steady"]
        if _is_positive_number(m.get("ragged_gen_tok_s")):
            parts.append(f"`{float(m['ragged_gen_tok_s']):,.1f}` ragged")
        return f"{' / '.join(parts)} tok/s (`{ref_tag}`, `{workload}`) — {note}"
    if stage == "sft":
        mfu = float(m["mfu_6n_2250"])
        parts = [f"**`{mfu:.2f}%`** 6N"]
        if _is_positive_number(m.get("step_ms")):
            parts.append(f"`{float(m['step_ms']):,.1f} ms`")
        if _is_positive_number(m.get("peak_hbm_gib")):
            parts.append(f"`{float(m['peak_hbm_gib']):.2f} GiB`")
        return f"{', '.join(parts)} (`{ref_tag}`, `{workload}`) — {note}"
    # rl
    step_s = float(m["med_step_s"])
    parts = [f"**`{step_s:.2f}s/step`**"]
    if _is_positive_number(m.get("peak_hbm_gib")):
        parts.append(f"`{float(m['peak_hbm_gib']):.2f} GiB`")
    if m.get("diff_max") == 0.0:
        parts.append("`0-ULP`")
    return f"{', '.join(parts)} (`{ref_tag}`, `{workload}`) — {note}"


def render_history_summary_markdown(history_dir: Path = DEFAULT_HISTORY_DIR) -> str:
    """Render deterministic single-source Markdown Current Best summary from ``history/*.jsonl``."""
    ledger = load_history_ledger(history_dir)
    ordered_ids: list[str] = [m.model_id for m in RELEASE_MODELS if m.model_id in ledger]
    for extra_id in sorted(ledger):
        if extra_id not in ordered_ids:
            ordered_ids.append(extra_id)

    lines: list[str] = [
        AUTO_HISTORY_BEGIN,
        (
            "<!-- Auto-generated by `python tools/run_release_qualification.py --render-docs` "
            "from `docs/benchmarks/history/*.jsonl`. Do not edit manually. -->"
        ),
        "",
        "| Model (Ledger) | Kernel (`stage=kernel`) | Inference / vLLM (`stage=inference`) | SFT (`stage=sft`) | RL (`stage=rl`) |",
        "| --- | --- | --- | --- | --- |",
    ]
    for mid in ordered_ids:
        recs = ledger.get(mid) or ()
        spec = RELEASE_MODELS_BY_ID.get(mid)
        label = spec.display_name if spec is not None else mid
        cells = [
            _format_stage_best_cell(stage, _select_stage_current_best(recs, stage))
            for stage in VALID_HISTORY_STAGES
        ]
        lines.append(
            f"| **{label}** ([`{mid}.jsonl`](history/{mid}.jsonl)) | "
            f"{cells[0]} | {cells[1]} | {cells[2]} | {cells[3]} |"
        )
    lines.append(AUTO_HISTORY_END)
    return "\n".join(lines)


def sync_benchmark_docs(
    repo_root: Path = REPO_ROOT,
    *,
    history_dir: Path | None = None,
    check_only: bool = False,
) -> bool:
    """Sync or verify the ``AUTO-HISTORY`` block in ``docs/benchmarks/README.md``.

    Returns ``True`` when the file already matches (or after updating it when
    ``check_only=False``), and ``False`` when ``check_only=True`` detects drift.
    """
    root = Path(repo_root).resolve()
    readme_path = root / "docs" / "benchmarks" / "README.md"
    if not readme_path.is_file():
        raise FileNotFoundError(f"Benchmark README not found: {readme_path}")
    h_dir = (
        Path(history_dir)
        if history_dir is not None
        else (root / "docs" / "benchmarks" / "history")
    )
    rendered = render_history_summary_markdown(h_dir)
    original = readme_path.read_text(encoding="utf-8")

    start_idx = original.find(AUTO_HISTORY_BEGIN)
    end_idx = original.find(AUTO_HISTORY_END)
    if start_idx == -1 or end_idx == -1 or end_idx < start_idx:
        raise ValueError(
            f"{readme_path}: missing or malformed {AUTO_HISTORY_BEGIN} ... {AUTO_HISTORY_END} markers"
        )

    updated = (
        original[:start_idx]
        + rendered
        + original[end_idx + len(AUTO_HISTORY_END) :]
    )
    if updated == original:
        return True
    if check_only:
        return False
    readme_path.write_text(updated, encoding="utf-8")
    return True


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="run_release_qualification.py",
        description="Automated 4-wave pre-release qualification orchestrator across all 7 models.",
    )
    parser.add_argument(
        "--models-root",
        type=Path,
        default=DEFAULT_MODELS_ROOT,
        help="Root directory scanned for model checkpoints (default: ./models).",
    )
    parser.add_argument(
        "--model-dir",
        action="append",
        default=[],
        help="Explicit checkpoint path override in 'model_id=/path/to/ckpt' form (repeatable).",
    )
    parser.add_argument(
        "--checkpoint-receipt",
        action="append",
        default=[],
        help=(
            "Explicit checkpoint verification receipt override in "
            "'model_id=/path/to/checkpoint_verified.json' form (repeatable)."
        ),
    )
    parser.add_argument(
        "--gpus",
        type=str,
        default=None,
        help=(
            "Comma-separated authorized physical GPU indices propagated to Wave 1 kernel "
            "campaigns (must remain within CUDA_VISIBLE_DEVICES when set; default: CUDA_VISIBLE_DEVICES or '0')."
        ),
    )
    parser.add_argument(
        "--dataset-path",
        type=Path,
        default=DEFAULT_DATASET_PATH,
        help="Real dataset path for Wave 3/4 SFT benchmarks (default: ./data/dapo17k).",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=DEFAULT_OUTPUT_DIR,
        help="Directory for logs, per-job receipts, and aggregated scorecards.",
    )
    parser.add_argument(
        "--models",
        type=str,
        default="",
        help="Optional comma-separated subset of model IDs (default: all 7 models).",
    )
    parser.add_argument(
        "--waves",
        type=str,
        default="1,2,3,4",
        help="Comma-separated wave numbers to include (default: 1,2,3,4).",
    )
    parser.add_argument(
        "--repo-root",
        type=Path,
        default=REPO_ROOT,
        help="Repository root path.",
    )
    parser.add_argument(
        "--python",
        type=str,
        default="python",
        help="Python executable for emitted commands (default: python).",
    )
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="Build and print the 4-wave qualification plan without executing GPU commands.",
    )
    parser.add_argument(
        "--execute",
        action="store_true",
        help="Execute single-node jobs locally (refuses MISSING_CHECKPOINT jobs; leaves multi-node jobs PLANNED).",
    )
    parser.add_argument(
        "--scorecard-dir",
        type=Path,
        default=None,
        help="Aggregate existing per-job JSON artifacts from a cluster/local run into a scorecard.",
    )
    parser.add_argument(
        "--history-dir",
        type=Path,
        default=DEFAULT_HISTORY_DIR,
        help=(
            "Directory containing per-model append-only JSONL performance history ledgers "
            "(default: docs/benchmarks/history)."
        ),
    )
    parser.add_argument(
        "--no-history",
        action="store_true",
        help="Disable historical Prev Best diffing (for ad-hoc debugging only).",
    )
    parser.add_argument(
        "--compare-mode",
        choices=("best", "latest"),
        default="best",
        help="Compare against Prev Best ('best', default) or latest ('latest') matching-workload history record.",
    )
    parser.add_argument(
        "--compare-date",
        type=str,
        default=None,
        help="Optional YYYY-MM-DD filter selecting history records from a specific date.",
    )
    parser.add_argument(
        "--compare-version",
        type=str,
        default=None,
        help="Optional release version filter (e.g. v0.1.0a0, v0.2.0) for history comparison.",
    )
    parser.add_argument(
        "--compare-commit",
        type=str,
        default=None,
        help="Optional commit SHA prefix filter for history comparison.",
    )
    parser.add_argument(
        "--append-history",
        action="store_true",
        help="Append passing Wave 1-4 records to <history-dir>/<model>.jsonl (append-only, never overwrites).",
    )
    parser.add_argument(
        "--record-date",
        type=str,
        default=None,
        help="YYYY-MM-DD date tag for --append-history (default: UTC today).",
    )
    parser.add_argument(
        "--record-version",
        type=str,
        default="v0.2.0",
        help="Version tag for --append-history (default: v0.2.0).",
    )
    parser.add_argument(
        "--record-commit",
        type=str,
        default="unknown",
        help="Short commit SHA tag for --append-history.",
    )
    parser.add_argument(
        "--experiment-ref",
        type=str,
        default="docs/benchmarks/README.md",
        help="Public repository path/ref recorded in appended history lines.",
    )
    parser.add_argument(
        "--record-comment",
        type=str,
        default="",
        help=(
            "Required non-empty explanation of why metrics changed / what optimization or release "
            "produced the record when --append-history is set."
        ),
    )
    parser.add_argument(
        "--render-docs",
        action="store_true",
        help=(
            "Re-render the AUTO-HISTORY Current Best summary table in "
            "docs/benchmarks/README.md from docs/benchmarks/history/*.jsonl."
        ),
    )
    parser.add_argument(
        "--check-docs",
        action="store_true",
        help=(
            "Verify that docs/benchmarks/README.md AUTO-HISTORY matches "
            "docs/benchmarks/history/*.jsonl byte-for-byte (exits non-zero on drift)."
        ),
    )
    parser.add_argument(
        "--json",
        action="store_true",
        dest="as_json",
        help="Emit JSON plan + scorecard to stdout.",
    )
    parser.add_argument(
        "--markdown",
        action="store_true",
        dest="as_markdown",
        help="Emit Markdown scorecard to stdout.",
    )
    parser.add_argument(
        "--json-output",
        type=Path,
        default=None,
        help="Optional path to write the JSON plan + scorecard.",
    )
    parser.add_argument(
        "--markdown-output",
        type=Path,
        default=None,
        help="Optional path to write the Markdown scorecard.",
    )
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)

    if args.render_docs and args.dry_run:
        parser.error("--render-docs cannot be combined with --dry-run (use --check-docs instead)")
    if args.render_docs and args.check_docs and not args.append_history:
        parser.error("--render-docs and --check-docs are mutually exclusive")

    repo_hist_dir = Path(args.repo_root) / "docs" / "benchmarks" / "history"
    doc_history_dir: Path = (
        args.history_dir
        if (args.history_dir != DEFAULT_HISTORY_DIR or not repo_hist_dir.is_dir())
        else repo_hist_dir
    )
    standalone_doc_op = (args.render_docs or args.check_docs) and not (
        args.execute
        or args.scorecard_dir is not None
        or args.append_history
        or args.dry_run
    )
    if standalone_doc_op:
        if args.render_docs:
            sync_benchmark_docs(
                args.repo_root, history_dir=doc_history_dir, check_only=False
            )
            print("Updated docs/benchmarks/README.md AUTO-HISTORY from docs/benchmarks/history/*.jsonl.")
            return 0
        in_sync = sync_benchmark_docs(
            args.repo_root, history_dir=doc_history_dir, check_only=True
        )
        if not in_sync:
            print(
                "docs/benchmarks/README.md AUTO-HISTORY block drifted from "
                "docs/benchmarks/history/*.jsonl; run: "
                "python tools/run_release_qualification.py --render-docs",
                file=sys.stderr,
            )
            return 1
        print("docs/benchmarks/README.md AUTO-HISTORY block is in sync.")
        return 0

    models = [m.strip() for m in args.models.split(",") if m.strip()] or None
    waves = [int(w.strip()) for w in args.waves.split(",") if w.strip()]
    overrides = parse_model_dir_overrides(args.model_dir)
    receipt_overrides = parse_checkpoint_receipt_overrides(args.checkpoint_receipt)

    plan = build_release_qualification_plan(
        repo_root=args.repo_root,
        models_root=args.models_root,
        dataset_path=args.dataset_path,
        output_dir=args.output_dir,
        models=models,
        waves=waves,
        model_dir_overrides=overrides,
        checkpoint_receipts=receipt_overrides,
        gpus=args.gpus,
        require_gpu_authorization=bool(args.execute and not args.dry_run),
        python_bin=args.python,
    )

    history_dir: Path | None = None if args.no_history else args.history_dir
    history_models = sorted(
        {
            (ALL_RELEASE_SPECS_BY_ID[mid].history_model_id or mid)
            if mid in ALL_RELEASE_SPECS_BY_ID
            else mid
            for mid in plan["selected_models"]
        }
    )
    history_ledger = (
        load_history_ledger(history_dir, models=history_models)
        if history_dir is not None
        else None
    )

    if args.execute and not args.dry_run:
        scorecard = execute_local_plan(
            plan,
            repo_root=args.repo_root,
            output_dir=args.output_dir,
            history_ledger=history_ledger,
            history_dir=history_dir,
            compare_mode=args.compare_mode,
            compare_date=args.compare_date,
            compare_version=args.compare_version,
            compare_commit=args.compare_commit,
        )
    else:
        scorecard = aggregate_scorecard(
            plan,
            scorecard_dir=args.scorecard_dir,
            history_ledger=history_ledger,
            history_dir=history_dir,
            compare_mode=args.compare_mode,
            compare_date=args.compare_date,
            compare_version=args.compare_version,
            compare_commit=args.compare_commit,
        )

    if args.append_history and not args.dry_run and history_dir is not None:
        if not args.record_comment.strip():
            parser.error("--append-history requires a non-empty --record-comment")
        appended = append_history_records(
            scorecard,
            history_dir=history_dir,
            date=args.record_date,
            version=args.record_version,
            commit=args.record_commit,
            experiment_ref=args.experiment_ref,
            comment=args.record_comment,
        )
        scorecard["appended_history_records"] = appended
        if args.render_docs:
            sync_benchmark_docs(
                args.repo_root, history_dir=history_dir, check_only=False
            )
    elif args.render_docs and not args.dry_run:
        sync_benchmark_docs(
            args.repo_root, history_dir=doc_history_dir, check_only=False
        )

    docs_drift_failed = False
    if args.check_docs:
        # P2-6: Never silently skip --check-docs when combined with other flags.
        check_hist_dir = (
            history_dir
            if (args.append_history and history_dir is not None)
            else doc_history_dir
        )
        in_sync = sync_benchmark_docs(
            args.repo_root, history_dir=check_hist_dir, check_only=True
        )
        scorecard["docs_in_sync"] = in_sync
        if not in_sync:
            docs_drift_failed = True
            print(
                "docs/benchmarks/README.md AUTO-HISTORY block drifted from "
                "docs/benchmarks/history/*.jsonl; run: "
                "python tools/run_release_qualification.py --render-docs",
                file=sys.stderr,
            )

    bundle = {"plan": plan, "scorecard": scorecard}
    markdown = render_markdown_scorecard(plan, scorecard)

    if args.json_output is not None:
        args.json_output.parent.mkdir(parents=True, exist_ok=True)
        args.json_output.write_text(json.dumps(bundle, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    if args.markdown_output is not None:
        args.markdown_output.parent.mkdir(parents=True, exist_ok=True)
        args.markdown_output.write_text(markdown, encoding="utf-8")

    if args.as_json:
        print(json.dumps(bundle, indent=2, sort_keys=True))
    if args.as_markdown or not args.as_json:
        print(markdown)

    if docs_drift_failed:
        return 1
    if scorecard.get("empty_plan"):
        print(
            "Qualification plan is empty (0 executable jobs): "
            + "; ".join(scorecard.get("plan_errors") or ()),
            file=sys.stderr,
        )
        return 1
    if (args.execute or args.scorecard_dir is not None) and not args.dry_run:
        return 0 if scorecard["overall_status"] == STATUS_PASS else 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
