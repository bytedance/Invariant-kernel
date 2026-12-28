# Copyright (c) 2026 ByteDance Ltd. and/or its affiliates
# SPDX-License-Identifier: MIT

"""Step-zero capture and every-step rollout/FSDP selected-logprob enforcement for RL.

RL Gate 1 is the in-run invariance gate: on the first optimizer edge it captures
the Step-0 artifact comparing the selected response-token log-probabilities the
rollout engine recorded against the ones the independent training forward computes,
byte for byte, and on every subsequent recomputed step (or resumed run reusing an
existing Step-0 artifact path) it continues checking live batches in memory and
blocks the optimizer update on any bitwise mismatch without clobbering the frozen
Step-0 artifact. It is distinct from standalone rollout-vs-trainer re-scoring
scripts, which score frozen sequences in fresh processes outside a real RL run;
both kinds of evidence are complementary.

The comparison reads only VeRL's own batch keys, so nothing here is model
specific. A model contributes a slug (artifact ``kind`` and the stdout prefix)
and a display name (operator-facing messages) through ``GATE1_MODELS``.

The optional ``setting`` parameter records *which* configuration the run
exercised, as a lowercase ``[a-z][a-z0-9_]*`` identifier matching the
corresponding ``docs/limitations.md`` configuration row. No arithmetic depends
on it.
"""

from __future__ import annotations

from collections.abc import Callable, Mapping, Sequence
import hashlib
import json
import math
import os
import re
import sys
import uuid
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import torch


# A setting id, not a sentence: lowercase snake_case configuration slug.
_SETTING_PATTERN = re.compile(r"\A[a-z][a-z0-9_]*\Z")
_PATCH_FLAG = "_invariant_kernel_gate1_patched"
_PATCH_MODEL = "_invariant_kernel_gate1_model"
_CONFIG_GATE1_KEY = "_invariant_gate1"
DEFAULT_TERMINAL_RECEIPT_FILENAME = "rl_terminal_receipt.json"
TERMINAL_RECEIPT_STATUSES: tuple[str, ...] = (
    "completed",
    "failed",
    "interrupted",
    "aborted",
)
TELEMETRY_SCOPES: tuple[str, ...] = (
    "worker_aggregated",
    "driver_process",
)

# VeRL V1 binds `calculate_debug_metrics` at module import time via
# `from verl.utils.debug.metrics import calculate_debug_metrics`, so any
# already-imported trainer module must also have its binding updated.
_BOUND_DEBUG_METRICS_MODULES: tuple[str, ...] = (
    "verl.trainer.ppo.v1.trainer_base",
    "verl.trainer.v1.trainer_base",
)

# The independent pre-update oracle. Without it `old_log_probs` is the rollout's
# own copy and the comparison is vacuous, so a missing key is a launch error.
_BYPASS_HINT = (
    "algorithm.rollout_correction.bypass_mode=false and "
    "actor_rollout_ref.actor.calculate_entropy=true"
)


@dataclass(frozen=True)
class Gate1Model:
    """Naming for one model's Gate 1 evidence; no arithmetic depends on it."""

    slug: str
    name: str


GATE1_MODELS = {
    "qwen35": Gate1Model("qwen35", "Qwen3.5"),
    "qwen38": Gate1Model("qwen38", "Qwen3.8"),
    "qwen4_35b": Gate1Model("qwen4_35b", "Qwen4-35B-A3B"),
    "gemma4": Gate1Model("gemma4", "Gemma 4"),
    "glm5": Gate1Model("glm5", "GLM-5.3"),
    "inkling2": Gate1Model("inkling2", "Inkling-2-Small"),
    "deepseek_v41": Gate1Model("deepseek_v41", "DeepSeek-V4.1-Flash"),
}


def resolve_model(model: str | Gate1Model) -> Gate1Model:
    if isinstance(model, Gate1Model):
        return model
    try:
        return GATE1_MODELS[model]
    except KeyError:
        known = ", ".join(sorted(GATE1_MODELS))
        raise ValueError(
            f"unknown RL Gate 1 model {model!r}; known models: {known}"
        ) from None


def _resolve_setting(setting: str | None = None) -> str | None:
    """Validate the optional configuration setting slug for this run, or return ``None``.

    Rejecting a malformed slug here fails the launch at the first optimizer edge
    instead of after the run, catching shell-quoting accidents early.
    """
    if setting is None:
        return None
    raw = str(setting).strip()
    if not raw:
        return None
    if not _SETTING_PATTERN.match(raw):
        raise RuntimeError(
            f"setting={raw!r} is not a valid setting id (expected [a-z][a-z0-9_]*). "
            "Use a lowercase snake_case slug for the docs/limitations.md configuration "
            "this run exercises, for example 'reference_recipe'."
        )
    return raw


def _resolve_artifact_path(artifact_path: str | Path | None) -> Path | None:
    if artifact_path is None:
        return None
    raw = str(artifact_path).strip()
    if not raw:
        return None
    return Path(raw).expanduser()


def default_terminal_receipt_path(gate1_artifact_path: str | Path) -> Path:
    """Return the canonical sibling path for a run-bound RL terminal receipt."""
    return Path(gate1_artifact_path).expanduser().parent / DEFAULT_TERMINAL_RECEIPT_FILENAME


def _validate_optional_positive_int(value: Any, *, name: str) -> int | None:
    if value is None:
        return None
    if isinstance(value, bool) or not isinstance(value, int) or value <= 0:
        raise ValueError(f"{name} must be a positive integer when set, got {value!r}")
    return int(value)


def _validate_non_negative_int(value: Any, *, name: str) -> int:
    if isinstance(value, bool) or not isinstance(value, int) or value < 0:
        raise ValueError(f"{name} must be a non-negative integer, got {value!r}")
    return int(value)


def _sha256_file(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def extract_gate1_config_kwargs(config: Any, *, pop: bool = False) -> dict[str, Any]:
    """Extract optional Gate 1 / terminal-receipt kwargs attached to a launch config."""
    raw = None
    if isinstance(config, dict):
        raw = config.pop(_CONFIG_GATE1_KEY, None) if pop else config.get(_CONFIG_GATE1_KEY)
    elif hasattr(config, "get"):
        raw = config.get(_CONFIG_GATE1_KEY, None)
        if pop and raw is not None:
            try:
                from omegaconf import open_dict

                with open_dict(config):
                    del config[_CONFIG_GATE1_KEY]
            except Exception:
                pass
    else:
        raw = getattr(config, _CONFIG_GATE1_KEY, None)
    if not raw:
        return {}
    get_fn = raw.get if hasattr(raw, "get") else lambda k, d=None: getattr(raw, k, d)
    out: dict[str, Any] = {}
    artifact_path = get_fn("artifact_path", None)
    setting = get_fn("setting", None)
    run_id = get_fn("run_id", None)
    target_steps = get_fn("target_steps", None)
    checkpoint_id = get_fn("checkpoint_id", None)
    terminal_receipt_path = get_fn("terminal_receipt_path", None)
    if artifact_path is not None:
        out["artifact_path"] = str(artifact_path)
    if setting is not None:
        out["setting"] = str(setting)
    if run_id is not None:
        out["run_id"] = str(run_id)
    if target_steps is not None:
        out["target_steps"] = int(target_steps)
    if checkpoint_id is not None:
        out["checkpoint_id"] = str(checkpoint_id)
    if terminal_receipt_path is not None:
        out["terminal_receipt_path"] = str(terminal_receipt_path)
    return out


def _json_value(value: Any) -> Any:
    if value is None or isinstance(value, (bool, int, float, str)):
        return value
    if isinstance(value, (list, tuple)):
        return [_json_value(item) for item in value]
    if isinstance(value, dict):
        return {str(key): _json_value(item) for key, item in value.items()}
    return repr(value)


def _require_key(batch: Any, key: str, model: Gate1Model) -> Any:
    try:
        value = batch[key]
    except KeyError:
        value = None
    if value is None:
        raise RuntimeError(
            f"{model.name} RL Gate 1 needs batch key {key!r}, which this run does "
            f"not produce. Override {_BYPASS_HINT}, or omit artifact_path to run "
            "without writing a Gate 1 artifact."
        )
    return value


@dataclass(frozen=True)
class _Gate1BatchEvaluation:
    source_shape: list[int]
    dtype: str
    valid_rollout: torch.Tensor
    valid_actor: torch.Tensor
    valid_tokens: torch.Tensor
    total_count: int
    equal_count: int
    exact: bool
    first_mismatch: dict[str, Any] | None
    diff_max: float | None = 0.0
    has_nonfinite: bool = False

    @property
    def mismatch_count(self) -> int:
        return self.total_count - self.equal_count


@dataclass
class _Gate1RunTracker:
    """In-memory per-run Gate 1 trajectory ledger used to populate terminal receipts."""

    model: str
    run_id: str
    artifact_path: Path | None = None
    setting: str | None = None
    target_steps: int | None = None
    checkpoint_id: str | None = None
    terminal_receipt_path: Path | None = None
    gate1_step: int | None = None
    step0_gate1_passed: bool | None = None
    step0_artifact_sha256: str | None = None
    evaluated_steps: int = 0
    independent_evaluated_steps: int = 0
    cadence_reused_steps: int = 0
    passed_steps: int = 0
    total_valid_tokens: int = 0
    total_mismatch_tokens: int = 0
    trajectory_diff_max: float | None = None
    has_nonfinite_diff: bool = False
    mismatch_steps: list[int] = field(default_factory=list)
    nonfinite_steps: list[int] = field(default_factory=list)
    first_step_mismatch: dict[str, Any] | None = None
    baseline_degradation_counts: dict[tuple[str, str, str], int] = field(
        default_factory=lambda: _degradation_count_map(_default_rl_degradations())
    )

    def record_step(
        self,
        step_index: int,
        ev: _Gate1BatchEvaluation,
        *,
        is_step0_capture: bool = False,
        artifact_path: Path | None = None,
        cadence_reused: bool = False,
    ) -> None:
        self.evaluated_steps += 1
        if cadence_reused:
            self.cadence_reused_steps += 1
        else:
            self.independent_evaluated_steps += 1
        self.total_valid_tokens += int(ev.total_count)
        self.total_mismatch_tokens += int(ev.mismatch_count)
        if is_step0_capture:
            self.gate1_step = int(step_index)
            self.step0_gate1_passed = bool(ev.exact and not ev.has_nonfinite)
            if artifact_path is not None and artifact_path.is_file():
                self.artifact_path = artifact_path
                self.step0_artifact_sha256 = _sha256_file(artifact_path)

        step_clean = bool(ev.exact and not ev.has_nonfinite)
        if step_clean:
            self.passed_steps += 1
        if not ev.exact:
            self.mismatch_steps.append(int(step_index))
            if self.first_step_mismatch is None and ev.first_mismatch is not None:
                self.first_step_mismatch = {
                    "step_call_index": int(step_index),
                    **dict(ev.first_mismatch),
                }
        if ev.has_nonfinite:
            self.has_nonfinite_diff = True
            self.nonfinite_steps.append(int(step_index))
            self.trajectory_diff_max = None
        elif not self.has_nonfinite_diff and ev.diff_max is not None and math.isfinite(ev.diff_max):
            if self.trajectory_diff_max is None:
                self.trajectory_diff_max = float(ev.diff_max)
            else:
                self.trajectory_diff_max = max(self.trajectory_diff_max, float(ev.diff_max))

    def snapshot(self) -> dict[str, Any]:
        return {
            "model": self.model,
            "run_id": self.run_id,
            "setting": self.setting,
            "target_steps": self.target_steps,
            "checkpoint_id": self.checkpoint_id,
            "terminal_receipt_path": (
                str(self.terminal_receipt_path)
                if self.terminal_receipt_path is not None
                else None
            ),
            "gate1_artifact_path": str(self.artifact_path) if self.artifact_path is not None else None,
            "gate1_artifact_sha256": self.step0_artifact_sha256,
            "gate1_step": self.gate1_step,
            "step0_gate1_passed": self.step0_gate1_passed,
            "evaluated_steps": self.evaluated_steps,
            "independent_evaluated_steps": self.independent_evaluated_steps,
            "cadence_reused_steps": self.cadence_reused_steps,
            "passed_steps": self.passed_steps,
            "total_valid_tokens": self.total_valid_tokens,
            "total_mismatch_tokens": self.total_mismatch_tokens,
            "trajectory_diff_max": self.trajectory_diff_max,
            "has_nonfinite_diff": self.has_nonfinite_diff,
            "trajectory_mismatch_steps": list(self.mismatch_steps),
            "trajectory_nonfinite_steps": list(self.nonfinite_steps),
            "first_step_mismatch": dict(self.first_step_mismatch)
            if self.first_step_mismatch is not None
            else None,
        }


def _evaluate_gate1_batch(data: Any, model: Gate1Model) -> _Gate1BatchEvaluation:
    rollout = _require_key(data.batch, "rollout_log_probs", model).detach().cpu().contiguous()
    actor = _require_key(data.batch, "old_log_probs", model).detach().cpu().contiguous()
    responses = _require_key(data.batch, "responses", model).detach().cpu().contiguous()
    mask = data.batch.get("response_mask")
    if mask is None:
        attention_mask = _require_key(data.batch, "attention_mask", model)
        mask = attention_mask[:, -responses.shape[1] :]
    mask = mask.detach().cpu().bool().contiguous()

    if rollout.shape != actor.shape or rollout.shape != mask.shape:
        raise RuntimeError(
            f"{model.name} RL Gate 1 shape mismatch: "
            f"rollout={tuple(rollout.shape)}, actor={tuple(actor.shape)}, "
            f"mask={tuple(mask.shape)}"
        )
    if rollout.dtype != actor.dtype:
        raise RuntimeError(
            f"{model.name} RL Gate 1 dtype mismatch: "
            f"rollout={rollout.dtype}, actor={actor.dtype}"
        )

    valid_rollout = rollout[mask].contiguous()
    valid_actor = actor[mask].contiguous()
    valid_tokens = responses[mask].to(torch.int64).contiguous()
    if valid_rollout.numel() == 0:
        raise RuntimeError(f"{model.name} RL Gate 1 has no valid response tokens")

    element_bytes = valid_rollout.element_size()
    rollout_u8 = valid_rollout.view(torch.uint8).reshape(-1, element_bytes)
    actor_u8 = valid_actor.view(torch.uint8).reshape(-1, element_bytes)
    equal_elements = torch.all(rollout_u8 == actor_u8, dim=1)
    equal_count = int(equal_elements.sum().item())
    total_count = int(equal_elements.numel())
    exact = equal_count == total_count

    has_nonfinite = bool(
        (~torch.isfinite(valid_rollout)).any().item()
        or (~torch.isfinite(valid_actor)).any().item()
    )
    if has_nonfinite:
        diff_max: float | None = None
    elif exact:
        diff_max = 0.0
    else:
        diff_tensor = (valid_rollout.to(torch.float64) - valid_actor.to(torch.float64)).abs()
        raw_diff_max = float(diff_tensor.max().item())
        if math.isfinite(raw_diff_max):
            diff_max = raw_diff_max
        else:
            has_nonfinite = True
            diff_max = None

    first_mismatch = None
    if not exact:
        index = int(torch.nonzero(~equal_elements, as_tuple=False)[0].item())
        positions = torch.nonzero(mask, as_tuple=False)
        row, column = (int(item) for item in positions[index].tolist())
        first_mismatch = {
            "valid_index": index,
            "row": row,
            "response_column": column,
            "token_id": int(valid_tokens[index].item()),
            "rollout_value": float(valid_rollout[index].item()),
            "actor_value": float(valid_actor[index].item()),
            "rollout_bytes_hex": bytes(rollout_u8[index].tolist()).hex(),
            "actor_bytes_hex": bytes(actor_u8[index].tolist()).hex(),
        }

    return _Gate1BatchEvaluation(
        source_shape=list(rollout.shape),
        dtype=str(valid_rollout.dtype),
        valid_rollout=valid_rollout,
        valid_actor=valid_actor,
        valid_tokens=valid_tokens,
        total_count=total_count,
        equal_count=equal_count,
        exact=exact,
        first_mismatch=first_mismatch,
        diff_max=diff_max,
        has_nonfinite=has_nonfinite,
    )


def _validate_reused_gate1_artifact(
    output: Path,
    model: Gate1Model,
    *,
    required: bool,
) -> dict[str, Any] | None:
    """Validate a pre-existing Gate 1 file on disk before reusing its path without overwriting."""
    try:
        raw_text = output.read_text(encoding="utf-8")
    except OSError as exc:
        raise RuntimeError(
            f"{model.name} RL Gate 1 could not read existing artifact at {output}: {exc}"
        ) from exc

    stripped = raw_text.lstrip()
    if not stripped:
        raise RuntimeError(
            f"{model.name} RL Gate 1 existing artifact at {output} is empty."
        )
    try:
        loaded = json.loads(raw_text)
    except json.JSONDecodeError as exc:
        if stripped.startswith(("{", "[")):
            raise RuntimeError(
                f"{model.name} RL Gate 1 existing artifact at {output} is malformed JSON: {exc}"
            ) from exc
        return None

    if not isinstance(loaded, dict):
        raise RuntimeError(
            f"{model.name} RL Gate 1 existing artifact at {output} must be a JSON object, "
            f"got {type(loaded).__name__}."
        )
    existing_model = loaded.get("model")
    if existing_model is not None and existing_model != model.slug:
        raise RuntimeError(
            f"{model.name} RL Gate 1 existing artifact at {output} belongs to model "
            f"{existing_model!r}, expected {model.slug!r}."
        )
    gate1_passed = loaded.get("gate1_passed")
    if not isinstance(gate1_passed, bool):
        raise RuntimeError(
            f"{model.name} RL Gate 1 existing artifact at {output} is missing boolean "
            f"'gate1_passed' field (got {gate1_passed!r})."
        )
    if required and not gate1_passed:
        raise RuntimeError(
            f"{model.name} RL Gate 1 existing artifact at {output} recorded "
            "gate1_passed=False; optimizer update is blocked."
        )
    return loaded


def _is_cadence_reused_step(data: Any) -> bool:
    """Return True when the current RL step reused rollout log-probs via old-logprob cadence."""
    meta_info = getattr(data, "meta_info", None)
    meta_step: int | None = None
    if isinstance(meta_info, Mapping):
        if "old_log_prob_recomputed" in meta_info and meta_info["old_log_prob_recomputed"] is not None:
            return not bool(meta_info["old_log_prob_recomputed"])
        if (
            "actor/old_log_prob_recomputed" in meta_info
            and meta_info["actor/old_log_prob_recomputed"] is not None
        ):
            return not bool(meta_info["actor/old_log_prob_recomputed"])
        if "old_log_prob_reused" in meta_info and meta_info["old_log_prob_reused"] is not None:
            return bool(meta_info["old_log_prob_reused"])
        raw_step = meta_info.get("global_steps")
        if isinstance(raw_step, int) and not isinstance(raw_step, bool):
            meta_step = int(raw_step)

    cadence_mod = sys.modules.get("invariant_kernel.integrations.verl.old_logprob_cadence")
    if cadence_mod is not None:
        fn = getattr(cadence_mod, "last_old_logprob_step_was_reused", None)
        if callable(fn):
            return bool(fn(meta_step))
    return False


def _gate1_raw_sidecar_paths(output: Path) -> dict[str, Path]:
    """Derive the three permissible local sidecar paths directly from ``output``."""
    stem = output.with_suffix("")
    return {
        "rollout_logprobs": stem.with_name(stem.name + ".rollout.f32le.bin"),
        "actor_old_logprobs": stem.with_name(stem.name + ".actor.f32le.bin"),
        "token_ids": stem.with_name(stem.name + ".tokens.i64le.bin"),
    }


def _write_gate1_artifact(
    data: Any,
    output: Path,
    model: Gate1Model,
    *,
    setting: str | None = None,
    gate1_step: int = 0,
    run_id: str | None = None,
    evaluation: _Gate1BatchEvaluation | None = None,
) -> dict[str, Any]:
    # Before the raw sidecars, so a malformed id costs nothing and writes nothing.
    resolved_setting = _resolve_setting(setting)
    ev = _evaluate_gate1_batch(data, model) if evaluation is None else evaluation

    rollout_bytes = ev.valid_rollout.numpy().tobytes(order="C")
    actor_bytes = ev.valid_actor.numpy().tobytes(order="C")
    token_bytes = ev.valid_tokens.numpy().tobytes(order="C")
    output.parent.mkdir(parents=True, exist_ok=True)
    raw_paths = _gate1_raw_sidecar_paths(output)
    raw_paths["rollout_logprobs"].write_bytes(rollout_bytes)
    raw_paths["actor_old_logprobs"].write_bytes(actor_bytes)
    raw_paths["token_ids"].write_bytes(token_bytes)

    artifact = {
        "schema_version": 3,
        "model": model.slug,
        "setting": resolved_setting,
        "kind": f"{model.slug}_rl_step0_rollout_vs_fsdp_old_logprob",
        "evidence_scope": "step0_only",
        "is_terminal_receipt": False,
        "gate1_step": int(gate1_step),
        "run_id": run_id,
        "boundary": "same-weight selected response-token logprobs",
        "gate1_passed": ev.exact,
        "dtype": ev.dtype,
        "source_shape": ev.source_shape,
        "valid_token_count": ev.total_count,
        "bitwise_equal_token_count": ev.equal_count,
        "bitwise_mismatch_token_count": ev.mismatch_count,
        "first_mismatch": ev.first_mismatch,
        "raw": {
            name: {
                "path": str(path),
                "size": path.stat().st_size,
                "sha256": hashlib.sha256(path.read_bytes()).hexdigest(),
            }
            for name, path in raw_paths.items()
        },
        "batch_meta_info": _json_value(getattr(data, "meta_info", {})),
    }
    temporary = output.with_suffix(output.suffix + ".tmp")
    temporary.write_text(
        json.dumps(artifact, indent=2, sort_keys=True) + "\n", encoding="utf-8"
    )
    os.replace(temporary, output)
    return artifact


def _get_rl_gate1_tracker() -> _Gate1RunTracker | None:
    debug_metrics = sys.modules.get("verl.utils.debug.metrics")
    if debug_metrics is None:
        return None
    current = getattr(debug_metrics, "calculate_debug_metrics", None)
    if not getattr(current, _PATCH_FLAG, False):
        return None
    tracker = getattr(current, "_gate1_tracker", None)
    if not isinstance(tracker, _Gate1RunTracker):
        return None
    return tracker


def get_rl_gate1_trajectory_state() -> dict[str, Any] | None:
    """Return a JSON-safe snapshot of the installed Gate 1 hook's live run ledger, if active."""
    tracker = _get_rl_gate1_tracker()
    return tracker.snapshot() if tracker is not None else None


def _default_rl_degradations() -> list[dict[str, Any]]:
    try:
        from invariant_kernel.kernels.common.degradation import snapshot_degradations

        return list(snapshot_degradations())
    except Exception:
        return []


def _degradation_key(item: Mapping[str, Any]) -> tuple[str, str, str]:
    return (
        str(item.get("category", "")),
        str(item.get("code", "")),
        str(item.get("bucket", "")),
    )


def _degradation_count_map(
    items: Sequence[Mapping[str, Any]],
) -> dict[tuple[str, str, str], int]:
    counts: dict[tuple[str, str, str], int] = {}
    for item in items:
        raw_cnt = item.get("count", 1)
        cnt = int(raw_cnt) if isinstance(raw_cnt, int) and not isinstance(raw_cnt, bool) else 1
        key = _degradation_key(item)
        counts[key] = counts.get(key, 0) + max(cnt, 0)
    return counts


def _run_scoped_rl_degradations(
    baseline_counts: Mapping[tuple[str, str, str], int] | None,
) -> list[dict[str, Any]]:
    current = _default_rl_degradations()
    if baseline_counts is None:
        return current
    scoped: list[dict[str, Any]] = []
    for item in current:
        raw_cnt = item.get("count", 1)
        cur_cnt = int(raw_cnt) if isinstance(raw_cnt, int) and not isinstance(raw_cnt, bool) else 1
        delta = cur_cnt - int(baseline_counts.get(_degradation_key(item), 0))
        if delta > 0:
            entry = dict(item)
            entry["count"] = delta
            scoped.append(entry)
    return scoped


def _default_rl_allocator_oom_retries() -> int | None:
    try:
        if torch.cuda.is_available() and torch.cuda.is_initialized():
            stats = torch.cuda.memory_stats()
            retries = stats.get("num_alloc_retries", 0)
            if isinstance(retries, int) and not isinstance(retries, bool) and retries >= 0:
                return int(retries)
    except Exception:
        pass
    return None


def write_rl_terminal_receipt(
    output_path: str | Path,
    model: str | Gate1Model,
    *,
    terminal_status: str,
    completed_steps: int,
    target_steps: int | None = None,
    exit_code: int = 0,
    run_id: str | None = None,
    checkpoint_id: str | None = None,
    gate1_artifact_path: str | Path | None = None,
    gate1_step: int | None = None,
    step0_gate1_passed: bool | None = None,
    trajectory_diff_max: float | None = None,
    trajectory_mismatch_steps: Sequence[int] | None = None,
    trajectory_nonfinite_steps: Sequence[int] | None = None,
    evaluated_steps: int | None = None,
    independent_evaluated_steps: int | None = None,
    cadence_reused_steps: int | None = None,
    total_valid_tokens: int | None = None,
    total_mismatch_tokens: int | None = None,
    degradations: Sequence[Mapping[str, Any]] | None = None,
    allocator_oom_retries: int | None = None,
    telemetry_scope: str | None = None,
    setting: str | None = None,
    error: str | None = None,
    extra: Mapping[str, Any] | None = None,
) -> dict[str, Any]:
    """Atomically write a run-bound terminal RL receipt distinct from Step-0 Gate 1 evidence.

    Merges explicit caller metadata with the in-process Gate 1 trajectory tracker
    (when installed for the same model/artifact) and binds the receipt to the
    Step-0 artifact digest on disk so incomplete or interrupted runs can never
    masquerade as completed RL qualification runs.
    """
    resolved = resolve_model(model)
    norm_status = str(terminal_status).strip().lower()
    if norm_status not in TERMINAL_RECEIPT_STATUSES:
        raise ValueError(
            f"terminal_status must be one of {TERMINAL_RECEIPT_STATUSES}, got {terminal_status!r}"
        )
    norm_completed = _validate_non_negative_int(completed_steps, name="completed_steps")
    norm_target = _validate_optional_positive_int(target_steps, name="target_steps")
    if isinstance(exit_code, bool) or not isinstance(exit_code, int):
        raise ValueError(f"exit_code must be an integer, got {exit_code!r}")
    resolved_setting = _resolve_setting(setting)
    out_path = Path(output_path).expanduser()

    active_tracker = _get_rl_gate1_tracker()
    tracker_state = active_tracker.snapshot() if active_tracker is not None else None
    if tracker_state is not None and tracker_state.get("model") != resolved.slug:
        active_tracker = None
        tracker_state = None
    explicit_g1_path = _resolve_artifact_path(gate1_artifact_path)
    if (
        tracker_state is not None
        and explicit_g1_path is not None
        and tracker_state.get("gate1_artifact_path") is not None
        and Path(str(tracker_state["gate1_artifact_path"])).expanduser() != explicit_g1_path
    ):
        active_tracker = None
        tracker_state = None

    resolved_g1_path = explicit_g1_path
    if resolved_g1_path is None and tracker_state is not None and tracker_state.get("gate1_artifact_path"):
        resolved_g1_path = Path(str(tracker_state["gate1_artifact_path"])).expanduser()

    g1_disk_payload: dict[str, Any] | None = None
    g1_sha256: str | None = None
    if resolved_g1_path is not None and resolved_g1_path.is_file():
        g1_sha256 = _sha256_file(resolved_g1_path)
        try:
            parsed = json.loads(resolved_g1_path.read_text(encoding="utf-8"))
            if isinstance(parsed, dict):
                g1_disk_payload = parsed
        except (OSError, json.JSONDecodeError):
            g1_disk_payload = None

    resolved_run_id = (
        str(run_id).strip()
        if run_id is not None and str(run_id).strip()
        else (
            str(tracker_state["run_id"])
            if tracker_state is not None and tracker_state.get("run_id")
            else (
                str(g1_disk_payload["run_id"])
                if g1_disk_payload is not None and g1_disk_payload.get("run_id")
                else uuid.uuid4().hex
            )
        )
    )
    resolved_checkpoint_id = (
        str(checkpoint_id).strip()
        if checkpoint_id is not None and str(checkpoint_id).strip()
        else (
            str(tracker_state["checkpoint_id"])
            if tracker_state is not None and tracker_state.get("checkpoint_id")
            else None
        )
    )
    if norm_target is None and tracker_state is not None and tracker_state.get("target_steps") is not None:
        norm_target = int(tracker_state["target_steps"])
    if resolved_setting is None:
        if tracker_state is not None and tracker_state.get("setting") is not None:
            resolved_setting = _resolve_setting(tracker_state["setting"])
        elif g1_disk_payload is not None and g1_disk_payload.get("setting") is not None:
            resolved_setting = _resolve_setting(g1_disk_payload["setting"])

    if gate1_step is not None:
        resolved_gate1_step: int | None = _validate_non_negative_int(gate1_step, name="gate1_step")
    elif tracker_state is not None and tracker_state.get("gate1_step") is not None:
        resolved_gate1_step = int(tracker_state["gate1_step"])
    elif g1_disk_payload is not None and isinstance(g1_disk_payload.get("gate1_step"), int):
        resolved_gate1_step = int(g1_disk_payload["gate1_step"])
    else:
        resolved_gate1_step = None

    if step0_gate1_passed is not None:
        if not isinstance(step0_gate1_passed, bool):
            raise ValueError(
                f"step0_gate1_passed must be a bool when set, got {step0_gate1_passed!r}"
            )
        resolved_step0_passed: bool | None = step0_gate1_passed
    elif tracker_state is not None and isinstance(tracker_state.get("step0_gate1_passed"), bool):
        resolved_step0_passed = bool(tracker_state["step0_gate1_passed"])
    elif g1_disk_payload is not None and isinstance(g1_disk_payload.get("gate1_passed"), bool):
        resolved_step0_passed = bool(g1_disk_payload["gate1_passed"])
    else:
        resolved_step0_passed = None

    if trajectory_mismatch_steps is not None:
        resolved_mismatch_steps = [
            _validate_non_negative_int(s, name="trajectory_mismatch_steps element")
            for s in trajectory_mismatch_steps
        ]
    elif tracker_state is not None:
        resolved_mismatch_steps = [int(s) for s in tracker_state.get("trajectory_mismatch_steps", ())]
    else:
        resolved_mismatch_steps = []

    if trajectory_nonfinite_steps is not None:
        resolved_nonfinite_steps = [
            _validate_non_negative_int(s, name="trajectory_nonfinite_steps element")
            for s in trajectory_nonfinite_steps
        ]
    elif tracker_state is not None:
        resolved_nonfinite_steps = [int(s) for s in tracker_state.get("trajectory_nonfinite_steps", ())]
    else:
        resolved_nonfinite_steps = []

    if evaluated_steps is not None:
        resolved_evaluated_steps: int | None = _validate_non_negative_int(
            evaluated_steps, name="evaluated_steps"
        )
    elif tracker_state is not None:
        resolved_evaluated_steps = int(tracker_state.get("evaluated_steps", 0))
    else:
        resolved_evaluated_steps = None

    if cadence_reused_steps is not None:
        resolved_cadence_reused_steps = _validate_non_negative_int(
            cadence_reused_steps, name="cadence_reused_steps"
        )
    elif tracker_state is not None:
        resolved_cadence_reused_steps = int(tracker_state.get("cadence_reused_steps", 0))
    else:
        resolved_cadence_reused_steps = 0

    if independent_evaluated_steps is not None:
        resolved_independent_evaluated_steps: int | None = _validate_non_negative_int(
            independent_evaluated_steps, name="independent_evaluated_steps"
        )
    elif tracker_state is not None:
        resolved_independent_evaluated_steps = int(
            tracker_state.get("independent_evaluated_steps", 0)
        )
    elif resolved_evaluated_steps is not None:
        resolved_independent_evaluated_steps = max(
            0, resolved_evaluated_steps - resolved_cadence_reused_steps
        )
    else:
        resolved_independent_evaluated_steps = None

    if total_valid_tokens is not None:
        resolved_valid_tokens: int | None = _validate_non_negative_int(
            total_valid_tokens, name="total_valid_tokens"
        )
    elif tracker_state is not None:
        resolved_valid_tokens = int(tracker_state.get("total_valid_tokens", 0))
    else:
        resolved_valid_tokens = None

    if total_mismatch_tokens is not None:
        resolved_mismatch_tokens: int | None = _validate_non_negative_int(
            total_mismatch_tokens, name="total_mismatch_tokens"
        )
    elif tracker_state is not None:
        resolved_mismatch_tokens = int(tracker_state.get("total_mismatch_tokens", 0))
    else:
        resolved_mismatch_tokens = None

    has_nonfinite_diff = bool(resolved_nonfinite_steps)
    safe_diff_max: float | None = None
    if trajectory_diff_max is not None:
        if isinstance(trajectory_diff_max, bool) or not isinstance(
            trajectory_diff_max, (int, float)
        ):
            raise ValueError(
                f"trajectory_diff_max must be a float when set, got {trajectory_diff_max!r}"
            )
        diff_f = float(trajectory_diff_max)
        if not math.isfinite(diff_f):
            has_nonfinite_diff = True
            safe_diff_max = None
        else:
            safe_diff_max = diff_f
    elif tracker_state is not None:
        if tracker_state.get("has_nonfinite_diff"):
            has_nonfinite_diff = True
            safe_diff_max = None
        else:
            td = tracker_state.get("trajectory_diff_max")
            if isinstance(td, (int, float)) and not isinstance(td, bool) and math.isfinite(float(td)):
                safe_diff_max = float(td)

    # Combine conservatively with any tracker-observed mismatch or nonfinite diff so a
    # caller cannot accidentally erase a mid-trajectory failure.
    if tracker_state is not None:
        if tracker_state.get("has_nonfinite_diff"):
            has_nonfinite_diff = True
            safe_diff_max = None
        tracker_diff = tracker_state.get("trajectory_diff_max")
        if (
            not has_nonfinite_diff
            and isinstance(tracker_diff, (int, float))
            and not isinstance(tracker_diff, bool)
            and math.isfinite(float(tracker_diff))
        ):
            if safe_diff_max is None:
                safe_diff_max = float(tracker_diff)
            else:
                safe_diff_max = max(safe_diff_max, float(tracker_diff))
        if not resolved_mismatch_steps and tracker_state.get("trajectory_mismatch_steps"):
            resolved_mismatch_steps = [int(s) for s in tracker_state["trajectory_mismatch_steps"]]
        if resolved_mismatch_tokens is not None and tracker_state.get("total_mismatch_tokens"):
            resolved_mismatch_tokens = max(
                resolved_mismatch_tokens, int(tracker_state["total_mismatch_tokens"])
            )

    first_mismatch = (
        tracker_state.get("first_step_mismatch")
        if tracker_state is not None
        else None
    )

    steps_complete = (
        norm_completed >= norm_target
        if norm_target is not None
        else norm_completed > 0
    )
    required_eval_steps = max(norm_completed, norm_target or 0)
    evaluation_complete = (
        resolved_evaluated_steps is not None
        and required_eval_steps > 0
        and resolved_evaluated_steps >= required_eval_steps
    )
    valid_tokens_ok = resolved_valid_tokens is None or resolved_valid_tokens > 0
    terminal_ok = bool(
        norm_status == "completed" and int(exit_code) == 0 and steps_complete
    )
    trajectory_zero_ulp_ok = bool(
        resolved_step0_passed is True
        and evaluation_complete
        and valid_tokens_ok
        and not resolved_mismatch_steps
        and not resolved_nonfinite_steps
        and not has_nonfinite_diff
        and (resolved_mismatch_tokens is None or resolved_mismatch_tokens == 0)
        and safe_diff_max is not None
        and math.isfinite(safe_diff_max)
        and safe_diff_max == 0.0
    )
    if telemetry_scope is not None:
        resolved_telemetry_scope = str(telemetry_scope).strip()
        if resolved_telemetry_scope not in TELEMETRY_SCOPES:
            raise ValueError(
                f"telemetry_scope must be one of {TELEMETRY_SCOPES}, got {telemetry_scope!r}"
            )
    elif degradations is not None or allocator_oom_retries is not None:
        resolved_telemetry_scope = "worker_aggregated"
    else:
        resolved_telemetry_scope = "driver_process"

    if degradations is None:
        baseline_counts = (
            active_tracker.baseline_degradation_counts
            if active_tracker is not None
            else None
        )
        resolved_degradations: list[dict[str, Any]] = _run_scoped_rl_degradations(
            baseline_counts
        )
    else:
        resolved_degradations = [_json_value(dict(item)) for item in degradations]
    if allocator_oom_retries is None:
        resolved_oom_retries: int | None = _default_rl_allocator_oom_retries()
    else:
        resolved_oom_retries = _validate_non_negative_int(
            allocator_oom_retries, name="allocator_oom_retries"
        )
    allocator_telemetry_available = resolved_oom_retries is not None
    qualification_ready = bool(
        terminal_ok
        and trajectory_zero_ulp_ok
        and len(resolved_degradations) == 0
        and allocator_telemetry_available
        and resolved_oom_retries == 0
    )

    receipt: dict[str, Any] = {
        "schema_version": 1,
        "kind": f"{resolved.slug}_rl_terminal_receipt",
        "evidence_scope": "terminal_run",
        "is_terminal_receipt": True,
        "model": resolved.slug,
        "setting": resolved_setting,
        "run_id": resolved_run_id,
        "checkpoint_id": resolved_checkpoint_id,
        "terminal_status": norm_status,
        "exit_code": int(exit_code),
        "completed_steps": norm_completed,
        "target_steps": norm_target,
        "steps_complete": steps_complete,
        "gate1_step": resolved_gate1_step,
        "step0_gate1_passed": resolved_step0_passed,
        "gate1_artifact_path": str(resolved_g1_path) if resolved_g1_path is not None else None,
        "gate1_artifact_sha256": g1_sha256,
        "evaluated_steps": resolved_evaluated_steps,
        "independent_evaluated_steps": resolved_independent_evaluated_steps,
        "cadence_reused_steps": resolved_cadence_reused_steps,
        "total_valid_tokens": resolved_valid_tokens,
        "total_mismatch_tokens": resolved_mismatch_tokens,
        "trajectory_diff_max": safe_diff_max,
        "has_nonfinite_diff": has_nonfinite_diff,
        "trajectory_mismatch_steps": resolved_mismatch_steps,
        "trajectory_nonfinite_steps": resolved_nonfinite_steps,
        "first_step_mismatch": first_mismatch,
        "trajectory_zero_ulp_ok": trajectory_zero_ulp_ok,
        "telemetry_scope": resolved_telemetry_scope,
        "allocator_telemetry_available": allocator_telemetry_available,
        "degradations": resolved_degradations,
        "allocator_oom_retries": resolved_oom_retries,
        "terminal_ok": terminal_ok,
        "qualification_ready": qualification_ready,
        "error": str(error) if error is not None else None,
    }
    if extra is not None:
        receipt["extra"] = _json_value(dict(extra))

    out_path.parent.mkdir(parents=True, exist_ok=True)
    temporary = out_path.with_suffix(out_path.suffix + ".tmp")
    temporary.write_text(
        json.dumps(receipt, indent=2, sort_keys=True) + "\n", encoding="utf-8"
    )
    os.replace(temporary, out_path)
    return receipt


def validate_rl_terminal_receipt(
    receipt_or_path: Mapping[str, Any] | str | Path,
    *,
    expected_model: str | Gate1Model | None = None,
    expected_target_steps: int | None = None,
    expected_checkpoint_id: str | None = None,
    expected_run_id: str | None = None,
) -> tuple[bool, list[str]]:
    """Fail-closed validator ensuring a payload is a complete, 0-ULP terminal RL receipt.

    Explicitly rejects Step-0 ``rl_gate1_artifact.json`` payloads, interrupted/incomplete
    training runs, missing trajectory diff evidence, and nonzero or nonfinite trajectory
    mismatches.
    """
    errors: list[str] = []
    if isinstance(receipt_or_path, (str, Path)):
        path = Path(receipt_or_path)
        if not path.is_file():
            return False, [f"terminal receipt file not found: {path}"]
        try:
            payload = json.loads(path.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError) as exc:
            return False, [f"failed to parse terminal receipt {path}: {exc}"]
    else:
        payload = receipt_or_path

    if not isinstance(payload, Mapping):
        return False, [f"terminal receipt must be a JSON object, got {type(payload).__name__}"]

    if payload.get("is_terminal_receipt") is not True or payload.get("evidence_scope") != "terminal_run":
        errors.append(
            "payload is not a terminal RL receipt (Step-0 Gate 1 artifacts cannot certify run completion)"
        )

    if expected_model is not None:
        exp_slug = resolve_model(expected_model).slug
        if payload.get("model") != exp_slug:
            errors.append(
                f"model mismatch: expected {exp_slug!r}, got {payload.get('model')!r}"
            )

    run_id = payload.get("run_id")
    if not isinstance(run_id, str) or not run_id.strip():
        errors.append("missing non-empty run_id")
    elif expected_run_id is not None and run_id != expected_run_id:
        errors.append(f"run_id mismatch: expected {expected_run_id!r}, got {run_id!r}")

    if expected_checkpoint_id is not None and payload.get("checkpoint_id") != expected_checkpoint_id:
        errors.append(
            f"checkpoint_id mismatch: expected {expected_checkpoint_id!r}, "
            f"got {payload.get('checkpoint_id')!r}"
        )

    if payload.get("terminal_status") != "completed":
        errors.append(f"terminal_status is {payload.get('terminal_status')!r}, expected 'completed'")
    exit_code = payload.get("exit_code")
    if isinstance(exit_code, bool) or exit_code != 0:
        errors.append(f"exit_code is {exit_code!r}, expected 0")

    completed_steps = payload.get("completed_steps")
    target_steps = payload.get("target_steps")
    if isinstance(completed_steps, bool) or not isinstance(completed_steps, int) or completed_steps <= 0:
        errors.append(f"completed_steps must be > 0, got {completed_steps!r}")
    if expected_target_steps is not None:
        if isinstance(target_steps, bool) or target_steps != expected_target_steps:
            errors.append(
                f"target_steps mismatch: expected {expected_target_steps!r}, got {target_steps!r}"
            )
        if (
            not isinstance(completed_steps, bool)
            and isinstance(completed_steps, int)
            and completed_steps < expected_target_steps
        ):
            errors.append(
                f"incomplete RL run: completed_steps={completed_steps} < target_steps={expected_target_steps}"
            )
    elif (
        not isinstance(target_steps, bool)
        and isinstance(target_steps, int)
        and not isinstance(completed_steps, bool)
        and isinstance(completed_steps, int)
        and completed_steps < target_steps
    ):
        errors.append(
            f"incomplete RL run: completed_steps={completed_steps} < target_steps={target_steps}"
        )

    if payload.get("step0_gate1_passed") is not True:
        errors.append(f"step0_gate1_passed is {payload.get('step0_gate1_passed')!r}, expected True")

    mismatch_steps = payload.get("trajectory_mismatch_steps")
    if not isinstance(mismatch_steps, list) or len(mismatch_steps) > 0:
        errors.append(f"trajectory_mismatch_steps must be empty, got {mismatch_steps!r}")

    nonfinite_steps = payload.get("trajectory_nonfinite_steps")
    if nonfinite_steps is not None and (
        not isinstance(nonfinite_steps, list) or len(nonfinite_steps) > 0
    ):
        errors.append(f"trajectory_nonfinite_steps must be empty, got {nonfinite_steps!r}")

    if payload.get("has_nonfinite_diff") is True:
        errors.append("trajectory recorded nonfinite rollout/training logprob difference")
    elif payload.get("has_nonfinite_diff") is not False:
        errors.append(
            f"has_nonfinite_diff must be False, got {payload.get('has_nonfinite_diff')!r}"
        )

    required_steps_for_eval = max(
        completed_steps if (not isinstance(completed_steps, bool) and isinstance(completed_steps, int) and completed_steps > 0) else 0,
        target_steps if (not isinstance(target_steps, bool) and isinstance(target_steps, int) and target_steps > 0) else 0,
        expected_target_steps if (expected_target_steps is not None and expected_target_steps > 0) else 0,
    )
    evaluated_steps = payload.get("evaluated_steps")
    if (
        isinstance(evaluated_steps, bool)
        or not isinstance(evaluated_steps, int)
        or evaluated_steps <= 0
        or (required_steps_for_eval > 0 and evaluated_steps < required_steps_for_eval)
    ):
        errors.append(
            f"incomplete trajectory evaluation: evaluated_steps={evaluated_steps!r} "
            f"(required >= {max(1, required_steps_for_eval)})"
        )

    independent_steps = payload.get("independent_evaluated_steps")
    if independent_steps is not None and (
        isinstance(independent_steps, bool)
        or not isinstance(independent_steps, int)
        or independent_steps <= 0
    ):
        errors.append(
            f"independent_evaluated_steps must be > 0 when present, got {independent_steps!r}"
        )
    cadence_reused = payload.get("cadence_reused_steps")
    if cadence_reused is not None and (
        isinstance(cadence_reused, bool)
        or not isinstance(cadence_reused, int)
        or cadence_reused < 0
    ):
        errors.append(
            f"cadence_reused_steps must be >= 0 when present, got {cadence_reused!r}"
        )
    if (
        isinstance(evaluated_steps, int)
        and not isinstance(evaluated_steps, bool)
        and isinstance(independent_steps, int)
        and not isinstance(independent_steps, bool)
        and isinstance(cadence_reused, int)
        and not isinstance(cadence_reused, bool)
        and (independent_steps + cadence_reused) != evaluated_steps
    ):
        errors.append(
            f"independent_evaluated_steps ({independent_steps}) + cadence_reused_steps "
            f"({cadence_reused}) != evaluated_steps ({evaluated_steps})"
        )

    total_valid_tokens = payload.get("total_valid_tokens")
    if total_valid_tokens is not None and (
        isinstance(total_valid_tokens, bool)
        or not isinstance(total_valid_tokens, int)
        or total_valid_tokens <= 0
    ):
        errors.append(f"total_valid_tokens must be > 0, got {total_valid_tokens!r}")

    total_mismatch = payload.get("total_mismatch_tokens")
    if total_mismatch is not None and (isinstance(total_mismatch, bool) or total_mismatch != 0):
        errors.append(f"total_mismatch_tokens must be 0, got {total_mismatch!r}")

    diff_max = payload.get("trajectory_diff_max")
    if (
        isinstance(diff_max, bool)
        or not isinstance(diff_max, (int, float))
        or not math.isfinite(float(diff_max))
        or float(diff_max) != 0.0
    ):
        errors.append(f"trajectory_diff_max must be finite 0.0, got {diff_max!r}")

    if payload.get("trajectory_zero_ulp_ok") is not True:
        errors.append(
            f"trajectory_zero_ulp_ok is {payload.get('trajectory_zero_ulp_ok')!r}, expected True"
        )
    if payload.get("qualification_ready") is not True:
        errors.append(
            f"qualification_ready is {payload.get('qualification_ready')!r}, expected True"
        )

    degs = payload.get("degradations")
    if degs is not None and (not isinstance(degs, list) or len(degs) > 0):
        errors.append(f"non-empty or invalid degradations in terminal receipt: {degs!r}")

    if "allocator_telemetry_available" in payload and payload.get("allocator_telemetry_available") is not True:
        errors.append(
            "allocator_telemetry_available is not True (driver process lacks CUDA allocator telemetry)"
        )

    if "allocator_oom_retries" in payload and payload.get("allocator_oom_retries") is None:
        errors.append("allocator_oom_retries is None (unavailable)")
    else:
        oom_retries = payload.get("allocator_oom_retries")
        if oom_retries is not None and (isinstance(oom_retries, bool) or oom_retries != 0):
            errors.append(f"allocator_oom_retries must be 0, got {oom_retries!r}")

    g1_path_raw = payload.get("gate1_artifact_path")
    g1_sha_raw = payload.get("gate1_artifact_sha256")
    if isinstance(g1_path_raw, str) and g1_path_raw.strip() and isinstance(g1_sha_raw, str) and g1_sha_raw.strip():
        g1_file = Path(g1_path_raw)
        if g1_file.is_file():
            actual_sha = _sha256_file(g1_file)
            if actual_sha != g1_sha_raw.strip():
                errors.append(
                    f"gate1_artifact_sha256 mismatch: receipt={g1_sha_raw.strip()!r}, "
                    f"disk={actual_sha!r}"
                )

    return len(errors) == 0, errors


def _sync_bound_debug_metrics_targets(wrapped: Any) -> None:
    """Rebind loaded VeRL V1 trainer modules that imported ``calculate_debug_metrics`` by value."""
    for module_name in _BOUND_DEBUG_METRICS_MODULES:
        module = sys.modules.get(module_name)
        if module is not None and hasattr(module, "calculate_debug_metrics"):
            setattr(module, "calculate_debug_metrics", wrapped)


def _cleanup_stale_run_gate1_files(
    output: Path,
    terminal_path: Path | None,
    *,
    expected_run_id: str,
) -> None:
    """Remove stale Step-0 Gate 1 artifact from a different prior run_id on fresh-run rerun."""
    if not output.is_file():
        return
    try:
        parsed = json.loads(output.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        return
    if not isinstance(parsed, dict) or not isinstance(parsed.get("gate1_passed"), bool):
        return
    prior_run_id = parsed.get("run_id")
    if isinstance(prior_run_id, str) and prior_run_id.strip() and prior_run_id.strip() != expected_run_id:
        # Derive permissible sidecar paths strictly from `output` in its own directory;
        # never trust or unlink external paths stored in a copied receipt's `raw` field.
        for sp in _gate1_raw_sidecar_paths(output).values():
            if sp.is_file():
                try:
                    sp.unlink()
                except OSError:
                    pass
        try:
            output.unlink()
        except OSError:
            pass
        if terminal_path is not None and terminal_path.is_file():
            try:
                terminal_path.unlink()
            except OSError:
                pass


def install_rl_gate1_capture(
    model: str | Gate1Model,
    *,
    required: bool = True,
    artifact_path: str | Path | None = None,
    setting: str | None = None,
    run_id: str | None = None,
    target_steps: int | None = None,
    checkpoint_id: str | None = None,
    terminal_receipt_path: str | Path | None = None,
) -> None:
    """Capture the first independent rollout/old-prob edge on the driver.

    Installing is unconditional and inert: the hook does nothing until an explicit
    ``artifact_path`` names an output path, so a launch that does not ask for
    Gate 1 artifact output is unaffected. ``setting`` names the matrix row the
    run is evidence for; it is optional, and omitting it costs the artifact its
    place in the coverage report, not its verdict.
    """
    if not isinstance(required, bool):
        raise ValueError(f"required must be a bool, got {required!r}")

    resolved = resolve_model(model)
    resolved_output = _resolve_artifact_path(artifact_path)
    resolved_terminal_path = _resolve_artifact_path(terminal_receipt_path)
    if resolved_output is not None and resolved_terminal_path is None:
        resolved_terminal_path = default_terminal_receipt_path(resolved_output)
    norm_target_steps = _validate_optional_positive_int(target_steps, name="target_steps")
    explicit_run_id = run_id is not None and bool(str(run_id).strip())
    norm_run_id = (
        str(run_id).strip()
        if explicit_run_id
        else uuid.uuid4().hex
    )
    if setting is not None:
        _resolve_setting(setting)
    if resolved_output is not None and explicit_run_id:
        _cleanup_stale_run_gate1_files(
            resolved_output, resolved_terminal_path, expected_run_id=norm_run_id
        )

    from verl.utils.debug import metrics as debug_metrics

    current = debug_metrics.calculate_debug_metrics
    if getattr(current, _PATCH_FLAG, False):
        installed = getattr(current, _PATCH_MODEL, None)
        if installed is not None and installed != resolved.slug:
            raise RuntimeError(
                f"RL Gate 1 is already installed for {installed!r}; one process "
                f"cannot also gate {resolved.slug!r}"
            )
        existing_tracker = getattr(current, "_gate1_tracker", None)
        reset_tracker = False
        if artifact_path is not None:
            if resolved_output != current._gate1_artifact_path:
                reset_tracker = True
            current._gate1_artifact_path = resolved_output
        if (
            explicit_run_id
            and isinstance(existing_tracker, _Gate1RunTracker)
            and existing_tracker.run_id != norm_run_id
        ):
            reset_tracker = True
        if reset_tracker:
            current._gate1_call_count = 0
            current._gate1_written_path = None
            current._gate1_validated = None
        if setting is not None:
            current._gate1_setting = setting
        if current._gate1_required != required:
            current._gate1_validated = None
        current._gate1_required = required
        if reset_tracker or not isinstance(existing_tracker, _Gate1RunTracker):
            current._gate1_tracker = _Gate1RunTracker(
                model=resolved.slug,
                run_id=norm_run_id,
                artifact_path=current._gate1_artifact_path,
                setting=current._gate1_setting,
                target_steps=norm_target_steps,
                checkpoint_id=checkpoint_id,
                terminal_receipt_path=resolved_terminal_path,
            )
        else:
            tracker = existing_tracker
            if explicit_run_id:
                tracker.run_id = norm_run_id
            if setting is not None:
                tracker.setting = setting
            if norm_target_steps is not None:
                tracker.target_steps = norm_target_steps
            if checkpoint_id is not None:
                tracker.checkpoint_id = checkpoint_id
            if terminal_receipt_path is not None or (
                resolved_terminal_path is not None and tracker.terminal_receipt_path is None
            ):
                tracker.terminal_receipt_path = resolved_terminal_path
        _sync_bound_debug_metrics_targets(current)
        return

    def wrapped(data):
        metrics = current(data)
        output = wrapped._gate1_artifact_path
        if output is None:
            return metrics
        step_index = wrapped._gate1_call_count
        wrapped._gate1_call_count = step_index + 1
        tracker: _Gate1RunTracker = wrapped._gate1_tracker
        cadence_reused = _is_cadence_reused_step(data)
        if not output.exists():
            ev = _evaluate_gate1_batch(data, resolved)
            artifact = _write_gate1_artifact(
                data,
                output,
                resolved,
                setting=wrapped._gate1_setting,
                gate1_step=step_index,
                run_id=tracker.run_id,
                evaluation=ev,
            )
            tracker.record_step(
                step_index,
                ev,
                is_step0_capture=True,
                artifact_path=output,
                cadence_reused=cadence_reused,
            )
            wrapped._gate1_written_path = output
            wrapped._gate1_validated = (output, wrapped._gate1_required)
            print(
                f"{resolved.slug.upper()}_RL_GATE1 "
                + json.dumps(artifact, sort_keys=True, separators=(",", ":")),
                flush=True,
            )
            if wrapped._gate1_required and not artifact["gate1_passed"]:
                err_msg = (
                    f"{resolved.name} RL Gate 1 failed; optimizer update is blocked. "
                    f"See {output}."
                )
                if tracker.terminal_receipt_path is not None:
                    write_rl_terminal_receipt(
                        tracker.terminal_receipt_path,
                        resolved,
                        terminal_status="failed",
                        completed_steps=step_index,
                        target_steps=tracker.target_steps,
                        exit_code=1,
                        run_id=tracker.run_id,
                        checkpoint_id=tracker.checkpoint_id,
                        gate1_artifact_path=output,
                        setting=wrapped._gate1_setting,
                        error=err_msg,
                    )
                raise RuntimeError(err_msg)
            return metrics

        validation_key = (output, wrapped._gate1_required)
        if wrapped._gate1_written_path != output and wrapped._gate1_validated != validation_key:
            existing_payload = _validate_reused_gate1_artifact(
                output, resolved, required=wrapped._gate1_required
            )
            if existing_payload is not None:
                tracker.artifact_path = output
                if output.is_file():
                    tracker.step0_artifact_sha256 = _sha256_file(output)
                if isinstance(existing_payload.get("gate1_passed"), bool):
                    tracker.step0_gate1_passed = bool(existing_payload["gate1_passed"])
                if isinstance(existing_payload.get("gate1_step"), int):
                    tracker.gate1_step = int(existing_payload["gate1_step"])
            wrapped._gate1_validated = validation_key

        ev = _evaluate_gate1_batch(data, resolved)
        tracker.record_step(
            step_index,
            ev,
            is_step0_capture=False,
            artifact_path=output,
            cadence_reused=cadence_reused,
        )
        if not ev.exact:
            summary = {
                "model": resolved.slug,
                "step_call_index": step_index,
                "gate1_passed": False,
                "valid_token_count": ev.total_count,
                "bitwise_equal_token_count": ev.equal_count,
                "bitwise_mismatch_token_count": ev.mismatch_count,
                "diff_max": ev.diff_max,
                "has_nonfinite_diff": ev.has_nonfinite,
                "first_mismatch": ev.first_mismatch,
                "step0_artifact_path": str(output),
                "run_id": tracker.run_id,
            }
            print(
                f"{resolved.slug.upper()}_RL_GATE1_STEP_MISMATCH "
                + json.dumps(summary, sort_keys=True, separators=(",", ":")),
                flush=True,
            )
            if wrapped._gate1_required:
                err_msg = (
                    f"{resolved.name} RL Gate 1 failed on step {step_index} "
                    f"({ev.mismatch_count}/{ev.total_count} valid response tokens differed "
                    f"bitwise; first_mismatch={ev.first_mismatch}); optimizer update is "
                    f"blocked. Step-0 artifact preserved at {output}."
                )
                if tracker.terminal_receipt_path is not None:
                    write_rl_terminal_receipt(
                        tracker.terminal_receipt_path,
                        resolved,
                        terminal_status="failed",
                        completed_steps=step_index,
                        target_steps=tracker.target_steps,
                        exit_code=1,
                        run_id=tracker.run_id,
                        checkpoint_id=tracker.checkpoint_id,
                        gate1_artifact_path=output,
                        setting=wrapped._gate1_setting,
                        error=err_msg,
                    )
                raise RuntimeError(err_msg)
        return metrics

    setattr(wrapped, _PATCH_FLAG, True)
    setattr(wrapped, _PATCH_MODEL, resolved.slug)
    wrapped._gate1_artifact_path = resolved_output
    wrapped._gate1_setting = setting
    wrapped._gate1_required = required
    wrapped._gate1_call_count = 0
    wrapped._gate1_written_path = None
    wrapped._gate1_validated = None
    wrapped._gate1_tracker = _Gate1RunTracker(
        model=resolved.slug,
        run_id=norm_run_id,
        artifact_path=resolved_output,
        setting=setting,
        target_steps=norm_target_steps,
        checkpoint_id=checkpoint_id,
        terminal_receipt_path=resolved_terminal_path,
    )
    wrapped._original_calculate_debug_metrics = current
    debug_metrics.calculate_debug_metrics = wrapped
    _sync_bound_debug_metrics_targets(wrapped)


def _receipt_already_written_for_run(receipt_path: Path, run_id: str | None) -> bool:
    if not receipt_path.is_file() or not run_id:
        return False
    try:
        parsed = json.loads(receipt_path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        return False
    return (
        isinstance(parsed, dict)
        and parsed.get("is_terminal_receipt") is True
        and parsed.get("run_id") == run_id
    )


def run_with_rl_terminal_receipt(
    model: str | Gate1Model,
    run_fn: Callable[[], Any],
    *,
    terminal_receipt_path: str | Path | None = None,
    target_steps: int | None = None,
    checkpoint_id: str | None = None,
    artifact_path: str | Path | None = None,
    setting: str | None = None,
    degradations: Sequence[Mapping[str, Any]] | None = None,
    allocator_oom_retries: int | None = None,
    telemetry_scope: str | None = None,
) -> Any:
    """Wrap a Ray ``TaskRunner.run()`` callable to emit a run-bound terminal RL receipt.

    Inert when no ``terminal_receipt_path`` / Gate 1 ``artifact_path`` is configured.
    On normal return, atomically writes ``terminal_status="completed"`` (``exit_code=0``)
    with ``completed_steps=tracker.evaluated_steps``. On any unhandled exception (when a
    Gate-1 failure handler has not already written a receipt for the active ``run_id``),
    atomically writes ``terminal_status="failed"`` (or ``"interrupted"`` on
    ``KeyboardInterrupt``) with ``exit_code=1`` before re-raising.
    """
    resolved = resolve_model(model)
    pre_state = get_rl_gate1_trajectory_state()
    if pre_state is not None and pre_state.get("model") != resolved.slug:
        pre_state = None

    resolved_artifact = _resolve_artifact_path(artifact_path)
    if resolved_artifact is None and pre_state is not None and pre_state.get("gate1_artifact_path"):
        resolved_artifact = Path(str(pre_state["gate1_artifact_path"])).expanduser()

    resolved_receipt = _resolve_artifact_path(terminal_receipt_path)
    if resolved_receipt is None and pre_state is not None and pre_state.get("terminal_receipt_path"):
        resolved_receipt = Path(str(pre_state["terminal_receipt_path"])).expanduser()
    if resolved_receipt is None and resolved_artifact is not None:
        resolved_receipt = default_terminal_receipt_path(resolved_artifact)

    if resolved_receipt is None:
        return run_fn()

    try:
        result = run_fn()
    except BaseException as exc:
        post_state = get_rl_gate1_trajectory_state()
        if post_state is None or post_state.get("model") != resolved.slug:
            post_state = pre_state or {}
        active_run_id = post_state.get("run_id")
        if not _receipt_already_written_for_run(resolved_receipt, active_run_id):
            term_status = "interrupted" if isinstance(exc, KeyboardInterrupt) else "failed"
            write_rl_terminal_receipt(
                resolved_receipt,
                resolved,
                terminal_status=term_status,
                completed_steps=int(post_state.get("evaluated_steps") or 0),
                target_steps=target_steps if target_steps is not None else post_state.get("target_steps"),
                exit_code=1,
                run_id=active_run_id,
                checkpoint_id=checkpoint_id if checkpoint_id is not None else post_state.get("checkpoint_id"),
                gate1_artifact_path=resolved_artifact,
                degradations=degradations,
                allocator_oom_retries=allocator_oom_retries,
                telemetry_scope=telemetry_scope,
                setting=setting if setting is not None else post_state.get("setting"),
                error=f"{type(exc).__name__}: {exc}",
            )
        raise

    post_state = get_rl_gate1_trajectory_state()
    if post_state is None or post_state.get("model") != resolved.slug:
        post_state = pre_state or {}
    write_rl_terminal_receipt(
        resolved_receipt,
        resolved,
        terminal_status="completed",
        completed_steps=int(post_state.get("evaluated_steps") or 0),
        target_steps=target_steps if target_steps is not None else post_state.get("target_steps"),
        exit_code=0,
        run_id=post_state.get("run_id"),
        checkpoint_id=checkpoint_id if checkpoint_id is not None else post_state.get("checkpoint_id"),
        gate1_artifact_path=resolved_artifact,
        degradations=degradations,
        allocator_oom_retries=allocator_oom_retries,
        telemetry_scope=telemetry_scope,
        setting=setting if setting is not None else post_state.get("setting"),
    )
    return result


__all__ = [
    "DEFAULT_TERMINAL_RECEIPT_FILENAME",
    "Gate1Model",
    "GATE1_MODELS",
    "TELEMETRY_SCOPES",
    "TERMINAL_RECEIPT_STATUSES",
    "default_terminal_receipt_path",
    "extract_gate1_config_kwargs",
    "get_rl_gate1_trajectory_state",
    "install_rl_gate1_capture",
    "resolve_model",
    "run_with_rl_terminal_receipt",
    "validate_rl_terminal_receipt",
    "write_rl_terminal_receipt",
]
