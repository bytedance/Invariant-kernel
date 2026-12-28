# Copyright (c) 2026 ByteDance Ltd. and/or its affiliates
# SPDX-License-Identifier: MIT

"""Recompute the actor's old log-probs only on step 1 and every N steps.

Under VLLM_BATCH_INVARIANT=1 the rollout log-probs equal the actor's old
log-probs bit for bit, so a step that reuses them performs the same update.
Every recomputed step re-checks that equality on all valid response tokens and
stops the run before the optimizer step if it fails, so reused steps never rest
on an unchecked premise. Install in the process that owns VeRL V1's
``PPOTrainer``, after any model-specific ``_compute_old_log_prob`` patch it
should wrap.
"""
from __future__ import annotations

from collections.abc import Mapping
import json
import os
from typing import Any

DEFAULT_EVERY = 10
# Metrics derived from old_log_probs; on a reused step they would compare the rollout with itself.
DERIVED_METRICS = ("actor/entropy", "perf/mfu/actor_infer", "training/rollout_", "rollout_corr/")

# Tracks the most recent (global_step, reused_rollout_logprobs) observed by the cadence hook
# so RL Gate 1 can distinguish independently recomputed steps from cadence-reused steps.
_LAST_OLD_LOGPROB_STEP_STATE: tuple[int | None, bool] | None = None


def last_old_logprob_step_was_reused(step: int | None = None) -> bool:
    """Return True iff the active cadence hook reused rollout log-probs on the latest step."""
    state = _LAST_OLD_LOGPROB_STEP_STATE
    if state is None:
        return False
    recorded_step, was_reused = state
    if step is not None and recorded_step is not None and int(step) != int(recorded_step):
        return False
    return bool(was_reused)


def reset_old_logprob_cadence_state() -> None:
    """Clear the per-process cadence reuse state (primarily for tests / fresh runs)."""
    global _LAST_OLD_LOGPROB_STEP_STATE
    _LAST_OLD_LOGPROB_STEP_STATE = None


def _extract_every_from_config(config: Any) -> int | None:
    if config is None:
        return None
    if isinstance(config, Mapping):
        if "old_logprob_every" in config and config["old_logprob_every"] is not None:
            return int(config["old_logprob_every"])
        trainer = config.get("trainer")
        if isinstance(trainer, Mapping) and trainer.get("old_logprob_every") is not None:
            return int(trainer["old_logprob_every"])
        return None
    direct = getattr(config, "old_logprob_every", None)
    if direct is not None:
        return int(direct)
    trainer = getattr(config, "trainer", None)
    if trainer is not None and getattr(trainer, "old_logprob_every", None) is not None:
        return int(getattr(trainer, "old_logprob_every"))
    return None


def old_logprob_every(
    env: Mapping[str, str] | None = None,
    *,
    every: int | None = None,
    config: Any = None,
) -> int:
    resolved_env = os.environ if env is None else env
    resolved = every if every is not None else _extract_every_from_config(config)
    if resolved is None:
        resolved = DEFAULT_EVERY
    resolved = int(resolved)
    if resolved < 1:
        raise ValueError(f"old_logprob_every must be >= 1, got {resolved}")
    if resolved > 1 and resolved_env.get("VLLM_BATCH_INVARIANT") != "1":
        raise RuntimeError(
            f"old_logprob_every={resolved} reuses rollout log-probs as old log-probs, "
            "which is exact only with VLLM_BATCH_INVARIANT=1"
        )
    return resolved


def _as_padded_mapping(data: Any) -> Any:
    if hasattr(data, "to_padded_tensor"):
        return data.to_padded_tensor()
    return data


def install_old_logprob_cadence(
    every: int | None = None, *, config: Any = None
) -> int:
    every = old_logprob_every(every=every, config=config)
    if every == 1:
        return every
    import torch
    from verl.trainer.ppo.v1 import trainer_base as v1_trainer_base
    from verl.utils.tracking import Tracking

    trainer_cls = v1_trainer_base.PPOTrainer
    compute = trainer_cls._compute_old_log_prob
    installed = getattr(compute, "_old_logprob_every", None)
    if installed is not None:
        if installed != every:
            raise RuntimeError(f"old-logprob cadence already installed with every={installed}")
        return every
    reused, checked = set(), {}
    reset_old_logprob_cadence_state()

    def cadenced(self, batch, metrics):
        global _LAST_OLD_LOGPROB_STEP_STATE
        step = self.global_steps
        if step == 1 or step % every == 0:
            _LAST_OLD_LOGPROB_STEP_STATE = (int(step), False)
            batch = compute(self, batch, metrics)
            data = v1_trainer_base.tq.kv_batch_get(
                keys=batch.keys,
                partition_id=batch.partition_id,
                select_fields=["old_log_probs", "rollout_log_probs", "response_mask"],
            )
            padded = _as_padded_mapping(data)
            mask = padded["response_mask"].bool()
            old = padded["old_log_probs"][mask].contiguous()
            ref = padded["rollout_log_probs"].to(old.dtype)[mask].contiguous()
            width = old.element_size()
            mismatched = int(
                (
                    ~torch.all(
                        old.view(torch.uint8).reshape(-1, width)
                        == ref.view(torch.uint8).reshape(-1, width),
                        dim=1,
                    )
                ).sum().item()
            )
            checked[step] = {
                "actor/old_log_prob_recomputed": 1,
                "actor/old_vs_rollout_bitwise_mismatched_tokens": mismatched,
                "actor/old_vs_rollout_valid_tokens": int(old.numel()),
            }
            if isinstance(metrics, dict):
                metrics.update(checked[step])
            if hasattr(batch, "extra_info") and isinstance(batch.extra_info, dict):
                batch.extra_info["old_log_prob_recomputed"] = 1
            print(
                "OLD_LOGPROB_CHECK " + json.dumps(dict(step=step, every=every, **checked[step])),
                flush=True,
            )
            if mismatched:
                raise RuntimeError(
                    f"step {step}: {mismatched} of {old.numel()} old/rollout log-probs differ "
                    f"bitwise; reusing rollout log-probs every {every} steps is not exact"
                )
            return batch
        _LAST_OLD_LOGPROB_STEP_STATE = (int(step), True)
        reused.add(step)
        data = v1_trainer_base.tq.kv_batch_get(
            keys=batch.keys,
            partition_id=batch.partition_id,
            select_fields=["rollout_log_probs"],
        )
        data["old_log_probs"] = data.pop("rollout_log_probs")
        batch = v1_trainer_base.tq.kv_batch_put(
            keys=batch.keys,
            partition_id=batch.partition_id,
            fields=data,
        )
        if hasattr(batch, "extra_info") and isinstance(batch.extra_info, dict):
            batch.extra_info["old_log_prob_recomputed"] = 0
        if isinstance(metrics, dict):
            for key in [k for k in metrics if k.startswith(DERIVED_METRICS)]:
                metrics.pop(key, None)
            metrics["actor/old_log_prob_recomputed"] = 0
        return batch

    cadenced._old_logprob_every = every
    trainer_cls._compute_old_log_prob = cadenced
    log = Tracking.log

    def log_with_cadence(self, data, step, backend=None):
        if step in reused:
            data = {k: v for k, v in data.items() if not k.startswith(DERIVED_METRICS)}
            data["actor/old_log_prob_recomputed"] = 0
        elif step in checked:
            data = {**data, **checked[step]}
        return log(self, data, step, backend)

    Tracking.log = log_with_cadence
    print("OLD_LOGPROB_CADENCE " + json.dumps(dict(every=every)), flush=True)
    return every


__all__ = [
    "DEFAULT_EVERY",
    "install_old_logprob_cadence",
    "last_old_logprob_step_was_reused",
    "old_logprob_every",
    "reset_old_logprob_cadence_state",
]
