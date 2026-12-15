# Copyright (c) 2026 ByteDance Ltd. and/or its affiliates
# SPDX-License-Identifier: MIT

"""Replay Gemma4 runtime patches inside VeRL's Ray TaskRunner actor."""

from __future__ import annotations

from typing import Any

from invariant_kernel.integrations.verl._common import unwrap_ray_actor_class


def _patch_task_runner_class(task_runner_class: Any) -> None:
    concrete_class = unwrap_ray_actor_class(task_runner_class, modified=True)
    original_run = concrete_class.run
    if getattr(original_run, "_gemma4_task_runner_bootstrap_patched", False):
        return

    def _wrapped_run(self, config):
        from invariant_kernel.integrations.verl.gemma4.patches.orchestrator import (
            apply_gemma4_verl_patches,
        )
        from invariant_kernel.integrations.verl.gate1 import (
            extract_gate1_config_kwargs,
            install_rl_gate1_capture,
        )
        from invariant_kernel.integrations.verl.old_logprob_cadence import (
            install_old_logprob_cadence,
        )
        from invariant_kernel.integrations.verl.rollout_sampling import check_rollout_sampling

        check_rollout_sampling(config.actor_rollout_ref.rollout, "Gemma 4")
        apply_gemma4_verl_patches()
        trainer_cfg = getattr(config, "trainer", None)
        use_v1 = bool(
            trainer_cfg.get("use_v1", False)
            if hasattr(trainer_cfg, "get")
            else getattr(trainer_cfg, "use_v1", False)
        )
        if not use_v1:
            install_old_logprob_cadence(config=config)
        install_rl_gate1_capture("gemma4", **extract_gate1_config_kwargs(config, pop=True))
        return original_run(self, config)

    _wrapped_run._gemma4_task_runner_bootstrap_patched = True
    _wrapped_run._original_run = original_run
    concrete_class.run = _wrapped_run


def patch_gemma4_task_runner_bootstrap(task_runner_class: Any | None = None) -> None:
    """Patch AgentLoopWorker and Gate 1 before TaskRunner snapshots it with ``ray.remote``.

    When ``task_runner_class`` is omitted, patches both VeRL V0 (``main_ppo_v0.TaskRunner``)
    and VeRL V1 (``main_ppo.TaskRunnerV1``) so default ``trainer.use_v1: true`` recipes
    replay Gemma 4 patches and install ``install_rl_gate1_capture("gemma4")`` inside the
    scheduled TaskRunner actor.
    """
    if task_runner_class is not None:
        _patch_task_runner_class(task_runner_class)
        return

    from verl.trainer import main_ppo as upstream_main_ppo
    from verl.trainer.main_ppo_v0 import TaskRunner

    _patch_task_runner_class(TaskRunner)
    task_runner_v1 = getattr(upstream_main_ppo, "TaskRunnerV1", None)
    if task_runner_v1 is not None:
        _patch_task_runner_class(task_runner_v1)


__all__ = ["patch_gemma4_task_runner_bootstrap"]
