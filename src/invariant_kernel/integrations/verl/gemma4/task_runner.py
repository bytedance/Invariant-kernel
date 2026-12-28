# Copyright (c) 2026 ByteDance Ltd. and/or its affiliates
# SPDX-License-Identifier: MIT

"""Replay Gemma4 runtime patches inside VeRL's Ray TaskRunner actor."""

from __future__ import annotations

from typing import Any

from invariant_kernel.integrations.verl._common import unwrap_ray_actor_class


def patch_gemma4_task_runner_bootstrap(task_runner_class: Any | None = None) -> None:
    """Patch AgentLoopWorker before TaskRunner snapshots it with ``ray.remote``.

    The driver patches the concrete class behind VeRL's ``@ray.remote`` wrapper.
    The wrapper itself executes only after Ray has placed the TaskRunner actor,
    matching the proved internal launch order while leaving GPU worker visibility
    and model construction to VeRL.
    """

    if task_runner_class is None:
        from verl.trainer.main_ppo import TaskRunnerV1

        task_runner_class = TaskRunnerV1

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
            run_with_rl_terminal_receipt,
        )
        from invariant_kernel.integrations.verl.old_logprob_cadence import (
            install_old_logprob_cadence,
        )
        from invariant_kernel.integrations.verl.rollout_sampling import check_rollout_sampling

        check_rollout_sampling(config.actor_rollout_ref.rollout, "Gemma 4")
        apply_gemma4_verl_patches()
        # Preserve Gemma 4's default 10-step old-logprob cadence; Gate 1 records
        # independent_evaluated_steps vs cadence_reused_steps in the terminal receipt.
        install_old_logprob_cadence(config=config)
        install_rl_gate1_capture("gemma4", **extract_gate1_config_kwargs(config, pop=True))
        return run_with_rl_terminal_receipt("gemma4", lambda: original_run(self, config))

    _wrapped_run._gemma4_task_runner_bootstrap_patched = True
    _wrapped_run._original_run = original_run
    concrete_class.run = _wrapped_run


__all__ = ["patch_gemma4_task_runner_bootstrap"]
