# Copyright (c) 2026 ByteDance Ltd. and/or its affiliates
# SPDX-License-Identifier: MIT

"""Qwen3.5 VeRL entry with driver-side system-gate capture."""

from __future__ import annotations

import ray

from invariant_kernel.integrations.verl.gate1 import (
    extract_gate1_config_kwargs,
    install_rl_gate1_capture,
    run_with_rl_terminal_receipt,
)
from invariant_kernel.integrations.verl._common import (
    patch_verl_padding_without_flash_attn,
    unwrap_ray_actor_class,
)
from invariant_kernel.integrations.verl.qwen3_5.patches.lifecycle import (
    patch_verl_qwen35_preflight_actor_offload,
)
from invariant_kernel.integrations.verl.rollout_sampling import check_rollout_sampling

from verl.trainer import main_ppo as upstream_main_ppo


_UPSTREAM_TASK_RUNNER_CLASS = unwrap_ray_actor_class(upstream_main_ppo.TaskRunnerV1)


@ray.remote
class Qwen35TaskRunner(_UPSTREAM_TASK_RUNNER_CLASS):
    """Install driver-side compatibility and evidence hooks in the Ray V1 actor."""

    def run(self, config):
        check_rollout_sampling(config.actor_rollout_ref.rollout, 'Qwen3.5')
        patch_verl_padding_without_flash_attn()
        patch_verl_qwen35_preflight_actor_offload()
        install_rl_gate1_capture("qwen35", **extract_gate1_config_kwargs(config, pop=True))
        super_run = super().run
        return run_with_rl_terminal_receipt("qwen35", lambda: super_run(config))


def main() -> None:
    patch_verl_padding_without_flash_attn()
    patch_verl_qwen35_preflight_actor_offload()
    install_rl_gate1_capture("qwen35")
    prev_runner = upstream_main_ppo.TaskRunnerV1
    upstream_main_ppo.TaskRunnerV1 = Qwen35TaskRunner
    try:
        upstream_main_ppo.main()
    finally:
        upstream_main_ppo.TaskRunnerV1 = prev_runner


if __name__ == "__main__":
    main()
