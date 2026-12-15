# Copyright (c) 2026 ByteDance Ltd. and/or its affiliates
# SPDX-License-Identifier: MIT

"""Qwen3.5 VeRL entry with driver-side system-gate capture."""

from __future__ import annotations

import ray

from invariant_kernel.integrations.verl.gate1 import (
    extract_gate1_config_kwargs,
    install_rl_gate1_capture,
)
from invariant_kernel.integrations.verl._common import (
    patch_verl_padding_without_flash_attn,
)
from invariant_kernel.integrations.verl.qwen3_5.patches.lifecycle import (
    patch_verl_qwen35_preflight_actor_offload,
)
from invariant_kernel.integrations.verl.rollout_sampling import check_rollout_sampling

from verl.trainer import main_ppo_v0 as upstream_main_ppo_v0


_UPSTREAM_TASK_RUNNER_CLASS = (
    upstream_main_ppo_v0.TaskRunner.__ray_metadata__.modified_class.__mro__[1]
)


@ray.remote
class Qwen35TaskRunner(_UPSTREAM_TASK_RUNNER_CLASS):
    """Install driver-side compatibility and evidence hooks in the Ray actor."""

    def run(self, config):
        check_rollout_sampling(config.actor_rollout_ref.rollout, 'Qwen3.5')
        patch_verl_padding_without_flash_attn()
        patch_verl_qwen35_preflight_actor_offload()
        install_rl_gate1_capture("qwen35", **extract_gate1_config_kwargs(config, pop=True))
        return super().run(config)


def main() -> None:
    patch_verl_padding_without_flash_attn()
    patch_verl_qwen35_preflight_actor_offload()
    install_rl_gate1_capture("qwen35")
    from verl.trainer import main_ppo as upstream_main_ppo

    upstream_main_ppo_v0.TaskRunner = Qwen35TaskRunner
    upstream_main_ppo.main()


if __name__ == "__main__":
    main()
