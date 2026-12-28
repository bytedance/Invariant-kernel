# Copyright (c) 2026 ByteDance Ltd. and/or its affiliates
# SPDX-License-Identifier: MIT

"""VeRL 0.10.0 V1 ``model_engine: veomni`` PPO entry points.

Provides both arms on the identical ``VeRL 0.10.0 V1 (TaskRunnerV1) + VeOmni
+ vLLM 0.35.0`` stack for single-variable A/B comparison (zero V0 fallback):

- ``main()`` (``python -m invariant_kernel.integrations.veomni.main_ppo``):
  **Invariant arm** — VeOmni FSDP2 engine + SM100 invariant Qwen3.5-MoE
  operators + vLLM invariant plugin + V1 driver Gate 1 capture.
- ``default_main()``:
  **Default arm** — VeOmni FSDP2 engine with native FA/FLA/Quack kernels +
  stock vLLM (installs only the zero-arithmetic ``install_veomni_verl_compat``
  import/API bridge required for VeRL 0.10.0 on VeOmni).
"""

from __future__ import annotations

from typing import Any

import ray

from invariant_kernel.integrations.veomni._common import (
    install_qwen4_moe_veomni_verl_bridges,
)
from invariant_kernel.integrations.veomni.compat import install_veomni_verl_compat
from invariant_kernel.integrations.veomni.qwen3_5 import (
    apply_qwen35_veomni_verl_patches,
)
from invariant_kernel.integrations.verl.gate1 import (
    extract_gate1_config_kwargs,
    install_rl_gate1_capture,
    run_with_rl_terminal_receipt,
)
from invariant_kernel.integrations.verl._common import (
    patch_verl_padding_without_flash_attn,
    unwrap_ray_actor_class as _unwrap_ray_actor_class,
)
from invariant_kernel.integrations.verl.rollout_sampling import check_rollout_sampling

from verl.trainer import main_ppo as upstream_main_ppo


def _resolve_model_external_lib(config: Any) -> str:
    actor_ref = getattr(config, "actor_rollout_ref", None)
    if actor_ref is None and isinstance(config, dict):
        actor_ref = config.get("actor_rollout_ref")
    model_cfg = getattr(actor_ref, "model", None)
    if model_cfg is None and isinstance(actor_ref, dict):
        model_cfg = actor_ref.get("model")
    if isinstance(model_cfg, dict):
        ext = model_cfg.get("external_lib", "")
    elif hasattr(model_cfg, "get"):
        ext = model_cfg.get("external_lib", "")
    else:
        ext = getattr(model_cfg, "external_lib", "")
    return str(ext or "")


def _require_verl_v1_config(config: Any) -> None:
    trainer = getattr(config, "trainer", None)
    if trainer is None and isinstance(config, dict):
        trainer = config.get("trainer")
    if isinstance(trainer, dict):
        use_v1 = trainer.get("use_v1", False)
    elif hasattr(trainer, "get"):
        use_v1 = trainer.get("use_v1", False)
    else:
        use_v1 = getattr(trainer, "use_v1", False)
    if not bool(use_v1):
        raise RuntimeError(
            "VeOmni RL requires VeRL 0.10.0 V1 (trainer.use_v1=true); "
            "legacy V0 TaskRunner fallback is disabled."
        )


_UPSTREAM_TASK_RUNNER_CLASS = _unwrap_ray_actor_class(upstream_main_ppo.TaskRunnerV1)


@ray.remote
class Qwen35VeOmniInvariantTaskRunner(_UPSTREAM_TASK_RUNNER_CLASS):
    """Install Qwen3.5 VeOmni invariant hooks in the VeRL V1 TaskRunner actor."""

    def run(self, config):
        _require_verl_v1_config(config)
        check_rollout_sampling(config.actor_rollout_ref.rollout, "Qwen3.5")
        ext_lib = _resolve_model_external_lib(config)
        apply_qwen35_veomni_verl_patches(
            fp8_w8a8=(ext_lib == "invariant_kernel.integrations.veomni.verl_qwen3_5_fp8")
        )
        install_rl_gate1_capture("qwen35", **extract_gate1_config_kwargs(config, pop=True))
        super_run = super().run
        return run_with_rl_terminal_receipt("qwen35", lambda: super_run(config))


def _try_register_deepseek_v41_veomni_modeling() -> bool:
    """Register DeepSeek-V4.1 VeOmni modeling when the Stage-2B adapter module is present."""
    try:
        from invariant_kernel.integrations.veomni.deepseek_v41_modeling import (
            register_deepseek_v41_veomni_modeling,
        )
    except ModuleNotFoundError as exc:
        if exc.name and "deepseek_v41" in exc.name:
            return False
        raise
    register_deepseek_v41_veomni_modeling()
    return True


@ray.remote
class VeOmniDefaultTaskRunner(_UPSTREAM_TASK_RUNNER_CLASS):
    """Run the untouched default VeOmni + stock vLLM arm on VeRL 0.10.0 V1."""

    def run(self, config):
        from invariant_kernel.integrations.veomni.inkling2_modeling import (
            register_inkling2_veomni_modeling,
        )

        _require_verl_v1_config(config)
        install_veomni_verl_compat()
        install_qwen4_moe_veomni_verl_bridges()
        register_inkling2_veomni_modeling()
        _try_register_deepseek_v41_veomni_modeling()
        patch_verl_padding_without_flash_attn()
        return super().run(config)


@ray.remote
class Qwen38VeOmniInvariantTaskRunner(_UPSTREAM_TASK_RUNNER_CLASS):
    """Install Qwen3.8 VeOmni invariant hooks in the VeRL V1 TaskRunner actor."""

    def run(self, config):
        from invariant_kernel.integrations.veomni.qwen3_8 import (
            apply_qwen38_veomni_verl_patches,
        )

        _require_verl_v1_config(config)
        check_rollout_sampling(config.actor_rollout_ref.rollout, "Qwen3.8")
        ext_lib = _resolve_model_external_lib(config)
        apply_qwen38_veomni_verl_patches(
            fp8_w8a8=(ext_lib == "invariant_kernel.integrations.veomni.verl_qwen3_8_fp8")
        )
        install_rl_gate1_capture("qwen38", **extract_gate1_config_kwargs(config, pop=True))
        super_run = super().run
        return run_with_rl_terminal_receipt("qwen38", lambda: super_run(config))


@ray.remote
class Qwen4_35BVeOmniInvariantTaskRunner(_UPSTREAM_TASK_RUNNER_CLASS):
    """Install Qwen4-35B-A3B VeOmni invariant hooks in the VeRL V1 TaskRunner actor."""

    def run(self, config):
        from invariant_kernel.integrations.veomni.qwen3_8 import (
            apply_qwen4_veomni_verl_patches,
        )
        from invariant_kernel.kernels.qwen38.spec import QWEN4_35B_A3B_SPEC

        _require_verl_v1_config(config)
        check_rollout_sampling(config.actor_rollout_ref.rollout, "Qwen4-35B-A3B")
        ext_lib = _resolve_model_external_lib(config)
        apply_qwen4_veomni_verl_patches(
            spec=QWEN4_35B_A3B_SPEC,
            fp8_w8a8=(ext_lib == "invariant_kernel.integrations.veomni.verl_qwen4_35b_fp8"),
        )
        install_rl_gate1_capture("qwen4_35b", **extract_gate1_config_kwargs(config, pop=True))
        super_run = super().run
        return run_with_rl_terminal_receipt("qwen4_35b", lambda: super_run(config))


@ray.remote
class Glm5VeOmniInvariantTaskRunner(_UPSTREAM_TASK_RUNNER_CLASS):
    """Install GLM-5.3 VeOmni invariant hooks in the VeRL V1 TaskRunner actor."""

    def run(self, config):
        from omegaconf import open_dict

        from invariant_kernel.integrations.veomni.glm5 import (
            apply_glm5_veomni_verl_patches,
        )

        _require_verl_v1_config(config)
        check_rollout_sampling(config.actor_rollout_ref.rollout, "GLM-5.3")
        rollout_cfg = config.actor_rollout_ref.rollout
        rollout_tp = int(getattr(rollout_cfg, "tensor_model_parallel_size", 1) or 1)
        rollout_ep = int(getattr(rollout_cfg, "expert_parallel_size", 1) or 1)
        if rollout_tp > 1 or rollout_ep > 1:
            if rollout_ep != rollout_tp:
                raise RuntimeError(
                    "GLM-5.3 0-ULP RL with rollout tensor_model_parallel_size > 1 or "
                    "expert_parallel_size > 1 requires matching "
                    "rollout.expert_parallel_size == rollout.tensor_model_parallel_size "
                    f"(got tp={rollout_tp}, ep={rollout_ep}) so routed experts replay the exact "
                    "canonical binary-tree reduction."
                )
            with open_dict(config.actor_rollout_ref.model):
                if config.actor_rollout_ref.model.get("override_config") is None:
                    config.actor_rollout_ref.model.override_config = {}
                config.actor_rollout_ref.model.override_config["_glm5_rollout_tp_tree_leaves"] = rollout_tp
                config.actor_rollout_ref.model.override_config["_glm5_rollout_ep_tree_leaves"] = rollout_ep
        ext_lib = _resolve_model_external_lib(config)
        use_fp8 = ext_lib == "invariant_kernel.integrations.veomni.verl_glm5_fp8"
        apply_glm5_veomni_verl_patches(fp8_w8a8=use_fp8)
        install_rl_gate1_capture("glm5", **extract_gate1_config_kwargs(config, pop=True))
        super_run = super().run
        return run_with_rl_terminal_receipt("glm5", lambda: super_run(config))


@ray.remote
class Inkling2VeOmniInvariantTaskRunner(_UPSTREAM_TASK_RUNNER_CLASS):
    """Install Inkling-2 VeOmni invariant hooks in the VeRL V1 TaskRunner actor."""

    def run(self, config):
        from omegaconf import open_dict

        from invariant_kernel.integrations.veomni.inkling2 import (
            apply_inkling2_veomni_verl_patches,
        )

        _require_verl_v1_config(config)
        check_rollout_sampling(config.actor_rollout_ref.rollout, "Inkling-2")
        rollout_cfg = config.actor_rollout_ref.rollout
        rollout_tp = int(getattr(rollout_cfg, "tensor_model_parallel_size", 1) or 1)
        rollout_ep = int(getattr(rollout_cfg, "expert_parallel_size", 1) or 1)
        if rollout_tp > 1 or rollout_ep > 1:
            if rollout_ep != rollout_tp:
                raise RuntimeError(
                    "Inkling-2 0-ULP RL with rollout tensor_model_parallel_size > 1 or "
                    "expert_parallel_size > 1 requires matching "
                    "rollout.expert_parallel_size == rollout.tensor_model_parallel_size "
                    f"(got tp={rollout_tp}, ep={rollout_ep}) so routed experts replay the exact "
                    "canonical binary-tree reduction."
                )
            with open_dict(config.actor_rollout_ref.model):
                if config.actor_rollout_ref.model.get("override_config") is None:
                    config.actor_rollout_ref.model.override_config = {}
                config.actor_rollout_ref.model.override_config["_inkling2_rollout_tp_tree_leaves"] = rollout_tp
                config.actor_rollout_ref.model.override_config["_inkling2_rollout_ep_tree_leaves"] = rollout_ep
        ext_lib = _resolve_model_external_lib(config)
        use_fp8 = ext_lib == "invariant_kernel.integrations.veomni.verl_inkling2_fp8"
        apply_inkling2_veomni_verl_patches(fp8_w8a8=use_fp8)
        install_rl_gate1_capture("inkling2", **extract_gate1_config_kwargs(config, pop=True))
        super_run = super().run
        return run_with_rl_terminal_receipt("inkling2", lambda: super_run(config))


@ray.remote
class DeepseekV41VeOmniInvariantTaskRunner(_UPSTREAM_TASK_RUNNER_CLASS):
    """Install DeepSeek-V4.1 VeOmni invariant hooks in the VeRL V1 TaskRunner actor."""

    def run(self, config):
        from invariant_kernel.integrations.veomni.deepseek_v41 import (
            apply_deepseek_v41_veomni_verl_patches,
        )
        from invariant_kernel.integrations.verl.deepseek_v41 import (
            validate_and_propagate_deepseek_v41_rollout_config,
        )
        from invariant_kernel.integrations.verl.vllm_compat import (
            install_verl_vllm_deepseek_v41_compatibility,
        )

        _require_verl_v1_config(config)
        check_rollout_sampling(config.actor_rollout_ref.rollout, "DeepSeek-V4.1")
        validate_and_propagate_deepseek_v41_rollout_config(config)
        ext_lib = _resolve_model_external_lib(config)
        use_fp8 = ext_lib == "invariant_kernel.integrations.veomni.verl_deepseek_v41_fp8"
        install_verl_vllm_deepseek_v41_compatibility(fp8_w8a8=use_fp8)
        apply_deepseek_v41_veomni_verl_patches(fp8_w8a8=use_fp8)
        install_rl_gate1_capture("deepseek_v41", **extract_gate1_config_kwargs(config, pop=True))
        super_run = super().run
        return run_with_rl_terminal_receipt("deepseek_v41", lambda: super_run(config))


def _run_upstream_v1_main(task_runner_class: Any) -> None:
    prev_runner = upstream_main_ppo.TaskRunnerV1
    prev_run_ppo = upstream_main_ppo.run_ppo

    def _v1_only_run_ppo(config, task_runner_class=task_runner_class):
        _require_verl_v1_config(config)
        return prev_run_ppo(config, task_runner_class=task_runner_class)

    upstream_main_ppo.TaskRunnerV1 = task_runner_class
    upstream_main_ppo.run_ppo = _v1_only_run_ppo
    try:
        upstream_main_ppo.main()
    finally:
        upstream_main_ppo.TaskRunnerV1 = prev_runner
        upstream_main_ppo.run_ppo = prev_run_ppo


def main() -> None:
    apply_qwen35_veomni_verl_patches()
    install_rl_gate1_capture("qwen35")
    _run_upstream_v1_main(Qwen35VeOmniInvariantTaskRunner)


def default_main() -> None:
    from invariant_kernel.integrations.veomni.inkling2_modeling import (
        register_inkling2_veomni_modeling,
    )

    install_veomni_verl_compat()
    install_qwen4_moe_veomni_verl_bridges()
    register_inkling2_veomni_modeling()
    _try_register_deepseek_v41_veomni_modeling()
    patch_verl_padding_without_flash_attn()
    _run_upstream_v1_main(VeOmniDefaultTaskRunner)


__all__ = [
    "DeepseekV41VeOmniInvariantTaskRunner",
    "Glm5VeOmniInvariantTaskRunner",
    "Inkling2VeOmniInvariantTaskRunner",
    "Qwen35VeOmniInvariantTaskRunner",
    "Qwen38VeOmniInvariantTaskRunner",
    "Qwen4_35BVeOmniInvariantTaskRunner",
    "VeOmniDefaultTaskRunner",
    "default_main",
    "main",
]


if __name__ == "__main__":
    main()
