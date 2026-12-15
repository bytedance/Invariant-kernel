# Copyright (c) 2026 ByteDance Ltd. and/or its affiliates
# SPDX-License-Identifier: MIT

"""CPU contract tests for VeRL 0.9.1 V1 TaskRunner, Gate 1 binding, and Ray env coercion."""

from __future__ import annotations

import copy
import importlib.util
import json
from pathlib import Path
import sys
from types import ModuleType, SimpleNamespace

import pytest
import torch

from invariant_kernel.integrations.verl.gate1 import install_rl_gate1_capture
from entry.rl.main import ComposedRecipe, _dispatch_to_verl, compose_recipe


REPO_ROOT = Path(__file__).resolve().parents[2]


def test_veomni_main_ppo_uses_verl_v1_task_runner_with_zero_v0_references() -> None:
    source = (
        REPO_ROOT / "src" / "invariant_kernel" / "integrations" / "veomni" / "main_ppo.py"
    ).read_text(encoding="utf-8")
    assert "main_ppo_v0" not in source

    if importlib.util.find_spec("verl") is None or importlib.util.find_spec("ray") is None:
        return

    from verl.trainer import main_ppo as upstream_main_ppo
    from invariant_kernel.integrations.veomni import main_ppo as veomni_main_ppo

    v1_base = veomni_main_ppo._unwrap_ray_actor_class(upstream_main_ppo.TaskRunnerV1)
    inv_cls = veomni_main_ppo._unwrap_ray_actor_class(veomni_main_ppo.Qwen35VeOmniInvariantTaskRunner)
    def_cls = veomni_main_ppo._unwrap_ray_actor_class(veomni_main_ppo.VeOmniDefaultTaskRunner)

    assert v1_base.__name__ == "TaskRunnerV1"
    assert issubclass(inv_cls, v1_base)
    assert issubclass(def_cls, v1_base)
    assert hasattr(inv_cls, "init_agent_loop_manager")
    assert hasattr(def_cls, "init_agent_loop_manager")


def test_veomni_v1_task_runners_install_hooks_and_reject_v0_config(monkeypatch) -> None:
    if importlib.util.find_spec("verl") is None or importlib.util.find_spec("ray") is None:
        return

    from verl.trainer import main_ppo as upstream_main_ppo
    from invariant_kernel.integrations.veomni import main_ppo as veomni_main_ppo

    v1_base = veomni_main_ppo._unwrap_ray_actor_class(upstream_main_ppo.TaskRunnerV1)
    inv_cls = veomni_main_ppo._unwrap_ray_actor_class(veomni_main_ppo.Qwen35VeOmniInvariantTaskRunner)
    def_cls = veomni_main_ppo._unwrap_ray_actor_class(veomni_main_ppo.VeOmniDefaultTaskRunner)

    calls: list[str] = []
    monkeypatch.setattr(v1_base, "run", lambda self, cfg: calls.append(f"v1_run:{cfg.trainer.use_v1}") or "ok")
    monkeypatch.setattr(veomni_main_ppo, "check_rollout_sampling", lambda rollout, name: calls.append(f"sampling:{name}"))
    monkeypatch.setattr(
        veomni_main_ppo,
        "apply_qwen35_veomni_verl_patches",
        lambda *, fp8_w8a8=False: calls.append("q35_patches" if not fp8_w8a8 else "q35_patches_fp8"),
    )
    monkeypatch.setattr(veomni_main_ppo, "install_rl_gate1_capture", lambda slug: calls.append(f"gate1:{slug}"))
    monkeypatch.setattr(veomni_main_ppo, "install_veomni_verl_compat", lambda: calls.append("compat"))
    monkeypatch.setattr(veomni_main_ppo, "patch_verl_padding_without_flash_attn", lambda: calls.append("padding"))

    v1_cfg = SimpleNamespace(
        trainer=SimpleNamespace(use_v1=True),
        actor_rollout_ref=SimpleNamespace(rollout=SimpleNamespace()),
    )
    v0_cfg = SimpleNamespace(
        trainer=SimpleNamespace(use_v1=False),
        actor_rollout_ref=SimpleNamespace(rollout=SimpleNamespace()),
    )

    assert inv_cls().run(v1_cfg) == "ok"
    assert calls == ["sampling:Qwen3.5", "q35_patches", "gate1:qwen35", "v1_run:True"]

    calls.clear()
    assert def_cls().run(v1_cfg) == "ok"
    assert calls == ["compat", "padding", "v1_run:True"]

    with pytest.raises(RuntimeError, match="trainer.use_v1=true"):
        inv_cls().run(v0_cfg)
    with pytest.raises(RuntimeError, match="trainer.use_v1=true"):
        def_cls().run(v0_cfg)


def test_veomni_main_and_default_main_wire_task_runner_v1_and_restore(monkeypatch) -> None:
    if importlib.util.find_spec("verl") is None or importlib.util.find_spec("ray") is None:
        return

    from verl.trainer import main_ppo as upstream_main_ppo
    from invariant_kernel.integrations.veomni import main_ppo as veomni_main_ppo

    orig_runner = upstream_main_ppo.TaskRunnerV1
    seen: list[tuple[object, object]] = []

    monkeypatch.setattr(veomni_main_ppo, "apply_qwen35_veomni_verl_patches", lambda *, fp8_w8a8=False: None)
    monkeypatch.setattr(veomni_main_ppo, "install_rl_gate1_capture", lambda slug: None)
    monkeypatch.setattr(veomni_main_ppo, "install_veomni_verl_compat", lambda: None)
    monkeypatch.setattr(veomni_main_ppo, "patch_verl_padding_without_flash_attn", lambda: None)

    def _fake_run_ppo(cfg, task_runner_class):
        seen.append((cfg.trainer.use_v1, task_runner_class))

    monkeypatch.setattr(upstream_main_ppo, "run_ppo", _fake_run_ppo)

    def _fake_hydra_main() -> None:
        cfg = SimpleNamespace(trainer=SimpleNamespace(use_v1=True))
        upstream_main_ppo.run_ppo(cfg, task_runner_class=upstream_main_ppo.TaskRunnerV1)

    monkeypatch.setattr(upstream_main_ppo, "main", _fake_hydra_main)

    veomni_main_ppo.main()
    veomni_main_ppo.default_main()

    assert seen == [
        (True, veomni_main_ppo.Qwen35VeOmniInvariantTaskRunner),
        (True, veomni_main_ppo.VeOmniDefaultTaskRunner),
    ]
    assert upstream_main_ppo.TaskRunnerV1 is orig_runner
    assert upstream_main_ppo.run_ppo is _fake_run_ppo

    def _fake_v0_hydra_main() -> None:
        cfg = SimpleNamespace(trainer=SimpleNamespace(use_v1=False))
        upstream_main_ppo.run_ppo(cfg, task_runner_class=object)

    monkeypatch.setattr(upstream_main_ppo, "main", _fake_v0_hydra_main)
    with pytest.raises(RuntimeError, match="trainer.use_v1=true"):
        veomni_main_ppo.main()
    assert upstream_main_ppo.TaskRunnerV1 is orig_runner
    assert upstream_main_ppo.run_ppo is _fake_run_ppo


@pytest.mark.parametrize(
    "v1_module_name",
    [
        "verl.trainer.ppo.v1.trainer_base",
        "verl.trainer.v1.trainer_base",
    ],
)
def test_gate1_capture_also_patches_loaded_verl_v1_trainer_base(
    monkeypatch, tmp_path: Path, v1_module_name: str
) -> None:
    """VeRL V1 imports calculate_debug_metrics by value; Gate 1 must rebind it too."""
    stub_metrics = ModuleType("verl.utils.debug.metrics")
    orig_fn = lambda data: {"training/rollout_probs_diff_max": 0.0}
    stub_metrics.calculate_debug_metrics = orig_fn

    stub_v1_base = ModuleType(v1_module_name)
    stub_v1_base.calculate_debug_metrics = orig_fn

    for name in (
        "verl",
        "verl.utils",
        "verl.utils.debug",
        "verl.trainer",
        "verl.trainer.ppo",
        "verl.trainer.ppo.v1",
        "verl.trainer.v1",
    ):
        monkeypatch.setitem(sys.modules, name, ModuleType(name))
    sys.modules["verl.utils"].debug = sys.modules["verl.utils.debug"]
    sys.modules["verl.utils.debug"].metrics = stub_metrics
    monkeypatch.setitem(sys.modules, "verl.utils.debug.metrics", stub_metrics)
    monkeypatch.setitem(sys.modules, v1_module_name, stub_v1_base)

    output = tmp_path / "v1-gate1.json"

    install_rl_gate1_capture("qwen35", artifact_path=output)
    assert stub_v1_base.calculate_debug_metrics is stub_metrics.calculate_debug_metrics

    # Re-calling after a stale rebind must still re-sync the V1 module binding.
    stub_v1_base.calculate_debug_metrics = orig_fn
    install_rl_gate1_capture("qwen35")
    assert stub_v1_base.calculate_debug_metrics is stub_metrics.calculate_debug_metrics

    rollout = torch.tensor([[-0.5, -1.25, -2.0]])
    data = SimpleNamespace(
        batch={
            "rollout_log_probs": rollout,
            "old_log_probs": rollout.clone(),
            "responses": torch.tensor([[11, 12, 13]], dtype=torch.long),
            "response_mask": torch.tensor([[1, 1, 1]], dtype=torch.long),
        },
        meta_info={},
    )
    metrics = stub_v1_base.calculate_debug_metrics(data)
    assert metrics == {"training/rollout_probs_diff_max": 0.0}
    artifact = json.loads(output.read_text(encoding="utf-8"))
    assert artifact["gate1_passed"] is True
    assert artifact["model"] == "qwen35"
    assert artifact["valid_token_count"] == 3


@pytest.mark.parametrize("arm", ["invariant_veomni", "native_veomni"])
def test_dispatch_to_verl_passes_v1_task_runner_and_coerces_ray_env_vars(
    monkeypatch, arm: str
) -> None:
    if (
        importlib.util.find_spec("verl") is None
        or importlib.util.find_spec("ray") is None
        or importlib.util.find_spec("omegaconf") is None
    ):
        return

    from omegaconf import OmegaConf
    import ray
    from ray.runtime_env import RuntimeEnv
    from verl.trainer import main_ppo as upstream_main_ppo
    from invariant_kernel.integrations.veomni import main_ppo as veomni_main_ppo
    from invariant_kernel.integrations.veomni import compat as veomni_compat
    from invariant_kernel.integrations.veomni import qwen3_5 as veomni_q35
    from invariant_kernel.integrations.verl import gate1 as verl_gate1
    from invariant_kernel.integrations.verl import _common as verl_common

    composed = compose_recipe(
        "qwen35_geo3k",
        arm=arm,
        set_overrides=["ray_kwargs.ray_init.runtime_env.env_vars.NCCL_IB_DISABLE=1"],
    )
    # Also simulate a programmatically constructed config containing raw non-str values.
    mutated_cfg = copy.deepcopy(composed.config)
    mutated_cfg["ray_kwargs"]["ray_init"]["runtime_env"]["env_vars"]["INT_ENV"] = 7
    mutated_cfg["ray_kwargs"]["ray_init"]["runtime_env"]["env_vars"]["BOOL_ENV"] = False
    mutated = ComposedRecipe(
        recipe_path=composed.recipe_path,
        arm=composed.arm,
        layers=composed.layers,
        config=mutated_cfg,
        resolved_yaml=composed.resolved_yaml,
        resolved_sha256=composed.resolved_sha256,
        overrides=composed.overrides,
    )

    captured: dict[str, object] = {}
    monkeypatch.setattr(ray, "is_initialized", lambda: False)
    monkeypatch.setattr(veomni_q35, "apply_qwen35_veomni_verl_patches", lambda: None)
    monkeypatch.setattr(verl_gate1, "install_rl_gate1_capture", lambda slug: None)
    monkeypatch.setattr(veomni_compat, "install_veomni_verl_compat", lambda: None)
    monkeypatch.setattr(verl_common, "patch_verl_padding_without_flash_attn", lambda: None)
    monkeypatch.setattr(
        upstream_main_ppo,
        "run_ppo",
        lambda merged, task_runner_class: captured.update(
            {"config": merged, "task_runner_class": task_runner_class}
        ),
    )

    _dispatch_to_verl(mutated)

    expected_runner = (
        veomni_main_ppo.Qwen35VeOmniInvariantTaskRunner
        if arm == "invariant_veomni"
        else veomni_main_ppo.VeOmniDefaultTaskRunner
    )
    assert captured["task_runner_class"] is expected_runner

    merged = captured["config"]
    assert merged.trainer.use_v1 is True
    assert merged.trainer.v1.trainer_mode == "sync"
    assert merged.transfer_queue.enable is True

    env_vars = OmegaConf.to_container(merged.ray_kwargs.ray_init.runtime_env.env_vars, resolve=True)
    assert env_vars["NCCL_IB_DISABLE"] == "1"
    assert env_vars["INT_ENV"] == "7"
    assert env_vars["BOOL_ENV"] == "false"
    assert all(isinstance(k, str) and isinstance(v, str) for k, v in env_vars.items())
    # Confirm Ray's RuntimeEnv accepts the coerced dict without TypeError.
    assert RuntimeEnv(env_vars=env_vars).env_vars()["INT_ENV"] == "7"

    # Disabling trainer.use_v1 must fail closed rather than falling back to V0.
    v0_composed = compose_recipe("qwen35_geo3k", arm=arm, set_overrides=["trainer.use_v1=false"])
    with pytest.raises(RuntimeError, match="trainer.use_v1=true"):
        _dispatch_to_verl(v0_composed)


def test_unwrap_ray_actor_class_handles_raw_and_modified_classes() -> None:
    from invariant_kernel.integrations.verl._common import unwrap_ray_actor_class

    class Plain:
        pass

    class ModifiedSub(Plain):
        pass

    assert unwrap_ray_actor_class(Plain) is Plain
    assert unwrap_ray_actor_class(Plain, modified=True) is Plain

    actor_only = SimpleNamespace(__ray_actor_class__=Plain)
    assert unwrap_ray_actor_class(actor_only) is Plain
    assert unwrap_ray_actor_class(actor_only, modified=True) is Plain

    meta_only = SimpleNamespace(__ray_metadata__=SimpleNamespace(modified_class=ModifiedSub))
    assert unwrap_ray_actor_class(meta_only) is Plain
    assert unwrap_ray_actor_class(meta_only, modified=True) is ModifiedSub

    both = SimpleNamespace(
        __ray_actor_class__=Plain,
        __ray_metadata__=SimpleNamespace(modified_class=ModifiedSub),
    )
    assert unwrap_ray_actor_class(both) is Plain
    assert unwrap_ray_actor_class(both, modified=True) is ModifiedSub
