# Copyright (c) 2026 ByteDance Ltd. and/or its affiliates
# SPDX-License-Identifier: MIT

"""CPU contract tests for ``configs/rl/``, ``entry/rl/``, and ``entry/rl/datasets/``."""

from __future__ import annotations

import importlib.util
import json
import os
from pathlib import Path
import subprocess
import sys
from types import SimpleNamespace

import pytest
import yaml

from entry.rl.datasets import geo3k, mmr1
from entry.rl.main import CONFIGS_RL_ROOT, compose_recipe, deep_merge, main as rl_cli_main, sha256_file
from entry.rl.validate import (
    KNOWN_ARMS,
    REPO_ROOT,
    diff_configs,
    is_allowed_veomni_arm_diff_key,
    validate_arm_isolation,
    validate_rl_config,
    validate_verl_schema,
)

ALL_RECIPES: tuple[str, ...] = tuple(
    sorted(p.stem for p in (CONFIGS_RL_ROOT / "recipes").glob("*.yaml"))
)
ALL_DATASETS: tuple[str, ...] = tuple(
    sorted(p.stem for p in (CONFIGS_RL_ROOT / "datasets").glob("*.yaml"))
)


def _run_cli(*args: str) -> subprocess.CompletedProcess[str]:
    env = os.environ.copy()
    env["CUDA_VISIBLE_DEVICES"] = ""
    env["PYTHONDONTWRITEBYTECODE"] = "1"
    env["PYTHONPATH"] = str(REPO_ROOT) + (
        os.pathsep + env["PYTHONPATH"] if env.get("PYTHONPATH") else ""
    )
    return subprocess.run(
        [sys.executable, "-m", "entry.rl.main", *args],
        cwd=str(REPO_ROOT),
        env=env,
        capture_output=True,
        text=True,
        check=False,
    )


def _run_cli_inproc(capsys: pytest.CaptureFixture[str], *args: str) -> SimpleNamespace:
    capsys.readouterr()
    rc = rl_cli_main(list(args))
    captured = capsys.readouterr()
    return SimpleNamespace(returncode=rc, stdout=captured.out, stderr=captured.err)


class TestAllRecipeArmCompositions:
    @pytest.mark.parametrize("recipe", ALL_RECIPES)
    def test_every_recipe_and_arm_composes_and_validates(self, recipe: str) -> None:
        recipe_file = CONFIGS_RL_ROOT / "recipes" / f"{recipe}.yaml"
        assert recipe_file.is_file(), f"Missing recipe file: {recipe_file}"

        for arm in KNOWN_ARMS:
            if arm == "invariant_hf" and (
                recipe.startswith("glm5")
                or recipe.startswith("qwen4_35b")
                or recipe.startswith("inkling2")
                or recipe.startswith("deepseek_v41")
            ):
                continue
            if arm in {"invariant_veomni", "invariant_veomni_fp8"} and recipe.startswith("gemma4"):
                continue
            composed = compose_recipe(recipe_file, arm=arm)
            assert composed.arm == arm
            assert yaml.safe_load(composed.resolved_yaml) == composed.config

            report = validate_rl_config(
                composed.config,
                arm=arm,
                check_paths=False,
                check_reward_exists=True,
                check_verl_schema=False,
            )
            assert report["ok"], f"{recipe} x {arm} validation failed: {report['errors']}"

            # VeRL 0.9.1 V1 sync trainer + valid TransferQueue keys on all arms.
            assert composed.config["trainer"]["use_v1"] is True
            assert composed.config["trainer"]["v1"]["trainer_mode"] == "sync"
            assert composed.config["transfer_queue"] == {"enable": True}
            assert "checkpoint_node_local" not in composed.config["transfer_queue"]
            env_vars = composed.config["ray_kwargs"]["ray_init"]["runtime_env"]["env_vars"]
            assert all(isinstance(k, str) and isinstance(v, str) for k, v in env_vars.items())
            assert env_vars.get("USE_HUB_KERNELS") == "NO"

            # Engine section must match model_engine with zero stale sibling residue.
            actor = composed.config["actor_rollout_ref"]["actor"]
            ref = composed.config["actor_rollout_ref"]["ref"]
            if arm == "invariant_hf":
                assert composed.config["model_engine"] == "dp"
                assert "fsdp_config" in actor and "veomni" not in actor
                assert "fsdp_config" in ref and "veomni" not in ref
            else:
                assert composed.config["model_engine"] == "veomni"
                assert "veomni" in actor and "fsdp_config" not in actor
                assert "veomni" in ref and "fsdp_config" not in ref

    @pytest.mark.parametrize("recipe", ALL_RECIPES)
    def test_verl_native_schema_when_installed(self, recipe: str) -> None:
        if importlib.util.find_spec("verl") is None or importlib.util.find_spec("omegaconf") is None:
            return
        import verl

        tq_schema = yaml.safe_load(
            (Path(verl.__file__).resolve().parent / "trainer" / "config" / "transfer_queue" / "transfer_queue.yaml")
            .read_text(encoding="utf-8")
        )
        for arm in KNOWN_ARMS:
            composed = compose_recipe(recipe, arm=arm)
            assert set(composed.config["transfer_queue"]).issubset(set(tq_schema))
            errors = validate_verl_schema(composed.config)
            assert not errors, f"{recipe} x {arm} failed VeRL 0.9.1 schema validation: {errors}"

    def test_set_ray_env_vars_always_coerced_to_strings(self) -> None:
        composed = compose_recipe(
            "qwen35_geo3k",
            arm="invariant_veomni",
            set_overrides=[
                "ray_kwargs.ray_init.runtime_env.env_vars.NCCL_IB_DISABLE=1",
                "ray_kwargs.ray_init.runtime_env.env_vars.TOKENIZERS_PARALLELISM=false",
                "ray_kwargs.ray_init.runtime_env.env_vars.CUSTOM_FLOAT=0.25",
            ],
        )
        env_vars = composed.config["ray_kwargs"]["ray_init"]["runtime_env"]["env_vars"]
        assert env_vars["NCCL_IB_DISABLE"] == "1"
        assert env_vars["TOKENIZERS_PARALLELISM"] == "false"
        assert env_vars["CUSTOM_FLOAT"] == "0.25"
        assert all(isinstance(v, str) for v in env_vars.values())
        if importlib.util.find_spec("ray") is not None:
            from ray.runtime_env import RuntimeEnv

            runtime_env = RuntimeEnv(env_vars=env_vars)
            assert runtime_env.env_vars()["NCCL_IB_DISABLE"] == "1"

    @pytest.mark.parametrize("dataset", ALL_DATASETS)
    def test_dataset_configs_point_to_data_and_entry_datasets(self, dataset: str) -> None:
        ds_file = CONFIGS_RL_ROOT / "datasets" / f"{dataset}.yaml"
        assert ds_file.is_file(), f"Missing dataset config: {ds_file}"
        doc = yaml.safe_load(ds_file.read_text(encoding="utf-8"))
        assert str(doc["data"]["train_files"]).startswith(f"./data/{dataset}/")
        assert str(doc["data"]["val_files"]).startswith(f"./data/{dataset}/")
        reward = doc["reward"]["custom_reward_function"]
        assert str(reward["path"]).startswith("entry/rl/datasets/")
        assert (REPO_ROOT / reward["path"]).is_file()
        assert reward["name"]


class TestSingleVariableArmIsolation:
    @pytest.mark.parametrize("recipe", ALL_RECIPES)
    def test_native_vs_invariant_veomni_diff_strictly_arm_scoped(self, recipe: str) -> None:
        native = compose_recipe(recipe, arm="native_veomni")
        invariant = compose_recipe(recipe, arm="invariant_veomni")

        isolation = validate_arm_isolation(
            native.config,
            invariant.config,
            arm_a="native_veomni",
            arm_b="invariant_veomni",
        )
        assert isolation["ok"], f"{recipe} arm isolation violations: {isolation['violations']}"
        assert isolation["diff_count"] > 0
        for key in isolation["diff"]:
            assert is_allowed_veomni_arm_diff_key(key), f"Disallowed diff key: {key}"

        # Workload/data/reward/algorithm/trainer/FSDP2 topology must be byte-for-byte identical.
        for identical_section in ("data", "reward", "algorithm", "trainer", "transfer_queue"):
            assert native.config[identical_section] == invariant.config[identical_section], (
                f"{recipe}: section {identical_section!r} drifted between native_veomni and invariant_veomni"
            )

        # Native arm may only load zero-arithmetic compat bridge; zero invariant plugins/hooks.
        native_env = native.config["ray_kwargs"]["ray_init"]["runtime_env"]["env_vars"]
        inv_env = invariant.config["ray_kwargs"]["ray_init"]["runtime_env"]["env_vars"]
        assert native.config["actor_rollout_ref"]["model"]["external_lib"] == (
            "invariant_kernel.integrations.veomni.verl_default"
        )
        assert native_env["VLLM_BATCH_INVARIANT"] == "0"
        assert native_env["VLLM_PLUGINS"] == ""

        if recipe.startswith("qwen38"):
            expected_invariant_external_lib = "invariant_kernel.integrations.veomni.verl_qwen3_8"
        elif recipe.startswith("qwen4_35b"):
            expected_invariant_external_lib = "invariant_kernel.integrations.veomni.verl_qwen4_35b"
        elif recipe.startswith("glm5"):
            expected_invariant_external_lib = "invariant_kernel.integrations.veomni.verl_glm5"
        elif recipe.startswith("inkling2"):
            expected_invariant_external_lib = "invariant_kernel.integrations.veomni.verl_inkling2"
        elif recipe.startswith("deepseek_v41"):
            expected_invariant_external_lib = "invariant_kernel.integrations.veomni.verl_deepseek_v41"
        else:
            expected_invariant_external_lib = "invariant_kernel.integrations.veomni.verl_qwen3_5"
        assert invariant.config["actor_rollout_ref"]["model"]["external_lib"] == (
            expected_invariant_external_lib
        )
        assert inv_env["VLLM_BATCH_INVARIANT"] == "1"
        assert "invariant_kernel" in inv_env["VLLM_PLUGINS"]

        if recipe.startswith("qwen38"):
            for arm_cfg in (native.config, invariant.config):
                rollout = arm_cfg["actor_rollout_ref"]["rollout"]
                vllm_ek = (rollout.get("engine_kwargs") or {}).get("vllm") or {}
                assert rollout["enable_chunked_prefill"] is True
                assert "scheduler_cls" not in vllm_ek

    @pytest.mark.parametrize("recipe", ALL_RECIPES)
    def test_invariant_hf_vs_invariant_veomni_preserves_workload(self, recipe: str) -> None:
        if (
            recipe.startswith("glm5")
            or recipe.startswith("qwen4_35b")
            or recipe.startswith("inkling2")
            or recipe.startswith("deepseek_v41")
        ):
            return
        hf_arm = compose_recipe(recipe, arm="invariant_hf")
        veomni_arm = compose_recipe(recipe, arm="invariant_veomni")

        isolation = validate_arm_isolation(
            hf_arm.config,
            veomni_arm.config,
            arm_a="invariant_hf",
            arm_b="invariant_veomni",
        )
        assert isolation["ok"], f"{recipe} cross-engine workload drift: {isolation['violations']}"
        assert hf_arm.config["actor_rollout_ref"]["model"]["use_remove_padding"] is False
        assert veomni_arm.config["actor_rollout_ref"]["model"]["use_remove_padding"] is True

    def test_no_duplicate_rollout_keys_or_dynamic_bsz_conflicts(self) -> None:
        """Forbid rollout.* vs engine_kwargs.vllm.* shadowing & dynamic-bsz micro_bsz conflicts."""
        assert ALL_RECIPES and ALL_DATASETS

        def _assert_clean(label: str, cfg: dict) -> None:
            actor_ref = cfg.get("actor_rollout_ref", {})
            actor = actor_ref.get("actor", {})
            ref = actor_ref.get("ref", {})
            rollout = actor_ref.get("rollout", {})
            vllm_kwargs = (rollout.get("engine_kwargs") or {}).get("vllm") or {}

            overlap = sorted(set(rollout.keys()) & set(vllm_kwargs.keys()))
            assert not overlap, (
                f"{label}: rollout.* keys shadowed by rollout.engine_kwargs.vllm.*: {overlap}"
            )
            comp = vllm_kwargs.get("compilation_config") or {}
            if comp.get("cudagraph_capture_sizes") is not None:
                assert rollout.get("cudagraph_capture_sizes") is None, (
                    f"{label}: rollout.cudagraph_capture_sizes duplicates engine_kwargs.vllm.compilation_config"
                )

            if actor.get("use_dynamic_bsz") is True:
                assert actor.get("ppo_micro_batch_size_per_gpu") is None, (
                    f"{label}: actor.ppo_micro_batch_size_per_gpu must be null when use_dynamic_bsz=true"
                )
            if ref.get("log_prob_use_dynamic_bsz") is True:
                assert ref.get("log_prob_micro_batch_size_per_gpu") is None, (
                    f"{label}: ref.log_prob_micro_batch_size_per_gpu must be null when log_prob_use_dynamic_bsz=true"
                )
            if rollout.get("log_prob_use_dynamic_bsz") is True:
                assert rollout.get("log_prob_micro_batch_size_per_gpu") is None, (
                    f"{label}: rollout.log_prob_micro_batch_size_per_gpu must be null when log_prob_use_dynamic_bsz=true"
                )

        for recipe in ALL_RECIPES:
            for arm in KNOWN_ARMS:
                _assert_clean(f"{recipe}:{arm}", compose_recipe(recipe, arm=arm).config)

        # Also validate standalone datasets (including datasets not yet wired into a recipe).
        base_doc = yaml.safe_load((CONFIGS_RL_ROOT / "base.yaml").read_text(encoding="utf-8"))
        for dataset in ALL_DATASETS:
            ds_doc = yaml.safe_load(
                (CONFIGS_RL_ROOT / "datasets" / f"{dataset}.yaml").read_text(encoding="utf-8")
            )
            _assert_clean(f"base+{dataset}", deep_merge(base_doc, ds_doc))

    @pytest.mark.parametrize("recipe", ALL_RECIPES)
    def test_fair_ab_perf_flags_offload_and_seeds_contract(self, recipe: str) -> None:
        """Enforce fair A/B perf flags, offload symmetry, seeds, and chunked-prefill cudagraph bounds."""
        assert not is_allowed_veomni_arm_diff_key(
            "actor_rollout_ref.rollout.engine_kwargs.vllm.compilation_config.cudagraph_mode"
        )
        assert not is_allowed_veomni_arm_diff_key(
            "actor_rollout_ref.rollout.engine_kwargs.vllm.compilation_config.cudagraph_capture_sizes"
        )

        native = compose_recipe(recipe, arm="native_veomni").config
        inv = compose_recipe(recipe, arm="invariant_veomni").config

        # Deterministic data ordering & matched seeds across arms.
        assert native["data"]["shuffle"] is False and inv["data"]["shuffle"] is False
        assert native["data"]["seed"] is not None
        assert native["data"]["seed"] == inv["data"]["seed"]

        for arm_name, cfg in (("native_veomni", native), ("invariant_veomni", inv)):
            ar = cfg["actor_rollout_ref"]
            actor_v = ar["actor"]["veomni"]
            ref_v = ar["ref"]["veomni"]
            assert ar["model"]["use_remove_padding"] is True, f"{recipe}:{arm_name} model.use_remove_padding"
            assert ar["actor"]["use_remove_padding"] is True, f"{recipe}:{arm_name} actor.use_remove_padding"
            assert actor_v["use_remove_padding"] is True, f"{recipe}:{arm_name} actor.veomni.use_remove_padding"
            assert ar["ref"]["use_remove_padding"] is True, f"{recipe}:{arm_name} ref.use_remove_padding"
            assert ref_v["use_remove_padding"] is True, f"{recipe}:{arm_name} ref.veomni.use_remove_padding"
            assert actor_v["forward_prefetch"] is True, f"{recipe}:{arm_name} actor.veomni.forward_prefetch"
            assert ref_v["forward_prefetch"] is True, f"{recipe}:{arm_name} ref.veomni.forward_prefetch"
            if actor_v.get("enable_fsdp_offload") is True:
                # Native FSDP2 CPUOffloadPolicy (e.g. 744B GLM-5.3) replaces manual VeRL
                # param/optimizer offload so weights/grads/states stay sharded on CPU.
                assert actor_v["param_offload"] is False, (
                    f"{recipe}:{arm_name} actor.veomni.param_offload must be false when enable_fsdp_offload=true"
                )
                assert actor_v["optimizer_offload"] is False, (
                    f"{recipe}:{arm_name} actor.veomni.optimizer_offload must be false when enable_fsdp_offload=true"
                )
                assert ref_v.get("enable_fsdp_offload") is True and ref_v["param_offload"] is False, (
                    f"{recipe}:{arm_name} ref.veomni must match enable_fsdp_offload=true / param_offload=false"
                )
            else:
                assert actor_v["param_offload"] is True, f"{recipe}:{arm_name} actor.veomni.param_offload"
                assert actor_v["optimizer_offload"] is True, f"{recipe}:{arm_name} actor.veomni.optimizer_offload"
                assert ref_v["param_offload"] is True, f"{recipe}:{arm_name} ref.veomni.param_offload"
            assert actor_v["seed"] is not None and ref_v["seed"] is not None

        assert native["actor_rollout_ref"]["actor"]["veomni"]["seed"] == (
            inv["actor_rollout_ref"]["actor"]["veomni"]["seed"]
        )
        assert native["actor_rollout_ref"]["ref"]["veomni"]["seed"] == (
            inv["actor_rollout_ref"]["ref"]["veomni"]["seed"]
        )
        assert native["actor_rollout_ref"]["actor"]["veomni"].get("enable_fsdp_offload") == (
            inv["actor_rollout_ref"]["actor"]["veomni"].get("enable_fsdp_offload")
        )
        assert native["actor_rollout_ref"]["actor"]["veomni"]["param_offload"] == (
            inv["actor_rollout_ref"]["actor"]["veomni"]["param_offload"]
        )
        assert native["actor_rollout_ref"]["actor"]["veomni"]["optimizer_offload"] == (
            inv["actor_rollout_ref"]["actor"]["veomni"]["optimizer_offload"]
        )

        # Compilation cudagraph mode & capture sizes must align; chunked prefill requires >= 2048.
        native_comp = (
            (native["actor_rollout_ref"]["rollout"].get("engine_kwargs") or {})
            .get("vllm", {})
            .get("compilation_config")
            or {}
        )
        inv_comp = (
            (inv["actor_rollout_ref"]["rollout"].get("engine_kwargs") or {})
            .get("vllm", {})
            .get("compilation_config")
            or {}
        )
        assert native_comp.get("cudagraph_mode") == inv_comp.get("cudagraph_mode")
        assert native_comp.get("cudagraph_capture_sizes") == inv_comp.get("cudagraph_capture_sizes")

        rollout = native["actor_rollout_ref"]["rollout"]
        if rollout.get("enable_chunked_prefill") is True and native_comp.get("cudagraph_capture_sizes"):
            assert native_comp.get("cudagraph_mode") == "FULL_AND_PIECEWISE", (
                f"{recipe}: chunked prefill requires cudagraph_mode='FULL_AND_PIECEWISE'"
            )
            min_cap = max(2048, int(rollout.get("max_num_seqs") or 0))
            assert max(native_comp["cudagraph_capture_sizes"]) >= min_cap, (
                f"{recipe}: max(cudagraph_capture_sizes) must be >= {min_cap}"
            )


class TestCliAndReceipts:
    def test_cli_compose_dry_run_native_vs_invariant_qwen35_geo3k(
        self, capsys: pytest.CaptureFixture[str]
    ) -> None:
        # Real CLI subprocess smoke test (`python -m entry.rl.main`).
        res_native = _run_cli(
            "compose",
            "--recipe",
            "configs/rl/recipes/qwen35_geo3k.yaml",
            "--arm",
            "native_veomni",
            "--dry-run",
        )
        assert res_native.returncode == 0, res_native.stderr
        assert "RL_COMPOSE_RECEIPT" in res_native.stderr

        res_inv = _run_cli_inproc(
            capsys,
            "compose",
            "--recipe",
            "configs/rl/recipes/qwen35_geo3k.yaml",
            "--arm",
            "invariant_veomni",
            "--dry-run",
        )
        assert res_inv.returncode == 0, res_inv.stderr
        assert "RL_COMPOSE_RECEIPT" in res_inv.stderr

        cfg_native = yaml.safe_load(res_native.stdout)
        cfg_inv = yaml.safe_load(res_inv.stdout)
        isolation = validate_arm_isolation(
            cfg_native,
            cfg_inv,
            arm_a="native_veomni",
            arm_b="invariant_veomni",
        )
        assert isolation["ok"], isolation["violations"]
        assert "actor_rollout_ref.rollout.engine_kwargs.vllm.block_size" in diff_configs(cfg_native, cfg_inv)

    def test_cli_compose_materializes_resolved_yaml_and_receipt(
        self, tmp_path: Path, capsys: pytest.CaptureFixture[str]
    ) -> None:
        out_dir = tmp_path / "run_q35"
        model_dir = tmp_path / "model"
        data_dir = tmp_path / "geo3k"
        res = _run_cli_inproc(
            capsys,
            "compose",
            "--recipe",
            "configs/rl/recipes/qwen35_geo3k.yaml",
            "--arm",
            "invariant_veomni",
            "--model-path",
            str(model_dir),
            "--data-dir",
            str(data_dir),
            "--output-dir",
            str(out_dir),
            "--experiment-name",
            "q35_geo3k_unit_test",
            "--set",
            "trainer.total_training_steps=2",
        )
        assert res.returncode == 0, res.stderr
        payload = json.loads(res.stdout)
        resolved_path = Path(payload["resolved_yaml"])
        receipt_path = Path(payload["receipt"])
        assert resolved_path.is_file()
        assert receipt_path.is_file()
        assert (out_dir / "overrides.json").is_file()

        cfg = yaml.safe_load(resolved_path.read_text(encoding="utf-8"))
        assert cfg["actor_rollout_ref"]["model"]["path"] == str(model_dir)
        assert cfg["data"]["train_files"] == str(data_dir / "train.parquet")
        assert cfg["data"]["val_files"] == str(data_dir / "test.parquet")
        assert cfg["trainer"]["default_local_dir"] == str(out_dir / "checkpoints")
        assert cfg["trainer"]["experiment_name"] == "q35_geo3k_unit_test"
        assert cfg["trainer"]["total_training_steps"] == 2

        receipt = json.loads(receipt_path.read_text(encoding="utf-8"))
        assert receipt["schema_version"] == 1
        assert receipt["arm"] == "invariant_veomni"
        assert receipt["resolved_sha256"] == sha256_file(resolved_path)
        assert receipt["validation"]["ok"] is True

    def test_cli_validate_and_launch_dry_run(
        self, tmp_path: Path, capsys: pytest.CaptureFixture[str]
    ) -> None:
        res_val = _run_cli_inproc(
            capsys,
            "validate",
            "--recipe",
            "configs/rl/recipes/qwen35_geo3k.yaml",
            "--arm",
            "invariant_veomni",
            "--diff-against",
            "native_veomni",
        )
        assert res_val.returncode == 0, res_val.stderr
        val_report = json.loads(res_val.stdout)
        assert val_report["ok"] is True
        assert val_report["arm_isolation"]["ok"] is True

        # Reject invalid invariant sampling & retired non-I/O env knobs (docs/implementation/knobs.md).
        res_bad_top_p = _run_cli_inproc(
            capsys,
            "validate",
            "--recipe",
            "configs/rl/recipes/qwen35_geo3k.yaml",
            "--arm",
            "invariant_veomni",
            "--set",
            "actor_rollout_ref.rollout.top_p=0.9",
        )
        assert res_bad_top_p.returncode == 1
        assert any("top_p" in err for err in json.loads(res_bad_top_p.stdout)["errors"])

        res_bad_env = _run_cli_inproc(
            capsys,
            "validate",
            "--recipe",
            "configs/rl/recipes/qwen35_geo3k.yaml",
            "--arm",
            "invariant_veomni",
            "--set",
            "ray_kwargs.ray_init.runtime_env.env_vars.BATCH_INVARIANT_QWEN35_ATTENTION_REGION=256",
        )
        assert res_bad_env.returncode == 1
        assert any("docs/implementation/knobs.md" in err for err in json.loads(res_bad_env.stdout)["errors"])

        # launch --dry-run must NOT create output_dir or touch GPUs.
        dry_out = tmp_path / "never_created"
        res_launch = _run_cli_inproc(
            capsys,
            "launch",
            "--recipe",
            "configs/rl/recipes/qwen35_geo3k.yaml",
            "--arm",
            "invariant_veomni",
            "--output-dir",
            str(dry_out),
            "--dry-run",
        )
        assert res_launch.returncode == 0, res_launch.stderr
        assert not dry_out.exists()
        assert "RL_LAUNCH_DRY_RUN_RECEIPT" in res_launch.stderr
        assert yaml.safe_load(res_launch.stdout)["model_engine"] == "veomni"

    def test_validate_check_paths_catches_missing_and_accepts_present_assets(
        self, tmp_path: Path, capsys: pytest.CaptureFixture[str]
    ) -> None:
        model_dir = tmp_path / "model"
        data_dir = tmp_path / "geo3k"
        res_missing = _run_cli_inproc(
            capsys,
            "validate",
            "--recipe",
            "configs/rl/recipes/qwen35_geo3k.yaml",
            "--arm",
            "invariant_veomni",
            "--model-path",
            str(model_dir),
            "--data-dir",
            str(data_dir),
            "--check-paths",
        )
        assert res_missing.returncode == 1
        missing_errors = json.loads(res_missing.stdout)["errors"]
        assert any("Model directory not found" in e for e in missing_errors)
        assert any("Dataset parquet missing" in e for e in missing_errors)

        model_dir.mkdir(parents=True)
        (model_dir / "config.json").write_text("{}", encoding="utf-8")
        data_dir.mkdir(parents=True)
        (data_dir / "train.parquet").write_bytes(b"")
        (data_dir / "test.parquet").write_bytes(b"")

        res_ok = _run_cli_inproc(
            capsys,
            "validate",
            "--recipe",
            "configs/rl/recipes/qwen35_geo3k.yaml",
            "--arm",
            "invariant_veomni",
            "--model-path",
            str(model_dir),
            "--data-dir",
            str(data_dir),
            "--check-paths",
        )
        assert res_ok.returncode == 0, res_ok.stdout

    def test_cli_cache_root_rewrites_cache_env_vars_cleanly(
        self, tmp_path: Path, capsys: pytest.CaptureFixture[str]
    ) -> None:
        custom_root = tmp_path / "nvme_rl_cache"
        default_composed = compose_recipe("configs/rl/recipes/qwen35_geo3k.yaml", arm="invariant_veomni")
        default_env = default_composed.config["ray_kwargs"]["ray_init"]["runtime_env"]["env_vars"]
        assert default_env["XDG_CACHE_HOME"] == str(
            Path("~/.cache/invariant_kernel/rl_cache").expanduser()
        )

        res = _run_cli_inproc(
            capsys,
            "compose",
            "--recipe",
            "configs/rl/recipes/qwen35_geo3k.yaml",
            "--arm",
            "invariant_veomni",
            "--cache-root",
            str(custom_root),
            "--dry-run",
        )
        assert res.returncode == 0, res.stderr
        cfg = yaml.safe_load(res.stdout)
        env_vars = cfg["ray_kwargs"]["ray_init"]["runtime_env"]["env_vars"]
        assert env_vars["XDG_CACHE_HOME"] == str(custom_root)
        assert env_vars["TRITON_CACHE_DIR"] == str(custom_root / "triton")
        assert env_vars["VLLM_CACHE_ROOT"] == str(custom_root / "vllm")
        assert env_vars["WANDB_DIR"] == str(custom_root / "wandb")
        assert env_vars["QUACK_CACHE_ENABLED"] == "1"

        res_val = _run_cli_inproc(
            capsys,
            "validate",
            "--recipe",
            "configs/rl/recipes/qwen35_geo3k.yaml",
            "--arm",
            "invariant_veomni",
            "--diff-against",
            "native_veomni",
            "--cache-root",
            str(custom_root),
        )
        assert res_val.returncode == 0, res_val.stderr
        assert json.loads(res_val.stdout)["arm_isolation"]["ok"] is True


class TestRewardsMigrationContract:
    def test_legacy_rewards_package_removed_and_zero_active_references(self) -> None:
        assert not (REPO_ROOT / "src" / "invariant_kernel" / "rewards").exists()

        legacy_dot = "invariant_kernel." + "rewards"
        legacy_slash = "invariant_kernel/" + "rewards"
        hits: list[str] = []
        for root_name in ("src", "tests", "tools"):
            root = REPO_ROOT / root_name
            for path in sorted(root.rglob("*")):
                if not path.is_file() or "__pycache__" in path.parts:
                    continue
                if path.suffix not in {".py", ".sh", ".yaml", ".yml", ".toml"}:
                    continue
                text = path.read_text(encoding="utf-8", errors="ignore")
                if legacy_dot in text or legacy_slash in text:
                    hits.append(path.relative_to(REPO_ROOT).as_posix())
        assert not hits, f"Legacy rewards reference(s) remain: {hits}"

    def test_migrated_dataset_scorers_are_importable_and_functional(self) -> None:
        assert callable(geo3k.compute_score)
        assert callable(geo3k.compute_boxed_score)
        assert callable(mmr1.compute_boxed_score)


def test_dispatch_to_verl_routes_qwen38_fp8_and_task_runner_propagates_fp8_flag(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """entry.rl.main._dispatch_to_verl and Qwen38VeOmniInvariantTaskRunner keep Qwen3.8 + fp8_w8a8 intact."""
    from types import SimpleNamespace
    import verl.trainer.main_ppo as upstream_main_ppo
    from entry.rl import main as rl_main
    from invariant_kernel.integrations.veomni import main_ppo as veomni_main_ppo
    from invariant_kernel.integrations.veomni import qwen3_8 as veomni_q38
    from invariant_kernel.integrations.verl import gate1 as verl_gate1

    patch_calls: list[bool] = []
    gate_calls: list[str] = []
    runner_calls: list[Any] = []
    fake_runner_cls = object()

    monkeypatch.setattr(
        veomni_q38,
        "apply_qwen38_veomni_verl_patches",
        lambda *, fp8_w8a8=False, **kw: patch_calls.append(bool(fp8_w8a8)),
    )
    monkeypatch.setattr(veomni_q38, "get_qwen38_veomni_task_runner", lambda: fake_runner_cls)
    monkeypatch.setattr(
        verl_gate1, "install_rl_gate1_capture", lambda model: gate_calls.append(model)
    )
    monkeypatch.setattr(
        upstream_main_ppo,
        "run_ppo",
        lambda cfg, task_runner_class=None: runner_calls.append((cfg, task_runner_class)),
    )
    monkeypatch.setattr("verl.utils.experimental.torch_functional", None, raising=False)
    monkeypatch.setattr(rl_main, "_coerce_ray_env_vars", lambda cfg: {})

    # Avoid hydra/verl schema validation side-effects; test only dispatch branch & task runner.
    from omegaconf import OmegaConf

    monkeypatch.setattr("hydra.compose", lambda **kw: OmegaConf.create({"trainer": {"use_v1": True}}))
    monkeypatch.setattr("verl.trainer.main_ppo.run_ppo", lambda cfg, task_runner_class=None: runner_calls.append((cfg, task_runner_class)))
    monkeypatch.setattr("verl.utils.config.validate_config", lambda *a, **k: None, raising=False)
    monkeypatch.setattr("verl.trainer.ppo.utils.need_critic", lambda *a, **k: False, raising=False)
    monkeypatch.setattr("verl.trainer.ppo.utils.need_reference_policy", lambda *a, **k: False, raising=False)

    for recipe_path, expected_fp8 in (
        ("configs/rl/recipes/qwen38_geo3k_8gpu_fp8.yaml", True),
        ("configs/rl/recipes/qwen38_geo3k_8gpu.yaml", False),
    ):
        composed = rl_main.compose_recipe(recipe_path)
        rl_main._dispatch_to_verl(composed)
        assert patch_calls[-1] is expected_fp8
        assert gate_calls[-1] == "qwen38"
        assert runner_calls[-1][1] is fake_runner_cls

    # Verify Qwen38VeOmniInvariantTaskRunner.run also forwards fp8_w8a8 from external_lib.
    runner_cls = veomni_main_ppo.Qwen38VeOmniInvariantTaskRunner.__ray_metadata__.modified_class
    monkeypatch.setattr(veomni_main_ppo, "check_rollout_sampling", lambda *a, **k: None)
    monkeypatch.setattr(
        veomni_main_ppo, "install_rl_gate1_capture", lambda model: gate_calls.append(model)
    )
    monkeypatch.setattr(
        veomni_main_ppo._UPSTREAM_TASK_RUNNER_CLASS,
        "run",
        lambda self, cfg: "ran",
    )
    dummy_self = runner_cls.__new__(runner_cls)
    for ext_lib, expected_fp8 in (
        ("invariant_kernel.integrations.veomni.verl_qwen3_8_fp8", True),
        ("invariant_kernel.integrations.veomni.verl_qwen3_8", False),
    ):
        fake_cfg = SimpleNamespace(
            trainer=SimpleNamespace(use_v1=True),
            actor_rollout_ref=SimpleNamespace(
                model=SimpleNamespace(external_lib=ext_lib),
                rollout=SimpleNamespace(),
            ),
        )
        assert runner_cls.run(dummy_self, fake_cfg) == "ran"
        assert patch_calls[-1] is expected_fp8


class TestGlm5RlContracts:
    def test_gate1_resolves_glm5(self) -> None:
        from invariant_kernel.integrations.verl.gate1 import resolve_model

        resolved = resolve_model("glm5")
        assert resolved.slug == "glm5"
        assert resolved.name == "GLM-5.3"

    def test_glm5_dapo_fp8_recipe_has_matched_tp_ep_and_fp8_flag(self) -> None:
        composed = compose_recipe("configs/rl/recipes/glm5_dapo_fp8.yaml", arm="invariant_veomni_fp8")
        cfg = composed.config
        rollout = cfg["actor_rollout_ref"]["rollout"]
        actor = cfg["actor_rollout_ref"]["actor"]
        veomni = actor["veomni"]
        assert cfg["trainer"]["nnodes"] == 8
        assert cfg["trainer"]["n_gpus_per_node"] == 8
        assert cfg["trainer"]["ray_wait_register_center_timeout"] == 1800
        assert cfg["actor_rollout_ref"]["nccl_timeout"] == 1800
        assert rollout["tensor_model_parallel_size"] == 8
        assert rollout["expert_parallel_size"] == 8
        assert rollout["gpu_memory_utilization"] == pytest.approx(0.88)
        assert rollout["max_num_seqs"] == 32
        assert rollout["log_prob_max_token_len_per_gpu"] == 81920
        assert cfg["actor_rollout_ref"]["ref"]["log_prob_max_token_len_per_gpu"] == 81920
        assert cfg["trainer"]["save_freq"] == -1
        assert rollout["disable_log_stats"] is False
        assert rollout["prometheus"]["enable"] is True
        vllm_ek = rollout["engine_kwargs"]["vllm"]
        add_cfg = vllm_ek["additional_config"]
        assert add_cfg["glm5_fp8_w8a8"] is True
        assert "qwen35_fp8_w8a8" not in add_cfg
        assert vllm_ek["kernel_config"]["enable_flashinfer_autotune"] is False
        assert actor["use_kl_loss"] is False
        assert actor["ppo_max_token_len_per_gpu"] == 81920
        assert actor["ppo_infer_max_token_len_per_gpu"] == 81920
        assert veomni["fsdp_size"] == 64
        assert veomni["expert_parallel_size"] == 8
        assert veomni["enable_fsdp_offload"] is True
        assert veomni["param_offload"] is False
        assert veomni["optimizer_offload"] is False
        assert veomni["enable_async_activation_offload"] is False
        assert veomni["mixed_precision"] is True

        # BF16 64-GPU recipe also pins save_freq=-1 and log_prob_max_token_len_per_gpu=81920.
        bf16_cfg = compose_recipe("configs/rl/recipes/glm5_dapo.yaml", arm="invariant_veomni").config
        assert bf16_cfg["trainer"]["save_freq"] == -1
        assert bf16_cfg["actor_rollout_ref"]["rollout"]["log_prob_max_token_len_per_gpu"] == 81920
        assert bf16_cfg["actor_rollout_ref"]["ref"]["log_prob_max_token_len_per_gpu"] == 81920
        assert (
            bf16_cfg["actor_rollout_ref"]["rollout"]["engine_kwargs"]["vllm"]["kernel_config"][
                "enable_flashinfer_autotune"
            ]
            is False
        )

    def test_glm5_dapo_32gpu_recipes_separate_from_64gpu_defaults(self) -> None:
        for recipe, arm in (
            ("configs/rl/recipes/glm5_dapo_fp8_32gpu.yaml", "invariant_veomni_fp8"),
            ("configs/rl/recipes/glm5_dapo_32gpu.yaml", "invariant_veomni"),
            ("configs/rl/recipes/glm5_dapo_32gpu.yaml", "native_veomni"),
        ):
            cfg = compose_recipe(recipe, arm=arm).config
            actor = cfg["actor_rollout_ref"]["actor"]
            assert cfg["trainer"]["nnodes"] == 4
            assert cfg["trainer"]["n_gpus_per_node"] == 8
            assert cfg["trainer"]["save_freq"] == -1
            assert actor["ppo_max_token_len_per_gpu"] == 69632
            assert actor["ppo_infer_max_token_len_per_gpu"] == 69632
            assert cfg["actor_rollout_ref"]["rollout"]["log_prob_max_token_len_per_gpu"] == 69632
            assert cfg["actor_rollout_ref"]["ref"]["log_prob_max_token_len_per_gpu"] == 69632
            assert actor["veomni"]["fsdp_size"] == 32
            assert actor["veomni"]["expert_parallel_size"] == 8
            assert actor["veomni"]["enable_fsdp_offload"] is True
            assert actor["veomni"]["param_offload"] is False
            assert actor["veomni"]["optimizer_offload"] is False
            assert cfg["actor_rollout_ref"]["ref"]["veomni"]["fsdp_size"] == 32
            assert cfg["actor_rollout_ref"]["rollout"]["gpu_memory_utilization"] == pytest.approx(0.88)
            assert cfg["actor_rollout_ref"]["rollout"]["max_num_seqs"] == 32

    def test_fp8_arm_dedup_strict_isolation_and_retired_glm5_env_prefix(self) -> None:
        # 1. Shared arms/invariant_veomni_fp8.yaml must not leak qwen35_fp8_w8a8 into qwen38 or glm5.
        q35_fp8 = compose_recipe("configs/rl/recipes/qwen35_dapo_fp8.yaml", arm="invariant_veomni_fp8").config
        q38_fp8 = compose_recipe("configs/rl/recipes/qwen38_geo3k_8gpu_fp8.yaml", arm="invariant_veomni_fp8").config
        glm5_fp8 = compose_recipe("configs/rl/recipes/glm5_dapo_fp8_32gpu.yaml", arm="invariant_veomni_fp8").config

        assert q35_fp8["actor_rollout_ref"]["rollout"]["engine_kwargs"]["vllm"]["additional_config"] == {
            "qwen35_fp8_w8a8": True
        }
        q38_add = q38_fp8["actor_rollout_ref"]["rollout"]["engine_kwargs"]["vllm"]["additional_config"]
        assert q38_add.get("qwen38_fp8_w8a8") is True and "qwen35_fp8_w8a8" not in q38_add
        glm5_add = glm5_fp8["actor_rollout_ref"]["rollout"]["engine_kwargs"]["vllm"]["additional_config"]
        assert glm5_add.get("glm5_fp8_w8a8") is True and "qwen35_fp8_w8a8" not in glm5_add

        # 2. Strict isolation allowlist covers {native_veomni, invariant_veomni_fp8} and rejects workload drift.
        for recipe in (
            "configs/rl/recipes/qwen35_dapo_fp8.yaml",
            "configs/rl/recipes/qwen38_geo3k_8gpu_fp8.yaml",
            "configs/rl/recipes/glm5_dapo_fp8_32gpu.yaml",
        ):
            nat = compose_recipe(recipe, arm="native_veomni").config
            fp8 = compose_recipe(recipe, arm="invariant_veomni_fp8").config
            iso = validate_arm_isolation(nat, fp8, arm_a="native_veomni", arm_b="invariant_veomni_fp8")
            assert iso["ok"], f"{recipe} native vs fp8 isolation failed: {iso['violations']}"

        drifted = compose_recipe(
            "configs/rl/recipes/glm5_dapo_fp8_32gpu.yaml",
            arm="invariant_veomni_fp8",
            set_overrides=["trainer.total_training_steps=999"],
        ).config
        nat_glm5 = compose_recipe("configs/rl/recipes/glm5_dapo_fp8_32gpu.yaml", arm="native_veomni").config
        iso_drift = validate_arm_isolation(
            nat_glm5, drifted, arm_a="native_veomni", arm_b="invariant_veomni_fp8"
        )
        assert not iso_drift["ok"]
        assert any("trainer.total_training_steps" in v for v in iso_drift["violations"])

        # 3. BATCH_INVARIANT_GLM5_* env prefix is rejected under docs/implementation/knobs.md.
        bad = compose_recipe(
            "configs/rl/recipes/glm5_dapo_fp8_32gpu.yaml",
            arm="invariant_veomni_fp8",
            set_overrides=["ray_kwargs.ray_init.runtime_env.env_vars.BATCH_INVARIANT_GLM5_FOO=1"],
        ).config
        rep = validate_rl_config(bad, arm="invariant_veomni_fp8", check_paths=False, check_verl_schema=False)
        assert not rep["ok"]
        assert any("BATCH_INVARIANT_GLM5_FOO" in e and "docs/implementation/knobs.md" in e for e in rep["errors"])

    def test_inkling2_small_recipes_compose_validate_and_isolate_fp8(self) -> None:
        recipes = (
            ("configs/rl/recipes/inkling2_small_tierb_8gpu.yaml", 1, 8, False, True, True),
            ("configs/rl/recipes/inkling2_small_dapo_fp8_32gpu.yaml", 4, 32, True, False, False),
            ("configs/rl/recipes/inkling2_small_geo3k_fp8_32gpu.yaml", 4, 32, True, False, False),
        )
        for recipe_path, exp_nnodes, exp_fsdp, exp_fsdp_offload, exp_param_offload, exp_opt_offload in recipes:
            nat = compose_recipe(recipe_path, arm="native_veomni").config
            bf16 = compose_recipe(recipe_path, arm="invariant_veomni").config
            fp8 = compose_recipe(recipe_path, arm="invariant_veomni_fp8").config
            for arm_name, cfg in (
                ("native_veomni", nat),
                ("invariant_veomni", bf16),
                ("invariant_veomni_fp8", fp8),
            ):
                rep = validate_rl_config(cfg, arm=arm_name, check_paths=False, check_verl_schema=False)
                assert rep["ok"], f"{recipe_path}:{arm_name} failed: {rep['errors']}"
                assert cfg["trainer"]["nnodes"] == exp_nnodes
                assert cfg["trainer"]["save_freq"] == -1
                ar = cfg["actor_rollout_ref"]
                assert ar["actor"]["freeze_vision_tower"] is True
                assert ar["actor"]["veomni"]["fsdp_size"] == exp_fsdp
                assert ar["actor"]["veomni"]["expert_parallel_size"] == 8
                assert ar["actor"]["veomni"]["enable_fsdp_offload"] is exp_fsdp_offload
                assert ar["actor"]["veomni"]["param_offload"] is exp_param_offload
                assert ar["actor"]["veomni"]["optimizer_offload"] is exp_opt_offload
                assert ar["ref"]["veomni"]["fsdp_size"] == exp_fsdp
                assert ar["ref"]["veomni"]["enable_fsdp_offload"] is exp_fsdp_offload
                assert ar["ref"]["veomni"]["param_offload"] is exp_param_offload
                assert ar["rollout"]["tensor_model_parallel_size"] == 8
                assert ar["rollout"]["expert_parallel_size"] == 8
                assert ar["rollout"]["gpu_memory_utilization"] == pytest.approx(0.85)
                assert ar["rollout"]["engine_kwargs"]["vllm"]["kv_cache_dtype"] == "bfloat16"

            assert bf16["actor_rollout_ref"]["model"]["external_lib"] == (
                "invariant_kernel.integrations.veomni.verl_inkling2"
            )
            assert fp8["actor_rollout_ref"]["model"]["external_lib"] == (
                "invariant_kernel.integrations.veomni.verl_inkling2_fp8"
            )
            add_cfg = fp8["actor_rollout_ref"]["rollout"]["engine_kwargs"]["vllm"]["additional_config"]
            assert add_cfg.get("inkling2_fp8_w8a8") is True
            for other_key in ("qwen35_fp8_w8a8", "qwen38_fp8_w8a8", "qwen4_fp8_w8a8", "glm5_fp8_w8a8"):
                assert other_key not in add_cfg

            iso_bf16_fp8 = validate_arm_isolation(
                bf16, fp8, arm_a="invariant_veomni", arm_b="invariant_veomni_fp8"
            )
            assert iso_bf16_fp8["ok"], f"{recipe_path} bf16 vs fp8 isolation: {iso_bf16_fp8['violations']}"
            iso_nat_fp8 = validate_arm_isolation(
                nat, fp8, arm_a="native_veomni", arm_b="invariant_veomni_fp8"
            )
            assert iso_nat_fp8["ok"], f"{recipe_path} native vs fp8 isolation: {iso_nat_fp8['violations']}"

    def test_deepseek_v41_recipes_pin_zero_weight_decay_and_isolate_fp8(self) -> None:
        recipes = (
            "configs/rl/recipes/deepseek_v41_tierb_fp8_8gpu.yaml",
            "configs/rl/recipes/deepseek_v41_dapo_fp8_32gpu.yaml",
            "configs/rl/recipes/deepseek_v41_geo3k_fp8_32gpu.yaml",
        )
        for recipe_path in recipes:
            nat = compose_recipe(recipe_path, arm="native_veomni").config
            inv = compose_recipe(recipe_path, arm="invariant_veomni").config
            fp8 = compose_recipe(recipe_path, arm="invariant_veomni_fp8").config
            tis = compose_recipe(recipe_path, arm="native_veomni_tis").config
            for arm_name, cfg in (
                ("native_veomni", nat),
                ("invariant_veomni", inv),
                ("invariant_veomni_fp8", fp8),
                ("native_veomni_tis", tis),
            ):
                rep = validate_rl_config(cfg, arm=arm_name, check_paths=False, check_verl_schema=False)
                assert rep["ok"], f"{recipe_path}:{arm_name} failed: {rep['errors']}"
                assert cfg["actor_rollout_ref"]["actor"]["optim"]["weight_decay"] == pytest.approx(0.0)
            for arm_name, cfg in (
                ("invariant_veomni", inv),
                ("invariant_veomni_fp8", fp8),
                ("native_veomni_tis", tis),
            ):
                iso = validate_arm_isolation(nat, cfg, arm_a="native_veomni", arm_b=arm_name)
                assert iso["ok"], f"{recipe_path} native vs {arm_name} isolation: {iso['violations']}"

    def test_inkling2_gate1_model_registered_and_single_node_launcher_forwards_nccl_socket(
        self,
    ) -> None:
        """Anti-regression: inkling2 is in GATE1_MODELS and 1-node launch_rl_job.sh injects Socket NCCL env."""
        from invariant_kernel.integrations.verl.gate1 import GATE1_MODELS, resolve_model

        assert "inkling2" in GATE1_MODELS
        resolved = resolve_model("inkling2")
        assert resolved.slug == "inkling2"

        env = dict(os.environ)
        env["CUDA_VISIBLE_DEVICES"] = ""
        env["PYTHONDONTWRITEBYTECODE"] = "1"
        env["NCCL_NET"] = "gIB"
        env["NCCL_IB_DISABLE"] = "0"
        proc = subprocess.run(
            [
                "bash",
                str(REPO_ROOT / "tools" / "launch_rl_job.sh"),
                "--recipe",
                "configs/rl/recipes/inkling2_small_tierb_8gpu.yaml",
                "--steps",
                "2",
                "--console-only",
                "--gate1-artifact",
                "--venv",
                sys.prefix,
                "--dry-run",
            ],
            cwd=str(REPO_ROOT),
            env=env,
            capture_output=True,
            text=True,
            check=False,
        )
        assert proc.returncode == 0, f"STDOUT:\n{proc.stdout}\nSTDERR:\n{proc.stderr}"
        assert "ray_kwargs.ray_init.runtime_env.env_vars.NCCL_NET=Socket" in proc.stdout
        assert "ray_kwargs.ray_init.runtime_env.env_vars.NCCL_IB_DISABLE=1" in proc.stdout
        assert "dry-run validation PASSED" in proc.stdout


class TestRlLauncherNcclHygiene:
    def test_single_node_launcher_forwards_nccl_socket_to_ray_runtime_env(self) -> None:
        """Anti-regression: 1-node launch_rl_job.sh injects Socket NCCL env into Ray runtime_env."""
        env = dict(os.environ)
        env["CUDA_VISIBLE_DEVICES"] = ""
        env["PYTHONDONTWRITEBYTECODE"] = "1"
        env["NCCL_NET"] = "gIB"
        env["NCCL_IB_DISABLE"] = "0"
        proc = subprocess.run(
            [
                "bash",
                str(REPO_ROOT / "tools" / "launch_rl_job.sh"),
                "--recipe",
                "configs/rl/recipes/qwen35_geo3k.yaml",
                "--steps",
                "2",
                "--console-only",
                "--gate1-artifact",
                "--venv",
                sys.prefix,
                "--dry-run",
            ],
            cwd=str(REPO_ROOT),
            env=env,
            capture_output=True,
            text=True,
            check=False,
        )
        assert proc.returncode == 0, f"STDOUT:\n{proc.stdout}\nSTDERR:\n{proc.stderr}"
        assert "ray_kwargs.ray_init.runtime_env.env_vars.NCCL_NET=Socket" in proc.stdout
        assert "ray_kwargs.ray_init.runtime_env.env_vars.NCCL_IB_DISABLE=1" in proc.stdout
        assert "dry-run validation PASSED" in proc.stdout

    def test_rl_launchers_conditionally_unset_nccl_tuner_config_path(
        self,
        tmp_path: Path,
    ) -> None:
        """Anti-regression: RL shell launchers preserve valid non-GCP NCCL_TUNER_CONFIG_PATH and unset missing/gIB paths."""
        valid_tuner = tmp_path / "custom_tuner.conf"
        valid_tuner.write_text("# non-gcp tuner\n", encoding="utf-8")

        for rel, fn_name, setup in (
            (
                "tools/launch_rl_job.sh",
                "export_driver_env",
                "repo_root=/tmp; cache_root=/tmp; effective_nnodes=1",
            ),
            (
                "tools/run_3arm_rl_suite.sh",
                "export_runtime_env",
                "repo_root=/tmp; cache_root=/tmp; model=qwen35",
            ),
        ):
            src = (REPO_ROOT / rel).read_text(encoding="utf-8")
            assert "unset NCCL_TUNER_CONFIG_PATH NCCL_DEBUG_SUBSYS" not in src, (
                f"{rel} must not unconditionally unset NCCL_TUNER_CONFIG_PATH"
            )
            assert '== /usr/local/gib/*' in src, f"{rel} must guard /usr/local/gib/* tuner paths"

            # Extract the shell function body and exercise all 3 tuner cases cleanly in bash.
            fn_start = src.index(f"{fn_name}() {{")
            fn_end = src.index("\n}\n", fn_start) + 3
            fn_code = src[fn_start:fn_end]

            for label, tuner_val, expected_present in (
                ("valid_non_gib", str(valid_tuner), True),
                ("missing_path", str(tmp_path / "does_not_exist.txtpb"), False),
                ("gcp_gib_path", "/usr/local/gib/configs/tuner_config_a4.txtpb", False),
            ):
                env = dict(os.environ)
                env["NCCL_TUNER_CONFIG_PATH"] = tuner_val
                env["NCCL_DEBUG_SUBSYS"] = "NET"
                probe_script = (
                    f"set -euo pipefail\n{setup}\n{fn_code}\n{fn_name}\n"
                    'printf "TUNER=%s\\nSUBSYS=%s\\n" "${NCCL_TUNER_CONFIG_PATH-__UNSET__}" "${NCCL_DEBUG_SUBSYS-__UNSET__}"\n'
                )
                res = subprocess.run(
                    ["bash", "-c", probe_script],
                    env=env,
                    capture_output=True,
                    text=True,
                    check=True,
                )
                lines = dict(line.split("=", 1) for line in res.stdout.strip().splitlines())
                assert lines["SUBSYS"] == "__UNSET__", f"{rel} ({label}) should unset NCCL_DEBUG_SUBSYS"
                if expected_present:
                    assert lines["TUNER"] == tuner_val, f"{rel} ({label}) should preserve valid non-GCP tuner"
                else:
                    assert lines["TUNER"] == "__UNSET__", f"{rel} ({label}) should unset {tuner_val}"

        # launch_rl_job.sh export_driver_env also defaults USE_HUB_KERNELS=NO when unset
        # (preventing transformers 5.27+ offline Hub kernel fetches) while respecting caller override.
        launch_src = (REPO_ROOT / "tools" / "launch_rl_job.sh").read_text(encoding="utf-8")
        fn_start = launch_src.index("export_driver_env() {")
        fn_end = launch_src.index("\n}\n", fn_start) + 3
        fn_code = launch_src[fn_start:fn_end]
        for initial, expected in ((None, "NO"), ("YES", "YES")):
            env = dict(os.environ)
            if initial is None:
                env.pop("USE_HUB_KERNELS", None)
            else:
                env["USE_HUB_KERNELS"] = initial
            probe = (
                "set -euo pipefail\nrepo_root=/tmp; cache_root=/tmp; effective_nnodes=1\n"
                f"{fn_code}\nexport_driver_env\n"
                'printf "%s\\n" "${USE_HUB_KERNELS-__UNSET__}"\n'
            )
            res = subprocess.run(["bash", "-c", probe], env=env, capture_output=True, text=True, check=True)
            assert res.stdout.strip() == expected


def test_all_veomni_gate1_install_sites_forward_config_kwargs_including_deepseek_v41(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    """Every ``install_rl_gate1_capture`` site in ``main_ppo.py`` & ``entry/rl/main.py`` forwards Gate 1 kwargs."""
    import ast
    from omegaconf import OmegaConf

    from invariant_kernel.integrations.veomni import deepseek_v41 as veomni_dsv41
    from invariant_kernel.integrations.veomni import main_ppo as veomni_main_ppo
    from invariant_kernel.integrations.verl import deepseek_v41 as verl_dsv41
    from invariant_kernel.integrations.verl import vllm_compat as verl_vllm_compat

    # 1. Static AST contract: every *TaskRunner.run() in main_ppo.py and every call in entry/rl/main.py
    # must forward explicit Gate 1 kwargs (**extract_gate1_config_kwargs / **gate1_kw).
    main_ppo_tree = ast.parse(
        (REPO_ROOT / "src/invariant_kernel/integrations/veomni/main_ppo.py").read_text(encoding="utf-8")
    )
    runner_calls = 0
    for node in main_ppo_tree.body:
        if isinstance(node, ast.ClassDef) and node.name.endswith("InvariantTaskRunner"):
            for sub in ast.walk(node):
                if (
                    isinstance(sub, ast.Call)
                    and isinstance(sub.func, ast.Name)
                    and sub.func.id == "install_rl_gate1_capture"
                ):
                    runner_calls += 1
                    assert sub.keywords, (
                        f"main_ppo.py:{sub.lineno} ({node.name}) calls install_rl_gate1_capture without Gate 1 kwargs"
                    )
    assert runner_calls >= 6, f"Expected >= 6 TaskRunner Gate 1 sites, found {runner_calls}"

    rl_main_tree = ast.parse((REPO_ROOT / "entry/rl/main.py").read_text(encoding="utf-8"))
    entry_calls = [
        node
        for node in ast.walk(rl_main_tree)
        if isinstance(node, ast.Call)
        and (
            (isinstance(node.func, ast.Name) and node.func.id == "install_rl_gate1_capture")
            or (isinstance(node.func, ast.Attribute) and node.func.attr == "install_rl_gate1_capture")
        )
    ]
    assert len(entry_calls) >= 6, f"Expected >= 6 entry/rl/main.py Gate 1 sites, found {len(entry_calls)}"
    for call in entry_calls:
        assert call.keywords, f"entry/rl/main.py:{call.lineno} calls install_rl_gate1_capture without Gate 1 kwargs"

    # 2. Behavioral verification for DeepseekV41VeOmniInvariantTaskRunner.run: forwards & pops _invariant_gate1.
    runner_cls = veomni_main_ppo.DeepseekV41VeOmniInvariantTaskRunner.__ray_metadata__.modified_class
    captured: list[tuple[str, dict[str, Any]]] = []
    monkeypatch.setattr(veomni_main_ppo, "_require_verl_v1_config", lambda _cfg: None)
    monkeypatch.setattr(veomni_main_ppo, "check_rollout_sampling", lambda *_a, **_k: None)
    monkeypatch.setattr(verl_dsv41, "validate_and_propagate_deepseek_v41_rollout_config", lambda _cfg: None)
    monkeypatch.setattr(verl_vllm_compat, "install_verl_vllm_deepseek_v41_compatibility", lambda **_k: None)
    monkeypatch.setattr(veomni_dsv41, "apply_deepseek_v41_veomni_verl_patches", lambda **_k: None)
    monkeypatch.setattr(
        veomni_main_ppo,
        "install_rl_gate1_capture",
        lambda model, **kw: captured.append((str(model), dict(kw))),
    )
    monkeypatch.setattr(veomni_main_ppo._UPSTREAM_TASK_RUNNER_CLASS, "run", lambda self, cfg: "ran")

    art = str(tmp_path / "dsv41_gate1.json")
    cfg = OmegaConf.create(
        {
            "actor_rollout_ref": {
                "model": {"external_lib": "invariant_kernel.integrations.veomni.verl_deepseek_v41_fp8"},
                "rollout": {},
            },
            "_invariant_gate1": {"artifact_path": art, "setting": "dsv41_fp8_smoke"},
        }
    )
    dummy = runner_cls.__new__(runner_cls)
    assert runner_cls.run(dummy, cfg) == "ran"
    assert captured == [("deepseek_v41", {"artifact_path": art, "setting": "dsv41_fp8_smoke"})]
    assert "_invariant_gate1" not in cfg


def test_validate_rejects_unregistered_vllm_plugins_and_external_lib_modules(
    capsys: pytest.CaptureFixture[str],
) -> None:
    """Anti-regression (P1-17): exact plugin-token and external_lib validation rejects invalid overrides."""
    from entry.rl.validate import (
        REGISTERED_HF_INVARIANT_EXTERNAL_LIBS,
        REGISTERED_VEOMNI_INVARIANT_EXTERNAL_LIBS,
        REGISTERED_VEOMNI_INVARIANT_FP8_EXTERNAL_LIBS,
        registered_vllm_general_plugins,
    )

    # 1. Registered entrypoints match pyproject.toml exactly.
    assert registered_vllm_general_plugins() == frozenset(
        {
            "invariant_kernel",
            "invariant_kernel_qwen38",
            "invariant_kernel_qwen38_gdn",
            "invariant_kernel_qwen38_moe",
            "invariant_kernel_qwen38_qsa",
        }
    )

    # 2. Exact Codex P1-17 repro via CLI: both bogus overrides together must fail validation.
    res_both = _run_cli_inproc(
        capsys,
        "validate",
        "--recipe",
        "configs/rl/recipes/qwen35_geo3k.yaml",
        "--arm",
        "invariant_veomni",
        "--set",
        "ray_kwargs.ray_init.runtime_env.env_vars.VLLM_PLUGINS=invariant_kernel_missing",
        "--set",
        "actor_rollout_ref.model.external_lib=invariant_kernel.integrations.veomni.missing",
    )
    assert res_both.returncode == 1
    both_errors = json.loads(res_both.stdout)["errors"]
    assert any("invariant_kernel_missing" in err for err in both_errors)
    assert any("invariant_kernel.integrations.veomni.missing" in err for err in both_errors)

    # 3. Partial valid + invalid comma-separated plugin token & trailing comma must fail.
    for bad_plugins in (
        "invariant_kernel_missing",
        "invariant_kernel,invariant_kernel_missing",
        "invariant_kernel,",
        "",
    ):
        cfg = compose_recipe(
            "configs/rl/recipes/qwen35_geo3k.yaml",
            arm="invariant_veomni",
            set_overrides=[
                f"ray_kwargs.ray_init.runtime_env.env_vars.VLLM_PLUGINS={bad_plugins}"
            ],
        ).config
        rep = validate_rl_config(cfg, arm="invariant_veomni", check_paths=False)
        assert not rep["ok"], f"Expected VLLM_PLUGINS={bad_plugins!r} to fail validation"
        assert any("VLLM_PLUGINS" in err for err in rep["errors"])

    # 4. Unregistered or wrong-arm external_lib must fail across invariant_veomni, fp8, and invariant_hf.
    for arm_name, bad_ext in (
        ("invariant_veomni", "invariant_kernel.integrations.veomni.missing"),
        ("invariant_veomni", "invariant_kernel.integrations.veomni.verl_default"),
        ("invariant_veomni", "invariant_kernel.integrations.veomni.verl_qwen3_5_fp8"),
        ("invariant_veomni_fp8", "invariant_kernel.integrations.veomni.missing_fp8"),
        ("invariant_hf", "invariant_kernel.integrations.verl.missing"),
        ("invariant_hf", "invariant_kernel.integrations.veomni.verl_qwen3_5"),
    ):
        cfg = compose_recipe(
            "configs/rl/recipes/qwen35_geo3k.yaml",
            arm=arm_name,
            set_overrides=[f"actor_rollout_ref.model.external_lib={bad_ext}"],
        ).config
        rep = validate_rl_config(cfg, arm=arm_name, check_paths=False)
        assert not rep["ok"], f"Expected {arm_name} external_lib={bad_ext!r} to fail"
        assert any("external_lib" in err for err in rep["errors"])

    # 5. Native arm rejects both registered and prefixed invariant_kernel* plugin tokens.
    for native_bad_plugin in ("invariant_kernel", "invariant_kernel_qwen38", "invariant_kernel_missing"):
        cfg_nat = compose_recipe(
            "configs/rl/recipes/qwen35_geo3k.yaml",
            arm="native_veomni",
            set_overrides=[
                f"ray_kwargs.ray_init.runtime_env.env_vars.VLLM_PLUGINS={native_bad_plugin}"
            ],
        ).config
        rep_nat = validate_rl_config(cfg_nat, arm="native_veomni", check_paths=False)
        assert not rep_nat["ok"]
        assert any("vLLM plugins" in err for err in rep_nat["errors"])

    # 6. Every registered external_lib module resolves to a real source file under src/.
    for mod_name in (
        *REGISTERED_VEOMNI_INVARIANT_EXTERNAL_LIBS,
        *REGISTERED_VEOMNI_INVARIANT_FP8_EXTERNAL_LIBS,
        *REGISTERED_HF_INVARIANT_EXTERNAL_LIBS,
    ):
        rel = Path("src", *mod_name.split(".")).with_suffix(".py")
        assert (REPO_ROOT / rel).is_file(), f"Registered external_lib missing on disk: {rel}"


def test_r2_p1_12_binds_external_lib_and_vllm_plugins_to_model_family_and_validates_all_26_recipes(
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
) -> None:
    """R2-P1-12: bind external_lib + exact VLLM_PLUGINS per model family and verify all real recipes."""
    assert len(ALL_RECIPES) >= 26

    # 1. All real recipes x (default arm + native_veomni) must pass validation.
    passed_pairs = 0
    for recipe in ALL_RECIPES:
        default_composed = compose_recipe(recipe)
        rep_def = validate_rl_config(
            default_composed.config,
            arm=default_composed.arm,
            check_paths=False,
            check_reward_exists=True,
            check_verl_schema=False,
        )
        assert rep_def["ok"], f"{recipe} default ({default_composed.arm}) failed: {rep_def['errors']}"
        passed_pairs += 1

        native_composed = compose_recipe(recipe, arm="native_veomni")
        rep_nat = validate_rl_config(
            native_composed.config,
            arm="native_veomni",
            check_paths=False,
            check_reward_exists=True,
            check_verl_schema=False,
        )
        assert rep_nat["ok"], f"{recipe} native_veomni failed: {rep_nat['errors']}"
        passed_pairs += 1
    assert passed_pairs == 2 * len(ALL_RECIPES)

    # 2. Exact Codex R2-P1-12 repro via CLI: Qwen3.8 recipe with Qwen3.5 external_lib MUST FAIL!
    res_q38_q35_ext = _run_cli_inproc(
        capsys,
        "validate",
        "--recipe",
        "configs/rl/recipes/qwen38_geo3k_8gpu.yaml",
        "--arm",
        "invariant_veomni",
        "--set",
        "actor_rollout_ref.model.external_lib=invariant_kernel.integrations.veomni.verl_qwen3_5",
    )
    assert res_q38_q35_ext.returncode == 1
    errs = json.loads(res_q38_q35_ext.stdout)["errors"]
    assert any("verl_qwen3_8" in e and "verl_qwen3_5" in e for e in errs)

    # 3. Exact Codex R2-P1-12 repro: incomplete or wrong-model VLLM_PLUGINS set MUST FAIL!
    for bad_q38_plugins in (
        "invariant_kernel_qwen38",
        "invariant_kernel_qwen38,invariant_kernel_qwen38_gdn,invariant_kernel_qwen38_moe",
        "invariant_kernel",
        "invariant_kernel,invariant_kernel_qwen38,invariant_kernel_qwen38_gdn,invariant_kernel_qwen38_moe,invariant_kernel_qwen38_qsa",
        "invariant_kernel_qwen38,invariant_kernel_qwen38,invariant_kernel_qwen38_gdn,invariant_kernel_qwen38_moe,invariant_kernel_qwen38_qsa",
    ):
        cfg = compose_recipe(
            "configs/rl/recipes/qwen38_geo3k_8gpu.yaml",
            arm="invariant_veomni",
            set_overrides=[
                f"ray_kwargs.ray_init.runtime_env.env_vars.VLLM_PLUGINS={bad_q38_plugins}"
            ],
        ).config
        rep = validate_rl_config(cfg, arm="invariant_veomni", check_paths=False)
        assert not rep["ok"], f"Expected Qwen3.8 VLLM_PLUGINS={bad_q38_plugins!r} to fail"
        assert any("VLLM_PLUGINS" in e for e in rep["errors"])

    # 4. Cross-model external_lib / VLLM_PLUGINS mismatches across every model family fail closed.
    cross_model_cases = (
        ("qwen35_geo3k", "invariant_veomni", "actor_rollout_ref.model.external_lib=invariant_kernel.integrations.veomni.verl_qwen3_8", "external_lib"),
        ("qwen35_geo3k", "invariant_veomni", "ray_kwargs.ray_init.runtime_env.env_vars.VLLM_PLUGINS=invariant_kernel_qwen38,invariant_kernel_qwen38_gdn,invariant_kernel_qwen38_moe,invariant_kernel_qwen38_qsa", "VLLM_PLUGINS"),
        ("qwen4_35b_geo3k", "invariant_veomni", "actor_rollout_ref.model.external_lib=invariant_kernel.integrations.veomni.verl_qwen3_8", "external_lib"),
        ("qwen4_35b_geo3k", "invariant_veomni", "ray_kwargs.ray_init.runtime_env.env_vars.VLLM_PLUGINS=invariant_kernel", "VLLM_PLUGINS"),
        ("glm5_dapo", "invariant_veomni", "actor_rollout_ref.model.external_lib=invariant_kernel.integrations.veomni.verl_deepseek_v41", "external_lib"),
        ("inkling2_small_tierb_8gpu", "invariant_veomni_fp8", "actor_rollout_ref.model.external_lib=invariant_kernel.integrations.veomni.verl_glm5_fp8", "external_lib"),
        ("deepseek_v41_tierb_fp8_8gpu", "invariant_veomni_fp8", "actor_rollout_ref.model.external_lib=invariant_kernel.integrations.veomni.verl_inkling2_fp8", "external_lib"),
        ("qwen35_geo3k", "invariant_hf", "actor_rollout_ref.model.external_lib=invariant_kernel.integrations.verl.gemma4.verl", "external_lib"),
        ("gemma4_geo3k", "invariant_hf", "actor_rollout_ref.model.external_lib=invariant_kernel.integrations.verl.qwen3_5.verl", "external_lib"),
        ("qwen38_geo3k_8gpu", "invariant_veomni", "ray_kwargs.ray_init.runtime_env.env_vars.VERL_USE_EXTERNAL_MODULES=invariant_kernel.integrations.veomni.verl_qwen3_5", "VERL_USE_EXTERNAL_MODULES"),
    )
    for recipe_name, arm_name, override, token in cross_model_cases:
        cfg = compose_recipe(recipe_name, arm=arm_name, set_overrides=[override]).config
        rep = validate_rl_config(cfg, arm=arm_name, check_paths=False)
        assert not rep["ok"], f"Expected {recipe_name}:{arm_name} ({override}) to fail"
        assert any(token in e for e in rep["errors"]), rep["errors"]

    # 5. Unsupported model/arm combo: Gemma 4 has no invariant_veomni adapter (rejects inherited verl_qwen3_5).
    gemma_veomni = compose_recipe("gemma4_geo3k", arm="invariant_veomni").config
    rep_g4_v = validate_rl_config(gemma_veomni, arm="invariant_veomni", check_paths=False)
    assert not rep_g4_v["ok"]
    assert any("does not support arm 'invariant_veomni'" in e for e in rep_g4_v["errors"])

    # 6. Generic local model directory resolves model family from config.json to catch mismatches.
    generic_ckpt = tmp_path / "opaque_ckpt_dir"
    generic_ckpt.mkdir()
    (generic_ckpt / "config.json").write_text(
        json.dumps({"model_type": "qwen4_exp", "text_config": {"hidden_size": 2560, "num_experts": 512}}),
        encoding="utf-8",
    )
    bad_opaque = compose_recipe(
        "qwen35_geo3k",
        arm="invariant_veomni",
        model_path=str(generic_ckpt),
        experiment_name="opaque_exp",
    ).config
    rep_opaque = validate_rl_config(bad_opaque, arm="invariant_veomni", check_paths=False)
    assert not rep_opaque["ok"]
    assert any("qwen38" in e and "verl_qwen3_8" in e for e in rep_opaque["errors"])

    # 7. R3-P1-9: Same-model BF16+FP8 conflict in VERL_USE_EXTERNAL_MODULES fails closed.
    bad_same_model_mix = compose_recipe(
        "qwen38_dapo_8gpu",
        arm="invariant_veomni",
        set_overrides=[
            "ray_kwargs.ray_init.runtime_env.env_vars.VERL_USE_EXTERNAL_MODULES="
            "invariant_kernel.integrations.veomni.verl_qwen3_8,"
            "invariant_kernel.integrations.veomni.verl_qwen3_8_fp8"
        ],
    ).config
    rep_mix = validate_rl_config(bad_same_model_mix, arm="invariant_veomni", check_paths=False)
    assert not rep_mix["ok"]
    assert any("conflicting external_lib" in e for e in rep_mix["errors"])


def test_resolve_config_model_family_ignores_worktree_parent_slug_and_prefers_leaf(
    tmp_path: Path,
) -> None:
    """Worktree/parent directory names (e.g. ``worktree_dsv41``) must never hijack unrelated recipes."""
    from entry.rl.validate import resolve_config_model_family

    fake_root = tmp_path / "worktree_dsv41"
    reward_script = fake_root / "entry" / "rl" / "datasets" / "geo3k.py"
    reward_script.parent.mkdir(parents=True, exist_ok=True)
    reward_script.write_text(
        "def compute_boxed_score(*args, **kwargs):\n    return 0.0\n",
        encoding="utf-8",
    )
    cfg_gemma = compose_recipe(
        "gemma4_geo3k",
        arm="invariant_hf",
        model_path=str(fake_root / "models" / "gemma-4-26B-A4B-it"),
        experiment_name="gemma4_geo3k",
    ).config
    cfg_gemma["trainer"]["default_local_dir"] = str(
        fake_root / "outputs" / "gemma4_geo3k" / "checkpoints"
    )
    assert resolve_config_model_family(cfg_gemma, repo_root=fake_root) == "gemma4"
    rep_gemma = validate_rl_config(
        cfg_gemma, arm="invariant_hf", check_paths=False, repo_root=fake_root
    )
    assert rep_gemma["ok"], rep_gemma["errors"]

    # Even with an opaque model directory under a model-named worktree, experiment_name wins.
    cfg_generic = compose_recipe(
        "qwen35_geo3k",
        arm="invariant_veomni",
        model_path=str(fake_root / "models" / "opaque_ckpt"),
        experiment_name="qwen35_geo3k",
    ).config
    cfg_generic["trainer"]["default_local_dir"] = str(fake_root / "outputs" / "run1")
    assert resolve_config_model_family(cfg_generic, repo_root=fake_root) == "qwen35"
    rep_q35 = validate_rl_config(
        cfg_generic, arm="invariant_veomni", check_paths=False, repo_root=fake_root
    )
    assert rep_q35["ok"], rep_q35["errors"]

    # Outside repo_root, leaf directory overrides ancestor directory containing another model slug.
    cfg_outer = compose_recipe(
        "qwen35_geo3k",
        arm="invariant_veomni",
        model_path="/var/tmp/worktree_dsv41/models/Qwen3.5-35B-A3B",
        experiment_name="generic_exp",
    ).config
    assert resolve_config_model_family(cfg_outer, repo_root=fake_root) == "qwen35"


def test_validate_recognizes_deepseek_v41_checkpoint_model_types(tmp_path: Path) -> None:
    """Generic checkpoint dirs with deepseek_v41/deepseek_v41_text model_type classify as deepseek_v41."""
    from entry.rl.validate import resolve_config_model_family
    from invariant_kernel.kernels.deepseek_v41.spec import DEEPSEEK_V41_FAMILY_MODEL_TYPES

    for model_type in sorted(DEEPSEEK_V41_FAMILY_MODEL_TYPES):
        ckpt_dir = tmp_path / f"opaque_{model_type}"
        ckpt_dir.mkdir()
        (ckpt_dir / "config.json").write_text(
            json.dumps({"model_type": model_type}), encoding="utf-8"
        )
        cfg = compose_recipe(
            "qwen35_geo3k",
            arm="invariant_veomni",
            model_path=str(ckpt_dir),
            experiment_name="generic_exp",
        ).config
        assert resolve_config_model_family(cfg) == "deepseek_v41"
        rep = validate_rl_config(cfg, arm="invariant_veomni", check_paths=False)
        assert not rep["ok"]
        assert any("deepseek_v41" in e for e in rep["errors"])


def test_compose_recipe_preserves_explicit_repo_relative_model_and_data_overrides(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    """Explicit ./models/... and ./d/... overrides anchor to REPO_ROOT even from another cwd."""
    monkeypatch.chdir(tmp_path)
    composed = compose_recipe(
        "configs/rl/recipes/qwen35_geo3k.yaml",
        arm="invariant_veomni",
        model_path="./models/qwen35",
        data_dir="./d/geo3k",
    )
    expected_model = str((REPO_ROOT / "models" / "qwen35").resolve())
    expected_train = str((REPO_ROOT / "d" / "geo3k" / "train.parquet").resolve())
    expected_val = str((REPO_ROOT / "d" / "geo3k" / "test.parquet").resolve())
    assert composed.config["actor_rollout_ref"]["model"]["path"] == expected_model
    assert composed.config["data"]["train_files"] == expected_train
    assert composed.config["data"]["val_files"] == expected_val
    assert composed.overrides["model_path"] == expected_model

    # Hugging Face Hub repo IDs (without leading ./) must NOT be anchored to REPO_ROOT.
    hf_composed = compose_recipe(
        "configs/rl/recipes/qwen35_geo3k.yaml",
        arm="invariant_veomni",
        model_path="Qwen/Qwen3.5-35B-A3B",
    )
    assert hf_composed.config["actor_rollout_ref"]["model"]["path"] == "Qwen/Qwen3.5-35B-A3B"


def test_dispatch_to_verl_generates_unique_run_id_shared_between_driver_and_task_runner(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    """Launcher generates a fresh unique run_id per launch and shares it with both driver and TaskRunner."""
    from omegaconf import OmegaConf
    import verl.trainer.main_ppo as upstream_main_ppo
    from entry.rl import main as rl_main
    from invariant_kernel.integrations.veomni import qwen3_5 as veomni_q35
    from invariant_kernel.integrations.verl import gate1 as verl_gate1

    del upstream_main_ppo

    driver_gate1_calls: list[dict[str, Any]] = []
    runner_gate1_cfgs: list[dict[str, Any]] = []

    monkeypatch.setattr(veomni_q35, "apply_qwen35_veomni_verl_patches", lambda **kw: None)
    monkeypatch.setattr(
        verl_gate1,
        "install_rl_gate1_capture",
        lambda model, **kw: driver_gate1_calls.append({"model": model, **kw}),
    )
    monkeypatch.setattr(rl_main, "_coerce_ray_env_vars", lambda cfg: {})
    monkeypatch.setattr("hydra.compose", lambda **kw: OmegaConf.create({"trainer": {"use_v1": True}}))
    monkeypatch.setattr("verl.utils.config.validate_config", lambda *a, **k: None, raising=False)
    monkeypatch.setattr("verl.trainer.ppo.utils.need_critic", lambda *a, **k: False, raising=False)
    monkeypatch.setattr(
        "verl.trainer.ppo.utils.need_reference_policy", lambda *a, **k: False, raising=False
    )
    monkeypatch.setattr(
        "verl.trainer.main_ppo.run_ppo",
        lambda cfg, task_runner_class=None: runner_gate1_cfgs.append(
            dict(OmegaConf.to_container(cfg._invariant_gate1, resolve=True))
        ),
    )

    art = tmp_path / "rl_gate1_artifact.json"
    composed = compose_recipe("configs/rl/recipes/qwen35_geo3k.yaml", arm="invariant_veomni")
    rl_main._dispatch_to_verl(composed, gate1_artifact=str(art))
    rl_main._dispatch_to_verl(composed, gate1_artifact=str(art))

    assert len(driver_gate1_calls) == 2
    assert len(runner_gate1_cfgs) == 2
    run_id_0 = driver_gate1_calls[0]["run_id"]
    run_id_1 = driver_gate1_calls[1]["run_id"]
    assert isinstance(run_id_0, str) and len(run_id_0) == 32
    assert isinstance(run_id_1, str) and len(run_id_1) == 32
    assert run_id_0 != run_id_1
    assert runner_gate1_cfgs[0]["run_id"] == run_id_0
    assert runner_gate1_cfgs[1]["run_id"] == run_id_1

