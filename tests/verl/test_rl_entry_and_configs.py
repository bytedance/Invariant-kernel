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
            if arm == "invariant_hf" and (recipe.startswith("glm5") or recipe.startswith("qwen4_35b")):
                continue
            if arm == "invariant_veomni_fp8" and recipe.startswith("gemma4"):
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
        if recipe.startswith("glm5") or recipe.startswith("qwen4_35b"):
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

    def test_repo_relative_paths_anchor_to_repo_root_while_preserving_hf_ids_and_tilde(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        # Execute from an outside working directory so relative `./` resolution cannot depend on CWD.
        outside_cwd = tmp_path / "outside_cwd"
        outside_cwd.mkdir()
        monkeypatch.chdir(outside_cwd)

        composed = compose_recipe(
            "configs/rl/recipes/qwen35_geo3k.yaml",
            arm="invariant_veomni",
            experiment_name="exp_anchor_test",
        )
        cfg = composed.config
        assert cfg["actor_rollout_ref"]["model"]["path"] == str(
            (REPO_ROOT / "models" / "Qwen3.5-35B-A3B").resolve()
        )
        assert cfg["data"]["train_files"] == str(
            (REPO_ROOT / "data" / "geo3k" / "train.parquet").resolve()
        )
        assert cfg["data"]["val_files"] == str(
            (REPO_ROOT / "data" / "geo3k" / "test.parquet").resolve()
        )
        assert cfg["trainer"]["default_local_dir"] == str(
            (REPO_ROOT / "outputs" / "exp_anchor_test" / "checkpoints").resolve()
        )

        # List-valued data.train_files / data.val_files and custom `${trainer.experiment_name}` output paths resolve too.
        list_composed = compose_recipe(
            "configs/rl/recipes/qwen35_geo3k.yaml",
            arm="invariant_veomni",
            experiment_name="multi_ds_exp",
            set_overrides=[
                'data.train_files=json:["./data/geo3k/train.parquet", "./data/dapo17k/train.parquet"]',
                'data.val_files=json:["./data/geo3k/test.parquet"]',
                "trainer.default_local_dir=./outputs/${trainer.experiment_name}/custom_ckpts",
            ],
        )
        assert list_composed.config["data"]["train_files"] == [
            str((REPO_ROOT / "data" / "geo3k" / "train.parquet").resolve()),
            str((REPO_ROOT / "data" / "dapo17k" / "train.parquet").resolve()),
        ]
        assert list_composed.config["data"]["val_files"] == [
            str((REPO_ROOT / "data" / "geo3k" / "test.parquet").resolve()),
        ]
        assert list_composed.config["trainer"]["default_local_dir"] == str(
            (REPO_ROOT / "outputs" / "multi_ds_exp" / "custom_ckpts").resolve()
        )

        # HuggingFace Hub repo IDs without leading `./` must NOT be corrupted.
        hf_composed = compose_recipe(
            "configs/rl/recipes/qwen35_geo3k.yaml",
            arm="invariant_veomni",
            model_path="Qwen/Qwen3.5-35B-A3B",
        )
        assert hf_composed.config["actor_rollout_ref"]["model"]["path"] == "Qwen/Qwen3.5-35B-A3B"

        hf_set_composed = compose_recipe(
            "configs/rl/recipes/qwen35_geo3k.yaml",
            arm="invariant_veomni",
            set_overrides=["actor_rollout_ref.model.path=Qwen/Qwen3.5-35B-A3B"],
        )
        assert hf_set_composed.config["actor_rollout_ref"]["model"]["path"] == "Qwen/Qwen3.5-35B-A3B"

        # `--model-path ~/...` and `--data-dir ~/...` expand `~` cleanly.
        tilde_composed = compose_recipe(
            "configs/rl/recipes/qwen35_geo3k.yaml",
            arm="invariant_veomni",
            model_path="~/models/Qwen3.5-35B-A3B",
            data_dir="~/datasets/geo3k",
        )
        assert tilde_composed.config["actor_rollout_ref"]["model"]["path"] == str(
            Path("~/models/Qwen3.5-35B-A3B").expanduser()
        )
        assert tilde_composed.config["data"]["train_files"] == str(
            Path("~/datasets/geo3k").expanduser() / "train.parquet"
        )
        assert tilde_composed.config["data"]["val_files"] == str(
            Path("~/datasets/geo3k").expanduser() / "test.parquet"
        )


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
