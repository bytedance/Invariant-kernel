# Copyright (c) 2026 ByteDance Ltd. and/or its affiliates
# SPDX-License-Identifier: MIT

"""CPU contract tests for the pure-VeOmni 3-arm RL experiment suite kit.

Verifies strictly on CPU (no GPUs, no disk mutations):
1. ``tools/run_3arm_rl_suite.sh`` exists, is executable, and passes ``bash -n``.
2. ``--help`` exposes all canonical flags.
3. ``--dry-run`` succeeds cleanly for ``qwen35`` x ``{geo3k, dapo, dapo17k}`` and
   ``qwen38`` x ``{geo3k, dapo, dapo17k}``, respects ``--skip-init`` and
   ``--extra-override``, and writes zero files to disk.
4. Rejects unsupported models (``gemma4``), unsupported non-VeOmni arms
   (``invariant_hf``, ``native_hf``), invalid datasets, and invalid step counts.
5. ``qwen35_dapo`` 32K/thinking assertions and ``qwen35_mmr1_rl`` field assertions
   plus strict 4-arm isolation (including ``native_veomni_sc``); full-recipe
   3-arm validation and VeRL 0.9.1 schema checks live in ``test_rl_entry_and_configs.py``.
6. ``docs/runbooks/second-machine-rl-quickstart.md`` exists with zero private
   ``byted*`` package references.
"""

from __future__ import annotations

import os
from pathlib import Path
import re
import shlex
import subprocess

import pytest

from entry.rl.main import compose_recipe
from entry.rl.validate import (
    validate_arm_isolation,
    validate_rl_config,
)

REPO_ROOT = Path(__file__).resolve().parents[2]
SUITE_SCRIPT = REPO_ROOT / "tools" / "run_3arm_rl_suite.sh"
RUNBOOK_DOC = REPO_ROOT / "docs" / "runbooks" / "second-machine-rl-quickstart.md"

PURE_VEOMNI_3ARMS: tuple[str, ...] = (
    "native_veomni",
    "invariant_veomni",
    "native_veomni_tis",
)
PURE_VEOMNI_4ARMS: tuple[str, ...] = (
    "native_veomni",
    "invariant_veomni",
    "native_veomni_tis",
    "native_veomni_sc",
)
_PRIVATE_PKG_RE = re.compile(r"\bbyted[-_][A-Za-z0-9_.-]+|\bbytedwandb\b", re.IGNORECASE)


from _shared.loaders import cpu_env as _cpu_env

def _run_suite(*args: str) -> subprocess.CompletedProcess[str]:
    return subprocess.run(
        ["bash", str(SUITE_SCRIPT), *args],
        cwd=REPO_ROOT,
        env=_cpu_env(),
        text=True,
        capture_output=True,
        check=False,
    )


class TestRun3ArmRlSuiteCli:
    def test_script_executable_and_bash_syntax(self) -> None:
        assert SUITE_SCRIPT.is_file(), f"Missing {SUITE_SCRIPT}"
        assert os.access(SUITE_SCRIPT, os.X_OK), f"{SUITE_SCRIPT} must be executable"
        res = subprocess.run(
            ["bash", "-n", str(SUITE_SCRIPT)],
            cwd=REPO_ROOT,
            text=True,
            capture_output=True,
            check=False,
        )
        assert res.returncode == 0, f"bash -n failed:\n{res.stderr}"

    def test_help_exposes_canonical_flags(self) -> None:
        res = _run_suite("--help")
        assert res.returncode == 0, res.stderr
        for flag in (
            "--model",
            "--dataset",
            "--steps",
            "--arms",
            "--skip-init",
            "--dry-run",
            "--extra-override",
            "--wandb",
        ):
            assert flag in res.stdout, f"Missing {flag} in --help output"

    @pytest.mark.parametrize(
        ("model", "dataset", "expected_init_ds"),
        [
            ("qwen35", "geo3k", "geo3k"),
            ("qwen35", "dapo", "dapo17k"),
            ("qwen35", "dapo17k", "dapo17k"),
            ("qwen38", "geo3k", "geo3k"),
            ("qwen38", "dapo", "dapo17k"),
            ("qwen38", "dapo17k", "dapo17k"),
            ("glm5", "dapo", "dapo17k"),
            ("glm5", "dapo17k", "dapo17k"),
            ("inkling2", "geo3k", "geo3k"),
            ("inkling2", "dapo", "dapo17k"),
            ("inkling2", "dapo17k", "dapo17k"),
            ("deepseek_v41", "geo3k", "geo3k"),
            ("deepseek_v41", "dapo", "dapo17k"),
            ("deepseek_v41", "dapo17k", "dapo17k"),
        ],
    )
    def test_dry_run_supported_models_and_datasets_non_mutating(
        self,
        tmp_path: Path,
        model: str,
        dataset: str,
        expected_init_ds: str,
    ) -> None:
        suite_dir = tmp_path / "never_created_suite"
        out_root = tmp_path / "never_created_outputs"
        res = _run_suite(
            "--model",
            model,
            "--dataset",
            dataset,
            "--steps",
            "100",
            "--suite-dir",
            str(suite_dir),
            "--output-root",
            str(out_root),
            "--extra-override",
            "trainer.project_name=ci_3arm_smoke",
            "--dry-run",
        )
        assert res.returncode == 0, f"--dry-run failed:\nSTDOUT:\n{res.stdout}\nSTDERR:\n{res.stderr}"
        out = res.stdout

        assert "tools/init_rl_node.sh" in out
        assert f"--model {model}" in out
        assert f"--dataset {expected_init_ds}" in out
        assert "--step all" in out
        assert "nvidia-smi" in out

        for arm in PURE_VEOMNI_3ARMS:
            assert f"--arm {arm}" in out
        assert "invariant_hf" not in out
        assert "native_hf" not in out

        # Parse shell-escaped dry-run arm commands to verify exact argv tokens.
        arm_cmd_lines = [
            line.split("] ", 2)[2]
            for line in out.splitlines()
            if "[dry-run] [arm " in line
        ]
        assert len(arm_cmd_lines) == 4
        for cmd_line in arm_cmd_lines:
            argv = shlex.split(cmd_line)
            assert "trainer.total_training_steps=100" in argv
            assert not any(a.startswith("trainer.save_freq=") for a in argv)
            assert 'trainer.logger=json:["console","file"]' in argv
            assert "trainer.project_name=ci_3arm_smoke" in argv

        # Strictly non-mutating on dry-run.
        assert not suite_dir.exists()
        assert not out_root.exists()

    def test_dry_run_wandb_flag_enables_wandb_logger(self, tmp_path: Path) -> None:
        suite_dir = tmp_path / "never_created_wandb_suite"
        res = _run_suite(
            "--model",
            "qwen35",
            "--dataset",
            "geo3k",
            "--steps",
            "10",
            "--wandb",
            "--skip-init",
            "--suite-dir",
            str(suite_dir),
            "--dry-run",
        )
        assert res.returncode == 0, f"--wandb --dry-run failed:\n{res.stdout}\n{res.stderr}"
        arm_cmd_lines = [
            line.split("] ", 2)[2]
            for line in res.stdout.splitlines()
            if "[dry-run] [arm " in line
        ]
        assert len(arm_cmd_lines) == 4
        for cmd_line in arm_cmd_lines:
            argv = shlex.split(cmd_line)
            assert 'trainer.logger=json:["console","file","wandb"]' in argv
        assert not suite_dir.exists()

    def test_dry_run_skip_init_omits_bootstrap(self, tmp_path: Path) -> None:
        suite_dir = tmp_path / "skip_init_suite"
        res = _run_suite(
            "--model",
            "qwen35",
            "--dataset",
            "geo3k",
            "--steps",
            "25",
            "--skip-init",
            "--suite-dir",
            str(suite_dir),
            "--dry-run",
        )
        assert res.returncode == 0, res.stderr
        assert "Step 1: Node Bootstrap" not in res.stdout
        assert "[dry-run] bash" not in res.stdout
        assert "skipping tools/init_rl_node.sh (--skip-init)" in res.stdout
        assert "trainer.total_training_steps=25" in res.stdout
        assert not suite_dir.exists()

    @pytest.mark.parametrize("dataset", ["mmr1", "mmr1_rl"])
    def test_dry_run_4arm_mmr1_rl_suite_non_mutating(self, tmp_path: Path, dataset: str) -> None:
        suite_dir = tmp_path / f"never_created_{dataset}"
        out_root = tmp_path / f"never_created_out_{dataset}"
        res = _run_suite(
            "--model",
            "qwen35",
            "--dataset",
            dataset,
            "--steps",
            "50",
            "--arms",
            ",".join(PURE_VEOMNI_4ARMS),
            "--suite-dir",
            str(suite_dir),
            "--output-root",
            str(out_root),
            "--dry-run",
        )
        assert res.returncode == 0, f"4-arm mmr1_rl --dry-run failed:\n{res.stdout}\n{res.stderr}"
        out = res.stdout
        assert "--dataset mmr1_rl" in out
        assert "configs/rl/recipes/qwen35_mmr1_rl.yaml" in out
        for arm in PURE_VEOMNI_4ARMS:
            assert f"--arm {arm}" in out
        arm_cmd_lines = [
            line.split("] ", 2)[2]
            for line in out.splitlines()
            if "[dry-run] [arm " in line
        ]
        assert len(arm_cmd_lines) == 4
        assert not suite_dir.exists()
        assert not out_root.exists()

    def test_dry_run_glm5_fp8_arm_non_mutating(self, tmp_path: Path) -> None:
        suite_dir = tmp_path / "never_created_glm5_fp8"
        out_root = tmp_path / "never_created_glm5_out"
        res = _run_suite(
            "--model",
            "glm5",
            "--dataset",
            "dapo",
            "--steps",
            "100",
            "--arms",
            "invariant_veomni_fp8",
            "--skip-init",
            "--suite-dir",
            str(suite_dir),
            "--output-root",
            str(out_root),
            "--dry-run",
        )
        assert res.returncode == 0, f"glm5 fp8 --dry-run failed:\n{res.stdout}\n{res.stderr}"
        out = res.stdout
        assert "configs/rl/recipes/glm5_dapo.yaml" in out
        assert "GLM-5.3-BF16" in out
        assert "--arm invariant_veomni_fp8" in out
        assert not suite_dir.exists()
        assert not out_root.exists()

    @pytest.mark.parametrize(
        ("model", "dataset", "expected_recipe", "expected_model_dir"),
        [
            ("inkling2", "geo3k", "configs/rl/recipes/inkling2_small_geo3k_fp8_32gpu.yaml", "Inkling-2-Small-MXFP8"),
            ("inkling2", "dapo", "configs/rl/recipes/inkling2_small_dapo_fp8_32gpu.yaml", "Inkling-2-Small-MXFP8"),
            ("deepseek_v41", "geo3k", "configs/rl/recipes/deepseek_v41_geo3k_fp8_32gpu.yaml", "DeepSeek-V4.1-Flash-1214"),
            ("deepseek_v41", "dapo", "configs/rl/recipes/deepseek_v41_dapo_fp8_32gpu.yaml", "DeepSeek-V4.1-Flash-1214"),
        ],
    )
    def test_dry_run_inkling2_and_deepseek_v41_fp8_arms_non_mutating(
        self,
        tmp_path: Path,
        model: str,
        dataset: str,
        expected_recipe: str,
        expected_model_dir: str,
    ) -> None:
        suite_dir = tmp_path / f"never_created_{model}_{dataset}"
        out_root = tmp_path / f"never_created_{model}_{dataset}_out"
        res = _run_suite(
            "--model",
            model,
            "--dataset",
            dataset,
            "--steps",
            "20",
            "--arms",
            "invariant_veomni_fp8",
            "--skip-init",
            "--suite-dir",
            str(suite_dir),
            "--output-root",
            str(out_root),
            "--dry-run",
        )
        assert res.returncode == 0, f"{model} fp8 --dry-run failed:\n{res.stdout}\n{res.stderr}"
        assert expected_recipe in res.stdout
        assert expected_model_dir in res.stdout
        assert "--arm invariant_veomni_fp8" in res.stdout
        assert not suite_dir.exists()
        assert not out_root.exists()

    @pytest.mark.parametrize(
        "bad_args",
        [
            ("--model", "gemma4", "--dataset", "geo3k", "--steps", "10", "--dry-run"),
            ("--model", "glm5", "--dataset", "geo3k", "--steps", "10", "--dry-run"),
            ("--model", "glm5", "--dataset", "mmr1_rl", "--steps", "10", "--dry-run"),
            ("--model", "inkling2", "--dataset", "mmr1_rl", "--steps", "10", "--dry-run"),
            ("--model", "deepseek_v41", "--dataset", "mmr1_rl", "--steps", "10", "--dry-run"),
            ("--model", "unknown_model", "--dataset", "geo3k", "--steps", "10", "--dry-run"),
            ("--model", "qwen35", "--dataset", "unknown_ds", "--steps", "10", "--dry-run"),
            ("--model", "qwen35", "--dataset", "geo3k", "--steps", "0", "--dry-run"),
            ("--model", "qwen35", "--dataset", "geo3k", "--arms", "invariant_hf", "--dry-run"),
            ("--model", "qwen35", "--dataset", "geo3k", "--arms", "native_hf", "--dry-run"),
            ("--model", "qwen35", "--dataset", "geo3k", "--arms", "native_hf_tis", "--dry-run"),
            ("--model", "qwen35", "--dataset", "geo3k", "--extra-override", "missing_equals", "--dry-run"),
        ],
    )
    def test_rejects_unsupported_models_arms_and_args(self, bad_args: tuple[str, ...]) -> None:
        res = _run_suite(*bad_args)
        assert res.returncode != 0

    @pytest.mark.parametrize(
        ("model", "expect_socket_override"),
        [
            ("qwen35", True),
            ("qwen38", False),
            ("glm5", False),
            ("inkling2", False),
            ("deepseek_v41", False),
        ],
    )
    def test_export_runtime_env_overrides_host_gib_for_qwen35_only(
        self,
        tmp_path: Path,
        model: str,
        expect_socket_override: bool,
    ) -> None:
        script_text = SUITE_SCRIPT.read_text(encoding="utf-8")
        match = re.search(
            r"^export_runtime_env\(\)\s*\{.*?\n\}",
            script_text,
            flags=re.MULTILINE | re.DOTALL,
        )
        assert match is not None, "export_runtime_env() not found in tools/run_3arm_rl_suite.sh"

        env = _cpu_env()
        env.update(
            {
                "NCCL_NET": "gIB",
                "NCCL_IB_DISABLE": "0",
                "NCCL_TUNER_CONFIG_PATH": "/etc/nccl/gib_tuner.conf",
                "NCCL_DEBUG_SUBSYS": "NET,INIT",
            }
        )
        bash_probe = (
            "set -euo pipefail\n"
            f"repo_root={shlex.quote(str(REPO_ROOT))}\n"
            f"cache_root={shlex.quote(str(tmp_path / 'cache'))}\n"
            f"model={shlex.quote(model)}\n"
            f"{match.group(0)}\n"
            "export_runtime_env\n"
            "printf 'NCCL_NET=%s\\n' \"${NCCL_NET-__UNSET__}\"\n"
            "printf 'NCCL_IB_DISABLE=%s\\n' \"${NCCL_IB_DISABLE-__UNSET__}\"\n"
            "printf 'NCCL_TUNER_CONFIG_PATH=%s\\n' \"${NCCL_TUNER_CONFIG_PATH-__UNSET__}\"\n"
            "printf 'NCCL_DEBUG_SUBSYS=%s\\n' \"${NCCL_DEBUG_SUBSYS-__UNSET__}\"\n"
        )
        res = subprocess.run(
            ["bash", "-c", bash_probe],
            cwd=REPO_ROOT,
            env=env,
            text=True,
            capture_output=True,
            check=False,
        )
        assert res.returncode == 0, f"export_runtime_env probe failed:\n{res.stderr}"
        parsed = dict(line.split("=", 1) for line in res.stdout.strip().splitlines())
        if expect_socket_override:
            assert parsed["NCCL_NET"] == "Socket"
            assert parsed["NCCL_IB_DISABLE"] == "1"
            assert parsed["NCCL_TUNER_CONFIG_PATH"] == "__UNSET__"
            assert parsed["NCCL_DEBUG_SUBSYS"] == "__UNSET__"
        else:
            assert parsed["NCCL_NET"] == "gIB"
            assert parsed["NCCL_IB_DISABLE"] == "0"
            assert parsed["NCCL_TUNER_CONFIG_PATH"] == "/etc/nccl/gib_tuner.conf"
            assert parsed["NCCL_DEBUG_SUBSYS"] == "NET,INIT"

    def test_write_summary_ignores_timing_s_per_step_when_parsing_last_step(
        self, tmp_path: Path
    ) -> None:
        import sys

        script_text = SUITE_SCRIPT.read_text(encoding="utf-8")
        match = re.search(
            r"^write_summary\(\)\s*\{.*?\nPY\n\}",
            script_text,
            flags=re.MULTILINE | re.DOTALL,
        )
        assert match is not None, "write_summary() not found in tools/run_3arm_rl_suite.sh"

        suite_dir = tmp_path / "suite_summary_regex"
        suite_dir.mkdir()
        (suite_dir / "native_veomni.log").write_text(
            "step:1 | critic/score/mean:0.4100 | rollout_corr/kl:0.0021 | "
            "rollout_corr/ppl_ratio:1.003 | training/rollout_probs_diff_max:0.55 | timing_s/step:510.2\n"
            "step:27 | critic/score/mean:0.6125 | rollout_corr/kl:0.0012 | "
            "rollout_corr/ppl_ratio:1.001 | training/rollout_probs_diff_max:0.42 | timing_s/step:488.0\n",
            encoding="utf-8",
        )
        (suite_dir / "native_veomni_sc.log").write_text(
            "timing_s/step:488.0\n",
            encoding="utf-8",
        )
        bash_probe = (
            "set -euo pipefail\n"
            f"suite_dir={shlex.quote(str(suite_dir))}\n"
            f"env_python={shlex.quote(sys.executable)}\n"
            "model=qwen35\n"
            "dataset_tag=mmr1_rl\n"
            "recipe_rel=configs/rl/recipes/qwen35_mmr1_rl.yaml\n"
            "steps=100\n"
            "arms=(native_veomni native_veomni_sc)\n"
            f"{match.group(0)}\n"
            "write_summary\n"
        )
        res = subprocess.run(
            ["bash", "-c", bash_probe],
            cwd=REPO_ROOT,
            env=_cpu_env(),
            text=True,
            capture_output=True,
            check=False,
        )
        assert res.returncode == 0, f"write_summary probe failed:\n{res.stderr}"

        tsv_lines = (suite_dir / "summary.tsv").read_text(encoding="utf-8").splitlines()
        header = tsv_lines[0].split("\t")
        rows_by_arm = {
            row[0]: dict(zip(header, row, strict=True))
            for row in (line.split("\t") for line in tsv_lines[1:])
        }
        assert rows_by_arm["native_veomni"]["last_step"] == "27"
        assert rows_by_arm["native_veomni"]["timing_s/step"] == "488.0"
        assert rows_by_arm["native_veomni"]["critic/score/mean"] == "0.6125"
        assert rows_by_arm["native_veomni_sc"]["last_step"] == "-"
        assert rows_by_arm["native_veomni_sc"]["timing_s/step"] == "488.0"

        md_text = (suite_dir / "summary.md").read_text(encoding="utf-8")
        assert "| `native_veomni` | not_run | - | - | 27 | `0.6125` |" in md_text
        assert "| `native_veomni_sc` | not_run | - | - | - | `-` |" in md_text


class TestPureVeOmni3ArmRecipes:
    @pytest.mark.parametrize("arm", PURE_VEOMNI_3ARMS)
    def test_qwen35_dapo_32k_response_and_thinking_across_all_3_arms(self, arm: str) -> None:
        composed = compose_recipe("qwen35_dapo", arm=arm)
        cfg = composed.config
        assert cfg["data"]["max_response_length"] == 32768
        assert cfg["actor_rollout_ref"]["rollout"]["max_model_len"] == 36864
        assert cfg["data"]["apply_chat_template_kwargs"]["enable_thinking"] is True
        report = validate_rl_config(
            cfg,
            arm=arm,
            check_paths=False,
            check_reward_exists=True,
            check_verl_schema=False,
        )
        assert report["ok"], f"qwen35_dapo x {arm} failed validation: {report['errors']}"

    def test_qwen35_mmr1_rl_validation_and_4arm_isolation(self) -> None:
        composed_by_arm = {arm: compose_recipe("qwen35_mmr1_rl", arm=arm) for arm in PURE_VEOMNI_4ARMS}

        for arm, composed in composed_by_arm.items():
            cfg = composed.config
            assert cfg["model_engine"] == "veomni"
            assert cfg["data"]["train_files"] == str(REPO_ROOT / "data/mmr1_rl/train.parquet")
            assert cfg["data"]["val_files"] == str(REPO_ROOT / "data/mmr1_rl/input-check.parquet")
            assert cfg["data"]["train_batch_size"] == 64
            assert cfg["data"]["max_prompt_length"] == 2048
            assert cfg["data"]["max_response_length"] == 32768
            assert cfg["data"]["apply_chat_template_kwargs"]["enable_thinking"] is True
            assert cfg["actor_rollout_ref"]["actor"]["ppo_mini_batch_size"] == 32
            assert cfg["actor_rollout_ref"]["actor"]["freeze_vision_tower"] is True
            assert cfg["actor_rollout_ref"]["rollout"]["max_num_seqs"] == 96
            assert cfg["actor_rollout_ref"]["rollout"]["max_num_batched_tokens"] == 24576
            assert cfg["actor_rollout_ref"]["rollout"]["max_model_len"] == 36864
            assert cfg["trainer"]["total_epochs"] == 5
            assert cfg["trainer"]["save_freq"] == -1
            assert cfg["reward"]["custom_reward_function"]["path"] == "entry/rl/datasets/mmr1.py"
            assert cfg["reward"]["custom_reward_function"]["name"] == "compute_boxed_score"

            report = validate_rl_config(
                cfg,
                arm=arm,
                check_paths=False,
                check_reward_exists=True,
                check_verl_schema=False,
            )
            assert report["ok"], f"qwen35_mmr1_rl x {arm} failed validation: {report['errors']}"

        for arm_b in ("invariant_veomni", "native_veomni_tis", "native_veomni_sc"):
            iso = validate_arm_isolation(
                composed_by_arm["native_veomni"].config,
                composed_by_arm[arm_b].config,
                arm_a="native_veomni",
                arm_b=arm_b,
            )
            assert iso["ok"], f"qwen35_mmr1_rl native_veomni vs {arm_b} violations: {iso['violations']}"


class TestSecondMachineQuickstartDoc:
    def test_runbook_exists_covers_suite_and_has_zero_private_refs(self) -> None:
        assert RUNBOOK_DOC.is_file(), f"Missing {RUNBOOK_DOC}"
        text = RUNBOOK_DOC.read_text(encoding="utf-8")
        assert not _PRIVATE_PKG_RE.findall(text), "Private package reference found in runbook"
        for required in (
            "tools/init_rl_node.sh",
            "tools/run_3arm_rl_suite.sh",
            "native_veomni",
            "invariant_veomni",
            "native_veomni_tis",
            "qwen35",
            "qwen38",
            "geo3k",
            "dapo",
            "WANDB_API_KEY",
            "ray stop",
        ):
            assert required in text, f"Runbook missing {required!r}"
