# Copyright (c) 2026 ByteDance Ltd. and/or its affiliates
# SPDX-License-Identifier: MIT

"""CPU contract tests for the single-job RL launcher ``tools/launch_rl_job.sh``."""

from __future__ import annotations

import os
from pathlib import Path
import subprocess

import pytest

from _shared.loaders import cpu_env as _cpu_env

REPO_ROOT = Path(__file__).resolve().parents[2]
LAUNCHER = REPO_ROOT / "tools" / "launch_rl_job.sh"


def _run_launcher(
    *args: str, extra_env: dict[str, str] | None = None
) -> subprocess.CompletedProcess[str]:
    env = _cpu_env()
    if extra_env:
        env.update(extra_env)
    return subprocess.run(
        ["bash", str(LAUNCHER), *args],
        cwd=REPO_ROOT,
        env=env,
        text=True,
        capture_output=True,
        check=False,
    )


def test_launch_rl_job_executable_and_bash_syntax() -> None:
    assert LAUNCHER.is_file(), f"Missing {LAUNCHER}"
    assert os.access(LAUNCHER, os.X_OK), f"{LAUNCHER} must be executable"
    res = subprocess.run(
        ["bash", "-n", str(LAUNCHER)],
        cwd=REPO_ROOT,
        text=True,
        capture_output=True,
        check=False,
    )
    assert res.returncode == 0, f"bash -n failed:\n{res.stderr}"


def test_launch_rl_job_help_exposes_canonical_flags() -> None:
    res = _run_launcher("--help")
    assert res.returncode == 0, res.stderr
    for flag in (
        "--recipe",
        "--arm",
        "--steps",
        "--nnodes",
        "--console-only",
        "--gate1-artifact",
        "--ray-address",
        "--set",
        "--dry-run",
    ):
        assert flag in res.stdout, f"Missing {flag} in --help output"


def test_launch_rl_job_glm5_64gpu_and_32gpu_dry_run_and_gib_scrub(tmp_path: Path) -> None:
    out_dir = tmp_path / "never_created_glm5_out"
    res = _run_launcher(
        "--recipe",
        "configs/rl/recipes/glm5_dapo_fp8.yaml",
        "--steps",
        "5",
        "--console-only",
        "--gate1-artifact",
        "--output-dir",
        str(out_dir),
        "--ray-address",
        "10.0.0.1:26379",
        "--dry-run",
        extra_env={
            "NCCL_NET": "gIB",
            "NCCL_SOCKET_IFNAME": "=eth0",
            "GLOO_SOCKET_IFNAME": "=eth0",
            "NCCL_IB_GID_INDEX": "3",
            "OMP_NUM_THREADS": "25",
        },
    )
    assert res.returncode == 0, f"dry-run failed:\nSTDOUT:\n{res.stdout}\nSTDERR:\n{res.stderr}"
    out = res.stdout
    assert "topology=8x8=64 GPUs" in out
    assert "trainer.total_training_steps=5" in out
    assert "trainer.save_freq=-1" in out
    assert f"--gate1-artifact {out_dir}/gate1_step0.json" in out
    assert "ray_kwargs.ray_init.address=10.0.0.1:26379" in out
    # Host gIB must be normalized to IB and leading '=' stripped for Gloo/NCCL.
    assert "NCCL_NET=IB" in out
    assert "NCCL_NET=gIB" not in out
    assert "NCCL_SOCKET_IFNAME=eth0" in out
    assert "GLOO_SOCKET_IFNAME=eth0" in out
    assert "NCCL_SOCKET_IFNAME==eth0" not in out
    assert "GLOO_SOCKET_IFNAME==eth0" not in out
    assert "NCCL_IB_GID_INDEX=3" in out
    # Host ambient OMP_NUM_THREADS must not be forwarded blindly.
    assert "OMP_NUM_THREADS=25" not in out
    assert "dry-run validation PASSED" in out
    assert not out_dir.exists()

    # Scaling down to 4 nodes (32 GPUs) auto-scales VeOmni FSDP size.
    res_32 = _run_launcher(
        "--recipe",
        "glm5_dapo_fp8",
        "--nnodes",
        "4",
        "--steps",
        "5",
        "--console-only",
        "--output-dir",
        str(tmp_path / "never_created_32"),
        "--dry-run",
    )
    assert res_32.returncode == 0, res_32.stderr
    assert "topology=4x8=32 GPUs" in res_32.stdout
    assert "trainer.nnodes=4" in res_32.stdout
    assert "actor_rollout_ref.actor.veomni.fsdp_size=32" in res_32.stdout
    assert "actor_rollout_ref.ref.veomni.fsdp_size=32" in res_32.stdout


def test_launch_rl_job_single_node_qwen35_uses_socket_driver_env(tmp_path: Path) -> None:
    out_dir = tmp_path / "never_created_q35"
    res = _run_launcher(
        "--recipe",
        "configs/rl/recipes/qwen35_dapo_fp8.yaml",
        "--steps",
        "3",
        "--console-only",
        "--output-dir",
        str(out_dir),
        "--dry-run",
    )
    assert res.returncode == 0, res.stderr
    assert "topology=1x8=8 GPUs" in res.stdout
    assert "NCCL_NET=Socket NCCL_IB_DISABLE=1" in res.stdout
    assert "dry-run validation PASSED" in res.stdout
    assert not out_dir.exists()


@pytest.mark.parametrize(
    "bad_args",
    [
        ("--dry-run",),
        ("--recipe", "nonexistent_recipe.yaml", "--dry-run"),
        ("--recipe", "glm5_dapo_fp8", "--steps", "0", "--dry-run"),
        ("--recipe", "glm5_dapo_fp8", "--nnodes", "0", "--dry-run"),
        ("--recipe", "glm5_dapo_fp8", "--set", "missing_equals", "--dry-run"),
    ],
)
def test_launch_rl_job_rejects_invalid_args(bad_args: tuple[str, ...]) -> None:
    res = _run_launcher(*bad_args)
    assert res.returncode != 0
