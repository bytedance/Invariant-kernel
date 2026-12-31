# Copyright (c) 2026 ByteDance Ltd. and/or its affiliates
# SPDX-License-Identifier: MIT

"""Build-command contracts; these do not claim a compiled runtime result."""

import importlib.util
from pathlib import Path
import sys

import pytest


ROOT = Path(__file__).resolve().parents[2]
SPEC = importlib.util.spec_from_file_location(
    "prepare_vllm_release", ROOT / "tools/release/prepare_vllm_release.py"
)
release = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(release)


def test_source_build_does_not_require_an_existing_wheel(monkeypatch):
    monkeypatch.setattr(sys, "argv", [
        "prepare_vllm_release", "--python", "/runtime/bin/python",
        "--work-root", "/build", "--wheel-dir", "/wheels",
    ])
    assert release._parse_args().vllm_base_wheel is None


def test_official_extensions_reject_native_and_build_patches(tmp_path):
    patch = tmp_path / "change.patch"
    for name in ("csrc/kernel.cu", "setup.py", "vllm/native.cpp"):
        patch.write_text(f"diff --git a/{name} b/{name}\n")
        with pytest.raises(release.ReleaseBuildError, match="Python-only"):
            release._verify_python_only_patches([patch])
    patch.write_text("diff --git a/vllm/config.py b/vllm/config.py\n")
    release._verify_python_only_patches([patch])


def test_bootstrap_does_not_build_pristine_deepgemm_before_patches():
    script = (ROOT / "tools/init_rl_node.sh").read_text()
    assert "--no-install-package deep-gemm" in script
    patch = (ROOT / "patches/deep_gemm/0002-Build-host-extension-with-Torch-required-CXX20.patch").read_text()
    assert "+cxx_flags = ['-std=c++20'" in patch
    helper_patch = (ROOT / "patches/deep_gemm/0003-Load-build-helper-by-source-path.patch").read_text()
    assert "+generate_pyi_file = run_path(" in helper_patch


def test_stage_resume_requires_exact_wheel_and_successful_source_receipt(tmp_path):
    import hashlib
    import json
    work = tmp_path / "work"
    logs = work / "command-logs"
    logs.mkdir(parents=True)
    wheels = tmp_path / "wheels"
    wheels.mkdir()
    wheel = wheels / "vllm-test.whl"
    wheel.write_bytes(b"completed stage")
    digest = hashlib.sha256(wheel.read_bytes()).hexdigest()
    with pytest.raises(release.ReleaseBuildError, match="digest differs"):
        release._resume_vllm_stage(work, wheels, "0" * 64)
    with pytest.raises(release.ReleaseBuildError, match="no successful full-source"):
        release._resume_vllm_stage(work, wheels, digest)
    (logs / "001.json").write_text(json.dumps(dict(
        command=["uv", "build", str(work / "vllm")], returncode=0,
        environment={"VLLM_USE_PRECOMPILED": "1"})))
    with pytest.raises(release.ReleaseBuildError, match="no successful full-source"):
        release._resume_vllm_stage(work, wheels, digest)


def test_bootstrap_exposes_source_build_and_skips_official_vllm_install():
    script = (ROOT / "tools/init_rl_node.sh").read_text()
    assert "--vllm-source-build)" in script
    assert "sync_extra+=(--no-install-package vllm)" in script
    assert "sync_extra+=(--no-install-package verl)" in script
    assert '"${release_build_args[@]}"' in script


def test_source_build_fails_fast_on_shadowing_scripts_package(tmp_path):
    venv = tmp_path / "venv"
    py = venv / "bin" / "python"
    py.parent.mkdir(parents=True)
    py.write_text("", encoding="utf-8")
    # Clean venv passes.
    release._check_no_shadowing_scripts_package(py)
    # Regular top-level scripts/__init__.py (as installed by verl) fails fast.
    shadow = venv / "lib" / "python3.12" / "site-packages" / "scripts" / "__init__.py"
    shadow.parent.mkdir(parents=True)
    shadow.write_text("", encoding="utf-8")
    with pytest.raises(release.ReleaseBuildError, match="shadows"):
        release._check_no_shadowing_scripts_package(py)


def test_docker_packaging_hygiene_and_env_check_scope(tmp_path):
    import os
    import subprocess
    import sys

    dockerfile = (ROOT / "docker/Dockerfile").read_text(encoding="utf-8")
    assert "--uv-cache-dir /tmp/invkernel_build_cache/uv" in dockerfile
    assert "--check" in dockerfile and "--step env" in dockerfile

    dockerignore_lines = {
        line.strip()
        for line in (ROOT / ".dockerignore").read_text(encoding="utf-8").splitlines()
        if line.strip() and not line.strip().startswith("#")
    }
    for required in (".env", ".env.*", ".netrc", "*.pem", "*.key", "/wandb/", "/outputs/", "*.safetensors"):
        assert required in dockerignore_lines, f"Missing {required!r} in .dockerignore"
    # Root-anchored dirs must not accidentally mask tracked source/config subdirs.
    for unsafe in ("models/", "checkpoints/"):
        assert unsafe not in dockerignore_lines, f"Unanchored {unsafe!r} in .dockerignore masks tracked subdirs"

    # --check --step env must check Step 1 only and not demand Step 2 assets or Step 3 caches.
    fake_bin = tmp_path / "bin"
    fake_bin.mkdir()
    (fake_bin / "python3").symlink_to(sys.executable)
    if subprocess.run(["realpath", "-m", str(tmp_path)], capture_output=True, check=False).returncode != 0:
        rp = fake_bin / "realpath"
        rp.write_text(f"#!{sys.executable}\nimport os, sys\nprint(os.path.abspath(sys.argv[-1]))\n", encoding="utf-8")
        rp.chmod(0o755)
    env = {**os.environ, "PATH": f"{fake_bin}:{os.environ.get('PATH', '')}"}
    res = subprocess.run(
        ["bash", str(ROOT / "tools/init_rl_node.sh"), "--check", "--step", "env", "--venv", str(tmp_path / "missing")],
        cwd=ROOT,
        env=env,
        text=True,
        capture_output=True,
        check=False,
    )
    assert res.returncode == 1, f"unexpected rc={res.returncode} stderr={res.stderr}"
    assert "missing step(s): env" in res.stdout
    assert "Step 2 (assets)" not in res.stdout
    assert "Step 3 (precompile cache)" not in res.stdout


def test_bootstrap_release_reference_survives_source_export():
    """A fresh checkout must include the lock and pinned vLLM release provenance."""
    import subprocess
    import tomllib

    provenance = tomllib.loads((ROOT / "provenance/sources.toml").read_text())
    lock = tomllib.loads((ROOT / "uv.lock").read_text())
    vllm_pkgs = [p for p in lock["package"] if p["name"] == "vllm"]
    assert len(vllm_pkgs) == 1
    assert vllm_pkgs[0]["version"] == provenance["upstream"]["vllm"]["version"]
    assert release.VLLM_LOCAL_VERSION.startswith(f"{vllm_pkgs[0]['version']}+")
    if (ROOT / ".git").exists():
        exported = subprocess.check_output(
            ["git", "ls-files", "--cached", "--others", "--exclude-standard", "--",
             "uv.lock", "provenance/sources.toml"], cwd=ROOT, text=True,
        ).splitlines()
        assert sorted(exported) == ["provenance/sources.toml", "uv.lock"]


def test_command_log_keeps_success_and_failure(monkeypatch, tmp_path):
    monkeypatch.setattr(release, "_COMMAND_LOG_DIR", tmp_path)
    monkeypatch.setattr(release, "_COMMAND_INDEX", 0)
    import json
    assert release._run([sys.executable, "-c", "print('built')"]) == "built"
    assert (tmp_path / "001.log").read_text() == "built\n"
    assert json.loads((tmp_path / "001.json").read_text())["returncode"] == 0
    with pytest.raises(release.ReleaseBuildError, match="full log"):
        release._run([sys.executable, "-c", "raise SystemExit(7)"])
    assert json.loads((tmp_path / "002.json").read_text())["returncode"] == 7


@pytest.mark.parametrize("precompiled", [False, True])
def test_pinned_patches_are_built_in_both_modes(monkeypatch, tmp_path, precompiled):
    calls = []
    monkeypatch.setattr(release, "_run", lambda command, **kw: calls.append((command, kw)))
    for name in (
        "VLLM_USE_PRECOMPILED", "VLLM_USE_PRECOMPILED_RUST",
        "VLLM_PRECOMPILED_WHEEL_LOCATION", "VLLM_PRECOMPILED_WHEEL_COMMIT",
    ):
        monkeypatch.setenv(name, "inherited-wrong-build")
    base = tmp_path / "official.whl" if precompiled else None
    release._prepare_vllm(tmp_path, Path("/runtime/bin/python"), tmp_path / "wheels", base)
    revision = release._series("vllm")["revision"]
    assert any(command == ["git", "checkout", "--detach", revision] for command, _ in calls)
    assert any(command[:2] == ["git", "apply"] for command, _ in calls)
    command, kw = calls[-1]
    assert command[:3] == ["uv", "build", "--wheel"]
    assert "--no-build-isolation" in command
    env = kw["env"]
    assert env["SETUPTOOLS_SCM_PRETEND_VERSION"] == release.VLLM_LOCAL_VERSION
    if precompiled:
        assert env["VLLM_USE_PRECOMPILED"] == "1"
        assert env["VLLM_PRECOMPILED_WHEEL_LOCATION"] == str(base)
        assert env["VLLM_PRECOMPILED_WHEEL_COMMIT"] == revision
    else:
        assert env["VLLM_USE_PRECOMPILED"] == "0"
        assert env["VLLM_USE_PRECOMPILED_RUST"] == "0"
        assert "VLLM_PRECOMPILED_WHEEL_LOCATION" not in env
        assert "VLLM_PRECOMPILED_WHEEL_COMMIT" not in env
