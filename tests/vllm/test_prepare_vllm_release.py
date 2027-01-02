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
    for lib_dir in ("lib", "lib64"):
        venv = tmp_path / f"venv_{lib_dir}"
        py = venv / "bin" / "python"
        py.parent.mkdir(parents=True)
        py.write_text("", encoding="utf-8")
        # Clean venv passes.
        release._check_no_shadowing_scripts_package(py)
        # Regular top-level scripts/__init__.py (as installed by verl) fails fast.
        shadow = venv / lib_dir / "python3.12" / "site-packages" / "scripts" / "__init__.py"
        shadow.parent.mkdir(parents=True)
        shadow.write_text("", encoding="utf-8")
        with pytest.raises(release.ReleaseBuildError, match="shadows"):
            release._check_no_shadowing_scripts_package(py)


def _fake_cli_env(tmp_path: Path) -> dict[str, str]:
    import os
    import subprocess

    fake_bin = tmp_path / "bin"
    fake_bin.mkdir(exist_ok=True)
    py3 = fake_bin / "python3"
    if not py3.exists():
        py3.symlink_to(sys.executable)
    if subprocess.run(["realpath", "-m", str(tmp_path)], capture_output=True, check=False).returncode != 0:
        rp = fake_bin / "realpath"
        rp.write_text(f"#!{sys.executable}\nimport os, sys\nprint(os.path.abspath(sys.argv[-1]))\n", encoding="utf-8")
        rp.chmod(0o755)
    return {**os.environ, "PATH": f"{fake_bin}:{os.environ.get('PATH', '')}"}


def test_docker_packaging_hygiene_and_env_check_scope(tmp_path):
    import subprocess

    dockerfile = (ROOT / "docker/Dockerfile").read_text(encoding="utf-8")
    assert "UV_CACHE_DIR=/tmp/invkernel_build_cache/uv" in dockerfile
    assert "CCACHE_DIR=/tmp/invkernel_build_cache/ccache" in dockerfile
    assert '--uv-cache-dir "${UV_CACHE_DIR}"' in dockerfile
    assert "/root/.cache/ccache" in dockerfile
    assert "third_party/flash-linear-attention" in dockerfile
    assert "safe.directory" in dockerfile
    assert "--check" in dockerfile and "--step env" in dockerfile
    # DEBIAN_FRONTEND must not leak into persistent ENV.
    env_block = dockerfile.split("ENV ", 1)[1].split("\n\n", 1)[0]
    assert "DEBIAN_FRONTEND" not in env_block

    dockerignore_lines = {
        line.strip()
        for line in (ROOT / ".dockerignore").read_text(encoding="utf-8").splitlines()
        if line.strip() and not line.strip().startswith("#")
    }
    for required in (
        "**/.env", "**/.env.*", "!**/.env.example", "**/.netrc",
        "**/*.pem", "**/*.key", "**/__pycache__", "**/*.py[cod]",
        "**/*.safetensors", "experiments/*/raw/", "/wandb/", "/outputs/",
        "/models/", "/checkpoints/", ".codegraph/",
    ):
        assert required in dockerignore_lines, f"Missing {required!r} in .dockerignore"
    # Root-anchored dirs must not accidentally mask tracked source/config subdirs.
    for unsafe in ("**/models/", "**/checkpoints/"):
        assert unsafe not in dockerignore_lines, f"Recursive {unsafe!r} in .dockerignore masks tracked subdirs"

    env = _fake_cli_env(tmp_path)
    # 1) Missing venv under --check --step env fails on Step 1 only (no Step 2/3).
    res = subprocess.run(
        ["bash", str(ROOT / "tools/init_rl_node.sh"), "--check", "--step", "env", "--venv", str(tmp_path / "missing")],
        cwd=ROOT, env=env, text=True, capture_output=True, check=False,
    )
    assert res.returncode == 1, f"unexpected rc={res.returncode} stderr={res.stderr}"
    assert "missing step(s): env" in res.stdout
    assert "Step 2 (assets)" not in res.stdout
    assert "Step 3 (precompile cache)" not in res.stdout

    # 2) Ready fake venv under --check --step env passes (rc=0) even without Step 2/3 assets/caches.
    fake_venv = tmp_path / "ready_venv"
    fake_py = fake_venv / "bin" / "python"
    fake_py.parent.mkdir(parents=True)
    fake_vllm = tmp_path / "fake_vllm"
    for rel, marker in {
        "vllm/compilation/backends.py": "FXGraphCacheMiss",
        "vllm/compilation/compiler_interface.py": "standalone-cache-scope-v2",
        "vllm/model_executor/models/gemma4.py": '@PluggableLayer.register("gemma4_decoder_layer")',
        "vllm/model_executor/models/gemma4_mm.py": '@PluggableLayer.register("gemma4_conditional_generation")',
        "vllm/multimodal/processing/context.py": "preserve_float32_fields",
        "vllm/v1/worker/gpu/sample/logprob.py": "is_exact_gemma4_candidate_active",
    }.items():
        p = fake_vllm / rel
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_text(marker + "\n", encoding="utf-8")
    fake_dg = tmp_path / "fake_dg"
    (fake_dg / "deep_gemm").mkdir(parents=True)
    (fake_dg / "deep_gemm" / "__init__.py").write_text("from .ops import bf16_gemm_nt\n", encoding="utf-8")
    fake_py.write_text(
        f"#!{sys.executable}\n"
        "import importlib.metadata as md, importlib.util as iu, pathlib, sys, types\n"
        "if len(sys.argv) >= 3 and sys.argv[1] == '-c':\n"
        "    print('3.12')\n"
        "    raise SystemExit(0)\n"
        "versions = {\n"
        "    'torch': '2.14.0', 'transformers': '5.27.1', 'vllm': '0.35.0+batchinvariant1',\n"
        "    'verl': '0.10.0', 'veomni': '0.1.15', 'TransferQueue': '0.1.12', 'liger-kernel': '0.8.5',\n"
        "    'triton': '3.8.0', 'flash-attn-4': '4.0.0b39', 'nvidia-cutlass-dsl': '4.8.0',\n"
        "    'quack-kernels': '0.6.5', 'deep-gemm': '2.6.1+local', 'invariant-kernel': '0.2.0',\n"
        "    'flash-linear-attention': '0.4.0',\n"
        "}\n"
        "class _Dist:\n"
        "    def __init__(self, root, files=()): self._root, self.files = pathlib.Path(root), files\n"
        "    def locate_file(self, rel): return self._root / rel\n"
        "md.version = lambda n: versions[n]\n"
        f"md.distribution = lambda n: _Dist({str(fake_dg)!r}, ['deep_gemm/deep_gemm_cpp.so']) if n == 'deep-gemm' else _Dist({str(fake_vllm)!r})\n"
        "md.entry_points = lambda group=None: [types.SimpleNamespace(name='invariant_kernel')]\n"
        "iu.find_spec = lambda name: object() if name == 'fla.modules' else None\n"
        "dg_mod = types.ModuleType('deep_gemm'); dg_mod.bf16_gemm_nt = lambda *a, **k: None\n"
        "sys.modules['deep_gemm'] = dg_mod\n"
        "sys.modules['invariant_kernel'] = types.ModuleType('invariant_kernel')\n"
        "code = sys.stdin.read()\n"
        "sys.argv = ['-', *sys.argv[2:]]\n"
        "exec(compile(code, '<fake-check>', 'exec'), {'__name__': '__main__'})\n",
        encoding="utf-8",
    )
    fake_py.chmod(0o755)

    for extra_args, expected_phrase in (
        ([], "CHECK PASSED: environment"),
        (["--kernels-only"], "CHECK PASSED: standalone [kernels]"),
    ):
        ok = subprocess.run(
            ["bash", str(ROOT / "tools/init_rl_node.sh"), "--check", "--step", "env",
             "--venv", str(fake_venv), *extra_args],
            cwd=ROOT, env=env, text=True, capture_output=True, check=False,
        )
        assert ok.returncode == 0, f"extra={extra_args} rc={ok.returncode}\n{ok.stdout}\n{ok.stderr}"
        assert expected_phrase in ok.stdout
        assert "import deep_gemm (bf16_gemm_nt present)" in ok.stdout
        assert "Step 2 (assets)" not in ok.stdout


def test_verify_kernels_only_packages_static_libcuda_fallback(tmp_path):
    import re
    import shlex
    import subprocess

    text = (ROOT / "tools/init_rl_node.sh").read_text(encoding="utf-8")
    match = re.search(r"^verify_kernels_only_packages\(\)\s*\{.*?\nPY\n\}", text, flags=re.MULTILINE | re.DOTALL)
    assert match is not None

    dg_root = tmp_path / "dg"
    (dg_root / "deep_gemm").mkdir(parents=True)
    init_py = dg_root / "deep_gemm" / "__init__.py"

    fake_py = tmp_path / "fake_py"
    fake_py.write_text(
        f"#!{sys.executable}\n"
        "import builtins, importlib.metadata as md, os, pathlib, sys, types\n"
        "versions = {\n"
        "    'torch': '2.14.0', 'triton': '3.8.0', 'flash-attn-4': '4.0.0b39',\n"
        "    'nvidia-cutlass-dsl': '4.8.0', 'quack-kernels': '0.6.5',\n"
        "    'deep-gemm': '2.6.1+local', 'invariant-kernel': '0.2.0',\n"
        "}\n"
        "md.version = lambda n: versions[n]\n"
        "class _Dist:\n"
        "    def __init__(self):\n"
        "        self.files = ['deep_gemm/deep_gemm_cpp.so'] if os.environ.get('HAS_SO') == '1' else ['deep_gemm/__init__.py']\n"
        "    def locate_file(self, rel): return pathlib.Path(os.environ['DG_ROOT']) / rel\n"
        "md.distribution = lambda n: _Dist()\n"
        "sys.modules['invariant_kernel'] = types.ModuleType('invariant_kernel')\n"
        "real_import = builtins.__import__\n"
        "def _fake_import(name, *a, **k):\n"
        "    if name == 'deep_gemm':\n"
        "        mode = os.environ['DG_MODE']\n"
        "        if mode == 'libcuda': raise OSError('libcuda.so.1: cannot open shared object file')\n"
        "        if mode == 'other_err': raise ImportError('No module named deep_gemm')\n"
        "    return real_import(name, *a, **k)\n"
        "builtins.__import__ = _fake_import\n"
        "code = sys.stdin.read()\n"
        "sys.argv = ['-', *sys.argv[2:]]\n"
        "exec(compile(code, '<verify_kernels_only_packages>', 'exec'), {'__name__': '__main__'})\n",
        encoding="utf-8",
    )
    fake_py.chmod(0o755)

    def _run(mode: str, has_so: str, init_src: str, skip_shared: str = "0"):
        init_py.write_text(init_src, encoding="utf-8")
        probe = (
            "set -euo pipefail\n"
            f"env_python={shlex.quote(str(fake_py))}\n"
            "pinned_torch=2.14.0\n"
            f"{match.group(0)}\n"
            f"verify_kernels_only_packages {skip_shared}\n"
        )
        env = {**_fake_cli_env(tmp_path), "DG_ROOT": str(dg_root), "DG_MODE": mode, "HAS_SO": has_so}
        return subprocess.run(["bash", "-c", probe], cwd=ROOT, env=env, text=True, capture_output=True, check=False)

    # 1) GPU-less libcuda.so error with valid .so + bf16_gemm_nt passes via static fallback.
    r_ok = _run("libcuda", "1", "from .ops import bf16_gemm_nt\n")
    assert r_ok.returncode == 0, r_ok.stdout + r_ok.stderr
    assert "no libcuda driver; static check" in r_ok.stdout
    assert "package torch==2.14.0" in r_ok.stdout

    # 2) skip_shared=1 omits duplicate torch metadata line while keeping core kernel & deep_gemm checks.
    r_skip = _run("libcuda", "1", "from .ops import bf16_gemm_nt\n", skip_shared="1")
    assert r_skip.returncode == 0, r_skip.stdout + r_skip.stderr
    assert "package torch==" not in r_skip.stdout
    assert "package triton==3.8.0" in r_skip.stdout
    assert "no libcuda driver; static check" in r_skip.stdout

    # 3) Missing .so extension fails static check.
    r_no_so = _run("libcuda", "0", "from .ops import bf16_gemm_nt\n")
    assert r_no_so.returncode == 1
    assert "incomplete under static check (ext=False, bf16_gemm_nt=True)" in r_no_so.stdout

    # 4) Missing bf16_gemm_nt fails static check.
    r_no_sym = _run("libcuda", "1", "# stock deep_gemm\n")
    assert r_no_sym.returncode == 1
    assert "incomplete under static check (ext=True, bf16_gemm_nt=False)" in r_no_sym.stdout

    # 5) Non-libcuda ImportError fails closed without static fallback.
    r_err = _run("other_err", "1", "from .ops import bf16_gemm_nt\n")
    assert r_err.returncode == 1
    assert "import deep_gemm failed" in r_err.stdout
    assert "static check" not in r_err.stdout


def test_vllm_lock_arch_lookup_and_deferred_verl_dry_run(tmp_path):
    import re
    import subprocess
    import tomllib

    text = (ROOT / "tools/init_rl_node.sh").read_text(encoding="utf-8")
    # Extract the vLLM arch wheel lookup snippet from init_rl_node.sh and run it against real uv.lock.
    snippets = re.findall(
        r'"\$(?:lock_probe_py|env_python)" - "\$repo_root/uv\.lock" "\$pinned_vllm" <<\'PY\'\n(.*?)\nPY',
        text,
        flags=re.DOTALL,
    )
    assert len(snippets) == 2
    assert snippets[0] == snippets[1]
    provenance = tomllib.loads((ROOT / "provenance/sources.toml").read_text(encoding="utf-8"))
    pinned_vllm = provenance["upstream"]["vllm"]["version"]

    for machine, expected_arch in (("x86_64", "x86_64"), ("amd64", "x86_64"), ("aarch64", "aarch64"), ("arm64", "aarch64")):
        harness = (
            "import platform\n"
            f"platform.machine = lambda: {machine!r}\n"
            + snippets[0]
        )
        res = subprocess.run(
            [sys.executable, "-c", harness, str(ROOT / "uv.lock"), pinned_vllm],
            text=True, capture_output=True, check=False,
        )
        assert res.returncode == 0, f"machine={machine} stderr={res.stderr}"
        assert f"manylinux_2_28_{expected_arch}.whl" in res.stdout

    bad = subprocess.run(
        [sys.executable, "-c", "import platform\nplatform.machine = lambda: 'riscv64'\n" + snippets[0],
         str(ROOT / "uv.lock"), pinned_vllm],
        text=True, capture_output=True, check=False,
    )
    assert bad.returncode != 0
    assert "unsupported architecture" in bad.stderr

    # --step env --vllm-source-build --dry-run must defer verl install past prepare_vllm_release.py.
    dry = subprocess.run(
        ["bash", str(ROOT / "tools/init_rl_node.sh"), "--step", "env", "--vllm-source-build", "--dry-run",
         "--venv", str(tmp_path / "venv"), "--cache-root", str(tmp_path / "cache")],
        cwd=ROOT, env=_fake_cli_env(tmp_path), text=True, capture_output=True, check=False,
    )
    assert dry.returncode == 0, f"rc={dry.returncode}\n{dry.stdout}\n{dry.stderr}"
    assert "--no-install-package vllm" in dry.stdout
    assert "--no-install-package verl" in dry.stdout
    assert "[dry-run] install locked verl==" in dry.stdout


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
