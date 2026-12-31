#!/usr/bin/env python3
# Copyright (c) 2026 ByteDance Ltd. and/or its affiliates
# SPDX-License-Identifier: MIT

"""Build the pinned public vLLM candidate and its external kernel wheel.

The build interpreter is expected to come from an already frozen golden ABI
environment.  This tool never resolves or upgrades that environment: optional
installation is deliberately ``--no-deps`` and therefore cannot rewrite the
golden lock or select a new transitive dependency graph.

Omit --vllm-base-wheel to compile the pinned patched source with that
environment's toolchain. Supplying a same-revision official wheel only opts in
to reusing compiled extensions; it is not needed to apply or ship the patches.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import re
import subprocess
import sys
import tomllib
import time
import tempfile
from pathlib import Path
from typing import Any

_REPO_ROOT = Path(__file__).resolve().parents[2]
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

from tools._common import find_repo_root, sha256_file as _sha256  # noqa: E402


ROOT = find_repo_root(__file__)
PATCH_MANIFEST = ROOT / "patches" / "manifest.toml"
PROVENANCE = ROOT / "provenance" / "sources.toml"
VLLM_LOCAL_VERSION = "0.35.0+batchinvariant1"
_COMMAND_LOG_DIR: Path | None = None
_COMMAND_INDEX = 0


class ReleaseBuildError(RuntimeError):
    """A fail-closed source, patch, or build error."""


def _run(
    command: list[str],
    *,
    cwd: Path | None = None,
    env: dict[str, str] | None = None,
) -> str:
    global _COMMAND_INDEX
    if _COMMAND_LOG_DIR is not None:
        _COMMAND_INDEX += 1
        stem = _COMMAND_LOG_DIR / f"{_COMMAND_INDEX:03d}"
        effective_env = os.environ if env is None else env
        recorded_env = {
            key: effective_env[key] for key in (
                "CUDA_HOME", "CUDA_PATH", "CUDACXX", "CC", "CXX", "PATH",
                "TORCH_CUDA_ARCH_LIST", "VLLM_TARGET_DEVICE", "MAX_JOBS", "NVCC_THREADS",
                "CMAKE_BUILD_TYPE", "CMAKE_ARGS", "VLLM_USE_PRECOMPILED",
                "VLLM_USE_PRECOMPILED_RUST", "VLLM_PRECOMPILED_WHEEL_LOCATION",
                "SETUPTOOLS_SCM_PRETEND_VERSION", "DG_FORCE_BUILD", "DG_USE_LOCAL_VERSION",
            ) if key in effective_env
        }
        record = dict(command=command, cwd=str(cwd or Path.cwd()),
                      environment=recorded_env, started_unix=time.time())
        stem.with_suffix(".json").write_text(json.dumps(record, indent=2) + "\n")
        print(f"[release-build] {stem.name}: {' '.join(command)}", flush=True)
        with stem.with_suffix(".log").open("w") as log:
            result = subprocess.run(command, cwd=cwd, env=env, check=False,
                                    stdout=log, stderr=subprocess.STDOUT, text=True)
        record.update(returncode=result.returncode, finished_unix=time.time())
        stem.with_suffix(".json").write_text(json.dumps(record, indent=2) + "\n")
        output = stem.with_suffix(".log").read_text()
        if result.returncode:
            raise ReleaseBuildError(
                f"command failed ({result.returncode}); full log: {stem}.log\n{output[-16000:]}")
        return output.strip()
    result = subprocess.run(
        command,
        cwd=cwd,
        env=env,
        check=False,
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
        text=True,
    )
    if result.returncode:
        raise ReleaseBuildError(
            f"command failed ({result.returncode}): {' '.join(command)}\n"
            f"{result.stdout.rstrip()}"
        )
    return result.stdout.strip()


def _full_revision(value: object, *, label: str) -> str:
    revision = str(value)
    if len(revision) != 40 or any(char not in "0123456789abcdef" for char in revision):
        raise ReleaseBuildError(f"{label} must be a full lowercase Git revision")
    return revision


def _new_directory(path: Path, *, label: str) -> Path:
    path = path.resolve()
    if path.exists() and any(path.iterdir()):
        raise ReleaseBuildError(f"{label} must be absent or empty: {path}")
    path.mkdir(parents=True, exist_ok=True)
    return path


def _series(name: str) -> dict[str, Any]:
    manifest = tomllib.loads(PATCH_MANIFEST.read_text(encoding="utf-8"))
    matches = [entry for entry in manifest["series"] if entry["name"] == name]
    if len(matches) != 1:
        raise ReleaseBuildError(f"expected exactly one {name!r} patch series")
    return matches[0]


def _check_no_shadowing_scripts_package(python: Path) -> None:
    """Fail fast before a 20+ min vLLM source build if site-packages/scripts shadows DeepGEMM."""
    venv_root = python.parent.parent
    for init_py in sorted(venv_root.glob("lib*/python*/site-packages/scripts/__init__.py")):
        raise ReleaseBuildError(
            f"top-level regular package '{init_py}' (typically from verl) shadows "
            "vLLM's vendored DeepGEMM `scripts/` namespace directory during "
            "--no-build-isolation source builds; uninstall/defer verl before building "
            "vLLM (tools/init_rl_node.sh --vllm-source-build handles this automatically)."
        )


def _prepare_vllm(
    work_root: Path,
    python: Path,
    wheel_dir: Path,
    base_wheel: Path | None,
) -> Path:
    series = _series("vllm")
    revision = _full_revision(series["revision"], label="vLLM revision")
    patch_root = PATCH_MANIFEST.parent / str(series["directory"])
    patches = sorted(patch_root.glob("*.patch"))
    if base_wheel is not None:
        _verify_python_only_patches(patches)
    else:
        _check_no_shadowing_scripts_package(python)
    source = work_root / "vllm"
    _run(["git", "clone", str(series["upstream"]), str(source)])
    _run(["git", "checkout", "--detach", revision], cwd=source)
    _run(
        [
            str(python),
            str(ROOT / "tools" / "release" / "check_patch_series.py"),
            "--series",
            "vllm",
            "--source",
            str(source),
        ]
    )

    for patch in patches:
        _run(
            [
                "git",
                "apply",
                "--whitespace=error-all",
                str(patch.resolve()),
            ],
            cwd=source,
        )
    _run(["git", "diff", "--check"], cwd=source)

    env = dict(os.environ)
    env["SETUPTOOLS_SCM_PRETEND_VERSION"] = VLLM_LOCAL_VERSION
    # Build the patched source by default. Reusing matching compiled extensions
    # is an explicit accelerator, never a prerequisite for shipping patches.
    for name in (
        "VLLM_USE_PRECOMPILED", "VLLM_USE_PRECOMPILED_RUST", "VLLM_PRECOMPILED_WHEEL_COMMIT",
        "VLLM_PRECOMPILED_WHEEL_LOCATION",
    ):
        env.pop(name, None)
    if base_wheel is not None:
        env.update(
            VLLM_PRECOMPILED_WHEEL_COMMIT=revision,
            VLLM_PRECOMPILED_WHEEL_LOCATION=str(base_wheel),
            VLLM_USE_PRECOMPILED="1",
        )
    else:
        env["VLLM_USE_PRECOMPILED"] = "0"
        env["VLLM_USE_PRECOMPILED_RUST"] = "0"
    _run(
        [
            "uv",
            "build",
            "--wheel",
            "--no-build-isolation",
            "--python",
            str(python),
            "--out-dir",
            str(wheel_dir),
            str(source),
        ],
        env=env,
    )
    return source


def _verify_python_only_patches(patches):
    """Do not reuse native extensions after an unreviewed native/build change."""
    for patch in patches:
        pairs = re.findall(r"^diff --git a/(\S+) b/(\S+)$", patch.read_text(), re.MULTILINE)
        if not pairs or any(not path.startswith("vllm/") or not path.endswith(".py")
                            for pair in pairs for path in pair):
            raise ReleaseBuildError(
                f"official precompiled extensions require Python-only vllm/ patches: {patch.name}; "
                "use an explicit source build for native/build changes")


def _prepare_deep_gemm(work_root: Path, python: Path, wheel_dir: Path) -> Path:
    provenance = tomllib.loads(PROVENANCE.read_text(encoding="utf-8"))
    source_record = provenance["upstream"]["deep_gemm"]
    series = _series("deep_gemm")
    revision = _full_revision(series["revision"], label="DeepGEMM revision")
    if revision != _full_revision(
        source_record["revision"], label="DeepGEMM provenance revision"
    ):
        raise ReleaseBuildError(
            "DeepGEMM patch manifest and provenance revisions differ"
        )
    if str(series["upstream"]) != str(source_record["repository"]):
        raise ReleaseBuildError(
            "DeepGEMM patch manifest and provenance repositories differ"
        )
    source = work_root / "DeepGEMM"
    # Clone without submodules and initialize them only after detaching to the
    # pinned revision. A recursive clone checks out the submodules of upstream
    # HEAD, and any submodule added after the pinned revision then remains as an
    # untracked directory that fails the patch-series cleanliness check.
    _run(
        [
            "git",
            "clone",
            str(source_record["repository"]),
            str(source),
        ]
    )
    _run(["git", "checkout", "--detach", revision], cwd=source)
    _run(["git", "submodule", "update", "--init", "--recursive"], cwd=source)
    actual = _run(["git", "rev-parse", "HEAD"], cwd=source)
    if actual != revision:
        raise ReleaseBuildError(f"DeepGEMM checkout mismatch: {actual}")

    _run(
        [
            str(python),
            str(ROOT / "tools" / "release" / "check_patch_series.py"),
            "--series",
            "deep_gemm",
            "--source",
            str(source),
        ]
    )
    patch_root = PATCH_MANIFEST.parent / str(series["directory"])
    patches = sorted(patch_root.glob("*.patch"))
    for patch in patches:
        _run(
            [
                "git",
                "apply",
                "--whitespace=error-all",
                str(patch.resolve()),
            ],
            cwd=source,
        )
    _run(["git", "diff", "--check"], cwd=source)

    env = dict(os.environ)
    env.update({"DG_FORCE_BUILD": "1", "DG_USE_LOCAL_VERSION": "1"})
    _run(
        [
            "uv",
            "build",
            "--wheel",
            "--no-build-isolation",
            "--python",
            str(python),
            "--out-dir",
            str(wheel_dir),
            str(source),
        ],
        env=env,
    )
    return source


def _build_project(python: Path, wheel_dir: Path) -> None:
    _run(
        [
            "uv",
            "build",
            "--wheel",
            "--no-build-isolation",
            "--python",
            str(python),
            "--out-dir",
            str(wheel_dir),
            str(ROOT),
        ]
    )


def _resume_vllm_stage(work_root: Path, wheel_dir: Path, digest: str) -> Path:
    """Reuse only a verified completed source-build stage, retaining failures."""
    source = work_root / "vllm"
    wheels = list(wheel_dir.glob("vllm-*.whl"))
    if len(wheels) != 1 or _sha256(wheels[0]) != digest:
        raise ReleaseBuildError("completed vLLM wheel is missing or its digest differs")
    completed = []
    for path in (work_root / "command-logs").glob("*.json"):
        record = json.loads(path.read_text())
        command = record.get("command", [])
        if (command[:2] == ["uv", "build"] and command[-1:] == [str(source)]
                and record.get("returncode") == 0
                and record.get("environment", {}).get("VLLM_USE_PRECOMPILED") == "0"):
            completed.append(path)
    if not completed:
        raise ReleaseBuildError("no successful full-source vLLM command receipt to resume")
    series = _series("vllm")
    if _run(["git", "rev-parse", "HEAD"], cwd=source) != series["revision"]:
        raise ReleaseBuildError("completed vLLM source revision differs")
    # Compare the worktree with exactly HEAD + today's ordered patch series,
    # using a disposable index. Never reset or modify the completed source.
    with tempfile.TemporaryDirectory(prefix="release-resume-index-") as temporary:
        env = dict(os.environ, GIT_INDEX_FILE=str(Path(temporary) / "index"))
        _run(["git", "read-tree", "HEAD"], cwd=source, env=env)
        for patch in sorted((PATCH_MANIFEST.parent / series["directory"]).glob("*.patch")):
            _run(["git", "apply", "--cached", "--whitespace=error-all", str(patch)], cwd=source, env=env)
        _run(["git", "diff", "--exit-code"], cwd=source, env=env)
    previous = work_root / "DeepGEMM"
    if previous.exists():
        if _run(["git", "rev-parse", "HEAD"], cwd=previous) != _series("deep_gemm")["revision"]:
            raise ReleaseBuildError("refusing to move an unrelated DeepGEMM checkout")
        retained = work_root / f"DeepGEMM.failed-{_COMMAND_INDEX:03d}"
        if retained.exists():
            raise ReleaseBuildError("failed-stage retention target already exists")
        previous.rename(retained)
        print(f"[release-build] retained failed source at {retained}", flush=True)
    if any(path.name != wheels[0].name for path in wheel_dir.glob("*.whl")):
        raise ReleaseBuildError("resume expects only the completed vLLM wheel")
    return source


def _artifact_manifest(
    *,
    python: Path,
    work_root: Path,
    wheel_dir: Path,
    vllm_base_wheel: Path | None,
    vllm_source: Path,
    deep_gemm_source: Path,
) -> dict[str, Any]:
    artifacts = [
        {
            "filename": path.name,
            "sha256": _sha256(path),
            "size": path.stat().st_size,
        }
        for path in sorted(wheel_dir.glob("*.whl"))
    ]
    return {
        "schema_version": 1,
        "admission": False,
        "build_interpreter": {
            "name": python.name,
            "version": _run([str(python), "--version"]),
        },
        "work_root": work_root.name,
        "sources": {
            "vllm": _run(["git", "rev-parse", "HEAD"], cwd=vllm_source),
            "deep_gemm": _run(["git", "rev-parse", "HEAD"], cwd=deep_gemm_source),
        },
        "patches": {
            name: [
                {
                    "filename": path.name,
                    "sha256": _sha256(path),
                    "size": path.stat().st_size,
                }
                for path in sorted(
                    (PATCH_MANIFEST.parent / str(_series(name)["directory"])).glob(
                        "*.patch"
                    )
                )
            ]
            for name in ("vllm", "deep_gemm")
        },
        "vllm_build_mode": "source" if vllm_base_wheel is None else "precompiled",
        "vllm_base_wheel": None if vllm_base_wheel is None else {
            "filename": vllm_base_wheel.name,
            "sha256": _sha256(vllm_base_wheel),
            "size": vllm_base_wheel.stat().st_size,
        },
        "artifacts": artifacts,
    }


def _parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--python",
        required=True,
        type=Path,
        help="Python interpreter from the frozen golden ABI environment",
    )
    parser.add_argument(
        "--vllm-base-wheel",
        type=Path,
        help=("optional immutable official wheel supplying same-revision extensions; "
              "omit to compile patched source with the frozen CUDA/ABI toolchain"),
    )
    parser.add_argument(
        "--work-root",
        required=True,
        type=Path,
        help="absent or empty build workspace",
    )
    parser.add_argument(
        "--wheel-dir",
        required=True,
        type=Path,
        help="absent or empty artifact directory",
    )
    parser.add_argument(
        "--install-python",
        type=Path,
        help="optionally install all built wheels non-editably with --no-deps",
    )
    parser.add_argument(
        "--output-manifest",
        type=Path,
        help="write artifact names and SHA256 digests as JSON",
    )
    parser.add_argument("--resume-vllm-wheel-sha256", help="resume a completed logged source-build stage with this exact wheel digest")
    return parser.parse_args()


def main() -> int:
    global _COMMAND_LOG_DIR, _COMMAND_INDEX
    args = _parse_args()
    try:
        # Preserve the executable path inside a virtual environment. Resolving
        # the symlink points at uv's base interpreter and silently discards the
        # selected environment's build dependencies.
        python = Path(os.path.abspath(args.python))
        if not python.is_file():
            raise ReleaseBuildError(f"build interpreter is not a file: {python}")
        vllm_base_wheel = (
            args.vllm_base_wheel.resolve() if args.vllm_base_wheel is not None else None
        )
        if vllm_base_wheel is not None and (
            not vllm_base_wheel.is_file() or vllm_base_wheel.suffix != ".whl"
        ):
            raise ReleaseBuildError(
                f"--vllm-base-wheel must be an existing wheel: {vllm_base_wheel}"
            )
        if args.resume_vllm_wheel_sha256 and vllm_base_wheel is not None:
            raise ReleaseBuildError("source-stage resume cannot use a precompiled base wheel")
        work_root = (args.work_root.resolve() if args.resume_vllm_wheel_sha256
                     else _new_directory(args.work_root, label="--work-root"))
        _COMMAND_LOG_DIR = work_root / "command-logs"
        _COMMAND_LOG_DIR.mkdir(exist_ok=bool(args.resume_vllm_wheel_sha256))
        _COMMAND_INDEX = max((int(path.stem) for path in _COMMAND_LOG_DIR.glob("*.json")), default=0)
        wheel_dir = (args.wheel_dir.resolve() if args.resume_vllm_wheel_sha256
                     else _new_directory(args.wheel_dir, label="--wheel-dir"))
        vllm_source = (_resume_vllm_stage(work_root, wheel_dir, args.resume_vllm_wheel_sha256)
                       if args.resume_vllm_wheel_sha256 else
                       _prepare_vllm(work_root, python, wheel_dir, vllm_base_wheel))
        deep_gemm_source = _prepare_deep_gemm(work_root, python, wheel_dir)
        _build_project(python, wheel_dir)

        wheels = sorted(wheel_dir.glob("*.whl"))
        if len(wheels) != 3:
            raise ReleaseBuildError(f"expected three wheels, found {len(wheels)}")
        if args.install_python is not None:
            install_python = Path(os.path.abspath(args.install_python))
            _run(
                [
                    "uv",
                    "pip",
                    "install",
                    "--python",
                    str(install_python),
                    "--reinstall",
                    "--no-deps",
                    *(str(path) for path in wheels),
                ]
            )

        manifest = _artifact_manifest(
            python=python,
            work_root=work_root,
            wheel_dir=wheel_dir,
            vllm_base_wheel=vllm_base_wheel,
            vllm_source=vllm_source,
            deep_gemm_source=deep_gemm_source,
        )
        rendered = json.dumps(manifest, indent=2, sort_keys=True) + "\n"
        if args.output_manifest is not None:
            args.output_manifest.write_text(rendered, encoding="utf-8")
        print(rendered, end="")
    except (OSError, ReleaseBuildError, tomllib.TOMLDecodeError) as error:
        print(f"release build failed: {error}", file=sys.stderr)
        return 2
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
