# Copyright (c) 2026 ByteDance Ltd. and/or its affiliates
# SPDX-License-Identifier: MIT

"""Zero-hardcode CPU contract guards for standalone GPU launcher hygiene (Defense #5).

Verifies:
1. Every standalone GPU launcher at ``tools/*.py`` invokes the shared
   ``sanitize_single_node_nccl_and_alloc_env`` helper before GPU execution.
2. Every standalone GPU launcher at ``tools/*.py`` that spawns subprocesses via
   ``subprocess.run`` extracts errors through ``extract_subprocess_error`` and
   never blindly slices ``stderr``/``stdout`` (e.g. ``[-1000:]``, ``[:1500]``).
3. ``sanitize_single_node_nccl_and_alloc_env`` drops missing
   ``NCCL_TUNER_CONFIG_PATH``, unsets ``NCCL_NET=gIB`` on single-node hosts
   lacking ``libnccl-net*.so*``, and strips ``expandable_segments:True`` from
   both ``PYTORCH_CUDA_ALLOC_CONF`` and ``PYTORCH_ALLOC_CONF``.
4. ``extract_subprocess_error`` persists full combined output to a sibling
   ``.stderr.log`` and preserves complete Python tracebacks (including vLLM V1
   ``EngineCore`` root causes behind wrapper exceptions and interleaved
   ``torchrun`` rank tracebacks).
"""

from __future__ import annotations

import ast
from pathlib import Path

import pytest

from _abi.ast_walkers import parse_ast as _parse_ast
from _shared.loaders import REPO_ROOT, read_text_cached as _read_text
from tools._common import (
    assert_package_from_repo,
    extract_subprocess_error,
    pin_local_rank_ib_hca,
    prepend_repo_pythonpath,
    sanitize_single_node_nccl_and_alloc_env,
)

TOOLS_ROOT = REPO_ROOT / "tools"
STANDALONE_GPU_LAUNCHERS: tuple[str, ...] = (
    "bench_veomni_train_standalone.py",
    "bench_vllm_standalone.py",
    "precompile_kernels.py",
)


def _iter_standalone_gpu_launchers() -> list[Path]:
    """Discover standalone GPU entrypoints at ``tools/*.py`` (incl. the 3 canonical tools)."""
    discovered: list[Path] = []
    for py_path in sorted(TOOLS_ROOT.glob("*.py")):
        if py_path.name.startswith("_"):
            continue
        text = _read_text(py_path)
        if py_path.name in STANDALONE_GPU_LAUNCHERS or (
            "def main(" in text
            and ("torch.cuda" in text or "CUDA_VISIBLE_DEVICES" in text)
        ):
            discovered.append(py_path)
    return discovered


def _called_function_names(tree: ast.AST) -> set[str]:
    names: set[str] = set()
    for node in ast.walk(tree):
        if not isinstance(node, ast.Call):
            continue
        func = node.func
        if isinstance(func, ast.Name):
            names.add(func.id)
        elif isinstance(func, ast.Attribute):
            names.add(func.attr)
    return names


def _uses_subprocess_run(tree: ast.AST) -> bool:
    for node in ast.walk(tree):
        if isinstance(node, ast.Call) and isinstance(node.func, ast.Attribute):
            if (
                isinstance(node.func.value, ast.Name)
                and node.func.value.id == "subprocess"
                and node.func.attr == "run"
            ):
                return True
    return False


def _find_blind_stderr_slices(py_path: Path, tree: ast.AST) -> list[str]:
    """Flag blind tail/head slicing of ``proc.stderr`` / ``proc.stdout``."""
    violations: list[str] = []
    rel = py_path.relative_to(REPO_ROOT).as_posix()
    for node in ast.walk(tree):
        if not isinstance(node, ast.Subscript) or not isinstance(node.slice, ast.Slice):
            continue
        # Inspect whether the sliced expression reads `.stderr` or `.stdout`
        # (or a local derived directly from `proc.stderr` / `proc.stdout`).
        expr_attrs = {
            sub.attr
            for sub in ast.walk(node.value)
            if isinstance(sub, ast.Attribute) and sub.attr in ("stderr", "stdout")
        }
        if not expr_attrs:
            continue
        violations.append(
            f"{rel}:{node.lineno}: blind slice on {sorted(expr_attrs)} "
            "(use tools._common.extract_subprocess_error instead)"
        )
    return violations


class TestStandaloneLauncherHygieneContract:
    def test_all_standalone_gpu_launchers_sanitize_env_and_extract_tracebacks(self) -> None:
        launchers = _iter_standalone_gpu_launchers()
        launcher_names = {p.name for p in launchers}
        for required in STANDALONE_GPU_LAUNCHERS:
            assert required in launcher_names, f"Missing expected GPU launcher tools/{required}"

        missing_sanitizer: list[str] = []
        missing_extractor: list[str] = []
        blind_slices: list[str] = []

        for py_path in launchers:
            rel = py_path.relative_to(REPO_ROOT).as_posix()
            tree = _parse_ast(py_path)
            calls = _called_function_names(tree)
            if "sanitize_single_node_nccl_and_alloc_env" not in calls:
                missing_sanitizer.append(
                    f"{rel}: must call tools._common.sanitize_single_node_nccl_and_alloc_env"
                )
            if _uses_subprocess_run(tree):
                if "extract_subprocess_error" not in calls:
                    missing_extractor.append(
                        f"{rel}: calls subprocess.run without tools._common.extract_subprocess_error"
                    )
                blind_slices.extend(_find_blind_stderr_slices(py_path, tree))

        assert not missing_sanitizer, "\n".join(missing_sanitizer)
        assert not missing_extractor, "\n".join(missing_extractor)
        assert not blind_slices, "\n".join(blind_slices)

    def test_sanitize_env_scrubs_gib_missing_tuner_and_expandable_segments(
        self,
        tmp_path: Path,
    ) -> None:
        missing_tuner = str(tmp_path / "does_not_exist.txtpb")
        env = {
            "NCCL_NET": "gIB",
            "NCCL_TUNER_CONFIG_PATH": missing_tuner,
            "LD_LIBRARY_PATH": str(tmp_path / "empty_lib"),
            "PYTORCH_CUDA_ALLOC_CONF": "max_split_size_mb:512,expandable_segments:True,garbage_collection_threshold:0.8",
            "PYTORCH_ALLOC_CONF": "expandable_segments:true",
            "KEEP_ME": "1",
        }
        returned = sanitize_single_node_nccl_and_alloc_env(env, nnodes=1)
        assert returned is env
        assert "NCCL_NET" not in env
        assert "NCCL_TUNER_CONFIG_PATH" not in env
        assert env["PYTORCH_CUDA_ALLOC_CONF"] == "max_split_size_mb:512,garbage_collection_threshold:0.8"
        assert "PYTORCH_ALLOC_CONF" not in env
        assert env["KEEP_ME"] == "1"

        # Existing tuner file, multi-node gIB, existing libnccl-net.so, and expandable_segments:False are preserved.
        existing_tuner = tmp_path / "tuner.txtpb"
        existing_tuner.write_text("# tuner\n", encoding="utf-8")
        env_multi = {
            "NCCL_NET": "gIB",
            "NCCL_TUNER_CONFIG_PATH": str(existing_tuner),
            "PYTORCH_CUDA_ALLOC_CONF": "expandable_segments:False",
        }
        sanitize_single_node_nccl_and_alloc_env(env_multi, nnodes=4)
        assert env_multi["NCCL_NET"] == "gIB"
        assert env_multi["NCCL_TUNER_CONFIG_PATH"] == str(existing_tuner)
        assert env_multi["PYTORCH_CUDA_ALLOC_CONF"] == "expandable_segments:False"

        # Single-node with an installed libnccl-net.so keeps NCCL_NET=gIB.
        lib_dir = tmp_path / "lib64"
        lib_dir.mkdir()
        (lib_dir / "libnccl-net.so").write_bytes(b"")
        env_with_plugin = {
            "NCCL_NET": "gIB",
            "LD_LIBRARY_PATH": str(lib_dir),
            "PYTORCH_ALLOC_CONF": "expandable_segments:1,roundup_power2_divisions:16",
        }
        sanitize_single_node_nccl_and_alloc_env(env_with_plugin, nnodes=1)
        assert env_with_plugin["NCCL_NET"] == "gIB"
        assert env_with_plugin["PYTORCH_ALLOC_CONF"] == "roundup_power2_divisions:16"

    def test_pin_local_rank_ib_hca_1to1_and_guards(self, tmp_path: Path) -> None:
        ib_root = tmp_path / "infiniband"
        for i in range(8):
            st = ib_root / f"mlx5_{i}" / "ports" / "1" / "state"
            st.parent.mkdir(parents=True)
            st.write_text("4: ACTIVE\n", encoding="utf-8")

        # Multi-node EP=8 with generic prefix "mlx5" pins each GPU 1:1 to mlx5_0..7.
        for r in range(8):
            env = {"NCCL_IB_HCA": "mlx5", "CUDA_VISIBLE_DEVICES": "0,1,2,3,4,5,6,7"}
            chosen = pin_local_rank_ib_hca(
                env, local_rank=r, local_world_size=8, nnodes=4, ep_size=8, ib_root=ib_root
            )
            assert chosen == f"mlx5_{r}"
            assert env["NCCL_IB_HCA"] == f"mlx5_{r}"
            assert env["NCCL_MIN_NCHANNELS"] == "8"
            assert env["NCCL_IB_QPS_PER_CONNECTION"] == "8"

        # Full-node comma-separated HCA list (common on non-GCP RDMA clusters) also pins 1:1.
        full_list = ",".join(f"mlx5_{i}:1" for i in range(8))
        env_list = {"NCCL_IB_HCA": f"={full_list}"}
        chosen_list = pin_local_rank_ib_hca(
            env_list, local_rank=5, local_world_size=8, nnodes=4, ep_size=8, ib_root=ib_root
        )
        assert chosen_list == "=mlx5_5:1"
        assert env_list["NCCL_IB_HCA"] == "=mlx5_5:1"

        # Respects explicit per-rank pin, custom subset, exclusion list, single-node, ep=1, and NCCL_IB_DISABLE=1.
        explicit = {"NCCL_IB_HCA": "mlx5_3"}
        assert pin_local_rank_ib_hca(explicit, local_rank=0, local_world_size=8, nnodes=4, ep_size=8, ib_root=ib_root) is None
        assert explicit["NCCL_IB_HCA"] == "mlx5_3"
        subset = {"NCCL_IB_HCA": "mlx5_0,mlx5_1"}
        assert pin_local_rank_ib_hca(subset, local_rank=0, local_world_size=8, nnodes=4, ep_size=8, ib_root=ib_root) is None
        assert subset["NCCL_IB_HCA"] == "mlx5_0,mlx5_1"
        excl = {"NCCL_IB_HCA": "^mlx5_8"}
        assert pin_local_rank_ib_hca(excl, local_rank=0, local_world_size=8, nnodes=4, ep_size=8, ib_root=ib_root) is None
        assert pin_local_rank_ib_hca({}, local_rank=0, local_world_size=8, nnodes=1, ep_size=8, ib_root=ib_root) is None
        assert pin_local_rank_ib_hca({}, local_rank=0, local_world_size=8, nnodes=4, ep_size=1, ib_root=ib_root) is None
        assert pin_local_rank_ib_hca({"NCCL_IB_DISABLE": "1"}, local_rank=0, local_world_size=8, nnodes=4, ep_size=8, ib_root=ib_root) is None

    def test_extract_subprocess_error_preserves_full_tracebacks_and_writes_sibling_log(
        self,
        tmp_path: Path,
    ) -> None:
        noise = "\n".join(f"INFO 11-26 08:00:00 [worker.py:{i}] loading shard {i}" for i in range(120))
        stderr = (
            f"{noise}\n"
            "(EngineCore_DP0 pid=4242) ERROR 11-26 08:00:05 [core.py:99] EngineCore failed to start.\n"
            "(EngineCore_DP0 pid=4242) Traceback (most recent call last):\n"
            '(EngineCore_DP0 pid=4242)   File "/opt/vllm/v1/engine/core.py", line 101, in run_engine_core\n'
            "(EngineCore_DP0 pid=4242)     engine_core = EngineCoreProc(*args)\n"
            '(EngineCore_DP0 pid=4242)   File "/opt/vllm/model_runner.py", line 250, in load_model\n'
            "(EngineCore_DP0 pid=4242)     raise ValueError('real root cause inside EngineCore')\n"
            "(EngineCore_DP0 pid=4242) ValueError: real root cause inside EngineCore\n"
            "Traceback (most recent call last):\n"
            '  File "/repo/tools/bench_vllm_standalone.py", line 983, in _run_single_arm_single_case\n'
            '    llm = LLM(**plan["engine_kwargs"])\n'
            '  File "/opt/vllm/v1/engine/core_client.py", line 412, in __init__\n'
            '    raise RuntimeError("Engine core initialization failed. See root cause above.")\n'
            "RuntimeError: Engine core initialization failed. See root cause above.\n"
        )
        json_out = tmp_path / "run_report.json"
        extracted = extract_subprocess_error(stderr, "stdout banner\n", log_path=json_out)

        sibling_log = tmp_path / "run_report.stderr.log"
        assert sibling_log.is_file()
        log_body = sibling_log.read_text(encoding="utf-8")
        assert "loading shard 0" in log_body
        assert "stdout banner" in log_body
        assert "ValueError: real root cause inside EngineCore" in log_body

        # Both the EngineCore root-cause traceback AND the parent wrapper traceback must be preserved.
        assert "ValueError: real root cause inside EngineCore" in extracted
        assert "RuntimeError: Engine core initialization failed. See root cause above." in extracted
        assert str(sibling_log) in extracted

        # Interleaved torchrun rank tracebacks stay intact without truncation.
        interleaved = (
            "[rank0]:Traceback (most recent call last):\n"
            "[rank1]:Traceback (most recent call last):\n"
            '[rank0]:  File "/repo/invariant_vision.py", line 147, in _restore_vision_rotary_fp32_buffers\n'
            '[rank1]:  File "/repo/invariant_vision.py", line 147, in _restore_vision_rotary_fp32_buffers\n'
            "[rank0]:    raise RuntimeError('axial rope contract mismatch')\n"
            "[rank0]:RuntimeError: axial rope contract mismatch\n"
            "[rank1]:RuntimeError: axial rope contract mismatch\n"
            + ("W1126 08:00:09 torchrun elastic summary padding line\n" * 60)
        )
        extracted_tr = extract_subprocess_error(interleaved, "")
        assert "Traceback (most recent call last):" in extracted_tr
        assert "_restore_vision_rotary_fp32_buffers" in extracted_tr
        assert "RuntimeError: axial rope contract mismatch" in extracted_tr

    def test_prepend_repo_pythonpath_and_import_drift_guard(
        self,
        tmp_path: Path,
        monkeypatch: pytest.MonkeyPatch,
    ) -> None:
        """Launchers & RL entry must prepend active repo to PYTHONPATH and block .pth drift."""
        import sys
        import types
        from entry.rl import main as rl_main

        worktree = (tmp_path / "wt").resolve()
        (worktree / "src" / "invariant_kernel").mkdir(parents=True)
        pkg_init = worktree / "src" / "invariant_kernel" / "__init__.py"
        pkg_init.write_text("# test pkg\n", encoding="utf-8")

        env = {"PYTHONPATH": f"{worktree}:/opt/custom/site:{worktree / 'src'}"}
        joined = prepend_repo_pythonpath(env, worktree, include_src=True)
        parts = joined.split(":")
        assert parts[:2] == [str(worktree / "src"), str(worktree)]
        assert parts.count(str(worktree / "src")) == 1
        assert parts.count(str(worktree)) == 1
        assert "/opt/custom/site" in parts

        ray_env: dict[str, str] = {"PYTHONPATH": "/opt/ray_extra"}
        ray_joined = rl_main._ensure_ray_repo_pythonpath(ray_env, worktree)
        assert ray_joined.split(":")[:2] == [str(worktree / "src"), str(worktree)]
        assert ray_joined.endswith("/opt/ray_extra")

        # In-repo resolution passes cleanly; foreign editable .pth resolution raises RuntimeError.
        in_repo_mod = types.ModuleType("invariant_kernel")
        in_repo_mod.__file__ = str(pkg_init)
        monkeypatch.setitem(sys.modules, "invariant_kernel", in_repo_mod)
        assert assert_package_from_repo(worktree) == pkg_init.resolve()
        assert rl_main._assert_package_from_repo(worktree) == pkg_init.resolve()

        # PEP 420 namespace shadowing (e.g. stray <repo_root>/invariant_kernel/ from FileLogger) fails closed.
        shadow_mod = types.ModuleType("invariant_kernel")
        shadow_mod.__file__ = None
        shadow_mod.__path__ = [str(worktree / "invariant_kernel")]
        monkeypatch.setitem(sys.modules, "invariant_kernel", shadow_mod)
        with pytest.raises(RuntimeError, match="shadowed by namespace directory"):
            assert_package_from_repo(worktree)
        with pytest.raises(RuntimeError, match="shadowed by namespace directory"):
            rl_main._assert_package_from_repo(worktree)

        foreign_init = tmp_path / "nas_main" / "src" / "invariant_kernel" / "__init__.py"
        foreign_init.parent.mkdir(parents=True)
        foreign_init.write_text("# foreign\n", encoding="utf-8")
        foreign_mod = types.ModuleType("invariant_kernel")
        foreign_mod.__file__ = str(foreign_init)
        monkeypatch.setitem(sys.modules, "invariant_kernel", foreign_mod)

        with pytest.raises(RuntimeError, match="editable .pth"):
            assert_package_from_repo(worktree)
        with pytest.raises(RuntimeError, match="ray_kwargs.ray_init.runtime_env.env_vars.PYTHONPATH"):
            rl_main._assert_package_from_repo(worktree)

    def test_verl_file_logger_root_isolated_off_repo_root_and_no_shadow_dir(
        self,
        tmp_path: Path,
    ) -> None:
        """VERL_FILE_LOGGER_ROOT must stay off repo root and no <repo_root>/invariant_kernel/ may exist."""
        import yaml
        from entry.rl import main as rl_main

        # 1. Repository root must never contain a stray FileLogger directory shadowing src/invariant_kernel/.
        shadow_dir = REPO_ROOT / "invariant_kernel"
        assert not shadow_dir.exists(), (
            f"Stray {shadow_dir} shadows src/invariant_kernel/ via PEP 420 namespace imports; "
            "remove it and keep VERL_FILE_LOGGER_ROOT pointed off repo root."
        )

        # 2. configs/rl/base.yaml pins VERL_FILE_LOGGER_ROOT off repo root.
        base_doc = yaml.safe_load((rl_main.CONFIGS_RL_ROOT / "base.yaml").read_text(encoding="utf-8"))
        base_env = base_doc["ray_kwargs"]["ray_init"]["runtime_env"]["env_vars"]
        base_logger_root = Path(base_env["VERL_FILE_LOGGER_ROOT"]).expanduser().resolve()
        assert not base_logger_root.is_relative_to(REPO_ROOT.resolve())

        # 3. compose_recipe routes VERL_FILE_LOGGER_ROOT to <output_dir>/file_logger or <cache_root>/file_logger.
        out_dir = tmp_path / "run_out"
        cache_root = tmp_path / "nvme_cache"
        composed_out = rl_main.compose_recipe(
            "configs/rl/recipes/glm5_dapo_fp8_32gpu.yaml",
            output_dir=out_dir,
            cache_root=cache_root,
        )
        env_out = composed_out.config["ray_kwargs"]["ray_init"]["runtime_env"]["env_vars"]
        assert env_out["VERL_FILE_LOGGER_ROOT"] == str((out_dir / "file_logger").resolve())

        composed_cache = rl_main.compose_recipe(
            "configs/rl/recipes/glm5_dapo_fp8_32gpu.yaml",
            cache_root=cache_root,
        )
        env_cache = composed_cache.config["ray_kwargs"]["ray_init"]["runtime_env"]["env_vars"]
        assert env_cache["VERL_FILE_LOGGER_ROOT"] == str((cache_root / "file_logger").resolve())
