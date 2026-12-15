# Copyright (c) 2026 ByteDance Ltd. and/or its affiliates
# SPDX-License-Identifier: MIT

"""Declarative kernel reachability, boundary marker taxonomy, shared numerics,
and standalone vLLM benchmark dry-run contracts.

Runs strictly on CPU with zero skips under ``pytest --contract``:
1. Every production kernel module under ``src/invariant_kernel/kernels/**/*.py``
   (excluding ``__init__.py`` and ``*_test.py``) is statically reachable via the
   import graph rooted at live entrypoints (``integrations/``, ``entry/``,
   ``tools/kernel_benchmark/``, ``tools/precompile_kernels.py``) — strict 0-orphan.
2. All 5 orthogonal boundary markers (``kernel``, ``trainer``, ``vllm``, ``verl``,
   ``contract``) are registered in ``pyproject.toml``, classify 100% of test files
   in ``tests/``, and collect non-empty suites cleanly via ``pytest -m <marker>``.
3. Shared 0-ULP and CUDA Graph replay helpers in ``tests/_shared/numerics.py``
   behave accurately across dtypes, signed zero, NaN payloads, and structure checks.
4. ``tools/bench_vllm_standalone.py --dry-run`` validates arguments and builds
   the native/invariant engine configs cleanly on CPU with zero GPU needed.
"""

from __future__ import annotations

import ast
from collections import defaultdict, deque
import json
import os
from pathlib import Path
import subprocess
import sys
import tomllib
from typing import Iterable

import pytest
import torch

import conftest as tests_conftest
from _shared import (
    assert_cudagraph_replay_zero_ulp,
    assert_zero_ulp,
    diff_bits,
)
from _shared.numerics import _assert_tree_zero_ulp, _copy_tree_inplace
from _shared.repo_ast_cache import (
    REPO_ROOT,
    get_parsed_python_file,
    is_cacheable_repo_path,
    iter_repo_files,
    iter_repo_markdown_files,
    iter_repo_python_files,
    parse_ast_cached,
    parse_ast_or_none,
    read_lines_cached,
    read_text_cached,
    repo_ast_cache_stats,
)
from tools._common import VALID_MODEL_PROFILES

SRC_ROOT = REPO_ROOT / "src"
PKG_ROOT = SRC_ROOT / "invariant_kernel"
KERNELS_ROOT = PKG_ROOT / "kernels"
TESTS_ROOT = REPO_ROOT / "tests"


# ---------------------------------------------------------------------------
# Static import-graph walker for kernel reachability
# ---------------------------------------------------------------------------


def _path_to_module(py_path: Path, src_root: Path) -> str:
    rel = py_path.relative_to(src_root)
    parts = list(rel.parts)
    if parts[-1] == "__init__.py":
        parts = parts[:-1]
    else:
        parts[-1] = parts[-1][:-3]
    return ".".join(parts)


def _resolve_import_from(
    py_path: Path,
    node: ast.ImportFrom,
    src_root: Path,
) -> tuple[str, list[str]]:
    if node.level == 0:
        mod = node.module or ""
    else:
        if py_path.is_relative_to(src_root):
            pkg_parts = list(py_path.relative_to(src_root).parent.parts)
        else:
            pkg_parts = list(py_path.parent.parts)
        ascend = node.level - 1
        base = pkg_parts[: max(0, len(pkg_parts) - ascend)]
        if node.module:
            base.extend(node.module.split("."))
        mod = ".".join(base)
    return mod, [alias.name for alias in node.names]


def _extract_imported_modules(py_path: Path, src_root: Path) -> set[str]:
    """Return dotted module targets referenced statically by ``py_path``."""
    targets: set[str] = set()
    entry = get_parsed_python_file(py_path)
    if entry.syntax_error is not None:
        raise entry.syntax_error
    assert entry.tree is not None
    check_dynamic = "import_module" in entry.source
    for node in ast.walk(entry.tree):
        node_type = type(node)
        if node_type is ast.Import:
            for alias in node.names:
                targets.add(alias.name)
                parts = alias.name.split(".")
                for i in range(1, len(parts)):
                    targets.add(".".join(parts[:i]))
        elif node_type is ast.ImportFrom:
            mod, names = _resolve_import_from(py_path, node, src_root)
            if mod:
                targets.add(mod)
                parts = mod.split(".")
                for i in range(1, len(parts)):
                    targets.add(".".join(parts[:i]))
            for name in names:
                if name != "*":
                    targets.add(f"{mod}.{name}" if mod else name)
        elif check_dynamic and node_type is ast.Call:
            fn = node.func
            is_import_module = (
                (isinstance(fn, ast.Attribute) and fn.attr == "import_module")
                or (isinstance(fn, ast.Name) and fn.id == "import_module")
            )
            if (
                is_import_module
                and node.args
                and isinstance(node.args[0], ast.Constant)
                and isinstance(node.args[0].value, str)
            ):
                target = node.args[0].value
                targets.add(target)
                parts = target.split(".")
                for i in range(1, len(parts)):
                    targets.add(".".join(parts[:i]))
    return targets


def _find_unreachable_kernels(
    *,
    src_root: Path,
    pkg_name: str,
    entrypoint_files: Iterable[Path],
) -> tuple[list[str], list[str]]:
    """Return ``(all_kernel_modules, unreachable_kernel_modules)``."""
    pkg_root = src_root / pkg_name
    kernels_root = pkg_root / "kernels"

    mod_to_file: dict[str, Path] = {}
    file_to_mod: dict[Path, str] = {}
    for py_path in iter_repo_python_files(pkg_root):
        mod = _path_to_module(py_path, src_root)
        mod_to_file[mod] = py_path
        file_to_mod[py_path] = mod

    adj: dict[str, set[str]] = defaultdict(set)
    for mod, py_path in mod_to_file.items():
        for target in _extract_imported_modules(py_path, src_root):
            if target in mod_to_file:
                adj[mod].add(target)

    visited: set[str] = set()
    queue: deque[str] = deque()
    for ep in entrypoint_files:
        if ep in file_to_mod:
            ep_mod = file_to_mod[ep]
            if ep_mod not in visited:
                visited.add(ep_mod)
                queue.append(ep_mod)
            continue
        for target in _extract_imported_modules(ep, src_root):
            if target in mod_to_file and target not in visited:
                visited.add(target)
                queue.append(target)

    while queue:
        cur = queue.popleft()
        for nxt in adj[cur]:
            if nxt not in visited:
                visited.add(nxt)
                queue.append(nxt)

    all_kernels: list[str] = []
    unreachable: list[str] = []
    for py_path in iter_repo_python_files(kernels_root):
        if py_path.name == "__init__.py" or py_path.name.endswith("_test.py"):
            continue
        mod = file_to_mod[py_path]
        all_kernels.append(mod)
        if mod not in visited:
            unreachable.append(mod)
    return all_kernels, unreachable


def _live_entrypoint_files() -> list[Path]:
    roots: list[Path] = []
    for directory in (
        PKG_ROOT / "integrations",
        REPO_ROOT / "entry",
        REPO_ROOT / "tools" / "kernel_benchmark",
    ):
        assert directory.is_dir(), f"Missing live entrypoint root: {directory}"
        roots.extend(iter_repo_python_files(directory))
    precompile = REPO_ROOT / "tools" / "precompile_kernels.py"
    assert precompile.is_file(), f"Missing live entrypoint script: {precompile}"
    roots.append(precompile)
    return roots


class TestKernelReachabilityContract:
    def test_all_production_kernel_modules_reachable_from_live_entrypoints(self) -> None:
        """Every kernel module under kernels/ must be statically reachable (strict 0-orphan)."""
        all_kernels, unreachable = _find_unreachable_kernels(
            src_root=SRC_ROOT,
            pkg_name="invariant_kernel",
            entrypoint_files=_live_entrypoint_files(),
        )
        assert len(all_kernels) >= 100, (
            f"Expected >= 100 production kernel modules, found {len(all_kernels)}"
        )
        assert not unreachable, (
            f"Found {len(unreachable)} orphan kernel module(s) unreachable from "
            "integrations/, entry/, tools/kernel_benchmark/, or tools/precompile_kernels.py:\n"
            + "\n".join(f"  - {mod}" for mod in unreachable)
        )

    def test_kernel_reachability_scanner_catches_synthetic_orphan(self, tmp_path: Path) -> None:
        """Negative control: prove the static AST graph flags an unreferenced kernel module."""
        src_root = tmp_path / "src"
        pkg = src_root / "fake_pkg"
        (pkg / "kernels" / "demo").mkdir(parents=True)
        (pkg / "integrations").mkdir(parents=True)

        (pkg / "__init__.py").write_text("", encoding="utf-8")
        (pkg / "kernels" / "__init__.py").write_text("", encoding="utf-8")
        (pkg / "kernels" / "demo" / "__init__.py").write_text("", encoding="utf-8")
        (pkg / "kernels" / "demo" / "helper.py").write_text("X = 1\n", encoding="utf-8")
        (pkg / "kernels" / "demo" / "live.py").write_text(
            "from .helper import X\nY = X + 1\n", encoding="utf-8"
        )
        (pkg / "kernels" / "demo" / "dead_orphan.py").write_text(
            "Z = 99\n", encoding="utf-8"
        )
        ep = pkg / "integrations" / "consumer.py"
        ep.write_text("from fake_pkg.kernels.demo.live import Y\n", encoding="utf-8")

        all_k, unreachable = _find_unreachable_kernels(
            src_root=src_root,
            pkg_name="fake_pkg",
            entrypoint_files=[ep],
        )
        assert all_k == [
            "fake_pkg.kernels.demo.dead_orphan",
            "fake_pkg.kernels.demo.helper",
            "fake_pkg.kernels.demo.live",
        ]
        assert unreachable == ["fake_pkg.kernels.demo.dead_orphan"]


# ---------------------------------------------------------------------------
# Boundary marker taxonomy & pytest collection verification
# ---------------------------------------------------------------------------


_REPRESENTATIVE_BOUNDARY_FILES: tuple[str, ...] = (
    "tests/kernels/test_cute_aot_cache.py",
    "tests/trainer/test_training_split_qkv_frontend.py",
    "tests/vllm/test_vllm_compilation_policy.py",
    "tests/verl/test_rl_entry_and_configs.py",
    "tests/contracts/test_license_headers.py",
)


class TestBoundaryMarkerTaxonomyContract:
    def test_pyproject_registers_all_boundary_and_resource_markers(self) -> None:
        data = tomllib.loads(read_text_cached(REPO_ROOT / "pyproject.toml"))
        raw_markers = data["tool"]["pytest"]["ini_options"]["markers"]
        registered = {entry.split(":", 1)[0].strip() for entry in raw_markers}
        required_boundaries = {"kernel", "trainer", "vllm", "verl", "contract"}
        required_existing = {"gpu", "sm100", "stack", "gate1", "gate2", "tools", "full", "e2e"}
        assert required_boundaries <= registered, (
            f"Missing boundary marker(s) in pyproject.toml: {sorted(required_boundaries - registered)}"
        )
        assert required_existing <= registered, (
            f"Missing existing marker(s) in pyproject.toml: {sorted(required_existing - registered)}"
        )
        assert tests_conftest.BOUNDARY_MARKERS == frozenset(required_boundaries)

    def test_every_test_file_receives_at_least_one_boundary_marker(self) -> None:
        test_files = list(iter_repo_files(TESTS_ROOT, "test_*.py"))
        assert test_files, "No test_*.py files discovered under tests/"
        unclassified: list[str] = []
        invalid: list[str] = []
        boundary_counts: dict[str, int] = {b: 0 for b in tests_conftest.BOUNDARY_MARKERS}
        flat_root_tests = sorted(TESTS_ROOT.glob("test_*.py"))
        assert not flat_root_tests, (
            "Test file(s) must reside inside tests/{kernels,trainer,vllm,verl,contracts}/, not tests/ root:\n"
            + "\n".join(f"  - {p.relative_to(REPO_ROOT).as_posix()}" for p in flat_root_tests)
        )
        for path in test_files:
            marks = tests_conftest.classify_test_module(path)
            if not marks:
                unclassified.append(path.relative_to(REPO_ROOT).as_posix())
            bad = marks - tests_conftest.BOUNDARY_MARKERS
            if bad:
                invalid.append(f"{path.name}: {sorted(bad)}")
            for m in marks:
                if m in boundary_counts:
                    boundary_counts[m] += 1
        assert not unclassified, (
            "Test file(s) received no boundary marker from conftest.classify_test_module:\n"
            + "\n".join(f"  - {u}" for u in unclassified)
        )
        assert not invalid, f"Unknown boundary marker(s) emitted: {invalid}"
        for boundary, count in sorted(boundary_counts.items()):
            assert count > 0, f"Boundary marker {boundary!r} matched 0 test files"

    def test_boundary_classification_and_collection_hook_in_process(self) -> None:
        """In-process check of ``classify_test_module`` and ``pytest_collection_modifyitems``."""
        expected_rep_file = {
            "kernel": "tests/kernels/test_cute_aot_cache.py",
            "trainer": "tests/trainer/test_training_split_qkv_frontend.py",
            "vllm": "tests/vllm/test_vllm_compilation_policy.py",
            "verl": "tests/verl/test_rl_entry_and_configs.py",
            "contract": "tests/contracts/test_license_headers.py",
            "kernel and full": "tests/kernels/test_cute_aot_cache.py",
        }
        for rel in _REPRESENTATIVE_BOUNDARY_FILES:
            assert (REPO_ROOT / rel).is_file(), f"Missing representative test file: {rel}"

        class _FakeItem:
            def __init__(self, rel_path: str, initial_marks: tuple[pytest.MarkDecorator, ...] = ()) -> None:
                self.rel_path = rel_path
                self.path = REPO_ROOT / rel_path
                self.fspath = str(self.path)
                self._marks: list[pytest.Mark] = [m.mark for m in initial_marks]

            def iter_markers(self):
                return iter(self._marks)

            def add_marker(self, marker: pytest.MarkDecorator) -> None:
                self._marks.append(marker.mark)

            @property
            def mark_names(self) -> list[str]:
                return [m.name for m in self._marks]

        items = [_FakeItem(rel) for rel in _REPRESENTATIVE_BOUNDARY_FILES]
        # Representative `@pytest.mark.full` kernel item + pre-marked boundary item (no duplicates).
        full_kernel_item = _FakeItem("tests/kernels/test_cute_aot_cache.py", (pytest.mark.full,))
        premarked_contract_item = _FakeItem(
            "tests/contracts/test_license_headers.py", (pytest.mark.contract,)
        )
        items.extend([full_kernel_item, premarked_contract_item])

        tests_conftest.pytest_collection_modifyitems(None, items)

        # Every item must carry the exact boundary set from classify_test_module without duplicates.
        for item in items:
            expected_boundaries = tests_conftest.classify_test_module(item.path)
            attached_boundaries = [m for m in item.mark_names if m in tests_conftest.BOUNDARY_MARKERS]
            assert set(attached_boundaries) == set(expected_boundaries), (
                f"{item.rel_path}: expected boundaries {sorted(expected_boundaries)}, got {attached_boundaries}"
            )
            assert len(attached_boundaries) == len(set(attached_boundaries)), (
                f"{item.rel_path}: duplicate boundary markers attached: {attached_boundaries}"
            )

        assert "full" in full_kernel_item.mark_names and "kernel" in full_kernel_item.mark_names

        expressions = ("kernel", "trainer", "vllm", "verl", "contract", "kernel and full")
        for expr in expressions:
            required = tuple(tok.strip() for tok in expr.split(" and "))
            selected_files = sorted(
                {item.rel_path for item in items if all(tok in item.mark_names for tok in required)}
            )
            assert selected_files, f"Marker expression {expr!r} matched 0 representative items"
            assert expected_rep_file[expr] in selected_files, (
                f"-m {expr!r} did not select {expected_rep_file[expr]}; got {selected_files}"
            )
            assert len(selected_files) < len(_REPRESENTATIVE_BOUNDARY_FILES), (
                f"-m {expr!r} failed to deselect non-matching boundary modules: {selected_files}"
            )

    @pytest.mark.full
    def test_pytest_collect_only_each_boundary_marker_non_empty(self) -> None:
        """Each boundary marker and `kernel and full` must collect non-empty suites with 0 warnings."""
        expressions = ("kernel", "trainer", "vllm", "verl", "contract", "kernel and full")
        for rel in _REPRESENTATIVE_BOUNDARY_FILES:
            assert (REPO_ROOT / rel).is_file(), f"Missing representative test file: {rel}"

        # Run all 6 `--collect-only -m <expr>` checks in a single subprocess over the
        # representative boundary modules so pytest + torch load once (~1-2s) while still
        # exercising real pyproject.toml registration, --strict-markers, and conftest hooks.
        probe = (
            "import json, pytest\n"
            f"files = {list(_REPRESENTATIVE_BOUNDARY_FILES)!r}\n"
            f"exprs = {list(expressions)!r}\n"
            "results = {}\n"
            "for expr in exprs:\n"
            "    selected = []\n"
            "    class _Counter:\n"
            "        def pytest_collection_finish(self, session):\n"
            "            selected.extend(item.nodeid for item in session.items)\n"
            "    rc = pytest.main([\n"
            "        '-p', 'no:cacheprovider', '--collect-only', '-q',\n"
            "        '-W', 'error::pytest.PytestUnknownMarkWarning',\n"
            "        '-m', expr, *files,\n"
            "    ], plugins=[_Counter()])\n"
            "    results[expr] = {'rc': int(rc), 'count': len(selected), 'files': sorted({n.split('::')[0] for n in selected})}\n"
            "print('__BOUNDARY_JSON__' + json.dumps(results))\n"
        )
        env = dict(os.environ)
        env["CUDA_VISIBLE_DEVICES"] = ""
        env["PYTHONDONTWRITEBYTECODE"] = "1"
        env["PYTHONPATH"] = f"{REPO_ROOT}{os.pathsep}{SRC_ROOT}"
        proc = subprocess.run(
            [sys.executable, "-c", probe],
            cwd=str(REPO_ROOT),
            env=env,
            capture_output=True,
            text=True,
            check=False,
        )
        assert proc.returncode == 0, (
            f"Boundary collection probe failed (rc={proc.returncode}):\n"
            f"STDOUT:\n{proc.stdout[-1200:]}\nSTDERR:\n{proc.stderr[-1200:]}"
        )
        marker_line = next(
            (line for line in proc.stdout.splitlines() if line.startswith("__BOUNDARY_JSON__")),
            None,
        )
        assert marker_line is not None, f"Missing JSON marker line in stdout:\n{proc.stdout[-800:]}"
        results = json.loads(marker_line.removeprefix("__BOUNDARY_JSON__"))
        expected_rep_file = {
            "kernel": "tests/kernels/test_cute_aot_cache.py",
            "trainer": "tests/trainer/test_training_split_qkv_frontend.py",
            "vllm": "tests/vllm/test_vllm_compilation_policy.py",
            "verl": "tests/verl/test_rl_entry_and_configs.py",
            "contract": "tests/contracts/test_license_headers.py",
            "kernel and full": "tests/kernels/test_cute_aot_cache.py",
        }
        for expr in expressions:
            entry = results[expr]
            assert entry["rc"] == 0, f"pytest --collect-only -m {expr!r} returned {entry['rc']}"
            assert entry["count"] > 0, f"pytest --collect-only -m {expr!r} collected 0 items"
            assert expected_rep_file[expr] in entry["files"], (
                f"-m {expr!r} did not select {expected_rep_file[expr]}; got {entry['files']}"
            )
            assert len(entry["files"]) < len(_REPRESENTATIVE_BOUNDARY_FILES), (
                f"-m {expr!r} failed to deselect non-matching boundary modules: {entry['files']}"
            )


# ---------------------------------------------------------------------------
# Shared numerics helper unit tests (CPU)
# ---------------------------------------------------------------------------


class TestSharedNumericsHelpers:
    @pytest.mark.parametrize(
        "dtype",
        [torch.bfloat16, torch.float16, torch.float32, torch.float64, torch.int32, torch.bool],
    )
    def test_diff_bits_and_assert_zero_ulp_exact_match(self, dtype: torch.dtype) -> None:
        if dtype == torch.bool:
            a = torch.tensor([True, False, True, False], dtype=dtype)
        elif dtype.is_floating_point:
            a = torch.tensor([0.0, -1.5, 2.25, float("inf"), float("nan")], dtype=dtype)
        else:
            a = torch.tensor([-7, 0, 42, 1024], dtype=dtype)
        b = a.clone()
        assert diff_bits(a, b) == 0
        assert_zero_ulp(a, b, label=f"match-{dtype}")

    def test_diff_bits_catches_signed_zero_one_ulp_and_nan_payload(self) -> None:
        # +0.0 vs -0.0 differs in sign bit
        pos_zero = torch.tensor([0.0], dtype=torch.float32)
        neg_zero = torch.tensor([-0.0], dtype=torch.float32)
        assert diff_bits(pos_zero, neg_zero) == 1

        # Exact 1-ULP increment in bf16 and fp32
        bf16_a = torch.tensor([1.0, 2.0], dtype=torch.bfloat16)
        bf16_bits = bf16_a.view(torch.int16).clone()
        bf16_bits[1] += 1
        bf16_b = bf16_bits.view(torch.bfloat16)
        assert diff_bits(bf16_a, bf16_b) == 1

        # Distinct NaN bit patterns
        nan_a = torch.tensor([0x7FC00001], dtype=torch.int32).view(torch.float32)
        nan_b = torch.tensor([0x7FC00002], dtype=torch.int32).view(torch.float32)
        assert diff_bits(nan_a, nan_a.clone()) == 0
        assert diff_bits(nan_a, nan_b) == 1

        with pytest.raises(AssertionError, match=r"my-label: 0-ULP bitwise mismatch: 1/2"):
            assert_zero_ulp(bf16_a, bf16_b, label="my-label")

    def test_diff_bits_rejects_shape_and_dtype_mismatch(self) -> None:
        a = torch.zeros((2, 3), dtype=torch.float32)
        with pytest.raises(ValueError, match="Shape mismatch"):
            diff_bits(a, torch.zeros((3, 2), dtype=torch.float32))
        with pytest.raises(ValueError, match="Dtype mismatch"):
            diff_bits(a, torch.zeros((2, 3), dtype=torch.bfloat16))
        assert diff_bits(torch.empty((0, 4), dtype=torch.bfloat16), torch.empty((0, 4), dtype=torch.bfloat16)) == 0

    def test_cudagraph_helper_tree_utils_and_cpu_guard(self, monkeypatch: pytest.MonkeyPatch) -> None:
        dst = {"x": torch.zeros((2, 2), dtype=torch.bfloat16), "meta": (torch.ones(2), 4)}
        src = {"x": torch.full((2, 2), 3.0, dtype=torch.bfloat16), "meta": (torch.full((2,), 5.0), 4)}
        _copy_tree_inplace(dst, src)
        _assert_tree_zero_ulp(dst, src, label="nested")

        with pytest.raises(ValueError, match="non-tensor argument changed"):
            _copy_tree_inplace(dst, {"x": src["x"], "meta": (src["meta"][0], 5)})

        monkeypatch.setattr(torch.cuda, "is_available", lambda: False)
        with pytest.raises(RuntimeError, match="requires a CUDA device"):
            assert_cudagraph_replay_zero_ulp(
                lambda x: x + 1,
                torch.zeros(4),
                torch.ones(4),
            )


class TestSharedRepoAstCache:
    def test_repo_cache_reuses_entries_and_shares_ast_with_ast_walkers(self) -> None:
        from _abi.ast_walkers import parse_ast as abi_parse_ast

        py_files = iter_repo_python_files(PKG_ROOT)
        kernel_files = iter_repo_python_files(KERNELS_ROOT)
        assert py_files
        assert set(kernel_files) <= set(py_files)
        assert list(kernel_files) == sorted(kernel_files)

        md_files = iter_repo_markdown_files(REPO_ROOT / "docs")
        assert md_files
        assert all(p.suffix == ".md" for p in md_files)

        sample = REPO_ROOT / "src" / "invariant_kernel" / "kernels" / "common" / "arch.py"
        assert is_cacheable_repo_path(sample)
        text1 = read_text_cached(sample)
        text2 = read_text_cached(sample)
        assert text1 is text2
        assert read_lines_cached(sample) == tuple(text1.splitlines())

        tree1 = parse_ast_cached(sample)
        tree2 = parse_ast_cached(sample)
        assert tree1 is tree2
        assert abi_parse_ast(sample) is tree1
        assert parse_ast_or_none(sample) is tree1

    def test_tmp_path_bypasses_repo_cache_and_records_syntax_errors_cleanly(
        self, tmp_path: Path
    ) -> None:
        before = repo_ast_cache_stats()

        tmp_file = tmp_path / "synthetic_mod.py"
        tmp_file.write_text("X = 1\n", encoding="utf-8")
        assert not is_cacheable_repo_path(tmp_file)
        assert iter_repo_python_files(tmp_path) == (tmp_file,)
        assert read_text_cached(tmp_file) == "X = 1\n"
        tree_v1 = parse_ast_cached(tmp_file)
        assert isinstance(tree_v1, ast.Module)

        # Mutating the temp file must be immediately visible (never served stale from repo cache).
        tmp_file.write_text("X = 2\n", encoding="utf-8")
        assert read_text_cached(tmp_file) == "X = 2\n"
        assert read_lines_cached(tmp_file) == ("X = 2",)
        tree_v2 = parse_ast_cached(tmp_file)
        assert tree_v2 is not tree_v1

        # Syntax errors are recorded cleanly on ParsedPythonFile without crashing parse_ast_or_none.
        bad_file = tmp_path / "broken_mod.py"
        bad_file.write_text("def broken(:\n    pass\n", encoding="utf-8")
        parsed_bad = get_parsed_python_file(bad_file)
        assert parsed_bad.tree is None
        assert isinstance(parsed_bad.syntax_error, SyntaxError)
        assert parse_ast_or_none(bad_file) is None
        with pytest.raises(SyntaxError):
            parse_ast_cached(bad_file)

        # Repo cache stats must be untouched by temporary directory activity.
        assert repo_ast_cache_stats() == before


# ---------------------------------------------------------------------------
# Standalone 1-GPU vLLM benchmark tool CPU --dry-run contracts
# ---------------------------------------------------------------------------


class TestBenchVllmStandaloneDryRun:
    def test_engine_config_invariant_vs_native_and_validation(self) -> None:
        from tools import bench_vllm_standalone as bench

        parser = bench.build_parser()
        inv_args = parser.parse_args(
            [
                "--model",
                "/tmp/fake-qwen35",
                "--arm",
                "invariant",
                "--batch-size",
                "32",
                "--prompt-len",
                "512",
                "--gen-len",
                "64",
                "--max-model-len",
                "2048",
                "--check-zero-ulp",
                "--dry-run",
            ]
        )
        inv_plan = bench.build_engine_config(inv_args)
        comp = inv_plan["engine_kwargs"]["compilation_config"]
        assert comp["mode"] == 3
        assert comp["backend"] == "inductor"
        assert comp["custom_ops"] == ["all"]
        assert "vllm::qwen35_gated_attention_core" in comp["splitting_ops"]
        assert inv_plan["engine_kwargs"]["block_size"] == 128
        assert inv_plan["engine_kwargs"]["mamba_cache_mode"] == "align"
        assert inv_plan["engine_kwargs"]["mamba_ssm_cache_dtype"] == "float32"
        assert inv_plan["runtime_env"] == {
            "VLLM_BATCH_INVARIANT": "1",
            "VLLM_PLUGINS": "invariant_kernel",
        }
        assert inv_plan["workloads"]["zero_ulp_parity"]["enabled"] is True
        ragged_p = inv_plan["workloads"]["ragged_mixed"]["prompt_lengths"]
        assert len(ragged_p) == 32
        assert all(1 <= length <= 512 for length in ragged_p)
        assert any(length % 128 != 0 for length in ragged_p)

        nat_args = parser.parse_args(
            [
                "--model",
                "/tmp/fake-qwen35",
                "--arm",
                "native",
                "--batch-size",
                "16",
                "--prompt-len",
                "256",
                "--gen-len",
                "32",
                "--max-model-len",
                "1024",
                "--dry-run",
            ]
        )
        nat_plan = bench.build_engine_config(nat_args)
        assert "splitting_ops" not in nat_plan["engine_kwargs"]["compilation_config"]
        assert "mamba_cache_mode" not in nat_plan["engine_kwargs"]
        assert nat_plan["runtime_env"] == {"VLLM_BATCH_INVARIANT": "0", "VLLM_PLUGINS": ""}

        # Invalid max_model_len < prompt_len + gen_len must fail closed
        bad_args = parser.parse_args(
            [
                "--prompt-len",
                "1024",
                "--gen-len",
                "512",
                "--max-model-len",
                "1024",
                "--dry-run",
            ]
        )
        with pytest.raises(ValueError, match="max-model-len"):
            bench.build_engine_config(bad_args)

    def test_cli_dry_run_json_stdout_and_file_on_cpu(
        self, tmp_path: Path, capsys: pytest.CaptureFixture[str]
    ) -> None:
        from tools import bench_vllm_standalone as bench

        env = dict(os.environ)
        env["CUDA_VISIBLE_DEVICES"] = ""
        env["PYTHONDONTWRITEBYTECODE"] = "1"
        env["PYTHONPATH"] = f"{REPO_ROOT}{os.pathsep}{SRC_ROOT}"
        script = str(REPO_ROOT / "tools" / "bench_vllm_standalone.py")

        # 1. Subprocess CLI smoke test: bare --json prints valid JSON report to stdout with zero GPU.
        proc = subprocess.run(
            [
                sys.executable,
                script,
                "--model",
                "/tmp/fake-model",
                "--arm",
                "invariant",
                "--batch-size",
                "16",
                "--prompt-len",
                "512",
                "--gen-len",
                "64",
                "--max-model-len",
                "1024",
                "--check-zero-ulp",
                "--dry-run",
                "--json",
            ],
            cwd=str(REPO_ROOT),
            env=env,
            capture_output=True,
            text=True,
            check=False,
        )
        assert proc.returncode == 0, f"CLI --dry-run failed:\n{proc.stderr}\n{proc.stdout}"
        payload = json.loads(proc.stdout)
        assert payload["status"] == "dry_run_ok"
        assert payload["dry_run"] is True
        assert payload["arm"] == "invariant"
        assert payload["workloads"]["steady_state"]["ignore_eos"] is True
        assert payload["workloads"]["zero_ulp_parity"]["enabled"] is True

        # 2. In-process: --json <path> writes JSON artifact to disk cleanly.
        out_json = tmp_path / "bench_dry_run.json"
        capsys.readouterr()
        rc = bench.main(
            [
                "--model",
                "/tmp/fake-model",
                "--arm",
                "native",
                "--batch-size",
                "8",
                "--prompt-len",
                "128",
                "--gen-len",
                "32",
                "--max-model-len",
                "512",
                "--dry-run",
                "--json",
                str(out_json),
            ]
        )
        captured = capsys.readouterr()
        assert rc == 0, f"bench.main --dry-run --json <file> failed:\n{captured.err}\n{captured.out}"
        assert f"json_report={out_json}" in captured.out
        saved = json.loads(out_json.read_text(encoding="utf-8"))
        assert saved["status"] == "dry_run_ok"
        assert saved["arm"] == "native"

    @pytest.mark.parametrize("model_profile", VALID_MODEL_PROFILES)
    @pytest.mark.parametrize("arm", ["native", "invariant"])
    def test_cli_dry_run_json_all_profiles_and_arms(
        self, model_profile: str, arm: str, capsys: pytest.CaptureFixture[str]
    ) -> None:
        from tools import bench_vllm_standalone as bench

        assert set(VALID_MODEL_PROFILES) >= {"gemma4", "qwen35", "qwen38", "qwen4_35b", "glm5"}
        capsys.readouterr()
        rc = bench.main(
            [
                "--model-profile",
                model_profile,
                "--arm",
                arm,
                "--batch-size",
                "8",
                "--prompt-len",
                "128",
                "--gen-len",
                "32",
                "--max-model-len",
                "512",
                "--dry-run",
                "--json",
            ]
        )
        captured = capsys.readouterr()
        assert rc == 0, (
            f"CLI --dry-run failed for {model_profile}/{arm}:\n{captured.err}\n{captured.out}"
        )
        payload = json.loads(captured.out)
        assert payload["status"] == "dry_run_ok"
        assert payload["dry_run"] is True
        assert payload["model_profile"] == model_profile
        assert payload["arm"] == arm

        kwargs = payload["engine_kwargs"]
        comp = kwargs["compilation_config"]
        runtime_env = payload["runtime_env"]

        assert kwargs["tensor_parallel_size"] == bench.PROFILE_DEFAULT_TP[model_profile]
        assert kwargs["enable_chunked_prefill"] is bench.PROFILE_ENABLE_CHUNKED_PREFILL[model_profile]
        assert comp["cudagraph_mode"] == bench.PROFILE_DEFAULT_CUDAGRAPH_MODE[model_profile]
        assert comp["cudagraph_mode"] == "FULL_AND_PIECEWISE"
        if model_profile == "qwen4_35b":
            assert kwargs["cpu_offload_gb"] == 48
            assert kwargs["cpu_offload_params"] == ["ngram_embedding"]
        elif model_profile == "glm5":
            assert kwargs["kv_cache_dtype"] == "bfloat16"
            assert kwargs["enable_expert_parallel"] is True

        if arm == "native":
            expected_native_plugins = (
                "invariant_kernel_qwen38" if model_profile == "qwen4_35b" else ""
            )
            assert runtime_env == {
                "VLLM_BATCH_INVARIANT": "0",
                "VLLM_PLUGINS": expected_native_plugins,
            }
            assert "splitting_ops" not in comp
            assert "mamba_cache_mode" not in kwargs
            return

        assert runtime_env["VLLM_BATCH_INVARIANT"] == "1"
        assert comp["backend"] == "inductor"
        assert comp["custom_ops"] == ["all"]
        if model_profile == "qwen35":
            assert comp["mode"] == 3
            assert runtime_env["VLLM_PLUGINS"] == "invariant_kernel"
            assert kwargs["block_size"] == 128
            assert kwargs["mamba_cache_mode"] == "align"
            assert kwargs["mamba_ssm_cache_dtype"] == "float32"
            assert "vllm::qwen35_gated_attention_core" in comp["splitting_ops"]
        elif model_profile == "gemma4":
            assert comp.get("mode", 3) == 3
            assert runtime_env["VLLM_PLUGINS"] == "invariant_kernel"
            assert "mamba_cache_mode" not in kwargs
        elif model_profile in ("qwen38", "qwen4_35b"):
            assert comp["mode"] == 3
            assert runtime_env["VLLM_PLUGINS"] == (
                "invariant_kernel_qwen38,"
                "invariant_kernel_qwen38_gdn,"
                "invariant_kernel_qwen38_qsa,"
                "invariant_kernel_qwen38_moe"
            )
            assert "VLLM_CUSTOM_ALLREDUCE_ALGO" not in runtime_env
            assert "tbik_tree" not in runtime_env.values()
            assert runtime_env["VLLM_USE_BREAKABLE_CUDAGRAPH"] == "0"
            assert "vllm::qwen38_qsa_run" in comp["splitting_ops"]
            assert "vllm::qwen38_ple_embedding" in comp["splitting_ops"]
            assert "vllm::qwen38_ple_short_conv" in comp["splitting_ops"]
            assert "scheduler_cls" not in kwargs
            assert kwargs["kernel_config"] == {"moe_backend": "triton"}
        elif model_profile == "glm5":
            assert comp["mode"] == 3
            assert runtime_env["VLLM_PLUGINS"] == "invariant_kernel"
            assert "vllm::glm5_invariant_indexer" in comp["splitting_ops"]
            assert "vllm::glm5_invariant_sparse_mla" in comp["splitting_ops"]
            assert "mamba_cache_mode" not in kwargs
        else:
            assert comp.get("mode", 3) == 3
            assert runtime_env["VLLM_PLUGINS"], f"Expected non-empty VLLM_PLUGINS for {model_profile}"

    def test_profile_auto_detection_and_tp_override(self) -> None:
        from tools import bench_vllm_standalone as bench

        assert bench.resolve_model_profile("./models/gemma-4-26B-A4B-it", "auto") == "gemma4"
        assert bench.resolve_model_profile("./models/Qwen3.8-Flash-Next", "auto") == "qwen38"
        assert bench.resolve_model_profile("./models/Qwen3.5-35B-A3B", "auto") == "qwen35"
        assert bench.resolve_model_profile("./models/Qwen4-35B-A3B", "auto") == "qwen4_35b"
        assert bench.resolve_model_profile("./models/GLM-5.3-BF16", "auto") == "glm5"
        assert bench.resolve_model_profile("/tmp/unknown-ckpt", "auto") == "qwen35"
        assert bench.resolve_model_profile("/tmp/unknown-ckpt", "gemma4") == "gemma4"

        parser = bench.build_parser()
        args = parser.parse_args(
            [
                "--model",
                "./models/Qwen3.8-Flash-Next",
                "--tp",
                "2",
                "--arm",
                "invariant",
                "--dry-run",
            ]
        )
        plan = bench.build_engine_config(args)
        assert plan["model_profile"] == "qwen38"
        assert plan["engine_kwargs"]["tensor_parallel_size"] == 2
