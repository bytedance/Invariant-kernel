# Copyright (c) 2026 ByteDance Ltd. and/or its affiliates
# SPDX-License-Identifier: MIT
"""Permanent CPU AST & config contract guardrails against retired legacy routes.

Runs strictly on CPU in < 1 second under default ``pytest --contract`` and blocks
recurrence of retired dual-mode architectures and source-build baggage:

1. **Retired vLLM V1 Model Runner & Lazy Driver (``VLLM_USE_V2_MODEL_RUNNER=0``):**
   Forbids importing or referencing ``vllm.v1.worker.gpu_model_runner``,
   ``vllm.v1.worker.mamba_utils`` / ``preprocess_mamba``, ``sampling_graph``,
   ``WholeSamplerGraph``, ``PrebuiltParallelSampler``,
   ``install_chunk_synced_lazy_driver``, or active ``VLLM_USE_V2_MODEL_RUNNER="0"``
   assignments across ``src/``, ``tools/``, ``entry/``, and ``configs/``.
2. **Retired Qwen3.8 C++ ``tbik_tree`` Source-Build & Custom AllReduce Baggage:**
   Forbids ``tbik_tree`` (outside explicit fail-closed rejection guards),
   ``tbik_tree_enabled``, ``symm_p2p_enabled``, ``qwen38_prepare_vllm_dev``,
   ``qwen38_verify_vllm_dev``, ``patches/qwen38_vllm``,
   ``qwen38-vllm-source-environment``, ``qwen38-vllm-release-candidate``,
   retired ad-hoc Q38 profiler scripts, and ``VLLM_CUSTOM_ALLREDUCE_ALGO`` in
   ``configs/rl/**/*.yaml`` or ``tools/``.
3. **``patches/`` vs ``patches/manifest.toml`` Parity:**
   Enforces exact 1:1 parity between subdirectories under ``patches/`` and
   ``[[series]].directory`` entries in ``patches/manifest.toml`` so orphan patch
   directories (such as ``patches/qwen38_vllm/``) cannot re-enter the tree.
"""

from __future__ import annotations

import ast
from collections.abc import Mapping
import functools
from pathlib import Path
import re
import tomllib

from _shared.repo_ast_cache import (
    REPO_ROOT,
    iter_repo_files,
    parse_ast_or_none,
    read_text_cached,
)

_SKIP_DIR_NAMES = frozenset({"__pycache__", ".git", ".pytest_cache", ".venv"})
_SCAN_SUFFIXES = frozenset({".py", ".yaml", ".yml", ".toml", ".json", ".sh", ".cfg", ".ini"})

# Zero files under src/, tools/, entry/, or configs/ may import or mention
# retired vLLM V1 runner modules (gemma4_vllm_lifecycle_gate.py retired in ADR 0021).
_LEGACY_GEMMA4_V1_TOOL_ALLOWLIST: frozenset[str] = frozenset()

# Qwen3.8 runtime modules permitted to mention `"tbik_tree"` strictly inside a
# fail-closed rejection guard (`raise ...` or `if ... == "tbik_tree": raise ...`).
_TBIK_FAIL_CLOSED_GUARD_MODULES: frozenset[str] = frozenset(
    {
        "src/invariant_kernel/integrations/vllm/qwen3_8/tp.py",
        "src/invariant_kernel/integrations/vllm/qwen3_8/moe_complete.py",
        "src/invariant_kernel/integrations/verl/qwen3_8/rl_contract.py",
    }
)

RETIRED_V1_MODULES: tuple[str, ...] = (
    "vllm.v1.worker.gpu_model_runner",
    "vllm.v1.worker.mamba_utils",
    "invariant_kernel.integrations.vllm.qwen3_5.sampling_graph",
)

RETIRED_V1_SYMBOLS: frozenset[str] = frozenset(
    {
        "preprocess_mamba",
        "WholeSamplerGraph",
        "PrebuiltParallelSampler",
        "install_chunk_synced_lazy_driver",
    }
)

RETIRED_TBIK_ATTR_SYMBOLS: frozenset[str] = frozenset(
    {
        "tbik_tree_enabled",
        "symm_p2p_enabled",
    }
)

RETIRED_Q38_SOURCE_BUILD_TOKENS: tuple[str, ...] = (
    "qwen38_prepare_vllm_dev",
    "qwen38_verify_vllm_dev",
    "patches/qwen38_vllm",
    "qwen38-vllm-source-environment",
    "qwen38-vllm-release-candidate",
)

RETIRED_V1_DELETED_PATHS: tuple[str, ...] = (
    "src/invariant_kernel/integrations/vllm/qwen3_5/sampling_graph.py",
    "tools/gemma4/gemma4_vllm_lifecycle_gate.py",
)

RETIRED_Q38_DELETED_PATHS: tuple[str, ...] = (
    "patches/qwen38_vllm",
    "tools/qwen38/qwen38_prepare_vllm_dev.py",
    "tools/qwen38/qwen38_verify_vllm_dev.py",
    "tools/qwen38/qwen38_native_vllm_long_profile.py",
    "tools/qwen38/qwen38_native_vllm_profile.py",
    "tools/qwen38/qwen38_profile_callbacks.py",
    "tools/qwen38/qwen38_stage_agentic_multimodal_profile.py",
    "tools/qwen38/qwen38_stage_multimodal_profile.py",
    "docs/runbooks/qwen38-vllm-source-environment.md",
    "docs/runbooks/qwen38-vllm-release-candidate.toml",
)

_ACTIVE_V1_RUNNER_TEXT_RE = re.compile(
    r"""VLLM_USE_V2_MODEL_RUNNER\s*[:=]\s*["']?(?:0|false)["']?(?:\b|$)""",
    re.IGNORECASE,
)


def _is_vendored_rel(rel_posix: str) -> bool:
    return (
        rel_posix.startswith("src/invariant_kernel/kernels/gdn/fla/")
        or "/kernels/gdn/fla/" in rel_posix
    )


def _is_docstring_expr(stmt: ast.stmt) -> bool:
    return (
        isinstance(stmt, ast.Expr)
        and isinstance(stmt.value, ast.Constant)
        and isinstance(stmt.value.value, str)
    )


def _parse_source(rel_path: str, source: str, *, repo_path: Path | None = None) -> ast.Module | None:
    if repo_path is not None:
        return parse_ast_or_none(repo_path)
    try:
        return ast.parse(source, filename=rel_path)
    except SyntaxError:
        return None


def _package_parts_for_rel_py(rel_posix: str) -> list[str]:
    if rel_posix.startswith("src/") and rel_posix.endswith(".py"):
        return rel_posix[len("src/") :].split("/")[:-1]
    if rel_posix.endswith(".py"):
        return rel_posix.split("/")[:-1]
    return []


def _resolve_import_from(rel_posix: str, node: ast.ImportFrom) -> str:
    if node.level == 0:
        return node.module or ""
    pkg_parts = _package_parts_for_rel_py(rel_posix)
    ascend = node.level - 1
    if ascend > len(pkg_parts):
        return node.module or ""
    base = pkg_parts[: len(pkg_parts) - ascend]
    if node.module:
        base.extend(node.module.split("."))
    return ".".join(base)


def _matches_module_prefix(target: str, prefix: str) -> bool:
    return target == prefix or target.startswith(prefix + ".")


def _collect_docstring_const_ids(tree: ast.Module) -> set[int]:
    doc_ids: set[int] = set()
    for node in ast.walk(tree):
        if isinstance(node, (ast.Module, ast.ClassDef, ast.FunctionDef, ast.AsyncFunctionDef)):
            if node.body and _is_docstring_expr(node.body[0]):
                doc_ids.add(id(node.body[0].value))
    return doc_ids


def _body_always_raises(stmts: list[ast.stmt]) -> bool:
    return bool(stmts) and any(isinstance(s, ast.Raise) for s in stmts)


def _collect_fail_closed_tbik_const_ids(tree: ast.Module) -> set[int]:
    """Return AST Constant node IDs for ``"tbik_tree"`` inside explicit fail-closed raise guards."""
    allowed_ids: set[int] = set()
    doc_ids = _collect_docstring_const_ids(tree)
    for node in ast.walk(tree):
        if isinstance(node, ast.Raise):
            for sub in ast.walk(node):
                if isinstance(sub, ast.Constant) and isinstance(sub.value, str) and "tbik_tree" in sub.value:
                    allowed_ids.add(id(sub))
        elif isinstance(node, ast.If) and _body_always_raises(node.body):
            # Allow `if algo == "tbik_tree": raise ...` or `if algo in {"tbik_tree", ...}: raise ...`
            # ONLY for positive equality/membership rejection branches (never `not in` allowlists!).
            for sub in ast.walk(node.test):
                if isinstance(sub, ast.Compare) and all(
                    isinstance(op, (ast.Eq, ast.In)) for op in sub.ops
                ):
                    for cmp_node in ast.walk(sub):
                        if (
                            isinstance(cmp_node, ast.Constant)
                            and isinstance(cmp_node.value, str)
                            and cmp_node.value == "tbik_tree"
                        ):
                            allowed_ids.add(id(cmp_node))
        elif (
            isinstance(node, ast.Constant)
            and isinstance(node.value, str)
            and id(node) in doc_ids
            and "tbik_tree" in node.value
            and any(w in node.value.lower() for w in ("retire", "reject"))
        ):
            allowed_ids.add(id(node))
    return allowed_ids


def _is_v1_zero_literal(node: ast.AST | None) -> bool:
    if isinstance(node, ast.Constant):
        if isinstance(node.value, bool):
            return node.value is False
        if isinstance(node.value, int):
            return node.value == 0
        if isinstance(node.value, str):
            return node.value.strip().lower() in {"0", "false"}
    return False


def _find_python_active_v1_runner_sets(tree: ast.Module, rel_path: str) -> list[str]:
    """Detect Python code setting ``VLLM_USE_V2_MODEL_RUNNER`` to ``"0"`` (dict/environ assignment)."""
    hits: list[str] = []
    for node in ast.walk(tree):
        if isinstance(node, ast.Dict):
            for k, v in zip(node.keys, node.values):
                if (
                    isinstance(k, ast.Constant)
                    and k.value == "VLLM_USE_V2_MODEL_RUNNER"
                    and _is_v1_zero_literal(v)
                ):
                    hits.append(f"{rel_path}:{node.lineno}: sets VLLM_USE_V2_MODEL_RUNNER=0 in dict")
        elif isinstance(node, ast.Assign):
            if _is_v1_zero_literal(node.value):
                for target in node.targets:
                    if (
                        isinstance(target, ast.Subscript)
                        and isinstance(target.slice, ast.Constant)
                        and target.slice.value == "VLLM_USE_V2_MODEL_RUNNER"
                    ):
                        hits.append(
                            f"{rel_path}:{node.lineno}: assigns VLLM_USE_V2_MODEL_RUNNER=0"
                        )
        elif isinstance(node, ast.Call):
            fn = node.func
            if (
                isinstance(fn, ast.Attribute)
                and fn.attr == "setdefault"
                and len(node.args) >= 2
                and isinstance(node.args[0], ast.Constant)
                and node.args[0].value == "VLLM_USE_V2_MODEL_RUNNER"
                and _is_v1_zero_literal(node.args[1])
            ):
                hits.append(f"{rel_path}:{node.lineno}: setdefault VLLM_USE_V2_MODEL_RUNNER=0")
    return hits


def find_retired_v1_runner_violations(
    files: Mapping[str, str],
    *,
    repo_paths: Mapping[str, Path] | None = None,
) -> list[str]:
    """Scan ``src/``, ``tools/``, ``entry/``, ``configs/`` for retired vLLM V1 runner routes."""
    violations: list[str] = []
    v1_quick_tokens = (
        "gpu_model_runner",
        "mamba_utils",
        "preprocess_mamba",
        "sampling_graph",
        "WholeSamplerGraph",
        "PrebuiltParallelSampler",
        "install_chunk_synced_lazy_driver",
        "VLLM_USE_V2_MODEL_RUNNER",
    )
    for rel_path in sorted(files):
        if _is_vendored_rel(rel_path):
            continue
        source = files[rel_path]
        if not any(tok in source for tok in v1_quick_tokens):
            continue
        allow_gemma4_v1 = rel_path in _LEGACY_GEMMA4_V1_TOOL_ALLOWLIST

        if rel_path.endswith(".py"):
            tree = _parse_source(
                rel_path,
                source,
                repo_path=repo_paths.get(rel_path) if repo_paths else None,
            )
            if tree is None:
                continue
            doc_ids = _collect_docstring_const_ids(tree)
            violations.extend(_find_python_active_v1_runner_sets(tree, rel_path))
            for node in ast.walk(tree):
                if isinstance(node, ast.Import):
                    for alias in node.names:
                        for mod_prefix in RETIRED_V1_MODULES:
                            if allow_gemma4_v1 and mod_prefix == "vllm.v1.worker.gpu_model_runner":
                                continue
                            if _matches_module_prefix(alias.name, mod_prefix):
                                violations.append(
                                    f"{rel_path}:{node.lineno}: retired V1 import `import {alias.name}`"
                                )
                elif isinstance(node, ast.ImportFrom):
                    resolved = _resolve_import_from(rel_path, node)
                    for mod_prefix in RETIRED_V1_MODULES:
                        if allow_gemma4_v1 and mod_prefix == "vllm.v1.worker.gpu_model_runner":
                            continue
                        if _matches_module_prefix(resolved, mod_prefix):
                            violations.append(
                                f"{rel_path}:{node.lineno}: retired V1 import `from {resolved} import ...`"
                            )
                    for alias in node.names:
                        if alias.name == "*":
                            continue
                        if alias.name in RETIRED_V1_SYMBOLS or alias.name == "sampling_graph":
                            violations.append(
                                f"{rel_path}:{node.lineno}: retired V1 symbol import `{alias.name}`"
                            )
                        full_target = f"{resolved}.{alias.name}" if resolved else alias.name
                        for mod_prefix in RETIRED_V1_MODULES:
                            if allow_gemma4_v1 and mod_prefix == "vllm.v1.worker.gpu_model_runner":
                                continue
                            if _matches_module_prefix(full_target, mod_prefix):
                                violations.append(
                                    f"{rel_path}:{node.lineno}: retired V1 import `{full_target}`"
                                )
                elif isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
                    if node.name in RETIRED_V1_SYMBOLS:
                        violations.append(
                            f"{rel_path}:{node.lineno}: retired V1 definition `{node.name}`"
                        )
                elif isinstance(node, ast.Name):
                    if node.id in RETIRED_V1_SYMBOLS:
                        violations.append(
                            f"{rel_path}:{node.lineno}: retired V1 symbol reference `{node.id}`"
                        )
                elif isinstance(node, ast.Attribute):
                    if node.attr in RETIRED_V1_SYMBOLS:
                        violations.append(
                            f"{rel_path}:{node.lineno}: retired V1 attribute reference `.{node.attr}`"
                        )
                elif (
                    isinstance(node, ast.Constant)
                    and isinstance(node.value, str)
                    and id(node) not in doc_ids
                ):
                    val = node.value
                    for mod_prefix in RETIRED_V1_MODULES:
                        if allow_gemma4_v1 and mod_prefix == "vllm.v1.worker.gpu_model_runner":
                            continue
                        if mod_prefix in val:
                            violations.append(
                                f"{rel_path}:{node.lineno}: retired V1 module string `{mod_prefix}`"
                            )
                    for sym in (*sorted(RETIRED_V1_SYMBOLS), "sampling_graph"):
                        if sym in val:
                            violations.append(
                                f"{rel_path}:{node.lineno}: retired V1 string `{sym}`"
                            )
        else:
            for lineno, line in enumerate(source.splitlines(), 1):
                stripped = line.lstrip()
                if stripped.startswith("#"):
                    continue
                for token in (
                    *RETIRED_V1_MODULES,
                    *sorted(RETIRED_V1_SYMBOLS),
                    "sampling_graph",
                ):
                    if token in line:
                        violations.append(
                            f"{rel_path}:{lineno}: retired V1 token `{token}`"
                        )
                if _ACTIVE_V1_RUNNER_TEXT_RE.search(line):
                    violations.append(
                        f"{rel_path}:{lineno}: active VLLM_USE_V2_MODEL_RUNNER=0 setting"
                    )
    return sorted(set(violations))


def find_retired_qwen38_source_build_violations(
    files: Mapping[str, str],
    *,
    repo_paths: Mapping[str, Path] | None = None,
) -> list[str]:
    """Scan ``src/``, ``tools/``, ``entry/``, ``configs/`` for retired Q38 ``tbik_tree`` baggage."""
    violations: list[str] = []
    quick_tokens = (
        "tbik_tree",
        "symm_p2p_enabled",
        "VLLM_CUSTOM_ALLREDUCE_ALGO",
        *RETIRED_Q38_SOURCE_BUILD_TOKENS,
    )
    for rel_path in sorted(files):
        if _is_vendored_rel(rel_path):
            continue
        source = files[rel_path]
        if not any(tok in source for tok in quick_tokens):
            continue

        is_config_yaml = rel_path.startswith("configs/rl/") and rel_path.endswith((".yaml", ".yml"))
        is_tools = rel_path.startswith("tools/")
        is_src = rel_path.startswith("src/")

        if (is_config_yaml or is_tools) and "VLLM_CUSTOM_ALLREDUCE_ALGO" in source:
            for lineno, line in enumerate(source.splitlines(), 1):
                if line.lstrip().startswith("#"):
                    continue
                if "VLLM_CUSTOM_ALLREDUCE_ALGO" in line:
                    violations.append(
                        f"{rel_path}:{lineno}: retired `VLLM_CUSTOM_ALLREDUCE_ALGO` in configs/rl or tools/"
                    )

        if rel_path.endswith(".py"):
            tree = _parse_source(
                rel_path,
                source,
                repo_path=repo_paths.get(rel_path) if repo_paths else None,
            )
            if tree is None:
                continue
            allow_fail_closed_tbik = rel_path in _TBIK_FAIL_CLOSED_GUARD_MODULES
            allowed_tbik_const_ids = (
                _collect_fail_closed_tbik_const_ids(tree) if allow_fail_closed_tbik else set()
            )
            for node in ast.walk(tree):
                if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
                    if node.name in RETIRED_TBIK_ATTR_SYMBOLS or "tbik_tree" in node.name:
                        violations.append(
                            f"{rel_path}:{node.lineno}: retired symbol definition `{node.name}`"
                        )
                elif isinstance(node, ast.arg):
                    if node.arg in RETIRED_TBIK_ATTR_SYMBOLS or "tbik_tree" in node.arg:
                        violations.append(
                            f"{rel_path}:{node.lineno}: retired parameter `{node.arg}`"
                        )
                elif isinstance(node, ast.Name):
                    if node.id in RETIRED_TBIK_ATTR_SYMBOLS or "tbik_tree" in node.id:
                        violations.append(
                            f"{rel_path}:{node.lineno}: retired identifier `{node.id}`"
                        )
                elif isinstance(node, ast.Attribute):
                    if node.attr in RETIRED_TBIK_ATTR_SYMBOLS or "tbik_tree" in node.attr:
                        violations.append(
                            f"{rel_path}:{node.lineno}: retired attribute `.{node.attr}`"
                        )
                elif isinstance(node, ast.Import):
                    for alias in node.names:
                        for tok in RETIRED_Q38_SOURCE_BUILD_TOKENS:
                            if tok in alias.name:
                                violations.append(
                                    f"{rel_path}:{node.lineno}: retired import `{alias.name}`"
                                )
                elif isinstance(node, ast.ImportFrom):
                    mod_str = node.module or ""
                    for tok in RETIRED_Q38_SOURCE_BUILD_TOKENS:
                        if tok in mod_str or any(tok in a.name for a in node.names):
                            violations.append(
                                f"{rel_path}:{node.lineno}: retired import referencing `{tok}`"
                            )
                elif isinstance(node, ast.Constant) and isinstance(node.value, str):
                    val = node.value
                    for tok in (*RETIRED_TBIK_ATTR_SYMBOLS, *RETIRED_Q38_SOURCE_BUILD_TOKENS):
                        if tok in val:
                            violations.append(
                                f"{rel_path}:{node.lineno}: retired source-build token `{tok}`"
                            )
                    if "tbik_tree" in val:
                        if is_src and id(node) in allowed_tbik_const_ids:
                            continue
                        violations.append(
                            f"{rel_path}:{node.lineno}: retired `tbik_tree` string literal"
                        )
        else:
            for lineno, line in enumerate(source.splitlines(), 1):
                if line.lstrip().startswith("#"):
                    continue
                for tok in (
                    "tbik_tree",
                    *sorted(RETIRED_TBIK_ATTR_SYMBOLS),
                    *RETIRED_Q38_SOURCE_BUILD_TOKENS,
                ):
                    if tok in line:
                        violations.append(
                            f"{rel_path}:{lineno}: retired Q38 source-build token `{tok}`"
                        )
    return sorted(set(violations))


def find_patch_manifest_parity_violations(patches_root: Path) -> list[str]:
    """Verify every subdirectory under ``patches/`` matches ``patches/manifest.toml`` 1:1."""
    manifest_path = patches_root / "manifest.toml"
    if not manifest_path.is_file():
        return [f"Missing patches manifest: {manifest_path}"]

    data = tomllib.loads(manifest_path.read_text(encoding="utf-8"))
    series = data.get("series")
    if not isinstance(series, list) or not series:
        return [f"{manifest_path}: expected non-empty [[series]] table"]

    violations: list[str] = []
    declared_dirs: set[str] = set()
    for idx, entry in enumerate(series):
        rel_dir = entry.get("directory")
        if not isinstance(rel_dir, str) or not rel_dir.strip():
            violations.append(f"{manifest_path}: series[{idx}] missing valid `directory`")
            continue
        if rel_dir in declared_dirs:
            violations.append(f"{manifest_path}: duplicate series directory `{rel_dir}`")
        declared_dirs.add(rel_dir)

    actual_dirs = {
        p.name
        for p in patches_root.iterdir()
        if p.is_dir() and not p.name.startswith(".") and p.name != "__pycache__"
    }

    for orphan in sorted(actual_dirs - declared_dirs):
        violations.append(
            f"patches/{orphan}/: orphan patch directory not listed in patches/manifest.toml"
        )
    for missing in sorted(declared_dirs - actual_dirs):
        violations.append(
            f"patches/{missing}/: directory declared in patches/manifest.toml does not exist"
        )
    for rel_dir in sorted(declared_dirs & actual_dirs):
        sub = patches_root / rel_dir
        if not (sub / "README.md").is_file():
            violations.append(f"patches/{rel_dir}/: missing README.md")
        if not list(sub.glob("*.patch")):
            violations.append(f"patches/{rel_dir}/: contains no *.patch files")

    return violations


@functools.lru_cache(maxsize=1)
def _load_active_code_and_config_files() -> tuple[dict[str, str], dict[str, Path]]:
    texts: dict[str, str] = {}
    paths: dict[str, Path] = {}
    for root_name in ("src", "tools", "entry", "configs"):
        root_dir = REPO_ROOT / root_name
        if not root_dir.is_dir():
            continue
        for file_path in iter_repo_files(
            root_dir,
            suffixes=_SCAN_SUFFIXES,
            skip_dirs=_SKIP_DIR_NAMES,
        ):
            try:
                if file_path.stat().st_size > 2_000_000:
                    continue
            except OSError:
                continue
            rel = file_path.relative_to(REPO_ROOT).as_posix()
            texts[rel] = read_text_cached(file_path)
            paths[rel] = file_path
    return texts, paths


class TestRetiredLegacyRoutesContract:
    def test_synthetic_retired_route_scanners_catch_violations_and_allow_fail_closed_guards(
        self,
    ) -> None:
        bad_v1_files = {
            "src/invariant_kernel/integrations/vllm/qwen3_5/bad_v1.py": (
                "from vllm.v1.worker.gpu_model_runner import GPUModelRunner\n"
                "from vllm.v1.worker import mamba_utils\n"
                "from .sampling_graph import WholeSamplerGraph\n"
                "class PrebuiltParallelSampler(WholeSamplerGraph):\n"
                "    pass\n"
                "def install_chunk_synced_lazy_driver():\n"
                "    return mamba_utils.preprocess_mamba\n"
            ),
            "configs/rl/models/bad.yaml": (
                "env_vars:\n"
                '  VLLM_USE_V2_MODEL_RUNNER: "0"\n'
            ),
            "tools/bad_v1_tool.py": (
                'ENV = {"VLLM_USE_V2_MODEL_RUNNER": "0"}\n'
            ),
        }
        v1_hits = find_retired_v1_runner_violations(bad_v1_files)
        for expected in (
            "vllm.v1.worker.gpu_model_runner",
            "vllm.v1.worker.mamba_utils",
            "sampling_graph",
            "WholeSamplerGraph",
            "PrebuiltParallelSampler",
            "install_chunk_synced_lazy_driver",
            "preprocess_mamba",
            "VLLM_USE_V2_MODEL_RUNNER=0",
        ):
            assert any(expected in h for h in v1_hits), f"missing {expected!r} in {v1_hits}"

        clean_v2_files = {
            "src/invariant_kernel/integrations/vllm/gdn_v2_common.py": (
                "import os\n"
                "from vllm.v1.worker.gpu.model_runner import GPUModelRunner\n"
                "def assert_v2_model_runner() -> None:\n"
                '    if os.environ.get("VLLM_USE_V2_MODEL_RUNNER") == "0":\n'
                '        raise RuntimeError("vLLM V1 model runner is retired")\n'
            ),
            "src/invariant_kernel/integrations/vllm/qwen3_5/prefix_cache.py": (
                "# Historical comment about preprocess_mamba is ignored by AST scanner.\n"
                "VAL = 1\n"
            ),
        }
        assert find_retired_v1_runner_violations(clean_v2_files) == []

        bad_q38_files = {
            "src/invariant_kernel/integrations/vllm/symm_p2p.py": (
                "class SymmP2PAllReduce:\n"
                "    tbik_tree_enabled = True\n"
                "    symm_p2p_enabled = True\n"
            ),
            "src/invariant_kernel/integrations/vllm/qwen3_8/tp.py": (
                '_ALGORITHM = "tbik_tree"\n'
                'def check(a):\n'
                '    if a not in (None, "symm_p2p", "tbik_tree", "1stage"):\n'
                '        raise RuntimeError("bad")\n'
            ),
            "configs/rl/models/qwen38.yaml": (
                "env_vars:\n"
                '  VLLM_CUSTOM_ALLREDUCE_ALGO: "tbik_tree"\n'
            ),
            "tools/bench_vllm_standalone.py": (
                'ENV = {"VLLM_CUSTOM_ALLREDUCE_ALGO": "1stage"}\n'
                'REF = "patches/qwen38_vllm"\n'
                'DOC = "qwen38-vllm-source-environment"\n'
            ),
        }
        q38_hits = find_retired_qwen38_source_build_violations(bad_q38_files)
        for expected in (
            "tbik_tree_enabled",
            "symm_p2p_enabled",
            "tbik_tree",
            "VLLM_CUSTOM_ALLREDUCE_ALGO",
            "patches/qwen38_vllm",
            "qwen38-vllm-source-environment",
        ):
            assert any(expected in h for h in q38_hits), f"missing {expected!r} in {q38_hits}"

        clean_q38_fail_closed = {
            "src/invariant_kernel/integrations/vllm/qwen3_8/tp.py": (
                "import os\n"
                '_ALGORITHM_ENV = "VLLM_CUSTOM_ALLREDUCE_ALGO"\n'
                "def register() -> None:\n"
                "    requested = os.environ.get(_ALGORITHM_ENV)\n"
                '    if requested == "tbik_tree":\n'
                '        raise RuntimeError("tbik_tree C++ source-build route is retired")\n'
                '    if requested not in {None, "symm_p2p", "1stage"}:\n'
                '        raise RuntimeError(f"unsupported {requested!r}")\n'
            ),
        }
        assert find_retired_qwen38_source_build_violations(clean_q38_fail_closed) == []

    def test_synthetic_patch_manifest_parity_catches_orphan_and_missing_dirs(
        self, tmp_path: Path
    ) -> None:
        patches_dir = tmp_path / "patches"
        (patches_dir / "vllm").mkdir(parents=True)
        (patches_dir / "vllm" / "README.md").write_text("# vllm\n", encoding="utf-8")
        (patches_dir / "vllm" / "0001-seam.patch").write_text("diff\n", encoding="utf-8")
        (patches_dir / "qwen38_vllm").mkdir(parents=True)
        (patches_dir / "manifest.toml").write_text(
            'schema_version = 1\n\n'
            '[[series]]\nname = "vllm"\ndirectory = "vllm"\n\n'
            '[[series]]\nname = "deep_gemm"\ndirectory = "deep_gemm"\n',
            encoding="utf-8",
        )

        hits = find_patch_manifest_parity_violations(patches_dir)
        assert any("patches/qwen38_vllm/: orphan patch directory" in h for h in hits), hits
        assert any("patches/deep_gemm/: directory declared in patches/manifest.toml does not exist" in h for h in hits), hits

        (patches_dir / "qwen38_vllm").rmdir()
        (patches_dir / "deep_gemm").mkdir()
        (patches_dir / "deep_gemm" / "README.md").write_text("# dg\n", encoding="utf-8")
        (patches_dir / "deep_gemm" / "0001-dg.patch").write_text("diff\n", encoding="utf-8")
        assert find_patch_manifest_parity_violations(patches_dir) == []

    def test_retired_v1_runner_files_and_references_absent(self) -> None:
        """Retired vLLM V1 runner modules, hooks, and active VLLM_USE_V2_MODEL_RUNNER=0 must not exist."""
        surviving = [p for p in RETIRED_V1_DELETED_PATHS if (REPO_ROOT / p).exists()]
        assert not surviving, f"Retired V1 runner file(s) still exist on disk: {surviving}"

        texts, paths = _load_active_code_and_config_files()
        violations = find_retired_v1_runner_violations(texts, repo_paths=paths)
        assert not violations, (
            "Retired vLLM V1 runner import/reference violation(s) found:\n"
            + "\n".join(f"  - {v}" for v in violations)
        )

    def test_retired_qwen38_source_build_and_profilers_absent(self) -> None:
        """Retired Q38 tbik_tree source-build baggage, dead profilers, and validator allowlist entries must stay absent."""
        surviving = [p for p in RETIRED_Q38_DELETED_PATHS if (REPO_ROOT / p).exists()]
        assert not surviving, f"Retired Q38 source-build/profiler path(s) still exist: {surviving}"

        from entry.rl.validate import ALLOWED_VEOMNI_ARM_DIFF_EXACT

        assert "ray_kwargs.ray_init.runtime_env.env_vars.VLLM_USE_V2_MODEL_RUNNER" not in ALLOWED_VEOMNI_ARM_DIFF_EXACT
        assert "ray_kwargs.ray_init.runtime_env.env_vars.VLLM_CUSTOM_ALLREDUCE_ALGO" not in ALLOWED_VEOMNI_ARM_DIFF_EXACT

        from invariant_kernel.integrations.verl.qwen3_8 import rl_contract

        assert "tbik_tree" not in rl_contract._SUPPORTED_CUSTOM_AR_ALGOS

        texts, paths = _load_active_code_and_config_files()
        violations = find_retired_qwen38_source_build_violations(texts, repo_paths=paths)
        assert not violations, (
            "Retired Q38 C++ tbik_tree / source-build violation(s) found:\n"
            + "\n".join(f"  - {v}" for v in violations)
        )

    def test_patches_subdirectories_match_manifest_toml_parity(self) -> None:
        """Every directory under patches/ must match patches/manifest.toml 1:1 (blocks orphan patch dirs)."""
        violations = find_patch_manifest_parity_violations(REPO_ROOT / "patches")
        assert not violations, (
            "patches/ vs patches/manifest.toml parity violation(s):\n"
            + "\n".join(f"  - {v}" for v in violations)
        )

    def test_active_ssot_docs_omit_deleted_qwen38_vllm_patch_dir(self) -> None:
        """Active root/SSOT docs must not cite deleted patches/qwen38_vllm/ directories."""
        ssot_docs = [
            REPO_ROOT / "ARCHITECTURE.md",
            REPO_ROOT / "README.md",
            REPO_ROOT / "patches" / "README.md",
            REPO_ROOT / "docs" / "README.md",
            REPO_ROOT / "docs" / "environment.md",
            *(REPO_ROOT / "docs" / "implementation").glob("*.md"),
            *(REPO_ROOT / "docs" / "runbooks").glob("*.md"),
        ]
        hits: list[str] = []
        for doc_path in ssot_docs:
            if not doc_path.exists():
                continue
            text = doc_path.read_text(encoding="utf-8")
            for lineno, line in enumerate(text.splitlines(), 1):
                if "qwen38_vllm" in line:
                    hits.append(f"{doc_path.relative_to(REPO_ROOT).as_posix()}:{lineno}")
        assert not hits, (
            "Deleted qwen38_vllm patch dir still cited in active SSOT doc(s): "
            + ", ".join(hits)
        )
