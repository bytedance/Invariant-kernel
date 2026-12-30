#!/usr/bin/env python3
# Copyright (c) 2026 ByteDance Ltd. and/or its affiliates
# SPDX-License-Identifier: MIT

"""Diff-driven reverse-import impact selector for pre-release GPU regression gates.

Builds the live AST module-import graph over ``src/invariant_kernel/**/*.py`` and
``tests/**/*.py`` plus path-prefix matching for ``configs/rl/`` and
``tools/kernel_benchmark/campaigns/`` to compute the exact GPU regression rungs
required for a git diff (``docs/testing.md``):

1. Layer 1 (Fast GPU pytest): reverse-reachable GPU test files grouped by
   ``[kernels]``, ``[trainer]``, ``[vllm]``, ``[verl]`` (and ``[contracts]``).
2. Layer 2 (Kernel benchmark): affected model ``--tier fast`` + ``--canary-plus1``
   campaigns when ``kernels/`` changed.
3. Layer 3 (Standalone vLLM / SFT): ``tools/bench_vllm_standalone.py`` when
   ``integrations/vllm/`` changed; ``tools/bench_veomni_train_standalone.py`` when
   ``integrations/veomni/`` or ``integrations/transformers/`` changed.
4. Layer 4 (RL smoke): affected model RL recipes when ``integrations/verl/`` or
   ``configs/rl/`` changed.

Standalone pure-Python CLI (stdlib only; requires neither CUDA nor ``PYTHONPATH=tests``).
"""

from __future__ import annotations

import argparse
import ast
from collections import defaultdict, deque
from dataclasses import dataclass, field
import json
import os
from pathlib import Path
import re
import subprocess
from typing import Any, Sequence

MODEL_FAMILIES: tuple[str, ...] = (
    "deepseek_v41",
    "inkling2",
    "glm5",
    "gemma4",
    "qwen35",
    "qwen38",
    "qwen4",
)

_MODEL_ALIASES: dict[str, tuple[str, ...]] = {
    "deepseek_v41": ("deepseek_v41", "dsv41"),
    "inkling2": ("inkling2",),
    "glm5": ("glm5",),
    "gemma4": ("gemma4",),
    "qwen35": ("qwen35", "qwen3_5"),
    "qwen38": ("qwen38", "qwen3_8"),
    "qwen4": ("qwen4_35b", "qwen4"),
}

_MODEL_PROFILE_MAP: dict[str, str] = {
    "deepseek_v41": "deepseek_v41",
    "inkling2": "inkling2",
    "glm5": "glm5",
    "gemma4": "gemma4",
    "qwen35": "qwen35",
    "qwen38": "qwen38",
    "qwen4": "qwen4_35b",
}

_MODEL_CAMPAIGN_MAP: dict[str, str] = {
    "deepseek_v41": "tools/kernel_benchmark/campaigns/deepseek_v41.toml",
    "inkling2": "tools/kernel_benchmark/campaigns/inkling2.toml",
    "glm5": "tools/kernel_benchmark/campaigns/glm5.toml",
    "gemma4": "tools/kernel_benchmark/campaigns/gemma4.toml",
    "qwen35": "tools/kernel_benchmark/campaigns/qwen35.toml",
    "qwen38": "tools/kernel_benchmark/campaigns/qwen38.toml",
    "qwen4": "tools/kernel_benchmark/campaigns/qwen4_35b.toml",
}

# Per-model standalone vLLM, SFT topology, and RL smoke specs (mirrors
# tools/run_release_qualification.py::RELEASE_MODELS; verified 1:1 by contract tests).
_MODEL_STANDALONE_SPECS: dict[str, dict[str, Any]] = {
    "gemma4": {
        "vllm_arm": "both",
        "vllm_tp": 1,
        "sft_nnodes": 1,
        "sft_nproc_per_node": 8,
        "sft_arm": "invariant_veomni",
        "sft_fsdp_cpu_offload": False,
        "sft_extra_args": (),
        "rl_recipe": "configs/rl/recipes/gemma4_geo3k.yaml",
        "rl_arm": "invariant_hf",
        "rl_steps": 20,
    },
    "qwen35": {
        "vllm_arm": "both",
        "vllm_tp": 1,
        "sft_nnodes": 1,
        "sft_nproc_per_node": 8,
        "sft_arm": "invariant_veomni_fp8",
        "sft_fsdp_cpu_offload": False,
        "sft_extra_args": (),
        "rl_recipe": "configs/rl/recipes/qwen35_geo3k_fp8.yaml",
        "rl_arm": "invariant_veomni_fp8",
        "rl_steps": 20,
    },
    "qwen38": {
        "vllm_arm": "both",
        "vllm_tp": 4,
        "sft_nnodes": 1,
        "sft_nproc_per_node": 8,
        "sft_arm": "invariant_veomni_fp8",
        "sft_fsdp_cpu_offload": False,
        "sft_extra_args": (),
        "rl_recipe": "configs/rl/recipes/qwen38_dapo_8gpu.yaml",
        "rl_arm": "invariant_veomni",
        "rl_steps": 20,
    },
    "qwen4": {
        "vllm_arm": "both",
        "vllm_tp": 1,
        "sft_nnodes": 1,
        "sft_nproc_per_node": 8,
        "sft_arm": "invariant_veomni_fp8",
        "sft_fsdp_cpu_offload": False,
        "sft_extra_args": (),
        "rl_recipe": "configs/rl/recipes/qwen4_35b_geo3k_fp8.yaml",
        "rl_arm": "invariant_veomni_fp8",
        "rl_steps": 20,
    },
    "glm5": {
        "vllm_arm": "invariant_fp8",
        "vllm_tp": 8,
        "sft_nnodes": 4,
        "sft_nproc_per_node": 8,
        "sft_arm": "invariant_veomni_fp8",
        "sft_fsdp_cpu_offload": True,
        "sft_extra_args": (),
        "rl_recipe": "configs/rl/recipes/glm5_dapo_fp8_32gpu.yaml",
        "rl_arm": "invariant_veomni_fp8",
        "rl_steps": 10,
    },
    "inkling2": {
        "vllm_arm": "invariant_fp8",
        "vllm_tp": 8,
        "sft_nnodes": 4,
        "sft_nproc_per_node": 8,
        "sft_arm": "invariant_veomni_fp8",
        "sft_fsdp_cpu_offload": True,
        "sft_extra_args": (),
        "rl_recipe": "configs/rl/recipes/inkling2_small_geo3k_fp8_32gpu.yaml",
        "rl_arm": "invariant_veomni_fp8",
        "rl_steps": 10,
    },
    "deepseek_v41": {
        "vllm_arm": "invariant_fp8",
        "vllm_tp": 8,
        "sft_nnodes": 4,
        "sft_nproc_per_node": 8,
        "sft_arm": "invariant_veomni_fp8",
        "sft_fsdp_cpu_offload": True,
        "sft_extra_args": ("--async-activation-offload",),
        "rl_recipe": "configs/rl/recipes/deepseek_v41_dapo_fp8_32gpu.yaml",
        "rl_arm": "invariant_veomni_fp8",
        "rl_steps": 10,
    },
}


def _build_layer3_standalone_commands(
    vllm_models: Sequence[str],
    sft_models: Sequence[str],
    *,
    gpus_per_node: int = 8,
) -> tuple[str, ...]:
    """Build topology- and arm-accurate Layer 3 standalone vLLM and VeOmni SFT commands."""
    gpn = max(1, int(gpus_per_node))
    cmds: list[str] = []
    for m in vllm_models:
        prof = _MODEL_PROFILE_MAP[m]
        spec = _MODEL_STANDALONE_SPECS[m]
        cmds.append(
            f"python tools/bench_vllm_standalone.py --model-profile {prof} "
            f"--arm {spec['vllm_arm']} --tp {spec['vllm_tp']} --check-zero-ulp"
        )
    for m in sft_models:
        prof = _MODEL_PROFILE_MAP[m]
        spec = _MODEL_STANDALONE_SPECS[m]
        total_gpus = int(spec["sft_nnodes"]) * int(spec["sft_nproc_per_node"])
        nproc = min(total_gpus, gpn)
        nnodes = max(1, (total_gpus + nproc - 1) // nproc)
        launcher = (
            f"torchrun --standalone --nproc_per_node={nproc}"
            if nnodes == 1
            else f"torchrun --nnodes={nnodes} --nproc_per_node={nproc}"
        )
        parts = [
            launcher,
            "tools/bench_veomni_train_standalone.py",
            f"--model-profile {prof}",
            f"--arm {spec['sft_arm']}",
            f"--nnodes {nnodes}",
            "--include-optimizer-step",
            "--profile-breakdown",
        ]
        if spec["sft_fsdp_cpu_offload"]:
            parts.append("--fsdp-cpu-offload")
        for extra_arg in spec["sft_extra_args"]:
            parts.append(str(extra_arg))
        cmds.append(" ".join(parts))
    return tuple(cmds)


def _build_layer4_rl_commands(
    affected_models: Sequence[str],
    layer4_rl_recipes: Sequence[str],
) -> tuple[tuple[str, ...], tuple[str, ...]]:
    """Return distinct ``(layer4_rl_validate_cmds, layer4_rl_smoke_cmds)`` tuples."""
    validate_cmds = tuple(
        f"python -m entry.rl.main validate --recipe {r}" for r in layer4_rl_recipes
    )
    smoke_cmds: list[str] = []
    seen_recipes: set[str] = set()
    recipe_set = set(layer4_rl_recipes)
    for m in affected_models:
        spec = _MODEL_STANDALONE_SPECS.get(m)
        if spec is None:
            continue
        recipe = str(spec["rl_recipe"])
        if recipe_set and recipe not in recipe_set:
            # Prefer a matching impacted recipe for this model if the canonical one wasn't selected.
            aliases = _MODEL_ALIASES.get(m, (m,))
            matched = [r for r in layer4_rl_recipes if any(a in r for a in aliases)]
            if not matched:
                continue
            recipe = matched[0]
        if recipe in seen_recipes:
            continue
        seen_recipes.add(recipe)
        smoke_cmds.append(
            f"python -m entry.rl.main launch --recipe {recipe} "
            f"--arm {spec['rl_arm']} --set trainer.total_training_steps={int(spec['rl_steps'])}"
        )
    return validate_cmds, tuple(smoke_cmds)

_SKIP_DIRS: frozenset[str] = frozenset(
    {"__pycache__", ".git", ".pytest_cache", ".venv", ".mypy_cache", ".ruff_cache"}
)
_BOUNDARY_ORDER: tuple[str, ...] = ("kernels", "trainer", "vllm", "verl", "contracts")
BACKEND_QUEUES: tuple[str, ...] = ("sm100", "sm103", "sm90")
_GPU_MARKER_RE = re.compile(r"\bpytest\.mark\.(?:gpu|blackwell|hopper|sm90|sm100|sm100_only|sm103)\b")
_CUDA_GUARD_RE = re.compile(
    r"skipif\([^\n]*(?:cuda|sm90|sm100|sm103|supported_gpu|model_support|multi_gpu)"
    r"|(?:^|[^\w.])_?require_(?:sm90|sm100|sm100_only|sm103|supported_gpu|model_supported|multi_gpu|cuda)\s*\("
    r"|pytest\.skip\([^\n]*(?:cuda|sm90|sm100|sm103|b200|b300|gb300|hopper)",
    re.IGNORECASE | re.MULTILINE,
)
_GPU_SKIP_REASON_RE = re.compile(
    r"cuda|sm90|sm100|sm103|b200|b300|gb300|hopper|h20|h100|gpu|quack",
    re.IGNORECASE,
)
_SM90_PATH_RE = re.compile(r"(?:^|[/_])sm90(?:[/_.]|$)", re.IGNORECASE)
_SM100_PATH_RE = re.compile(r"(?:^|[/_])sm100(?:[/_.]|$)", re.IGNORECASE)
_SM103_PATH_RE = re.compile(r"(?:^|[/_])sm103(?:[/_.]|$)", re.IGNORECASE)


def infer_target_backends(
    changed_files: Sequence[str],
    *,
    requires_gpu_regression: bool,
) -> tuple[str, ...]:
    """Infer minimal hardware backend queues to trigger for a diff.

    - Hopper-only ``sm90*`` (e.g. ``arch_profiles/sm90.py``, ``sm90_<op>.py``) → ``('sm90',)``.
    - SM103-only ``sm103*`` (e.g. ``arch_profiles/sm103.py``, ``sm103_<op>.py``) → ``('sm103',)``.
    - SM100 ``sm100*`` (shared by SM103 via fallback) → ``('sm100', 'sm103')``.
    - Shared base / arch / ops / integration edits → all ``('sm100', 'sm103', 'sm90')``.
    - Non-GPU diffs → ``()``.
    """
    if not requires_gpu_regression:
        return ()
    selected: set[str] = set()
    for rel in changed_files:
        norm = rel.lstrip("./")
        if not (
            norm.startswith(_SRC_PREFIX)
            or norm.startswith("tests/")
            or norm.startswith("configs/rl/")
            or norm.startswith("tools/kernel_benchmark/")
        ):
            continue
        if norm.startswith("tests/contracts/"):
            continue
        stem = Path(norm).name
        if _SM90_PATH_RE.search(stem):
            selected.add("sm90")
        elif _SM103_PATH_RE.search(stem):
            selected.add("sm103")
        elif _SM100_PATH_RE.search(stem):
            selected.update(("sm100", "sm103"))
        else:
            return BACKEND_QUEUES
    if not selected:
        return BACKEND_QUEUES
    return tuple(b for b in BACKEND_QUEUES if b in selected)


_PROFILE_TO_FAMILY: dict[str, str] = {v: k for k, v in _MODEL_PROFILE_MAP.items()}


def _load_model_supported_backends(repo_root: Path) -> dict[str, tuple[str, ...]]:
    """AST-extract per-model ``supported_sms`` from ``src/invariant_kernel/support.py``."""
    support_path = repo_root / "src" / "invariant_kernel" / "support.py"
    if not support_path.is_file():
        return {}
    try:
        tree = ast.parse(support_path.read_text(encoding="utf-8"))
    except (OSError, SyntaxError):
        return {}

    result: dict[str, tuple[str, ...]] = {}
    for node in tree.body:
        val = None
        if isinstance(node, ast.AnnAssign) and isinstance(node.target, ast.Name):
            if node.target.id == "MODEL_SUPPORT_MATRIX":
                val = node.value
        elif isinstance(node, ast.Assign):
            if any(isinstance(t, ast.Name) and t.id == "MODEL_SUPPORT_MATRIX" for t in node.targets):
                val = node.value
        if not isinstance(val, ast.Dict):
            continue
        for k_node, v_node in zip(val.keys, val.values):
            if not (isinstance(k_node, ast.Constant) and isinstance(k_node.value, str)):
                continue
            if not isinstance(v_node, ast.Call):
                continue
            sms_node = v_node.args[1] if len(v_node.args) >= 2 else None
            if sms_node is None:
                for kw in v_node.keywords:
                    if kw.arg == "supported_sms":
                        sms_node = kw.value
                        break
            sms: set[int] = set()
            if isinstance(sms_node, ast.Call) and sms_node.args:
                container = sms_node.args[0]
                if isinstance(container, (ast.Set, ast.Tuple, ast.List)):
                    for elt in container.elts:
                        if isinstance(elt, ast.Constant) and isinstance(elt.value, int):
                            sms.add(int(elt.value))
            if sms:
                fam = _PROFILE_TO_FAMILY.get(k_node.value, k_node.value)
                backends = tuple(b for b in BACKEND_QUEUES if int(b[2:]) in sms)
                result[fam] = backends
    return result


def compute_model_backend_matrix(
    models: Sequence[str],
    target_backends: Sequence[str],
    supported_by_model: dict[str, tuple[str, ...]],
) -> dict[str, tuple[str, ...]]:
    """Intersect ``models × target_backends`` with each model's declared ``supported_sms``."""
    target_set = set(target_backends)
    matrix: dict[str, tuple[str, ...]] = {}
    for model in models:
        allowed = supported_by_model.get(model, BACKEND_QUEUES)
        matched = tuple(b for b in BACKEND_QUEUES if b in target_set and b in allowed)
        if matched:
            matrix[model] = matched
    return matrix
_PKG_PREFIX = "invariant_kernel"
_SRC_PREFIX = "src/invariant_kernel/"
_MULTI_MODEL_BARREL_INITS: frozenset[str] = frozenset(
    {
        "invariant_kernel",
        "invariant_kernel.kernels",
        "invariant_kernel.integrations",
        "invariant_kernel.ops",
        "invariant_kernel.nn",
        "invariant_kernel.integrations.vllm",
        "invariant_kernel.integrations.transformers",
        "invariant_kernel.integrations.veomni",
        "invariant_kernel.integrations.verl",
    }
)
_NON_SPREADING_HUBS: frozenset[str] = _MULTI_MODEL_BARREL_INITS | frozenset(
    {
        "invariant_kernel.integrations.vllm.plugin",
        "invariant_kernel.integrations.vllm.contract",
        "invariant_kernel.integrations.veomni.main_ppo",
        "invariant_kernel.integrations.verl.gate1",
        "invariant_kernel.support",
        "invariant_kernel.vllm",
        "invariant_kernel.transformers",
        "invariant_kernel.veomni",
    }
)
_ALL_MODEL_HUBS: frozenset[str] = frozenset(
    {
        "invariant_kernel",
        "invariant_kernel.support",
        "invariant_kernel.ops",
        "invariant_kernel.nn",
        "invariant_kernel.vllm",
        "invariant_kernel.transformers",
        "invariant_kernel.veomni",
        "invariant_kernel.integrations.vllm.plugin",
        "invariant_kernel.integrations.vllm.contract",
        "invariant_kernel.integrations.veomni.main_ppo",
        "invariant_kernel.integrations.verl.gate1",
    }
)


@dataclass(frozen=True)
class _TestFileMeta:
    relpath: str
    boundary: str
    has_gpu_marker: bool
    has_cuda_guard: bool

    @property
    def is_gpu(self) -> bool:
        return self.has_gpu_marker or self.has_cuda_guard


@dataclass(frozen=True)
class ImpactReport:
    base: str
    head: str
    changed_files: tuple[str, ...]
    reachable_src_modules: tuple[str, ...]
    affected_models: tuple[str, ...]
    touched_kernels: bool
    touched_integrations: bool
    touched_vllm: bool
    touched_trainer_integrations: bool
    touched_rl: bool
    requires_gpu_regression: bool
    status: str
    layer1_gpu_tests: dict[str, tuple[str, ...]]
    layer1_marked_gpu_files: tuple[str, ...]
    layer1_cuda_guarded_files: tuple[str, ...]
    cpu_impacted_tests: dict[str, tuple[str, ...]]
    layer2_campaigns: tuple[str, ...]
    layer3_vllm_models: tuple[str, ...]
    layer3_sft_models: tuple[str, ...]
    layer4_rl_recipes: tuple[str, ...]
    commands: dict[str, tuple[str, ...]]
    target_backends: tuple[str, ...] = ()
    gpus_per_node: int = 8
    model_backend_matrix: dict[str, tuple[str, ...]] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        return {
            "base": self.base,
            "head": self.head,
            "status": self.status,
            "requires_gpu_regression": self.requires_gpu_regression,
            "target_backends": list(self.target_backends),
            "gpus_per_node": self.gpus_per_node,
            "model_backend_matrix": {k: list(v) for k, v in self.model_backend_matrix.items()},
            "touched": {
                "kernels": self.touched_kernels,
                "integrations": self.touched_integrations,
                "vllm": self.touched_vllm,
                "trainer_integrations": self.touched_trainer_integrations,
                "rl": self.touched_rl,
            },
            "changed_files": list(self.changed_files),
            "reachable_src_modules": list(self.reachable_src_modules),
            "affected_models": list(self.affected_models),
            "layer1_gpu_tests": {k: list(v) for k, v in self.layer1_gpu_tests.items()},
            "layer1_marked_gpu_files": list(self.layer1_marked_gpu_files),
            "layer1_cuda_guarded_files": list(self.layer1_cuda_guarded_files),
            "cpu_impacted_tests": {k: list(v) for k, v in self.cpu_impacted_tests.items()},
            "layer2_campaigns": list(self.layer2_campaigns),
            "layer3_vllm_models": list(self.layer3_vllm_models),
            "layer3_sft_models": list(self.layer3_sft_models),
            "layer4_rl_recipes": list(self.layer4_rl_recipes),
            "commands": {k: list(v) for k, v in self.commands.items()},
        }


def _find_repo_root(start: Path | None = None) -> Path:
    anchor = Path(__file__).resolve() if start is None else start.resolve()
    if anchor.is_file():
        anchor = anchor.parent
    for cand in (anchor, *anchor.parents):
        if (cand / "pyproject.toml").is_file():
            return cand
    return Path(__file__).resolve().parents[1]


def _walk_py_files(root: Path) -> list[Path]:
    if not root.is_dir():
        return []
    out: list[Path] = []
    stack: list[Path] = [root]
    while stack:
        cur = stack.pop()
        try:
            with os.scandir(cur) as entries:
                for entry in entries:
                    if entry.is_dir(follow_symlinks=False):
                        if entry.name not in _SKIP_DIRS:
                            stack.append(Path(entry.path))
                    elif entry.is_file(follow_symlinks=True) and entry.name.endswith(".py"):
                        out.append(Path(entry.path))
        except OSError:
            continue
    out.sort()
    return out


def _src_relpath_to_module(relpath: str) -> tuple[str, bool] | None:
    if not relpath.startswith(_SRC_PREFIX) or not relpath.endswith(".py"):
        return None
    inner = relpath[len("src/") : -3]
    parts = inner.split("/")
    if parts[-1] == "__init__":
        return ".".join(parts[:-1]), True
    return ".".join(parts), False


def _infer_models_from_text(text: str) -> list[str]:
    lower = text.lower()
    found: list[str] = []
    for family in MODEL_FAMILIES:
        for alias in _MODEL_ALIASES[family]:
            if re.search(rf"(?<![a-z0-9]){re.escape(alias)}(?![a-z0-9])", lower):
                found.append(family)
                break
    return found


def _resolve_known_module(name: str, known_modules: set[str]) -> str | None:
    if not name or (name != _PKG_PREFIX and not name.startswith(_PKG_PREFIX + ".")):
        return None
    cur = name
    while cur:
        if cur in known_modules:
            return cur
        if "." not in cur:
            break
        cur = cur.rsplit(".", 1)[0]
    return name


def _extract_pkg_imports(
    source: str,
    *,
    current_module: str | None,
    is_package_init: bool,
    known_modules: set[str],
) -> set[str]:
    try:
        tree = ast.parse(source)
    except SyntaxError:
        return set()

    pkg_parts: list[str] = []
    if current_module:
        pkg_parts = current_module.split(".") if is_package_init else current_module.split(".")[:-1]

    targets: set[str] = set()
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            for alias in node.names:
                resolved = _resolve_known_module(alias.name, known_modules)
                if resolved is not None:
                    targets.add(resolved)
        elif isinstance(node, ast.ImportFrom):
            base: str | None = None
            if node.level > 0:
                if pkg_parts:
                    up = node.level - 1
                    prefix = pkg_parts[: len(pkg_parts) - up] if up <= len(pkg_parts) else []
                    base = ".".join((*prefix, node.module)) if node.module else ".".join(prefix)
            else:
                base = node.module or ""
            if not base or (base != _PKG_PREFIX and not base.startswith(_PKG_PREFIX + ".")):
                continue
            matched_sub = False
            for alias in node.names:
                if alias.name == "*":
                    continue
                cand = f"{base}.{alias.name}"
                if cand in known_modules:
                    targets.add(cand)
                    matched_sub = True
            if not matched_sub:
                resolved = _resolve_known_module(base, known_modules)
                if resolved is not None:
                    targets.add(resolved)
        elif isinstance(node, ast.Call) and node.args:
            func = node.func
            is_imp_mod = (
                (isinstance(func, ast.Attribute) and func.attr == "import_module")
                or (isinstance(func, ast.Name) and func.id == "import_module")
            )
            if is_imp_mod and isinstance(node.args[0], ast.Constant) and isinstance(node.args[0].value, str):
                resolved = _resolve_known_module(node.args[0].value, known_modules)
                if resolved is not None:
                    targets.add(resolved)
    return targets


def _load_expected_gpu_skip_files(repo_root: Path) -> set[str]:
    skips_path = repo_root / "tests" / "expected_skips.txt"
    if not skips_path.is_file():
        return set()
    gpu_files: set[str] = set()
    for line in skips_path.read_text(encoding="utf-8", errors="ignore").splitlines():
        s = line.strip()
        if not s or s.startswith("#"):
            continue
        mod, _, reason = s.partition("\t")
        if _GPU_SKIP_REASON_RE.search(reason):
            gpu_files.add(mod.strip().replace("\\", "/"))
    return gpu_files


def _test_boundary(relpath: str) -> str:
    parts = relpath.split("/")
    if len(parts) >= 3 and parts[0] == "tests" and parts[1] in _BOUNDARY_ORDER:
        return parts[1]
    return "contracts"


def git_changed_files(repo_root: Path, base: str, head: str = "HEAD") -> list[str]:
    """Return sorted POSIX paths changed between ``base`` and ``head`` (merge-base 3-dot diff)."""
    cmd = ["git", "-C", str(repo_root), "diff", "--name-only", f"{base}...{head}"]
    proc = subprocess.run(cmd, capture_output=True, text=True, check=False)
    if proc.returncode != 0:
        raise RuntimeError(
            f"git diff failed (rc={proc.returncode}) for {base}...{head}: {proc.stderr.strip()}"
        )
    return sorted({line.strip().replace("\\", "/") for line in proc.stdout.splitlines() if line.strip()})


def analyze_impact(
    repo_root: Path,
    changed_files: Sequence[str],
    *,
    base: str = "",
    head: str = "HEAD",
    gpus_per_node: int = 8,
) -> ImpactReport:
    """Compute reverse-reachable modules, affected models, and 4-rung GPU commands."""
    root = repo_root.resolve()
    normalized = tuple(
        sorted({f.replace("\\", "/").removeprefix("./") for f in changed_files if f.strip()})
    )

    # 1. Index all src/invariant_kernel modules.
    src_files = _walk_py_files(root / "src" / _PKG_PREFIX)
    mod_to_src: dict[str, str] = {}
    mod_is_init: dict[str, bool] = {}
    for p in src_files:
        rel = p.relative_to(root).as_posix()
        parsed = _src_relpath_to_module(rel)
        if parsed is not None:
            mod, is_init = parsed
            mod_to_src[mod] = rel
            mod_is_init[mod] = is_init
    known_modules: set[str] = set(mod_to_src)

    # 2. Build reverse & forward import graphs across src/ and forward test->src map.
    rev_src: dict[str, set[str]] = defaultdict(set)
    fwd_src: dict[str, set[str]] = defaultdict(set)
    for mod, rel in mod_to_src.items():
        source = (root / rel).read_text(encoding="utf-8", errors="ignore")
        for target in _extract_pkg_imports(
            source,
            current_module=mod,
            is_package_init=mod_is_init[mod],
            known_modules=known_modules,
        ):
            if target != mod:
                rev_src[target].add(mod)
                fwd_src[mod].add(target)

    # Link convention-routed arch backends (<pkg>.<op>_sm<XX> or legacy <pkg>.sm<XX>_<op>)
    # to their sibling <pkg>.<op> entrypoint, and arch_profiles.sm* plugins to arch_profiles.
    arch_profiles_pkg = "invariant_kernel.kernels.common.arch_profiles"
    conv_prefix_re = re.compile(r"^sm\d+_(.+)$")
    conv_suffix_re = re.compile(r"^(.+)_sm\d+$")
    for mod in known_modules:
        if mod.startswith(f"{arch_profiles_pkg}.sm") and arch_profiles_pkg in known_modules:
            rev_src[mod].add(arch_profiles_pkg)
            fwd_src[arch_profiles_pkg].add(mod)
        if "." not in mod:
            continue
        pkg, leaf = mod.rsplit(".", 1)
        m = conv_suffix_re.match(leaf) or conv_prefix_re.match(leaf)
        if m:
            parent_op = f"{pkg}.{m.group(1)}"
            if parent_op in known_modules and parent_op != mod:
                rev_src[mod].add(parent_op)
                fwd_src[parent_op].add(mod)

    expected_gpu_skips = _load_expected_gpu_skip_files(root)
    mod_to_tests: dict[str, set[str]] = defaultdict(set)
    test_meta: dict[str, _TestFileMeta] = {}
    for p in _walk_py_files(root / "tests"):
        rel = p.relative_to(root).as_posix()
        if not p.name.startswith("test_"):
            continue
        source = p.read_text(encoding="utf-8", errors="ignore")
        meta = _TestFileMeta(
            relpath=rel,
            boundary=_test_boundary(rel),
            has_gpu_marker=bool(_GPU_MARKER_RE.search(source)),
            has_cuda_guard=(rel in expected_gpu_skips) or bool(_CUDA_GUARD_RE.search(source)),
        )
        test_meta[rel] = meta
        for target in _extract_pkg_imports(
            source,
            current_module=None,
            is_package_init=False,
            known_modules=known_modules,
        ):
            mod_to_tests[target].add(rel)

    # 3. Seed reverse BFS from changed src/ files and direct test/config/campaign matches.
    seed_mods: set[str] = set()
    impacted_tests: set[str] = set()
    affected_models_set: set[str] = set()

    touched_kernels = False
    touched_integrations = False
    touched_vllm = False
    touched_trainer_integrations = False
    touched_rl = False
    touched_campaign_models: set[str] = set()

    for rel in normalized:
        if rel.startswith(
            (
                "src/invariant_kernel/kernels/",
                "src/invariant_kernel/ops/",
                "src/invariant_kernel/nn/",
            )
        ):
            touched_kernels = True
        if rel.startswith(
            (
                "src/invariant_kernel/integrations/",
                "src/invariant_kernel/support.py",
                "src/invariant_kernel/vllm.py",
                "src/invariant_kernel/transformers.py",
                "src/invariant_kernel/veomni.py",
            )
        ):
            touched_integrations = True
        if (
            rel.startswith("src/invariant_kernel/integrations/vllm/")
            or rel
            in (
                "src/invariant_kernel/support.py",
                "src/invariant_kernel/vllm.py",
                "tools/bench_vllm_standalone.py",
            )
        ):
            touched_vllm = True
            if "tests/vllm/test_bench_vllm_standalone.py" in test_meta:
                impacted_tests.add("tests/vllm/test_bench_vllm_standalone.py")
        if (
            rel.startswith("src/invariant_kernel/integrations/veomni/")
            or rel.startswith("src/invariant_kernel/integrations/transformers/")
            or rel
            in (
                "src/invariant_kernel/support.py",
                "src/invariant_kernel/transformers.py",
                "src/invariant_kernel/veomni.py",
                "tools/bench_veomni_train_standalone.py",
            )
        ):
            touched_trainer_integrations = True
            if (
                rel == "tools/bench_veomni_train_standalone.py"
                and "tests/trainer/test_bench_veomni_train_standalone.py" in test_meta
            ):
                impacted_tests.add("tests/trainer/test_bench_veomni_train_standalone.py")
        if rel.startswith(("src/invariant_kernel/integrations/verl/", "configs/rl/", "entry/rl/")):
            touched_rl = True
            rl_models = _infer_models_from_text(rel)
            if rl_models:
                affected_models_set.update(rl_models)
            elif rel in ("configs/rl/base.yaml",) or rel.startswith("entry/rl/"):
                affected_models_set.update(MODEL_FAMILIES)
            if "tests/verl/test_rl_entry_and_configs.py" in test_meta:
                impacted_tests.add("tests/verl/test_rl_entry_and_configs.py")
        if rel.startswith("tools/kernel_benchmark/campaigns/") and rel.endswith(".toml"):
            for m in _infer_models_from_text(rel):
                touched_campaign_models.add(m)
                affected_models_set.add(m)

        parsed = _src_relpath_to_module(rel)
        if parsed is not None:
            mod, is_init = parsed
            seed_mods.add(mod)
            if is_init:
                prefix = mod + "."
                for known in known_modules:
                    if known.startswith(prefix):
                        seed_mods.add(known)
        elif rel in test_meta:
            impacted_tests.add(rel)

    # Public facade modules under ops/ and nn/ wrap underlying kernels/* directly.
    # Include their imported kernel modules in the seed set so editing e.g. ops/gemma4.py
    # or ops/linear.py selects the underlying kernel/model GPU tests and campaigns.
    facade_kernel_seeds: set[str] = set()
    for mod in list(seed_mods):
        if mod.startswith(("invariant_kernel.ops.", "invariant_kernel.nn.")):
            for target in fwd_src.get(mod, ()):
                if target.startswith("invariant_kernel.kernels."):
                    facade_kernel_seeds.add(target)
    seed_mods.update(facade_kernel_seeds)

    # Reverse BFS over src/ modules with narrow multi-model hub pruning:
    # - Only top-level/layer multi-model barrel __init__.py files and explicit multi-model
    #   dispatch hubs (_NON_SPREADING_HUBS) halt cross-model spreading; single-family /
    #   single-operator subpackage __init__.py facades (e.g. kernels.gdn.cute_bwd,
    #   kernels.qwen38.qsa.backward) propagate reverse imports normally.
    # - Once BFS enters a model-specific subgraph, a model-agnostic hub importing that
    #   model (e.g. fp8_all_gather / _common isinstance checks) is treated as a sink so
    #   changes in one model never cross-infect sibling models.
    reachable_mods: set[str] = set(seed_mods)
    non_hub_reachable: set[str] = set(seed_mods)
    visited: set[tuple[str, bool]] = set()
    queue: deque[tuple[str, bool]] = deque()
    for mod in seed_mods:
        in_model = bool(_infer_models_from_text(mod))
        visited.add((mod, in_model))
        queue.append((mod, in_model))

    while queue:
        cur, in_model = queue.popleft()
        if cur not in seed_mods and cur in _NON_SPREADING_HUBS:
            continue
        for importer in rev_src.get(cur, ()):
            imp_models = _infer_models_from_text(importer)
            if in_model and not imp_models:
                reachable_mods.add(importer)
                continue
            nxt_in_model = in_model or bool(imp_models)
            is_hub = (importer not in seed_mods) and (importer in _NON_SPREADING_HUBS)
            reachable_mods.add(importer)
            if not is_hub:
                non_hub_reachable.add(importer)
            if (importer, nxt_in_model) not in visited:
                visited.add((importer, nxt_in_model))
                queue.append((importer, nxt_in_model))

    for mod in non_hub_reachable:
        impacted_tests.update(mod_to_tests.get(mod, ()))
        affected_models_set.update(_infer_models_from_text(mod))
    for hub_mod in reachable_mods - non_hub_reachable:
        for test_rel in mod_to_tests.get(hub_mod, ()):
            if not _infer_models_from_text(test_rel):
                impacted_tests.add(test_rel)

    # Direct edits to multi-model registration/facade hubs affect every model they
    # dispatch/import and must pull matching boundary GPU tests.
    for mod in seed_mods:
        if mod in _NON_SPREADING_HUBS:
            for target in fwd_src.get(mod, ()):
                affected_models_set.update(_infer_models_from_text(target))
            if mod in _ALL_MODEL_HUBS:
                affected_models_set.update(MODEL_FAMILIES)
            if mod in (
                "invariant_kernel.support",
                "invariant_kernel.vllm",
                "invariant_kernel.integrations.vllm.plugin",
                "invariant_kernel.integrations.vllm.contract",
            ):
                for rel, meta in test_meta.items():
                    if meta.boundary == "vllm" and meta.is_gpu:
                        impacted_tests.add(rel)
            if mod in (
                "invariant_kernel.support",
                "invariant_kernel.transformers",
                "invariant_kernel.veomni",
                "invariant_kernel.integrations.veomni.main_ppo",
            ):
                for rel, meta in test_meta.items():
                    if meta.boundary == "trainer" and meta.is_gpu:
                        impacted_tests.add(rel)
            if mod == "invariant_kernel.integrations.verl.gate1":
                for rel, meta in test_meta.items():
                    if meta.boundary == "verl" and meta.is_gpu:
                        impacted_tests.add(rel)
            if mod in ("invariant_kernel.ops", "invariant_kernel.nn"):
                if "tests/contracts/test_public_api_and_examples_contracts.py" in test_meta:
                    impacted_tests.add("tests/contracts/test_public_api_and_examples_contracts.py")

    # When RL configs changed for specific models, include matching tests/verl/* tests.
    if touched_rl:
        for rel in test_meta:
            if not rel.startswith("tests/verl/"):
                continue
            rel_models = _infer_models_from_text(rel)
            if rel_models and any(m in affected_models_set for m in rel_models):
                impacted_tests.add(rel)

    # Infer models from directly edited (non-contract) test files only — never from
    # transitively matched cross-model test filenames.
    for rel in normalized:
        if rel in test_meta and not rel.startswith("tests/contracts/"):
            affected_models_set.update(_infer_models_from_text(rel))

    affected_models = tuple(m for m in MODEL_FAMILIES if m in affected_models_set)

    # 4. Partition impacted tests into GPU (Layer 1) vs CPU-only, grouped by boundary.
    layer1_gpu: dict[str, list[str]] = {b: [] for b in _BOUNDARY_ORDER}
    cpu_tests: dict[str, list[str]] = {b: [] for b in _BOUNDARY_ORDER}
    marked_gpu: list[str] = []
    cuda_guarded: list[str] = []

    for rel in sorted(impacted_tests):
        meta = test_meta.get(rel)
        if meta is None:
            continue
        if meta.is_gpu:
            layer1_gpu[meta.boundary].append(rel)
            if meta.has_gpu_marker:
                marked_gpu.append(rel)
            else:
                cuda_guarded.append(rel)
        else:
            cpu_tests[meta.boundary].append(rel)

    layer1_gpu_frozen = {b: tuple(v) for b, v in layer1_gpu.items() if v}
    cpu_tests_frozen = {b: tuple(v) for b, v in cpu_tests.items() if v}

    # 5. Layer 2–4 targets & ready-to-run commands.
    campaign_models = affected_models if affected_models else (MODEL_FAMILIES if touched_kernels else ())
    layer2_campaigns = tuple(
        _MODEL_CAMPAIGN_MAP[m]
        for m in MODEL_FAMILIES
        if (m in campaign_models or m in touched_campaign_models)
        and (touched_kernels or m in touched_campaign_models)
        and (root / _MODEL_CAMPAIGN_MAP[m]).is_file()
    )

    layer3_vllm_models = affected_models if touched_vllm else ()
    layer3_sft_models = affected_models if touched_trainer_integrations else ()

    rl_recipes: list[str] = []
    if touched_rl:
        recipes_dir = root / "configs" / "rl" / "recipes"
        if recipes_dir.is_dir():
            for p in sorted(recipes_dir.glob("*.yaml")):
                rel = p.relative_to(root).as_posix()
                r_models = _infer_models_from_text(p.name)
                if not affected_models or any(m in affected_models for m in r_models):
                    rl_recipes.append(rel)
    layer4_rl_recipes = tuple(rl_recipes)

    requires_gpu = bool(
        touched_kernels
        or touched_integrations
        or touched_rl
        or bool(layer1_gpu_frozen)
        or bool(layer2_campaigns)
    )
    status = "GPU_REGRESSION_REQUIRED" if requires_gpu else "CPU_ONLY_SUFFICIENT"
    target_backends = infer_target_backends(
        normalized, requires_gpu_regression=requires_gpu
    )
    arch_flag = f" --arch {target_backends[0]}" if len(target_backends) == 1 else " --arch auto"

    commands: dict[str, tuple[str, ...]] = {}
    l1_cmds: list[str] = []
    if marked_gpu:
        l1_cmds.append(f'pytest -m "gpu and not full and not e2e"{arch_flag} ' + " ".join(marked_gpu))
    if cuda_guarded:
        l1_cmds.append(f'pytest -m "not full and not e2e"{arch_flag} ' + " ".join(cuda_guarded))
    if l1_cmds:
        commands["layer1_gpu_pytest"] = tuple(l1_cmds)

    if layer2_campaigns:
        l2_cmds: list[str] = []
        for cfg in layer2_campaigns:
            l2_cmds.append(f"python -m tools.kernel_benchmark campaign --config {cfg} --tier fast")
            l2_cmds.append(f"python -m tools.kernel_benchmark campaign --config {cfg} --canary-plus1")
        commands["layer2_kernel_benchmark"] = tuple(l2_cmds)

    l3_cmds = _build_layer3_standalone_commands(
        layer3_vllm_models, layer3_sft_models, gpus_per_node=gpus_per_node
    )
    if l3_cmds:
        commands["layer3_standalone"] = l3_cmds

    if layer4_rl_recipes:
        l4_val_cmds, l4_smoke_cmds = _build_layer4_rl_commands(
            affected_models, layer4_rl_recipes
        )
        commands["layer4_rl_validate"] = l4_val_cmds
        if l4_smoke_cmds:
            commands["layer4_rl_smoke"] = l4_smoke_cmds

    supported_by_model = _load_model_supported_backends(root)
    model_backend_matrix = compute_model_backend_matrix(
        affected_models, target_backends, supported_by_model
    )

    return ImpactReport(
        base=base,
        head=head,
        changed_files=normalized,
        reachable_src_modules=tuple(sorted(reachable_mods)),
        affected_models=affected_models,
        touched_kernels=touched_kernels,
        touched_integrations=touched_integrations,
        touched_vllm=touched_vllm,
        touched_trainer_integrations=touched_trainer_integrations,
        touched_rl=touched_rl,
        requires_gpu_regression=requires_gpu,
        status=status,
        layer1_gpu_tests=layer1_gpu_frozen,
        layer1_marked_gpu_files=tuple(marked_gpu),
        layer1_cuda_guarded_files=tuple(cuda_guarded),
        cpu_impacted_tests=cpu_tests_frozen,
        layer2_campaigns=layer2_campaigns,
        layer3_vllm_models=layer3_vllm_models,
        layer3_sft_models=layer3_sft_models,
        layer4_rl_recipes=layer4_rl_recipes,
        commands=commands,
        target_backends=target_backends,
        gpus_per_node=gpus_per_node,
        model_backend_matrix=model_backend_matrix,
    )


def analyze_all_models(
    repo_root: Path,
    *,
    head: str = "HEAD",
    gpus_per_node: int = 8,
) -> ImpactReport:
    """Emit the complete 7-model Layer 1–4 pre-release qualification plan."""
    root = repo_root.resolve()
    expected_gpu_skips = _load_expected_gpu_skip_files(root)

    layer1_gpu: dict[str, list[str]] = {b: [] for b in _BOUNDARY_ORDER}
    marked_gpu: list[str] = []
    cuda_guarded: list[str] = []
    for p in _walk_py_files(root / "tests"):
        rel = p.relative_to(root).as_posix()
        if not p.name.startswith("test_"):
            continue
        source = p.read_text(encoding="utf-8", errors="ignore")
        has_gpu_marker = bool(_GPU_MARKER_RE.search(source))
        has_cuda_guard = (rel in expected_gpu_skips) or bool(_CUDA_GUARD_RE.search(source))
        if not (has_gpu_marker or has_cuda_guard):
            continue
        layer1_gpu[_test_boundary(rel)].append(rel)
        if has_gpu_marker:
            marked_gpu.append(rel)
        else:
            cuda_guarded.append(rel)

    layer1_gpu_frozen = {b: tuple(sorted(v)) for b, v in layer1_gpu.items() if v}
    marked_gpu_sorted = tuple(sorted(marked_gpu))
    cuda_guarded_sorted = tuple(sorted(cuda_guarded))

    layer2_campaigns = tuple(
        _MODEL_CAMPAIGN_MAP[m]
        for m in MODEL_FAMILIES
        if (root / _MODEL_CAMPAIGN_MAP[m]).is_file()
    )
    recipes_dir = root / "configs" / "rl" / "recipes"
    layer4_rl_recipes = (
        tuple(p.relative_to(root).as_posix() for p in sorted(recipes_dir.glob("*.yaml")))
        if recipes_dir.is_dir()
        else ()
    )

    commands: dict[str, tuple[str, ...]] = {}
    l1_cmds: list[str] = []
    non_lifecycle_marked = [
        f for f in marked_gpu_sorted if f != "tests/verl/test_e2e_tiny_model_lifecycle.py"
    ]
    if non_lifecycle_marked:
        l1_cmds.append('pytest -m "gpu and not full and not e2e" ' + " ".join(non_lifecycle_marked))
    if cuda_guarded_sorted:
        l1_cmds.append('pytest -m "not full and not e2e" ' + " ".join(cuda_guarded_sorted))
    if "tests/verl/test_e2e_tiny_model_lifecycle.py" in marked_gpu_sorted:
        l1_cmds.append('pytest -m "gpu and full" tests/verl/test_e2e_tiny_model_lifecycle.py')
    if l1_cmds:
        commands["layer1_gpu_pytest"] = tuple(l1_cmds)

    if layer2_campaigns:
        l2_cmds: list[str] = []
        for cfg in layer2_campaigns:
            l2_cmds.append(f"python -m tools.kernel_benchmark campaign --config {cfg} --tier fast")
            l2_cmds.append(f"python -m tools.kernel_benchmark campaign --config {cfg} --canary-plus1")
        commands["layer2_kernel_benchmark"] = tuple(l2_cmds)

    commands["layer3_standalone"] = _build_layer3_standalone_commands(
        MODEL_FAMILIES, MODEL_FAMILIES, gpus_per_node=gpus_per_node
    )

    if layer4_rl_recipes:
        l4_val_cmds, l4_smoke_cmds = _build_layer4_rl_commands(
            MODEL_FAMILIES, layer4_rl_recipes
        )
        commands["layer4_rl_validate"] = l4_val_cmds
        if l4_smoke_cmds:
            commands["layer4_rl_smoke"] = l4_smoke_cmds

    supported_by_model = _load_model_supported_backends(root)
    model_backend_matrix = compute_model_backend_matrix(
        MODEL_FAMILIES, BACKEND_QUEUES, supported_by_model
    )

    return ImpactReport(
        base="<all-models>",
        head=head,
        changed_files=(),
        reachable_src_modules=(),
        affected_models=MODEL_FAMILIES,
        touched_kernels=True,
        touched_integrations=True,
        touched_vllm=True,
        touched_trainer_integrations=True,
        touched_rl=True,
        requires_gpu_regression=True,
        status="GPU_REGRESSION_REQUIRED",
        layer1_gpu_tests=layer1_gpu_frozen,
        layer1_marked_gpu_files=marked_gpu_sorted,
        layer1_cuda_guarded_files=cuda_guarded_sorted,
        cpu_impacted_tests={},
        layer2_campaigns=layer2_campaigns,
        layer3_vllm_models=MODEL_FAMILIES,
        layer3_sft_models=MODEL_FAMILIES,
        layer4_rl_recipes=layer4_rl_recipes,
        commands=commands,
        target_backends=BACKEND_QUEUES,
        gpus_per_node=gpus_per_node,
        model_backend_matrix=model_backend_matrix,
    )


def format_text_report(report: ImpactReport, *, commands_only: bool = False) -> str:
    """Format a human-readable summary or raw copy-paste commands."""
    if commands_only:
        lines: list[str] = []
        for layer, cmds in report.commands.items():
            lines.append(f"# {layer}")
            lines.extend(cmds)
        if not lines:
            return "# CPU_ONLY_SUFFICIENT: no GPU regression commands required"
        return "\n".join(lines)

    out: list[str] = [
        f"Status: {report.status} (requires_gpu_regression={report.requires_gpu_regression})",
        f"Diff: {report.base or '<explicit>'}..{report.head} ({len(report.changed_files)} changed files, "
        f"{len(report.reachable_src_modules)} reverse-reachable src modules)",
        "Affected models: " + (", ".join(report.affected_models) if report.affected_models else "none"),
        "Target GPU backends: "
        + (", ".join(report.target_backends) if report.target_backends else "none (CPU only)")
        + f" (gpus_per_node={report.gpus_per_node})",
    ]
    if report.model_backend_matrix:
        pairs = ", ".join(
            f"{m}=[{','.join(bs)}]" for m, bs in report.model_backend_matrix.items()
        )
        out.append(f"Model-backend matrix: {pairs}")
    if report.requires_gpu_regression:
        out.append(
            "NOTE: CPU-only `pytest --contract` skips GPU tests; execute required rungs on target backends below."
        )

    out.append("\n[Layer 1] Fast GPU pytest:")
    if report.layer1_gpu_tests:
        for boundary in _BOUNDARY_ORDER:
            files = report.layer1_gpu_tests.get(boundary)
            if files:
                out.append(f"  [{boundary}] ({len(files)}): " + ", ".join(files))
        for cmd in report.commands.get("layer1_gpu_pytest", ()):
            out.append(f"  $ {cmd}")
    else:
        out.append("  (none)")

    out.append("\n[Layer 2] Kernel benchmark (--tier fast / --canary-plus1):")
    if report.layer2_campaigns:
        for cfg in report.layer2_campaigns:
            out.append(f"  - {cfg}")
    else:
        out.append("  (none)")

    out.append("\n[Layer 3] Standalone vLLM / VeOmni SFT:")
    if report.layer3_vllm_models or report.layer3_sft_models:
        if report.layer3_vllm_models:
            out.append("  vLLM profiles: " + ", ".join(_MODEL_PROFILE_MAP[m] for m in report.layer3_vllm_models))
        if report.layer3_sft_models:
            out.append("  SFT profiles:  " + ", ".join(_MODEL_PROFILE_MAP[m] for m in report.layer3_sft_models))
    else:
        out.append("  (none)")

    out.append("\n[Layer 4] RL smoke / config validation:")
    if report.layer4_rl_recipes:
        for r in report.layer4_rl_recipes:
            out.append(f"  - {r}")
    else:
        out.append("  (none)")

    if report.cpu_impacted_tests:
        out.append("\n[CPU] Reverse-reachable CPU-only tests:")
        for boundary in _BOUNDARY_ORDER:
            files = report.cpu_impacted_tests.get(boundary)
            if files:
                out.append(f"  [{boundary}] ({len(files)}): " + ", ".join(files))
    return "\n".join(out)


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Compute reverse-import GPU regression test targets for a git diff."
    )
    parser.add_argument("--base", type=str, default="origin/main", help="Git base ref/SHA.")
    parser.add_argument("--head", type=str, default="HEAD", help="Git head ref/SHA (default: HEAD).")
    parser.add_argument(
        "--all-models",
        action="store_true",
        help="Emit the complete 7-model Layer 1-4 pre-release qualification plan without git diff.",
    )
    parser.add_argument(
        "--gpus-per-node",
        type=int,
        default=8,
        help="GPUs per physical node for Layer 3 multi-node commands (8 for HGX B200/B300, 4 for GB300 NVL72).",
    )
    parser.add_argument("--repo-root", type=Path, default=None, help="Repository root override.")
    parser.add_argument("--json", action="store_true", dest="as_json", help="Emit JSON output.")
    parser.add_argument(
        "--print-commands",
        action="store_true",
        help="Print ready-to-run shell commands only.",
    )
    args = parser.parse_args(argv)

    repo_root = _find_repo_root(args.repo_root)
    if args.all_models:
        report = analyze_all_models(repo_root, head=args.head, gpus_per_node=args.gpus_per_node)
    else:
        changed = git_changed_files(repo_root, args.base, args.head)
        report = analyze_impact(
            repo_root,
            changed,
            base=args.base,
            head=args.head,
            gpus_per_node=args.gpus_per_node,
        )

    if args.as_json:
        print(json.dumps(report.to_dict(), indent=2, sort_keys=True))
    else:
        print(format_text_report(report, commands_only=args.print_commands))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
