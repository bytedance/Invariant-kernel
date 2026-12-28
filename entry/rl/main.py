# Copyright (c) 2026 ByteDance Ltd. and/or its affiliates
# SPDX-License-Identifier: MIT

"""Unified RL experiment CLI: ``compose``, ``validate``, and ``launch``.

Examples::

    python3 -m entry.rl.main compose \\
        --recipe configs/rl/recipes/qwen35_geo3k.yaml \\
        --arm native_veomni --dry-run

    python3 -m entry.rl.main compose \\
        --recipe configs/rl/recipes/qwen35_geo3k.yaml \\
        --arm invariant_veomni --dry-run

    python3 -m entry.rl.main validate \\
        --recipe configs/rl/recipes/qwen35_geo3k.yaml \\
        --arm invariant_veomni --diff-against native_veomni
"""

from __future__ import annotations

import argparse
import copy
from collections.abc import MutableMapping
from dataclasses import dataclass
from datetime import datetime, timezone
import hashlib
from importlib import metadata as importlib_metadata
import json
import os
from pathlib import Path
import re
import shutil
import subprocess
import sys
import tempfile
from typing import Any
from uuid import uuid4

import yaml

from entry.rl.validate import (
    KNOWN_ARMS,
    REPO_ROOT,
    resolve_reward_path,
    validate_arm_isolation,
    validate_rl_config,
)
from tools._common import assert_package_from_repo, prepend_repo_pythonpath

def _default_cache_root() -> str:
    explicit = os.environ.get("CACHE_ROOT", "").strip()
    if explicit:
        return str(Path(explicit).expanduser())
    xdg_cache = os.environ.get("XDG_CACHE_HOME", "").strip()
    base = Path(xdg_cache).expanduser() if xdg_cache else Path.home() / ".cache"
    return str(base / "invariant_kernel" / "rl_cache")


CONFIGS_RL_ROOT = REPO_ROOT / "configs" / "rl"
DEFAULT_CACHE_ROOT = _default_cache_root()
_CACHE_ENV_SUBDIRS: dict[str, str] = {
    "XDG_CACHE_HOME": "",
    "TRITON_CACHE_DIR": "triton",
    "TORCHINDUCTOR_CACHE_DIR": "inductor",
    "CUTE_DSL_CACHE_DIR": "cute_dsl",
    "CUDA_CACHE_PATH": "cuda",
    "QUACK_CACHE_DIR": "quack",
    "DG_JIT_CACHE_DIR": "deepgemm",
    "FLASH_ATTENTION_CUTE_DSL_CACHE_DIR": "fa4_cute",
    "VLLM_CACHE_ROOT": "vllm",
    "WANDB_DIR": "wandb",
}
_INTERP_EXACT_RE = re.compile(r"^\$\{([A-Za-z0-9_.-]+)\}$")
_INTERP_INLINE_RE = re.compile(r"\$\{([A-Za-z0-9_.-]+)\}")
_RAY_ENV_VARS_PREFIX = "ray_kwargs.ray_init.runtime_env.env_vars."
_REPO_ANCHORED_CONFIG_KEYS: tuple[str, ...] = (
    "actor_rollout_ref.model.path",
    "data.train_files",
    "data.val_files",
    "trainer.default_local_dir",
)

_RUNTIME_PACKAGE_NAMES: tuple[str, ...] = (
    "torch",
    "transformers",
    "vllm",
    "verl",
    "veomni",
    "ray",
    "omegaconf",
    "pyyaml",
)


@dataclass(frozen=True)
class ComposedRecipe:
    recipe_path: Path
    arm: str
    layers: tuple[tuple[str, Path], ...]
    config: dict[str, Any]
    resolved_yaml: str
    resolved_sha256: str
    overrides: dict[str, Any]


def sha256_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def sha256_file(path: Path) -> str:
    return sha256_bytes(path.read_bytes())


def deep_merge(base: dict[str, Any], patch: dict[str, Any]) -> dict[str, Any]:
    """Recursively merge ``patch`` into a copy of ``base`` (dicts merge, scalars/lists replace)."""
    merged = copy.deepcopy(base)
    for key, value in patch.items():
        if isinstance(value, dict) and isinstance(merged.get(key), dict):
            merged[key] = deep_merge(merged[key], value)
        else:
            merged[key] = copy.deepcopy(value)
    return merged


def parse_cli_value(raw: str) -> Any:
    """Parse a ``--set KEY=VALUE`` scalar or ``json:...`` literal."""
    if raw.startswith("json:"):
        return json.loads(raw[len("json:") :])
    low = raw.lower()
    if low == "true":
        return True
    if low == "false":
        return False
    if low in {"null", "none"}:
        return None
    for cast in (int, float):
        try:
            return cast(raw)
        except ValueError:
            pass
    return raw


def set_dotted(cfg: dict[str, Any], dotted_key: str, value: Any) -> None:
    parts = [part for part in dotted_key.split(".") if part]
    if not parts:
        raise ValueError(f"Empty override key: {dotted_key!r}")
    cur = cfg
    for part in parts[:-1]:
        nxt = cur.get(part)
        if not isinstance(nxt, dict):
            nxt = {}
            cur[part] = nxt
        cur = nxt
    cur[parts[-1]] = value


def _lookup_dotted(root: dict[str, Any], dotted_key: str) -> tuple[bool, Any]:
    cur: Any = root
    for part in dotted_key.split("."):
        if not isinstance(cur, dict) or part not in cur:
            return False, None
        cur = cur[part]
    return True, cur


def _coerce_env_var_value(value: Any) -> str:
    if isinstance(value, bool):
        return "true" if value else "false"
    if value is None:
        return ""
    return str(value)


def _coerce_ray_env_vars(cfg: dict[str, Any]) -> dict[str, str]:
    """Coerce ``ray_kwargs.ray_init.runtime_env.env_vars`` values to strings for Ray."""
    ray_kwargs = cfg.get("ray_kwargs")
    if not isinstance(ray_kwargs, dict):
        return {}
    ray_init = ray_kwargs.get("ray_init")
    if not isinstance(ray_init, dict):
        return {}
    runtime_env = ray_init.get("runtime_env")
    if not isinstance(runtime_env, dict):
        return {}
    raw_env_vars = runtime_env.get("env_vars")
    if not isinstance(raw_env_vars, dict):
        return {}
    coerced = {str(key): _coerce_env_var_value(value) for key, value in raw_env_vars.items()}
    runtime_env["env_vars"] = coerced
    return coerced


def _ensure_ray_repo_pythonpath(
    env_vars: MutableMapping[str, str],
    repo_root: Path | str = REPO_ROOT,
) -> str:
    """Prepend ``repo_root/src`` then ``repo_root`` to Ray ``env_vars['PYTHONPATH']``."""
    return prepend_repo_pythonpath(env_vars, repo_root, include_src=True)


def _assert_package_from_repo(
    repo_root: Path | str = REPO_ROOT,
    *,
    package: str = "invariant_kernel",
) -> Path:
    """Verify ``package`` resolves inside ``repo_root`` instead of a foreign editable ``.pth``."""
    try:
        return assert_package_from_repo(repo_root, package=package)
    except RuntimeError as exc:
        msg = str(exc)
        if "ray_kwargs.ray_init.runtime_env.env_vars.PYTHONPATH" not in msg:
            msg = msg.rstrip(".") + " and propagate ray_kwargs.ray_init.runtime_env.env_vars.PYTHONPATH."
        raise RuntimeError(msg) from exc


def _resolve_file_logger_root(
    existing: str | None = None,
    *,
    output_dir: str | Path | None = None,
    cache_root: str | Path | None = None,
    default_local_dir: str | Path | None = None,
    repo_root: Path = REPO_ROOT,
) -> str:
    """Return a non-repo-root ``VERL_FILE_LOGGER_ROOT`` so ``FileLogger`` never shadows ``src/``."""
    if output_dir is not None:
        return str(Path(output_dir).expanduser() / "file_logger")
    if cache_root is not None:
        return str(Path(cache_root).expanduser() / "file_logger")
    cleaned = str(existing or "").strip()
    if cleaned and cleaned != ".":
        expanded = str(Path(cleaned).expanduser())
        try:
            if Path(expanded).resolve() != repo_root.resolve():
                return expanded
        except OSError:
            return expanded
    if default_local_dir:
        candidate = Path(str(default_local_dir)).expanduser().parent / "file_logger"
        if candidate.resolve() != repo_root.resolve():
            return str(candidate)
    return str(Path(DEFAULT_CACHE_ROOT).expanduser() / "file_logger")


def resolve_interpolations(config: dict[str, Any]) -> dict[str, Any]:
    """Resolve ``${dotted.path}`` interpolations cleanly without requiring OmegaConf."""
    resolved = copy.deepcopy(config)

    def _resolve_node(node: Any, stack: tuple[str, ...]) -> Any:
        if isinstance(node, dict):
            return {k: _resolve_node(v, stack) for k, v in node.items()}
        if isinstance(node, list):
            return [_resolve_node(item, stack) for item in node]
        if not isinstance(node, str) or "${" not in node:
            return node

        exact = _INTERP_EXACT_RE.match(node)
        if exact:
            ref = exact.group(1)
            if ref in stack:
                raise ValueError(f"Cyclic interpolation: {' -> '.join((*stack, ref))}")
            found, target = _lookup_dotted(resolved, ref)
            if not found:
                raise ValueError(f"Unresolved interpolation reference: ${{{ref}}}")
            return _resolve_node(target, (*stack, ref))

        def _replace(match: re.Match[str]) -> str:
            ref = match.group(1)
            if ref in stack:
                raise ValueError(f"Cyclic interpolation: {' -> '.join((*stack, ref))}")
            found, target = _lookup_dotted(resolved, ref)
            if not found:
                raise ValueError(f"Unresolved interpolation reference: ${{{ref}}}")
            val = _resolve_node(target, (*stack, ref))
            return "" if val is None else str(val)

        return _INTERP_INLINE_RE.sub(_replace, node)

    return _resolve_node(resolved, ())


def resolve_recipe_path(recipe: str | Path, configs_root: Path = CONFIGS_RL_ROOT) -> Path:
    candidate = Path(recipe)
    if candidate.is_file():
        return candidate.resolve()
    if not candidate.is_absolute():
        from_repo = REPO_ROOT / candidate
        if from_repo.is_file():
            return from_repo.resolve()
        name = str(recipe)
        if not name.endswith((".yaml", ".yml")):
            name = f"{name}.yaml"
        from_recipes = configs_root / "recipes" / name
        if from_recipes.is_file():
            return from_recipes.resolve()
    raise FileNotFoundError(f"RL recipe YAML not found: {recipe}")


def _resolve_layer_path(layer_name: str, configs_root: Path) -> Path:
    rel = layer_name if layer_name.endswith((".yaml", ".yml")) else f"{layer_name}.yaml"
    candidate = (configs_root / rel).resolve()
    if not candidate.is_file():
        raise FileNotFoundError(f"Config layer {layer_name!r} not found at {candidate}")
    return candidate


def _load_yaml_dict(path: Path) -> dict[str, Any]:
    raw = yaml.safe_load(path.read_text(encoding="utf-8"))
    if raw is None:
        return {}
    if not isinstance(raw, dict):
        raise ValueError(f"Expected YAML mapping in {path}, got {type(raw).__name__}")
    return raw


def _rewrite_data_dir(value: Any, data_dir: Path) -> Any:
    if isinstance(value, list):
        return [str(data_dir / Path(str(item)).name) for item in value]
    if isinstance(value, str):
        return str(data_dir / Path(value).name)
    return value


def _normalize_local_cli_path(raw: str | Path, repo_root: Path = REPO_ROOT) -> Path:
    """Expand `~` and anchor explicit `./` or `../` local CLI directory paths to `repo_root`."""
    raw_str = str(raw)
    if raw_str.startswith("~"):
        return Path(raw_str).expanduser()
    if raw_str == "." or raw_str.startswith(("./", "../")):
        return (repo_root / raw_str).resolve()
    return Path(raw_str)


def _anchor_repo_relative_path_value(value: Any, repo_root: Path = REPO_ROOT) -> Any:
    """Anchor `./` (or `../`) paths to `repo_root` and expand `~` while preserving HF repo IDs and `${...}`."""
    if isinstance(value, list):
        return [_anchor_repo_relative_path_value(item, repo_root=repo_root) for item in value]
    if not isinstance(value, str):
        return value
    if value == "~" or value.startswith("~"):
        expanded = os.path.expanduser(value)
        if expanded != value:
            return expanded if "${" in expanded else str(Path(expanded))
    if value == ".":
        return str(repo_root.resolve())
    if value.startswith(("./", "../")):
        if "${" not in value:
            return str((repo_root / value).resolve())
        interp_idx = value.index("${")
        slash_idx = value.rfind("/", 0, interp_idx)
        if slash_idx >= 0:
            prefix = value[:slash_idx]
            suffix = value[slash_idx + 1 :]
            anchored_prefix = (repo_root / prefix).resolve().as_posix().rstrip("/")
            return f"{anchored_prefix}/{suffix}"
        if value.startswith("./"):
            return f"{repo_root.resolve().as_posix().rstrip('/')}/{value[2:]}"
    return value


def _anchor_repo_relative_config_paths(cfg: dict[str, Any], repo_root: Path = REPO_ROOT) -> None:
    """Resolve repo-relative `./` paths in model, dataset, and checkpoint output config fields."""
    for dotted_key in _REPO_ANCHORED_CONFIG_KEYS:
        parts = dotted_key.split(".")
        cursor: Any = cfg
        for part in parts[:-1]:
            if not isinstance(cursor, dict) or part not in cursor:
                cursor = None
                break
            cursor = cursor[part]
        if isinstance(cursor, dict) and parts[-1] in cursor:
            cursor[parts[-1]] = _anchor_repo_relative_path_value(cursor[parts[-1]], repo_root=repo_root)


def _collect_layer_chain(
    entries: list[str],
    configs_root: Path,
    *,
    seen: set[Path] | None = None,
) -> list[tuple[str, Path, dict[str, Any]]]:
    seen = set() if seen is None else seen
    chain: list[tuple[str, Path, dict[str, Any]]] = []
    for entry in entries:
        if entry == "_self_":
            continue
        layer_path = _resolve_layer_path(str(entry), configs_root)
        if layer_path in seen:
            raise ValueError(f"Duplicate or cyclic config layer include: {entry!r} ({layer_path})")
        seen.add(layer_path)
        doc = _load_yaml_dict(layer_path)
        nested = doc.get("defaults") or doc.get("extends") or []
        if nested:
            chain.extend(_collect_layer_chain(list(nested), configs_root, seen=seen))
        chain.append((str(entry), layer_path, doc))
    return chain


def compose_recipe(
    recipe: str | Path,
    *,
    arm: str | None = None,
    model_path: str | Path | None = None,
    data_dir: str | Path | None = None,
    output_dir: str | Path | None = None,
    experiment_name: str | None = None,
    cache_root: str | Path | None = None,
    set_overrides: list[str] | None = None,
    configs_root: Path = CONFIGS_RL_ROOT,
) -> ComposedRecipe:
    """Compose a recipe YAML + layered defaults + optional arm & CLI overrides."""
    recipe_path = resolve_recipe_path(recipe, configs_root=configs_root)
    recipe_doc = _load_yaml_dict(recipe_path)

    raw_defaults = list(recipe_doc.get("defaults") or recipe_doc.get("extends") or [])
    if not raw_defaults:
        raise ValueError(f"Recipe {recipe_path} must declare a non-empty 'defaults' or 'extends' list")

    if arm is not None and arm not in KNOWN_ARMS:
        raise ValueError(f"Unsupported --arm {arm!r}; expected one of {KNOWN_ARMS}")

    # Determine and optionally replace the arm layer cleanly.
    resolved_arm: str | None = arm
    effective_defaults: list[str] = []
    replaced_arm = False
    for item in raw_defaults:
        item_str = str(item)
        if item_str.startswith("arms/"):
            default_arm = item_str.split("/", 1)[1].removesuffix(".yaml").removesuffix(".yml")
            if arm is not None:
                effective_defaults.append(f"arms/{arm}")
                replaced_arm = True
            else:
                resolved_arm = default_arm
                effective_defaults.append(item_str)
        else:
            effective_defaults.append(item_str)
    if arm is not None and not replaced_arm:
        effective_defaults.append(f"arms/{arm}")
    if resolved_arm is None:
        raise ValueError(
            f"Recipe {recipe_path} did not declare an 'arms/<name>' layer and --arm was not supplied"
        )

    chain = _collect_layer_chain(effective_defaults, configs_root)
    arm_chain: list[str] = []
    for layer_name, _layer_path, _doc in chain:
        if layer_name.startswith("arms/"):
            arm_name = layer_name.split("/", 1)[1].removesuffix(".yaml").removesuffix(".yml")
            if arm_name not in arm_chain:
                arm_chain.append(arm_name)
    if resolved_arm not in arm_chain:
        arm_chain.append(resolved_arm)

    merged: dict[str, Any] = {}
    deferred_arm_overrides: list[dict[str, Any]] = []

    for _layer_name, _layer_path, doc in chain:
        arm_map = doc.get("_arm_overrides")
        if isinstance(arm_map, dict):
            for arm_name in arm_chain:
                if isinstance(arm_map.get(arm_name), dict):
                    deferred_arm_overrides.append(arm_map[arm_name])
        clean_doc = {k: v for k, v in doc.items() if k not in {"defaults", "extends", "_arm_overrides"}}
        merged = deep_merge(merged, clean_doc)

    # Apply per-model arm wiring after the base arm layer so single-variable diffs stay exact.
    for arm_patch in deferred_arm_overrides:
        merged = deep_merge(merged, arm_patch)

    # Apply recipe-specific overrides (strip directive keys).
    recipe_body = {
        k: v for k, v in recipe_doc.items() if k not in {"defaults", "extends", "_arm_overrides"}
    }
    merged = deep_merge(merged, recipe_body)

    # Prune engine-specific section that does not belong to the active model_engine.
    model_engine = merged.get("model_engine")
    if model_engine == "veomni":
        merged.get("actor_rollout_ref", {}).get("actor", {}).pop("fsdp_config", None)
        merged.get("actor_rollout_ref", {}).get("ref", {}).pop("fsdp_config", None)
    elif model_engine == "dp":
        merged.get("actor_rollout_ref", {}).get("actor", {}).pop("veomni", None)
        merged.get("actor_rollout_ref", {}).get("ref", {}).pop("veomni", None)

    # Apply explicit CLI overrides.
    recorded_overrides: dict[str, Any] = {"arm": arm}
    if model_path is not None:
        raw_model = str(model_path)
        val = (
            _anchor_repo_relative_path_value(raw_model, repo_root=REPO_ROOT)
            if "${" in raw_model
            else str(_normalize_local_cli_path(raw_model, repo_root=REPO_ROOT))
        )
        set_dotted(merged, "actor_rollout_ref.model.path", val)
        recorded_overrides["model_path"] = val
    if data_dir is not None:
        dpath = _normalize_local_cli_path(data_dir, repo_root=REPO_ROOT)
        data_sec = merged.setdefault("data", {})
        if "train_files" in data_sec and data_sec["train_files"] is not None:
            data_sec["train_files"] = _rewrite_data_dir(data_sec["train_files"], dpath)
        if "val_files" in data_sec and data_sec["val_files"] is not None:
            data_sec["val_files"] = _rewrite_data_dir(data_sec["val_files"], dpath)
        recorded_overrides["data_dir"] = str(dpath)
    if experiment_name is not None:
        set_dotted(merged, "trainer.experiment_name", str(experiment_name))
        recorded_overrides["experiment_name"] = str(experiment_name)
    if cache_root is not None:
        cache_path = _normalize_local_cli_path(cache_root, repo_root=REPO_ROOT)
        for env_key, subdir in _CACHE_ENV_SUBDIRS.items():
            target_dir = cache_path / subdir if subdir else cache_path
            set_dotted(merged, f"{_RAY_ENV_VARS_PREFIX}{env_key}", str(target_dir))
        if output_dir is None:
            set_dotted(
                merged,
                f"{_RAY_ENV_VARS_PREFIX}VERL_FILE_LOGGER_ROOT",
                str(cache_path / "file_logger"),
            )
        recorded_overrides["cache_root"] = str(cache_path)
    if output_dir is not None:
        out_path = _normalize_local_cli_path(output_dir, repo_root=REPO_ROOT)
        set_dotted(merged, "trainer.default_local_dir", str(out_path / "checkpoints"))
        set_dotted(
            merged,
            f"{_RAY_ENV_VARS_PREFIX}VERL_FILE_LOGGER_ROOT",
            str(out_path / "file_logger"),
        )
        recorded_overrides["output_dir"] = str(out_path)

    parsed_set: dict[str, Any] = {}
    for item in set_overrides or ():
        if "=" not in item:
            raise ValueError(f"--set expects DOTTED.KEY=VALUE, got {item!r}")
        key, raw_val = item.split("=", 1)
        if key.startswith(_RAY_ENV_VARS_PREFIX):
            val = _coerce_env_var_value(
                parse_cli_value(raw_val) if raw_val.startswith("json:") else raw_val
            )
        else:
            val = parse_cli_value(raw_val)
        set_dotted(merged, key, val)
        parsed_set[key] = val
    if parsed_set:
        recorded_overrides["set"] = parsed_set

    _anchor_repo_relative_config_paths(merged, repo_root=REPO_ROOT)
    resolved_cfg = resolve_interpolations(merged)
    _anchor_repo_relative_config_paths(resolved_cfg, repo_root=REPO_ROOT)
    coerced_env = _coerce_ray_env_vars(resolved_cfg)
    for env_key, env_val in list(coerced_env.items()):
        if isinstance(env_val, str) and (env_val == "~" or env_val.startswith("~/")):
            set_dotted(
                resolved_cfg,
                f"{_RAY_ENV_VARS_PREFIX}{env_key}",
                str(Path(env_val).expanduser()),
            )
    coerced_env = _coerce_ray_env_vars(resolved_cfg)
    safe_file_logger_root = _resolve_file_logger_root(
        coerced_env.get("VERL_FILE_LOGGER_ROOT"),
        default_local_dir=resolved_cfg.get("trainer", {}).get("default_local_dir"),
    )
    set_dotted(resolved_cfg, f"{_RAY_ENV_VARS_PREFIX}VERL_FILE_LOGGER_ROOT", safe_file_logger_root)
    raw_cpu_offload_gb = (
        resolved_cfg.get("actor_rollout_ref", {})
        .get("rollout", {})
        .get("engine_kwargs", {})
        .get("vllm", {})
        .get("cpu_offload_gb", 0)
    )
    try:
        cpu_offload_gb = float(raw_cpu_offload_gb or 0)
    except (TypeError, ValueError):
        cpu_offload_gb = 0.0
    if cpu_offload_gb > 0.0 and "VLLM_RELOAD_MODE" not in coerced_env:
        set_dotted(resolved_cfg, f"{_RAY_ENV_VARS_PREFIX}VLLM_RELOAD_MODE", "auto")
    _coerce_ray_env_vars(resolved_cfg)
    resolved_yaml = yaml.safe_dump(resolved_cfg, sort_keys=False)
    resolved_sha = sha256_bytes(resolved_yaml.encode("utf-8"))

    layers_meta = tuple((name, path) for name, path, _ in chain)
    return ComposedRecipe(
        recipe_path=recipe_path,
        arm=resolved_arm,
        layers=layers_meta,
        config=resolved_cfg,
        resolved_yaml=resolved_yaml,
        resolved_sha256=resolved_sha,
        overrides=recorded_overrides,
    )


def _git_info() -> dict[str, Any]:
    try:
        rev = subprocess.check_output(
            ["git", "rev-parse", "HEAD"],
            cwd=str(REPO_ROOT),
            stderr=subprocess.DEVNULL,
            text=True,
            timeout=5,
        ).strip()
        status = subprocess.check_output(
            ["git", "status", "--short"],
            cwd=str(REPO_ROOT),
            stderr=subprocess.DEVNULL,
            text=True,
            timeout=5,
        ).strip()
        return {"revision": rev, "dirty": bool(status)}
    except (OSError, subprocess.SubprocessError):
        return {"revision": None, "dirty": None}


def _installed_runtime_versions() -> dict[str, str | None]:
    versions: dict[str, str | None] = {}
    for name in _RUNTIME_PACKAGE_NAMES:
        try:
            versions[name] = importlib_metadata.version(name)
        except importlib_metadata.PackageNotFoundError:
            versions[name] = None
    return versions


def _rel_display(path: Path) -> str:
    try:
        return path.resolve().relative_to(REPO_ROOT).as_posix()
    except ValueError:
        return str(path.resolve())


def build_receipt(
    composed: ComposedRecipe,
    *,
    mode: str,
    dry_run: bool,
    validation: dict[str, Any],
) -> dict[str, Any]:
    """Build a deterministic provenance/launch receipt for compose or launch."""
    launch_id = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ") + "-" + uuid4().hex[:10]
    cfg = composed.config
    return {
        "schema_version": 1,
        "launch_id": launch_id,
        "created_at_utc": datetime.now(timezone.utc).isoformat(),
        "mode": mode,
        "dry_run": dry_run,
        "arm": composed.arm,
        "model_engine": cfg.get("model_engine"),
        "recipe": {
            "path": _rel_display(composed.recipe_path),
            "sha256": sha256_file(composed.recipe_path),
        },
        "layers": [
            {
                "name": name,
                "path": _rel_display(path),
                "sha256": sha256_file(path),
            }
            for name, path in composed.layers
        ],
        "resolved_sha256": composed.resolved_sha256,
        "overrides": composed.overrides,
        "assets": {
            "model_path": cfg.get("actor_rollout_ref", {}).get("model", {}).get("path"),
            "train_files": cfg.get("data", {}).get("train_files"),
            "val_files": cfg.get("data", {}).get("val_files"),
            "reward_path": cfg.get("reward", {}).get("custom_reward_function", {}).get("path"),
            "reward_name": cfg.get("reward", {}).get("custom_reward_function", {}).get("name"),
            "default_local_dir": cfg.get("trainer", {}).get("default_local_dir"),
        },
        "validation": {
            "ok": validation["ok"],
            "checked_paths": validation["checked_paths"],
            "checked_verl_schema": validation["checked_verl_schema"],
        },
        "git": _git_info(),
        "runtime_packages": _installed_runtime_versions(),
    }


def write_receipt_bundle(
    output_dir: Path,
    composed: ComposedRecipe,
    receipt: dict[str, Any],
    *,
    create_launch_subdir: bool = False,
) -> Path:
    """Atomically write ``resolved.yaml``, ``receipt.json``, and ``overrides.json``."""
    output_dir = output_dir.resolve()
    output_dir.mkdir(parents=True, exist_ok=True)

    def _atomic_write_text(dest: Path, text: str) -> None:
        fd, tmp_name = tempfile.mkstemp(prefix=".tmp-", dir=str(dest.parent))
        try:
            with os.fdopen(fd, "w", encoding="utf-8") as handle:
                handle.write(text)
            os.replace(tmp_name, dest)
        except BaseException:
            if os.path.exists(tmp_name):
                os.unlink(tmp_name)
            raise

    receipt_json = json.dumps(receipt, indent=2, sort_keys=True) + "\n"
    overrides_json = json.dumps(composed.overrides, indent=2, sort_keys=True) + "\n"

    _atomic_write_text(output_dir / "resolved.yaml", composed.resolved_yaml)
    _atomic_write_text(output_dir / "receipt.json", receipt_json)
    _atomic_write_text(output_dir / "overrides.json", overrides_json)

    if create_launch_subdir:
        launches_parent = output_dir / "launches"
        launches_parent.mkdir(parents=True, exist_ok=True)
        staging = Path(tempfile.mkdtemp(prefix=".pending-", dir=str(launches_parent)))
        destination = launches_parent / receipt["launch_id"]
        try:
            (staging / "recipe.yaml").write_bytes(composed.recipe_path.read_bytes())
            (staging / "resolved.yaml").write_text(composed.resolved_yaml, encoding="utf-8")
            (staging / "receipt.json").write_text(receipt_json, encoding="utf-8")
            (staging / "overrides.json").write_text(overrides_json, encoding="utf-8")
            staging.rename(destination)
        except BaseException:
            shutil.rmtree(staging, ignore_errors=True)
            raise
        return destination
    return output_dir


def add_common_args(parser: argparse.ArgumentParser) -> None:
    parser.add_argument(
        "--recipe",
        required=True,
        help="Path to a recipe YAML (e.g. configs/rl/recipes/qwen35_geo3k.yaml) or recipe name.",
    )
    parser.add_argument(
        "--arm",
        choices=KNOWN_ARMS,
        default=None,
        help="Override the recipe's execution arm (native_veomni, invariant_veomni, invariant_hf).",
    )
    parser.add_argument("--model-path", default=None, help="Override actor_rollout_ref.model.path.")
    parser.add_argument(
        "--data-dir",
        default=None,
        help="Override directory for data.train_files and data.val_files (preserves parquet basenames).",
    )
    parser.add_argument(
        "--output-dir",
        default=None,
        help="Run output root (sets trainer.default_local_dir=<output-dir>/checkpoints and stores receipts).",
    )
    parser.add_argument("--experiment-name", default=None, help="Override trainer.experiment_name.")
    parser.add_argument(
        "--cache-root",
        default=None,
        help=f"Override node-local compiler/JIT cache root (default: {DEFAULT_CACHE_ROOT}).",
    )
    parser.add_argument(
        "--set",
        dest="set_overrides",
        action="append",
        default=[],
        metavar="DOTTED.KEY=VALUE",
        help="Apply a typed config override (repeatable; use json:... for lists/dicts).",
    )
    parser.add_argument(
        "--gate1-artifact",
        default=None,
        help="Optional output path for Step-0 rollout-vs-FSDP 0-ULP Gate 1 JSON artifact.",
    )
    parser.add_argument(
        "--gate1-setting",
        default=None,
        help="Optional qualification matrix setting id recorded in the Gate 1 artifact.",
    )


def run_compose(args: argparse.Namespace) -> int:
    composed = compose_recipe(
        args.recipe,
        arm=args.arm,
        model_path=args.model_path,
        data_dir=args.data_dir,
        output_dir=args.output_dir,
        experiment_name=args.experiment_name,
        cache_root=getattr(args, "cache_root", None),
        set_overrides=args.set_overrides,
    )
    validation = validate_rl_config(
        composed.config,
        arm=composed.arm,
        check_paths=False,
        check_reward_exists=True,
        check_verl_schema=bool(getattr(args, "check_verl_schema", False)),
    )
    if not validation["ok"]:
        sys.stderr.write(json.dumps(validation, indent=2, sort_keys=True) + "\n")
        return 1

    receipt = build_receipt(composed, mode="compose", dry_run=bool(args.dry_run), validation=validation)

    if args.dry_run or not args.output_dir:
        # Emit strictly clean YAML on stdout so callers can pipe directly into yaml.safe_load.
        sys.stdout.write(composed.resolved_yaml)
        if getattr(args, "receipt_out", None):
            receipt_path = Path(args.receipt_out).resolve()
            receipt_path.parent.mkdir(parents=True, exist_ok=True)
            receipt_path.write_text(json.dumps(receipt, indent=2, sort_keys=True) + "\n", encoding="utf-8")
        else:
            sys.stderr.write(
                "RL_COMPOSE_RECEIPT "
                + json.dumps(
                    {
                        "arm": receipt["arm"],
                        "recipe": receipt["recipe"]["path"],
                        "resolved_sha256": receipt["resolved_sha256"],
                        "dry_run": receipt["dry_run"],
                    },
                    sort_keys=True,
                )
                + "\n"
            )
        return 0

    out_dir = write_receipt_bundle(
        _normalize_local_cli_path(args.output_dir, repo_root=REPO_ROOT),
        composed,
        receipt,
        create_launch_subdir=False,
    )
    print(
        json.dumps(
            {
                "output_dir": str(out_dir),
                "resolved_yaml": str(out_dir / "resolved.yaml"),
                "receipt": str(out_dir / "receipt.json"),
                "arm": composed.arm,
                "resolved_sha256": composed.resolved_sha256,
            },
            indent=2,
            sort_keys=True,
        )
    )
    return 0


def run_validate(args: argparse.Namespace) -> int:
    composed = compose_recipe(
        args.recipe,
        arm=args.arm,
        model_path=args.model_path,
        data_dir=args.data_dir,
        output_dir=args.output_dir,
        experiment_name=args.experiment_name,
        cache_root=getattr(args, "cache_root", None),
        set_overrides=args.set_overrides,
    )
    report = validate_rl_config(
        composed.config,
        arm=composed.arm,
        check_paths=bool(getattr(args, "check_paths", False)),
        check_reward_exists=True,
        check_verl_schema=bool(getattr(args, "check_verl_schema", False)),
    )
    report["recipe"] = _rel_display(composed.recipe_path)
    report["resolved_sha256"] = composed.resolved_sha256

    gate1_setting = getattr(args, "gate1_setting", None)
    if gate1_setting is not None:
        from invariant_kernel.integrations.verl.gate1 import _resolve_setting

        try:
            _resolve_setting(gate1_setting)
        except RuntimeError as exc:
            report["ok"] = False
            report["errors"].append(str(exc))

    diff_against = getattr(args, "diff_against", None)
    if diff_against is not None:
        other = compose_recipe(
            args.recipe,
            arm=diff_against,
            model_path=args.model_path,
            data_dir=args.data_dir,
            output_dir=args.output_dir,
            experiment_name=args.experiment_name,
            cache_root=getattr(args, "cache_root", None),
            set_overrides=args.set_overrides,
        )
        isolation = validate_arm_isolation(
            composed.config,
            other.config,
            arm_a=composed.arm,
            arm_b=other.arm,
        )
        report["arm_isolation"] = isolation
        if not isolation["ok"]:
            report["ok"] = False
            report["errors"].extend(isolation["violations"])

    print(json.dumps(report, indent=2, sort_keys=True))
    return 0 if report["ok"] else 1


def _dispatch_to_verl(
    composed: ComposedRecipe,
    *,
    gate1_artifact: str | Path | None = None,
    gate1_setting: str | None = None,
) -> None:
    """Merge resolved config onto VeRL 0.10.0 ppo_trainer defaults and launch PPO."""
    _assert_package_from_repo(REPO_ROOT)
    from hydra import compose as hydra_compose, initialize_config_dir
    from hydra.core.global_hydra import GlobalHydra
    from omegaconf import OmegaConf
    import ray
    import verl
    from verl.trainer.main_ppo import run_ppo
    from verl.trainer.ppo.utils import need_critic, need_reference_policy
    from verl.utils.config import validate_config as verl_validate_config

    cfg_dict = copy.deepcopy(composed.config)
    _anchor_repo_relative_config_paths(cfg_dict, repo_root=REPO_ROOT)
    reward_path = cfg_dict.get("reward", {}).get("custom_reward_function", {}).get("path")
    if isinstance(reward_path, str):
        cfg_dict["reward"]["custom_reward_function"]["path"] = str(resolve_reward_path(reward_path))

    env_vars = _coerce_ray_env_vars(cfg_dict)
    for key, value in env_vars.items():
        os.environ[key] = value

    engine = str(cfg_dict.get("model_engine") or "dp")
    verl_cfg_dir = str(Path(verl.__file__).resolve().parent / "trainer" / "config")
    GlobalHydra.instance().clear()
    try:
        with initialize_config_dir(config_dir=verl_cfg_dir, version_base=None):
            base_cfg = hydra_compose(config_name="ppo_trainer", overrides=[f"model_engine={engine}"])
    finally:
        GlobalHydra.instance().clear()

    OmegaConf.set_struct(base_cfg, False)
    merged = OmegaConf.merge(base_cfg, OmegaConf.create(cfg_dict))
    OmegaConf.resolve(merged)
    for dotted_key in _REPO_ANCHORED_CONFIG_KEYS:
        cur_val = OmegaConf.select(merged, dotted_key, default=None)
        if cur_val is not None:
            plain_val = OmegaConf.to_container(cur_val, resolve=True) if OmegaConf.is_config(cur_val) else cur_val
            anchored_val = _anchor_repo_relative_path_value(plain_val, repo_root=REPO_ROOT)
            if anchored_val != plain_val:
                OmegaConf.update(merged, dotted_key, anchored_val, merge=False)
    merged_env_vars = OmegaConf.select(merged, "ray_kwargs.ray_init.runtime_env.env_vars", default=None)
    if merged_env_vars is None:
        OmegaConf.update(merged, "ray_kwargs.ray_init.runtime_env.env_vars", {}, merge=False)
        merged_env_vars = OmegaConf.select(merged, "ray_kwargs.ray_init.runtime_env.env_vars")
    if merged_env_vars is not None:
        env_map: dict[str, str] = {}
        for key in list(merged_env_vars.keys()):
            val = _coerce_env_var_value(merged_env_vars[key])
            if (str(key) in _CACHE_ENV_SUBDIRS or str(key) == "VERL_FILE_LOGGER_ROOT") and val.startswith("~/"):
                val = os.path.expanduser(val)
            merged_env_vars[key] = val
            env_map[str(key)] = val
        if os.environ.get("PYTHONPATH") and "PYTHONPATH" not in env_map:
            env_map["PYTHONPATH"] = os.environ["PYTHONPATH"]
        merged_env_vars["PYTHONPATH"] = _ensure_ray_repo_pythonpath(env_map, REPO_ROOT)
        safe_logger_root = _resolve_file_logger_root(
            env_map.get("VERL_FILE_LOGGER_ROOT") or os.environ.get("VERL_FILE_LOGGER_ROOT"),
            default_local_dir=OmegaConf.select(merged, "trainer.default_local_dir", default=None),
        )
        env_map["VERL_FILE_LOGGER_ROOT"] = safe_logger_root
        merged_env_vars["VERL_FILE_LOGGER_ROOT"] = safe_logger_root
        # verl>=0.10 unconditionally sets VLLM_RELOAD_MODE=direct, which vllm>=0.35 rejects
        # whenever cpu_offload_gb > 0. Default to "auto" when weight offloading is enabled.
        raw_cpu_offload_gb = OmegaConf.select(
            merged, "actor_rollout_ref.rollout.engine_kwargs.vllm.cpu_offload_gb", default=0
        )
        try:
            cpu_offload_gb = float(raw_cpu_offload_gb or 0)
        except (TypeError, ValueError):
            cpu_offload_gb = 0.0
        if cpu_offload_gb > 0.0 and "VLLM_RELOAD_MODE" not in env_map:
            env_map["VLLM_RELOAD_MODE"] = "auto"
            merged_env_vars["VLLM_RELOAD_MODE"] = "auto"
        for key, val in env_map.items():
            os.environ[key] = val

    verl_validate_config(
        merged,
        use_reference_policy=need_reference_policy(merged),
        use_critic=need_critic(merged),
    )

    gate1_kw: dict[str, Any] = {}
    if gate1_artifact is not None:
        from invariant_kernel.integrations.verl.gate1 import (
            default_terminal_receipt_path,
        )

        norm_artifact = _normalize_local_cli_path(gate1_artifact, repo_root=REPO_ROOT)
        gate1_kw["artifact_path"] = str(norm_artifact)
        gate1_kw["terminal_receipt_path"] = str(default_terminal_receipt_path(norm_artifact))
        gate1_kw["run_id"] = uuid4().hex
        raw_target_steps = OmegaConf.select(merged, "trainer.total_training_steps", default=None)
        if raw_target_steps is not None:
            try:
                parsed_target_steps = int(raw_target_steps)
            except (TypeError, ValueError):
                parsed_target_steps = 0
            if parsed_target_steps > 0:
                gate1_kw["target_steps"] = parsed_target_steps
        raw_ckpt_path = OmegaConf.select(merged, "actor_rollout_ref.model.path", default=None)
        if raw_ckpt_path is not None and str(raw_ckpt_path).strip():
            gate1_kw["checkpoint_id"] = Path(str(raw_ckpt_path).strip()).name
    if gate1_setting is not None:
        gate1_kw["setting"] = str(gate1_setting)
    if gate1_kw:
        from omegaconf import open_dict

        with open_dict(merged):
            merged._invariant_gate1 = gate1_kw

    task_runner_class = None
    ext_lib = str(cfg_dict.get("actor_rollout_ref", {}).get("model", {}).get("external_lib") or "")
    if composed.arm in {"invariant_veomni", "invariant_veomni_fp8", "native_veomni", "native_veomni_tis", "native_veomni_sc"} and not bool(
        OmegaConf.select(merged, "trainer.use_v1", default=False)
    ):
        raise RuntimeError(
            f"Arm {composed.arm!r} requires VeRL 0.10.0 V1 (trainer.use_v1=true); "
            "legacy V0 TaskRunner fallback is disabled."
        )
    if composed.arm in {"invariant_veomni", "invariant_veomni_fp8"}:
        external_lib = (
            composed.config.get("actor_rollout_ref", {})
            .get("model", {})
            .get("external_lib", "")
        )
        from invariant_kernel.integrations.verl.gate1 import install_rl_gate1_capture

        if external_lib in {
            "invariant_kernel.integrations.veomni.verl_qwen3_8",
            "invariant_kernel.integrations.veomni.verl_qwen3_8_fp8",
        }:
            from invariant_kernel.integrations.veomni.qwen3_8 import (
                apply_qwen38_veomni_verl_patches,
                get_qwen38_veomni_task_runner,
            )

            use_fp8 = (
                composed.arm == "invariant_veomni_fp8"
                or external_lib == "invariant_kernel.integrations.veomni.verl_qwen3_8_fp8"
            )
            apply_qwen38_veomni_verl_patches(fp8_w8a8=use_fp8)
            install_rl_gate1_capture("qwen38", **gate1_kw)
            task_runner_class = get_qwen38_veomni_task_runner()
        elif external_lib in {
            "invariant_kernel.integrations.veomni.verl_qwen4_35b",
            "invariant_kernel.integrations.veomni.verl_qwen4_35b_fp8",
        }:
            from invariant_kernel.integrations.veomni.qwen3_8 import (
                apply_qwen4_veomni_verl_patches,
                get_qwen4_35b_veomni_task_runner,
            )
            from invariant_kernel.kernels.qwen38.spec import QWEN4_35B_A3B_SPEC

            use_fp8 = (
                composed.arm == "invariant_veomni_fp8"
                or external_lib == "invariant_kernel.integrations.veomni.verl_qwen4_35b_fp8"
            )
            apply_qwen4_veomni_verl_patches(spec=QWEN4_35B_A3B_SPEC, fp8_w8a8=use_fp8)
            install_rl_gate1_capture("qwen4_35b", **gate1_kw)
            task_runner_class = get_qwen4_35b_veomni_task_runner()
        elif external_lib in {
            "invariant_kernel.integrations.veomni.verl_glm5",
            "invariant_kernel.integrations.veomni.verl_glm5_fp8",
        }:
            from invariant_kernel.integrations.veomni.glm5 import (
                apply_glm5_veomni_verl_patches,
            )
            from invariant_kernel.integrations.veomni.main_ppo import (
                Glm5VeOmniInvariantTaskRunner,
            )

            use_fp8 = (
                composed.arm == "invariant_veomni_fp8"
                or external_lib == "invariant_kernel.integrations.veomni.verl_glm5_fp8"
            )
            apply_glm5_veomni_verl_patches(fp8_w8a8=use_fp8)
            install_rl_gate1_capture("glm5", **gate1_kw)
            task_runner_class = Glm5VeOmniInvariantTaskRunner
        elif external_lib in {
            "invariant_kernel.integrations.veomni.verl_inkling2",
            "invariant_kernel.integrations.veomni.verl_inkling2_fp8",
        }:
            from invariant_kernel.integrations.veomni.inkling2 import (
                apply_inkling2_veomni_verl_patches,
            )
            from invariant_kernel.integrations.veomni.main_ppo import (
                Inkling2VeOmniInvariantTaskRunner,
            )

            use_fp8 = (
                composed.arm == "invariant_veomni_fp8"
                or external_lib == "invariant_kernel.integrations.veomni.verl_inkling2_fp8"
            )
            apply_inkling2_veomni_verl_patches(fp8_w8a8=use_fp8)
            install_rl_gate1_capture("inkling2", **gate1_kw)
            task_runner_class = Inkling2VeOmniInvariantTaskRunner
        elif external_lib in {
            "invariant_kernel.integrations.veomni.verl_deepseek_v41",
            "invariant_kernel.integrations.veomni.verl_deepseek_v41_fp8",
        }:
            from invariant_kernel.integrations.veomni.deepseek_v41 import (
                apply_deepseek_v41_veomni_verl_patches,
            )
            from invariant_kernel.integrations.veomni.main_ppo import (
                DeepseekV41VeOmniInvariantTaskRunner,
            )
            from invariant_kernel.integrations.verl.deepseek_v41 import (
                validate_and_propagate_deepseek_v41_rollout_config,
            )
            from invariant_kernel.integrations.verl.vllm_compat import (
                install_verl_vllm_deepseek_v41_compatibility,
            )

            use_fp8 = (
                composed.arm == "invariant_veomni_fp8"
                or external_lib == "invariant_kernel.integrations.veomni.verl_deepseek_v41_fp8"
            )
            validate_and_propagate_deepseek_v41_rollout_config(merged)
            install_verl_vllm_deepseek_v41_compatibility(fp8_w8a8=use_fp8)
            apply_deepseek_v41_veomni_verl_patches(fp8_w8a8=use_fp8)
            install_rl_gate1_capture("deepseek_v41", **gate1_kw)
            task_runner_class = DeepseekV41VeOmniInvariantTaskRunner
        else:
            from invariant_kernel.integrations.veomni.main_ppo import (
                Qwen35VeOmniInvariantTaskRunner,
            )
            from invariant_kernel.integrations.veomni.qwen3_5 import (
                apply_qwen35_veomni_verl_patches,
            )

            if (
                composed.arm == "invariant_veomni_fp8"
                or external_lib == "invariant_kernel.integrations.veomni.verl_qwen3_5_fp8"
            ):
                apply_qwen35_veomni_verl_patches(fp8_w8a8=True)
            else:
                apply_qwen35_veomni_verl_patches()
            install_rl_gate1_capture("qwen35", **gate1_kw)
            task_runner_class = Qwen35VeOmniInvariantTaskRunner
    elif composed.arm in {"native_veomni", "native_veomni_tis", "native_veomni_sc"}:
        from invariant_kernel.integrations.veomni._common import (
            install_qwen4_moe_veomni_verl_bridges,
        )
        from invariant_kernel.integrations.veomni.compat import install_veomni_verl_compat
        from invariant_kernel.integrations.veomni.main_ppo import VeOmniDefaultTaskRunner
        from invariant_kernel.integrations.verl._common import (
            patch_verl_padding_without_flash_attn,
        )

        install_veomni_verl_compat()
        install_qwen4_moe_veomni_verl_bridges()
        patch_verl_padding_without_flash_attn()
        if composed.arm == "native_veomni_sc":
            from invariant_kernel.integrations.verl.score_centering import (
                install_score_centering_verl_hooks,
            )

            install_score_centering_verl_hooks()
        task_runner_class = VeOmniDefaultTaskRunner
    elif composed.arm == "invariant_hf" and ext_lib.startswith("invariant_kernel.integrations.verl.qwen3_5"):
        from invariant_kernel.integrations.verl.qwen3_5.main_ppo import Qwen35TaskRunner

        task_runner_class = Qwen35TaskRunner
    elif composed.arm == "invariant_hf" and ext_lib.startswith("invariant_kernel.integrations.verl.gemma4"):
        from invariant_kernel.integrations.verl.gemma4.task_runner import (
            patch_gemma4_task_runner_bootstrap,
        )

        patch_gemma4_task_runner_bootstrap()

    try:
        if task_runner_class is not None:
            run_ppo(merged, task_runner_class=task_runner_class)
        else:
            from verl.trainer.main_ppo import main as upstream_main

            upstream_main.__wrapped__(merged)
    finally:
        if ray.is_initialized():
            ray.shutdown()


def run_launch(args: argparse.Namespace) -> int:
    composed = compose_recipe(
        args.recipe,
        arm=args.arm,
        model_path=args.model_path,
        data_dir=args.data_dir,
        output_dir=args.output_dir,
        experiment_name=args.experiment_name,
        cache_root=getattr(args, "cache_root", None),
        set_overrides=args.set_overrides,
    )
    dry_run = bool(args.dry_run)
    validation = validate_rl_config(
        composed.config,
        arm=composed.arm,
        check_paths=not dry_run,
        check_reward_exists=True,
        check_verl_schema=not dry_run,
    )
    if not validation["ok"]:
        sys.stderr.write(json.dumps(validation, indent=2, sort_keys=True) + "\n")
        return 1

    receipt = build_receipt(composed, mode="launch", dry_run=dry_run, validation=validation)

    if dry_run:
        sys.stdout.write(composed.resolved_yaml)
        sys.stderr.write("RL_LAUNCH_DRY_RUN_RECEIPT " + json.dumps(receipt, sort_keys=True) + "\n")
        return 0

    out_root = (
        _normalize_local_cli_path(args.output_dir, repo_root=REPO_ROOT)
        if args.output_dir
        else Path(str(composed.config["trainer"]["default_local_dir"])).parent
    )
    launch_dir = write_receipt_bundle(out_root, composed, receipt, create_launch_subdir=True)
    print("RL_LAUNCH_RECEIPT " + json.dumps({"launch_dir": str(launch_dir), **receipt}, sort_keys=True), flush=True)
    _dispatch_to_verl(
        composed,
        gate1_artifact=getattr(args, "gate1_artifact", None),
        gate1_setting=getattr(args, "gate1_setting", None),
    )
    return 0


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="python3 -m entry.rl.main",
        description="Compose, validate, and launch composable VeRL 0.10.0 RL experiments.",
    )
    sub = parser.add_subparsers(dest="command", required=True)

    p_compose = sub.add_parser("compose", help="Compose a layered RL recipe into a resolved VeRL YAML.")
    add_common_args(p_compose)
    p_compose.add_argument(
        "--dry-run",
        action="store_true",
        help="Print clean resolved YAML to stdout without writing output files.",
    )
    p_compose.add_argument(
        "--receipt-out",
        default=None,
        help="Optional path to write the JSON provenance receipt during --dry-run.",
    )
    p_compose.add_argument(
        "--check-verl-schema",
        action="store_true",
        help="Also validate against installed VeRL 0.10.0 native config dataclasses.",
    )
    p_compose.set_defaults(func=run_compose)

    p_validate = sub.add_parser("validate", help="Validate config contracts, paths, and arm isolation.")
    add_common_args(p_validate)
    p_validate.add_argument(
        "--check-paths",
        action="store_true",
        help="Require model checkpoint and dataset parquet files to exist on disk.",
    )
    p_validate.add_argument(
        "--check-verl-schema",
        action="store_true",
        help="Also validate against installed VeRL 0.10.0 native config dataclasses.",
    )
    p_validate.add_argument(
        "--diff-against",
        choices=KNOWN_ARMS,
        default=None,
        help="Compare against another arm on the same recipe and enforce single-variable isolation.",
    )
    p_validate.set_defaults(func=run_validate)

    p_launch = sub.add_parser("launch", help="Validate, record provenance receipt, and launch VeRL 0.10.0.")
    add_common_args(p_launch)
    p_launch.add_argument(
        "--dry-run",
        action="store_true",
        help="Compose, validate, and emit resolved YAML + receipt without writing files or launching Ray.",
    )
    p_launch.set_defaults(func=run_launch)

    return parser


def main(argv: list[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    return int(args.func(args))


if __name__ == "__main__":
    sys.exit(main())
