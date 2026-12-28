# Copyright (c) 2026 ByteDance Ltd. and/or its affiliates
# SPDX-License-Identifier: MIT

"""Pre-launch contract, path, and single-variable arm isolation validator for ``configs/rl/``.

Runs purely on CPU with zero GPU or Ray startup. When ``verl`` and ``omegaconf`` are
installed, optionally validates the composed config against VeRL 0.10.0's native
``ppo_trainer`` schema and ``verl.utils.config.validate_config``.
"""

from __future__ import annotations

import argparse
import ast
import functools
import json
from pathlib import Path
import re
import sys
import tomllib
from typing import Any

REPO_ROOT = Path(__file__).resolve().parents[2]

KNOWN_ARMS: tuple[str, ...] = (
    "native_veomni",
    "native_veomni_tis",
    "native_veomni_sc",
    "invariant_veomni",
    "invariant_veomni_fp8",
    "invariant_hf",
)

# Canonical fallback set if pyproject.toml is absent at a custom repo_root;
# normal validation loads live `[project.entry-points."vllm.general_plugins"]`
# from `pyproject.toml`.
_FALLBACK_VLLM_GENERAL_PLUGINS: frozenset[str] = frozenset(
    {
        "invariant_kernel",
        "invariant_kernel_qwen38",
        "invariant_kernel_qwen38_gdn",
        "invariant_kernel_qwen38_moe",
        "invariant_kernel_qwen38_qsa",
    }
)

_DEFAULT_INVARIANT_VLLM_PLUGIN_TOKENS: frozenset[str] = frozenset(
    {"invariant_kernel"}
)

_QWEN38_VLLM_PLUGIN_TOKENS: frozenset[str] = frozenset(
    {
        "invariant_kernel_qwen38",
        "invariant_kernel_qwen38_gdn",
        "invariant_kernel_qwen38_moe",
        "invariant_kernel_qwen38_qsa",
    }
)

# Authoritative per-model invariant registration contract binding each supported
# model family to its exact external_lib per invariant arm and exact required
# VLLM_PLUGINS token set (including all required companion plugins).
MODEL_INVARIANT_REGISTRATION_SPECS: dict[str, dict[str, Any]] = {
    "qwen35": {
        "external_libs": {
            "invariant_veomni": "invariant_kernel.integrations.veomni.verl_qwen3_5",
            "invariant_veomni_fp8": "invariant_kernel.integrations.veomni.verl_qwen3_5_fp8",
            "invariant_hf": "invariant_kernel.integrations.verl.qwen3_5.verl",
        },
        "vllm_plugins": _DEFAULT_INVARIANT_VLLM_PLUGIN_TOKENS,
        "fp8_flag": "qwen35_fp8_w8a8",
    },
    "gemma4": {
        "external_libs": {
            "invariant_hf": "invariant_kernel.integrations.verl.gemma4.verl",
        },
        "vllm_plugins": _DEFAULT_INVARIANT_VLLM_PLUGIN_TOKENS,
        "fp8_flag": None,
    },
    "qwen38": {
        "external_libs": {
            "invariant_veomni": "invariant_kernel.integrations.veomni.verl_qwen3_8",
            "invariant_veomni_fp8": "invariant_kernel.integrations.veomni.verl_qwen3_8_fp8",
            "invariant_hf": "invariant_kernel.integrations.verl.qwen3_8.rl",
        },
        "vllm_plugins": _QWEN38_VLLM_PLUGIN_TOKENS,
        "fp8_flag": "qwen38_fp8_w8a8",
    },
    "qwen4_35b": {
        "external_libs": {
            "invariant_veomni": "invariant_kernel.integrations.veomni.verl_qwen4_35b",
            "invariant_veomni_fp8": "invariant_kernel.integrations.veomni.verl_qwen4_35b_fp8",
        },
        "vllm_plugins": _QWEN38_VLLM_PLUGIN_TOKENS,
        "fp8_flag": "qwen4_fp8_w8a8",
    },
    "glm5": {
        "external_libs": {
            "invariant_veomni": "invariant_kernel.integrations.veomni.verl_glm5",
            "invariant_veomni_fp8": "invariant_kernel.integrations.veomni.verl_glm5_fp8",
        },
        "vllm_plugins": _DEFAULT_INVARIANT_VLLM_PLUGIN_TOKENS,
        "fp8_flag": "glm5_fp8_w8a8",
    },
    "inkling2": {
        "external_libs": {
            "invariant_veomni": "invariant_kernel.integrations.veomni.verl_inkling2",
            "invariant_veomni_fp8": "invariant_kernel.integrations.veomni.verl_inkling2_fp8",
        },
        "vllm_plugins": _DEFAULT_INVARIANT_VLLM_PLUGIN_TOKENS,
        "fp8_flag": "inkling2_fp8_w8a8",
    },
    "deepseek_v41": {
        "external_libs": {
            "invariant_veomni": "invariant_kernel.integrations.veomni.verl_deepseek_v41",
            "invariant_veomni_fp8": "invariant_kernel.integrations.veomni.verl_deepseek_v41_fp8",
        },
        "vllm_plugins": _DEFAULT_INVARIANT_VLLM_PLUGIN_TOKENS,
        "fp8_flag": "deepseek_v41_fp8_w8a8",
    },
}

_EXTERNAL_LIB_TO_MODEL_FAMILY: dict[str, str] = {
    ext_mod: family
    for family, spec in MODEL_INVARIANT_REGISTRATION_SPECS.items()
    for ext_mod in spec["external_libs"].values()
}

_MODEL_FAMILY_TOKEN_PATTERNS: tuple[tuple[str, tuple[str, ...]], ...] = (
    ("deepseek_v41", ("deepseek_v41", "deepseek-v4.1", "deepseek-v41", "deepseek_v4_1", "dsv41")),
    ("inkling2", ("inkling2", "inkling-2", "inkling_2")),
    ("glm5", ("glm5", "glm-5", "glm_5", "glm_moe_dsa")),
    ("gemma4", ("gemma4", "gemma-4", "gemma_4")),
    ("qwen4_35b", ("qwen4_35b", "qwen4-35b", "qwen4_moe", "qwen4-moe")),
    ("qwen38", ("qwen3.8", "qwen3_8", "qwen38", "qwen4_exp", "qwen4-exp")),
    ("qwen35", ("qwen3.5", "qwen3_5", "qwen35")),
)

_MODEL_SHORT_SLUG_RE: tuple[tuple[str, re.Pattern[str]], ...] = (
    ("qwen4_35b", re.compile(r"(?:^|[^a-z0-9])q4[_-]?35b(?:[^a-z0-9]|$)")),
    ("qwen38", re.compile(r"(?:^|[^a-z0-9])q38(?:[^a-z0-9]|$)")),
    ("qwen35", re.compile(r"(?:^|[^a-z0-9])q35(?:[^a-z0-9]|$)")),
)

# Exact registered external_lib module registries per RL arm.
REGISTERED_VEOMNI_INVARIANT_EXTERNAL_LIBS: frozenset[str] = frozenset(
    {
        "invariant_kernel.integrations.veomni.verl_qwen3_5",
        "invariant_kernel.integrations.veomni.verl_qwen3_8",
        "invariant_kernel.integrations.veomni.verl_qwen4_35b",
        "invariant_kernel.integrations.veomni.verl_glm5",
        "invariant_kernel.integrations.veomni.verl_inkling2",
        "invariant_kernel.integrations.veomni.verl_deepseek_v41",
    }
)

REGISTERED_VEOMNI_INVARIANT_FP8_EXTERNAL_LIBS: dict[str, tuple[str, str]] = {
    "invariant_kernel.integrations.veomni.verl_qwen3_8_fp8": (
        "Qwen3.8",
        "qwen38_fp8_w8a8",
    ),
    "invariant_kernel.integrations.veomni.verl_qwen4_35b_fp8": (
        "Qwen4-35B-A3B",
        "qwen4_fp8_w8a8",
    ),
    "invariant_kernel.integrations.veomni.verl_qwen3_5_fp8": (
        "Qwen3.5",
        "qwen35_fp8_w8a8",
    ),
    "invariant_kernel.integrations.veomni.verl_glm5_fp8": (
        "GLM-5.3",
        "glm5_fp8_w8a8",
    ),
    "invariant_kernel.integrations.veomni.verl_inkling2_fp8": (
        "Inkling-2-Small",
        "inkling2_fp8_w8a8",
    ),
    "invariant_kernel.integrations.veomni.verl_deepseek_v41_fp8": (
        "DeepSeek-V4.1-Flash",
        "deepseek_v41_fp8_w8a8",
    ),
}

REGISTERED_HF_INVARIANT_EXTERNAL_LIBS: frozenset[str] = frozenset(
    {
        "invariant_kernel.integrations.verl.gemma4.verl",
        "invariant_kernel.integrations.verl.qwen3_5.verl",
        "invariant_kernel.integrations.verl.qwen3_8.rl",
    }
)


@functools.lru_cache(maxsize=8)
def registered_vllm_general_plugins(repo_root: Path = REPO_ROOT) -> frozenset[str]:
    """Return exact plugin names declared in ``pyproject.toml`` ``vllm.general_plugins``."""
    for candidate_root in (Path(repo_root), REPO_ROOT):
        pyproject_path = candidate_root / "pyproject.toml"
        if pyproject_path.is_file():
            doc = tomllib.loads(pyproject_path.read_text(encoding="utf-8"))
            entry_points = doc.get("project", {}).get("entry-points", {})
            plugins = entry_points.get("vllm.general_plugins", {})
            if isinstance(plugins, dict) and plugins:
                return frozenset(str(k).strip() for k in plugins if str(k).strip())
    return _FALLBACK_VLLM_GENERAL_PLUGINS


def _parse_vllm_plugin_tokens(raw: str) -> tuple[list[str], bool]:
    """Split ``VLLM_PLUGINS`` into exact comma-separated tokens and flag empty segments."""
    stripped = str(raw or "").strip()
    if not stripped:
        return [], False
    parts = [part.strip() for part in stripped.split(",")]
    has_empty_segment = any(part == "" for part in parts)
    return [part for part in parts if part], has_empty_segment


def _model_family_from_text(raw: str, *, allow_short_slugs: bool = False) -> str | None:
    lowered = str(raw or "").strip().lower()
    if not lowered:
        return None
    for family, tokens in _MODEL_FAMILY_TOKEN_PATTERNS:
        if any(tok in lowered for tok in tokens):
            return family
    if allow_short_slugs:
        for family, pattern in _MODEL_SHORT_SLUG_RE:
            if pattern.search(lowered):
                return family
    return None


def _model_family_from_path(raw: str, *, repo_root: Path = REPO_ROOT) -> str | None:
    """Infer model family from a filesystem path or HF repo id.

    Strips ``repo_root`` when ``raw`` is an absolute path inside the checkout so a
    worktree directory name (e.g. ``/tmp/worktrees/worktree_dsv41``) cannot hijack
    unrelated model recipes, and scans path segments from deepest (basename) upward so
    the leaf checkpoint/experiment directory always overrides ancestor folder names.
    """
    stripped = str(raw or "").strip()
    if not stripped:
        return None
    path = Path(stripped)
    candidates: tuple[str, ...]
    if path.is_absolute():
        try:
            candidates = path.relative_to(repo_root).parts
        except ValueError:
            try:
                candidates = (
                    path.resolve(strict=False)
                    .relative_to(repo_root.resolve(strict=False))
                    .parts
                )
            except (OSError, ValueError):
                candidates = path.parts
    else:
        candidates = path.parts
    for part in reversed(candidates):
        if part in ("", "/", "\\", ".", ".."):
            continue
        matched = _model_family_from_text(part, allow_short_slugs=False)
        if matched is not None:
            return matched
    return None


def _model_family_from_checkpoint_config(model_path_raw: str) -> str | None:
    raw = str(model_path_raw or "").strip()
    if not raw:
        return None
    try:
        path = Path(raw)
        cfg_file = path / "config.json" if path.is_dir() else (path if path.is_file() and path.name == "config.json" else None)
    except OSError:
        return None
    if cfg_file is None or not cfg_file.is_file():
        return None
    try:
        loaded = json.loads(cfg_file.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return None
    if not isinstance(loaded, dict):
        return None
    text_cfg = loaded.get("text_config") if isinstance(loaded.get("text_config"), dict) else loaded
    raw_archs = loaded.get("architectures") or text_cfg.get("architectures") or ()
    archs = tuple(str(a) for a in raw_archs) if isinstance(raw_archs, (list, tuple, set)) else ()
    types = {
        str(v).lower()
        for v in (
            loaded.get("_qwen4_original_model_type"),
            text_cfg.get("_qwen4_original_model_type"),
            loaded.get("model_type"),
            text_cfg.get("model_type"),
        )
        if v
    }
    if types & {
        "deepseek_v4",
        "deepseek_v41",
        "deepseek_v41_llm",
        "deepseek_v41_text",
        "deepseek_v41_vision",
    } or any("DeepseekV4" in a or "DeepSeekV4" in a for a in archs):
        return "deepseek_v41"
    if "inkling2" in types or any("Inkling2" in a for a in archs):
        return "inkling2"
    if "glm_moe_dsa" in types or any("GlmMoeDsa" in a for a in archs):
        return "glm5"
    if types & {"gemma4", "gemma4_text"} or any("Gemma4" in a for a in archs):
        return "gemma4"
    if types & {"qwen3_5_moe", "qwen3_5_moe_text"} or any("Qwen3_5Moe" in a for a in archs):
        return "qwen35"
    if types & {"qwen4_moe", "qwen4_moe_text"} or any("Qwen4Moe" in a for a in archs):
        return "qwen4_35b"
    if types & {"qwen4_exp", "qwen4_exp_text"} or any("Qwen4Exp" in a for a in archs):
        hidden_size = text_cfg.get("hidden_size")
        num_experts = text_cfg.get("num_experts")
        if hidden_size == 2048 or num_experts == 256:
            return "qwen4_35b"
        return "qwen38"
    return None


def resolve_config_model_family(
    config: dict[str, Any], *, repo_root: Path = REPO_ROOT
) -> str | None:
    """Resolve the recipe's canonical model family without relying on ``external_lib`` or ``VLLM_PLUGINS``.

    Inspects on-disk checkpoint ``config.json`` (when present), ``actor_rollout_ref.model.path``,
    ``trainer.experiment_name`` / ``default_local_dir``, and non-plugin structural config markers
    so cross-model ``external_lib`` / ``VLLM_PLUGINS`` mismatches are caught fail-closed.
    """
    model_path = str(_get_nested(config, "actor_rollout_ref.model.path") or "")
    from_ckpt = _model_family_from_checkpoint_config(model_path)
    if from_ckpt is not None:
        return from_ckpt

    from_path = _model_family_from_path(model_path, repo_root=repo_root)
    if from_path is not None:
        return from_path

    exp_name = str(_get_nested(config, "trainer.experiment_name") or "")
    from_exp = _model_family_from_text(exp_name, allow_short_slugs=True)
    if from_exp is not None:
        return from_exp

    local_dir = str(_get_nested(config, "trainer.default_local_dir") or "")
    from_dir = _model_family_from_path(local_dir, repo_root=repo_root)
    if from_dir is not None:
        return from_dir

    # Non-plugin structural config markers (fallback when model path & experiment_name are generic).
    offload_params = _get_nested(
        config, "actor_rollout_ref.rollout.engine_kwargs.vllm.cpu_offload_params"
    )
    worker_ext = str(
        _get_nested(config, "actor_rollout_ref.rollout.engine_kwargs.vllm.worker_extension_cls")
        or ""
    ).lower()
    if (isinstance(offload_params, list) and "ngram_embedding" in offload_params) or (
        "qwen3_8" in worker_ext
    ):
        offload_gb = _get_nested(config, "actor_rollout_ref.rollout.engine_kwargs.vllm.cpu_offload_gb")
        tp = _get_nested(config, "actor_rollout_ref.rollout.tensor_model_parallel_size")
        if offload_gb == 48 or tp == 1:
            return "qwen4_35b"
        return "qwen38"

    actor_veomni = _get_nested(config, "actor_rollout_ref.actor.veomni")
    if isinstance(actor_veomni, dict):
        if "mhc_implementation" in actor_veomni:
            return "deepseek_v41"
        if "dsa_attention_implementation" in actor_veomni:
            return "glm5"

    if (
        _get_nested(
            config,
            "actor_rollout_ref.model.override_config.text_config.allow_global_per_layer_attribute_access",
        )
        is True
    ):
        return "gemma4"

    if (
        _get_nested(
            config,
            "actor_rollout_ref.rollout.engine_kwargs.vllm.mamba_ssm_cache_dtype",
        )
        is not None
    ):
        return "qwen35"

    return None


def _validate_invariant_model_registration(
    *,
    arm: str,
    model_family: str | None,
    ext_str: str,
    vllm_plugins: str,
    vllm_plugin_tokens: list[str],
    vllm_plugins_has_empty: bool,
    registered_plugins: frozenset[str],
    env_vars: dict[str, Any],
    errors: list[str],
) -> None:
    """Validate that ``external_lib``, ``VLLM_PLUGINS``, and ``VERL_USE_EXTERNAL_MODULES`` match ``(model_family, arm)``."""
    vllm_plugin_set = set(vllm_plugin_tokens)

    # 1. Exact VLLM_PLUGINS token syntax and global registration check.
    if not vllm_plugin_tokens or vllm_plugins_has_empty:
        errors.append(
            f"{arm} requires non-empty registered vLLM plugin token(s) in VLLM_PLUGINS "
            f"(allowed: {', '.join(sorted(registered_plugins))}; got {vllm_plugins!r})"
        )
    else:
        unknown_plugins = [tok for tok in vllm_plugin_tokens if tok not in registered_plugins]
        if unknown_plugins:
            errors.append(
                f"{arm} VLLM_PLUGINS contains unregistered entrypoint token(s) "
                f"{unknown_plugins!r} (registered: {', '.join(sorted(registered_plugins))}; "
                f"got {vllm_plugins!r})"
            )
        if len(vllm_plugin_set) != len(vllm_plugin_tokens):
            errors.append(
                f"{arm} VLLM_PLUGINS contains duplicate plugin token(s): {vllm_plugins!r}"
            )

    # 2. Model-family ownership of external_lib.
    expected_ext: str | None = None
    if model_family is not None:
        spec = MODEL_INVARIANT_REGISTRATION_SPECS.get(model_family)
        if spec is not None:
            expected_ext = spec["external_libs"].get(arm)
            if expected_ext is None:
                errors.append(
                    f"model {model_family!r} does not support arm {arm!r} "
                    f"(no registered external_lib for {model_family!r}/{arm!r}; got {ext_str!r})"
                )
            elif ext_str and ext_str != expected_ext:
                errors.append(
                    f"{arm} for model {model_family!r} requires external_lib={expected_ext!r} "
                    f"(got {ext_str!r})"
                )

    # 3. Model-family ownership of VLLM_PLUGINS (including all required companion plugins).
    effective_family = model_family or _EXTERNAL_LIB_TO_MODEL_FAMILY.get(ext_str)
    if effective_family is not None and vllm_plugin_tokens and not vllm_plugins_has_empty:
        spec = MODEL_INVARIANT_REGISTRATION_SPECS.get(effective_family)
        if spec is not None:
            expected_plugins: frozenset[str] = spec["vllm_plugins"]
            missing_plugins = sorted(expected_plugins - vllm_plugin_set)
            unexpected_plugins = sorted(vllm_plugin_set - expected_plugins)
            if missing_plugins or unexpected_plugins:
                errors.append(
                    f"{arm} for model {effective_family!r} requires exact VLLM_PLUGINS "
                    f"{sorted(expected_plugins)!r} (missing={missing_plugins!r}, "
                    f"unexpected={unexpected_plugins!r}; got {vllm_plugins!r})"
                )
    elif vllm_plugin_tokens and not vllm_plugins_has_empty:
        if (vllm_plugin_set & _QWEN38_VLLM_PLUGIN_TOKENS) and vllm_plugin_set != _QWEN38_VLLM_PLUGIN_TOKENS:
            missing_q38 = sorted(_QWEN38_VLLM_PLUGIN_TOKENS - vllm_plugin_set)
            unexpected_q38 = sorted(vllm_plugin_set - _QWEN38_VLLM_PLUGIN_TOKENS)
            errors.append(
                f"{arm} Qwen3.8/Qwen4 VLLM_PLUGINS must include the complete companion plugin set "
                f"{sorted(_QWEN38_VLLM_PLUGIN_TOKENS)!r} (missing={missing_q38!r}, "
                f"unexpected={unexpected_q38!r}; got {vllm_plugins!r})"
            )

    # 4. Cross-check VERL_USE_EXTERNAL_MODULES when supplied on invariant arms.
    raw_ext_mods = str(env_vars.get("VERL_USE_EXTERNAL_MODULES", "")).strip()
    if raw_ext_mods and expected_ext is not None:
        ext_mods = [m.strip() for m in raw_ext_mods.split(",") if m.strip()]
        if expected_ext not in ext_mods:
            errors.append(
                f"{arm} for model {model_family!r} requires VERL_USE_EXTERNAL_MODULES to include "
                f"{expected_ext!r} (got {raw_ext_mods!r})"
            )
        conflicting_mods = [
            m
            for m in ext_mods
            if m in _EXTERNAL_LIB_TO_MODEL_FAMILY and m != expected_ext
        ]
        if conflicting_mods:
            errors.append(
                f"{arm} for model {model_family!r} VERL_USE_EXTERNAL_MODULES contains conflicting "
                f"external_lib(s) {conflicting_mods!r} alongside expected {expected_ext!r} "
                f"(got {raw_ext_mods!r})"
            )


def _src_module_exists(module_name: str, repo_root: Path = REPO_ROOT) -> bool:
    """Return True when ``module_name`` resolves to an existing source module under ``src/``."""
    parts = module_name.split(".")
    if not parts or any(not p.isidentifier() for p in parts):
        return False
    for candidate_root in (Path(repo_root), REPO_ROOT):
        src_dir = candidate_root / "src"
        if not src_dir.is_dir():
            continue
        mod_file = src_dir.joinpath(*parts).with_suffix(".py")
        pkg_init = src_dir.joinpath(*parts, "__init__.py")
        return mod_file.is_file() or pkg_init.is_file()
    return True

# Deprecated VeRL V0 top-level sections rejected in V1 recipes.
DEPRECATED_TOP_LEVEL_SECTIONS: tuple[str, ...] = (
    "custom_reward_function",
    "reward_model",
    "sandbox_fusion",
)

# Retired Decision-0011 repository-owned environment knobs (docs/implementation/knobs.md) that must never enter configs/rl/.
RETIRED_DECISION_0011_ENV_PREFIXES: tuple[str, ...] = (
    "BATCH_INVARIANT_",
    "INVARIANT_RL_",
    "GEMMA4_PHASE_",
    "QWEN35_PHASE_",
)
RETIRED_NON_IO_ENV_PREFIXES: tuple[str, ...] = RETIRED_DECISION_0011_ENV_PREFIXES
ALLOWED_PURE_IO_ENV_VARS: frozenset[str] = frozenset()

# Strict allowlist of keys permitted to differ between native_veomni and invariant_veomni
# on the same recipe. Any diff outside these boundaries breaks single-variable isolation.
ALLOWED_VEOMNI_ARM_DIFF_EXACT: frozenset[str] = frozenset(
    {
        "actor_rollout_ref.model.external_lib",
        "actor_rollout_ref.model.use_fused_kernels",
        "actor_rollout_ref.actor.use_fused_kernels",
        # Stock vLLM 0.32 requires enable_chunked_prefill=True for mamba_cache_mode='align',
        # whereas invariant Qwen3.8 WholePrefillAsyncScheduler requires enable_chunked_prefill=False.
        "actor_rollout_ref.rollout.enable_chunked_prefill",
        "ray_kwargs.ray_init.runtime_env.env_vars.VLLM_BATCH_INVARIANT",
        "ray_kwargs.ray_init.runtime_env.env_vars.VLLM_PLUGINS",
        "ray_kwargs.ray_init.runtime_env.env_vars.VLLM_USE_BREAKABLE_CUDAGRAPH",
        "ray_kwargs.ray_init.runtime_env.worker_process_setup_hook",
        "ray_kwargs.ray_init.runtime_env.env_vars.VERL_USE_EXTERNAL_MODULES",
        "ray_kwargs.ray_init.runtime_env.env_vars.VERL_USE_EXTERNAL_PLUGINS",
    }
)
ALLOWED_VEOMNI_ARM_DIFF_PREFIXES: tuple[str, ...] = (
    "actor_rollout_ref.rollout.engine_kwargs.vllm.",
)
ALLOWED_VEOMNI_IMPL_PREFIXES: tuple[str, ...] = (
    "actor_rollout_ref.actor.veomni.",
    "actor_rollout_ref.ref.veomni.",
)


def _get_nested(cfg: dict[str, Any], dotted: str, default: Any = None) -> Any:
    cur: Any = cfg
    for part in dotted.split("."):
        if not isinstance(cur, dict) or part not in cur:
            return default
        cur = cur[part]
    return cur


def _has_supplied_value(value: Any) -> bool:
    if isinstance(value, dict):
        return any(_has_supplied_value(v) for v in value.values())
    if isinstance(value, list):
        return len(value) > 0
    return value is not None


def flatten_config(tree: Any, prefix: str = "") -> dict[str, Any]:
    """Flatten nested dicts into dotted-key paths (lists and scalars remain leaf values)."""
    if isinstance(tree, dict):
        out: dict[str, Any] = {}
        for key, value in tree.items():
            path = f"{prefix}.{key}" if prefix else str(key)
            if isinstance(value, dict) and value:
                out.update(flatten_config(value, path))
            else:
                out[path] = value
        return out
    return {prefix: tree}


def diff_configs(cfg_a: dict[str, Any], cfg_b: dict[str, Any]) -> dict[str, dict[str, Any]]:
    """Return sorted ``{dotted_key: {'a': val_a, 'b': val_b}}`` for all differing leaves."""
    flat_a = flatten_config(cfg_a)
    flat_b = flatten_config(cfg_b)
    diff: dict[str, dict[str, Any]] = {}
    for key in sorted(flat_a.keys() | flat_b.keys()):
        if flat_a.get(key) != flat_b.get(key):
            diff[key] = {"a": flat_a.get(key), "b": flat_b.get(key)}
    return diff


def is_allowed_veomni_arm_diff_key(dotted_key: str) -> bool:
    """Return True iff ``dotted_key`` belongs strictly to the VeOmni arm operator/plugin boundary."""
    if dotted_key in ALLOWED_VEOMNI_ARM_DIFF_EXACT:
        return True
    if any(dotted_key.startswith(prefix) for prefix in ALLOWED_VEOMNI_ARM_DIFF_PREFIXES):
        # Keep max_model_len, offload/cache, and CUDA-graph mode/capture sizes invariant across arms!
        tail = dotted_key.split("actor_rollout_ref.rollout.engine_kwargs.vllm.", 1)[1]
        if tail in {
            "max_model_len",
            "mm_processor_cache_gb",
            "cpu_offload_gb",
            "cpu_offload_params",
            "compilation_config.cudagraph_mode",
            "compilation_config.cudagraph_capture_sizes",
        }:
            return False
        return True
    if any(dotted_key.startswith(prefix) for prefix in ALLOWED_VEOMNI_IMPL_PREFIXES):
        return dotted_key.endswith("_implementation")
    return False


def validate_arm_isolation(
    cfg_a: dict[str, Any],
    cfg_b: dict[str, Any],
    *,
    arm_a: str = "native_veomni",
    arm_b: str = "invariant_veomni",
) -> dict[str, Any]:
    """Verify single-variable isolation between two composed arms of the same recipe."""
    raw_diff = diff_configs(cfg_a, cfg_b)
    violations: list[str] = []
    if {arm_a, arm_b} == {"native_veomni", "invariant_veomni"}:
        for key in raw_diff:
            if not is_allowed_veomni_arm_diff_key(key):
                violations.append(
                    f"Unexpected non-arm diff key between {arm_a} and {arm_b}: "
                    f"{key} ({raw_diff[key]['a']!r} vs {raw_diff[key]['b']!r})"
                )
        if not raw_diff:
            violations.append(f"Expected non-empty operator/plugin diff between {arm_a} and {arm_b}")
    elif {arm_a, arm_b} == {"native_veomni", "native_veomni_tis"}:
        for key in raw_diff:
            if not key.startswith("algorithm.rollout_correction."):
                violations.append(
                    f"Unexpected non-rollout_correction diff key between {arm_a} and {arm_b}: "
                    f"{key} ({raw_diff[key]['a']!r} vs {raw_diff[key]['b']!r})"
                )
        if not raw_diff:
            violations.append(f"Expected non-empty rollout_correction diff between {arm_a} and {arm_b}")
    elif {arm_a, arm_b} == {"native_veomni", "invariant_veomni_fp8"}:
        for key in raw_diff:
            if not is_allowed_veomni_arm_diff_key(key):
                violations.append(
                    f"Unexpected non-arm diff key between {arm_a} and {arm_b}: "
                    f"{key} ({raw_diff[key]['a']!r} vs {raw_diff[key]['b']!r})"
                )
        if not raw_diff:
            violations.append(
                f"Expected non-empty operator/FP8 diff between {arm_a} and {arm_b}"
            )
        elif not any(
            key.startswith("actor_rollout_ref.rollout.engine_kwargs.vllm.additional_config.")
            and key.endswith("_fp8_w8a8")
            for key in raw_diff
        ):
            violations.append(
                f"Expected model *_fp8_w8a8 diff key between {arm_a} and {arm_b}"
            )
    elif {arm_a, arm_b} == {"invariant_veomni", "invariant_veomni_fp8"}:
        allowed_fp8_exact = {
            "actor_rollout_ref.model.external_lib",
            "ray_kwargs.ray_init.runtime_env.env_vars.VERL_USE_EXTERNAL_MODULES",
            "actor_rollout_ref.rollout.engine_kwargs.vllm.additional_config.qwen35_fp8_w8a8",
            "actor_rollout_ref.rollout.engine_kwargs.vllm.additional_config.qwen38_fp8_w8a8",
            "actor_rollout_ref.rollout.engine_kwargs.vllm.additional_config.qwen4_fp8_w8a8",
            "actor_rollout_ref.rollout.engine_kwargs.vllm.additional_config.glm5_fp8_w8a8",
            "actor_rollout_ref.rollout.engine_kwargs.vllm.additional_config.inkling2_fp8_w8a8",
            "actor_rollout_ref.rollout.engine_kwargs.vllm.additional_config.deepseek_v41_fp8_w8a8",
        }
        allowed_fp8_prefixes = (
            "actor_rollout_ref.rollout.engine_kwargs.vllm.additional_config.qwen35_fp8_",
            "actor_rollout_ref.rollout.engine_kwargs.vllm.additional_config.qwen38_fp8_",
            "actor_rollout_ref.rollout.engine_kwargs.vllm.additional_config.qwen4_fp8_",
            "actor_rollout_ref.rollout.engine_kwargs.vllm.additional_config.glm5_fp8_",
            "actor_rollout_ref.rollout.engine_kwargs.vllm.additional_config.inkling2_fp8_",
            "actor_rollout_ref.rollout.engine_kwargs.vllm.additional_config.deepseek_v41_fp8_",
        )
        for key in raw_diff:
            if key not in allowed_fp8_exact and not any(
                key.startswith(prefix) for prefix in allowed_fp8_prefixes
            ):
                violations.append(
                    f"Unexpected non-fp8 diff key between {arm_a} and {arm_b}: "
                    f"{key} ({raw_diff[key]['a']!r} vs {raw_diff[key]['b']!r})"
                )
        if not raw_diff:
            violations.append(f"Expected non-empty FP8 W8A8 diff between {arm_a} and {arm_b}")
    elif {arm_a, arm_b} == {"native_veomni", "native_veomni_sc"}:
        allowed_sc_exact = {
            "actor_rollout_ref.rollout.engine_kwargs.vllm.max_logprobs",
            "ray_kwargs.ray_init.runtime_env.env_vars.VERL_USE_EXTERNAL_MODULES",
        }
        allowed_sc_prefixes = (
            "algorithm.rollout_correction.",
            "actor_rollout_ref.actor.policy_loss.",
            "actor_rollout_ref.rollout.custom.score_centering",
        )
        for key in raw_diff:
            if key not in allowed_sc_exact and not any(key.startswith(p) for p in allowed_sc_prefixes):
                violations.append(
                    f"Unexpected non-score-centering diff key between {arm_a} and {arm_b}: "
                    f"{key} ({raw_diff[key]['a']!r} vs {raw_diff[key]['b']!r})"
                )
        if not raw_diff:
            violations.append(f"Expected non-empty score-centering diff between {arm_a} and {arm_b}")
    else:
        # Cross-engine comparison (e.g. invariant_hf vs invariant_veomni):
        # data, reward, algorithm, trainer, rollout sampling must stay identical!
        shared_prefixes = (
            "data.",
            "reward.",
            "algorithm.",
            "trainer.",
            "transfer_queue.",
            "actor_rollout_ref.actor.optim.lr",
            "actor_rollout_ref.actor.ppo_",
            "actor_rollout_ref.actor.kl_",
            "actor_rollout_ref.actor.clip_",
            "actor_rollout_ref.rollout.n",
            "actor_rollout_ref.rollout.temperature",
            "actor_rollout_ref.rollout.top_",
            "actor_rollout_ref.rollout.tensor_model_parallel_size",
            "actor_rollout_ref.rollout.gpu_memory_utilization",
            "actor_rollout_ref.rollout.max_num_",
        )
        for key in raw_diff:
            if any(key == p or key.startswith(p) for p in shared_prefixes):
                violations.append(
                    f"Workload/task drift between {arm_a} and {arm_b}: "
                    f"{key} ({raw_diff[key]['a']!r} vs {raw_diff[key]['b']!r})"
                )
    return {
        "arm_a": arm_a,
        "arm_b": arm_b,
        "diff_count": len(raw_diff),
        "diff": raw_diff,
        "violations": violations,
        "ok": len(violations) == 0,
    }


def resolve_reward_path(raw_path: str, repo_root: Path = REPO_ROOT) -> Path:
    path = Path(raw_path)
    if path.is_absolute():
        return path
    return (repo_root / path).resolve()


def _python_file_defines_function(path: Path, fn_name: str) -> bool:
    tree = ast.parse(path.read_text(encoding="utf-8"), filename=str(path))
    for node in tree.body:
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)) and node.name == fn_name:
            return True
    return False


def _is_retired_env_var(var_name: str) -> bool:
    if var_name in ALLOWED_PURE_IO_ENV_VARS:
        return False
    if var_name == "BATCH_INVARIANT_QWEN35":
        return True
    return any(var_name.startswith(prefix) for prefix in RETIRED_DECISION_0011_ENV_PREFIXES)


@functools.lru_cache(maxsize=16)
def _load_verl_base_config_container(verl_cfg_dir: str, engine: str) -> Any:
    """Compose and cache VeRL's base ``ppo_trainer`` Hydra config as a plain Python container."""
    from hydra import compose as hydra_compose, initialize_config_dir
    from hydra.core.global_hydra import GlobalHydra
    from omegaconf import OmegaConf

    GlobalHydra.instance().clear()
    try:
        with initialize_config_dir(config_dir=verl_cfg_dir, version_base=None):
            base_cfg = hydra_compose(config_name="ppo_trainer", overrides=[f"model_engine={engine}"])
    finally:
        GlobalHydra.instance().clear()
    return OmegaConf.to_container(base_cfg, resolve=False)


def _merge_plain_containers(base: Any, override: Any) -> Any:
    """Non-mutating recursive dict merge matching ``OmegaConf.merge`` on plain containers."""
    if isinstance(base, dict) and isinstance(override, dict):
        merged = dict(base)
        for key, value in override.items():
            if key in merged and isinstance(merged[key], dict) and isinstance(value, dict):
                merged[key] = _merge_plain_containers(merged[key], value)
            else:
                merged[key] = value
        return merged
    return override


def validate_verl_schema(config: dict[str, Any]) -> list[str]:
    """Optionally validate ``config`` against installed VeRL 0.10.0 ``validate_config``."""
    try:
        import hydra  # noqa: F401
        from omegaconf import OmegaConf
        import verl
        from verl.trainer.ppo.utils import need_critic, need_reference_policy
        from verl.utils.config import validate_config as verl_validate_config
    except ImportError:
        return ["VeRL 0.10.0 / OmegaConf / Hydra not installed in this Python interpreter"]

    engine = str(config.get("model_engine") or "dp")
    verl_cfg_dir = str(Path(verl.__file__).resolve().parent / "trainer" / "config")
    base_container = _load_verl_base_config_container(verl_cfg_dir, engine)

    if isinstance(config, dict) and isinstance(base_container, dict):
        merged = OmegaConf.create(_merge_plain_containers(base_container, config))
        OmegaConf.set_struct(merged, False)
    else:
        base_cfg = OmegaConf.create(base_container)
        OmegaConf.set_struct(base_cfg, False)
        override_cfg = OmegaConf.create(config)
        merged = OmegaConf.merge(base_cfg, override_cfg)
    OmegaConf.resolve(merged)
    try:
        verl_validate_config(
            merged,
            use_reference_policy=need_reference_policy(merged),
            use_critic=need_critic(merged),
        )
    except Exception as exc:  # noqa: BLE001
        return [f"VeRL native validate_config failed: {type(exc).__name__}: {exc}"]
    return []


def validate_rl_config(
    config: dict[str, Any],
    *,
    arm: str | None = None,
    check_paths: bool = False,
    check_reward_exists: bool = True,
    check_verl_schema: bool = False,
    repo_root: Path = REPO_ROOT,
) -> dict[str, Any]:
    """Validate a composed RL config dict and return a structured report."""
    errors: list[str] = []
    warnings: list[str] = []

    # 1. No unresolved composition directives or interpolations.
    for private_key in ("defaults", "extends", "_arm_overrides"):
        if private_key in config:
            errors.append(f"Unstripped composition directive in resolved config: {private_key!r}")
    for key, val in flatten_config(config).items():
        if isinstance(val, str) and "${" in val:
            errors.append(f"Unresolved interpolation in {key}: {val!r}")

    # 2. Reject deprecated VeRL V0 sections.
    for section in DEPRECATED_TOP_LEVEL_SECTIONS:
        if section in config and _has_supplied_value(config[section]):
            errors.append(f"Deprecated VeRL V0 section {section!r} is populated; use reward.{section} instead")

    # 3. Required core fields.
    required_paths = (
        "model_engine",
        "data.train_files",
        "data.val_files",
        "data.train_batch_size",
        "data.max_prompt_length",
        "data.max_response_length",
        "actor_rollout_ref.model.path",
        "actor_rollout_ref.actor.strategy",
        "actor_rollout_ref.actor.ppo_mini_batch_size",
        "actor_rollout_ref.ref.strategy",
        "actor_rollout_ref.rollout.name",
        "actor_rollout_ref.rollout.n",
        "actor_rollout_ref.rollout.tensor_model_parallel_size",
        "actor_rollout_ref.rollout.logprobs_mode",
        "reward.custom_reward_function.path",
        "reward.custom_reward_function.name",
        "trainer.nnodes",
        "trainer.n_gpus_per_node",
        "trainer.experiment_name",
        "trainer.default_local_dir",
    )
    for dotted in required_paths:
        val = _get_nested(config, dotted)
        if val is None or val == "":
            errors.append(f"Missing required config field: {dotted}")

    # 4. Topology, batch divisibility, and sequence-length bounds.
    nnodes = _get_nested(config, "trainer.nnodes")
    ngpus_per_node = _get_nested(config, "trainer.n_gpus_per_node")
    tp = _get_nested(config, "actor_rollout_ref.rollout.tensor_model_parallel_size")
    rollout_n = _get_nested(config, "actor_rollout_ref.rollout.n")
    train_bsz = _get_nested(config, "data.train_batch_size")
    mini_bsz = _get_nested(config, "actor_rollout_ref.actor.ppo_mini_batch_size")
    micro_bsz = _get_nested(config, "actor_rollout_ref.actor.ppo_micro_batch_size_per_gpu")
    use_dyn = bool(_get_nested(config, "actor_rollout_ref.actor.use_dynamic_bsz", False))
    if use_dyn:
        if _get_nested(config, "actor_rollout_ref.actor.ppo_max_token_len_per_gpu") is None:
            errors.append(
                "Missing required config field when use_dynamic_bsz=true: "
                "actor_rollout_ref.actor.ppo_max_token_len_per_gpu"
            )
    elif micro_bsz is None:
        errors.append(
            "Missing required config field when use_dynamic_bsz=false: "
            "actor_rollout_ref.actor.ppo_micro_batch_size_per_gpu"
        )

    if isinstance(nnodes, int) and isinstance(ngpus_per_node, int):
        n_gpus = nnodes * ngpus_per_node
        if n_gpus <= 0:
            errors.append(f"Total GPU count must be positive, got {n_gpus}")
        else:
            if isinstance(tp, int) and (tp <= 0 or n_gpus % tp != 0):
                errors.append(f"n_gpus ({n_gpus}) must be divisible by rollout.tensor_model_parallel_size ({tp})")
            if isinstance(train_bsz, int) and isinstance(rollout_n, int):
                real_bsz = train_bsz * rollout_n
                if real_bsz % n_gpus != 0:
                    errors.append(
                        f"train_batch_size * rollout.n ({real_bsz}) must be divisible by n_gpus ({n_gpus})"
                    )
            if isinstance(train_bsz, int) and isinstance(mini_bsz, int):
                if mini_bsz <= 0 or train_bsz % mini_bsz != 0:
                    errors.append(f"train_batch_size ({train_bsz}) must be divisible by ppo_mini_batch_size ({mini_bsz})")
            if (
                not use_dyn
                and isinstance(mini_bsz, int)
                and isinstance(rollout_n, int)
                and isinstance(micro_bsz, int)
                and micro_bsz > 0
            ):
                if (mini_bsz * rollout_n) % (n_gpus * micro_bsz) != 0:
                    errors.append(
                        f"ppo_mini_batch_size * rollout.n ({mini_bsz * rollout_n}) must be divisible by "
                        f"n_gpus * ppo_micro_batch_size_per_gpu ({n_gpus * micro_bsz})"
                    )

    max_prompt = _get_nested(config, "data.max_prompt_length")
    max_resp = _get_nested(config, "data.max_response_length")
    max_model_len = _get_nested(config, "actor_rollout_ref.rollout.engine_kwargs.vllm.max_model_len")
    if max_model_len is None:
        max_model_len = _get_nested(config, "actor_rollout_ref.rollout.max_model_len")
    max_batched = _get_nested(config, "actor_rollout_ref.rollout.max_num_batched_tokens")
    if isinstance(max_prompt, int) and isinstance(max_resp, int):
        min_model_len = max_prompt + max_resp
        if isinstance(max_model_len, int) and max_model_len < min_model_len:
            errors.append(
                f"rollout max_model_len ({max_model_len}) < max_prompt_length + max_response_length ({min_model_len})"
            )
        chunked_prefill = bool(_get_nested(config, "actor_rollout_ref.rollout.enable_chunked_prefill", False))
        if not chunked_prefill and isinstance(max_batched, int) and max_batched < min_model_len:
            errors.append(
                f"enable_chunked_prefill=false requires max_num_batched_tokens ({max_batched}) >= "
                f"max_prompt_length + max_response_length ({min_model_len})"
            )

    # 5. Arm-specific contracts & engine cleanliness.
    env_vars = _get_nested(config, "ray_kwargs.ray_init.runtime_env.env_vars") or {}
    if not isinstance(env_vars, dict):
        errors.append("ray_kwargs.ray_init.runtime_env.env_vars must be a mapping")
        env_vars = {}

    for key in sorted(env_vars):
        if _is_retired_env_var(str(key)):
            errors.append(
                f"Retired non-I/O env var present in ray runtime_env (see docs/implementation/knobs.md): {key}"
            )

    model_engine = _get_nested(config, "model_engine")
    actor_strategy = _get_nested(config, "actor_rollout_ref.actor.strategy")
    ref_strategy = _get_nested(config, "actor_rollout_ref.ref.strategy")
    external_lib = _get_nested(config, "actor_rollout_ref.model.external_lib")
    vllm_inv = str(env_vars.get("VLLM_BATCH_INVARIANT", "0"))
    vllm_plugins = str(env_vars.get("VLLM_PLUGINS", ""))
    vllm_plugin_tokens, vllm_plugins_has_empty = _parse_vllm_plugin_tokens(vllm_plugins)
    vllm_plugin_set = set(vllm_plugin_tokens)
    registered_plugins = registered_vllm_general_plugins(repo_root)

    model_path_raw = str(_get_nested(config, "actor_rollout_ref.model.path") or "")
    ext_lib_str = str(external_lib or "").lower()
    offload_params = _get_nested(
        config, "actor_rollout_ref.rollout.engine_kwargs.vllm.cpu_offload_params"
    )
    model_family = resolve_config_model_family(config, repo_root=repo_root)
    is_qwen4_family = (
        _model_family_from_path(model_path_raw, repo_root=repo_root) in {"qwen38", "qwen4_35b"}
        or any(tok in ext_lib_str for tok in ("qwen3_8", "qwen4_35b"))
        or bool(vllm_plugin_set & _QWEN38_VLLM_PLUGIN_TOKENS)
        or (isinstance(offload_params, list) and "ngram_embedding" in offload_params)
    )
    if is_qwen4_family:
        load_format = _get_nested(config, "actor_rollout_ref.rollout.load_format")
        if load_format in (None, "", "dummy"):
            errors.append(
                "qwen38/qwen4_35b recipes export trainable parameters only and require "
                f"actor_rollout_ref.rollout.load_format='auto' (rejecting load_format={load_format!r}, "
                "which leaves frozen PLE/ViT weights on VeRL's uninitialized 'dummy' default)"
            )

    if model_engine == "veomni":
        if "fsdp_config" in (_get_nested(config, "actor_rollout_ref.actor") or {}):
            errors.append("VeOmni arm must not retain stale actor.fsdp_config")
        if "fsdp_config" in (_get_nested(config, "actor_rollout_ref.ref") or {}):
            errors.append("VeOmni arm must not retain stale ref.fsdp_config")
    elif model_engine == "dp":
        if "veomni" in (_get_nested(config, "actor_rollout_ref.actor") or {}):
            errors.append("HF/FSDP2 arm must not retain stale actor.veomni")
        if "veomni" in (_get_nested(config, "actor_rollout_ref.ref") or {}):
            errors.append("HF/FSDP2 arm must not retain stale ref.veomni")

    if arm is not None and arm not in KNOWN_ARMS:
        errors.append(f"Unknown arm {arm!r}; expected one of {KNOWN_ARMS}")

    if arm in {"native_veomni", "native_veomni_tis", "native_veomni_sc"}:
        if model_engine != "veomni" or actor_strategy != "veomni" or ref_strategy != "veomni":
            errors.append(f"{arm} requires model_engine=veomni and actor/ref strategy=veomni")
        if external_lib not in {None, "", "invariant_kernel.integrations.veomni.verl_default"}:
            errors.append(
                f"{arm} may only load zero-arithmetic compat external_lib "
                f"'invariant_kernel.integrations.veomni.verl_default' (got {external_lib!r})"
            )
        if vllm_inv != "0":
            errors.append(f"{arm} requires VLLM_BATCH_INVARIANT='0' (got {vllm_inv!r})")
        forbidden_native_plugins = [
            tok
            for tok in vllm_plugin_tokens
            if tok in registered_plugins or tok.startswith("invariant_kernel")
        ]
        if forbidden_native_plugins:
            errors.append(
                f"{arm} must not enable invariant_kernel vLLM plugins "
                f"(got {vllm_plugins!r}, disallowed tokens={forbidden_native_plugins!r})"
            )
        if arm == "native_veomni_tis":
            rollout_is = _get_nested(config, "algorithm.rollout_correction.rollout_is")
            if rollout_is != "token":
                errors.append(
                    f"native_veomni_tis requires algorithm.rollout_correction.rollout_is='token' (got {rollout_is!r})"
                )
        elif arm == "native_veomni_sc":
            if _get_nested(config, "algorithm.rollout_correction.bypass_mode") is not True:
                errors.append("native_veomni_sc requires algorithm.rollout_correction.bypass_mode=true")
            if _get_nested(config, "algorithm.rollout_correction.loss_type") != "reinforce":
                errors.append("native_veomni_sc requires algorithm.rollout_correction.loss_type='reinforce'")
            loss_mode = _get_nested(config, "actor_rollout_ref.actor.policy_loss.loss_mode")
            if loss_mode != "score_centering":
                errors.append(
                    f"native_veomni_sc requires actor_rollout_ref.actor.policy_loss.loss_mode='score_centering' "
                    f"(got {loss_mode!r})"
                )
            if _get_nested(config, "actor_rollout_ref.rollout.calculate_log_probs") is not True:
                errors.append("native_veomni_sc requires actor_rollout_ref.rollout.calculate_log_probs=true")
            if _get_nested(config, "actor_rollout_ref.rollout.custom.score_centering") is not True:
                errors.append("native_veomni_sc requires actor_rollout_ref.rollout.custom.score_centering=true")
            sc_topk = _get_nested(config, "actor_rollout_ref.rollout.custom.score_centering_topk")
            max_lp = _get_nested(config, "actor_rollout_ref.rollout.engine_kwargs.vllm.max_logprobs")
            if not isinstance(sc_topk, int) or sc_topk < 1:
                errors.append(
                    f"native_veomni_sc requires positive integer rollout.custom.score_centering_topk (got {sc_topk!r})"
                )
            elif not isinstance(max_lp, int) or max_lp < sc_topk:
                errors.append(
                    f"native_veomni_sc requires rollout.engine_kwargs.vllm.max_logprobs ({max_lp!r}) "
                    f">= score_centering_topk ({sc_topk})"
                )
            ext_mods = {
                m.strip()
                for m in str(env_vars.get("VERL_USE_EXTERNAL_MODULES", "")).split(",")
                if m.strip()
            }
            if "invariant_kernel.integrations.verl.score_centering" not in ext_mods:
                errors.append(
                    "native_veomni_sc requires 'invariant_kernel.integrations.verl.score_centering' "
                    "in ray_kwargs.ray_init.runtime_env.env_vars.VERL_USE_EXTERNAL_MODULES"
                )
    elif arm in {"invariant_veomni", "invariant_veomni_fp8"}:
        if model_engine != "veomni" or actor_strategy != "veomni" or ref_strategy != "veomni":
            errors.append(f"{arm} requires model_engine=veomni and actor/ref strategy=veomni")
        ext_str = str(external_lib or "").strip()
        if arm == "invariant_veomni":
            if ext_str not in REGISTERED_VEOMNI_INVARIANT_EXTERNAL_LIBS:
                errors.append(
                    f"{arm} requires a registered model-specific invariant external_lib "
                    f"({', '.join(sorted(REGISTERED_VEOMNI_INVARIANT_EXTERNAL_LIBS))}; got {external_lib!r})"
                )
            elif not _src_module_exists(ext_str, repo_root):
                errors.append(
                    f"{arm} external_lib module does not exist in src/: {ext_str!r}"
                )
        if _get_nested(config, "actor_rollout_ref.model.use_fused_kernels") is not False:
            errors.append(f"{arm} requires actor_rollout_ref.model.use_fused_kernels=false")
        if _get_nested(config, "actor_rollout_ref.actor.use_fused_kernels") is not False:
            errors.append(f"{arm} requires actor_rollout_ref.actor.use_fused_kernels=false")
        if vllm_inv != "1":
            errors.append(f"{arm} requires VLLM_BATCH_INVARIANT='1' (got {vllm_inv!r})")
        _validate_invariant_model_registration(
            arm=arm,
            model_family=model_family,
            ext_str=ext_str,
            vllm_plugins=vllm_plugins,
            vllm_plugin_tokens=vllm_plugin_tokens,
            vllm_plugins_has_empty=vllm_plugins_has_empty,
            registered_plugins=registered_plugins,
            env_vars=env_vars,
            errors=errors,
        )
        if arm == "invariant_veomni_fp8":
            fp8_specs = REGISTERED_VEOMNI_INVARIANT_FP8_EXTERNAL_LIBS
            spec = fp8_specs.get(ext_str)
            if spec is None:
                errors.append(
                    "invariant_veomni_fp8 requires model-specific FP8 external_lib "
                    f"({', '.join(sorted(fp8_specs))}; got {external_lib!r})"
                )
            else:
                if not _src_module_exists(ext_str, repo_root):
                    errors.append(
                        f"invariant_veomni_fp8 external_lib module does not exist in src/: {ext_str!r}"
                    )
                model_label, req_key = spec
                add_cfg = (
                    _get_nested(
                        config,
                        "actor_rollout_ref.rollout.engine_kwargs.vllm.additional_config",
                    )
                    or {}
                )
                if add_cfg.get(req_key) is not True:
                    errors.append(
                        f"invariant_veomni_fp8 requires rollout.engine_kwargs.vllm.additional_config.{req_key}=true"
                    )
                for _, other_key in fp8_specs.values():
                    if other_key != req_key and add_cfg.get(other_key) is True:
                        errors.append(
                            f"{model_label} invariant_veomni_fp8 must not keep "
                            f"rollout.engine_kwargs.vllm.additional_config.{other_key}=true"
                        )
    elif arm == "invariant_hf":
        if model_engine != "dp" or actor_strategy != "fsdp2" or ref_strategy != "fsdp2":
            errors.append("invariant_hf requires model_engine=dp and actor/ref strategy=fsdp2")
        ext_str = str(external_lib or "").strip()
        if ext_str not in REGISTERED_HF_INVARIANT_EXTERNAL_LIBS:
            errors.append(
                "invariant_hf requires a registered invariant_kernel.integrations.verl.* "
                f"external_lib ({', '.join(sorted(REGISTERED_HF_INVARIANT_EXTERNAL_LIBS))}; "
                f"got {external_lib!r})"
            )
        elif not _src_module_exists(ext_str, repo_root):
            errors.append(
                f"invariant_hf external_lib module does not exist in src/: {ext_str!r}"
            )
        if _get_nested(config, "actor_rollout_ref.model.use_remove_padding") is not False:
            errors.append("invariant_hf requires actor_rollout_ref.model.use_remove_padding=false")
        if _get_nested(config, "actor_rollout_ref.model.use_fused_kernels") is not False:
            errors.append("invariant_hf requires actor_rollout_ref.model.use_fused_kernels=false")
        if vllm_inv != "1":
            errors.append(f"invariant_hf requires VLLM_BATCH_INVARIANT='1' (got {vllm_inv!r})")
        _validate_invariant_model_registration(
            arm=arm,
            model_family=model_family,
            ext_str=ext_str,
            vllm_plugins=vllm_plugins,
            vllm_plugin_tokens=vllm_plugin_tokens,
            vllm_plugins_has_empty=vllm_plugins_has_empty,
            registered_plugins=registered_plugins,
            env_vars=env_vars,
            errors=errors,
        )

    # 6. Invariant rollout sampling constraints (docs/limitations.md).
    if arm in {"invariant_veomni", "invariant_veomni_fp8", "invariant_hf"}:
        logprobs_mode = _get_nested(config, "actor_rollout_ref.rollout.logprobs_mode")
        if logprobs_mode != "processed_logprobs":
            errors.append(f"{arm} requires rollout.logprobs_mode='processed_logprobs' (got {logprobs_mode!r})")
        if _get_nested(config, "actor_rollout_ref.rollout.calculate_log_probs") is not True:
            errors.append(f"{arm} requires rollout.calculate_log_probs=true")
        temp = _get_nested(config, "actor_rollout_ref.rollout.temperature")
        if not isinstance(temp, (int, float)) or temp <= 0:
            errors.append(f"{arm} requires rollout.temperature > 0 (got {temp!r})")
        top_p = _get_nested(config, "actor_rollout_ref.rollout.top_p")
        if top_p != 1.0:
            errors.append(f"{arm} rejects rollout.top_p < 1 (got {top_p!r})")
        top_k = _get_nested(config, "actor_rollout_ref.rollout.top_k")
        if isinstance(top_k, (int, float)) and top_k > 0:
            errors.append(f"{arm} rejects rollout.top_k > 0 (got {top_k!r})")

    # 7. Reward script validation.
    reward_path_raw = _get_nested(config, "reward.custom_reward_function.path")
    reward_fn_name = _get_nested(config, "reward.custom_reward_function.name")
    if isinstance(reward_path_raw, str):
        if "invariant_kernel/rewards" in reward_path_raw or "invariant_kernel.rewards" in reward_path_raw:
            errors.append(f"Reward path still references retired invariant_kernel/rewards: {reward_path_raw}")
        if check_reward_exists:
            resolved_reward = resolve_reward_path(reward_path_raw, repo_root=repo_root)
            if not resolved_reward.is_file():
                errors.append(f"Reward script does not exist: {resolved_reward}")
            elif isinstance(reward_fn_name, str) and not _python_file_defines_function(resolved_reward, reward_fn_name):
                errors.append(f"Reward function {reward_fn_name!r} not found in {resolved_reward}")

    # 8. Optional on-disk model/dataset path validation.
    if check_paths:
        model_path_raw = _get_nested(config, "actor_rollout_ref.model.path")
        if isinstance(model_path_raw, str):
            model_dir = Path(model_path_raw)
            if not model_dir.is_dir():
                errors.append(f"Model directory not found: {model_dir}")
            elif not (model_dir / "config.json").is_file():
                errors.append(f"Model directory missing config.json: {model_dir}")
        for split in ("data.train_files", "data.val_files"):
            value = _get_nested(config, split)
            entries = value if isinstance(value, list) else ([value] if value is not None else [])
            for item in entries:
                if not Path(str(item)).is_file():
                    errors.append(f"Dataset parquet missing ({split}): {item}")

    # 9. Optional VeRL 0.10.0 native schema check.
    verl_checked = False
    if check_verl_schema:
        verl_checked = True
        errors.extend(validate_verl_schema(config))

    return {
        "ok": len(errors) == 0,
        "arm": arm,
        "model_engine": model_engine,
        "checked_paths": check_paths,
        "checked_verl_schema": verl_checked,
        "errors": errors,
        "warnings": warnings,
    }


def main(argv: list[str] | None = None) -> int:
    """Standalone CLI entrypoint mirroring ``python3 -m entry.rl.main validate``."""
    from entry.rl.main import add_common_args, run_validate

    parser = argparse.ArgumentParser(description="Validate a composed RL recipe without Ray or GPU.")
    add_common_args(parser)
    parser.add_argument("--check-paths", action="store_true", help="Require model and dataset files to exist on disk.")
    parser.add_argument(
        "--check-verl-schema",
        action="store_true",
        help="Merge onto VeRL 0.10.0 ppo_trainer and run verl.utils.config.validate_config.",
    )
    parser.add_argument(
        "--diff-against",
        choices=KNOWN_ARMS,
        default=None,
        help="Also verify single-variable arm isolation against another arm on the same recipe.",
    )
    args = parser.parse_args(argv)
    return run_validate(args)


if __name__ == "__main__":
    sys.exit(main())
