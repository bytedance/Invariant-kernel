# Copyright (c) 2026 ByteDance Ltd. and/or its affiliates
# SPDX-License-Identifier: MIT

"""Pre-launch contract, path, and single-variable arm isolation validator for ``configs/rl/``.

Runs purely on CPU with zero GPU or Ray startup. When ``verl`` and ``omegaconf`` are
installed, optionally validates the composed config against VeRL 0.9.1's native
``ppo_trainer`` schema and ``verl.utils.config.validate_config``.
"""

from __future__ import annotations

import argparse
import ast
import functools
from pathlib import Path
import sys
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

# Deprecated VeRL V0 top-level sections rejected in V1 recipes.
DEPRECATED_TOP_LEVEL_SECTIONS: tuple[str, ...] = (
    "custom_reward_function",
    "reward_model",
    "sandbox_fusion",
)

# Retired non-I/O repository-owned environment knobs (docs/implementation/knobs.md) that must never enter configs/rl/.
RETIRED_NON_IO_ENV_PREFIXES: tuple[str, ...] = (
    "BATCH_INVARIANT_",
    "INVARIANT_RL_",
    "GEMMA4_PHASE_",
    "QWEN35_PHASE_",
)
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
        }
        allowed_fp8_prefixes = (
            "actor_rollout_ref.rollout.engine_kwargs.vllm.additional_config.qwen35_fp8_",
            "actor_rollout_ref.rollout.engine_kwargs.vllm.additional_config.qwen38_fp8_",
            "actor_rollout_ref.rollout.engine_kwargs.vllm.additional_config.qwen4_fp8_",
            "actor_rollout_ref.rollout.engine_kwargs.vllm.additional_config.glm5_fp8_",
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
    return any(var_name.startswith(prefix) for prefix in RETIRED_NON_IO_ENV_PREFIXES)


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
    """Optionally validate ``config`` against installed VeRL 0.9.1 ``validate_config``."""
    try:
        import hydra  # noqa: F401
        from omegaconf import OmegaConf
        import verl
        from verl.trainer.ppo.utils import need_critic, need_reference_policy
        from verl.utils.config import validate_config as verl_validate_config
    except ImportError:
        return ["VeRL 0.9.1 / OmegaConf / Hydra not installed in this Python interpreter"]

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
                f"Retired non-I/O env var (docs/implementation/knobs.md) present in ray runtime_env: {key}"
            )

    model_engine = _get_nested(config, "model_engine")
    actor_strategy = _get_nested(config, "actor_rollout_ref.actor.strategy")
    ref_strategy = _get_nested(config, "actor_rollout_ref.ref.strategy")
    external_lib = _get_nested(config, "actor_rollout_ref.model.external_lib")
    vllm_inv = str(env_vars.get("VLLM_BATCH_INVARIANT", "0"))
    vllm_plugins = str(env_vars.get("VLLM_PLUGINS", ""))

    model_path_str = str(_get_nested(config, "actor_rollout_ref.model.path") or "").lower()
    ext_lib_str = str(external_lib or "").lower()
    offload_params = _get_nested(
        config, "actor_rollout_ref.rollout.engine_kwargs.vllm.cpu_offload_params"
    )
    is_qwen4_family = (
        any(
            tok in model_path_str
            for tok in ("qwen3.8", "qwen3_8", "qwen38", "qwen4_exp", "qwen4-35b", "qwen4_35b", "qwen4_moe")
        )
        or any(tok in ext_lib_str for tok in ("qwen3_8", "qwen4_35b"))
        or "invariant_kernel_qwen38" in vllm_plugins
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
        if "invariant_kernel" in vllm_plugins:
            errors.append(f"{arm} must not enable invariant_kernel vLLM plugins (got {vllm_plugins!r})")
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
        if not str(external_lib or "").startswith("invariant_kernel.integrations.veomni.") or (
            external_lib == "invariant_kernel.integrations.veomni.verl_default"
        ):
            errors.append(
                f"{arm} requires a model-specific invariant external_lib under "
                f"'invariant_kernel.integrations.veomni.*' (got {external_lib!r})"
            )
        if _get_nested(config, "actor_rollout_ref.model.use_fused_kernels") is not False:
            errors.append(f"{arm} requires actor_rollout_ref.model.use_fused_kernels=false")
        if _get_nested(config, "actor_rollout_ref.actor.use_fused_kernels") is not False:
            errors.append(f"{arm} requires actor_rollout_ref.actor.use_fused_kernels=false")
        if vllm_inv != "1":
            errors.append(f"{arm} requires VLLM_BATCH_INVARIANT='1' (got {vllm_inv!r})")
        if "invariant_kernel" not in vllm_plugins:
            errors.append(f"{arm} requires invariant_kernel in VLLM_PLUGINS (got {vllm_plugins!r})")
        if arm == "invariant_veomni_fp8":
            ext_str = str(external_lib or "")
            fp8_specs = {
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
            }
            spec = fp8_specs.get(ext_str)
            if spec is None:
                errors.append(
                    "invariant_veomni_fp8 requires model-specific FP8 external_lib "
                    f"({', '.join(sorted(fp8_specs))}; got {external_lib!r})"
                )
            else:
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
        if not str(external_lib or "").startswith("invariant_kernel.integrations.verl."):
            errors.append(
                f"invariant_hf requires invariant_kernel.integrations.verl.* external_lib (got {external_lib!r})"
            )
        if _get_nested(config, "actor_rollout_ref.model.use_remove_padding") is not False:
            errors.append("invariant_hf requires actor_rollout_ref.model.use_remove_padding=false")
        if _get_nested(config, "actor_rollout_ref.model.use_fused_kernels") is not False:
            errors.append("invariant_hf requires actor_rollout_ref.model.use_fused_kernels=false")
        if vllm_inv != "1":
            errors.append(f"invariant_hf requires VLLM_BATCH_INVARIANT='1' (got {vllm_inv!r})")
        if "invariant_kernel" not in vllm_plugins:
            errors.append(f"invariant_hf requires invariant_kernel in VLLM_PLUGINS (got {vllm_plugins!r})")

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

    # 9. Optional VeRL 0.9.1 native schema check.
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
        help="Merge onto VeRL 0.9.1 ppo_trainer and run verl.utils.config.validate_config.",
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
