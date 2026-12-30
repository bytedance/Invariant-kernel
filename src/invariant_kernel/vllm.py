# Copyright (c) 2026 ByteDance Ltd. and/or its affiliates
# SPDX-License-Identifier: MIT

"""Drop-in vLLM serving and offline ``vllm.LLM`` helpers for Invariant Kernel.

Eliminates multi-flag ``VLLM_PLUGINS`` / ``--compilation-config`` boilerplate
while preserving every fail-closed 0-ULP rollout contract (``VLLM_COMPILE
mode=3``, ``FULL_AND_PIECEWISE`` CUDA Graphs, C=64 aligned hybrid prefix cache,
PLE CPU offload, and architecture runtime bridges) across all seven supported
model families:

- ``qwen35``       (``Qwen/Qwen3.5-35B-A3B``)
- ``gemma4``       (``google/gemma-4-26B-A4B-it``)
- ``qwen38``       (``Qwen/Qwen3.8-Flash-Next``)
- ``qwen4_35b``    (``Qwen/Qwen4-35B-A3B``)
- ``glm5``         (``zai-org/GLM-5.3-BF16``)
- ``inkling2``     (``thinkingmachines/Inkling-2-Small-MXFP8``)
- ``deepseek_v41`` (``deepseek-ai/DeepSeek-V4.1-Flash-1214``)

Importing this module is pure-Python and zero-CUDA/zero-Torch; ``vllm`` is
imported only inside :func:`create_vllm_llm` (after environment variables and
runtime bridges are configured).
"""

from __future__ import annotations

import argparse
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
import json
import os
from pathlib import Path
import shlex
import shutil
import sys
from typing import Any

VALID_MODEL_PROFILES: tuple[str, ...] = (
    "qwen35",
    "gemma4",
    "qwen38",
    "qwen4_35b",
    "glm5",
    "inkling2",
    "deepseek_v41",
)

_PROFILE_FULL_LAYERS: dict[str, int] = {
    "qwen35": 40,
    "gemma4": 30,
    "qwen38": 48,
    "qwen4_35b": 40,
    "glm5": 78,
    "inkling2": 48,
    "deepseek_v41": 40,
}

_PROFILE_DEFAULT_TP: dict[str, int] = {
    "qwen35": 1,
    "gemma4": 1,
    "qwen38": 4,
    "qwen4_35b": 1,
    "glm5": 8,
    "inkling2": 8,
    "deepseek_v41": 8,
}

_FP8_CONFIG_KEY: dict[str, str] = {
    "qwen35": "qwen35_fp8_w8a8",
    "qwen38": "qwen38_fp8_w8a8",
    "qwen4_35b": "qwen4_fp8_w8a8",
    "glm5": "glm5_fp8_w8a8",
    "inkling2": "inkling2_fp8_w8a8",
    "deepseek_v41": "deepseek_v41_fp8_w8a8",
}

_QWEN4_VLLM_PLUGINS: str = (
    "invariant_kernel_qwen38,"
    "invariant_kernel_qwen38_gdn,"
    "invariant_kernel_qwen38_qsa,"
    "invariant_kernel_qwen38_moe"
)

_TOKENIZER_SENTINELS: tuple[str, ...] = (
    "tokenizer.json",
    "tokenizer_config.json",
    "tokenizer.model",
    "tiktoken.model",
    "vocab.json",
)


@dataclass(frozen=True)
class _LocalCheckpointInfo:
    is_local_dir: bool
    config_dict: Mapping[str, Any] | None
    num_hidden_layers: int | None
    has_tokenizer: bool

    def is_shallow_for(self, profile: str) -> bool:
        full_layers = _PROFILE_FULL_LAYERS.get(profile)
        return (
            self.is_local_dir
            and self.num_hidden_layers is not None
            and full_layers is not None
            and self.num_hidden_layers < full_layers
        )


def _cfg_field(obj: Any, key: str, default: Any = None) -> Any:
    if isinstance(obj, Mapping):
        return obj.get(key, default)
    return getattr(obj, key, default)


def _extract_text_cfg(cfg: Any) -> Any:
    text_cfg = _cfg_field(cfg, "text_config")
    return text_cfg if text_cfg is not None else cfg


def _profile_from_config_obj(cfg: Any) -> str | None:
    """Infer canonical model profile from an HF config object or ``config.json`` dict."""
    if cfg is None:
        return None
    text_cfg = _extract_text_cfg(cfg)
    raw_archs = _cfg_field(cfg, "architectures") or _cfg_field(text_cfg, "architectures") or ()
    archs = tuple(str(a) for a in raw_archs) if isinstance(raw_archs, (list, tuple, set)) else ()

    orig_model_type = str(
        _cfg_field(cfg, "_qwen4_original_model_type")
        or _cfg_field(text_cfg, "_qwen4_original_model_type")
        or ""
    ).lower()
    model_type = str(_cfg_field(cfg, "model_type") or "").lower()
    text_model_type = str(_cfg_field(text_cfg, "model_type") or "").lower()
    types = {t for t in (orig_model_type, model_type, text_model_type) if t}

    if "deepseek_v41" in types or "deepseek_v41_text" in types or any("DeepseekV41" in a or "DeepSeekV41" in a for a in archs):
        return "deepseek_v41"
    if types & {"inkling2", "inkling2_text"} or any("Inkling2" in a for a in archs):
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
        hidden_size = _cfg_field(text_cfg, "hidden_size")
        num_experts = _cfg_field(text_cfg, "num_experts")
        if hidden_size == 2048 or num_experts == 256:
            return "qwen4_35b"
        if hidden_size == 2560 or num_experts == 512:
            return "qwen38"
        return "qwen38"
    return None


def _inspect_local_checkpoint(model: Any) -> _LocalCheckpointInfo:
    if not isinstance(model, (str, os.PathLike)):
        cfg = getattr(model, "config", model) if not isinstance(model, Mapping) else model
        text_cfg = _extract_text_cfg(cfg)
        raw_layers = _cfg_field(text_cfg, "num_hidden_layers")
        num_layers = int(raw_layers) if isinstance(raw_layers, int) and not isinstance(raw_layers, bool) else None
        return _LocalCheckpointInfo(
            is_local_dir=False,
            config_dict=cfg if isinstance(cfg, Mapping) else None,
            num_hidden_layers=num_layers,
            has_tokenizer=True,
        )

    raw_str = os.fspath(model).strip()
    if not raw_str:
        return _LocalCheckpointInfo(False, None, None, False)

    path = Path(raw_str)
    cfg_path: Path | None = None
    is_dir = False
    try:
        if path.is_dir():
            is_dir = True
            candidate = path / "config.json"
            if candidate.is_file():
                cfg_path = candidate
        elif path.is_file() and path.name == "config.json":
            cfg_path = path
            path = path.parent
            is_dir = True
    except OSError:
        return _LocalCheckpointInfo(False, None, None, False)

    cfg_dict: Mapping[str, Any] | None = None
    num_layers: int | None = None
    if cfg_path is not None:
        try:
            loaded = json.loads(cfg_path.read_text(encoding="utf-8"))
        except (OSError, ValueError) as exc:
            raise ValueError(f"Failed to parse checkpoint config JSON at {cfg_path}: {exc}") from exc
        if isinstance(loaded, Mapping):
            cfg_dict = loaded
            text_cfg = _extract_text_cfg(cfg_dict)
            raw_layers = _cfg_field(text_cfg, "num_hidden_layers")
            if isinstance(raw_layers, int) and not isinstance(raw_layers, bool):
                num_layers = int(raw_layers)

    has_tok = is_dir and any((path / name).is_file() for name in _TOKENIZER_SENTINELS)
    return _LocalCheckpointInfo(
        is_local_dir=is_dir,
        config_dict=cfg_dict,
        num_hidden_layers=num_layers,
        has_tokenizer=has_tok,
    )


def _profile_from_model_name(raw_name: str) -> str | None:
    lowered = raw_name.strip().lower()
    if not lowered:
        return None
    if lowered in VALID_MODEL_PROFILES:
        return lowered
    if any(tok in lowered for tok in ("deepseek_v41", "deepseek-v4.1", "deepseek-v41", "dsv41")):
        return "deepseek_v41"
    if any(tok in lowered for tok in ("inkling2", "inkling-2", "inkling_2")):
        return "inkling2"
    if any(tok in lowered for tok in ("glm5", "glm-5", "glm_5", "glm_moe_dsa")):
        return "glm5"
    if any(tok in lowered for tok in ("gemma4", "gemma-4", "gemma_4")):
        return "gemma4"
    if any(tok in lowered for tok in ("qwen38", "qwen3.8", "qwen3_8", "qwen4_exp", "qwen4-exp")):
        return "qwen38"
    if any(tok in lowered for tok in ("qwen4_35b", "qwen4-35b", "qwen4_moe", "qwen4-moe", "qwen4")):
        return "qwen4_35b"
    if any(tok in lowered for tok in ("qwen35", "qwen3.5", "qwen3_5")):
        return "qwen35"
    return None


def resolve_model_profile(
    model: str | os.PathLike[str] | Any,
    profile: str = "auto",
) -> str:
    """Resolve the canonical Invariant Kernel model profile for ``model``.

    When ``model`` points to a local checkpoint directory (or ``config.json``),
    inspects ``config.json`` (``model_type`` / ``architectures`` / geometry)
    first so arbitrarily named output or checkpoint directories resolve by
    checkpoint identity rather than directory name. Falls back to matching
    known Hugging Face repository IDs, and fails closed with :class:`ValueError`
    on unrecognized models.

    Args:
        model: Hugging Face repo ID, local checkpoint path, ``config.json``
            mapping, ``PretrainedConfig``, or ``torch.nn.Module``.
        profile: Explicit profile override (``"auto"`` or one of
            ``("qwen35", "gemma4", "qwen38", "qwen4_35b", "glm5", "inkling2", "deepseek_v41")``).

    Returns:
        Canonical profile string in :data:`VALID_MODEL_PROFILES`.
    """
    if not isinstance(profile, str):
        raise TypeError(f"profile must be a str, got {type(profile).__name__}")
    normalized_profile = profile.strip().lower()
    if normalized_profile != "auto":
        if normalized_profile not in VALID_MODEL_PROFILES:
            raise ValueError(
                f"Unsupported model profile {profile!r}; expected 'auto' or one of {VALID_MODEL_PROFILES}"
            )
        return normalized_profile

    if model is None:
        raise ValueError(
            f"Cannot auto-detect model profile from model=None; pass profile in {VALID_MODEL_PROFILES}"
        )

    if not isinstance(model, (str, os.PathLike)):
        cfg_obj = getattr(model, "config", model)
        from_obj = _profile_from_config_obj(cfg_obj)
        if from_obj is not None:
            return from_obj
        name_or_path = _cfg_field(cfg_obj, "_name_or_path")
        if isinstance(name_or_path, str):
            from_name = _profile_from_model_name(name_or_path)
            if from_name is not None:
                return from_name
        cls_name = type(model).__name__
        from_cls = _profile_from_model_name(cls_name)
        if from_cls is not None:
            return from_cls
        raise ValueError(
            f"Could not infer Invariant Kernel model profile from object {type(model).__name__!r}; "
            f"supported profiles: {VALID_MODEL_PROFILES}"
        )

    raw_str = os.fspath(model).strip()
    if not raw_str:
        raise ValueError(
            f"model path/ID must be a non-empty string; supported profiles: {VALID_MODEL_PROFILES}"
        )

    info = _inspect_local_checkpoint(raw_str)
    if info.config_dict is not None:
        from_cfg = _profile_from_config_obj(info.config_dict)
        if from_cfg is not None:
            return from_cfg
        raise ValueError(
            f"Local checkpoint config at {raw_str!r} has unsupported model_type="
            f"{info.config_dict.get('model_type')!r} / architectures={info.config_dict.get('architectures')!r}; "
            f"supported profiles: {VALID_MODEL_PROFILES}"
        )

    from_str = _profile_from_model_name(raw_str)
    if from_str is not None:
        return from_str

    raise ValueError(
        f"Could not infer Invariant Kernel model profile from {raw_str!r}. "
        f"Pass an official repo ID, a local directory containing config.json, or explicit "
        f"profile=... from {VALID_MODEL_PROFILES}."
    )


def vllm_runtime_env(
    model: str | os.PathLike[str] | Any,
    *,
    profile: str = "auto",
) -> dict[str, str]:
    """Return the exact vLLM runtime environment variables required for ``model``.

    Isolates ``VLLM_PLUGINS`` per model family so Qwen3.8/Qwen4-35B and
    Qwen3.5/Gemma-4/GLM-5.3 plugin hooks never collide in the same worker.
    """
    resolved = resolve_model_profile(model, profile=profile)
    if resolved in ("qwen38", "qwen4_35b"):
        return {
            "USE_HUB_KERNELS": "NO",
            "VLLM_BATCH_INVARIANT": "1",
            "VLLM_USE_BREAKABLE_CUDAGRAPH": "0",
            "VLLM_PLUGINS": _QWEN4_VLLM_PLUGINS,
        }
    return {
        "USE_HUB_KERNELS": "NO",
        "VLLM_BATCH_INVARIANT": "1",
        "VLLM_USE_BREAKABLE_CUDAGRAPH": "0",
        "VLLM_PLUGINS": "invariant_kernel",
    }


def _compilation_config_for_profile(
    profile: str,
    requested: Mapping[str, Any] | None,
    *,
    cudagraph_mode: str,
) -> dict[str, Any]:
    from invariant_kernel.integrations.vllm.compilation import (
        deepseek_v41_invariant_compilation_config,
        gemma4_invariant_compilation_config,
        glm5_invariant_compilation_config,
        inkling2_invariant_compilation_config,
        qwen35_invariant_compilation_config,
        qwen38_invariant_compilation_config,
        qwen4_35b_invariant_compilation_config,
    )

    builders = {
        "qwen35": qwen35_invariant_compilation_config,
        "gemma4": gemma4_invariant_compilation_config,
        "qwen38": qwen38_invariant_compilation_config,
        "qwen4_35b": qwen4_35b_invariant_compilation_config,
        "glm5": glm5_invariant_compilation_config,
        "inkling2": inkling2_invariant_compilation_config,
        "deepseek_v41": deepseek_v41_invariant_compilation_config,
    }
    return builders[profile](requested, cudagraph_mode=cudagraph_mode)


def _apply_vllm_runtime_env_and_bridges(
    profile: str,
    required_env: Mapping[str, str],
) -> None:
    plugins_mod = sys.modules.get("vllm.plugins")
    plugins_loaded = bool(getattr(plugins_mod, "plugins_loaded", False))
    if plugins_loaded:
        mismatches: list[str] = []
        for key, expected in required_env.items():
            actual = os.environ.get(key)
            if key == "VLLM_PLUGINS" and actual is not None:
                actual_set = {p.strip() for p in actual.split(",") if p.strip()}
                expected_set = {p.strip() for p in expected.split(",") if p.strip()}
                if actual_set != expected_set:
                    mismatches.append(f"{key}={actual!r} (required {expected!r})")
            elif actual != expected:
                mismatches.append(f"{key}={actual!r} (required {expected!r})")
        if mismatches:
            raise RuntimeError(
                f"vLLM general plugins were already loaded in this process with incompatible "
                f"environment settings for profile {profile!r}: {', '.join(mismatches)}. "
                f"Call create_vllm_llm(...) or vllm_engine_kwargs(...) before instantiating "
                f"vllm.LLM, or run in a fresh process."
            )

    vllm_envs_mod = sys.modules.get("vllm.envs")
    for key, value in required_env.items():
        os.environ[key] = value
        if vllm_envs_mod is not None and not plugins_loaded:
            vllm_envs_mod.__dict__.pop(key, None)

    if profile == "qwen4_35b":
        from invariant_kernel.integrations.vllm.qwen3_8.qwen4_moe_bridge import (
            install_vllm_qwen4_moe_bridge,
        )

        install_vllm_qwen4_moe_bridge()


def resolve_default_tp_size(profile: str, *, strict: bool = True) -> int:
    """Resolve symmetric default TP degree across vLLM rollout, Transformers, and VeOmni.

    Shallow local ``--tiny-random`` checkpoints (``not strict``) default to ``TP=1``
    so 1-GPU verification matches rollout and trainer reduction trees identically;
    full checkpoints (``strict=True``) use each profile's production TP degree
    (``1`` for ``qwen35``/``gemma4``/``qwen4_35b``, ``4`` for ``qwen38``, ``8`` for ``glm5``/``inkling2``/``deepseek_v41``).
    """
    if profile not in _PROFILE_DEFAULT_TP:
        raise ValueError(
            f"Unsupported model profile {profile!r}; expected one of {VALID_MODEL_PROFILES}"
        )
    if not strict:
        return 1
    return _PROFILE_DEFAULT_TP[profile]


def _validate_fp8_support(profile: str, fp8_w8a8: bool) -> None:
    if not isinstance(fp8_w8a8, bool):
        raise TypeError(f"fp8_w8a8 must be a bool, got {type(fp8_w8a8).__name__}")
    if fp8_w8a8 and profile not in _FP8_CONFIG_KEY:
        raise ValueError(
            f"Profile {profile!r} is qualified for BF16 only (fp8_w8a8=False); "
            f"FP8 W8A8 is supported on {tuple(_FP8_CONFIG_KEY)}."
        )


def _required_kernel_config(profile: str) -> dict[str, Any]:
    if profile in ("qwen38", "qwen4_35b"):
        return {"moe_backend": "triton"}
    if profile in ("glm5", "inkling2", "deepseek_v41"):
        return {"enable_flashinfer_autotune": False}
    return {}


def _required_additional_config(profile: str, *, fp8_w8a8: bool) -> dict[str, Any]:
    if fp8_w8a8:
        return {_FP8_CONFIG_KEY[profile]: True}
    return {}


def _values_match_exact(expected: Any, actual: Any) -> bool:
    if isinstance(expected, bool) or isinstance(actual, bool):
        return type(expected) is type(actual) and actual is expected
    return bool(actual == expected)


def _merge_invariant_config_dicts(
    config_name: str,
    *,
    profile: str,
    required: Mapping[str, Any],
    user_configs: Sequence[Any],
    check_foreign_fp8_keys: bool = False,
) -> dict[str, Any]:
    merged: dict[str, Any] = dict(required)
    allowed_fp8_key = _FP8_CONFIG_KEY.get(profile)
    foreign_fp8_keys = set(_FP8_CONFIG_KEY.values()) - (
        {allowed_fp8_key} if allowed_fp8_key is not None else set()
    )

    for item in user_configs:
        if item is None:
            continue
        if not isinstance(item, Mapping):
            raise ValueError(
                f"{config_name} override must be a JSON object / mapping (dict), "
                f"got {type(item).__name__}."
            )
        for key, val in item.items():
            if not isinstance(key, str):
                raise ValueError(
                    f"{config_name} keys must be strings, got {key!r} ({type(key).__name__})."
                )
            if key in required and not _values_match_exact(required[key], val):
                raise ValueError(
                    f"Conflicting {config_name}[{key!r}]={val!r} for profile {profile!r}; "
                    f"invariant rollout requires {key}={required[key]!r}."
                )
            if (
                check_foreign_fp8_keys
                and (
                    key in foreign_fp8_keys
                    or (allowed_fp8_key is None and key.endswith("_fp8_w8a8"))
                )
                and bool(val)
            ):
                raise ValueError(
                    f"Unsupported FP8 key {config_name}[{key!r}]={val!r} for profile {profile!r}."
                )
            merged[key] = required[key] if key in required else val
    return merged


def _merge_profile_configs(
    profile: str,
    *,
    fp8_w8a8: bool,
    kernel_configs: Sequence[Any] = (),
    additional_configs: Sequence[Any] = (),
) -> tuple[dict[str, Any], dict[str, Any]]:
    _validate_fp8_support(profile, fp8_w8a8)
    merged_kernel = _merge_invariant_config_dicts(
        "kernel_config",
        profile=profile,
        required=_required_kernel_config(profile),
        user_configs=kernel_configs,
    )
    merged_additional = _merge_invariant_config_dicts(
        "additional_config",
        profile=profile,
        required=_required_additional_config(profile, fp8_w8a8=fp8_w8a8),
        user_configs=additional_configs,
        check_foreign_fp8_keys=True,
    )
    return merged_kernel, merged_additional


def vllm_engine_kwargs(
    model: str | os.PathLike[str] | Any,
    *,
    profile: str = "auto",
    fp8_w8a8: bool = False,
    tensor_parallel_size: int | None = None,
    cudagraph_mode: str = "FULL_AND_PIECEWISE",
    configure_env: bool = True,
    on_unsupported: str | None = None,
    **overrides: Any,
) -> dict[str, Any]:
    """Build ready-to-splat ``vllm.LLM(**kwargs)`` arguments for 0-ULP batch-invariant serving.

    Configures ``VLLM_BATCH_INVARIANT=1``, model-scoped ``VLLM_PLUGINS`` (and
    the ``Qwen4MoeForConditionalGeneration`` runtime bridge for ``qwen4_35b``)
    when ``configure_env=True``, validates ``VLLM_COMPILE (mode=3)`` +
    ``FULL_AND_PIECEWISE`` CUDA Graph compilation settings fail-closed, and
    returns the complete keyword dictionary for ``vllm.LLM``.

    Example:
        >>> from invariant_kernel.vllm import vllm_engine_kwargs
        >>> from vllm import LLM
        >>> llm = LLM(**vllm_engine_kwargs("Qwen/Qwen3.5-35B-A3B"))
    """
    if not isinstance(model, (str, os.PathLike)):
        raise TypeError(
            f"vllm_engine_kwargs requires model to be a str or PathLike, got {type(model).__name__}"
        )
    model_str = os.fspath(model).strip()
    resolved = resolve_model_profile(model_str, profile=profile)
    from invariant_kernel.support import enforce_model_support

    support_report = enforce_model_support(
        model_str, profile=resolved, on_unsupported=on_unsupported
    )
    if support_report is not None and not support_report.supported:
        fallback_overrides = dict(overrides)
        ckpt_info = _inspect_local_checkpoint(model_str)
        is_shallow_local = ckpt_info.is_shallow_for(resolved)
        tp_fallback = (
            int(tensor_parallel_size)
            if tensor_parallel_size is not None
            else int(
                fallback_overrides.pop(
                    "tensor_parallel_size",
                    resolve_default_tp_size(resolved, strict=not is_shallow_local),
                )
            )
        )
        fallback_kwargs: dict[str, Any] = {
            "model": model_str,
            "dtype": "bfloat16",
            "tensor_parallel_size": tp_fallback,
        }
        fallback_kwargs.update(fallback_overrides)
        return fallback_kwargs
    _validate_fp8_support(resolved, fp8_w8a8)

    caller_overrides = dict(overrides)
    if "enforce_eager" in caller_overrides:
        raw_eager = caller_overrides["enforce_eager"]
        if not isinstance(raw_eager, bool) or bool(raw_eager):
            raise ValueError(
                f"{resolved} invariant rollout requires VLLM_COMPILE (mode=3) with CUDA Graphs "
                f"and requires enforce_eager=False (rejecting enforce_eager={raw_eager!r})."
            )

    user_kernel_cfg = caller_overrides.pop("kernel_config", None)
    user_additional = caller_overrides.pop("additional_config", None)
    merged_kernel_cfg, additional_config = _merge_profile_configs(
        resolved,
        fp8_w8a8=fp8_w8a8,
        kernel_configs=(user_kernel_cfg,),
        additional_configs=(user_additional,),
    )

    if "tensor_parallel_size" in caller_overrides:
        override_tp = int(caller_overrides.pop("tensor_parallel_size"))
        if tensor_parallel_size is not None and int(tensor_parallel_size) != override_tp:
            raise ValueError(
                f"Conflicting tensor_parallel_size={tensor_parallel_size} and override={override_tp}"
            )
        tensor_parallel_size = override_tp

    ckpt_info = _inspect_local_checkpoint(model_str)
    is_shallow_local = ckpt_info.is_shallow_for(resolved)
    if tensor_parallel_size is not None:
        if isinstance(tensor_parallel_size, bool) or int(tensor_parallel_size) < 1:
            raise ValueError(f"tensor_parallel_size must be >= 1, got {tensor_parallel_size!r}")
        tp_size = int(tensor_parallel_size)
    else:
        tp_size = resolve_default_tp_size(resolved, strict=not is_shallow_local)

    if configure_env:
        required_env = vllm_runtime_env(model_str, profile=resolved)
        _apply_vllm_runtime_env_and_bridges(resolved, required_env)

    requested_comp = caller_overrides.pop("compilation_config", None)
    if requested_comp is not None and not isinstance(requested_comp, Mapping):
        raise TypeError(
            f"compilation_config override must be a mapping, got {type(requested_comp).__name__}"
        )
    comp_cg_override = (
        requested_comp.get("cudagraph_mode")
        if requested_comp is not None and "cudagraph_mode" in requested_comp
        else None
    )
    if (
        comp_cg_override is not None
        and cudagraph_mode != "FULL_AND_PIECEWISE"
        and str(comp_cg_override) != str(cudagraph_mode)
    ):
        raise ValueError(
            f"Conflicting cudagraph_mode={cudagraph_mode!r} and "
            f"compilation_config['cudagraph_mode']={comp_cg_override!r}"
        )
    effective_cg_mode = str(
        comp_cg_override
        if comp_cg_override is not None and cudagraph_mode == "FULL_AND_PIECEWISE"
        else cudagraph_mode
    )
    comp_input = dict(requested_comp or {})
    comp_input.pop("cudagraph_mode", None)
    compilation_config = _compilation_config_for_profile(
        resolved,
        comp_input,
        cudagraph_mode=effective_cg_mode,
    )

    kwargs: dict[str, Any] = {
        "model": model_str,
        "dtype": "bfloat16",
        "tensor_parallel_size": tp_size,
    }

    if resolved == "qwen35":
        enable_prefix = caller_overrides.get("enable_prefix_caching", True)
        kwargs.update(
            {
                "block_size": 128,
                "mamba_ssm_cache_dtype": "float32",
            }
        )
        if enable_prefix is not False:
            kwargs["prefix_match_unit"] = 128
    elif resolved == "gemma4":
        if "enable_chunked_prefill" in caller_overrides:
            raw_chunked = caller_overrides["enable_chunked_prefill"]
            if not isinstance(raw_chunked, bool) or bool(raw_chunked):
                raise ValueError(
                    "Gemma 4 invariant rollout requires enable_chunked_prefill=False "
                    f"(got {raw_chunked!r})."
                )
        kwargs["enable_chunked_prefill"] = False
        max_model_len = int(caller_overrides.get("max_model_len", 8192))
        kwargs["max_model_len"] = max_model_len
        if "max_num_batched_tokens" not in caller_overrides:
            kwargs["max_num_batched_tokens"] = max(8192, max_model_len)
        elif int(caller_overrides["max_num_batched_tokens"]) < max_model_len:
            raise ValueError(
                f"Gemma 4 with enable_chunked_prefill=False requires max_num_batched_tokens "
                f"(got {caller_overrides['max_num_batched_tokens']}) >= max_model_len ({max_model_len})."
            )
    elif resolved in ("qwen38", "qwen4_35b"):
        kwargs["trust_remote_code"] = True
        if tp_size > 1:
            kwargs["enable_expert_parallel"] = True
        if not is_shallow_local:
            kwargs["cpu_offload_gb"] = 48 if resolved == "qwen4_35b" else 32
            kwargs["cpu_offload_params"] = ["ngram_embedding"]
    elif resolved == "glm5":
        if caller_overrides.get("kv_cache_dtype", "bfloat16") != "bfloat16":
            raise ValueError(
                f"GLM-5.3 invariant rollout requires kv_cache_dtype='bfloat16', "
                f"got {caller_overrides.get('kv_cache_dtype')!r}."
            )
        kwargs["trust_remote_code"] = True
        kwargs["kv_cache_dtype"] = "bfloat16"
        if tp_size > 1:
            kwargs["enable_expert_parallel"] = True
    elif resolved in ("inkling2", "deepseek_v41"):
        label = "Inkling-2" if resolved == "inkling2" else "DeepSeek-V4.1"
        if caller_overrides.get("kv_cache_dtype", "bfloat16") != "bfloat16":
            raise ValueError(
                f"{label} invariant rollout requires kv_cache_dtype='bfloat16', "
                f"got {caller_overrides.get('kv_cache_dtype')!r}."
            )
        kwargs["kv_cache_dtype"] = "bfloat16"
        if tp_size > 1:
            kwargs["enable_expert_parallel"] = True

    if ckpt_info.is_local_dir and not ckpt_info.has_tokenizer:
        kwargs.setdefault("skip_tokenizer_init", True)

    kwargs.update(caller_overrides)
    if resolved == "inkling2" and bool(kwargs.get("skip_tokenizer_init", False)):
        # Upstream vLLM 0.35 InklingRenderer eagerly requires a tokenizer in __init__
        # and fails when skip_tokenizer_init=True; tokenizer_mode="hf" selects HfRenderer.
        kwargs.setdefault("tokenizer_mode", "hf")
    if "enforce_eager" in kwargs and (
        not isinstance(kwargs["enforce_eager"], bool) or bool(kwargs["enforce_eager"])
    ):
        raise ValueError(
            f"{resolved} invariant rollout requires VLLM_COMPILE (mode=3) with CUDA Graphs "
            f"and requires enforce_eager=False (rejecting enforce_eager={kwargs['enforce_eager']!r})."
        )
    if kwargs.get("dtype") != "bfloat16":
        raise ValueError(
            f"{resolved} invariant rollout requires dtype='bfloat16', got {kwargs.get('dtype')!r}."
        )
    if merged_kernel_cfg:
        kwargs["kernel_config"] = merged_kernel_cfg
    if additional_config:
        kwargs["additional_config"] = additional_config
    kwargs["compilation_config"] = compilation_config
    if kwargs["compilation_config"].get("mode") != 3:
        raise ValueError(
            f"{resolved} invariant rollout requires VLLM_COMPILE (mode=3), "
            f"got compilation_config['mode']={kwargs['compilation_config'].get('mode')!r}."
        )
    return kwargs


def create_vllm_llm(
    model: str | os.PathLike[str] | Any,
    *,
    profile: str = "auto",
    fp8_w8a8: bool = False,
    on_unsupported: str | None = None,
    **kwargs: Any,
) -> Any:
    """Configure the invariant runtime environment and construct ``vllm.LLM`` in one call.

    Guarantees that ``VLLM_BATCH_INVARIANT=1``, ``VLLM_PLUGINS``, and any
    architecture runtime bridges are installed *before* ``vllm`` initializes
    its plugin registry.
    """
    engine_kwargs = vllm_engine_kwargs(
        model,
        profile=profile,
        fp8_w8a8=fp8_w8a8,
        configure_env=True,
        on_unsupported=on_unsupported,
        **kwargs,
    )
    from vllm import LLM

    return LLM(**engine_kwargs)


def _argv_has_flag(argv: Sequence[str], *flag_names: str) -> bool:
    for token in argv:
        if token in flag_names:
            return True
        for flag in flag_names:
            if flag.startswith("-") and token.startswith(f"{flag}="):
                return True
    return False


def _extract_argv_int(argv: Sequence[str], *flag_names: str) -> int | None:
    items = list(argv)
    for idx, token in enumerate(items):
        for flag in flag_names:
            if token == flag and idx + 1 < len(items):
                return int(items[idx + 1])
            if flag.startswith("-") and token.startswith(f"{flag}="):
                return int(token.split("=", 1)[1])
    return None


def _pop_argv_json_dicts(argv: list[str], flag: str) -> list[dict[str, Any]]:
    """Extract, validate, and strip all ``flag <json>`` / ``flag=<json>`` tokens from ``argv``."""
    remaining: list[str] = []
    parsed_dicts: list[dict[str, Any]] = []
    idx = 0
    while idx < len(argv):
        token = argv[idx]
        raw_json: str | None = None
        if token == flag:
            if idx + 1 >= len(argv):
                raise ValueError(f"{flag} requires a JSON object argument.")
            raw_json = argv[idx + 1]
            idx += 2
        elif flag.startswith("--") and token.startswith(f"{flag}="):
            raw_json = token.split("=", 1)[1]
            idx += 1
        else:
            remaining.append(token)
            idx += 1
            continue

        try:
            loaded = json.loads(raw_json)
        except json.JSONDecodeError as exc:
            raise ValueError(f"Invalid JSON for {flag}: {exc}") from exc
        if not isinstance(loaded, dict):
            raise ValueError(
                f"{flag} must decode to a JSON object (dict), got {type(loaded).__name__}."
            )
        parsed_dicts.append(loaded)

    argv[:] = remaining
    return parsed_dicts


def vllm_serve_args(
    model: str | os.PathLike[str] | Any,
    *,
    profile: str = "auto",
    fp8_w8a8: bool = False,
    tensor_parallel_size: int | None = None,
    cudagraph_mode: str = "FULL_AND_PIECEWISE",
    extra_argv: Sequence[str] = (),
    on_unsupported: str | None = None,
) -> tuple[dict[str, str], list[str]]:
    """Build ``(env_dict, argv_list)`` for ``vllm serve <model>`` with 0-ULP invariant defaults.

    Args:
        model: Hugging Face model ID or local checkpoint directory.
        profile: Explicit profile override or ``"auto"``.
        fp8_w8a8: Enable SM100 FP8 W8A8 rollout forward (BF16 KV cache).
        tensor_parallel_size: Optional explicit TP degree override.
        cudagraph_mode: Qualified CUDA Graph mode (default ``"FULL_AND_PIECEWISE"``).
        extra_argv: Extra ``vllm serve`` CLI flags forwarded verbatim (e.g.
            ``("--port", "8000", "--max-model-len", "16384")``).

    Returns:
        ``(runtime_env, cmd_argv)`` where ``cmd_argv`` begins with
        ``["vllm", "serve", str(model), ...]``.
    """
    if not isinstance(model, (str, os.PathLike)):
        raise TypeError(
            f"vllm_serve_args requires model to be a str or PathLike, got {type(model).__name__}"
        )
    extra = list(extra_argv)
    argv_tp = _extract_argv_int(extra, "--tensor-parallel-size", "-tp")
    if argv_tp is not None:
        if tensor_parallel_size is not None and int(tensor_parallel_size) != argv_tp:
            raise ValueError(
                f"Conflicting tensor_parallel_size={tensor_parallel_size} and CLI -tp={argv_tp}"
            )
        effective_tp = argv_tp
    else:
        effective_tp = tensor_parallel_size

    model_str = os.fspath(model).strip()
    resolved = resolve_model_profile(model_str, profile=profile)
    from invariant_kernel.support import enforce_model_support

    support_report = enforce_model_support(
        model_str, profile=resolved, on_unsupported=on_unsupported
    )
    if support_report is not None and not support_report.supported:
        # Native fallback path: preserve all caller CLI flags verbatim without invariant validation/mutating.
        ckpt_info = _inspect_local_checkpoint(model_str)
        is_shallow_local = ckpt_info.is_shallow_for(resolved)
        tp_val_fb = (
            int(effective_tp)
            if effective_tp is not None
            else int(resolve_default_tp_size(resolved, strict=not is_shallow_local))
        )
        fallback_cmd: list[str] = ["vllm", "serve", model_str]
        if not _argv_has_flag(extra, "--dtype"):
            fallback_cmd.extend(["--dtype", "bfloat16"])
        if (tp_val_fb > 1 or tensor_parallel_size is not None) and argv_tp is None:
            fallback_cmd.extend(["--tensor-parallel-size", str(tp_val_fb)])
        fallback_cmd.extend(extra)
        return {}, fallback_cmd

    if _argv_has_flag(extra, "--enforce-eager", "--enforce_eager"):
        raise ValueError(
            "Invariant rollout requires VLLM_COMPILE (mode=3) + CUDA Graphs and rejects --enforce-eager."
        )
    if _argv_has_flag(extra, "--compilation-config", "-cc", "-O") or any(
        tok.startswith("-O") and tok[2:].isdigit() for tok in extra
    ):
        raise ValueError(
            "vllm_serve_args owns --compilation-config to enforce the qualified mode=3 + CUDA Graph policy."
        )

    runtime_env = vllm_runtime_env(model_str, profile=resolved)

    cli_kernel_cfgs = _pop_argv_json_dicts(extra, "--kernel-config")
    cli_additional_cfgs = _pop_argv_json_dicts(extra, "--additional-config")
    merged_cli_kernel, merged_cli_additional = _merge_profile_configs(
        resolved,
        fp8_w8a8=fp8_w8a8,
        kernel_configs=cli_kernel_cfgs,
        additional_configs=cli_additional_cfgs,
    )

    probe_overrides: dict[str, Any] = {}
    if merged_cli_kernel:
        probe_overrides["kernel_config"] = merged_cli_kernel
    if merged_cli_additional:
        probe_overrides["additional_config"] = merged_cli_additional
    argv_max_len = _extract_argv_int(extra, "--max-model-len")
    if argv_max_len is not None:
        probe_overrides["max_model_len"] = argv_max_len
    argv_max_batched = _extract_argv_int(extra, "--max-num-batched-tokens")
    if argv_max_batched is not None:
        probe_overrides["max_num_batched_tokens"] = argv_max_batched
    if _argv_has_flag(extra, "--no-enable-prefix-caching"):
        probe_overrides["enable_prefix_caching"] = False
    if _argv_has_flag(extra, "--enable-chunked-prefill"):
        # Parse explicit --enable-chunked-prefill[=val] so Gemma 4 fail-closed policy rejects it.
        cp_val: Any = True
        for tok in extra:
            if tok == "--enable-chunked-prefill":
                cp_val = True
            elif tok.startswith("--enable-chunked-prefill="):
                raw_v = tok.split("=", 1)[1].strip().lower()
                cp_val = False if raw_v in ("false", "0") else (True if raw_v in ("true", "1") else tok.split("=", 1)[1])
        probe_overrides["enable_chunked_prefill"] = cp_val
    elif _argv_has_flag(extra, "--no-enable-chunked-prefill"):
        probe_overrides["enable_chunked_prefill"] = False

    engine_cfg = vllm_engine_kwargs(
        model_str,
        profile=resolved,
        fp8_w8a8=fp8_w8a8,
        tensor_parallel_size=effective_tp,
        cudagraph_mode=cudagraph_mode,
        configure_env=False,
        on_unsupported=on_unsupported,
        **probe_overrides,
    )
    if "compilation_config" not in engine_cfg:
        # Native fallback path: do not export invariant VLLM_PLUGINS or compilation_config.
        fallback_cmd: list[str] = ["vllm", "serve", model_str]
        if not _argv_has_flag(extra, "--dtype"):
            fallback_cmd.extend(["--dtype", str(engine_cfg["dtype"])])
        tp_val_fb = int(engine_cfg["tensor_parallel_size"])
        if (tp_val_fb > 1 or tensor_parallel_size is not None) and argv_tp is None:
            fallback_cmd.extend(["--tensor-parallel-size", str(tp_val_fb)])
        fallback_cmd.extend(extra)
        return {}, fallback_cmd

    cmd: list[str] = ["vllm", "serve", model_str]
    if engine_cfg.get("trust_remote_code") and not _argv_has_flag(extra, "--trust-remote-code"):
        cmd.append("--trust-remote-code")
    if not _argv_has_flag(extra, "--dtype"):
        cmd.extend(["--dtype", str(engine_cfg["dtype"])])
    if "kv_cache_dtype" in engine_cfg and not _argv_has_flag(extra, "--kv-cache-dtype"):
        cmd.extend(["--kv-cache-dtype", str(engine_cfg["kv_cache_dtype"])])

    tp_val = int(engine_cfg["tensor_parallel_size"])
    if (tp_val > 1 or tensor_parallel_size is not None) and argv_tp is None:
        cmd.extend(["--tensor-parallel-size", str(tp_val)])
    if engine_cfg.get("enable_expert_parallel") and not _argv_has_flag(
        extra, "--enable-expert-parallel"
    ):
        cmd.append("--enable-expert-parallel")

    if "block_size" in engine_cfg and not _argv_has_flag(extra, "--block-size"):
        cmd.extend(["--block-size", str(engine_cfg["block_size"])])
    if "prefix_match_unit" in engine_cfg and not _argv_has_flag(extra, "--prefix-match-unit"):
        cmd.extend(["--prefix-match-unit", str(engine_cfg["prefix_match_unit"])])
    if "mamba_cache_mode" in engine_cfg and not _argv_has_flag(extra, "--mamba-cache-mode"):
        cmd.extend(["--mamba-cache-mode", str(engine_cfg["mamba_cache_mode"])])
    if "mamba_ssm_cache_dtype" in engine_cfg and not _argv_has_flag(
        extra, "--mamba-ssm-cache-dtype"
    ):
        cmd.extend(["--mamba-ssm-cache-dtype", str(engine_cfg["mamba_ssm_cache_dtype"])])

    if engine_cfg.get("enable_chunked_prefill") is False and not _argv_has_flag(
        extra, "--no-enable-chunked-prefill", "--enable-chunked-prefill"
    ):
        cmd.append("--no-enable-chunked-prefill")
    if "max_model_len" in engine_cfg and argv_max_len is None:
        cmd.extend(["--max-model-len", str(engine_cfg["max_model_len"])])
    if "max_num_batched_tokens" in engine_cfg and argv_max_batched is None:
        cmd.extend(["--max-num-batched-tokens", str(engine_cfg["max_num_batched_tokens"])])

    if "cpu_offload_gb" in engine_cfg and not _argv_has_flag(extra, "--cpu-offload-gb"):
        cmd.extend(["--cpu-offload-gb", str(engine_cfg["cpu_offload_gb"])])
    if "cpu_offload_params" in engine_cfg and not _argv_has_flag(extra, "--cpu-offload-params"):
        for param_name in engine_cfg["cpu_offload_params"]:
            cmd.extend(["--cpu-offload-params", str(param_name)])

    if "kernel_config" in engine_cfg or cli_kernel_cfgs:
        cmd.extend(
            [
                "--kernel-config",
                json.dumps(engine_cfg.get("kernel_config", {}), separators=(",", ":")),
            ]
        )
    if "additional_config" in engine_cfg or cli_additional_cfgs:
        cmd.extend(
            [
                "--additional-config",
                json.dumps(engine_cfg.get("additional_config", {}), separators=(",", ":")),
            ]
        )

    cmd.extend(
        [
            "--compilation-config",
            json.dumps(engine_cfg["compilation_config"], separators=(",", ":")),
        ]
    )
    cmd.extend(extra)
    return runtime_env, cmd


_VERL_VEOMNI_EXT_MOD: dict[str, str] = {
    "qwen35": "invariant_kernel.integrations.veomni.verl_qwen3_5",
    "qwen38": "invariant_kernel.integrations.veomni.verl_qwen3_8",
    "qwen4_35b": "invariant_kernel.integrations.veomni.verl_qwen4_35b",
    "glm5": "invariant_kernel.integrations.veomni.verl_glm5",
    "inkling2": "invariant_kernel.integrations.veomni.verl_inkling2",
    "deepseek_v41": "invariant_kernel.integrations.veomni.verl_deepseek_v41",
}


def verl_hydra_overrides(
    model: str | os.PathLike[str] | Any,
    *,
    profile: str = "auto",
    fp8_w8a8: bool = False,
    on_unsupported: str | None = None,
) -> list[str]:
    """Return transparent VeRL 0.10.0 Hydra ``key=value`` overrides for 0-ULP on-policy RL.

    Designed for direct drop-in with existing ``verl.trainer.main_ppo`` scripts::

        python3 -m verl.trainer.main_ppo ... $(invariant-vllm verl-args qwen35)

    Args:
        model: Canonical profile shortname (``"qwen35"``, ``"gemma4"``, ``"qwen38"``,
            ``"qwen4_35b"``, ``"glm5"``, ``"inkling2"``, ``"deepseek_v41"``),
            Hugging Face model ID, or local checkpoint path.
        profile: Optional explicit profile override (default ``"auto"``).
        fp8_w8a8: Enable 0-ULP SM100 FP8 W8A8 rollout + training forward (BF16 KV cache;
            supported on ``qwen35``, ``qwen38``, ``qwen4_35b``, ``glm5``, ``inkling2``,
            ``deepseek_v41``).
        on_unsupported: Policy when running on an unsupported GPU architecture
            (``"strict"`` raises, ``"fallback"`` warns and returns ``[]`` so native
            non-0-ULP VeRL launches cleanly).

    Returns:
        Ordered list of Hydra override tokens ready to pass to ``verl.trainer.main_ppo``.
    """
    resolved = resolve_model_profile(model, profile=profile)
    from invariant_kernel.support import enforce_model_support

    support_report = enforce_model_support(
        model, profile=resolved, on_unsupported=on_unsupported
    )
    if support_report is not None and not support_report.supported:
        return []
    _validate_fp8_support(resolved, fp8_w8a8)

    if resolved == "gemma4":
        ext_mod = "invariant_kernel.integrations.verl.gemma4.verl"
        return [
            "model_engine=dp",
            f"actor_rollout_ref.model.external_lib={ext_mod}",
            "actor_rollout_ref.model.use_remove_padding=false",
            "actor_rollout_ref.model.use_fused_kernels=false",
            "actor_rollout_ref.model.use_liger=false",
            "++actor_rollout_ref.model.override_config.text_config.allow_global_per_layer_attribute_access=true",
            "actor_rollout_ref.actor.strategy=fsdp2",
            "actor_rollout_ref.actor.use_remove_padding=false",
            "actor_rollout_ref.actor.use_fused_kernels=false",
            "actor_rollout_ref.actor.use_torch_compile=false",
            "actor_rollout_ref.actor.fsdp_config.strategy=fsdp2",
            "actor_rollout_ref.actor.fsdp_config.use_torch_compile=false",
            "actor_rollout_ref.ref.strategy=fsdp2",
            "actor_rollout_ref.ref.use_torch_compile=false",
            "actor_rollout_ref.ref.fsdp_config.strategy=fsdp2",
            "actor_rollout_ref.ref.fsdp_config.use_torch_compile=false",
            "actor_rollout_ref.rollout.tensor_model_parallel_size=1",
            "actor_rollout_ref.rollout.expert_parallel_size=1",
            "actor_rollout_ref.rollout.enable_chunked_prefill=false",
            "actor_rollout_ref.rollout.enforce_eager=false",
            "actor_rollout_ref.rollout.top_p=1.0",
            "actor_rollout_ref.rollout.top_k=-1",
            "actor_rollout_ref.rollout.logprobs_mode=processed_logprobs",
            "actor_rollout_ref.rollout.calculate_log_probs=true",
            "++actor_rollout_ref.rollout.engine_kwargs.vllm.compilation_config.cudagraph_mode=FULL_AND_PIECEWISE",
            '++ray_kwargs.ray_init.runtime_env.env_vars.USE_HUB_KERNELS="NO"',
            '++ray_kwargs.ray_init.runtime_env.env_vars.VLLM_BATCH_INVARIANT="1"',
            '++ray_kwargs.ray_init.runtime_env.env_vars.VLLM_USE_BREAKABLE_CUDAGRAPH="0"',
            '++ray_kwargs.ray_init.runtime_env.env_vars.VLLM_PLUGINS="invariant_kernel"',
            f'++ray_kwargs.ray_init.runtime_env.env_vars.VERL_USE_EXTERNAL_MODULES="{ext_mod}"',
        ]

    ext_mod = _VERL_VEOMNI_EXT_MOD[resolved]
    if fp8_w8a8:
        ext_mod = f"{ext_mod}_fp8"

    vllm_plugins = _QWEN4_VLLM_PLUGINS if resolved in ("qwen38", "qwen4_35b") else "invariant_kernel"
    default_tp = _PROFILE_DEFAULT_TP[resolved]
    default_ep = default_tp if resolved in ("qwen38", "glm5", "inkling2", "deepseek_v41") else 1
    model_extras: list[str] = [
        f"actor_rollout_ref.rollout.tensor_model_parallel_size={default_tp}",
        f"actor_rollout_ref.rollout.expert_parallel_size={default_ep}",
    ]
    if resolved == "qwen35":
        model_extras.extend(
            [
                "++actor_rollout_ref.rollout.engine_kwargs.vllm.block_size=128",
                "++actor_rollout_ref.rollout.engine_kwargs.vllm.prefix_match_unit=128",
                "++actor_rollout_ref.rollout.engine_kwargs.vllm.mamba_ssm_cache_dtype=float32",
            ]
        )
    elif resolved in ("qwen38", "qwen4_35b"):
        offload_gb = 48 if resolved == "qwen4_35b" else 32
        model_extras.extend(
            [
                "actor_rollout_ref.model.trust_remote_code=true",
                "actor_rollout_ref.rollout.load_format=auto",
                "++actor_rollout_ref.rollout.engine_kwargs.vllm.trust_remote_code=true",
                f"++actor_rollout_ref.rollout.engine_kwargs.vllm.cpu_offload_gb={offload_gb}",
                "++actor_rollout_ref.rollout.engine_kwargs.vllm.cpu_offload_params=[ngram_embedding]",
                "++actor_rollout_ref.rollout.engine_kwargs.vllm.worker_extension_cls=invariant_kernel.integrations.verl.qwen3_8.worker.Qwen38WorkerExtension",
                "++actor_rollout_ref.rollout.engine_kwargs.vllm.kernel_config.moe_backend=triton",
                "++actor_rollout_ref.rollout.engine_kwargs.vllm.compilation_config.mode=3",
                "++ray_kwargs.ray_init.runtime_env.worker_process_setup_hook=invariant_kernel.integrations.verl.qwen3_8.worker.setup_worker",
                '++ray_kwargs.ray_init.runtime_env.env_vars.VLLM_RELOAD_MODE="auto"',
            ]
        )
    elif resolved == "glm5":
        model_extras.extend(
            [
                "actor_rollout_ref.model.trust_remote_code=true",
                "++actor_rollout_ref.rollout.engine_kwargs.vllm.trust_remote_code=true",
                "++actor_rollout_ref.rollout.engine_kwargs.vllm.kv_cache_dtype=bfloat16",
                "++actor_rollout_ref.rollout.engine_kwargs.vllm.kernel_config.enable_flashinfer_autotune=false",
                "actor_rollout_ref.actor.veomni.dsa_attention_implementation=eager",
                "actor_rollout_ref.actor.veomni.dsa_indexer_implementation=eager",
                "actor_rollout_ref.ref.veomni.dsa_attention_implementation=eager",
                "actor_rollout_ref.ref.veomni.dsa_indexer_implementation=eager",
            ]
        )
    elif resolved == "inkling2":
        model_extras.extend(
            [
                "actor_rollout_ref.actor.freeze_vision_tower=true",
                "++actor_rollout_ref.rollout.engine_kwargs.vllm.kv_cache_dtype=bfloat16",
                "++actor_rollout_ref.rollout.engine_kwargs.vllm.kernel_config.enable_flashinfer_autotune=false",
            ]
        )
    elif resolved == "deepseek_v41":
        model_extras.extend(
            [
                "actor_rollout_ref.actor.freeze_vision_tower=true",
                "actor_rollout_ref.actor.optim.weight_decay=0.0",
                "actor_rollout_ref.rollout.load_format=auto",
                "++actor_rollout_ref.rollout.engine_kwargs.vllm.kv_cache_dtype=bfloat16",
                "++actor_rollout_ref.rollout.engine_kwargs.vllm.kernel_config.enable_flashinfer_autotune=false",
                "++actor_rollout_ref.actor.veomni.dsa_attention_implementation=eager",
                "++actor_rollout_ref.actor.veomni.dsa_indexer_implementation=eager",
                "++actor_rollout_ref.actor.veomni.mhc_implementation=eager",
                "++actor_rollout_ref.ref.veomni.dsa_attention_implementation=eager",
                "++actor_rollout_ref.ref.veomni.dsa_indexer_implementation=eager",
                "++actor_rollout_ref.ref.veomni.mhc_implementation=eager",
            ]
        )

    if fp8_w8a8:
        fp8_key = _FP8_CONFIG_KEY[resolved]
        model_extras.append(
            f"++actor_rollout_ref.rollout.engine_kwargs.vllm.additional_config.{fp8_key}=true"
        )

    return [
        "model_engine=veomni",
        f"actor_rollout_ref.model.external_lib={ext_mod}",
        "actor_rollout_ref.model.use_fused_kernels=false",
        "actor_rollout_ref.model.use_liger=false",
        "actor_rollout_ref.actor.use_fused_kernels=false",
        "actor_rollout_ref.actor.use_torch_compile=false",
        "actor_rollout_ref.actor.veomni.use_torch_compile=false",
        "actor_rollout_ref.actor.veomni.router_replay.mode=disabled",
        "actor_rollout_ref.actor.veomni.attn_implementation=eager",
        "actor_rollout_ref.actor.veomni.moe_implementation=eager",
        "actor_rollout_ref.actor.veomni.rms_norm_implementation=eager",
        "actor_rollout_ref.actor.veomni.rotary_pos_emb_implementation=eager",
        "actor_rollout_ref.actor.veomni.rms_norm_gated_implementation=eager",
        "actor_rollout_ref.actor.veomni.causal_conv1d_implementation=eager",
        "actor_rollout_ref.actor.veomni.chunk_gated_delta_rule_implementation=eager",
        "actor_rollout_ref.actor.veomni.cross_entropy_loss_implementation=eager",
        "actor_rollout_ref.ref.use_torch_compile=false",
        "actor_rollout_ref.ref.veomni.use_torch_compile=false",
        "actor_rollout_ref.ref.veomni.router_replay.mode=disabled",
        "actor_rollout_ref.ref.veomni.attn_implementation=eager",
        "actor_rollout_ref.ref.veomni.moe_implementation=eager",
        "actor_rollout_ref.ref.veomni.rms_norm_implementation=eager",
        "actor_rollout_ref.ref.veomni.rotary_pos_emb_implementation=eager",
        "actor_rollout_ref.ref.veomni.rms_norm_gated_implementation=eager",
        "actor_rollout_ref.ref.veomni.causal_conv1d_implementation=eager",
        "actor_rollout_ref.ref.veomni.chunk_gated_delta_rule_implementation=eager",
        "actor_rollout_ref.ref.veomni.cross_entropy_loss_implementation=eager",
        "actor_rollout_ref.rollout.enforce_eager=false",
        "actor_rollout_ref.rollout.top_p=1.0",
        "actor_rollout_ref.rollout.top_k=-1",
        "actor_rollout_ref.rollout.logprobs_mode=processed_logprobs",
        "actor_rollout_ref.rollout.calculate_log_probs=true",
        "++actor_rollout_ref.rollout.engine_kwargs.vllm.compilation_config.cudagraph_mode=FULL_AND_PIECEWISE",
        '++ray_kwargs.ray_init.runtime_env.env_vars.USE_HUB_KERNELS="NO"',
        '++ray_kwargs.ray_init.runtime_env.env_vars.VLLM_BATCH_INVARIANT="1"',
        '++ray_kwargs.ray_init.runtime_env.env_vars.VLLM_USE_BREAKABLE_CUDAGRAPH="0"',
        f'++ray_kwargs.ray_init.runtime_env.env_vars.VLLM_PLUGINS="{vllm_plugins}"',
        f'++ray_kwargs.ray_init.runtime_env.env_vars.VERL_USE_EXTERNAL_MODULES="{ext_mod}"',
        *model_extras,
    ]


def _format_shell_command(env: Mapping[str, str], cmd: Sequence[str]) -> str:
    env_part = " ".join(f"{k}={shlex.quote(v)}" for k, v in env.items())
    cmd_part = " ".join(shlex.quote(arg) for arg in cmd)
    return f"{env_part} {cmd_part}".strip()


def _resolve_vllm_executable() -> str:
    sibling = Path(sys.executable).resolve().parent / "vllm"
    if sibling.is_file() and os.access(sibling, os.X_OK):
        return str(sibling)
    found = shutil.which("vllm")
    if found is not None:
        return found
    raise FileNotFoundError(
        "Could not locate the 'vllm' CLI executable in the active Python environment or PATH."
    )


def _build_cli_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="invariant-vllm",
        allow_abbrev=False,
        description=(
            "Launch/print 0-ULP batch-invariant 'vllm serve' commands or emit "
            "transparent VeRL Hydra overrides ('verl-args') across all supported models."
        ),
    )
    subparsers = parser.add_subparsers(dest="subcommand", required=True)
    serve = subparsers.add_parser(
        "serve",
        allow_abbrev=False,
        help="Launch (or print with --print-cmd) batch-invariant 'vllm serve <model>'.",
        description=(
            "Configure VLLM_BATCH_INVARIANT=1, model-specific VLLM_PLUGINS, and "
            "qualified compilation/cache flags, forwarding all extra flags to 'vllm serve'."
        ),
    )
    serve.add_argument(
        "model",
        help="Hugging Face model repo ID or local checkpoint directory.",
    )
    serve.add_argument(
        "--profile",
        default="auto",
        choices=("auto", *VALID_MODEL_PROFILES),
        help="Explicit model profile override (default: auto-detect from config.json or model ID).",
    )
    serve.add_argument(
        "--fp8",
        dest="fp8_w8a8",
        action="store_true",
        help="Enable 0-ULP SM100 FP8 W8A8 rollout forward (supported on qwen35, qwen38, qwen4_35b, glm5, inkling2, deepseek_v41).",
    )
    serve.add_argument(
        "--cudagraph-mode",
        default="FULL_AND_PIECEWISE",
        help="Qualified CUDA Graph mode (default: FULL_AND_PIECEWISE).",
    )
    serve.add_argument(
        "--print-cmd",
        action="store_true",
        help="Print the exact shell-quoted 'VLLM_BATCH_INVARIANT=1 ... vllm serve ...' command and exit 0.",
    )
    serve.add_argument(
        "--on-unsupported",
        default=None,
        choices=("strict", "fallback"),
        help="Action on unsupported GPU architectures (default: strict, or INVARIANT_KERNEL_ON_UNSUPPORTED).",
    )

    verl_args = subparsers.add_parser(
        "verl-args",
        allow_abbrev=False,
        help="Print transparent VeRL 0.10.0 Hydra overrides for 'python3 -m verl.trainer.main_ppo'.",
        description=(
            "Emit model-scoped VeRL + VeOmni + vLLM Hydra overrides so existing "
            "verl.trainer.main_ppo launch scripts require only: $(invariant-vllm verl-args <model>)."
        ),
    )
    verl_args.add_argument(
        "model",
        help=(
            "Model profile shortname (qwen35, gemma4, qwen38, qwen4_35b, glm5, inkling2, deepseek_v41), "
            "Hugging Face repo ID, or local checkpoint directory."
        ),
    )
    verl_args.add_argument(
        "--profile",
        default="auto",
        choices=("auto", *VALID_MODEL_PROFILES),
        help="Explicit model profile override (default: auto-detect from shortname, config.json, or repo ID).",
    )
    verl_args.add_argument(
        "--fp8",
        dest="fp8_w8a8",
        action="store_true",
        help="Emit 0-ULP SM100 FP8 W8A8 rollout + training overrides (supported on qwen35, qwen38, qwen4_35b, glm5, inkling2, deepseek_v41).",
    )
    verl_args.add_argument(
        "--format",
        default="lines",
        choices=("lines", "shell"),
        help=(
            "Output format: 'lines' (default, one Hydra key=value token per line for $(invariant-vllm verl-args ...)) "
            "or 'shell' (single-line shlex-quoted tokens for copy-pasting)."
        ),
    )
    verl_args.add_argument(
        "--on-unsupported",
        default=None,
        choices=("strict", "fallback"),
        help="Action on unsupported GPU architectures (default: strict, or INVARIANT_KERNEL_ON_UNSUPPORTED).",
    )
    return parser


def cli_main(argv: Sequence[str] | None = None) -> int:
    """Console-script entrypoint for ``invariant-vllm`` and ``python -m invariant_kernel.vllm``."""
    parser = _build_cli_parser()
    raw_argv = list(sys.argv[1:] if argv is None else argv)
    args, extra_argv = parser.parse_known_args(raw_argv)

    if args.subcommand == "verl-args":
        if extra_argv:
            parser.error(f"unrecognized arguments: {' '.join(extra_argv)}")
        try:
            overrides = verl_hydra_overrides(
                args.model,
                profile=args.profile,
                fp8_w8a8=bool(args.fp8_w8a8),
                on_unsupported=args.on_unsupported,
            )
        except ValueError as exc:
            parser.error(str(exc))
        if args.format == "shell":
            print(" ".join(shlex.quote(item) for item in overrides))
        else:
            print("\n".join(overrides))
        return 0

    if extra_argv and extra_argv[0] == "--":
        extra_argv = extra_argv[1:]

    try:
        runtime_env, cmd = vllm_serve_args(
            args.model,
            profile=args.profile,
            fp8_w8a8=bool(args.fp8_w8a8),
            cudagraph_mode=args.cudagraph_mode,
            extra_argv=extra_argv,
            on_unsupported=args.on_unsupported,
        )
    except ValueError as exc:
        parser.error(str(exc))
    if args.print_cmd:
        print(_format_shell_command(runtime_env, cmd))
        return 0

    vllm_bin = _resolve_vllm_executable()
    exec_env = dict(os.environ)
    exec_env.update(runtime_env)
    exec_argv = [vllm_bin, *cmd[1:]]
    os.execvpe(vllm_bin, exec_argv, exec_env)
    return 0


__all__ = [
    "VALID_MODEL_PROFILES",
    "cli_main",
    "create_vllm_llm",
    "resolve_default_tp_size",
    "resolve_model_profile",
    "verl_hydra_overrides",
    "vllm_engine_kwargs",
    "vllm_runtime_env",
    "vllm_serve_args",
]


if __name__ == "__main__":
    raise SystemExit(cli_main())
