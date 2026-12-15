# Copyright (c) 2026 ByteDance Ltd. and/or its affiliates
# SPDX-License-Identifier: MIT

"""Shared helpers and constants for Gemma4 veRL patches."""

_GEMMA4_VIDEO_KEYS = {"pixel_values_videos", "video_position_ids"}

_GEMMA4_ROUTE_FLAGS: dict[str, bool] = {
    "require_invariant_attention": False,
    "require_invariant_router": False,
    "require_invariant_rms_norm": False,
    "require_invariant_o_proj": False,
    "require_invariant_rope": False,
    "require_invariant_logprobs": False,
    "require_invariant_moe": False,
    "require_invariant_vision": False,
    "freeze_vision_tower": True,
    "collapse_vllm_image_prompts": False,
    "fsdp2_upcast_trainable_params": True,
    "fsdp2_ignore_frozen_vision": True,
}


def _enable_gemma4_invariant_route_flags() -> None:
    for key in (
        "require_invariant_attention",
        "require_invariant_router",
        "require_invariant_rms_norm",
        "require_invariant_o_proj",
        "require_invariant_rope",
        "require_invariant_logprobs",
        "require_invariant_moe",
        "require_invariant_vision",
        "freeze_vision_tower",
        "collapse_vllm_image_prompts",
    ):
        _GEMMA4_ROUTE_FLAGS[key] = True


def _route_flag(key: str, *, config=None, default: bool | None = None) -> bool:
    if config is not None:
        value = config.get(key, None) if hasattr(config, "get") else getattr(config, key, None)
        if value is not None:
            if isinstance(value, bool):
                return value
            if isinstance(value, (int, float)):
                return bool(value)
            return str(value).strip().lower() in {"1", "true", "yes", "on"}
    if key in _GEMMA4_ROUTE_FLAGS:
        return bool(_GEMMA4_ROUTE_FLAGS[key])
    return bool(default)


def _is_gemma4_processor(processor) -> bool:
    return processor is not None and processor.__class__.__name__ == "Gemma4Processor"

def _is_gemma4_config(config) -> bool:
    return getattr(config, "model_type", None) == "gemma4"

def _metadata_value(metadata, key: str, default=None):
    if metadata is None:
        return default
    if isinstance(metadata, dict):
        return metadata.get(key, default)
    return getattr(metadata, key, default)

def _metadata_int(metadata, key: str, default: int | None = None) -> int | None:
    value = _metadata_value(metadata, key, default)
    if value in (None, ""):
        return default
    try:
        return int(value)
    except (TypeError, ValueError):
        return default

def _metadata_float(metadata, key: str, default: float | None = None) -> float | None:
    value = _metadata_value(metadata, key, default)
    if value in (None, ""):
        return default
    try:
        parsed = float(value)
    except (TypeError, ValueError):
        return default
    return parsed if parsed > 0 else default

def _metadata_indices(metadata) -> list[int] | None:
    indices = _metadata_value(metadata, "frames_indices")
    if indices is None:
        return None
    try:
        return [int(index) for index in indices]
    except TypeError:
        return None

def _dist_rank() -> int:
    try:
        import torch.distributed as dist

        if dist.is_available() and dist.is_initialized():
            return dist.get_rank()
    except Exception:
        pass
    return 0

def _print_rank0(message: str) -> None:
    if _dist_rank() == 0:
        print(message)

def _config_bool(config, key: str, default: bool = False) -> bool:
    value = config.get(key, None) if hasattr(config, "get") else getattr(config, key, None)
    if value is None:
        return default
    if isinstance(value, bool):
        return value
    return str(value).strip().lower() in {"1", "true", "yes", "on"}

def _config_flag(config, key: str, default: bool = False) -> bool:
    value = config.get(key, None) if hasattr(config, "get") else getattr(config, key, None)
    if value is None:
        return default
    if isinstance(value, bool):
        return value
    if isinstance(value, (int, float)):
        return bool(value)
    return str(value).strip().lower() in {"1", "true", "yes", "on"}

__all__ = [name for name in globals() if name.startswith("_") and not name.startswith("__")]
