# Copyright (c) 2026 ByteDance Ltd. and/or its affiliates
# SPDX-License-Identifier: MIT

"""Shared DeepGEMM runtime loader with version, API, and vendored-fallback validation."""

from __future__ import annotations

from collections.abc import Callable
from functools import lru_cache
import importlib
import sys
from typing import Any

DEFAULT_DEEP_GEMM_VERSION = "2.6.1"


def load_deep_gemm(
    *,
    required_version: str | None = DEFAULT_DEEP_GEMM_VERSION,
    consumer_label: str = "invariant linear",
    allow_vllm_vendored: bool = False,
    require_bf16_gemm_nt: bool = False,
) -> Any:
    """Import and validate ``deep_gemm`` (or optional ``vllm.third_party.deep_gemm``)."""
    try:
        deep_gemm = importlib.import_module("deep_gemm")
    except ImportError as external_error:
        if not allow_vllm_vendored:
            if required_version is not None:
                raise RuntimeError(
                    f"{consumer_label} requires DeepGEMM {required_version}"
                ) from external_error
            raise RuntimeError(f"{consumer_label} requires deep_gemm") from external_error
        try:
            deep_gemm = importlib.import_module("vllm.third_party.deep_gemm")
        except ImportError as vendored_error:  # pragma: no cover - preflight
            if required_version is not None:
                raise RuntimeError(
                    f"{consumer_label} requires DeepGEMM {required_version}"
                ) from vendored_error
            raise RuntimeError(
                f"{consumer_label} requires deep_gemm or vllm.third_party.deep_gemm"
            ) from vendored_error

    if required_version is not None:
        version = getattr(deep_gemm, "__version__", None)
        if version != required_version:
            raise RuntimeError(
                f"{consumer_label} requires DeepGEMM {required_version}; found {version!r}"
            )
    if require_bf16_gemm_nt and not callable(getattr(deep_gemm, "bf16_gemm_nt", None)):
        raise RuntimeError(f"{consumer_label} requires bf16_gemm_nt")
    return deep_gemm


def make_deep_gemm_loader(
    *,
    required_version: str | None = DEFAULT_DEEP_GEMM_VERSION,
    consumer_label: str = "invariant linear",
    allow_vllm_vendored: bool = False,
    require_bf16_gemm_nt: bool = False,
    track_sys_modules: bool = False,
) -> Callable[[], Any]:
    """Create a cached zero-arg DeepGEMM loader exposing ``cache_clear()``."""
    if not track_sys_modules:

        @lru_cache(maxsize=1)
        def _cached_loader() -> Any:
            return load_deep_gemm(
                required_version=required_version,
                consumer_label=consumer_label,
                allow_vllm_vendored=allow_vllm_vendored,
                require_bf16_gemm_nt=require_bf16_gemm_nt,
            )

        return _cached_loader

    cached_module: list[Any] = [None]
    cached_name: list[str | None] = [None]

    def _sys_tracked_loader() -> Any:
        mod = cached_module[0]
        mod_name = cached_name[0]
        if mod is not None and mod_name is not None and sys.modules.get(mod_name) is mod:
            return mod
        loaded = load_deep_gemm(
            required_version=required_version,
            consumer_label=consumer_label,
            allow_vllm_vendored=allow_vllm_vendored,
            require_bf16_gemm_nt=require_bf16_gemm_nt,
        )
        cached_module[0] = loaded
        cached_name[0] = getattr(loaded, "__name__", None)
        return loaded

    def _cache_clear() -> None:
        cached_module[0] = None
        cached_name[0] = None

    _sys_tracked_loader.cache_clear = _cache_clear  # type: ignore[attr-defined]
    return _sys_tracked_loader


__all__ = [
    "DEFAULT_DEEP_GEMM_VERSION",
    "load_deep_gemm",
    "make_deep_gemm_loader",
]
