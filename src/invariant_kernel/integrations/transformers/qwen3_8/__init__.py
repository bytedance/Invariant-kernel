# Copyright (c) 2026 ByteDance Ltd. and/or its affiliates
# SPDX-License-Identifier: MIT
"""Qwen3.8-Next Hugging Face model operator candidates.

Exports resolve lazily via PEP 562 ``__getattr__``.
"""

from __future__ import annotations

from importlib import import_module
from typing import Any

_LAZY_EXPORTS: dict[str, str] = {
    "install_hf_qwen4_moe_bridge": ".qwen4_moe_bridge",
    "install_qwen38_attention_hf_forward": ".attention",
    "install_qwen38_attention_o_projection_hf_forward": ".attention",
    "install_qwen38_gated_residual_hf_forward": ".gated_residual",
    "install_qwen38_invariant_logprobs": ".invariant_logprob",
    "install_qwen38_moe_hf_forward": ".modeling",
    "install_qwen38_ple_hf_forward": ".ple",
}

__all__ = list(_LAZY_EXPORTS)


def __getattr__(name: str) -> Any:
    module_name = _LAZY_EXPORTS.get(name)
    if module_name is None:
        raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
    value = getattr(import_module(module_name, __name__), name)
    globals()[name] = value
    return value


def __dir__() -> list[str]:
    return sorted(set(globals()) | set(__all__))
