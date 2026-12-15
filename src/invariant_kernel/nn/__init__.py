# Copyright (c) 2026 ByteDance Ltd. and/or its affiliates
# SPDX-License-Identifier: MIT

"""Checkpoint-compatible `torch.nn.Module` wrappers (`invariant_kernel.nn`) over SM100 0-ULP ops."""

from __future__ import annotations

import importlib
from typing import TYPE_CHECKING, Any

if TYPE_CHECKING:
    from invariant_kernel.nn import modules
    from invariant_kernel.nn.modules import (
        InvariantCausalConv1d,
        InvariantChunkedLMHead,
        InvariantFP8Linear,
        InvariantFP8SwiGLUMoE,
        InvariantLinear,
        InvariantRMSNorm,
        InvariantSwiGLUMoE,
        InvariantTPRowParallelLinear,
    )

# Full dotted module targets are required by Hard Gate C2 (_DOTTED_MOD_RE) for strict
# runtime reachability analysis without importing torch/CUDA at package import time.
_LAZY_SUBMODULES: dict[str, str] = {
    "modules": "invariant_kernel.nn.modules",
}

_LAZY_EXPORTS: dict[str, tuple[str, str]] = {
    "InvariantCausalConv1d": ("invariant_kernel.nn.modules", "InvariantCausalConv1d"),
    "InvariantChunkedLMHead": ("invariant_kernel.nn.modules", "InvariantChunkedLMHead"),
    "InvariantFP8Linear": ("invariant_kernel.nn.modules", "InvariantFP8Linear"),
    "InvariantFP8SwiGLUMoE": ("invariant_kernel.nn.modules", "InvariantFP8SwiGLUMoE"),
    "InvariantLinear": ("invariant_kernel.nn.modules", "InvariantLinear"),
    "InvariantRMSNorm": ("invariant_kernel.nn.modules", "InvariantRMSNorm"),
    "InvariantSwiGLUMoE": ("invariant_kernel.nn.modules", "InvariantSwiGLUMoE"),
    "InvariantTPRowParallelLinear": (
        "invariant_kernel.nn.modules",
        "InvariantTPRowParallelLinear",
    ),
}

__all__ = [
    "InvariantCausalConv1d",
    "InvariantChunkedLMHead",
    "InvariantFP8Linear",
    "InvariantFP8SwiGLUMoE",
    "InvariantLinear",
    "InvariantRMSNorm",
    "InvariantSwiGLUMoE",
    "InvariantTPRowParallelLinear",
]


def __getattr__(name: str) -> Any:
    target = _LAZY_EXPORTS.get(name)
    if target is not None:
        mod_name, attr_name = target
        mod = importlib.import_module(mod_name)
        val = getattr(mod, attr_name)
        globals()[name] = val
        return val
    submod_name = _LAZY_SUBMODULES.get(name)
    if submod_name is not None:
        submod = importlib.import_module(submod_name)
        globals()[name] = submod
        return submod
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")


def __dir__() -> list[str]:
    return sorted(set(globals()) | set(__all__))
