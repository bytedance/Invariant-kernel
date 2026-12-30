# Copyright (c) 2026 ByteDance Ltd. and/or its affiliates
# SPDX-License-Identifier: MIT

"""Public package for bitwise train-rollout invariant RL, training, and inference across Gemma 4, Qwen3.5, Qwen3.8, Qwen4-35B-A3B, GLM-5.3, Inkling-2-Small, and DeepSeek-V4.1-Flash.

Importing :mod:`invariant_kernel` is pure-Python and zero-CUDA/zero-Torch:
framework drop-in helpers (:mod:`invariant_kernel.vllm`,
:mod:`invariant_kernel.transformers`, :mod:`invariant_kernel.veomni`) and
standalone kernel/module namespaces (:mod:`invariant_kernel.ops`,
:mod:`invariant_kernel.nn`) resolve lazily on first attribute access via
PEP 562 ``__getattr__``.
"""

from __future__ import annotations

from importlib import import_module
from typing import TYPE_CHECKING, Any

# Private local-Q35 compiler hook: the pinned vLLM resolver indexes the root
# module returned by __import__, and its validated config accepts string names.
# Alias the actual function eagerly so CallableInductorPass hashes the full pass
# body via direct __dict__ lookup (moe_fusion.py imports torch lazily inside the
# function body, keeping package import zero-Torch).
from .integrations.vllm.qwen3_5.moe_fusion import (
    fuse_qwen35_moe_add_norm as _qwen35_moe_add_norm_pass,
)

__version__ = "0.2.0"

# Full dotted module literals ensure static runtime-reachability contracts see
# every public subpackage/facade from the root package entrypoint.
_LAZY_SUBMODULES: dict[str, str] = {
    "nn": "invariant_kernel.nn",
    "ops": "invariant_kernel.ops",
    "support": "invariant_kernel.support",
    "transformers": "invariant_kernel.transformers",
    "veomni": "invariant_kernel.veomni",
    "vllm": "invariant_kernel.vllm",
}

_LAZY_EXPORTS: dict[str, tuple[str, str]] = {
    # Architecture capability preflight & policy
    "ModelSupportSpec": ("invariant_kernel.support", "ModelSupportSpec"),
    "SupportReport": ("invariant_kernel.support", "SupportReport"),
    "UnsupportedArchitectureError": ("invariant_kernel.support", "UnsupportedArchitectureError"),
    "check_support": ("invariant_kernel.support", "check_support"),
    "register_model_support": ("invariant_kernel.support", "register_model_support"),
    # Scenario 1A: vLLM & VeRL drop-in serving, LLM, and Hydra override helpers
    "create_vllm_llm": ("invariant_kernel.vllm", "create_vllm_llm"),
    "resolve_model_profile": ("invariant_kernel.vllm", "resolve_model_profile"),
    "verl_hydra_overrides": ("invariant_kernel.vllm", "verl_hydra_overrides"),
    "vllm_engine_kwargs": ("invariant_kernel.vllm", "vllm_engine_kwargs"),
    "vllm_runtime_env": ("invariant_kernel.vllm", "vllm_runtime_env"),
    "vllm_serve_args": ("invariant_kernel.vllm", "vllm_serve_args"),
    # Scenario 1B: Hugging Face Transformers & VeOmni drop-in training/scoring
    "AutoInvariantModelForCausalLM": (
        "invariant_kernel.transformers",
        "AutoInvariantModelForCausalLM",
    ),
    "AutoInvariantModelForConditionalGeneration": (
        "invariant_kernel.transformers",
        "AutoInvariantModelForConditionalGeneration",
    ),
    "apply_invariant_kernel": (
        "invariant_kernel.transformers",
        "apply_invariant_kernel",
    ),
    "compute_token_logprobs": (
        "invariant_kernel.transformers",
        "compute_token_logprobs",
    ),
    "prepare_invariant_hf_load": (
        "invariant_kernel.transformers",
        "prepare_invariant_hf_load",
    ),
    "apply_invariant_kernel_to_veomni": (
        "invariant_kernel.veomni",
        "apply_invariant_kernel_to_veomni",
    ),
}

if TYPE_CHECKING:
    from . import nn, ops, support, transformers, veomni, vllm
    from .support import (
        ModelSupportSpec,
        SupportReport,
        UnsupportedArchitectureError,
        check_support,
        register_model_support,
    )
    from .transformers import (
        AutoInvariantModelForCausalLM,
        AutoInvariantModelForConditionalGeneration,
        apply_invariant_kernel,
        compute_token_logprobs,
        prepare_invariant_hf_load,
    )
    from .veomni import apply_invariant_kernel_to_veomni
    from .vllm import (
        create_vllm_llm,
        resolve_model_profile,
        verl_hydra_overrides,
        vllm_engine_kwargs,
        vllm_runtime_env,
        vllm_serve_args,
    )

__all__ = [
    "AutoInvariantModelForCausalLM",
    "AutoInvariantModelForConditionalGeneration",
    "ModelSupportSpec",
    "SupportReport",
    "UnsupportedArchitectureError",
    "apply_invariant_kernel",
    "apply_invariant_kernel_to_veomni",
    "check_support",
    "compute_token_logprobs",
    "create_vllm_llm",
    "nn",
    "ops",
    "prepare_invariant_hf_load",
    "register_model_support",
    "resolve_model_profile",
    "support",
    "transformers",
    "veomni",
    "verl_hydra_overrides",
    "vllm",
    "vllm_engine_kwargs",
    "vllm_runtime_env",
    "vllm_serve_args",
]


def __getattr__(name: str) -> Any:
    submod_target = _LAZY_SUBMODULES.get(name)
    if submod_target is not None:
        module = import_module(submod_target)
        globals()[name] = module
        return module
    export_target = _LAZY_EXPORTS.get(name)
    if export_target is not None:
        module_name, attr_name = export_target
        value = getattr(import_module(module_name), attr_name)
        globals()[name] = value
        return value
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")


def __dir__() -> list[str]:
    return sorted(set(globals()) | set(__all__))
