# Copyright (c) 2026 ByteDance Ltd. and/or its affiliates
# SPDX-License-Identifier: MIT

"""Per-model SM support registry, offline preflight ``check_support()``, and ``on_unsupported`` policy.

Pure-Python and zero-CUDA/zero-Torch at import time so CLI tools, schedulers,
and CI impact selectors can query architecture support before loading weights.
"""

from __future__ import annotations

from dataclasses import dataclass
import os
from typing import Any, Literal
import warnings

from invariant_kernel.kernels.common.arch import (
    UnsupportedArchitectureError,
    probe_backend_sms,
    registered_sms,
    sm_capability,
)

OnUnsupportedPolicy = Literal["strict", "fallback"]
ON_UNSUPPORTED_ENV_VAR = "INVARIANT_KERNEL_ON_UNSUPPORTED"
_VALID_POLICIES: frozenset[str] = frozenset({"strict", "fallback"})

_COMMON_DENSE_OPS: tuple[tuple[str, str], ...] = (
    ("invariant_kernel.kernels.common.linear", "core"),
    ("invariant_kernel.kernels.common.logprob", "selected"),
)
_COMMON_MOE_OPS: tuple[tuple[str, str], ...] = _COMMON_DENSE_OPS + (
    ("invariant_kernel.kernels.common.moe", "routing"),
    ("invariant_kernel.kernels.common.moe", "swiglu"),
)


@dataclass(frozen=True)
class ModelSupportSpec:
    """Declarative architecture support contract for one model family."""

    profile: str
    supported_sms: frozenset[int]
    required_ops: tuple[tuple[str, str], ...] = ()


@dataclass(frozen=True)
class SupportReport:
    """Structured result returned by :func:`check_support`."""

    supported: bool
    profile: str
    current_sm: int
    supported_sms: tuple[int, ...]
    missing_ops: tuple[str, ...]
    reason: str

    def to_fallback_dict(self) -> dict[str, Any]:
        """Return canonical no-op fallback payload for HF/VeOmni apply helpers."""
        return {
            "applied": False,
            "fallback": True,
            "profile": self.profile,
            "current_sm": self.current_sm,
            "supported_sms": self.supported_sms,
            "missing_ops": self.missing_ops,
            "reason": self.reason,
        }


# All 7 Blackwell model families support both B200 (SM100) and B300/GB300 (SM103);
# Hopper (SM90) is added per model in PR-2 once its kernels/<model>/ passes SM90 gates.
MODEL_SUPPORT_MATRIX: dict[str, ModelSupportSpec] = {
    "qwen35": ModelSupportSpec("qwen35", frozenset({100, 103}), _COMMON_MOE_OPS),
    "gemma4": ModelSupportSpec("gemma4", frozenset({100, 103}), _COMMON_MOE_OPS),
    "qwen38": ModelSupportSpec("qwen38", frozenset({100, 103}), _COMMON_MOE_OPS),
    "qwen4_35b": ModelSupportSpec("qwen4_35b", frozenset({100, 103}), _COMMON_MOE_OPS),
    "glm5": ModelSupportSpec("glm5", frozenset({100, 103}), _COMMON_MOE_OPS),
    "inkling2": ModelSupportSpec("inkling2", frozenset({100, 103}), _COMMON_MOE_OPS),
    "deepseek_v41": ModelSupportSpec("deepseek_v41", frozenset({100, 103}), _COMMON_MOE_OPS),
}

_EXTRA_MODEL_SPECS: dict[str, ModelSupportSpec] = {}


def register_model_support(profile: str, spec: ModelSupportSpec) -> None:
    """Register or override a model family's SM support declaration."""
    key = profile.strip().lower()
    if not key:
        raise ValueError("profile must be a non-empty string")
    if not isinstance(spec, ModelSupportSpec):
        raise TypeError(f"Expected ModelSupportSpec, got {type(spec).__name__}")
    _EXTRA_MODEL_SPECS[key] = spec


def unregister_model_support(profile: str) -> None:
    """Remove a runtime-registered model support declaration."""
    _EXTRA_MODEL_SPECS.pop(profile.strip().lower(), None)


def get_model_support_spec(profile: str) -> ModelSupportSpec:
    """Look up the declared :class:`ModelSupportSpec` for ``profile``."""
    key = profile.strip().lower()
    if key in _EXTRA_MODEL_SPECS:
        return _EXTRA_MODEL_SPECS[key]
    if key in MODEL_SUPPORT_MATRIX:
        return MODEL_SUPPORT_MATRIX[key]
    known = tuple(sorted({*MODEL_SUPPORT_MATRIX, *_EXTRA_MODEL_SPECS}))
    raise ValueError(f"Unknown model profile {profile!r}; known profiles: {known}")


def resolve_on_unsupported_policy(on_unsupported: str | None = None) -> OnUnsupportedPolicy:
    """Resolve ``on_unsupported`` policy (explicit arg > env var > ``'strict'``)."""
    raw = os.environ.get(ON_UNSUPPORTED_ENV_VAR, "strict") if on_unsupported is None else on_unsupported
    if not isinstance(raw, str):
        raise TypeError(f"on_unsupported must be a str or None, got {type(raw).__name__}")
    norm = raw.strip().lower()
    if norm not in _VALID_POLICIES:
        raise ValueError(
            f"Unsupported on_unsupported policy {raw!r}; expected one of {tuple(sorted(_VALID_POLICIES))}"
        )
    return norm  # type: ignore[return-value]


def detect_current_sm(device: Any = None) -> int:
    """Return active CUDA SM as an integer (e.g. ``103``), or ``0`` if CUDA is unavailable."""
    try:
        cap = sm_capability(device)
    except Exception:
        return 0
    return int(cap[0]) * 10 + int(cap[1])


def _resolve_profile_key(model: Any, profile: str) -> str:
    if isinstance(profile, str) and profile.strip().lower() != "auto":
        key = profile.strip().lower()
        if key in _EXTRA_MODEL_SPECS or key in MODEL_SUPPORT_MATRIX:
            return key
    if isinstance(model, str):
        key = model.strip().lower()
        if key in _EXTRA_MODEL_SPECS or key in MODEL_SUPPORT_MATRIX:
            return key
    from invariant_kernel.vllm import resolve_model_profile

    return resolve_model_profile(model, profile=profile)


def check_support(
    model: Any,
    *,
    device: Any = None,
    sm: int | None = None,
    profile: str = "auto",
) -> SupportReport:
    """Preflight check whether ``model`` is supported on ``device`` / ``sm`` (0-CUDA when ``sm`` is set)."""
    resolved = _resolve_profile_key(model, profile)
    spec = get_model_support_spec(resolved)
    declared_sms = tuple(sorted(spec.supported_sms))
    current_sm = int(sm) if sm is not None else detect_current_sm(device)

    if current_sm <= 0:
        return SupportReport(
            supported=False,
            profile=resolved,
            current_sm=0,
            supported_sms=declared_sms,
            missing_ops=(),
            reason="CUDA is not available",
        )

    missing_ops = tuple(
        f"{pkg}.{op}"
        for pkg, op in spec.required_ops
        if current_sm not in probe_backend_sms(pkg, op)
    )
    reg_sms = registered_sms()

    reasons: list[str] = []
    if current_sm not in reg_sms:
        reasons.append(f"sm_{current_sm} has no registered arch_profile")
    if current_sm not in spec.supported_sms:
        reasons.append(f"model {resolved!r} declares supported_sms={declared_sms}")
    if missing_ops:
        reasons.append(f"missing op backends: {', '.join(missing_ops)}")

    supported = not reasons
    return SupportReport(
        supported=supported,
        profile=resolved,
        current_sm=current_sm,
        supported_sms=declared_sms,
        missing_ops=missing_ops,
        reason="ok" if supported else "; ".join(reasons),
    )


def enforce_model_support(
    model: Any,
    *,
    profile: str = "auto",
    device: Any = None,
    sm: int | None = None,
    on_unsupported: str | None = None,
) -> SupportReport | None:
    """Enforce ``on_unsupported`` policy before weight load or kernel patching.

    Returns ``None`` on CPU-only hosts when ``sm`` is omitted so offline config
    helpers keep working without a GPU. Raises :class:`UnsupportedArchitectureError`
    under ``strict`` (default), or warns and returns the unsupported report under
    ``fallback``.
    """
    policy = resolve_on_unsupported_policy(on_unsupported)
    resolved_sm = int(sm) if sm is not None else detect_current_sm(device)
    if sm is None and resolved_sm <= 0:
        return None

    report = check_support(model, device=device, sm=resolved_sm, profile=profile)
    if report.supported:
        return report

    if policy == "strict":
        raise UnsupportedArchitectureError(
            profile=report.profile,
            current_sm=report.current_sm,
            supported_sms=report.supported_sms,
            missing_ops=report.missing_ops,
            hint=(
                "Pass on_unsupported='fallback' "
                f"(or set {ON_UNSUPPORTED_ENV_VAR}=fallback) to run native non-0-ULP kernels."
            ),
        )

    warnings.warn(
        f"Invariant Kernel does not support model {report.profile!r} on sm_{report.current_sm} "
        f"({report.reason}). Falling back to native non-0-ULP execution because "
        "on_unsupported='fallback' was explicitly requested.",
        RuntimeWarning,
        stacklevel=3,
    )
    return report


__all__ = [
    "MODEL_SUPPORT_MATRIX",
    "ON_UNSUPPORTED_ENV_VAR",
    "ModelSupportSpec",
    "OnUnsupportedPolicy",
    "SupportReport",
    "UnsupportedArchitectureError",
    "check_support",
    "detect_current_sm",
    "enforce_model_support",
    "get_model_support_spec",
    "register_model_support",
    "resolve_on_unsupported_policy",
    "unregister_model_support",
]
