# Copyright (c) 2026 ByteDance Ltd. and/or its affiliates
# SPDX-License-Identifier: MIT

"""Self-registering CUDA architecture profiles (pure Python, zero CUDA).

Drop a ``sm<XX>.py`` module exporting ``PROFILE = ArchProfile(...)`` into this
package to register a new SM architecture without editing ``arch.py``,
``device.py``, or any shared operator entrypoint.
"""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass
import importlib
import pkgutil
from typing import Any


class UnsupportedArchitectureError(RuntimeError):
    """Fail-closed error raised when the current GPU SM is unsupported."""

    def __init__(
        self,
        message: str = "",
        *,
        profile: str | None = None,
        op: str | None = None,
        current_sm: int = 0,
        supported_sms: tuple[int, ...] = (),
        missing_ops: tuple[str, ...] = (),
        hint: str = "",
    ) -> None:
        self.profile = profile
        self.op = op
        self.current_sm = int(current_sm)
        self.supported_sms = tuple(int(s) for s in supported_sms)
        self.missing_ops = tuple(missing_ops)
        self.hint = hint
        if not message:
            target = f"model {profile!r}" if profile else (f"op {op!r}" if op else "invariant kernels")
            sm_label = f"sm_{self.current_sm}" if self.current_sm > 0 else "unavailable CUDA"
            parts = [
                f"{target} is not supported on {sm_label}",
                f"supported_sms={self.supported_sms}",
            ]
            if self.missing_ops:
                parts.append(f"missing_ops={self.missing_ops}")
            if self.hint:
                parts.append(self.hint)
            message = "; ".join(parts)
        super().__init__(message)


@dataclass(frozen=True)
class ArchProfile:
    """Declarative hardware architecture profile for convention routing and SKU detection."""

    sm: int
    capability: tuple[int, int]
    arch_tag: str
    fallback_sm: int | None
    label: str
    sku_resolver: Callable[[str, int], str]


_PROFILES_CACHE: dict[int, ArchProfile] | None = None
_EXTRA_PROFILES: dict[int, ArchProfile] = {}


def discover_arch_profiles(*, refresh: bool = False) -> dict[int, ArchProfile]:
    """Auto-discover ``sm*.py`` architecture profile plugins in this package."""
    global _PROFILES_CACHE
    if _PROFILES_CACHE is None or refresh:
        found: dict[int, ArchProfile] = {}
        for mod_info in pkgutil.iter_modules(__path__):
            if not mod_info.name.startswith("sm"):
                continue
            mod = importlib.import_module(f"{__name__}.{mod_info.name}")
            prof = getattr(mod, "PROFILE", None)
            if isinstance(prof, ArchProfile):
                found[prof.sm] = prof
        _PROFILES_CACHE = found
    if not _EXTRA_PROFILES:
        return dict(_PROFILES_CACHE)
    merged = dict(_PROFILES_CACHE)
    merged.update(_EXTRA_PROFILES)
    return merged


def register_arch_profile(profile: ArchProfile) -> None:
    """Register an additional ``ArchProfile`` at runtime (e.g. external plugin or test)."""
    if not isinstance(profile, ArchProfile):
        raise TypeError(f"Expected ArchProfile, got {type(profile).__name__}")
    _EXTRA_PROFILES[profile.sm] = profile


def unregister_arch_profile(sm: int) -> None:
    """Remove a runtime-registered ``ArchProfile`` override."""
    _EXTRA_PROFILES.pop(int(sm), None)


def get_arch_profile(sm_or_cap: int | tuple[int, int]) -> ArchProfile | None:
    """Look up a registered ``ArchProfile`` by integer SM (e.g. ``103``) or ``(major, minor)``."""
    sm = sm_or_cap[0] * 10 + sm_or_cap[1] if isinstance(sm_or_cap, tuple) else int(sm_or_cap)
    return discover_arch_profiles().get(sm)


def registered_sms() -> frozenset[int]:
    """Return all registered CUDA SM integers (e.g. ``frozenset({100, 103})``)."""
    return frozenset(discover_arch_profiles().keys())


def fallback_chain(sm: int) -> tuple[int, ...]:
    """Return the cycle-safe resolution chain ``(sm, fallback_sm, ...)`` for ``sm``."""
    profiles = discover_arch_profiles()
    chain: list[int] = []
    seen: set[int] = set()
    cur: int | None = int(sm)
    while cur is not None and cur not in seen:
        prof = profiles.get(cur)
        if prof is None:
            break
        seen.add(cur)
        chain.append(cur)
        cur = prof.fallback_sm
    return tuple(chain)


__all__ = [
    "ArchProfile",
    "UnsupportedArchitectureError",
    "discover_arch_profiles",
    "fallback_chain",
    "get_arch_profile",
    "register_arch_profile",
    "registered_sms",
    "unregister_arch_profile",
]
