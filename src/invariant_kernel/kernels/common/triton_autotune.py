# Copyright (c) 2026 ByteDance Ltd. and/or its affiliates
# SPDX-License-Identifier: MIT

"""Shared Triton autotuner unwrap and unused-``NB`` canonicalization helpers."""

from __future__ import annotations

from typing import Any


def unwrap_triton_autotuner(kernel: Any) -> Any | None:
    """Return the Triton ``Autotuner`` / ``CachedAutotuner`` behind a kernel, or ``None``."""
    obj = kernel
    for _ in range(4):
        if obj is None:
            return None
        if hasattr(obj, "configs") and hasattr(obj, "cache"):
            return obj
        obj = getattr(obj, "fn", None)
    return None


def canonicalize_autotuner_nb_key(at: Any) -> bool:
    """Wrap ``at.run`` so unused ``NB`` constexpr arguments canonicalize to ``0``.

    Handles both keyword (``NB=...``) and positional ``NB`` arguments via
    ``at.arg_names.index("NB")`` under one shared idempotency flag
    ``_invariant_rl_nb_canonicalized``. Never mutates ``at.configs``.
    """
    if at is None or getattr(at, "_invariant_rl_nb_canonicalized", False):
        return False
    arg_names = tuple(getattr(at, "arg_names", ()))
    if "NB" not in arg_names or not hasattr(at, "run"):
        return False

    nb_index = arg_names.index("NB")
    orig_run = at.run

    def _canonical_nb_run(
        *args: Any,
        _orig_run: Any = orig_run,
        _nb_idx: int = nb_index,
        **kwargs: Any,
    ) -> Any:
        if "NB" in kwargs:
            kwargs["NB"] = 0
        elif _nb_idx < len(args):
            args = (*args[:_nb_idx], 0, *args[_nb_idx + 1 :])
        return _orig_run(*args, **kwargs)

    at.run = _canonical_nb_run
    at._invariant_rl_nb_canonicalized = True
    return True


__all__ = [
    "canonicalize_autotuner_nb_key",
    "unwrap_triton_autotuner",
]
