# Copyright (c) 2026 ByteDance Ltd. and/or its affiliates
# SPDX-License-Identifier: MIT

"""Memoize packed-sequence host metadata for the duration of a forward.

Several GDN and attention layers derive the same sequence lengths, terminal offset, FLA clone and
native-convolution metadata from one ``cu_seqlens`` tensor. Entries are keyed by tensor identity, version
counter, device and dtype and hold a strong reference to the tensor, so an in-place update or a recycled
buffer cannot reuse stale metadata. The memo removes host reads only; kernel arguments and order are unchanged.
"""

from __future__ import annotations

from collections import OrderedDict
from types import SimpleNamespace

import torch

# ``key -> (strong_ref_to_cu, {derived_key: value})``. Bounded LRU.
_CACHE: OrderedDict = OrderedDict()
_CACHE_MAX = 64
_MAX_NUMEL = 8192  # decline to pin anything larger alive

_STATS = {"served": 0, "built": 0, "declined": 0}


def _versioned_key(cu: torch.Tensor):
    """Return the identity/version key, or ``None`` for inference tensors."""

    try:
        version = cu._version
    except RuntimeError:
        if torch.is_inference(cu):
            return None
        raise
    return (id(cu), version, str(cu.device), str(cu.dtype))


def _entry(cu: torch.Tensor) -> dict | None:
    """The derived-value dict for ``cu``, or ``None`` when this tensor must not be memoized.

    Declines non-tensors and tensors large enough that pinning them (and their base storage) alive
    would cost real memory.
    """
    if not torch.is_tensor(cu) or cu.numel() > _MAX_NUMEL:
        return None
    key = _versioned_key(cu)
    if key is None:
        return None
    hit = _CACHE.get(key)
    if hit is not None:
        _CACHE.move_to_end(key)
        return hit[1]
    # The strong reference to `cu` is what keeps the id() half of the key unforgeable; never drop
    # it while the entry lives.
    derived: dict = {}
    _CACHE[key] = (cu, derived)
    if len(_CACHE) > _CACHE_MAX:
        _CACHE.popitem(last=False)
    return derived


def _get(cu: torch.Tensor, name, build):
    """Memoized ``build()`` under ``name``, or a plain ``build()`` when the tensor is declined."""
    derived = _entry(cu)
    if derived is None:
        _STATS["declined"] += 1
        return build()
    if name in derived:
        _STATS["served"] += 1
        return derived[name]
    value = build()
    derived[name] = value
    _STATS["built"] += 1
    return value


def cu_list(cu: torch.Tensor) -> list:
    """``cu.tolist()``, memoized. A pure host read: no kernel is issued either way."""
    return _get(cu, "list", cu.tolist)


def fla_stable_clone(cu: torch.Tensor) -> torch.Tensor:
    """An identity-stable clone of ``cu``, memoized, as the key for FLA's ``@tensor_cache``.

    FLA caches ``prepare_chunk_indices``/``prepare_chunk_offsets`` on tensor identity, so a fresh
    per-layer clone misses every time. A clone that is stable for this ``cu_seqlens`` object lets
    those caches hit across layers while a recycled buffer -- different id or bumped ``_version`` --
    still gets its own clone.
    """
    return _get(cu, "fla_clone", cu.clone)


def causal_conv1d_metadata(cu: torch.Tensor, *, cu_host=None, include_launch_args: bool = True):
    """vLLM causal-conv launch metadata and immutable arguments, built once per packed forward.

    vLLM otherwise derives this inside every GDN layer via ``cu.diff().to("cpu")``, draining the
    compute stream once per layer. ``cache_indices`` and ``has_initial_state`` ride along because the
    trainer's stateless call would otherwise rebuild those same immutable tensors per layer.
    """
    if cu_host is not None:
        try:
            cu_host = [int(v) for v in cu_host]
        except (TypeError, ValueError):
            return None
        if len(cu_host) != cu.numel() or not cu_host or cu_host[0] != 0:
            return None

    def build():
        from vllm.v1.attention.backends.utils import compute_causal_conv1d_metadata

        # Engine callers pass the scheduler-owned host offsets, removing even the memo's first
        # device read; trainer callers omit them and use the memoized `cu_list` path.
        cu_cpu = torch.tensor(cu_host if cu_host is not None else cu_list(cu), dtype=cu.dtype, device="cpu")
        nums, batch_ptr, token_offsets = compute_causal_conv1d_metadata(cu_cpu, device=cu.device)
        result = SimpleNamespace(
            nums_dict=nums,
            batch_ptr=batch_ptr,
            token_chunk_offset_ptr=token_offsets,
        )
        if include_launch_args:
            # Stateless trainer convention: row zero is the null row and sequence i owns row i+1.
            # Both are read-only kernel arguments, so sharing them across layers changes no state.
            result.cache_indices = torch.arange(1, cu.numel(), dtype=torch.int32, device=cu.device)
            result.has_initial_state = torch.zeros(cu.numel() - 1, dtype=torch.bool, device=cu.device)
        return result

    kind = "causal_conv1d_metadata" if include_launch_args else "causal_conv1d_core_metadata"
    return _get(cu, kind, build)

