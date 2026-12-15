# Copyright (c) 2026 ByteDance Ltd. and/or its affiliates
# SPDX-License-Identifier: MIT

"""Shared vLLM Model Runner V2 helpers for Qwen3.5 and Qwen3.8 invariant GDN.

Consolidates the V2-only fail-closed runner gate, ``CuMemAllocator`` sleep-preserved
``"runtime"`` pool context, shared ``GPUWorker.wake_up`` reset hook (covering both Q35
``NativeGDNWorkspace`` and Q38 ``Qwen38InvariantModelState``), SM100 2-payload Causal-WY vs
non-SM100 3-payload CPR ``MambaSpec`` descriptor helpers, and once-per-step host prefill
metadata + cross-layer ``step_shared`` tensor reuse (zero GPU syncs on prefill, zero
overhead on steady-state decode).
"""

from __future__ import annotations

from contextlib import contextmanager
from functools import wraps
import os
from types import SimpleNamespace
from typing import Any

import torch


GDN_CHUNK_SIZE: int = 64
_UNSET = object()
_V2_GDN_HOST_STEP: dict[str, Any] | None = None


def lift_gdn_batch_invariance_veto(*, allow_missing: bool = False) -> bool:
    """Let ``VLLM_BATCH_INVARIANT=1`` coexist with GDN. Idempotent.

    vLLM vetoes batch invariance for GDN_ATTN because its stock decode is a recurrent kernel with no
    batch-invariant form; under Causal-WY / chunk-consistent decode the GDN layers are
    batch-invariant, and without lifting the veto the softmax-attention layers cannot be made
    invariant either. The backend getter is cached, so this must run before the backend is first
    resolved (KV-cache spec collection, i.e. after model init).
    """
    try:
        from vllm.v1.attention.backends.gdn_attn import GDNAttentionBackend
    except ModuleNotFoundError:
        if allow_missing:
            return False
        raise
    if hasattr(GDNAttentionBackend, "supports_batch_invariance"):
        GDNAttentionBackend.supports_batch_invariance = classmethod(lambda cls: True)
        return True
    return False


def pin_gdn_v2_kernels() -> None:
    """Pin FLA autotune configs and GDN RMSNorm block sizes for bitwise V2 execution."""
    from invariant_kernel.kernels.gdn.batch_invariant import (
        pin_fla_autotune_configs,
        pin_gdn_rmsnorm_rows_per_block,
    )

    pin_fla_autotune_configs()
    pin_gdn_rmsnorm_rows_per_block()


def gdn_mamba_block_col(num_tokens: int, block_size: int) -> int:
    """Return the Mamba block-table column covering ``num_tokens`` tokens."""
    return (int(num_tokens) - 1) // int(block_size)


def target_materialized_columns(num_tokens: int, block_size: int) -> tuple[int, int]:
    """Return ``(reusable_cache_col, current_running_col)`` for materialized prefix cache."""
    current_col = gdn_mamba_block_col(num_tokens, block_size)
    return current_col - 1, current_col


def align_mamba_block_size_up(block_size: int, *, chunk_size: int = GDN_CHUNK_SIZE) -> int:
    """Round a hybrid attention/Mamba block size up to a multiple of ``chunk_size``."""
    bs = int(block_size)
    return ((bs + chunk_size - 1) // chunk_size) * chunk_size if bs % chunk_size else bs


def v2_decode_count(
    scheduled: Any,
    positions: Any,
    n: int,
    *,
    is_prefilling: Any = None,
) -> int:
    """Return the prefix count of pure decode requests matching vLLM V2 ordering."""
    num_decodes = 0
    if is_prefilling is None:
        while num_decodes < n and int(scheduled[num_decodes]) == 1 and int(positions[num_decodes]) > 0:
            num_decodes += 1
        return num_decodes
    for i in range(n):
        count = int(scheduled[i])
        position = int(positions[i])
        no_prior = count > 0 and position == 0 and bool(is_prefilling[i])
        if count == 1 and not no_prior:
            num_decodes += 1
        else:
            break
    return num_decodes


def v2_prefill_indices(
    scheduled: Any,
    positions: Any,
    n: int,
    *,
    is_prefilling: Any = None,
) -> list[int]:
    """Return contiguous suffix of prefill indices matching vLLM V2 ``split_decodes_and_prefills``."""
    return list(
        range(v2_decode_count(scheduled, positions, n, is_prefilling=is_prefilling), n)
    )


def unpack_gdn_kv_cache(
    kv_cache: Any,
    *,
    owner: str = "GDN",
    error_cls: type[Exception] = ValueError,
) -> tuple[torch.Tensor, torch.Tensor | None, torch.Tensor]:
    """Unpack 2-payload Causal-WY ``(conv, entry)`` or 3-payload CPR ``(conv, running, entry)``."""
    n_kv = len(kv_cache)
    if n_kv not in (2, 3):
        raise error_cls(
            f"{owner} expects 2-payload (Causal-WY) or 3-payload (CPR) state tensors, found {n_kv}"
        )
    from vllm.model_executor.layers.mamba.mamba_utils import is_conv_state_dim_first

    conv = kv_cache[0] if is_conv_state_dim_first() else kv_cache[0].transpose(-1, -2)
    if n_kv == 2:
        return conv, None, kv_cache[1]
    return conv, kv_cache[1], kv_cache[2]


def bind_gdn_layer_kv_cache(
    module: Any,
    state: Any,
    *,
    owner: str = "Q38 native prefix cache",
    cache_attr: str = "_q38_bound_kv_key",
) -> None:
    """Bind a layer's 2- or 3-payload Mamba ``kv_cache`` onto a ``ChunkSyncedGDN`` state."""
    kv = module.kv_cache
    n_kv = len(kv)
    if n_kv not in (2, 3):
        raise RuntimeError(
            f"{owner} expects 2-payload (Causal-WY) or 3-payload (CPR) state tensors, found {n_kv}"
        )
    kv_key = (
        id(kv[0]),
        id(kv[-1]),
        kv[0].data_ptr(),
        kv[-1].data_ptr(),
        tuple(kv[0].shape),
        tuple(kv[-1].shape),
        n_kv,
    )
    if getattr(state, cache_attr, None) == kv_key and state._prefix_pages_bound():
        return
    conv, running, entry = unpack_gdn_kv_cache(kv, owner=owner, error_cls=RuntimeError)
    state.bind_native_prefix_cache(conv, running, entry, layer_prefix=module.prefix)
    setattr(state, cache_attr, kv_key)


def lookup_gdn_group_plan(
    plans: dict[int, Any],
    group_by_prefix: dict[str, int],
    layer_prefix: str,
    *,
    error_context: str,
) -> Any:
    """Resolve a per-KV-group prefix page plan for ``layer_prefix``."""
    if not plans:
        return None
    gi = group_by_prefix.get(str(layer_prefix))
    if gi is None:
        raise RuntimeError(
            f"{error_context} has no raw cache group for layer {layer_prefix!r}"
        )
    return plans.get(gi)


def assert_v2_model_runner(
    vllm_config: Any = None,
    *,
    owner: str = "Invariant GDN",
) -> None:
    """Fail closed whenever legacy vLLM Model Runner V1 is requested."""
    raw_env = os.environ.get("VLLM_USE_V2_MODEL_RUNNER")
    if raw_env is not None and raw_env.strip().lower() in {"0", "false", "no", "off"}:
        raise RuntimeError(
            f"{owner} requires vLLM Model Runner V2; legacy Model Runner V1 "
            f"(VLLM_USE_V2_MODEL_RUNNER={raw_env!r}) is retired."
        )
    if vllm_config is not None:
        flag = getattr(vllm_config, "use_v2_model_runner", True)
        if flag is False or (flag is not True and flag is not None):
            raise RuntimeError(
                f"{owner} requires vLLM Model Runner V2; legacy Model Runner V1 "
                f"(vllm_config.use_v2_model_runner={flag!r}) is retired."
            )


@contextmanager
def runtime_sleep_pool_context(vllm_config: Any = None):
    """Route non-parameter ``ModelState`` allocations into the sleep-preserved ``runtime`` pool.

    vLLM wraps the entire ``GPUModelRunner.load_model()`` call (including
    ``init_model_state(...)``) in ``CuMemAllocator.use_memory_pool(tag="weights")``.
    Level-2 sleep discards ``weights`` allocations and only backs up registered
    ``model`` parameters and buffers, which would otherwise zero tensors such as
    ``Qwen4ExpModelState.ngram_context_offsets`` (``[-2, -1] -> [0, 0]``) and
    ``MambaHybridModelState.num_accepted_tokens_gpu``.
    """
    model_cfg = getattr(vllm_config, "model_config", None)
    if model_cfg is not None and not getattr(model_cfg, "enable_sleep_mode", True):
        yield
        return
    try:
        from vllm.device_allocator.cumem import CuMemAllocator
    except Exception:
        yield
        return
    allocator = getattr(CuMemAllocator, "instance", None)
    if allocator is None or getattr(allocator, "current_tag", None) != "weights":
        yield
        return
    with allocator.use_memory_pool(tag="runtime"):
        yield


def patch_qwen4_model_state_runtime_sleep_pool(module: Any) -> bool:
    """Wrap ``Qwen4ExpModelState.__init__`` in ``runtime_sleep_pool_context`` (idempotent).

    Shared across both native (``VLLM_BATCH_INVARIANT=0``) and invariant
    (``VLLM_BATCH_INVARIANT=1``) vLLM workers so level-2 sleep never zeroes
    non-parameter GPU state such as ``ngram_context_offsets`` (``[-2, -1]``)
    or ``MambaHybridModelState.num_accepted_tokens_gpu``.
    """
    state_cls = getattr(module, "Qwen4ExpModelState", None)
    if state_cls is None:
        return False
    if getattr(state_cls.__init__, "_q38_runtime_sleep_pool_patched", False):
        return True
    orig_init = state_cls.__init__

    @wraps(orig_init)
    def _q38_runtime_sleep_pool_init(self, *args, **kwargs):
        vllm_cfg = kwargs.get("vllm_config", args[0] if args else None)
        with runtime_sleep_pool_context(vllm_cfg):
            return orig_init(self, *args, **kwargs)

    _q38_runtime_sleep_pool_init._q38_runtime_sleep_pool_patched = True
    _q38_runtime_sleep_pool_init._original_init = orig_init
    state_cls.__init__ = _q38_runtime_sleep_pool_init
    return True


def register_v2_gdn_wake_reset() -> bool:
    """Install the shared V2 ``GPUWorker.wake_up`` reset hook for Q35 & Q38. Idempotent.

    Uses ``functools.wraps`` so ``inspect.signature(GPUWorker.wake_up)`` preserves the
    upstream ``(self, tags)`` surface checked by ``kernels/gdn/cs_sleep.py``.
    """
    try:
        from vllm.v1.worker.gpu_worker import Worker as GPUWorker
    except ImportError:
        return False

    if getattr(GPUWorker, "_v2_gdn_wake_reset_installed", False):
        return True

    original_worker_wake = GPUWorker.wake_up

    @wraps(original_worker_wake)
    def _v2_gdn_worker_wake_up(self, tags=None, *args, **kwargs):
        result = original_worker_wake(self, tags, *args, **kwargs)
        if tags is None or "kv_cache" in tags:
            clear_v2_gdn_host_step()
            runner = getattr(self, "model_runner", None)
            if runner is not None:
                workspace = getattr(runner, "_qwen35_gdn_workspace", None)
                if workspace is not None:
                    workspace.reset()
                model_state = getattr(runner, "model_state", None)
                reset_q38 = getattr(model_state, "reset_gdn_state_on_wake", None)
                if callable(reset_q38):
                    reset_q38()
        return result

    _v2_gdn_worker_wake_up._v2_gdn_wake_reset_hooked = True
    GPUWorker.wake_up = _v2_gdn_worker_wake_up
    GPUWorker._v2_gdn_wake_reset_installed = True
    return True


def vllm_config_device(vllm_config: Any) -> torch.device | None:
    """Return the configured ``torch.device`` from ``vllm_config.device_config``, if any."""
    dev = getattr(getattr(vllm_config, "device_config", None), "device", None)
    if isinstance(dev, torch.device):
        return dev
    if isinstance(dev, str) and dev:
        try:
            return torch.device(dev)
        except (RuntimeError, ValueError):
            return None
    return None


def is_causal_wy_compact_mamba_state(device: torch.device | None = None) -> bool:
    """Return True on SM100 where Causal-WY (C=64) compacts MambaSpec to 2 payloads ``(conv, entry)``."""
    from invariant_kernel.kernels.common import arch as _arch

    if isinstance(device, torch.device) and device.type == "cuda":
        return bool(_arch.is_sm100(device))
    return bool(_arch.is_sm100())


def get_gdn_mamba_state_spec_pair(
    conv_desc: Any,
    state_desc: Any,
    *,
    device: torch.device | None = None,
    third: Any = _UNSET,
    compact: bool | None = None,
) -> tuple[Any, ...]:
    """Return 2-payload SM100 Causal-WY ``(conv, entry)`` or 3-payload CPR ``(conv, running, entry)``."""
    use_compact = (
        is_causal_wy_compact_mamba_state(device) if compact is None else bool(compact)
    )
    if use_compact:
        return (conv_desc, state_desc)
    return (conv_desc, state_desc, state_desc if third is _UNSET else third)


def gdn_mamba_state_dtypes(
    conv_dtype: torch.dtype,
    *,
    device: torch.device | None = None,
    compact: bool | None = None,
) -> tuple[torch.dtype, ...]:
    """Return canonical GDN MambaSpec dtypes: BF16 conv + FP32 entry (and FP32 running off-SM100)."""
    return get_gdn_mamba_state_spec_pair(
        conv_dtype,
        torch.float32,
        device=device,
        third=torch.float32,
        compact=compact,
    )


def build_causal_conv1d_metadata_from_qsl(
    qsl: list[int],
    device: torch.device | str,
) -> SimpleNamespace | None:
    """Build vLLM ``causal_conv1d`` step metadata directly from CPU cumulative lengths."""
    try:
        import numpy as np
        from vllm.v1.attention.backends.utils import compute_causal_conv1d_metadata
    except ImportError:
        return None
    nums_dict, batch_ptr, offset_ptr = compute_causal_conv1d_metadata(
        torch.from_numpy(np.asarray(qsl, dtype=np.int32)),
        device=device,
    )
    return SimpleNamespace(
        nums_dict=nums_dict,
        batch_ptr=batch_ptr,
        token_chunk_offset_ptr=offset_ptr,
    )


def set_v2_gdn_host_step(step: dict[str, Any] | None) -> None:
    """Arm (or clear) the active V2 Model Runner once-per-step GDN host prefill metadata."""
    global _V2_GDN_HOST_STEP
    _V2_GDN_HOST_STEP = step


def get_v2_gdn_host_step() -> dict[str, Any] | None:
    """Return the armed V2 once-per-step GDN host prefill metadata, or ``None``."""
    return _V2_GDN_HOST_STEP


def clear_v2_gdn_host_step() -> None:
    """Clear any armed V2 GDN host prefill metadata (pure decode / dummy capture / wake)."""
    global _V2_GDN_HOST_STEP
    _V2_GDN_HOST_STEP = None


def build_v2_gdn_prefill_host_step(
    *,
    slots: list[int],
    positions: list[int],
    scheduled: list[int],
    prefill_indices: list[int],
    device: torch.device | str | None = None,
) -> dict[str, Any] | None:
    """Build once-per-step CPU prefill host metadata + cross-layer ``step_shared`` dict.

    Called exclusively from CPU NumPy scheduler arrays (zero GPU syncs). Returns ``None``
    on pure-decode steps (``not prefill_indices``) so steady-state decode pays zero overhead.
    """
    if not prefill_indices:
        return None
    n_total = len(slots)
    n_pre = len(prefill_indices)
    n_dec = n_total - n_pre
    if n_dec < 0 or prefill_indices[0] != n_dec or prefill_indices[-1] != n_total - 1:
        return None

    dec_slots = [int(s) for s in slots[:n_dec]]
    pre_slots = [int(s) for s in slots[n_dec:]]
    pre_has_init = [int(positions[i]) > 0 for i in prefill_indices]
    qsl = [0]
    for i in prefill_indices:
        qsl.append(qsl[-1] + int(scheduled[i]))
    total_tokens = n_dec + qsl[-1]

    conv_metadata = (
        build_causal_conv1d_metadata_from_qsl(qsl, device)
        if device is not None
        else None
    )

    return {
        "key": (n_dec, n_pre, total_tokens),
        "dec_slots": dec_slots,
        "pre_slots": pre_slots,
        "pre_has_init": pre_has_init,
        "qsl": qsl,
        "conv_metadata": conv_metadata,
        "step_shared": {},
    }


__all__ = [
    "GDN_CHUNK_SIZE",
    "align_mamba_block_size_up",
    "assert_v2_model_runner",
    "bind_gdn_layer_kv_cache",
    "build_causal_conv1d_metadata_from_qsl",
    "build_v2_gdn_prefill_host_step",
    "clear_v2_gdn_host_step",
    "gdn_mamba_block_col",
    "gdn_mamba_state_dtypes",
    "get_gdn_mamba_state_spec_pair",
    "get_v2_gdn_host_step",
    "is_causal_wy_compact_mamba_state",
    "lift_gdn_batch_invariance_veto",
    "lookup_gdn_group_plan",
    "patch_qwen4_model_state_runtime_sleep_pool",
    "pin_gdn_v2_kernels",
    "register_v2_gdn_wake_reset",
    "runtime_sleep_pool_context",
    "set_v2_gdn_host_step",
    "target_materialized_columns",
    "unpack_gdn_kv_cache",
    "v2_decode_count",
    "v2_prefill_indices",
    "vllm_config_device",
]
