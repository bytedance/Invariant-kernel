# Copyright (c) 2026 ByteDance Ltd. and/or its affiliates
# SPDX-License-Identifier: MIT

"""Shared single-copy FP8 W8A8 weight buffer management for vLLM integrations.

Provides fixed-address FP8 weight + DeepGEMM-layout scale allocation, streaming
quantized slice copies (safe across CUDA Graph capture and RL weight refit),
dummy initialization for unloaded/profiled layers, and device-move ``_apply``
helpers that preserve FP8/scale dtypes and UE8M0 packing across CPU<->CUDA
sleep/wake transitions.
"""

from __future__ import annotations

from collections.abc import Callable, Collection, Iterable, Sequence
from fnmatch import fnmatchcase
from functools import wraps
import math
import types
from typing import Any

import torch
from torch import nn

_FP8_APPLY_WRAPPED_ATTR = "_batch_invariant_fp8_apply_wrapped"
_DISCARDABLE_WEIGHT_ATTRS_KEY = "_invariant_discardable_weight_attrs"
_DISCARDABLE_DERIVED_ATTRS_KEY = "_invariant_discardable_derived_attrs"
_GPU_WORKER_DISCARDABLE_PATCH_MARKER = "_invariant_fp8_discardable_patched"


def register_discardable_weight_attrs(
    module: nn.Module,
    attrs: Iterable[str],
    *,
    depends_on_params: Iterable[str] = (),
) -> None:
    """Declare live tensor attribute names on ``module`` that level-2 sleep may discard.

    Registered attributes are resolved dynamically via ``getattr(module, attr, None)``
    at ``sleep(level=2)`` time so relocations (e.g. ``move_fp8_buffers`` / ``_apply``)
    never leave stale storage pointers.

    - When ``depends_on_params`` is empty (direct FP8 weight/scale buffers rewritten
      in place by ``load_weights`` / ``update_weights``), their live storage addresses
      are discarded unless matched by ``sleep_preserve_parameter_names``.
    - When ``depends_on_params`` is non-empty (derived execution buffers recomputed
      from source ``nn.Parameter``s on reload, such as absorbed MLA projections or
      packed BF16 GDN projections), they are discarded only when none of the listed
      source parameters are preserved by ``sleep_preserve_parameter_names`` and every
      present source parameter is itself in the worker's discardable set.
    """
    attr_tuple = tuple(dict.fromkeys(str(a) for a in attrs if a))
    if not attr_tuple:
        return
    deps = tuple(dict.fromkeys(str(p) for p in depends_on_params if p))
    if not deps:
        existing: tuple[str, ...] = getattr(module, _DISCARDABLE_WEIGHT_ATTRS_KEY, ())
        merged = tuple(dict.fromkeys((*existing, *attr_tuple)))
        setattr(module, _DISCARDABLE_WEIGHT_ATTRS_KEY, merged)
        return

    existing_derived: tuple[tuple[str, tuple[str, ...]], ...] = getattr(
        module, _DISCARDABLE_DERIVED_ATTRS_KEY, ()
    )
    by_attr: dict[str, tuple[str, ...]] = dict(existing_derived)
    for attr in attr_tuple:
        prev = by_attr.get(attr, ())
        by_attr[attr] = tuple(dict.fromkeys((*prev, *deps)))
    setattr(module, _DISCARDABLE_DERIVED_ATTRS_KEY, tuple(by_attr.items()))


def _resolve_dotted_param(module: nn.Module, rel_path: str) -> nn.Parameter | None:
    cur: Any = module
    for part in rel_path.split("."):
        cur = getattr(cur, part, None)
        if cur is None:
            return None
    return cur if isinstance(cur, nn.Parameter) else None


def _matches_any_pattern(candidates: Iterable[str], patterns: Sequence[str]) -> bool:
    if not patterns:
        return False
    for name in candidates:
        for pattern in patterns:
            if fnmatchcase(name, pattern):
                return True
    return False


def _direct_attr_preserve_candidates(
    module: nn.Module, full_prefix: str, attr: str
) -> tuple[str, ...]:
    qual_attr = f"{full_prefix}.{attr}" if full_prefix else attr
    rel_aliases: list[str] = []
    if attr.startswith("_w13_"):
        rel_aliases.extend(("w13_weight", "gate_up_proj"))
    elif attr.startswith("_w2_"):
        rel_aliases.extend(("w2_weight", "down_proj"))
    elif attr.startswith(("_fp8_", "_w_")):
        rel_aliases.append("weight")
    elif attr.startswith("_gate_up_"):
        rel_aliases.extend(("gate_up_proj", "gate_proj.weight", "up_proj.weight"))
    elif attr.startswith("_qkv_"):
        rel_aliases.append("qkv_proj.weight")
    elif attr.startswith("_sgu_"):
        rel_aliases.extend(
            ("shared_expert.gate_proj.weight", "shared_expert.up_proj.weight")
        )
    elif attr.startswith("_sd_"):
        rel_aliases.append("shared_expert.down_proj.weight")
    else:
        for pname, param in module._parameters.items():
            if param is not None and (
                param.is_meta or param.untyped_storage().nbytes() == 0
            ):
                rel_aliases.append(pname)
        if not rel_aliases:
            rel_aliases.append("weight")
    if full_prefix:
        return (qual_attr, *(f"{full_prefix}.{alias}" for alias in rel_aliases))
    return (qual_attr, *rel_aliases)


def collect_discardable_weight_storage_ptrs(
    model: nn.Module,
    *,
    preserve_patterns: Sequence[str] = (),
    base_discardable: Collection[int] | None = None,
    preserved_ptrs: Collection[int] = (),
    root_prefix: str = "",
) -> set[int]:
    """Collect live untyped-storage ``data_ptr()``s of registered discardable weights.

    Traverses ``model.named_modules(remove_duplicate=False)`` dynamically at
    ``sleep(level=2)`` time so pointers always reflect live storages after
    ``move_fp8_buffers`` / ``_apply`` / weight reloads. Unregistered buffers
    (e.g. RoPE caches, ``inv_freq``, ``e_score_correction_bias``, frozen ViT/PLE/Engram
    state, and constant scalars) are never included.
    """
    ptrs: set[int] = set()
    blocked_ptrs: set[int] = set(int(p) for p in preserved_ptrs)
    patterns = tuple(preserve_patterns)
    base_set = None if base_discardable is None else set(base_discardable)

    for mod_name, module in model.named_modules(remove_duplicate=False):
        direct_attrs: tuple[str, ...] = getattr(
            module, _DISCARDABLE_WEIGHT_ATTRS_KEY, ()
        )
        derived_specs: tuple[tuple[str, tuple[str, ...]], ...] = getattr(
            module, _DISCARDABLE_DERIVED_ATTRS_KEY, ()
        )
        if not direct_attrs and not derived_specs:
            continue

        if root_prefix and mod_name:
            full_prefix = f"{root_prefix}.{mod_name}"
        elif root_prefix:
            full_prefix = root_prefix
        else:
            full_prefix = mod_name

        for attr in direct_attrs:
            tensor = getattr(module, attr, None)
            if not isinstance(tensor, torch.Tensor) or tensor.is_meta:
                continue
            storage = tensor.untyped_storage()
            if storage.nbytes() == 0:
                continue
            ptr = int(storage.data_ptr())
            if ptr == 0:
                continue
            candidates = _direct_attr_preserve_candidates(module, full_prefix, attr)
            if ptr in blocked_ptrs or _matches_any_pattern(candidates, patterns):
                blocked_ptrs.add(ptr)
                continue
            ptrs.add(ptr)

        for attr, dep_params in derived_specs:
            tensor = getattr(module, attr, None)
            if not isinstance(tensor, torch.Tensor) or tensor.is_meta:
                continue
            storage = tensor.untyped_storage()
            if storage.nbytes() == 0:
                continue
            ptr = int(storage.data_ptr())
            if ptr == 0:
                continue
            qual_attr = f"{full_prefix}.{attr}" if full_prefix else attr
            dep_qual_names = tuple(
                f"{full_prefix}.{dep}" if full_prefix else dep for dep in dep_params
            )
            if ptr in blocked_ptrs or _matches_any_pattern(
                (qual_attr, *dep_qual_names), patterns
            ):
                blocked_ptrs.add(ptr)
                continue
            deps_ok = True
            resolved_any = False
            for dep in dep_params:
                param = _resolve_dotted_param(module, dep)
                if param is None or param.is_meta:
                    continue
                p_storage = param.untyped_storage()
                if p_storage.nbytes() == 0:
                    continue
                resolved_any = True
                p_ptr = int(p_storage.data_ptr())
                if p_ptr in blocked_ptrs or (
                    base_set is not None and p_ptr not in base_set
                ):
                    deps_ok = False
                    break
            if resolved_any and deps_ok:
                ptrs.add(ptr)
            else:
                blocked_ptrs.add(ptr)

    ptrs.difference_update(blocked_ptrs)
    return ptrs


def patch_vllm_gpu_worker_discardable_parameters(worker_cls: type[Any]) -> bool:
    """Idempotently wrap ``GPUWorker._discardable_parameters`` to include FP8 weights.

    In vLLM >= 0.35, ``CuMemBackend.suspend(discardable)`` only discards a
    ``"weights"`` slab when every live block's storage address is present in
    ``discardable``, and stock ``Worker._discardable_parameters(model)`` only
    collects ``model.named_parameters()``. Single-copy FP8 W8A8 models store
    their quantized weights and scales as plain tensor attributes, which would
    otherwise be offloaded to pinned CPU RAM on every ``sleep(level=2)``.

    Preserves the exact instance-method signature and stock behavior for all
    non-invariant models (which register zero discardable attributes).
    """
    orig_discardable = getattr(worker_cls, "_discardable_parameters", None)
    if orig_discardable is None:
        return False
    if getattr(orig_discardable, _GPU_WORKER_DISCARDABLE_PATCH_MARKER, False):
        return True

    @wraps(orig_discardable)
    def _discardable_parameters_with_fp8(
        self: Any, model: nn.Module
    ) -> set[int]:
        base_discardable = orig_discardable(self, model)
        if not isinstance(model, nn.Module):
            return base_discardable

        model_cfg = getattr(self, "model_config", None)
        preserve_patterns = tuple(
            getattr(model_cfg, "sleep_preserve_parameter_names", ()) or ()
        )
        preserved_ptrs: set[int] = set()
        if preserve_patterns:
            get_sleep_params = getattr(self, "_get_sleep_parameters", None)
            all_params = (
                get_sleep_params(model)
                if callable(get_sleep_params)
                else dict(model.named_parameters())
            )
            for param in all_params.values():
                if isinstance(param, torch.Tensor) and not param.is_meta:
                    ptr = int(param.untyped_storage().data_ptr())
                    if ptr != 0 and ptr not in base_discardable:
                        preserved_ptrs.add(ptr)

        extra = collect_discardable_weight_storage_ptrs(
            model,
            preserve_patterns=preserve_patterns,
            base_discardable=base_discardable,
            preserved_ptrs=preserved_ptrs,
        )
        get_draft = getattr(self, "get_draft_model", None)
        draft = get_draft() if callable(get_draft) else None
        if isinstance(draft, nn.Module):
            extra |= collect_discardable_weight_storage_ptrs(
                draft,
                preserve_patterns=preserve_patterns,
                base_discardable=base_discardable,
                preserved_ptrs=preserved_ptrs,
                root_prefix="draft",
            )
        if not extra:
            return base_discardable
        return set(base_discardable) | extra

    setattr(_discardable_parameters_with_fp8, _GPU_WORKER_DISCARDABLE_PATCH_MARKER, True)
    worker_cls._discardable_parameters = _discardable_parameters_with_fp8  # type: ignore[method-assign]
    return True


def install_fp8_sleep_discardable_patch() -> bool:
    """Install the level-2 sleep discardable-FP8 hook on vLLM's ``GPUWorker`` if available."""
    try:
        from vllm.v1.worker.gpu_worker import Worker as GPUWorker
    except (ImportError, ModuleNotFoundError):
        return False
    return patch_vllm_gpu_worker_discardable_parameters(GPUWorker)


def alloc_fp8_weight_buffers(
    shape: tuple[int, ...],
    *,
    device: torch.device,
    use_ue8m0: bool,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Pre-allocate fixed-address FP8 weight and DeepGEMM-layout scale tensors."""
    if len(shape) not in (2, 3):
        raise ValueError(f"Expected 2D or 3D FP8 weight shape, got {shape}")
    from invariant_kernel.kernels.common.arch import is_sm100
    from invariant_kernel.kernels.common.fp8.quant import FP8_BLOCK_SIZE

    w_fp8 = torch.empty(shape, dtype=torch.float8_e4m3fn, device=device)
    n, k = shape[-2], shape[-1]
    if (
        device.type == "cuda"
        and use_ue8m0
        and (k % FP8_BLOCK_SIZE) == 0
        and is_sm100(device)
    ):
        k_packed = (k + 511) >> 9
        aligned_n = (n + 3) & ~3
        if len(shape) == 2:
            w_scale = torch.empty_strided(
                (n, k_packed),
                (1, aligned_n),
                dtype=torch.int32,
                device=device,
            )
        else:
            e = shape[0]
            w_scale = torch.empty_strided(
                (e, n, k_packed),
                (aligned_n * k_packed, 1, aligned_n),
                dtype=torch.int32,
                device=device,
            )
    else:
        n_tiles = math.ceil(n / FP8_BLOCK_SIZE)
        k_tiles = math.ceil(k / FP8_BLOCK_SIZE)
        scale_shape = (
            (n_tiles, k_tiles) if len(shape) == 2 else (shape[0], n_tiles, k_tiles)
        )
        w_scale = torch.empty(scale_shape, dtype=torch.float32, device=device)
    return w_fp8, w_scale


def init_dummy_fp8_buffers(w_fp8: torch.Tensor, w_scale: torch.Tensor) -> None:
    """Populate pre-allocated FP8 buffers with finite zero weights and unit scales."""
    if w_fp8.is_meta:
        return
    w_fp8.zero_()
    if w_scale.dtype is torch.int32:
        w_scale.fill_(0x7F7F7F7F)
    else:
        w_scale.fill_(1.0)


def quantize_for_fp8_dst(
    weight: torch.Tensor,
    dst_q: torch.Tensor,
    *,
    use_ue8m0: bool,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Quantize incoming BF16/FP32 weight on ``dst_q.device`` to match 128x128 blocks."""
    from invariant_kernel.kernels.common.fp8.quant import fp8_quantize_weight_128x128

    if dst_q.device.type == "cuda" and (
        weight.device != dst_q.device or weight.dtype is not torch.bfloat16
    ):
        w_in = weight.to(device=dst_q.device, dtype=torch.bfloat16)
    elif dst_q.device.type == "cpu" and (
        weight.device != dst_q.device or weight.dtype is not torch.bfloat16
    ):
        w_in = weight.to(device=dst_q.device, dtype=torch.bfloat16)
    else:
        w_in = weight
    if w_in.is_cuda:
        align_mask = 31 if (w_in.ndim == 3 and w_in.shape[0] > 1) else 15
        if not w_in.is_contiguous() or (w_in.data_ptr() & align_mask) != 0:
            # BucketedWeightSender packs BF16 tensors at 2-byte offsets; normalize alignment
            # so SM100 128-bit/256-bit CuTe FP8 quantizers never fall back to Triton/DeepGEMM transforms.
            w_in = w_in.clone(memory_format=torch.contiguous_format)
    return fp8_quantize_weight_128x128(
        w_in,
        use_ue8m0=use_ue8m0,
        round_bf16=True,
        transform_for_deepgemm=True,
    )


def copy_fp8_slice(
    dst_q: torch.Tensor,
    dst_s: torch.Tensor,
    src_q: torch.Tensor,
    src_s: torch.Tensor,
    *,
    expert_idx: int | None = None,
    row_start: int = 0,
) -> None:
    """Copy a full tensor or 128-aligned row slice into fixed-address FP8 buffers."""
    from invariant_kernel.kernels.common.fp8.quant import FP8_BLOCK_SIZE

    if dst_q.is_meta:
        return
    if row_start % FP8_BLOCK_SIZE != 0:
        raise ValueError(
            f"FP8 row slice start must be a multiple of {FP8_BLOCK_SIZE}, got {row_start}"
        )
    if expert_idx is None:
        if dst_q.ndim == src_q.ndim and src_q.shape == dst_q.shape and row_start == 0:
            dst_q.copy_(src_q)
            dst_s.copy_(src_s)
            return
        n = src_q.shape[-2]
        dst_q[..., row_start : row_start + n, :].copy_(src_q)
        if dst_s.dtype is torch.int32:
            dst_s[..., row_start : row_start + n, :].copy_(src_s)
        else:
            t0 = row_start // FP8_BLOCK_SIZE
            tn = src_s.shape[-2]
            dst_s[..., t0 : t0 + tn, :].copy_(src_s)
        return

    n = src_q.shape[-2]
    dst_q[expert_idx, row_start : row_start + n, :].copy_(src_q)
    if dst_s.dtype is torch.int32:
        dst_s[expert_idx, row_start : row_start + n, :].copy_(src_s)
    else:
        t0 = row_start // FP8_BLOCK_SIZE
        tn = src_s.shape[-2]
        dst_s[expert_idx, t0 : t0 + tn, :].copy_(src_s)


def move_fp8_buffers(
    target: nn.Module,
    pairs: tuple[tuple[str, str, tuple[int, ...]], ...],
    fn: Callable[[torch.Tensor], torch.Tensor],
    *,
    use_ue8m0: bool,
    loaded: bool,
    alloc_fn: Callable[..., tuple[torch.Tensor, torch.Tensor]] | None = None,
) -> None:
    """Apply ``Module._apply`` device moves safely without casting FP8/scale dtypes."""
    from invariant_kernel.kernels.common.fp8.quant import (
        prepare_fp8_weight_for_deepgemm,
        unpack_fp8_weight_ue8m0_scales,
    )

    allocator = alloc_fp8_weight_buffers if alloc_fn is None else alloc_fn
    register_discardable_weight_attrs(
        target,
        (attr for q_attr, s_attr, _ in pairs for attr in (q_attr, s_attr)),
    )
    for q_attr, s_attr, shape in pairs:
        q = getattr(target, q_attr, None)
        s = getattr(target, s_attr, None)
        if not isinstance(q, torch.Tensor) or not isinstance(s, torch.Tensor):
            continue
        probe = fn(torch.empty((), dtype=torch.bfloat16, device=q.device))
        if probe.device == q.device:
            continue
        new_q, new_s = allocator(
            shape, device=probe.device, use_ue8m0=use_ue8m0
        )
        if q.is_meta or probe.device.type == "meta" or not loaded:
            if not new_q.is_meta:
                init_dummy_fp8_buffers(new_q, new_s)
        else:
            q_dst = q.to(probe.device)
            s_dst = s.to(probe.device)
            if new_s.dtype is torch.int32 and s_dst.dtype is torch.float32:
                q_prep, s_prep = prepare_fp8_weight_for_deepgemm(
                    q_dst, s_dst, use_ue8m0=True
                )
                new_q.copy_(q_prep)
                new_s.copy_(s_prep)
            elif new_s.dtype is torch.float32 and s_dst.dtype is torch.int32:
                new_q.copy_(q_dst)
                new_s.copy_(
                    unpack_fp8_weight_ue8m0_scales(
                        s_dst, n=shape[-2], k=shape[-1]
                    )
                )
            else:
                new_q.copy_(q_dst)
                new_s.copy_(s_dst)
        setattr(target, q_attr, new_q)
        setattr(target, s_attr, new_s)


def wrap_fp8_module_apply(
    module: nn.Module,
    pairs_fn: Callable[[nn.Module], tuple[tuple[str, str, tuple[int, ...]], ...]],
    *,
    use_ue8m0_fn: Callable[[nn.Module], bool],
    loaded_fn: Callable[[nn.Module], bool],
    enabled_fn: Callable[[nn.Module], bool] | None = None,
) -> None:
    """Wrap ``module._apply`` idempotently to relocate non-registered FP8 buffers."""
    if getattr(module, _FP8_APPLY_WRAPPED_ATTR, False):
        return
    orig_apply = module._apply

    def _fp8_apply(self: nn.Module, fn, recurse: bool = True):
        orig_apply(fn, recurse=recurse)
        if enabled_fn is None or enabled_fn(self):
            move_fp8_buffers(
                self,
                pairs_fn(self),
                fn,
                use_ue8m0=bool(use_ue8m0_fn(self)),
                loaded=bool(loaded_fn(self)),
            )
        return self

    module._apply = types.MethodType(_fp8_apply, module)  # type: ignore[method-assign]
    setattr(module, _FP8_APPLY_WRAPPED_ATTR, True)


__all__ = [
    "alloc_fp8_weight_buffers",
    "collect_discardable_weight_storage_ptrs",
    "copy_fp8_slice",
    "init_dummy_fp8_buffers",
    "install_fp8_sleep_discardable_patch",
    "move_fp8_buffers",
    "patch_vllm_gpu_worker_discardable_parameters",
    "quantize_for_fp8_dst",
    "register_discardable_weight_attrs",
    "wrap_fp8_module_apply",
]
