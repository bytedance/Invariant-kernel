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

from collections.abc import Callable
import math
import types

import torch
from torch import nn

_FP8_APPLY_WRAPPED_ATTR = "_batch_invariant_fp8_apply_wrapped"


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
    "copy_fp8_slice",
    "init_dummy_fp8_buffers",
    "move_fp8_buffers",
    "quantize_for_fp8_dst",
    "wrap_fp8_module_apply",
]
