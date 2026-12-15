# Copyright (c) 2026 ByteDance Ltd. and/or its affiliates
# SPDX-License-Identifier: MIT

"""Fixed per-row ordered top-k, shared by Qwen MoE frontends.

Literal arithmetic extracted from the Q35 router: selected-logit softmax in
FP32, descending scores with increasing expert-ID tie break. Projection and
its model-specific BF16/FP32 materialization remain caller-owned.

On SM100/B200, eligible BF16 ``(E=256, K=8)`` and ``(E=512, K=10)`` calls
dispatch to ``sm100_routing`` (bit-exact 0-ULP CuTe DSL bitonic top-k with
TVM-FFI AOT caching), while preserving the exact Triton kernel fallback for
other hardware, FP32 inputs, or general ``K``.
"""
from __future__ import annotations

import torch
import triton
import triton.language as tl


@triton.jit
def _ordered_topk_triton_kernel(logits_ptr, weights_ptr, ids_ptr, row_stride,
                                E: tl.constexpr, K: tl.constexpr, expanded_logits_ptr=None,
                                is_padding_ptr=None):
    row = tl.program_id(0).to(tl.int64)
    cols = tl.arange(0, E)
    logits = tl.load(logits_ptr + row * row_stride + cols).to(tl.float32)
    if expanded_logits_ptr is not None:
        tl.store(expanded_logits_ptr + row * E + cols, logits)
    maximum = tl.max(logits, axis=0)
    min_i32 = -2147483648
    bits = logits.to(tl.int32, bitcast=True)
    sign = bits >> 31
    keys = tl.where(sign == 0, bits ^ -1, bits ^ min_i32)
    packed = ((keys.to(tl.int64) & 0xFFFFFFFF) << 32) | cols.to(tl.int64)
    ordered = tl.sort(packed, descending=False)
    ordered_ids = (ordered & 0xFFFFFFFF).to(tl.int32)
    ordered_keys = ((ordered >> 32) & 0xFFFFFFFF).to(tl.int32)
    ordered_sign = ordered_keys >> 31
    ordered_bits = tl.where(ordered_sign < 0, ordered_keys ^ -1,
                            ordered_keys ^ min_i32)
    ordered_logits = ordered_bits.to(tl.float32, bitcast=True)
    active = cols < K
    raw = tl.exp(ordered_logits - maximum)
    denom = tl.sum(tl.where(active, raw, 0.0), axis=0)
    out_offsets = row * K + cols
    if is_padding_ptr is not None:
        ordered_ids = tl.where(tl.load(is_padding_ptr + row), -1, ordered_ids)
    tl.store(ids_ptr + out_offsets, ordered_ids, mask=active)
    tl.store(weights_ptr + out_offsets, raw / denom, mask=active)


class _OrderedTopKLauncher:
    """Subscriptable kernel facade preserving ``kernel[(m,)](...)`` and ``.fn`` ABI."""

    def __init__(self, triton_kernel):
        self._triton_kernel = triton_kernel
        self.fn = triton_kernel.fn

    def __getitem__(self, grid):
        def _launch(
            logits_ptr,
            weights_ptr,
            ids_ptr,
            row_stride,
            E,
            K,
            expanded_logits_ptr=None,
            is_padding_ptr=None,
            **kwargs,
        ):
            if isinstance(logits_ptr, torch.Tensor) and logits_ptr.is_cuda:
                from .sm100_routing import (
                    can_use_sm100_ordered_topk,
                    sm100_ordered_topk_into,
                )

                if can_use_sm100_ordered_topk(
                    logits_ptr,
                    weights_ptr,
                    ids_ptr,
                    row_stride,
                    E,
                    K,
                    expanded_logits=expanded_logits_ptr,
                    is_padding=is_padding_ptr,
                ):
                    sm100_ordered_topk_into(
                        logits_ptr,
                        weights_ptr,
                        ids_ptr,
                        E=E,
                        K=K,
                        expanded_logits=expanded_logits_ptr,
                        is_padding=is_padding_ptr,
                    )
                    return None
            return self._triton_kernel[grid](
                logits_ptr,
                weights_ptr,
                ids_ptr,
                row_stride,
                E=E,
                K=K,
                expanded_logits_ptr=expanded_logits_ptr,
                is_padding_ptr=is_padding_ptr,
                **kwargs,
            )

        return _launch


_ordered_topk_kernel = _OrderedTopKLauncher(_ordered_topk_triton_kernel)


def ordered_topk(logits, top_k, *, is_padding=None):
    if (logits.ndim != 2 or logits.shape[1] not in (256, 512)
            or not 0 < top_k <= logits.shape[1] or not logits.is_cuda
            or logits.dtype not in (torch.bfloat16, torch.float32)
            or not logits.is_contiguous()):
        raise ValueError("unsupported invariant MoE logits")
    m, e = logits.shape
    if is_padding is not None and (
            is_padding.shape != (m,) or is_padding.dtype != torch.bool
            or is_padding.device != logits.device or not is_padding.is_contiguous()):
        raise ValueError("MoE padding mask must be a matching contiguous CUDA bool vector")
    weights = torch.empty((m, top_k), device=logits.device, dtype=torch.float32)
    ids = torch.empty((m, top_k), device=logits.device, dtype=torch.int32)
    if m:
        from .sm100_routing import (
            can_use_sm100_ordered_topk,
            sm100_ordered_topk_into,
        )

        if can_use_sm100_ordered_topk(
            logits, weights, ids, logits.stride(0), e, top_k, is_padding=is_padding
        ):
            sm100_ordered_topk_into(
                logits, weights, ids, E=e, K=top_k, is_padding=is_padding
            )
        else:
            _ordered_topk_triton_kernel[(m,)](
                logits, weights, ids, logits.stride(0),
                E=e, K=top_k, is_padding_ptr=is_padding,
                num_warps=8, num_stages=1,
            )
    return weights, ids
