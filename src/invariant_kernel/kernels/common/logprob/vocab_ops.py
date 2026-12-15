# Copyright (c) 2026 ByteDance Ltd. and/or its affiliates
# SPDX-License-Identifier: MIT

"""Shared vocabulary mask fill and exact IEEE FP32 temperature scaling kernels."""

from __future__ import annotations

import torch
import triton
import triton.language as tl


@triton.jit(do_not_specialize=["rows", "vocab_size", "stride_row"])
def _sparse_vocab_mask_fill_kernel(
    logits_ptr,
    mask_ptr,
    rows,
    vocab_size,
    stride_row,
    BLOCK_R: tl.constexpr,
    BLOCK_V: tl.constexpr,
) -> None:
    """Zero-read sparse vocabulary mask fill writing ``-inf`` only to masked columns.

    CTAs whose ``BLOCK_V`` column tile has no ``True`` entries in ``mask_ptr`` return
    immediately without reading or writing ``logits_ptr`` (zero host sync, 0-ULP
    bitwise identical to ``logits.masked_fill_(mask, -inf)``).
    """
    pid_v = tl.program_id(0).to(tl.int64)
    pid_r = tl.program_id(1).to(tl.int64)
    vocab_i64 = vocab_size + tl.zeros((), dtype=tl.int64)
    cols = pid_v * BLOCK_V + tl.arange(0, BLOCK_V).to(tl.int64)
    col_valid = cols < vocab_i64
    m = tl.load(mask_ptr + cols, mask=col_valid, other=False)
    if tl.max(m.to(tl.int32), axis=0) == 0:
        return
    rows_i64 = rows + tl.zeros((), dtype=tl.int64)
    r_start = pid_r * BLOCK_R
    r_end = tl.minimum(r_start + BLOCK_R, rows_i64)
    sr64 = stride_row + tl.zeros((), dtype=tl.int64)
    neg_inf = tl.full((BLOCK_V,), float("-inf"), dtype=logits_ptr.dtype.element_ty)
    for r in range(r_start, r_end):
        tl.store(logits_ptr + r * sr64 + cols, neg_inf, mask=m)


def apply_sparse_vocab_mask(logits: torch.Tensor, mask_c: torch.Tensor) -> None:
    """Apply boolean ``[V]`` vocabulary mask in-place with zero reads on unmasked tiles."""
    if logits.ndim != 2:
        logits.masked_fill_(mask_c, float("-inf"))
        return
    rows, vocab_size = logits.shape
    if rows == 0 or vocab_size == 0:
        return
    if (
        logits.is_cuda
        and mask_c.is_cuda
        and mask_c.dtype is torch.bool
        and mask_c.ndim == 1
        and mask_c.shape[0] == vocab_size
        and mask_c.stride(0) == 1
        and logits.stride(1) == 1
    ):
        block_v = 1024
        block_r = 64
        grid = (triton.cdiv(vocab_size, block_v), triton.cdiv(rows, block_r))
        with torch.cuda.device(logits.device):
            _sparse_vocab_mask_fill_kernel[grid](
                logits,
                mask_c,
                rows,
                vocab_size,
                logits.stride(0),
                BLOCK_R=block_r,
                BLOCK_V=block_v,
                num_warps=4,
                num_stages=1,
            )
        return
    logits.masked_fill_(mask_c, float("-inf"))


@triton.jit(do_not_specialize=["logits_stride", "vocab_size"])
def _invariant_exact_temperature_kernel(
    logits_ptr,
    logits_stride,
    expanded_idx_mapping_ptr,
    temperature_ptr,
    vocab_size,
    BLOCK_SIZE: tl.constexpr,
) -> None:
    """Exact IEEE FP32 temperature scaling matching training's ``div_`` (0-ULP)."""
    token_idx = tl.program_id(0).to(tl.int64)
    stride_i64 = logits_stride + tl.zeros((), dtype=tl.int64)
    req_state_idx = tl.load(expanded_idx_mapping_ptr + token_idx).to(tl.int64)
    temperature = tl.load(temperature_ptr + req_state_idx).to(tl.float32)
    if temperature == 0.0 or temperature == 1.0:
        return
    block_idx = tl.program_id(1)
    block = block_idx * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    mask = block < vocab_size
    row_ptr = logits_ptr + token_idx * stride_i64
    logits = tl.load(row_ptr + block, mask=mask, other=0.0).to(tl.float32)
    logits = tl.div_rn(logits, temperature)
    tl.store(row_ptr + block, logits, mask=mask)


def apply_exact_temperature(
    logits: torch.Tensor,
    expanded_idx_mapping: torch.Tensor,
    temperature: torch.Tensor,
) -> None:
    """Apply exact IEEE FP32 ``tl.div_rn`` temperature scaling in place."""
    num_tokens, vocab_size = logits.shape
    if num_tokens == 0:
        return
    block_size = 8192
    num_blocks = triton.cdiv(vocab_size, block_size)
    with torch.cuda.device(logits.device):
        _invariant_exact_temperature_kernel[(num_tokens, num_blocks)](
            logits,
            logits.stride(0),
            expanded_idx_mapping,
            temperature,
            vocab_size,
            BLOCK_SIZE=block_size,
        )


__all__ = [
    "_invariant_exact_temperature_kernel",
    "_sparse_vocab_mask_fill_kernel",
    "apply_exact_temperature",
    "apply_sparse_vocab_mask",
]
