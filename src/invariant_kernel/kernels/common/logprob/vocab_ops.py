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


def apply_softcap_bf16_inplace(
    logits: torch.Tensor,
    softcap: float,
    *,
    tanh_out: torch.Tensor | None = None,
) -> None:
    """Apply exact BF16 logit softcap ``tanh(logits / softcap) * softcap`` in place."""
    cap = float(softcap)
    if tanh_out is None:
        logits.div_(cap)
        logits.tanh_()
        logits.mul_(cap)
    else:
        torch.div(logits, cap, out=tanh_out)
        tanh_out.tanh_()
        torch.mul(tanh_out, cap, out=logits)


@triton.jit(do_not_specialize=["n_elems"])
def _softcap_vjp_inplace_kernel(
    dz_ptr,
    tanh_ptr,
    n_elems,
    BLOCK: tl.constexpr,
) -> None:
    """In-place softcap VJP ``dz *= (1 - tanh^2)`` in FP32 with 64-bit addressing."""
    offs = tl.program_id(0).to(tl.int64) * BLOCK + tl.arange(0, BLOCK).to(tl.int64)
    n64 = n_elems + tl.zeros((), dtype=tl.int64)
    mask = offs < n64
    dz = tl.load(dz_ptr + offs, mask=mask, other=0.0).to(tl.float32)
    t = tl.load(tanh_ptr + offs, mask=mask, other=0.0).to(tl.float32)
    out = dz * (1.0 - t * t)
    tl.store(dz_ptr + offs, out, mask=mask)


def apply_softcap_vjp_inplace(dz: torch.Tensor, tanh_buf: torch.Tensor) -> None:
    """Multiply ``dz`` in-place by ``(1 - tanh_buf^2)`` with zero extra full-buffer allocation."""
    n_elems = int(dz.numel())
    if n_elems == 0:
        return
    if dz.is_cuda and tanh_buf.is_cuda and dz.is_contiguous() and tanh_buf.is_contiguous():
        block = 1024
        with torch.cuda.device(dz.device):
            _softcap_vjp_inplace_kernel[(triton.cdiv(n_elems, block),)](
                dz,
                tanh_buf,
                n_elems,
                BLOCK=block,
                num_warps=4,
                num_stages=1,
                enable_fp_fusion=False,
            )
        return
    dz.copy_((dz.float() * (1.0 - tanh_buf.float().square())).to(dz.dtype))


__all__ = [
    "_invariant_exact_temperature_kernel",
    "_softcap_vjp_inplace_kernel",
    "_sparse_vocab_mask_fill_kernel",
    "apply_exact_temperature",
    "apply_softcap_bf16_inplace",
    "apply_softcap_vjp_inplace",
    "apply_sparse_vocab_mask",
]
