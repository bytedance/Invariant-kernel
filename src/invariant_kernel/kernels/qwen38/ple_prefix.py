# Copyright (c) 2026 ByteDance Ltd. and/or its affiliates
# SPDX-License-Identifier: MIT

"""Vectorized Qwen3.8 PLE prefix-cache boundary conv-state materialization kernel.

Replaces the per-request Python ``torch.cat`` + slice-copy loop in
``integrations/vllm/qwen3_8/prefix_cache.py`` with a single 64-bit-indexed
Triton kernel (exact 0-ULP copy across arbitrary ``conv_state`` layouts) and
avoids cloning pre-dispatch ``conv_state`` rows when no request needs history
from before the current prefill segment.
"""

from __future__ import annotations

from collections.abc import Sequence

import torch
import triton
import triton.language as tl


_BLOCK_C: int = 256


def ple_prefix_compute_rels(
    starts: Sequence[int],
    ends: Sequence[int],
) -> list[int]:
    """Return per-request token count up to the latest C64 boundary (``<= 0`` means skip)."""
    rels: list[int] = []
    for start, end in zip(starts, ends, strict=True):
        boundary = ((int(end) - 1) // 64) * 64
        rel = boundary - int(start)
        rels.append(rel if rel > 0 else 0)
    return rels


def ple_prefix_needs_previous(
    starts: Sequence[int],
    ends: Sequence[int],
    width: int,
) -> bool:
    """Return True iff at least one request needs pre-prefill ``conv_state`` history."""
    if width <= 0:
        return False
    for start, end in zip(starts, ends, strict=True):
        boundary = ((int(end) - 1) // 64) * 64
        rel = boundary - int(start)
        if 0 < rel < width:
            return True
    return False


@triton.jit(
    do_not_specialize=(
        "num_prefills",
        "channels",
        "width",
        "x_s0",
        "x_s1",
        "cs_s0",
        "cs_s1",
        "cs_s2",
        "p_s0",
        "p_s1",
        "p_s2",
    )
)
def _ple_prefix_conv_state_copy_kernel(
    x_p_ptr,
    prev_ptr,
    conv_state_ptr,
    pages_ptr,
    rels_ptr,
    offsets_ptr,
    num_prefills,
    channels,
    width,
    x_s0,
    x_s1,
    cs_s0,
    cs_s1,
    cs_s2,
    p_s0,
    p_s1,
    p_s2,
    HAS_PREVIOUS: tl.constexpr,
    BLOCK_C: tl.constexpr,
) -> None:
    req_idx = tl.program_id(0).to(tl.int64)
    if req_idx >= num_prefills:
        return
    rel = tl.load(rels_ptr + req_idx).to(tl.int64)
    page = tl.load(pages_ptr + req_idx).to(tl.int64)
    if (rel <= 0) or (page < 0):
        return

    tok_offset = tl.load(offsets_ptr + req_idx).to(tl.int64)
    c_offs = tl.program_id(1).to(tl.int64) * BLOCK_C + tl.arange(0, BLOCK_C).to(tl.int64)
    c_mask = c_offs < channels

    x_s0_64 = x_s0 + tl.zeros((), dtype=tl.int64)
    x_s1_64 = x_s1 + tl.zeros((), dtype=tl.int64)
    cs_s0_64 = cs_s0 + tl.zeros((), dtype=tl.int64)
    cs_s1_64 = cs_s1 + tl.zeros((), dtype=tl.int64)
    cs_s2_64 = cs_s2 + tl.zeros((), dtype=tl.int64)
    p_s0_64 = p_s0 + tl.zeros((), dtype=tl.int64)
    p_s1_64 = p_s1 + tl.zeros((), dtype=tl.int64)
    p_s2_64 = p_s2 + tl.zeros((), dtype=tl.int64)

    dst_base = page * cs_s0_64 + c_offs * cs_s1_64
    prev_base = req_idx * p_s0_64 + c_offs * p_s1_64
    w64 = width + tl.zeros((), dtype=tl.int64)

    for w in range(0, width):
        w_idx = w + tl.zeros((), dtype=tl.int64)
        tok_rel = rel - w64 + w_idx
        if tok_rel >= 0:
            src_offs = (tok_offset + tok_rel) * x_s0_64 + c_offs * x_s1_64
            vals = tl.load(x_p_ptr + src_offs, mask=c_mask)
            tl.store(conv_state_ptr + dst_base + w_idx * cs_s2_64, vals, mask=c_mask)
        elif HAS_PREVIOUS:
            prev_offs = prev_base + (rel + w_idx) * p_s2_64
            vals = tl.load(prev_ptr + prev_offs, mask=c_mask)
            tl.store(conv_state_ptr + dst_base + w_idx * cs_s2_64, vals, mask=c_mask)


def _write_ple_prefix_conv_state_cpu(
    x_p: torch.Tensor,
    conv_state: torch.Tensor,
    pages: torch.Tensor,
    rels: Sequence[int],
    offsets: Sequence[int],
    width: int,
    previous: torch.Tensor | None,
) -> None:
    pages_list = pages.tolist()
    for i, (rel, off, page) in enumerate(zip(rels, offsets, pages_list, strict=True)):
        if rel <= 0 or int(page) < 0:
            continue
        if rel >= width:
            conv_state[int(page), :, :width] = x_p[off + rel - width : off + rel].T
        else:
            if previous is None:
                raise RuntimeError(
                    "Qwen3.8 PLE prefix cache requires previous conv_state when 0 < rel < width"
                )
            keep_prev = width - rel
            conv_state[int(page), :, :keep_prev] = previous[i, :, rel:width]
            conv_state[int(page), :, keep_prev:width] = x_p[off : off + rel].T


def qwen38_ple_write_prefix_conv_state(
    x_p: torch.Tensor,
    conv_state: torch.Tensor,
    pages: torch.Tensor,
    starts: Sequence[int],
    ends: Sequence[int],
    offsets: Sequence[int],
    width: int,
    *,
    previous: torch.Tensor | None = None,
) -> None:
    """Materialize C64-aligned PLE dilated short-conv prefix states in one launch.

    For each prefill request ``i`` with ``boundary = ((ends[i] - 1) // 64) * 64``
    and ``rel = boundary - starts[i] > 0``, copies the trailing ``width`` token
    columns ending at ``boundary`` (combining ``previous[i, :, :width]`` with
    ``x_p[offsets[i] : offsets[i] + rel].T`` when ``rel < width``) directly into
    ``conv_state[pages[i], :, :width]``.
    """
    if width <= 0:
        return
    num_prefills = len(starts)
    if num_prefills == 0:
        return
    if len(ends) != num_prefills or len(offsets) != num_prefills:
        raise ValueError(
            "starts, ends, and offsets must have identical length "
            f"({num_prefills}, {len(ends)}, {len(offsets)})"
        )
    if conv_state.ndim != 3 or x_p.ndim != 2:
        raise ValueError(
            f"Expected x_p [T, C] and conv_state [slots, C, W], got {tuple(x_p.shape)} and {tuple(conv_state.shape)}"
        )
    channels = int(conv_state.shape[1])
    if int(x_p.shape[1]) != channels or int(conv_state.shape[2]) < width:
        raise ValueError(
            f"Incompatible PLE shapes: x_p={tuple(x_p.shape)}, conv_state={tuple(conv_state.shape)}, width={width}"
        )

    rels = ple_prefix_compute_rels(starts, ends)
    if not any(rels):
        return
    needs_prev = any(0 < r < width for r in rels)
    if needs_prev and previous is None:
        raise RuntimeError(
            "Qwen3.8 PLE prefix cache requires previous conv_state when 0 < rel < width"
        )

    if not (conv_state.is_cuda and x_p.is_cuda):
        _write_ple_prefix_conv_state_cpu(
            x_p, conv_state, pages, rels, offsets, width, previous
        )
        return

    pages_dev = pages if (pages.is_cuda and pages.device == conv_state.device) else pages.to(conv_state.device)
    if pages_dev.dtype != torch.int32 or not pages_dev.is_contiguous():
        pages_dev = pages_dev.to(dtype=torch.int32).contiguous()

    meta_cpu = torch.tensor([rels, [int(o) for o in offsets]], dtype=torch.int64)
    meta_dev = meta_cpu.to(device=conv_state.device, non_blocking=True)
    rels_dev = meta_dev[0]
    offsets_dev = meta_dev[1]

    has_prev = previous is not None and needs_prev
    prev_tensor = previous if has_prev else conv_state
    assert prev_tensor is not None
    if has_prev and (prev_tensor.device != conv_state.device or prev_tensor.dtype != conv_state.dtype):
        prev_tensor = prev_tensor.to(device=conv_state.device, dtype=conv_state.dtype)

    x_use = x_p if x_p.dtype == conv_state.dtype else x_p.to(dtype=conv_state.dtype)
    grid = (num_prefills, triton.cdiv(channels, _BLOCK_C))
    _ple_prefix_conv_state_copy_kernel[grid](
        x_use,
        prev_tensor,
        conv_state,
        pages_dev,
        rels_dev,
        offsets_dev,
        num_prefills,
        channels,
        width,
        x_use.stride(0),
        x_use.stride(1),
        conv_state.stride(0),
        conv_state.stride(1),
        conv_state.stride(2),
        prev_tensor.stride(0),
        prev_tensor.stride(1),
        prev_tensor.stride(2),
        HAS_PREVIOUS=has_prev,
        BLOCK_C=_BLOCK_C,
        num_warps=4,
    )


__all__ = [
    "ple_prefix_compute_rels",
    "ple_prefix_needs_previous",
    "qwen38_ple_write_prefix_conv_state",
]
