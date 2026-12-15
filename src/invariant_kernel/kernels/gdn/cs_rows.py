# Copyright (c) 2026 ByteDance Ltd. and/or its affiliates
# SPDX-License-Identifier: MIT

"""One-launch slot->row resolution for the captured decode graph.

Replaces the ``slots.long()`` / ``clamp_`` / ``slot2row[...]`` / int32-cast ATen chain with a single
Triton program emitting both the int64 and int32 row vectors. Host-free and shape-static so it captures
into a CUDA graph; unexpected shapes/dtypes decline to the ATen chain.
"""

from __future__ import annotations

import torch
import triton
import triton.language as tl


@triton.jit
def _cs_rows_kernel(
    slots_ptr,
    map_ptr,
    rows_ptr,
    rows32_ptr,
    n,
    map_n,
    BLK: tl.constexpr,
):
    offs = tl.program_id(0) * BLK + tl.arange(0, BLK)
    m = offs < n
    s = tl.load(slots_ptr + offs, mask=m, other=0).to(tl.int64)
    # Matches ``slots.long().clamp_(0, map_n - 1)``; for lo <= hi the min/max order is irrelevant.
    s = tl.minimum(tl.maximum(s, 0), map_n - 1)
    r = tl.load(map_ptr + s, mask=m, other=0)
    tl.store(rows_ptr + offs, r, mask=m)
    tl.store(rows32_ptr + offs, r.to(tl.int32), mask=m)


def cs_resolve_rows(slots: torch.Tensor, slot2row: torch.Tensor):
    """``(rows_int64, rows_int32)`` for a decode batch's engine slot ids, in one launch.

    Equivalent to ``slot2row[slots.long().clamp_(0, slot2row.numel() - 1)]`` plus its int32 cast.
    Returns ``None`` for unexpected shapes/dtypes so the caller falls back to the ATen chain.
    """
    if slots.dim() != 1 or slot2row.dim() != 1 or slot2row.dtype != torch.int64:
        return None
    n = slots.numel()
    if n == 0:
        # Avoid handing Triton a zero-sized grid at capture time.
        z = torch.empty(0, dtype=torch.int64, device=slot2row.device)
        return z, z.to(torch.int32)
    rows = torch.empty(n, dtype=torch.int64, device=slot2row.device)
    rows32 = torch.empty(n, dtype=torch.int32, device=slot2row.device)
    blk = min(1024, max(32, triton.next_power_of_2(max(n, 1))))
    _cs_rows_kernel[(triton.cdiv(n, blk),)](
        slots,
        slot2row,
        rows,
        rows32,
        n,
        slot2row.numel(),
        BLK=blk,
        num_warps=4,
    )
    return rows, rows32

