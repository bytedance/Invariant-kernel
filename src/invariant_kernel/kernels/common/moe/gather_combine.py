# Copyright (c) 2026 ByteDance Ltd. and/or its affiliates
# SPDX-License-Identifier: MIT

"""Triton inverse-permutation and four-accumulator gather-combine kernels for MoE routes.

The inverse permutation contains integer scheduling state only. Each output
element gathers the original route slots in their original order and follows
ATen's four-accumulator sum. Shared by ``ep_all2all.py`` and
``sm100_swiglu_backward.py``.
"""
from __future__ import annotations

import triton
import triton.language as tl


@triton.jit
def _inverse_route_permutation(Order, Inverse, R: tl.constexpr, BLOCK: tl.constexpr):
    row = tl.program_id(0).to(tl.int64) * BLOCK + tl.arange(0, BLOCK)
    in_range = row < R
    slot = tl.load(Order + row, in_range, 0).to(tl.int64)
    valid_slot = (slot >= 0) & (slot < R)
    tl.device_assert(
        valid_slot | (slot == -1),
        "inverse_route_permutation: route slot out of bounds",
        mask=in_range,
    )
    tl.store(Inverse + slot, row.to(Inverse.dtype.element_ty), in_range & valid_slot)


@triton.jit
def _gather_combine_k8_1d(
    Sorted, Inverse, Output,
    H: tl.constexpr, BLOCK_H: tl.constexpr,
    num_sorted_rows=-1,
):
    token = tl.program_id(0).to(tl.int64)
    max_rows = tl.where(
        num_sorted_rows >= 0,
        num_sorted_rows + tl.zeros((), dtype=tl.int64),
        tl.num_programs(0).to(tl.int64) * 8,
    )
    inv_base = token * 8
    i0 = tl.load(Inverse + inv_base + 0).to(tl.int64)
    i1 = tl.load(Inverse + inv_base + 1).to(tl.int64)
    i2 = tl.load(Inverse + inv_base + 2).to(tl.int64)
    i3 = tl.load(Inverse + inv_base + 3).to(tl.int64)
    i4 = tl.load(Inverse + inv_base + 4).to(tl.int64)
    i5 = tl.load(Inverse + inv_base + 5).to(tl.int64)
    i6 = tl.load(Inverse + inv_base + 6).to(tl.int64)
    i7 = tl.load(Inverse + inv_base + 7).to(tl.int64)
    m0 = (i0 >= 0) & (i0 < max_rows)
    m1 = (i1 >= 0) & (i1 < max_rows)
    m2 = (i2 >= 0) & (i2 < max_rows)
    m3 = (i3 >= 0) & (i3 < max_rows)
    m4 = (i4 >= 0) & (i4 < max_rows)
    m5 = (i5 >= 0) & (i5 < max_rows)
    m6 = (i6 >= 0) & (i6 < max_rows)
    m7 = (i7 >= 0) & (i7 < max_rows)
    tl.device_assert(
        (m0 | (i0 == -1))
        & (m1 | (i1 == -1))
        & (m2 | (i2 == -1))
        & (m3 | (i3 == -1))
        & (m4 | (i4 == -1))
        & (m5 | (i5 == -1))
        & (m6 | (i6 == -1))
        & (m7 | (i7 == -1)),
        "gather_combine_k8: inverse row index out of bounds",
    )
    z0 = tl.zeros_like(i0)
    r0 = tl.where(m0, i0, z0).to(tl.int64) * H
    r1 = tl.where(m1, i1, z0).to(tl.int64) * H
    r2 = tl.where(m2, i2, z0).to(tl.int64) * H
    r3 = tl.where(m3, i3, z0).to(tl.int64) * H
    r4 = tl.where(m4, i4, z0).to(tl.int64) * H
    r5 = tl.where(m5, i5, z0).to(tl.int64) * H
    r6 = tl.where(m6, i6, z0).to(tl.int64) * H
    r7 = tl.where(m7, i7, z0).to(tl.int64) * H
    for c0 in tl.static_range(0, H, BLOCK_H):
        col = c0 + tl.arange(0, BLOCK_H)
        col_mask = col < H
        col64 = col.to(tl.int64)
        v0 = tl.load(Sorted + r0 + col64, mask=col_mask & m0, other=0.0).to(tl.float32)
        v1 = tl.load(Sorted + r1 + col64, mask=col_mask & m1, other=0.0).to(tl.float32)
        v2 = tl.load(Sorted + r2 + col64, mask=col_mask & m2, other=0.0).to(tl.float32)
        v3 = tl.load(Sorted + r3 + col64, mask=col_mask & m3, other=0.0).to(tl.float32)
        v4 = tl.load(Sorted + r4 + col64, mask=col_mask & m4, other=0.0).to(tl.float32)
        v5 = tl.load(Sorted + r5 + col64, mask=col_mask & m5, other=0.0).to(tl.float32)
        v6 = tl.load(Sorted + r6 + col64, mask=col_mask & m6, other=0.0).to(tl.float32)
        v7 = tl.load(Sorted + r7 + col64, mask=col_mask & m7, other=0.0).to(tl.float32)
        total = (((v0 + v4) + (v1 + v5)) + (v2 + v6)) + (v3 + v7)
        tl.store(Output + token * H + col64, total.to(Output.dtype.element_ty), mask=col_mask)


@triton.jit
def _gather_combine(
    Sorted, Inverse, Output,
    H: tl.constexpr, K: tl.constexpr, BLOCK_H: tl.constexpr,
    num_sorted_rows=-1,
):
    token = tl.program_id(0).to(tl.int64)
    max_rows = tl.where(
        num_sorted_rows >= 0,
        num_sorted_rows + tl.zeros((), dtype=tl.int64),
        tl.num_programs(0).to(tl.int64) * K,
    )
    col = tl.program_id(1) * BLOCK_H + tl.arange(0, BLOCK_H)
    col64 = col.to(tl.int64)
    col_mask = col < H
    a0 = tl.full((BLOCK_H,), 0., tl.float32)
    a1 = tl.full((BLOCK_H,), 0., tl.float32)
    a2 = tl.full((BLOCK_H,), 0., tl.float32)
    a3 = tl.full((BLOCK_H,), 0., tl.float32)
    inv_base = Inverse + token * K
    for offset in tl.static_range(0, K, 4):
        row0 = tl.load(inv_base + offset).to(tl.int64)
        m0 = (row0 >= 0) & (row0 < max_rows)
        tl.device_assert(m0 | (row0 == -1), "gather_combine: inverse row0 out of bounds")
        v0 = tl.load(
            Sorted + tl.where(m0, row0, tl.zeros_like(row0)).to(tl.int64) * H + col64,
            col_mask & m0,
            0.,
        ).to(tl.float32)
        a0 += v0
        if offset + 1 < K:
            row1 = tl.load(inv_base + offset + 1).to(tl.int64)
            m1 = (row1 >= 0) & (row1 < max_rows)
            tl.device_assert(m1 | (row1 == -1), "gather_combine: inverse row1 out of bounds")
            v1 = tl.load(
                Sorted + tl.where(m1, row1, tl.zeros_like(row1)).to(tl.int64) * H + col64,
                col_mask & m1,
                0.,
            ).to(tl.float32)
            a1 += v1
        if offset + 2 < K:
            row2 = tl.load(inv_base + offset + 2).to(tl.int64)
            m2 = (row2 >= 0) & (row2 < max_rows)
            tl.device_assert(m2 | (row2 == -1), "gather_combine: inverse row2 out of bounds")
            v2 = tl.load(
                Sorted + tl.where(m2, row2, tl.zeros_like(row2)).to(tl.int64) * H + col64,
                col_mask & m2,
                0.,
            ).to(tl.float32)
            a2 += v2
        if offset + 3 < K:
            row3 = tl.load(inv_base + offset + 3).to(tl.int64)
            m3 = (row3 >= 0) & (row3 < max_rows)
            tl.device_assert(m3 | (row3 == -1), "gather_combine: inverse row3 out of bounds")
            v3 = tl.load(
                Sorted + tl.where(m3, row3, tl.zeros_like(row3)).to(tl.int64) * H + col64,
                col_mask & m3,
                0.,
            ).to(tl.float32)
            a3 += v3
    total = ((a0 + a1) + a2) + a3
    tl.store(Output + token * H + col64, total.to(Output.dtype.element_ty), col_mask)
