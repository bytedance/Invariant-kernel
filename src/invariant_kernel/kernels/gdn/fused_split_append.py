# Copyright (c) 2026 ByteDance Ltd. and/or its affiliates
# SPDX-License-Identifier: MIT

"""Compact native decode inputs and append the same bytes to the CPR tail.

One CTA owns a request row, including its position advance. Live rows must be
unique; repeated null row 0 never writes history or metadata. The recurrent
core does not read the tail, so the append may precede that core on its stream.
"""
from __future__ import annotations

import torch
import triton
import triton.language as tl


@triton.jit
def _split_append(Y, A, B, Q, K, V, AO, BO, Rows, Pos, KB, VB, AB, BB, LU, Clock,
                  SY: tl.constexpr, SA: tl.constexpr, SB: tl.constexpr,
                  KD: tl.constexpr, VD: tl.constexpr, HV: tl.constexpr,
                  C: tl.constexpr, STAMP: tl.constexpr, BLOCK: tl.constexpr):
    n = tl.program_id(0).to(tl.int64)
    row = tl.load(Rows + n).to(tl.int64)
    pos = tl.load(Pos + row)
    tail = row * C + pos % C
    live = row > 0
    c = tl.arange(0, BLOCK)
    for start in range(0, KD, BLOCK):
        col = start + c
        q = tl.load(Y + n * SY + col, col < KD, other=0)
        k = tl.load(Y + n * SY + KD + col, col < KD, other=0)
        tl.store(Q + n * KD + col, q, col < KD)
        tl.store(K + n * KD + col, k, col < KD)
        tl.store(KB + tail * KD + col, k, live & (col < KD))
    for start in range(0, VD, BLOCK):
        col = start + c
        v = tl.load(Y + n * SY + 2 * KD + col, col < VD, other=0)
        tl.store(V + n * VD + col, v, col < VD)
        tl.store(VB + tail * VD + col, v, live & (col < VD))
    h = tl.arange(0, triton.next_power_of_2(HV))
    a = tl.load(A + n * SA + h, h < HV, other=0)
    b = tl.load(B + n * SB + h, h < HV, other=0)
    tl.store(AO + n * HV + h, a, h < HV)
    tl.store(BO + n * HV + h, b, h < HV)
    tl.store(AB + tail * HV + h, a, live & (h < HV))
    tl.store(BB + tail * HV + h, b, live & (h < HV))
    tl.store(Pos + row, pos + 1, live)
    if STAMP:
        tl.store(LU + row, tl.load(Clock), live)


def split_append(y, a, b, rows, pos, k_buf, v_buf, a_buf, b_buf,
                 *, last_used=None, clock=None, block=1024, num_warps=4):
    """Return contiguous q/k/v/a/b; append raw values to contiguous C64 history.

All value tensors must have the same dtype. This intentionally does not fuse
casts or modify the native normalization/gating arithmetic. Row indices are
already resolved by the state owner. The caller advances its optional clock
once before the launch. Inputs and writable buffers must not overlap.
"""
    n = y.shape[0]
    hk, width = k_buf.shape[-2:]
    hv, vwidth = v_buf.shape[-2:]
    kd, vd = hk * width, hv * vwidth
    values = (y, a, b, k_buf, v_buf, a_buf, b_buf)
    if (y.ndim != 2 or y.shape[1] != 2 * kd + vd
            or a.shape != (n, hv) or b.shape != a.shape
            or any(t.device != y.device or t.dtype != y.dtype for t in values)
            or any(t.stride(-1) != 1 for t in (y, a, b))
            or any(not t.is_contiguous() for t in (rows, pos, k_buf, v_buf, a_buf, b_buf))
            or rows.shape != (n,) or rows.dtype != torch.int64
            or pos.dtype != torch.int64 or not y.is_cuda
            or rows.device != y.device or pos.device != y.device
            or k_buf.shape[:2] != v_buf.shape[:2]
            or a_buf.shape != (*k_buf.shape[:2], hv) or b_buf.shape != a_buf.shape
            or pos.shape != (k_buf.shape[0],)):
        raise ValueError("GDN split append requires matching contiguous history and resolved int64 rows")
    if (last_used is None) != (clock is None):
        raise ValueError("GDN split append requires both last_used and clock")
    if last_used is not None and (last_used.shape != pos.shape or last_used.dtype != torch.int64
                                 or not last_used.is_contiguous() or clock.numel() != 1
                                 or clock.dtype != torch.int64
                                 or last_used.device != y.device or clock.device != y.device):
        raise ValueError("GDN split append requires int64 LRU metadata")
    q = torch.empty((n, hk, width), dtype=y.dtype, device=y.device)
    k = torch.empty_like(q)
    v = torch.empty((n, hv, vwidth), dtype=y.dtype, device=y.device)
    ao, bo = torch.empty_like(a, memory_format=torch.contiguous_format), torch.empty_like(b, memory_format=torch.contiguous_format)
    if n:
        _split_append[(n,)](y, a, b, q, k, v, ao, bo, rows, pos, k_buf, v_buf, a_buf, b_buf,
                           last_used if last_used is not None else pos, clock if clock is not None else pos,
                           y.stride(0), a.stride(0), b.stride(0), kd, vd, hv, k_buf.shape[1],
                           last_used is not None, block, num_warps=num_warps)
    return q, k, v, ao, bo
