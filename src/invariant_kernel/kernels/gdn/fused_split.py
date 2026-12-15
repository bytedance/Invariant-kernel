# Copyright (c) 2026 ByteDance Ltd. and/or its affiliates
# SPDX-License-Identifier: MIT

"""Materialize native-core q/k/v and optional alpha/beta outputs in one copy kernel.

The vendor recurrent core requires contiguous inputs. This kernel combines the independent slice
copies without arithmetic or byte changes. It serves layouts with a unit last stride and declines
others to the ATen ``contiguous`` chain.
"""

from __future__ import annotations

import torch
import triton
import triton.language as tl

# Launch shape only, nothing here rounds: 128 bf16 columns is a 256-byte contiguous run per row,
# and 16 rows keeps the narrow a/b segments from needing their own grid.
_BLOCK_T = 16
_BLOCK_C = 128


@triton.jit
def _copy_tile(src, dst, srow, coff, W, T, rb, cb, BT: tl.constexpr, BC: tl.constexpr):
    """``dst[r, c] = src[r, coff + c]`` for one tile. Load and store, no arithmetic on the value."""
    r = (rb * BT + tl.arange(0, BT)).to(tl.int64)
    c = (cb * BC + tl.arange(0, BC)).to(tl.int64)
    m = (r[:, None] < T) & (c[None, :] < W)
    x = tl.load(src + r[:, None] * srow + coff + c[None, :], mask=m)
    tl.store(dst + r[:, None] * W + c[None, :], x, mask=m)


@triton.jit
def _split_qkvab_kernel(
    y_ptr,
    a_ptr,
    b_ptr,
    q_ptr,
    k_ptr,
    v_ptr,
    ao_ptr,
    bo_ptr,
    T,
    sy,
    sa,
    sb,
    KD,
    VD,
    HA,
    BT: tl.constexpr,
    BC: tl.constexpr,
):
    """Five contiguous outputs from two strided sources, in one launch.

    ``tl.program_id(2)`` selects the segment and is uniform within a program, so the branch is a
    grid-level dispatch, not divergence. The grid's third dimension is 3 when there is no alpha/beta
    to materialise, and segments 3 and 4 are then never scheduled.
    """
    rb = tl.program_id(0).to(tl.int64)
    cb = tl.program_id(1)
    seg = tl.program_id(2)
    if seg == 0:
        _copy_tile(y_ptr, q_ptr, sy, 0, KD, T, rb, cb, BT, BC)
    elif seg == 1:
        _copy_tile(y_ptr, k_ptr, sy, KD, KD, T, rb, cb, BT, BC)
    elif seg == 2:
        _copy_tile(y_ptr, v_ptr, sy, 2 * KD, VD, T, rb, cb, BT, BC)
    elif seg == 3:
        _copy_tile(a_ptr, ao_ptr, sa, 0, HA, T, rb, cb, BT, BC)
    else:
        _copy_tile(b_ptr, bo_ptr, sb, 0, HA, T, rb, cb, BT, BC)


def fused_split_qkvab(
    y: torch.Tensor,
    kd: int,
    vd: int,
    a: torch.Tensor | None = None,
    b: torch.Tensor | None = None,
):
    """``(q, k, v, a_c, b_c)``: the five contiguous tensors, in one launch.

    ``y`` is the post-conv ``[T, 2*kd + vd]`` row and q/k/v are its three column slices made
    contiguous. ``a``/``b``, when given, are ``[T, HA]`` views compacted in the same launch; when
    omitted the last two entries are ``None`` and the grid carries three segments. Returns ``None``
    for anything that is not the expected shape, so the caller falls back to the ATen chain.
    Host-free and shape-static, so it captures into a CUDA graph.
    """
    if y.dim() != 2 or y.stride(-1) != 1:
        return None
    T, D = y.shape
    if 2 * kd + vd != D:
        return None
    if T == 0:
        return None
    ha = 0
    if a is not None or b is not None:
        if a is None or b is None:
            return None
        if a.dim() != 2 or b.dim() != 2 or a.stride(-1) != 1 or b.stride(-1) != 1:
            return None
        if a.shape != b.shape or a.shape[0] != T or a.dtype != b.dtype:
            return None
        ha = a.shape[1]

    q = torch.empty(T, kd, dtype=y.dtype, device=y.device)
    k = torch.empty(T, kd, dtype=y.dtype, device=y.device)
    v = torch.empty(T, vd, dtype=y.dtype, device=y.device)
    ac = torch.empty(T, ha, dtype=a.dtype, device=a.device) if ha else None
    bc = torch.empty(T, ha, dtype=b.dtype, device=b.device) if ha else None

    nseg = 5 if ha else 3
    widest = max(kd, vd, ha)
    grid = (triton.cdiv(T, _BLOCK_T), triton.cdiv(widest, _BLOCK_C), nseg)
    _split_qkvab_kernel[grid](
        y,
        a if ha else y,  # unused when nseg==3, but a pointer arg still has to be a tensor
        b if ha else y,
        q,
        k,
        v,
        ac if ha else q,
        bc if ha else q,
        T,
        y.stride(0),
        a.stride(0) if ha else 0,
        b.stride(0) if ha else 0,
        kd,
        vd,
        ha,
        BT=_BLOCK_T,
        BC=_BLOCK_C,
        num_warps=4,
    )
    return q, k, v, ac, bc


def defer_ab(state) -> bool:
    """Whether ``state``'s core runs the fused split, i.e. whether alpha/beta may reach it strided.

    Only the native-core composition does; every other path has alpha/beta compacted by the caller.
    """
    return bool(getattr(state, "_native_core", False))

