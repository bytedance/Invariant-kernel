# Copyright contributors to the vLLM project
# Copyright (c) 2023-2025, Songlin Yang, Yu Zhang
# Copyright (c) 2026 ByteDance Ltd. and/or its affiliates
# SPDX-License-Identifier: Apache-2.0
#
# This file has been modified by ByteDance Ltd. and/or its affiliates on 2026-09-21.
#
# Original file was released under the Apache License 2.0, with the full
# license text available at https://www.apache.org/licenses/LICENSE-2.0.
#
# This modified file is released under the same license.

# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
# SPDX-FileCopyrightText: Songlin Yang, Yu Zhang
#
# This file contains code copied from the flash-linear-attention project.
# The original source code was licensed under the MIT license and included
# the following copyright notice:
# Copyright (c) 2023-2025, Songlin Yang, Yu Zhang
# ruff: noqa: E501

import torch

import triton
import triton.language as tl

from ...common.arch import is_sm100
from .index import prepare_chunk_indices
from .utils import input_guard

FLA_TRIL_PRECISION = "ieee"


@triton.heuristics({"IS_VARLEN": lambda args: args["cu_seqlens"] is not None})
@triton.autotune(
    configs=[
        triton.Config({}, num_warps=num_warps, num_stages=num_stages)
        for num_warps in [2, 4, 8]
        for num_stages in [2, 3, 4, 5]
    ],
    key=["H", "BT", "IS_VARLEN"],
)
@triton.jit(do_not_specialize=["T"])
def merge_16x16_to_64x64_inverse_kernel(
    A,
    Ai,
    cu_seqlens,
    chunk_indices,
    T,
    H: tl.constexpr,
    BT: tl.constexpr,
    IS_VARLEN: tl.constexpr,
    DOT_PRECISION: tl.constexpr,
):
    i_t, i_bh = tl.program_id(0), tl.program_id(1)
    i_b, i_h = i_bh // H, i_bh % H
    if IS_VARLEN:
        i_n, i_t = (
            tl.load(chunk_indices + i_t * 2).to(tl.int32),
            tl.load(chunk_indices + i_t * 2 + 1).to(tl.int32),
        )
        bos, eos = (
            tl.load(cu_seqlens + i_n).to(tl.int64),
            tl.load(cu_seqlens + i_n + 1).to(tl.int64),
        )
        T = (eos - bos).to(tl.int32)
    else:
        bos = i_b.to(tl.int64) * T
        eos = bos + T

    o_i = tl.arange(0, 16)
    m_A = o_i[:, None] > o_i[None, :]
    m_I = o_i[:, None] == o_i[None, :]
    A += (bos * H + i_h) * BT
    Ai += (bos * H + i_h) * BT

    p_A_11 = tl.make_block_ptr(
        A, (T, BT), (H * BT, 1), (i_t * BT, 0), (16, 16), (1, 0)
    )
    p_A_22 = tl.make_block_ptr(
        A, (T, BT), (H * BT, 1), (i_t * BT + 16, 16), (16, 16), (1, 0)
    )
    p_A_33 = tl.make_block_ptr(
        A, (T, BT), (H * BT, 1), (i_t * BT + 32, 32), (16, 16), (1, 0)
    )
    p_A_44 = tl.make_block_ptr(
        A, (T, BT), (H * BT, 1), (i_t * BT + 48, 48), (16, 16), (1, 0)
    )
    b_Ai_11 = tl.load(p_A_11, boundary_check=(0, 1)).to(tl.float32)
    b_Ai_22 = tl.load(p_A_22, boundary_check=(0, 1)).to(tl.float32)
    b_Ai_33 = tl.load(p_A_33, boundary_check=(0, 1)).to(tl.float32)
    b_Ai_44 = tl.load(p_A_44, boundary_check=(0, 1)).to(tl.float32)

    # [16, 16]
    b_Ai_11 = -tl.where(m_A, b_Ai_11, 0)
    b_Ai_22 = -tl.where(m_A, b_Ai_22, 0)
    b_Ai_33 = -tl.where(m_A, b_Ai_33, 0)
    b_Ai_44 = -tl.where(m_A, b_Ai_44, 0)

    for i in range(2, min(16, T - i_t * BT)):
        b_a_11 = -tl.load(A + (i_t * BT + i) * H * BT + o_i)
        b_a_11 += tl.sum(b_a_11[:, None] * b_Ai_11, 0)
        b_Ai_11 = tl.where((o_i == i)[:, None], b_a_11, b_Ai_11)
    for i in range(16 + 2, min(32, T - i_t * BT)):
        b_a_22 = -tl.load(A + (i_t * BT + i) * H * BT + o_i + 16)
        b_a_22 += tl.sum(b_a_22[:, None] * b_Ai_22, 0)
        b_Ai_22 = tl.where((o_i == i - 16)[:, None], b_a_22, b_Ai_22)
    for i in range(32 + 2, min(48, T - i_t * BT)):
        b_a_33 = -tl.load(A + (i_t * BT + i) * H * BT + o_i + 32)
        b_a_33 += tl.sum(b_a_33[:, None] * b_Ai_33, 0)
        b_Ai_33 = tl.where((o_i == i - 32)[:, None], b_a_33, b_Ai_33)
    for i in range(48 + 2, min(64, T - i_t * BT)):
        b_a_44 = -tl.load(A + (i_t * BT + i) * H * BT + o_i + 48)
        b_a_44 += tl.sum(b_a_44[:, None] * b_Ai_44, 0)
        b_Ai_44 = tl.where((o_i == i - 48)[:, None], b_a_44, b_Ai_44)
    b_Ai_11 += m_I
    b_Ai_22 += m_I
    b_Ai_33 += m_I
    b_Ai_44 += m_I

    p_A_21 = tl.make_block_ptr(
        A, (T, BT), (H * BT, 1), (i_t * BT + 16, 0), (16, 16), (1, 0)
    )
    p_A_31 = tl.make_block_ptr(
        A, (T, BT), (H * BT, 1), (i_t * BT + 32, 0), (16, 16), (1, 0)
    )
    p_A_32 = tl.make_block_ptr(
        A, (T, BT), (H * BT, 1), (i_t * BT + 32, 16), (16, 16), (1, 0)
    )
    p_A_41 = tl.make_block_ptr(
        A, (T, BT), (H * BT, 1), (i_t * BT + 48, 0), (16, 16), (1, 0)
    )
    p_A_42 = tl.make_block_ptr(
        A, (T, BT), (H * BT, 1), (i_t * BT + 48, 16), (16, 16), (1, 0)
    )
    p_A_43 = tl.make_block_ptr(
        A, (T, BT), (H * BT, 1), (i_t * BT + 48, 32), (16, 16), (1, 0)
    )
    b_A_21 = tl.load(p_A_21, boundary_check=(0, 1)).to(tl.float32)
    b_A_31 = tl.load(p_A_31, boundary_check=(0, 1)).to(tl.float32)
    b_A_32 = tl.load(p_A_32, boundary_check=(0, 1)).to(tl.float32)
    b_A_41 = tl.load(p_A_41, boundary_check=(0, 1)).to(tl.float32)
    b_A_42 = tl.load(p_A_42, boundary_check=(0, 1)).to(tl.float32)
    b_A_43 = tl.load(p_A_43, boundary_check=(0, 1)).to(tl.float32)

    b_Ai_21 = -tl.dot(
        tl.dot(b_Ai_22, b_A_21, input_precision=DOT_PRECISION),
        b_Ai_11,
        input_precision=DOT_PRECISION,
    )
    b_Ai_32 = -tl.dot(
        tl.dot(b_Ai_33, b_A_32, input_precision=DOT_PRECISION),
        b_Ai_22,
        input_precision=DOT_PRECISION,
    )
    b_Ai_43 = -tl.dot(
        tl.dot(b_Ai_44, b_A_43, input_precision=DOT_PRECISION),
        b_Ai_33,
        input_precision=DOT_PRECISION,
    )

    b_Ai_31 = -tl.dot(
        b_Ai_33,
        tl.dot(b_A_31, b_Ai_11, input_precision=DOT_PRECISION)
        + tl.dot(b_A_32, b_Ai_21, input_precision=DOT_PRECISION),
        input_precision=DOT_PRECISION,
    )
    b_Ai_42 = -tl.dot(
        b_Ai_44,
        tl.dot(b_A_42, b_Ai_22, input_precision=DOT_PRECISION)
        + tl.dot(b_A_43, b_Ai_32, input_precision=DOT_PRECISION),
        input_precision=DOT_PRECISION,
    )
    b_Ai_41 = -tl.dot(
        b_Ai_44,
        tl.dot(b_A_41, b_Ai_11, input_precision=DOT_PRECISION)
        + tl.dot(b_A_42, b_Ai_21, input_precision=DOT_PRECISION)
        + tl.dot(b_A_43, b_Ai_31, input_precision=DOT_PRECISION),
        input_precision=DOT_PRECISION,
    )

    p_Ai_11 = tl.make_block_ptr(
        Ai, (T, BT), (H * BT, 1), (i_t * BT, 0), (16, 16), (1, 0)
    )
    p_Ai_22 = tl.make_block_ptr(
        Ai, (T, BT), (H * BT, 1), (i_t * BT + 16, 16), (16, 16), (1, 0)
    )
    p_Ai_33 = tl.make_block_ptr(
        Ai, (T, BT), (H * BT, 1), (i_t * BT + 32, 32), (16, 16), (1, 0)
    )
    p_Ai_44 = tl.make_block_ptr(
        Ai, (T, BT), (H * BT, 1), (i_t * BT + 48, 48), (16, 16), (1, 0)
    )
    p_Ai_21 = tl.make_block_ptr(
        Ai, (T, BT), (H * BT, 1), (i_t * BT + 16, 0), (16, 16), (1, 0)
    )
    p_Ai_31 = tl.make_block_ptr(
        Ai, (T, BT), (H * BT, 1), (i_t * BT + 32, 0), (16, 16), (1, 0)
    )
    p_Ai_32 = tl.make_block_ptr(
        Ai, (T, BT), (H * BT, 1), (i_t * BT + 32, 16), (16, 16), (1, 0)
    )
    p_Ai_41 = tl.make_block_ptr(
        Ai, (T, BT), (H * BT, 1), (i_t * BT + 48, 0), (16, 16), (1, 0)
    )
    p_Ai_42 = tl.make_block_ptr(
        Ai, (T, BT), (H * BT, 1), (i_t * BT + 48, 16), (16, 16), (1, 0)
    )
    p_Ai_43 = tl.make_block_ptr(
        Ai, (T, BT), (H * BT, 1), (i_t * BT + 48, 32), (16, 16), (1, 0)
    )
    tl.store(
        p_Ai_11,
        b_Ai_11.to(p_Ai_11.dtype.element_ty, fp_downcast_rounding="rtne"),
        boundary_check=(0, 1),
    )
    tl.store(
        p_Ai_22,
        b_Ai_22.to(p_Ai_22.dtype.element_ty, fp_downcast_rounding="rtne"),
        boundary_check=(0, 1),
    )
    tl.store(
        p_Ai_33,
        b_Ai_33.to(p_Ai_33.dtype.element_ty, fp_downcast_rounding="rtne"),
        boundary_check=(0, 1),
    )
    tl.store(
        p_Ai_44,
        b_Ai_44.to(p_Ai_44.dtype.element_ty, fp_downcast_rounding="rtne"),
        boundary_check=(0, 1),
    )
    tl.store(
        p_Ai_21,
        b_Ai_21.to(p_Ai_21.dtype.element_ty, fp_downcast_rounding="rtne"),
        boundary_check=(0, 1),
    )
    tl.store(
        p_Ai_31,
        b_Ai_31.to(p_Ai_31.dtype.element_ty, fp_downcast_rounding="rtne"),
        boundary_check=(0, 1),
    )
    tl.store(
        p_Ai_32,
        b_Ai_32.to(p_Ai_32.dtype.element_ty, fp_downcast_rounding="rtne"),
        boundary_check=(0, 1),
    )
    tl.store(
        p_Ai_41,
        b_Ai_41.to(p_Ai_41.dtype.element_ty, fp_downcast_rounding="rtne"),
        boundary_check=(0, 1),
    )
    tl.store(
        p_Ai_42,
        b_Ai_42.to(p_Ai_42.dtype.element_ty, fp_downcast_rounding="rtne"),
        boundary_check=(0, 1),
    )
    tl.store(
        p_Ai_43,
        b_Ai_43.to(p_Ai_43.dtype.element_ty, fp_downcast_rounding="rtne"),
        boundary_check=(0, 1),
    )


@triton.jit(do_not_specialize=["T"])
def _sm100_solve_tril_16_parallel_kernel(
    A_ptr,
    Ai16_ptr,
    cu_seqlens,
    chunk_indices,
    T,
    H: tl.constexpr,
    BT: tl.constexpr,
    IS_VARLEN: tl.constexpr,
):
    """4x-parallel single-warp 16x16 diagonal block unit-lower-triangular inverse."""
    i_blk = tl.program_id(0).to(tl.int64)
    i_bh = tl.program_id(1).to(tl.int64)
    i_c = i_blk // 4
    sub = i_blk % 4
    i_b, i_h = i_bh // H, i_bh % H
    if IS_VARLEN:
        i_n = tl.load(chunk_indices + i_c * 2).to(tl.int32)
        i_t = tl.load(chunk_indices + i_c * 2 + 1).to(tl.int32)
        bos = tl.load(cu_seqlens + i_n).to(tl.int64)
        eos = tl.load(cu_seqlens + i_n + 1).to(tl.int64)
        T = (eos - bos).to(tl.int32)
    else:
        i_t = i_c.to(tl.int32)
        bos = i_b * T

    r0 = i_t * BT + sub.to(tl.int32) * 16
    if r0 >= T:
        return

    c0 = sub.to(tl.int32) * 16
    o_i = tl.arange(0, 16)
    m_A = o_i[:, None] > o_i[None, :]
    m_I = o_i[:, None] == o_i[None, :]

    A = A_ptr + (bos * H + i_h) * BT
    Ai16 = Ai16_ptr + (bos * H + i_h) * 16

    p_A = tl.make_block_ptr(A, (T, BT), (H * BT, 1), (r0, c0), (16, 16), (1, 0))
    b_Ai = -tl.where(m_A, tl.load(p_A, boundary_check=(0, 1)).to(tl.float32), 0.0)

    n_valid = tl.minimum(16, T - r0)
    for i in range(2, n_valid):
        b_a = -tl.load(A + (r0 + i).to(tl.int64) * H * BT + c0 + o_i)
        b_a += tl.sum(b_a[:, None] * b_Ai, 0)
        b_Ai = tl.where((o_i == i)[:, None], b_a, b_Ai)
    b_Ai += m_I

    p_Ai = tl.make_block_ptr(Ai16, (T, 16), (H * 16, 1), (r0, 0), (16, 16), (1, 0))
    tl.store(p_Ai, b_Ai, boundary_check=(0, 1))


@triton.jit(do_not_specialize=["T"])
def _sm100_merge_64_from_ai16_ieee_kernel(
    A_ptr,
    Ai16_ptr,
    Ai_ptr,
    cu_seqlens,
    chunk_indices,
    T,
    H: tl.constexpr,
    BT: tl.constexpr,
    IS_VARLEN: tl.constexpr,
    DOT_PRECISION: tl.constexpr,
):
    """High-occupancy 16x16 -> 64x64 Schur merge writing upper zero tiles directly."""
    i_t_in = tl.program_id(0).to(tl.int64)
    i_bh = tl.program_id(1).to(tl.int64)
    i_b, i_h = i_bh // H, i_bh % H
    if IS_VARLEN:
        i_n = tl.load(chunk_indices + i_t_in * 2).to(tl.int32)
        i_t = tl.load(chunk_indices + i_t_in * 2 + 1).to(tl.int32)
        bos = tl.load(cu_seqlens + i_n).to(tl.int64)
        eos = tl.load(cu_seqlens + i_n + 1).to(tl.int64)
        T = (eos - bos).to(tl.int32)
    else:
        i_t = i_t_in.to(tl.int32)
        bos = i_b * T

    A = A_ptr + (bos * H + i_h) * BT
    Ai16 = Ai16_ptr + (bos * H + i_h) * 16
    Ai = Ai_ptr + (bos * H + i_h) * BT
    out_ty = Ai_ptr.dtype.element_ty
    z16 = tl.zeros((16, 16), dtype=out_ty)

    r0 = i_t * BT
    b_Ai_11 = tl.load(
        tl.make_block_ptr(Ai16, (T, 16), (H * 16, 1), (r0, 0), (16, 16), (1, 0)),
        boundary_check=(0, 1),
    ).to(tl.float32)
    tl.store(
        tl.make_block_ptr(Ai, (T, BT), (H * BT, 1), (r0, 0), (16, 16), (1, 0)),
        b_Ai_11.to(out_ty, fp_downcast_rounding="rtne"),
        boundary_check=(0, 1),
    )
    tl.store(tl.make_block_ptr(Ai, (T, BT), (H * BT, 1), (r0, 16), (16, 16), (1, 0)), z16, boundary_check=(0, 1))
    tl.store(tl.make_block_ptr(Ai, (T, BT), (H * BT, 1), (r0, 32), (16, 16), (1, 0)), z16, boundary_check=(0, 1))
    tl.store(tl.make_block_ptr(Ai, (T, BT), (H * BT, 1), (r0, 48), (16, 16), (1, 0)), z16, boundary_check=(0, 1))

    if r0 + 16 < T:
        b_Ai_22 = tl.load(
            tl.make_block_ptr(Ai16, (T, 16), (H * 16, 1), (r0 + 16, 0), (16, 16), (1, 0)),
            boundary_check=(0, 1),
        ).to(tl.float32)
        b_A_21 = tl.load(
            tl.make_block_ptr(A, (T, BT), (H * BT, 1), (r0 + 16, 0), (16, 16), (1, 0)),
            boundary_check=(0, 1),
        ).to(tl.float32)
        b_Ai_21 = -tl.dot(
            tl.dot(b_Ai_22, b_A_21, input_precision=DOT_PRECISION),
            b_Ai_11,
            input_precision=DOT_PRECISION,
        )
        tl.store(
            tl.make_block_ptr(Ai, (T, BT), (H * BT, 1), (r0 + 16, 0), (16, 16), (1, 0)),
            b_Ai_21.to(out_ty, fp_downcast_rounding="rtne"),
            boundary_check=(0, 1),
        )
        tl.store(
            tl.make_block_ptr(Ai, (T, BT), (H * BT, 1), (r0 + 16, 16), (16, 16), (1, 0)),
            b_Ai_22.to(out_ty, fp_downcast_rounding="rtne"),
            boundary_check=(0, 1),
        )
        tl.store(tl.make_block_ptr(Ai, (T, BT), (H * BT, 1), (r0 + 16, 32), (16, 16), (1, 0)), z16, boundary_check=(0, 1))
        tl.store(tl.make_block_ptr(Ai, (T, BT), (H * BT, 1), (r0 + 16, 48), (16, 16), (1, 0)), z16, boundary_check=(0, 1))

        if r0 + 32 < T:
            b_Ai_33 = tl.load(
                tl.make_block_ptr(Ai16, (T, 16), (H * 16, 1), (r0 + 32, 0), (16, 16), (1, 0)),
                boundary_check=(0, 1),
            ).to(tl.float32)
            b_A_31 = tl.load(
                tl.make_block_ptr(A, (T, BT), (H * BT, 1), (r0 + 32, 0), (16, 16), (1, 0)),
                boundary_check=(0, 1),
            ).to(tl.float32)
            b_A_32 = tl.load(
                tl.make_block_ptr(A, (T, BT), (H * BT, 1), (r0 + 32, 16), (16, 16), (1, 0)),
                boundary_check=(0, 1),
            ).to(tl.float32)
            b_Ai_32 = -tl.dot(
                tl.dot(b_Ai_33, b_A_32, input_precision=DOT_PRECISION),
                b_Ai_22,
                input_precision=DOT_PRECISION,
            )
            b_Ai_31 = -tl.dot(
                b_Ai_33,
                tl.dot(b_A_31, b_Ai_11, input_precision=DOT_PRECISION)
                + tl.dot(b_A_32, b_Ai_21, input_precision=DOT_PRECISION),
                input_precision=DOT_PRECISION,
            )
            tl.store(
                tl.make_block_ptr(Ai, (T, BT), (H * BT, 1), (r0 + 32, 0), (16, 16), (1, 0)),
                b_Ai_31.to(out_ty, fp_downcast_rounding="rtne"),
                boundary_check=(0, 1),
            )
            tl.store(
                tl.make_block_ptr(Ai, (T, BT), (H * BT, 1), (r0 + 32, 16), (16, 16), (1, 0)),
                b_Ai_32.to(out_ty, fp_downcast_rounding="rtne"),
                boundary_check=(0, 1),
            )
            tl.store(
                tl.make_block_ptr(Ai, (T, BT), (H * BT, 1), (r0 + 32, 32), (16, 16), (1, 0)),
                b_Ai_33.to(out_ty, fp_downcast_rounding="rtne"),
                boundary_check=(0, 1),
            )
            tl.store(tl.make_block_ptr(Ai, (T, BT), (H * BT, 1), (r0 + 32, 48), (16, 16), (1, 0)), z16, boundary_check=(0, 1))

            if r0 + 48 < T:
                b_Ai_44 = tl.load(
                    tl.make_block_ptr(Ai16, (T, 16), (H * 16, 1), (r0 + 48, 0), (16, 16), (1, 0)),
                    boundary_check=(0, 1),
                ).to(tl.float32)
                b_A_41 = tl.load(
                    tl.make_block_ptr(A, (T, BT), (H * BT, 1), (r0 + 48, 0), (16, 16), (1, 0)),
                    boundary_check=(0, 1),
                ).to(tl.float32)
                b_A_42 = tl.load(
                    tl.make_block_ptr(A, (T, BT), (H * BT, 1), (r0 + 48, 16), (16, 16), (1, 0)),
                    boundary_check=(0, 1),
                ).to(tl.float32)
                b_A_43 = tl.load(
                    tl.make_block_ptr(A, (T, BT), (H * BT, 1), (r0 + 48, 32), (16, 16), (1, 0)),
                    boundary_check=(0, 1),
                ).to(tl.float32)
                b_Ai_43 = -tl.dot(
                    tl.dot(b_Ai_44, b_A_43, input_precision=DOT_PRECISION),
                    b_Ai_33,
                    input_precision=DOT_PRECISION,
                )
                b_Ai_42 = -tl.dot(
                    b_Ai_44,
                    tl.dot(b_A_42, b_Ai_22, input_precision=DOT_PRECISION)
                    + tl.dot(b_A_43, b_Ai_32, input_precision=DOT_PRECISION),
                    input_precision=DOT_PRECISION,
                )
                b_Ai_41 = -tl.dot(
                    b_Ai_44,
                    tl.dot(b_A_41, b_Ai_11, input_precision=DOT_PRECISION)
                    + tl.dot(b_A_42, b_Ai_21, input_precision=DOT_PRECISION)
                    + tl.dot(b_A_43, b_Ai_31, input_precision=DOT_PRECISION),
                    input_precision=DOT_PRECISION,
                )
                tl.store(
                    tl.make_block_ptr(Ai, (T, BT), (H * BT, 1), (r0 + 48, 0), (16, 16), (1, 0)),
                    b_Ai_41.to(out_ty, fp_downcast_rounding="rtne"),
                    boundary_check=(0, 1),
                )
                tl.store(
                    tl.make_block_ptr(Ai, (T, BT), (H * BT, 1), (r0 + 48, 16), (16, 16), (1, 0)),
                    b_Ai_42.to(out_ty, fp_downcast_rounding="rtne"),
                    boundary_check=(0, 1),
                )
                tl.store(
                    tl.make_block_ptr(Ai, (T, BT), (H * BT, 1), (r0 + 48, 32), (16, 16), (1, 0)),
                    b_Ai_43.to(out_ty, fp_downcast_rounding="rtne"),
                    boundary_check=(0, 1),
                )
                tl.store(
                    tl.make_block_ptr(Ai, (T, BT), (H * BT, 1), (r0 + 48, 48), (16, 16), (1, 0)),
                    b_Ai_44.to(out_ty, fp_downcast_rounding="rtne"),
                    boundary_check=(0, 1),
                )


@input_guard
def solve_tril(
    A: torch.Tensor,
    cu_seqlens: torch.Tensor | None = None,
    chunk_indices: torch.Tensor | None = None,
    output_dtype: torch.dtype = torch.float,
) -> torch.Tensor:
    """
    Compute the inverse of the matrix I + A
    A should be strictly lower triangular, i.e., A.triu() == 0.

    Args:
        A (torch.Tensor):
            [B, T, H, BT], with BT == 64.
        cu_seqlens (torch.Tensor):
            The cumulative sequence lengths of the input tensor. Default: `None`.
        chunk_indices (torch.Tensor):
            Pre-computed chunk indices. Default: `None`.
        output_dtype (torch.dtype):
            The dtype of the output tensor. Default: `torch.float`.
            If `None`, the output dtype will be the same as the input dtype.

    Returns:
        (I + A)^-1 with the same shape as A
    """
    assert A.shape[-1] == 64, f"solve_tril expects BT=64, got {A.shape[-1]}"
    output_dtype = A.dtype if output_dtype is None else output_dtype

    B, T, H, BT = A.shape
    if chunk_indices is None and cu_seqlens is not None:
        chunk_indices = prepare_chunk_indices(cu_seqlens, BT)
    NT = len(chunk_indices) if cu_seqlens is not None else triton.cdiv(T, BT)

    if A.is_cuda and is_sm100(A):
        Ai = torch.empty_like(A, dtype=output_dtype)
        if NT > 0:
            is_varlen = cu_seqlens is not None
            Ai16 = torch.empty((B, T, H, 16), dtype=torch.float32, device=A.device)
            _sm100_solve_tril_16_parallel_kernel[(NT * 4, B * H)](
                A_ptr=A,
                Ai16_ptr=Ai16,
                cu_seqlens=cu_seqlens,
                chunk_indices=chunk_indices,
                T=T,
                H=H,
                BT=BT,
                IS_VARLEN=is_varlen,
                num_warps=1,
                num_stages=2,
            )
            _sm100_merge_64_from_ai16_ieee_kernel[(NT, B * H)](
                A_ptr=A,
                Ai16_ptr=Ai16,
                Ai_ptr=Ai,
                cu_seqlens=cu_seqlens,
                chunk_indices=chunk_indices,
                T=T,
                H=H,
                BT=BT,
                IS_VARLEN=is_varlen,
                DOT_PRECISION=FLA_TRIL_PRECISION,
                num_warps=2,
                num_stages=2,
            )
            del Ai16
        return Ai

    Ai = torch.zeros_like(A, dtype=output_dtype)
    merge_16x16_to_64x64_inverse_kernel[NT, B * H](
        A=A,
        Ai=Ai,
        cu_seqlens=cu_seqlens,
        chunk_indices=chunk_indices,
        T=T,
        H=H,
        BT=BT,
        DOT_PRECISION=FLA_TRIL_PRECISION,
    )
    return Ai
