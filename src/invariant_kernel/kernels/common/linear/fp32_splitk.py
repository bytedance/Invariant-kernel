# Copyright (c) 2026 ByteDance Ltd. and/or its affiliates
# SPDX-License-Identifier: MIT

"""Shared 0-ULP FP32 split-K / serial small-N linear & lossless FP32->BF16x3 Triton kernels.

Strictly acyclic ``kernels/common/`` module unifying the identical fixed-``CHUNK_K``
reduction DAG shared across:
  - DeepSeek-V4.1 compressor linear projections (``kernels/deepseek_v41/compressor.py``)
  - DeepSeek-V4.1 MoE router logits (``kernels/deepseek_v41/router_rope.py``)
  - GLM-5.3 MoE router logits (``kernels/glm5/router_rope.py``)

All three modes preserve exact ``0-ULP`` batch invariance across arbitrary ``M`` and
strict ascending split folding ``0 .. NUM_SPLITS - 1``:
  - ``GEMM_MODE == 0``: BF16 x BF16 -> FP32 Tensor Core (``UMMA_K=16``).
  - ``GEMM_MODE == 1``: BF16 x FP32 -> FP32 via exact lossless ``bf16x3`` weight
    decomposition (``w == w0 + w1 + w2`` with 0.0 reconstruction error), matching
    Mode 0 at 0-ULP when ``w`` is BF16-valued.
  - ``GEMM_MODE == 2``: FP32 x FP32 -> FP32 via exact ``input_precision="ieee"``.

Restricts ``do_not_specialize`` strictly to outer row/element counts (``["M"]`` /
``["n_elem"]``) so inner feature strides retain ``LDG.128``/``STG.128`` vectorization.
"""

from __future__ import annotations

import triton
import triton.language as tl


@triton.jit
def fp32_splitk_k_chunk(
    a_ptr,
    b_ptr,
    om,
    on,
    ok,
    m_mask,
    n_mask,
    base_k,
    s_am,
    s_ak,
    s_bn,
    s_bk,
    K: tl.constexpr,
    BM: tl.constexpr,
    BN: tl.constexpr,
    BK: tl.constexpr,
    CHUNK_K: tl.constexpr,
    GEMM_MODE: tl.constexpr,
):
    """Accumulate one fixed ``CHUNK_K`` K-slice for BF16, bf16x3, or IEEE FP32 linear."""
    acc0 = tl.zeros((BM, BN), dtype=tl.float32)
    if GEMM_MODE == 1:
        acc1 = tl.zeros((BM, BN), dtype=tl.float32)
        acc2 = tl.zeros((BM, BN), dtype=tl.float32)

    for k0 in range(0, CHUNK_K, BK):
        k = base_k + k0 + ok
        k_mask = k < K
        a = tl.load(
            a_ptr + om[:, None] * s_am + k[None, :] * s_ak,
            mask=m_mask[:, None] & k_mask[None, :],
            other=0.0,
        )
        b = tl.load(
            b_ptr + on[None, :] * s_bn + k[:, None] * s_bk,
            mask=n_mask[None, :] & k_mask[:, None],
            other=0.0,
        )
        if GEMM_MODE == 0:
            acc0 = tl.dot(a, b, acc=acc0, out_dtype=tl.float32)
        elif GEMM_MODE == 1:
            b_f32 = b.to(tl.float32)
            b0 = b_f32.to(tl.bfloat16)
            r1 = b_f32 - b0.to(tl.float32)
            b1 = r1.to(tl.bfloat16)
            b2 = (r1 - b1.to(tl.float32)).to(tl.bfloat16)
            acc0 = tl.dot(a, b0, acc=acc0, out_dtype=tl.float32)
            acc1 = tl.dot(a, b1, acc=acc1, out_dtype=tl.float32)
            acc2 = tl.dot(a, b2, acc=acc2, out_dtype=tl.float32)
        else:
            acc0 = tl.dot(
                a.to(tl.float32),
                b.to(tl.float32),
                acc=acc0,
                input_precision="ieee",
                out_dtype=tl.float32,
            )

    if GEMM_MODE == 1:
        return (acc0 + acc1) + acc2
    return acc0


@triton.jit(do_not_specialize=["M"])
def fp32_splitk_linear_kernel(
    a_ptr,
    b_ptr,
    partial_ptr,
    M,
    stride_am,
    stride_ak,
    stride_bn,
    stride_bk,
    N: tl.constexpr,
    K: tl.constexpr,
    BM: tl.constexpr,
    BN: tl.constexpr,
    BK: tl.constexpr,
    CHUNK_K: tl.constexpr,
    GEMM_MODE: tl.constexpr,
) -> None:
    """Compute one fixed ``CHUNK_K`` partial ``[M, N]`` FP32 tile for split ``pid_z``."""
    pid_m = tl.program_id(0).to(tl.int64)
    pid_n = tl.program_id(1).to(tl.int64)
    pid_s = tl.program_id(2).to(tl.int64)

    m_i64 = M + tl.zeros((), dtype=tl.int64)
    s_am = stride_am + tl.zeros((), dtype=tl.int64)
    s_ak = stride_ak + tl.zeros((), dtype=tl.int64)
    s_bn = stride_bn + tl.zeros((), dtype=tl.int64)
    s_bk = stride_bk + tl.zeros((), dtype=tl.int64)

    om = pid_m * BM + tl.arange(0, BM).to(tl.int64)
    on = pid_n * BN + tl.arange(0, BN).to(tl.int64)
    ok = tl.arange(0, BK).to(tl.int64)
    m_mask = om < m_i64
    n_mask = on < N

    acc = fp32_splitk_k_chunk(
        a_ptr,
        b_ptr,
        om,
        on,
        ok,
        m_mask,
        n_mask,
        pid_s * CHUNK_K,
        s_am,
        s_ak,
        s_bn,
        s_bk,
        K=K,
        BM=BM,
        BN=BN,
        BK=BK,
        CHUNK_K=CHUNK_K,
        GEMM_MODE=GEMM_MODE,
    )
    p_base = partial_ptr + pid_s * m_i64 * N + om[:, None] * N + on[None, :]
    tl.store(p_base, acc, mask=m_mask[:, None] & n_mask[None, :])


@triton.jit(do_not_specialize=["M"])
def fp32_splitk_fold_splits_kernel(
    partial_ptr,
    out_ptr,
    M,
    N: tl.constexpr,
    NUM_SPLITS: tl.constexpr,
    BLOCK_ELEMS: tl.constexpr,
) -> None:
    """Fold ``[NUM_SPLITS, M, N]`` FP32 partials in strict ascending split order ``0..S-1``."""
    idx = tl.program_id(0).to(tl.int64) * BLOCK_ELEMS + tl.arange(0, BLOCK_ELEMS).to(tl.int64)
    m_i64 = M + tl.zeros((), dtype=tl.int64)
    total_elems = m_i64 * N
    mask = idx < total_elems

    acc = tl.zeros((BLOCK_ELEMS,), dtype=tl.float32)
    for s in tl.static_range(NUM_SPLITS):
        val = tl.load(partial_ptr + s * total_elems + idx, mask=mask, other=0.0)
        acc = acc + val
    tl.store(out_ptr + idx, acc.to(out_ptr.dtype.element_ty), mask=mask)


@triton.jit(do_not_specialize=["M"])
def fp32_serial_linear_kernel(
    a_ptr,
    b_ptr,
    out_ptr,
    M,
    stride_am,
    stride_ak,
    stride_bn,
    stride_bk,
    N: tl.constexpr,
    K: tl.constexpr,
    BM: tl.constexpr,
    BN: tl.constexpr,
    BK: tl.constexpr,
    CHUNK_K: tl.constexpr,
    NUM_SPLITS: tl.constexpr,
    GEMM_MODE: tl.constexpr,
) -> None:
    """Single-launch in-CTA fixed-split linear (0-ULP identical to split-K + fold)."""
    pid_m = tl.program_id(0).to(tl.int64)
    pid_n = tl.program_id(1).to(tl.int64)

    m_i64 = M + tl.zeros((), dtype=tl.int64)
    s_am = stride_am + tl.zeros((), dtype=tl.int64)
    s_ak = stride_ak + tl.zeros((), dtype=tl.int64)
    s_bn = stride_bn + tl.zeros((), dtype=tl.int64)
    s_bk = stride_bk + tl.zeros((), dtype=tl.int64)

    om = pid_m * BM + tl.arange(0, BM).to(tl.int64)
    on = pid_n * BN + tl.arange(0, BN).to(tl.int64)
    ok = tl.arange(0, BK).to(tl.int64)
    m_mask = om < m_i64
    n_mask = on < N

    total = tl.zeros((BM, BN), dtype=tl.float32)
    for s in tl.static_range(NUM_SPLITS):
        acc = fp32_splitk_k_chunk(
            a_ptr,
            b_ptr,
            om,
            on,
            ok,
            m_mask,
            n_mask,
            s * CHUNK_K,
            s_am,
            s_ak,
            s_bn,
            s_bk,
            K=K,
            BM=BM,
            BN=BN,
            BK=BK,
            CHUNK_K=CHUNK_K,
            GEMM_MODE=GEMM_MODE,
        )
        total = total + acc

    tl.store(
        out_ptr + om[:, None] * N + on[None, :],
        total.to(out_ptr.dtype.element_ty),
        mask=m_mask[:, None] & n_mask[None, :],
    )


@triton.jit(do_not_specialize=["n_elem"])
def decompose_fp32_to_bf16x3_kernel(
    w_ptr,
    w0_ptr,
    w1_ptr,
    w2_ptr,
    n_elem,
    BLOCK: tl.constexpr,
) -> None:
    """Lossless FP32 -> 3x BF16 decomposition (``w == w0 + w1 + w2``, 0-ULP vs inline bf16x3)."""
    pid = tl.program_id(0).to(tl.int64)
    offs = pid * BLOCK + tl.arange(0, BLOCK).to(tl.int64)
    n_i64 = n_elem + tl.zeros((), dtype=tl.int64)
    mask = offs < n_i64
    wf = tl.load(w_ptr + offs, mask=mask, other=0.0).to(tl.float32)
    b0 = wf.to(tl.bfloat16)
    r1 = wf - b0.to(tl.float32)
    b1 = r1.to(tl.bfloat16)
    b2 = (r1 - b1.to(tl.float32)).to(tl.bfloat16)
    tl.store(w0_ptr + offs, b0, mask=mask)
    tl.store(w1_ptr + offs, b1, mask=mask)
    tl.store(w2_ptr + offs, b2, mask=mask)


@triton.jit(do_not_specialize=["M"])
def fp32_splitk_fused_linear_kernel(
    a_ptr,
    b_ptr,
    partial_ptr,
    locks_ptr,
    out_ptr,
    M,
    stride_am,
    stride_ak,
    stride_bn,
    stride_bk,
    N: tl.constexpr,
    K: tl.constexpr,
    BM: tl.constexpr,
    BN: tl.constexpr,
    BK: tl.constexpr,
    CHUNK_K: tl.constexpr,
    NUM_SPLITS: tl.constexpr,
    GEMM_MODE: tl.constexpr,
) -> None:
    """Single-launch split-K linear fusing ascending ``0..S-1`` fold via atomic arrival counter.

    Caller passes zero-initialized ``locks_ptr`` of length ``ceil(M/BM) * ceil(N/BN)``; the last
    arriving split resets its lock to 0 so repeated same-stream / CUDA-Graph calls stay zero-cost.
    """
    pid_m = tl.program_id(0).to(tl.int64)
    pid_n = tl.program_id(1).to(tl.int64)
    pid_s = tl.program_id(2).to(tl.int64)

    m_i64 = M + tl.zeros((), dtype=tl.int64)
    s_am = stride_am + tl.zeros((), dtype=tl.int64)
    s_ak = stride_ak + tl.zeros((), dtype=tl.int64)
    s_bn = stride_bn + tl.zeros((), dtype=tl.int64)
    s_bk = stride_bk + tl.zeros((), dtype=tl.int64)

    om = pid_m * BM + tl.arange(0, BM).to(tl.int64)
    on = pid_n * BN + tl.arange(0, BN).to(tl.int64)
    ok = tl.arange(0, BK).to(tl.int64)
    m_mask = om < m_i64
    n_mask = on < N
    mn_mask = m_mask[:, None] & n_mask[None, :]

    acc = fp32_splitk_k_chunk(
        a_ptr,
        b_ptr,
        om,
        on,
        ok,
        m_mask,
        n_mask,
        pid_s * CHUNK_K,
        s_am,
        s_ak,
        s_bn,
        s_bk,
        K=K,
        BM=BM,
        BN=BN,
        BK=BK,
        CHUNK_K=CHUNK_K,
        GEMM_MODE=GEMM_MODE,
    )
    stride_s = m_i64 * N
    tile_off = om[:, None] * N + on[None, :]
    tl.store(partial_ptr + pid_s * stride_s + tile_off, acc, mask=mn_mask)
    tile_id = pid_m * ((N + BN - 1) // BN) + pid_n
    prev = tl.atomic_add(locks_ptr + tile_id, 1, sem="acq_rel")
    if prev == NUM_SPLITS - 1:
        tl.store(locks_ptr + tile_id, 0)
        total = tl.zeros((BM, BN), dtype=tl.float32)
        for s in tl.static_range(NUM_SPLITS):
            val = tl.load(partial_ptr + s * stride_s + tile_off, mask=mn_mask, other=0.0, cache_modifier=".cg")
            total = total + val
        tl.store(out_ptr + tile_off, total.to(out_ptr.dtype.element_ty), mask=mn_mask)


__all__ = [
    "decompose_fp32_to_bf16x3_kernel",
    "fp32_serial_linear_kernel",
    "fp32_splitk_fold_splits_kernel",
    "fp32_splitk_fused_linear_kernel",
    "fp32_splitk_k_chunk",
    "fp32_splitk_linear_kernel",
]
