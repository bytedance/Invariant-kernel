# Copyright (c) 2026 ByteDance Ltd. and/or its affiliates
# SPDX-License-Identifier: MIT

"""0-ULP Two-Level Lightning Indexer kernels for DeepSeek-V4.1-Flash on SM100.

Implements bitwise-identical (``P == D == F`` and ``TP=1 == TP=2 == TP=4 == TP=8``,
``diff_bits == 0``) two-level Lightning Indexer scoring, candidate-block filtering,
deterministic Top-K selection, paged K-cache writes, SM100 backward for optional
``dsa_indexer_loss``, and ``uint16`` Pass-2 activation-checkpointing skip:

Fixed 0-ULP arithmetic contract (identical for every visible ``(i, j)`` with
``0 <= j < n_vis[i]`` regardless of batch size, neighbor requests, chunk splits,
page layout, TP degree, or KV length):

1. ``dot[i, h, j] = sum_{d=0..127} q[i, h, d] * k[j, d]`` in FP32 using fixed
   ``K = 16`` sequential Tensor Core accumulation (SM100 ``tcgen05.mma`` with
   ``CtaGroup.ONE``, bit-identical across ``BN = 32 / 64 / 128 / 256``,
   ``H_local in {4, 8, 16, 32}``, contiguous, paged, candidate-filtered, and
   Triton ``tl.dot`` fallback).
2. ``a[i, h, j] = max(0.0, dot[i, h, j] * sm_scale)`` in FP32 (default
   ``sm_scale = 1.0`` because ``weights`` carries ``128**-0.5 * 32**-0.5 = 1/64``).
   ``t[i, h, j] = mul_rn(weights_eff[i, h], a[i, h, j])`` if ``a > 0.0`` else ``+0.0``.
3. **Canonical 8-leaf binary-tree head-group reduction (``TP=1 == TP=8`` 0-ULP)**:
   Each of the 8 leaves ``l in 0..7`` owns 4 contiguous heads ``4*l .. 4*l+3``:
   ``leaf[l] = add_rn(add_rn(t[4l], t[4l+1]), add_rn(t[4l+2], t[4l+3]))``,
   folded across leaves via the balanced FP32 binary tree
   ``add_rn(add_rn(add_rn(l0, l1), add_rn(l2, l3)), add_rn(add_rn(l4, l5), add_rn(l6, l7)))``.
   At ``TP=8``, each rank computes 1 leaf (4 heads) and reduces across ranks via
   NVLink ``SymmP2P`` FP32 binary-tree AllReduce (with NCCL ``all_gather`` +
   FP32 binary-tree fallback); at ``TP=1``, the SM100 epilogue replays the exact
   same depth-5 tree in registers with zero extra HBM traffic.
4. **Two-Level Candidate Block Filtering**:
   - Level 1 (Layer 20, ``candidate_source_layer_id=20``): doc-local ``block_size=8``
     block ``amax`` (aligned at each document's ``doc_k_start`` so packed sequences
     never shift block boundaries!), pinning newest partial block
     ``last = (compress_lens - 1) // 8`` to ``+inf`` when ``compress_lens > 0``,
     selecting top ``topk_blocks = 2048`` via deterministic 11-11-10 Radix-Select
     with ``(score desc, block_id asc)`` tie-break -> strictly ascending ``int32``
     compact ``candidate_blocks [T_q, 2048]`` followed by ``-1`` sentinels.
   - Level 2 (Layers 24, 28, 32, 36): SM100 CuTe ``tcgen05`` kernel using native
     ``(8, 64)`` ``K_SW128`` TMA bulk copies to score **ONLY** inside Layer 20's
     ``<= 2048`` candidate blocks (``<= 16,384`` keys max even at 512K context!),
     then Radix-Select ``top_k = 512`` with ascending remap + ``index_offset`` shift
     and trailing ``-1`` sentinels (immune to left-``-1`` sort bugs).
"""

from __future__ import annotations

import contextlib
import math
from pathlib import Path
import threading
from typing import Any, Iterator

import torch
import torch.distributed as dist
import triton
import triton.language as tl

from ..common.arch import is_sm100, sm_count
from ..common.cute_aot_cache import load_or_compile_cute_aot
from ..common.degradation import record_degradation
from ..common.dist_p2p import (
    DEFAULT_SYMM_MAX_BYTES,
    SYMM_NUM_SLOTS,
    SYMM_SIG_BYTES,
    SYMM_SLOT_ALIGN_BYTES,
    SymmP2PPool,
    SymmSlotRing,
    align_up,
    canonical_tree_reduce_kernel,
    p2p_tree_reduce_kernel,
)
from ..common.dummy_buf import get_dummy_out_buf
from ..common.triton_ptx_math import tl_mul_rn

try:
    import cutlass
    import cutlass.cute as cute
    from cutlass import Boolean, Float32, Int32, Int64, Uint32
    from cutlass.cute.nvgpu import OperandMajorMode, cpasync, tcgen05
    import cutlass.pipeline as pipeline
    import cutlass.utils.blackwell_helpers as sm100_utils
    from quack import copy_utils
    from quack.pipeline import PipelineTmaUmma, PipelineUmmaAsync

    from ..common import cute_ptx_math as _ptx_math_mod
    from ..common import cute_ptx_mem as _ptx_mem_mod
    from ..common.cute_ptx_math import (
        add_rn,
        bitcast_f32_to_i32,
        f32_to_ordered_u32,
        max_f32,
        mul_rn,
        shfl_up_s32,
        tcgen05_gemm_zero_init,
    )
    from ..common.cute_ptx_mem import (
        ld_global_v4_f32,
        ld_shared_v4_u32,
        st_global_v4_u32,
    )

    _HAS_SM100_CUTE = True
    _AOT_SOURCES: tuple[Path, ...] = (
        Path(__file__).resolve(),
        Path(_ptx_math_mod.__file__).resolve(),
        Path(_ptx_mem_mod.__file__).resolve(),
    )
except Exception:  # pragma: no cover - CPU / non-CuTe environments
    _HAS_SM100_CUTE = False
    _AOT_SOURCES = (Path(__file__).resolve(),)


# Frozen DeepSeek-V4.1-Flash-1214 indexer architecture constants.
DSV41_INDEX_N_HEADS: int = 32
DSV41_INDEX_HEAD_DIM: int = 128
DSV41_ROPE_HEAD_DIM: int = 64
DSV41_INDEX_TOPK: int = 512
DSV41_INDEX_SOFTMAX_SCALE: float = (128.0**-0.5) * (32.0**-0.5)  # 1/64 == 0.015625 (exact 2^-6)
DSV41_CANDIDATE_SOURCE_LAYER: int = 20
DSV41_CANDIDATE_TOPK_BLOCKS: int = 2048
DSV41_CANDIDATE_BLOCK_SIZE: int = 8
DSV41_INDEX_SOURCE_LAYERS: tuple[int, ...] = (2, 8, 14, 20, 24, 28, 32, 36)
DSV41_INDEX_TP_LEAVES: int = 8
DSV41_SUPPORTED_TP_SIZES: tuple[int, ...] = (1, 2, 4, 8)

# Lossless uint16 storage for in-doc indices (< 65535; -1 maps uniquely to 0xFFFF).
DSV41_INDEXER_UINT16_SENTINEL: int = 0xFFFF
DSV41_INDEXER_UINT16_MAX_SEQ_LEN: int = 65535

# Bounded 208 MiB FP32 transient score slab cap (matching GLM-5 SM100 slabbing).
_SCORE_SLAB_MAX_ELEMS: int = 52 * 1024 * 1024
_CUTE_COMPILE_OPTS: str = "--opt-level 3 --enable-tvm-ffi"

_CACHE_LOCK = threading.Lock()
_COMPILED_CACHE: dict[tuple[Any, ...], Any] = {}
_FP32_P2P_RING_CACHE: dict[tuple[int, int], SymmSlotRing] = {}
_ALL_GATHER_FN = getattr(dist, "all_gather_single", dist.all_gather_into_tensor)


def _next_pow2(x: int) -> int:
    return 1 << (max(1, int(x)) - 1).bit_length()


# ============================================================================
# 1. Triton Metadata, K-Cache Writer, uint16 Packing, & FP32 Tree Reduction
# ============================================================================


@triton.jit
def _triton_upper_bound_cu_seqlens(
    cu_ptr,
    row_i32,
    num_docs,
    mask,
    BLOCK_N: tl.constexpr,
):
    """24-iter GPU binary search over ``cu_ptr[1..num_docs]`` -> smallest ``doc_id`` with ``cu[doc_id+1] > row``."""
    lo = tl.zeros((BLOCK_N,), dtype=tl.int32)
    hi = tl.full((BLOCK_N,), num_docs - 1, dtype=tl.int32)
    for _ in range(24):
        active = lo < hi
        mid = (lo + hi) >> 1
        end_val = tl.load(cu_ptr + (mid + 1).to(tl.int64), mask=mask, other=0).to(tl.int32)
        go_right = active & (end_val <= row_i32)
        lo = tl.where(go_right, mid + 1, lo)
        hi = tl.where(active & (~go_right), mid, hi)
    return lo


@triton.jit(do_not_specialize=["total_tokens", "block_size", "num_blocks"])
def _dsv41_write_k_cache_kernel(
    k_ptr,
    k_cache_ptr,
    slot_mapping_ptr,
    total_tokens,
    block_size,
    stride_k_t,
    stride_k_d,
    stride_c_blk,
    stride_c_tok,
    stride_c_d,
    D_IDX: tl.constexpr,
    BLOCK_D: tl.constexpr,
    BLOCK_R: tl.constexpr,
    num_blocks=-1,
) -> None:
    """Write BF16 indexer keys ``[T, D]`` into paged ``k_cache [num_blocks, block_size, D]``."""
    d_offs = tl.arange(0, BLOCK_D).to(tl.int64)
    d_mask = d_offs < D_IDX
    bs_i64 = block_size + tl.zeros((), dtype=tl.int64)
    max_slots = tl.where(
        num_blocks >= 0,
        (num_blocks + tl.zeros((), dtype=tl.int64)) * bs_i64,
        (1 << 62) + tl.zeros((), dtype=tl.int64),
    )
    s_kt = stride_k_t + tl.zeros((), dtype=tl.int64)
    s_kd = stride_k_d + tl.zeros((), dtype=tl.int64)
    s_cb = stride_c_blk + tl.zeros((), dtype=tl.int64)
    s_ct = stride_c_tok + tl.zeros((), dtype=tl.int64)
    s_cd = stride_c_d + tl.zeros((), dtype=tl.int64)

    rows = tl.program_id(0).to(tl.int64) * BLOCK_R + tl.arange(0, BLOCK_R).to(tl.int64)
    tot_i64 = total_tokens + tl.zeros((), dtype=tl.int64)
    r_mask = rows < tot_i64
    slots = tl.load(slot_mapping_ptr + rows, mask=r_mask, other=-1).to(tl.int64)
    in_cap = (slots >= 0) & (slots < max_slots)
    tl.device_assert(
        in_cap | (slots < 0),
        "dsv41_write_k_cache: slot_mapping exceeds cache capacity",
        mask=r_mask,
    )
    valid = r_mask & in_cap
    blk_idx = tl.where(valid, slots // bs_i64, 0)
    blk_off = tl.where(valid, slots - blk_idx * bs_i64, 0)
    mask2d = valid[:, None] & d_mask[None, :]
    vals = tl.load(
        k_ptr + rows[:, None] * s_kt + d_offs[None, :] * s_kd,
        mask=mask2d,
        other=0.0,
    )
    tl.store(
        k_cache_ptr + blk_idx[:, None] * s_cb + blk_off[:, None] * s_ct + d_offs[None, :] * s_cd,
        vals,
        mask=mask2d,
    )


@triton.jit(do_not_specialize=["t_q", "t_kv", "compress_ratio"])
def _prepare_single_doc_meta_kernel(
    q_pos_ptr,
    doc_k_start_out,
    n_vis_out,
    t_q,
    t_kv,
    compress_ratio,
    HAS_Q_POS: tl.constexpr,
    BLOCK_N: tl.constexpr,
) -> None:
    """Build per-query ``(doc_k_start, n_vis)`` for single-doc contiguous input."""
    pid = tl.program_id(0).to(tl.int64)
    offs = pid * BLOCK_N + tl.arange(0, BLOCK_N).to(tl.int64)
    mask = offs < t_q
    r_i64 = compress_ratio + tl.zeros((), dtype=tl.int64)
    if HAS_Q_POS:
        qp = tl.load(q_pos_ptr + offs, mask=mask, other=-1).to(tl.int64)
    else:
        # Default aligned causal suffix assuming raw query positions end at t_kv * ratio - 1
        qp = (t_kv * r_i64 - t_q) + offs
    nv = tl.minimum(tl.maximum(qp + 1, 0) // r_i64, t_kv)
    tl.store(doc_k_start_out + offs, tl.zeros((BLOCK_N,), dtype=tl.int32), mask=mask)
    tl.store(n_vis_out + offs, nv.to(tl.int32), mask=mask)


@triton.jit(do_not_specialize=["t_q", "num_docs", "compress_ratio"])
def _prepare_varlen_meta_kernel(
    cu_q_ptr,
    cu_k_ptr,
    q_pos_ptr,
    doc_k_start_out,
    n_vis_out,
    t_q,
    num_docs,
    compress_ratio,
    HAS_Q_POS: tl.constexpr,
    BLOCK_N: tl.constexpr,
) -> None:
    """Binary-search ``cu_seqlens_q`` on GPU (zero host sync) to populate ``(doc_k_start, n_vis)``."""
    pid = tl.program_id(0).to(tl.int64)
    offs = pid * BLOCK_N + tl.arange(0, BLOCK_N).to(tl.int64)
    mask = offs < t_q
    row_i32 = offs.to(tl.int32)
    r_i64 = compress_ratio + tl.zeros((), dtype=tl.int64)

    doc_id = _triton_upper_bound_cu_seqlens(cu_q_ptr, row_i32, num_docs, mask, BLOCK_N).to(tl.int64)
    q_s = tl.load(cu_q_ptr + doc_id, mask=mask, other=0).to(tl.int64)
    q_e = tl.load(cu_q_ptr + doc_id + 1, mask=mask, other=0).to(tl.int64)
    k_s = tl.load(cu_k_ptr + doc_id, mask=mask, other=0).to(tl.int64)
    k_e = tl.load(cu_k_ptr + doc_id + 1, mask=mask, other=0).to(tl.int64)
    q_len = tl.maximum(q_e - q_s, 0)
    k_len = tl.maximum(k_e - k_s, 0)
    if HAS_Q_POS:
        qp = tl.load(q_pos_ptr + offs, mask=mask, other=-1).to(tl.int64)
    else:
        qp = (k_len * r_i64 - q_len) + (offs - q_s)
    nv = tl.minimum(tl.maximum(qp + 1, 0) // r_i64, k_len)
    tl.store(doc_k_start_out + offs, k_s.to(tl.int32), mask=mask)
    tl.store(n_vis_out + offs, nv.to(tl.int32), mask=mask)


@triton.jit(do_not_specialize=["t_q", "batch_size", "max_kv", "compress_ratio"])
def _prepare_paged_meta_kernel(
    seq_lens_ptr,
    q_pos_ptr,
    req_ids_in_ptr,
    cu_q_ptr,
    req_id_out,
    n_vis_out,
    t_q,
    batch_size,
    max_kv,
    compress_ratio,
    MODE: tl.constexpr,  # 0: T_q==B, 1: B==1, 2: explicit req_indices, 3: cu_seqlens_q
    HAS_Q_POS: tl.constexpr,
    BLOCK_N: tl.constexpr,
) -> None:
    """Build per-query ``(req_id, n_vis)`` for paged decode/prefill with zero host sync."""
    pid = tl.program_id(0).to(tl.int64)
    offs = pid * BLOCK_N + tl.arange(0, BLOCK_N).to(tl.int64)
    mask = offs < t_q
    r_i64 = compress_ratio + tl.zeros((), dtype=tl.int64)

    if MODE == 0:
        req = offs.to(tl.int32)
        q_local = tl.zeros((BLOCK_N,), dtype=tl.int64)
        q_len = tl.full((BLOCK_N,), 1, dtype=tl.int64)
    elif MODE == 1:
        req = tl.zeros((BLOCK_N,), dtype=tl.int32)
        q_local = offs
        q_len = tl.full((BLOCK_N,), t_q, dtype=tl.int64)
    elif MODE == 2:
        req = tl.load(req_ids_in_ptr + offs, mask=mask, other=0).to(tl.int32)
        q_local = tl.zeros((BLOCK_N,), dtype=tl.int64)
        q_len = tl.full((BLOCK_N,), 1, dtype=tl.int64)
    else:
        row_i32 = offs.to(tl.int32)
        req = _triton_upper_bound_cu_seqlens(cu_q_ptr, row_i32, batch_size, mask, BLOCK_N)
        q_s = tl.load(cu_q_ptr + req.to(tl.int64), mask=mask, other=0).to(tl.int64)
        q_e = tl.load(cu_q_ptr + req.to(tl.int64) + 1, mask=mask, other=0).to(tl.int64)
        q_local = offs - q_s
        q_len = tl.maximum(q_e - q_s, 1)

    safe_req = tl.minimum(tl.maximum(req.to(tl.int64), 0), batch_size - 1)
    valid_req = mask & (req >= 0) & (req < batch_size)
    slen = tl.load(seq_lens_ptr + safe_req, mask=valid_req, other=0).to(tl.int64)
    slen = tl.minimum(tl.maximum(slen, 0), max_kv)

    if HAS_Q_POS:
        qp = tl.load(q_pos_ptr + offs, mask=mask, other=-1).to(tl.int64)
        nv = tl.where(valid_req, tl.minimum(tl.maximum(qp + 1, 0) // r_i64, slen), 0)
    else:
        qp = (slen * r_i64 - q_len) + q_local
        nv = tl.where(valid_req, tl.minimum(tl.maximum(qp + 1, 0) // r_i64, slen), 0)

    tl.store(req_id_out + offs, safe_req.to(tl.int32), mask=mask)
    tl.store(n_vis_out + offs, nv.to(tl.int32), mask=mask)


@triton.jit(do_not_specialize=["t_q", "topk_blocks", "cand_block_size"])
def _prepare_cand_valid_kernel(
    cand_blocks_ptr,
    n_vis_ptr,
    n_cand_valid_out,
    t_q,
    topk_blocks,
    cand_block_size,
    s_cb_row,
    BLOCK_N: tl.constexpr,
) -> None:
    """Compute exact per-query count of valid candidate keys ``n_cand_valid`` with zero host sync.

    Uses 16-iter binary search over each ascending ``candidate_blocks[q]`` row (padded
    with ``-1`` on the right) to locate ``n_cb`` valid blocks, then clips the final
    block against ``n_vis[q]``:
      ``n_cand_valid = (n_cb - 1) * B + min(B, max(0, n_vis - last_blk * B))``.
    """
    pid = tl.program_id(0).to(tl.int64)
    rows = pid * BLOCK_N + tl.arange(0, BLOCK_N).to(tl.int64)
    mask = rows < (t_q + tl.zeros((), dtype=tl.int64))
    scb = s_cb_row + tl.zeros((), dtype=tl.int64)
    tb_i64 = topk_blocks + tl.zeros((), dtype=tl.int64)
    bs_i64 = cand_block_size + tl.zeros((), dtype=tl.int64)

    nv = tl.load(n_vis_ptr + rows, mask=mask, other=0).to(tl.int64)
    nv = tl.maximum(nv, 0)

    # Binary search for first slot c in [0, topk_blocks] where cand_blocks[row, c] < 0
    lo = tl.zeros((BLOCK_N,), dtype=tl.int64)
    hi = tl.full((BLOCK_N,), tb_i64, dtype=tl.int64)
    for _ in range(16):
        active = lo < hi
        mid = (lo + hi) >> 1
        val = tl.load(
            cand_blocks_ptr + rows * scb + mid,
            mask=mask & active & (mid < tb_i64),
            other=-1,
        ).to(tl.int64)
        is_valid = val >= 0
        lo = tl.where(active & is_valid, mid + 1, lo)
        hi = tl.where(active & (~is_valid), mid, hi)

    n_cb = lo
    has_cb = (n_cb > 0) & (nv > 0)
    last_idx = tl.maximum(n_cb - 1, 0)
    last_blk = tl.load(
        cand_blocks_ptr + rows * scb + last_idx,
        mask=mask & has_cb,
        other=0,
    ).to(tl.int64)
    tail = tl.minimum(bs_i64, tl.maximum(nv - last_blk * bs_i64, 0))
    n_valid = tl.where(has_cb, (n_cb - 1) * bs_i64 + tail, 0)
    tl.store(n_cand_valid_out + rows, n_valid.to(tl.int32), mask=mask)


@triton.jit(do_not_specialize=["t_q", "topk_blocks", "cand_block_size"])
def _prepare_cand_split_meta_kernel(
    cand_blocks_ptr,
    n_vis_ptr,
    n_cand_valid_out,
    nv_full_only_out,
    nc_sparse_only_out,
    t_q,
    topk_blocks,
    cand_block_size,
    s_cb_row,
    BLOCK_C: tl.constexpr,
) -> None:
    """Zero-host-sync Level-2 split classifier: ``(n_cand_valid, nv_full_only, nc_sparse_only)``.

    Verifies exact identity ``cand_blocks[row, c] == c`` for all ``c < ceil(n_vis / B)``
    when ``n_cand_valid == n_vis > 0`` so full-prefix rows dispatch to the 8-query-reusing
    ``_Dsv41ScoreContigSm100`` (`BN=256`) while pruned/sparse rows dispatch to
    ``_Dsv41ScoreCandSm100`` (`(8, 64)` K_SW128 TMA) at exact 0-ULP!
    """
    row = tl.program_id(0).to(tl.int64)
    if row >= (t_q + tl.zeros((), dtype=tl.int64)):
        return
    scb = s_cb_row + tl.zeros((), dtype=tl.int64)
    tb_i64 = topk_blocks + tl.zeros((), dtype=tl.int64)
    bs_i64 = cand_block_size + tl.zeros((), dtype=tl.int64)

    nv = tl.load(n_vis_ptr + row).to(tl.int64)
    nv = tl.maximum(nv, 0)

    # 16-iter binary search for first slot c in [0, topk_blocks] where cand_blocks[row, c] < 0
    lo = tl.zeros((), dtype=tl.int64)
    hi = tb_i64
    for _ in range(16):
        active = lo < hi
        mid = (lo + hi) >> 1
        val = tl.load(
            cand_blocks_ptr + row * scb + mid,
            mask=active & (mid < tb_i64),
            other=-1,
        ).to(tl.int64)
        is_valid = val >= 0
        lo = tl.where(active & is_valid, mid + 1, lo)
        hi = tl.where(active & (~is_valid), mid, hi)

    n_cb = lo
    has_cb = (n_cb > 0) & (nv > 0)
    last_idx = tl.maximum(n_cb - 1, 0)
    last_blk = tl.load(
        cand_blocks_ptr + row * scb + last_idx,
        mask=has_cb,
        other=0,
    ).to(tl.int64)
    tail = tl.minimum(bs_i64, tl.maximum(nv - last_blk * bs_i64, 0))
    n_valid = tl.where(has_cb, (n_cb - 1) * bs_i64 + tail, 0)

    # Full-prefix check: only enters loop when n_valid == nv > 0 (pruned rows exit in O(1)!)
    n_blks_expected = (nv + bs_i64 - 1) // bs_i64
    is_full = has_cb & (n_valid == nv) & (n_cb == n_blks_expected) & (last_blk == n_blks_expected - 1)
    if is_full:
        all_match = tl.full((), 1, dtype=tl.int32)
        c_offs_base = tl.arange(0, BLOCK_C).to(tl.int64)
        c0 = tl.zeros((), dtype=tl.int64)
        while c0 < n_cb:
            c_offs = c0 + c_offs_base
            c_mask = c_offs < n_cb
            v = tl.load(
                cand_blocks_ptr + row * scb + c_offs,
                mask=c_mask,
                other=-1,
            ).to(tl.int64)
            mismatch = tl.sum(tl.where(c_mask & (v != c_offs), 1, 0), axis=0)
            all_match = tl.where(mismatch == 0, all_match, 0)
            c0 = c0 + BLOCK_C
        is_full = all_match != 0

    tl.store(n_cand_valid_out + row, n_valid.to(tl.int32))
    tl.store(nv_full_only_out + row, tl.where(is_full, nv, 0).to(tl.int32))
    tl.store(nc_sparse_only_out + row, tl.where(is_full, 0, n_valid).to(tl.int32))


@triton.jit(do_not_specialize=["m_slab", "q_start", "top_k", "max_n_vis", "index_offset"])
def _fill_short_topk_kernel(
    n_vis_ptr,
    out_ptr,
    q_start,
    m_slab,
    top_k,
    max_n_vis,
    index_offset,
    stride_out_row,
    CAUSAL_DIRECT: tl.constexpr,
    BLOCK_K: tl.constexpr,
    DIV_CEIL: tl.constexpr = 1,
) -> None:
    """Fast direct emitter ``[offset .. offset + n_vis - 1, -1, ...]`` when ``n_vis <= top_k``."""
    row_local = tl.program_id(0).to(tl.int64)
    if row_local >= m_slab:
        return
    row_global = q_start + row_local
    if CAUSAL_DIRECT:
        nv = (row_global + 1).to(tl.int32)
    else:
        nv = tl.load(n_vis_ptr + row_global).to(tl.int32)
    nv = tl.maximum(nv, 0)
    if DIV_CEIL > 1:
        nv = tl.where(nv > 0, (nv + DIV_CEIL - 1) // DIV_CEIL, 0)
    if max_n_vis > 0:
        nv = tl.minimum(nv, max_n_vis)
    s_out = stride_out_row + tl.zeros((), dtype=tl.int64)
    base_ptr = out_ptr + row_global * s_out
    offs = tl.arange(0, BLOCK_K)
    for col0 in range(0, top_k, BLOCK_K):
        cols = col0 + offs
        in_k = cols < top_k
        vals = tl.where(cols < nv, cols + index_offset, -1).to(tl.int32)
        tl.store(base_ptr + cols.to(tl.int64), vals, mask=in_k)


@triton.jit(
    do_not_specialize=[
        "m_slab",
        "q_start",
        "block_size",
        "max_blocks",
        "topk_blocks",
    ]
)
def _dsv41_block_amax_pin_kernel(
    scores_ptr,
    n_vis_ptr,
    block_scores_ptr,
    n_vis_blocks_out,
    q_start,
    m_slab,
    s_sc_row,
    s_blk_row,
    block_size,
    max_blocks,
    topk_blocks,
    BLOCK_B: tl.constexpr,
    BLK_SZ: tl.constexpr,
) -> None:
    """Doc-local block ``amax`` over ``BLK_SZ`` slots + pin newest partial block to ``+inf``."""
    row_local = tl.program_id(0).to(tl.int64)
    bt = tl.program_id(1).to(tl.int64)
    if row_local >= m_slab:
        return
    row_global = q_start + row_local
    nv = tl.load(n_vis_ptr + row_global).to(tl.int64)
    nv = tl.maximum(nv, 0)
    bs_i64 = block_size + tl.zeros((), dtype=tl.int64)
    n_blks = tl.where(nv > 0, (nv + bs_i64 - 1) // bs_i64, 0)
    n_blks = tl.minimum(n_blks, max_blocks + tl.zeros((), dtype=tl.int64))
    if bt == 0:
        tl.store(n_vis_blocks_out + row_global, n_blks.to(tl.int32))
    # Rows with n_blks <= topk_blocks are filled O(1) directly in RadixTopk without reading block_scores.
    if n_blks <= 0 or (topk_blocks > 0 and n_blks <= topk_blocks):
        return

    b_base = bt * BLOCK_B
    if b_base >= n_blks:
        return

    last_blk = n_blks - 1
    b_offs = b_base + tl.arange(0, BLOCK_B).to(tl.int64)
    b_mask = b_offs < n_blks

    r_offs = tl.arange(0, BLK_SZ).to(tl.int64)
    j_2d = b_offs[:, None] * bs_i64 + r_offs[None, :]
    j_mask = b_mask[:, None] & (r_offs[None, :] < bs_i64) & (j_2d < nv)

    s_sc = s_sc_row + tl.zeros((), dtype=tl.int64)
    s_bs = s_blk_row + tl.zeros((), dtype=tl.int64)
    vals = tl.load(scores_ptr + row_local * s_sc + j_2d, mask=j_mask, other=float("-inf"))
    b_max = tl.max(vals, axis=1)
    b_out = tl.where(b_offs == last_blk, float("inf"), b_max)
    tl.store(block_scores_ptr + row_local * s_bs + b_offs, b_out, mask=b_mask)


@triton.jit(do_not_specialize=["numel"])
def _pack_topk_int32_to_uint16_kernel(src_ptr, dst_ptr, numel, BLOCK: tl.constexpr) -> None:
    """Pack contiguous int32 indices (``-1 -> 0xFFFF``) into uint16."""
    pid = tl.program_id(0).to(tl.int64)
    n_i64 = numel + tl.zeros((), dtype=tl.int64)
    offs = pid * BLOCK + tl.arange(0, BLOCK).to(tl.int64)
    mask = offs < n_i64
    vals = tl.load(src_ptr + offs, mask=mask, other=-1)
    packed = tl.where(vals < 0, 65535, vals).to(tl.uint16)
    tl.store(dst_ptr + offs, packed, mask=mask)


@triton.jit(do_not_specialize=["numel"])
def _unpack_topk_uint16_to_int32_kernel(src_ptr, dst_ptr, numel, BLOCK: tl.constexpr) -> None:
    """Unpack contiguous uint16 indices (``0xFFFF -> -1``) into int32."""
    pid = tl.program_id(0).to(tl.int64)
    n_i64 = numel + tl.zeros((), dtype=tl.int64)
    offs = pid * BLOCK + tl.arange(0, BLOCK).to(tl.int64)
    mask = offs < n_i64
    vals = tl.load(src_ptr + offs, mask=mask, other=0).to(tl.int32)
    unpacked = tl.where(vals == 65535, -1, vals).to(tl.int32)
    tl.store(dst_ptr + offs, unpacked, mask=mask)


# ---------------------------------------------------------------------------
# Canonical FP32 2/4/8-Leaf Binary-Tree Reduction (Local + NVLink SymmP2P)
# Delegates Triton kernels to ``kernels/common/dist_p2p.py`` (``ROUND_BF16=False``).
# ---------------------------------------------------------------------------


def dsv41_fp32_tree_reduce(
    partials: torch.Tensor,
    *,
    out: torch.Tensor | None = None,
) -> torch.Tensor:
    """Reduce ``partials [num_leaves, ...]`` (``num_leaves in {1, 2, 4, 8}``) in canonical FP32 binary tree.

    Bitwise ``0-ULP`` identical across CPU and GPU, and associative-compatible across
    ``TP=1, 2, 4, 8`` (each rank folds its local contiguous subtree, then cross-rank
    reduction folds the remaining ``tp_size`` roots).
    """
    if partials.ndim < 1:
        raise ValueError(f"partials must have ndim >= 1, got {tuple(partials.shape)}")
    num_leaves = int(partials.shape[0])
    if num_leaves not in DSV41_SUPPORTED_TP_SIZES:
        raise ValueError(
            f"num_leaves must be in {DSV41_SUPPORTED_TP_SIZES}, got {num_leaves}"
        )
    if partials.dtype is not torch.float32:
        raise ValueError(f"partials must be float32, got {partials.dtype}")
    out_shape = partials.shape[1:]
    if out is None:
        out_t = torch.empty(out_shape, device=partials.device, dtype=torch.float32)
    else:
        if tuple(out.shape) != tuple(out_shape) or out.dtype is not torch.float32:
            raise ValueError(f"out must be float32 {tuple(out_shape)}, got {out.dtype} {tuple(out.shape)}")
        out_t = out
    elem_count = int(out_t.numel())
    if elem_count == 0:
        return out_t
    if num_leaves == 1:
        out_t.copy_(partials[0])
        return out_t

    if not partials.is_cuda:
        cur = partials
        while cur.shape[0] > 1:
            cur = cur[0::2] + cur[1::2]
        out_t.copy_(cur[0])
        return out_t

    src = partials if partials.is_contiguous() else partials.contiguous()
    dst = out_t if out_t.is_contiguous() else torch.empty_like(out_t)
    block = 1024
    with torch.cuda.device(src.device):
        canonical_tree_reduce_kernel[(triton.cdiv(elem_count, block),)](
            src,
            dst,
            elem_count,
            elem_count,
            NUM_LEAVES=num_leaves,
            BLOCK=block,
            ROUND_BF16=False,
            num_warps=4,
            enable_fp_fusion=False,
        )
    if dst is not out_t:
        out_t.copy_(dst)
    return out_t


def _get_fp32_p2p_ring(
    group: Any,
    device: torch.device,
    tp_size: int,
    needed_elems: int,
) -> SymmSlotRing | None:
    """Return a reusable 3-slot NVLink P2P ring for FP32 indexer AllReduce, or ``None``."""
    payload_budget = max(0, DEFAULT_SYMM_MAX_BYTES - SYMM_SIG_BYTES)
    max_slot_bytes = (
        payload_budget // (SYMM_NUM_SLOTS * SYMM_SLOT_ALIGN_BYTES)
    ) * SYMM_SLOT_ALIGN_BYTES
    req_bytes = align_up(max(needed_elems * 4, SYMM_SLOT_ALIGN_BYTES), SYMM_SLOT_ALIGN_BYTES)
    slot_bytes = min(max_slot_bytes, req_bytes)
    if slot_bytes < SYMM_SLOT_ALIGN_BYTES:
        return None
    total_bytes = SYMM_NUM_SLOTS * slot_bytes + SYMM_SIG_BYTES
    pool = SymmP2PPool.get_or_create(
        group,
        device,
        total_bytes,
        expected_world_size=tp_size,
        tag="dsv41_idx_fp32",
        max_bytes=DEFAULT_SYMM_MAX_BYTES,
    )
    if pool is None:
        return None
    cache_key = (id(pool), int(pool.generation))
    ring = _FP32_P2P_RING_CACHE.get(cache_key)
    if ring is None or ring.pool is not pool:
        ring = SymmSlotRing(
            pool,
            slot_bytes=slot_bytes,
            sig_bytes=SYMM_SIG_BYTES,
            num_slots=SYMM_NUM_SLOTS,
            max_bytes=DEFAULT_SYMM_MAX_BYTES,
        )
        _FP32_P2P_RING_CACHE[cache_key] = ring
        return ring
    if ring.slot_bytes < slot_bytes:
        if not ring.ensure_layout(slot_bytes, sig_bytes=SYMM_SIG_BYTES):
            return None
        _FP32_P2P_RING_CACHE[(id(pool), int(pool.generation))] = ring
    return ring


def dsv41_fp32_p2p_allreduce(
    local_scores: torch.Tensor,
    *,
    group: Any = None,
    tp_size: int | None = None,
    out: torch.Tensor | None = None,
) -> torch.Tensor:
    """0-ULP topology-invariant FP32 binary-tree AllReduce over NVLink ``SymmP2P`` (NCCL fallback).

    Preserves exact ``TP=1 == TP=2 == TP=4 == TP=8`` bitwise parity for DeepSeek-V4.1
    indexer scores in FP32 with bounded staging memory and CUDA Graph compatibility.
    """
    if local_scores.dtype is not torch.float32:
        raise ValueError(f"local_scores must be float32, got {local_scores.dtype}")
    if group is not None:
        resolved_tp = int(dist.get_world_size(group))
        if tp_size is not None and int(tp_size) != resolved_tp:
            raise ValueError(f"tp_size={tp_size} != group world_size={resolved_tp}")
    elif tp_size is not None:
        resolved_tp = int(tp_size)
    elif dist.is_available() and dist.is_initialized():
        resolved_tp = int(dist.get_world_size())
    else:
        resolved_tp = 1

    if resolved_tp not in DSV41_SUPPORTED_TP_SIZES:
        raise ValueError(
            f"tp_size must be in {DSV41_SUPPORTED_TP_SIZES}, got {resolved_tp}"
        )

    out_t = local_scores if out is None else out
    if resolved_tp == 1 or local_scores.numel() == 0:
        if out is not None and out is not local_scores:
            out.copy_(local_scores)
        return out_t

    elem_count = int(local_scores.numel())
    src_1d = (local_scores if local_scores.is_contiguous() else local_scores.contiguous()).view(-1)
    dst_1d = (
        out_t.view(-1)
        if out_t.is_contiguous()
        else torch.empty((elem_count,), device=local_scores.device, dtype=torch.float32)
    )

    if local_scores.is_cuda:
        is_capturing = torch.cuda.is_current_stream_capturing()
        ring = _get_fp32_p2p_ring(group, local_scores.device, resolved_tp, elem_count)
        if ring is not None:
            chunk_elems = max(1, ring.slot_bytes // 4)
            block = 1024
            with torch.cuda.device(local_scores.device):
                for off in range(0, elem_count, chunk_elems):
                    cur_n = min(chunk_elems, elem_count - off)
                    slot = ring.next_slot(is_capturing=is_capturing)
                    local_buf = ring.local_view(slot, (cur_n,), torch.float32)
                    local_buf.copy_(src_1d[off : off + cur_n])
                    ring.pool.barrier(channel=0)
                    peers = ring.slot_peers_8(slot, torch.float32)
                    p2p_tree_reduce_kernel[(triton.cdiv(cur_n, block),)](
                        peers[0],
                        peers[1],
                        peers[2],
                        peers[3],
                        peers[4],
                        peers[5],
                        peers[6],
                        peers[7],
                        dst_1d[off : off + cur_n],
                        cur_n,
                        TP_SIZE=resolved_tp,
                        BLOCK=block,
                        ROUND_BF16=False,
                        num_warps=4,
                        enable_fp_fusion=False,
                    )
                    if is_capturing:
                        ring.quiesce_graph_slot(channel=1)
            if dst_1d.data_ptr() != out_t.data_ptr():
                out_t.copy_(dst_1d.view_as(out_t))
            return out_t

    # Bounded all_gather + canonical FP32 binary-tree fallback (when P2P unavailable)
    max_chunk_elems = max(1, (20 * 1024 * 1024) // (resolved_tp * 4))
    chunk_n = min(elem_count, max_chunk_elems)
    gathered_buf = torch.empty(
        (resolved_tp, chunk_n), device=local_scores.device, dtype=torch.float32
    )
    for off in range(0, elem_count, chunk_n):
        cur_n = min(chunk_n, elem_count - off)
        g_slice = gathered_buf if cur_n == chunk_n else gathered_buf[:, :cur_n].contiguous()
        _ALL_GATHER_FN(g_slice, src_1d[off : off + cur_n], group=group)
        dsv41_fp32_tree_reduce(g_slice, out=dst_1d[off : off + cur_n])
    if dst_1d.data_ptr() != out_t.data_ptr():
        out_t.copy_(dst_1d.view_as(out_t))
    return out_t


# ============================================================================
# 2. General 0-ULP Triton Score Fallbacks (Contiguous, Paged, Candidate-Filtered)
# ============================================================================


@triton.jit
def _triton_reduce_heads_balanced_tree(
    terms,
    H_PAD: tl.constexpr,
    BLOCK_K: tl.constexpr,
):
    """Exact balanced binary-tree FP32 reduction matching SM100 8-leaf TP tree at 0-ULP."""
    cur = terms  # [BLOCK_K, H_PAD], padded lanes strictly +0.0
    if H_PAD >= 64:
        a, b = tl.split(tl.reshape(cur, (BLOCK_K, 32, 2)))
        cur = a + b
    if H_PAD >= 32:
        a, b = tl.split(tl.reshape(cur, (BLOCK_K, 16, 2)))
        cur = a + b
    if H_PAD >= 16:
        a, b = tl.split(tl.reshape(cur, (BLOCK_K, 8, 2)))
        cur = a + b
    if H_PAD >= 8:
        a, b = tl.split(tl.reshape(cur, (BLOCK_K, 4, 2)))
        cur = a + b
    if H_PAD >= 4:
        a, b = tl.split(tl.reshape(cur, (BLOCK_K, 2, 2)))
        cur = a + b
    a, b = tl.split(cur)
    return a + b


@triton.jit(
    do_not_specialize=[
        "q_start",
        "m_slab",
        "t_kv",
        "top_k",
        "skip_short",
        "sm_scale",
        "weight_scale",
    ]
)
def _dsv41_score_contig_triton_kernel(
    k_ptr,
    q_ptr,
    w_ptr,
    doc_k_start_ptr,
    n_vis_ptr,
    scores_ptr,
    q_start,
    m_slab,
    t_kv,
    top_k,
    skip_short,
    sm_scale,
    weight_scale,
    stride_k_t,
    stride_k_d,
    stride_q_t,
    stride_q_h,
    stride_q_d,
    stride_w_t,
    stride_w_h,
    stride_s_t,
    H_LOCAL: tl.constexpr,
    D_IDX: tl.constexpr,
    H_PAD: tl.constexpr,
    D_PAD: tl.constexpr,
    BLOCK_K: tl.constexpr,
) -> None:
    """0-ULP contiguous score fallback using fixed K=16 dot and balanced binary head tree."""
    row_local = tl.program_id(0).to(tl.int64)
    kt = tl.program_id(1).to(tl.int64)
    if row_local >= m_slab:
        return
    row_global = q_start + row_local
    nv = tl.load(n_vis_ptr + row_global).to(tl.int64)
    if nv <= 0 or (skip_short != 0 and nv <= top_k):
        return
    j_base = kt * BLOCK_K
    if j_base >= nv:
        return

    dk = tl.load(doc_k_start_ptr + row_global).to(tl.int64)
    j_offs = j_base + tl.arange(0, BLOCK_K).to(tl.int64)
    j_mask = j_offs < nv
    k_idx = dk + j_offs
    k_in_bounds = (k_idx >= 0) & (k_idx < t_kv)
    tl.device_assert(
        k_in_bounds,
        "dsv41_score_contig: key index out of bounds",
        mask=j_mask,
    )
    k_valid = j_mask & k_in_bounds
    max_k_idx = tl.maximum(t_kv + tl.zeros((), dtype=tl.int64) - 1, 0)
    safe_k_idx = tl.minimum(tl.maximum(k_idx, 0), max_k_idx)
    d_offs = tl.arange(0, D_PAD).to(tl.int64)
    h_offs = tl.arange(0, H_PAD).to(tl.int64)
    h_mask = h_offs < H_LOCAL

    s_kt = stride_k_t + tl.zeros((), dtype=tl.int64)
    s_kd = stride_k_d + tl.zeros((), dtype=tl.int64)
    s_qt = stride_q_t + tl.zeros((), dtype=tl.int64)
    s_qh = stride_q_h + tl.zeros((), dtype=tl.int64)
    s_qd = stride_q_d + tl.zeros((), dtype=tl.int64)
    s_wt = stride_w_t + tl.zeros((), dtype=tl.int64)
    s_wh = stride_w_h + tl.zeros((), dtype=tl.int64)
    s_st = stride_s_t + tl.zeros((), dtype=tl.int64)

    k_tile = tl.load(
        k_ptr + safe_k_idx[:, None] * s_kt + d_offs[None, :] * s_kd,
        mask=k_valid[:, None] & (d_offs[None, :] < D_IDX),
        other=0.0,
    )
    q_tile = tl.load(
        q_ptr + row_global * s_qt + h_offs[None, :] * s_qh + d_offs[:, None] * s_qd,
        mask=h_mask[None, :] & (d_offs[:, None] < D_IDX),
        other=0.0,
    )
    dots = tl.dot(k_tile, q_tile, out_dtype=tl.float32)  # [BLOCK_K, H_PAD]
    scaled = tl_mul_rn(dots, sm_scale) if sm_scale != 1.0 else dots
    act = tl.maximum(scaled, 0.0)
    w_row = tl.load(w_ptr + row_global * s_wt + h_offs * s_wh, mask=h_mask, other=0.0).to(
        tl.float32
    )
    w_eff = tl_mul_rn(w_row, weight_scale) if weight_scale != 1.0 else w_row
    terms = tl.where((act > 0.0) & h_mask[None, :], tl_mul_rn(w_eff[None, :], act), 0.0)
    acc = _triton_reduce_heads_balanced_tree(terms, H_PAD=H_PAD, BLOCK_K=BLOCK_K)
    tl.store(scores_ptr + row_local * s_st + j_offs, acc, mask=j_mask)


@triton.jit(
    do_not_specialize=[
        "q_start",
        "m_slab",
        "block_size",
        "top_k",
        "skip_short",
        "sm_scale",
        "weight_scale",
        "num_reqs",
        "table_width",
        "num_blocks",
    ]
)
def _dsv41_score_paged_triton_kernel(
    k_cache_ptr,
    q_ptr,
    w_ptr,
    block_table_ptr,
    req_id_ptr,
    n_vis_ptr,
    scores_ptr,
    q_start,
    m_slab,
    block_size,
    top_k,
    skip_short,
    sm_scale,
    weight_scale,
    stride_c_blk,
    stride_c_tok,
    stride_c_d,
    stride_q_t,
    stride_q_h,
    stride_q_d,
    stride_w_t,
    stride_w_h,
    stride_bt_b,
    stride_bt_k,
    stride_s_t,
    H_LOCAL: tl.constexpr,
    D_IDX: tl.constexpr,
    H_PAD: tl.constexpr,
    D_PAD: tl.constexpr,
    BLOCK_K: tl.constexpr,
    num_reqs=-1,
    table_width=-1,
    num_blocks=-1,
) -> None:
    """0-ULP paged score fallback with balanced binary head tree and bounds assertions."""
    row_local = tl.program_id(0).to(tl.int64)
    kt = tl.program_id(1).to(tl.int64)
    if row_local >= m_slab:
        return
    row_global = q_start + row_local
    nv = tl.load(n_vis_ptr + row_global).to(tl.int64)
    if nv <= 0 or (skip_short != 0 and nv <= top_k):
        return
    j_base = kt * BLOCK_K
    if j_base >= nv:
        return

    eff_num_reqs = tl.where(
        num_reqs >= 0,
        num_reqs + tl.zeros((), dtype=tl.int64),
        (1 << 62) + tl.zeros((), dtype=tl.int64),
    )
    eff_table_width = tl.where(
        table_width >= 0,
        table_width + tl.zeros((), dtype=tl.int64),
        (1 << 62) + tl.zeros((), dtype=tl.int64),
    )
    eff_num_blocks = tl.where(
        num_blocks >= 0,
        num_blocks + tl.zeros((), dtype=tl.int64),
        (1 << 62) + tl.zeros((), dtype=tl.int64),
    )

    req_b = tl.load(req_id_ptr + row_global).to(tl.int64)
    req_valid = (req_b >= 0) & (req_b < eff_num_reqs)
    tl.device_assert(req_valid, "dsv41_score_paged: request index out of bounds")
    safe_req = tl.where(req_valid, req_b, 0)

    bs_i64 = block_size + tl.zeros((), dtype=tl.int64)
    j_offs = j_base + tl.arange(0, BLOCK_K).to(tl.int64)
    j_mask = j_offs < nv
    raw_lb = tl.where(j_mask, j_offs // bs_i64, 0)
    lb_in_bounds = (raw_lb >= 0) & (raw_lb < eff_table_width)
    tl.device_assert(
        lb_in_bounds,
        "dsv41_score_paged: logical block index out of bounds",
        mask=req_valid & j_mask,
    )
    lb_valid = req_valid & j_mask & lb_in_bounds
    lb = tl.minimum(tl.maximum(raw_lb, 0), tl.maximum(eff_table_width - 1, 0))
    off = tl.where(j_mask, j_offs - raw_lb * bs_i64, 0)
    s_btb = stride_bt_b + tl.zeros((), dtype=tl.int64)
    s_btk = stride_bt_k + tl.zeros((), dtype=tl.int64)
    raw_pb = tl.load(
        block_table_ptr + safe_req * s_btb + lb * s_btk,
        mask=lb_valid,
        other=-1,
    ).to(tl.int64)
    pb_in_bounds = (raw_pb >= 0) & (raw_pb < eff_num_blocks)
    tl.device_assert(
        pb_in_bounds,
        "dsv41_score_paged: physical block index out of bounds",
        mask=lb_valid,
    )
    pb_valid = lb_valid & pb_in_bounds
    pb = tl.minimum(tl.maximum(raw_pb, 0), tl.maximum(eff_num_blocks - 1, 0))

    d_offs = tl.arange(0, D_PAD).to(tl.int64)
    h_offs = tl.arange(0, H_PAD).to(tl.int64)
    h_mask = h_offs < H_LOCAL

    s_cb = stride_c_blk + tl.zeros((), dtype=tl.int64)
    s_ct = stride_c_tok + tl.zeros((), dtype=tl.int64)
    s_cd = stride_c_d + tl.zeros((), dtype=tl.int64)
    s_qt = stride_q_t + tl.zeros((), dtype=tl.int64)
    s_qh = stride_q_h + tl.zeros((), dtype=tl.int64)
    s_qd = stride_q_d + tl.zeros((), dtype=tl.int64)
    s_wt = stride_w_t + tl.zeros((), dtype=tl.int64)
    s_wh = stride_w_h + tl.zeros((), dtype=tl.int64)
    s_st = stride_s_t + tl.zeros((), dtype=tl.int64)

    k_tile = tl.load(
        k_cache_ptr + pb[:, None] * s_cb + off[:, None] * s_ct + d_offs[None, :] * s_cd,
        mask=pb_valid[:, None] & (d_offs[None, :] < D_IDX),
        other=0.0,
    )
    q_tile = tl.load(
        q_ptr + row_global * s_qt + h_offs[None, :] * s_qh + d_offs[:, None] * s_qd,
        mask=h_mask[None, :] & (d_offs[:, None] < D_IDX),
        other=0.0,
    )
    dots = tl.dot(k_tile, q_tile, out_dtype=tl.float32)
    scaled = tl_mul_rn(dots, sm_scale) if sm_scale != 1.0 else dots
    act = tl.maximum(scaled, 0.0)
    w_row = tl.load(w_ptr + row_global * s_wt + h_offs * s_wh, mask=h_mask, other=0.0).to(
        tl.float32
    )
    w_eff = tl_mul_rn(w_row, weight_scale) if weight_scale != 1.0 else w_row
    terms = tl.where((act > 0.0) & h_mask[None, :], tl_mul_rn(w_eff[None, :], act), 0.0)
    acc = _triton_reduce_heads_balanced_tree(terms, H_PAD=H_PAD, BLOCK_K=BLOCK_K)
    out_scores = tl.where(pb_valid, acc, float("-inf"))
    tl.store(scores_ptr + row_local * s_st + j_offs, out_scores, mask=j_mask)


@triton.jit(
    do_not_specialize=[
        "q_start",
        "m_slab",
        "t_kv",
        "page_size",
        "cand_block_size",
        "topk_blocks",
        "top_k",
        "skip_short",
        "sm_scale",
        "weight_scale",
        "num_reqs",
        "table_width",
        "num_blocks",
    ]
)
def _dsv41_score_cand_triton_kernel(
    k_ptr,
    q_ptr,
    w_ptr,
    cand_blocks_ptr,
    doc_or_req_ptr,
    block_table_ptr,
    n_vis_ptr,
    n_cand_valid_ptr,
    scores_ptr,
    q_start,
    m_slab,
    t_kv,
    page_size,
    cand_block_size,
    topk_blocks,
    top_k,
    skip_short,
    sm_scale,
    weight_scale,
    stride_k_0,
    stride_k_1,
    stride_k_2,
    stride_q_t,
    stride_q_h,
    stride_q_d,
    stride_w_t,
    stride_w_h,
    stride_cb_row,
    stride_bt_b,
    stride_bt_k,
    stride_s_t,
    IS_PAGED: tl.constexpr,
    H_LOCAL: tl.constexpr,
    D_IDX: tl.constexpr,
    H_PAD: tl.constexpr,
    D_PAD: tl.constexpr,
    BLOCK_K: tl.constexpr,
    num_reqs=-1,
    table_width=-1,
    num_blocks=-1,
) -> None:
    """0-ULP unified Level-2 candidate-block-only Triton score fallback (contiguous or paged)."""
    row_local = tl.program_id(0).to(tl.int64)
    ct = tl.program_id(1).to(tl.int64)
    if row_local >= m_slab:
        return
    row_global = q_start + row_local
    n_cv = tl.load(n_cand_valid_ptr + row_global).to(tl.int64)
    if n_cv <= 0 or (skip_short != 0 and n_cv <= top_k):
        return
    s_base = ct * BLOCK_K
    if s_base >= n_cv:
        return

    nv = tl.load(n_vis_ptr + row_global).to(tl.int64)
    cbs_i64 = cand_block_size + tl.zeros((), dtype=tl.int64)
    tb_i64 = topk_blocks + tl.zeros((), dtype=tl.int64)
    scb = stride_cb_row + tl.zeros((), dtype=tl.int64)

    s_offs = s_base + tl.arange(0, BLOCK_K).to(tl.int64)
    s_mask = s_offs < n_cv
    c_idx = tl.where(s_mask, s_offs // cbs_i64, 0)
    r_off = tl.where(s_mask, s_offs - c_idx * cbs_i64, 0)
    c_ok = (c_idx >= 0) & (c_idx < tb_i64)
    tl.device_assert(c_ok, "dsv41_score_cand: candidate block index OOB", mask=s_mask)
    safe_c = tl.minimum(tl.maximum(c_idx, 0), tl.maximum(tb_i64 - 1, 0))
    blk_id = tl.load(
        cand_blocks_ptr + row_global * scb + safe_c,
        mask=s_mask & c_ok,
        other=-1,
    ).to(tl.int64)
    j_doc = blk_id * cbs_i64 + r_off
    j_ok = s_mask & (blk_id >= 0) & (j_doc >= 0) & (j_doc < nv)

    d_offs = tl.arange(0, D_PAD).to(tl.int64)
    h_offs = tl.arange(0, H_PAD).to(tl.int64)
    h_mask = h_offs < H_LOCAL

    if IS_PAGED:
        eff_num_reqs = num_reqs + tl.zeros((), dtype=tl.int64)
        eff_table_width = table_width + tl.zeros((), dtype=tl.int64)
        eff_num_blocks = num_blocks + tl.zeros((), dtype=tl.int64)
        req_b = tl.load(doc_or_req_ptr + row_global).to(tl.int64)
        req_ok = (req_b >= 0) & (req_b < eff_num_reqs)
        tl.device_assert(req_ok, "dsv41_score_cand_paged: req_id OOB")
        safe_req = tl.where(req_ok, req_b, 0)
        ps_i64 = page_size + tl.zeros((), dtype=tl.int64)
        raw_lb = tl.where(j_ok, j_doc // ps_i64, 0)
        lb_ok = (raw_lb >= 0) & (raw_lb < eff_table_width)
        tl.device_assert(lb_ok, "dsv41_score_cand_paged: logical page OOB", mask=req_ok & j_ok)
        lb = tl.minimum(tl.maximum(raw_lb, 0), tl.maximum(eff_table_width - 1, 0))
        p_off = tl.where(j_ok, j_doc - raw_lb * ps_i64, 0)
        s_btb = stride_bt_b + tl.zeros((), dtype=tl.int64)
        s_btk = stride_bt_k + tl.zeros((), dtype=tl.int64)
        raw_pb = tl.load(
            block_table_ptr + safe_req * s_btb + lb * s_btk,
            mask=req_ok & j_ok & lb_ok,
            other=-1,
        ).to(tl.int64)
        pb_ok = (raw_pb >= 0) & (raw_pb < eff_num_blocks)
        tl.device_assert(pb_ok, "dsv41_score_cand_paged: physical page OOB", mask=req_ok & j_ok & lb_ok)
        k_valid = req_ok & j_ok & lb_ok & pb_ok
        pb = tl.minimum(tl.maximum(raw_pb, 0), tl.maximum(eff_num_blocks - 1, 0))
        s_cb = stride_k_0 + tl.zeros((), dtype=tl.int64)
        s_ct = stride_k_1 + tl.zeros((), dtype=tl.int64)
        s_cd = stride_k_2 + tl.zeros((), dtype=tl.int64)
        k_tile = tl.load(
            k_ptr + pb[:, None] * s_cb + p_off[:, None] * s_ct + d_offs[None, :] * s_cd,
            mask=k_valid[:, None] & (d_offs[None, :] < D_IDX),
            other=0.0,
        )
    else:
        dk = tl.load(doc_or_req_ptr + row_global).to(tl.int64)
        k_idx = dk + j_doc
        k_in = (k_idx >= 0) & (k_idx < (t_kv + tl.zeros((), dtype=tl.int64)))
        tl.device_assert(k_in, "dsv41_score_cand_contig: key index OOB", mask=j_ok)
        k_valid = j_ok & k_in
        safe_k = tl.minimum(tl.maximum(k_idx, 0), tl.maximum(t_kv + tl.zeros((), dtype=tl.int64) - 1, 0))
        s_kt = stride_k_0 + tl.zeros((), dtype=tl.int64)
        s_kd = stride_k_1 + tl.zeros((), dtype=tl.int64)
        k_tile = tl.load(
            k_ptr + safe_k[:, None] * s_kt + d_offs[None, :] * s_kd,
            mask=k_valid[:, None] & (d_offs[None, :] < D_IDX),
            other=0.0,
        )

    s_qt = stride_q_t + tl.zeros((), dtype=tl.int64)
    s_qh = stride_q_h + tl.zeros((), dtype=tl.int64)
    s_qd = stride_q_d + tl.zeros((), dtype=tl.int64)
    s_wt = stride_w_t + tl.zeros((), dtype=tl.int64)
    s_wh = stride_w_h + tl.zeros((), dtype=tl.int64)
    s_st = stride_s_t + tl.zeros((), dtype=tl.int64)

    q_tile = tl.load(
        q_ptr + row_global * s_qt + h_offs[None, :] * s_qh + d_offs[:, None] * s_qd,
        mask=h_mask[None, :] & (d_offs[:, None] < D_IDX),
        other=0.0,
    )
    dots = tl.dot(k_tile, q_tile, out_dtype=tl.float32)
    scaled = tl_mul_rn(dots, sm_scale) if sm_scale != 1.0 else dots
    act = tl.maximum(scaled, 0.0)
    w_row = tl.load(w_ptr + row_global * s_wt + h_offs * s_wh, mask=h_mask, other=0.0).to(
        tl.float32
    )
    w_eff = tl_mul_rn(w_row, weight_scale) if weight_scale != 1.0 else w_row
    terms = tl.where((act > 0.0) & h_mask[None, :], tl_mul_rn(w_eff[None, :], act), 0.0)
    acc = _triton_reduce_heads_balanced_tree(terms, H_PAD=H_PAD, BLOCK_K=BLOCK_K)
    out_sc = tl.where(k_valid, acc, float("-inf"))
    tl.store(scores_ptr + row_local * s_st + s_offs, out_sc, mask=s_mask)


# ============================================================================
# 3. SM100 CuTe DSL tcgen05 Score & 11-11-10 Deterministic Radix-Select Kernels
# ============================================================================

if _HAS_SM100_CUTE:

    @cute.jit
    def _cute_reduce_4heads(
        rDot,
        rW,
        dot_off: cutlass.Constexpr[int],
        w_off: cutlass.Constexpr[int],
        sm_scale: Float32,
        weight_scale: Float32,
        apply_sm_scale: cutlass.Constexpr[bool],
        apply_w_scale: cutlass.Constexpr[bool],
    ) -> Float32:
        """Exact 4-head leaf balanced reduction: ``add_rn(add_rn(t0, t1), add_rn(t2, t3))``."""
        zero_f = Float32(0.0)
        d0 = mul_rn(rDot[dot_off + 0], sm_scale) if cutlass.const_expr(apply_sm_scale) else rDot[dot_off + 0]
        d1 = mul_rn(rDot[dot_off + 1], sm_scale) if cutlass.const_expr(apply_sm_scale) else rDot[dot_off + 1]
        d2 = mul_rn(rDot[dot_off + 2], sm_scale) if cutlass.const_expr(apply_sm_scale) else rDot[dot_off + 2]
        d3 = mul_rn(rDot[dot_off + 3], sm_scale) if cutlass.const_expr(apply_sm_scale) else rDot[dot_off + 3]
        a0 = max_f32(d0, zero_f)
        a1 = max_f32(d1, zero_f)
        a2 = max_f32(d2, zero_f)
        a3 = max_f32(d3, zero_f)
        w0 = mul_rn(rW[w_off + 0], weight_scale) if cutlass.const_expr(apply_w_scale) else rW[w_off + 0]
        w1 = mul_rn(rW[w_off + 1], weight_scale) if cutlass.const_expr(apply_w_scale) else rW[w_off + 1]
        w2 = mul_rn(rW[w_off + 2], weight_scale) if cutlass.const_expr(apply_w_scale) else rW[w_off + 2]
        w3 = mul_rn(rW[w_off + 3], weight_scale) if cutlass.const_expr(apply_w_scale) else rW[w_off + 3]
        t0 = mul_rn(w0, a0) if a0 > zero_f else zero_f
        t1 = mul_rn(w1, a1) if a1 > zero_f else zero_f
        t2 = mul_rn(w2, a2) if a2 > zero_f else zero_f
        t3 = mul_rn(w3, a3) if a3 > zero_f else zero_f
        return add_rn(add_rn(t0, t1), add_rn(t2, t3))

    @cute.jit
    def _cute_reduce_heads_tree(
        rDot,
        rW,
        dot_base: cutlass.Constexpr[int],
        w_base: cutlass.Constexpr[int],
        h_local: cutlass.Constexpr[int],
        sm_scale: Float32,
        weight_scale: Float32,
        apply_sm_scale: cutlass.Constexpr[bool],
        apply_w_scale: cutlass.Constexpr[bool],
    ) -> Float32:
        """Canonical 1/2/4/8-leaf FP32 binary tree over ``h_local in {4, 8, 16, 32}`` heads."""
        l0 = _cute_reduce_4heads(
            rDot, rW, dot_base + 0, w_base + 0, sm_scale, weight_scale, apply_sm_scale, apply_w_scale
        )
        if cutlass.const_expr(h_local == 4):
            return l0
        l1 = _cute_reduce_4heads(
            rDot, rW, dot_base + 4, w_base + 4, sm_scale, weight_scale, apply_sm_scale, apply_w_scale
        )
        s01 = add_rn(l0, l1)
        if cutlass.const_expr(h_local == 8):
            return s01
        l2 = _cute_reduce_4heads(
            rDot, rW, dot_base + 8, w_base + 8, sm_scale, weight_scale, apply_sm_scale, apply_w_scale
        )
        l3 = _cute_reduce_4heads(
            rDot, rW, dot_base + 12, w_base + 12, sm_scale, weight_scale, apply_sm_scale, apply_w_scale
        )
        s03 = add_rn(s01, add_rn(l2, l3))
        if cutlass.const_expr(h_local == 16):
            return s03
        l4 = _cute_reduce_4heads(
            rDot, rW, dot_base + 16, w_base + 16, sm_scale, weight_scale, apply_sm_scale, apply_w_scale
        )
        l5 = _cute_reduce_4heads(
            rDot, rW, dot_base + 20, w_base + 20, sm_scale, weight_scale, apply_sm_scale, apply_w_scale
        )
        l6 = _cute_reduce_4heads(
            rDot, rW, dot_base + 24, w_base + 24, sm_scale, weight_scale, apply_sm_scale, apply_w_scale
        )
        l7 = _cute_reduce_4heads(
            rDot, rW, dot_base + 28, w_base + 28, sm_scale, weight_scale, apply_sm_scale, apply_w_scale
        )
        s47 = add_rn(add_rn(l4, l5), add_rn(l6, l7))
        return add_rn(s03, s47)

    class _Dsv41ScoreContigSm100:
        """SM100 ``tcgen05`` contiguous/varlen DeepSeek-V4.1 indexer score kernel.

        Supports ``h_local in {4, 8, 16, 32}`` (``TP = 8, 4, 2, 1``) with canonical
        8-leaf binary-tree epilogue reduction and ``BN = block_q * h_local in {32, 64, 128, 256}``.
        """

        def __init__(
            self,
            h_local: int = 32,
            block_q: int = 8,
            k_stages: int = 4,
            acc_stages: int = 2,
            apply_sm_scale: bool = False,
            apply_w_scale: bool = False,
        ):
            assert h_local in (4, 8, 16, 32)
            assert (block_q * h_local) % 32 == 0 and block_q * h_local in (32, 64, 128, 256)
            self.h_local = int(h_local)
            self.block_q = int(block_q)
            self.bn = self.block_q * self.h_local
            self.n_epi_cols32 = self.bn // 32
            self.q_per_col32 = 32 // self.h_local
            self.num_epi_wgs = 2 if self.n_epi_cols32 == 8 else 1
            self.epi_warps = self.num_epi_wgs * 4
            self.cols32_per_wg = self.n_epi_cols32 // self.num_epi_wgs
            self.tm = 128
            self.bk = DSV41_INDEX_HEAD_DIM
            self.mma_tiler = (self.tm, self.bn, self.bk)
            self.k_stages = int(k_stages)
            self.acc_stages = int(acc_stages)
            self.apply_sm_scale = bool(apply_sm_scale)
            self.apply_w_scale = bool(apply_w_scale)
            self.mma_warp_id = self.epi_warps
            self.tma_warp_id = self.epi_warps + 1
            self.threads_per_cta = (self.epi_warps + 2) * 32
            self.allocator_warp_id = 0
            self.dtype = cutlass.BFloat16
            self.acc_dtype = Float32

        @cute.jit
        def __call__(
            self,
            mK: cute.Tensor,          # [T_kv, 128] bf16
            mQ: cute.Tensor,          # [T_q * h_local, 128] bf16
            mW: cute.Tensor,          # [T_q, h_local] fp32
            mDocKStart: cute.Tensor,  # [T_q] int32
            mNVis: cute.Tensor,       # [T_q] int32
            mScores: cute.Tensor,     # [M_slab, L_stride] fp32
            q_start: Int32,
            m_slab: Int32,
            top_k: Int32,
            skip_short: Int32,
            sm_scale: Float32,
            weight_scale: Float32,
            grid_x: Int32,
            num_k_splits: Int32,
            stream,
        ):
            mma_init = sm100_utils.make_trivial_tiled_mma(
                self.dtype,
                self.dtype,
                OperandMajorMode.K,
                OperandMajorMode.K,
                self.acc_dtype,
                tcgen05.CtaGroup.ONE,
                (self.tm, self.bn),
            )
            mma_acc = sm100_utils.make_trivial_tiled_mma(
                self.dtype,
                self.dtype,
                OperandMajorMode.K,
                OperandMajorMode.K,
                self.acc_dtype,
                tcgen05.CtaGroup.ONE,
                (self.tm, self.bn),
            )
            mma_init.set(tcgen05.Field.ACCUMULATE, False)
            mma_acc.set(tcgen05.Field.ACCUMULATE, True)

            cv = cute.make_layout((1, 1, 1, 1))
            a_smem = sm100_utils.make_smem_layout_a(
                mma_init, self.mma_tiler, self.dtype, self.k_stages
            )
            b_smem = sm100_utils.make_smem_layout_b(mma_init, self.mma_tiler, self.dtype, 1)
            a_one = cute.slice_(a_smem, (None, None, None, 0))
            b_one = cute.slice_(b_smem, (None, None, None, 0))
            tma_op = cpasync.CopyBulkTensorTileG2SOp(tcgen05.CtaGroup.ONE)
            tma_k, t_k = cute.nvgpu.make_tiled_tma_atom_A(
                tma_op, mK, a_one, self.mma_tiler, mma_init, cv.shape
            )
            tma_q, t_q = cute.nvgpu.make_tiled_tma_atom_B(
                tma_op, mQ, b_one, self.mma_tiler, mma_init, cv.shape
            )
            tx_k_bytes = cute.size_in_bytes(self.dtype, a_one)
            tx_q_bytes = cute.size_in_bytes(self.dtype, b_one)
            acc_shape = mma_init.partition_shape_C((self.tm, self.bn))
            tCtAcc_fake = mma_init.make_fragment_C(cute.append(acc_shape, self.acc_stages))
            num_tmem_cols = cutlass.utils.get_num_tmem_alloc_cols(tCtAcc_fake)

            @cute.struct
            class SharedStorage:
                sK: cute.struct.Align[
                    cute.struct.MemRange[self.dtype, cute.cosize(a_smem.outer)], 1024
                ]
                sQ: cute.struct.Align[
                    cute.struct.MemRange[self.dtype, cute.cosize(b_smem.outer)], 1024
                ]
                sW: cute.struct.Align[cute.struct.MemRange[Float32, self.bn], 128]
                sMeta: cute.struct.Align[cute.struct.MemRange[Int32, self.block_q * 4], 128]

            assert SharedStorage.size_in_bytes() <= 227 * 1024
            self.shared_storage = SharedStorage
            self.kernel(
                mma_init,
                mma_acc,
                tma_k,
                t_k,
                tma_q,
                t_q,
                mW,
                mDocKStart,
                mNVis,
                mScores,
                q_start,
                m_slab,
                top_k,
                skip_short,
                sm_scale,
                weight_scale,
                grid_x,
                num_k_splits,
                cv,
                a_smem,
                b_smem,
                tx_k_bytes,
                tx_q_bytes,
                num_tmem_cols,
            ).launch(
                grid=(grid_x, num_k_splits, 1),
                block=(self.threads_per_cta, 1, 1),
                stream=stream,
                min_blocks_per_mp=1,
            )

        @cute.kernel
        def kernel(
            self,
            mma_init,
            mma_acc,
            tma_k,
            mK,
            tma_q,
            mQ,
            mW,
            mDocKStart,
            mNVis,
            mScores,
            q_start: Int32,
            m_slab: Int32,
            top_k: Int32,
            skip_short: Int32,
            sm_scale: Float32,
            weight_scale: Float32,
            grid_x: Int32,
            num_k_splits: Int32,
            cv,
            a_smem,
            b_smem,
            tx_k_bytes: cutlass.Constexpr[int],
            tx_q_bytes: cutlass.Constexpr[int],
            num_tmem_cols: cutlass.Constexpr[int],
        ):
            bidx, k_split, _ = cute.arch.block_idx()
            tidx, _, _ = cute.arch.thread_idx()
            warp_idx = cute.arch.make_warp_uniform(cute.arch.warp_idx())
            if warp_idx == self.tma_warp_id:
                cpasync.prefetch_descriptor(tma_k)
                cpasync.prefetch_descriptor(tma_q)

            # LPT reverse order so longest causal Q-tiles launch first on wave 0
            q_tile_idx = (grid_x - Int32(1)) - bidx
            q_local_base = q_tile_idx * Int32(self.block_q)
            q_global_base = q_start + q_local_base

            smem = cutlass.utils.SmemAllocator()
            storage = smem.allocate(self.shared_storage)
            sK = storage.sK.get_tensor(a_smem.outer, swizzle=a_smem.inner)
            sQ = storage.sQ.get_tensor(b_smem.outer, swizzle=b_smem.inner)
            sW = storage.sW.get_tensor(cute.make_layout((self.bn,)))
            sMeta = storage.sMeta.get_tensor(cute.make_layout((self.block_q * 4,)))

            q_pipe = PipelineTmaUmma.create(
                num_stages=1,
                producer_group=pipeline.CooperativeGroup(pipeline.Agent.Thread, 1),
                consumer_group=pipeline.CooperativeGroup(pipeline.Agent.Thread, 1),
                tx_count=tx_q_bytes,
                cta_layout_vmnk=cv,
                defer_sync=True,
            )
            k_pipe = PipelineTmaUmma.create(
                num_stages=self.k_stages,
                producer_group=pipeline.CooperativeGroup(pipeline.Agent.Thread, 1),
                consumer_group=pipeline.CooperativeGroup(pipeline.Agent.Thread, 1),
                tx_count=tx_k_bytes,
                cta_layout_vmnk=cv,
                defer_sync=True,
            )
            acc_pipe = PipelineUmmaAsync.create(
                num_stages=self.acc_stages,
                producer_group=pipeline.CooperativeGroup(pipeline.Agent.Thread),
                consumer_group=pipeline.CooperativeGroup(pipeline.Agent.Thread, self.epi_warps),
                cta_layout_vmnk=cv,
                defer_sync=True,
                elect_one_release=True,
                syncwarp_before_release=False,
            )
            tmem_alloc_bar = pipeline.NamedBarrier(
                barrier_id=1, num_threads=(self.epi_warps + 1) * 32
            )
            tmem_free_bar = pipeline.NamedBarrier(barrier_id=2, num_threads=self.threads_per_cta)
            tmem = cutlass.utils.TmemAllocator(
                barrier_for_retrieve=tmem_alloc_bar,
                allocator_warp_id=self.allocator_warp_id,
                is_two_cta=False,
            )

            if tidx < Int32(self.block_q):
                ql = q_local_base + tidx
                if ql < m_slab:
                    qg = Int64(q_start) + Int64(ql)
                    nv = mNVis[qg]
                    if nv < Int32(0):
                        nv = Int32(0)
                    dk = mDocKStart[qg]
                    act = (
                        Int32(1)
                        if (nv > Int32(0) and (skip_short == Int32(0) or nv > top_k))
                        else Int32(0)
                    )
                    sMeta[tidx] = nv
                    sMeta[Int32(self.block_q) + tidx] = dk
                    sMeta[Int32(2 * self.block_q) + tidx] = act
                else:
                    sMeta[tidx] = Int32(0)
                    sMeta[Int32(self.block_q) + tidx] = Int32(0)
                    sMeta[Int32(2 * self.block_q) + tidx] = Int32(0)

            w_idx = tidx
            while w_idx < Int32(self.bn):
                q_off = w_idx // Int32(self.h_local)
                h_off = w_idx - q_off * Int32(self.h_local)
                ql = q_local_base + q_off
                sW[w_idx] = (
                    mW[Int64(q_start) + Int64(ql), Int64(h_off)]
                    if ql < m_slab
                    else Float32(0.0)
                )
                w_idx = w_idx + Int32(self.threads_per_cta)

            cute.arch.mbarrier_init_fence()
            cute.arch.barrier()

            any_active = Int32(0)
            for q_i in cutlass.range_constexpr(self.block_q):
                if sMeta[Int32(2 * self.block_q + q_i)] != Int32(0):
                    any_active = Int32(1)

            tmem.allocate(num_tmem_cols)

            if any_active != Int32(0):
                doc_starts = cute.make_rmem_tensor(cute.make_layout((self.block_q,)), Int32)
                doc_max_nv = cute.make_rmem_tensor(cute.make_layout((self.block_q,)), Int32)
                num_passes = Int32(0)
                for q_i in cutlass.range_constexpr(self.block_q):
                    if sMeta[Int32(2 * self.block_q + q_i)] != Int32(0):
                        dk = sMeta[Int32(self.block_q + q_i)]
                        nv = sMeta[Int32(q_i)]
                        matched = Int32(-1)
                        for p in cutlass.range_constexpr(self.block_q):
                            if Int32(p) < num_passes and doc_starts[p] == dk:
                                matched = Int32(p)
                                if nv > doc_max_nv[p]:
                                    doc_max_nv[p] = nv
                        if matched < Int32(0):
                            for p in cutlass.range_constexpr(self.block_q):
                                if Int32(p) == num_passes:
                                    doc_starts[p] = dk
                                    doc_max_nv[p] = nv
                            num_passes = num_passes + Int32(1)

                thr_mma = mma_init.get_slice(0)

                if warp_idx == self.tma_warp_id:
                    q_prod = pipeline.make_pipeline_state(pipeline.PipelineUserType.Producer, 1)
                    q_pipe.producer_acquire(q_prod)
                    q_mbar = q_pipe.producer_get_barrier(q_prod)
                    mQ_shifted = cute.domain_offset(
                        (q_global_base * Int32(self.h_local), Int32(0)), mQ
                    )
                    gQ = cute.local_tile(
                        mQ_shifted, cute.select(self.mma_tiler, [1, 2]), (Int32(0), Int32(0))
                    )
                    tQgQ = thr_mma.partition_B(gQ)
                    tQsQ, tQgQ_tma = cpasync.tma_partition(
                        tma_q,
                        Int32(0),
                        cv,
                        cute.group_modes(sQ[None, None, None, 0], 0, 3),
                        cute.group_modes(tQgQ, 0, 3),
                    )
                    cute.copy(tma_q, tQgQ_tma, tQsQ, tma_bar_ptr=q_mbar)
                    q_pipe.producer_commit(q_prod)

                    k_prod = pipeline.make_pipeline_state(
                        pipeline.PipelineUserType.Producer, self.k_stages
                    )
                    for p in cutlass.range_constexpr(self.block_q):
                        if Int32(p) < num_passes:
                            dk = doc_starts[p]
                            max_nv = doc_max_nv[p]
                            total_ktiles = (max_nv + Int32(self.tm - 1)) // Int32(self.tm)
                            tiles_per_split = (
                                total_ktiles + num_k_splits - Int32(1)
                            ) // num_k_splits
                            kt_start = k_split * tiles_per_split
                            kt_end = kt_start + tiles_per_split
                            if kt_end > total_ktiles:
                                kt_end = total_ktiles
                            n_my = kt_end - kt_start if kt_start < kt_end else Int32(0)
                            if n_my > Int32(0):
                                mK_shifted = cute.domain_offset((dk, Int32(0)), mK)
                                gK = cute.local_tile(
                                    mK_shifted,
                                    cute.select(self.mma_tiler, [0, 2]),
                                    (None, Int32(0)),
                                )
                                copy_K = copy_utils.tma_get_block_copy_fn(
                                    tma_k,
                                    src_tensor=thr_mma.partition_A(gK),
                                    dst_tensor=sK,
                                )
                                peek_e = k_pipe.producer_try_acquire(k_prod)
                                for lt in cutlass.range(n_my, unroll=1):
                                    kt = kt_start + lt
                                    k_pipe.producer_acquire(k_prod, peek_e)
                                    k_mbar = k_pipe.producer_get_barrier(k_prod)
                                    copy_K(kt, k_prod.index, tma_bar_ptr=k_mbar)
                                    k_pipe.producer_commit(k_prod)
                                    k_prod.advance()
                                    peek_e = (
                                        k_pipe.producer_try_acquire(k_prod)
                                        if lt + Int32(1) < n_my
                                        else Boolean(True)
                                    )

                if warp_idx != self.tma_warp_id:
                    tmem.wait_for_alloc()

                acc_shape = mma_init.partition_shape_C((self.tm, self.bn))
                tCtAcc_fake = mma_init.make_fragment_C(cute.append(acc_shape, self.acc_stages))

                if warp_idx == self.mma_warp_id:
                    tCtAcc_base = cute.make_tensor(
                        tmem.retrieve_ptr(self.acc_dtype), tCtAcc_fake.layout
                    )
                    tCrK = mma_init.make_fragment_A(sK)
                    tCrQ = mma_init.make_fragment_B(sQ)
                    q_cons = pipeline.make_pipeline_state(pipeline.PipelineUserType.Consumer, 1)
                    k_cons = pipeline.make_pipeline_state(
                        pipeline.PipelineUserType.Consumer, self.k_stages
                    )
                    acc_prod = pipeline.make_pipeline_state(
                        pipeline.PipelineUserType.Producer, self.acc_stages
                    )

                    q_pipe.consumer_wait(q_cons)

                    for p in cutlass.range_constexpr(self.block_q):
                        if Int32(p) < num_passes:
                            max_nv = doc_max_nv[p]
                            total_ktiles = (max_nv + Int32(self.tm - 1)) // Int32(self.tm)
                            tiles_per_split = (
                                total_ktiles + num_k_splits - Int32(1)
                            ) // num_k_splits
                            kt_start = k_split * tiles_per_split
                            kt_end = kt_start + tiles_per_split
                            if kt_end > total_ktiles:
                                kt_end = total_ktiles
                            n_my = kt_end - kt_start if kt_start < kt_end else Int32(0)
                            if n_my > Int32(0):
                                peek_f = k_pipe.consumer_try_wait(k_cons)
                                for lt in cutlass.range(n_my, unroll=1):
                                    k_pipe.consumer_wait(k_cons, peek_f)
                                    acc_pipe.producer_acquire(acc_prod)
                                    k_st = k_cons.index
                                    acc_cur = tCtAcc_base[None, None, None, acc_prod.index]
                                    tcgen05_gemm_zero_init(
                                        mma_init,
                                        mma_acc,
                                        acc_cur,
                                        tCrK[None, None, None, k_st],
                                        tCrQ[None, None, None, 0],
                                    )
                                    acc_pipe.producer_commit(acc_prod)
                                    acc_prod.advance()
                                    k_pipe.consumer_release(k_cons)
                                    k_cons.advance()
                                    peek_f = (
                                        k_pipe.consumer_try_wait(k_cons)
                                        if lt + Int32(1) < n_my
                                        else Boolean(True)
                                    )
                    q_pipe.consumer_release(q_cons)

                if warp_idx < self.epi_warps:
                    tCtAcc_base = cute.make_tensor(
                        tmem.retrieve_ptr(self.acc_dtype), tCtAcc_fake.layout
                    )
                    wg_id = tidx >> Int32(7) if cutlass.const_expr(self.num_epi_wgs > 1) else Int32(0)
                    ltid = tidx & Int32(127) if cutlass.const_expr(self.num_epi_wgs > 1) else tidx
                    col32_base = wg_id * Int32(self.cols32_per_wg)
                    epi_tile = (self.tm, 32)
                    tAcc_epi = cute.flat_divide(tCtAcc_base[((None, None), 0, 0, None)], epi_tile)
                    copy_t2r = cute.make_copy_atom(
                        tcgen05.Ld32x32bOp(tcgen05.Repetition.x32), self.acc_dtype
                    )
                    tiled_t2r = tcgen05.make_tmem_copy(copy_t2r, tAcc_epi[(None, None, 0, 0, 0)])
                    thr_t2r = tiled_t2r.get_slice(ltid)
                    tTR_tAcc = thr_t2r.partition_S(tAcc_epi)
                    cAcc = cute.flat_divide(
                        cute.make_identity_tensor((self.tm, self.bn)), epi_tile
                    )
                    tTR_cAcc = thr_t2r.partition_D(cAcc)
                    rDot = cute.make_rmem_tensor(
                        tTR_cAcc[None, None, None, 0, 0].shape, self.acc_dtype
                    )
                    acc_cons = pipeline.make_pipeline_state(
                        pipeline.PipelineUserType.Consumer, self.acc_stages
                    )

                    # Hoist this warpgroup's weights & metadata into registers
                    wg_q_count = self.cols32_per_wg * self.q_per_col32
                    nv_r = cute.make_rmem_tensor(cute.make_layout((wg_q_count,)), Int32)
                    dk_r = cute.make_rmem_tensor(cute.make_layout((wg_q_count,)), Int32)
                    act_r = cute.make_rmem_tensor(cute.make_layout((wg_q_count,)), Int32)
                    rW = cute.make_rmem_tensor(
                        cute.make_layout((self.cols32_per_wg * 32,)), Float32
                    )
                    q_wg_base = col32_base * Int32(self.q_per_col32)
                    for qi in cutlass.range_constexpr(wg_q_count):
                        en = q_wg_base + Int32(qi)
                        nv_r[qi] = sMeta[en]
                        dk_r[qi] = sMeta[Int32(self.block_q) + en]
                        act_r[qi] = sMeta[Int32(2 * self.block_q) + en]
                    for wi in cutlass.range_constexpr(self.cols32_per_wg * 32):
                        rW[wi] = sW[col32_base * Int32(32) + Int32(wi)]

                    for p in cutlass.range_constexpr(self.block_q):
                        if Int32(p) < num_passes:
                            dk = doc_starts[p]
                            max_nv = doc_max_nv[p]
                            total_ktiles = (max_nv + Int32(self.tm - 1)) // Int32(self.tm)
                            tiles_per_split = (
                                total_ktiles + num_k_splits - Int32(1)
                            ) // num_k_splits
                            kt_start = k_split * tiles_per_split
                            kt_end = kt_start + tiles_per_split
                            if kt_end > total_ktiles:
                                kt_end = total_ktiles
                            n_my = kt_end - kt_start if kt_start < kt_end else Int32(0)
                            for lt in cutlass.range(n_my, unroll=1):
                                kt = kt_start + lt
                                acc_pipe.consumer_wait(acc_cons)
                                acc_st = acc_cons.index
                                j = kt * Int32(self.tm) + ltid
                                for loc_c in cutlass.range_constexpr(self.cols32_per_wg):
                                    c32 = col32_base + Int32(loc_c)
                                    # Always warp-uniform tcgen05.ld for this 32-col slice
                                    cute.copy(
                                        tiled_t2r,
                                        tTR_tAcc[None, None, None, 0, c32, acc_st],
                                        rDot,
                                    )
                                    for qs in cutlass.range_constexpr(self.q_per_col32):
                                        qi = loc_c * self.q_per_col32 + qs
                                        en = q_wg_base + Int32(qi)
                                        if (
                                            act_r[qi] != Int32(0)
                                            and dk_r[qi] == dk
                                            and j < nv_r[qi]
                                        ):
                                            sc_val = _cute_reduce_heads_tree(
                                                rDot,
                                                rW,
                                                qs * self.h_local,
                                                loc_c * 32 + qs * self.h_local,
                                                self.h_local,
                                                sm_scale,
                                                weight_scale,
                                                self.apply_sm_scale,
                                                self.apply_w_scale,
                                            )
                                            mScores[Int64(q_local_base + en), Int64(j)] = sc_val
                                cute.arch.fence_view_async_tmem_load()
                                acc_pipe.consumer_release(acc_cons)
                                acc_cons.advance()
            else:
                if warp_idx != self.tma_warp_id:
                    tmem.wait_for_alloc()

            tmem.relinquish_alloc_permit()
            tmem_free_bar.arrive_and_wait()
            tmem.free(tmem.retrieve_ptr(self.acc_dtype))

    class _Dsv41ScorePagedSm100:
        """SM100 ``tcgen05`` paged full score kernel (``h_local in {4, 8, 16, 32}``)."""

        def __init__(
            self,
            *,
            h_local: int = 32,
            use_gather4: bool = False,
            chunk_h: int = 64,
            k_stages: int = 5,
            acc_stages: int = 2,
            apply_sm_scale: bool = False,
            apply_w_scale: bool = False,
        ):
            assert h_local in (4, 8, 16, 32)
            self.h_local = int(h_local)
            self.use_gather4 = bool(use_gather4)
            if not self.use_gather4:
                assert chunk_h in (16, 64)
            self.chunk_h = int(chunk_h)
            self.n_chunks = 128 // self.chunk_h if not self.use_gather4 else 0
            self.tm = 128
            self.bn = 32  # Fixed 32-col TMEM tile; epilogue reads only [0..h_local-1]
            self.bk = DSV41_INDEX_HEAD_DIM
            self.mma_tiler = (self.tm, self.bn, self.bk)
            self.k_stages = int(k_stages)
            self.acc_stages = int(acc_stages)
            self.apply_sm_scale = bool(apply_sm_scale)
            self.apply_w_scale = bool(apply_w_scale)
            self.threads_per_cta = 192
            self.mma_warp_id = 4
            self.tma_warp_id = 5
            self.allocator_warp_id = 0
            self.dtype = cutlass.BFloat16
            self.acc_dtype = Float32

        @cute.jit
        def __call__(
            self,
            mKCache2D: cute.Tensor,    # [total_slots, 128] bf16
            mQ: cute.Tensor,           # [T_q * h_local, 128] bf16
            mW: cute.Tensor,           # [T_q, h_local] fp32
            mBlockTable: cute.Tensor,  # [B, max_blocks] int32
            mReqId: cute.Tensor,       # [T_q] int32
            mNVis: cute.Tensor,        # [T_q] int32
            mScores: cute.Tensor,      # [M_slab, L_stride] fp32
            q_start: Int32,
            m_slab: Int32,
            block_size: Int32,
            block_shift: Int32,
            max_n_vis: Int32,
            implicit_req: Int32,
            top_k: Int32,
            skip_short: Int32,
            sm_scale: Float32,
            weight_scale: Float32,
            num_k_splits: Int32,
            stream,
        ):
            mma_init = sm100_utils.make_trivial_tiled_mma(
                self.dtype,
                self.dtype,
                OperandMajorMode.K,
                OperandMajorMode.K,
                self.acc_dtype,
                tcgen05.CtaGroup.ONE,
                (self.tm, self.bn),
            )
            mma_acc = sm100_utils.make_trivial_tiled_mma(
                self.dtype,
                self.dtype,
                OperandMajorMode.K,
                OperandMajorMode.K,
                self.acc_dtype,
                tcgen05.CtaGroup.ONE,
                (self.tm, self.bn),
            )
            mma_init.set(tcgen05.Field.ACCUMULATE, False)
            mma_acc.set(tcgen05.Field.ACCUMULATE, True)

            cv = cute.make_layout((1, 1, 1, 1))
            a_smem = sm100_utils.make_smem_layout_a(
                mma_init, self.mma_tiler, self.dtype, self.k_stages
            )
            b_smem = sm100_utils.make_smem_layout_b(mma_init, self.mma_tiler, self.dtype, 1)
            a_one = cute.slice_(a_smem, (None, None, None, 0))
            b_one = cute.slice_(b_smem, (None, None, None, 0))
            tma_op = cpasync.CopyBulkTensorTileG2SOp(tcgen05.CtaGroup.ONE)

            sw128_atom = tcgen05.make_smem_layout_atom(
                tcgen05.SmemLayoutAtomKind.K_SW128, self.dtype
            )
            if cutlass.const_expr(self.use_gather4):
                k_tma_smem = cute.make_composed_layout(
                    sw128_atom.inner, 0, cute.make_layout((1, 64), stride=(64, 1))
                )
                tma_k, t_k = cpasync.make_tiled_tma_atom(tma_op, mKCache2D, k_tma_smem, (1, 64))
            else:
                k_tma_smem = cute.make_composed_layout(
                    sw128_atom.inner, 0, cute.make_layout((self.chunk_h, 64), stride=(64, 1))
                )
                tma_k, t_k = cpasync.make_tiled_tma_atom(
                    tma_op, mKCache2D, k_tma_smem, (self.chunk_h, 64)
                )
            tma_q, t_q = cute.nvgpu.make_tiled_tma_atom_B(
                tma_op, mQ, b_one, self.mma_tiler, mma_init, cv.shape
            )
            tx_k_bytes = cute.size_in_bytes(self.dtype, a_one)
            tx_q_bytes = cute.size_in_bytes(self.dtype, b_one)
            acc_shape = mma_init.partition_shape_C((self.tm, self.bn))
            tCtAcc_fake = mma_init.make_fragment_C(cute.append(acc_shape, self.acc_stages))
            num_tmem_cols = cutlass.utils.get_num_tmem_alloc_cols(tCtAcc_fake)

            @cute.struct
            class SharedStorage:
                sK: cute.struct.Align[
                    cute.struct.MemRange[self.dtype, cute.cosize(a_smem.outer)], 1024
                ]
                sQ: cute.struct.Align[
                    cute.struct.MemRange[self.dtype, cute.cosize(b_smem.outer)], 1024
                ]
                sW: cute.struct.Align[cute.struct.MemRange[Float32, 32], 128]

            assert SharedStorage.size_in_bytes() <= 227 * 1024
            self.shared_storage = SharedStorage
            self.kernel(
                mma_init,
                mma_acc,
                tma_k,
                t_k,
                tma_q,
                t_q,
                mW,
                mBlockTable,
                mReqId,
                mNVis,
                mScores,
                q_start,
                m_slab,
                block_size,
                block_shift,
                max_n_vis,
                implicit_req,
                top_k,
                skip_short,
                sm_scale,
                weight_scale,
                num_k_splits,
                cv,
                a_smem,
                b_smem,
                tx_k_bytes,
                tx_q_bytes,
                num_tmem_cols,
            ).launch(
                grid=(m_slab, num_k_splits, 1),
                block=(self.threads_per_cta, 1, 1),
                stream=stream,
                min_blocks_per_mp=1,
            )

        @cute.kernel
        def kernel(
            self,
            mma_init,
            mma_acc,
            tma_k,
            mKCache2D,
            tma_q,
            mQ,
            mW,
            mBlockTable,
            mReqId,
            mNVis,
            mScores,
            q_start: Int32,
            m_slab: Int32,
            block_size: Int32,
            block_shift: Int32,
            max_n_vis: Int32,
            implicit_req: Int32,
            top_k: Int32,
            skip_short: Int32,
            sm_scale: Float32,
            weight_scale: Float32,
            num_k_splits: Int32,
            cv,
            a_smem,
            b_smem,
            tx_k_bytes: cutlass.Constexpr[int],
            tx_q_bytes: cutlass.Constexpr[int],
            num_tmem_cols: cutlass.Constexpr[int],
        ):
            q_local, k_split, _ = cute.arch.block_idx()
            tidx, _, _ = cute.arch.thread_idx()
            warp_idx = cute.arch.make_warp_uniform(cute.arch.warp_idx())
            if warp_idx == self.tma_warp_id:
                cpasync.prefetch_descriptor(tma_k)
                cpasync.prefetch_descriptor(tma_q)

            q_global = q_start + q_local
            n_vis = mNVis[Int64(q_global)]
            if n_vis < Int32(0):
                n_vis = Int32(0)
            if max_n_vis > Int32(0) and n_vis > max_n_vis:
                n_vis = max_n_vis

            active = (
                Int32(1)
                if (n_vis > Int32(0) and (skip_short == Int32(0) or n_vis > top_k))
                else Int32(0)
            )
            total_tiles = (n_vis + Int32(self.tm - 1)) >> Int32(7)
            tiles_per_split = (total_tiles + num_k_splits - Int32(1)) // num_k_splits
            t_start = k_split * tiles_per_split
            t_end = t_start + tiles_per_split
            if t_end > total_tiles:
                t_end = total_tiles
            n_my_tiles = (
                (t_end - t_start) if (active != Int32(0) and t_start < t_end) else Int32(0)
            )

            smem = cutlass.utils.SmemAllocator()
            storage = smem.allocate(self.shared_storage)
            sK = storage.sK.get_tensor(a_smem.outer, swizzle=a_smem.inner)
            if cutlass.const_expr(self.use_gather4):
                sK_flat = storage.sK.get_tensor(
                    cute.make_layout(
                        (self.tm // 4, self.bk // 64, 256, self.k_stages),
                        stride=(256, self.tm * 64, 1, self.tm * self.bk),
                    )
                )
            else:
                sK_chunks = storage.sK.get_tensor(
                    cute.make_layout(
                        (self.chunk_h, 64, self.n_chunks, 2, self.k_stages),
                        stride=(64, 1, self.chunk_h * 64, self.tm * 64, self.tm * self.bk),
                    ),
                    swizzle=a_smem.inner,
                )
            sQ = storage.sQ.get_tensor(b_smem.outer, swizzle=b_smem.inner)
            sW = storage.sW.get_tensor(cute.make_layout((32,)))

            q_pipe = PipelineTmaUmma.create(
                num_stages=1,
                producer_group=pipeline.CooperativeGroup(pipeline.Agent.Thread, 1),
                consumer_group=pipeline.CooperativeGroup(pipeline.Agent.Thread, 1),
                tx_count=tx_q_bytes,
                cta_layout_vmnk=cv,
                defer_sync=True,
            )
            k_pipe = PipelineTmaUmma.create(
                num_stages=self.k_stages,
                producer_group=pipeline.CooperativeGroup(pipeline.Agent.Thread, 1),
                consumer_group=pipeline.CooperativeGroup(pipeline.Agent.Thread, 1),
                tx_count=tx_k_bytes,
                cta_layout_vmnk=cv,
                defer_sync=True,
            )
            acc_pipe = PipelineUmmaAsync.create(
                num_stages=self.acc_stages,
                producer_group=pipeline.CooperativeGroup(pipeline.Agent.Thread),
                consumer_group=pipeline.CooperativeGroup(pipeline.Agent.Thread, 4),
                cta_layout_vmnk=cv,
                defer_sync=True,
                elect_one_release=True,
                syncwarp_before_release=False,
            )
            tmem_alloc_bar = pipeline.NamedBarrier(barrier_id=1, num_threads=160)
            tmem_free_bar = pipeline.NamedBarrier(barrier_id=2, num_threads=self.threads_per_cta)
            tmem = cutlass.utils.TmemAllocator(
                barrier_for_retrieve=tmem_alloc_bar,
                allocator_warp_id=self.allocator_warp_id,
                is_two_cta=False,
            )

            if tidx < Int32(self.h_local):
                sW[tidx] = mW[Int64(q_global), Int64(tidx)]

            cute.arch.mbarrier_init_fence()
            cute.arch.barrier()
            tmem.allocate(num_tmem_cols)

            if n_my_tiles > Int32(0):
                req_b = q_global if implicit_req != Int32(0) else mReqId[Int64(q_global)]
                thr_mma = mma_init.get_slice(0)

                if warp_idx == self.tma_warp_id:
                    if cutlass.const_expr(self.use_gather4):
                        tma_k_desc = copy_utils.get_tma_desc_addr(tma_k)
                    q_prod = pipeline.make_pipeline_state(pipeline.PipelineUserType.Producer, 1)
                    q_pipe.producer_acquire(q_prod)
                    q_mbar = q_pipe.producer_get_barrier(q_prod)
                    mQ_shifted = cute.domain_offset(
                        (q_global * Int32(self.h_local), Int32(0)), mQ
                    )
                    gQ = cute.local_tile(
                        mQ_shifted, cute.select(self.mma_tiler, [1, 2]), (Int32(0), Int32(0))
                    )
                    tQgQ = thr_mma.partition_B(gQ)
                    tQsQ, tQgQ_tma = cpasync.tma_partition(
                        tma_q,
                        Int32(0),
                        cv,
                        cute.group_modes(sQ[None, None, None, 0], 0, 3),
                        cute.group_modes(tQgQ, 0, 3),
                    )
                    cute.copy(tma_q, tQgQ_tma, tQsQ, tma_bar_ptr=q_mbar)
                    q_pipe.producer_commit(q_prod)

                    k_prod = pipeline.make_pipeline_state(
                        pipeline.PipelineUserType.Producer, self.k_stages
                    )
                    peek_e = k_pipe.producer_try_acquire(k_prod)
                    bs_mask = block_size - Int32(1)
                    if cutlass.const_expr(not self.use_gather4):
                        rSlots = cute.make_rmem_tensor(cute.make_layout((self.n_chunks,)), Int32)
                    for local_t in cutlass.range(n_my_tiles, unroll=1):
                        kt = t_start + local_t
                        k_pipe.producer_acquire(k_prod, peek_e)
                        k_mbar = k_pipe.producer_get_barrier(k_prod)
                        st = k_prod.index
                        j_base = kt << Int32(7)
                        if cutlass.const_expr(self.use_gather4):
                            for g4 in cutlass.range_constexpr(self.tm // 4):
                                jg = j_base + Int32(g4 * 4)
                                s0 = Int32(0)
                                s1 = Int32(0)
                                s2 = Int32(0)
                                s3 = Int32(0)
                                if block_shift >= Int32(0):
                                    if jg < n_vis:
                                        lb = jg >> block_shift
                                        s0 = (mBlockTable[Int64(req_b), Int64(lb)] << block_shift) + (jg & bs_mask)
                                    if jg + Int32(1) < n_vis:
                                        j1 = jg + Int32(1)
                                        lb = j1 >> block_shift
                                        s1 = (mBlockTable[Int64(req_b), Int64(lb)] << block_shift) + (j1 & bs_mask)
                                    if jg + Int32(2) < n_vis:
                                        j2 = jg + Int32(2)
                                        lb = j2 >> block_shift
                                        s2 = (mBlockTable[Int64(req_b), Int64(lb)] << block_shift) + (j2 & bs_mask)
                                    if jg + Int32(3) < n_vis:
                                        j3 = jg + Int32(3)
                                        lb = j3 >> block_shift
                                        s3 = (mBlockTable[Int64(req_b), Int64(lb)] << block_shift) + (j3 & bs_mask)
                                else:
                                    if jg < n_vis:
                                        lb = jg // block_size
                                        s0 = mBlockTable[Int64(req_b), Int64(lb)] * block_size + (jg - lb * block_size)
                                    if jg + Int32(1) < n_vis:
                                        j1 = jg + Int32(1)
                                        lb = j1 // block_size
                                        s1 = mBlockTable[Int64(req_b), Int64(lb)] * block_size + (j1 - lb * block_size)
                                    if jg + Int32(2) < n_vis:
                                        j2 = jg + Int32(2)
                                        lb = j2 // block_size
                                        s2 = mBlockTable[Int64(req_b), Int64(lb)] * block_size + (j2 - lb * block_size)
                                    if jg + Int32(3) < n_vis:
                                        j3 = jg + Int32(3)
                                        lb = j3 // block_size
                                        s3 = mBlockTable[Int64(req_b), Int64(lb)] * block_size + (j3 - lb * block_size)
                                for k_sub in cutlass.range_constexpr(self.bk // 64):
                                    dst_ptr = sK_flat[g4, k_sub, None, st].iterator
                                    with cute.arch.elect_one():
                                        copy_utils.tma_gather4_load(
                                            tma_k_desc,
                                            dst_ptr,
                                            k_mbar,
                                            Int32(k_sub * 64),
                                            [s0, s1, s2, s3],
                                        )
                        else:
                            for ci in cutlass.range_constexpr(self.n_chunks):
                                jc = j_base + Int32(ci * self.chunk_h)
                                sb = Int32(0)
                                if jc < n_vis:
                                    if block_shift >= Int32(0):
                                        lb = jc >> block_shift
                                        off = jc & bs_mask
                                        sb = (mBlockTable[Int64(req_b), Int64(lb)] << block_shift) + off
                                    else:
                                        lb = jc // block_size
                                        off = jc - lb * block_size
                                        sb = mBlockTable[Int64(req_b), Int64(lb)] * block_size + off
                                rSlots[ci] = sb
                            for ci in cutlass.range_constexpr(self.n_chunks):
                                mK_c = cute.domain_offset((rSlots[ci], Int32(0)), mKCache2D)
                                for k_sub in cutlass.range_constexpr(2):
                                    gK_sub = cute.local_tile(
                                        mK_c, (self.chunk_h, 64), (Int32(0), Int32(k_sub))
                                    )
                                    sK_sub = sK_chunks[None, None, ci, k_sub, st]
                                    tKs, tKg = cpasync.tma_partition(
                                        tma_k,
                                        Int32(0),
                                        cv,
                                        cute.group_modes(sK_sub, 0, 2),
                                        cute.group_modes(gK_sub, 0, 2),
                                    )
                                    cute.copy(tma_k, tKg, tKs, tma_bar_ptr=k_mbar)
                        k_pipe.producer_commit(k_prod)
                        k_prod.advance()
                        peek_e = (
                            k_pipe.producer_try_acquire(k_prod)
                            if local_t + Int32(1) < n_my_tiles
                            else Boolean(True)
                        )

                if warp_idx != self.tma_warp_id:
                    tmem.wait_for_alloc()

                acc_shape = mma_init.partition_shape_C((self.tm, self.bn))
                tCtAcc_fake = mma_init.make_fragment_C(cute.append(acc_shape, self.acc_stages))

                if warp_idx == self.mma_warp_id:
                    tCtAcc_base = cute.make_tensor(
                        tmem.retrieve_ptr(self.acc_dtype), tCtAcc_fake.layout
                    )
                    tCrK = mma_init.make_fragment_A(sK)
                    tCrQ = mma_init.make_fragment_B(sQ)
                    q_cons = pipeline.make_pipeline_state(pipeline.PipelineUserType.Consumer, 1)
                    k_cons = pipeline.make_pipeline_state(
                        pipeline.PipelineUserType.Consumer, self.k_stages
                    )
                    acc_prod = pipeline.make_pipeline_state(
                        pipeline.PipelineUserType.Producer, self.acc_stages
                    )
                    q_pipe.consumer_wait(q_cons)
                    peek_f = k_pipe.consumer_try_wait(k_cons)
                    for local_t in cutlass.range(n_my_tiles, unroll=1):
                        k_pipe.consumer_wait(k_cons, peek_f)
                        acc_pipe.producer_acquire(acc_prod)
                        k_st = k_cons.index
                        acc_cur = tCtAcc_base[None, None, None, acc_prod.index]
                        tcgen05_gemm_zero_init(
                            mma_init,
                            mma_acc,
                            acc_cur,
                            tCrK[None, None, None, k_st],
                            tCrQ[None, None, None, 0],
                        )
                        acc_pipe.producer_commit(acc_prod)
                        acc_prod.advance()
                        k_pipe.consumer_release(k_cons)
                        k_cons.advance()
                        peek_f = (
                            k_pipe.consumer_try_wait(k_cons)
                            if local_t + Int32(1) < n_my_tiles
                            else Boolean(True)
                        )
                    q_pipe.consumer_release(q_cons)

                if warp_idx < 4:
                    tCtAcc_base = cute.make_tensor(
                        tmem.retrieve_ptr(self.acc_dtype), tCtAcc_fake.layout
                    )
                    epi_tile = (self.tm, 32)
                    tAcc_epi = cute.flat_divide(tCtAcc_base[((None, None), 0, 0, None)], epi_tile)
                    copy_t2r = cute.make_copy_atom(
                        tcgen05.Ld32x32bOp(tcgen05.Repetition.x32), self.acc_dtype
                    )
                    tiled_t2r = tcgen05.make_tmem_copy(copy_t2r, tAcc_epi[(None, None, 0, 0, 0)])
                    thr_t2r = tiled_t2r.get_slice(tidx)
                    tTR_tAcc = thr_t2r.partition_S(tAcc_epi)
                    cAcc = cute.flat_divide(
                        cute.make_identity_tensor((self.tm, self.bn)), epi_tile
                    )
                    tTR_cAcc = thr_t2r.partition_D(cAcc)
                    rDot = cute.make_rmem_tensor(
                        tTR_cAcc[None, None, None, 0, 0].shape, self.acc_dtype
                    )
                    rW = cute.make_rmem_tensor(cute.make_layout((self.h_local,)), Float32)
                    for h in cutlass.range_constexpr(self.h_local):
                        rW[h] = sW[h]
                    acc_cons = pipeline.make_pipeline_state(
                        pipeline.PipelineUserType.Consumer, self.acc_stages
                    )
                    for local_t in cutlass.range(n_my_tiles, unroll=1):
                        kt = t_start + local_t
                        acc_pipe.consumer_wait(acc_cons)
                        acc_st = acc_cons.index
                        j = kt * Int32(self.tm) + tidx
                        cute.copy(tiled_t2r, tTR_tAcc[None, None, None, 0, 0, acc_st], rDot)
                        if j < n_vis:
                            sc_val = _cute_reduce_heads_tree(
                                rDot,
                                rW,
                                0,
                                0,
                                self.h_local,
                                sm_scale,
                                weight_scale,
                                self.apply_sm_scale,
                                self.apply_w_scale,
                            )
                            mScores[Int64(q_local), Int64(j)] = sc_val
                        cute.arch.fence_view_async_tmem_load()
                        acc_pipe.consumer_release(acc_cons)
                        acc_cons.advance()
            else:
                if warp_idx != self.tma_warp_id:
                    tmem.wait_for_alloc()

            tmem.relinquish_alloc_permit()
            tmem_free_bar.arrive_and_wait()
            tmem.free(tmem.retrieve_ptr(self.acc_dtype))

    class _Dsv41ScoreCandSm100:
        """SM100 ``tcgen05`` Level-2 sparse candidate-block-only score kernel (``block_size=8``).

        Maps each 8-key candidate block 1-to-1 onto two native ``(8, 64)`` ``K_SW128``
        TMA bulk copies (16 candidate blocks = 128 keys per MMA tile, 0 gather4 overhead).
        Unified across contiguous (``is_paged=False``) and paged (``is_paged=True``,
        ``page_size % 8 == 0``), and across ``h_local in {4, 8, 16, 32}``.
        Runs at ``2`` CTAs/SM (`k_stages=3`, `~106 KiB` SMEM, `64` TMEM cols) for
        maximal HBM latency hiding on Layers 24, 28, 32, 36.
        """

        def __init__(
            self,
            *,
            h_local: int = 32,
            is_paged: bool = False,
            k_stages: int = 3,
            acc_stages: int = 2,
            apply_sm_scale: bool = False,
            apply_w_scale: bool = False,
        ):
            assert h_local in (4, 8, 16, 32)
            self.h_local = int(h_local)
            self.is_paged = bool(is_paged)
            self.chunk_h = 8  # Exact match to DSV41_CANDIDATE_BLOCK_SIZE == 8 & K_SW128 atom
            self.n_chunks = 16  # 16 * 8 == 128 == TM
            self.tm = 128
            self.bn = 32
            self.bk = DSV41_INDEX_HEAD_DIM
            self.mma_tiler = (self.tm, self.bn, self.bk)
            self.k_stages = int(k_stages)
            self.acc_stages = int(acc_stages)
            self.apply_sm_scale = bool(apply_sm_scale)
            self.apply_w_scale = bool(apply_w_scale)
            self.threads_per_cta = 192
            self.mma_warp_id = 4
            self.tma_warp_id = 5
            self.allocator_warp_id = 0
            self.dtype = cutlass.BFloat16
            self.acc_dtype = Float32

        @cute.jit
        def __call__(
            self,
            mK2D: cute.Tensor,          # [T_kv or total_slots, 128] bf16
            mQ: cute.Tensor,            # [T_q * h_local, 128] bf16
            mW: cute.Tensor,            # [T_q, h_local] fp32
            mCandBlocks: cute.Tensor,   # [T_q, topk_blocks] int32
            mBlockTable: cute.Tensor,   # [B, max_blocks] int32 (dummy if not is_paged)
            mDocOrReq: cute.Tensor,     # [T_q] int32 (doc_k_start if contig else req_id)
            mNCandValid: cute.Tensor,   # [T_q] int32
            mScores: cute.Tensor,       # [M_slab, cand_stride] fp32
            q_start: Int32,
            m_slab: Int32,
            topk_blocks: Int32,
            page_size: Int32,
            page_shift: Int32,
            implicit_req: Int32,
            top_k: Int32,
            skip_short: Int32,
            sm_scale: Float32,
            weight_scale: Float32,
            num_k_splits: Int32,
            stream,
        ):
            mma_init = sm100_utils.make_trivial_tiled_mma(
                self.dtype,
                self.dtype,
                OperandMajorMode.K,
                OperandMajorMode.K,
                self.acc_dtype,
                tcgen05.CtaGroup.ONE,
                (self.tm, self.bn),
            )
            mma_acc = sm100_utils.make_trivial_tiled_mma(
                self.dtype,
                self.dtype,
                OperandMajorMode.K,
                OperandMajorMode.K,
                self.acc_dtype,
                tcgen05.CtaGroup.ONE,
                (self.tm, self.bn),
            )
            mma_init.set(tcgen05.Field.ACCUMULATE, False)
            mma_acc.set(tcgen05.Field.ACCUMULATE, True)

            cv = cute.make_layout((1, 1, 1, 1))
            a_smem = sm100_utils.make_smem_layout_a(
                mma_init, self.mma_tiler, self.dtype, self.k_stages
            )
            b_smem = sm100_utils.make_smem_layout_b(mma_init, self.mma_tiler, self.dtype, 1)
            a_one = cute.slice_(a_smem, (None, None, None, 0))
            b_one = cute.slice_(b_smem, (None, None, None, 0))
            tma_op = cpasync.CopyBulkTensorTileG2SOp(tcgen05.CtaGroup.ONE)

            sw128_atom = tcgen05.make_smem_layout_atom(
                tcgen05.SmemLayoutAtomKind.K_SW128, self.dtype
            )
            k_tma_smem = cute.make_composed_layout(
                sw128_atom.inner, 0, cute.make_layout((8, 64), stride=(64, 1))
            )
            tma_k, t_k = cpasync.make_tiled_tma_atom(tma_op, mK2D, k_tma_smem, (8, 64))
            tma_q, t_q = cute.nvgpu.make_tiled_tma_atom_B(
                tma_op, mQ, b_one, self.mma_tiler, mma_init, cv.shape
            )
            tx_k_bytes = cute.size_in_bytes(self.dtype, a_one)
            tx_q_bytes = cute.size_in_bytes(self.dtype, b_one)
            acc_shape = mma_init.partition_shape_C((self.tm, self.bn))
            tCtAcc_fake = mma_init.make_fragment_C(cute.append(acc_shape, self.acc_stages))
            num_tmem_cols = cutlass.utils.get_num_tmem_alloc_cols(tCtAcc_fake)

            @cute.struct
            class SharedStorage:
                sK: cute.struct.Align[
                    cute.struct.MemRange[self.dtype, cute.cosize(a_smem.outer)], 1024
                ]
                sQ: cute.struct.Align[
                    cute.struct.MemRange[self.dtype, cute.cosize(b_smem.outer)], 1024
                ]
                sW: cute.struct.Align[cute.struct.MemRange[Float32, 32], 128]

            assert SharedStorage.size_in_bytes() <= 113 * 1024  # Fits 2 CTAs/SM on B200!
            self.shared_storage = SharedStorage
            self.kernel(
                mma_init,
                mma_acc,
                tma_k,
                t_k,
                tma_q,
                t_q,
                mW,
                mCandBlocks,
                mBlockTable,
                mDocOrReq,
                mNCandValid,
                mScores,
                q_start,
                m_slab,
                topk_blocks,
                page_size,
                page_shift,
                implicit_req,
                top_k,
                skip_short,
                sm_scale,
                weight_scale,
                num_k_splits,
                cv,
                a_smem,
                b_smem,
                tx_k_bytes,
                tx_q_bytes,
                num_tmem_cols,
            ).launch(
                grid=(m_slab, num_k_splits, 1),
                block=(self.threads_per_cta, 1, 1),
                stream=stream,
                min_blocks_per_mp=2,
            )

        @cute.kernel
        def kernel(
            self,
            mma_init,
            mma_acc,
            tma_k,
            mK2D,
            tma_q,
            mQ,
            mW,
            mCandBlocks,
            mBlockTable,
            mDocOrReq,
            mNCandValid,
            mScores,
            q_start: Int32,
            m_slab: Int32,
            topk_blocks: Int32,
            page_size: Int32,
            page_shift: Int32,
            implicit_req: Int32,
            top_k: Int32,
            skip_short: Int32,
            sm_scale: Float32,
            weight_scale: Float32,
            num_k_splits: Int32,
            cv,
            a_smem,
            b_smem,
            tx_k_bytes: cutlass.Constexpr[int],
            tx_q_bytes: cutlass.Constexpr[int],
            num_tmem_cols: cutlass.Constexpr[int],
        ):
            q_local, k_split, _ = cute.arch.block_idx()
            tidx, _, _ = cute.arch.thread_idx()
            warp_idx = cute.arch.make_warp_uniform(cute.arch.warp_idx())
            if warp_idx == self.tma_warp_id:
                cpasync.prefetch_descriptor(tma_k)
                cpasync.prefetch_descriptor(tma_q)

            q_global = q_start + q_local
            n_cv = mNCandValid[Int64(q_global)]
            if n_cv < Int32(0):
                n_cv = Int32(0)

            active = (
                Int32(1)
                if (n_cv > Int32(0) and (skip_short == Int32(0) or n_cv > top_k))
                else Int32(0)
            )
            total_tiles = (n_cv + Int32(self.tm - 1)) >> Int32(7)
            tiles_per_split = (total_tiles + num_k_splits - Int32(1)) // num_k_splits
            t_start = k_split * tiles_per_split
            t_end = t_start + tiles_per_split
            if t_end > total_tiles:
                t_end = total_tiles
            n_my_tiles = (
                (t_end - t_start) if (active != Int32(0) and t_start < t_end) else Int32(0)
            )

            smem = cutlass.utils.SmemAllocator()
            storage = smem.allocate(self.shared_storage)
            sK = storage.sK.get_tensor(a_smem.outer, swizzle=a_smem.inner)
            sK_chunks = storage.sK.get_tensor(
                cute.make_layout(
                    (8, 64, 16, 2, self.k_stages),
                    stride=(64, 1, 8 * 64, self.tm * 64, self.tm * self.bk),
                ),
                swizzle=a_smem.inner,
            )
            sQ = storage.sQ.get_tensor(b_smem.outer, swizzle=b_smem.inner)
            sW = storage.sW.get_tensor(cute.make_layout((32,)))

            q_pipe = PipelineTmaUmma.create(
                num_stages=1,
                producer_group=pipeline.CooperativeGroup(pipeline.Agent.Thread, 1),
                consumer_group=pipeline.CooperativeGroup(pipeline.Agent.Thread, 1),
                tx_count=tx_q_bytes,
                cta_layout_vmnk=cv,
                defer_sync=True,
            )
            k_pipe = PipelineTmaUmma.create(
                num_stages=self.k_stages,
                producer_group=pipeline.CooperativeGroup(pipeline.Agent.Thread, 1),
                consumer_group=pipeline.CooperativeGroup(pipeline.Agent.Thread, 1),
                tx_count=tx_k_bytes,
                cta_layout_vmnk=cv,
                defer_sync=True,
            )
            acc_pipe = PipelineUmmaAsync.create(
                num_stages=self.acc_stages,
                producer_group=pipeline.CooperativeGroup(pipeline.Agent.Thread),
                consumer_group=pipeline.CooperativeGroup(pipeline.Agent.Thread, 4),
                cta_layout_vmnk=cv,
                defer_sync=True,
                elect_one_release=True,
                syncwarp_before_release=False,
            )
            tmem_alloc_bar = pipeline.NamedBarrier(barrier_id=1, num_threads=160)
            tmem_free_bar = pipeline.NamedBarrier(barrier_id=2, num_threads=self.threads_per_cta)
            tmem = cutlass.utils.TmemAllocator(
                barrier_for_retrieve=tmem_alloc_bar,
                allocator_warp_id=self.allocator_warp_id,
                is_two_cta=False,
            )

            if tidx < Int32(self.h_local):
                sW[tidx] = mW[Int64(q_global), Int64(tidx)]

            cute.arch.mbarrier_init_fence()
            cute.arch.barrier()
            tmem.allocate(num_tmem_cols)

            if n_my_tiles > Int32(0):
                doc_or_req = (
                    q_global
                    if (cutlass.const_expr(self.is_paged) and implicit_req != Int32(0))
                    else mDocOrReq[Int64(q_global)]
                )
                thr_mma = mma_init.get_slice(0)

                if warp_idx == self.tma_warp_id:
                    q_prod = pipeline.make_pipeline_state(pipeline.PipelineUserType.Producer, 1)
                    q_pipe.producer_acquire(q_prod)
                    q_mbar = q_pipe.producer_get_barrier(q_prod)
                    mQ_shifted = cute.domain_offset(
                        (q_global * Int32(self.h_local), Int32(0)), mQ
                    )
                    gQ = cute.local_tile(
                        mQ_shifted, cute.select(self.mma_tiler, [1, 2]), (Int32(0), Int32(0))
                    )
                    tQgQ = thr_mma.partition_B(gQ)
                    tQsQ, tQgQ_tma = cpasync.tma_partition(
                        tma_q,
                        Int32(0),
                        cv,
                        cute.group_modes(sQ[None, None, None, 0], 0, 3),
                        cute.group_modes(tQgQ, 0, 3),
                    )
                    cute.copy(tma_q, tQgQ_tma, tQsQ, tma_bar_ptr=q_mbar)
                    q_pipe.producer_commit(q_prod)

                    k_prod = pipeline.make_pipeline_state(
                        pipeline.PipelineUserType.Producer, self.k_stages
                    )
                    peek_e = k_pipe.producer_try_acquire(k_prod)
                    ps_mask = page_size - Int32(1)
                    rRows = cute.make_rmem_tensor(cute.make_layout((16,)), Int32)

                    for local_t in cutlass.range(n_my_tiles, unroll=1):
                        ct = t_start + local_t
                        k_pipe.producer_acquire(k_prod, peek_e)
                        k_mbar = k_pipe.producer_get_barrier(k_prod)
                        st = k_prod.index
                        c_base = ct << Int32(4)  # 16 candidate blocks per tile

                        for ci in cutlass.range_constexpr(16):
                            c_idx = c_base + Int32(ci)
                            row_b = Int32(0)
                            if c_idx < topk_blocks:
                                bi = mCandBlocks[Int64(q_global), Int64(c_idx)]
                                if bi >= Int32(0):
                                    j_doc = bi << Int32(3)  # bi * 8
                                    if cutlass.const_expr(self.is_paged):
                                        if page_shift >= Int32(0):
                                            lb = j_doc >> page_shift
                                            off = j_doc & ps_mask
                                            row_b = (
                                                mBlockTable[Int64(doc_or_req), Int64(lb)]
                                                << page_shift
                                            ) + off
                                        else:
                                            lb = j_doc // page_size
                                            off = j_doc - lb * page_size
                                            row_b = (
                                                mBlockTable[Int64(doc_or_req), Int64(lb)]
                                                * page_size
                                                + off
                                            )
                                    else:
                                        row_b = doc_or_req + j_doc
                            rRows[ci] = row_b

                        for ci in cutlass.range_constexpr(16):
                            mK_c = cute.domain_offset((rRows[ci], Int32(0)), mK2D)
                            for k_sub in cutlass.range_constexpr(2):
                                gK_sub = cute.local_tile(mK_c, (8, 64), (Int32(0), Int32(k_sub)))
                                sK_sub = sK_chunks[None, None, ci, k_sub, st]
                                tKs, tKg = cpasync.tma_partition(
                                    tma_k,
                                    Int32(0),
                                    cv,
                                    cute.group_modes(sK_sub, 0, 2),
                                    cute.group_modes(gK_sub, 0, 2),
                                )
                                cute.copy(tma_k, tKg, tKs, tma_bar_ptr=k_mbar)

                        k_pipe.producer_commit(k_prod)
                        k_prod.advance()
                        peek_e = (
                            k_pipe.producer_try_acquire(k_prod)
                            if local_t + Int32(1) < n_my_tiles
                            else Boolean(True)
                        )

                if warp_idx != self.tma_warp_id:
                    tmem.wait_for_alloc()

                acc_shape = mma_init.partition_shape_C((self.tm, self.bn))
                tCtAcc_fake = mma_init.make_fragment_C(cute.append(acc_shape, self.acc_stages))

                if warp_idx == self.mma_warp_id:
                    tCtAcc_base = cute.make_tensor(
                        tmem.retrieve_ptr(self.acc_dtype), tCtAcc_fake.layout
                    )
                    tCrK = mma_init.make_fragment_A(sK)
                    tCrQ = mma_init.make_fragment_B(sQ)
                    q_cons = pipeline.make_pipeline_state(pipeline.PipelineUserType.Consumer, 1)
                    k_cons = pipeline.make_pipeline_state(
                        pipeline.PipelineUserType.Consumer, self.k_stages
                    )
                    acc_prod = pipeline.make_pipeline_state(
                        pipeline.PipelineUserType.Producer, self.acc_stages
                    )
                    q_pipe.consumer_wait(q_cons)
                    peek_f = k_pipe.consumer_try_wait(k_cons)
                    for local_t in cutlass.range(n_my_tiles, unroll=1):
                        k_pipe.consumer_wait(k_cons, peek_f)
                        acc_pipe.producer_acquire(acc_prod)
                        k_st = k_cons.index
                        acc_cur = tCtAcc_base[None, None, None, acc_prod.index]
                        tcgen05_gemm_zero_init(
                            mma_init,
                            mma_acc,
                            acc_cur,
                            tCrK[None, None, None, k_st],
                            tCrQ[None, None, None, 0],
                        )
                        acc_pipe.producer_commit(acc_prod)
                        acc_prod.advance()
                        k_pipe.consumer_release(k_cons)
                        k_cons.advance()
                        peek_f = (
                            k_pipe.consumer_try_wait(k_cons)
                            if local_t + Int32(1) < n_my_tiles
                            else Boolean(True)
                        )
                    q_pipe.consumer_release(q_cons)

                if warp_idx < 4:
                    tCtAcc_base = cute.make_tensor(
                        tmem.retrieve_ptr(self.acc_dtype), tCtAcc_fake.layout
                    )
                    epi_tile = (self.tm, 32)
                    tAcc_epi = cute.flat_divide(tCtAcc_base[((None, None), 0, 0, None)], epi_tile)
                    copy_t2r = cute.make_copy_atom(
                        tcgen05.Ld32x32bOp(tcgen05.Repetition.x32), self.acc_dtype
                    )
                    tiled_t2r = tcgen05.make_tmem_copy(copy_t2r, tAcc_epi[(None, None, 0, 0, 0)])
                    thr_t2r = tiled_t2r.get_slice(tidx)
                    tTR_tAcc = thr_t2r.partition_S(tAcc_epi)
                    cAcc = cute.flat_divide(
                        cute.make_identity_tensor((self.tm, self.bn)), epi_tile
                    )
                    tTR_cAcc = thr_t2r.partition_D(cAcc)
                    rDot = cute.make_rmem_tensor(
                        tTR_cAcc[None, None, None, 0, 0].shape, self.acc_dtype
                    )
                    rW = cute.make_rmem_tensor(cute.make_layout((self.h_local,)), Float32)
                    for h in cutlass.range_constexpr(self.h_local):
                        rW[h] = sW[h]
                    acc_cons = pipeline.make_pipeline_state(
                        pipeline.PipelineUserType.Consumer, self.acc_stages
                    )
                    for local_t in cutlass.range(n_my_tiles, unroll=1):
                        ct = t_start + local_t
                        acc_pipe.consumer_wait(acc_cons)
                        acc_st = acc_cons.index
                        s_slot = ct * Int32(self.tm) + tidx
                        cute.copy(tiled_t2r, tTR_tAcc[None, None, None, 0, 0, acc_st], rDot)
                        if s_slot < n_cv:
                            sc_val = _cute_reduce_heads_tree(
                                rDot,
                                rW,
                                0,
                                0,
                                self.h_local,
                                sm_scale,
                                weight_scale,
                                self.apply_sm_scale,
                                self.apply_w_scale,
                            )
                            mScores[Int64(q_local), Int64(s_slot)] = sc_val
                        cute.arch.fence_view_async_tmem_load()
                        acc_pipe.consumer_release(acc_cons)
                        acc_cons.advance()
            else:
                if warp_idx != self.tma_warp_id:
                    tmem.wait_for_alloc()

            tmem.relinquish_alloc_permit()
            tmem_free_bar.arrive_and_wait()
            tmem.free(tmem.retrieve_ptr(self.acc_dtype))

    class _Dsv41RadixTopkSm100:
        """Exact 11-11-10 bit Radix-Select Top-K with optional candidate-block remap & offset shift.

        Enforces canonical ``(score desc, index asc)`` tie-break with ``-0.0 -> +0.0``,
        emitting strictly ascending left-aligned valid ``int32`` indices (shifted by
        ``index_offset``) followed strictly by ``-1`` sentinels.
        """

        def __init__(self, num_threads: int = 256, has_cand_remap: bool = False):
            assert num_threads in (256, 512)
            self.num_threads = num_threads
            self.num_warps = num_threads // 32
            self.hist_per_thr_2048 = 2048 // num_threads
            self.hist_per_thr_1024 = 1024 // num_threads
            self.has_cand_remap = bool(has_cand_remap)

        @cute.jit
        def __call__(
            self,
            mScores: cute.Tensor,      # [M_slab, L_stride] fp32
            mNVis: cute.Tensor,        # [T_q] int32
            mCandBlocks: cute.Tensor,  # [T_q, topk_blocks] int32 (dummy if not has_cand_remap)
            mOut: cute.Tensor,         # [T_q, top_k] int32
            q_start: Int32,
            m_slab: Int32,
            l_stride: Int64,
            top_k: Int32,
            max_n_vis: Int32,
            index_offset: Int32,
            cand_block_size: Int32,
            stream,
        ):
            @cute.struct
            class SharedStorage:
                hist: cute.struct.Align[cute.struct.MemRange[Int32, 2048], 128]
                cand: cute.struct.Align[cute.struct.MemRange[Uint32, 4096], 128]
                warp_sums: cute.struct.Align[cute.struct.MemRange[Int32, 64], 128]
                state: cute.struct.Align[cute.struct.MemRange[Int32, 16], 128]

            self.shared_storage = SharedStorage
            self.kernel(
                mScores,
                mNVis,
                mCandBlocks,
                mOut,
                q_start,
                m_slab,
                l_stride,
                top_k,
                max_n_vis,
                index_offset,
                cand_block_size,
            ).launch(
                grid=(m_slab, 1, 1),
                block=(self.num_threads, 1, 1),
                stream=stream,
            )

        @cute.kernel
        def kernel(
            self,
            mScores,
            mNVis,
            mCandBlocks,
            mOut,
            q_start: Int32,
            m_slab: Int32,
            l_stride: Int64,
            top_k: Int32,
            max_n_vis: Int32,
            index_offset: Int32,
            cand_block_size: Int32,
        ):
            tidx, _, _ = cute.arch.thread_idx()
            bidx, _, _ = cute.arch.block_idx()

            smem = cutlass.utils.SmemAllocator()
            storage = smem.allocate(self.shared_storage)
            s_hist = storage.hist.get_tensor(cute.make_layout((2048,)))
            s_cand = storage.cand.get_tensor(cute.make_layout((4096,)))
            s_cand_u32 = Uint32(storage.cand.data_ptr().toint())
            s_warp = storage.warp_sums.get_tensor(cute.make_layout((64,)))
            s_state = storage.state.get_tensor(cute.make_layout((16,)))

            row_global = Int64(q_start) + Int64(bidx)
            row_local = Int64(bidx)
            n_vis = mNVis[row_global]
            if n_vis < Int32(0):
                n_vis = Int32(0)
            if max_n_vis > Int32(0) and n_vis > max_n_vis:
                n_vis = max_n_vis

            if n_vis <= top_k:
                c = tidx
                while c < top_k:
                    val = Int32(-1)
                    if c < n_vis:
                        if cutlass.const_expr(self.has_cand_remap):
                            ci = c // cand_block_size
                            ro = c - ci * cand_block_size
                            val = mCandBlocks[row_global, Int64(ci)] * cand_block_size + ro + index_offset
                        else:
                            val = c + index_offset
                    mOut[row_global, Int64(c)] = val
                    c = c + Int32(self.num_threads)
            else:
                warp_id = tidx >> Int32(5)
                lane_id = tidx & Int32(31)

                row_base_addr = (mScores.iterator + row_local * l_stride).toint()
                can_v4 = (row_base_addr & Int64(15)) == Int64(0)
                n_vec4 = (n_vis >> Int32(2)) if can_v4 else Int32(0)
                tail_start = n_vec4 << Int32(2)

                # ---- Pass 1: top 11 bits (2048 bins) ----
                for k in cutlass.range_constexpr(self.hist_per_thr_2048):
                    s_hist[tidx + Int32(k * self.num_threads)] = Int32(0)
                cute.arch.sync_threads()

                vi = tidx
                while vi < n_vec4:
                    addr = row_base_addr + Int64(vi) * Int64(16)
                    f0, f1, f2, f3 = ld_global_v4_f32(addr)
                    cute.arch.atomic_add(
                        s_hist.iterator + Int32(f32_to_ordered_u32(f0) >> Uint32(21)),
                        Int32(1),
                        scope="cta",
                    )
                    cute.arch.atomic_add(
                        s_hist.iterator + Int32(f32_to_ordered_u32(f1) >> Uint32(21)),
                        Int32(1),
                        scope="cta",
                    )
                    cute.arch.atomic_add(
                        s_hist.iterator + Int32(f32_to_ordered_u32(f2) >> Uint32(21)),
                        Int32(1),
                        scope="cta",
                    )
                    cute.arch.atomic_add(
                        s_hist.iterator + Int32(f32_to_ordered_u32(f3) >> Uint32(21)),
                        Int32(1),
                        scope="cta",
                    )
                    vi = vi + Int32(self.num_threads)
                j = tail_start + tidx
                while j < n_vis:
                    u = f32_to_ordered_u32(mScores[row_local, Int64(j)])
                    cute.arch.atomic_add(
                        s_hist.iterator + Int32(u >> Uint32(21)), Int32(1), scope="cta"
                    )
                    j = j + Int32(self.num_threads)
                cute.arch.sync_threads()

                b_hi = Int32(2047) - tidx * Int32(self.hist_per_thr_2048)
                s_local = Int32(0)
                for idx_k in cutlass.range_constexpr(self.hist_per_thr_2048):
                    s_local = s_local + s_hist[b_hi - Int32(idx_k)]

                w_scan = s_local
                for off in cutlass.range_constexpr(5):
                    sh = Int32(1 << off)
                    up = shfl_up_s32(w_scan, sh)
                    if lane_id >= sh:
                        w_scan = w_scan + up
                if lane_id == Int32(31):
                    s_warp[warp_id] = w_scan
                cute.arch.sync_threads()
                if warp_id == Int32(0):
                    wv = s_warp[lane_id] if lane_id < Int32(self.num_warps) else Int32(0)
                    for off in cutlass.range_constexpr(4):
                        sh = Int32(1 << off)
                        up = shfl_up_s32(wv, sh)
                        if lane_id >= sh:
                            wv = wv + up
                    if lane_id < Int32(self.num_warps):
                        s_warp[lane_id] = wv
                cute.arch.sync_threads()
                w_base = s_warp[warp_id - Int32(1)] if warp_id > Int32(0) else Int32(0)
                before = w_base + (w_scan - s_local)

                if before < top_k and before + s_local >= top_k:
                    acc = before
                    found_b = Int32(-1)
                    found_rem = Int32(0)
                    found_cnt = Int32(0)
                    for idx_k in cutlass.range_constexpr(self.hist_per_thr_2048):
                        ck = s_hist[b_hi - Int32(idx_k)]
                        if found_b < Int32(0) and acc + ck >= top_k:
                            found_b = b_hi - Int32(idx_k)
                            found_rem = top_k - acc
                            found_cnt = ck
                        acc = acc + ck
                    s_state[0] = found_b
                    s_state[1] = found_rem
                    s_state[2] = found_cnt
                cute.arch.sync_threads()

                b1 = s_state[0]
                rem1 = s_state[1]
                cnt1 = s_state[2]

                tau = Uint32(0)
                tie_needed = Int32(0)
                done = Int32(0)
                if cnt1 == rem1 and b1 > Int32(0):
                    tau = (Uint32(b1) << Uint32(21)) - Uint32(1)
                    tie_needed = Int32(0)
                    done = Int32(1)

                # ---- Pass 2: middle 11 bits ----
                b2 = Int32(0)
                rem2 = Int32(0)
                cnt2 = Int32(0)
                use_smem_cand = Int32(1) if cnt1 <= Int32(4096) else Int32(0)
                if done == Int32(0):
                    for k in cutlass.range_constexpr(self.hist_per_thr_2048):
                        s_hist[tidx + Int32(k * self.num_threads)] = Int32(0)
                    if tidx == Int32(0):
                        s_state[3] = Int32(0)
                        s_state[4] = Int32(0)
                    cute.arch.sync_threads()

                    any_low10 = Int32(0)
                    vi = tidx
                    while vi < n_vec4:
                        addr = row_base_addr + Int64(vi) * Int64(16)
                        f0, f1, f2, f3 = ld_global_v4_f32(addr)
                        for fv in (f0, f1, f2, f3):
                            u = f32_to_ordered_u32(fv)
                            if Int32(u >> Uint32(21)) == b1:
                                b = Int32((u >> Uint32(10)) & Uint32(0x7FF))
                                cute.arch.atomic_add(s_hist.iterator + b, Int32(1), scope="cta")
                                if (u & Uint32(0x3FF)) != Uint32(0):
                                    any_low10 = Int32(1)
                                if use_smem_cand != Int32(0):
                                    pos = cute.arch.atomic_add(
                                        s_state.iterator + Int32(4), Int32(1), scope="cta"
                                    )
                                    s_cand[pos] = u
                        vi = vi + Int32(self.num_threads)
                    j = tail_start + tidx
                    while j < n_vis:
                        u = f32_to_ordered_u32(mScores[row_local, Int64(j)])
                        if Int32(u >> Uint32(21)) == b1:
                            b = Int32((u >> Uint32(10)) & Uint32(0x7FF))
                            cute.arch.atomic_add(s_hist.iterator + b, Int32(1), scope="cta")
                            if (u & Uint32(0x3FF)) != Uint32(0):
                                any_low10 = Int32(1)
                            if use_smem_cand != Int32(0):
                                pos = cute.arch.atomic_add(
                                    s_state.iterator + Int32(4), Int32(1), scope="cta"
                                )
                                s_cand[pos] = u
                        j = j + Int32(self.num_threads)
                    if any_low10 != Int32(0):
                        s_state[3] = Int32(1)
                    cute.arch.sync_threads()

                    s_local = Int32(0)
                    for idx_k in cutlass.range_constexpr(self.hist_per_thr_2048):
                        s_local = s_local + s_hist[b_hi - Int32(idx_k)]

                    w_scan = s_local
                    for off in cutlass.range_constexpr(5):
                        sh = Int32(1 << off)
                        up = shfl_up_s32(w_scan, sh)
                        if lane_id >= sh:
                            w_scan = w_scan + up
                    if lane_id == Int32(31):
                        s_warp[warp_id] = w_scan
                    cute.arch.sync_threads()
                    if warp_id == Int32(0):
                        wv = s_warp[lane_id] if lane_id < Int32(self.num_warps) else Int32(0)
                        for off in cutlass.range_constexpr(4):
                            sh = Int32(1 << off)
                            up = shfl_up_s32(wv, sh)
                            if lane_id >= sh:
                                wv = wv + up
                        if lane_id < Int32(self.num_warps):
                            s_warp[lane_id] = wv
                    cute.arch.sync_threads()
                    w_base = s_warp[warp_id - Int32(1)] if warp_id > Int32(0) else Int32(0)
                    before = w_base + (w_scan - s_local)

                    if before < rem1 and before + s_local >= rem1:
                        acc = before
                        found_b = Int32(-1)
                        found_rem = Int32(0)
                        found_cnt = Int32(0)
                        for idx_k in cutlass.range_constexpr(self.hist_per_thr_2048):
                            ck = s_hist[b_hi - Int32(idx_k)]
                            if found_b < Int32(0) and acc + ck >= rem1:
                                found_b = b_hi - Int32(idx_k)
                                found_rem = rem1 - acc
                                found_cnt = ck
                            acc = acc + ck
                        s_state[0] = found_b
                        s_state[1] = found_rem
                        s_state[2] = found_cnt
                    cute.arch.sync_threads()

                    b2 = s_state[0]
                    rem2 = s_state[1]
                    cnt2 = s_state[2]
                    has_low10 = s_state[3]
                    prefix22 = (Uint32(b1) << Uint32(11)) | Uint32(b2)
                    if cnt2 == rem2 and prefix22 > Uint32(0):
                        tau = (prefix22 << Uint32(10)) - Uint32(1)
                        tie_needed = Int32(0)
                        done = Int32(1)
                    elif has_low10 == Int32(0):
                        tau = prefix22 << Uint32(10)
                        tie_needed = rem2
                        done = Int32(1)

                # ---- Pass 3: bottom 10 bits ----
                if done == Int32(0):
                    prefix22 = (Uint32(b1) << Uint32(11)) | Uint32(b2)
                    for k in cutlass.range_constexpr(self.hist_per_thr_1024):
                        s_hist[tidx + Int32(k * self.num_threads)] = Int32(0)
                    cute.arch.sync_threads()

                    if use_smem_cand != Int32(0):
                        ci = tidx
                        while ci < cnt1:
                            u = s_cand[ci]
                            if (u >> Uint32(10)) == prefix22:
                                cute.arch.atomic_add(
                                    s_hist.iterator + Int32(u & Uint32(0x3FF)),
                                    Int32(1),
                                    scope="cta",
                                )
                            ci = ci + Int32(self.num_threads)
                    else:
                        vi = tidx
                        while vi < n_vec4:
                            addr = row_base_addr + Int64(vi) * Int64(16)
                            f0, f1, f2, f3 = ld_global_v4_f32(addr)
                            for fv in (f0, f1, f2, f3):
                                u = f32_to_ordered_u32(fv)
                                if (u >> Uint32(10)) == prefix22:
                                    cute.arch.atomic_add(
                                        s_hist.iterator + Int32(u & Uint32(0x3FF)),
                                        Int32(1),
                                        scope="cta",
                                    )
                            vi = vi + Int32(self.num_threads)
                        j = tail_start + tidx
                        while j < n_vis:
                            u = f32_to_ordered_u32(mScores[row_local, Int64(j)])
                            if (u >> Uint32(10)) == prefix22:
                                cute.arch.atomic_add(
                                    s_hist.iterator + Int32(u & Uint32(0x3FF)),
                                    Int32(1),
                                    scope="cta",
                                )
                            j = j + Int32(self.num_threads)
                    cute.arch.sync_threads()

                    b3_hi = Int32(1023) - tidx * Int32(self.hist_per_thr_1024)
                    s_local = Int32(0)
                    for idx_k in cutlass.range_constexpr(self.hist_per_thr_1024):
                        s_local = s_local + s_hist[b3_hi - Int32(idx_k)]

                    w_scan = s_local
                    for off in cutlass.range_constexpr(5):
                        sh = Int32(1 << off)
                        up = shfl_up_s32(w_scan, sh)
                        if lane_id >= sh:
                            w_scan = w_scan + up
                    if lane_id == Int32(31):
                        s_warp[warp_id] = w_scan
                    cute.arch.sync_threads()
                    if warp_id == Int32(0):
                        wv = s_warp[lane_id] if lane_id < Int32(self.num_warps) else Int32(0)
                        for off in cutlass.range_constexpr(4):
                            sh = Int32(1 << off)
                            up = shfl_up_s32(wv, sh)
                            if lane_id >= sh:
                                wv = wv + up
                        if lane_id < Int32(self.num_warps):
                            s_warp[lane_id] = wv
                    cute.arch.sync_threads()
                    w_base = s_warp[warp_id - Int32(1)] if warp_id > Int32(0) else Int32(0)
                    before = w_base + (w_scan - s_local)

                    if before < rem2 and before + s_local >= rem2:
                        acc = before
                        found_b = Int32(-1)
                        found_rem = Int32(0)
                        found_cnt = Int32(0)
                        for idx_k in cutlass.range_constexpr(self.hist_per_thr_1024):
                            dk = s_hist[b3_hi - Int32(idx_k)]
                            if found_b < Int32(0) and acc + dk >= rem2:
                                found_b = b3_hi - Int32(idx_k)
                                found_rem = rem2 - acc
                                found_cnt = dk
                            acc = acc + dk
                        s_state[0] = found_b
                        s_state[1] = found_rem
                        s_state[2] = found_cnt
                    cute.arch.sync_threads()

                    b3 = s_state[0]
                    tie_needed = s_state[1]
                    cnt3 = s_state[2]
                    tau = (prefix22 << Uint32(10)) | Uint32(b3)
                    if cnt3 == tie_needed and tau > Uint32(0):
                        tau = tau - Uint32(1)
                        tie_needed = Int32(0)

                # ---- Pass 4: 1-Barrier v4 Ping-Pong Ascending Stream Compaction + Remap/Offset ----
                if tie_needed == Int32(0):
                    is_pos_tau = tau >= Uint32(0x80000000)
                    tau_s32 = Int32(tau ^ Uint32(0x80000000))
                    stage_smem = top_k <= Int32(4096)
                    out_seen = Int32(0)
                    vbase = Int32(0)
                    step_v4 = Int32(self.num_threads)
                    pp = Int32(0)
                    while vbase < n_vec4 and out_seen < top_k:
                        vi = vbase + tidx
                        gt0 = Int32(0)
                        gt1 = Int32(0)
                        gt2 = Int32(0)
                        gt3 = Int32(0)
                        if vi < n_vec4:
                            addr = row_base_addr + Int64(vi) * Int64(16)
                            f0, f1, f2, f3 = ld_global_v4_f32(addr)
                            if is_pos_tau:
                                gt0 = Int32(1) if bitcast_f32_to_i32(f0) > tau_s32 else Int32(0)
                                gt1 = Int32(1) if bitcast_f32_to_i32(f1) > tau_s32 else Int32(0)
                                gt2 = Int32(1) if bitcast_f32_to_i32(f2) > tau_s32 else Int32(0)
                                gt3 = Int32(1) if bitcast_f32_to_i32(f3) > tau_s32 else Int32(0)
                            else:
                                gt0 = Int32(1) if f32_to_ordered_u32(f0) > tau else Int32(0)
                                gt1 = Int32(1) if f32_to_ordered_u32(f1) > tau else Int32(0)
                                gt2 = Int32(1) if f32_to_ordered_u32(f2) > tau else Int32(0)
                                gt3 = Int32(1) if f32_to_ordered_u32(f3) > tau else Int32(0)
                        my_gt = gt0 + gt1 + gt2 + gt3
                        w_scan = my_gt
                        for off in cutlass.range_constexpr(5):
                            sh = Int32(1 << off)
                            up = shfl_up_s32(w_scan, sh)
                            if lane_id >= sh:
                                w_scan = w_scan + up
                        w_off_base = pp * Int32(32)
                        if lane_id == Int32(31):
                            s_warp[w_off_base + warp_id] = w_scan
                        cute.arch.sync_threads()
                        warp_off = Int32(0)
                        block_tot = Int32(0)
                        for w in cutlass.range_constexpr(self.num_warps):
                            wt = s_warp[w_off_base + Int32(w)]
                            if Int32(w) < warp_id:
                                warp_off = warp_off + wt
                            block_tot = block_tot + wt
                        if my_gt != Int32(0):
                            pos = out_seen + warp_off + (w_scan - my_gt)
                            j0 = vi << Int32(2)
                            for rk, gk in ((0, gt0), (1, gt1), (2, gt2), (3, gt3)):
                                if gk != Int32(0):
                                    s_val = j0 + Int32(rk)
                                    if cutlass.const_expr(self.has_cand_remap):
                                        ci = s_val // cand_block_size
                                        ro = s_val - ci * cand_block_size
                                        emit_v = (
                                            mCandBlocks[row_global, Int64(ci)] * cand_block_size
                                            + ro
                                            + index_offset
                                        )
                                    else:
                                        emit_v = s_val + index_offset
                                    if stage_smem:
                                        s_cand[pos] = Uint32(emit_v)
                                    else:
                                        mOut[row_global, Int64(pos)] = emit_v
                                    pos = pos + Int32(1)
                        out_seen = out_seen + block_tot
                        vbase = vbase + step_v4
                        pp = Int32(1) - pp

                    base = tail_start
                    while base < n_vis and out_seen < top_k:
                        j = base + tidx
                        my_gt = Int32(0)
                        if j < n_vis:
                            my_gt = (
                                Int32(1)
                                if f32_to_ordered_u32(mScores[row_local, Int64(j)]) > tau
                                else Int32(0)
                            )
                        w_scan = my_gt
                        for off in cutlass.range_constexpr(5):
                            sh = Int32(1 << off)
                            up = shfl_up_s32(w_scan, sh)
                            if lane_id >= sh:
                                w_scan = w_scan + up
                        w_off_base = pp * Int32(32)
                        if lane_id == Int32(31):
                            s_warp[w_off_base + warp_id] = w_scan
                        cute.arch.sync_threads()
                        warp_off = Int32(0)
                        block_tot = Int32(0)
                        for w in cutlass.range_constexpr(self.num_warps):
                            wt = s_warp[w_off_base + Int32(w)]
                            if Int32(w) < warp_id:
                                warp_off = warp_off + wt
                            block_tot = block_tot + wt
                        if my_gt != Int32(0):
                            pos = out_seen + warp_off + (w_scan - my_gt)
                            if cutlass.const_expr(self.has_cand_remap):
                                ci = j // cand_block_size
                                ro = j - ci * cand_block_size
                                emit_v = (
                                    mCandBlocks[row_global, Int64(ci)] * cand_block_size
                                    + ro
                                    + index_offset
                                )
                            else:
                                emit_v = j + index_offset
                            if stage_smem:
                                s_cand[pos] = Uint32(emit_v)
                            else:
                                mOut[row_global, Int64(pos)] = emit_v
                        out_seen = out_seen + block_tot
                        base = base + Int32(self.num_threads)
                        pp = Int32(1) - pp

                    if stage_smem:
                        cute.arch.sync_threads()
                        out_row_addr = (mOut.iterator + row_global * Int64(top_k)).toint()
                        if ((out_row_addr & Int64(15)) == Int64(0)) and (
                            (top_k & Int32(3)) == Int32(0)
                        ):
                            n_out_v4 = top_k >> Int32(2)
                            oi = tidx
                            while oi < n_out_v4:
                                u0, u1, u2, u3 = ld_shared_v4_u32(
                                    s_cand_u32 + Uint32(oi * Int32(16))
                                )
                                st_global_v4_u32(
                                    out_row_addr + Int64(oi) * Int64(16), u0, u1, u2, u3
                                )
                                oi = oi + Int32(self.num_threads)
                        else:
                            oi = tidx
                            while oi < top_k:
                                mOut[row_global, Int64(oi)] = Int32(s_cand[oi])
                                oi = oi + Int32(self.num_threads)
                else:
                    gt_seen = Int32(0)
                    eq_seen = Int32(0)
                    out_seen = Int32(0)
                    vbase = Int32(0)
                    step_v4 = Int32(self.num_threads)
                    pp = Int32(0)
                    while vbase < n_vec4 and out_seen < top_k:
                        vi = vbase + tidx
                        gt0 = Int32(0)
                        gt1 = Int32(0)
                        gt2 = Int32(0)
                        gt3 = Int32(0)
                        eq0 = Int32(0)
                        eq1 = Int32(0)
                        eq2 = Int32(0)
                        eq3 = Int32(0)
                        if vi < n_vec4:
                            addr = row_base_addr + Int64(vi) * Int64(16)
                            f0, f1, f2, f3 = ld_global_v4_f32(addr)
                            u0 = f32_to_ordered_u32(f0)
                            u1 = f32_to_ordered_u32(f1)
                            u2 = f32_to_ordered_u32(f2)
                            u3 = f32_to_ordered_u32(f3)
                            gt0 = Int32(1) if u0 > tau else Int32(0)
                            gt1 = Int32(1) if u1 > tau else Int32(0)
                            gt2 = Int32(1) if u2 > tau else Int32(0)
                            gt3 = Int32(1) if u3 > tau else Int32(0)
                            eq0 = Int32(1) if u0 == tau else Int32(0)
                            eq1 = Int32(1) if u1 == tau else Int32(0)
                            eq2 = Int32(1) if u2 == tau else Int32(0)
                            eq3 = Int32(1) if u3 == tau else Int32(0)
                        my_gt = gt0 + gt1 + gt2 + gt3
                        my_eq = eq0 + eq1 + eq2 + eq3
                        packed = (my_gt << Int32(16)) | my_eq
                        w_scan = packed
                        for off in cutlass.range_constexpr(5):
                            sh = Int32(1 << off)
                            up = shfl_up_s32(w_scan, sh)
                            if lane_id >= sh:
                                w_scan = w_scan + up
                        w_off_base = pp * Int32(32)
                        if lane_id == Int32(31):
                            s_warp[w_off_base + warp_id] = w_scan
                        cute.arch.sync_threads()
                        warp_off_p = Int32(0)
                        block_tot_p = Int32(0)
                        for w in cutlass.range_constexpr(self.num_warps):
                            wt = s_warp[w_off_base + Int32(w)]
                            if Int32(w) < warp_id:
                                warp_off_p = warp_off_p + wt
                            block_tot_p = block_tot_p + wt
                        if packed != Int32(0):
                            in_warp_p = w_scan - packed
                            gt_cur = gt_seen + (warp_off_p >> Int32(16)) + (in_warp_p >> Int32(16))
                            eq_cur = (
                                eq_seen
                                + (warp_off_p & Int32(0xFFFF))
                                + (in_warp_p & Int32(0xFFFF))
                            )
                            j0 = vi << Int32(2)
                            for rk, gk, ek in (
                                (0, gt0, eq0),
                                (1, gt1, eq1),
                                (2, gt2, eq2),
                                (3, gt3, eq3),
                            ):
                                if gk != Int32(0):
                                    s_val = j0 + Int32(rk)
                                    if cutlass.const_expr(self.has_cand_remap):
                                        ci = s_val // cand_block_size
                                        ro = s_val - ci * cand_block_size
                                        emit_v = (
                                            mCandBlocks[row_global, Int64(ci)] * cand_block_size
                                            + ro
                                            + index_offset
                                        )
                                    else:
                                        emit_v = s_val + index_offset
                                    eq_taken = eq_cur if eq_cur < tie_needed else tie_needed
                                    mOut[row_global, Int64(gt_cur + eq_taken)] = emit_v
                                    gt_cur = gt_cur + Int32(1)
                                elif ek != Int32(0):
                                    if eq_cur < tie_needed:
                                        s_val = j0 + Int32(rk)
                                        if cutlass.const_expr(self.has_cand_remap):
                                            ci = s_val // cand_block_size
                                            ro = s_val - ci * cand_block_size
                                            emit_v = (
                                                mCandBlocks[row_global, Int64(ci)]
                                                * cand_block_size
                                                + ro
                                                + index_offset
                                            )
                                        else:
                                            emit_v = s_val + index_offset
                                        mOut[row_global, Int64(gt_cur + eq_cur)] = emit_v
                                    eq_cur = eq_cur + Int32(1)
                        gt_seen = gt_seen + (block_tot_p >> Int32(16))
                        eq_seen = eq_seen + (block_tot_p & Int32(0xFFFF))
                        eq_taken_all = eq_seen if eq_seen < tie_needed else tie_needed
                        out_seen = gt_seen + eq_taken_all
                        vbase = vbase + step_v4
                        pp = Int32(1) - pp

                    base = tail_start
                    while base < n_vis and out_seen < top_k:
                        j = base + tidx
                        my_gt = Int32(0)
                        my_eq = Int32(0)
                        if j < n_vis:
                            u = f32_to_ordered_u32(mScores[row_local, Int64(j)])
                            my_gt = Int32(1) if u > tau else Int32(0)
                            my_eq = Int32(1) if u == tau else Int32(0)
                        packed = (my_gt << Int32(16)) | my_eq
                        w_scan = packed
                        for off in cutlass.range_constexpr(5):
                            sh = Int32(1 << off)
                            up = shfl_up_s32(w_scan, sh)
                            if lane_id >= sh:
                                w_scan = w_scan + up
                        w_off_base = pp * Int32(32)
                        if lane_id == Int32(31):
                            s_warp[w_off_base + warp_id] = w_scan
                        cute.arch.sync_threads()
                        warp_off_p = Int32(0)
                        block_tot_p = Int32(0)
                        for w in cutlass.range_constexpr(self.num_warps):
                            wt = s_warp[w_off_base + Int32(w)]
                            if Int32(w) < warp_id:
                                warp_off_p = warp_off_p + wt
                            block_tot_p = block_tot_p + wt
                        if packed != Int32(0):
                            in_warp_p = w_scan - packed
                            gt_cur = gt_seen + (warp_off_p >> Int32(16)) + (in_warp_p >> Int32(16))
                            eq_cur = (
                                eq_seen
                                + (warp_off_p & Int32(0xFFFF))
                                + (in_warp_p & Int32(0xFFFF))
                            )
                            if my_gt != Int32(0):
                                if cutlass.const_expr(self.has_cand_remap):
                                    ci = j // cand_block_size
                                    ro = j - ci * cand_block_size
                                    emit_v = (
                                        mCandBlocks[row_global, Int64(ci)] * cand_block_size
                                        + ro
                                        + index_offset
                                    )
                                else:
                                    emit_v = j + index_offset
                                eq_taken = eq_cur if eq_cur < tie_needed else tie_needed
                                mOut[row_global, Int64(gt_cur + eq_taken)] = emit_v
                            elif my_eq != Int32(0) and eq_cur < tie_needed:
                                if cutlass.const_expr(self.has_cand_remap):
                                    ci = j // cand_block_size
                                    ro = j - ci * cand_block_size
                                    emit_v = (
                                        mCandBlocks[row_global, Int64(ci)] * cand_block_size
                                        + ro
                                        + index_offset
                                    )
                                else:
                                    emit_v = j + index_offset
                                mOut[row_global, Int64(gt_cur + eq_cur)] = emit_v
                        gt_seen = gt_seen + (block_tot_p >> Int32(16))
                        eq_seen = eq_seen + (block_tot_p & Int32(0xFFFF))
                        eq_taken_all = eq_seen if eq_seen < tie_needed else tie_needed
                        out_seen = gt_seen + eq_taken_all
                        base = base + Int32(self.num_threads)
                        pp = Int32(1) - pp


# ============================================================================
# 4. SM100 Differentiable Student-Score Forward & Backward (dsa_indexer_loss)
# ============================================================================


@triton.jit(
    do_not_specialize=[
        "t_q",
        "t_kv",
        "top_k",
        "index_offset",
        "sm_scale",
        "weight_scale",
    ]
)
def _dsv41_student_scores_fwd_kernel(
    q_ptr,
    k_ptr,
    w_ptr,
    topk_ptr,
    doc_k_start_ptr,
    n_vis_ptr,
    out_ptr,
    t_q,
    t_kv,
    top_k,
    index_offset,
    sm_scale,
    weight_scale,
    stride_q_t,
    stride_q_h,
    stride_k_t,
    stride_w_t,
    stride_idx_t,
    stride_out_t,
    HAS_DOC_START: tl.constexpr,
    HAS_N_VIS: tl.constexpr,
    HAS_SM_SCALE: tl.constexpr,
    HAS_W_SCALE: tl.constexpr,
    H_LOCAL: tl.constexpr,
    D_IDX: tl.constexpr,
    H_PAD: tl.constexpr,
    D_PAD: tl.constexpr,
    BLOCK_S: tl.constexpr,
) -> None:
    """0-ULP selected student scores ``[T_q, top_k]`` matching balanced binary-tree scoring.

    Uses 1 CTA per query so ``Q`` and ``weights`` are loaded once and reused across all
    ``top_k`` selected keys (16x lower Q HBM traffic than 2D-split launches).
    Expects unit-stride innermost dimensions for ``q``, ``k``, and ``w``.
    """
    row = tl.program_id(0).to(tl.int64)
    if row >= (t_q + tl.zeros((), dtype=tl.int64)):
        return
    tk_i64 = top_k + tl.zeros((), dtype=tl.int64)
    t_kv_i64 = t_kv + tl.zeros((), dtype=tl.int64)
    off_i64 = index_offset + tl.zeros((), dtype=tl.int64)

    s_it = stride_idx_t + tl.zeros((), dtype=tl.int64)
    s_ot = stride_out_t + tl.zeros((), dtype=tl.int64)
    s_kt = stride_k_t + tl.zeros((), dtype=tl.int64)
    s_qt = stride_q_t + tl.zeros((), dtype=tl.int64)
    s_qh = stride_q_h + tl.zeros((), dtype=tl.int64)
    s_wt = stride_w_t + tl.zeros((), dtype=tl.int64)

    dk = tl.load(doc_k_start_ptr + row).to(tl.int64) if HAS_DOC_START else tl.zeros((), dtype=tl.int64)
    nv = tl.load(n_vis_ptr + row).to(tl.int64) if HAS_N_VIS else t_kv_i64

    d_offs = tl.arange(0, D_PAD).to(tl.int64)
    h_offs = tl.arange(0, H_PAD).to(tl.int64)
    d_mask = d_offs < D_IDX
    h_mask = h_offs < H_LOCAL

    q_tile = tl.load(
        q_ptr + row * s_qt + h_offs[None, :] * s_qh + d_offs[:, None],
        mask=h_mask[None, :] & d_mask[:, None],
        other=0.0,
    )
    w_row = tl.load(w_ptr + row * s_wt + h_offs, mask=h_mask, other=0.0).to(tl.float32)
    w_eff = tl_mul_rn(w_row, weight_scale) if HAS_W_SCALE else w_row

    oob_vec = tl.zeros((BLOCK_S,), dtype=tl.int32)
    for s0 in range(0, top_k, BLOCK_S):
        s_offs = (s0 + tl.arange(0, BLOCK_S)).to(tl.int64)
        s_mask = s_offs < tk_i64
        raw_idx = tl.load(topk_ptr + row * s_it + s_offs, mask=s_mask, other=-1).to(tl.int64)
        idx_doc = tl.where(raw_idx >= 0, raw_idx - off_i64, -1)
        valid_doc = s_mask & (idx_doc >= 0) & (idx_doc < nv)
        k_idx = dk + idx_doc
        k_in = (k_idx >= 0) & (k_idx < t_kv_i64)
        oob_vec = oob_vec | (valid_doc & (~k_in)).to(tl.int32)
        k_valid = valid_doc & k_in
        safe_k = tl.where(k_valid, k_idx, 0)

        k_tile = tl.load(
            k_ptr + safe_k[:, None] * s_kt + d_offs[None, :],
            mask=k_valid[:, None] & d_mask[None, :],
            other=0.0,
        )
        dots = tl.dot(k_tile, q_tile, out_dtype=tl.float32)
        scaled = tl_mul_rn(dots, sm_scale) if HAS_SM_SCALE else dots
        act = tl.maximum(scaled, 0.0)
        terms = tl.where((act > 0.0) & h_mask[None, :], tl_mul_rn(w_eff[None, :], act), 0.0)
        acc = _triton_reduce_heads_balanced_tree(terms, H_PAD=H_PAD, BLOCK_K=BLOCK_S)
        out_sc = tl.where(k_valid, acc, float("-inf"))
        tl.store(out_ptr + row * s_ot + s_offs, out_sc, mask=s_mask)

    tl.device_assert(
        tl.sum(oob_vec, axis=0) == 0, "dsv41_student_scores_fwd: key index out of bounds"
    )


@triton.jit(
    do_not_specialize=[
        "t_q",
        "t_kv",
        "index_offset",
        "sm_scale",
        "weight_scale",
    ]
)
def _dsv41_indexer_bwd_kernel(
    q_ptr,
    k_ptr,
    w_ptr,
    topk_ptr,
    doc_k_start_ptr,
    n_vis_ptr,
    grad_student_ptr,
    grad_q_ptr,
    grad_w_ptr,
    grad_k_ptr,
    t_q,
    t_kv,
    top_k,
    index_offset,
    sm_scale,
    weight_scale,
    stride_q_t,
    stride_q_h,
    stride_k_t,
    stride_w_t,
    stride_idx_t,
    stride_gs_t,
    stride_dq_t,
    stride_dq_h,
    stride_dw_t,
    stride_dk_t,
    HAS_DOC_START: tl.constexpr,
    HAS_N_VIS: tl.constexpr,
    HAS_SM_SCALE: tl.constexpr,
    HAS_W_SCALE: tl.constexpr,
    NEED_DQ: tl.constexpr,
    NEED_DK: tl.constexpr,
    NEED_DW: tl.constexpr,
    H_LOCAL: tl.constexpr,
    D_IDX: tl.constexpr,
    H_PAD: tl.constexpr,
    D_PAD: tl.constexpr,
    BLOCK_S: tl.constexpr,
) -> None:
    """SM100 Tensor-Core backward kernel for ``dsa_indexer_loss`` (``dQ, dK, dW``).

    Expects unit-stride innermost dimensions for ``q``, ``k``, ``w``, and output grad buffers.
    """
    row = tl.program_id(0).to(tl.int64)
    if row >= (t_q + tl.zeros((), dtype=tl.int64)):
        return

    t_kv_i64 = t_kv + tl.zeros((), dtype=tl.int64)
    tk_i64 = top_k + tl.zeros((), dtype=tl.int64)
    off_i64 = index_offset + tl.zeros((), dtype=tl.int64)
    dk_base = (
        tl.load(doc_k_start_ptr + row).to(tl.int64)
        if HAS_DOC_START
        else tl.zeros((), dtype=tl.int64)
    )
    nv = tl.load(n_vis_ptr + row).to(tl.int64) if HAS_N_VIS else t_kv_i64

    d_offs = tl.arange(0, D_PAD).to(tl.int64)
    h_offs = tl.arange(0, H_PAD).to(tl.int64)
    d_mask = d_offs < D_IDX
    h_mask = h_offs < H_LOCAL

    s_qt = stride_q_t + tl.zeros((), dtype=tl.int64)
    s_qh = stride_q_h + tl.zeros((), dtype=tl.int64)
    s_kt = stride_k_t + tl.zeros((), dtype=tl.int64)
    s_wt = stride_w_t + tl.zeros((), dtype=tl.int64)
    s_it = stride_idx_t + tl.zeros((), dtype=tl.int64)
    s_gt = stride_gs_t + tl.zeros((), dtype=tl.int64)
    s_dkt = stride_dk_t + tl.zeros((), dtype=tl.int64)

    # Keep a single BF16 Q copy in registers to eliminate local-memory spills on SM100.
    q_hd = tl.load(
        q_ptr + row * s_qt + h_offs[:, None] * s_qh + d_offs[None, :],
        mask=h_mask[:, None] & d_mask[None, :],
        other=0.0,
    )  # [H_PAD, D_PAD] bf16

    w_row = tl.load(w_ptr + row * s_wt + h_offs, mask=h_mask, other=0.0).to(tl.float32)
    w_eff = w_row * weight_scale if HAS_W_SCALE else w_row
    w_sm_eff = w_eff * sm_scale if HAS_SM_SCALE else w_eff

    dq_acc = tl.zeros((H_PAD, D_PAD), dtype=tl.float32)
    dw_acc = tl.zeros((H_PAD,), dtype=tl.float32)
    oob_vec = tl.zeros((BLOCK_S,), dtype=tl.int32)

    for s0 in range(0, top_k, BLOCK_S):
        s_offs = (s0 + tl.arange(0, BLOCK_S)).to(tl.int64)
        s_mask = s_offs < tk_i64
        raw_idx = tl.load(topk_ptr + row * s_it + s_offs, mask=s_mask, other=-1).to(tl.int64)
        idx_doc = tl.where(raw_idx >= 0, raw_idx - off_i64, -1)
        valid_doc = s_mask & (idx_doc >= 0) & (idx_doc < nv)
        k_idx = dk_base + idx_doc
        k_in = (k_idx >= 0) & (k_idx < t_kv_i64)
        oob_vec = oob_vec | (valid_doc & (~k_in)).to(tl.int32)
        k_valid = valid_doc & k_in
        safe_k = tl.where(k_valid, k_idx, 0)

        gs_raw = tl.load(grad_student_ptr + row * s_gt + s_offs, mask=s_mask, other=0.0).to(
            tl.float32
        )
        gs = tl.where(k_valid, gs_raw, 0.0)

        k_tile = tl.load(
            k_ptr + safe_k[:, None] * s_kt + d_offs[None, :],
            mask=k_valid[:, None] & d_mask[None, :],
            other=0.0,
        )  # [BLOCK_S, D_PAD] bf16

        dots = tl.dot(k_tile, tl.trans(q_hd), out_dtype=tl.float32)  # [BLOCK_S, H_PAD]
        scaled = dots * sm_scale if HAS_SM_SCALE else dots
        act = tl.maximum(scaled, 0.0)
        pos_mask = (scaled > 0.0) & k_valid[:, None] & h_mask[None, :]

        if NEED_DW:
            if HAS_W_SCALE:
                dw_acc += tl.sum((gs[:, None] * weight_scale) * act, axis=0)
            else:
                dw_acc += tl.sum(gs[:, None] * act, axis=0)

        if NEED_DQ or NEED_DK:
            p_f32 = tl.where(pos_mask, gs[:, None] * w_sm_eff[None, :], 0.0)
            if NEED_DQ:
                dq_acc += tl.dot(
                    tl.trans(p_f32),
                    k_tile.to(tl.float32),
                    input_precision="tf32",
                    out_dtype=tl.float32,
                )
            if NEED_DK:
                dk_tile = tl.dot(
                    p_f32,
                    q_hd.to(tl.float32),
                    input_precision="tf32",
                    out_dtype=tl.float32,
                )
                tl.atomic_add(
                    grad_k_ptr + safe_k[:, None] * s_dkt + d_offs[None, :],
                    dk_tile,
                    mask=k_valid[:, None] & d_mask[None, :],
                    sem="relaxed",
                )

    tl.device_assert(tl.sum(oob_vec, axis=0) == 0, "dsv41_indexer_bwd: key index out of bounds")

    if NEED_DQ:
        s_dqt = stride_dq_t + tl.zeros((), dtype=tl.int64)
        s_dqh = stride_dq_h + tl.zeros((), dtype=tl.int64)
        tl.store(
            grad_q_ptr + row * s_dqt + h_offs[:, None] * s_dqh + d_offs[None, :],
            dq_acc.to(grad_q_ptr.dtype.element_ty),
            mask=h_mask[:, None] & d_mask[None, :],
        )
    if NEED_DW:
        s_dwt = stride_dw_t + tl.zeros((), dtype=tl.int64)
        tl.store(
            grad_w_ptr + row * s_dwt + h_offs,
            dw_acc.to(grad_w_ptr.dtype.element_ty),
            mask=h_mask,
        )


# ============================================================================
# 5. AOT Compilation & Dispatch Helpers
# ============================================================================


def _get_contig_score_sm100(
    h_local: int = 32,
    block_q: int = 8,
    apply_sm_scale: bool = False,
    apply_w_scale: bool = False,
) -> Any:
    key = (
        "dsv41_indexer_score_contig_sm100_v1",
        int(h_local),
        int(block_q),
        int(apply_sm_scale),
        int(apply_w_scale),
    )
    cached = _COMPILED_CACHE.get(key)
    if cached is not None:
        return cached
    with _CACHE_LOCK:
        cached = _COMPILED_CACHE.get(key)
        if cached is not None:
            return cached

        def _build():
            stream = cute.runtime.make_fake_stream(use_tvm_ffi_env_stream=True)
            fake_k = cute.runtime.make_fake_tensor(
                cutlass.BFloat16,
                (cute.sym_int64(), DSV41_INDEX_HEAD_DIM),
                (DSV41_INDEX_HEAD_DIM, 1),
                assumed_align=16,
            )
            fake_q = cute.runtime.make_fake_tensor(
                cutlass.BFloat16,
                (cute.sym_int64(), DSV41_INDEX_HEAD_DIM),
                (DSV41_INDEX_HEAD_DIM, 1),
                assumed_align=16,
            )
            fake_w = cute.runtime.make_fake_tensor(
                Float32,
                (cute.sym_int64(), int(h_local)),
                (int(h_local), 1),
                assumed_align=16,
            )
            fake_dk = cute.runtime.make_fake_tensor(
                Int32, (cute.sym_int64(),), (1,), assumed_align=4
            )
            fake_nv = cute.runtime.make_fake_tensor(
                Int32, (cute.sym_int64(),), (1,), assumed_align=4
            )
            fake_sc = cute.runtime.make_fake_tensor(
                Float32,
                (cute.sym_int64(), cute.sym_int64()),
                (cute.sym_int64(), 1),
                assumed_align=4,
            )
            return cute.compile(
                _Dsv41ScoreContigSm100(
                    h_local=h_local,
                    block_q=block_q,
                    k_stages=4,
                    acc_stages=2,
                    apply_sm_scale=apply_sm_scale,
                    apply_w_scale=apply_w_scale,
                ),
                fake_k,
                fake_q,
                fake_w,
                fake_dk,
                fake_nv,
                fake_sc,
                Int32(0),
                Int32(0),
                Int32(0),
                Int32(0),
                Float32(1.0),
                Float32(1.0),
                Int32(0),
                Int32(1),
                stream,
                options=_CUTE_COMPILE_OPTS,
            )

        fn = load_or_compile_cute_aot(
            key_parts=key,
            source_files=_AOT_SOURCES,
            compile_options=_CUTE_COMPILE_OPTS,
            cuda_arch="sm_100a",
            enable_tvm_ffi=True,
            build_fn=_build,
        )
        _COMPILED_CACHE[key] = fn
        return fn


def _get_paged_score_sm100(
    h_local: int,
    mode: str,
    apply_sm_scale: bool = False,
    apply_w_scale: bool = False,
) -> Any:
    key = (
        "dsv41_indexer_score_paged_sm100_v1",
        int(h_local),
        str(mode),
        int(apply_sm_scale),
        int(apply_w_scale),
    )
    cached = _COMPILED_CACHE.get(key)
    if cached is not None:
        return cached
    with _CACHE_LOCK:
        cached = _COMPILED_CACHE.get(key)
        if cached is not None:
            return cached

        def _build():
            stream = cute.runtime.make_fake_stream(use_tvm_ffi_env_stream=True)
            fake_k = cute.runtime.make_fake_tensor(
                cutlass.BFloat16,
                (cute.sym_int64(), DSV41_INDEX_HEAD_DIM),
                (DSV41_INDEX_HEAD_DIM, 1),
                assumed_align=16,
            )
            fake_q = cute.runtime.make_fake_tensor(
                cutlass.BFloat16,
                (cute.sym_int64(), DSV41_INDEX_HEAD_DIM),
                (DSV41_INDEX_HEAD_DIM, 1),
                assumed_align=16,
            )
            fake_w = cute.runtime.make_fake_tensor(
                Float32,
                (cute.sym_int64(), int(h_local)),
                (int(h_local), 1),
                assumed_align=16,
            )
            fake_bt = cute.runtime.make_fake_tensor(
                Int32,
                (cute.sym_int64(), cute.sym_int64()),
                (cute.sym_int64(), 1),
                assumed_align=4,
            )
            fake_req = cute.runtime.make_fake_tensor(
                Int32, (cute.sym_int64(),), (1,), assumed_align=4
            )
            fake_nv = cute.runtime.make_fake_tensor(
                Int32, (cute.sym_int64(),), (1,), assumed_align=4
            )
            fake_sc = cute.runtime.make_fake_tensor(
                Float32,
                (cute.sym_int64(), cute.sym_int64()),
                (cute.sym_int64(), 1),
                assumed_align=4,
            )
            if mode == "tma64":
                kernel_obj = _Dsv41ScorePagedSm100(
                    h_local=h_local,
                    use_gather4=False,
                    chunk_h=64,
                    k_stages=5,
                    acc_stages=2,
                    apply_sm_scale=apply_sm_scale,
                    apply_w_scale=apply_w_scale,
                )
            elif mode == "tma16":
                kernel_obj = _Dsv41ScorePagedSm100(
                    h_local=h_local,
                    use_gather4=False,
                    chunk_h=16,
                    k_stages=5,
                    acc_stages=2,
                    apply_sm_scale=apply_sm_scale,
                    apply_w_scale=apply_w_scale,
                )
            else:
                kernel_obj = _Dsv41ScorePagedSm100(
                    h_local=h_local,
                    use_gather4=True,
                    k_stages=4,
                    acc_stages=2,
                    apply_sm_scale=apply_sm_scale,
                    apply_w_scale=apply_w_scale,
                )
            return cute.compile(
                kernel_obj,
                fake_k,
                fake_q,
                fake_w,
                fake_bt,
                fake_req,
                fake_nv,
                fake_sc,
                Int32(0),
                Int32(0),
                Int32(16),
                Int32(4),
                Int32(0),
                Int32(0),
                Int32(0),
                Int32(0),
                Float32(1.0),
                Float32(1.0),
                Int32(1),
                stream,
                options=_CUTE_COMPILE_OPTS,
            )

        fn = load_or_compile_cute_aot(
            key_parts=key,
            source_files=_AOT_SOURCES,
            compile_options=_CUTE_COMPILE_OPTS,
            cuda_arch="sm_100a",
            enable_tvm_ffi=True,
            build_fn=_build,
        )
        _COMPILED_CACHE[key] = fn
        return fn


def _get_cand_score_sm100(
    h_local: int,
    is_paged: bool,
    apply_sm_scale: bool = False,
    apply_w_scale: bool = False,
) -> Any:
    key = (
        "dsv41_indexer_score_cand_sm100_v1",
        int(h_local),
        int(is_paged),
        int(apply_sm_scale),
        int(apply_w_scale),
    )
    cached = _COMPILED_CACHE.get(key)
    if cached is not None:
        return cached
    with _CACHE_LOCK:
        cached = _COMPILED_CACHE.get(key)
        if cached is not None:
            return cached

        def _build():
            stream = cute.runtime.make_fake_stream(use_tvm_ffi_env_stream=True)
            fake_k = cute.runtime.make_fake_tensor(
                cutlass.BFloat16,
                (cute.sym_int64(), DSV41_INDEX_HEAD_DIM),
                (DSV41_INDEX_HEAD_DIM, 1),
                assumed_align=16,
            )
            fake_q = cute.runtime.make_fake_tensor(
                cutlass.BFloat16,
                (cute.sym_int64(), DSV41_INDEX_HEAD_DIM),
                (DSV41_INDEX_HEAD_DIM, 1),
                assumed_align=16,
            )
            fake_w = cute.runtime.make_fake_tensor(
                Float32,
                (cute.sym_int64(), int(h_local)),
                (int(h_local), 1),
                assumed_align=16,
            )
            fake_cb = cute.runtime.make_fake_tensor(
                Int32,
                (cute.sym_int64(), cute.sym_int64()),
                (cute.sym_int64(), 1),
                assumed_align=4,
            )
            fake_bt = cute.runtime.make_fake_tensor(
                Int32,
                (cute.sym_int64(), cute.sym_int64()),
                (cute.sym_int64(), 1),
                assumed_align=4,
            )
            fake_aux = cute.runtime.make_fake_tensor(
                Int32, (cute.sym_int64(),), (1,), assumed_align=4
            )
            fake_nc = cute.runtime.make_fake_tensor(
                Int32, (cute.sym_int64(),), (1,), assumed_align=4
            )
            fake_sc = cute.runtime.make_fake_tensor(
                Float32,
                (cute.sym_int64(), cute.sym_int64()),
                (cute.sym_int64(), 1),
                assumed_align=4,
            )
            return cute.compile(
                _Dsv41ScoreCandSm100(
                    h_local=h_local,
                    is_paged=is_paged,
                    k_stages=3,
                    acc_stages=2,
                    apply_sm_scale=apply_sm_scale,
                    apply_w_scale=apply_w_scale,
                ),
                fake_k,
                fake_q,
                fake_w,
                fake_cb,
                fake_bt,
                fake_aux,
                fake_nc,
                fake_sc,
                Int32(0),
                Int32(0),
                Int32(2048),
                Int32(16),
                Int32(4),
                Int32(0),
                Int32(512),
                Int32(0),
                Float32(1.0),
                Float32(1.0),
                Int32(1),
                stream,
                options=_CUTE_COMPILE_OPTS,
            )

        fn = load_or_compile_cute_aot(
            key_parts=key,
            source_files=_AOT_SOURCES,
            compile_options=_CUTE_COMPILE_OPTS,
            cuda_arch="sm_100a",
            enable_tvm_ffi=True,
            build_fn=_build,
        )
        _COMPILED_CACHE[key] = fn
        return fn


def _get_radix_topk_sm100(num_threads: int = 256, has_cand_remap: bool = False) -> Any:
    key = ("dsv41_indexer_radix_topk_sm100_v1", int(num_threads), int(has_cand_remap))
    cached = _COMPILED_CACHE.get(key)
    if cached is not None:
        return cached
    with _CACHE_LOCK:
        cached = _COMPILED_CACHE.get(key)
        if cached is not None:
            return cached

        def _build():
            stream = cute.runtime.make_fake_stream(use_tvm_ffi_env_stream=True)
            fake_sc = cute.runtime.make_fake_tensor(
                Float32,
                (cute.sym_int64(), cute.sym_int64()),
                (cute.sym_int64(), 1),
                assumed_align=4,
            )
            fake_nv = cute.runtime.make_fake_tensor(
                Int32, (cute.sym_int64(),), (1,), assumed_align=4
            )
            fake_cb = cute.runtime.make_fake_tensor(
                Int32,
                (cute.sym_int64(), cute.sym_int64()),
                (cute.sym_int64(), 1),
                assumed_align=4,
            )
            fake_out = cute.runtime.make_fake_tensor(
                Int32,
                (cute.sym_int64(), cute.sym_int64()),
                (cute.sym_int64(), 1),
                assumed_align=4,
            )
            return cute.compile(
                _Dsv41RadixTopkSm100(num_threads=num_threads, has_cand_remap=has_cand_remap),
                fake_sc,
                fake_nv,
                fake_cb,
                fake_out,
                Int32(0),
                Int32(0),
                Int64(0),
                Int32(0),
                Int32(0),
                Int32(0),
                Int32(8),
                stream,
                options=_CUTE_COMPILE_OPTS,
            )

        fn = load_or_compile_cute_aot(
            key_parts=key,
            source_files=_AOT_SOURCES,
            compile_options=_CUTE_COMPILE_OPTS,
            cuda_arch="sm_100a",
            enable_tvm_ffi=True,
            build_fn=_build,
        )
        _COMPILED_CACHE[key] = fn
        return fn


def _deterministic_topk_torch_fallback(
    scores_slab: torch.Tensor,
    n_vis: torch.Tensor,
    out: torch.Tensor,
    q_start: int,
    m_slab: int,
    top_k: int,
    *,
    index_offset: int = 0,
    cand_blocks: torch.Tensor | None = None,
    cand_block_size: int = DSV41_CANDIDATE_BLOCK_SIZE,
) -> None:
    """Exact deterministic tie-broken Top-K fallback (immune to packed left-``-1`` sort bug)."""
    device = scores_slab.device
    l_width = int(scores_slab.shape[1])
    if l_width == 0:
        out[q_start : q_start + m_slab].fill_(-1)
        return
    nv_slab = n_vis[q_start : q_start + m_slab].clamp(min=0, max=l_width)
    cols = torch.arange(l_width, device=device, dtype=torch.int64)
    vis = cols[None, :] < nv_slab[:, None].to(torch.int64)

    bits = scores_slab.contiguous().view(torch.int32)
    canon = torch.where((bits & 0x7FFFFFFF) == 0, torch.zeros_like(bits), bits)
    s32_ordered = torch.where(canon < 0, (~canon) ^ (-0x80000000), canon)
    key = (s32_ordered.to(torch.int64) << 32) | (
        (int(l_width) - 1 - cols[None, :]) & 0xFFFFFFFF
    )
    key = torch.where(vis, key, torch.full_like(key, torch.iinfo(torch.int64).min))

    k_eff = min(top_k, l_width)
    _, idx = torch.topk(key, k_eff, dim=-1, largest=True, sorted=False)
    idx_i32 = idx.to(torch.int32)
    valid_sel = idx_i32 < nv_slab[:, None]
    # Map unreachable slots to INT32_MAX BEFORE ascending sort -> strictly right-padded -1s!
    sort_key = torch.where(valid_sel, idx_i32, torch.full_like(idx_i32, 0x7FFFFFFF))
    sorted_idx, _ = torch.sort(sort_key, dim=-1, descending=False)
    is_valid_out = sorted_idx < 0x7FFFFFFF
    # Short rows (n_vis <= top_k) deterministically select [0..n_vis-1], immune to skipped/unwritten scores (zero host sync).
    k_iota = torch.arange(k_eff, device=device, dtype=torch.int32)[None, :]
    short_rows = (nv_slab <= top_k)[:, None]
    short_valid = k_iota < nv_slab[:, None]
    sorted_idx = torch.where(short_rows, k_iota, sorted_idx)
    is_valid_out = torch.where(short_rows, short_valid, is_valid_out)
    if cand_blocks is not None:
        cb_slab = cand_blocks[q_start : q_start + m_slab]
        safe_s = torch.where(is_valid_out, sorted_idx, torch.zeros_like(sorted_idx)).to(torch.int64)
        ci = safe_s // int(cand_block_size)
        ro = safe_s - ci * int(cand_block_size)
        blks = cb_slab.gather(1, ci.clamp(max=max(0, int(cb_slab.shape[1]) - 1))).to(torch.int64)
        remapped = (blks * int(cand_block_size) + ro + int(index_offset)).to(torch.int32)
        final_idx = torch.where(is_valid_out, remapped, torch.full_like(remapped, -1))
    else:
        final_idx = torch.where(
            is_valid_out,
            sorted_idx + int(index_offset),
            torch.full_like(sorted_idx, -1),
        )

    out_slice = out[q_start : q_start + m_slab]
    if k_eff < top_k:
        out_slice[:, :k_eff].copy_(final_idx)
        out_slice[:, k_eff:].fill_(-1)
    else:
        out_slice.copy_(final_idx)


def _run_radix_topk(
    scores_slab: torch.Tensor,
    n_vis: torch.Tensor,
    out: torch.Tensor,
    q_start: int,
    m_slab: int,
    top_k: int,
    *,
    max_n_vis: int = 0,
    index_offset: int = 0,
    cand_blocks: torch.Tensor | None = None,
    cand_block_size: int = DSV41_CANDIDATE_BLOCK_SIZE,
) -> None:
    if m_slab <= 0:
        return
    if _HAS_SM100_CUTE and scores_slab.is_cuda and is_sm100(scores_slab.device):
        n_sm = max(1, sm_count(scores_slab.device))
        num_threads = 512 if m_slab <= n_sm else 256
        has_remap = cand_blocks is not None
        fn = _get_radix_topk_sm100(num_threads=num_threads, has_cand_remap=has_remap)
        cb_arg = (
            cand_blocks
            if has_remap
            else get_dummy_out_buf(scores_slab.device, torch.int32).view(1, 1)
        )
        fn(
            scores_slab,
            n_vis,
            cb_arg,
            out,
            q_start,
            m_slab,
            int(scores_slab.stride(0)),
            top_k,
            max_n_vis,
            int(index_offset),
            int(cand_block_size),
        )
    else:
        _deterministic_topk_torch_fallback(
            scores_slab,
            n_vis,
            out,
            q_start,
            m_slab,
            top_k,
            index_offset=index_offset,
            cand_blocks=cand_blocks,
            cand_block_size=cand_block_size,
        )


def _validate_common_inputs(
    q: torch.Tensor,
    weights: torch.Tensor,
    top_k: int | None,
) -> tuple[int, int, int, torch.Tensor]:
    if not q.is_cuda:
        raise ValueError("DeepSeek-V4.1 indexer GPU entrypoints require CUDA tensors")
    if q.ndim != 3:
        raise ValueError(f"q must be 3D [T_q, H_local, D_idx], got shape {tuple(q.shape)}")
    if q.dtype is not torch.bfloat16:
        raise ValueError(f"q must be bfloat16, got {q.dtype}")
    t_q, h_local, d_idx = int(q.shape[0]), int(q.shape[1]), int(q.shape[2])
    if weights.ndim != 2 or tuple(weights.shape) != (t_q, h_local):
        raise ValueError(
            f"weights must have shape {(t_q, h_local)}, got {tuple(weights.shape)}"
        )
    if weights.dtype not in (torch.float32, torch.bfloat16):
        raise ValueError(f"weights must be float32 or bfloat16, got {weights.dtype}")
    if weights.device != q.device:
        raise ValueError("q and weights must reside on the same CUDA device")
    if top_k is not None and int(top_k) <= 0:
        raise ValueError(f"top_k must be positive, got {top_k}")
    w_f32 = weights if weights.dtype is torch.float32 else weights.to(torch.float32)
    return t_q, h_local, d_idx, w_f32


def _prepare_contig_meta(
    t_q: int,
    t_kv: int,
    device: torch.device,
    cu_seqlens_q: torch.Tensor | None,
    cu_seqlens_k: torch.Tensor | None,
    q_positions: torch.Tensor | None,
    compress_ratio: int,
) -> tuple[torch.Tensor, torch.Tensor]:
    with torch.cuda.device(device):
        doc_k_start = torch.empty((t_q,), device=device, dtype=torch.int32)
        n_vis = torch.empty((t_q,), device=device, dtype=torch.int32)
        if t_q == 0:
            return doc_k_start, n_vis

        block_n = 256
        grid = (triton.cdiv(t_q, block_n),)
        has_q_pos = q_positions is not None
        q_pos_arg = q_positions.contiguous() if has_q_pos else doc_k_start

        if cu_seqlens_q is None and cu_seqlens_k is None:
            _prepare_single_doc_meta_kernel[grid](
                q_pos_arg,
                doc_k_start,
                n_vis,
                t_q,
                t_kv,
                int(compress_ratio),
                HAS_Q_POS=has_q_pos,
                BLOCK_N=block_n,
                num_warps=4,
            )
        else:
            if cu_seqlens_q is None:
                raise ValueError("cu_seqlens_q must be provided whenever cu_seqlens_k is provided")
            cu_q = cu_seqlens_q.contiguous()
            cu_k = cu_q if cu_seqlens_k is None else cu_seqlens_k.contiguous()
            if cu_q.ndim != 1 or cu_k.ndim != 1 or cu_q.shape[0] != cu_k.shape[0] or cu_q.shape[0] < 2:
                raise ValueError(
                    f"cu_seqlens_q and cu_seqlens_k must be 1D of equal length >= 2, "
                    f"got {tuple(cu_q.shape)} and {tuple(cu_k.shape)}"
                )
            if cu_q.device != device or cu_k.device != device:
                raise ValueError("cu_seqlens_q and cu_seqlens_k must reside on q.device")
            num_docs = int(cu_q.shape[0]) - 1
            _prepare_varlen_meta_kernel[grid](
                cu_q,
                cu_k,
                q_pos_arg,
                doc_k_start,
                n_vis,
                t_q,
                num_docs,
                int(compress_ratio),
                HAS_Q_POS=has_q_pos,
                BLOCK_N=block_n,
                num_warps=4,
            )
    return doc_k_start, n_vis


def _prepare_paged_meta(
    t_q: int,
    batch_size: int,
    max_kv: int,
    seq_lens: torch.Tensor,
    q_positions: torch.Tensor | None,
    cu_seqlens_q: torch.Tensor | None,
    req_indices: torch.Tensor | None,
    compress_ratio: int,
) -> tuple[torch.Tensor, torch.Tensor]:
    device = seq_lens.device
    req_id = torch.empty((t_q,), device=device, dtype=torch.int32)
    n_vis = torch.empty((t_q,), device=device, dtype=torch.int32)
    if t_q == 0:
        return req_id, n_vis

    if req_indices is not None:
        if req_indices.ndim != 1 or int(req_indices.shape[0]) != t_q:
            raise ValueError(f"req_indices must have shape ({t_q},), got {tuple(req_indices.shape)}")
        mode = 2
        req_in_arg = req_indices.contiguous()
        cu_q_arg = req_id
    elif cu_seqlens_q is not None:
        if cu_seqlens_q.ndim != 1 or int(cu_seqlens_q.shape[0]) != batch_size + 1:
            raise ValueError(
                f"cu_seqlens_q must have length {batch_size + 1}, got {tuple(cu_seqlens_q.shape)}"
            )
        mode = 3
        req_in_arg = req_id
        cu_q_arg = cu_seqlens_q.contiguous()
    elif t_q == batch_size:
        mode = 0
        req_in_arg = req_id
        cu_q_arg = req_id
    elif batch_size == 1:
        mode = 1
        req_in_arg = req_id
        cu_q_arg = req_id
    else:
        raise ValueError(
            f"Ambiguous paged query-to-request mapping for T_q={t_q} != B={batch_size}; "
            "pass cu_seqlens_q or req_indices"
        )

    has_q_pos = q_positions is not None
    q_pos_arg = q_positions.contiguous() if has_q_pos else req_id
    block_n = 256
    _prepare_paged_meta_kernel[(triton.cdiv(t_q, block_n),)](
        seq_lens.contiguous(),
        q_pos_arg,
        req_in_arg,
        cu_q_arg,
        req_id,
        n_vis,
        t_q,
        batch_size,
        max_kv,
        int(compress_ratio),
        MODE=mode,
        HAS_Q_POS=has_q_pos,
        BLOCK_N=block_n,
        num_warps=4,
    )
    return req_id, n_vis


def _prepare_cand_valid(
    cand_blocks: torch.Tensor,
    n_vis: torch.Tensor,
    cand_block_size: int,
) -> torch.Tensor:
    t_q, topk_blocks = int(cand_blocks.shape[0]), int(cand_blocks.shape[1])
    out = torch.empty((t_q,), device=cand_blocks.device, dtype=torch.int32)
    if t_q == 0:
        return out
    if topk_blocks == 0:
        out.zero_()
        return out
    block_n = 256
    with torch.cuda.device(cand_blocks.device):
        _prepare_cand_valid_kernel[(triton.cdiv(t_q, block_n),)](
            cand_blocks,
            n_vis,
            out,
            t_q,
            topk_blocks,
            int(cand_block_size),
            cand_blocks.stride(0),
            BLOCK_N=block_n,
            num_warps=4,
        )
    return out

def _prepare_cand_split_meta(
    cand_blocks: torch.Tensor,
    n_vis: torch.Tensor,
    cand_block_size: int,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Return ``(n_cand_valid, nv_full_only, nc_sparse_only)`` with zero host sync."""
    t_q, topk_blocks = int(cand_blocks.shape[0]), int(cand_blocks.shape[1])
    n_cv = torch.empty((t_q,), device=cand_blocks.device, dtype=torch.int32)
    nv_full = torch.empty((t_q,), device=cand_blocks.device, dtype=torch.int32)
    nc_sparse = torch.empty((t_q,), device=cand_blocks.device, dtype=torch.int32)
    if t_q == 0:
        return n_cv, nv_full, nc_sparse
    if topk_blocks == 0:
        n_cv.zero_()
        nv_full.zero_()
        nc_sparse.zero_()
        return n_cv, nv_full, nc_sparse
    with torch.cuda.device(cand_blocks.device):
        _prepare_cand_split_meta_kernel[(t_q,)](
            cand_blocks,
            n_vis,
            n_cv,
            nv_full,
            nc_sparse,
            t_q,
            topk_blocks,
            int(cand_block_size),
            cand_blocks.stride(0),
            BLOCK_C=128,
            num_warps=4,
        )
    return n_cv, nv_full, nc_sparse


def _launch_contig_score_slab(
    q_contig: torch.Tensor,
    k_contig: torch.Tensor,
    w_contig: torch.Tensor,
    doc_k_start: torch.Tensor,
    n_vis: torch.Tensor,
    scores_slab: torch.Tensor,
    *,
    q_start: int,
    m_slab: int,
    t_kv: int,
    h_local: int,
    d_idx: int,
    top_k: int,
    skip_short: bool,
    sm_scale: float,
    weight_scale: float,
) -> None:
    if m_slab <= 0 or t_kv <= 0:
        return
    if (
        _HAS_SM100_CUTE
        and is_sm100(q_contig.device)
        and h_local in (4, 8, 16, 32)
        and d_idx == DSV41_INDEX_HEAD_DIM
    ):
        n_sm = max(1, sm_count(q_contig.device))
        max_k_tiles = max(1, (int(scores_slab.shape[1]) + 127) // 128)
        if h_local == 32:
            use_bq8 = m_slab >= n_sm * 8 or (m_slab >= 64 and max_k_tiles >= 16)
            block_q = 8 if use_bq8 else 4
        elif h_local == 16:
            block_q = 8 if m_slab >= 64 else 4
        elif h_local == 8:
            block_q = 8 if m_slab >= 64 else 4
        else:  # h_local == 4 (TP=8)
            block_q = 16 if m_slab >= 128 else 8
        apply_sm = float(sm_scale) != 1.0
        apply_w = float(weight_scale) != 1.0
        fn = _get_contig_score_sm100(
            h_local=h_local,
            block_q=block_q,
            apply_sm_scale=apply_sm,
            apply_w_scale=apply_w,
        )
        grid_x = (m_slab + block_q - 1) // block_q
        if grid_x < n_sm and max_k_tiles >= 8:
            num_k_splits = max(1, min(max_k_tiles // 4, n_sm // max(1, grid_x)))
        else:
            num_k_splits = 1
        fn(
            k_contig,
            q_contig.view(-1, DSV41_INDEX_HEAD_DIM),
            w_contig,
            doc_k_start,
            n_vis,
            scores_slab,
            q_start,
            m_slab,
            top_k,
            1 if skip_short else 0,
            float(sm_scale),
            float(weight_scale),
            grid_x,
            num_k_splits,
        )
    else:
        block_k = 128
        h_pad = max(16, _next_pow2(h_local))
        d_pad = max(16, _next_pow2(d_idx))
        max_k_tiles = triton.cdiv(int(scores_slab.shape[1]), block_k)
        _dsv41_score_contig_triton_kernel[(m_slab, max_k_tiles)](
            k_contig,
            q_contig,
            w_contig,
            doc_k_start,
            n_vis,
            scores_slab,
            q_start,
            m_slab,
            t_kv,
            top_k,
            1 if skip_short else 0,
            float(sm_scale),
            float(weight_scale),
            k_contig.stride(0),
            k_contig.stride(1),
            q_contig.stride(0),
            q_contig.stride(1),
            q_contig.stride(2),
            w_contig.stride(0),
            w_contig.stride(1),
            scores_slab.stride(0),
            H_LOCAL=h_local,
            D_IDX=d_idx,
            H_PAD=h_pad,
            D_PAD=d_pad,
            BLOCK_K=block_k,
            num_warps=4,
            enable_fp_fusion=False,
        )


def _launch_paged_score_slab(
    q_contig: torch.Tensor,
    k_cache: torch.Tensor,
    w_contig: torch.Tensor,
    bt_i32: torch.Tensor,
    req_id: torch.Tensor,
    n_vis: torch.Tensor,
    scores_slab: torch.Tensor,
    *,
    q_start: int,
    m_slab: int,
    block_size: int,
    max_kv: int,
    h_local: int,
    d_idx: int,
    top_k: int,
    skip_short: bool,
    sm_scale: float,
    weight_scale: float,
    implicit_req: bool = False,
) -> None:
    if m_slab <= 0 or max_kv <= 0:
        return
    k_cache_contig_2d = (
        k_cache.stride(2) == 1
        and k_cache.stride(1) == d_idx
        and k_cache.stride(0) == block_size * d_idx
    )
    if (
        _HAS_SM100_CUTE
        and is_sm100(q_contig.device)
        and h_local in (4, 8, 16, 32)
        and d_idx == DSV41_INDEX_HEAD_DIM
        and k_cache_contig_2d
    ):
        n_sm = max(1, sm_count(q_contig.device))
        max_tiles = max(1, (max_kv + 127) // 128)
        num_k_splits = max(1, min(max_tiles, n_sm // max(1, m_slab)))
        block_shift = (
            (block_size.bit_length() - 1)
            if (block_size > 0 and (block_size & (block_size - 1)) == 0)
            else -1
        )
        if (block_size % 64) == 0:
            mode = "tma64"
        elif (block_size % 16) == 0:
            mode = "tma16"
        else:
            mode = "gather4"
        fn = _get_paged_score_sm100(
            h_local=h_local,
            mode=mode,
            apply_sm_scale=(float(sm_scale) != 1.0),
            apply_w_scale=(float(weight_scale) != 1.0),
        )
        fn(
            k_cache.view(-1, DSV41_INDEX_HEAD_DIM),
            q_contig.view(-1, DSV41_INDEX_HEAD_DIM),
            w_contig,
            bt_i32,
            req_id,
            n_vis,
            scores_slab,
            q_start,
            m_slab,
            block_size,
            block_shift,
            max_kv,
            1 if implicit_req else 0,
            top_k,
            1 if skip_short else 0,
            float(sm_scale),
            float(weight_scale),
            num_k_splits,
        )
    else:
        block_k = 128
        h_pad = max(16, _next_pow2(h_local))
        d_pad = max(16, _next_pow2(d_idx))
        max_k_tiles = triton.cdiv(max_kv, block_k)
        _dsv41_score_paged_triton_kernel[(m_slab, max_k_tiles)](
            k_cache,
            q_contig,
            w_contig,
            bt_i32,
            req_id,
            n_vis,
            scores_slab,
            q_start,
            m_slab,
            block_size,
            top_k,
            1 if skip_short else 0,
            float(sm_scale),
            float(weight_scale),
            k_cache.stride(0),
            k_cache.stride(1),
            k_cache.stride(2),
            q_contig.stride(0),
            q_contig.stride(1),
            q_contig.stride(2),
            w_contig.stride(0),
            w_contig.stride(1),
            bt_i32.stride(0),
            bt_i32.stride(1),
            scores_slab.stride(0),
            H_LOCAL=h_local,
            D_IDX=d_idx,
            H_PAD=h_pad,
            D_PAD=d_pad,
            BLOCK_K=block_k,
            num_reqs=int(bt_i32.shape[0]),
            table_width=int(bt_i32.shape[1]),
            num_blocks=int(k_cache.shape[0]),
            num_warps=4,
            enable_fp_fusion=False,
        )


def _launch_cand_score_slab(
    q_contig: torch.Tensor,
    k_src: torch.Tensor,
    w_contig: torch.Tensor,
    cand_blocks_i32: torch.Tensor,
    doc_or_req: torch.Tensor,
    n_vis: torch.Tensor,
    n_cand_valid: torch.Tensor,
    scores_slab: torch.Tensor,
    *,
    is_paged: bool,
    bt_i32: torch.Tensor | None,
    q_start: int,
    m_slab: int,
    t_kv: int,
    page_size: int,
    cand_block_size: int,
    h_local: int,
    d_idx: int,
    top_k: int,
    skip_short: bool,
    sm_scale: float,
    weight_scale: float,
    implicit_req: bool = False,
) -> None:
    if m_slab <= 0:
        return
    max_cand_keys = int(scores_slab.shape[1])
    if max_cand_keys <= 0:
        return
    topk_blocks = int(cand_blocks_i32.shape[1])

    k_contig_2d = (
        (
            k_src.stride(2) == 1
            and k_src.stride(1) == d_idx
            and k_src.stride(0) == page_size * d_idx
            and page_size > 0
            and (page_size % 8) == 0
        )
        if is_paged
        else (k_src.is_contiguous() and k_src.ndim == 2)
    )
    if (
        _HAS_SM100_CUTE
        and is_sm100(q_contig.device)
        and h_local in (4, 8, 16, 32)
        and d_idx == DSV41_INDEX_HEAD_DIM
        and cand_block_size == DSV41_CANDIDATE_BLOCK_SIZE
        and k_contig_2d
    ):
        n_sm = max(1, sm_count(q_contig.device))
        max_tiles = max(1, (max_cand_keys + 127) // 128)
        num_k_splits = max(1, min(max_tiles, (n_sm * 2) // max(1, m_slab)))
        page_shift = (
            (page_size.bit_length() - 1)
            if (is_paged and page_size > 0 and (page_size & (page_size - 1)) == 0)
            else -1
        )
        fn = _get_cand_score_sm100(
            h_local=h_local,
            is_paged=is_paged,
            apply_sm_scale=(float(sm_scale) != 1.0),
            apply_w_scale=(float(weight_scale) != 1.0),
        )
        bt_arg = bt_i32 if is_paged and bt_i32 is not None else cand_blocks_i32
        fn(
            k_src.view(-1, DSV41_INDEX_HEAD_DIM),
            q_contig.view(-1, DSV41_INDEX_HEAD_DIM),
            w_contig,
            cand_blocks_i32,
            bt_arg,
            doc_or_req,
            n_cand_valid,
            scores_slab,
            q_start,
            m_slab,
            topk_blocks,
            int(page_size) if is_paged else 1,
            page_shift,
            1 if (is_paged and implicit_req) else 0,
            top_k,
            1 if skip_short else 0,
            float(sm_scale),
            float(weight_scale),
            num_k_splits,
        )
    else:
        block_k = 128
        h_pad = max(16, _next_pow2(h_local))
        d_pad = max(16, _next_pow2(d_idx))
        max_k_tiles = triton.cdiv(max_cand_keys, block_k)
        bt_arg = bt_i32 if (is_paged and bt_i32 is not None) else cand_blocks_i32
        _dsv41_score_cand_triton_kernel[(m_slab, max_k_tiles)](
            k_src,
            q_contig,
            w_contig,
            cand_blocks_i32,
            doc_or_req,
            bt_arg,
            n_vis,
            n_cand_valid,
            scores_slab,
            q_start,
            m_slab,
            t_kv,
            int(page_size) if is_paged else 1,
            int(cand_block_size),
            topk_blocks,
            top_k,
            1 if skip_short else 0,
            float(sm_scale),
            float(weight_scale),
            k_src.stride(0),
            k_src.stride(1),
            k_src.stride(2) if is_paged else 0,
            q_contig.stride(0),
            q_contig.stride(1),
            q_contig.stride(2),
            w_contig.stride(0),
            w_contig.stride(1),
            cand_blocks_i32.stride(0),
            bt_arg.stride(0),
            bt_arg.stride(1),
            scores_slab.stride(0),
            IS_PAGED=is_paged,
            H_LOCAL=h_local,
            D_IDX=d_idx,
            H_PAD=h_pad,
            D_PAD=d_pad,
            BLOCK_K=block_k,
            num_reqs=int(bt_i32.shape[0]) if (is_paged and bt_i32 is not None) else 0,
            table_width=int(bt_i32.shape[1]) if (is_paged and bt_i32 is not None) else 0,
            num_blocks=int(k_src.shape[0]) if is_paged else 0,
            num_warps=4,
            enable_fp_fusion=False,
        )


def _select_candidate_blocks_from_slab(
    scores_slab: torch.Tensor,
    n_vis: torch.Tensor,
    cand_out: torch.Tensor,
    n_vis_blocks_buf: torch.Tensor,
    block_scores_buf: torch.Tensor,
    *,
    q_start: int,
    m_slab: int,
    max_doc_kv: int,
    topk_blocks: int,
    block_size: int,
) -> None:
    """Compute doc-local block amax + newest-partial-block pin + Radix-Select for a slab."""
    max_blks = max(1, (max_doc_kv + block_size - 1) // block_size)
    if max_blks <= topk_blocks:
        # Fast path: every visible block fits inside topk_blocks -> single 5-us kernel launch!
        _fill_short_topk_kernel[(m_slab,)](
            n_vis,
            cand_out,
            q_start,
            m_slab,
            topk_blocks,
            max_blks,
            0,
            cand_out.stride(0),
            CAUSAL_DIRECT=False,
            BLOCK_K=min(2048, max(32, _next_pow2(topk_blocks))),
            DIV_CEIL=int(block_size),
            num_warps=4,
        )
        return
    blk_stride = int(block_scores_buf.shape[1])
    blk_slab = block_scores_buf[:m_slab, :blk_stride]
    block_b = 128 if block_size <= 16 else 64
    blk_sz_pad = max(1, _next_pow2(block_size))
    _dsv41_block_amax_pin_kernel[(m_slab, triton.cdiv(max_blks, block_b))](
        scores_slab,
        n_vis,
        blk_slab,
        n_vis_blocks_buf,
        q_start,
        m_slab,
        scores_slab.stride(0),
        blk_slab.stride(0),
        int(block_size),
        max_blks,
        int(topk_blocks),
        BLOCK_B=block_b,
        BLK_SZ=blk_sz_pad,
        num_warps=4,
    )
    _run_radix_topk(
        blk_slab,
        n_vis_blocks_buf,
        cand_out,
        q_start,
        m_slab,
        topk_blocks,
        max_n_vis=max_blks,
        index_offset=0,
    )


# ============================================================================
# 6. Public Candidate-Block, Packing, Pass-2 Skip, Forward & Backward APIs
# ============================================================================


def dsv41_indexer_write_k_cache(
    k: torch.Tensor,
    k_cache: torch.Tensor,
    slot_mapping: torch.Tensor,
) -> torch.Tensor:
    """Write BF16 indexer keys ``k [T, D_idx]`` into paged ``k_cache [num_blocks, block_size, D_idx]``."""
    if not k.is_cuda or k_cache.device != k.device or slot_mapping.device != k.device:
        raise ValueError("k, k_cache, and slot_mapping must reside on the same CUDA device")
    if k.ndim != 2 or k_cache.ndim != 3 or slot_mapping.ndim != 1:
        raise ValueError(
            f"Expected k [T, D], k_cache [num_blocks, block_size, D], slot_mapping [T]; "
            f"got {tuple(k.shape)}, {tuple(k_cache.shape)}, {tuple(slot_mapping.shape)}"
        )
    if k.dtype is not torch.bfloat16 or k_cache.dtype is not torch.bfloat16:
        raise ValueError(f"k and k_cache must be bfloat16, got {k.dtype} and {k_cache.dtype}")
    if int(k.shape[0]) != int(slot_mapping.shape[0]) or int(k.shape[1]) != int(k_cache.shape[2]):
        raise ValueError(
            f"Incompatible shapes: k={tuple(k.shape)}, k_cache={tuple(k_cache.shape)}, "
            f"slot_mapping={tuple(slot_mapping.shape)}"
        )
    total_tokens = int(k.shape[0])
    if total_tokens == 0:
        return k_cache
    d_idx = int(k.shape[1])
    block_size = int(k_cache.shape[1])
    if block_size <= 0:
        raise ValueError(f"block_size must be positive, got {block_size}")
    block_d = max(16, _next_pow2(d_idx))
    block_r = 16 if (total_tokens >= 32 and d_idx <= 128) else 1
    slot_contig = slot_mapping.contiguous()
    with torch.cuda.device(k.device):
        _dsv41_write_k_cache_kernel[(triton.cdiv(total_tokens, block_r),)](
            k,
            k_cache,
            slot_contig,
            total_tokens,
            block_size,
            k.stride(0),
            k.stride(1),
            k_cache.stride(0),
            k_cache.stride(1),
            k_cache.stride(2),
            D_IDX=d_idx,
            BLOCK_D=block_d,
            BLOCK_R=block_r,
            num_blocks=int(k_cache.shape[0]),
            num_warps=4,
        )
    return k_cache


def dsv41_can_pack_topk_uint16(max_index_exclusive: int | None) -> bool:
    """Return True iff indices ``< max_index_exclusive`` fit losslessly in ``uint16`` (``0xFFFF == -1``)."""
    if max_index_exclusive is None:
        return False
    return 0 <= int(max_index_exclusive) < DSV41_INDEXER_UINT16_MAX_SEQ_LEN


def dsv41_pack_topk_indices_uint16(
    topk_indices: torch.Tensor,
    *,
    max_index_exclusive: int | None = None,
    max_doc_len: int | None = None,
) -> torch.Tensor:
    """Pack ``int32`` indices (``-1 -> 0xFFFF``) to lossless ``uint16`` when ``max_index_exclusive < 65535``."""
    bound = max_index_exclusive if max_index_exclusive is not None else max_doc_len
    if topk_indices.dtype is torch.uint16:
        return topk_indices
    if topk_indices.dtype not in (torch.int32, torch.int64):
        raise ValueError(
            f"topk_indices must be int32, int64, or uint16, got {topk_indices.dtype}"
        )
    if not dsv41_can_pack_topk_uint16(bound):
        return (
            topk_indices
            if topk_indices.dtype is torch.int32
            else topk_indices.to(torch.int32)
        )
    numel = int(topk_indices.numel())
    if numel == 0:
        return torch.empty(topk_indices.shape, device=topk_indices.device, dtype=torch.uint16)
    src = (
        topk_indices
        if (topk_indices.dtype is torch.int32 and topk_indices.is_contiguous())
        else topk_indices.to(torch.int32).contiguous()
    )
    if not src.is_cuda:
        return torch.where(src < 0, DSV41_INDEXER_UINT16_SENTINEL, src).to(torch.uint16)
    out = torch.empty(src.shape, device=src.device, dtype=torch.uint16)
    block = 1024
    with torch.cuda.device(src.device):
        _pack_topk_int32_to_uint16_kernel[(triton.cdiv(numel, block),)](
            src, out, numel, BLOCK=block, num_warps=4
        )
    return out


def dsv41_unpack_topk_indices_int32(topk_indices: torch.Tensor) -> torch.Tensor:
    """Unpack ``uint16`` indices (``0xFFFF -> -1``) to ``int32`` (no-op for ``int32``)."""
    if topk_indices.dtype is torch.int32:
        return topk_indices
    if topk_indices.dtype is torch.int64:
        return topk_indices.to(torch.int32)
    if topk_indices.dtype is not torch.uint16:
        raise ValueError(
            f"topk_indices must be int32, uint16, or int64, got {topk_indices.dtype}"
        )
    numel = int(topk_indices.numel())
    if numel == 0:
        return torch.empty(topk_indices.shape, device=topk_indices.device, dtype=torch.int32)
    src = topk_indices if topk_indices.is_contiguous() else topk_indices.contiguous()
    if not src.is_cuda:
        vals = src.to(torch.int32)
        return torch.where(vals == DSV41_INDEXER_UINT16_SENTINEL, -1, vals)
    out = torch.empty(src.shape, device=src.device, dtype=torch.int32)
    block = 1024
    with torch.cuda.device(src.device):
        _unpack_topk_uint16_to_int32_kernel[(triton.cdiv(numel, block),)](
            src, out, numel, BLOCK=block, num_warps=4
        )
    return out


class Dsv41IndexerPass2Cache:
    """Zero-HBM-overhead Pass-1 -> Pass-2 activation-checkpointing indexer skip cache.

    Stores packed ``uint16`` (or ``int32`` when ``>= 65535``) ``topk_indices`` and
    optional ``candidate_blocks`` produced during Pass-1 forward so Pass-2 gradient
    checkpointing recomputation skips redundant scoring & Radix-Select with 0-ULP
    identical selection and 2x lower saved-index HBM footprint.
    """

    def __init__(self) -> None:
        self._topk: dict[int, torch.Tensor] = {}
        self._candidates: dict[int, torch.Tensor] = {}

    def put(
        self,
        layer_id: int,
        topk_indices: torch.Tensor,
        *,
        max_index_exclusive: int | None = None,
        candidate_blocks: torch.Tensor | None = None,
        max_num_blocks: int | None = None,
    ) -> None:
        key = int(layer_id)
        self._topk[key] = dsv41_pack_topk_indices_uint16(
            topk_indices, max_index_exclusive=max_index_exclusive
        )
        if candidate_blocks is not None:
            self._candidates[key] = dsv41_pack_topk_indices_uint16(
                candidate_blocks, max_index_exclusive=max_num_blocks
            )

    def get_topk(self, layer_id: int) -> torch.Tensor | None:
        packed = self._topk.get(int(layer_id))
        if packed is None:
            return None
        return dsv41_unpack_topk_indices_int32(packed)

    def get_candidates(self, layer_id: int) -> torch.Tensor | None:
        packed = self._candidates.get(int(layer_id))
        if packed is None:
            return None
        return dsv41_unpack_topk_indices_int32(packed)

    def clear(self) -> None:
        self._topk.clear()
        self._candidates.clear()


_PASS2_CACHE_TLS = threading.local()


def get_active_indexer_pass2_cache() -> Dsv41IndexerPass2Cache | None:
    """Return the thread-local active :class:`Dsv41IndexerPass2Cache`, or ``None``."""
    return getattr(_PASS2_CACHE_TLS, "cache", None)


@contextlib.contextmanager
def dsv41_indexer_pass2_cache_context(
    cache: Dsv41IndexerPass2Cache | None = None,
) -> Iterator[Dsv41IndexerPass2Cache]:
    """Bind a :class:`Dsv41IndexerPass2Cache` for the duration of a forward/recompute block."""
    prev = getattr(_PASS2_CACHE_TLS, "cache", None)
    active = Dsv41IndexerPass2Cache() if cache is None else cache
    _PASS2_CACHE_TLS.cache = active
    try:
        yield active
    finally:
        _PASS2_CACHE_TLS.cache = prev


def dsv41_select_candidate_blocks(
    scores: torch.Tensor,
    compress_lens: torch.Tensor | int,
    *,
    topk_blocks: int = DSV41_CANDIDATE_TOPK_BLOCKS,
    block_size: int = DSV41_CANDIDATE_BLOCK_SIZE,
    return_mask: bool = False,
) -> torch.Tensor:
    """Level-1 candidate block selection (Layer 20) with doc-local alignment & newest-block pin.

    Args:
        scores: FP32 ``[T_q, width]`` (or ``[..., width]``) doc-local indexer scores.
        compress_lens: Per-query visible compressed lengths (``int`` or ``int32/int64`` tensor
            broadcastable to ``scores.shape[:-1]``).
        topk_blocks: Maximum number of candidate blocks to keep (default ``2048``).
        block_size: Compressed slots per candidate block (default ``8``).
        return_mask: If ``False`` (default), return compact strictly ascending ``int32``
            ``[..., topk_blocks]`` block indices padded with ``-1``. If ``True``, return
            the expanded bool mask ``[..., width]`` matching ``model.py::select_candidate_blocks``.
    """
    if block_size <= 0 or topk_blocks <= 0:
        raise ValueError(f"block_size ({block_size}) and topk_blocks ({topk_blocks}) must be > 0")
    orig_prefix = scores.shape[:-1]
    width = int(scores.shape[-1])
    t_q = int(math.prod(orig_prefix)) if orig_prefix else 1
    scores_2d = scores.reshape(t_q, width).to(torch.float32)

    if isinstance(compress_lens, int):
        n_vis = torch.full((t_q,), int(compress_lens), device=scores.device, dtype=torch.int32)
    else:
        n_vis = (
            compress_lens.expand(orig_prefix)
            .reshape(t_q)
            .to(device=scores.device, dtype=torch.int32)
            .contiguous()
        )
    n_vis = n_vis.clamp(min=0, max=width)

    if t_q == 0 or width == 0:
        if return_mask:
            return torch.zeros((*orig_prefix, width), device=scores.device, dtype=torch.bool)
        return torch.full((*orig_prefix, topk_blocks), -1, device=scores.device, dtype=torch.int32)

    num_blocks = (width + block_size - 1) // block_size
    cand_out = torch.empty((t_q, topk_blocks), device=scores.device, dtype=torch.int32)

    if scores.is_cuda:
        blk_stride = ((num_blocks + 3) // 4) * 4
        n_vis_blocks = torch.empty((t_q,), device=scores.device, dtype=torch.int32)
        block_scores = torch.empty((t_q, blk_stride), device=scores.device, dtype=torch.float32)
        with torch.cuda.device(scores.device):
            _select_candidate_blocks_from_slab(
                scores_2d.contiguous(),
                n_vis,
                cand_out,
                n_vis_blocks,
                block_scores,
                q_start=0,
                m_slab=t_q,
                max_doc_kv=width,
                topk_blocks=topk_blocks,
                block_size=block_size,
            )
    else:
        pad_w = -width % block_size
        cols = torch.arange(width, device=scores.device, dtype=torch.int64)
        vis_scores = torch.where(
            cols[None, :] < n_vis[:, None].to(torch.int64),
            scores_2d,
            torch.full_like(scores_2d, float("-inf")),
        )
        if pad_w:
            vis_scores = torch.nn.functional.pad(vis_scores, (0, pad_w), value=float("-inf"))
        b_scores = vis_scores.view(t_q, num_blocks, block_size).amax(dim=-1)
        n_blks = torch.where(n_vis > 0, (n_vis + block_size - 1) // block_size, torch.zeros_like(n_vis))
        last_blk = torch.where(n_vis > 0, n_blks - 1, torch.full_like(n_blks, -1))
        b_ids = torch.arange(num_blocks, device=scores.device, dtype=torch.int32)
        b_scores = torch.where(b_ids[None, :] == last_blk[:, None], torch.full_like(b_scores, float("inf")), b_scores)
        _deterministic_topk_torch_fallback(b_scores, n_blks, cand_out, 0, t_q, topk_blocks)

    cand_shaped = cand_out.view(*orig_prefix, topk_blocks)
    if not return_mask:
        return cand_shaped
    return dsv41_candidate_blocks_to_mask(
        cand_shaped, num_blocks, expand_block_size=block_size, width=width
    )


def dsv41_candidate_blocks_to_mask(
    candidate_blocks: torch.Tensor,
    num_blocks: int,
    *,
    expand_block_size: int | None = None,
    width: int | None = None,
) -> torch.Tensor:
    """Convert compact ``candidate_blocks [..., topk_blocks]`` int32 into bool block or token mask."""
    orig_prefix = candidate_blocks.shape[:-1]
    t_q = int(math.prod(orig_prefix)) if orig_prefix else 1
    cb_2d = candidate_blocks.reshape(t_q, -1)
    keep = torch.zeros((t_q, int(num_blocks)), device=candidate_blocks.device, dtype=torch.bool)
    if num_blocks > 0 and cb_2d.shape[1] > 0:
        valid = (cb_2d >= 0) & (cb_2d < int(num_blocks))
        safe_idx = torch.where(valid, cb_2d, torch.zeros_like(cb_2d)).to(torch.int64)
        keep.scatter_(1, safe_idx, valid)
    keep = keep.view(*orig_prefix, int(num_blocks))
    if expand_block_size is None:
        return keep
    expanded = keep.repeat_interleave(int(expand_block_size), dim=-1)
    if width is not None:
        return expanded[..., : int(width)]
    return expanded


def dsv41_mask_to_candidate_blocks(
    candidate_mask: torch.Tensor,
    *,
    topk_blocks: int = DSV41_CANDIDATE_TOPK_BLOCKS,
    block_size: int = DSV41_CANDIDATE_BLOCK_SIZE,
    is_token_mask: bool = False,
) -> torch.Tensor:
    """Convert a bool block/token mask ``[..., num_blocks_or_width]`` to compact ascending ``int32``."""
    orig_prefix = candidate_mask.shape[:-1]
    t_q = int(math.prod(orig_prefix)) if orig_prefix else 1
    m_2d = candidate_mask.reshape(t_q, -1).to(torch.bool)
    if is_token_mask:
        w = int(m_2d.shape[1])
        pad_w = -w % block_size
        if pad_w:
            m_2d = torch.nn.functional.pad(m_2d, (0, pad_w), value=False)
        m_2d = m_2d.view(t_q, -1, block_size).any(dim=-1)
    num_blocks = int(m_2d.shape[1])
    out = torch.full((t_q, int(topk_blocks)), -1, device=candidate_mask.device, dtype=torch.int32)
    if t_q == 0 or num_blocks == 0:
        return out.view(*orig_prefix, int(topk_blocks))
    b_ids = torch.arange(num_blocks, device=candidate_mask.device, dtype=torch.int32).expand(t_q, -1)
    sort_key = torch.where(m_2d, b_ids, torch.full_like(b_ids, 0x7FFFFFFF))
    sorted_ids, _ = torch.sort(sort_key, dim=-1, descending=False)
    k_eff = min(int(topk_blocks), num_blocks)
    sel = sorted_ids[:, :k_eff]
    out[:, :k_eff] = torch.where(sel < 0x7FFFFFFF, sel, torch.full_like(sel, -1))
    return out.view(*orig_prefix, int(topk_blocks))


def _plan_dsv41_contig_slabs(
    t_q: int,
    t_kv: int,
    max_doc_kv: int,
    top_k: int,
    *,
    is_causal_prefix: bool,
    can_skip_short: bool,
    use_sm100_align: bool,
    n_sm: int,
    buf_elems: int,
) -> tuple[int, list[tuple[int, int, int, int]]]:
    """Plan zero-sync contiguous/packed-varlen Level-1 slabs for DeepSeek-V4.1 indexer.

    Works identically for single-doc causal and arbitrary-doc-count packed varlen batches
    (zero ``.tolist()`` sync, zero doc-count cutoff):
    - Peels ``[0, short_end)`` in O(1) when multi-slabbing and ``can_skip_short`` holds.
    - Uses tight causal prefix bounds ``cur_max_kv = min(max_doc_kv, base_nv + m_cur)``
      across ``[short_end, t_q)`` whenever ``is_causal_prefix`` is True.
    """
    kv_stride = max(4, ((max_doc_kv + 3) // 4) * 4)
    peel_short = (
        is_causal_prefix
        and can_skip_short
        and (t_q * kv_stride > _SCORE_SLAB_MAX_ELEMS)
    )
    short_end = max(0, min(t_q, top_k - (t_kv - t_q))) if peel_short else 0
    slabs: list[tuple[int, int, int, int]] = []
    sm_wave = max(8, n_sm * 8)

    q0 = short_end
    while q0 < t_q:
        rem = t_q - q0
        if is_causal_prefix:
            base_nv = (t_kv - t_q) + q0
            if base_nv < max_doc_kv:
                m_est = int(
                    (math.isqrt((base_nv + 4) ** 2 + 4 * buf_elems) - (base_nv + 4)) // 2
                )
                m_max = max(1, min(rem, m_est))
                if base_nv + m_max >= max_doc_kv:
                    m_max = max(1, min(rem, buf_elems // kv_stride))
            else:
                m_max = max(1, min(rem, buf_elems // kv_stride))
        else:
            m_max = max(1, min(rem, buf_elems // kv_stride))

        if m_max < rem:
            if use_sm100_align and m_max >= sm_wave:
                snapped = (m_max // sm_wave) * sm_wave
                if snapped * 20 >= m_max * 17:
                    m_cur = snapped
                else:
                    m_cur = (m_max // 8) * 8
            else:
                m_cur = (m_max // 8) * 8 if m_max >= 8 else m_max
        else:
            m_cur = rem

        if is_causal_prefix:
            base_nv = (t_kv - t_q) + q0
            cur_max_kv = min(max_doc_kv, base_nv + m_cur)
        else:
            cur_max_kv = max_doc_kv
        cur_kv_stride = max(4, ((cur_max_kv + 3) // 4) * 4)
        if m_cur * cur_kv_stride > buf_elems:
            m_cur = max(1, buf_elems // cur_kv_stride)
            cur_max_kv = min(max_doc_kv, ((t_kv - t_q) + q0) + m_cur) if is_causal_prefix else max_doc_kv
            cur_kv_stride = max(4, ((cur_max_kv + 3) // 4) * 4)

        slabs.append((q0, m_cur, cur_max_kv, cur_kv_stride))
        q0 += m_cur

    return short_end, slabs


def dsv41_indexer_scores_and_topk_contiguous(
    q: torch.Tensor,
    k: torch.Tensor,
    weights_fp32: torch.Tensor,
    top_k: int = DSV41_INDEX_TOPK,
    *,
    sm_scale: float = 1.0,
    weight_scale: float = 1.0,
    compress_ratio: int = 1,
    cu_seqlens_q: torch.Tensor | None = None,
    cu_seqlens_k: torch.Tensor | None = None,
    q_positions: torch.Tensor | None = None,
    doc_k_start: torch.Tensor | None = None,
    n_vis: torch.Tensor | None = None,
    return_scores: bool = False,
    is_candidate_source: bool = False,
    candidate_topk_blocks: int = DSV41_CANDIDATE_TOPK_BLOCKS,
    candidate_block_size: int = DSV41_CANDIDATE_BLOCK_SIZE,
    candidate_blocks: torch.Tensor | None = None,
    index_offset: int = 0,
    max_seqlen_k: int | None = None,
    pack_uint16: bool = False,
    tp_group: Any = None,
    tp_size: int | None = None,
) -> tuple[torch.Tensor | None, torch.Tensor, torch.Tensor | None]:
    """Compute 0-ULP DeepSeek-V4.1 contiguous/varlen indexer scores, Top-K, and candidate blocks.

    Supports both Level 1 (``is_candidate_source=True``, emitting compact ascending
    ``candidate_blocks [T_q, candidate_topk_blocks]``) and Level 2
    (``candidate_blocks=...``, scoring **ONLY** inside Layer 20's candidate blocks),
    plus exact ``TP=1 == TP=2 == TP=4 == TP=8`` 8-leaf FP32 binary-tree AllReduce.

    Returns:
        ``(scores_or_none, topk_indices, emitted_candidate_blocks_or_none)``.
    """
    t_q, h_local, d_idx, w_f32 = _validate_common_inputs(q, weights_fp32, top_k)
    if k.ndim == 3 and int(k.shape[1]) == 1:
        k = k.squeeze(1)
    if k.ndim != 2 or int(k.shape[1]) != d_idx:
        raise ValueError(f"k must have shape [T_kv, {d_idx}], got {tuple(k.shape)}")
    if k.dtype is not torch.bfloat16 or k.device != q.device:
        raise ValueError("k must be bfloat16 on q.device")
    if is_candidate_source and candidate_blocks is not None:
        raise ValueError("is_candidate_source=True and candidate_blocks cannot both be set")
    if q_positions is not None and (
        q_positions.ndim != 1 or int(q_positions.shape[0]) != t_q or q_positions.device != q.device
    ):
        raise ValueError(f"q_positions must be 1D of length {t_q} on q.device")

    t_kv = int(k.shape[0])
    top_k_i = int(top_k)
    cand_topk_i = int(candidate_topk_blocks)
    cand_blk_i = int(candidate_block_size)
    offset_i = int(index_offset)
    device = q.device

    resolved_tp = 1
    if tp_group is not None:
        resolved_tp = int(dist.get_world_size(tp_group))
    elif tp_size is not None:
        resolved_tp = int(tp_size)

    def _finalize_topk(tk: torch.Tensor, max_doc_kv_val: int) -> torch.Tensor:
        if not pack_uint16:
            return tk
        return dsv41_pack_topk_indices_uint16(
            tk, max_index_exclusive=max_doc_kv_val + max(0, offset_i)
        )

    if t_q == 0:
        scores_empty = (
            torch.empty((0, t_kv), device=device, dtype=torch.float32) if return_scores else None
        )
        max_doc_empty = t_kv if max_seqlen_k is None else min(t_kv, max(0, int(max_seqlen_k)))
        empty_dtype = (
            torch.uint16
            if (pack_uint16 and dsv41_can_pack_topk_uint16(max_doc_empty + max(0, offset_i)))
            else torch.int32
        )
        cand_empty = (
            torch.empty((0, cand_topk_i), device=device, dtype=torch.int32)
            if is_candidate_source
            else None
        )
        return scores_empty, torch.empty((0, top_k_i), device=device, dtype=empty_dtype), cand_empty

    if t_kv == 0:
        scores_empty = (
            torch.empty((t_q, 0), device=device, dtype=torch.float32) if return_scores else None
        )
        cand_empty = (
            torch.full((t_q, cand_topk_i), -1, device=device, dtype=torch.int32)
            if is_candidate_source
            else None
        )
        if pack_uint16:
            return (
                scores_empty,
                torch.full(
                    (t_q, top_k_i),
                    DSV41_INDEXER_UINT16_SENTINEL,
                    device=device,
                    dtype=torch.uint16,
                ),
                cand_empty,
            )
        return (
            scores_empty,
            torch.full((t_q, top_k_i), -1, device=device, dtype=torch.int32),
            cand_empty,
        )

    topk_out = torch.empty((t_q, top_k_i), device=device, dtype=torch.int32)
    cand_out = (
        torch.empty((t_q, cand_topk_i), device=device, dtype=torch.int32)
        if is_candidate_source
        else None
    )

    with torch.cuda.device(device):
        if doc_k_start is not None and n_vis is not None:
            dk_start = doc_k_start.to(device=device, dtype=torch.int32).contiguous()
            nv_vec = n_vis.to(device=device, dtype=torch.int32).contiguous()
        else:
            dk_start, nv_vec = _prepare_contig_meta(
                t_q, t_kv, device, cu_seqlens_q, cu_seqlens_k, q_positions, compress_ratio
            )

        if max_seqlen_k is not None:
            max_doc_kv = min(t_kv, max(0, int(max_seqlen_k)))
        elif (cu_seqlens_q is not None or cu_seqlens_k is not None) and (
            not torch.cuda.is_current_stream_capturing()
        ):
            cu_k = cu_seqlens_q if cu_seqlens_k is None else cu_seqlens_k
            if cu_k.numel() <= 2:
                max_doc_kv = t_kv
            else:
                num_docs_k = int(cu_k.numel()) - 1
                record_degradation(
                    "indexer",
                    "dsv41_max_seqlen_k_missing_sync",
                    (
                        f"DeepSeek-V4.1 contiguous indexer omitted max_seqlen_k with "
                        f"{num_docs_k} packed docs; using blocking max().item() sync to bound slab width."
                    ),
                    bucket=f"tq{t_q}",
                    severity="info",
                    t_q=t_q,
                    num_docs=num_docs_k,
                )
                max_doc_kv = min(t_kv, max(0, int((cu_k[1:] - cu_k[:-1]).max().item())))  # host-sync-ok: varlen slab bound outside CUDA Graph capture
        else:
            max_doc_kv = t_kv

        if max_doc_kv <= 0:
            if cand_out is not None:
                cand_out.fill_(-1)
            return (
                torch.empty((t_q, 0), device=device, dtype=torch.float32) if return_scores else None,
                _finalize_topk(topk_out.fill_(-1), 0),
                cand_out,
            )

        q_contig = q if q.is_contiguous() else q.contiguous()
        k_contig = k if k.is_contiguous() else k.contiguous()
        w_contig = w_f32 if w_f32.is_contiguous() else w_f32.contiguous()

        # ---- Level-2 Candidate-Filtered Path (Layers 24, 28, 32, 36) ----
        if candidate_blocks is not None:
            if candidate_blocks.ndim != 2 or int(candidate_blocks.shape[0]) != t_q:
                raise ValueError(
                    f"candidate_blocks must have shape [{t_q}, K_blocks], got {tuple(candidate_blocks.shape)}"
                )
            cb_i32 = (
                candidate_blocks
                if (candidate_blocks.dtype is torch.int32 and candidate_blocks.is_contiguous())
                else candidate_blocks.to(device=device, dtype=torch.int32).contiguous()
            )
            use_sm100_split = (
                _HAS_SM100_CUTE
                and is_sm100(device)
                and h_local in (4, 8, 16, 32)
                and d_idx == DSV41_INDEX_HEAD_DIM
                and cand_blk_i == DSV41_CANDIDATE_BLOCK_SIZE
            )
            if use_sm100_split:
                n_cand_valid, nv_full_only, nc_sparse_only = _prepare_cand_split_meta(
                    cb_i32, nv_vec, cand_blk_i
                )
            else:
                n_cand_valid = _prepare_cand_valid(cb_i32, nv_vec, cand_blk_i)
                nv_full_only = None
                nc_sparse_only = n_cand_valid
            max_cand_keys = min(max_doc_kv, int(cb_i32.shape[1]) * cand_blk_i)
            cand_stride = max(4, ((max_cand_keys + 3) // 4) * 4)

            if return_scores:
                scores_compact = torch.full(
                    (t_q, cand_stride), float("-inf"), device=device, dtype=torch.float32
                )
                if nv_full_only is not None:
                    _launch_contig_score_slab(
                        q_contig,
                        k_contig,
                        w_contig,
                        dk_start,
                        nv_full_only,
                        scores_compact,
                        q_start=0,
                        m_slab=t_q,
                        t_kv=t_kv,
                        h_local=h_local,
                        d_idx=d_idx,
                        top_k=top_k_i,
                        skip_short=False,
                        sm_scale=sm_scale,
                        weight_scale=weight_scale,
                    )
                _launch_cand_score_slab(
                    q_contig,
                    k_contig,
                    w_contig,
                    cb_i32,
                    dk_start,
                    nv_vec,
                    nc_sparse_only,
                    scores_compact,
                    is_paged=False,
                    bt_i32=None,
                    q_start=0,
                    m_slab=t_q,
                    t_kv=t_kv,
                    page_size=1,
                    cand_block_size=cand_blk_i,
                    h_local=h_local,
                    d_idx=d_idx,
                    top_k=top_k_i,
                    skip_short=False,
                    sm_scale=sm_scale,
                    weight_scale=weight_scale,
                )
                if resolved_tp > 1:
                    dsv41_fp32_p2p_allreduce(
                        scores_compact, group=tp_group, tp_size=resolved_tp, out=scores_compact
                    )
                _run_radix_topk(
                    scores_compact,
                    n_cand_valid,
                    topk_out,
                    0,
                    t_q,
                    top_k_i,
                    max_n_vis=max_cand_keys,
                    index_offset=offset_i,
                    cand_blocks=cb_i32,
                    cand_block_size=cand_blk_i,
                )
                # Scatter compact candidate scores into dense [T_q, max_doc_kv] with -inf outside candidates.
                # Route invalid slots to a trailing trash column so slot 0 is never clobbered.
                scores_pad = torch.full(
                    (t_q, max_doc_kv + 1), float("-inf"), device=device, dtype=torch.float32
                )
                if max_cand_keys > 0:
                    s_cols = torch.arange(max_cand_keys, device=device, dtype=torch.int64)[None, :]
                    valid_s = s_cols < n_cand_valid[:, None].to(torch.int64)
                    ci = (s_cols // cand_blk_i).clamp(max=max(0, int(cb_i32.shape[1]) - 1))
                    ro = s_cols - ci * cand_blk_i
                    blks = cb_i32.gather(1, ci.expand(t_q, -1)).to(torch.int64)
                    raw_dest = blks * cand_blk_i + ro
                    valid_dest = valid_s & (raw_dest >= 0) & (raw_dest < max_doc_kv)
                    j_dest = torch.where(
                        valid_dest, raw_dest, torch.full_like(raw_dest, max_doc_kv)
                    )
                    src_vals = torch.where(
                        valid_dest,
                        scores_compact[:, :max_cand_keys],
                        torch.full_like(scores_compact[:, :max_cand_keys], float("-inf")),
                    )
                    scores_pad.scatter_(1, j_dest, src_vals)
                scores_full = scores_pad[:, :max_doc_kv].contiguous()
                return scores_full, _finalize_topk(topk_out, max_doc_kv), None

            # return_scores=False: slabbed <= 208 MiB workspace, scoring full-prefix rows via
            # 8-query-reusing tcgen05 (BN=256) and pruned rows via sparse (8, 64) TMA!
            single_doc_causal_l2 = (
                cu_seqlens_q is None
                and cu_seqlens_k is None
                and q_positions is None
                and doc_k_start is None
                and n_vis is None
                and compress_ratio == 1
                and t_q <= t_kv
            )
            packed_causal_prefix_l2 = (
                (not single_doc_causal_l2)
                and q_positions is None
                and doc_k_start is None
                and n_vis is None
                and compress_ratio == 1
                and cu_seqlens_q is not None
                and (cu_seqlens_k is None or cu_seqlens_k is cu_seqlens_q)
                and t_q == t_kv
            )
            causal_prefix_l2 = single_doc_causal_l2 or packed_causal_prefix_l2
            buf_elems = min(t_q * cand_stride, _SCORE_SLAB_MAX_ELEMS)
            buf_elems = max(buf_elems, cand_stride)
            scores_buf = torch.empty((buf_elems,), device=device, dtype=torch.float32)
            n_sm_l2 = max(1, sm_count(device)) if use_sm100_split else 1
            q0 = 0
            while q0 < t_q:
                if causal_prefix_l2:
                    base_nv = (t_kv - t_q) + q0
                    if base_nv < max_cand_keys:
                        m_est = int(
                            (math.isqrt((base_nv + 4) ** 2 + 4 * buf_elems) - (base_nv + 4)) // 2
                        )
                        m_cur = max(1, min(t_q - q0, m_est))
                        cur_max_k = min(max_cand_keys, base_nv + m_cur)
                        cur_stride = max(4, ((cur_max_k + 3) // 4) * 4)
                    else:
                        cur_max_k = max_cand_keys
                        cur_stride = cand_stride
                        m_cur = max(1, min(t_q - q0, buf_elems // cur_stride))
                    if q0 + m_cur < t_q and use_sm100_split and m_cur >= 8:
                        m_cur = (m_cur // 8) * 8
                        cur_max_k = min(max_cand_keys, base_nv + m_cur)
                        cur_stride = max(4, ((cur_max_k + 3) // 4) * 4)
                    if m_cur * cur_stride > buf_elems:
                        m_cur = max(1, buf_elems // cur_stride)
                        cur_max_k = min(max_cand_keys, base_nv + m_cur)
                        cur_stride = max(4, ((cur_max_k + 3) // 4) * 4)
                else:
                    cur_max_k = max_cand_keys
                    cur_stride = cand_stride
                    slab_q = max(1, min(t_q, buf_elems // cur_stride))
                    if use_sm100_split and slab_q >= n_sm_l2 * 8:
                        slab_q = (slab_q // 8) * 8
                    m_cur = min(t_q - q0, slab_q)

                scores_slab = scores_buf[: m_cur * cur_stride].view(m_cur, cur_stride)
                if nv_full_only is not None:
                    _launch_contig_score_slab(
                        q_contig,
                        k_contig,
                        w_contig,
                        dk_start,
                        nv_full_only,
                        scores_slab,
                        q_start=q0,
                        m_slab=m_cur,
                        t_kv=t_kv,
                        h_local=h_local,
                        d_idx=d_idx,
                        top_k=top_k_i,
                        skip_short=True,
                        sm_scale=sm_scale,
                        weight_scale=weight_scale,
                    )
                _launch_cand_score_slab(
                    q_contig,
                    k_contig,
                    w_contig,
                    cb_i32,
                    dk_start,
                    nv_vec,
                    nc_sparse_only,
                    scores_slab,
                    is_paged=False,
                    bt_i32=None,
                    q_start=q0,
                    m_slab=m_cur,
                    t_kv=t_kv,
                    page_size=1,
                    cand_block_size=cand_blk_i,
                    h_local=h_local,
                    d_idx=d_idx,
                    top_k=top_k_i,
                    skip_short=True,
                    sm_scale=sm_scale,
                    weight_scale=weight_scale,
                )
                if resolved_tp > 1:
                    dsv41_fp32_p2p_allreduce(
                        scores_slab, group=tp_group, tp_size=resolved_tp, out=scores_slab
                    )
                _run_radix_topk(
                    scores_slab,
                    n_cand_valid,
                    topk_out,
                    q0,
                    m_cur,
                    top_k_i,
                    max_n_vis=cur_max_k,
                    index_offset=offset_i,
                    cand_blocks=cb_i32,
                    cand_block_size=cand_blk_i,
                )
                q0 += m_cur
            return None, _finalize_topk(topk_out, max_doc_kv), None

        # ---- Full-Score / Level-1 Candidate-Source Path (Layers 2, 8, 14, 20) ----
        if return_scores:
            scores_full = torch.full(
                (t_q, max_doc_kv), float("-inf"), device=device, dtype=torch.float32
            )
            _launch_contig_score_slab(
                q_contig,
                k_contig,
                w_contig,
                dk_start,
                nv_vec,
                scores_full,
                q_start=0,
                m_slab=t_q,
                t_kv=t_kv,
                h_local=h_local,
                d_idx=d_idx,
                top_k=top_k_i,
                skip_short=False,
                sm_scale=sm_scale,
                weight_scale=weight_scale,
            )
            if resolved_tp > 1:
                # Zero/allreduce only visible positions? -inf + -inf = -inf in FP32!
                dsv41_fp32_p2p_allreduce(
                    scores_full, group=tp_group, tp_size=resolved_tp, out=scores_full
                )
            _run_radix_topk(
                scores_full, nv_vec, topk_out, 0, t_q, top_k_i, index_offset=offset_i
            )
            if cand_out is not None:
                max_blks = max(1, (max_doc_kv + cand_blk_i - 1) // cand_blk_i)
                blk_stride = ((max_blks + 3) // 4) * 4
                n_vis_blocks = torch.empty((t_q,), device=device, dtype=torch.int32)
                block_scores = torch.empty((t_q, blk_stride), device=device, dtype=torch.float32)
                _select_candidate_blocks_from_slab(
                    scores_full,
                    nv_vec,
                    cand_out,
                    n_vis_blocks,
                    block_scores,
                    q_start=0,
                    m_slab=t_q,
                    max_doc_kv=max_doc_kv,
                    topk_blocks=cand_topk_i,
                    block_size=cand_blk_i,
                )
            return scores_full, _finalize_topk(topk_out, max_doc_kv), cand_out

        # return_scores=False fast short-sequence path
        max_blks_all = (max_doc_kv + cand_blk_i - 1) // cand_blk_i
        if max_doc_kv <= top_k_i and ((not is_candidate_source) or max_blks_all <= cand_topk_i):
            _fill_short_topk_kernel[(t_q,)](
                nv_vec,
                topk_out,
                0,
                t_q,
                top_k_i,
                max_doc_kv,
                offset_i,
                topk_out.stride(0),
                CAUSAL_DIRECT=False,
                BLOCK_K=min(2048, max(32, _next_pow2(top_k_i))),
                num_warps=4,
            )
            if cand_out is not None:
                n_vis_blocks = torch.where(
                    nv_vec > 0,
                    (nv_vec + cand_blk_i - 1) // cand_blk_i,
                    torch.zeros_like(nv_vec),
                )
                _fill_short_topk_kernel[(t_q,)](
                    n_vis_blocks,
                    cand_out,
                    0,
                    t_q,
                    cand_topk_i,
                    max_blks_all,
                    0,
                    cand_out.stride(0),
                    CAUSAL_DIRECT=False,
                    BLOCK_K=min(2048, max(32, _next_pow2(cand_topk_i))),
                    num_warps=4,
                )
            return None, _finalize_topk(topk_out, max_doc_kv), cand_out

        # Slabbed <= 208 MiB workspace (zero O(L^2) materialization up to 512K!)
        kv_stride = ((max_doc_kv + 3) // 4) * 4
        use_sm100_align = (
            _HAS_SM100_CUTE
            and is_sm100(device)
            and h_local in (4, 8, 16, 32)
            and d_idx == DSV41_INDEX_HEAD_DIM
        )
        n_sm = max(1, sm_count(device)) if use_sm100_align else 1
        can_skip_short = (not is_candidate_source) or (
            ((top_k_i + cand_blk_i - 1) // cand_blk_i) <= cand_topk_i
        )
        single_doc_causal = (
            cu_seqlens_q is None
            and cu_seqlens_k is None
            and q_positions is None
            and doc_k_start is None
            and n_vis is None
            and compress_ratio == 1
            and t_q <= t_kv
        )
        packed_causal_prefix = (
            (not single_doc_causal)
            and q_positions is None
            and doc_k_start is None
            and n_vis is None
            and compress_ratio == 1
            and cu_seqlens_q is not None
            and (cu_seqlens_k is None or cu_seqlens_k is cu_seqlens_q)
            and t_q == t_kv
        )
        causal_prefix = single_doc_causal or packed_causal_prefix
        buf_elems = min(t_q * kv_stride, _SCORE_SLAB_MAX_ELEMS)
        buf_elems = max(buf_elems, kv_stride)
        scores_buf = torch.empty((buf_elems,), device=device, dtype=torch.float32)
        n_vis_blocks_buf = (
            torch.empty((t_q,), device=device, dtype=torch.int32) if is_candidate_source else None
        )
        # Adaptive block_scores flat buffer sized for <= 1/block_size of scores_buf
        blk_buf_elems = max(
            ((max_blks_all + 3) // 4) * 4,
            (buf_elems + max(1, cand_blk_i) - 1) // max(1, cand_blk_i) + 4096,
        )
        block_scores_flat = (
            torch.empty((blk_buf_elems,), device=device, dtype=torch.float32)
            if is_candidate_source
            else None
        )

        # Peel short causal prefix [0, short_end) across single-doc and packed varlen (any doc count)
        # when multi-slabbing (avoids extra launch on S <= 10K; zero host syncs).
        short_end, planned_slabs = _plan_dsv41_contig_slabs(
            t_q,
            t_kv,
            max_doc_kv,
            top_k_i,
            is_causal_prefix=causal_prefix,
            can_skip_short=can_skip_short,
            use_sm100_align=use_sm100_align,
            n_sm=n_sm,
            buf_elems=buf_elems,
        )
        if short_end > 0:
            _fill_short_topk_kernel[(short_end,)](
                nv_vec,
                topk_out,
                0,
                short_end,
                top_k_i,
                max_doc_kv,
                offset_i,
                topk_out.stride(0),
                CAUSAL_DIRECT=False,
                BLOCK_K=min(2048, max(32, _next_pow2(top_k_i))),
                num_warps=4,
            )
            if cand_out is not None:
                _fill_short_topk_kernel[(short_end,)](
                    nv_vec,
                    cand_out,
                    0,
                    short_end,
                    cand_topk_i,
                    max_blks_all,
                    0,
                    cand_out.stride(0),
                    CAUSAL_DIRECT=False,
                    BLOCK_K=min(2048, max(32, _next_pow2(cand_topk_i))),
                    DIV_CEIL=cand_blk_i,
                    num_warps=4,
                )

        for q0, m_cur, cur_max_kv, cur_kv_stride in planned_slabs:
            scores_slab = scores_buf[: m_cur * cur_kv_stride].view(m_cur, cur_kv_stride)
            _launch_contig_score_slab(
                q_contig,
                k_contig,
                w_contig,
                dk_start,
                nv_vec,
                scores_slab,
                q_start=q0,
                m_slab=m_cur,
                t_kv=t_kv,
                h_local=h_local,
                d_idx=d_idx,
                top_k=top_k_i,
                skip_short=can_skip_short,
                sm_scale=sm_scale,
                weight_scale=weight_scale,
            )
            if resolved_tp > 1:
                dsv41_fp32_p2p_allreduce(
                    scores_slab, group=tp_group, tp_size=resolved_tp, out=scores_slab
                )
            _run_radix_topk(
                scores_slab, nv_vec, topk_out, q0, m_cur, top_k_i, index_offset=offset_i
            )
            if cand_out is not None and n_vis_blocks_buf is not None and block_scores_flat is not None:
                cur_max_blks = max(1, (cur_max_kv + cand_blk_i - 1) // cand_blk_i)
                cur_blk_stride = max(4, ((cur_max_blks + 3) // 4) * 4)
                if m_cur * cur_blk_stride > int(block_scores_flat.numel()):
                    block_scores_flat = torch.empty(
                        (m_cur * cur_blk_stride,), device=device, dtype=torch.float32
                    )
                blk_slab_2d = block_scores_flat[: m_cur * cur_blk_stride].view(
                    m_cur, cur_blk_stride
                )
                _select_candidate_blocks_from_slab(
                    scores_slab,
                    nv_vec,
                    cand_out,
                    n_vis_blocks_buf,
                    blk_slab_2d,
                    q_start=q0,
                    m_slab=m_cur,
                    max_doc_kv=cur_max_kv,
                    topk_blocks=cand_topk_i,
                    block_size=cand_blk_i,
                )

    return None, _finalize_topk(topk_out, max_doc_kv), cand_out


def _validate_paged_inputs(
    q: torch.Tensor,
    k_cache: torch.Tensor,
    weights: torch.Tensor,
    block_table: torch.Tensor,
    seq_lens: torch.Tensor,
    q_positions: torch.Tensor | None,
    *,
    top_k: int | None,
) -> tuple[int, int, int, torch.Tensor, int, int, int]:
    t_q, h_local, d_idx, w_f32 = _validate_common_inputs(q, weights, top_k=top_k)
    if k_cache.ndim != 3 or int(k_cache.shape[2]) != d_idx:
        raise ValueError(
            f"k_cache must have shape [num_blocks, block_size, {d_idx}], got {tuple(k_cache.shape)}"
        )
    if k_cache.dtype is not torch.bfloat16 or k_cache.device != q.device:
        raise ValueError("k_cache must be bfloat16 on q.device")
    if block_table.ndim != 2 or block_table.device != q.device:
        raise ValueError("block_table must be 2D [B, max_blocks] on q.device")
    batch_size, max_blocks = int(block_table.shape[0]), int(block_table.shape[1])
    if seq_lens.ndim != 1 or int(seq_lens.shape[0]) != batch_size or seq_lens.device != q.device:
        raise ValueError(f"seq_lens must be 1D of length {batch_size} on q.device")
    if q_positions is not None and (
        q_positions.ndim != 1 or int(q_positions.shape[0]) != t_q or q_positions.device != q.device
    ):
        raise ValueError(f"q_positions must be 1D of length {t_q} on q.device")
    block_size = int(k_cache.shape[1])
    if block_size <= 0:
        raise ValueError(f"block_size must be positive, got {block_size}")
    return t_q, h_local, d_idx, w_f32, batch_size, block_size, max_blocks * block_size


def dsv41_indexer_scores_paged(
    q: torch.Tensor,
    k_cache: torch.Tensor,
    weights_fp32: torch.Tensor,
    block_table: torch.Tensor,
    seq_lens: torch.Tensor,
    q_positions: torch.Tensor | None = None,
    *,
    sm_scale: float = 1.0,
    weight_scale: float = 1.0,
    compress_ratio: int = 1,
    cu_seqlens_q: torch.Tensor | None = None,
    req_indices: torch.Tensor | None = None,
    tp_group: Any = None,
    tp_size: int | None = None,
) -> torch.Tensor:
    """Compute dense FP32 ``[T_q, max_blocks * block_size]`` paged indexer scores (0-ULP)."""
    t_q, h_local, d_idx, w_f32, batch_size, block_size, max_kv = _validate_paged_inputs(
        q, k_cache, weights_fp32, block_table, seq_lens, q_positions, top_k=None
    )
    device = q.device
    scores_full = torch.full((t_q, max_kv), float("-inf"), device=device, dtype=torch.float32)
    if t_q == 0 or max_kv == 0:
        return scores_full

    resolved_tp = 1
    if tp_group is not None:
        resolved_tp = int(dist.get_world_size(tp_group))
    elif tp_size is not None:
        resolved_tp = int(tp_size)

    with torch.cuda.device(device):
        q_contig = q if q.is_contiguous() else q.contiguous()
        w_contig = w_f32 if w_f32.is_contiguous() else w_f32.contiguous()
        bt_i32 = (
            block_table
            if (block_table.dtype is torch.int32 and block_table.is_contiguous())
            else block_table.to(torch.int32).contiguous()
        )
        req_id, n_vis = _prepare_paged_meta(
            t_q, batch_size, max_kv, seq_lens, q_positions, cu_seqlens_q, req_indices, compress_ratio
        )
        _launch_paged_score_slab(
            q_contig,
            k_cache,
            w_contig,
            bt_i32,
            req_id,
            n_vis,
            scores_full,
            q_start=0,
            m_slab=t_q,
            block_size=block_size,
            max_kv=max_kv,
            h_local=h_local,
            d_idx=d_idx,
            top_k=1,
            skip_short=False,
            sm_scale=sm_scale,
            weight_scale=weight_scale,
            implicit_req=False,
        )
        if resolved_tp > 1:
            dsv41_fp32_p2p_allreduce(
                scores_full, group=tp_group, tp_size=resolved_tp, out=scores_full
            )
    return scores_full


def dsv41_indexer_topk_paged(
    q: torch.Tensor,
    k_cache: torch.Tensor,
    weights_fp32: torch.Tensor,
    block_table: torch.Tensor,
    seq_lens: torch.Tensor,
    q_positions: torch.Tensor | None = None,
    top_k: int = DSV41_INDEX_TOPK,
    *,
    sm_scale: float = 1.0,
    weight_scale: float = 1.0,
    compress_ratio: int = 1,
    cu_seqlens_q: torch.Tensor | None = None,
    req_indices: torch.Tensor | None = None,
    is_candidate_source: bool = False,
    candidate_topk_blocks: int = DSV41_CANDIDATE_TOPK_BLOCKS,
    candidate_block_size: int = DSV41_CANDIDATE_BLOCK_SIZE,
    candidate_blocks: torch.Tensor | None = None,
    index_offset: int = 0,
    tp_group: Any = None,
    tp_size: int | None = None,
) -> tuple[torch.Tensor, torch.Tensor | None]:
    """Zero-host-sync CUDA-Graph-safe paged Top-K & two-level candidate filtering (0-ULP).

    Matches :func:`dsv41_indexer_scores_and_topk_contiguous` at exact 0-ULP across
    Level 1 (``is_candidate_source=True``), Level 2 (``candidate_blocks=...``), and
    ``TP=1 == TP=2 == TP=4 == TP=8``.

    Returns:
        ``(topk_indices [T_q, top_k] int32, emitted_candidate_blocks_or_none)``.
    """
    t_q, h_local, d_idx, w_f32, batch_size, block_size, max_kv = _validate_paged_inputs(
        q, k_cache, weights_fp32, block_table, seq_lens, q_positions, top_k=top_k
    )
    if is_candidate_source and candidate_blocks is not None:
        raise ValueError("is_candidate_source=True and candidate_blocks cannot both be set")

    top_k_i = int(top_k)
    cand_topk_i = int(candidate_topk_blocks)
    cand_blk_i = int(candidate_block_size)
    offset_i = int(index_offset)
    device = q.device

    topk_out = torch.empty((t_q, top_k_i), device=device, dtype=torch.int32)
    cand_out = (
        torch.empty((t_q, cand_topk_i), device=device, dtype=torch.int32)
        if is_candidate_source
        else None
    )
    if t_q == 0:
        return topk_out, cand_out
    if max_kv == 0:
        topk_out.fill_(-1)
        if cand_out is not None:
            cand_out.fill_(-1)
        return topk_out, cand_out

    resolved_tp = 1
    if tp_group is not None:
        resolved_tp = int(dist.get_world_size(tp_group))
    elif tp_size is not None:
        resolved_tp = int(tp_size)

    with torch.cuda.device(device):
        q_contig = q if q.is_contiguous() else q.contiguous()
        w_contig = w_f32 if w_f32.is_contiguous() else w_f32.contiguous()
        bt_i32 = (
            block_table
            if (block_table.dtype is torch.int32 and block_table.is_contiguous())
            else block_table.to(torch.int32).contiguous()
        )
        uniform_decode = (
            t_q == batch_size
            and q_positions is None
            and cu_seqlens_q is None
            and req_indices is None
            and compress_ratio == 1
            and seq_lens.dtype is torch.int32
            and seq_lens.is_contiguous()
        )
        k_cache_contig_2d = (
            k_cache.stride(2) == 1
            and k_cache.stride(1) == d_idx
            and k_cache.stride(0) == block_size * d_idx
        )
        use_zero_meta = uniform_decode and (
            _HAS_SM100_CUTE
            and is_sm100(device)
            and h_local in (4, 8, 16, 32)
            and d_idx == DSV41_INDEX_HEAD_DIM
            and k_cache_contig_2d
            and (candidate_blocks is None or (block_size % 8 == 0 and cand_blk_i == 8))
        )
        if use_zero_meta:
            req_id = seq_lens
            n_vis = seq_lens
        else:
            req_id, n_vis = _prepare_paged_meta(
                t_q,
                batch_size,
                max_kv,
                seq_lens,
                q_positions,
                cu_seqlens_q,
                req_indices,
                compress_ratio,
            )

        # Level-2 Candidate-Filtered Paged Decode / Chunked Prefill
        if candidate_blocks is not None:
            if candidate_blocks.ndim != 2 or int(candidate_blocks.shape[0]) != t_q:
                raise ValueError(
                    f"candidate_blocks must have shape [{t_q}, K_blocks], got {tuple(candidate_blocks.shape)}"
                )
            cb_i32 = (
                candidate_blocks
                if (candidate_blocks.dtype is torch.int32 and candidate_blocks.is_contiguous())
                else candidate_blocks.to(device=device, dtype=torch.int32).contiguous()
            )
            n_vis_clamped = n_vis.clamp(min=0, max=max_kv) if use_zero_meta else n_vis
            n_cand_valid = _prepare_cand_valid(cb_i32, n_vis_clamped, cand_blk_i)
            max_cand_keys = min(max_kv, int(cb_i32.shape[1]) * cand_blk_i)
            cand_stride = max(4, ((max_cand_keys + 3) // 4) * 4)
            slab_q = max(1, min(t_q, _SCORE_SLAB_MAX_ELEMS // max(1, cand_stride)))
            scores_buf = torch.empty((slab_q * cand_stride,), device=device, dtype=torch.float32)

            for q0 in range(0, t_q, slab_q):
                q1 = min(t_q, q0 + slab_q)
                m_cur = q1 - q0
                scores_slab = scores_buf[: m_cur * cand_stride].view(m_cur, cand_stride)
                _launch_cand_score_slab(
                    q_contig,
                    k_cache,
                    w_contig,
                    cb_i32,
                    req_id,
                    n_vis_clamped,
                    n_cand_valid,
                    scores_slab,
                    is_paged=True,
                    bt_i32=bt_i32,
                    q_start=q0,
                    m_slab=m_cur,
                    t_kv=max_kv,
                    page_size=block_size,
                    cand_block_size=cand_blk_i,
                    h_local=h_local,
                    d_idx=d_idx,
                    top_k=top_k_i,
                    skip_short=True,
                    sm_scale=sm_scale,
                    weight_scale=weight_scale,
                    implicit_req=use_zero_meta,
                )
                if resolved_tp > 1:
                    dsv41_fp32_p2p_allreduce(
                        scores_slab, group=tp_group, tp_size=resolved_tp, out=scores_slab
                    )
                _run_radix_topk(
                    scores_slab,
                    n_cand_valid,
                    topk_out,
                    q0,
                    m_cur,
                    top_k_i,
                    max_n_vis=max_cand_keys,
                    index_offset=offset_i,
                    cand_blocks=cb_i32,
                    cand_block_size=cand_blk_i,
                )
            return topk_out, None

        # Full / Level-1 Paged Decode / Chunked Prefill
        max_blks_all = (max_kv + cand_blk_i - 1) // cand_blk_i
        if max_kv <= top_k_i and ((not is_candidate_source) or max_blks_all <= cand_topk_i):
            _fill_short_topk_kernel[(t_q,)](
                n_vis,
                topk_out,
                0,
                t_q,
                top_k_i,
                max_kv if use_zero_meta else 0,
                offset_i,
                topk_out.stride(0),
                CAUSAL_DIRECT=False,
                BLOCK_K=min(2048, max(32, _next_pow2(top_k_i))),
                num_warps=4,
            )
            if cand_out is not None:
                nv_clamped = n_vis.clamp(min=0, max=max_kv)
                n_vis_blocks = torch.where(
                    nv_clamped > 0,
                    (nv_clamped + cand_blk_i - 1) // cand_blk_i,
                    torch.zeros_like(nv_clamped),
                )
                _fill_short_topk_kernel[(t_q,)](
                    n_vis_blocks,
                    cand_out,
                    0,
                    t_q,
                    cand_topk_i,
                    max_blks_all,
                    0,
                    cand_out.stride(0),
                    CAUSAL_DIRECT=False,
                    BLOCK_K=min(2048, max(32, _next_pow2(cand_topk_i))),
                    num_warps=4,
                )
            return topk_out, cand_out

        kv_stride = ((max_kv + 3) // 4) * 4
        slab_q = max(1, min(t_q, _SCORE_SLAB_MAX_ELEMS // max(1, kv_stride)))
        scores_buf = torch.empty((slab_q * kv_stride,), device=device, dtype=torch.float32)
        n_vis_blocks_buf = (
            torch.empty((t_q,), device=device, dtype=torch.int32) if is_candidate_source else None
        )
        blk_stride = ((max_blks_all + 3) // 4) * 4
        block_scores_buf = (
            torch.empty((slab_q, blk_stride), device=device, dtype=torch.float32)
            if is_candidate_source
            else None
        )
        can_skip_short = (not is_candidate_source) or (
            ((top_k_i + cand_blk_i - 1) // cand_blk_i) <= cand_topk_i
        )

        for q0 in range(0, t_q, slab_q):
            q1 = min(t_q, q0 + slab_q)
            m_cur = q1 - q0
            scores_slab = scores_buf[: m_cur * kv_stride].view(m_cur, kv_stride)
            _launch_paged_score_slab(
                q_contig,
                k_cache,
                w_contig,
                bt_i32,
                req_id,
                n_vis,
                scores_slab,
                q_start=q0,
                m_slab=m_cur,
                block_size=block_size,
                max_kv=max_kv,
                h_local=h_local,
                d_idx=d_idx,
                top_k=top_k_i,
                skip_short=can_skip_short,
                sm_scale=sm_scale,
                weight_scale=weight_scale,
                implicit_req=use_zero_meta,
            )
            if resolved_tp > 1:
                dsv41_fp32_p2p_allreduce(
                    scores_slab, group=tp_group, tp_size=resolved_tp, out=scores_slab
                )
            _run_radix_topk(
                scores_slab,
                n_vis,
                topk_out,
                q0,
                m_cur,
                top_k_i,
                max_n_vis=max_kv if use_zero_meta else 0,
                index_offset=offset_i,
            )
            if cand_out is not None and n_vis_blocks_buf is not None and block_scores_buf is not None:
                nv_for_blks = n_vis.clamp(min=0, max=max_kv) if use_zero_meta else n_vis
                _select_candidate_blocks_from_slab(
                    scores_slab,
                    nv_for_blks,
                    cand_out,
                    n_vis_blocks_buf,
                    block_scores_buf,
                    q_start=q0,
                    m_slab=m_cur,
                    max_doc_kv=max_kv,
                    topk_blocks=cand_topk_i,
                    block_size=cand_blk_i,
                )

    return topk_out, cand_out


class _Dsv41IndexerStudentScoresFn(torch.autograd.Function):
    """Differentiable 0-ULP student-score forward + SM100 Tensor-Core backward."""

    @staticmethod
    def forward(
        ctx: Any,
        q: torch.Tensor,
        k: torch.Tensor,
        weights: torch.Tensor,
        topk_idxs: torch.Tensor,
        doc_k_start: torch.Tensor | None,
        n_vis: torch.Tensor | None,
        index_offset: int,
        sm_scale: float,
        weight_scale: float,
    ) -> torch.Tensor:
        t_q, h_local, d_idx = int(q.shape[0]), int(q.shape[1]), int(q.shape[2])
        t_kv = int(k.shape[0])
        top_k = int(topk_idxs.shape[1])
        ctx.index_offset = int(index_offset)
        ctx.sm_scale = float(sm_scale)
        ctx.weight_scale = float(weight_scale)
        ctx.save_for_backward(q, k, weights, topk_idxs, doc_k_start, n_vis)

        out = torch.full((t_q, top_k), float("-inf"), device=q.device, dtype=torch.float32)
        if t_q == 0 or top_k == 0 or t_kv == 0:
            return out

        q_c = q if q.is_contiguous() else q.contiguous()
        k_c = k if k.is_contiguous() else k.contiguous()
        w_f32 = weights if (weights.dtype is torch.float32 and weights.is_contiguous()) else weights.to(torch.float32).contiguous()
        idx_c = topk_idxs if (topk_idxs.dtype is torch.int32 and topk_idxs.is_contiguous()) else topk_idxs.to(torch.int32).contiguous()
        has_dk = doc_k_start is not None
        has_nv = n_vis is not None
        dk_arg = doc_k_start.to(torch.int32).contiguous() if has_dk else idx_c
        nv_arg = n_vis.to(torch.int32).contiguous() if has_nv else idx_c

        block_s = 64
        h_pad = max(16, _next_pow2(h_local))
        d_pad = max(16, _next_pow2(d_idx))
        with torch.cuda.device(q.device):
            _dsv41_student_scores_fwd_kernel[(t_q,)](
                q_c,
                k_c,
                w_f32,
                idx_c,
                dk_arg,
                nv_arg,
                out,
                t_q,
                t_kv,
                top_k,
                int(index_offset),
                float(sm_scale),
                float(weight_scale),
                q_c.stride(0),
                q_c.stride(1),
                k_c.stride(0),
                w_f32.stride(0),
                idx_c.stride(0),
                out.stride(0),
                HAS_DOC_START=has_dk,
                HAS_N_VIS=has_nv,
                HAS_SM_SCALE=(float(sm_scale) != 1.0),
                HAS_W_SCALE=(float(weight_scale) != 1.0),
                H_LOCAL=h_local,
                D_IDX=d_idx,
                H_PAD=h_pad,
                D_PAD=d_pad,
                BLOCK_S=block_s,
                num_warps=4,
                num_stages=2,
                enable_fp_fusion=False,
            )
        return out

    @staticmethod
    def backward(
        ctx: Any,
        grad_student: torch.Tensor,
    ) -> tuple[
        torch.Tensor | None,
        torch.Tensor | None,
        torch.Tensor | None,
        None,
        None,
        None,
        None,
        None,
        None,
    ]:
        need_dq = bool(ctx.needs_input_grad[0])
        need_dk = bool(ctx.needs_input_grad[1])
        need_dw = bool(ctx.needs_input_grad[2])
        if not (need_dq or need_dk or need_dw):
            return None, None, None, None, None, None, None, None, None

        q, k, weights, topk_idxs, doc_k_start, n_vis = ctx.saved_tensors
        t_q, h_local, d_idx = int(q.shape[0]), int(q.shape[1]), int(q.shape[2])
        t_kv = int(k.shape[0])
        top_k = int(topk_idxs.shape[1])

        q_c = q if q.is_contiguous() else q.contiguous()
        k_c = k if k.is_contiguous() else k.contiguous()
        w_f32 = weights if (weights.dtype is torch.float32 and weights.is_contiguous()) else weights.to(torch.float32).contiguous()
        idx_c = topk_idxs if (topk_idxs.dtype is torch.int32 and topk_idxs.is_contiguous()) else topk_idxs.to(torch.int32).contiguous()

        grad_q = torch.empty((t_q, h_local, d_idx), device=q.device, dtype=q.dtype) if need_dq else None
        grad_k_f32 = (
            torch.zeros((t_kv, d_idx), device=k.device, dtype=torch.float32) if need_dk else None
        )
        grad_w = torch.empty((t_q, h_local), device=weights.device, dtype=weights.dtype) if need_dw else None

        if t_q == 0 or top_k == 0 or t_kv == 0:
            if grad_q is not None:
                grad_q.zero_()
            if grad_w is not None:
                grad_w.zero_()
            grad_k = grad_k_f32.to(k.dtype) if grad_k_f32 is not None else None
            return grad_q, grad_k, grad_w, None, None, None, None, None, None

        gs_c = grad_student.reshape(t_q, top_k)
        if gs_c.dtype is not torch.float32 or not gs_c.is_contiguous():
            gs_c = gs_c.to(torch.float32).contiguous()

        has_dk = doc_k_start is not None
        has_nv = n_vis is not None
        dk_arg = doc_k_start.to(torch.int32).contiguous() if has_dk else idx_c
        nv_arg = n_vis.to(torch.int32).contiguous() if has_nv else idx_c

        dq_arg = grad_q if grad_q is not None else get_dummy_out_buf(q.device, q.dtype)
        dw_arg = grad_w if grad_w is not None else get_dummy_out_buf(q.device, weights.dtype)
        dk_out_arg = grad_k_f32 if grad_k_f32 is not None else get_dummy_out_buf(q.device, torch.float32)

        block_s = 64
        h_pad = max(16, _next_pow2(h_local))
        d_pad = max(16, _next_pow2(d_idx))
        with torch.cuda.device(q.device):
            _dsv41_indexer_bwd_kernel[(t_q,)](
                q_c,
                k_c,
                w_f32,
                idx_c,
                dk_arg,
                nv_arg,
                gs_c,
                dq_arg,
                dw_arg,
                dk_out_arg,
                t_q,
                t_kv,
                top_k,
                int(ctx.index_offset),
                float(ctx.sm_scale),
                float(ctx.weight_scale),
                q_c.stride(0),
                q_c.stride(1),
                k_c.stride(0),
                w_f32.stride(0),
                idx_c.stride(0),
                gs_c.stride(0),
                grad_q.stride(0) if grad_q is not None else 0,
                grad_q.stride(1) if grad_q is not None else 0,
                grad_w.stride(0) if grad_w is not None else 0,
                grad_k_f32.stride(0) if grad_k_f32 is not None else 0,
                HAS_DOC_START=has_dk,
                HAS_N_VIS=has_nv,
                HAS_SM_SCALE=(float(ctx.sm_scale) != 1.0),
                HAS_W_SCALE=(float(ctx.weight_scale) != 1.0),
                NEED_DQ=need_dq,
                NEED_DK=need_dk,
                NEED_DW=need_dw,
                H_LOCAL=h_local,
                D_IDX=d_idx,
                H_PAD=h_pad,
                D_PAD=d_pad,
                BLOCK_S=block_s,
                num_warps=4,
                num_stages=2,
            )

        grad_k = grad_k_f32.to(k.dtype) if grad_k_f32 is not None else None
        return grad_q, grad_k, grad_w, None, None, None, None, None, None


def dsv41_indexer_student_scores(
    q: torch.Tensor,
    k: torch.Tensor,
    weights_fp32: torch.Tensor,
    topk_idxs: torch.Tensor,
    *,
    doc_k_start: torch.Tensor | None = None,
    n_vis: torch.Tensor | None = None,
    index_offset: int = 0,
    sm_scale: float = 1.0,
    weight_scale: float = 1.0,
) -> torch.Tensor:
    """Compute differentiable 0-ULP student scores ``[T_q, top_k]`` + SM100 backward for ``dsa_indexer_loss``.

    Unselected/invalid (``-1`` or out-of-range) slots output ``-inf`` in forward and
    strictly zero gradients in backward (never propagating ``NaN`` from ``0 * -inf``).
    """
    _validate_common_inputs(q, weights_fp32, top_k=None)
    if k.ndim == 3 and int(k.shape[1]) == 1:
        k = k.squeeze(1)
    if k.ndim != 2 or int(k.shape[1]) != int(q.shape[2]):
        raise ValueError(f"k must have shape [T_kv, {int(q.shape[2])}], got {tuple(k.shape)}")
    if topk_idxs.ndim != 2 or int(topk_idxs.shape[0]) != int(q.shape[0]):
        raise ValueError(
            f"topk_idxs must have shape [{int(q.shape[0])}, top_k], got {tuple(topk_idxs.shape)}"
        )
    idx_i32 = dsv41_unpack_topk_indices_int32(topk_idxs)
    return _Dsv41IndexerStudentScoresFn.apply(
        q,
        k,
        weights_fp32,
        idx_i32,
        doc_k_start,
        n_vis,
        int(index_offset),
        float(sm_scale),
        float(weight_scale),
    )


def precompile_deepseek_v41_indexer_cute(
    tp_sizes: tuple[int, ...] = (1, 2, 4, 8),
) -> int:
    """Precompile SM100 CuTe AOT kernels for DeepSeek-V4.1 Two-Level Lightning Indexer."""
    if not (_HAS_SM100_CUTE and torch.cuda.is_available() and is_sm100(torch.device("cuda:0"))):
        return 0
    compiled = 0
    for tp in tp_sizes:
        h_local = DSV41_INDEX_N_HEADS // int(tp)
        if h_local not in (4, 8, 16, 32):
            continue
        bqs = (16, 8) if h_local == 4 else (8, 4)
        for bq in bqs:
            _get_contig_score_sm100(h_local=h_local, block_q=bq)
            compiled += 1
        for mode in ("tma64", "tma16"):
            for apply_w_scale in (False, True):
                _get_paged_score_sm100(
                    h_local=h_local, mode=mode, apply_w_scale=apply_w_scale
                )
                compiled += 1
        for is_paged in (False, True):
            for apply_w_scale in (False, True):
                _get_cand_score_sm100(
                    h_local=h_local, is_paged=is_paged, apply_w_scale=apply_w_scale
                )
                compiled += 1
    for nt in (256, 512):
        for has_remap in (False, True):
            _get_radix_topk_sm100(num_threads=nt, has_cand_remap=has_remap)
            compiled += 1
    return compiled


__all__ = [
    "DSV41_CANDIDATE_BLOCK_SIZE",
    "DSV41_CANDIDATE_SOURCE_LAYER",
    "DSV41_CANDIDATE_TOPK_BLOCKS",
    "DSV41_INDEXER_UINT16_MAX_SEQ_LEN",
    "DSV41_INDEXER_UINT16_SENTINEL",
    "DSV41_INDEX_HEAD_DIM",
    "DSV41_INDEX_N_HEADS",
    "DSV41_INDEX_SOFTMAX_SCALE",
    "DSV41_INDEX_SOURCE_LAYERS",
    "DSV41_INDEX_TOPK",
    "DSV41_INDEX_TP_LEAVES",
    "DSV41_ROPE_HEAD_DIM",
    "DSV41_SUPPORTED_TP_SIZES",
    "Dsv41IndexerPass2Cache",
    "dsv41_can_pack_topk_uint16",
    "dsv41_candidate_blocks_to_mask",
    "dsv41_fp32_p2p_allreduce",
    "dsv41_fp32_tree_reduce",
    "dsv41_indexer_pass2_cache_context",
    "dsv41_indexer_scores_and_topk_contiguous",
    "dsv41_indexer_scores_paged",
    "dsv41_indexer_student_scores",
    "dsv41_indexer_topk_paged",
    "dsv41_indexer_write_k_cache",
    "dsv41_mask_to_candidate_blocks",
    "dsv41_pack_topk_indices_uint16",
    "dsv41_select_candidate_blocks",
    "dsv41_unpack_topk_indices_int32",
    "get_active_indexer_pass2_cache",
    "precompile_deepseek_v41_indexer_cute",
]
