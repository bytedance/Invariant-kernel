# Copyright (c) 2026 ByteDance Ltd. and/or its affiliates
# SPDX-License-Identifier: MIT

"""Invariant Gemma 4 26B-A4B sliding-window attention for B200.

This module is intentionally self-contained while the Full-attention work is
being developed in parallel.  It owns the D256/SWA1024 contiguous and paged-KV
producer, canonical FP32 partial workspace, and deterministic row reducer.
"""

from __future__ import annotations

from dataclasses import dataclass

import torch
import triton
import triton.language as tl
from triton.experimental import gluon
from triton.experimental.gluon import language as gl
from triton.experimental.gluon.language.nvidia import blackwell as bw
from triton.experimental.gluon.nvidia.hopper import (
    TensorDescriptor as GluonTensorDescriptor,
)

from ...common.arch import sm_count
from ....device import effective_cuda_sm, require_supported_cuda_device

from .decode_sm100 import (
    _can_use_cute_swa_decode,
    _get_cute_swa_decode_cluster_fn,
    _get_cute_swa_decode_fn,
    _get_cute_swa_persist_fn,
)

_LOG2E = 1.4426950408889634
_N_Q_HEADS = 16
_N_KV_HEADS = 8
_HEAD_DIM = 256
_GQA_RATIO = 2
_SLIDING_WINDOW = 1024
_KV_INNER_TILE = 32
_LOGICAL_REGION_SIZE = 128
_VLLM_BLOCK_SIZE = 16
_route_stats: dict[str, int] = {}


@dataclass(frozen=True)
class Gemma4SwaRoute:
    """One physical execution variety inside the fixed SWA arithmetic."""

    name: str
    block_m: int
    block_q: int
    num_warps: int
    num_stages: int = 1


@dataclass(frozen=True)
class Gemma4SwaWorkspace:
    """Canonical FP32 partials indexed by flattened query token and head."""

    acc: torch.Tensor
    max: torch.Tensor
    sum: torch.Tensor
    sem: torch.Tensor | None = None

    @property
    def num_region_slots(self) -> int:
        return int(self.max.shape[-1])

    @property
    def nbytes(self) -> int:
        tensors = (
            (self.acc, self.max, self.sum)
            if self.sem is None
            else (self.acc, self.max, self.sum, self.sem)
        )
        return sum(tensor.numel() * tensor.element_size() for tensor in tensors)

    def view(
        self,
        num_query_tokens: int,
        num_region_slots: int | None = None,
    ) -> Gemma4SwaWorkspace:
        if num_query_tokens <= 0 or num_query_tokens > self.acc.shape[0]:
            raise ValueError(
                "num_query_tokens exceeds the reserved SWA workspace capacity"
            )
        if num_region_slots is None:
            num_region_slots = self.num_region_slots
        if num_region_slots <= 0 or num_region_slots > self.num_region_slots:
            raise ValueError(
                "num_region_slots exceeds the reserved SWA workspace capacity"
            )
        sem = None
        if self.sem is not None and self.sem.numel() >= num_query_tokens * _N_KV_HEADS:
            sem = self.sem[: num_query_tokens * _N_KV_HEADS]
        return Gemma4SwaWorkspace(
            acc=self.acc[:num_query_tokens, :, :num_region_slots],
            max=self.max[:num_query_tokens, :, :num_region_slots],
            sum=self.sum[:num_query_tokens, :, :num_region_slots],
            sem=sem,
        )


_DECODE_ROUTE = Gemma4SwaRoute(
    name="decode_bm16_kv32_r128_row",
    block_m=16,
    block_q=8,
    num_warps=4,
    # SM100 paged decode is consistently faster with one extra software
    # pipeline stage.  This leaves the R128/KV32 arithmetic and row-reducer
    # order unchanged; the compiled kernel also uses fewer registers than the
    # one-stage schedule and has no local-memory spill.
    num_stages=2,
)
_MULTI_TOKEN_ROUTE = Gemma4SwaRoute(
    name="multi_bm32_kv32_r128_split",
    block_m=32,
    block_q=16,
    num_warps=4,
    num_stages=3,
)


def select_gemma4_swa_route(*, max_query_len: int) -> Gemma4SwaRoute:
    """Select only between the two fixed Q-aggregation candidates."""

    if max_query_len <= 0:
        raise ValueError("max_query_len must be positive")
    if max_query_len == 1:
        return _DECODE_ROUTE
    return _MULTI_TOKEN_ROUTE


def gemma4_swa_num_region_slots(
    *,
    max_query_len: int,
    max_seq_len: int,
) -> int:
    """Return compact R128 slots covering any selected Q-block window union."""

    if max_seq_len <= 0:
        raise ValueError("max_seq_len must be positive")
    route = select_gemma4_swa_route(max_query_len=max_query_len)
    total_regions = triton.cdiv(max_seq_len, _LOGICAL_REGION_SIZE)
    live_block_q = min(max_query_len, route.block_q)
    visible_union = _SLIDING_WINDOW + live_block_q - 1
    max_window_regions = triton.cdiv(
        visible_union + _LOGICAL_REGION_SIZE - 1,
        _LOGICAL_REGION_SIZE,
    )
    return min(total_regions, max_window_regions)


def gemma4_swa_workspace_shapes(
    *,
    num_query_tokens: int,
    max_query_len: int,
    max_seq_len: int,
) -> tuple[tuple[int, int, int, int], tuple[int, int, int]]:
    """Return the vector and scalar partial shapes for one SWA call."""

    if num_query_tokens <= 0:
        raise ValueError("num_query_tokens must be positive")
    slots = gemma4_swa_num_region_slots(
        max_query_len=max_query_len,
        max_seq_len=max_seq_len,
    )
    return (
        (num_query_tokens, _N_Q_HEADS, slots, _HEAD_DIM),
        (num_query_tokens, _N_Q_HEADS, slots),
    )


def allocate_gemma4_swa_workspace(
    *,
    num_query_tokens: int,
    max_query_len: int,
    max_seq_len: int,
    device: torch.device,
) -> Gemma4SwaWorkspace:
    """Allocate exactly the canonical partial state required by one call."""

    acc_shape, scalar_shape = gemma4_swa_workspace_shapes(
        num_query_tokens=num_query_tokens,
        max_query_len=max_query_len,
        max_seq_len=max_seq_len,
    )
    return Gemma4SwaWorkspace(
        acc=torch.empty(acc_shape, dtype=torch.float32, device=device),
        max=torch.empty(scalar_shape, dtype=torch.float32, device=device),
        sum=torch.empty(scalar_shape, dtype=torch.float32, device=device),
        sem=torch.zeros(
            (num_query_tokens * _N_KV_HEADS,), dtype=torch.int32, device=device
        ),
    )


def get_gemma4_swa_route_stats(*, reset: bool = False) -> dict[str, int]:
    """Return successful route hits for dispatch and profiling evidence."""

    stats = dict(_route_stats)
    if reset:
        _route_stats.clear()
    return stats


# Sequence extents are runtime scalars, including the maximum-query mask.
# They must not create a new executable for each ordinary HF row length.
@triton.jit(do_not_specialize=["QUERY_START", "Q_LEN", "KV_LEN", "MAX_QUERY_LEN", "NUM_REGION_SLOTS"])
def _gemma4_swa_producer(
    Q_ptr,
    K_ptr,
    V_ptr,
    QueryStartLoc_ptr,
    SeqLens_ptr,
    BlockTable_ptr,
    PartialAcc_ptr,
    PartialMax_ptr,
    PartialSum_ptr,
    stride_qb,
    stride_qh,
    stride_qq,
    stride_qd,
    stride_k0,
    stride_k1,
    stride_k2,
    stride_k3,
    stride_v0,
    stride_v1,
    stride_v2,
    stride_v3,
    stride_bt_b,
    stride_bt_n,
    stride_pat,
    stride_pah,
    stride_par,
    stride_pad,
    stride_pmt,
    stride_pmh,
    stride_pmr,
    stride_pst,
    stride_psh,
    stride_psr,
    QUERY_START,
    Q_LEN,
    KV_LEN,
    MAX_QUERY_LEN,
    NUM_REGION_SLOTS,
    BLOCK_M: tl.constexpr,
    BLOCK_Q: tl.constexpr,
    BLOCK_SIZE: tl.constexpr,
    PAGED_KV: tl.constexpr,
    N_KV_HEADS: tl.constexpr,
    HEAD_DIM: tl.constexpr,
    GQA_RATIO: tl.constexpr,
    SLIDING_WINDOW: tl.constexpr,
    KV_INNER_TILE: tl.constexpr,
    LOGICAL_REGION_SIZE: tl.constexpr,
    LOG2E,
):
    """Emit one canonical R128 partial for a GQA-packed Q block."""

    q_block_idx = tl.program_id(0)
    bkv_idx = tl.program_id(1)
    region_slot = tl.program_id(2)
    kv_head_idx = bkv_idx % N_KV_HEADS
    b_idx = bkv_idx // N_KV_HEADS

    if PAGED_KV:
        q_start = tl.load(QueryStartLoc_ptr + b_idx)
        q_end = tl.load(QueryStartLoc_ptr + b_idx + 1)
        q_len = q_end - q_start
        seq_len = tl.load(SeqLens_ptr + b_idx)
        query_start = seq_len - q_len
    else:
        q_start = 0
        q_len = Q_LEN
        seq_len = KV_LEN
        query_start = QUERY_START

    offs_m = tl.arange(0, BLOCK_M)
    offs_d = tl.arange(0, HEAD_DIM)
    offs_k = tl.arange(0, KV_INNER_TILE)
    query_pos = q_block_idx * BLOCK_Q + offs_m // GQA_RATIO
    query_abs_pos = query_start + query_pos
    query_head = kv_head_idx * GQA_RATIO + offs_m % GQA_RATIO
    query_mask = (query_pos < q_len) & (query_pos < MAX_QUERY_LEN)
    query_token = q_start + query_pos

    if PAGED_KV:
        q_offset = (
            query_token[:, None].to(tl.int64) * stride_qq
            + query_head[:, None].to(tl.int64) * stride_qh
            + offs_d[None, :].to(tl.int64) * stride_qd
        )
        workspace_token = query_token
    else:
        q_offset = (
            b_idx.to(tl.int64) * stride_qb
            + query_head[:, None].to(tl.int64) * stride_qh
            + query_pos[:, None].to(tl.int64) * stride_qq
            + offs_d[None, :].to(tl.int64) * stride_qd
        )
        workspace_token = b_idx * Q_LEN + query_pos
    q = tl.load(Q_ptr + q_offset, mask=query_mask[:, None], other=0.0)

    first_query_abs = query_start + q_block_idx * BLOCK_Q
    first_visible_key = tl.maximum(
        0, first_query_abs - SLIDING_WINDOW + 1
    )
    region_base = first_visible_key // LOGICAL_REGION_SIZE
    logical_region = region_base + region_slot
    region_start = logical_region * LOGICAL_REGION_SIZE
    region_end = tl.minimum(region_start + LOGICAL_REGION_SIZE, seq_len)

    m_i = tl.full([BLOCK_M], float("-inf"), dtype=tl.float32)
    l_i = tl.zeros([BLOCK_M], dtype=tl.float32)
    acc = tl.zeros([BLOCK_M, HEAD_DIM], dtype=tl.float32)
    for tile_offset in range(0, LOGICAL_REGION_SIZE, KV_INNER_TILE):
        kv_pos = region_start + tile_offset + offs_k
        kv_mask = kv_pos < region_end
        if PAGED_KV:
            logical_block = kv_pos // BLOCK_SIZE
            block_offset = kv_pos % BLOCK_SIZE
            physical_block = tl.load(
                BlockTable_ptr
                + b_idx.to(tl.int64) * stride_bt_b
                + logical_block.to(tl.int64) * stride_bt_n,
                mask=kv_mask,
                other=0,
            )
            k_offset = (
                physical_block[None, :].to(tl.int64) * stride_k0
                + block_offset[None, :].to(tl.int64) * stride_k1
                + kv_head_idx.to(tl.int64) * stride_k2
                + offs_d[:, None].to(tl.int64) * stride_k3
            )
            v_offset = (
                physical_block[:, None].to(tl.int64) * stride_v0
                + block_offset[:, None].to(tl.int64) * stride_v1
                + kv_head_idx.to(tl.int64) * stride_v2
                + offs_d[None, :].to(tl.int64) * stride_v3
            )
        else:
            k_offset = (
                b_idx.to(tl.int64) * stride_k0
                + kv_head_idx.to(tl.int64) * stride_k1
                + kv_pos[None, :].to(tl.int64) * stride_k2
                + offs_d[:, None].to(tl.int64) * stride_k3
            )
            v_offset = (
                b_idx.to(tl.int64) * stride_v0
                + kv_head_idx.to(tl.int64) * stride_v1
                + kv_pos[:, None].to(tl.int64) * stride_v2
                + offs_d[None, :].to(tl.int64) * stride_v3
            )
        k = tl.load(K_ptr + k_offset, mask=kv_mask[None, :], other=0.0)
        v = tl.load(V_ptr + v_offset, mask=kv_mask[:, None], other=0.0)

        within_left_window = (
            query_abs_pos[:, None] - kv_pos[None, :] < SLIDING_WINDOW
        )
        causal_window = (
            (kv_pos[None, :] <= query_abs_pos[:, None])
            & within_left_window
        )
        valid = query_mask[:, None] & kv_mask[None, :] & causal_window
        scores = tl.zeros((BLOCK_M, KV_INNER_TILE), dtype=tl.float32)
        scores += LOG2E * tl.dot(q, k)
        scores = tl.where(valid, scores, float("-inf"))

        tile_max = tl.max(scores, axis=1)
        next_m = tl.maximum(m_i, tile_max)
        finite_next = next_m > float("-inf")
        safe_next_m = tl.where(finite_next, next_m, 0.0)
        alpha = tl.where(
            m_i > float("-inf"), tl.exp2(m_i - safe_next_m), 0.0
        )
        p = tl.exp2(scores - safe_next_m[:, None])
        l_i = l_i * alpha + tl.sum(p, axis=1)
        acc = acc * alpha[:, None]
        acc += tl.dot(p.to(v.dtype), v)
        m_i = tl.where(finite_next, next_m, float("-inf"))

    token_i64 = workspace_token.to(tl.int64)
    head_i64 = query_head.to(tl.int64)
    region_i64 = region_slot.to(tl.int64)
    max_offset = (
        token_i64 * stride_pmt
        + head_i64 * stride_pmh
        + region_i64 * stride_pmr
    )
    sum_offset = (
        token_i64 * stride_pst
        + head_i64 * stride_psh
        + region_i64 * stride_psr
    )
    acc_offset = (
        token_i64[:, None] * stride_pat
        + head_i64[:, None] * stride_pah
        + region_i64 * stride_par
        + offs_d[None, :].to(tl.int64) * stride_pad
    )
    tl.store(PartialMax_ptr + max_offset, m_i, mask=query_mask)
    tl.store(PartialSum_ptr + sum_offset, l_i, mask=query_mask)
    tl.store(PartialAcc_ptr + acc_offset, acc, mask=query_mask[:, None])


@triton.jit(do_not_specialize=["Q_LEN", "NUM_REGION_SLOTS", "stride_lseh"])
def _gemma4_swa_row_reducer(
    PartialAcc_ptr,
    PartialMax_ptr,
    PartialSum_ptr,
    O_ptr,
    LSE_ptr,
    stride_pat,
    stride_pah,
    stride_par,
    stride_pad,
    stride_pmt,
    stride_pmh,
    stride_pmr,
    stride_pst,
    stride_psh,
    stride_psr,
    stride_ob,
    stride_oh,
    stride_oq,
    stride_od,
    stride_lseb,
    stride_lseh,
    stride_lseq,
    Q_LEN,
    NUM_REGION_SLOTS,
    N_Q_HEADS: tl.constexpr,
    HEAD_DIM: tl.constexpr,
    PAGED_KV: tl.constexpr,
):
    """Merge one flattened query row/head per CTA in canonical slot order."""

    LN2: tl.constexpr = 0.6931471805599453
    token_idx = tl.program_id(0)
    q_head_idx = tl.program_id(1)
    token_idx_i64 = token_idx.to(tl.int64)
    q_head_idx_i64 = q_head_idx.to(tl.int64)
    offs_d = tl.arange(0, HEAD_DIM)

    m_i = tl.full([], float("-inf"), dtype=tl.float32)
    l_i = tl.zeros([], dtype=tl.float32)
    acc = tl.zeros([HEAD_DIM], dtype=tl.float32)
    for region_slot in range(0, NUM_REGION_SLOTS):
        region_slot_i64 = region_slot.to(tl.int64)
        partial_max_offset = (
            token_idx_i64 * stride_pmt
            + q_head_idx_i64 * stride_pmh
            + region_slot_i64 * stride_pmr
        )
        partial_sum_offset = (
            token_idx_i64 * stride_pst
            + q_head_idx_i64 * stride_psh
            + region_slot_i64 * stride_psr
        )
        partial_acc_offset = (
            token_idx_i64 * stride_pat
            + q_head_idx_i64 * stride_pah
            + region_slot_i64 * stride_par
            + offs_d.to(tl.int64) * stride_pad
        )
        region_m = tl.load(PartialMax_ptr + partial_max_offset)
        region_l = tl.load(PartialSum_ptr + partial_sum_offset)
        region_acc = tl.load(PartialAcc_ptr + partial_acc_offset).to(
            tl.float32
        )

        next_m = tl.maximum(m_i, region_m)
        finite_next = next_m > float("-inf")
        safe_next_m = tl.where(finite_next, next_m, 0.0)
        alpha = tl.where(
            m_i > float("-inf"), tl.exp2(m_i - safe_next_m), 0.0
        )
        beta = tl.where(
            region_m > float("-inf"),
            tl.exp2(region_m - safe_next_m),
            0.0,
        )
        l_i = l_i * alpha + region_l * beta
        acc = acc * alpha + region_acc * beta
        m_i = tl.where(finite_next, next_m, float("-inf"))

    if PAGED_KV:
        output_offset = (
            token_idx_i64 * stride_oq
            + q_head_idx_i64 * stride_oh
            + offs_d.to(tl.int64) * stride_od
        )
        lse_offset = (
            token_idx_i64 * stride_lseq + q_head_idx_i64 * stride_lseh
        )
    else:
        b_idx_i64 = token_idx_i64 // Q_LEN
        query_pos_i64 = token_idx_i64 % Q_LEN
        output_offset = (
            b_idx_i64 * stride_ob
            + q_head_idx_i64 * stride_oh
            + query_pos_i64 * stride_oq
            + offs_d.to(tl.int64) * stride_od
        )
        lse_offset = (
            b_idx_i64 * stride_lseb
            + q_head_idx_i64 * stride_lseh
            + query_pos_i64 * stride_lseq
        )
    tl.store(O_ptr + output_offset, acc / l_i)
    tl.store(LSE_ptr + lse_offset, m_i * LN2 + tl.log(l_i))


def _can_use_paged_decode_tma(k: torch.Tensor, v: torch.Tensor) -> bool:
    return (
        k.data_ptr() % 16 == 0
        and v.data_ptr() % 16 == 0
        and all(s % 8 == 0 for s in k.stride()[:-1])
        and all(s % 8 == 0 for s in v.stride()[:-1])
    )


_DECODE_KV_SMEM_LAYOUT_CACHE = None


def _decode_kv_smem_layout():
    global _DECODE_KV_SMEM_LAYOUT_CACHE
    if _DECODE_KV_SMEM_LAYOUT_CACHE is None:
        _DECODE_KV_SMEM_LAYOUT_CACHE = gl.NVMMASharedLayout.get_default_for(
            [1, 1, _VLLM_BLOCK_SIZE, _HEAD_DIM], gl.bfloat16
        )
    return _DECODE_KV_SMEM_LAYOUT_CACHE


def _launch_dec_px_clean(
    grid: tuple[int, int],
    q: torch.Tensor,
    k_desc,
    v_desc,
    query_start_loc: torch.Tensor,
    seq_lens: torch.Tensor,
    block_table: torch.Tensor,
    workspace: Gemma4SwaWorkspace,
    output: torch.Tensor,
    lse: torch.Tensor,
    *,
    swap_grid: bool = False,
) -> None:
    _dec_px_clean[grid](
        q,
        k_desc,
        v_desc,
        query_start_loc,
        seq_lens,
        block_table,
        workspace.acc,
        workspace.max,
        workspace.sum,
        workspace.sem,
        output,
        lse,
        q.stride(0),
        q.stride(1),
        q.stride(2),
        *block_table.stride(),
        workspace.acc.stride(0),
        workspace.acc.stride(2),
        workspace.acc.stride(1),
        workspace.max.stride(0),
        workspace.max.stride(2),
        workspace.max.stride(1),
        workspace.sum.stride(0),
        workspace.sum.stride(2),
        workspace.sum.stride(1),
        output.stride(0),
        output.stride(1),
        output.stride(2),
        lse.stride(0),
        lse.stride(1),
        SWAP_GRID=swap_grid,
        num_warps=4,
        maxnreg=128,
    )


def _launch_gemma4_swa_paged_decode_fast(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    *,
    query_start_loc: torch.Tensor,
    seq_lens: torch.Tensor,
    block_table: torch.Tensor,
    num_requests: int,
    num_query_tokens: int,
    num_region_slots: int,
    max_seq_len: int,
    workspace: Gemma4SwaWorkspace,
    output: torch.Tensor,
    lse: torch.Tensor,
) -> None:
    del num_query_tokens, num_region_slots
    if (
        5 <= num_requests <= 8
        and max_seq_len > 2048
        and _can_use_cute_swa_decode(q, k, v, output, lse)
    ):
        fn = _get_cute_swa_decode_cluster_fn(
            q.device,
            cluster_size=4,
            ks=2,
            ps=3,
            sv=4,
            rw=80,
            rg=160,
            ev_k=False,
            ev_v=False,
        )
        if fn is not None:
            fn(
                q,
                k.permute(1, 3, 2, 0),
                v.permute(3, 1, 2, 0),
                output,
                lse,
                block_table,
                query_start_loc,
                seq_lens,
                num_requests,
            )
            return

    kv_smem_layout = _decode_kv_smem_layout()
    k_desc = GluonTensorDescriptor(
        k,
        shape=[int(k.shape[0]), _N_KV_HEADS, _VLLM_BLOCK_SIZE, _HEAD_DIM],
        strides=[k.stride(0), k.stride(2), k.stride(1), 1],
        block_shape=[1, 1, _VLLM_BLOCK_SIZE, _HEAD_DIM],
        layout=kv_smem_layout,
    )
    v_desc = GluonTensorDescriptor(
        v,
        shape=[int(v.shape[0]), _N_KV_HEADS, _VLLM_BLOCK_SIZE, _HEAD_DIM],
        strides=[v.stride(0), v.stride(2), v.stride(1), 1],
        block_shape=[1, 1, _VLLM_BLOCK_SIZE, _HEAD_DIM],
        layout=kv_smem_layout,
    )
    total_items = num_requests * _N_KV_HEADS
    has_split_sem = (
        workspace.sem is not None and workspace.sem.numel() >= total_items
    )
    has_dyn_sem = workspace.sem is not None and workspace.sem.numel() >= 2
    unit_last_stride = (
        q.stride(-1) == 1 and output.stride(-1) == 1 and lse.stride(-1) == 1
    )

    if num_requests <= 8 and has_split_sem:
        n_clean = 4 if max_seq_len <= 512 else (8 if max_seq_len <= 1024 else 9)
        swap_grid = max_seq_len <= 1024
        grid_px = (n_clean, total_items) if swap_grid else (total_items, n_clean)
        _launch_dec_px_clean(
            grid_px, q, k_desc, v_desc, query_start_loc, seq_lens, block_table,
            workspace, output, lse, swap_grid=swap_grid,
        )
        return

    if 9 <= num_requests <= 20 and _can_use_cute_swa_decode(q, k, v, output, lse):
        rw = 64 if max_seq_len <= 1024 else 96
        ev_v = max_seq_len <= 1024
        fn = _get_cute_swa_decode_fn(q.device, rw=rw, rg=192, ev_k=True, ev_v=ev_v)
        if fn is not None:
            fn(
                q,
                k.permute(1, 3, 2, 0),
                v.permute(3, 1, 2, 0),
                output,
                lse,
                block_table,
                query_start_loc,
                seq_lens,
                num_requests,
            )
            return

    if num_requests <= 20 and has_split_sem and max_seq_len <= 512:
        _launch_dec_px_clean(
            (total_items, 4), q, k_desc, v_desc, query_start_loc, seq_lens, block_table,
            workspace, output, lse,
        )
        return

    if 20 < num_requests <= 40:
        _dec_ws1_clean[(total_items,)](
            q,
            k_desc,
            v_desc,
            query_start_loc,
            seq_lens,
            block_table,
            output,
            lse,
            q.stride(0),
            q.stride(1),
            q.stride(2),
            *block_table.stride(),
            output.stride(0),
            output.stride(1),
            output.stride(2),
            lse.stride(0),
            lse.stride(1),
            STAGES=2,
            WORKER_REGS=32,
            num_warps=4,
            maxnreg=128,
        )
        return

    if 72 <= num_requests <= 160 and _can_use_cute_swa_decode(q, k, v, output, lse):
        sms = max(1, sm_count(q.device))
        if num_requests <= 108:
            fn = _get_cute_swa_persist_fn(
                q.device, ks=2, ps=3, sv=4, rw=64, rg=160, ev_k=True, ev_v=True, grid_ctas=2 * sms
            )
        else:
            fn = _get_cute_swa_persist_fn(
                q.device, ks=2, ps=4, sv=8, rw=96, rg=192, ev_k=True, ev_v=True, grid_ctas=sms
            )
        if fn is not None:
            fn(
                q,
                k.permute(1, 3, 2, 0),
                v.permute(3, 1, 2, 0),
                output,
                lse,
                block_table,
                query_start_loc,
                seq_lens,
                num_requests,
            )
            return

    if num_requests <= 160 or not unit_last_stride:
        mr = 128
        if num_requests <= 64:
            grid_sz = total_items
        elif num_requests <= 104:
            grid_sz = min(384, total_items)
        else:
            grid_sz = min(512, total_items)
        _dec_large_exact[(grid_sz,)](
            q,
            k_desc,
            v_desc,
            query_start_loc,
            seq_lens,
            block_table,
            output,
            lse,
            q.stride(0),
            q.stride(1),
            q.stride(2),
            *block_table.stride(),
            output.stride(0),
            output.stride(1),
            output.stride(2),
            lse.stride(0),
            lse.stride(1),
            total_items,
            num_warps=4,
            maxnreg=mr,
        )
        return

    if max_seq_len <= 512 and has_dyn_sem:
        grid_sz = 1024
        _dec_large_dyn[(grid_sz,)](
            q,
            k_desc,
            v_desc,
            query_start_loc,
            seq_lens,
            block_table,
            output,
            lse,
            workspace.sem[0:1],
            workspace.sem[1:2],
            total_items,
            q.stride(0),
            q.stride(1),
            *block_table.stride(),
            output.stride(0),
            output.stride(1),
            lse.stride(0),
            STATIC_PERSIST=False,
            GRID_SZ=grid_sz,
            PEEL_INNER=1,
            num_warps=4,
            maxnreg=128,
        )
        return

    grid_sz = 512
    _dec_large_dyn[(grid_sz,)](
        q,
        k_desc,
        v_desc,
        query_start_loc,
        seq_lens,
        block_table,
        output,
        lse,
        seq_lens,
        seq_lens,
        total_items,
        q.stride(0),
        q.stride(1),
        *block_table.stride(),
        output.stride(0),
        output.stride(1),
        lse.stride(0),
        STATIC_PERSIST=True,
        GRID_SZ=grid_sz,
        PEEL_INNER=1,
        num_warps=4,
        maxnreg=128,
    )


@gluon.jit
def _fold_step(pm0, pl0, pa0, pm1, pl1, pa1):
    m = gl.maximum(pm0, pm1)
    fin = m > float("-inf")
    safe_m = gl.where(fin, m, 0.0)
    a = gl.where(pm0 > float("-inf"), gl.exp2(pm0 - safe_m), 0.0)
    b = gl.where(pm1 > float("-inf"), gl.exp2(pm1 - safe_m), 0.0)
    return gl.where(fin, m, float("-inf")), pl0 * a + pl1 * b, pa0 * a[:, None] + pa1 * b[:, None]


@gluon.jit
def _load_tile_pages(Table_ptr, batch_i64, stride_tb, stride_tn, kv_start, seq_len):
    page0 = gl.load(
        Table_ptr + batch_i64 * stride_tb + (kv_start >> 4).to(gl.int64) * stride_tn
    )
    kv_start1 = kv_start + 16
    has_p1 = kv_start1 < seq_len
    page1 = gl.load(
        Table_ptr + batch_i64 * stride_tb + (kv_start1 >> 4).to(gl.int64) * stride_tn,
        mask=has_p1,
        other=page0,
    )
    return page0, page1, has_p1


@gluon.jit
def _tma_load_tile(desc, smem, bar, kv_head, p0, p1, has_p1):
    bw.mbarrier.expect(bar, 16384, pred=has_p1)
    bw.mbarrier.expect(bar, 8192, pred=~has_p1)
    bw.tma.async_copy_global_to_shared(
        desc, [p0, kv_head, 0, 0], bar, smem.slice(0, 16, dim=2)
    )
    bw.tma.async_copy_global_to_shared(
        desc, [p1, kv_head, 0, 0], bar, smem.slice(16, 16, dim=2), pred=has_p1
    )


@gluon.jit
def _load_tile_pages_full(Table_ptr, batch_i64, stride_tb, stride_tn, kv_start):
    p0 = gl.load(
        Table_ptr + batch_i64 * stride_tb + (kv_start >> 4).to(gl.int64) * stride_tn
    )
    p1 = gl.load(
        Table_ptr
        + batch_i64 * stride_tb
        + ((kv_start + 16) >> 4).to(gl.int64) * stride_tn
    )
    return p0, p1


@gluon.jit
def _tma_load_tile_full(desc, smem, bar, kv_head, p0, p1):
    bw.mbarrier.expect(bar, 16384)
    bw.tma.async_copy_global_to_shared(
        desc, [p0, kv_head, 0, 0], bar, smem.slice(0, 16, dim=2)
    )
    bw.tma.async_copy_global_to_shared(
        desc, [p1, kv_head, 0, 0], bar, smem.slice(16, 16, dim=2)
    )


@gluon.jit
def _load_q_to_smem(Q_ptr, q_smem, token_i64, kv_head_i64, row, dims, stride_qq, stride_qh, stride_qd):
    q_smem.store(
        gl.load(
            Q_ptr
            + token_i64 * stride_qq
            + (kv_head_i64 * 2 + (row & 1))[:, None] * stride_qh
            + dims.to(gl.int64)[None, :] * stride_qd,
            mask=(row < 2)[:, None],
            other=0.0,
        )
    )
    gl.barrier()


@gluon.jit
def _store_o_lse_masked(
    O_ptr, LSE_ptr, token_i64, qh_mma, dims_mma,
    stride_oq, stride_oh, stride_od, stride_lq, stride_lh,
    acc, l, m, qmask_mma,
):
    gl.store(
        O_ptr + token_i64 * stride_oq + qh_mma[:, None] * stride_oh + dims_mma.to(gl.int64)[None, :] * stride_od,
        (acc / l[:, None]).to(gl.bfloat16),
        mask=qmask_mma[:, None],
    )
    scaled_m = gl.inline_asm_elementwise(
        "mul.rn.f32 $0, $1, 0f3F317218;",
        constraints="=f,f",
        args=[m],
        dtype=gl.float32,
        is_pure=True,
        pack=1,
    )
    gl.store(
        LSE_ptr + token_i64 * stride_lq + qh_mma * stride_lh,
        scaled_m + gl.log(l),
        mask=qmask_mma,
    )


@gluon.jit
def _softmax_tile_step(scores, region_m, region_l, region_acc):
    tile_max = gl.max(scores, axis=1)
    next_m = gl.maximum(region_m, tile_max)
    fin = next_m > float("-inf")
    sm = gl.where(fin, next_m, 0.0)
    alpha = gl.where(region_m > float("-inf"), gl.exp2(region_m - sm), 0.0)
    p = gl.exp2(scores - sm[:, None])
    region_l = region_l * alpha + gl.sum(p, axis=1)
    region_acc = region_acc * alpha[:, None]
    return gl.where(fin, next_m, float("-inf")), region_l, region_acc, p


@gluon.jit
def _qk_scores_mul_rn(q_smem, k_mat, q_dot_layout: gl.constexpr, mma_layout: gl.constexpr):
    return gl.inline_asm_elementwise(
        "mul.rn.f32 $0, $1, 0f3FB8AA3B;",
        constraints="=f,f",
        args=[
            bw.mma_v2(
                q_smem.load(q_dot_layout),
                k_mat,
                gl.zeros((16, 32), gl.float32, layout=mma_layout),
            )
        ],
        dtype=gl.float32,
        is_pure=True,
        pack=1,
    )


@gluon.jit
def _load_partial_slot_masked(
    PackAcc_ptr, PackM_ptr, PackL_ptr,
    base_a, base_m, base_l, slot: gl.constexpr,
    stride_par, stride_pah, stride_pmr, stride_pmh, stride_plr, stride_plh,
    w_r64, w_dim, m_ok, cond,
):
    pm = gl.load(
        PackM_ptr + base_m + slot * stride_pmr + w_r64 * stride_pmh,
        mask=m_ok & cond,
        other=float("-inf"),
        cache_modifier=".cg",
    )
    pl = gl.load(
        PackL_ptr + base_l + slot * stride_plr + w_r64 * stride_plh,
        mask=m_ok & cond,
        other=0.0,
        cache_modifier=".cg",
    )
    pa = gl.load(
        PackAcc_ptr + base_a + slot * stride_par + w_r64[:, None] * stride_pah + w_dim[None, :],
        mask=(m_ok[:, None]) & cond,
        other=0.0,
        cache_modifier=".cg",
    )
    return pm, pl, pa


@gluon.jit
def _merge_9slots_unr(
    PackAcc_ptr,
    PackM_ptr,
    PackL_ptr,
    base_a,
    base_m,
    base_l,
    n_slots,
    stride_par,
    stride_pah,
    stride_pmr,
    stride_pmh,
    stride_plr,
    stride_plh,
    w_r64,
    w_dim,
):
    m_ok = w_r64 >= 0
    pm0 = gl.load(PackM_ptr + base_m + w_r64 * stride_pmh, cache_modifier=".cg")
    pl0 = gl.load(PackL_ptr + base_l + w_r64 * stride_plh, cache_modifier=".cg")
    pa0 = gl.load(
        PackAcc_ptr + base_a + w_r64[:, None] * stride_pah + w_dim[None, :],
        cache_modifier=".cg",
    )
    pm1, pl1, pa1 = _load_partial_slot_masked(
        PackAcc_ptr, PackM_ptr, PackL_ptr, base_a, base_m, base_l, 1,
        stride_par, stride_pah, stride_pmr, stride_pmh, stride_plr, stride_plh,
        w_r64, w_dim, m_ok, n_slots > 1,
    )
    pm2, pl2, pa2 = _load_partial_slot_masked(
        PackAcc_ptr, PackM_ptr, PackL_ptr, base_a, base_m, base_l, 2,
        stride_par, stride_pah, stride_pmr, stride_pmh, stride_plr, stride_plh,
        w_r64, w_dim, m_ok, n_slots > 2,
    )
    pm3, pl3, pa3 = _load_partial_slot_masked(
        PackAcc_ptr, PackM_ptr, PackL_ptr, base_a, base_m, base_l, 3,
        stride_par, stride_pah, stride_pmr, stride_pmh, stride_plr, stride_plh,
        w_r64, w_dim, m_ok, n_slots > 3,
    )

    m, l, acc = _fold_step(pm0, pl0, pa0, pm1, pl1, pa1)
    m, l, acc = _fold_step(m, l, acc, pm2, pl2, pa2)
    m, l, acc = _fold_step(m, l, acc, pm3, pl3, pa3)

    if n_slots > 4:
        pm4, pl4, pa4 = _load_partial_slot_masked(
            PackAcc_ptr, PackM_ptr, PackL_ptr, base_a, base_m, base_l, 4,
            stride_par, stride_pah, stride_pmr, stride_pmh, stride_plr, stride_plh,
            w_r64, w_dim, m_ok, n_slots > 4,
        )
        pm5, pl5, pa5 = _load_partial_slot_masked(
            PackAcc_ptr, PackM_ptr, PackL_ptr, base_a, base_m, base_l, 5,
            stride_par, stride_pah, stride_pmr, stride_pmh, stride_plr, stride_plh,
            w_r64, w_dim, m_ok, n_slots > 5,
        )
        pm6, pl6, pa6 = _load_partial_slot_masked(
            PackAcc_ptr, PackM_ptr, PackL_ptr, base_a, base_m, base_l, 6,
            stride_par, stride_pah, stride_pmr, stride_pmh, stride_plr, stride_plh,
            w_r64, w_dim, m_ok, n_slots > 6,
        )
        pm7, pl7, pa7 = _load_partial_slot_masked(
            PackAcc_ptr, PackM_ptr, PackL_ptr, base_a, base_m, base_l, 7,
            stride_par, stride_pah, stride_pmr, stride_pmh, stride_plr, stride_plh,
            w_r64, w_dim, m_ok, n_slots > 7,
        )

        m, l, acc = _fold_step(m, l, acc, pm4, pl4, pa4)
        m, l, acc = _fold_step(m, l, acc, pm5, pl5, pa5)
        m, l, acc = _fold_step(m, l, acc, pm6, pl6, pa6)
        m, l, acc = _fold_step(m, l, acc, pm7, pl7, pa7)
        if n_slots > 8:
            pm8 = gl.load(
                PackM_ptr + base_m + 8 * stride_pmr + w_r64 * stride_pmh,
                cache_modifier=".cg",
            )
            pl8 = gl.load(
                PackL_ptr + base_l + 8 * stride_plr + w_r64 * stride_plh,
                cache_modifier=".cg",
            )
            pa8 = gl.load(
                PackAcc_ptr
                + base_a
                + 8 * stride_par
                + w_r64[:, None] * stride_pah
                + w_dim[None, :],
                cache_modifier=".cg",
            )
            m, l, acc = _fold_step(m, l, acc, pm8, pl8, pa8)

    return m, l, acc


@gluon.jit
def _dec_px_clean(
    Q_ptr,
    k_desc,
    v_desc,
    QStart_ptr,
    SeqLens_ptr,
    Table_ptr,
    PackAcc_ptr,
    PackM_ptr,
    PackL_ptr,
    Sem_ptr,
    O_ptr,
    LSE_ptr,
    stride_qq,
    stride_qh,
    stride_qd,
    stride_tb,
    stride_tn,
    stride_pab,
    stride_par,
    stride_pah,
    stride_pmb,
    stride_pmr,
    stride_pmh,
    stride_plb,
    stride_plr,
    stride_plh,
    stride_oq,
    stride_oh,
    stride_od,
    stride_lq,
    stride_lh,
    SWAP_GRID: gl.constexpr = False,
):
    """Low-batch (B<=8) 1-region-per-split TMA decode with unrolled R128 merge."""
    if SWAP_GRID:
        sp = gl.program_id(0)
        bkv = gl.program_id(1)
    else:
        bkv = gl.program_id(0)
        sp = gl.program_id(1)
    batch = bkv >> 3
    kv_head = bkv & 7
    batch_i64 = batch.to(gl.int64)
    kv_head_i64 = kv_head.to(gl.int64)
    bkv_i64 = bkv.to(gl.int64)

    q_start = gl.load(QStart_ptr + batch_i64)
    q_end = gl.load(QStart_ptr + batch_i64 + 1)
    seq_len = gl.load(SeqLens_ptr + batch_i64)
    if (q_end - q_start <= 0) | (seq_len <= 0):
        return
    token_i64 = q_start.to(gl.int64)
    query_abs = seq_len - 1
    first_visible = gl.maximum(0, query_abs - 1024 + 1)
    region_base = first_visible // 128
    last_region = query_abs // 128
    num_regions = last_region - region_base + 1
    if sp >= num_regions:
        return

    r_abs0 = region_base + sp
    first_tile = gl.maximum(first_visible, r_abs0 * 128) // 32
    last_tile = gl.minimum(query_abs, r_abs0 * 128 + 127) // 32
    num_tiles = last_tile - first_tile + 1

    mma_layout: gl.constexpr = gl.NVMMADistributedLayout(
        version=[2, 0], warps_per_cta=[1, 4], instr_shape=[16, 8]
    )
    q_dot_layout: gl.constexpr = gl.DotOperandLayout(
        operand_index=0, parent=mma_layout, k_width=2
    )
    kv_dot_layout: gl.constexpr = gl.DotOperandLayout(
        operand_index=1, parent=mma_layout, k_width=2
    )
    q_blk_layout: gl.constexpr = gl.BlockedLayout(
        size_per_thread=[1, 8],
        threads_per_warp=[4, 8],
        warps_per_cta=[4, 1],
        order=[1, 0],
    )
    row_layout: gl.constexpr = gl.SliceLayout(1, mma_layout)
    col_layout: gl.constexpr = gl.SliceLayout(0, mma_layout)
    kv_lay: gl.constexpr = gl.NVMMASharedLayout.get_default_for(
        [1, 1, 16, 256], gl.bfloat16
    )

    k_smem = gl.allocate_shared_memory(gl.bfloat16, [1, 1, 32, 256], kv_lay)
    v_smem = gl.allocate_shared_memory(gl.bfloat16, [1, 1, 32, 256], kv_lay)
    q_smem = gl.allocate_shared_memory(
        gl.bfloat16,
        [16, 256],
        gl.NVMMASharedLayout.get_default_for([16, 256], gl.bfloat16),
    )
    k_bar = bw.mbarrier.allocate_mbarrier()
    v_bar = bw.mbarrier.allocate_mbarrier()
    bw.mbarrier.init(k_bar, count=1)
    bw.mbarrier.init(v_bar, count=1)
    gl.barrier()

    ts0 = first_tile * 32
    p0, p1, hp1 = _load_tile_pages(
        Table_ptr, batch_i64, stride_tb, stride_tn, ts0, seq_len
    )
    _tma_load_tile(k_desc, k_smem, k_bar, kv_head, p0, p1, hp1)
    _tma_load_tile(v_desc, v_smem, v_bar, kv_head, p0, p1, hp1)

    row = gl.arange(0, 16, layout=gl.SliceLayout(1, q_blk_layout))
    dims = gl.arange(0, 256, layout=gl.SliceLayout(0, q_blk_layout))
    _load_q_to_smem(Q_ptr, q_smem, token_i64, kv_head_i64, row, dims, stride_qq, stride_qh, stride_qd)

    row_mma = gl.arange(0, 16, layout=row_layout)
    dims_mma = gl.arange(0, 256, layout=col_layout)
    qmask_mma = row_mma < 2
    row_mma_i64 = (row_mma & 1).to(gl.int64)
    key_col = gl.arange(0, 32, layout=col_layout)
    v_row_mask = gl.arange(0, 32, layout=gl.SliceLayout(1, kv_dot_layout))

    phase = 0
    region_m = gl.full((16,), float("-inf"), gl.float32, layout=row_layout)
    region_l = gl.zeros((16,), gl.float32, layout=row_layout)
    region_acc = gl.zeros((16, 256), gl.float32, layout=mma_layout)

    if num_tiles == 4:
        kp0, kp1 = _load_tile_pages_full(
            Table_ptr, batch_i64, stride_tb, stride_tn, (first_tile + 1) * 32
        )
        bw.mbarrier.wait(k_bar, 0)
        k_mat = k_smem.reshape([32, 256]).permute((1, 0)).load(kv_dot_layout)
        gl.barrier()
        _tma_load_tile_full(k_desc, k_smem, k_bar, kv_head, kp0, kp1)
        scores = _qk_scores_mul_rn(q_smem, k_mat, q_dot_layout, mma_layout)
        kv_pos0 = ts0 + key_col
        valid0 = (kv_pos0[None, :] <= query_abs) & (
            (query_abs - kv_pos0[None, :]) < 1024
        )
        scores = gl.where(valid0, scores, float("-inf"))
        tile_max = gl.max(scores, axis=1)
        fin = tile_max > float("-inf")
        sm = gl.where(fin, tile_max, 0.0)
        p = gl.exp2(scores - sm[:, None])
        region_l = gl.sum(p, axis=1)
        region_m = gl.where(fin, tile_max, float("-inf"))
        bw.mbarrier.wait(v_bar, 0)
        v_mat = v_smem.reshape([32, 256]).load(kv_dot_layout)
        gl.barrier()
        _tma_load_tile_full(v_desc, v_smem, v_bar, kv_head, kp0, kp1)
        region_acc = bw.mma_v2(
            gl.convert_layout(p.to(gl.bfloat16), q_dot_layout), v_mat, region_acc
        )

        np0, np1 = _load_tile_pages_full(
            Table_ptr, batch_i64, stride_tb, stride_tn, (first_tile + 2) * 32
        )
        bw.mbarrier.wait(k_bar, 1)
        k_mat = k_smem.reshape([32, 256]).permute((1, 0)).load(kv_dot_layout)
        gl.barrier()
        _tma_load_tile_full(k_desc, k_smem, k_bar, kv_head, np0, np1)
        scores = _qk_scores_mul_rn(q_smem, k_mat, q_dot_layout, mma_layout)
        tile_max = gl.max(scores, axis=1)
        next_m = gl.maximum(region_m, tile_max)
        alpha = gl.where(region_m > float("-inf"), gl.exp2(region_m - next_m), 0.0)
        p = gl.exp2(scores - next_m[:, None])
        region_l = region_l * alpha + gl.sum(p, axis=1)
        region_acc = region_acc * alpha[:, None]
        bw.mbarrier.wait(v_bar, 1)
        v_mat = v_smem.reshape([32, 256]).load(kv_dot_layout)
        gl.barrier()
        _tma_load_tile_full(v_desc, v_smem, v_bar, kv_head, np0, np1)
        region_acc = bw.mma_v2(
            gl.convert_layout(p.to(gl.bfloat16), q_dot_layout), v_mat, region_acc
        )
        region_m = next_m

        lp0, lp1, lhp1 = _load_tile_pages(
            Table_ptr, batch_i64, stride_tb, stride_tn, last_tile * 32, seq_len
        )
        bw.mbarrier.wait(k_bar, 0)
        k_mat = k_smem.reshape([32, 256]).permute((1, 0)).load(kv_dot_layout)
        gl.barrier()
        _tma_load_tile(k_desc, k_smem, k_bar, kv_head, lp0, lp1, lhp1)
        scores = _qk_scores_mul_rn(q_smem, k_mat, q_dot_layout, mma_layout)
        tile_max = gl.max(scores, axis=1)
        next_m = gl.maximum(region_m, tile_max)
        alpha = gl.where(region_m > float("-inf"), gl.exp2(region_m - next_m), 0.0)
        p = gl.exp2(scores - next_m[:, None])
        region_l = region_l * alpha + gl.sum(p, axis=1)
        region_acc = region_acc * alpha[:, None]
        bw.mbarrier.wait(v_bar, 0)
        v_mat = v_smem.reshape([32, 256]).load(kv_dot_layout)
        gl.barrier()
        _tma_load_tile(v_desc, v_smem, v_bar, kv_head, lp0, lp1, lhp1)
        region_acc = bw.mma_v2(
            gl.convert_layout(p.to(gl.bfloat16), q_dot_layout), v_mat, region_acc
        )
        region_m = next_m
        phase = 1
    elif num_tiles > 1:
        kp0, kp1, khp1 = _load_tile_pages(
            Table_ptr, batch_i64, stride_tb, stride_tn, (first_tile + 1) * 32, seq_len
        )
        bw.mbarrier.wait(k_bar, 0)
        k_mat = k_smem.reshape([32, 256]).permute((1, 0)).load(kv_dot_layout)
        gl.barrier()
        _tma_load_tile(k_desc, k_smem, k_bar, kv_head, kp0, kp1, khp1)

        scores = _qk_scores_mul_rn(q_smem, k_mat, q_dot_layout, mma_layout)
        kv_pos0 = ts0 + key_col
        valid0 = (kv_pos0[None, :] <= query_abs) & (
            (query_abs - kv_pos0[None, :]) < 1024
        )
        scores = gl.where(valid0, scores, float("-inf"))
        tile_max = gl.max(scores, axis=1)
        next_m = gl.maximum(region_m, tile_max)
        fin = next_m > float("-inf")
        sm = gl.where(fin, next_m, 0.0)
        p = gl.exp2(scores - sm[:, None])
        region_l = gl.sum(p, axis=1)
        region_m = gl.where(fin, next_m, float("-inf"))

        bw.mbarrier.wait(v_bar, 0)
        v_mat = v_smem.reshape([32, 256]).load(kv_dot_layout)
        gl.barrier()
        _tma_load_tile(v_desc, v_smem, v_bar, kv_head, kp0, kp1, khp1)
        region_acc = bw.mma_v2(
            gl.convert_layout(p.to(gl.bfloat16), q_dot_layout), v_mat, region_acc
        )
        phase = 1

        for idx in range(1, num_tiles - 1):
            tile_idx = first_tile + idx
            np0, np1, nhp1 = _load_tile_pages(
                Table_ptr,
                batch_i64,
                stride_tb,
                stride_tn,
                (tile_idx + 1) * 32,
                seq_len,
            )
            bw.mbarrier.wait(k_bar, phase)
            k_mat = k_smem.reshape([32, 256]).permute((1, 0)).load(kv_dot_layout)
            gl.barrier()
            _tma_load_tile(k_desc, k_smem, k_bar, kv_head, np0, np1, nhp1)

            scores = _qk_scores_mul_rn(q_smem, k_mat, q_dot_layout, mma_layout)
            region_m, region_l, region_acc, p = _softmax_tile_step(
                scores, region_m, region_l, region_acc
            )

            bw.mbarrier.wait(v_bar, phase)
            v_mat = v_smem.reshape([32, 256]).load(kv_dot_layout)
            gl.barrier()
            _tma_load_tile(v_desc, v_smem, v_bar, kv_head, np0, np1, nhp1)
            phase = phase ^ 1
            region_acc = bw.mma_v2(
                gl.convert_layout(p.to(gl.bfloat16), q_dot_layout), v_mat, region_acc
            )

    bw.mbarrier.wait(k_bar, phase)
    k_mat = k_smem.reshape([32, 256]).permute((1, 0)).load(kv_dot_layout)
    scores = _qk_scores_mul_rn(q_smem, k_mat, q_dot_layout, mma_layout)
    kv_posl = last_tile * 32 + key_col
    validl = (kv_posl[None, :] <= query_abs) & (
        (query_abs - kv_posl[None, :]) < 1024
    )
    scores = gl.where(validl, scores, float("-inf"))
    region_m, region_l, region_acc, p = _softmax_tile_step(
        scores, region_m, region_l, region_acc
    )
    bw.mbarrier.wait(v_bar, phase)
    v_mat = v_smem.reshape([32, 256]).load(kv_dot_layout)
    if last_tile * 32 + 32 > seq_len:
        v_mat = gl.where((last_tile * 32 + v_row_mask)[:, None] < seq_len, v_mat, 0.0)
    region_acc = bw.mma_v2(
        gl.convert_layout(p.to(gl.bfloat16), q_dot_layout), v_mat, region_acc
    )

    q_abs_mma = kv_head_i64 * 2 + row_mma_i64
    if num_regions == 1:
        _store_o_lse_masked(
            O_ptr, LSE_ptr, token_i64, q_abs_mma, dims_mma,
            stride_oq, stride_oh, stride_od, stride_lq, stride_lh,
            region_acc, region_l, region_m, qmask_mma,
        )
        return

    cs64 = sp.to(gl.int64)
    gl.store(
        PackAcc_ptr
        + token_i64 * stride_pab
        + q_abs_mma[:, None] * stride_pah
        + cs64 * stride_par
        + dims_mma[None, :],
        region_acc,
        mask=qmask_mma[:, None],
    )
    gl.store(
        PackM_ptr
        + token_i64 * stride_pmb
        + q_abs_mma * stride_pmh
        + cs64 * stride_pmr,
        region_m,
        mask=qmask_mma,
    )
    gl.store(
        PackL_ptr
        + token_i64 * stride_plb
        + q_abs_mma * stride_plh
        + cs64 * stride_plr,
        region_l,
        mask=qmask_mma,
    )

    gl.barrier()
    sem_addr = Sem_ptr + bkv_i64
    old = gl.atomic_add(sem_addr, 1, sem="acq_rel")
    if old != num_regions - 1:
        return
    gl.store(sem_addr, 0)

    m_layout: gl.constexpr = gl.BlockedLayout(
        size_per_thread=[1, 4],
        threads_per_warp=[1, 32],
        warps_per_cta=[2, 2],
        order=[1, 0],
    )
    w_row = gl.arange(0, 2, layout=gl.SliceLayout(1, m_layout))
    w_dim = gl.arange(0, 256, layout=gl.SliceLayout(0, m_layout))
    w_r64 = w_row.to(gl.int64)
    w_head = kv_head_i64 * 2 + w_r64
    base_a = token_i64 * stride_pab + (kv_head_i64 * 2) * stride_pah
    base_m = token_i64 * stride_pmb + (kv_head_i64 * 2) * stride_pmh
    base_l = token_i64 * stride_plb + (kv_head_i64 * 2) * stride_plh
    m, l, acc = _merge_9slots_unr(
        PackAcc_ptr,
        PackM_ptr,
        PackL_ptr,
        base_a,
        base_m,
        base_l,
        num_regions,
        stride_par,
        stride_pah,
        stride_pmr,
        stride_pmh,
        stride_plr,
        stride_plh,
        w_r64,
        w_dim,
    )
    gl.store(
        O_ptr
        + token_i64 * stride_oq
        + w_head[:, None] * stride_oh
        + w_dim.to(gl.int64)[None, :] * stride_od,
        (acc / l[:, None]).to(gl.bfloat16),
    )
    scaled_m = gl.inline_asm_elementwise(
        "mul.rn.f32 $0, $1, 0f3F317218;",
        constraints="=f,f",
        args=[m],
        dtype=gl.float32,
        is_pure=True,
        pack=1,
    )
    gl.store(
        LSE_ptr + token_i64 * stride_lq + w_head * stride_lh,
        scaled_m + gl.log(l),
    )


@gluon.jit
def _ws1_comp_clean(
    Q_ptr,
    QStart_ptr,
    SeqLens_ptr,
    O_ptr,
    LSE_ptr,
    q_smem,
    k_smem,
    v_smem,
    k_bars,
    v_bars,
    k_free,
    v_free,
    stride_qq,
    stride_qh,
    stride_qd,
    stride_oq,
    stride_oh,
    stride_od,
    stride_lq,
    stride_lh,
    STAGES: gl.constexpr,
):
    bkv = gl.program_id(0)
    batch = bkv >> 3
    kv_head = bkv & 7
    batch_i64 = batch.to(gl.int64)
    kv_head_i64 = kv_head.to(gl.int64)

    q_start = gl.load(QStart_ptr + batch_i64)
    q_end = gl.load(QStart_ptr + batch_i64 + 1)
    seq_len = gl.load(SeqLens_ptr + batch_i64)
    if (q_end - q_start <= 0) | (seq_len <= 0):
        return

    query_abs = seq_len - 1
    first_visible = gl.maximum(0, query_abs - 1024 + 1)
    first_tile = first_visible // 32
    last_tile = query_abs // 32
    num_tiles = last_tile - first_tile + 1

    mma_layout: gl.constexpr = gl.NVMMADistributedLayout(
        version=[2, 0], warps_per_cta=[1, 4], instr_shape=[16, 8]
    )
    q_dot_layout: gl.constexpr = gl.DotOperandLayout(
        operand_index=0, parent=mma_layout, k_width=2
    )
    kv_dot_layout: gl.constexpr = gl.DotOperandLayout(
        operand_index=1, parent=mma_layout, k_width=2
    )
    q_blk_layout: gl.constexpr = gl.BlockedLayout(
        size_per_thread=[1, 8],
        threads_per_warp=[4, 8],
        warps_per_cta=[4, 1],
        order=[1, 0],
    )
    row_layout: gl.constexpr = gl.SliceLayout(1, mma_layout)
    col_layout: gl.constexpr = gl.SliceLayout(0, mma_layout)
    LOG2E: gl.constexpr = 1.4426950408889634

    token_i64 = q_start.to(gl.int64)
    row = gl.arange(0, 16, layout=gl.SliceLayout(1, q_blk_layout))
    dims = gl.arange(0, 256, layout=gl.SliceLayout(0, q_blk_layout))
    _load_q_to_smem(Q_ptr, q_smem, token_i64, kv_head_i64, row, dims, stride_qq, stride_qh, stride_qd)
    q_dot = q_smem.load(q_dot_layout)

    row_mma = gl.arange(0, 16, layout=row_layout)
    dims_mma = gl.arange(0, 256, layout=col_layout)
    qmask_mma = row_mma < 2
    q_row_mask = qmask_mma[:, None]
    qh_mma = kv_head_i64 * 2 + (row_mma & 1).to(gl.int64)
    key_col = gl.arange(0, 32, layout=col_layout)
    v_row_mask = gl.arange(0, 32, layout=gl.SliceLayout(1, kv_dot_layout))

    merged_m = gl.full((16,), float("-inf"), gl.float32, layout=row_layout)
    merged_l = gl.zeros((16,), gl.float32, layout=row_layout)
    merged_acc = gl.zeros((16, 256), gl.float32, layout=mma_layout)
    region_m = gl.full((16,), float("-inf"), gl.float32, layout=row_layout)
    region_l = gl.zeros((16,), gl.float32, layout=row_layout)
    region_acc = gl.zeros((16, 256), gl.float32, layout=mma_layout)

    for idx in range(0, num_tiles - 1):
        tile_idx = first_tile + idx
        s = (
            (idx & (STAGES - 1))
            if ((STAGES & (STAGES - 1)) == 0)
            else (idx % STAGES)
        )
        ph = (idx // STAGES) & 1

        bw.mbarrier.wait(k_bars.index(s), ph)
        k_mat = k_smem.index(s).reshape([32, 256]).permute((1, 0)).load(kv_dot_layout)
        gl.barrier()
        bw.mbarrier.arrive(k_free.index(s), count=1)

        scores = LOG2E * bw.mma_v2(
            q_dot, k_mat, gl.zeros((16, 32), gl.float32, layout=mma_layout)
        )
        if idx > 0:
            scores = gl.where(q_row_mask, scores, float("-inf"))
        else:
            kv_pos = tile_idx * 32 + key_col
            valid = (
                q_row_mask
                & (kv_pos[None, :] <= query_abs)
                & ((query_abs - kv_pos[None, :]) < 1024)
            )
            scores = gl.where(valid, scores, float("-inf"))

        region_m, region_l, region_acc, p = _softmax_tile_step(
            scores, region_m, region_l, region_acc
        )

        bw.mbarrier.wait(v_bars.index(s), ph)
        v_mat = v_smem.index(s).reshape([32, 256]).load(kv_dot_layout)
        gl.barrier()
        bw.mbarrier.arrive(v_free.index(s), count=1)
        region_acc = bw.mma_v2(
            gl.convert_layout(p.to(gl.bfloat16), q_dot_layout), v_mat, region_acc
        )

        if (tile_idx & 3) == 3:
            merged_m, merged_l, merged_acc = _fold_step(
                merged_m, merged_l, merged_acc, region_m, region_l, region_acc
            )
            region_m = gl.full((16,), float("-inf"), gl.float32, layout=row_layout)
            region_l = gl.zeros((16,), gl.float32, layout=row_layout)
            region_acc = gl.zeros((16, 256), gl.float32, layout=mma_layout)

    last_idx = num_tiles - 1
    sl_ = (
        (last_idx & (STAGES - 1))
        if ((STAGES & (STAGES - 1)) == 0)
        else (last_idx % STAGES)
    )
    phl = (last_idx // STAGES) & 1
    bw.mbarrier.wait(k_bars.index(sl_), phl)
    k_mat = k_smem.index(sl_).reshape([32, 256]).permute((1, 0)).load(kv_dot_layout)
    scores = LOG2E * bw.mma_v2(
        q_dot, k_mat, gl.zeros((16, 32), gl.float32, layout=mma_layout)
    )
    kv_posl = last_tile * 32 + key_col
    validl = (
        q_row_mask
        & (kv_posl[None, :] <= query_abs)
        & ((query_abs - kv_posl[None, :]) < 1024)
    )
    scores = gl.where(validl, scores, float("-inf"))
    region_m, region_l, region_acc, p = _softmax_tile_step(
        scores, region_m, region_l, region_acc
    )
    bw.mbarrier.wait(v_bars.index(sl_), phl)
    v_mat = v_smem.index(sl_).reshape([32, 256]).load(kv_dot_layout)
    if last_tile * 32 + 32 > seq_len:
        v_mat = gl.where((last_tile * 32 + v_row_mask)[:, None] < seq_len, v_mat, 0.0)
    region_acc = bw.mma_v2(
        gl.convert_layout(p.to(gl.bfloat16), q_dot_layout), v_mat, region_acc
    )
    merged_m, merged_l, merged_acc = _fold_step(
        merged_m, merged_l, merged_acc, region_m, region_l, region_acc
    )
    _store_o_lse_masked(
        O_ptr, LSE_ptr, token_i64, qh_mma, dims_mma,
        stride_oq, stride_oh, stride_od, stride_lq, stride_lh,
        merged_acc, merged_l, merged_m, qmask_mma,
    )


@gluon.jit
def _ws1_tma_clean(
    k_desc,
    v_desc,
    Table_ptr,
    k_smem,
    v_smem,
    k_bars,
    v_bars,
    k_free,
    v_free,
    QStart_ptr,
    SeqLens_ptr,
    stride_tb,
    stride_tn,
    STAGES: gl.constexpr,
):
    bkv = gl.program_id(0)
    batch = bkv >> 3
    kv_head = bkv & 7
    batch_i64 = batch.to(gl.int64)
    q_start = gl.load(QStart_ptr + batch_i64)
    q_end = gl.load(QStart_ptr + batch_i64 + 1)
    seq_len = gl.load(SeqLens_ptr + batch_i64)
    if (q_end - q_start <= 0) | (seq_len <= 0):
        return
    query_abs = seq_len - 1
    first_visible = gl.maximum(0, query_abs - 1024 + 1)
    first_tile = first_visible // 32
    last_tile = query_abs // 32
    num_tiles = last_tile - first_tile + 1

    for idx in range(0, num_tiles):
        tile_idx = first_tile + idx
        s = (
            (idx & (STAGES - 1))
            if ((STAGES & (STAGES - 1)) == 0)
            else (idx % STAGES)
        )
        ph = (idx // STAGES) & 1
        need_wait = idx >= STAGES
        wph = ph ^ 1
        p0, p1, hp1 = _load_tile_pages(
            Table_ptr, batch_i64, stride_tb, stride_tn, tile_idx * 32, seq_len
        )
        if need_wait:
            bw.mbarrier.wait(k_free.index(s), wph)
        _tma_load_tile(k_desc, k_smem.index(s), k_bars.index(s), kv_head, p0, p1, hp1)
        if need_wait:
            bw.mbarrier.wait(v_free.index(s), wph)
        _tma_load_tile(v_desc, v_smem.index(s), v_bars.index(s), kv_head, p0, p1, hp1)


@gluon.jit
def _dec_ws1_clean(
    Q_ptr,
    k_desc,
    v_desc,
    QStart_ptr,
    SeqLens_ptr,
    Table_ptr,
    O_ptr,
    LSE_ptr,
    stride_qq,
    stride_qh,
    stride_qd,
    stride_tb,
    stride_tn,
    stride_oq,
    stride_oh,
    stride_od,
    stride_lq,
    stride_lh,
    STAGES: gl.constexpr,
    WORKER_REGS: gl.constexpr,
):
    """Warp-specialized 2-stage TMA decode for B=24..32."""
    kv_lay: gl.constexpr = gl.NVMMASharedLayout.get_default_for(
        [1, 1, 16, 256], gl.bfloat16
    )
    k_smem = gl.allocate_shared_memory(gl.bfloat16, [STAGES, 1, 1, 32, 256], kv_lay)
    v_smem = gl.allocate_shared_memory(gl.bfloat16, [STAGES, 1, 1, 32, 256], kv_lay)
    q_smem = gl.allocate_shared_memory(
        gl.bfloat16,
        [16, 256],
        gl.NVMMASharedLayout.get_default_for([16, 256], gl.bfloat16),
    )
    k_bars = bw.mbarrier.allocate_mbarrier(batch=STAGES)
    v_bars = bw.mbarrier.allocate_mbarrier(batch=STAGES)
    k_free = bw.mbarrier.allocate_mbarrier(batch=STAGES)
    v_free = bw.mbarrier.allocate_mbarrier(batch=STAGES)
    for si in gl.static_range(0, STAGES):
        bw.mbarrier.init(k_bars.index(si), count=1)
        bw.mbarrier.init(v_bars.index(si), count=1)
        bw.mbarrier.init(k_free.index(si), count=1)
        bw.mbarrier.init(v_free.index(si), count=1)
    gl.warp_specialize(
        [
            (
                _ws1_comp_clean,
                (
                    Q_ptr,
                    QStart_ptr,
                    SeqLens_ptr,
                    O_ptr,
                    LSE_ptr,
                    q_smem,
                    k_smem,
                    v_smem,
                    k_bars,
                    v_bars,
                    k_free,
                    v_free,
                    stride_qq,
                    stride_qh,
                    stride_qd,
                    stride_oq,
                    stride_oh,
                    stride_od,
                    stride_lq,
                    stride_lh,
                    STAGES,
                ),
            ),
            (
                _ws1_tma_clean,
                (
                    k_desc,
                    v_desc,
                    Table_ptr,
                    k_smem,
                    v_smem,
                    k_bars,
                    v_bars,
                    k_free,
                    v_free,
                    QStart_ptr,
                    SeqLens_ptr,
                    stride_tb,
                    stride_tn,
                    STAGES,
                ),
            ),
        ],
        [1],
        [WORKER_REGS],
    )


@gluon.jit
def _dec_large_exact(
    Q_ptr,
    k_desc,
    v_desc,
    QStart_ptr,
    SeqLens_ptr,
    Table_ptr,
    O_ptr,
    LSE_ptr,
    stride_qq,
    stride_qh,
    stride_qd,
    stride_tb,
    stride_tn,
    stride_oq,
    stride_oh,
    stride_od,
    stride_lq,
    stride_lh,
    total_tasks,
):
    """Persistent strided TMA decode for B=48..96 and universal fallback."""
    mma_layout: gl.constexpr = gl.NVMMADistributedLayout(
        version=[2, 0], warps_per_cta=[1, 4], instr_shape=[16, 8]
    )
    q_dot_layout: gl.constexpr = gl.DotOperandLayout(
        operand_index=0, parent=mma_layout, k_width=2
    )
    kv_dot_layout: gl.constexpr = gl.DotOperandLayout(
        operand_index=1, parent=mma_layout, k_width=2
    )
    q_blk_layout: gl.constexpr = gl.BlockedLayout(
        size_per_thread=[1, 8],
        threads_per_warp=[4, 8],
        warps_per_cta=[4, 1],
        order=[1, 0],
    )
    row_layout: gl.constexpr = gl.SliceLayout(1, mma_layout)
    col_layout: gl.constexpr = gl.SliceLayout(0, mma_layout)
    kv_lay: gl.constexpr = gl.NVMMASharedLayout.get_default_for(
        [1, 1, 16, 256], gl.bfloat16
    )

    k_smem = gl.allocate_shared_memory(gl.bfloat16, [1, 1, 32, 256], kv_lay)
    v_smem = gl.allocate_shared_memory(gl.bfloat16, [1, 1, 32, 256], kv_lay)
    q_smem = gl.allocate_shared_memory(
        gl.bfloat16,
        [16, 256],
        gl.NVMMASharedLayout.get_default_for([16, 256], gl.bfloat16),
    )
    k_bar = bw.mbarrier.allocate_mbarrier()
    v_bar = bw.mbarrier.allocate_mbarrier()
    bw.mbarrier.init(k_bar, count=1)
    bw.mbarrier.init(v_bar, count=1)
    gl.barrier()

    LOG2E: gl.constexpr = 1.4426950408889634
    pid = gl.program_id(0)
    ngrid = gl.num_programs(0)
    k_phase = 0
    row = gl.arange(0, 16, layout=gl.SliceLayout(1, q_blk_layout))
    dims = gl.arange(0, 256, layout=gl.SliceLayout(0, q_blk_layout))
    row_mma = gl.arange(0, 16, layout=row_layout)
    dims_mma = gl.arange(0, 256, layout=col_layout)
    qmask_mma = row_mma < 2
    q_row_mask = qmask_mma[:, None]
    col_offs = gl.arange(0, 32, layout=col_layout)
    v_row_mask = gl.arange(0, 32, layout=gl.SliceLayout(1, kv_dot_layout))

    for bkv in range(pid, total_tasks, ngrid):
        batch = bkv >> 3
        kv_head = bkv & 7
        batch_i64 = batch.to(gl.int64)
        kv_head_i64 = kv_head.to(gl.int64)
        q_start = gl.load(QStart_ptr + batch_i64)
        q_end = gl.load(QStart_ptr + batch_i64 + 1)
        seq_len = gl.load(SeqLens_ptr + batch_i64)
        if (q_end - q_start > 0) & (seq_len > 0):
            query_abs = seq_len - 1
            q_tok_i64 = q_start.to(gl.int64)
            first_visible = gl.maximum(0, query_abs - 1024 + 1)
            first_tile = first_visible // 32
            last_tile = query_abs // 32
            num_tiles = last_tile - first_tile + 1

            p0, p1, hp1 = _load_tile_pages(
                Table_ptr, batch_i64, stride_tb, stride_tn, first_tile * 32, seq_len
            )
            _tma_load_tile(k_desc, k_smem, k_bar, kv_head, p0, p1, hp1)
            _tma_load_tile(v_desc, v_smem, v_bar, kv_head, p0, p1, hp1)

            _load_q_to_smem(
                Q_ptr, q_smem, q_tok_i64, kv_head_i64, row, dims, stride_qq, stride_qh, stride_qd
            )

            merged_m = gl.full((16,), float("-inf"), gl.float32, layout=row_layout)
            merged_l = gl.zeros((16,), gl.float32, layout=row_layout)
            merged_acc = gl.zeros((16, 256), gl.float32, layout=mma_layout)
            region_m = gl.full((16,), float("-inf"), gl.float32, layout=row_layout)
            region_l = gl.zeros((16,), gl.float32, layout=row_layout)
            region_acc = gl.zeros((16, 256), gl.float32, layout=mma_layout)

            if num_tiles > 1:
                bw.mbarrier.wait(k_bar, k_phase)
                k_mat0 = k_smem.reshape([32, 256]).permute((1, 0)).load(kv_dot_layout)
                kp0, kp1, khp1 = _load_tile_pages(
                    Table_ptr,
                    batch_i64,
                    stride_tb,
                    stride_tn,
                    (first_tile + 1) * 32,
                    seq_len,
                )
                gl.barrier()
                _tma_load_tile(k_desc, k_smem, k_bar, kv_head, kp0, kp1, khp1)

                scores0 = LOG2E * bw.mma_v2(
                    q_smem.load(q_dot_layout),
                    k_mat0,
                    gl.zeros((16, 32), gl.float32, layout=mma_layout),
                )
                kv_pos0 = first_tile * 32 + col_offs
                valid0 = (
                    q_row_mask
                    & (kv_pos0[None, :] <= query_abs)
                    & ((query_abs - kv_pos0[None, :]) < 1024)
                )
                scores0 = gl.where(valid0, scores0, float("-inf"))
                tm0 = gl.max(scores0, axis=1)
                fin0 = tm0 > float("-inf")
                sm0 = gl.where(fin0, tm0, 0.0)
                p0_sm = gl.exp2(scores0 - sm0[:, None])
                region_l = gl.sum(p0_sm, axis=1)
                bw.mbarrier.wait(v_bar, k_phase)
                v_mat0 = v_smem.reshape([32, 256]).load(kv_dot_layout)
                gl.barrier()
                _tma_load_tile(v_desc, v_smem, v_bar, kv_head, kp0, kp1, khp1)
                k_phase = k_phase ^ 1
                region_acc = bw.mma_v2(
                    gl.convert_layout(p0_sm.to(gl.bfloat16), q_dot_layout),
                    v_mat0,
                    region_acc,
                )
                region_m = gl.where(fin0, tm0, float("-inf"))
                if (first_tile & 3) == 3:
                    merged_m, merged_l, merged_acc = _fold_step(
                        merged_m, merged_l, merged_acc, region_m, region_l, region_acc
                    )
                    region_m = gl.full(
                        (16,), float("-inf"), gl.float32, layout=row_layout
                    )
                    region_l = gl.zeros((16,), gl.float32, layout=row_layout)
                    region_acc = gl.zeros((16, 256), gl.float32, layout=mma_layout)

            for idx in range(1, num_tiles - 2):
                tile_idx = first_tile + idx
                bw.mbarrier.wait(k_bar, k_phase)
                k_mat = k_smem.reshape([32, 256]).permute((1, 0)).load(kv_dot_layout)
                kp0, kp1 = _load_tile_pages_full(
                    Table_ptr, batch_i64, stride_tb, stride_tn, (tile_idx + 1) * 32
                )
                gl.barrier()
                _tma_load_tile_full(k_desc, k_smem, k_bar, kv_head, kp0, kp1)

                scores = LOG2E * bw.mma_v2(
                    q_smem.load(q_dot_layout),
                    k_mat,
                    gl.zeros((16, 32), gl.float32, layout=mma_layout),
                )
                scores = gl.where(q_row_mask, scores, float("-inf"))
                region_m, region_l, region_acc, p = _softmax_tile_step(
                    scores, region_m, region_l, region_acc
                )

                bw.mbarrier.wait(v_bar, k_phase)
                v_mat = v_smem.reshape([32, 256]).load(kv_dot_layout)
                gl.barrier()
                _tma_load_tile_full(v_desc, v_smem, v_bar, kv_head, kp0, kp1)
                k_phase = k_phase ^ 1

                region_acc = bw.mma_v2(
                    gl.convert_layout(p.to(gl.bfloat16), q_dot_layout), v_mat, region_acc
                )
                if (tile_idx & 3) == 3:
                    merged_m, merged_l, merged_acc = _fold_step(
                        merged_m, merged_l, merged_acc, region_m, region_l, region_acc
                    )
                    region_m = gl.full(
                        (16,), float("-inf"), gl.float32, layout=row_layout
                    )
                    region_l = gl.zeros((16,), gl.float32, layout=row_layout)
                    region_acc = gl.zeros((16, 256), gl.float32, layout=mma_layout)

            if num_tiles > 2:
                tile_idx = last_tile - 1
                bw.mbarrier.wait(k_bar, k_phase)
                k_mat = k_smem.reshape([32, 256]).permute((1, 0)).load(kv_dot_layout)
                kp0, kp1, khp1 = _load_tile_pages(
                    Table_ptr, batch_i64, stride_tb, stride_tn, last_tile * 32, seq_len
                )
                gl.barrier()
                _tma_load_tile(k_desc, k_smem, k_bar, kv_head, kp0, kp1, khp1)

                scores = LOG2E * bw.mma_v2(
                    q_smem.load(q_dot_layout),
                    k_mat,
                    gl.zeros((16, 32), gl.float32, layout=mma_layout),
                )
                scores = gl.where(q_row_mask, scores, float("-inf"))
                region_m, region_l, region_acc, p = _softmax_tile_step(
                    scores, region_m, region_l, region_acc
                )

                bw.mbarrier.wait(v_bar, k_phase)
                v_mat = v_smem.reshape([32, 256]).load(kv_dot_layout)
                gl.barrier()
                _tma_load_tile(v_desc, v_smem, v_bar, kv_head, kp0, kp1, khp1)
                k_phase = k_phase ^ 1

                region_acc = bw.mma_v2(
                    gl.convert_layout(p.to(gl.bfloat16), q_dot_layout), v_mat, region_acc
                )
                if (tile_idx & 3) == 3:
                    merged_m, merged_l, merged_acc = _fold_step(
                        merged_m, merged_l, merged_acc, region_m, region_l, region_acc
                    )
                    region_m = gl.full(
                        (16,), float("-inf"), gl.float32, layout=row_layout
                    )
                    region_l = gl.zeros((16,), gl.float32, layout=row_layout)
                    region_acc = gl.zeros((16, 256), gl.float32, layout=mma_layout)

            bw.mbarrier.wait(k_bar, k_phase)
            k_mat = k_smem.reshape([32, 256]).permute((1, 0)).load(kv_dot_layout)
            scores = LOG2E * bw.mma_v2(
                q_smem.load(q_dot_layout),
                k_mat,
                gl.zeros((16, 32), gl.float32, layout=mma_layout),
            )
            kv_pos = last_tile * 32 + col_offs
            valid = (
                q_row_mask
                & (kv_pos[None, :] <= query_abs)
                & ((query_abs - kv_pos[None, :]) < 1024)
            )
            scores = gl.where(valid, scores, float("-inf"))
            region_m, region_l, region_acc, p = _softmax_tile_step(
                scores, region_m, region_l, region_acc
            )
            bw.mbarrier.wait(v_bar, k_phase)
            v_mat = v_smem.reshape([32, 256]).load(kv_dot_layout)
            k_phase = k_phase ^ 1
            gl.barrier()
            if last_tile * 32 + 32 > seq_len:
                v_mat = gl.where(
                    (last_tile * 32 + v_row_mask)[:, None] < seq_len, v_mat, 0.0
                )
            region_acc = bw.mma_v2(
                gl.convert_layout(p.to(gl.bfloat16), q_dot_layout), v_mat, region_acc
            )

            merged_m, merged_l, merged_acc = _fold_step(
                merged_m, merged_l, merged_acc, region_m, region_l, region_acc
            )

            qh_mma = kv_head_i64 * 2 + (row_mma & 1)
            _store_o_lse_masked(
                O_ptr, LSE_ptr, q_tok_i64, qh_mma, dims_mma,
                stride_oq, stride_oh, stride_od, stride_lq, stride_lh,
                merged_acc, merged_l, merged_m, qmask_mma,
            )


@gluon.jit
def _dec_large_dyn(
    Q_ptr,
    k_desc,
    v_desc,
    QStart_ptr,
    SeqLens_ptr,
    Table_ptr,
    O_ptr,
    LSE_ptr,
    WorkCtr_ptr,
    Sem_ptr,
    total_items,
    stride_qq,
    stride_qh,
    stride_tb,
    stride_tn,
    stride_oq,
    stride_oh,
    stride_lq,
    STATIC_PERSIST: gl.constexpr,
    GRID_SZ: gl.constexpr,
    PEEL_INNER: gl.constexpr,
):
    """Large-batch (B>=128) dynamic/persistent 1-stage TMA decode."""
    pid = gl.program_id(0)
    mma_layout: gl.constexpr = gl.NVMMADistributedLayout(
        version=[2, 0], warps_per_cta=[1, 4], instr_shape=[16, 8]
    )
    q_dot_layout: gl.constexpr = gl.DotOperandLayout(
        operand_index=0, parent=mma_layout, k_width=2
    )
    kv_dot_layout: gl.constexpr = gl.DotOperandLayout(
        operand_index=1, parent=mma_layout, k_width=2
    )
    q_blk_layout: gl.constexpr = gl.BlockedLayout(
        size_per_thread=[1, 8],
        threads_per_warp=[4, 8],
        warps_per_cta=[4, 1],
        order=[1, 0],
    )
    row_layout: gl.constexpr = gl.SliceLayout(1, mma_layout)
    col_layout: gl.constexpr = gl.SliceLayout(0, mma_layout)
    kv_lay: gl.constexpr = gl.NVMMASharedLayout.get_default_for(
        [1, 1, 16, 256], gl.bfloat16
    )

    q_smem = gl.allocate_shared_memory(
        gl.bfloat16,
        [16, 256],
        gl.NVMMASharedLayout.get_default_for([16, 256], gl.bfloat16),
    )
    k_smem = gl.allocate_shared_memory(gl.bfloat16, [1, 1, 32, 256], kv_lay)
    v_smem = gl.allocate_shared_memory(gl.bfloat16, [1, 1, 32, 256], kv_lay)
    kb0 = bw.mbarrier.allocate_mbarrier()
    bw.mbarrier.init(kb0, count=1)
    vb0 = bw.mbarrier.allocate_mbarrier()
    bw.mbarrier.init(vb0, count=1)
    gl.barrier()

    LOG2E: gl.constexpr = 1.4426950408889634
    row = gl.arange(0, 16, layout=gl.SliceLayout(1, q_blk_layout))
    dims = gl.arange(0, 256, layout=gl.SliceLayout(0, q_blk_layout))
    col_offs = gl.arange(0, 32, layout=col_layout)
    v_row_mask = gl.arange(0, 32, layout=gl.SliceLayout(1, kv_dot_layout))
    row_mma = gl.arange(0, 16, layout=row_layout)
    dims_mma = gl.arange(0, 256, layout=col_layout)
    row_mma_i64 = (row_mma & 1).to(gl.int64)
    qmask_mma = row_mma < 2
    k_ph0 = 0
    v_ph0 = 0

    if STATIC_PERSIST:
        bkv = pid
    else:
        bkv = gl.atomic_add(WorkCtr_ptr, 1)
    cond = bkv < total_items

    while cond:
        batch = bkv >> 3
        kv_head = bkv & 7
        batch_i64 = batch.to(gl.int64)
        kv_head_i64 = kv_head.to(gl.int64)
        q_start = gl.load(QStart_ptr + batch_i64)
        q_end = gl.load(QStart_ptr + batch_i64 + 1)
        seq_len = gl.load(SeqLens_ptr + batch_i64)
        if (q_end - q_start > 0) & (seq_len > 0):
            token_i64 = q_start.to(gl.int64)
            query_abs = seq_len - 1
            first_visible = gl.maximum(0, query_abs - 1024 + 1)
            first_tile = first_visible // 32
            last_tile = query_abs // 32
            num_tiles = last_tile - first_tile + 1
            qh_mma = kv_head_i64 * 2 + row_mma_i64

            p0, p1, hp1 = _load_tile_pages(
                Table_ptr, batch_i64, stride_tb, stride_tn, first_tile * 32, seq_len
            )
            _tma_load_tile(k_desc, k_smem, kb0, kv_head, p0, p1, hp1)
            _tma_load_tile(v_desc, v_smem, vb0, kv_head, p0, p1, hp1)
            _load_q_to_smem(
                Q_ptr, q_smem, token_i64, kv_head_i64, row, dims, stride_qq, stride_qh, 1
            )

            merged_m = gl.full((16,), float("-inf"), gl.float32, layout=row_layout)
            merged_l = gl.zeros((16,), gl.float32, layout=row_layout)
            merged_acc = gl.zeros((16, 256), gl.float32, layout=mma_layout)
            region_m = gl.full((16,), float("-inf"), gl.float32, layout=row_layout)
            region_l = gl.zeros((16,), gl.float32, layout=row_layout)
            region_acc = gl.zeros((16, 256), gl.float32, layout=mma_layout)

            for idx in range(0, num_tiles - 1):
                tile_idx = first_tile + idx
                bw.mbarrier.wait(kb0, k_ph0)
                k_ph0 ^= 1
                k_mat = k_smem.reshape([32, 256]).permute((1, 0)).load(kv_dot_layout)
                kp0, kp1, khp1 = _load_tile_pages(
                    Table_ptr,
                    batch_i64,
                    stride_tb,
                    stride_tn,
                    (tile_idx + 1) * 32,
                    seq_len,
                )
                gl.barrier()
                _tma_load_tile(k_desc, k_smem, kb0, kv_head, kp0, kp1, khp1)
                scores = LOG2E * bw.mma_v2(
                    q_smem.load(q_dot_layout),
                    k_mat,
                    gl.zeros((16, 32), gl.float32, layout=mma_layout),
                )
                if (not PEEL_INNER) | (idx == 0):
                    kv_pos = tile_idx * 32 + col_offs
                    scores = gl.where(
                        (kv_pos[None, :] <= query_abs)
                        & ((query_abs - kv_pos[None, :]) < 1024),
                        scores,
                        float("-inf"),
                    )
                region_m, region_l, region_acc, p = _softmax_tile_step(
                    scores, region_m, region_l, region_acc
                )

                bw.mbarrier.wait(vb0, v_ph0)
                v_ph0 ^= 1
                v_mat = v_smem.reshape([32, 256]).load(kv_dot_layout)
                gl.barrier()
                _tma_load_tile(v_desc, v_smem, vb0, kv_head, kp0, kp1, khp1)

                region_acc = bw.mma_v2(
                    gl.convert_layout(p.to(gl.bfloat16), q_dot_layout), v_mat, region_acc
                )
                if (tile_idx & 3) == 3:
                    merged_m, merged_l, merged_acc = _fold_step(
                        merged_m, merged_l, merged_acc, region_m, region_l, region_acc
                    )
                    region_m = gl.full(
                        (16,), float("-inf"), gl.float32, layout=row_layout
                    )
                    region_l = gl.zeros((16,), gl.float32, layout=row_layout)
                    region_acc = gl.zeros((16, 256), gl.float32, layout=mma_layout)

            bw.mbarrier.wait(kb0, k_ph0)
            k_ph0 ^= 1
            k_mat = k_smem.reshape([32, 256]).permute((1, 0)).load(kv_dot_layout)
            scores = LOG2E * bw.mma_v2(
                q_smem.load(q_dot_layout),
                k_mat,
                gl.zeros((16, 32), gl.float32, layout=mma_layout),
            )
            kv_posl = last_tile * 32 + col_offs
            scores = gl.where(
                (kv_posl[None, :] <= query_abs)
                & ((query_abs - kv_posl[None, :]) < 1024),
                scores,
                float("-inf"),
            )
            region_m, region_l, region_acc, p = _softmax_tile_step(
                scores, region_m, region_l, region_acc
            )
            bw.mbarrier.wait(vb0, v_ph0)
            v_ph0 ^= 1
            v_mat = v_smem.reshape([32, 256]).load(kv_dot_layout)
            if last_tile * 32 + 32 > seq_len:
                v_mat = gl.where(
                    (last_tile * 32 + v_row_mask)[:, None] < seq_len, v_mat, 0.0
                )
            region_acc = bw.mma_v2(
                gl.convert_layout(p.to(gl.bfloat16), q_dot_layout), v_mat, region_acc
            )

            merged_m, merged_l, merged_acc = _fold_step(
                merged_m, merged_l, merged_acc, region_m, region_l, region_acc
            )
            _store_o_lse_masked(
                O_ptr, LSE_ptr, token_i64, qh_mma, dims_mma,
                stride_oq, stride_oh, 1, stride_lq, 1,
                merged_acc, merged_l, merged_m, qmask_mma,
            )
            gl.barrier()

        if STATIC_PERSIST:
            bkv += GRID_SZ
        else:
            bkv = gl.atomic_add(WorkCtr_ptr, 1)
        cond = bkv < total_items

    if not STATIC_PERSIST:
        done = gl.atomic_add(Sem_ptr, 1, sem="acq_rel")
        if done == GRID_SZ - 1:
            gl.store(WorkCtr_ptr, 0)
            gl.store(Sem_ptr, 0)


def _validate_device(device: torch.device) -> None:
    require_supported_cuda_device(device)
    if effective_cuda_sm(device) not in (100, 103):
        raise RuntimeError("Gemma 4 invariant SWA supports only Blackwell SM100/SM103 (B200/GB300)")


def _validate_workspace(
    workspace: Gemma4SwaWorkspace,
    *,
    num_query_tokens: int,
    num_region_slots: int,
    device: torch.device,
) -> None:
    expected_acc = (
        num_query_tokens,
        _N_Q_HEADS,
        num_region_slots,
        _HEAD_DIM,
    )
    expected_scalar = expected_acc[:-1]
    if workspace.acc.shape != expected_acc:
        raise ValueError(f"workspace.acc must have shape {expected_acc}")
    if (
        workspace.max.shape != expected_scalar
        or workspace.sum.shape != expected_scalar
    ):
        raise ValueError(f"workspace max/sum must have shape {expected_scalar}")
    for tensor in (workspace.acc, workspace.max, workspace.sum):
        if tensor.device != device or tensor.dtype != torch.float32:
            raise ValueError("SWA workspace tensors must be FP32 on the input device")
        if tensor.stride(-1) != 1:
            raise ValueError("SWA workspace inner dimensions must be contiguous")


def _launch_gemma4_swa(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    *,
    query_start_loc: torch.Tensor,
    seq_lens: torch.Tensor,
    block_table: torch.Tensor,
    query_start: int,
    q_len: int,
    kv_len: int,
    max_query_len: int,
    max_seq_len: int,
    paged_kv: bool,
    workspace: Gemma4SwaWorkspace,
    output: torch.Tensor,
    lse: torch.Tensor,
    validate_workspace: bool = True,
) -> None:
    route = select_gemma4_swa_route(max_query_len=max_query_len)
    num_requests = (
        int(query_start_loc.numel() - 1) if paged_kv else int(q.shape[0])
    )
    num_query_tokens = (
        int(q.shape[0]) if paged_kv else int(q.shape[0] * q_len)
    )
    num_region_slots = gemma4_swa_num_region_slots(
        max_query_len=max_query_len,
        max_seq_len=max_seq_len,
    )
    if validate_workspace:
        _validate_workspace(
            workspace,
            num_query_tokens=num_query_tokens,
            num_region_slots=num_region_slots,
            device=q.device,
        )
    if (
        paged_kv
        and max_query_len == 1
        and _can_use_paged_decode_tma(k, v)
    ):
        _launch_gemma4_swa_paged_decode_fast(
            q,
            k,
            v,
            query_start_loc=query_start_loc,
            seq_lens=seq_lens,
            block_table=block_table,
            num_requests=num_requests,
            num_query_tokens=num_query_tokens,
            num_region_slots=num_region_slots,
            max_seq_len=max_seq_len,
            workspace=workspace,
            output=output,
            lse=lse,
        )
        _route_stats[route.name] = _route_stats.get(route.name, 0) + 1
        return
    block_size = int(k.shape[1]) if paged_kv else 1
    producer_grid = (
        triton.cdiv(max_query_len, route.block_q),
        num_requests * _N_KV_HEADS,
        num_region_slots,
    )
    _gemma4_swa_producer[producer_grid](
        q,
        k,
        v,
        query_start_loc,
        seq_lens,
        block_table,
        workspace.acc,
        workspace.max,
        workspace.sum,
        *(
            q.stride()
            if not paged_kv
            else (0, q.stride(1), q.stride(0), q.stride(2))
        ),
        *k.stride(),
        *v.stride(),
        *(block_table.stride() if paged_kv else (0, 0)),
        *workspace.acc.stride(),
        *workspace.max.stride(),
        *workspace.sum.stride(),
        QUERY_START=query_start,
        Q_LEN=q_len,
        KV_LEN=kv_len,
        MAX_QUERY_LEN=max_query_len,
        NUM_REGION_SLOTS=num_region_slots,
        BLOCK_M=route.block_m,
        BLOCK_Q=route.block_q,
        BLOCK_SIZE=block_size,
        PAGED_KV=paged_kv,
        N_KV_HEADS=_N_KV_HEADS,
        HEAD_DIM=_HEAD_DIM,
        GQA_RATIO=_GQA_RATIO,
        SLIDING_WINDOW=_SLIDING_WINDOW,
        KV_INNER_TILE=_KV_INNER_TILE,
        LOGICAL_REGION_SIZE=_LOGICAL_REGION_SIZE,
        LOG2E=_LOG2E,
        num_warps=route.num_warps,
        num_stages=route.num_stages,
    )
    output_strides = (
        output.stride()
        if not paged_kv
        else (0, output.stride(1), output.stride(0), output.stride(2))
    )
    lse_strides = (
        lse.stride()
        if not paged_kv
        else (0, lse.stride(1), lse.stride(0))
    )
    _gemma4_swa_row_reducer[(num_query_tokens, _N_Q_HEADS)](
        workspace.acc,
        workspace.max,
        workspace.sum,
        output,
        lse,
        *workspace.acc.stride(),
        *workspace.max.stride(),
        *workspace.sum.stride(),
        *output_strides,
        *lse_strides,
        Q_LEN=q_len,
        NUM_REGION_SLOTS=num_region_slots,
        N_Q_HEADS=_N_Q_HEADS,
        HEAD_DIM=_HEAD_DIM,
        PAGED_KV=paged_kv,
        num_warps=4,
        num_stages=1,
    )
    _route_stats[route.name] = _route_stats.get(route.name, 0) + 1


def gemma4_swa_contiguous_forward(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    *,
    query_start: int | None = None,
    scale: float = 1.0,
    workspace: Gemma4SwaWorkspace | None = None,
    output: torch.Tensor | None = None,
    lse: torch.Tensor | None = None,
) -> tuple[torch.Tensor, torch.Tensor, Gemma4SwaWorkspace]:
    """Run canonical Gemma 4 SWA over contiguous BHND K/V tensors."""

    if q.ndim != 4 or tuple(q.shape[1::2]) != (_N_Q_HEADS, _HEAD_DIM):
        raise NotImplementedError("contiguous SWA requires Q [B,16,Q,256]")
    if k.ndim != 4 or tuple(k.shape[1::2]) != (_N_KV_HEADS, _HEAD_DIM):
        raise NotImplementedError("contiguous SWA requires K [B,8,KV,256]")
    if v.shape != k.shape or q.shape[0] != k.shape[0]:
        raise ValueError("K/V shapes and Q/K/V batches must match")
    if q.dtype != torch.bfloat16 or k.dtype != q.dtype or v.dtype != q.dtype:
        raise ValueError("contiguous SWA requires BF16 Q/K/V")
    if q.device != k.device or q.device != v.device:
        raise ValueError("contiguous SWA requires Q/K/V on one device")
    if any(tensor.stride(-1) != 1 for tensor in (q, k, v)):
        raise ValueError("Q/K/V head dimensions must be contiguous")
    if any(tensor.requires_grad for tensor in (q, k, v)):
        raise NotImplementedError("the invariant SWA forward has no autograd wrapper")
    if float(scale) != 1.0:
        raise ValueError("Gemma 4 26B-A4B SWA requires attention scale 1.0")
    _validate_device(q.device)
    batch, _, q_len, _ = q.shape
    kv_len = int(k.shape[2])
    if q_len <= 0 or kv_len <= 0:
        raise ValueError("Q and KV lengths must be positive")
    if query_start is None:
        query_start = kv_len - q_len
    if query_start < 0 or query_start + q_len > kv_len:
        raise ValueError("query_start must place every Q row inside KV")
    if output is None:
        output = torch.empty_like(q)
    if lse is None:
        lse = torch.empty(q.shape[:-1], dtype=torch.float32, device=q.device)
    if (
        output.shape != q.shape
        or output.dtype != q.dtype
        or output.device != q.device
    ):
        raise ValueError("output must match Q")
    if (
        lse.shape != q.shape[:-1]
        or lse.dtype != torch.float32
        or lse.device != q.device
    ):
        raise ValueError("LSE must be FP32 [B,16,Q] on the Q device")
    if workspace is None:
        workspace = allocate_gemma4_swa_workspace(
            num_query_tokens=batch * q_len,
            max_query_len=q_len,
            max_seq_len=kv_len,
            device=q.device,
        )
    _launch_gemma4_swa(
        q,
        k,
        v,
        query_start_loc=q,
        seq_lens=q,
        block_table=q,
        query_start=query_start,
        q_len=q_len,
        kv_len=kv_len,
        max_query_len=q_len,
        max_seq_len=kv_len,
        paged_kv=False,
        workspace=workspace,
        output=output,
        lse=lse,
    )
    return output, lse, workspace


def _validate_paged_swa_inputs(
    query: torch.Tensor, key_cache: torch.Tensor, value_cache: torch.Tensor,
    *, query_start_loc: torch.Tensor, seq_lens: torch.Tensor, block_table: torch.Tensor,
    max_query_len: int, max_seq_len: int, scale: float,
    output: torch.Tensor | None, lse: torch.Tensor | None,
) -> tuple[int, torch.Tensor, torch.Tensor]:
    """Validate paged Gemma 4 SWA inputs and allocate default output/LSE buffers."""
    if query.ndim != 3 or tuple(query.shape[1:]) != (_N_Q_HEADS, _HEAD_DIM):
        raise NotImplementedError("paged SWA requires query [T,16,256]")
    if key_cache.ndim != 4 or tuple(key_cache.shape[1:]) != (_VLLM_BLOCK_SIZE, _N_KV_HEADS, _HEAD_DIM):
        raise NotImplementedError("paged SWA requires K cache [blocks,16,8,256]")
    if value_cache.shape != key_cache.shape:
        raise ValueError("value cache must match key cache")
    if any(t.device != query.device for t in (query, key_cache, value_cache, query_start_loc, seq_lens, block_table)):
        raise ValueError("all paged SWA tensors must be on one device")
    if query.dtype != torch.bfloat16:
        raise ValueError("paged SWA requires BF16 query")
    if key_cache.dtype != query.dtype or value_cache.dtype != query.dtype:
        raise ValueError("paged SWA requires BF16 K/V caches")
    if query_start_loc.dtype != torch.int32 or seq_lens.dtype != torch.int32:
        raise ValueError("query_start_loc and seq_lens must be int32")
    if block_table.dtype != torch.int32:
        raise ValueError("block_table must be int32")
    if any(t.stride(-1) != 1 for t in (query, key_cache, value_cache)):
        raise ValueError("Q/K/V head dimensions must be contiguous")
    if any(t.requires_grad for t in (query, key_cache, value_cache)):
        raise NotImplementedError("paged rollout SWA has no autograd wrapper")
    if float(scale) != 1.0:
        raise ValueError("Gemma 4 26B-A4B SWA requires attention scale 1.0")
    _validate_device(query.device)
    num_requests = int(query_start_loc.numel() - 1)
    if num_requests <= 0 or seq_lens.shape != (num_requests,):
        raise ValueError("request metadata shapes are inconsistent")
    if block_table.ndim != 2 or block_table.shape[0] != num_requests:
        raise ValueError("block_table must have one row per request")
    if max_query_len <= 0 or max_seq_len <= 0 or max_query_len > max_seq_len:
        raise ValueError("invalid max query/sequence length")
    if block_table.shape[1] * _VLLM_BLOCK_SIZE < max_seq_len:
        raise ValueError("block table cannot address max_seq_len")
    if output is None:
        output = torch.empty_like(query)
    if lse is None:
        lse = torch.empty(query.shape[:2], dtype=torch.float32, device=query.device)
    if output.shape != query.shape or output.dtype != query.dtype or output.device != query.device:
        raise ValueError("output must match query")
    if lse.shape != query.shape[:2] or lse.dtype != torch.float32 or lse.device != query.device:
        raise ValueError("LSE must be FP32 [T,16] on the query device")
    return num_requests, output, lse


def gemma4_swa_paged_forward(
    query: torch.Tensor,
    key_cache: torch.Tensor,
    value_cache: torch.Tensor,
    *,
    query_start_loc: torch.Tensor,
    seq_lens: torch.Tensor,
    block_table: torch.Tensor,
    max_query_len: int,
    max_seq_len: int,
    scale: float = 1.0,
    workspace: Gemma4SwaWorkspace | None = None,
    output: torch.Tensor | None = None,
    lse: torch.Tensor | None = None,
) -> tuple[torch.Tensor, torch.Tensor, Gemma4SwaWorkspace]:
    """Run canonical Gemma 4 SWA directly over a vLLM HND paged KV cache."""

    _, output, lse = _validate_paged_swa_inputs(
        query, key_cache, value_cache, query_start_loc=query_start_loc, seq_lens=seq_lens,
        block_table=block_table, max_query_len=max_query_len, max_seq_len=max_seq_len,
        scale=scale, output=output, lse=lse,
    )
    if workspace is None:
        workspace = allocate_gemma4_swa_workspace(
            num_query_tokens=int(query.shape[0]),
            max_query_len=max_query_len,
            max_seq_len=max_seq_len,
            device=query.device,
        )
    _launch_gemma4_swa(
        query,
        key_cache,
        value_cache,
        query_start_loc=query_start_loc,
        seq_lens=seq_lens,
        block_table=block_table,
        query_start=0,
        q_len=0,
        kv_len=0,
        max_query_len=max_query_len,
        max_seq_len=max_seq_len,
        paged_kv=True,
        workspace=workspace,
        output=output,
        lse=lse,
    )
    return output, lse, workspace


def gemma4_swa_paged_forward_vllm(
    query: torch.Tensor,
    key_cache: torch.Tensor,
    value_cache: torch.Tensor,
    *,
    query_start_loc: torch.Tensor,
    seq_lens: torch.Tensor,
    block_table: torch.Tensor,
    max_query_len: int,
    max_seq_len: int,
    scale: float = 1.0,
    workspace: Gemma4SwaWorkspace | None = None,
    output: torch.Tensor | None = None,
    lse: torch.Tensor | None = None,
) -> tuple[torch.Tensor, torch.Tensor, Gemma4SwaWorkspace]:
    """Run the preflighted vLLM paged ABI without repeated static checks.

    The vLLM backend owns the fixed Gemma 4 26B-A4B shape, dtype, device, and
    metadata contract. Callers outside that initialized backend must use
    :func:`gemma4_swa_paged_forward` instead.
    """

    if output is None:
        output = torch.empty_like(query)
    if lse is None:
        lse = torch.empty(query.shape[:2], dtype=torch.float32, device=query.device)
    if workspace is None:
        workspace = allocate_gemma4_swa_workspace(
            num_query_tokens=int(query.shape[0]),
            max_query_len=max_query_len,
            max_seq_len=max_seq_len,
            device=query.device,
        )
    _launch_gemma4_swa(
        query,
        key_cache,
        value_cache,
        query_start_loc=query_start_loc,
        seq_lens=seq_lens,
        block_table=block_table,
        query_start=0,
        q_len=0,
        kv_len=0,
        max_query_len=max_query_len,
        max_seq_len=max_seq_len,
        paged_kv=True,
        workspace=workspace,
        output=output,
        lse=lse,
        validate_workspace=False,
    )
    return output, lse, workspace


__all__ = [
    "Gemma4SwaRoute",
    "Gemma4SwaWorkspace",
    "allocate_gemma4_swa_workspace",
    "gemma4_swa_contiguous_forward",
    "gemma4_swa_num_region_slots",
    "gemma4_swa_paged_forward",
    "gemma4_swa_paged_forward_vllm",
    "gemma4_swa_workspace_shapes",
    "get_gemma4_swa_route_stats",
    "select_gemma4_swa_route",
]
