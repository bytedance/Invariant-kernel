# Copyright contributors to the vLLM project
# Copyright (c) 2026 ByteDance Ltd. and/or its affiliates
# SPDX-License-Identifier: Apache-2.0
#
# This file has been modified by ByteDance Ltd. and/or its affiliates on 2026-11-20.
#
# Original file was released under the Apache License 2.0, with the full
# license text available at https://www.apache.org/licenses/LICENSE-2.0.
#
# This modified file is released under the same license.

# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Shared generic Triton MoE sort, cast, zero-fill, and W2 kernels."""

from __future__ import annotations

import torch
import triton
import triton.language as tl

from ..arch import is_sm100


@triton.jit
def write_zeros_to_output(
    c_ptr,
    stride_cm,
    stride_cn,
    pid_n,
    N,
    offs_token,
    token_mask,
    BLOCK_SIZE_M,
    BLOCK_SIZE_N,
    compute_type,
):
    accumulator = tl.zeros((BLOCK_SIZE_M, BLOCK_SIZE_N), dtype=compute_type)
    offs_cn = pid_n * BLOCK_SIZE_N + tl.arange(0, BLOCK_SIZE_N).to(tl.int64)
    c_ptrs = c_ptr + stride_cm * offs_token[:, None] + stride_cn * offs_cn[None, :]
    c_mask = token_mask[:, None] & (offs_cn[None, :] < N)
    tl.store(c_ptrs, accumulator, mask=c_mask)

@triton.jit
def _fwd_keyed_add(x, y):
    key_mask: tl.constexpr = 0xFFFF0000
    kx = x & key_mask
    ky = y & key_mask
    return tl.where(kx == ky, x + y - kx, y)

@triton.jit(do_not_specialize=["n_tiles"])
def gemma4_fwd_sort_scan_experts_kernel(
    partial_sum_ptr, counts_ptr, n_tiles, BLOCK_M: tl.constexpr,
):
    e = tl.program_id(0)
    ptr = partial_sum_ptr + e * n_tiles
    curr = 0
    for start in range(0, n_tiles, BLOCK_M):
        offs = start + tl.arange(0, BLOCK_M)
        c = tl.load(ptr + offs, mask=offs < n_tiles, other=0)
        excl = tl.cumsum(c, 0) - c + curr
        curr += tl.sum(c, 0)
        tl.store(ptr + offs, excl, mask=offs < n_tiles)
    tl.store(counts_ptr + e, curr)

@triton.jit
def gemma4_fwd_padded_starts_kernel(
    counts_ptr,
    padded_starts_ptr,
    num_tokens_post_pad_ptr,
    NUM_EXPERTS: tl.constexpr,
    BLOCK_SIZE_M: tl.constexpr,
    E_ACTUAL: tl.constexpr = 0,
):
    expert_offsets = tl.arange(0, NUM_EXPERTS)
    if E_ACTUAL > 0:
        mask = expert_offsets < E_ACTUAL
        counts = tl.load(counts_ptr + expert_offsets, mask=mask, other=0)
        padded_counts = tl.where(
            mask,
            ((counts + BLOCK_SIZE_M - 1) // BLOCK_SIZE_M) * BLOCK_SIZE_M,
            0,
        )
        padded_ends = tl.cumsum(padded_counts, axis=0)
        tl.store(padded_starts_ptr + expert_offsets, padded_ends - padded_counts, mask=mask)
        tl.store(num_tokens_post_pad_ptr, tl.sum(padded_counts, axis=0))
    else:
        counts = tl.load(counts_ptr + expert_offsets)
        padded_counts = ((counts + BLOCK_SIZE_M - 1) // BLOCK_SIZE_M) * BLOCK_SIZE_M
        padded_ends = tl.cumsum(padded_counts, axis=0)
        tl.store(padded_starts_ptr + expert_offsets, padded_ends - padded_counts)
        tl.store(num_tokens_post_pad_ptr, tl.sum(padded_counts, axis=0))

@triton.jit
def _w2_even_tile(
    pid,
    num_pid_m,
    a_ptr,
    b_ptr,
    c_ptr,
    topk_weights_ptr,
    sorted_token_ids_ptr,
    expert_ids_ptr,
    N: tl.constexpr,
    K: tl.constexpr,
    num_valid_tokens,
    stride_am: tl.constexpr,
    stride_ak: tl.constexpr,
    stride_be: tl.constexpr,
    stride_bk: tl.constexpr,
    stride_bn: tl.constexpr,
    stride_cm: tl.constexpr,
    stride_cn: tl.constexpr,
    BLOCK_SIZE_M: tl.constexpr,
    BLOCK_SIZE_N: tl.constexpr,
    BLOCK_SIZE_K: tl.constexpr,
    GROUP_SIZE_M: tl.constexpr,
    compute_type: tl.constexpr,
    MUL_ROUTED_WEIGHT: tl.constexpr = True,
    NUM_EXPERTS: tl.constexpr = 128,
):
    num_pid_n: tl.constexpr = N // BLOCK_SIZE_N
    num_pid_in_group: tl.constexpr = GROUP_SIZE_M * num_pid_n
    group_id = pid // num_pid_in_group
    first_pid_m = group_id * GROUP_SIZE_M
    group_size_m = min(num_pid_m - first_pid_m, GROUP_SIZE_M)
    pid_m = first_pid_m + ((pid % num_pid_in_group) % group_size_m)
    pid_n = (pid % num_pid_in_group) // group_size_m

    offs = tl.arange(0, BLOCK_SIZE_M)
    offs_token = tl.load(sorted_token_ids_ptr + pid_m * BLOCK_SIZE_M + offs).to(tl.int64)
    token_mask = offs_token < num_valid_tokens
    off_experts = tl.load(expert_ids_ptr + pid_m).to(tl.int64)
    if off_experts < 0 or off_experts >= NUM_EXPERTS:
        write_zeros_to_output(
            c_ptr,
            stride_cm,
            stride_cn,
            pid_n,
            N,
            offs_token,
            token_mask,
            BLOCK_SIZE_M,
            BLOCK_SIZE_N,
            compute_type,
        )
        return

    offs_cn = pid_n * BLOCK_SIZE_N + tl.arange(0, BLOCK_SIZE_N).to(tl.int64)
    offs_bn = offs_cn
    offs_k = tl.arange(0, BLOCK_SIZE_K).to(tl.int64)
    a_ptrs = a_ptr + (offs_token[:, None] * stride_am + offs_k[None, :] * stride_ak)
    b_ptrs = (
        b_ptr
        + off_experts * stride_be
        + (offs_k[:, None] * stride_bk + offs_bn[None, :] * stride_bn)
    )
    acc = tl.zeros((BLOCK_SIZE_M, BLOCK_SIZE_N), dtype=tl.float32)
    for _ in range(0, K // BLOCK_SIZE_K):
        a = tl.load(a_ptrs, mask=token_mask[:, None], other=0.0)
        b = tl.load(b_ptrs)
        acc += tl.dot(a, b)
        a_ptrs += BLOCK_SIZE_K * stride_ak
        b_ptrs += BLOCK_SIZE_K * stride_bk

    if MUL_ROUTED_WEIGHT:
        moe_weight = tl.load(topk_weights_ptr + offs_token, mask=token_mask, other=0)
        acc = acc * moe_weight[:, None]
    out = acc.to(compute_type)
    tl.store(
        c_ptr + stride_cm * offs_token[:, None] + stride_cn * offs_cn[None, :],
        out,
        mask=token_mask[:, None],
    )

@triton.jit(do_not_specialize=["EM", "num_valid_tokens"])
def fused_moe_w2_fast_kernel(
    a_ptr,
    b_ptr,
    c_ptr,
    topk_weights_ptr,
    sorted_token_ids_ptr,
    expert_ids_ptr,
    num_tokens_post_padded_ptr,
    N: tl.constexpr,
    K: tl.constexpr,
    EM,
    num_valid_tokens,
    stride_am: tl.constexpr,
    stride_ak: tl.constexpr,
    stride_be: tl.constexpr,
    stride_bk: tl.constexpr,
    stride_bn: tl.constexpr,
    stride_cm: tl.constexpr,
    stride_cn: tl.constexpr,
    PERSISTENT: tl.constexpr,
    BLOCK_SIZE_M: tl.constexpr,
    BLOCK_SIZE_N: tl.constexpr,
    BLOCK_SIZE_K: tl.constexpr,
    GROUP_SIZE_M: tl.constexpr,
    compute_type: tl.constexpr,
    MUL_ROUTED_WEIGHT: tl.constexpr = True,
    NUM_EXPERTS: tl.constexpr = 128,
):
    num_tokens_post_padded = tl.load(num_tokens_post_padded_ptr)
    if PERSISTENT:
        num_pid_m = tl.cdiv(num_tokens_post_padded, BLOCK_SIZE_M)
        num_pid_n: tl.constexpr = N // BLOCK_SIZE_N
        total_tiles = num_pid_m * num_pid_n
        num_ctas = tl.num_programs(axis=0)
        for pid in range(tl.program_id(axis=0), total_tiles, num_ctas):
            _w2_even_tile(
                pid, num_pid_m, a_ptr, b_ptr, c_ptr, topk_weights_ptr,
                sorted_token_ids_ptr, expert_ids_ptr, N, K, num_valid_tokens,
                stride_am, stride_ak, stride_be, stride_bk, stride_bn,
                stride_cm, stride_cn, BLOCK_SIZE_M, BLOCK_SIZE_N, BLOCK_SIZE_K,
                GROUP_SIZE_M, compute_type, MUL_ROUTED_WEIGHT, NUM_EXPERTS,
            )
    else:
        num_pid_m = tl.cdiv(EM, BLOCK_SIZE_M)
        pid = tl.program_id(axis=0)
        num_pid_n: tl.constexpr = N // BLOCK_SIZE_N
        num_pid_in_group: tl.constexpr = GROUP_SIZE_M * num_pid_n
        group_id = pid // num_pid_in_group
        first_pid_m = group_id * GROUP_SIZE_M
        group_size_m = min(num_pid_m - first_pid_m, GROUP_SIZE_M)
        pid_m = first_pid_m + ((pid % num_pid_in_group) % group_size_m)
        if pid_m * BLOCK_SIZE_M >= num_tokens_post_padded:
            return
        _w2_even_tile(
            pid, num_pid_m, a_ptr, b_ptr, c_ptr, topk_weights_ptr,
            sorted_token_ids_ptr, expert_ids_ptr, N, K, num_valid_tokens,
            stride_am, stride_ak, stride_be, stride_bk, stride_bn,
            stride_cm, stride_cn, BLOCK_SIZE_M, BLOCK_SIZE_N, BLOCK_SIZE_K,
            GROUP_SIZE_M, compute_type, MUL_ROUTED_WEIGHT, NUM_EXPERTS,
        )

@triton.jit(do_not_specialize=["n_tiles"])
def gemma4_sort_v2_scan_cu_kernel(
    tile_counts_ptr,
    cu_ptr,
    n_tiles,
    E: tl.constexpr,
    E_POW2: tl.constexpr,
    BLOCK_T: tl.constexpr,
):
    e_offs = tl.arange(0, E_POW2)
    e_mask = e_offs < E
    t_offs = tl.arange(0, BLOCK_T)
    running = tl.zeros([E_POW2], dtype=tl.int32)
    for t0 in range(0, n_tiles, BLOCK_T):
        ts = t0 + t_offs
        mask = (ts[:, None] < n_tiles) & e_mask[None, :]
        vals = tl.load(tile_counts_ptr + ts[:, None] * E + e_offs[None, :], mask=mask, other=0)
        excl = tl.cumsum(vals, axis=0) - vals + running[None, :]
        running += tl.sum(vals, axis=0)
        tl.store(tile_counts_ptr + ts[:, None] * E + e_offs[None, :], excl, mask=mask)
    incl = tl.cumsum(running, axis=0)
    tl.store(cu_ptr, 0)
    tl.store(cu_ptr + 1 + e_offs, incl, mask=e_mask)

@triton.jit
def gemma4_cast_two_f32_to_bf16_kernel(
    Src0,
    Dst0,
    N0,
    Src1,
    Dst1,
    N1,
    BLOCK: tl.constexpr,
):
    pid = tl.program_id(0).to(tl.int64)
    grid0 = tl.cdiv(N0, BLOCK)
    if pid < grid0:
        offs = pid * BLOCK + tl.arange(0, BLOCK)
        mask = offs < N0
        vals = tl.load(Src0 + offs, mask=mask, other=0.0, eviction_policy="evict_first")
        tl.store(Dst0 + offs, vals.to(Dst0.dtype.element_ty), mask=mask)
    else:
        offs = (pid - grid0) * BLOCK + tl.arange(0, BLOCK)
        mask = offs < N1
        vals = tl.load(Src1 + offs, mask=mask, other=0.0, eviction_policy="evict_first")
        tl.store(Dst1 + offs, vals.to(Dst1.dtype.element_ty), mask=mask)


@triton.jit(do_not_specialize=["num_route_slots", "n_tiles"])
def sm100_fwd_sort_hist_kernel(
    topk_ids_ptr,
    partial_sum_ptr,
    num_route_slots,
    n_tiles,
    SLOTS_PER_TILE: tl.constexpr,
    E: tl.constexpr,
    E_POW2: tl.constexpr,
    EXPERT_OFFSET: tl.constexpr = 0,
):
    tile_id = tl.program_id(0).to(tl.int64)
    n_tiles64 = n_tiles + tl.zeros((), dtype=tl.int64)
    for e_start in tl.static_range(0, E, E_POW2):
        e_offs = e_start + tl.arange(0, E_POW2).to(tl.int64)
        tl.store(
            partial_sum_ptr + e_offs * n_tiles64 + tile_id,
            tl.zeros([E_POW2], tl.int32),
            mask=e_offs < E,
        )
    slot_offs = tile_id * SLOTS_PER_TILE + tl.arange(0, SLOTS_PER_TILE).to(tl.int64)
    in_mask = slot_offs < num_route_slots
    eids = tl.load(topk_ids_ptr + slot_offs, mask=in_mask, other=-1) - EXPERT_OFFSET
    valid = in_mask & (eids >= 0) & (eids < E)
    safe_e = tl.where(valid, eids, 0).to(tl.int64)
    tl.atomic_add(
        partial_sum_ptr + safe_e * n_tiles64 + tile_id,
        tl.full([SLOTS_PER_TILE], 1, tl.int32),
        mask=valid,
    )


@triton.jit(do_not_specialize=["num_route_slots", "n_tiles"])
def sm100_fwd_sort_scatter_and_pad_kernel(
    topk_ids_ptr,
    partial_sum_ptr,
    counts_ptr,
    padded_starts_ptr,
    sorted_token_ids_ptr,
    expert_ids_ptr,
    num_route_slots,
    n_tiles,
    E: tl.constexpr,
    SLOTS_PER_BLOCK: tl.constexpr,
    BLOCK_SIZE_M: tl.constexpr,
    EXPERT_OFFSET: tl.constexpr = 0,
):
    pid = tl.program_id(0).to(tl.int64)
    n_tiles64 = n_tiles + tl.zeros((), dtype=tl.int64)
    if pid < n_tiles64:
        offs_local = tl.arange(0, SLOTS_PER_BLOCK)
        offs_global = pid * SLOTS_PER_BLOCK + offs_local.to(tl.int64)
        in_mask = offs_global < num_route_slots
        eid_raw = tl.load(topk_ids_ptr + offs_global, mask=in_mask, other=-1) - EXPERT_OFFSET
        valid_in = in_mask & (eid_raw >= 0) & (eid_raw < E)
        eid_u32 = tl.where(valid_in, eid_raw, 0xFFFF).to(tl.uint32)
        kv_pairs = tl.sort(((eid_u32 << 16) | offs_local.to(tl.uint32)).to(tl.uint32), 0)
        expert = kv_pairs >> 16
        mask = expert != 0xFFFF
        scan_in = (kv_pairs & 0xFFFF0000) | 0x00000001
        incl = tl.associative_scan(scan_in, 0, _fwd_keyed_add)
        rank = (incl - 1) & 0xFFFF
        expert64 = expert.to(tl.int64)
        dst = tl.load(partial_sum_ptr + expert64 * n_tiles64 + pid, mask=mask, other=0).to(tl.int64)
        dst += tl.load(padded_starts_ptr + expert64, mask=mask, other=0).to(tl.int64)
        dst += rank.to(tl.int64)
        presort_offs = (kv_pairs & 0xFFFF).to(tl.int32)
        entry_idx = (pid * SLOTS_PER_BLOCK + presort_offs).to(tl.int32)
        tl.store(sorted_token_ids_ptr + dst, entry_idx, mask=mask)
    if pid < E:
        e = pid
        count = tl.load(counts_ptr + e).to(tl.int64)
        padded_count = ((count + BLOCK_SIZE_M - 1) // BLOCK_SIZE_M) * BLOCK_SIZE_M
        start = tl.load(padded_starts_ptr + e).to(tl.int64)
        tail = padded_count - count
        tail_offs = tl.arange(0, BLOCK_SIZE_M).to(tl.int64)
        tl.store(
            sorted_token_ids_ptr + start + count + tail_offs,
            num_route_slots,
            mask=tail_offs < tail,
        )
        num_blocks = padded_count // BLOCK_SIZE_M
        first_block = start // BLOCK_SIZE_M
        for b_start in range(0, num_blocks, 64):
            b_offs = b_start + tl.arange(0, 64).to(tl.int64)
            tl.store(expert_ids_ptr + first_block + b_offs, e.to(tl.int32), mask=b_offs < num_blocks)


@triton.jit(do_not_specialize=["T"])
def sm100_sort_v2_hist_kernel(
    ids_ptr,
    tile_counts_ptr,
    T,
    E: tl.constexpr,
    TOKENS_PER_TILE: tl.constexpr,
    K_POW2: tl.constexpr,
    K: tl.constexpr,
    E_BINS: tl.constexpr,
    EXPERT_OFFSET: tl.constexpr = 0,
):
    pid = tl.program_id(0).to(tl.int64)
    tok_offs = pid * TOKENS_PER_TILE + tl.arange(0, TOKENS_PER_TILE).to(tl.int64)
    k_offs = tl.arange(0, K_POW2).to(tl.int64)
    safe_k = tl.minimum(k_offs, K - 1)
    mask = (tok_offs[:, None] < T) & (k_offs[None, :] < K)
    eids = tl.load(ids_ptr + tok_offs[:, None] * K + safe_k[None, :], mask=mask, other=-1) - EXPERT_OFFSET
    flat_e = tl.reshape(eids, [TOKENS_PER_TILE * K_POW2])
    flat_m = tl.reshape(mask, [TOKENS_PER_TILE * K_POW2]) & (flat_e >= 0) & (flat_e < E)
    binned = tl.where(flat_m, flat_e, E)
    hist = tl.histogram(binned, E_BINS)
    e_offs = tl.arange(0, E_BINS).to(tl.int64)
    tl.store(tile_counts_ptr + pid * E + e_offs, hist, mask=e_offs < E)


@triton.jit(do_not_specialize=["T"])
def sm100_sort_v2_scatter_kernel(
    ids_ptr,
    weights_ptr,
    tile_counts_ptr,
    cu_ptr,
    order_ptr,
    rows_ptr,
    inverse_ptr,
    sorted_scores_ptr,
    T,
    E: tl.constexpr,
    K_POW2: tl.constexpr,
    K: tl.constexpr,
    TOKENS_PER_BLOCK: tl.constexpr,
    EXPERT_OFFSET: tl.constexpr = 0,
    STORE_ORDER: tl.constexpr = False,
    STORE_SCORES: tl.constexpr = False,
):
    BLOCK_SIZE: tl.constexpr = TOKENS_PER_BLOCK * K_POW2
    IS_POW2_K: tl.constexpr = K == K_POW2
    pid_m = tl.program_id(0).to(tl.int64)
    offs_local = tl.arange(0, BLOCK_SIZE)
    if IS_POW2_K:
        offs_global = pid_m * BLOCK_SIZE + offs_local.to(tl.int64)
        in_mask = offs_global < T * K
        eid_raw = tl.load(ids_ptr + offs_global, mask=in_mask, other=-1) - EXPERT_OFFSET
    else:
        token_i_local = offs_local // K_POW2
        k_slot = offs_local % K_POW2
        token_i_global = pid_m * TOKENS_PER_BLOCK + token_i_local.to(tl.int64)
        in_mask = (token_i_global < T) & (k_slot < K)
        safe_k = tl.minimum(k_slot, K - 1).to(tl.int64)
        eid_raw = tl.load(ids_ptr + token_i_global * K + safe_k, mask=in_mask, other=-1) - EXPERT_OFFSET

    valid_in = in_mask & (eid_raw >= 0) & (eid_raw < E)
    eid_u32 = tl.where(valid_in, eid_raw, 0xFFFF).to(tl.uint32)
    kv_pairs = tl.sort(((eid_u32 << 16) | offs_local.to(tl.uint32)).to(tl.uint32), 0)
    expert = kv_pairs >> 16
    mask = expert != 0xFFFF
    scan_in = (kv_pairs & 0xFFFF0000) | 0x00000001
    incl = tl.associative_scan(scan_in, 0, _fwd_keyed_add)
    rank = (incl - 1) & 0xFFFF
    expert64 = expert.to(tl.int64)
    dst = tl.load(tile_counts_ptr + pid_m * E + expert64, mask=mask, other=0)
    dst += tl.load(cu_ptr + expert64, mask=mask, other=0)
    dst += rank.to(tl.int32)
    dst64 = dst.to(tl.int64)
    presort_offs = (kv_pairs & 0xFFFF).to(tl.int64)
    if IS_POW2_K:
        entry_idx = pid_m * BLOCK_SIZE + presort_offs
        tok_idx = entry_idx // K_POW2
        inv_mask = entry_idx < T * K
    else:
        tok_idx = pid_m * TOKENS_PER_BLOCK + presort_offs // K_POW2
        k_s = presort_offs % K_POW2
        entry_idx = tok_idx * K + k_s
        inv_mask = (tok_idx < T) & (k_s < K)

    tl.store(inverse_ptr + entry_idx, tl.where(mask, dst, -1), mask=inv_mask)
    tl.store(rows_ptr + dst64, tok_idx.to(tl.int32), mask=mask)
    if STORE_ORDER:
        tl.store(order_ptr + dst64, entry_idx.to(tl.int32), mask=mask)
    if STORE_SCORES:
        w_val = tl.load(weights_ptr + entry_idx, mask=mask, other=0.0)
        tl.store(sorted_scores_ptr + dst64, w_val, mask=mask)


@triton.jit(do_not_specialize=["n_tiles"])
def _sort_v2_scan_cols_kernel(
    tile_counts_ptr,
    counts_ptr,
    n_tiles,
    E: tl.constexpr,
    BLOCK_E: tl.constexpr,
    BLOCK_T: tl.constexpr,
):
    pid = tl.program_id(0).to(tl.int64)
    e_offs = pid * BLOCK_E + tl.arange(0, BLOCK_E).to(tl.int64)
    e_mask = e_offs < E
    t_offs = tl.arange(0, BLOCK_T)
    running = tl.zeros([BLOCK_E], dtype=tl.int32)
    for t0 in range(0, n_tiles, BLOCK_T):
        ts = t0 + t_offs
        mask = (ts[:, None] < n_tiles) & e_mask[None, :]
        ptrs = tile_counts_ptr + ts[:, None].to(tl.int64) * E + e_offs[None, :]
        vals = tl.load(ptrs, mask=mask, other=0)
        excl = tl.cumsum(vals, axis=0) - vals + running[None, :]
        running += tl.sum(vals, axis=0)
        tl.store(ptrs, excl, mask=mask)
    tl.store(counts_ptr + e_offs, running, mask=e_mask)


@triton.jit
def _sort_v2_counts_to_cu_kernel(
    counts_ptr,
    cu_ptr,
    E: tl.constexpr,
    E_POW2: tl.constexpr,
):
    e_offs = tl.arange(0, E_POW2)
    e_mask = e_offs < E
    vals = tl.load(counts_ptr + e_offs, mask=e_mask, other=0)
    incl = tl.cumsum(vals, axis=0)
    tl.store(cu_ptr, 0)
    tl.store(cu_ptr + 1 + e_offs, incl, mask=e_mask)


def _sm100_sort_v2_scan_cu(
    tile_counts: torch.Tensor,
    cu: torch.Tensor,
    n_tiles: int,
    num_experts: int,
    e_pow2: int,
) -> None:
    """Exclusive-scan ``tile_counts[n_tiles, E]`` in-place and write ``cu[E + 1]``."""
    if n_tiles >= 256 and num_experts >= 256:
        counts = torch.empty((num_experts,), dtype=torch.int32, device=tile_counts.device)
        block_e = 16
        _sort_v2_scan_cols_kernel[(triton.cdiv(num_experts, block_e),)](
            tile_counts, counts, n_tiles, num_experts, block_e, 64, num_warps=4,
        )
        _sort_v2_counts_to_cu_kernel[(1,)](
            counts, cu, num_experts, e_pow2, num_warps=4,
        )
        return
    max_block_t = 16 if e_pow2 >= 512 else 32
    block_t = min(max_block_t, max(2, triton.next_power_of_2(n_tiles)))
    gemma4_sort_v2_scan_cu_kernel[(1,)](
        tile_counts, cu, n_tiles, num_experts, e_pow2, block_t,
        num_warps=8 if e_pow2 >= 512 else 4,
    )


def sm100_cast_expert_weights_bf16(
    gate_up_weight: torch.Tensor,
    down_weight: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Cast contiguous CUDA SM100 FP32 expert weights to BF16 in a single launch."""
    if gate_up_weight.dtype == torch.bfloat16 and down_weight.dtype == torch.bfloat16:
        return gate_up_weight, down_weight
    if (
        not gate_up_weight.is_cuda
        or down_weight.device != gate_up_weight.device
        or gate_up_weight.dtype != torch.float32
        or down_weight.dtype != torch.float32
        or not gate_up_weight.is_contiguous()
        or not down_weight.is_contiguous()
        or not is_sm100(gate_up_weight.device)
    ):
        return gate_up_weight.to(torch.bfloat16), down_weight.to(torch.bfloat16)
    with torch.cuda.device(gate_up_weight.device):
        out_w13 = torch.empty(gate_up_weight.shape, dtype=torch.bfloat16, device=gate_up_weight.device)
        out_w2 = torch.empty(down_weight.shape, dtype=torch.bfloat16, device=down_weight.device)
        n0, n1 = gate_up_weight.numel(), down_weight.numel()
        block = 4096
        grid = (triton.cdiv(n0, block) + triton.cdiv(n1, block),)
        if grid[0]:
            gemma4_cast_two_f32_to_bf16_kernel[grid](
                gate_up_weight, out_w13, n0, down_weight, out_w2, n1,
                BLOCK=block, num_warps=16,
            )
    return out_w13, out_w2


@triton.jit
def _wcomb_k8_1d_kernel(Sorted, Inverse, Weights, Output, H: tl.constexpr, BLOCK_H: tl.constexpr):
    token = tl.program_id(0).to(tl.int64)
    inv_base = token * 8
    i0 = tl.load(Inverse + inv_base + 0).to(tl.int64)
    i1 = tl.load(Inverse + inv_base + 1).to(tl.int64)
    i2 = tl.load(Inverse + inv_base + 2).to(tl.int64)
    i3 = tl.load(Inverse + inv_base + 3).to(tl.int64)
    i4 = tl.load(Inverse + inv_base + 4).to(tl.int64)
    i5 = tl.load(Inverse + inv_base + 5).to(tl.int64)
    i6 = tl.load(Inverse + inv_base + 6).to(tl.int64)
    i7 = tl.load(Inverse + inv_base + 7).to(tl.int64)
    w0 = tl.load(Weights + inv_base + 0).to(tl.float32)
    w1 = tl.load(Weights + inv_base + 1).to(tl.float32)
    w2 = tl.load(Weights + inv_base + 2).to(tl.float32)
    w3 = tl.load(Weights + inv_base + 3).to(tl.float32)
    w4 = tl.load(Weights + inv_base + 4).to(tl.float32)
    w5 = tl.load(Weights + inv_base + 5).to(tl.float32)
    w6 = tl.load(Weights + inv_base + 6).to(tl.float32)
    w7 = tl.load(Weights + inv_base + 7).to(tl.float32)
    z0 = tl.zeros_like(i0)
    r0 = tl.where(i0 >= 0, i0, z0) * H
    r1 = tl.where(i1 >= 0, i1, z0) * H
    r2 = tl.where(i2 >= 0, i2, z0) * H
    r3 = tl.where(i3 >= 0, i3, z0) * H
    r4 = tl.where(i4 >= 0, i4, z0) * H
    r5 = tl.where(i5 >= 0, i5, z0) * H
    r6 = tl.where(i6 >= 0, i6, z0) * H
    r7 = tl.where(i7 >= 0, i7, z0) * H
    for h_tile in tl.static_range(triton.cdiv(H, BLOCK_H)):
        col = h_tile * BLOCK_H + tl.arange(0, BLOCK_H)
        mask = col < H
        col64 = col.to(tl.int64)
        v0 = tl.load(Sorted + r0 + col64, mask=mask & (i0 >= 0), other=0.0).to(tl.float32) * w0
        v4 = tl.load(Sorted + r4 + col64, mask=mask & (i4 >= 0), other=0.0).to(tl.float32) * w4
        v1 = tl.load(Sorted + r1 + col64, mask=mask & (i1 >= 0), other=0.0).to(tl.float32) * w1
        v5 = tl.load(Sorted + r5 + col64, mask=mask & (i5 >= 0), other=0.0).to(tl.float32) * w5
        v2 = tl.load(Sorted + r2 + col64, mask=mask & (i2 >= 0), other=0.0).to(tl.float32) * w2
        v6 = tl.load(Sorted + r6 + col64, mask=mask & (i6 >= 0), other=0.0).to(tl.float32) * w6
        v3 = tl.load(Sorted + r3 + col64, mask=mask & (i3 >= 0), other=0.0).to(tl.float32) * w3
        v7 = tl.load(Sorted + r7 + col64, mask=mask & (i7 >= 0), other=0.0).to(tl.float32) * w7
        total = (((v0 + v4) + (v1 + v5)) + (v2 + v6)) + (v3 + v7)
        total = tl.where(total == 0, 0.0, total)
        tl.store(Output + token * H + col64, total.to(Output.dtype.element_ty), mask=mask)


@triton.jit
def _wcomb_k8_b512_ef_kernel(Sorted, Inverse, Weights, Output, H: tl.constexpr, BLOCK_H: tl.constexpr):
    """Unmasked H%BLOCK_H==0 evict_first K=8 combine with exact _wcomb_k8_1d_kernel tree order (0-ULP)."""
    token = tl.program_id(0).to(tl.int64)
    inv_base = token * 8
    i0 = tl.load(Inverse + inv_base + 0).to(tl.int64)
    i1 = tl.load(Inverse + inv_base + 1).to(tl.int64)
    i2 = tl.load(Inverse + inv_base + 2).to(tl.int64)
    i3 = tl.load(Inverse + inv_base + 3).to(tl.int64)
    i4 = tl.load(Inverse + inv_base + 4).to(tl.int64)
    i5 = tl.load(Inverse + inv_base + 5).to(tl.int64)
    i6 = tl.load(Inverse + inv_base + 6).to(tl.int64)
    i7 = tl.load(Inverse + inv_base + 7).to(tl.int64)
    w0 = tl.load(Weights + inv_base + 0).to(tl.float32)
    w1 = tl.load(Weights + inv_base + 1).to(tl.float32)
    w2 = tl.load(Weights + inv_base + 2).to(tl.float32)
    w3 = tl.load(Weights + inv_base + 3).to(tl.float32)
    w4 = tl.load(Weights + inv_base + 4).to(tl.float32)
    w5 = tl.load(Weights + inv_base + 5).to(tl.float32)
    w6 = tl.load(Weights + inv_base + 6).to(tl.float32)
    w7 = tl.load(Weights + inv_base + 7).to(tl.float32)
    z0 = tl.zeros_like(i0)
    r0 = tl.where(i0 >= 0, i0, z0) * H
    r1 = tl.where(i1 >= 0, i1, z0) * H
    r2 = tl.where(i2 >= 0, i2, z0) * H
    r3 = tl.where(i3 >= 0, i3, z0) * H
    r4 = tl.where(i4 >= 0, i4, z0) * H
    r5 = tl.where(i5 >= 0, i5, z0) * H
    r6 = tl.where(i6 >= 0, i6, z0) * H
    r7 = tl.where(i7 >= 0, i7, z0) * H
    offs = tl.arange(0, BLOCK_H).to(tl.int64)
    out_b = Output + token * H
    for h0 in tl.static_range(0, H, BLOCK_H):
        col64 = h0 + offs
        v0 = tl.load(Sorted + r0 + col64, mask=i0 >= 0, other=0.0, eviction_policy="evict_first").to(tl.float32) * w0
        v4 = tl.load(Sorted + r4 + col64, mask=i4 >= 0, other=0.0, eviction_policy="evict_first").to(tl.float32) * w4
        v1 = tl.load(Sorted + r1 + col64, mask=i1 >= 0, other=0.0, eviction_policy="evict_first").to(tl.float32) * w1
        v5 = tl.load(Sorted + r5 + col64, mask=i5 >= 0, other=0.0, eviction_policy="evict_first").to(tl.float32) * w5
        v2 = tl.load(Sorted + r2 + col64, mask=i2 >= 0, other=0.0, eviction_policy="evict_first").to(tl.float32) * w2
        v6 = tl.load(Sorted + r6 + col64, mask=i6 >= 0, other=0.0, eviction_policy="evict_first").to(tl.float32) * w6
        v3 = tl.load(Sorted + r3 + col64, mask=i3 >= 0, other=0.0, eviction_policy="evict_first").to(tl.float32) * w3
        v7 = tl.load(Sorted + r7 + col64, mask=i7 >= 0, other=0.0, eviction_policy="evict_first").to(tl.float32) * w7
        total = (((v0 + v4) + (v1 + v5)) + (v2 + v6)) + (v3 + v7)
        total = tl.where(total == 0, 0.0, total)
        tl.store(out_b + col64, total.to(Output.dtype.element_ty))


@triton.jit
def _fast_wsum_k8_kernel(
    X,
    W,
    Ids,
    Y,
    H: tl.constexpr,
    NUM_EXPERTS: tl.constexpr,
    EXPERT_OFFSET: tl.constexpr = 0,
    BLOCK_H: tl.constexpr = 256,
    USE_PDL: tl.constexpr = False,
):
    if USE_PDL:
        tl.extra.cuda.gdc_wait()
    row = tl.program_id(0).to(tl.int64)
    col = tl.program_id(1) * BLOCK_H + tl.arange(0, BLOCK_H)
    mask = col < H
    base = row * (8 * H) + col
    wbase = row * 8
    e0 = tl.load(Ids + wbase + 0) - EXPERT_OFFSET
    e4 = tl.load(Ids + wbase + 4) - EXPERT_OFFSET
    e1 = tl.load(Ids + wbase + 1) - EXPERT_OFFSET
    e5 = tl.load(Ids + wbase + 5) - EXPERT_OFFSET
    e2 = tl.load(Ids + wbase + 2) - EXPERT_OFFSET
    e6 = tl.load(Ids + wbase + 6) - EXPERT_OFFSET
    e3 = tl.load(Ids + wbase + 3) - EXPERT_OFFSET
    e7 = tl.load(Ids + wbase + 7) - EXPERT_OFFSET
    w0 = tl.load(W + wbase + 0).to(tl.float32)
    w4 = tl.load(W + wbase + 4).to(tl.float32)
    w1 = tl.load(W + wbase + 1).to(tl.float32)
    w5 = tl.load(W + wbase + 5).to(tl.float32)
    w2 = tl.load(W + wbase + 2).to(tl.float32)
    w6 = tl.load(W + wbase + 6).to(tl.float32)
    w3 = tl.load(W + wbase + 3).to(tl.float32)
    w7 = tl.load(W + wbase + 7).to(tl.float32)
    v0 = tl.load(X + base, mask=mask & (e0 >= 0) & (e0 < NUM_EXPERTS), other=0.0).to(tl.float32) * w0
    v4 = tl.load(X + base + 4 * H, mask=mask & (e4 >= 0) & (e4 < NUM_EXPERTS), other=0.0).to(tl.float32) * w4
    v1 = tl.load(X + base + H, mask=mask & (e1 >= 0) & (e1 < NUM_EXPERTS), other=0.0).to(tl.float32) * w1
    v5 = tl.load(X + base + 5 * H, mask=mask & (e5 >= 0) & (e5 < NUM_EXPERTS), other=0.0).to(tl.float32) * w5
    v2 = tl.load(X + base + 2 * H, mask=mask & (e2 >= 0) & (e2 < NUM_EXPERTS), other=0.0).to(tl.float32) * w2
    v6 = tl.load(X + base + 6 * H, mask=mask & (e6 >= 0) & (e6 < NUM_EXPERTS), other=0.0).to(tl.float32) * w6
    v3 = tl.load(X + base + 3 * H, mask=mask & (e3 >= 0) & (e3 < NUM_EXPERTS), other=0.0).to(tl.float32) * w3
    v7 = tl.load(X + base + 7 * H, mask=mask & (e7 >= 0) & (e7 < NUM_EXPERTS), other=0.0).to(tl.float32) * w7
    total = (((v0 + v4) + (v1 + v5)) + (v2 + v6)) + (v3 + v7)
    total = tl.where(total == 0, 0.0, total)
    tl.store(Y + row * H + col, total.to(Y.dtype.element_ty), mask=mask)


__all__ = [
    "write_zeros_to_output",
    "_fwd_keyed_add",
    "gemma4_fwd_sort_scan_experts_kernel",
    "gemma4_fwd_padded_starts_kernel",
    "_w2_even_tile",
    "fused_moe_w2_fast_kernel",
    "gemma4_sort_v2_scan_cu_kernel",
    "gemma4_cast_two_f32_to_bf16_kernel",
    "sm100_fwd_sort_hist_kernel",
    "sm100_fwd_sort_scatter_and_pad_kernel",
    "sm100_sort_v2_hist_kernel",
    "sm100_sort_v2_scatter_kernel",
    "_sort_v2_scan_cols_kernel",
    "_sort_v2_counts_to_cu_kernel",
    "_sm100_sort_v2_scan_cu",
    "sm100_cast_expert_weights_bf16",
    "_wcomb_k8_1d_kernel",
    "_wcomb_k8_b512_ef_kernel",
    "_fast_wsum_k8_kernel",
]
