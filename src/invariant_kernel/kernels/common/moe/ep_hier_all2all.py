# Copyright (c) 2026 ByteDance Ltd. and/or its affiliates
# SPDX-License-Identifier: MIT

"""DeepEP-style 2-level hierarchical 0-ULP cross-node EP All-to-All transport.

Eliminates redundant cross-node IB slot transfers (e.g. ``10x`` -> ``~2.5x–3.8x``)
while preserving **exact 0-ULP forward invariance** against single-GPU ``EP=1``:

1. **Level-1 (Inter-Node Rail IB, ``rail_pg``):** Each home rank deduplicates
   local tokens per destination node (``self`` stays zero-copy on-node; each
   remote node receives every hit token at most once along with per-slot node-
   shifted expert masks ``ids_node``). In backward, ``dy_local`` is shipped
   deduplicated per remote node and pre-reduced ``dx_node`` returns deduplicated.
2. **Level-2 (Intra-Node NVLink 5, ``intra_pg``):** Each node's local ``2..8``
   GPUs run the existing ``SymmP2PPool`` + SM100 CuTe streaming All-to-All over
   ``(x_node, ids_node, wts_node)`` with exact node-scoped slot bounds and
   canonical FP32 leaf pre-reduction (``V = ep_tree_leaves // num_nodes`` BF16
   leaves per node, matching ``sm100_swiglu._ep{4,8}_k10_compact_reduce``).
3. **Home Combine (0-ULP):** Home rank merges ``V`` canonical BF16 leaves per
   node with optional ``shared_leaves`` via the exact BF16 binary tree (or raw
   valid slots via ``sm100_swiglu_moe_combine_slots`` when ``ep_tree_leaves == 0``).
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import torch
import torch.distributed as dist
import triton
import triton.language as tl

from ..arch import is_sm100
from ..dist_p2p import _collective_all_ok, _local_host_identity
from ..dummy_buf import get_dummy_out_buf
from .sm100_swiglu import (
    _HAS_QUACK_SM100,
    W13_ACTIVATION_SWIGLU,
    sm100_swiglu_moe_combine_slots,
)


# ---------------------------------------------------------------------------
# Hierarchical Process Group Decomposition & Context Cache
# ---------------------------------------------------------------------------


@dataclass
class _HierEPContext:
    ep_group: Any
    ep_size: int
    rank: int
    node_id: int
    local_rank: int
    num_nodes: int
    local_ep_size: int
    intra_pg: Any
    rail_pg: Any
    intra_ws: Any
    device: torch.device
    rail_comb_stream: Any = None
    ev_l2_ready: Any = None
    ev_rail_done: Any = None
    meta_cnt_buf: Any = None
    h_meta_cnt: Any = None


_HIER_CTX_CACHE: dict[tuple[int, int], _HierEPContext] = {}
_HIER_CTX_UNSUPPORTED: set[tuple[int, int]] = set()


def _clear_hier_context_cache() -> None:
    _HIER_CTX_CACHE.clear()
    _HIER_CTX_UNSUPPORTED.clear()


def _resolve_global_ranks_and_hosts(
    ep_group: Any, ep_size: int, rank: int,
) -> tuple[list[int], list[bytes]] | None:
    c10d_mod = getattr(dist, "distributed_c10d", None)
    get_store = getattr(c10d_mod, "_get_process_group_store", None) if c10d_mod is not None else None
    if not callable(get_store):
        return None
    try:
        store = get_store(ep_group)
        global_ranks = [int(dist.get_global_rank(ep_group, r)) for r in range(ep_size)]
    except Exception:
        return None
    if not (0 <= rank < len(global_ranks)):
        return None

    tag = f"{ep_size}_{min(global_ranks)}_{max(global_ranks)}_{getattr(ep_group, 'group_name', 'ep')}"
    my_host = _local_host_identity()
    try:
        store.set(f"invrl_hier_host/{tag}/{rank}", my_host)
        hosts: list[bytes] = []
        for r in range(ep_size):
            raw = store.get(f"invrl_hier_host/{tag}/{r}")
            hb = raw.encode("utf-8") if isinstance(raw, str) else bytes(raw)
            if not hb:
                return None
            hosts.append(hb)
    except Exception:
        return None
    return global_ranks, hosts


def _split_intra_and_rail_groups(
    ep_group: Any,
    device: torch.device,
    global_ranks: list[int],
    num_nodes: int,
    local_ep_size: int,
    node_id: int,
    local_rank: int,
) -> tuple[Any, Any] | None:
    intra_splits = [
        [n * local_ep_size + lr for lr in range(local_ep_size)]
        for n in range(num_nodes)
    ]
    rail_splits = [
        [n * local_ep_size + lr for n in range(num_nodes)]
        for lr in range(local_ep_size)
    ]

    if device.type == "cuda":
        torch.cuda.current_stream(device).synchronize()
    warm = torch.ones((1,), dtype=torch.float32, device=device)
    dist.all_reduce(warm, group=ep_group)  # p2p-exempt: ensure parent NCCL communicator is initialized before split_group
    if device.type == "cuda":
        torch.cuda.current_stream(device).synchronize()

    intra_pg = None
    rail_pg = None
    split_fn = getattr(dist, "split_group", None)
    if callable(split_fn):
        try:
            intra_pg = split_fn(
                parent_pg=ep_group,
                split_ranks=intra_splits,
                group_desc="invrl_hier_intra",
            )
            rail_pg = split_fn(
                parent_pg=ep_group,
                split_ranks=rail_splits,
                group_desc="invrl_hier_rail",
            )
        except Exception:
            intra_pg = None
            rail_pg = None

    if intra_pg is None or rail_pg is None:
        # Fallback when default_pg has no bound_device_id (e.g. unit test spawn) and world matches ep_group.
        try:
            world_ws = int(dist.get_world_size())
        except Exception:
            world_ws = -1
        if world_ws != len(global_ranks):
            return None
        for n, grp in enumerate(intra_splits):
            pg = dist.new_group([global_ranks[r] for r in grp])
            if n == node_id:
                intra_pg = pg
        for lr, grp in enumerate(rail_splits):
            pg = dist.new_group([global_ranks[r] for r in grp])
            if lr == local_rank:
                rail_pg = pg

    if intra_pg is None or rail_pg is None:
        return None

    w_intra = torch.ones((1,), dtype=torch.float32, device=device)
    w_rail = torch.ones((1,), dtype=torch.float32, device=device)
    dist.all_reduce(w_intra, group=intra_pg)  # p2p-exempt: warm intra-node subgroup communicator
    dist.all_reduce(w_rail, group=rail_pg)  # p2p-exempt: warm cross-node rail subgroup communicator
    return intra_pg, rail_pg


def get_or_init_hier_context(
    ep_group: Any,
    device: torch.device,
    ep_size: int,
    rank: int,
    hidden: int = 2560,
    *,
    explicit_groups: tuple[int, int, int, int, Any, Any] | None = None,
) -> _HierEPContext | None:
    """Return cached 2-level hierarchical context ``(intra_pg + rail_pg)`` or None."""
    if ep_group is None or ep_size < 4 or device.type != "cuda":
        return None
    if not (is_sm100(device) and _HAS_QUACK_SM100):
        return None

    dev_idx = int(device.index) if device.index is not None else int(torch.cuda.current_device())
    cache_key = (id(ep_group), dev_idx)
    if cache_key in _HIER_CTX_UNSUPPORTED and explicit_groups is None:
        return None
    cached = _HIER_CTX_CACHE.get(cache_key)
    if cached is not None and cached.ep_group is ep_group and explicit_groups is None:
        return cached

    from .ep_all2all import _get_or_init_symm_workspace

    if explicit_groups is not None:
        num_nodes, local_ep_size, node_id, local_rank, intra_pg, rail_pg = explicit_groups
        if num_nodes < 2 or local_ep_size < 2 or ep_size != num_nodes * local_ep_size:
            return None
        _HIER_CTX_UNSUPPORTED.discard(cache_key)
        exp_cached = _HIER_CTX_CACHE.get(cache_key)
        if (
            exp_cached is not None
            and exp_cached.ep_group is ep_group
            and exp_cached.intra_pg is intra_pg
            and exp_cached.rail_pg is rail_pg
        ):
            return exp_cached
        intra_ws = _get_or_init_symm_workspace(
            intra_pg, device, local_ep_size, local_rank, hidden=hidden,
        )
        if not _collective_all_ok(ep_group, device, intra_ws is not None):
            return None
        ctx = _HierEPContext(
            ep_group=ep_group,
            ep_size=ep_size,
            rank=rank,
            node_id=node_id,
            local_rank=local_rank,
            num_nodes=num_nodes,
            local_ep_size=local_ep_size,
            intra_pg=intra_pg,
            rail_pg=rail_pg,
            intra_ws=intra_ws,
            device=device,
        )
        _HIER_CTX_CACHE[cache_key] = ctx
        return ctx

    resolved = _resolve_global_ranks_and_hosts(ep_group, ep_size, rank)
    if resolved is None:
        _HIER_CTX_UNSUPPORTED.add(cache_key)
        return None
    global_ranks, hosts = resolved

    host_runs: list[bytes] = []
    run_len = 0
    cur_host: bytes | None = None
    run_lengths: set[int] = set()
    for hb in hosts:
        if hb != cur_host:
            if cur_host is not None:
                run_lengths.add(run_len)
            cur_host = hb
            host_runs.append(hb)
            run_len = 1
        else:
            run_len += 1
    if cur_host is not None:
        run_lengths.add(run_len)

    num_nodes = len(host_runs)
    # Require >= 2 distinct physical nodes, equal contiguous ranks per node in [2..8].
    if (
        num_nodes < 2
        or len(run_lengths) != 1
        or len(set(host_runs)) != num_nodes
        or ep_size % num_nodes != 0
    ):
        _HIER_CTX_UNSUPPORTED.add(cache_key)
        return None
    local_ep_size = ep_size // num_nodes
    if local_ep_size < 2 or local_ep_size > 8:
        _HIER_CTX_UNSUPPORTED.add(cache_key)
        return None

    node_id = rank // local_ep_size
    local_rank = rank % local_ep_size
    subgroups = _split_intra_and_rail_groups(
        ep_group, device, global_ranks, num_nodes, local_ep_size, node_id, local_rank,
    )
    if not _collective_all_ok(ep_group, device, subgroups is not None):
        _HIER_CTX_UNSUPPORTED.add(cache_key)
        return None
    assert subgroups is not None
    intra_pg, rail_pg = subgroups

    intra_ws = _get_or_init_symm_workspace(
        intra_pg, device, local_ep_size, local_rank, hidden=hidden,
    )
    if not _collective_all_ok(ep_group, device, intra_ws is not None):
        _HIER_CTX_UNSUPPORTED.add(cache_key)
        return None

    ctx = _HierEPContext(
        ep_group=ep_group,
        ep_size=ep_size,
        rank=rank,
        node_id=node_id,
        local_rank=local_rank,
        num_nodes=num_nodes,
        local_ep_size=local_ep_size,
        intra_pg=intra_pg,
        rail_pg=rail_pg,
        intra_ws=intra_ws,
        device=device,
    )
    _HIER_CTX_CACHE[cache_key] = ctx
    return ctx


# ---------------------------------------------------------------------------
# Node-Level Deduplication, Unpack & 0-ULP Combine Kernels
# ---------------------------------------------------------------------------


@triton.jit
def _hier_node_dedup_hist_kernel(
    ids_ptr,
    tile_tok_counts_ptr,
    tile_slot_counts_ptr,
    m_tokens,
    E_node: tl.constexpr,
    E_total: tl.constexpr,
    K_TOP: tl.constexpr,
    NUM_NODES: tl.constexpr,
    TOKENS_PER_TILE: tl.constexpr,
):
    pid = tl.program_id(0).to(tl.int64)
    t_offs = pid * TOKENS_PER_TILE + tl.arange(0, TOKENS_PER_TILE).to(tl.int64)
    t_mask = t_offs < m_tokens
    base = t_offs * K_TOP
    for n in tl.static_range(NUM_NODES):
        cnt_n = tl.zeros((TOKENS_PER_TILE,), dtype=tl.int32)
        for k in tl.static_range(K_TOP):
            eid = tl.load(ids_ptr + base + k, mask=t_mask, other=-1)
            hit = t_mask & (eid >= 0) & (eid < E_total) & ((eid // E_node) == n)
            cnt_n += hit.to(tl.int32)
        tok_hit = (cnt_n > 0).to(tl.int32)
        tl.store(tile_tok_counts_ptr + pid * NUM_NODES + n, tl.sum(tok_hit, axis=0))
        tl.store(tile_slot_counts_ptr + pid * NUM_NODES + n, tl.sum(cnt_n, axis=0))


@triton.jit
def _hier_node_dedup_scan_kernel(
    tile_tok_counts_ptr,
    tile_slot_counts_ptr,
    meta_cnt_send_ptr,
    remote_tok_starts_ptr,
    n_tiles,
    MY_NODE: tl.constexpr,
    NUM_NODES: tl.constexpr,
    N_POW2: tl.constexpr,
    BLOCK_T: tl.constexpr,
):
    n_offs = tl.arange(0, N_POW2).to(tl.int64)
    n_mask = n_offs < NUM_NODES
    t_offs = tl.arange(0, BLOCK_T).to(tl.int64)
    run_tok = tl.zeros([N_POW2], dtype=tl.int32)
    run_slot = tl.zeros([N_POW2], dtype=tl.int32)
    for t0 in range(0, n_tiles, BLOCK_T):
        ts = t0 + t_offs
        mask = (ts[:, None] < n_tiles) & n_mask[None, :]
        off = ts[:, None] * NUM_NODES + n_offs[None, :]
        v_tok = tl.load(tile_tok_counts_ptr + off, mask=mask, other=0)
        excl_tok = tl.cumsum(v_tok, axis=0) - v_tok + run_tok[None, :]
        run_tok += tl.sum(v_tok, axis=0)
        tl.store(tile_tok_counts_ptr + off, excl_tok, mask=mask)

        v_slot = tl.load(tile_slot_counts_ptr + off, mask=mask, other=0)
        run_slot += tl.sum(v_slot, axis=0)

    is_rem = n_mask & (n_offs != MY_NODE)
    rem_tok = tl.where(is_rem, run_tok, 0)
    rem_starts = tl.cumsum(rem_tok, axis=0) - rem_tok
    tl.store(meta_cnt_send_ptr + n_offs * 2 + 0, run_tok.to(tl.int64), mask=n_mask)
    tl.store(meta_cnt_send_ptr + n_offs * 2 + 1, run_slot.to(tl.int64), mask=n_mask)
    tl.store(remote_tok_starts_ptr + n_offs, rem_starts, mask=n_mask)


@triton.jit
def _hier_node_dedup_scatter_kernel(
    ids_ptr,
    w_ptr,
    tile_tok_excl_ptr,
    remote_tok_starts_ptr,
    self_tok_ids_ptr,
    remote_tok_ids_ptr,
    ids_self_ptr,
    wts_self_ptr,
    meta_remote_i32_ptr,
    meta_remote_f32_ptr,
    node_tok_inv_ptr,
    m_tokens,
    MY_NODE: tl.constexpr,
    E_node: tl.constexpr,
    E_total: tl.constexpr,
    K_TOP: tl.constexpr,
    NUM_NODES: tl.constexpr,
    TOKENS_PER_TILE: tl.constexpr,
):
    pid = tl.program_id(0).to(tl.int64)
    t_offs = pid * TOKENS_PER_TILE + tl.arange(0, TOKENS_PER_TILE).to(tl.int64)
    t_mask = t_offs < m_tokens
    base = t_offs * K_TOP
    neg1 = tl.full((TOKENS_PER_TILE,), -1, dtype=tl.int32)
    z_f32 = tl.zeros((TOKENS_PER_TILE,), dtype=tl.float32)

    for n in tl.static_range(NUM_NODES):
        cnt_n = tl.zeros((TOKENS_PER_TILE,), dtype=tl.int32)
        for k in tl.static_range(K_TOP):
            eid = tl.load(ids_ptr + base + k, mask=t_mask, other=-1)
            hit = t_mask & (eid >= 0) & (eid < E_total) & ((eid // E_node) == n)
            cnt_n += hit.to(tl.int32)
        has_n = cnt_n > 0
        tok_tile_base = tl.load(tile_tok_excl_ptr + pid * NUM_NODES + n)
        tok_rel = tok_tile_base + tl.cumsum(has_n.to(tl.int32), axis=0) - 1

        if n == MY_NODE:
            s_dst = tok_rel.to(tl.int64)
            tl.store(self_tok_ids_ptr + s_dst, t_offs.to(tl.int32), mask=has_n)
            tl.store(
                node_tok_inv_ptr + t_offs * NUM_NODES + n,
                tl.where(has_n, s_dst.to(tl.int32), neg1),
                mask=t_mask,
            )
            for k in tl.static_range(K_TOP):
                eid = tl.load(ids_ptr + base + k, mask=t_mask, other=-1)
                wt = tl.load(w_ptr + base + k, mask=t_mask, other=0.0).to(tl.float32)
                hit = has_n & (eid >= 0) & (eid < E_total) & ((eid // E_node) == n)
                loc_eid = tl.where(hit, (eid - n * E_node).to(tl.int32), neg1)
                loc_wt = tl.where(hit, wt, z_f32)
                tl.store(ids_self_ptr + s_dst * K_TOP + k, loc_eid, mask=has_n)
                tl.store(wts_self_ptr + s_dst * K_TOP + k, loc_wt, mask=has_n)
        else:
            r_rank_start = tl.load(remote_tok_starts_ptr + n)
            r_dst = (r_rank_start + tok_rel).to(tl.int64)
            tl.store(remote_tok_ids_ptr + r_dst, t_offs.to(tl.int32), mask=has_n)
            tl.store(
                node_tok_inv_ptr + t_offs * NUM_NODES + n,
                tl.where(has_n, r_dst.to(tl.int32), neg1),
                mask=t_mask,
            )
            meta_stride = 2 * K_TOP
            for k in tl.static_range(K_TOP):
                eid = tl.load(ids_ptr + base + k, mask=t_mask, other=-1)
                wt = tl.load(w_ptr + base + k, mask=t_mask, other=0.0).to(tl.float32)
                hit = has_n & (eid >= 0) & (eid < E_total) & ((eid // E_node) == n)
                loc_eid = tl.where(hit, (eid - n * E_node).to(tl.int32), neg1)
                loc_wt = tl.where(hit, wt, z_f32)
                tl.store(meta_remote_i32_ptr + r_dst * meta_stride + k, loc_eid, mask=has_n)
                tl.store(meta_remote_f32_ptr + r_dst * meta_stride + K_TOP + k, loc_wt, mask=has_n)


@triton.jit
def _hier_gather_rows_kernel(
    src_ptr,
    idx_ptr,
    dst_ptr,
    H: tl.constexpr,
    BLOCK_H: tl.constexpr,
    UNMASKED_H: tl.constexpr,
):
    row = tl.program_id(0).to(tl.int64)
    src_row = tl.load(idx_ptr + row).to(tl.int64)
    src_base = src_row * H
    dst_base = row * H
    for h_tile in range(triton.cdiv(H, BLOCK_H)):
        col = h_tile * BLOCK_H + tl.arange(0, BLOCK_H)
        col64 = col.to(tl.int64)
        if UNMASKED_H:
            v = tl.load(src_ptr + src_base + col64)
            tl.store(dst_ptr + dst_base + col64, v)
        else:
            mask = col < H
            v = tl.load(src_ptr + src_base + col64, mask=mask, other=0.0)
            tl.store(dst_ptr + dst_base + col64, v, mask=mask)


@triton.jit
def _hier_unpack_meta_kernel(
    meta_i32_ptr,
    meta_f32_ptr,
    ids_dst_ptr,
    wts_dst_ptr,
    K_TOP: tl.constexpr,
):
    row = tl.program_id(0).to(tl.int64)
    meta_stride = 2 * K_TOP
    for k in tl.static_range(K_TOP):
        eid = tl.load(meta_i32_ptr + row * meta_stride + k)
        wt = tl.load(meta_f32_ptr + row * meta_stride + K_TOP + k)
        tl.store(ids_dst_ptr + row * K_TOP + k, eid)
        tl.store(wts_dst_ptr + row * K_TOP + k, wt)


@triton.jit
def _hier_home_leaf_tree_combine_kernel(
    y_self_ptr,
    y_rem_ptr,
    node_tok_inv_ptr,
    shared_leaves_ptr,
    out_ptr,
    m_local,
    H: tl.constexpr,
    MY_NODE: tl.constexpr,
    NUM_NODES: tl.constexpr,
    LEAVES_PER_NODE: tl.constexpr,
    NUM_LEAVES: tl.constexpr,
    HAS_SHARED: tl.constexpr,
    BLOCK_H: tl.constexpr,
    UNMASKED_H: tl.constexpr,
):
    """Exact 0-ULP leaf merge matching sm100_swiglu._ep{4,8}_k10_compact_reduce."""
    token = tl.program_id(0).to(tl.int64)
    plane = tl.full((), m_local, tl.int64) * H

    for h_tile in range(triton.cdiv(H, BLOCK_H)):
        col = h_tile * BLOCK_H + tl.arange(0, BLOCK_H)
        col64 = col.to(tl.int64)
        tok_off = token * H + col64
        mask = col < H

        # Collect canonical BF16 leaves 0..NUM_LEAVES-1 and apply exact binary tree.
        l0 = tl.zeros((BLOCK_H,), dtype=tl.float32)
        l1 = tl.zeros((BLOCK_H,), dtype=tl.float32)
        l2 = tl.zeros((BLOCK_H,), dtype=tl.float32)
        l3 = tl.zeros((BLOCK_H,), dtype=tl.float32)
        l4 = tl.zeros((BLOCK_H,), dtype=tl.float32)
        l5 = tl.zeros((BLOCK_H,), dtype=tl.float32)
        l6 = tl.zeros((BLOCK_H,), dtype=tl.float32)
        l7 = tl.zeros((BLOCK_H,), dtype=tl.float32)

        for n in tl.static_range(NUM_NODES):
            idx_n = tl.load(node_tok_inv_ptr + token * NUM_NODES + n).to(tl.int64)
            valid_n = idx_n >= 0
            row_n = tl.where(valid_n, idx_n, 0) * LEAVES_PER_NODE
            for v in tl.static_range(LEAVES_PER_NODE):
                g = n * LEAVES_PER_NODE + v
                off = (row_n + v) * H + col64
                if UNMASKED_H:
                    if n == MY_NODE:
                        lv = tl.load(y_self_ptr + off, mask=valid_n, other=0.0).to(tl.bfloat16)
                    else:
                        lv = tl.load(y_rem_ptr + off, mask=valid_n, other=0.0).to(tl.bfloat16)
                    if HAS_SHARED:
                        sh = tl.load(shared_leaves_ptr + g * plane + tok_off).to(tl.float32)
                        lv = (lv.to(tl.float32) + sh).to(tl.bfloat16)
                else:
                    m_ld = mask & valid_n
                    if n == MY_NODE:
                        lv = tl.load(y_self_ptr + off, mask=m_ld, other=0.0).to(tl.bfloat16)
                    else:
                        lv = tl.load(y_rem_ptr + off, mask=m_ld, other=0.0).to(tl.bfloat16)
                    if HAS_SHARED:
                        sh = tl.load(shared_leaves_ptr + g * plane + tok_off, mask=mask, other=0.0).to(tl.float32)
                        lv = (lv.to(tl.float32) + sh).to(tl.bfloat16)
                lv_f = lv.to(tl.float32)
                if g == 0:
                    l0 = lv_f
                elif g == 1:
                    l1 = lv_f
                elif g == 2:
                    l2 = lv_f
                elif g == 3:
                    l3 = lv_f
                elif g == 4:
                    l4 = lv_f
                elif g == 5:
                    l5 = lv_f
                elif g == 6:
                    l6 = lv_f
                elif g == 7:
                    l7 = lv_f

        p01 = (l0 + l1).to(tl.bfloat16)
        p23 = (l2 + l3).to(tl.bfloat16)
        if NUM_LEAVES == 4:
            res = (p01.to(tl.float32) + p23.to(tl.float32)).to(tl.bfloat16)
        else:
            q03 = (p01.to(tl.float32) + p23.to(tl.float32)).to(tl.bfloat16)
            p45 = (l4 + l5).to(tl.bfloat16)
            p67 = (l6 + l7).to(tl.bfloat16)
            q47 = (p45.to(tl.float32) + p67.to(tl.float32)).to(tl.bfloat16)
            res = (q03.to(tl.float32) + q47.to(tl.float32)).to(tl.bfloat16)

        if UNMASKED_H:
            tl.store(out_ptr + tok_off, res)
        else:
            tl.store(out_ptr + tok_off, res, mask=mask)


@triton.jit
def _hier_node_subtree_reduce_kernel(
    y_leaves_ptr,
    out_ptr,
    n_rows,
    H: tl.constexpr,
    LEAVES_PER_NODE: tl.constexpr,
    BLOCK_H: tl.constexpr,
    UNMASKED_H: tl.constexpr,
):
    """Exact 0-ULP remote-node binary-tree reduction over LEAVES_PER_NODE BF16 leaves -> 1 BF16 row."""
    row = tl.program_id(0).to(tl.int64)
    if row >= n_rows:
        return
    base = row * (LEAVES_PER_NODE * H)
    for h_tile in range(triton.cdiv(H, BLOCK_H)):
        col = h_tile * BLOCK_H + tl.arange(0, BLOCK_H)
        col64 = col.to(tl.int64)
        mask = col < H
        if UNMASKED_H:
            l0 = tl.load(y_leaves_ptr + base + 0 * H + col64, eviction_policy="evict_first").to(tl.float32)
            l1 = tl.load(y_leaves_ptr + base + 1 * H + col64, eviction_policy="evict_first").to(tl.float32)
            p01 = (l0 + l1).to(tl.bfloat16)
            if LEAVES_PER_NODE == 4:
                l2 = tl.load(y_leaves_ptr + base + 2 * H + col64, eviction_policy="evict_first").to(tl.float32)
                l3 = tl.load(y_leaves_ptr + base + 3 * H + col64, eviction_policy="evict_first").to(tl.float32)
                p23 = (l2 + l3).to(tl.bfloat16)
                res = (p01.to(tl.float32) + p23.to(tl.float32)).to(tl.bfloat16)
            else:
                res = p01
            tl.store(out_ptr + row * H + col64, res)
        else:
            l0 = tl.load(y_leaves_ptr + base + 0 * H + col64, mask=mask, other=0.0, eviction_policy="evict_first").to(tl.float32)
            l1 = tl.load(y_leaves_ptr + base + 1 * H + col64, mask=mask, other=0.0, eviction_policy="evict_first").to(tl.float32)
            p01 = (l0 + l1).to(tl.bfloat16)
            if LEAVES_PER_NODE == 4:
                l2 = tl.load(y_leaves_ptr + base + 2 * H + col64, mask=mask, other=0.0, eviction_policy="evict_first").to(tl.float32)
                l3 = tl.load(y_leaves_ptr + base + 3 * H + col64, mask=mask, other=0.0, eviction_policy="evict_first").to(tl.float32)
                p23 = (l2 + l3).to(tl.bfloat16)
                res = (p01.to(tl.float32) + p23.to(tl.float32)).to(tl.bfloat16)
            else:
                res = p01
            tl.store(out_ptr + row * H + col64, res, mask=mask)


@triton.jit
def _hier_home_reduced_tree_combine_kernel(
    y_self_red_ptr,
    y_rem_red_ptr,
    node_tok_inv_ptr,
    out_ptr,
    m_local,
    H: tl.constexpr,
    MY_NODE: tl.constexpr,
    NUM_NODES: tl.constexpr,
    BLOCK_H: tl.constexpr,
    UNMASKED_H: tl.constexpr,
):
    """Exact 0-ULP home combine over 1 pre-reduced canonical BF16 row per node (shared_leaves=None)."""
    token = tl.program_id(0).to(tl.int64)
    if token >= m_local:
        return
    inv_base = token * NUM_NODES
    i0 = tl.load(node_tok_inv_ptr + inv_base + 0).to(tl.int64)
    i1 = tl.load(node_tok_inv_ptr + inv_base + 1).to(tl.int64)
    if NUM_NODES == 4:
        i2 = tl.load(node_tok_inv_ptr + inv_base + 2).to(tl.int64)
        i3 = tl.load(node_tok_inv_ptr + inv_base + 3).to(tl.int64)
    for h_tile in range(triton.cdiv(H, BLOCK_H)):
        col = h_tile * BLOCK_H + tl.arange(0, BLOCK_H)
        col64 = col.to(tl.int64)
        mask = col < H
        v0 = i0 >= 0
        v1 = i1 >= 0
        p0_src = y_self_red_ptr if 0 == MY_NODE else y_rem_red_ptr
        p1_src = y_self_red_ptr if 1 == MY_NODE else y_rem_red_ptr
        o0 = tl.where(v0, i0, 0) * H + col64
        o1 = tl.where(v1, i1, 0) * H + col64
        if UNMASKED_H:
            q0 = tl.load(p0_src + o0, mask=v0, other=0.0, eviction_policy="evict_first").to(tl.float32)
            q1 = tl.load(p1_src + o1, mask=v1, other=0.0, eviction_policy="evict_first").to(tl.float32)
            if NUM_NODES == 4:
                v2 = i2 >= 0
                v3 = i3 >= 0
                p2_src = y_self_red_ptr if 2 == MY_NODE else y_rem_red_ptr
                p3_src = y_self_red_ptr if 3 == MY_NODE else y_rem_red_ptr
                o2 = tl.where(v2, i2, 0) * H + col64
                o3 = tl.where(v3, i3, 0) * H + col64
                q2 = tl.load(p2_src + o2, mask=v2, other=0.0, eviction_policy="evict_first").to(tl.float32)
                q3 = tl.load(p3_src + o3, mask=v3, other=0.0, eviction_policy="evict_first").to(tl.float32)
                q03 = (q0 + q1).to(tl.bfloat16)
                q47 = (q2 + q3).to(tl.bfloat16)
                res = (q03.to(tl.float32) + q47.to(tl.float32)).to(tl.bfloat16)
            else:
                res = (q0 + q1).to(tl.bfloat16)
            tl.store(out_ptr + token * H + col64, res)
        else:
            q0 = tl.load(p0_src + o0, mask=mask & v0, other=0.0, eviction_policy="evict_first").to(tl.float32)
            q1 = tl.load(p1_src + o1, mask=mask & v1, other=0.0, eviction_policy="evict_first").to(tl.float32)
            if NUM_NODES == 4:
                v2 = i2 >= 0
                v3 = i3 >= 0
                p2_src = y_self_red_ptr if 2 == MY_NODE else y_rem_red_ptr
                p3_src = y_self_red_ptr if 3 == MY_NODE else y_rem_red_ptr
                o2 = tl.where(v2, i2, 0) * H + col64
                o3 = tl.where(v3, i3, 0) * H + col64
                q2 = tl.load(p2_src + o2, mask=mask & v2, other=0.0, eviction_policy="evict_first").to(tl.float32)
                q3 = tl.load(p3_src + o3, mask=mask & v3, other=0.0, eviction_policy="evict_first").to(tl.float32)
                q03 = (q0 + q1).to(tl.bfloat16)
                q47 = (q2 + q3).to(tl.bfloat16)
                res = (q03.to(tl.float32) + q47.to(tl.float32)).to(tl.bfloat16)
            else:
                res = (q0 + q1).to(tl.bfloat16)
            tl.store(out_ptr + token * H + col64, res, mask=mask)


@triton.jit
def _hier_build_home_raw_inv_kernel(
    ids_ptr,
    node_tok_inv_ptr,
    self_slot_off_ptr,
    rem_slot_off_ptr,
    home_inv_out_ptr,
    self_slots_count,
    E_node: tl.constexpr,
    E_total: tl.constexpr,
    K_TOP: tl.constexpr,
    NUM_NODES: tl.constexpr,
    MY_NODE: tl.constexpr,
):
    token = tl.program_id(0).to(tl.int64)
    for k in tl.static_range(K_TOP):
        eid = tl.load(ids_ptr + token * K_TOP + k)
        valid = (eid >= 0) & (eid < E_total)
        if valid:
            n = eid // E_node
            u = tl.load(node_tok_inv_ptr + token * NUM_NODES + n).to(tl.int64)
            if n == MY_NODE:
                pos = tl.load(self_slot_off_ptr + u * K_TOP + k).to(tl.int32)
            else:
                pos = (self_slots_count + tl.load(rem_slot_off_ptr + u * K_TOP + k)).to(tl.int32)
            tl.store(home_inv_out_ptr + token * K_TOP + k, pos)
        else:
            tl.store(home_inv_out_ptr + token * K_TOP + k, -1)


@triton.jit
def _hier_home_dx_combine_kernel(
    dx_self_ptr,
    dx_rem_ptr,
    node_tok_inv_ptr,
    dx_out_ptr,
    H: tl.constexpr,
    MY_NODE: tl.constexpr,
    NUM_NODES: tl.constexpr,
    BLOCK_H: tl.constexpr,
    UNMASKED_H: tl.constexpr,
):
    token = tl.program_id(0).to(tl.int64)
    for h_tile in range(triton.cdiv(H, BLOCK_H)):
        col = h_tile * BLOCK_H + tl.arange(0, BLOCK_H)
        col64 = col.to(tl.int64)
        mask = col < H
        acc = tl.zeros((BLOCK_H,), dtype=tl.float32)
        for n in tl.static_range(NUM_NODES):
            idx_n = tl.load(node_tok_inv_ptr + token * NUM_NODES + n).to(tl.int64)
            valid_n = idx_n >= 0
            row_off = tl.where(valid_n, idx_n, 0) * H + col64
            if UNMASKED_H:
                if n == MY_NODE:
                    acc += tl.load(dx_self_ptr + row_off, mask=valid_n, other=0.0).to(tl.float32)
                else:
                    acc += tl.load(dx_rem_ptr + row_off, mask=valid_n, other=0.0).to(tl.float32)
            else:
                m_ld = mask & valid_n
                if n == MY_NODE:
                    acc += tl.load(dx_self_ptr + row_off, mask=m_ld, other=0.0).to(tl.float32)
                else:
                    acc += tl.load(dx_rem_ptr + row_off, mask=m_ld, other=0.0).to(tl.float32)
        if UNMASKED_H:
            tl.store(dx_out_ptr + token * H + col64, acc.to(dx_out_ptr.dtype.element_ty))
        else:
            tl.store(dx_out_ptr + token * H + col64, acc.to(dx_out_ptr.dtype.element_ty), mask=mask)


@triton.jit
def _hier_home_droute_scatter_kernel(
    ids_ptr,
    node_tok_inv_ptr,
    dr_self_ptr,
    dr_rem_ptr,
    dr_out_ptr,
    E_node: tl.constexpr,
    E_total: tl.constexpr,
    K_TOP: tl.constexpr,
    NUM_NODES: tl.constexpr,
    MY_NODE: tl.constexpr,
):
    token = tl.program_id(0).to(tl.int64)
    for k in tl.static_range(K_TOP):
        eid = tl.load(ids_ptr + token * K_TOP + k)
        valid = (eid >= 0) & (eid < E_total)
        if valid:
            n = eid // E_node
            u = tl.load(node_tok_inv_ptr + token * NUM_NODES + n).to(tl.int64)
            if n == MY_NODE:
                val = tl.load(dr_self_ptr + u * K_TOP + k)
            else:
                val = tl.load(dr_rem_ptr + u * K_TOP + k)
            tl.store(dr_out_ptr + token * K_TOP + k, val.to(dr_out_ptr.dtype.element_ty))
        else:
            tl.store(dr_out_ptr + token * K_TOP + k, 0.0)


# ---------------------------------------------------------------------------
# Hierarchical Forward & Backward Execution
# ---------------------------------------------------------------------------


def _gather_rows(src: torch.Tensor, idx: torch.Tensor, dst: torch.Tensor) -> None:
    n_rows = int(dst.shape[0])
    if n_rows == 0:
        return
    hidden = int(src.shape[1])
    bh = 512 if hidden % 512 == 0 else min(512, max(16, triton.next_power_of_2(hidden)))
    _hier_gather_rows_kernel[(n_rows,)](
        src,
        idx,
        dst,
        H=hidden,
        BLOCK_H=bh,
        UNMASKED_H=(hidden % bh == 0),
        num_warps=2 if hidden % 512 == 0 else 4,
    )


@triton.jit(do_not_specialize=["m_tokens"])
def _hier_gather_quant_pack_fp8_kernel(
    x_ptr,
    idx_ptr,
    out_fp8_ptr,
    out_i32_ptr,
    m_tokens,
    H: tl.constexpr,
    ROW_BYTES: tl.constexpr,
    ROW_I32: tl.constexpr,
    BLOCK_M: tl.constexpr,
):
    """Fuse Level-1 row gather + 1x128 UE8M0 FP8 pack (bit-exact vs _fp8_ep_quant_pack_local_kernel)."""
    pid_m = tl.program_id(0).to(tl.int64)
    pid_k4 = tl.program_id(1).to(tl.int64)
    m_offs = pid_m * BLOCK_M + tl.arange(0, BLOCK_M).to(tl.int64)
    m_mask = m_offs < m_tokens
    src_rows = tl.load(idx_ptr + m_offs, mask=m_mask, other=0).to(tl.int64)

    scale_i32_off = (H // 4) + pid_k4
    packed = tl.zeros([BLOCK_M], dtype=tl.uint32)
    for sub in tl.static_range(4):
        k_blk = pid_k4 * 4 + sub
        if k_blk * 128 < H:
            cols = k_blk * 128 + tl.arange(0, 128).to(tl.int64)
            vals = tl.load(
                x_ptr + src_rows[:, None] * H + cols[None, :],
                mask=m_mask[:, None],
                other=0.0,
                eviction_policy="evict_first",
            ).to(tl.float32)
            amax = tl.maximum(tl.max(tl.abs(vals), axis=1), 1e-4)
            scale_raw = tl.div_rn(amax, 448.0)
            exp_bits = (scale_raw.to(tl.int32, bitcast=True) + 0x007FFFFF) & 0x7F800000
            inv_scale = (0x7F000000 - exp_bits).to(tl.float32, bitcast=True)
            q_vals = tl.clamp(vals * inv_scale[:, None], -448.0, 448.0).to(
                out_fp8_ptr.dtype.element_ty
            )
            tl.store(
                out_fp8_ptr + m_offs[:, None] * ROW_BYTES + cols[None, :],
                q_vals,
                mask=m_mask[:, None],
            )
            eb = ((exp_bits >> 23) & 0xFF).to(tl.uint32)
            packed = packed | (eb << (sub * 8))
    tl.store(
        out_i32_ptr + m_offs * ROW_I32 + scale_i32_off,
        packed.to(tl.int32, bitcast=True),
        mask=m_mask,
    )


@triton.jit
def _hier_unpack_fp8_to_bf16_kernel(
    src_u8_ptr,
    dst_bf16_ptr,
    m_rows,
    H: tl.constexpr,
    ROW_BYTES: tl.constexpr,
    K_BLOCKS: tl.constexpr,
    BLOCK_M: tl.constexpr,
):
    """Unpack 1x128 UE8M0 FP8 rows back to BF16 (coalesced, bit-exact roundtrip)."""
    pid_m = tl.program_id(0).to(tl.int64)
    pid_k = tl.program_id(1).to(tl.int64)
    m_offs = pid_m * BLOCK_M + tl.arange(0, BLOCK_M).to(tl.int64)
    m_mask = m_offs < m_rows
    c_offs = pid_k * 128 + tl.arange(0, 128).to(tl.int64)
    q_ptr = src_u8_ptr.to(tl.pointer_type(tl.float8e4nv))
    row_src = m_offs * ROW_BYTES
    exp_u8 = tl.load(src_u8_ptr + row_src + H + pid_k, mask=m_mask, other=0, eviction_policy="evict_first").to(tl.int32)
    scale = (exp_u8 << 23).to(tl.float32, bitcast=True)
    q_vals = tl.load(
        q_ptr + row_src[:, None] + c_offs[None, :],
        mask=m_mask[:, None],
        other=0.0,
        eviction_policy="evict_first",
    ).to(tl.float32)
    out = (q_vals * scale[:, None]).to(tl.bfloat16)
    tl.store(
        dst_bf16_ptr + m_offs[:, None] * H + c_offs[None, :],
        out,
        mask=m_mask[:, None],
    )


def _hier_dispatch_level1(
    ctx: _HierEPContext,
    hidden_states: torch.Tensor,
    topk_weights: torch.Tensor,
    topk_ids_i32: torch.Tensor,
    local_experts: int,
    *,
    fp8_l1_pack: bool = False,
) -> dict[str, Any]:
    dev = hidden_states.device
    m_local, hidden = int(hidden_states.shape[0]), int(hidden_states.shape[1])
    top_k = int(topk_ids_i32.shape[1])
    num_nodes = ctx.num_nodes
    my_node = ctx.node_id
    e_node = ctx.local_ep_size * local_experts
    e_total = ctx.ep_size * local_experts
    n_pow2 = max(2, triton.next_power_of_2(num_nodes))

    meta_buf = ctx.meta_cnt_buf
    h_meta = ctx.h_meta_cnt
    if (
        meta_buf is None
        or meta_buf.shape != (2, num_nodes, 2)
        or meta_buf.device != dev
    ):
        meta_buf = torch.empty((2, num_nodes, 2), dtype=torch.int64, device=dev)
        h_meta = torch.empty((2, num_nodes, 2), dtype=torch.int64, pin_memory=(dev.type == "cuda"))
        ctx.meta_cnt_buf = meta_buf
        ctx.h_meta_cnt = h_meta
    meta_cnt_send = meta_buf[0]
    meta_cnt_recv = meta_buf[1]
    if m_local > 0:
        tpb = 128
        n_tiles = triton.cdiv(m_local, tpb)
        tile_tok_counts = torch.empty((n_tiles, num_nodes), dtype=torch.int32, device=dev)
        tile_slot_counts = torch.empty((n_tiles, num_nodes), dtype=torch.int32, device=dev)
        block_t = min(64, max(2, triton.next_power_of_2(n_tiles)))
        remote_tok_starts = torch.empty((num_nodes,), dtype=torch.int32, device=dev)
        _hier_node_dedup_hist_kernel[(n_tiles,)](
            topk_ids_i32.view(-1),
            tile_tok_counts,
            tile_slot_counts,
            m_local,
            E_node=e_node,
            E_total=e_total,
            K_TOP=top_k,
            NUM_NODES=num_nodes,
            TOKENS_PER_TILE=tpb,
            num_warps=4,
        )
        _hier_node_dedup_scan_kernel[(1,)](
            tile_tok_counts,
            tile_slot_counts,
            meta_cnt_send.view(-1),
            remote_tok_starts,
            n_tiles,
            MY_NODE=my_node,
            NUM_NODES=num_nodes,
            N_POW2=n_pow2,
            BLOCK_T=block_t,
            num_warps=4,
        )
        del tile_slot_counts
    else:
        meta_cnt_send.zero_()
        n_tiles = 0
        tpb = 128
        tile_tok_counts = None
        remote_tok_starts = torch.zeros((num_nodes,), dtype=torch.int32, device=dev)

    dist.all_to_all_single(  # p2p-exempt: rail-aligned Level-1 count exchange across nodes
        meta_cnt_recv, meta_cnt_send, group=ctx.rail_pg,
    )
    h_meta.copy_(meta_buf, non_blocking=False)  # host-sync-ok: single pinned 64B D2H for rail_pg split counts
    cnt_pair = h_meta.tolist()  # host-sync-ok: CPU pinned list after sync copy above

    send_tok_list = [int(cnt_pair[0][n][0]) for n in range(num_nodes)]  # host-sync-ok: indexing CPU list cnt_pair from above read
    send_slot_list = [int(cnt_pair[0][n][1]) for n in range(num_nodes)]  # host-sync-ok: indexing CPU list cnt_pair from above read
    recv_tok_list = [int(cnt_pair[1][n][0]) for n in range(num_nodes)]  # host-sync-ok: indexing CPU list cnt_pair from above read
    recv_slot_list = [int(cnt_pair[1][n][1]) for n in range(num_nodes)]  # host-sync-ok: indexing CPU list cnt_pair from above read

    c_self = send_tok_list[my_node]
    c_self_slots = send_slot_list[my_node]
    send_tok_ib = [0 if n == my_node else send_tok_list[n] for n in range(num_nodes)]
    recv_tok_ib = [0 if n == my_node else recv_tok_list[n] for n in range(num_nodes)]
    send_slot_ib = [0 if n == my_node else send_slot_list[n] for n in range(num_nodes)]
    recv_slot_ib = [0 if n == my_node else recv_slot_list[n] for n in range(num_nodes)]
    n_remote_send = sum(send_tok_ib)
    m_remote_recv = sum(recv_tok_ib)
    m_node = c_self + m_remote_recv
    node_valid_slots = c_self_slots + sum(recv_slot_ib)

    self_tok_ids = torch.empty((c_self,), dtype=torch.int32, device=dev)
    remote_tok_ids = torch.empty((n_remote_send,), dtype=torch.int32, device=dev)
    ids_self = torch.empty((c_self, top_k), dtype=torch.int32, device=dev)
    wts_self = torch.empty((c_self, top_k), dtype=torch.float32, device=dev)
    meta_remote_send = torch.empty((n_remote_send, 2 * top_k), dtype=torch.int32, device=dev)
    node_tok_inv = torch.empty((m_local, num_nodes), dtype=torch.int32, device=dev)

    if m_local > 0:
        assert tile_tok_counts is not None
        _hier_node_dedup_scatter_kernel[(n_tiles,)](
            topk_ids_i32.view(-1),
            topk_weights.view(-1),
            tile_tok_counts,
            remote_tok_starts,
            self_tok_ids if c_self > 0 else get_dummy_out_buf(dev, torch.int32),
            remote_tok_ids if n_remote_send > 0 else get_dummy_out_buf(dev, torch.int32),
            ids_self.view(-1) if c_self > 0 else get_dummy_out_buf(dev, torch.int32),
            wts_self.view(-1) if c_self > 0 else get_dummy_out_buf(dev, torch.float32),
            meta_remote_send.view(-1) if n_remote_send > 0 else get_dummy_out_buf(dev, torch.int32),
            meta_remote_send.view(torch.float32).view(-1)
            if n_remote_send > 0
            else get_dummy_out_buf(dev, torch.float32),
            node_tok_inv.view(-1),
            m_local,
            MY_NODE=my_node,
            E_node=e_node,
            E_total=e_total,
            K_TOP=top_k,
            NUM_NODES=num_nodes,
            TOKENS_PER_TILE=tpb,
            num_warps=4,
        )
        del tile_tok_counts

    x_node = torch.empty((m_node, hidden), dtype=torch.bfloat16, device=dev)
    ids_node = torch.empty((m_node, top_k), dtype=torch.int32, device=dev)
    wts_node = torch.empty((m_node, top_k), dtype=torch.float32, device=dev)
    meta_remote_recv = torch.empty((m_remote_recv, 2 * top_k), dtype=torch.int32, device=dev)
    use_fp8_l1 = bool(
        fp8_l1_pack
        and is_sm100(dev)
        and hidden_states.dtype == torch.bfloat16
        and hidden > 0
        and (hidden % 128 == 0)
    )
    row_bytes_fp8 = 0
    x_rem_fp8_recv = None
    if use_fp8_l1:
        from .ep_all2all import _fp8_packed_row_layout
        _, row_bytes_fp8, _ = _fp8_packed_row_layout(hidden)
        if (row_bytes_fp8 % 32) != 0:
            use_fp8_l1 = False
    x_remote_send: torch.Tensor | None = None
    if use_fp8_l1:
        x_rem_fp8_send = torch.empty((n_remote_send, row_bytes_fp8), dtype=torch.uint8, device=dev)
        if n_remote_send > 0:
            bm_q = 8
            k4_q = triton.cdiv(hidden, 512)
            _hier_gather_quant_pack_fp8_kernel[(triton.cdiv(n_remote_send, bm_q), k4_q)](
                hidden_states,
                remote_tok_ids,
                x_rem_fp8_send.view(torch.float8_e4m3fn),
                x_rem_fp8_send.view(torch.int32),
                n_remote_send,
                H=hidden,
                ROW_BYTES=row_bytes_fp8,
                ROW_I32=(row_bytes_fp8 // 4),
                BLOCK_M=bm_q,
                num_warps=4,
            )
        x_rem_fp8_recv = torch.empty((m_remote_recv, row_bytes_fp8), dtype=torch.uint8, device=dev)
        work_x = dist.all_to_all_single(  # p2p-exempt: rail-aligned FP8-packed deduplicated token IB dispatch (-49.4% bytes)
            x_rem_fp8_recv,
            x_rem_fp8_send,
            output_split_sizes=recv_tok_ib,
            input_split_sizes=send_tok_ib,
            group=ctx.rail_pg,
            async_op=True,
        )
    else:
        x_remote_send = torch.empty((n_remote_send, hidden), dtype=torch.bfloat16, device=dev)
        _gather_rows(hidden_states, remote_tok_ids, x_remote_send)
        work_x = dist.all_to_all_single(  # p2p-exempt: rail-aligned deduplicated token vector IB dispatch
            x_node[:m_remote_recv],
            x_remote_send,
            output_split_sizes=recv_tok_ib,
            input_split_sizes=send_tok_ib,
            group=ctx.rail_pg,
            async_op=True,
        )
    work_m = dist.all_to_all_single(  # p2p-exempt: rail-aligned deduplicated token routing metadata IB dispatch
        meta_remote_recv,
        meta_remote_send,
        output_split_sizes=recv_tok_ib,
        input_split_sizes=send_tok_ib,
        group=ctx.rail_pg,
        async_op=True,
    )
    if c_self > 0:
        _gather_rows(hidden_states, self_tok_ids, x_node[m_remote_recv:])
        ids_node[m_remote_recv:].copy_(ids_self)
        wts_node[m_remote_recv:].copy_(wts_self)
    try:
        if work_m is not None:
            work_m.wait()
        if m_remote_recv > 0:
            _hier_unpack_meta_kernel[(m_remote_recv,)](
                meta_remote_recv.view(-1),
                meta_remote_recv.view(torch.float32).view(-1),
                ids_node[:m_remote_recv].view(-1),
                wts_node[:m_remote_recv].view(-1),
                K_TOP=top_k,
                num_warps=4,
            )
    finally:
        if work_x is not None:
            work_x.wait()
    del meta_remote_recv
    if use_fp8_l1:
        assert x_rem_fp8_recv is not None
        if m_remote_recv > 0:
            bm_u = 16
            k_blocks = hidden // 128
            _hier_unpack_fp8_to_bf16_kernel[(triton.cdiv(m_remote_recv, bm_u), k_blocks)](
                x_rem_fp8_recv,
                x_node[:m_remote_recv],
                m_remote_recv,
                H=hidden,
                ROW_BYTES=row_bytes_fp8,
                K_BLOCKS=k_blocks,
                BLOCK_M=bm_u,
                num_warps=4,
            )
        del x_rem_fp8_recv, x_rem_fp8_send
    else:
        del x_remote_send

    return {
        "m_node": m_node,
        "node_valid_slots": node_valid_slots,
        "c_self": c_self,
        "c_self_slots": c_self_slots,
        "n_remote_send": n_remote_send,
        "m_remote_recv": m_remote_recv,
        "send_tok_ib": send_tok_ib,
        "recv_tok_ib": recv_tok_ib,
        "send_slot_ib": send_slot_ib,
        "recv_slot_ib": recv_slot_ib,
        "self_tok_ids": self_tok_ids,
        "remote_tok_ids": remote_tok_ids,
        "ids_self": ids_self,
        "meta_remote_send": meta_remote_send,
        "node_tok_inv": node_tok_inv,
        "x_node": x_node,
        "ids_node": ids_node,
        "wts_node": wts_node,
    }


def _hier_combine_level1(
    ctx: _HierEPContext,
    info: dict[str, Any],
    *,
    y_node_out: torch.Tensor,
    y_slots_node: torch.Tensor | None,
    topk_weights: torch.Tensor,
    topk_ids_i32: torch.Tensor,
    local_experts: int,
    leaves: int,
    shared_leaves: torch.Tensor | None,
    out_buf: torch.Tensor,
    use_leaf_tree: bool,
    leaves_per_node: int,
    pre_reduced: bool = False,
) -> torch.Tensor:
    dev = out_buf.device
    m_local, hidden = int(out_buf.shape[0]), int(out_buf.shape[1])
    top_k = int(topk_ids_i32.shape[1])
    c_self: int = info["c_self"]
    n_remote_send: int = info["n_remote_send"]
    m_remote_recv: int = info["m_remote_recv"]
    m_node: int = info["m_node"]
    send_tok_ib: list[int] = info["send_tok_ib"]
    recv_tok_ib: list[int] = info["recv_tok_ib"]

    if use_leaf_tree:
        if pre_reduced:
            y_rem_recv = y_node_out[:m_remote_recv] if m_remote_recv > 0 else torch.empty((0, hidden), dtype=torch.bfloat16, device=dev)
            y_self = y_node_out[m_remote_recv:]
            prefired = info.pop("prefired_l1_comb", None)
            if prefired is not None:
                y_rem_back_red, work_back, ev_rail_done = prefired
                if work_back is not None:
                    work_back.wait()
                if ev_rail_done is not None and dev.type == "cuda":
                    torch.cuda.current_stream(dev).wait_event(ev_rail_done)
            else:
                y_rem_back_red = torch.empty((n_remote_send, hidden), dtype=torch.bfloat16, device=dev)
                dist.all_to_all_single(  # p2p-exempt: rail-aligned fused pre-reduced canonical node subtree combine
                    y_rem_back_red,
                    y_rem_recv,
                    output_split_sizes=send_tok_ib,
                    input_split_sizes=recv_tok_ib,
                    group=ctx.rail_pg,
                )
            if m_local > 0:
                bh_c = 512 if hidden % 512 == 0 else min(512, max(16, triton.next_power_of_2(hidden)))
                dummy_y = torch.empty((1,), dtype=torch.bfloat16, device=dev)
                _hier_home_reduced_tree_combine_kernel[(m_local,)](
                    y_self.view(-1) if c_self > 0 else dummy_y,
                    y_rem_back_red.view(-1) if n_remote_send > 0 else dummy_y,
                    info["node_tok_inv"].view(-1),
                    out_buf,
                    m_local,
                    H=hidden,
                    MY_NODE=ctx.node_id,
                    NUM_NODES=ctx.num_nodes,
                    BLOCK_H=bh_c,
                    UNMASKED_H=(hidden % bh_c == 0),
                    num_warps=4 if bh_c >= 512 else 2,
                    enable_fp_fusion=False,
                )
            return out_buf
        y_leaves = y_node_out.view(m_node, leaves_per_node, hidden)
        y_rem_recv = y_leaves[:m_remote_recv] if m_remote_recv > 0 else torch.empty((0, leaves_per_node, hidden), dtype=torch.bfloat16, device=dev)
        y_self = y_leaves[m_remote_recv:]
        if shared_leaves is None and leaves_per_node in (2, 4) and ctx.num_nodes in (2, 4):
            # Exact 0-ULP remote-node subtree pre-reduction: cuts rail IB combine 2x (4n) or 4x (2n).
            bh_r = 512 if hidden % 512 == 0 else min(512, max(16, triton.next_power_of_2(hidden)))
            unmasked_r = (hidden % bh_r) == 0
            nw_r = 4 if bh_r >= 512 else 2
            y_rem_red = torch.empty((m_remote_recv, hidden), dtype=torch.bfloat16, device=dev)
            if m_remote_recv > 0:
                _hier_node_subtree_reduce_kernel[(m_remote_recv,)](
                    y_rem_recv.view(-1),
                    y_rem_red.view(-1),
                    m_remote_recv,
                    H=hidden,
                    LEAVES_PER_NODE=leaves_per_node,
                    BLOCK_H=bh_r,
                    UNMASKED_H=unmasked_r,
                    num_warps=nw_r,
                    enable_fp_fusion=False,
                )
            y_rem_back_red = torch.empty((n_remote_send, hidden), dtype=torch.bfloat16, device=dev)
            work_back = dist.all_to_all_single(  # p2p-exempt: rail-aligned pre-reduced canonical node subtree combine
                y_rem_back_red,
                y_rem_red,
                output_split_sizes=send_tok_ib,
                input_split_sizes=recv_tok_ib,
                group=ctx.rail_pg,
                async_op=True,
            )
            y_self_red = torch.empty((c_self, hidden), dtype=torch.bfloat16, device=dev)
            if c_self > 0:
                _hier_node_subtree_reduce_kernel[(c_self,)](
                    y_self.view(-1),
                    y_self_red.view(-1),
                    c_self,
                    H=hidden,
                    LEAVES_PER_NODE=leaves_per_node,
                    BLOCK_H=bh_r,
                    UNMASKED_H=unmasked_r,
                    num_warps=nw_r,
                    enable_fp_fusion=False,
                )
            if work_back is not None:
                work_back.wait()
            if m_local > 0:
                bh_c = 512 if hidden % 512 == 0 else min(512, max(16, triton.next_power_of_2(hidden)))
                dummy_y = torch.empty((1,), dtype=torch.bfloat16, device=dev)
                _hier_home_reduced_tree_combine_kernel[(m_local,)](
                    y_self_red.view(-1) if c_self > 0 else dummy_y,
                    y_rem_back_red.view(-1) if n_remote_send > 0 else dummy_y,
                    info["node_tok_inv"].view(-1),
                    out_buf,
                    m_local,
                    H=hidden,
                    MY_NODE=ctx.node_id,
                    NUM_NODES=ctx.num_nodes,
                    BLOCK_H=bh_c,
                    UNMASKED_H=(hidden % bh_c == 0),
                    num_warps=4 if bh_c >= 512 else 2,
                    enable_fp_fusion=False,
                )
            return out_buf
        y_rem_back = torch.empty((n_remote_send, leaves_per_node, hidden), dtype=torch.bfloat16, device=dev)
        dist.all_to_all_single(  # p2p-exempt: rail-aligned pre-reduced canonical leaf combine
            y_rem_back,
            y_rem_recv,
            output_split_sizes=send_tok_ib,
            input_split_sizes=recv_tok_ib,
            group=ctx.rail_pg,
        )
        if m_local > 0:
            bh = 256 if (hidden % 256 == 0 and m_local >= 8192) else (512 if hidden % 512 == 0 else min(512, max(16, triton.next_power_of_2(hidden))))
            unmasked_h = (hidden % bh) == 0
            dummy_y = torch.empty((1,), dtype=torch.bfloat16, device=dev)
            _hier_home_leaf_tree_combine_kernel[(m_local,)](
                y_self.view(-1) if c_self > 0 else dummy_y,
                y_rem_back.view(-1) if n_remote_send > 0 else dummy_y,
                info["node_tok_inv"].view(-1),
                shared_leaves if shared_leaves is not None else dummy_y,
                out_buf,
                m_local,
                H=hidden,
                MY_NODE=ctx.node_id,
                NUM_NODES=ctx.num_nodes,
                LEAVES_PER_NODE=leaves_per_node,
                NUM_LEAVES=leaves,
                HAS_SHARED=(shared_leaves is not None),
                BLOCK_H=bh,
                UNMASKED_H=unmasked_h,
                num_warps=2 if bh == 256 or (bh == 512 and leaves == 4) else 4,
                enable_fp_fusion=False,
            )
        return out_buf

    # Fallback (ep_tree_leaves == 0 or leaves % num_nodes != 0): compact valid slots over IB.
    assert y_slots_node is not None
    c_self_slots: int = info["c_self_slots"]
    send_slot_ib: list[int] = info["send_slot_ib"]
    recv_slot_ib: list[int] = info["recv_slot_ib"]
    rem_send_slots = sum(send_slot_ib)

    rem_recv_slots = sum(recv_slot_ib)
    y_slots_rem_recv = y_slots_node[:rem_recv_slots]
    y_slots_self = y_slots_node[rem_recv_slots:]
    y_slots_rem_back = torch.empty((rem_send_slots, hidden), dtype=torch.bfloat16, device=dev)
    dist.all_to_all_single(  # p2p-exempt: rail-aligned valid routed slot combine
        y_slots_rem_back,
        y_slots_rem_recv,
        output_split_sizes=send_slot_ib,
        input_split_sizes=recv_slot_ib,
        group=ctx.rail_pg,
    )
    total_home_slots = c_self_slots + rem_send_slots
    if m_local == 0:
        return out_buf
    if total_home_slots == 0:
        y_slots_all = torch.zeros((1, hidden), dtype=torch.bfloat16, device=dev)
        home_inv = torch.full((m_local * top_k,), -1, dtype=torch.int32, device=dev)
    else:
        y_slots_all = torch.cat((y_slots_self, y_slots_rem_back), dim=0)
        home_inv = torch.empty((m_local * top_k,), dtype=torch.int32, device=dev)
        ids_self = info["ids_self"]
        meta_remote_send = info["meta_remote_send"]
        if c_self > 0:
            v_self = (ids_self.view(-1) >= 0).to(torch.int32)
            off_self = (torch.cumsum(v_self, dim=0) - 1).to(torch.int32)
        else:
            off_self = torch.empty((1,), dtype=torch.int32, device=dev)
        if n_remote_send > 0:
            v_rem = (meta_remote_send[:, :top_k].reshape(-1) >= 0).to(torch.int32)
            off_rem = (torch.cumsum(v_rem, dim=0) - 1).to(torch.int32)
        else:
            off_rem = torch.empty((1,), dtype=torch.int32, device=dev)
        _hier_build_home_raw_inv_kernel[(m_local,)](
            topk_ids_i32.view(-1),
            info["node_tok_inv"].view(-1),
            off_self,
            off_rem,
            home_inv,
            c_self_slots,
            E_node=ctx.local_ep_size * local_experts,
            E_total=ctx.ep_size * local_experts,
            K_TOP=top_k,
            NUM_NODES=ctx.num_nodes,
            MY_NODE=ctx.node_id,
            num_warps=4,
        )
    return sm100_swiglu_moe_combine_slots(
        y_slots_all,
        topk_weights,
        topk_ids_i32,
        ctx.ep_size * local_experts,
        inverse=home_inv,
        out=out_buf,
        ep_tree_leaves=leaves,
        shared_leaves=shared_leaves,
    )


def _hier_run_level2_forward(
    ctx: _HierEPContext,
    info: dict[str, Any],
    gate_up_weight: torch.Tensor,
    down_weight: torch.Tensor,
    *,
    use_leaf_tree: bool,
    leaves_per_node: int,
    save_state_for_bwd: bool,
    is_capturing: bool,
    max_save_uniq_tokens: int | None = None,
    fp8_w8a8: bool = False,
    fp8_use_ue8m0: bool = True,
    activation: int = W13_ACTIVATION_SWIGLU,
    gate_softcap: float = 0.0,
    up_softcap: float = 0.0,
    fp8_backward: bool = False,
    pre_reduce_subtree: bool = False,
):
    from .ep_all2all import _p2p_stream_forward_waves

    ws = ctx.intra_ws
    dev = gate_up_weight.device
    m_node: int = info["m_node"]
    node_valid_slots: int = info["node_valid_slots"]
    m_per_node_rank = ws.shm.exchange(m_node)
    valid_slots_per_node_rank = ws.shm.exchange(node_valid_slots)
    m_node_total = sum(m_per_node_rank)
    hidden = int(info["x_node"].shape[1])

    did_save_waves = bool(
        save_state_for_bwd
        and (max_save_uniq_tokens is None or m_node_total <= max_save_uniq_tokens)
    )
    fused_subtree = bool(
        pre_reduce_subtree
        and use_leaf_tree
        and not did_save_waves
        and leaves_per_node in (4, 8)
        and leaves_per_node == ctx.local_ep_size
    )
    if m_node_total == 0:
        if use_leaf_tree and not fused_subtree:
            y_empty = torch.empty((0, leaves_per_node, hidden), dtype=torch.bfloat16, device=dev)
        else:
            y_empty = torch.empty((0, hidden), dtype=torch.bfloat16, device=dev)
        return y_empty, None, m_per_node_rank, valid_slots_per_node_rank, 0, False

    if use_leaf_tree:
        multi_leaf_count = 0 if fused_subtree else (leaves_per_node if leaves_per_node > 1 else 0)
        raw_slot_out = None
        raw_slot_dest = None
    else:
        multi_leaf_count = 0
        ids_flat = info["ids_node"].view(-1)
        valid_flat = ids_flat >= 0
        raw_slot_dest = torch.where(
            valid_flat,
            (torch.cumsum(valid_flat.to(torch.int32), dim=0) - 1).to(torch.int32),
            -1,
        )
        raw_slot_out = torch.empty((node_valid_slots, hidden), dtype=torch.bfloat16, device=dev)

    lvl2_out_buf: torch.Tensor | None = None
    on_wave_out_done = None
    rail_state: dict[str, Any] = {"fired": False, "work": None, "y_rem_back_red": None, "ev_done": None}
    m_rem_recv = int(info.get("m_remote_recv", 0))
    c_self_info = int(info.get("c_self", 0))
    if (
        fused_subtree
        and not is_capturing
        and dev.type == "cuda"
        and m_rem_recv > 0
        and c_self_info > 0
        and "n_remote_send" in info
        and "send_tok_ib" in info
        and "recv_tok_ib" in info
    ):
        if ctx.rail_comb_stream is None:
            ctx.rail_comb_stream = torch.cuda.Stream(device=dev, priority=-1)
            ctx.ev_l2_ready = torch.cuda.Event()
            ctx.ev_rail_done = torch.cuda.Event()
        lvl2_out_buf = torch.empty((m_node, hidden), dtype=torch.bfloat16, device=dev)
        n_rem_send_info = int(info["n_remote_send"])  # host-sync-ok: CPU dict int
        send_tok_ib_info = info["send_tok_ib"]
        recv_tok_ib_info = info["recv_tok_ib"]
        rail_stream = ctx.rail_comb_stream
        ev_l2_ready = ctx.ev_l2_ready
        ev_rail_done = ctx.ev_rail_done
        done_ranges: dict[int, int] = {}
        cov = [0]

        def _on_wave_out_done(w_lo: int, w_hi: int) -> None:
            if rail_state["fired"]:
                return
            if w_hi > done_ranges.get(w_lo, -1):
                done_ranges[w_lo] = w_hi
            while cov[0] in done_ranges:
                cov[0] = done_ranges.pop(cov[0])
            # Fire Level-1 IB combine early only when remote rows finish before the final self tail wave.
            if cov[0] >= m_rem_recv and cov[0] < m_node:
                assert lvl2_out_buf is not None
                rail_state["fired"] = True
                main_st = torch.cuda.current_stream(dev)
                y_rem_back = torch.empty((n_rem_send_info, hidden), dtype=torch.bfloat16, device=dev)
                ev_l2_ready.record(main_st)
                rail_stream.wait_event(ev_l2_ready)
                y_rem_back.record_stream(rail_stream)
                lvl2_out_buf.record_stream(rail_stream)
                with torch.cuda.device(dev), torch.cuda.stream(rail_stream):
                    work_b = dist.all_to_all_single(  # p2p-exempt: overlapped rail-aligned pre-reduced Level-1 combine
                        y_rem_back,
                        lvl2_out_buf[:m_rem_recv],
                        output_split_sizes=send_tok_ib_info,
                        input_split_sizes=recv_tok_ib_info,
                        group=ctx.rail_pg,
                        async_op=True,
                    )
                    ev_rail_done.record(rail_stream)
                rail_state["work"] = work_b
                rail_state["y_rem_back_red"] = y_rem_back
                rail_state["ev_done"] = ev_rail_done

        on_wave_out_done = _on_wave_out_done

    info.pop("prefired_l1_comb", None)
    try:
        y_node_out, saved_waves = _p2p_stream_forward_waves(
            ws,
            info["x_node"],
            gate_up_weight,
            down_weight,
            info["wts_node"],
            info["ids_node"],
            m_per_rank=m_per_node_rank,
            ep_tree_leaves=(
                leaves_per_node
                if (use_leaf_tree and leaves_per_node == getattr(ctx, "local_ep_size", 0) and not did_save_waves)
                else 0
            ),
            shared_leaves=None,
            out=lvl2_out_buf,
            save_state_for_bwd=did_save_waves,
            is_capturing=is_capturing,
            exact_recv_bounds=bool(not use_leaf_tree or did_save_waves),
            max_send_slots_hint=node_valid_slots,
            valid_slots_per_rank=valid_slots_per_node_rank,
            multi_leaf_count=multi_leaf_count,
            raw_slot_out=raw_slot_out,
            raw_slot_dest=raw_slot_dest,
            fp8_w8a8=fp8_w8a8,
            fp8_use_ue8m0=fp8_use_ue8m0,
            activation=activation,
            gate_softcap=gate_softcap,
            up_softcap=up_softcap,
            fp8_backward=fp8_backward,
            **({"on_wave_out_done": on_wave_out_done} if on_wave_out_done is not None else {}),
        )
    except BaseException:
        if rail_state["fired"]:
            if rail_state["work"] is not None:
                rail_state["work"].wait()
            if rail_state["ev_done"] is not None:
                torch.cuda.current_stream(dev).wait_event(rail_state["ev_done"])
        raise
    if rail_state["fired"]:
        info["prefired_l1_comb"] = (
            rail_state["y_rem_back_red"],
            rail_state["work"],
            rail_state["ev_done"],
        )
    return (
        (raw_slot_out if not use_leaf_tree else y_node_out),
        saved_waves,
        m_per_node_rank,
        valid_slots_per_node_rank,
        m_node_total,
        did_save_waves,
    )


def hier_ep_all2all_moe_forward(
    hier_ctx: _HierEPContext,
    hidden_states: torch.Tensor,
    gate_up_weight: torch.Tensor,
    down_weight: torch.Tensor,
    topk_weights: torch.Tensor,
    topk_ids_i32: torch.Tensor,
    *,
    local_experts: int,
    leaves: int,
    shared_leaves: torch.Tensor | None,
    out: torch.Tensor | None,
    fp8_w8a8: bool = False,
    fp8_use_ue8m0: bool = True,
    activation: int = W13_ACTIVATION_SWIGLU,
    gate_softcap: float = 0.0,
    up_softcap: float = 0.0,
) -> torch.Tensor:
    """Inference/eval 0-ULP hierarchical EP All-to-All forward."""
    from .ep_all2all import _validate_ep_fp8_args

    dev = hidden_states.device
    m_local, hidden = int(hidden_states.shape[0]), int(hidden_states.shape[1])
    _validate_ep_fp8_args(fp8_w8a8, fp8_use_ue8m0, hidden, int(down_weight.shape[2]))
    top_k = int(topk_ids_i32.shape[1])
    use_leaf_tree = (top_k == 10 and leaves in (4, 8) and leaves % hier_ctx.num_nodes == 0)
    leaves_per_node = (leaves // hier_ctx.num_nodes) if use_leaf_tree else 0
    is_capturing = torch.cuda.is_current_stream_capturing()

    info = _hier_dispatch_level1(
        hier_ctx, hidden_states, topk_weights, topk_ids_i32, local_experts,
        fp8_l1_pack=bool(fp8_w8a8 and fp8_use_ue8m0),
    )
    lvl2_out, _, _, _, _, _ = _hier_run_level2_forward(
        hier_ctx,
        info,
        gate_up_weight,
        down_weight,
        use_leaf_tree=use_leaf_tree,
        leaves_per_node=leaves_per_node,
        save_state_for_bwd=False,
        is_capturing=is_capturing,
        fp8_w8a8=fp8_w8a8,
        fp8_use_ue8m0=fp8_use_ue8m0,
        activation=activation,
        gate_softcap=gate_softcap,
        up_softcap=up_softcap,
        pre_reduce_subtree=bool(shared_leaves is None),
    )
    fused_subtree = bool(use_leaf_tree and lvl2_out.ndim == 2)
    out_buf = torch.empty((m_local, hidden), dtype=torch.bfloat16, device=dev) if out is None else out
    return _hier_combine_level1(
        hier_ctx,
        info,
        y_node_out=lvl2_out if use_leaf_tree else out_buf,
        y_slots_node=lvl2_out if not use_leaf_tree else None,
        topk_weights=topk_weights,
        topk_ids_i32=topk_ids_i32,
        local_experts=local_experts,
        leaves=leaves,
        shared_leaves=shared_leaves,
        out_buf=out_buf,
        use_leaf_tree=use_leaf_tree,
        leaves_per_node=leaves_per_node,
        pre_reduced=fused_subtree,
    )


def hier_ep_all2all_moe_autograd_forward(
    ctx_autograd: Any,
    hier_ctx: _HierEPContext,
    hidden_states: torch.Tensor,
    gate_up_weight: torch.Tensor,
    down_weight: torch.Tensor,
    topk_weights: torch.Tensor,
    topk_ids_i32: torch.Tensor,
    *,
    local_experts: int,
    leaves: int,
    shared_leaves: torch.Tensor | None,
    extra_saved_tensors: tuple[torch.Tensor, ...] = (),
    fp8_w8a8: bool = False,
    fp8_use_ue8m0: bool = True,
    activation: int = W13_ACTIVATION_SWIGLU,
    gate_softcap: float = 0.0,
    up_softcap: float = 0.0,
    fp8_backward: bool = False,
) -> torch.Tensor:
    """Autograd-enabled 0-ULP hierarchical EP forward saving minimal backward state."""
    from .ep_all2all import (
        _effective_stream_max_save_uniq_tokens,
        _pack_saved_waves,
        _validate_ep_fp8_args,
    )

    dev = hidden_states.device
    m_local, hidden = int(hidden_states.shape[0]), int(hidden_states.shape[1])
    _validate_ep_fp8_args(fp8_w8a8, fp8_use_ue8m0, hidden, int(down_weight.shape[2]))
    top_k = int(topk_ids_i32.shape[1])
    use_leaf_tree = (top_k == 10 and leaves in (4, 8) and leaves % hier_ctx.num_nodes == 0)
    leaves_per_node = (leaves // hier_ctx.num_nodes) if use_leaf_tree else 0
    is_capturing = torch.cuda.is_current_stream_capturing()

    info = _hier_dispatch_level1(
        hier_ctx, hidden_states, topk_weights, topk_ids_i32, local_experts,
    )
    need_any_bwd = any(ctx_autograd.needs_input_grad[:4])

    # Determine whether Level-2 can save per-wave uniq tensors (<512K node-local tokens).
    m_node: int = info["m_node"]
    node_valid_slots: int = info["node_valid_slots"]
    hier_save_cap = _effective_stream_max_save_uniq_tokens(
        fp8_w8a8=fp8_w8a8,
        fp8_backward=bool(fp8_backward),
        top_k=top_k,
        hidden=hidden,
        ep_size=hier_ctx.local_ep_size,
        device=dev,
    )
    (
        lvl2_out,
        saved_waves,
        m_per_node_rank,
        valid_slots_per_node_rank,
        m_node_total,
        save_lvl2_waves,
    ) = _hier_run_level2_forward(
        hier_ctx,
        info,
        gate_up_weight,
        down_weight,
        use_leaf_tree=use_leaf_tree,
        leaves_per_node=leaves_per_node,
        save_state_for_bwd=need_any_bwd,
        is_capturing=is_capturing,
        max_save_uniq_tokens=hier_save_cap,
        fp8_w8a8=fp8_w8a8,
        fp8_use_ue8m0=fp8_use_ue8m0,
        activation=activation,
        gate_softcap=gate_softcap,
        up_softcap=up_softcap,
        fp8_backward=fp8_backward,
        pre_reduce_subtree=bool(shared_leaves is None),
    )
    fused_subtree = bool(use_leaf_tree and lvl2_out.ndim == 2)

    out_buf = torch.empty((m_local, hidden), dtype=torch.bfloat16, device=dev)
    _hier_combine_level1(
        hier_ctx,
        info,
        y_node_out=lvl2_out if use_leaf_tree else out_buf,
        y_slots_node=lvl2_out if not use_leaf_tree else None,
        topk_weights=topk_weights,
        topk_ids_i32=topk_ids_i32,
        local_experts=local_experts,
        leaves=leaves,
        shared_leaves=shared_leaves,
        out_buf=out_buf,
        use_leaf_tree=use_leaf_tree,
        leaves_per_node=leaves_per_node,
        pre_reduced=fused_subtree,
    )

    ctx_autograd.p2p_mode = "hier"
    ctx_autograd.hier_ctx = hier_ctx
    ctx_autograd.hier_meta = {
        "m_node": m_node,
        "node_valid_slots": node_valid_slots,
        "c_self": info["c_self"],
        "n_remote_send": info["n_remote_send"],
        "m_remote_recv": info["m_remote_recv"],
        "send_tok_ib": info["send_tok_ib"],
        "recv_tok_ib": info["recv_tok_ib"],
        "m_per_node_rank": m_per_node_rank,
        "valid_slots_per_node_rank": valid_slots_per_node_rank,
        "m_node_total": m_node_total,
    }
    if not need_any_bwd:
        ctx_autograd.wave_schemas = None
        ctx_autograd.save_for_backward(gate_up_weight, down_weight, *extra_saved_tensors)
        return out_buf

    if save_lvl2_waves:
        assert saved_waves is not None
        wave_schemas, flat_wave_tensors = _pack_saved_waves(saved_waves)
        ctx_autograd.wave_schemas = wave_schemas
        ctx_autograd.save_for_backward(
            gate_up_weight,
            down_weight,
            info["self_tok_ids"],
            info["remote_tok_ids"],
            info["node_tok_inv"],
            topk_ids_i32,
            *flat_wave_tensors,
            *extra_saved_tensors,
        )
    else:
        ctx_autograd.wave_schemas = None
        ctx_autograd.save_for_backward(
            gate_up_weight,
            down_weight,
            info["self_tok_ids"],
            info["remote_tok_ids"],
            info["node_tok_inv"],
            topk_ids_i32,
            info["x_node"],
            info["ids_node"],
            info["wts_node"],
            *extra_saved_tensors,
        )
    return out_buf


def hier_ep_all2all_moe_autograd_backward(
    ctx_autograd: Any,
    grad_output: torch.Tensor,
    needs: tuple[bool, bool, bool, bool],
    *,
    saved_tensors: tuple[torch.Tensor, ...] | None = None,
) -> tuple[torch.Tensor | None, torch.Tensor | None, torch.Tensor | None, torch.Tensor | None]:
    """Autograd backward matching exact hierarchical Level-1/Level-2 decomposition."""
    from .ep_all2all import _p2p_stream_backward_waves, _unpack_saved_waves

    hier_ctx: _HierEPContext = ctx_autograd.hier_ctx
    hm: dict[str, Any] = ctx_autograd.hier_meta
    dev = grad_output.device
    m_local = int(ctx_autograd.m_local)
    hidden = int(ctx_autograd.hidden)
    top_k = int(ctx_autograd.top_k)
    local_experts = int(ctx_autograd.local_experts)
    num_nodes = hier_ctx.num_nodes
    my_node = hier_ctx.node_id
    e_node = hier_ctx.local_ep_size * local_experts
    e_total = hier_ctx.ep_size * local_experts

    m_node: int = hm["m_node"]
    node_valid_slots: int = hm["node_valid_slots"]
    c_self: int = hm["c_self"]
    n_remote_send: int = hm["n_remote_send"]
    m_remote_recv: int = hm["m_remote_recv"]
    send_tok_ib: list[int] = hm["send_tok_ib"]
    recv_tok_ib: list[int] = hm["recv_tok_ib"]
    m_per_node_rank: tuple[int, ...] = hm["m_per_node_rank"]
    valid_slots_per_node_rank: tuple[int, ...] = hm["valid_slots_per_node_rank"]

    tensors = ctx_autograd.saved_tensors if saved_tensors is None else saved_tensors
    wave_schemas = ctx_autograd.wave_schemas
    if wave_schemas is not None:
        (
            gate_up_weight,
            down_weight,
            self_tok_ids,
            remote_tok_ids,
            node_tok_inv,
            topk_ids_i32,
            *flat_wave_tensors,
        ) = tensors
        saved_waves = _unpack_saved_waves(wave_schemas, tuple(flat_wave_tensors))
        recompute_inputs = None
    else:
        (
            gate_up_weight,
            down_weight,
            self_tok_ids,
            remote_tok_ids,
            node_tok_inv,
            topk_ids_i32,
            x_node,
            ids_node,
            wts_node,
        ) = tensors
        saved_waves = None
        recompute_inputs = (x_node, wts_node, ids_node, m_per_node_rank)

    # 1. Level-1 deduplicated grad_output dispatch across rail_pg.
    dy_local = grad_output.reshape(m_local, hidden)
    if not dy_local.is_contiguous():
        dy_local = dy_local.contiguous()
    dy_node = torch.empty((m_node, hidden), dtype=torch.bfloat16, device=dev)
    if c_self > 0:
        _gather_rows(dy_local, self_tok_ids, dy_node[m_remote_recv:])
    dy_rem_send = torch.empty((n_remote_send, hidden), dtype=torch.bfloat16, device=dev)
    _gather_rows(dy_local, remote_tok_ids, dy_rem_send)
    dist.all_to_all_single(  # p2p-exempt: rail-aligned deduplicated dy dispatch
        dy_node[:m_remote_recv],
        dy_rem_send,
        output_split_sizes=recv_tok_ib,
        input_split_sizes=send_tok_ib,
        group=hier_ctx.rail_pg,
    )
    del dy_rem_send

    # 2. Level-2 intra-node backward over SymmP2PPool.
    dx_node, dw13, dw2, droute_node = _p2p_stream_backward_waves(
        hier_ctx.intra_ws,
        dy_node,
        gate_up_weight,
        down_weight,
        saved_waves=saved_waves,
        recompute_inputs=recompute_inputs,
        m_local=m_node,
        top_k=top_k,
        hidden=hidden,
        weights_shape=(m_node, top_k),
        weights_dtype=torch.float32,
        hidden_shape=(m_node, hidden),
        needs=needs,
        exact_recv_bounds=True,
        max_send_slots_hint=node_valid_slots,
        valid_slots_per_rank=valid_slots_per_node_rank,
        act=str(getattr(ctx_autograd, "bwd_act", "swiglu")),
        gate_softcap=float(getattr(ctx_autograd, "gate_softcap", 0.0)),
        up_softcap=float(getattr(ctx_autograd, "up_softcap", 0.0)),
        fp8_backward=bool(getattr(ctx_autograd, "fp8_backward", False)),
        fp8_use_ue8m0=bool(getattr(ctx_autograd, "fp8_use_ue8m0", True)),
    )
    del dy_node

    # 3. Level-1 deduplicated dx & droute combine back to home rank.
    dx_out = None
    if needs[0]:
        assert dx_node is not None
        dx_rem_recv = dx_node[:m_remote_recv]
        dx_self = dx_node[m_remote_recv:]
        dx_rem_back = torch.empty((n_remote_send, hidden), dtype=torch.bfloat16, device=dev)
        dist.all_to_all_single(  # p2p-exempt: rail-aligned deduplicated dx combine
            dx_rem_back,
            dx_rem_recv,
            output_split_sizes=send_tok_ib,
            input_split_sizes=recv_tok_ib,
            group=hier_ctx.rail_pg,
        )
        del dx_node
        dx_out = torch.empty(ctx_autograd.hidden_shape, dtype=torch.bfloat16, device=dev)
        if m_local > 0:
            bh = 512 if hidden % 512 == 0 else min(512, max(16, triton.next_power_of_2(hidden)))
            dummy_x = torch.empty((1,), dtype=torch.bfloat16, device=dev)
            _hier_home_dx_combine_kernel[(m_local,)](
                dx_self.view(-1) if c_self > 0 else dummy_x,
                dx_rem_back.view(-1) if n_remote_send > 0 else dummy_x,
                node_tok_inv.view(-1),
                dx_out.view(m_local, hidden),
                H=hidden,
                MY_NODE=my_node,
                NUM_NODES=num_nodes,
                BLOCK_H=bh,
                UNMASKED_H=(hidden % bh == 0),
                num_warps=4,
                enable_fp_fusion=False,
            )

    droute_out = None
    if needs[3]:
        assert droute_node is not None
        dr_rem_recv = droute_node[:m_remote_recv].contiguous()
        dr_self = droute_node[m_remote_recv:]
        dr_rem_back = torch.empty((n_remote_send, top_k), dtype=torch.float32, device=dev)
        dist.all_to_all_single(  # p2p-exempt: rail-aligned routing score gradient combine
            dr_rem_back,
            dr_rem_recv,
            output_split_sizes=send_tok_ib,
            input_split_sizes=recv_tok_ib,
            group=hier_ctx.rail_pg,
        )
        del droute_node
        droute_out = torch.empty(ctx_autograd.weights_shape, dtype=ctx_autograd.weights_dtype, device=dev)
        if m_local > 0:
            dummy_f = torch.empty((1,), dtype=torch.float32, device=dev)
            _hier_home_droute_scatter_kernel[(m_local,)](
                topk_ids_i32.view(-1),
                node_tok_inv.view(-1),
                dr_self.view(-1) if c_self > 0 else dummy_f,
                dr_rem_back.view(-1) if n_remote_send > 0 else dummy_f,
                droute_out.view(-1),
                E_node=e_node,
                E_total=e_total,
                K_TOP=top_k,
                NUM_NODES=num_nodes,
                MY_NODE=my_node,
                num_warps=4,
            )

    return dx_out, dw13, dw2, droute_out


__all__ = [
    "_HierEPContext",
    "get_or_init_hier_context",
    "hier_ep_all2all_moe_autograd_backward",
    "hier_ep_all2all_moe_autograd_forward",
    "hier_ep_all2all_moe_forward",
]
