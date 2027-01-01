# Copyright (c) 2026 ByteDance Ltd. and/or its affiliates
# SPDX-License-Identifier: MIT

"""Short-query route for head pairs the packed virtual-split producer cannot tile.

Unpacked, every query head owns its 128-row tiles and each tile scans the request's whole
KV range, so a short query against a long cache pays one scan per head; packed, 16 tokens
share a tile. This route pads each KV head's query heads with zero rows up to eight and
launches the packed 16Q/2KV producer, two KV heads at a time. Both layouts produce the
same bits, so choosing between them is a schedule decision only.

No kernel source lives here: ``runtime._AOT_SOURCES`` leaves this file out, so retuning a
limit keeps every compiled kernel.
"""
from __future__ import annotations

from collections.abc import Callable
from typing import Any

import torch

PACKED_KV_HEADS = 2
PACKED_QHEADS_PER_KVHEAD = 8

# Mean query tokens per request up to which the padded route wins. Where the two layouts
# meet depends on the KV range (GB200, B=8..64): from 16K on padded wins through 128 query
# tokens (1.1x-1.9x in graph replay at 65-128); below, it wins through 64 and past that
# depends on the batch.
MAX_MEAN_QUERY = 64
LONG_KV_CAPACITY = 16384
MAX_MEAN_QUERY_LONG_KV = 128
# The route costs two launches, so it pays only once the unpacked tiles need more than
# this many waves of the device; a 2-CTA tile occupies two SMs.
MIN_UNPACKED_WAVES = 2


def prefers_padded_pack(
    *, batch: int, total_q: int, kv_capacity: int, query_heads: int, kv_heads: int, sm_count: int,
) -> bool:
    """Whether short queries of an unpackable head pair should run padded.

    Decided from shapes and the device alone (no device readback); ``kv_capacity`` is the
    page table's token capacity per request, not the used length. Few short requests stay
    unpacked: their one-tile-per-head launch fits the device in at most two waves and
    already costs what a packed launch does. A pair that already has eight query heads per
    KV head has nothing to pad. The caller checks that the producer packs groups of eight
    and not the pair's own.
    """
    if kv_heads % PACKED_KV_HEADS or query_heads >= kv_heads * PACKED_QHEADS_PER_KVHEAD:
        return False
    max_mean_query = MAX_MEAN_QUERY_LONG_KV if kv_capacity >= LONG_KV_CAPACITY else MAX_MEAN_QUERY
    if total_q > max_mean_query * batch:
        return False
    tiles_per_wave = max(1, sm_count // 2)
    return batch * query_heads > MIN_UNPACKED_WAVES * tiles_per_wave


def run_padded_pack(
    launch: Callable[..., Any],
    q: torch.Tensor, k: torch.Tensor, v: torch.Tensor,
    cu_seqlens_q: torch.Tensor, seqused_k: torch.Tensor, page_table: torch.Tensor,
    *, output: torch.Tensor, lse: torch.Tensor, seqused_q: torch.Tensor | None, config: Any,
) -> None:
    """Run validated ``Q[T,Hq,256]`` as ``Hkv / 2`` packed 16Q/2KV calls of ``launch``.

    Every real row is a row of the packed producer with unchanged operands; the padding
    rows are dropped. ``output`` is ungated: the caller applies the elementwise gate once.
    """
    total, query_heads = q.shape[:2]
    kv_heads = k.shape[2]
    per_kv = query_heads // kv_heads
    groups = kv_heads // PACKED_KV_HEADS
    rows = PACKED_KV_HEADS * PACKED_QHEADS_PER_KVHEAD

    def to_packed(x: torch.Tensor) -> torch.Tensor:
        # [T,Hq,...] -> [groups,T,16,...]
        tail = x.shape[2:]
        packed = x.new_zeros((groups, total, rows, *tail))
        packed.view(groups, total, PACKED_KV_HEADS, PACKED_QHEADS_PER_KVHEAD, *tail)[
            :, :, :, :per_kv
        ] = x.view(total, groups, PACKED_KV_HEADS, per_kv, *tail).transpose(0, 1)
        return packed

    def from_packed(packed: torch.Tensor, x: torch.Tensor) -> None:
        tail = x.shape[2:]
        x.view(total, groups, PACKED_KV_HEADS, per_kv, *tail).transpose(0, 1).copy_(
            packed.view(groups, total, PACKED_KV_HEADS, PACKED_QHEADS_PER_KVHEAD, *tail)[
                :, :, :, :per_kv
            ]
        )

    q_packed = to_packed(q)
    if seqused_q is None:
        out_packed = torch.empty_like(q_packed)
        lse_packed = lse.new_empty((groups, total, rows))
    else:
        # The producer skips the rows past a request's used queries; keep the caller's values there.
        out_packed, lse_packed = to_packed(output), to_packed(lse)
    for group in range(groups):
        heads = slice(group * PACKED_KV_HEADS, (group + 1) * PACKED_KV_HEADS)
        launch(
            q_packed[group], k[:, :, heads], v[:, :, heads], cu_seqlens_q, seqused_k, page_table,
            output=out_packed[group], lse=lse_packed[group],
            seqused_q=seqused_q, config=config,
        )
    from_packed(out_packed, output)
    from_packed(lse_packed, lse)
