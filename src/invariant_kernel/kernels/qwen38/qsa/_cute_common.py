# Copyright (c) 2026 ByteDance Ltd. and/or its affiliates
# SPDX-License-Identifier: MIT

"""Shared arithmetic-contract constants for SM100 CuTe Qwen3.8 QSA forward kernels."""

from __future__ import annotations

QWEN38_QSA_FWD_BLOCK_N = 64
QWEN38_QSA_FWD_NUM_SPLITS = 8
QWEN38_QSA_FWD_TOPK = 2051
QWEN38_QSA_FWD_NUM_TILES = (
    QWEN38_QSA_FWD_TOPK + QWEN38_QSA_FWD_BLOCK_N - 1
) // QWEN38_QSA_FWD_BLOCK_N  # 33
_EVICT_FIRST = 0x12F0000000000000
QWEN38_QSA_SUPPORTED_HEAD_PAIRS: tuple[tuple[int, int], ...] = (
    (24, 2),
    (16, 2),
    (8, 1),
    (6, 1),
)
QWEN38_QSA_SUPPORTED_PAGED_CUTE_HEAD_PAIRS: tuple[tuple[int, int], ...] = (
    (24, 2),
    (6, 1),
    (8, 1),
    (16, 2),
)


def resolve_qsa_num_kv_heads(group_size: int, num_kv_heads: int | None) -> int:
    """Resolve KV head count for QSA CuTe kernels from group_size when omitted."""
    if num_kv_heads is None:
        return 1 if int(group_size) == 6 else 2
    return int(num_kv_heads)


def make_qsa_fake_kv_3d(hkv: int):
    """Build symbolic 3D BF16 KV fake tensor for paged SM100 CuTe compilation."""
    import cutlass
    import cutlass.cute as cute

    return cute.runtime.make_fake_tensor(
        cutlass.BFloat16,
        (cute.sym_int(64), hkv, 256),
        stride=(cute.sym_int(64, divisibility=8), cute.sym_int(64, divisibility=8), 1),
        assumed_align=16,
    )


__all__ = [
    "QWEN38_QSA_FWD_BLOCK_N",
    "QWEN38_QSA_FWD_NUM_SPLITS",
    "QWEN38_QSA_FWD_NUM_TILES",
    "QWEN38_QSA_FWD_TOPK",
    "QWEN38_QSA_SUPPORTED_HEAD_PAIRS",
    "QWEN38_QSA_SUPPORTED_PAGED_CUTE_HEAD_PAIRS",
    "_EVICT_FIRST",
    "make_qsa_fake_kv_3d",
    "resolve_qsa_num_kv_heads",
]
