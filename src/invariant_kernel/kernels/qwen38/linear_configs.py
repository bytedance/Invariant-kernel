# Copyright (c) 2026 ByteDance Ltd. and/or its affiliates
# SPDX-License-Identifier: MIT

"""Qualified SM100 schedules for Qwen3.8 TP4 invariant Linear shapes.

This repository-owned table is consumed by rollout prefill/decode for every
instantiated dense projection.  Its gated-residual entries are also consumed
by the HF/FSDP forward adapter; the other F-side attention projections retain
their qualified DeepGEMM/CuTe providers.  ``block_k`` is shape-wide so an M
bucket may change only output tiling and launch scheduling.  Adding a shape or
changing any entry is a new arithmetic candidate and requires fresh byte-exact
P/D/F qualification.
"""

from __future__ import annotations

from typing import NamedTuple


QWEN38_LINEAR_CONFIG_CANDIDATE = "qwen38-tp4-linear-sm100-v2-20260907"
QWEN38_LINEAR_CONFIG_MAX_QUALIFIED_M = 8192


class Qwen38LinearMConfig(NamedTuple):
    block_m: int
    block_n: int
    num_warps: int
    num_stages: int


class Qwen38LinearShapeConfig(NamedTuple):
    block_k: int
    m_buckets: tuple[tuple[int, Qwen38LinearMConfig], ...]


def _m(block_m: int, block_n: int, num_warps: int, num_stages: int):
    return Qwen38LinearMConfig(block_m, block_n, num_warps, num_stages)


# Shared frozen SM100 schedule templates reused across Qwen3.8 and Qwen4-35B shapes.
_GR_DOWN_CFG = Qwen38LinearShapeConfig(
    block_k=512,
    m_buckets=(
        (1, _m(16, 16, 4, 4)),
        (64, _m(16, 16, 4, 3)),
        (256, _m(32, 32, 4, 3)),
        (2048, _m(64, 32, 4, 2)),
        (8192, _m(32, 64, 4, 3)),
    ),
)
_GR_INJECT_CFG = Qwen38LinearShapeConfig(
    block_k=512,
    m_buckets=(
        (1024, _m(16, 16, 4, 4)),
        (2048, _m(32, 16, 4, 3)),
        (8192, _m(32, 16, 4, 4)),
    ),
)
_GR_UP_CFG = Qwen38LinearShapeConfig(
    block_k=64,
    m_buckets=(
        (8, _m(16, 128, 8, 3)),
        (16, _m(16, 128, 4, 3)),
        (32, _m(16, 256, 4, 4)),
        (64, _m(64, 128, 8, 4)),
        (256, _m(128, 256, 8, 4)),
        (512, _m(128, 256, 8, 3)),
        (2048, _m(128, 256, 4, 3)),
        (8192, _m(128, 256, 4, 4)),
    ),
)
_WIDE_ATTN_CFG = Qwen38LinearShapeConfig(
    block_k=256,
    m_buckets=(
        (8, _m(16, 32, 4, 4)),
        (32, _m(16, 64, 4, 3)),
        (64, _m(64, 32, 4, 3)),
        (8192, _m(128, 64, 4, 2)),
    ),
)
_SMALL_N_CFG = Qwen38LinearShapeConfig(
    block_k=512,
    m_buckets=(
        (1, _m(16, 16, 4, 3)),
        (512, _m(16, 16, 4, 4)),
        (2048, _m(32, 16, 4, 4)),
        (8192, _m(64, 32, 4, 2)),
    ),
)
_MEDIUM_N_CFG = Qwen38LinearShapeConfig(
    block_k=256,
    m_buckets=(
        (32, _m(16, 16, 4, 4)),
        (64, _m(32, 16, 4, 4)),
        (256, _m(64, 32, 8, 3)),
        (512, _m(64, 64, 4, 3)),
        (1024, _m(128, 64, 4, 2)),
        (2048, _m(64, 64, 4, 3)),
        (8192, _m(128, 64, 4, 2)),
    ),
)
_OPROJ_CFG = Qwen38LinearShapeConfig(
    block_k=256,
    m_buckets=(
        (8, _m(16, 32, 4, 4)),
        (32, _m(16, 64, 4, 3)),
        (64, _m(64, 32, 4, 2)),
        (256, _m(128, 64, 8, 2)),
        (512, _m(64, 64, 4, 3)),
        (1024, _m(128, 64, 8, 2)),
        (8192, _m(128, 64, 4, 2)),
    ),
)
_PLE_KV_CFG = Qwen38LinearShapeConfig(
    block_k=128,
    m_buckets=(
        (8, _m(16, 128, 4, 4)),
        (32, _m(32, 128, 4, 4)),
        (64, _m(64, 128, 8, 3)),
        (256, _m(128, 256, 8, 2)),
        (8192, _m(128, 128, 8, 3)),
    ),
)
_HEAD_CFG = Qwen38LinearShapeConfig(
    block_k=128,
    m_buckets=(
        (1, _m(16, 256, 4, 3)),
        (8, _m(16, 256, 4, 4)),
        (32, _m(32, 256, 8, 4)),
        (64, _m(64, 128, 4, 4)),
        (2048, _m(128, 128, 8, 3)),
        (8192, _m(128, 128, 4, 3)),
    ),
)

# Keys are physical ``(N, K)``.  The first four entries are GR: N=336 is
# rollout's merged down/injection Parameter, N=320/N=4 are the official
# separate HF/FSDP Parameters, and N=10240,K=320 is common to all three
# consumers.  The other entries are the complete instantiated rollout TP4
# inventory.  Long-K attention projections use BLOCK_K=256: it is effectively
# tied with BLOCK_K=512 at batched decode M=8/32 and is 1.5--1.7x faster for
# representative prefill M.  Every selected schedule is checked directly
# against the generic invariant parent at every qualified M boundary.
QWEN38_TP4_SM100_LINEAR_CONFIGS: dict[
    tuple[int, int], Qwen38LinearShapeConfig
] = {
    (336, 10240): _GR_DOWN_CFG,
    (320, 10240): _GR_DOWN_CFG,
    (4, 10240): _GR_INJECT_CFG,
    (10240, 320): _GR_UP_CFG,
    (4096, 2560): _WIDE_ATTN_CFG,
    (24, 2560): _SMALL_N_CFG,
    (3584, 2560): Qwen38LinearShapeConfig(
        block_k=256,
        m_buckets=(
            (8, _m(16, 32, 4, 4)),
            (32, _m(32, 32, 4, 4)),
            (64, _m(64, 32, 4, 3)),
            (8192, _m(128, 64, 4, 2)),
        ),
    ),
    (640, 2560): _MEDIUM_N_CFG,
    (2560, 1536): _OPROJ_CFG,
    (10240, 2560): _PLE_KV_CFG,
    (2560, 2560): Qwen38LinearShapeConfig(
        block_k=256,
        m_buckets=(
            (1, _m(16, 32, 4, 4)),
            (8, _m(16, 32, 4, 3)),
            (32, _m(16, 64, 4, 3)),
            (64, _m(64, 32, 4, 4)),
            (256, _m(128, 64, 4, 2)),
            (512, _m(64, 64, 4, 3)),
            (8192, _m(128, 64, 4, 2)),
        ),
    ),
    (62080, 2560): _HEAD_CFG,
}

# Frozen physical (N, K) schedules for Qwen4-35B-A3B (H=2048, hyper=8192, lowrank=256,
# attn_total=4096, vocab=248320, TP=1 default plus optional TP=2/4/8 shards).
QWEN4_35B_SM100_LINEAR_CONFIGS: dict[
    tuple[int, int], Qwen38LinearShapeConfig
] = {
    # GR (H=2048, hyper=8192, low_rank=256, merged=272)
    (272, 8192): _GR_DOWN_CFG,
    (256, 8192): _GR_DOWN_CFG,
    (4, 8192): _GR_INJECT_CFG,
    (8192, 256): _GR_UP_CFG,
    # GDN (TP=1/2/4/8 merged + official split)
    (12288, 2048): _WIDE_ATTN_CFG,
    (6144, 2048): _WIDE_ATTN_CFG,
    (3072, 2048): _WIDE_ATTN_CFG,
    (1536, 2048): _WIDE_ATTN_CFG,
    (8192, 2048): _WIDE_ATTN_CFG,
    (4096, 2048): _WIDE_ATTN_CFG,
    (64, 2048): _SMALL_N_CFG,
    (32, 2048): _SMALL_N_CFG,
    (16, 2048): _SMALL_N_CFG,
    (8, 2048): _SMALL_N_CFG,
    # QSA (TP=1/2/4/8 merged + official split)
    (9856, 2048): _WIDE_ATTN_CFG,
    (9216, 2048): _WIDE_ATTN_CFG,
    (5248, 2048): _WIDE_ATTN_CFG,
    (4608, 2048): _WIDE_ATTN_CFG,
    (3200, 2048): _WIDE_ATTN_CFG,
    (2560, 2048): _WIDE_ATTN_CFG,
    (2176, 2048): _WIDE_ATTN_CFG,
    (640, 2048): _MEDIUM_N_CFG,
    (512, 2048): _MEDIUM_N_CFG,
    # O-proj (TP=1/2/4/8) & PLE (key_proj=(8192,2048), value_proj=(2048,2048), kv=(10240,2048))
    (2048, 4096): _OPROJ_CFG,
    (2048, 2048): _OPROJ_CFG,
    (2048, 1024): _OPROJ_CFG,
    (2048, 512): _OPROJ_CFG,
    (10240, 2048): _PLE_KV_CFG,
    # LM head (TP=1/2/4/8)
    (248320, 2048): _HEAD_CFG,
    (124160, 2048): _HEAD_CFG,
    (62080, 2048): _HEAD_CFG,
    (31040, 2048): _HEAD_CFG,
}

QWEN4_FAMILY_SM100_LINEAR_CONFIGS: dict[
    tuple[int, int], Qwen38LinearShapeConfig
] = {
    **QWEN38_TP4_SM100_LINEAR_CONFIGS,
    **QWEN4_35B_SM100_LINEAR_CONFIGS,
}


def qwen38_linear_config(m: int, n: int, k: int) -> dict[str, int]:
    """Resolve one frozen Qwen3.8/Qwen4-35B physical Linear schedule."""

    if m <= 0:
        raise RuntimeError("Qwen3.8 invariant Linear requires at least one row")
    try:
        shape = QWEN4_FAMILY_SM100_LINEAR_CONFIGS[(n, k)]
    except KeyError as error:
        raise RuntimeError(
            f"unsupported tuned Qwen3.8 invariant Linear shape {(n, k)}"
        ) from error
    selected = shape.m_buckets[-1][1]
    for max_m, candidate in shape.m_buckets:
        if m <= max_m:
            selected = candidate
            break
    return {
        "BLOCK_SIZE_M": selected.block_m,
        "BLOCK_SIZE_N": selected.block_n,
        "BLOCK_SIZE_K": shape.block_k,
        "GROUP_SIZE_M": 8,
        "num_warps": selected.num_warps,
        "num_stages": selected.num_stages,
    }


__all__ = [
    "QWEN38_LINEAR_CONFIG_CANDIDATE",
    "QWEN38_LINEAR_CONFIG_MAX_QUALIFIED_M",
    "QWEN38_TP4_SM100_LINEAR_CONFIGS",
    "QWEN4_35B_SM100_LINEAR_CONFIGS",
    "QWEN4_FAMILY_SM100_LINEAR_CONFIGS",
    "Qwen38LinearMConfig",
    "Qwen38LinearShapeConfig",
    "qwen38_linear_config",
]
