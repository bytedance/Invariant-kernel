# Copyright (c) 2026 ByteDance Ltd. and/or its affiliates
# SPDX-License-Identifier: MIT

"""Unified SM100 prefill/training recurrent scan (FP32 state pool and BF16 boundary snapshot).

Each physical lane owns two eight-element K blocks 64 elements apart; their independent partials
merge locally (equivalent to shuffle8), followed by shuffle4/2/1. Shared Q/K are element-major,
``v`` ``[64, BV]`` is preloaded into SMEM via 128-bit coalesced vector loads, ``out`` is flushed
via 128-bit coalesced vector stores, ``s_k`` is cached in registers across the two per-token loops,
and full 64-token chunks unroll by 2.

``bf16_entry_state: cutlass.Constexpr[bool]`` selects at compile time between:
- ``False`` (rollout tail / ``pool`` state mode): reads/writes FP32 ``ssm_state`` indexed by
  ``state_indices`` (64-bit ``Int64`` addressing on contiguous pools, dynamic layout on paged pools).
- ``True`` (chunk-synced trainer / full-chunk prefill default on SM100): reads contiguous BF16
  boundary snapshot ``h [NT, HV, V, K]`` directly via 64-bit ``Int64`` pointer arithmetic and
  omits state write-back.

Every per-row floating-point operation order is 0-ULP identical across both modes and decode.
"""

from __future__ import annotations

import functools
import gc
import math
from typing import Any

import cutlass
import cutlass.cute as cute
import cuda.bindings.driver as cuda
import torch
from cutlass.cute.runtime import from_dlpack

from ..common.cute_aot_cache import load_or_compile_cute_aot
from .cute_recurrent import (
    _CHUNK,
    _ILP_ROWS,
    _K,
    _STATS,
    _V,
    _prefill_threads,
    _prefill_tile_v,
)

_LANES_PER_GROUP = 8
_ELEMS_PER_LANE = 16
# Stride 20 floats per lane_group -> 8 lane_groups map to 8 disjoint 4-bank groups for LDS.128/STS.128 (0 bank conflicts).
_SK_LG_STRIDE = 20
_SK_TOK_STRIDE = _LANES_PER_GROUP * _SK_LG_STRIDE
COMPILES = {"n": 0}


def _prefill_layout() -> tuple[int, int]:
    """Return a legal static prefill layout without changing row arithmetic."""
    tile = _prefill_tile_v()
    threads = _prefill_threads()
    rows_per_round = threads // _LANES_PER_GROUP * _ILP_ROWS
    if tile % rows_per_round:
        raise ValueError(
            f"illegal CuTe prefill layout: BV={tile} must be divisible by "
            f"(threads/{_LANES_PER_GROUP})*{_ILP_ROWS}={rows_per_round}"
        )
    return (tile, threads)


@functools.cache
def _compiled_cache(
    *,
    is_varlen: bool = True,
    index_rank: int = 1,
    max_steps: int = _CHUNK,
    tile_v: int = 128,
    threads: int = 256,
    H: int = 16,
    HV: int = 32,
    a_log_dtype: torch.dtype = torch.float32,
    dt_bias_dtype: torch.dtype = torch.float32,
    paged_state: bool = False,
    bf16_entry_state: bool = False,
    io_contig: bool = True,
) -> dict[str, Any]:
    return {}


def _run_unified(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    a: torch.Tensor,
    b: torch.Tensor,
    A_log: torch.Tensor,
    dt_bias: torch.Tensor,
    state: torch.Tensor,
    state_indices: torch.Tensor,
    cu_seqlens: torch.Tensor | None,
    *,
    bf16_entry_state: bool,
    output: torch.Tensor | None = None,
) -> torch.Tensor:
    if cu_seqlens is None:
        raise ValueError("CuTe prefill requires explicit sequence boundaries")
    A_log_view = A_log.detach()
    dt_bias_view = dt_bias.detach()
    H = q.shape[2]
    HV = v.shape[2]
    a_rows = a.view(-1, HV)
    b_rows = b.view(-1, HV)
    if output is None:
        output = torch.empty_like(v)
    cu_arg = cu_seqlens
    max_steps = _CHUNK
    tile_v, threads = _prefill_layout()
    groups = threads // _LANES_PER_GROUP
    warps = threads // 32
    paged_state = False if bf16_entry_state else (not state.is_contiguous())
    idx_rank = 1 if bf16_entry_state else state_indices.ndim
    def _normalize_batch1(t: torch.Tensor) -> torch.Tensor:
        if t.ndim == 4 and t.shape[0] == 1 and t.is_contiguous():
            expected_s0 = t.shape[1] * t.stride(1)
            if t.stride(0) != expected_s0:
                return torch.as_strided(
                    t,
                    t.shape,
                    (expected_s0, t.stride(1), t.stride(2), t.stride(3)),
                    t.storage_offset(),
                )
        return t

    q = _normalize_batch1(q)
    k = _normalize_batch1(k)
    v = _normalize_batch1(v)
    output = _normalize_batch1(output)

    def _is_compact(t: torch.Tensor) -> bool:
        if not t.is_contiguous():
            return False
        # PyTorch ignores stride[0] when shape[0] == 1, whereas CuTe mark_compact_shape_dynamic checks it strictly.
        return t.ndim != 4 or t.stride(0) == t.shape[1] * t.stride(1)

    io_contig = (
        _is_compact(q)
        and _is_compact(k)
        and _is_compact(v)
        and _is_compact(a_rows)
        and _is_compact(b_rows)
        and _is_compact(output)
    )

    cache = _compiled_cache(
        is_varlen=True,
        index_rank=idx_rank,
        max_steps=max_steps,
        tile_v=tile_v,
        threads=threads,
        H=H,
        HV=HV,
        a_log_dtype=A_log.dtype,
        dt_bias_dtype=dt_bias.dtype,
        paged_state=paged_state,
        bf16_entry_state=bf16_entry_state,
        io_contig=io_contig,
    )
    torch.cuda.set_device(q.device)
    compiled = cache.get("compiled")
    if compiled is not None:
        stream = cuda.CUstream(torch.cuda.current_stream(q.device).cuda_stream)
        compiled(q, k, v, a_rows, b_rows, A_log_view, dt_bias_view, state, state_indices, cu_arg, output, stream)
        return output

    @cute.kernel
    def _kernel(
        q_t: cute.Tensor,
        k_t: cute.Tensor,
        v_t: cute.Tensor,
        a_t: cute.Tensor,
        b_t: cute.Tensor,
        A_log_t: cute.Tensor,
        dt_bias_t: cute.Tensor,
        state_t: cute.Tensor,
        indices_t: cute.Tensor,
        cu_t: cute.Tensor,
        out_t: cute.Tensor,
        bf16_entry_state_c: cutlass.Constexpr[bool],
        paged_state_c: cutlass.Constexpr[bool],
        index_rank_c: cutlass.Constexpr[int],
        max_steps_c: cutlass.Constexpr[int],
        tile_v_c: cutlass.Constexpr[int],
        groups_c: cutlass.Constexpr[int],
        warps_c: cutlass.Constexpr[int],
        threads_c: cutlass.Constexpr[int],
        H_c: cutlass.Constexpr[int],
        HV_c: cutlass.Constexpr[int],
    ):
        tidx, _, _ = cute.arch.thread_idx()
        lane = tidx % 32
        warp = cute.arch.make_warp_uniform(cute.arch.warp_idx())
        job, _, _ = cute.arch.block_idx()
        num_v_tiles: cutlass.Constexpr[int] = _V // tile_v_c
        i_n = job // (HV_c * num_v_tiles)
        i_nh_tile = job % (HV_c * num_v_tiles)
        i_hv = i_nh_tile // num_v_tiles
        i_vtile = i_nh_tile % num_v_tiles
        i_h = i_hv // (HV_c // H_c)
        bos = cutlass.Int64(cu_t[i_n])
        eos = cutlass.Int64(cu_t[i_n + 1])
        seq_len = eos - bos
        group = tidx // _LANES_PER_GROUP
        lane_group = tidx % _LANES_PER_GROUP

        smem = cutlass.utils.SmemAllocator()
        s_q = smem.allocate_tensor(
            cutlass.Float32,
            cute.make_layout(
                (max_steps_c, _LANES_PER_GROUP, _ELEMS_PER_LANE),
                stride=(_SK_TOK_STRIDE, _SK_LG_STRIDE, 1),
            ),
            byte_alignment=16,
        )
        s_k = smem.allocate_tensor(
            cutlass.Float32,
            cute.make_layout(
                (max_steps_c, _LANES_PER_GROUP, _ELEMS_PER_LANE),
                stride=(_SK_TOK_STRIDE, _SK_LG_STRIDE, 1),
            ),
            byte_alignment=16,
        )
        s_gb = smem.allocate_tensor(
            cutlass.Float32,
            cute.make_layout((max_steps_c, 2), stride=(2, 1)),
            byte_alignment=16,
        )
        s_v = smem.allocate_tensor(
            cutlass.BFloat16,
            cute.make_layout((max_steps_c, tile_v_c + 8), stride=(tile_v_c + 8, 1)),
            byte_alignment=16,
        )

        r_qb = cute.make_rmem_tensor(cute.make_layout((8,), stride=(1,)), cutlass.BFloat16)
        r_kb = cute.make_rmem_tensor(cute.make_layout((8,), stride=(1,)), cutlass.BFloat16)
        r_vb = cute.make_rmem_tensor(cute.make_layout((8,), stride=(1,)), cutlass.BFloat16)
        r_v4 = cute.make_rmem_tensor(cute.make_layout((_ILP_ROWS,), stride=(1,)), cutlass.BFloat16)
        r_q = cute.make_rmem_tensor(cute.make_layout((_ELEMS_PER_LANE,), stride=(1,)), cutlass.Float32)
        r_k = cute.make_rmem_tensor(cute.make_layout((_ELEMS_PER_LANE,), stride=(1,)), cutlass.Float32)
        r_h = cute.make_rmem_tensor(
            cute.make_layout((_ELEMS_PER_LANE, _ILP_ROWS), stride=(_ILP_ROWS, 1)),
            cutlass.Float32,
        )
        r_al = cutlass.Float32(A_log_t[i_hv])
        r_db = cutlass.Float32(dt_bias_t[i_hv])
        member_pre = lane % _LANES_PER_GROUP

        num_passes: cutlass.Constexpr[int] = (max_steps_c + warps_c - 1) // warps_c
        for pass_idx in cutlass.range_constexpr(num_passes):
            prep_it = pass_idx * warps_c + warp
            if prep_it < seq_len:
                tok = bos + prep_it
                for part in cutlass.range_constexpr(2):
                    qt = cute.local_tile(q_t, (1, 1, 1, 8), (0, tok, i_h, member_pre + part * 8))
                    kt = cute.local_tile(k_t, (1, 1, 1, 8), (0, tok, i_h, member_pre + part * 8))
                    cute.autovec_copy(qt, r_qb)
                    cute.autovec_copy(kt, r_kb)
                    for j in cutlass.range_constexpr(8):
                        r_q[part * 8 + j] = cutlass.Float32(r_qb[j])
                        r_k[part * 8 + j] = cutlass.Float32(r_kb[j])
                qsum = cutlass.Float32(0.0)
                qhi = cutlass.Float32(0.0)
                khi = cutlass.Float32(0.0)
                ksum = cutlass.Float32(0.0)
                for i in cutlass.range_constexpr(_ELEMS_PER_LANE):
                    if cutlass.const_expr(i < 8):
                        qsum += r_q[i] * r_q[i]
                        ksum += r_k[i] * r_k[i]
                    else:
                        qhi += r_q[i] * r_q[i]
                        khi += r_k[i] * r_k[i]
                qsum += qhi
                ksum += khi
                for offset in [4, 2, 1]:
                    qsum += cute.arch.shuffle_sync_bfly(qsum, offset=offset, mask=-1, mask_and_clamp=31)
                    ksum += cute.arch.shuffle_sync_bfly(ksum, offset=offset, mask=-1, mask_and_clamp=31)
                qscale = cute.rsqrt(qsum + 1e-06, fastmath=True) * (1.0 / math.sqrt(float(_K)))
                kscale = cute.rsqrt(ksum + 1e-06, fastmath=True)
                for i in cutlass.range_constexpr(_ELEMS_PER_LANE):
                    r_q[i] = r_q[i] * qscale
                    r_k[i] = r_k[i] * kscale
                if lane < _LANES_PER_GROUP:
                    sq_dst = cute.local_tile(s_q, (1, 1, _ELEMS_PER_LANE), (prep_it, member_pre, 0))
                    sk_dst = cute.local_tile(s_k, (1, 1, _ELEMS_PER_LANE), (prep_it, member_pre, 0))
                    cute.autovec_copy(r_q, sq_dst)
                    cute.autovec_copy(r_k, sk_dst)
                if lane == 0:
                    av = cutlass.Float32(a_t[tok, i_hv]) + r_db
                    exp_av = cute.exp(av, fastmath=True)
                    softplus = cute.log(cutlass.Float32(1.0) + exp_av, fastmath=True)
                    if av > 20.0:
                        softplus = av
                    decay = cute.exp(-cute.exp(r_al, fastmath=True) * softplus, fastmath=True)
                    bv = cutlass.Float32(b_t[tok, i_hv])
                    beta = cutlass.Float32(1.0) / (cutlass.Float32(1.0) + cute.exp(-bv, fastmath=True))
                    s_gb[prep_it, 0] = decay
                    s_gb[prep_it, 1] = beta

        v_vecs_per_tok: cutlass.Constexpr[int] = tile_v_c // 8
        total_v_vecs: cutlass.Constexpr[int] = max_steps_c * v_vecs_per_tok
        for v_idx in cutlass.range_constexpr((total_v_vecs + threads_c - 1) // threads_c):
            lin = v_idx * threads_c + tidx
            if lin < total_v_vecs:
                vt_it = lin // v_vecs_per_tok
                vt_col = lin % v_vecs_per_tok
                if vt_it < seq_len:
                    vt = cute.local_tile(
                        v_t, (1, 1, 1, 8), (0, bos + vt_it, i_hv, i_vtile * v_vecs_per_tok + vt_col)
                    )
                    cute.autovec_copy(vt, r_vb)
                    sv_dst = cute.local_tile(s_v, (1, 8), (vt_it, vt_col))
                    cute.autovec_copy(r_vb, sv_dst)

        cute.arch.sync_threads()

        v_tile_base = i_vtile * tile_v_c
        for row_iter in cutlass.range_constexpr(tile_v_c // (groups_c * _ILP_ROWS)):
            v_local = group * (tile_v_c // groups_c) + row_iter * _ILP_ROWS
            vbase = v_tile_base + v_local

            if cutlass.const_expr(bf16_entry_state_c):
                r_ht_bf16 = cute.make_rmem_tensor(cute.make_layout((8,), stride=(1,)), cutlass.BFloat16)
                h_off64_bf16 = (
                    cutlass.Int64(i_n) * cutlass.Int64(HV_c) + cutlass.Int64(i_hv)
                ) * cutlass.Int64(_V * _K)
                hslot_bf16 = cute.make_tensor(
                    (state_t.iterator + h_off64_bf16).align(16),
                    cute.make_layout((_V, _K), stride=(_K, 1)),
                )
                for row in cutlass.range_constexpr(_ILP_ROWS):
                    for part_ld in cutlass.range_constexpr(2):
                        ht_b = cute.local_tile(hslot_bf16, (1, 8), (vbase + row, lane_group + part_ld * 8))
                        cute.autovec_copy(
                            ht_b, r_ht_bf16, l1c_evict_priority=cute.nvgpu.CacheEvictionPriority.EVICT_FIRST
                        )
                        for idx_b in cutlass.range_constexpr(8):
                            r_h[part_ld * 8 + idx_b, row] = cutlass.Float32(r_ht_bf16[idx_b])
            else:
                r_ht_fp32 = cute.make_rmem_tensor(cute.make_layout((8,), stride=(1,)), cutlass.Float32)
                if cutlass.const_expr(index_rank_c == 1):
                    state_idx = cutlass.Int64(indices_t[i_n])
                else:
                    state_idx = cutlass.Int64(indices_t[i_n, 0])
                if state_idx < 0:
                    state_idx = cutlass.Int64(0)
                if cutlass.const_expr(paged_state_c):
                    hslot_paged = state_t[state_idx, i_hv, None, None]
                    for row in cutlass.range_constexpr(_ILP_ROWS):
                        for part_ld in cutlass.range_constexpr(2):
                            ht_p = cute.local_tile(hslot_paged, (1, 8), (vbase + row, lane_group + part_ld * 8))
                            cute.autovec_copy(
                                ht_p, r_ht_fp32, l1c_evict_priority=cute.nvgpu.CacheEvictionPriority.EVICT_FIRST
                            )
                            for idx_f in cutlass.range_constexpr(8):
                                r_h[part_ld * 8 + idx_f, row] = r_ht_fp32[idx_f]
                else:
                    h_off64_fp32 = (state_idx * cutlass.Int64(HV_c) + cutlass.Int64(i_hv)) * cutlass.Int64(_V * _K)
                    hslot_contig = cute.make_tensor(
                        (state_t.iterator + h_off64_fp32).align(16),
                        cute.make_layout((_V, _K), stride=(_K, 1)),
                    )
                    for row in cutlass.range_constexpr(_ILP_ROWS):
                        for part_ld in cutlass.range_constexpr(2):
                            ht_c = cute.local_tile(hslot_contig, (1, 8), (vbase + row, lane_group + part_ld * 8))
                            cute.autovec_copy(
                                ht_c, r_ht_fp32, l1c_evict_priority=cute.nvgpu.CacheEvictionPriority.EVICT_FIRST
                            )
                            for idx_f in cutlass.range_constexpr(8):
                                r_h[part_ld * 8 + idx_f, row] = r_ht_fp32[idx_f]

            if seq_len == max_steps_c:
                for it in cutlass.range(max_steps_c, unroll=1, unroll_full=False):
                    decay = s_gb[it, 0]
                    beta = s_gb[it, 1]
                    sv_tile = cute.local_tile(s_v, (1, _ILP_ROWS), (it, v_local // _ILP_ROWS))
                    cute.autovec_copy(sv_tile, r_v4)
                    vv0 = cutlass.Float32(r_v4[0])
                    vv1 = cutlass.Float32(r_v4[1])
                    vv2 = cutlass.Float32(r_v4[2])
                    vv3 = cutlass.Float32(r_v4[3])
                    sk_tile = cute.local_tile(s_k, (1, 1, _ELEMS_PER_LANE), (it, lane_group, 0))
                    cute.autovec_copy(sk_tile, r_k)
                    p0 = cutlass.Float32(0.0)
                    p1 = cutlass.Float32(0.0)
                    p2 = cutlass.Float32(0.0)
                    p3 = cutlass.Float32(0.0)
                    p0hi = cutlass.Float32(0.0)
                    p1hi = cutlass.Float32(0.0)
                    p2hi = cutlass.Float32(0.0)
                    p3hi = cutlass.Float32(0.0)
                    for i in cutlass.range_constexpr(0, _ELEMS_PER_LANE, 2):
                        kv0 = r_k[i]
                        kv1 = r_k[i + 1]
                        r_h[i, 0], r_h[i, 1] = cute.arch.fma_packed_f32x2(
                            src_a=(r_h[i, 0], r_h[i, 1]),
                            src_b=(decay, decay),
                            src_c=(cutlass.Float32(0.0), cutlass.Float32(0.0)),
                        )
                        r_h[i, 2], r_h[i, 3] = cute.arch.fma_packed_f32x2(
                            src_a=(r_h[i, 2], r_h[i, 3]),
                            src_b=(decay, decay),
                            src_c=(cutlass.Float32(0.0), cutlass.Float32(0.0)),
                        )
                        r_h[i + 1, 0], r_h[i + 1, 1] = cute.arch.fma_packed_f32x2(
                            src_a=(r_h[i + 1, 0], r_h[i + 1, 1]),
                            src_b=(decay, decay),
                            src_c=(cutlass.Float32(0.0), cutlass.Float32(0.0)),
                        )
                        r_h[i + 1, 2], r_h[i + 1, 3] = cute.arch.fma_packed_f32x2(
                            src_a=(r_h[i + 1, 2], r_h[i + 1, 3]),
                            src_b=(decay, decay),
                            src_c=(cutlass.Float32(0.0), cutlass.Float32(0.0)),
                        )
                        t0, t1 = cute.arch.mul_packed_f32x2(
                            src_a=(r_h[i + 1, 0], r_h[i + 1, 1]), src_b=(kv1, kv1)
                        )
                        t2, t3 = cute.arch.mul_packed_f32x2(
                            src_a=(r_h[i + 1, 2], r_h[i + 1, 3]), src_b=(kv1, kv1)
                        )
                        t0, t1 = cute.arch.fma_packed_f32x2(
                            src_a=(r_h[i, 0], r_h[i, 1]), src_b=(kv0, kv0), src_c=(t0, t1)
                        )
                        t2, t3 = cute.arch.fma_packed_f32x2(
                            src_a=(r_h[i, 2], r_h[i, 3]), src_b=(kv0, kv0), src_c=(t2, t3)
                        )
                        if cutlass.const_expr(i < 8):
                            p0, p1 = cute.arch.add_packed_f32x2(src_a=(p0, p1), src_b=(t0, t1))
                            p2, p3 = cute.arch.add_packed_f32x2(src_a=(p2, p3), src_b=(t2, t3))
                        else:
                            p0hi, p1hi = cute.arch.add_packed_f32x2(src_a=(p0hi, p1hi), src_b=(t0, t1))
                            p2hi, p3hi = cute.arch.add_packed_f32x2(src_a=(p2hi, p3hi), src_b=(t2, t3))
                    p0, p1 = cute.arch.add_packed_f32x2(src_a=(p0, p1), src_b=(p0hi, p1hi))
                    p2, p3 = cute.arch.add_packed_f32x2(src_a=(p2, p3), src_b=(p2hi, p3hi))
                    for offset in [4, 2, 1]:
                        s0 = cute.arch.shuffle_sync_bfly(p0, offset=offset, mask=-1, mask_and_clamp=31)
                        s1 = cute.arch.shuffle_sync_bfly(p1, offset=offset, mask=-1, mask_and_clamp=31)
                        s2 = cute.arch.shuffle_sync_bfly(p2, offset=offset, mask=-1, mask_and_clamp=31)
                        s3 = cute.arch.shuffle_sync_bfly(p3, offset=offset, mask=-1, mask_and_clamp=31)
                        p0, p1 = cute.arch.add_packed_f32x2(src_a=(p0, p1), src_b=(s0, s1))
                        p2, p3 = cute.arch.add_packed_f32x2(src_a=(p2, p3), src_b=(s2, s3))
                    d0, d1 = cute.arch.sub_packed_f32x2(src_a=(vv0, vv1), src_b=(p0, p1))
                    d2, d3 = cute.arch.sub_packed_f32x2(src_a=(vv2, vv3), src_b=(p2, p3))
                    d0, d1 = cute.arch.mul_packed_f32x2(src_a=(d0, d1), src_b=(beta, beta))
                    d2, d3 = cute.arch.mul_packed_f32x2(src_a=(d2, d3), src_b=(beta, beta))
                    sq_tile = cute.local_tile(s_q, (1, 1, _ELEMS_PER_LANE), (it, lane_group, 0))
                    cute.autovec_copy(sq_tile, r_q)
                    o0 = cutlass.Float32(0.0)
                    o1 = cutlass.Float32(0.0)
                    o2 = cutlass.Float32(0.0)
                    o3 = cutlass.Float32(0.0)
                    o0hi = cutlass.Float32(0.0)
                    o1hi = cutlass.Float32(0.0)
                    o2hi = cutlass.Float32(0.0)
                    o3hi = cutlass.Float32(0.0)
                    for i in cutlass.range_constexpr(0, _ELEMS_PER_LANE, 2):
                        kv0 = r_k[i]
                        kv1 = r_k[i + 1]
                        qv0 = r_q[i]
                        qv1 = r_q[i + 1]
                        r_h[i, 0], r_h[i, 1] = cute.arch.fma_packed_f32x2(
                            src_a=(kv0, kv0), src_b=(d0, d1), src_c=(r_h[i, 0], r_h[i, 1])
                        )
                        r_h[i, 2], r_h[i, 3] = cute.arch.fma_packed_f32x2(
                            src_a=(kv0, kv0), src_b=(d2, d3), src_c=(r_h[i, 2], r_h[i, 3])
                        )
                        r_h[i + 1, 0], r_h[i + 1, 1] = cute.arch.fma_packed_f32x2(
                            src_a=(kv1, kv1), src_b=(d0, d1), src_c=(r_h[i + 1, 0], r_h[i + 1, 1])
                        )
                        r_h[i + 1, 2], r_h[i + 1, 3] = cute.arch.fma_packed_f32x2(
                            src_a=(kv1, kv1), src_b=(d2, d3), src_c=(r_h[i + 1, 2], r_h[i + 1, 3])
                        )
                        u0, u1 = cute.arch.mul_packed_f32x2(
                            src_a=(r_h[i + 1, 0], r_h[i + 1, 1]), src_b=(qv1, qv1)
                        )
                        u2, u3 = cute.arch.mul_packed_f32x2(
                            src_a=(r_h[i + 1, 2], r_h[i + 1, 3]), src_b=(qv1, qv1)
                        )
                        u0, u1 = cute.arch.fma_packed_f32x2(
                            src_a=(r_h[i, 0], r_h[i, 1]), src_b=(qv0, qv0), src_c=(u0, u1)
                        )
                        u2, u3 = cute.arch.fma_packed_f32x2(
                            src_a=(r_h[i, 2], r_h[i, 3]), src_b=(qv0, qv0), src_c=(u2, u3)
                        )
                        if cutlass.const_expr(i < 8):
                            o0, o1 = cute.arch.add_packed_f32x2(src_a=(o0, o1), src_b=(u0, u1))
                            o2, o3 = cute.arch.add_packed_f32x2(src_a=(o2, o3), src_b=(u2, u3))
                        else:
                            o0hi, o1hi = cute.arch.add_packed_f32x2(src_a=(o0hi, o1hi), src_b=(u0, u1))
                            o2hi, o3hi = cute.arch.add_packed_f32x2(src_a=(o2hi, o3hi), src_b=(u2, u3))
                    o0, o1 = cute.arch.add_packed_f32x2(src_a=(o0, o1), src_b=(o0hi, o1hi))
                    o2, o3 = cute.arch.add_packed_f32x2(src_a=(o2, o3), src_b=(o2hi, o3hi))
                    for offset in [4, 2, 1]:
                        s0 = cute.arch.shuffle_sync_bfly(o0, offset=offset, mask=-1, mask_and_clamp=31)
                        s1 = cute.arch.shuffle_sync_bfly(o1, offset=offset, mask=-1, mask_and_clamp=31)
                        s2 = cute.arch.shuffle_sync_bfly(o2, offset=offset, mask=-1, mask_and_clamp=31)
                        s3 = cute.arch.shuffle_sync_bfly(o3, offset=offset, mask=-1, mask_and_clamp=31)
                        o0, o1 = cute.arch.add_packed_f32x2(src_a=(o0, o1), src_b=(s0, s1))
                        o2, o3 = cute.arch.add_packed_f32x2(src_a=(o2, o3), src_b=(s2, s3))
                    if lane_group == 0:
                        r_v4[0] = cutlass.BFloat16(o0)
                        r_v4[1] = cutlass.BFloat16(o1)
                        r_v4[2] = cutlass.BFloat16(o2)
                        r_v4[3] = cutlass.BFloat16(o3)
                        cute.autovec_copy(r_v4, sv_tile)
            else:
                for it in cutlass.range(max_steps_c, unroll=1, unroll_full=False):
                    if it < seq_len:
                        decay = s_gb[it, 0]
                        beta = s_gb[it, 1]
                        sv_tile = cute.local_tile(s_v, (1, _ILP_ROWS), (it, v_local // _ILP_ROWS))
                        cute.autovec_copy(sv_tile, r_v4)
                        vv0 = cutlass.Float32(r_v4[0])
                        vv1 = cutlass.Float32(r_v4[1])
                        vv2 = cutlass.Float32(r_v4[2])
                        vv3 = cutlass.Float32(r_v4[3])
                        sk_tile = cute.local_tile(s_k, (1, 1, _ELEMS_PER_LANE), (it, lane_group, 0))
                        cute.autovec_copy(sk_tile, r_k)
                        p0 = cutlass.Float32(0.0)
                        p1 = cutlass.Float32(0.0)
                        p2 = cutlass.Float32(0.0)
                        p3 = cutlass.Float32(0.0)
                        p0hi = cutlass.Float32(0.0)
                        p1hi = cutlass.Float32(0.0)
                        p2hi = cutlass.Float32(0.0)
                        p3hi = cutlass.Float32(0.0)
                        for i in cutlass.range_constexpr(0, _ELEMS_PER_LANE, 2):
                            kv0 = r_k[i]
                            kv1 = r_k[i + 1]
                            r_h[i, 0], r_h[i, 1] = cute.arch.fma_packed_f32x2(
                                src_a=(r_h[i, 0], r_h[i, 1]),
                                src_b=(decay, decay),
                                src_c=(cutlass.Float32(0.0), cutlass.Float32(0.0)),
                            )
                            r_h[i, 2], r_h[i, 3] = cute.arch.fma_packed_f32x2(
                                src_a=(r_h[i, 2], r_h[i, 3]),
                                src_b=(decay, decay),
                                src_c=(cutlass.Float32(0.0), cutlass.Float32(0.0)),
                            )
                            r_h[i + 1, 0], r_h[i + 1, 1] = cute.arch.fma_packed_f32x2(
                                src_a=(r_h[i + 1, 0], r_h[i + 1, 1]),
                                src_b=(decay, decay),
                                src_c=(cutlass.Float32(0.0), cutlass.Float32(0.0)),
                            )
                            r_h[i + 1, 2], r_h[i + 1, 3] = cute.arch.fma_packed_f32x2(
                                src_a=(r_h[i + 1, 2], r_h[i + 1, 3]),
                                src_b=(decay, decay),
                                src_c=(cutlass.Float32(0.0), cutlass.Float32(0.0)),
                            )
                            t0, t1 = cute.arch.mul_packed_f32x2(
                                src_a=(r_h[i + 1, 0], r_h[i + 1, 1]), src_b=(kv1, kv1)
                            )
                            t2, t3 = cute.arch.mul_packed_f32x2(
                                src_a=(r_h[i + 1, 2], r_h[i + 1, 3]), src_b=(kv1, kv1)
                            )
                            t0, t1 = cute.arch.fma_packed_f32x2(
                                src_a=(r_h[i, 0], r_h[i, 1]), src_b=(kv0, kv0), src_c=(t0, t1)
                            )
                            t2, t3 = cute.arch.fma_packed_f32x2(
                                src_a=(r_h[i, 2], r_h[i, 3]), src_b=(kv0, kv0), src_c=(t2, t3)
                            )
                            if cutlass.const_expr(i < 8):
                                p0, p1 = cute.arch.add_packed_f32x2(src_a=(p0, p1), src_b=(t0, t1))
                                p2, p3 = cute.arch.add_packed_f32x2(src_a=(p2, p3), src_b=(t2, t3))
                            else:
                                p0hi, p1hi = cute.arch.add_packed_f32x2(src_a=(p0hi, p1hi), src_b=(t0, t1))
                                p2hi, p3hi = cute.arch.add_packed_f32x2(src_a=(p2hi, p3hi), src_b=(t2, t3))
                        p0, p1 = cute.arch.add_packed_f32x2(src_a=(p0, p1), src_b=(p0hi, p1hi))
                        p2, p3 = cute.arch.add_packed_f32x2(src_a=(p2, p3), src_b=(p2hi, p3hi))
                        for offset in [4, 2, 1]:
                            s0 = cute.arch.shuffle_sync_bfly(p0, offset=offset, mask=-1, mask_and_clamp=31)
                            s1 = cute.arch.shuffle_sync_bfly(p1, offset=offset, mask=-1, mask_and_clamp=31)
                            s2 = cute.arch.shuffle_sync_bfly(p2, offset=offset, mask=-1, mask_and_clamp=31)
                            s3 = cute.arch.shuffle_sync_bfly(p3, offset=offset, mask=-1, mask_and_clamp=31)
                            p0, p1 = cute.arch.add_packed_f32x2(src_a=(p0, p1), src_b=(s0, s1))
                            p2, p3 = cute.arch.add_packed_f32x2(src_a=(p2, p3), src_b=(s2, s3))
                        d0, d1 = cute.arch.sub_packed_f32x2(src_a=(vv0, vv1), src_b=(p0, p1))
                        d2, d3 = cute.arch.sub_packed_f32x2(src_a=(vv2, vv3), src_b=(p2, p3))
                        d0, d1 = cute.arch.mul_packed_f32x2(src_a=(d0, d1), src_b=(beta, beta))
                        d2, d3 = cute.arch.mul_packed_f32x2(src_a=(d2, d3), src_b=(beta, beta))
                        sq_tile = cute.local_tile(s_q, (1, 1, _ELEMS_PER_LANE), (it, lane_group, 0))
                        cute.autovec_copy(sq_tile, r_q)
                        o0 = cutlass.Float32(0.0)
                        o1 = cutlass.Float32(0.0)
                        o2 = cutlass.Float32(0.0)
                        o3 = cutlass.Float32(0.0)
                        o0hi = cutlass.Float32(0.0)
                        o1hi = cutlass.Float32(0.0)
                        o2hi = cutlass.Float32(0.0)
                        o3hi = cutlass.Float32(0.0)
                        for i in cutlass.range_constexpr(0, _ELEMS_PER_LANE, 2):
                            kv0 = r_k[i]
                            kv1 = r_k[i + 1]
                            qv0 = r_q[i]
                            qv1 = r_q[i + 1]
                            r_h[i, 0], r_h[i, 1] = cute.arch.fma_packed_f32x2(
                                src_a=(kv0, kv0), src_b=(d0, d1), src_c=(r_h[i, 0], r_h[i, 1])
                            )
                            r_h[i, 2], r_h[i, 3] = cute.arch.fma_packed_f32x2(
                                src_a=(kv0, kv0), src_b=(d2, d3), src_c=(r_h[i, 2], r_h[i, 3])
                            )
                            r_h[i + 1, 0], r_h[i + 1, 1] = cute.arch.fma_packed_f32x2(
                                src_a=(kv1, kv1), src_b=(d0, d1), src_c=(r_h[i + 1, 0], r_h[i + 1, 1])
                            )
                            r_h[i + 1, 2], r_h[i + 1, 3] = cute.arch.fma_packed_f32x2(
                                src_a=(kv1, kv1), src_b=(d2, d3), src_c=(r_h[i + 1, 2], r_h[i + 1, 3])
                            )
                            u0, u1 = cute.arch.mul_packed_f32x2(
                                src_a=(r_h[i + 1, 0], r_h[i + 1, 1]), src_b=(qv1, qv1)
                            )
                            u2, u3 = cute.arch.mul_packed_f32x2(
                                src_a=(r_h[i + 1, 2], r_h[i + 1, 3]), src_b=(qv1, qv1)
                            )
                            u0, u1 = cute.arch.fma_packed_f32x2(
                                src_a=(r_h[i, 0], r_h[i, 1]), src_b=(qv0, qv0), src_c=(u0, u1)
                            )
                            u2, u3 = cute.arch.fma_packed_f32x2(
                                src_a=(r_h[i, 2], r_h[i, 3]), src_b=(qv0, qv0), src_c=(u2, u3)
                            )
                            if cutlass.const_expr(i < 8):
                                o0, o1 = cute.arch.add_packed_f32x2(src_a=(o0, o1), src_b=(u0, u1))
                                o2, o3 = cute.arch.add_packed_f32x2(src_a=(o2, o3), src_b=(u2, u3))
                            else:
                                o0hi, o1hi = cute.arch.add_packed_f32x2(src_a=(o0hi, o1hi), src_b=(u0, u1))
                                o2hi, o3hi = cute.arch.add_packed_f32x2(src_a=(o2hi, o3hi), src_b=(u2, u3))
                        o0, o1 = cute.arch.add_packed_f32x2(src_a=(o0, o1), src_b=(o0hi, o1hi))
                        o2, o3 = cute.arch.add_packed_f32x2(src_a=(o2, o3), src_b=(o2hi, o3hi))
                        for offset in [4, 2, 1]:
                            s0 = cute.arch.shuffle_sync_bfly(o0, offset=offset, mask=-1, mask_and_clamp=31)
                            s1 = cute.arch.shuffle_sync_bfly(o1, offset=offset, mask=-1, mask_and_clamp=31)
                            s2 = cute.arch.shuffle_sync_bfly(o2, offset=offset, mask=-1, mask_and_clamp=31)
                            s3 = cute.arch.shuffle_sync_bfly(o3, offset=offset, mask=-1, mask_and_clamp=31)
                            o0, o1 = cute.arch.add_packed_f32x2(src_a=(o0, o1), src_b=(s0, s1))
                            o2, o3 = cute.arch.add_packed_f32x2(src_a=(o2, o3), src_b=(s2, s3))
                        if lane_group == 0:
                            r_v4[0] = cutlass.BFloat16(o0)
                            r_v4[1] = cutlass.BFloat16(o1)
                            r_v4[2] = cutlass.BFloat16(o2)
                            r_v4[3] = cutlass.BFloat16(o3)
                            cute.autovec_copy(r_v4, sv_tile)

            if cutlass.const_expr(not bf16_entry_state_c):
                r_st_fp32 = cute.make_rmem_tensor(cute.make_layout((8,), stride=(1,)), cutlass.Float32)
                if cutlass.const_expr(index_rank_c == 1):
                    st_idx_out = cutlass.Int64(indices_t[i_n])
                else:
                    st_idx_out = cutlass.Int64(indices_t[i_n, 0])
                if st_idx_out > 0:
                    if cutlass.const_expr(paged_state_c):
                        hslot_st_p = state_t[st_idx_out, i_hv, None, None]
                        for row in cutlass.range_constexpr(_ILP_ROWS):
                            for part_st in cutlass.range_constexpr(2):
                                ht_sp = cute.local_tile(hslot_st_p, (1, 8), (vbase + row, lane_group + part_st * 8))
                                for idx_s in cutlass.range_constexpr(8):
                                    r_st_fp32[idx_s] = r_h[part_st * 8 + idx_s, row]
                                cute.autovec_copy(r_st_fp32, ht_sp)
                    else:
                        h_off64_st = (st_idx_out * cutlass.Int64(HV_c) + cutlass.Int64(i_hv)) * cutlass.Int64(_V * _K)
                        hslot_st_c = cute.make_tensor(
                            (state_t.iterator + h_off64_st).align(16),
                            cute.make_layout((_V, _K), stride=(_K, 1)),
                        )
                        for row in cutlass.range_constexpr(_ILP_ROWS):
                            for part_st in cutlass.range_constexpr(2):
                                ht_sc = cute.local_tile(hslot_st_c, (1, 8), (vbase + row, lane_group + part_st * 8))
                                for idx_s in cutlass.range_constexpr(8):
                                    r_st_fp32[idx_s] = r_h[part_st * 8 + idx_s, row]
                                cute.autovec_copy(r_st_fp32, ht_sc)

        cute.arch.sync_threads()
        for v_idx in cutlass.range_constexpr((total_v_vecs + threads_c - 1) // threads_c):
            lin = v_idx * threads_c + tidx
            if lin < total_v_vecs:
                vt_it = lin // v_vecs_per_tok
                vt_col = lin % v_vecs_per_tok
                if vt_it < seq_len:
                    sv_src = cute.local_tile(s_v, (1, 8), (vt_it, vt_col))
                    cute.autovec_copy(sv_src, r_vb)
                    ot = cute.local_tile(
                        out_t, (1, 1, 1, 8), (0, bos + vt_it, i_hv, i_vtile * v_vecs_per_tok + vt_col)
                    )
                    cute.autovec_copy(r_vb, ot)

    @cute.jit
    def _launch(
        q_t: cute.Tensor,
        k_t: cute.Tensor,
        v_t: cute.Tensor,
        a_t: cute.Tensor,
        b_t: cute.Tensor,
        A_log_t: cute.Tensor,
        dt_bias_t: cute.Tensor,
        state_t: cute.Tensor,
        indices_t: cute.Tensor,
        cu_t: cute.Tensor,
        out_t: cute.Tensor,
        stream: cuda.CUstream,
    ):
        num_sequences = cu_t.shape[0] - 1
        num_v_tiles = _V // tile_v
        smem = 2 * max_steps * _SK_TOK_STRIDE * 4 + max_steps * 2 * 4 + max_steps * (tile_v + 8) * 2 + 512
        _kernel(
            q_t,
            k_t,
            v_t,
            a_t,
            b_t,
            A_log_t,
            dt_bias_t,
            state_t,
            indices_t,
            cu_t,
            out_t,
            bf16_entry_state,
            paged_state,
            idx_rank,
            max_steps,
            tile_v,
            groups,
            warps,
            threads,
            H,
            HV,
        ).launch(
            grid=(num_sequences * HV * num_v_tiles, 1, 1),
            block=(threads, 1, 1),
            smem=smem,
            stream=stream,
        )

    if "compiled" not in cache:
        stream = cuda.CUstream(torch.cuda.current_stream(q.device).cuda_stream)
        state_arg = from_dlpack(state, assumed_align=16)
        if not paged_state:
            state_arg = state_arg.mark_compact_shape_dynamic(mode=0, stride_order=(0, 1, 2, 3), divisibility=1)
        else:
            state_arg = state_arg.mark_layout_dynamic(leading_dim=3)
        index_arg = from_dlpack(state_indices, assumed_align=4)
        if state_indices.stride(-1) == 1:
            index_arg = index_arg.mark_layout_dynamic(leading_dim=state_indices.ndim - 1)
        else:
            index_arg = index_arg.mark_layout_dynamic()
        if io_contig:
            q_arg = from_dlpack(q, assumed_align=16).mark_compact_shape_dynamic(
                mode=1, stride_order=(0, 1, 2, 3), divisibility=1
            )
            k_arg = from_dlpack(k, assumed_align=16).mark_compact_shape_dynamic(
                mode=1, stride_order=(0, 1, 2, 3), divisibility=1
            )
            v_arg = from_dlpack(v, assumed_align=16).mark_compact_shape_dynamic(
                mode=1, stride_order=(0, 1, 2, 3), divisibility=1
            )
            a_arg = from_dlpack(a_rows, assumed_align=2).mark_compact_shape_dynamic(
                mode=0, stride_order=(0, 1), divisibility=1
            )
            b_arg = from_dlpack(b_rows, assumed_align=2).mark_compact_shape_dynamic(
                mode=0, stride_order=(0, 1), divisibility=1
            )
            out_arg = from_dlpack(output, assumed_align=16).mark_compact_shape_dynamic(
                mode=1, stride_order=(0, 1, 2, 3), divisibility=1
            )
        else:
            q_arg = from_dlpack(q, assumed_align=16).mark_layout_dynamic(leading_dim=3)
            k_arg = from_dlpack(k, assumed_align=16).mark_layout_dynamic(leading_dim=3)
            v_arg = from_dlpack(v, assumed_align=16).mark_layout_dynamic(leading_dim=3)
            a_arg = from_dlpack(a_rows, assumed_align=2).mark_layout_dynamic(leading_dim=1)
            b_arg = from_dlpack(b_rows, assumed_align=2).mark_layout_dynamic(leading_dim=1)
            out_arg = from_dlpack(output, assumed_align=16).mark_layout_dynamic(leading_dim=3)
        options = "--enable-tvm-ffi --generate-line-info"
        compiled = load_or_compile_cute_aot(
            key_parts=(
                "gdn_cute_prefill_unified_v2",
                bf16_entry_state,
                paged_state,
                idx_rank,
                state_indices.stride(-1) == 1,
                io_contig,
                max_steps,
                tile_v,
                threads,
                H,
                HV,
                str(A_log.dtype),
                str(dt_bias.dtype),
            ),
            source_files=(__file__,),
            compile_options=options,
            enable_tvm_ffi=True,
            build_fn=lambda: cute.compile(
                _launch,
                q_arg,
                k_arg,
                v_arg,
                a_arg,
                b_arg,
                from_dlpack(A_log_view, assumed_align=16),
                from_dlpack(dt_bias_view, assumed_align=16),
                state_arg,
                index_arg,
                from_dlpack(cu_arg, assumed_align=4).mark_layout_dynamic(leading_dim=0),
                out_arg,
                stream,
                options=options,
            ),
        )
        cache["compiled"] = compiled
        _STATS["compiled"] += 1
        if bf16_entry_state:
            COMPILES["n"] += 1
        gc.collect()
    stream = cuda.CUstream(torch.cuda.current_stream(q.device).cuda_stream)
    cache["compiled"](q, k, v, a_rows, b_rows, A_log_view, dt_bias_view, state, state_indices, cu_arg, output, stream)
    return output


def _compile_and_run(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    a: torch.Tensor,
    b: torch.Tensor,
    A_log: torch.Tensor,
    dt_bias: torch.Tensor,
    ssm_state: torch.Tensor,
    state_indices: torch.Tensor,
    cu_seqlens: torch.Tensor | None,
) -> torch.Tensor:
    return _run_unified(
        q,
        k,
        v,
        a,
        b,
        A_log,
        dt_bias,
        ssm_state,
        state_indices,
        cu_seqlens,
        bf16_entry_state=False,
    )


def cute_prefill_bf16_state(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    a: torch.Tensor,
    b: torch.Tensor,
    A_log: torch.Tensor,
    dt_bias: torch.Tensor,
    h_state: torch.Tensor,
    cu_seqlens: torch.Tensor,
    output: torch.Tensor | None = None,
) -> torch.Tensor:
    if cu_seqlens is None:
        raise ValueError("CuTe prefill requires explicit sequence boundaries")
    if h_state.dtype != torch.bfloat16 or not h_state.is_contiguous():
        raise ValueError("BF16 prefill leaf consumes the contiguous bf16 boundary snapshot")
    if h_state.shape[0] < cu_seqlens.numel() - 1:
        raise ValueError("boundary snapshot has fewer rows than chunk segments")
    return _run_unified(
        q,
        k,
        v,
        a,
        b,
        A_log,
        dt_bias,
        h_state,
        cu_seqlens,
        cu_seqlens,
        bf16_entry_state=True,
        output=output,
    )


@functools.cache
def _single_seq_compiled_cache(
    *,
    has_closed: bool,
    paged_state: bool,
    tile_v: int,
    threads: int,
    H: int,
    HV: int,
    a_log_dtype: torch.dtype,
    dt_bias_dtype: torch.dtype,
) -> dict[str, Any]:
    return {}


def cute_prefill_bf16_single_seq(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    a: torch.Tensor,
    b: torch.Tensor,
    A_log: torch.Tensor,
    dt_bias: torch.Tensor,
    *,
    h_state: torch.Tensor | None,
    final_state: torch.Tensor | None,
    ssm_state: torch.Tensor,
    entry_state: torch.Tensor,
    pos: torch.Tensor,
    row: torch.Tensor,
    pos_new: torch.Tensor,
    output: torch.Tensor | None = None,
) -> torch.Tensor:
    """Single-launch SM100 single-sequence prefill handling closed BF16 chunks + open tail + state handoff.

    Eliminates the separate tail CuTe launch, ``tail_pool`` allocation/zero/cast, ``.contiguous()``
    slices, and ATen ``index_put_`` handoff on non-64-aligned lengths while preserving exact 0-ULP
    output, running state, entry state, and position parity.
    """
    def _norm_b1(t: torch.Tensor) -> torch.Tensor:
        if t.ndim == 4 and t.shape[0] == 1 and t.is_contiguous():
            expected_s0 = t.shape[1] * t.stride(1)
            if t.stride(0) != expected_s0:
                return torch.as_strided(
                    t,
                    t.shape,
                    (expected_s0, t.stride(1), t.stride(2), t.stride(3)),
                    t.storage_offset(),
                )
        return t

    q = _norm_b1(q)
    k = _norm_b1(k)
    v = _norm_b1(v)
    if output is None:
        output = torch.empty_like(v)
    else:
        output = _norm_b1(output)

    A_log_view = A_log.detach()
    dt_bias_view = dt_bias.detach()
    H = q.shape[2]
    HV = v.shape[2]
    a_rows = a.view(-1, HV)
    b_rows = b.view(-1, HV)
    row_1d = row.view(1)
    pos_new_1d = pos_new.view(1)

    has_closed = h_state is not None and final_state is not None and q.shape[1] >= _CHUNK
    if has_closed:
        h_arg_t = h_state.reshape(-1, HV, _V, _K)
        final_arg_t = final_state.reshape(1, HV, _V, _K)
    else:
        # Unused dummy tensors for compile-time has_closed=False specialization (never dereferenced).
        h_arg_t = torch.empty((1, HV, _V, _K), dtype=torch.bfloat16, device=q.device)
        final_arg_t = torch.empty((1, HV, _V, _K), dtype=torch.float32, device=q.device)

    max_steps = _CHUNK
    tile_v, threads = _prefill_layout()
    groups = threads // _LANES_PER_GROUP
    warps = threads // 32
    paged_state = (not ssm_state.is_contiguous()) or (not entry_state.is_contiguous())

    cache = _single_seq_compiled_cache(
        has_closed=has_closed,
        paged_state=paged_state,
        tile_v=tile_v,
        threads=threads,
        H=H,
        HV=HV,
        a_log_dtype=A_log.dtype,
        dt_bias_dtype=dt_bias.dtype,
    )
    torch.cuda.set_device(q.device)
    compiled = cache.get("compiled")
    if compiled is not None:
        stream = cuda.CUstream(torch.cuda.current_stream(q.device).cuda_stream)
        compiled(
            q, k, v, a_rows, b_rows, A_log_view, dt_bias_view,
            h_arg_t, final_arg_t, ssm_state, entry_state, pos, row_1d, pos_new_1d, output, stream,
        )
        return output

    @cute.kernel
    def _single_seq_kernel(
        q_t: cute.Tensor,
        k_t: cute.Tensor,
        v_t: cute.Tensor,
        a_t: cute.Tensor,
        b_t: cute.Tensor,
        A_log_t: cute.Tensor,
        dt_bias_t: cute.Tensor,
        h_t: cute.Tensor,
        final_t: cute.Tensor,
        ssm_t: cute.Tensor,
        entry_t: cute.Tensor,
        pos_t: cute.Tensor,
        row_t: cute.Tensor,
        pos_new_t: cute.Tensor,
        out_t: cute.Tensor,
        has_closed_c: cutlass.Constexpr[bool],
        paged_state_c: cutlass.Constexpr[bool],
        max_steps_c: cutlass.Constexpr[int],
        tile_v_c: cutlass.Constexpr[int],
        groups_c: cutlass.Constexpr[int],
        warps_c: cutlass.Constexpr[int],
        threads_c: cutlass.Constexpr[int],
        H_c: cutlass.Constexpr[int],
        HV_c: cutlass.Constexpr[int],
    ):
        tidx, _, _ = cute.arch.thread_idx()
        lane = tidx % 32
        warp = cute.arch.make_warp_uniform(cute.arch.warp_idx())
        job, _, _ = cute.arch.block_idx()
        num_v_tiles: cutlass.Constexpr[int] = _V // tile_v_c
        i_n = job // (HV_c * num_v_tiles)
        i_nh_tile = job % (HV_c * num_v_tiles)
        i_hv = i_nh_tile // num_v_tiles
        i_vtile = i_nh_tile % num_v_tiles
        i_h = i_hv // (HV_c // H_c)

        total_t = cutlass.Int64(q_t.shape[1])
        seq_m = total_t // max_steps_c
        bos = cutlass.Int64(i_n) * max_steps_c
        rem = total_t - bos
        seq_len = cutlass.Int64(max_steps_c)
        if rem < seq_len:
            seq_len = rem
        if seq_len < 0:
            seq_len = cutlass.Int64(0)
        is_tail_cta = cutlass.Int64(i_n) == seq_m

        group = tidx // _LANES_PER_GROUP
        lane_group = tidx % _LANES_PER_GROUP

        smem = cutlass.utils.SmemAllocator()
        s_q = smem.allocate_tensor(
            cutlass.Float32,
            cute.make_layout(
                (max_steps_c, _LANES_PER_GROUP, _ELEMS_PER_LANE),
                stride=(_SK_TOK_STRIDE, _SK_LG_STRIDE, 1),
            ),
            byte_alignment=16,
        )
        s_k = smem.allocate_tensor(
            cutlass.Float32,
            cute.make_layout(
                (max_steps_c, _LANES_PER_GROUP, _ELEMS_PER_LANE),
                stride=(_SK_TOK_STRIDE, _SK_LG_STRIDE, 1),
            ),
            byte_alignment=16,
        )
        s_gb = smem.allocate_tensor(
            cutlass.Float32,
            cute.make_layout((max_steps_c, 2), stride=(2, 1)),
            byte_alignment=16,
        )
        s_v = smem.allocate_tensor(
            cutlass.BFloat16,
            cute.make_layout((max_steps_c, tile_v_c + 8), stride=(tile_v_c + 8, 1)),
            byte_alignment=16,
        )

        r_qb = cute.make_rmem_tensor(cute.make_layout((8,), stride=(1,)), cutlass.BFloat16)
        r_kb = cute.make_rmem_tensor(cute.make_layout((8,), stride=(1,)), cutlass.BFloat16)
        r_vb = cute.make_rmem_tensor(cute.make_layout((8,), stride=(1,)), cutlass.BFloat16)
        r_v4 = cute.make_rmem_tensor(cute.make_layout((_ILP_ROWS,), stride=(1,)), cutlass.BFloat16)
        r_q = cute.make_rmem_tensor(cute.make_layout((_ELEMS_PER_LANE,), stride=(1,)), cutlass.Float32)
        r_k = cute.make_rmem_tensor(cute.make_layout((_ELEMS_PER_LANE,), stride=(1,)), cutlass.Float32)
        r_h = cute.make_rmem_tensor(
            cute.make_layout((_ELEMS_PER_LANE, _ILP_ROWS), stride=(_ILP_ROWS, 1)),
            cutlass.Float32,
        )
        r_al = cutlass.Float32(A_log_t[i_hv])
        r_db = cutlass.Float32(dt_bias_t[i_hv])
        member_pre = lane % _LANES_PER_GROUP

        v_vecs_per_tok: cutlass.Constexpr[int] = tile_v_c // 8
        total_v_vecs: cutlass.Constexpr[int] = max_steps_c * v_vecs_per_tok
        num_passes: cutlass.Constexpr[int] = (max_steps_c + warps_c - 1) // warps_c

        if seq_len > 0:
            for pass_idx in cutlass.range_constexpr(num_passes):
                prep_it = pass_idx * warps_c + warp
                if prep_it < seq_len:
                    tok = bos + prep_it
                    for part in cutlass.range_constexpr(2):
                        qt = cute.local_tile(q_t, (1, 1, 1, 8), (0, tok, i_h, member_pre + part * 8))
                        kt = cute.local_tile(k_t, (1, 1, 1, 8), (0, tok, i_h, member_pre + part * 8))
                        cute.autovec_copy(qt, r_qb)
                        cute.autovec_copy(kt, r_kb)
                        for j in cutlass.range_constexpr(8):
                            r_q[part * 8 + j] = cutlass.Float32(r_qb[j])
                            r_k[part * 8 + j] = cutlass.Float32(r_kb[j])
                    qsum = cutlass.Float32(0.0)
                    qhi = cutlass.Float32(0.0)
                    khi = cutlass.Float32(0.0)
                    ksum = cutlass.Float32(0.0)
                    for i in cutlass.range_constexpr(_ELEMS_PER_LANE):
                        if cutlass.const_expr(i < 8):
                            qsum += r_q[i] * r_q[i]
                            ksum += r_k[i] * r_k[i]
                        else:
                            qhi += r_q[i] * r_q[i]
                            khi += r_k[i] * r_k[i]
                    qsum += qhi
                    ksum += khi
                    for offset in [4, 2, 1]:
                        qsum += cute.arch.shuffle_sync_bfly(qsum, offset=offset, mask=-1, mask_and_clamp=31)
                        ksum += cute.arch.shuffle_sync_bfly(ksum, offset=offset, mask=-1, mask_and_clamp=31)
                    qscale = cute.rsqrt(qsum + 1e-06, fastmath=True) * (1.0 / math.sqrt(float(_K)))
                    kscale = cute.rsqrt(ksum + 1e-06, fastmath=True)
                    for i in cutlass.range_constexpr(_ELEMS_PER_LANE):
                        r_q[i] = r_q[i] * qscale
                        r_k[i] = r_k[i] * kscale
                    if lane < _LANES_PER_GROUP:
                        sq_dst = cute.local_tile(s_q, (1, 1, _ELEMS_PER_LANE), (prep_it, member_pre, 0))
                        sk_dst = cute.local_tile(s_k, (1, 1, _ELEMS_PER_LANE), (prep_it, member_pre, 0))
                        cute.autovec_copy(r_q, sq_dst)
                        cute.autovec_copy(r_k, sk_dst)
                    if lane == 0:
                        av = cutlass.Float32(a_t[tok, i_hv]) + r_db
                        exp_av = cute.exp(av, fastmath=True)
                        softplus = cute.log(cutlass.Float32(1.0) + exp_av, fastmath=True)
                        if av > 20.0:
                            softplus = av
                        decay = cute.exp(-cute.exp(r_al, fastmath=True) * softplus, fastmath=True)
                        bv = cutlass.Float32(b_t[tok, i_hv])
                        beta = cutlass.Float32(1.0) / (cutlass.Float32(1.0) + cute.exp(-bv, fastmath=True))
                        s_gb[prep_it, 0] = decay
                        s_gb[prep_it, 1] = beta

            for v_idx in cutlass.range_constexpr((total_v_vecs + threads_c - 1) // threads_c):
                lin = v_idx * threads_c + tidx
                if lin < total_v_vecs:
                    vt_it = lin // v_vecs_per_tok
                    vt_col = lin % v_vecs_per_tok
                    if vt_it < seq_len:
                        vt = cute.local_tile(
                            v_t, (1, 1, 1, 8), (0, bos + vt_it, i_hv, i_vtile * v_vecs_per_tok + vt_col)
                        )
                        cute.autovec_copy(vt, r_vb)
                        sv_dst = cute.local_tile(s_v, (1, 8), (vt_it, vt_col))
                        cute.autovec_copy(r_vb, sv_dst)

        cute.arch.sync_threads()

        row_idx = cutlass.Int64(row_t[0])
        if is_tail_cta and i_hv == 0 and i_vtile == 0 and tidx == 0:
            pos_t[row_idx] = pos_new_t[0]

        v_tile_base = i_vtile * tile_v_c
        for row_iter in cutlass.range_constexpr(tile_v_c // (groups_c * _ILP_ROWS)):
            v_local = group * (tile_v_c // groups_c) + row_iter * _ILP_ROWS
            vbase = v_tile_base + v_local

            if cutlass.const_expr(has_closed_c):
                if not is_tail_cta:
                    r_ht_bf16 = cute.make_rmem_tensor(cute.make_layout((8,), stride=(1,)), cutlass.BFloat16)
                    h_off64_bf16 = (
                        cutlass.Int64(i_n) * cutlass.Int64(HV_c) + cutlass.Int64(i_hv)
                    ) * cutlass.Int64(_V * _K)
                    hslot_bf16 = cute.make_tensor(
                        (h_t.iterator + h_off64_bf16).align(16),
                        cute.make_layout((_V, _K), stride=(_K, 1)),
                    )
                    for row_i in cutlass.range_constexpr(_ILP_ROWS):
                        for part_ld in cutlass.range_constexpr(2):
                            ht_b = cute.local_tile(hslot_bf16, (1, 8), (vbase + row_i, lane_group + part_ld * 8))
                            cute.autovec_copy(
                                ht_b, r_ht_bf16, l1c_evict_priority=cute.nvgpu.CacheEvictionPriority.EVICT_FIRST
                            )
                            for idx_b in cutlass.range_constexpr(8):
                                r_h[part_ld * 8 + idx_b, row_i] = cutlass.Float32(r_ht_bf16[idx_b])
                else:
                    r_ht_fp32 = cute.make_rmem_tensor(cute.make_layout((8,), stride=(1,)), cutlass.Float32)
                    fin_off64 = cutlass.Int64(i_hv) * cutlass.Int64(_V * _K)
                    finslot = cute.make_tensor(
                        (final_t.iterator + fin_off64).align(16),
                        cute.make_layout((_V, _K), stride=(_K, 1)),
                    )
                    if cutlass.const_expr(paged_state_c):
                        ent_slot_p = entry_t[row_idx, i_hv, None, None]
                        for row_i in cutlass.range_constexpr(_ILP_ROWS):
                            for part_ld in cutlass.range_constexpr(2):
                                ft = cute.local_tile(finslot, (1, 8), (vbase + row_i, lane_group + part_ld * 8))
                                cute.autovec_copy(
                                    ft, r_ht_fp32, l1c_evict_priority=cute.nvgpu.CacheEvictionPriority.EVICT_FIRST
                                )
                                et = cute.local_tile(ent_slot_p, (1, 8), (vbase + row_i, lane_group + part_ld * 8))
                                cute.autovec_copy(r_ht_fp32, et)
                                for idx_f in cutlass.range_constexpr(8):
                                    r_h[part_ld * 8 + idx_f, row_i] = cutlass.Float32(cutlass.BFloat16(r_ht_fp32[idx_f]))
                    else:
                        ent_off64 = (row_idx * cutlass.Int64(HV_c) + cutlass.Int64(i_hv)) * cutlass.Int64(_V * _K)
                        ent_slot_c = cute.make_tensor(
                            (entry_t.iterator + ent_off64).align(16),
                            cute.make_layout((_V, _K), stride=(_K, 1)),
                        )
                        for row_i in cutlass.range_constexpr(_ILP_ROWS):
                            for part_ld in cutlass.range_constexpr(2):
                                ft = cute.local_tile(finslot, (1, 8), (vbase + row_i, lane_group + part_ld * 8))
                                cute.autovec_copy(
                                    ft, r_ht_fp32, l1c_evict_priority=cute.nvgpu.CacheEvictionPriority.EVICT_FIRST
                                )
                                et = cute.local_tile(ent_slot_c, (1, 8), (vbase + row_i, lane_group + part_ld * 8))
                                cute.autovec_copy(r_ht_fp32, et)
                                for idx_f in cutlass.range_constexpr(8):
                                    r_h[part_ld * 8 + idx_f, row_i] = cutlass.Float32(cutlass.BFloat16(r_ht_fp32[idx_f]))
            else:
                r_ht_fp32 = cute.make_rmem_tensor(cute.make_layout((8,), stride=(1,)), cutlass.Float32)
                if cutlass.const_expr(paged_state_c):
                    ssm_slot_p = ssm_t[row_idx, i_hv, None, None]
                    for row_i in cutlass.range_constexpr(_ILP_ROWS):
                        for part_ld in cutlass.range_constexpr(2):
                            st_p = cute.local_tile(ssm_slot_p, (1, 8), (vbase + row_i, lane_group + part_ld * 8))
                            cute.autovec_copy(
                                st_p, r_ht_fp32, l1c_evict_priority=cute.nvgpu.CacheEvictionPriority.EVICT_FIRST
                            )
                            for idx_f in cutlass.range_constexpr(8):
                                r_h[part_ld * 8 + idx_f, row_i] = r_ht_fp32[idx_f]
                else:
                    ssm_off64 = (row_idx * cutlass.Int64(HV_c) + cutlass.Int64(i_hv)) * cutlass.Int64(_V * _K)
                    ssm_slot_c = cute.make_tensor(
                        (ssm_t.iterator + ssm_off64).align(16),
                        cute.make_layout((_V, _K), stride=(_K, 1)),
                    )
                    for row_i in cutlass.range_constexpr(_ILP_ROWS):
                        for part_ld in cutlass.range_constexpr(2):
                            st_c = cute.local_tile(ssm_slot_c, (1, 8), (vbase + row_i, lane_group + part_ld * 8))
                            cute.autovec_copy(
                                st_c, r_ht_fp32, l1c_evict_priority=cute.nvgpu.CacheEvictionPriority.EVICT_FIRST
                            )
                            for idx_f in cutlass.range_constexpr(8):
                                r_h[part_ld * 8 + idx_f, row_i] = r_ht_fp32[idx_f]

            if seq_len == max_steps_c:
                for it in cutlass.range(max_steps_c, unroll=1, unroll_full=False):
                    decay = s_gb[it, 0]
                    beta = s_gb[it, 1]
                    sv_tile = cute.local_tile(s_v, (1, _ILP_ROWS), (it, v_local // _ILP_ROWS))
                    cute.autovec_copy(sv_tile, r_v4)
                    vv0 = cutlass.Float32(r_v4[0])
                    vv1 = cutlass.Float32(r_v4[1])
                    vv2 = cutlass.Float32(r_v4[2])
                    vv3 = cutlass.Float32(r_v4[3])
                    sk_tile = cute.local_tile(s_k, (1, 1, _ELEMS_PER_LANE), (it, lane_group, 0))
                    cute.autovec_copy(sk_tile, r_k)
                    p0 = cutlass.Float32(0.0)
                    p1 = cutlass.Float32(0.0)
                    p2 = cutlass.Float32(0.0)
                    p3 = cutlass.Float32(0.0)
                    p0hi = cutlass.Float32(0.0)
                    p1hi = cutlass.Float32(0.0)
                    p2hi = cutlass.Float32(0.0)
                    p3hi = cutlass.Float32(0.0)
                    for i in cutlass.range_constexpr(0, _ELEMS_PER_LANE, 2):
                        kv0 = r_k[i]
                        kv1 = r_k[i + 1]
                        r_h[i, 0], r_h[i, 1] = cute.arch.fma_packed_f32x2(
                            src_a=(r_h[i, 0], r_h[i, 1]),
                            src_b=(decay, decay),
                            src_c=(cutlass.Float32(0.0), cutlass.Float32(0.0)),
                        )
                        r_h[i, 2], r_h[i, 3] = cute.arch.fma_packed_f32x2(
                            src_a=(r_h[i, 2], r_h[i, 3]),
                            src_b=(decay, decay),
                            src_c=(cutlass.Float32(0.0), cutlass.Float32(0.0)),
                        )
                        r_h[i + 1, 0], r_h[i + 1, 1] = cute.arch.fma_packed_f32x2(
                            src_a=(r_h[i + 1, 0], r_h[i + 1, 1]),
                            src_b=(decay, decay),
                            src_c=(cutlass.Float32(0.0), cutlass.Float32(0.0)),
                        )
                        r_h[i + 1, 2], r_h[i + 1, 3] = cute.arch.fma_packed_f32x2(
                            src_a=(r_h[i + 1, 2], r_h[i + 1, 3]),
                            src_b=(decay, decay),
                            src_c=(cutlass.Float32(0.0), cutlass.Float32(0.0)),
                        )
                        t0, t1 = cute.arch.mul_packed_f32x2(
                            src_a=(r_h[i + 1, 0], r_h[i + 1, 1]), src_b=(kv1, kv1)
                        )
                        t2, t3 = cute.arch.mul_packed_f32x2(
                            src_a=(r_h[i + 1, 2], r_h[i + 1, 3]), src_b=(kv1, kv1)
                        )
                        t0, t1 = cute.arch.fma_packed_f32x2(
                            src_a=(r_h[i, 0], r_h[i, 1]), src_b=(kv0, kv0), src_c=(t0, t1)
                        )
                        t2, t3 = cute.arch.fma_packed_f32x2(
                            src_a=(r_h[i, 2], r_h[i, 3]), src_b=(kv0, kv0), src_c=(t2, t3)
                        )
                        if cutlass.const_expr(i < 8):
                            p0, p1 = cute.arch.add_packed_f32x2(src_a=(p0, p1), src_b=(t0, t1))
                            p2, p3 = cute.arch.add_packed_f32x2(src_a=(p2, p3), src_b=(t2, t3))
                        else:
                            p0hi, p1hi = cute.arch.add_packed_f32x2(src_a=(p0hi, p1hi), src_b=(t0, t1))
                            p2hi, p3hi = cute.arch.add_packed_f32x2(src_a=(p2hi, p3hi), src_b=(t2, t3))
                    p0, p1 = cute.arch.add_packed_f32x2(src_a=(p0, p1), src_b=(p0hi, p1hi))
                    p2, p3 = cute.arch.add_packed_f32x2(src_a=(p2, p3), src_b=(p2hi, p3hi))
                    for offset in [4, 2, 1]:
                        s0 = cute.arch.shuffle_sync_bfly(p0, offset=offset, mask=-1, mask_and_clamp=31)
                        s1 = cute.arch.shuffle_sync_bfly(p1, offset=offset, mask=-1, mask_and_clamp=31)
                        s2 = cute.arch.shuffle_sync_bfly(p2, offset=offset, mask=-1, mask_and_clamp=31)
                        s3 = cute.arch.shuffle_sync_bfly(p3, offset=offset, mask=-1, mask_and_clamp=31)
                        p0, p1 = cute.arch.add_packed_f32x2(src_a=(p0, p1), src_b=(s0, s1))
                        p2, p3 = cute.arch.add_packed_f32x2(src_a=(p2, p3), src_b=(s2, s3))
                    d0, d1 = cute.arch.sub_packed_f32x2(src_a=(vv0, vv1), src_b=(p0, p1))
                    d2, d3 = cute.arch.sub_packed_f32x2(src_a=(vv2, vv3), src_b=(p2, p3))
                    d0, d1 = cute.arch.mul_packed_f32x2(src_a=(d0, d1), src_b=(beta, beta))
                    d2, d3 = cute.arch.mul_packed_f32x2(src_a=(d2, d3), src_b=(beta, beta))
                    sq_tile = cute.local_tile(s_q, (1, 1, _ELEMS_PER_LANE), (it, lane_group, 0))
                    cute.autovec_copy(sq_tile, r_q)
                    o0 = cutlass.Float32(0.0)
                    o1 = cutlass.Float32(0.0)
                    o2 = cutlass.Float32(0.0)
                    o3 = cutlass.Float32(0.0)
                    o0hi = cutlass.Float32(0.0)
                    o1hi = cutlass.Float32(0.0)
                    o2hi = cutlass.Float32(0.0)
                    o3hi = cutlass.Float32(0.0)
                    for i in cutlass.range_constexpr(0, _ELEMS_PER_LANE, 2):
                        kv0 = r_k[i]
                        kv1 = r_k[i + 1]
                        qv0 = r_q[i]
                        qv1 = r_q[i + 1]
                        r_h[i, 0], r_h[i, 1] = cute.arch.fma_packed_f32x2(
                            src_a=(kv0, kv0), src_b=(d0, d1), src_c=(r_h[i, 0], r_h[i, 1])
                        )
                        r_h[i, 2], r_h[i, 3] = cute.arch.fma_packed_f32x2(
                            src_a=(kv0, kv0), src_b=(d2, d3), src_c=(r_h[i, 2], r_h[i, 3])
                        )
                        r_h[i + 1, 0], r_h[i + 1, 1] = cute.arch.fma_packed_f32x2(
                            src_a=(kv1, kv1), src_b=(d0, d1), src_c=(r_h[i + 1, 0], r_h[i + 1, 1])
                        )
                        r_h[i + 1, 2], r_h[i + 1, 3] = cute.arch.fma_packed_f32x2(
                            src_a=(kv1, kv1), src_b=(d2, d3), src_c=(r_h[i + 1, 2], r_h[i + 1, 3])
                        )
                        u0, u1 = cute.arch.mul_packed_f32x2(
                            src_a=(r_h[i + 1, 0], r_h[i + 1, 1]), src_b=(qv1, qv1)
                        )
                        u2, u3 = cute.arch.mul_packed_f32x2(
                            src_a=(r_h[i + 1, 2], r_h[i + 1, 3]), src_b=(qv1, qv1)
                        )
                        u0, u1 = cute.arch.fma_packed_f32x2(
                            src_a=(r_h[i, 0], r_h[i, 1]), src_b=(qv0, qv0), src_c=(u0, u1)
                        )
                        u2, u3 = cute.arch.fma_packed_f32x2(
                            src_a=(r_h[i, 2], r_h[i, 3]), src_b=(qv0, qv0), src_c=(u2, u3)
                        )
                        if cutlass.const_expr(i < 8):
                            o0, o1 = cute.arch.add_packed_f32x2(src_a=(o0, o1), src_b=(u0, u1))
                            o2, o3 = cute.arch.add_packed_f32x2(src_a=(o2, o3), src_b=(u2, u3))
                        else:
                            o0hi, o1hi = cute.arch.add_packed_f32x2(src_a=(o0hi, o1hi), src_b=(u0, u1))
                            o2hi, o3hi = cute.arch.add_packed_f32x2(src_a=(o2hi, o3hi), src_b=(u2, u3))
                    o0, o1 = cute.arch.add_packed_f32x2(src_a=(o0, o1), src_b=(o0hi, o1hi))
                    o2, o3 = cute.arch.add_packed_f32x2(src_a=(o2, o3), src_b=(o2hi, o3hi))
                    for offset in [4, 2, 1]:
                        s0 = cute.arch.shuffle_sync_bfly(o0, offset=offset, mask=-1, mask_and_clamp=31)
                        s1 = cute.arch.shuffle_sync_bfly(o1, offset=offset, mask=-1, mask_and_clamp=31)
                        s2 = cute.arch.shuffle_sync_bfly(o2, offset=offset, mask=-1, mask_and_clamp=31)
                        s3 = cute.arch.shuffle_sync_bfly(o3, offset=offset, mask=-1, mask_and_clamp=31)
                        o0, o1 = cute.arch.add_packed_f32x2(src_a=(o0, o1), src_b=(s0, s1))
                        o2, o3 = cute.arch.add_packed_f32x2(src_a=(o2, o3), src_b=(s2, s3))
                    if lane_group == 0:
                        r_v4[0] = cutlass.BFloat16(o0)
                        r_v4[1] = cutlass.BFloat16(o1)
                        r_v4[2] = cutlass.BFloat16(o2)
                        r_v4[3] = cutlass.BFloat16(o3)
                        cute.autovec_copy(r_v4, sv_tile)
            elif seq_len > 0:
                seq_len_i32 = cutlass.Int32(seq_len)
                for it in cutlass.range(seq_len_i32, unroll=1, unroll_full=False):
                    decay = s_gb[it, 0]
                    beta = s_gb[it, 1]
                    sv_tile = cute.local_tile(s_v, (1, _ILP_ROWS), (it, v_local // _ILP_ROWS))
                    cute.autovec_copy(sv_tile, r_v4)
                    vv0 = cutlass.Float32(r_v4[0])
                    vv1 = cutlass.Float32(r_v4[1])
                    vv2 = cutlass.Float32(r_v4[2])
                    vv3 = cutlass.Float32(r_v4[3])
                    sk_tile = cute.local_tile(s_k, (1, 1, _ELEMS_PER_LANE), (it, lane_group, 0))
                    cute.autovec_copy(sk_tile, r_k)
                    p0 = cutlass.Float32(0.0)
                    p1 = cutlass.Float32(0.0)
                    p2 = cutlass.Float32(0.0)
                    p3 = cutlass.Float32(0.0)
                    p0hi = cutlass.Float32(0.0)
                    p1hi = cutlass.Float32(0.0)
                    p2hi = cutlass.Float32(0.0)
                    p3hi = cutlass.Float32(0.0)
                    for i in cutlass.range_constexpr(0, _ELEMS_PER_LANE, 2):
                        kv0 = r_k[i]
                        kv1 = r_k[i + 1]
                        r_h[i, 0], r_h[i, 1] = cute.arch.fma_packed_f32x2(
                            src_a=(r_h[i, 0], r_h[i, 1]),
                            src_b=(decay, decay),
                            src_c=(cutlass.Float32(0.0), cutlass.Float32(0.0)),
                        )
                        r_h[i, 2], r_h[i, 3] = cute.arch.fma_packed_f32x2(
                            src_a=(r_h[i, 2], r_h[i, 3]),
                            src_b=(decay, decay),
                            src_c=(cutlass.Float32(0.0), cutlass.Float32(0.0)),
                        )
                        r_h[i + 1, 0], r_h[i + 1, 1] = cute.arch.fma_packed_f32x2(
                            src_a=(r_h[i + 1, 0], r_h[i + 1, 1]),
                            src_b=(decay, decay),
                            src_c=(cutlass.Float32(0.0), cutlass.Float32(0.0)),
                        )
                        r_h[i + 1, 2], r_h[i + 1, 3] = cute.arch.fma_packed_f32x2(
                            src_a=(r_h[i + 1, 2], r_h[i + 1, 3]),
                            src_b=(decay, decay),
                            src_c=(cutlass.Float32(0.0), cutlass.Float32(0.0)),
                        )
                        t0, t1 = cute.arch.mul_packed_f32x2(
                            src_a=(r_h[i + 1, 0], r_h[i + 1, 1]), src_b=(kv1, kv1)
                        )
                        t2, t3 = cute.arch.mul_packed_f32x2(
                            src_a=(r_h[i + 1, 2], r_h[i + 1, 3]), src_b=(kv1, kv1)
                        )
                        t0, t1 = cute.arch.fma_packed_f32x2(
                            src_a=(r_h[i, 0], r_h[i, 1]), src_b=(kv0, kv0), src_c=(t0, t1)
                        )
                        t2, t3 = cute.arch.fma_packed_f32x2(
                            src_a=(r_h[i, 2], r_h[i, 3]), src_b=(kv0, kv0), src_c=(t2, t3)
                        )
                        if cutlass.const_expr(i < 8):
                            p0, p1 = cute.arch.add_packed_f32x2(src_a=(p0, p1), src_b=(t0, t1))
                            p2, p3 = cute.arch.add_packed_f32x2(src_a=(p2, p3), src_b=(t2, t3))
                        else:
                            p0hi, p1hi = cute.arch.add_packed_f32x2(src_a=(p0hi, p1hi), src_b=(t0, t1))
                            p2hi, p3hi = cute.arch.add_packed_f32x2(src_a=(p2hi, p3hi), src_b=(t2, t3))
                    p0, p1 = cute.arch.add_packed_f32x2(src_a=(p0, p1), src_b=(p0hi, p1hi))
                    p2, p3 = cute.arch.add_packed_f32x2(src_a=(p2, p3), src_b=(p2hi, p3hi))
                    for offset in [4, 2, 1]:
                        s0 = cute.arch.shuffle_sync_bfly(p0, offset=offset, mask=-1, mask_and_clamp=31)
                        s1 = cute.arch.shuffle_sync_bfly(p1, offset=offset, mask=-1, mask_and_clamp=31)
                        s2 = cute.arch.shuffle_sync_bfly(p2, offset=offset, mask=-1, mask_and_clamp=31)
                        s3 = cute.arch.shuffle_sync_bfly(p3, offset=offset, mask=-1, mask_and_clamp=31)
                        p0, p1 = cute.arch.add_packed_f32x2(src_a=(p0, p1), src_b=(s0, s1))
                        p2, p3 = cute.arch.add_packed_f32x2(src_a=(p2, p3), src_b=(s2, s3))
                    d0, d1 = cute.arch.sub_packed_f32x2(src_a=(vv0, vv1), src_b=(p0, p1))
                    d2, d3 = cute.arch.sub_packed_f32x2(src_a=(vv2, vv3), src_b=(p2, p3))
                    d0, d1 = cute.arch.mul_packed_f32x2(src_a=(d0, d1), src_b=(beta, beta))
                    d2, d3 = cute.arch.mul_packed_f32x2(src_a=(d2, d3), src_b=(beta, beta))
                    sq_tile = cute.local_tile(s_q, (1, 1, _ELEMS_PER_LANE), (it, lane_group, 0))
                    cute.autovec_copy(sq_tile, r_q)
                    o0 = cutlass.Float32(0.0)
                    o1 = cutlass.Float32(0.0)
                    o2 = cutlass.Float32(0.0)
                    o3 = cutlass.Float32(0.0)
                    o0hi = cutlass.Float32(0.0)
                    o1hi = cutlass.Float32(0.0)
                    o2hi = cutlass.Float32(0.0)
                    o3hi = cutlass.Float32(0.0)
                    for i in cutlass.range_constexpr(0, _ELEMS_PER_LANE, 2):
                        kv0 = r_k[i]
                        kv1 = r_k[i + 1]
                        qv0 = r_q[i]
                        qv1 = r_q[i + 1]
                        r_h[i, 0], r_h[i, 1] = cute.arch.fma_packed_f32x2(
                            src_a=(kv0, kv0), src_b=(d0, d1), src_c=(r_h[i, 0], r_h[i, 1])
                        )
                        r_h[i, 2], r_h[i, 3] = cute.arch.fma_packed_f32x2(
                            src_a=(kv0, kv0), src_b=(d2, d3), src_c=(r_h[i, 2], r_h[i, 3])
                        )
                        r_h[i + 1, 0], r_h[i + 1, 1] = cute.arch.fma_packed_f32x2(
                            src_a=(kv1, kv1), src_b=(d0, d1), src_c=(r_h[i + 1, 0], r_h[i + 1, 1])
                        )
                        r_h[i + 1, 2], r_h[i + 1, 3] = cute.arch.fma_packed_f32x2(
                            src_a=(kv1, kv1), src_b=(d2, d3), src_c=(r_h[i + 1, 2], r_h[i + 1, 3])
                        )
                        u0, u1 = cute.arch.mul_packed_f32x2(
                            src_a=(r_h[i + 1, 0], r_h[i + 1, 1]), src_b=(qv1, qv1)
                        )
                        u2, u3 = cute.arch.mul_packed_f32x2(
                            src_a=(r_h[i + 1, 2], r_h[i + 1, 3]), src_b=(qv1, qv1)
                        )
                        u0, u1 = cute.arch.fma_packed_f32x2(
                            src_a=(r_h[i, 0], r_h[i, 1]), src_b=(qv0, qv0), src_c=(u0, u1)
                        )
                        u2, u3 = cute.arch.fma_packed_f32x2(
                            src_a=(r_h[i, 2], r_h[i, 3]), src_b=(qv0, qv0), src_c=(u2, u3)
                        )
                        if cutlass.const_expr(i < 8):
                            o0, o1 = cute.arch.add_packed_f32x2(src_a=(o0, o1), src_b=(u0, u1))
                            o2, o3 = cute.arch.add_packed_f32x2(src_a=(o2, o3), src_b=(u2, u3))
                        else:
                            o0hi, o1hi = cute.arch.add_packed_f32x2(src_a=(o0hi, o1hi), src_b=(u0, u1))
                            o2hi, o3hi = cute.arch.add_packed_f32x2(src_a=(o2hi, o3hi), src_b=(u2, u3))
                    o0, o1 = cute.arch.add_packed_f32x2(src_a=(o0, o1), src_b=(o0hi, o1hi))
                    o2, o3 = cute.arch.add_packed_f32x2(src_a=(o2, o3), src_b=(o2hi, o3hi))
                    for offset in [4, 2, 1]:
                        s0 = cute.arch.shuffle_sync_bfly(o0, offset=offset, mask=-1, mask_and_clamp=31)
                        s1 = cute.arch.shuffle_sync_bfly(o1, offset=offset, mask=-1, mask_and_clamp=31)
                        s2 = cute.arch.shuffle_sync_bfly(o2, offset=offset, mask=-1, mask_and_clamp=31)
                        s3 = cute.arch.shuffle_sync_bfly(o3, offset=offset, mask=-1, mask_and_clamp=31)
                        o0, o1 = cute.arch.add_packed_f32x2(src_a=(o0, o1), src_b=(s0, s1))
                        o2, o3 = cute.arch.add_packed_f32x2(src_a=(o2, o3), src_b=(s2, s3))
                    if lane_group == 0:
                        r_v4[0] = cutlass.BFloat16(o0)
                        r_v4[1] = cutlass.BFloat16(o1)
                        r_v4[2] = cutlass.BFloat16(o2)
                        r_v4[3] = cutlass.BFloat16(o3)
                        cute.autovec_copy(r_v4, sv_tile)

            if is_tail_cta:
                r_st_fp32 = cute.make_rmem_tensor(cute.make_layout((8,), stride=(1,)), cutlass.Float32)
                if cutlass.const_expr(paged_state_c):
                    ssm_st_p = ssm_t[row_idx, i_hv, None, None]
                    for row_i in cutlass.range_constexpr(_ILP_ROWS):
                        for part_st in cutlass.range_constexpr(2):
                            ht_sp = cute.local_tile(ssm_st_p, (1, 8), (vbase + row_i, lane_group + part_st * 8))
                            for idx_s in cutlass.range_constexpr(8):
                                r_st_fp32[idx_s] = r_h[part_st * 8 + idx_s, row_i]
                            cute.autovec_copy(r_st_fp32, ht_sp)
                else:
                    ssm_off64_st = (row_idx * cutlass.Int64(HV_c) + cutlass.Int64(i_hv)) * cutlass.Int64(_V * _K)
                    ssm_st_c = cute.make_tensor(
                        (ssm_t.iterator + ssm_off64_st).align(16),
                        cute.make_layout((_V, _K), stride=(_K, 1)),
                    )
                    for row_i in cutlass.range_constexpr(_ILP_ROWS):
                        for part_st in cutlass.range_constexpr(2):
                            ht_sc = cute.local_tile(ssm_st_c, (1, 8), (vbase + row_i, lane_group + part_st * 8))
                            for idx_s in cutlass.range_constexpr(8):
                                r_st_fp32[idx_s] = r_h[part_st * 8 + idx_s, row_i]
                            cute.autovec_copy(r_st_fp32, ht_sc)

        cute.arch.sync_threads()
        if seq_len > 0:
            for v_idx in cutlass.range_constexpr((total_v_vecs + threads_c - 1) // threads_c):
                lin = v_idx * threads_c + tidx
                if lin < total_v_vecs:
                    vt_it = lin // v_vecs_per_tok
                    vt_col = lin % v_vecs_per_tok
                    if vt_it < seq_len:
                        sv_src = cute.local_tile(s_v, (1, 8), (vt_it, vt_col))
                        cute.autovec_copy(sv_src, r_vb)
                        ot = cute.local_tile(
                            out_t, (1, 1, 1, 8), (0, bos + vt_it, i_hv, i_vtile * v_vecs_per_tok + vt_col)
                        )
                        cute.autovec_copy(r_vb, ot)

    @cute.jit
    def _single_seq_launch(
        q_t: cute.Tensor,
        k_t: cute.Tensor,
        v_t: cute.Tensor,
        a_t: cute.Tensor,
        b_t: cute.Tensor,
        A_log_t: cute.Tensor,
        dt_bias_t: cute.Tensor,
        h_t: cute.Tensor,
        final_t: cute.Tensor,
        ssm_t: cute.Tensor,
        entry_t: cute.Tensor,
        pos_t: cute.Tensor,
        row_t: cute.Tensor,
        pos_new_t: cute.Tensor,
        out_t: cute.Tensor,
        stream: cuda.CUstream,
    ):
        num_chunks_plus_tail = (q_t.shape[1] // max_steps) + 1
        num_v_tiles = _V // tile_v
        smem = 2 * max_steps * _SK_TOK_STRIDE * 4 + max_steps * 2 * 4 + max_steps * (tile_v + 8) * 2 + 512
        _single_seq_kernel(
            q_t, k_t, v_t, a_t, b_t, A_log_t, dt_bias_t,
            h_t, final_t, ssm_t, entry_t, pos_t, row_t, pos_new_t, out_t,
            has_closed, paged_state, max_steps, tile_v, groups, warps, threads, H, HV,
        ).launch(
            grid=(num_chunks_plus_tail * HV * num_v_tiles, 1, 1),
            block=(threads, 1, 1),
            smem=smem,
            stream=stream,
        )

    if "compiled" not in cache:
        stream = cuda.CUstream(torch.cuda.current_stream(q.device).cuda_stream)
        q_arg = from_dlpack(q, assumed_align=16).mark_compact_shape_dynamic(
            mode=1, stride_order=(0, 1, 2, 3), divisibility=1
        )
        k_arg = from_dlpack(k, assumed_align=16).mark_compact_shape_dynamic(
            mode=1, stride_order=(0, 1, 2, 3), divisibility=1
        )
        v_arg = from_dlpack(v, assumed_align=16).mark_compact_shape_dynamic(
            mode=1, stride_order=(0, 1, 2, 3), divisibility=1
        )
        a_arg = from_dlpack(a_rows, assumed_align=2).mark_compact_shape_dynamic(
            mode=0, stride_order=(0, 1), divisibility=1
        )
        b_arg = from_dlpack(b_rows, assumed_align=2).mark_compact_shape_dynamic(
            mode=0, stride_order=(0, 1), divisibility=1
        )
        out_arg = from_dlpack(output, assumed_align=16).mark_compact_shape_dynamic(
            mode=1, stride_order=(0, 1, 2, 3), divisibility=1
        )
        h_arg = from_dlpack(h_arg_t, assumed_align=16).mark_compact_shape_dynamic(
            mode=0, stride_order=(0, 1, 2, 3), divisibility=1
        )
        final_arg = from_dlpack(final_arg_t, assumed_align=16)
        if not paged_state:
            ssm_arg = from_dlpack(ssm_state, assumed_align=16).mark_compact_shape_dynamic(
                mode=0, stride_order=(0, 1, 2, 3), divisibility=1
            )
            entry_arg = from_dlpack(entry_state, assumed_align=16).mark_compact_shape_dynamic(
                mode=0, stride_order=(0, 1, 2, 3), divisibility=1
            )
        else:
            ssm_arg = cute.runtime.make_fake_tensor(
                cutlass.Float32,
                (cute.sym_int64(), HV, _V, _K),
                (cute.sym_int64(divisibility=4), _V * _K, _K, 1),
                assumed_align=16,
            )
            entry_arg = cute.runtime.make_fake_tensor(
                cutlass.Float32,
                (cute.sym_int64(), HV, _V, _K),
                (cute.sym_int64(divisibility=4), _V * _K, _K, 1),
                assumed_align=16,
            )
        pos_arg = from_dlpack(pos, assumed_align=8).mark_layout_dynamic(leading_dim=0)
        row_arg = from_dlpack(row_1d, assumed_align=8)
        pos_new_arg = from_dlpack(pos_new_1d, assumed_align=8)
        options = "--enable-tvm-ffi --generate-line-info"
        compiled = load_or_compile_cute_aot(
            key_parts=(
                "gdn_cute_prefill_single_seq_v1",
                has_closed,
                paged_state,
                max_steps,
                tile_v,
                threads,
                H,
                HV,
                str(A_log.dtype),
                str(dt_bias.dtype),
            ),
            source_files=(__file__,),
            compile_options=options,
            enable_tvm_ffi=True,
            build_fn=lambda: cute.compile(
                _single_seq_launch,
                q_arg,
                k_arg,
                v_arg,
                a_arg,
                b_arg,
                from_dlpack(A_log_view, assumed_align=16),
                from_dlpack(dt_bias_view, assumed_align=16),
                h_arg,
                final_arg,
                ssm_arg,
                entry_arg,
                pos_arg,
                row_arg,
                pos_new_arg,
                out_arg,
                stream,
                options=options,
            ),
        )
        cache["compiled"] = compiled
        _STATS["compiled"] += 1
        gc.collect()
    stream = cuda.CUstream(torch.cuda.current_stream(q.device).cuda_stream)
    cache["compiled"](
        q, k, v, a_rows, b_rows, A_log_view, dt_bias_view,
        h_arg_t, final_arg_t, ssm_state, entry_state, pos, row_1d, pos_new_1d, output, stream,
    )
    return output
