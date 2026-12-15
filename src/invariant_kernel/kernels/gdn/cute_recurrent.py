# Copyright (c) 2026 ByteDance Ltd. and/or its affiliates
# SPDX-License-Identifier: MIT

"""SM100 recurrent GDN dispatch with a shared prefill/decode arithmetic tree.

The kernel preserves the ordinary recurrent delta-rule DAG while adopting the
physical layout used by efficient decode kernels: 16-thread subgroups own
contiguous K vectors, four V rows are carried with ILP, state decay/update use
packed FP32x2 FMA, and the token loop is deliberately not fully unrolled.
Prefill and training forward dispatch to ``gdn_cute_prefill``: eight physical
lanes carry sixteen logical lanes and share permuted chunk-staged Q/K.
Decode uses 128 threads and a statically selected ``BV`` tile; its eight
subgroups repeat T=1 Q/K preparation in registers and execute no CTA barrier.
V rows never communicate, so these schedules preserve every row's
floating-point sequence.

This module owns only the visible recurrent ``f``.  CPR/WY boundary production,
BF16 boundary snapshots, convolution, cache ownership and backward remain in
their existing providers.
"""

from __future__ import annotations

import functools
import math
from typing import Any

import cutlass
import cutlass.cute as cute
import cuda.bindings.driver as cuda
import torch
from cutlass.cute.runtime import from_dlpack

from ..common.arch import is_sm100


_K = 128
_V = 128
_CHUNK = 64
_DECODE_THREADS = 128
_LANES_PER_GROUP = 16
_ELEMS_PER_LANE = 8
_ILP_ROWS = 4
_PREFILL_BV = 128
_DECODE_BV = 64

_STATS = {
    "prefill_served": 0,
    "decode_served": 0,
    "declined": 0,
    "compiled": 0,
}


def _decode_tile_v(n_tokens: int = 1, hv: int = 32) -> int:
    return 32 if n_tokens * hv <= 256 else _DECODE_BV


def _prefill_threads() -> int:
    return 256


def _prefill_tile_v() -> int:
    return _PREFILL_BV


def _prefill_layout() -> tuple[int, int]:
    """Return a legal static prefill layout without changing row arithmetic."""

    tile = _prefill_tile_v()
    threads = _prefill_threads()
    rows_per_round = (threads // _LANES_PER_GROUP) * _ILP_ROWS
    if tile % rows_per_round:
        raise ValueError(
            f"illegal CuTe prefill layout: BV={tile} must be divisible by "
            f"(threads/{_LANES_PER_GROUP})*{_ILP_ROWS}={rows_per_round}"
        )
    return tile, threads


def _eligible(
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
) -> bool:
    tensors = (q, k, v, a, b, A_log, dt_bias, ssm_state, state_indices)
    if any(t.device.type != "cuda" for t in tensors):
        return False
    if len({t.device for t in tensors}) != 1:
        return False
    if not is_sm100(q):
        return False
    if q.dtype != torch.bfloat16 or k.dtype != q.dtype or v.dtype != q.dtype:
        return False
    if a.dtype != torch.bfloat16 or b.dtype != torch.bfloat16:
        return False
    if A_log.dtype not in (torch.bfloat16, torch.float32):
        return False
    if dt_bias.dtype not in (torch.bfloat16, torch.float32):
        return False
    if ssm_state.dtype != torch.float32:
        return False
    if q.ndim != 4 or k.shape != q.shape or v.ndim != 4:
        return False
    B, T, H, K = q.shape
    # In the varlen P/F door ``T`` is the packed total, not one recurrent
    # segment.  The chunk-synced frontend constructs ``cu_seqlens`` whose
    # individual spans are <= C; only the non-varlen D door has T itself as
    # the segment extent.
    if K != _K or T <= 0 or (cu_seqlens is None and T > _CHUNK):
        return False
    if v.shape[:2] != (B, T) or v.shape[-1] != _V:
        return False
    HV = v.shape[2]
    if H <= 0 or HV <= 0 or HV % H:
        return False
    if ssm_state.ndim != 4 or tuple(ssm_state.shape[1:]) != (HV, _V, _K):
        return False
    if a.numel() != B * T * HV or b.shape != a.shape:
        return False
    if A_log.numel() != HV or dt_bias.numel() != HV:
        return False
    if state_indices.ndim not in (1, 2):
        return False
    if state_indices.dtype not in (torch.int32, torch.int64):
        return False
    if cu_seqlens is None:
        if state_indices.shape[0] != B:
            return False
    else:
        if (
            q.shape[0] != 1
            or cu_seqlens.device != q.device
            or cu_seqlens.dtype not in (torch.int32, torch.int64)
            or cu_seqlens.ndim != 1
            or cu_seqlens.numel() < 2
            or state_indices.shape[0] != cu_seqlens.numel() - 1
        ):
            return False
    # Mamba pages have a pitched outer dimension; each [HV,V,K] state remains
    # compact. Accept that native layout without copying or changing arithmetic.
    if any(not t.is_contiguous() for t in (q, k, v)):
        return False
    if (ssm_state.stride()[1:] != (_V * _K, _K, 1)
            or ssm_state.stride(0) < HV * _V * _K
            or ssm_state.stride(0) % 4
            or ssm_state.data_ptr() % 16):
        return False
    try:
        if not a.view(-1, HV).is_contiguous() or not b.view(-1, HV).is_contiguous():
            return False
    except RuntimeError:
        return False
    return True


@functools.cache
def _compiled_cache(
    *,
    is_varlen: bool,
    index_rank: int,
    max_steps: int,
    tile_v: int,
    threads: int,
    H: int,
    HV: int,
    a_log_dtype: torch.dtype,
    dt_bias_dtype: torch.dtype,
    paged_state: bool,
) -> dict[str, Any]:
    return {}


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
    *,
    output: torch.Tensor | None = None,
) -> torch.Tensor:
    # CuTe's DLPack adapter rejects leaf Parameters whose autograd flag is
    # still set even under an enclosing ``torch.no_grad`` inference forward.
    # These are read-only views of the same storage; the surrounding custom
    # autograd owner retains the original Parameters for training backward.
    A_log_view = A_log.detach()
    dt_bias_view = dt_bias.detach()
    is_varlen = cu_seqlens is not None
    H = q.shape[2]
    HV = v.shape[2]
    a_rows = a.view(-1, HV)
    b_rows = b.view(-1, HV)
    if output is None:
        output = torch.empty_like(v)
    if cu_seqlens is None:
        # Typed dummy; the compiled non-varlen branch never reads it.  Keep it
        # uninitialised: zeroing this dead argument emitted an extra GPU fill
        # kernel on every decode call and captured that node into CUDA Graphs.
        cu_arg = torch.empty(1, dtype=torch.int32, device=q.device)
        max_steps = q.shape[1]
        tile_v = _decode_tile_v(q.shape[0], HV)
        threads = _DECODE_THREADS
    else:
        cu_arg = cu_seqlens
        max_steps = _CHUNK
        tile_v, threads = _prefill_layout()
    decode_register = not is_varlen and max_steps == 1
    groups = threads // _LANES_PER_GROUP
    warps = threads // 32

    cache = _compiled_cache(
        is_varlen=is_varlen,
        index_rank=state_indices.ndim,
        max_steps=max_steps,
        tile_v=tile_v,
        threads=threads,
        H=H,
        HV=HV,
        a_log_dtype=A_log.dtype,
        dt_bias_dtype=dt_bias.dtype,
        paged_state=not ssm_state.is_contiguous(),
    )
    torch.cuda.set_device(q.device)
    compiled = cache.get("compiled")
    if compiled is not None:
        stream = cuda.CUstream(torch.cuda.current_stream(q.device).cuda_stream)
        compiled(
            q,
            k,
            v,
            a_rows,
            b_rows,
            A_log_view,
            dt_bias_view,
            ssm_state,
            state_indices,
            cu_arg,
            output,
            stream,
        )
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
        is_varlen_c: cutlass.Constexpr[bool],
        index_rank_c: cutlass.Constexpr[int],
        max_steps_c: cutlass.Constexpr[int],
        decode_register_c: cutlass.Constexpr[bool],
        tile_v_c: cutlass.Constexpr[int],
        groups_c: cutlass.Constexpr[int],
        warps_c: cutlass.Constexpr[int],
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

        if cutlass.const_expr(is_varlen_c):
            bos = cutlass.Int64(cu_t[i_n])
            eos = cutlass.Int64(cu_t[i_n + 1])
            seq_len = eos - bos
        else:
            bos = cutlass.Int64(i_n * max_steps_c)
            seq_len = cutlass.Int64(max_steps_c)

        if cutlass.const_expr(index_rank_c == 1):
            state_idx = cutlass.Int64(indices_t[i_n])
        else:
            state_idx = cutlass.Int64(indices_t[i_n, 0])
        # vLLM's padded decode lanes use row 0 as a null sink and discard the
        # corresponding output.  CuTe kernels cannot early-return from a
        # staged runtime branch, so those lanes execute against the dedicated
        # row-0 sink; live request rows are always strictly positive.
        if state_idx < 0:
            state_idx = cutlass.Int64(0)

        group = tidx // _LANES_PER_GROUP
        lane_group = tidx % _LANES_PER_GROUP
        k_start = lane_group * _ELEMS_PER_LANE

        smem = cutlass.utils.SmemAllocator()
        s_q = smem.allocate_tensor(
            cutlass.Float32,
            cute.make_layout((max_steps_c, _K + 8), stride=(_K + 8, 1)),
            byte_alignment=16,
        )
        s_k = smem.allocate_tensor(
            cutlass.Float32,
            cute.make_layout((max_steps_c, _K + 8), stride=(_K + 8, 1)),
            byte_alignment=16,
        )
        s_gb = smem.allocate_tensor(
            cutlass.Float32,
            cute.make_layout((max_steps_c, 2), stride=(2, 1)),
            byte_alignment=16,
        )

        r_qb = cute.make_rmem_tensor(
            cute.make_layout((_ELEMS_PER_LANE,), stride=(1,)), cutlass.BFloat16
        )
        r_kb = cute.make_rmem_tensor(
            cute.make_layout((_ELEMS_PER_LANE,), stride=(1,)), cutlass.BFloat16
        )
        r_q = cute.make_rmem_tensor(
            cute.make_layout((_ELEMS_PER_LANE,), stride=(1,)), cutlass.Float32
        )
        r_k = cute.make_rmem_tensor(
            cute.make_layout((_ELEMS_PER_LANE,), stride=(1,)), cutlass.Float32
        )
        r_ht = cute.make_rmem_tensor(
            cute.make_layout((_ELEMS_PER_LANE,), stride=(1,)), cutlass.Float32
        )
        r_h = cute.make_rmem_tensor(
            cute.make_layout((_ILP_ROWS, _ELEMS_PER_LANE), stride=(_ELEMS_PER_LANE, 1)),
            cutlass.Float32,
        )
        r_o = cute.make_rmem_tensor(
            cute.make_layout((_ILP_ROWS,), stride=(1,)), cutlass.BFloat16
        )
        r_decay = cutlass.Float32(0.0)
        r_beta = cutlass.Float32(0.0)

        r_al = cutlass.Float32(A_log_t[i_hv])
        r_db = cutlass.Float32(dt_bias_t[i_hv])
        member_pre = lane % _LANES_PER_GROUP
        k_pre = member_pre * _ELEMS_PER_LANE

        if cutlass.const_expr(decode_register_c):
            # T=1 decode has no cross-subgroup reuse worth a CTA barrier.  Each
            # 16-lane subgroup repeats the small Q/K/gate preparation and keeps
            # it in registers for its independently owned V rows.
            qt = cute.local_tile(
                q_t, (1, 1, 1, _ELEMS_PER_LANE), (i_n, 0, i_h, member_pre)
            )
            kt = cute.local_tile(
                k_t, (1, 1, 1, _ELEMS_PER_LANE), (i_n, 0, i_h, member_pre)
            )
            cute.autovec_copy(qt, r_qb)
            cute.autovec_copy(kt, r_kb)
            qsum = cutlass.Float32(0.0)
            ksum = cutlass.Float32(0.0)
            for i in cutlass.range_constexpr(_ELEMS_PER_LANE):
                r_q[i] = cutlass.Float32(r_qb[i])
                r_k[i] = cutlass.Float32(r_kb[i])
                qsum += r_q[i] * r_q[i]
                ksum += r_k[i] * r_k[i]
            for offset in [8, 4, 2, 1]:
                qsum += cute.arch.shuffle_sync_bfly(
                    qsum, offset=offset, mask=-1, mask_and_clamp=31
                )
                ksum += cute.arch.shuffle_sync_bfly(
                    ksum, offset=offset, mask=-1, mask_and_clamp=31
                )
            qscale = cute.rsqrt(qsum + 1.0e-6, fastmath=True) * (
                1.0 / math.sqrt(float(_K))
            )
            kscale = cute.rsqrt(ksum + 1.0e-6, fastmath=True)
            for i in cutlass.range_constexpr(_ELEMS_PER_LANE):
                r_q[i] = r_q[i] * qscale
                r_k[i] = r_k[i] * kscale

            av = cutlass.Float32(a_t[(bos, i_hv)]) + r_db
            exp_av = cute.exp(av, fastmath=True)
            softplus = cute.log(cutlass.Float32(1.0) + exp_av, fastmath=True)
            if av > 20.0:
                softplus = av
            r_decay = cute.exp(
                -cute.exp(r_al, fastmath=True) * softplus, fastmath=True
            )
            bv = cutlass.Float32(b_t[(bos, i_hv)])
            r_beta = cutlass.Float32(1.0) / (
                cutlass.Float32(1.0) + cute.exp(-bv, fastmath=True)
            )
        else:
            # Four warps prepare four tokens per pass.  Both half-warps execute
            # the same 16-lane subgroup reduction and make identical SMEM writes.
            num_passes: cutlass.Constexpr[int] = (
                max_steps_c + warps_c - 1
            ) // warps_c
            for pass_idx in cutlass.range_constexpr(num_passes):
                prep_it = pass_idx * warps_c + warp
                if prep_it < seq_len:
                    tok = bos + prep_it
                    if cutlass.const_expr(is_varlen_c):
                        qt = cute.local_tile(
                            q_t, (1, 1, 1, _ELEMS_PER_LANE), (0, tok, i_h, member_pre)
                        )
                        kt = cute.local_tile(
                            k_t, (1, 1, 1, _ELEMS_PER_LANE), (0, tok, i_h, member_pre)
                        )
                    else:
                        qt = cute.local_tile(
                            q_t, (1, 1, 1, _ELEMS_PER_LANE), (i_n, prep_it, i_h, member_pre)
                        )
                        kt = cute.local_tile(
                            k_t, (1, 1, 1, _ELEMS_PER_LANE), (i_n, prep_it, i_h, member_pre)
                        )
                    cute.autovec_copy(qt, r_qb)
                    cute.autovec_copy(kt, r_kb)
                    qsum = cutlass.Float32(0.0)
                    ksum = cutlass.Float32(0.0)
                    for i in cutlass.range_constexpr(_ELEMS_PER_LANE):
                        r_q[i] = cutlass.Float32(r_qb[i])
                        r_k[i] = cutlass.Float32(r_kb[i])
                        qsum += r_q[i] * r_q[i]
                        ksum += r_k[i] * r_k[i]
                    for offset in [8, 4, 2, 1]:
                        qsum += cute.arch.shuffle_sync_bfly(
                            qsum, offset=offset, mask=-1, mask_and_clamp=31
                        )
                        ksum += cute.arch.shuffle_sync_bfly(
                            ksum, offset=offset, mask=-1, mask_and_clamp=31
                        )
                    qscale = cute.rsqrt(qsum + 1.0e-6, fastmath=True) * (
                        1.0 / math.sqrt(float(_K))
                    )
                    kscale = cute.rsqrt(ksum + 1.0e-6, fastmath=True)
                    for i in cutlass.range_constexpr(_ELEMS_PER_LANE):
                        r_q[i] = r_q[i] * qscale
                        r_k[i] = r_k[i] * kscale
                        s_q[(prep_it, k_pre + i)] = r_q[i]
                        s_k[(prep_it, k_pre + i)] = r_k[i]

                    av = cutlass.Float32(a_t[(tok, i_hv)]) + r_db
                    exp_av = cute.exp(av, fastmath=True)
                    softplus = cute.log(cutlass.Float32(1.0) + exp_av, fastmath=True)
                    if av > 20.0:
                        softplus = av
                    decay = cute.exp(
                        -cute.exp(r_al, fastmath=True) * softplus, fastmath=True
                    )
                    bv = cutlass.Float32(b_t[(tok, i_hv)])
                    beta = cutlass.Float32(1.0) / (
                        cutlass.Float32(1.0) + cute.exp(-bv, fastmath=True)
                    )
                    if lane == 0:
                        s_gb[(prep_it, 0)] = decay
                        s_gb[(prep_it, 1)] = beta
            # Preparation rounds publish disjoint token rows and no consumer
            # reads SMEM until the complete chunk is ready.
            cute.arch.sync_threads()

        hslot = state_t[(state_idx, i_hv, None, None)]
        for row_iter in cutlass.range_constexpr(tile_v_c // (groups_c * _ILP_ROWS)):
            vbase = (
                i_vtile * tile_v_c
                + group * (tile_v_c // groups_c)
                + row_iter * _ILP_ROWS
            )
            for row in cutlass.range_constexpr(_ILP_ROWS):
                ht = cute.local_tile(
                    hslot, (1, _ELEMS_PER_LANE), (vbase + row, lane_group)
                )
                cute.autovec_copy(
                    ht,
                    r_ht,
                    l1c_evict_priority=cute.nvgpu.CacheEvictionPriority.EVICT_FIRST,
                )
                for i in cutlass.range_constexpr(_ELEMS_PER_LANE):
                    r_h[(row, i)] = r_ht[i]

            # One compact recurrent body.  Invalid tail iterations execute no
            # state/output arithmetic and therefore cannot perturb the state.
            for it in cutlass.range(max_steps_c, unroll=1, unroll_full=False):
                if it < seq_len:
                    if cutlass.const_expr(decode_register_c):
                        decay = r_decay
                        beta = r_beta
                    else:
                        decay = s_gb[(it, 0)]
                        beta = s_gb[(it, 1)]
                    p0 = cutlass.Float32(0.0)
                    p1 = cutlass.Float32(0.0)
                    p2 = cutlass.Float32(0.0)
                    p3 = cutlass.Float32(0.0)
                    for i in cutlass.range_constexpr(0, _ELEMS_PER_LANE, 2):
                        if cutlass.const_expr(decode_register_c):
                            kv0 = r_k[i]
                            kv1 = r_k[i + 1]
                        else:
                            kv0 = s_k[(it, k_start + i)]
                            kv1 = s_k[(it, k_start + i + 1)]
                        r_h[(0, i)], r_h[(0, i + 1)] = cute.arch.fma_packed_f32x2(
                            src_a=(r_h[(0, i)], r_h[(0, i + 1)]),
                            src_b=(decay, decay),
                            src_c=(cutlass.Float32(0.0), cutlass.Float32(0.0)),
                        )
                        r_h[(1, i)], r_h[(1, i + 1)] = cute.arch.fma_packed_f32x2(
                            src_a=(r_h[(1, i)], r_h[(1, i + 1)]),
                            src_b=(decay, decay),
                            src_c=(cutlass.Float32(0.0), cutlass.Float32(0.0)),
                        )
                        r_h[(2, i)], r_h[(2, i + 1)] = cute.arch.fma_packed_f32x2(
                            src_a=(r_h[(2, i)], r_h[(2, i + 1)]),
                            src_b=(decay, decay),
                            src_c=(cutlass.Float32(0.0), cutlass.Float32(0.0)),
                        )
                        r_h[(3, i)], r_h[(3, i + 1)] = cute.arch.fma_packed_f32x2(
                            src_a=(r_h[(3, i)], r_h[(3, i + 1)]),
                            src_b=(decay, decay),
                            src_c=(cutlass.Float32(0.0), cutlass.Float32(0.0)),
                        )
                        p0 += r_h[(0, i)] * kv0 + r_h[(0, i + 1)] * kv1
                        p1 += r_h[(1, i)] * kv0 + r_h[(1, i + 1)] * kv1
                        p2 += r_h[(2, i)] * kv0 + r_h[(2, i + 1)] * kv1
                        p3 += r_h[(3, i)] * kv0 + r_h[(3, i + 1)] * kv1
                    for offset in [8, 4, 2, 1]:
                        p0 += cute.arch.shuffle_sync_bfly(
                            p0, offset=offset, mask=-1, mask_and_clamp=31
                        )
                        p1 += cute.arch.shuffle_sync_bfly(
                            p1, offset=offset, mask=-1, mask_and_clamp=31
                        )
                        p2 += cute.arch.shuffle_sync_bfly(
                            p2, offset=offset, mask=-1, mask_and_clamp=31
                        )
                        p3 += cute.arch.shuffle_sync_bfly(
                            p3, offset=offset, mask=-1, mask_and_clamp=31
                        )

                    tok = bos + it
                    if cutlass.const_expr(is_varlen_c):
                        vv0 = cutlass.Float32(v_t[(0, tok, i_hv, vbase + 0)])
                        vv1 = cutlass.Float32(v_t[(0, tok, i_hv, vbase + 1)])
                        vv2 = cutlass.Float32(v_t[(0, tok, i_hv, vbase + 2)])
                        vv3 = cutlass.Float32(v_t[(0, tok, i_hv, vbase + 3)])
                    else:
                        vv0 = cutlass.Float32(v_t[(i_n, it, i_hv, vbase + 0)])
                        vv1 = cutlass.Float32(v_t[(i_n, it, i_hv, vbase + 1)])
                        vv2 = cutlass.Float32(v_t[(i_n, it, i_hv, vbase + 2)])
                        vv3 = cutlass.Float32(v_t[(i_n, it, i_hv, vbase + 3)])
                    d0 = (vv0 - p0) * beta
                    d1 = (vv1 - p1) * beta
                    d2 = (vv2 - p2) * beta
                    d3 = (vv3 - p3) * beta
                    o0 = cutlass.Float32(0.0)
                    o1 = cutlass.Float32(0.0)
                    o2 = cutlass.Float32(0.0)
                    o3 = cutlass.Float32(0.0)
                    for i in cutlass.range_constexpr(0, _ELEMS_PER_LANE, 2):
                        if cutlass.const_expr(decode_register_c):
                            kv0 = r_k[i]
                            kv1 = r_k[i + 1]
                            qv0 = r_q[i]
                            qv1 = r_q[i + 1]
                        else:
                            kv0 = s_k[(it, k_start + i)]
                            kv1 = s_k[(it, k_start + i + 1)]
                            qv0 = s_q[(it, k_start + i)]
                            qv1 = s_q[(it, k_start + i + 1)]
                        r_h[(0, i)], r_h[(0, i + 1)] = cute.arch.fma_packed_f32x2(
                            src_a=(kv0, kv1), src_b=(d0, d0),
                            src_c=(r_h[(0, i)], r_h[(0, i + 1)]),
                        )
                        r_h[(1, i)], r_h[(1, i + 1)] = cute.arch.fma_packed_f32x2(
                            src_a=(kv0, kv1), src_b=(d1, d1),
                            src_c=(r_h[(1, i)], r_h[(1, i + 1)]),
                        )
                        r_h[(2, i)], r_h[(2, i + 1)] = cute.arch.fma_packed_f32x2(
                            src_a=(kv0, kv1), src_b=(d2, d2),
                            src_c=(r_h[(2, i)], r_h[(2, i + 1)]),
                        )
                        r_h[(3, i)], r_h[(3, i + 1)] = cute.arch.fma_packed_f32x2(
                            src_a=(kv0, kv1), src_b=(d3, d3),
                            src_c=(r_h[(3, i)], r_h[(3, i + 1)]),
                        )
                        o0 += r_h[(0, i)] * qv0 + r_h[(0, i + 1)] * qv1
                        o1 += r_h[(1, i)] * qv0 + r_h[(1, i + 1)] * qv1
                        o2 += r_h[(2, i)] * qv0 + r_h[(2, i + 1)] * qv1
                        o3 += r_h[(3, i)] * qv0 + r_h[(3, i + 1)] * qv1
                    for offset in [8, 4, 2, 1]:
                        o0 += cute.arch.shuffle_sync_bfly(
                            o0, offset=offset, mask=-1, mask_and_clamp=31
                        )
                        o1 += cute.arch.shuffle_sync_bfly(
                            o1, offset=offset, mask=-1, mask_and_clamp=31
                        )
                        o2 += cute.arch.shuffle_sync_bfly(
                            o2, offset=offset, mask=-1, mask_and_clamp=31
                        )
                        o3 += cute.arch.shuffle_sync_bfly(
                            o3, offset=offset, mask=-1, mask_and_clamp=31
                        )
                    if lane_group == 0:
                        r_o[0] = cutlass.BFloat16(o0)
                        r_o[1] = cutlass.BFloat16(o1)
                        r_o[2] = cutlass.BFloat16(o2)
                        r_o[3] = cutlass.BFloat16(o3)
                        if cutlass.const_expr(is_varlen_c):
                            ot = cute.local_tile(
                                out_t, (1, 1, 1, _ILP_ROWS),
                                (0, tok, i_hv, vbase // _ILP_ROWS),
                            )
                        else:
                            ot = cute.local_tile(
                                out_t, (1, 1, 1, _ILP_ROWS),
                                (i_n, it, i_hv, vbase // _ILP_ROWS),
                            )
                        cute.autovec_copy(r_o, ot)

            # One final FP32 state store per sequence/head.  P and D therefore
            # share the same per-token register arithmetic; decode merely
            # reloads the exact FP32 bytes on the next invocation.
            for row in cutlass.range_constexpr(_ILP_ROWS):
                ht = cute.local_tile(
                    hslot, (1, _ELEMS_PER_LANE), (vbase + row, lane_group)
                )
                cute.autovec_copy(cute.slice_(r_h, (row, None)), ht)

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
        num_sequences = cu_t.shape[0] - 1 if is_varlen else q_t.shape[0]
        num_v_tiles = _V // tile_v
        smem = 2 * max_steps * (_K + 8) * 4 + max_steps * 2 * 4 + 256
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
            is_varlen,
            state_indices.ndim,
            max_steps,
            decode_register,
            tile_v,
            groups,
            warps,
            H,
            HV,
        ).launch(
            grid=(num_sequences * HV * num_v_tiles, 1, 1),
            block=(threads, 1, 1),
            smem=smem,
            stream=stream,
        )

    if "compiled" not in cache:
        from ..common.cute_aot_cache import load_or_compile_cute_aot

        stream = cuda.CUstream(torch.cuda.current_stream(q.device).cuda_stream)
        state_arg = from_dlpack(ssm_state, assumed_align=16)
        if ssm_state.is_contiguous():
            state_arg = state_arg.mark_compact_shape_dynamic(
                mode=0, stride_order=(0, 1, 2, 3), divisibility=1
            )
        else:
            state_arg = cute.runtime.make_fake_tensor(
                cutlass.Float32,
                (cute.sym_int64(), HV, _V, _K),
                (cute.sym_int64(divisibility=4), _V * _K, _K, 1),
                assumed_align=16,
            )
        options = "--enable-tvm-ffi --generate-line-info"
        compiled = load_or_compile_cute_aot(
            key_parts=(
                "gdn_cute_recurrent_v2",
                is_varlen,
                state_indices.ndim,
                max_steps,
                tile_v,
                threads,
                H,
                HV,
                str(A_log.dtype),
                str(dt_bias.dtype),
                str(state_indices.dtype),
                not ssm_state.is_contiguous(),
                output.is_contiguous(),
            ),
            source_files=(__file__,),
            compile_options=options,
            enable_tvm_ffi=True,
            build_fn=lambda: cute.compile(
                _launch,
                from_dlpack(q, assumed_align=16).mark_layout_dynamic(),
                from_dlpack(k, assumed_align=16).mark_layout_dynamic(),
                from_dlpack(v, assumed_align=16).mark_layout_dynamic(),
                from_dlpack(a_rows, assumed_align=2).mark_layout_dynamic(),
                from_dlpack(b_rows, assumed_align=2).mark_layout_dynamic(),
                from_dlpack(A_log_view, assumed_align=16),
                from_dlpack(dt_bias_view, assumed_align=16),
                state_arg,
                from_dlpack(state_indices, assumed_align=4).mark_layout_dynamic(),
                from_dlpack(cu_arg, assumed_align=4).mark_layout_dynamic(),
                from_dlpack(output, assumed_align=16).mark_layout_dynamic(),
                stream,
                options=options,
            ),
        )
        cache["compiled"] = compiled
        _STATS["compiled"] += 1
        import gc
        gc.collect()
    stream = cuda.CUstream(torch.cuda.current_stream(q.device).cuda_stream)
    cache["compiled"](
        q,
        k,
        v,
        a_rows,
        b_rows,
        A_log_view,
        dt_bias_view,
        ssm_state,
        state_indices,
        cu_arg,
        output,
        stream,
    )
    return output


def maybe_cute_recurrent(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    a: torch.Tensor,
    b: torch.Tensor,
    A_log: torch.Tensor,
    dt_bias: torch.Tensor,
    *,
    ssm_state: torch.Tensor,
    state_indices: torch.Tensor,
    cu_seqlens: torch.Tensor | None,
    output: torch.Tensor | None = None,
) -> torch.Tensor | None:
    """Return the SM100 candidate output, or ``None`` outside its envelope."""

    if output is not None:
        from .output import validate_decode_output

        if cu_seqlens is not None or q.shape[1] != 1:
            raise ValueError("GDN caller output is supported only for one-token decode")
        validate_decode_output(output, v.shape, v, q, k, a, b, A_log, dt_bias,
                               ssm_state, state_indices)
    if not _eligible(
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
    ):
        _STATS["declined"] += 1
        return None
    run = _compile_and_run
    if cu_seqlens is not None:
        from .cute_prefill import _compile_and_run as run

    kwargs = {} if output is None else {"output": output}
    out = run(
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
        **kwargs,
    )
    key = "prefill_served" if cu_seqlens is not None else "decode_served"
    _STATS[key] += 1
    return out
