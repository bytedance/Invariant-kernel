# Copyright (c) 2026 ByteDance Ltd. and/or its affiliates
# SPDX-License-Identifier: MIT

"""Fused SM100 CuTe single-token decode + CPR open-tail append.

Eliminates ``split_append``'s separate Triton kernel launch and its five intermediate
``q, k, v, ao, bo`` allocations:
1. Reads ``q, k, v`` directly as strided views of ``y [N, 2*H*128 + HV*128]`` and ``a, b``
   from ``[N, HV]``.
2. CTA ``i_nh_tile == 0`` per request performs the race-free CPR open-tail append
   (``k_buf, v_buf, g_buf, b_buf, pos`` and optional ``last_used``) with 128-bit vector copies.
3. All CTAs execute the exact 16-lane subgroup recurrent step (``BV=32`` when ``N*HV <= 256``,
   ``BV=64`` otherwise), preserving 0-ULP output, FP32 state, and CPR buffer parity with
   ``split_append + gdn_cute_recurrent``.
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

from ..common.cute_aot_cache import load_or_compile_cute_aot
from ..common.arch import is_sm100

_K = 128
_V = 128
_THREADS = 128
_LANES_PER_GROUP = 16
_ELEMS_PER_LANE = 8
_ILP_ROWS = 4


def _select_decode_bv(n_reqs: int, hv: int) -> int:
    return 32 if n_reqs * hv <= 256 else 64


def _use_dedicated_append_cta(n_reqs: int, hv: int) -> bool:
    return n_reqs * hv <= 256


@functools.cache
def _compiled_cache(
    *,
    tile_v: int,
    threads: int,
    H: int,
    HV: int,
    chunk_size: int,
    has_lu: bool,
    a_log_dtype: torch.dtype,
    dt_bias_dtype: torch.dtype,
    paged_state: bool,
    dedicated_append: bool,
    out_contig: bool,
) -> dict[str, Any]:
    return {}


def maybe_cute_decode_fused(
    y: torch.Tensor,
    a: torch.Tensor,
    b: torch.Tensor,
    A_log: torch.Tensor,
    dt_bias: torch.Tensor,
    *,
    ssm_state: torch.Tensor,
    state_indices: torch.Tensor,
    rows: torch.Tensor,
    pos: torch.Tensor,
    k_buf: torch.Tensor,
    v_buf: torch.Tensor,
    g_buf: torch.Tensor,
    b_buf: torch.Tensor,
    last_used: torch.Tensor | None = None,
    clock: torch.Tensor | None = None,
    output: torch.Tensor | None = None,
) -> torch.Tensor | None:
    """Run fused 1-launch SM100 decode + CPR tail append, or return ``None`` if ineligible."""
    if not y.is_cuda or not is_sm100(y):
        return None
    if y.ndim != 2 or a.ndim != 2 or b.shape != a.shape:
        return None
    N, D = y.shape
    if N <= 0:
        return None
    H = k_buf.shape[2]
    HV = v_buf.shape[2]
    chunk_size = k_buf.shape[1]
    if (
        D != 2 * H * _K + HV * _V
        or a.shape != (N, HV)
        or H <= 0
        or HV <= 0
        or HV % H != 0
        or HV > _THREADS
        or chunk_size <= 0
    ):
        return None
    if any(
        t.dtype != torch.bfloat16
        for t in (y, a, b, k_buf, v_buf, g_buf, b_buf)
    ):
        return None
    if A_log.dtype not in (torch.bfloat16, torch.float32) or dt_bias.dtype not in (
        torch.bfloat16,
        torch.float32,
    ):
        return None
    if ssm_state.dtype != torch.float32 or ssm_state.ndim != 4 or tuple(ssm_state.shape[1:]) != (HV, _V, _K):
        return None
    if state_indices.ndim != 1 or state_indices.shape[0] != N or state_indices.dtype not in (torch.int32, torch.int64):
        return None
    if rows.ndim != 1 or rows.shape[0] != N or rows.dtype != torch.int64:
        return None
    if pos.ndim != 1 or pos.dtype != torch.int64 or not pos.is_contiguous():
        return None
    if any(not t.is_contiguous() for t in (k_buf, v_buf, g_buf, b_buf, state_indices, rows)):
        return None
    if y.stride(1) != 1 or a.stride(1) != 1 or b.stride(1) != 1:
        return None
    if y.data_ptr() % 16 != 0 or (y.stride(0) * 2) % 16 != 0:
        return None
    if (
        ssm_state.stride()[1:] != (_V * _K, _K, 1)
        or ssm_state.stride(0) < HV * _V * _K
        or ssm_state.stride(0) % 4 != 0
        or ssm_state.data_ptr() % 16 != 0
    ):
        return None

    has_lu = last_used is not None
    if has_lu != (clock is not None):
        return None
    if has_lu and (
        last_used.dtype != torch.int64
        or not last_used.is_contiguous()
        or clock.dtype != torch.int64
        or clock.numel() != 1
    ):
        return None

    if output is not None:
        if (
            output.shape != (N, HV, _V)
            or output.dtype != torch.bfloat16
            or output.stride(-1) != 1
            or output.stride(-2) != _V
            or output.data_ptr() % 16 != 0
            or (output.stride(0) * 2) % 16 != 0
        ):
            return None
        out_3d = output
    else:
        out_3d = torch.empty((N, HV, _V), dtype=torch.bfloat16, device=y.device)

    kd = H * _K
    qv = y[:, :kd].view(N, 1, H, _K)
    kv = y[:, kd : 2 * kd].view(N, 1, H, _K)
    vv = y[:, 2 * kd :].view(N, 1, HV, _V)
    out_4d = out_3d.unsqueeze(1)
    A_log_view = A_log.detach()
    dt_bias_view = dt_bias.detach()
    lu_arg = last_used if has_lu else pos
    clock_arg = clock.view(1) if has_lu else pos[:1]

    tile_v = _select_decode_bv(N, HV)
    dedicated_append = _use_dedicated_append_cta(N, HV)
    threads = _THREADS
    groups = threads // _LANES_PER_GROUP
    num_v_tiles = _V // tile_v
    rec_ctas_per_req = HV * num_v_tiles
    ctas_per_req = rec_ctas_per_req + (1 if dedicated_append else 0)
    kd_vecs = kd // 8
    vd_vecs = (HV * _V) // 8
    paged_state = not ssm_state.is_contiguous()
    out_contig = out_4d.is_contiguous()

    cache = _compiled_cache(
        tile_v=tile_v,
        threads=threads,
        H=H,
        HV=HV,
        chunk_size=chunk_size,
        has_lu=has_lu,
        a_log_dtype=A_log.dtype,
        dt_bias_dtype=dt_bias.dtype,
        paged_state=paged_state,
        dedicated_append=dedicated_append,
        out_contig=out_contig,
    )
    torch.cuda.set_device(y.device)
    compiled = cache.get("compiled")
    if compiled is not None:
        stream = cuda.CUstream(torch.cuda.current_stream(y.device).cuda_stream)
        compiled(
            qv, kv, vv, a, b, A_log_view, dt_bias_view, ssm_state, state_indices,
            rows, pos, k_buf, v_buf, g_buf, b_buf, lu_arg, clock_arg, out_4d, stream,
        )
        return out_3d

    @cute.kernel
    def _decode_fused_kernel(
        q_t: cute.Tensor,
        k_t: cute.Tensor,
        v_t: cute.Tensor,
        a_t: cute.Tensor,
        b_t: cute.Tensor,
        A_log_t: cute.Tensor,
        dt_bias_t: cute.Tensor,
        state_t: cute.Tensor,
        indices_t: cute.Tensor,
        rows_t: cute.Tensor,
        pos_t: cute.Tensor,
        kbuf_t: cute.Tensor,
        vbuf_t: cute.Tensor,
        abuf_t: cute.Tensor,
        bbuf_t: cute.Tensor,
        lu_t: cute.Tensor,
        clock_t: cute.Tensor,
        out_t: cute.Tensor,
        tile_v_c: cutlass.Constexpr[int],
        groups_c: cutlass.Constexpr[int],
        threads_c: cutlass.Constexpr[int],
        num_v_tiles_c: cutlass.Constexpr[int],
        rec_ctas_c: cutlass.Constexpr[int],
        ctas_per_req_c: cutlass.Constexpr[int],
        dedicated_append_c: cutlass.Constexpr[bool],
        H_c: cutlass.Constexpr[int],
        HV_c: cutlass.Constexpr[int],
        chunk_c: cutlass.Constexpr[int],
        kd_vecs_c: cutlass.Constexpr[int],
        vd_vecs_c: cutlass.Constexpr[int],
        has_lu_c: cutlass.Constexpr[bool],
    ):
        tidx, _, _ = cute.arch.thread_idx()
        lane = tidx % 32
        job, _, _ = cute.arch.block_idx()
        i_n = job // ctas_per_req_c
        i_nh_tile = job % ctas_per_req_c

        if cutlass.const_expr(dedicated_append_c):
            do_append = i_nh_tile == rec_ctas_c
        else:
            do_append = i_nh_tile == 0

        if do_append:
            row = cutlass.Int64(rows_t[i_n])
            if row > 0:
                p = cutlass.Int64(pos_t[row])
                col = p % chunk_c
                r_cp = cute.make_rmem_tensor(cute.make_layout((8,), stride=(1,)), cutlass.BFloat16)
                for idx in cutlass.range_constexpr((kd_vecs_c + threads_c - 1) // threads_c):
                    vec_i = idx * threads_c + tidx
                    if vec_i < kd_vecs_c:
                        kh = vec_i // (_K // 8)
                        kc = vec_i % (_K // 8)
                        src_k = cute.local_tile(k_t, (1, 1, 1, 8), (i_n, 0, kh, kc))
                        dst_k = cute.local_tile(kbuf_t, (1, 1, 1, 8), (row, col, kh, kc))
                        cute.autovec_copy(src_k, r_cp)
                        cute.autovec_copy(r_cp, dst_k)
                for idx in cutlass.range_constexpr((vd_vecs_c + threads_c - 1) // threads_c):
                    vec_i = idx * threads_c + tidx
                    if vec_i < vd_vecs_c:
                        vh = vec_i // (_V // 8)
                        vc = vec_i % (_V // 8)
                        src_v = cute.local_tile(v_t, (1, 1, 1, 8), (i_n, 0, vh, vc))
                        dst_v = cute.local_tile(vbuf_t, (1, 1, 1, 8), (row, col, vh, vc))
                        cute.autovec_copy(src_v, r_cp)
                        cute.autovec_copy(r_cp, dst_v)
                if tidx < HV_c:
                    abuf_t[row, col, tidx] = a_t[i_n, tidx]
                    bbuf_t[row, col, tidx] = b_t[i_n, tidx]
                if tidx == 0:
                    pos_t[row] = p + 1
                    if cutlass.const_expr(has_lu_c):
                        lu_t[row] = clock_t[0]

        if i_nh_tile < rec_ctas_c:
            i_hv = i_nh_tile // num_v_tiles_c
            i_vtile = i_nh_tile % num_v_tiles_c
            i_h = i_hv // (HV_c // H_c)

            state_idx = cutlass.Int64(indices_t[i_n])
            if state_idx < 0:
                state_idx = cutlass.Int64(0)

            group = tidx // _LANES_PER_GROUP
            lane_group = tidx % _LANES_PER_GROUP
            member_pre = lane % _LANES_PER_GROUP

            r_qb = cute.make_rmem_tensor(cute.make_layout((_ELEMS_PER_LANE,), stride=(1,)), cutlass.BFloat16)
            r_kb = cute.make_rmem_tensor(cute.make_layout((_ELEMS_PER_LANE,), stride=(1,)), cutlass.BFloat16)
            r_q = cute.make_rmem_tensor(cute.make_layout((_ELEMS_PER_LANE,), stride=(1,)), cutlass.Float32)
            r_k = cute.make_rmem_tensor(cute.make_layout((_ELEMS_PER_LANE,), stride=(1,)), cutlass.Float32)
            r_ht = cute.make_rmem_tensor(cute.make_layout((_ELEMS_PER_LANE,), stride=(1,)), cutlass.Float32)
            r_h = cute.make_rmem_tensor(
                cute.make_layout((_ELEMS_PER_LANE, _ILP_ROWS), stride=(_ILP_ROWS, 1)),
                cutlass.Float32,
            )
            r_v4 = cute.make_rmem_tensor(cute.make_layout((_ILP_ROWS,), stride=(1,)), cutlass.BFloat16)
            r_o = cute.make_rmem_tensor(cute.make_layout((_ILP_ROWS,), stride=(1,)), cutlass.BFloat16)

            r_al = cutlass.Float32(A_log_t[i_hv])
            r_db = cutlass.Float32(dt_bias_t[i_hv])

            qt = cute.local_tile(q_t, (1, 1, 1, _ELEMS_PER_LANE), (i_n, 0, i_h, member_pre))
            kt = cute.local_tile(k_t, (1, 1, 1, _ELEMS_PER_LANE), (i_n, 0, i_h, member_pre))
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
                qsum += cute.arch.shuffle_sync_bfly(qsum, offset=offset, mask=-1, mask_and_clamp=31)
                ksum += cute.arch.shuffle_sync_bfly(ksum, offset=offset, mask=-1, mask_and_clamp=31)
            qscale = cute.rsqrt(qsum + 1.0e-6, fastmath=True) * (1.0 / math.sqrt(float(_K)))
            kscale = cute.rsqrt(ksum + 1.0e-6, fastmath=True)
            for i in cutlass.range_constexpr(_ELEMS_PER_LANE):
                r_q[i] = r_q[i] * qscale
                r_k[i] = r_k[i] * kscale

            av = cutlass.Float32(a_t[i_n, i_hv]) + r_db
            exp_av = cute.exp(av, fastmath=True)
            softplus = cute.log(cutlass.Float32(1.0) + exp_av, fastmath=True)
            if av > 20.0:
                softplus = av
            decay = cute.exp(-cute.exp(r_al, fastmath=True) * softplus, fastmath=True)
            bv = cutlass.Float32(b_t[i_n, i_hv])
            beta = cutlass.Float32(1.0) / (cutlass.Float32(1.0) + cute.exp(-bv, fastmath=True))

            hslot = state_t[state_idx, i_hv, None, None]
            for row_iter in cutlass.range_constexpr(tile_v_c // (groups_c * _ILP_ROWS)):
                vbase = i_vtile * tile_v_c + group * (tile_v_c // groups_c) + row_iter * _ILP_ROWS
                for row in cutlass.range_constexpr(_ILP_ROWS):
                    ht = cute.local_tile(hslot, (1, _ELEMS_PER_LANE), (vbase + row, lane_group))
                    cute.autovec_copy(ht, r_ht, l1c_evict_priority=cute.nvgpu.CacheEvictionPriority.EVICT_FIRST)
                    for i in cutlass.range_constexpr(_ELEMS_PER_LANE):
                        r_h[i, row] = r_ht[i]

                p0 = cutlass.Float32(0.0)
                p1 = cutlass.Float32(0.0)
                p2 = cutlass.Float32(0.0)
                p3 = cutlass.Float32(0.0)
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
                    p0, p1 = cute.arch.add_packed_f32x2(src_a=(p0, p1), src_b=(t0, t1))
                    p2, p3 = cute.arch.add_packed_f32x2(src_a=(p2, p3), src_b=(t2, t3))
                for offset in [8, 4, 2, 1]:
                    s0 = cute.arch.shuffle_sync_bfly(p0, offset=offset, mask=-1, mask_and_clamp=31)
                    s1 = cute.arch.shuffle_sync_bfly(p1, offset=offset, mask=-1, mask_and_clamp=31)
                    s2 = cute.arch.shuffle_sync_bfly(p2, offset=offset, mask=-1, mask_and_clamp=31)
                    s3 = cute.arch.shuffle_sync_bfly(p3, offset=offset, mask=-1, mask_and_clamp=31)
                    p0, p1 = cute.arch.add_packed_f32x2(src_a=(p0, p1), src_b=(s0, s1))
                    p2, p3 = cute.arch.add_packed_f32x2(src_a=(p2, p3), src_b=(s2, s3))

                cute.autovec_copy(cute.local_tile(v_t, (1, 1, 1, _ILP_ROWS), (i_n, 0, i_hv, vbase // _ILP_ROWS)), r_v4)
                d0, d1 = cute.arch.sub_packed_f32x2(
                    src_a=(cutlass.Float32(r_v4[0]), cutlass.Float32(r_v4[1])), src_b=(p0, p1)
                )
                d2, d3 = cute.arch.sub_packed_f32x2(
                    src_a=(cutlass.Float32(r_v4[2]), cutlass.Float32(r_v4[3])), src_b=(p2, p3)
                )
                d0, d1 = cute.arch.mul_packed_f32x2(src_a=(d0, d1), src_b=(beta, beta))
                d2, d3 = cute.arch.mul_packed_f32x2(src_a=(d2, d3), src_b=(beta, beta))

                o0 = cutlass.Float32(0.0)
                o1 = cutlass.Float32(0.0)
                o2 = cutlass.Float32(0.0)
                o3 = cutlass.Float32(0.0)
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
                    o0, o1 = cute.arch.add_packed_f32x2(src_a=(o0, o1), src_b=(u0, u1))
                    o2, o3 = cute.arch.add_packed_f32x2(src_a=(o2, o3), src_b=(u2, u3))
                for offset in [8, 4, 2, 1]:
                    s0 = cute.arch.shuffle_sync_bfly(o0, offset=offset, mask=-1, mask_and_clamp=31)
                    s1 = cute.arch.shuffle_sync_bfly(o1, offset=offset, mask=-1, mask_and_clamp=31)
                    s2 = cute.arch.shuffle_sync_bfly(o2, offset=offset, mask=-1, mask_and_clamp=31)
                    s3 = cute.arch.shuffle_sync_bfly(o3, offset=offset, mask=-1, mask_and_clamp=31)
                    o0, o1 = cute.arch.add_packed_f32x2(src_a=(o0, o1), src_b=(s0, s1))
                    o2, o3 = cute.arch.add_packed_f32x2(src_a=(o2, o3), src_b=(s2, s3))
                if lane_group == 0:
                    r_o[0] = cutlass.BFloat16(o0)
                    r_o[1] = cutlass.BFloat16(o1)
                    r_o[2] = cutlass.BFloat16(o2)
                    r_o[3] = cutlass.BFloat16(o3)
                    ot = cute.local_tile(out_t, (1, 1, 1, _ILP_ROWS), (i_n, 0, i_hv, vbase // _ILP_ROWS))
                    cute.autovec_copy(r_o, ot)

                for row in cutlass.range_constexpr(_ILP_ROWS):
                    for i in cutlass.range_constexpr(_ELEMS_PER_LANE):
                        r_ht[i] = r_h[i, row]
                    ht = cute.local_tile(hslot, (1, _ELEMS_PER_LANE), (vbase + row, lane_group))
                    cute.autovec_copy(r_ht, ht)

    @cute.jit
    def _launch_decode(
        q_t: cute.Tensor,
        k_t: cute.Tensor,
        v_t: cute.Tensor,
        a_t: cute.Tensor,
        b_t: cute.Tensor,
        A_log_t: cute.Tensor,
        dt_bias_t: cute.Tensor,
        state_t: cute.Tensor,
        indices_t: cute.Tensor,
        rows_t: cute.Tensor,
        pos_t: cute.Tensor,
        kbuf_t: cute.Tensor,
        vbuf_t: cute.Tensor,
        abuf_t: cute.Tensor,
        bbuf_t: cute.Tensor,
        lu_t: cute.Tensor,
        clock_t: cute.Tensor,
        out_t: cute.Tensor,
        stream: cuda.CUstream,
    ):
        num_sequences = q_t.shape[0]
        _decode_fused_kernel(
            q_t, k_t, v_t, a_t, b_t, A_log_t, dt_bias_t, state_t, indices_t,
            rows_t, pos_t, kbuf_t, vbuf_t, abuf_t, bbuf_t, lu_t, clock_t, out_t,
            tile_v, groups, threads, num_v_tiles, rec_ctas_per_req, ctas_per_req, dedicated_append,
            H, HV, chunk_size, kd_vecs, vd_vecs, has_lu,
        ).launch(grid=(num_sequences * ctas_per_req, 1, 1), block=(threads, 1, 1), smem=0, stream=stream)

    if "compiled" not in cache:
        stream = cuda.CUstream(torch.cuda.current_stream(y.device).cuda_stream)
        if not paged_state:
            state_arg = from_dlpack(ssm_state, assumed_align=16).mark_compact_shape_dynamic(
                mode=0, stride_order=(0, 1, 2, 3), divisibility=1
            )
        else:
            state_arg = cute.runtime.make_fake_tensor(
                cutlass.Float32,
                (cute.sym_int64(), HV, _V, _K),
                (cute.sym_int64(divisibility=4), _V * _K, _K, 1),
                assumed_align=16,
            )
        out_arg = (
            from_dlpack(out_4d, assumed_align=16).mark_compact_shape_dynamic(
                mode=0, stride_order=(0, 1, 2, 3), divisibility=1
            )
            if out_contig
            else from_dlpack(out_4d, assumed_align=16).mark_layout_dynamic(leading_dim=3)
        )
        options = "--enable-tvm-ffi --generate-line-info"
        compiled = load_or_compile_cute_aot(
            key_parts=(
                "gdn_cute_decode_fused_v2",
                tile_v,
                threads,
                dedicated_append,
                H,
                HV,
                chunk_size,
                has_lu,
                str(A_log.dtype),
                str(dt_bias.dtype),
                str(state_indices.dtype),
                paged_state,
                out_contig,
            ),
            source_files=(__file__,),
            compile_options=options,
            enable_tvm_ffi=True,
            build_fn=lambda: cute.compile(
                _launch_decode,
                from_dlpack(qv, assumed_align=16).mark_layout_dynamic(leading_dim=3),
                from_dlpack(kv, assumed_align=16).mark_layout_dynamic(leading_dim=3),
                from_dlpack(vv, assumed_align=16).mark_layout_dynamic(leading_dim=3),
                from_dlpack(a, assumed_align=2).mark_layout_dynamic(leading_dim=1),
                from_dlpack(b, assumed_align=2).mark_layout_dynamic(leading_dim=1),
                from_dlpack(A_log_view, assumed_align=16),
                from_dlpack(dt_bias_view, assumed_align=16),
                state_arg,
                from_dlpack(state_indices, assumed_align=4).mark_layout_dynamic(leading_dim=0),
                from_dlpack(rows, assumed_align=8).mark_layout_dynamic(leading_dim=0),
                from_dlpack(pos, assumed_align=8).mark_layout_dynamic(leading_dim=0),
                from_dlpack(k_buf, assumed_align=16).mark_compact_shape_dynamic(mode=0, stride_order=(0, 1, 2, 3), divisibility=1),
                from_dlpack(v_buf, assumed_align=16).mark_compact_shape_dynamic(mode=0, stride_order=(0, 1, 2, 3), divisibility=1),
                from_dlpack(g_buf, assumed_align=2).mark_compact_shape_dynamic(mode=0, stride_order=(0, 1, 2), divisibility=1),
                from_dlpack(b_buf, assumed_align=2).mark_compact_shape_dynamic(mode=0, stride_order=(0, 1, 2), divisibility=1),
                from_dlpack(lu_arg, assumed_align=8).mark_layout_dynamic(leading_dim=0),
                from_dlpack(clock_arg, assumed_align=8).mark_layout_dynamic(leading_dim=0),
                out_arg,
                stream,
                options=options,
            ),
        )
        cache["compiled"] = compiled
        import gc

        gc.collect()
    stream = cuda.CUstream(torch.cuda.current_stream(y.device).cuda_stream)
    cache["compiled"](
        qv, kv, vv, a, b, A_log_view, dt_bias_view, ssm_state, state_indices,
        rows, pos, k_buf, v_buf, g_buf, b_buf, lu_arg, clock_arg, out_4d, stream,
    )
    return out_3d
