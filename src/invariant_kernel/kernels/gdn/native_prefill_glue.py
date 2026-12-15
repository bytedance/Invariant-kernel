# Copyright (c) 2026 ByteDance Ltd. and/or its affiliates
# SPDX-License-Identifier: MIT

"""Fused data movement for the native-page Qwen3.5 / Qwen3.8 GDN prefill.

Each kernel replaces a group of ATen gathers/copies/casts in ``NativePagedGDN._prefill_planned``.
They move bytes and perform only exact widenings (bf16 -> fp32) or the single fp32 -> bf16
round-to-nearest-even cast the reference performs, so every output is bit-identical to the ATen
composition. Callers fall back to ATen when a layout precondition does not hold.
"""

from __future__ import annotations

import torch
import triton
import triton.language as tl

from ..common.arch import is_sm100
from .matched_prep_gate import l2_norm_2pass, l2_norm_d128_1pass


@triton.jit
def _pack_kernel(src_ptr, k_ptr, v_ptr, a_ptr, b_ptr, kb_ptr, vb_ptr, gb_ptr, bb_ptr,
                 ko_ptr, vo_ptr, ao_ptr, bo_ptr,
                 KD: tl.constexpr, VD: tl.constexpr, HV: tl.constexpr, BLOCK: tl.constexpr):
    """Row t of the packed boundary-pass input: src >= 0 is a new token, else tail -(src+1)."""
    t = tl.program_id(0).to(tl.int64)
    s = tl.load(src_ptr + t)
    if s < 0:
        r = -s - 1
        ks, vs, as_, bs = kb_ptr, vb_ptr, gb_ptr, bb_ptr
    else:
        r = s
        ks, vs, as_, bs = k_ptr, v_ptr, a_ptr, b_ptr
    offs = tl.arange(0, BLOCK)
    for c in tl.static_range(0, KD, BLOCK):
        m = offs + c < KD
        tl.store(ko_ptr + t * KD + c + offs, tl.load(ks + r * KD + c + offs, mask=m), mask=m)
    for c in tl.static_range(0, VD, BLOCK):
        m = offs + c < VD
        tl.store(vo_ptr + t * VD + c + offs, tl.load(vs + r * VD + c + offs, mask=m), mask=m)
    hoffs = tl.arange(0, HV)
    tl.store(ao_ptr + t * HV + hoffs, tl.load(as_ + r * HV + hoffs))
    tl.store(bo_ptr + t * HV + hoffs, tl.load(bs + r * HV + hoffs))


@triton.jit
def _tail_kernel(dst_ptr, src_ptr, k_ptr, v_ptr, a_ptr, b_ptr, kb_ptr, vb_ptr, gb_ptr, bb_ptr,
                 KD: tl.constexpr, VD: tl.constexpr, HV: tl.constexpr, BLOCK: tl.constexpr):
    """tails[dst[t]] = new[src[t]] for k, v, a (into g_buf) and b, as flat buffer rows."""
    t = tl.program_id(0)
    d = tl.load(dst_ptr + t).to(tl.int64)
    s = tl.load(src_ptr + t).to(tl.int64)
    offs = tl.arange(0, BLOCK)
    for c in tl.static_range(0, KD, BLOCK):
        m = offs + c < KD
        tl.store(kb_ptr + d * KD + c + offs, tl.load(k_ptr + s * KD + c + offs, mask=m), mask=m)
    for c in tl.static_range(0, VD, BLOCK):
        m = offs + c < VD
        tl.store(vb_ptr + d * VD + c + offs, tl.load(v_ptr + s * VD + c + offs, mask=m), mask=m)
    hoffs = tl.arange(0, HV)
    tl.store(gb_ptr + d * HV + hoffs, tl.load(a_ptr + s * HV + hoffs))
    tl.store(bb_ptr + d * HV + hoffs, tl.load(b_ptr + s * HV + hoffs))


@triton.jit
def _pool_kernel(pool_ptr, ssm_ptr, rows_ptr, h_ptr, fin_ptr, ssm_stride, N, NS,
                 S: tl.constexpr, BLOCK: tl.constexpr):
    """pool = cat([0], ssm[rows], fp32(h), fp32(bf16(final))) without intermediates."""
    i = tl.program_id(0)
    blk = tl.program_id(1)
    offs = blk * BLOCK + tl.arange(0, BLOCK)
    dst = pool_ptr + i.to(tl.int64) * S + offs
    if i == 0:
        tl.store(dst, tl.zeros([BLOCK], dtype=tl.float32))
    elif i <= N:
        row = tl.load(rows_ptr + i - 1).to(tl.int64)
        tl.store(dst, tl.load(ssm_ptr + row * ssm_stride + offs))
    elif i <= N + NS:
        j = (i - 1 - N).to(tl.int64)
        tl.store(dst, tl.load(h_ptr + j * S + offs).to(tl.float32))
    else:
        j = (i - 1 - N - NS).to(tl.int64)
        tl.store(dst, tl.load(fin_ptr + j * S + offs).to(tl.bfloat16).to(tl.float32))


@triton.jit
def _handoff_kernel(ssm_ptr, entry_ptr, pool_ptr, fin_ptr, state_rows_ptr, seg_last_ptr, pass_of_ptr,
                    bnd_ptr, pos_ptr, rows_ptr, pos_new_ptr, ssm_stride, entry_stride,
                    WRITE_POS: tl.constexpr, S: tl.constexpr, BLOCK: tl.constexpr):
    """Per sequence: running page <- exit (bf16-rounded final on a boundary); entry <- final;
    optionally the open-tail position pos[row] <- new position."""
    i = tl.program_id(0)
    blk = tl.program_id(1)
    offs = blk * BLOCK + tl.arange(0, BLOCK)
    if WRITE_POS:
        if blk == 0:
            tl.store(pos_ptr + tl.load(rows_ptr + i), tl.load(pos_new_ptr + i))
    page = tl.load(state_rows_ptr + i).to(tl.int64)
    j = tl.load(pass_of_ptr + i).to(tl.int64)  # pass index or -1
    bnd = tl.load(bnd_ptr + i)
    if j >= 0:
        fin = tl.load(fin_ptr + j * S + offs)
        tl.store(entry_ptr + page * entry_stride + offs, fin)
    if bnd != 0:
        fin = tl.load(fin_ptr + j * S + offs)
        x = fin.to(tl.bfloat16).to(tl.float32)
    else:
        src = tl.load(seg_last_ptr + i).to(tl.int64)
        x = tl.load(pool_ptr + src * S + offs)
    tl.store(ssm_ptr + page * ssm_stride + offs, x)


@triton.jit
def _handoff_boundary_one_kernel(
    ssm_ptr,
    entry_ptr,
    fin_ptr,
    state_rows_ptr,
    pos_ptr,
    rows_ptr,
    pos_new_ptr,
    ssm_stride,
    entry_stride,
    S: tl.constexpr,
    BLOCK: tl.constexpr,
):
    """Single-sequence boundary handoff without an intermediate FP32 pool."""
    blk = tl.program_id(0)
    offs = blk * BLOCK + tl.arange(0, BLOCK)
    if blk == 0:
        tl.store(pos_ptr + tl.load(rows_ptr), tl.load(pos_new_ptr))
    page = tl.load(state_rows_ptr).to(tl.int64)
    fin = tl.load(fin_ptr + offs)
    tl.store(entry_ptr + page * entry_stride + offs, fin)
    tl.store(ssm_ptr + page * ssm_stride + offs, fin.to(tl.bfloat16).to(tl.float32))


@triton.jit
def _zero_rows_kernel(ssm_ptr, entry_ptr, rows_ptr, ssm_stride, entry_stride, BLOCK: tl.constexpr):
    i = tl.program_id(0)
    blk = tl.program_id(1)
    offs = blk * BLOCK + tl.arange(0, BLOCK)
    page = tl.load(rows_ptr + i).to(tl.int64)
    z = tl.zeros([BLOCK], dtype=tl.float32)
    tl.store(ssm_ptr + page * ssm_stride + offs, z)
    tl.store(entry_ptr + page * entry_stride + offs, z)


_BLOCK = 1024
_SBLOCK = 4096


def _page_ok(t: torch.Tensor) -> bool:
    """[pages, HV, V, K] fp32 with contiguous pages (any page pitch)."""
    return (t.dtype == torch.float32 and t.dim() == 4 and t.is_cuda
            and t[0].is_contiguous())


def glue_supported(state) -> bool:
    S = state.ssm_state[0].numel()
    tails = (state.k_buf, state.v_buf, state.g_buf, state.b_buf)
    return (
        _page_ok(state.ssm_state) and _page_ok(state.entry_state)
        and S % _SBLOCK == 0
        and all(t.is_contiguous() and t.dtype == torch.bfloat16 for t in tails)
        and state.num_v_heads & (state.num_v_heads - 1) == 0
    )


def pack_pass_inputs(src, k, v, a, b, state):
    """``(kp [1,Tp,HK,K], vp [1,Tp,HV,V], ap [Tp,HV], bp [Tp,HV])`` gathered by ``src``."""
    Tp = src.numel()
    T = k.shape[0]
    kd = k.shape[1] * k.shape[2]
    vd = v.shape[1] * v.shape[2]
    HV = a.shape[1]
    kp = torch.empty(1, Tp, k.shape[1], k.shape[2], dtype=k.dtype, device=k.device)
    vp = torch.empty(1, Tp, v.shape[1], v.shape[2], dtype=v.dtype, device=v.device)
    ap = torch.empty(Tp, HV, dtype=a.dtype, device=a.device)
    bp = torch.empty(Tp, HV, dtype=b.dtype, device=b.device)
    assert k.is_contiguous() and v.is_contiguous() and a.is_contiguous() and b.is_contiguous() and T > 0
    _pack_kernel[(Tp,)](src, k, v, a, b, state.k_buf, state.v_buf, state.g_buf, state.b_buf,
                        kp, vp, ap, bp, KD=kd, VD=vd, HV=HV, BLOCK=_BLOCK)
    return kp, vp, ap, bp


def scatter_tails(dst, src, k, v, a, b, state):
    n = dst.numel()
    kd = k.shape[1] * k.shape[2]
    vd = v.shape[1] * v.shape[2]
    _tail_kernel[(n,)](dst, src, k, v, a, b, state.k_buf, state.v_buf, state.g_buf, state.b_buf,
                       KD=kd, VD=vd, HV=a.shape[1], BLOCK=_BLOCK)


def build_pool(state, rows, h, final, N, n_snap, P):
    S = state.ssm_state[0].numel()
    R = 1 + N + n_snap + P
    pool = torch.empty(R, *state.ssm_state.shape[1:], dtype=torch.float32, device=state.ssm_state.device)
    h_arg = h if h is not None else pool
    f_arg = final if final is not None else pool
    _pool_kernel[(R, S // _SBLOCK)](pool, state.ssm_state, rows, h_arg, f_arg, state.ssm_state.stride(0),
                                    N, n_snap, S=S, BLOCK=_SBLOCK)
    return pool


def handoff(state, pool, final, state_rows, seg_last, pass_of, bnd, N, *, pos=None, rows=None, pos_new=None):
    S = state.ssm_state[0].numel()
    f_arg = final if final is not None else pool
    write_pos = pos is not None
    if write_pos:
        assert pos.dtype == torch.int64 and pos_new.dtype == torch.int64 and pos.is_contiguous()
    _handoff_kernel[(N, S // _SBLOCK)](state.ssm_state, state.entry_state, pool, f_arg, state_rows, seg_last,
                                       pass_of, bnd, pos if write_pos else pass_of, rows if write_pos else pass_of,
                                       pos_new if write_pos else pass_of,
                                       state.ssm_state.stride(0), state.entry_state.stride(0),
                                       WRITE_POS=write_pos, S=S, BLOCK=_SBLOCK)


def zero_rows(state, rows):
    S = state.ssm_state[0].numel()
    _zero_rows_kernel[(rows.numel(), S // _SBLOCK)](state.ssm_state, state.entry_state, rows,
                                                    state.ssm_state.stride(0), state.entry_state.stride(0),
                                                    BLOCK=_SBLOCK)


def prefill_bf16_single_seq(
    q4: torch.Tensor,
    k4: torch.Tensor,
    v4: torch.Tensor,
    ac: torch.Tensor,
    bc: torch.Tensor,
    a_log: torch.Tensor,
    dt_bias: torch.Tensor,
    state,
    row: torch.Tensor,
    h: torch.Tensor | None,
    final: torch.Tensor | None,
    *,
    seq_m: int,
    span: int,
    cu_closed: torch.Tensor,
    pos_new: torch.Tensor,
    cu_tail: torch.Tensor | None = None,
    tail_idx: torch.Tensor | None = None,
    tail_pool: torch.Tensor | None = None,
) -> torch.Tensor | None:
    """Evaluate a fresh single-sequence prefill directly from BF16 ``h`` without ``build_pool``.

    Eliminates the ``[4 + NT, HV, V, K]`` FP32 pool allocation and write-back (8 GiB at 262K)
    while preserving 0-ULP output, running state, entry state, and position handoff.
    """
    if not q4.is_cuda or not is_sm100(q4):
        return None
    from .cute_prefill import cute_prefill_bf16_single_seq, cute_prefill_bf16_state
    from .ops import gdn_native_core_kernel

    total = q4.shape[1]
    tail = total - span
    HV = v4.shape[2]
    H = q4.shape[2]
    can_fused_single = (
        total > 0
        and q4.ndim == 4
        and q4.shape[0] == 1
        and q4.shape[-1] == 128
        and v4.shape[-1] == 128
        and q4.dtype == torch.bfloat16
        and k4.dtype == torch.bfloat16
        and v4.dtype == torch.bfloat16
        and ac.dtype == torch.bfloat16
        and bc.dtype == torch.bfloat16
        and q4.is_contiguous()
        and k4.is_contiguous()
        and v4.is_contiguous()
        and ac.view(-1, HV).is_contiguous()
        and bc.view(-1, HV).is_contiguous()
        and H > 0
        and HV > 0
        and HV % H == 0
        and state.ssm_state.dtype == torch.float32
        and state.entry_state.dtype == torch.float32
        and state.ssm_state.stride()[1:] == (128 * 128, 128, 1)
        and state.entry_state.stride()[1:] == (128 * 128, 128, 1)
        and state.ssm_state.stride(0) % 4 == 0
        and state.entry_state.stride(0) % 4 == 0
        and state.ssm_state.data_ptr() % 16 == 0
        and state.entry_state.data_ptr() % 16 == 0
        and state.pos.dtype == torch.int64
        and state.pos.is_contiguous()
        and row.dtype == torch.int64
        and row.numel() == 1
        and pos_new.dtype == torch.int64
        and pos_new.numel() == 1
        and span == seq_m * 64
        and (
            seq_m == 0
            or (
                h is not None
                and final is not None
                and h.dtype == torch.bfloat16
                and h.is_contiguous()
                and final.dtype == torch.float32
                and final.is_contiguous()
                and final.numel() == HV * 128 * 128
            )
        )
    )
    if can_fused_single:
        res = cute_prefill_bf16_single_seq(
            q4,
            k4,
            v4,
            ac,
            bc,
            a_log,
            dt_bias,
            h_state=(h.reshape(-1, *h.shape[-3:])[:seq_m] if seq_m > 0 else None),
            final_state=(final if seq_m > 0 else None),
            ssm_state=state.ssm_state,
            entry_state=state.entry_state,
            pos=state.pos,
            row=row,
            pos_new=pos_new,
        )
        if res is not None:
            return res

    if seq_m > 0 and tail == 0:
        if h is None or final is None or h.dtype != torch.bfloat16 or not h.is_contiguous() or not final.is_contiguous():
            return None
        out = cute_prefill_bf16_state(
            q4, k4, v4, ac, bc, a_log, dt_bias,
            h_state=h.reshape(-1, *h.shape[-3:])[:seq_m],
            cu_seqlens=cu_closed,
        )
        S = state.ssm_state[0].numel()
        _handoff_boundary_one_kernel[(S // _SBLOCK,)](
            state.ssm_state,
            state.entry_state,
            final,
            row,
            state.pos,
            row,
            pos_new,
            state.ssm_state.stride(0),
            state.entry_state.stride(0),
            S=S,
            BLOCK=_SBLOCK,
        )
        return out

    if cu_tail is None or tail_idx is None or tail_pool is None:
        return None
    out = torch.empty_like(v4)
    if seq_m > 0:
        if h is None or final is None or h.dtype != torch.bfloat16 or not h.is_contiguous():
            return None
        cute_prefill_bf16_state(
            q4[:, :span], k4[:, :span], v4[:, :span], ac[:span], bc[:span], a_log, dt_bias,
            h_state=h.reshape(-1, *h.shape[-3:])[:seq_m],
            cu_seqlens=cu_closed,
            output=out[:, :span],
        )
        state.entry_state[row] = final
        tail_pool[0].zero_()
        tail_pool[1].copy_(final[0].to(torch.bfloat16))
    else:
        tail_pool[0].zero_()
        tail_pool[1].copy_(state.ssm_state[row][0])

    tail_out = gdn_native_core_kernel(
        q4[:, span:].contiguous(),
        k4[:, span:].contiguous(),
        v4[:, span:].contiguous(),
        ac[span:],
        bc[span:],
        a_log,
        dt_bias,
        ssm_state=tail_pool,
        state_indices=tail_idx,
        cu_seqlens=cu_tail,
    )
    out[:, span:].copy_(tail_out)
    state.ssm_state[row] = tail_pool[1:2]
    state.pos[row] = pos_new
    return out


def cute_prefill_direct(
    q, k, v, a, b, A_log, dt_bias, ssm_state, state_indices, cu_seqlens, *, output=None
):
    """Call the already-compiled CuTe prefill program without re-running its Python dispatch."""
    from . import cute_prefill as cp
    from . import cute_recurrent as cr
    from .ops import gdn_cute_recurrent_enabled

    if cu_seqlens is None or not gdn_cute_recurrent_enabled():
        return None
    if not cr._eligible(q, k, v, a, b, A_log, dt_bias, ssm_state, state_indices, cu_seqlens):
        return None
    HV = v.shape[2]
    try:
        tile_v, threads = cp._prefill_layout()
        cache = cp._compiled_cache(
            is_varlen=True, index_rank=state_indices.ndim, max_steps=cr._CHUNK, tile_v=tile_v,
            threads=threads, H=q.shape[2], HV=HV, a_log_dtype=A_log.dtype, dt_bias_dtype=dt_bias.dtype,
            bf16_entry_state=False, io_contig=True,
            paged_state=not ssm_state.is_contiguous(),
        )
    except TypeError:  # a provider revision with a different cache key: use its own dispatch
        return None
    compiled = cache.get("compiled")
    if compiled is None:
        return None
    import cuda.bindings.driver as cuda

    if (
        output is None
        or not output.is_contiguous()
        or output.shape != v.shape
        or output.dtype != v.dtype
        or output.device != v.device
    ):
        output = torch.empty_like(v)
    torch.cuda.set_device(q.device)
    compiled(q, k, v, a.view(-1, HV), b.view(-1, HV), A_log.detach(), dt_bias.detach(), ssm_state,
             state_indices, cu_seqlens, output, cuda.CUstream(torch.cuda.current_stream(q.device).cuda_stream))
    cr._STATS["prefill_served"] += 1
    return output


def l2_normalize(k_raw: torch.Tensor) -> torch.Tensor:
    """Exact key L2 normalisation with runtime length."""
    if (
        k_raw.is_cuda
        and k_raw.dtype == torch.bfloat16
        and k_raw.ndim >= 2
        and k_raw.shape[-1] == 128
        and k_raw.is_contiguous()
        and k_raw.numel() > 0
    ):
        return l2_norm_d128_1pass(k_raw)
    return l2_norm_2pass(k_raw)
