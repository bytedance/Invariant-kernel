# Copyright (c) 2026 ByteDance Ltd. and/or its affiliates
# SPDX-License-Identifier: MIT

"""Qwen3.8 QSA backward route-prep, gate VJP, and Q-grad scatter Triton kernels."""

from __future__ import annotations

import torch
import triton
import triton.language as tl


@triton.jit(do_not_specialize=["tokens", "k_width", "stride_r", "stride_out", "num_requests", "kv_rows"])
def _qsa_prepare_routes_and_counts_kernel(
    routes_ptr,
    starts_ptr,
    requests_ptr,
    seq_lens_ptr,
    bwd_routes_ptr,
    counts_ptr,
    tokens,
    k_width,
    stride_r,
    stride_out,
    num_requests,
    kv_rows,
    TRANSLATE: tl.constexpr,
    COMPUTE_COUNTS: tl.constexpr,
    COMPACT: tl.constexpr,
    CHECK_BOUNDS: tl.constexpr,
    CHECK_KV_ROWS: tl.constexpr,
    BLOCK_K: tl.constexpr,
) -> None:
    """Single-pass fused QSA route bounds check, offset translation, compaction, and count."""
    tok = tl.program_id(0).to(tl.int64)
    tokens_i64 = tokens + tl.zeros((), dtype=tl.int64)
    if tok >= tokens_i64:
        return
    sr = stride_r + tl.zeros((), dtype=tl.int64)
    so = stride_out + tl.zeros((), dtype=tl.int64)
    kw = k_width + tl.zeros((), dtype=tl.int64)
    num_reqs_i64 = num_requests + tl.zeros((), dtype=tl.int64)
    kv_rows_i64 = kv_rows + tl.zeros((), dtype=tl.int64)
    offset = tl.full((), 0, dtype=tl.int64)
    seq_len = tl.full((), 0, dtype=tl.int64)
    valid_req = tl.full((), 1, dtype=tl.int1)
    if TRANSLATE or CHECK_BOUNDS:
        req = tl.load(requests_ptr + tok).to(tl.int64)
        valid_req = (req >= 0) & (req < num_reqs_i64)
        safe_req = tl.minimum(tl.maximum(req, 0), tl.maximum(num_reqs_i64 - 1, 0))
        if TRANSLATE:
            offset = tl.load(starts_ptr + safe_req, mask=valid_req, other=0).to(tl.int64)
        if CHECK_BOUNDS:
            seq_len = tl.load(seq_lens_ptr + safe_req, mask=valid_req, other=0).to(tl.int64)
    k_offs = tl.arange(0, BLOCK_K).to(tl.int64)
    r_row = routes_ptr + tok * sr
    o_row = bwd_routes_ptr + tok * so
    if COMPACT:
        write_pos = tl.full((), 0, dtype=tl.int64)
        for base in range(0, kw, BLOCK_K):
            cols = base + k_offs
            mask = cols < kw
            r = tl.load(r_row + cols, mask=mask, other=-1)
            r_i64 = r.to(tl.int64)
            valid = (r >= 0) & mask
            if TRANSLATE or CHECK_BOUNDS:
                valid = valid & valid_req
            if CHECK_BOUNDS:
                valid = valid & (r_i64 < seq_len)
            phys = r_i64 + offset if TRANSLATE else r_i64
            if CHECK_KV_ROWS:
                valid = valid & (phys >= 0) & (phys < kv_rows_i64)
            local_pos = tl.cumsum(valid.to(tl.int32), axis=0) - 1
            out_pos = write_pos + local_pos.to(tl.int64)
            out_val = tl.where(valid, phys.to(tl.int32), -1)
            tl.store(o_row + out_pos, out_val, mask=valid)
            write_pos += tl.sum(valid.to(tl.int32), axis=0).to(tl.int64)
        neg_one = tl.full((BLOCK_K,), -1, dtype=tl.int32)
        for base in range(0, kw, BLOCK_K):
            cols = base + k_offs
            pad_mask = (cols >= write_pos) & (cols < kw)
            tl.store(o_row + cols, neg_one, mask=pad_mask)
        if COMPUTE_COUNTS:
            tl.store(counts_ptr + tok, write_pos.to(tl.int32))
    else:
        acc = tl.zeros((BLOCK_K,), dtype=tl.int32)
        for base in range(0, kw, BLOCK_K):
            cols = base + k_offs
            mask = cols < kw
            r = tl.load(r_row + cols, mask=mask, other=-1)
            r_i64 = r.to(tl.int64)
            valid = (r >= 0) & mask
            if TRANSLATE or CHECK_BOUNDS:
                valid = valid & valid_req
            if CHECK_BOUNDS:
                valid = valid & (r_i64 < seq_len)
            phys = r_i64 + offset if TRANSLATE else r_i64
            if CHECK_KV_ROWS:
                valid = valid & (phys >= 0) & (phys < kv_rows_i64)
            if COMPUTE_COUNTS:
                acc += valid.to(tl.int32)
            if TRANSLATE or CHECK_BOUNDS or CHECK_KV_ROWS:
                out = tl.where(valid, phys.to(tl.int32), -1)
                tl.store(o_row + cols, out, mask=mask)
        if COMPUTE_COUNTS:
            tl.store(counts_ptr + tok, tl.sum(acc, axis=0))


def qsa_prepare_routes_and_counts(
    routes: torch.Tensor,
    starts: torch.Tensor,
    requests: torch.Tensor,
    *,
    translate: bool,
    compute_counts: bool,
    compact: bool = False,
    sequence_lengths: torch.Tensor | None = None,
    kv_rows: int | None = None,
) -> tuple[torch.Tensor, torch.Tensor | None]:
    """Fused single-pass route bounds validation, translation, compaction, and/or count."""
    routes = routes.contiguous()
    b, s, k_width = routes.shape
    tokens = b * s
    check_bounds = sequence_lengths is not None
    check_kv_rows = kv_rows is not None
    if check_bounds and sequence_lengths.shape != starts.shape:
        raise ValueError(
            f"qsa_prepare_routes_and_counts expects sequence_lengths shape {tuple(starts.shape)}, "
            f"got {tuple(sequence_lengths.shape)}"
        )
    if check_kv_rows and int(kv_rows) < 0:
        raise ValueError(f"qsa_prepare_routes_and_counts expects kv_rows >= 0, got {kv_rows}")
    counts = (
        torch.empty((b, s), device=routes.device, dtype=torch.int32)
        if compute_counts
        else None
    )
    need_out = translate or compact or check_bounds or check_kv_rows
    bwd_routes = (
        torch.empty_like(routes, memory_format=torch.contiguous_format)
        if need_out
        else routes
    )
    if tokens == 0 or (not need_out and not compute_counts):
        return bwd_routes, counts
    num_requests = int(starts.shape[0])
    kv_rows_i = int(kv_rows) if check_kv_rows else 0
    if routes.is_cuda and routes.dtype is torch.int32 and k_width > 0:
        r2 = routes.reshape(tokens, k_width)
        if r2.stride(1) != 1:
            r2 = r2.contiguous()
        o2 = (
            bwd_routes.reshape(tokens, k_width)
            if need_out
            else torch.empty((1,), dtype=torch.int32, device=routes.device)
        )
        c1 = counts.view(tokens) if counts is not None else torch.empty((1,), dtype=torch.int32, device=routes.device)
        seq_lens_c = (
            sequence_lengths.contiguous()
            if sequence_lengths is not None
            else torch.empty((1,), dtype=torch.int32, device=routes.device)
        )
        with torch.cuda.device(routes.device):
            _qsa_prepare_routes_and_counts_kernel[(tokens,)](
                r2,
                starts.contiguous(),
                requests.contiguous(),
                seq_lens_c,
                o2,
                c1,
                tokens,
                k_width,
                r2.stride(0),
                o2.stride(0),
                num_requests,
                kv_rows_i,
                TRANSLATE=translate,
                COMPUTE_COUNTS=compute_counts,
                COMPACT=compact,
                CHECK_BOUNDS=check_bounds,
                CHECK_KV_ROWS=check_kv_rows,
                BLOCK_K=512,
                num_warps=4,
                num_stages=2,
            )
        return bwd_routes, counts
    routes_i64 = routes.to(torch.int64)
    valid = routes >= 0
    if translate or check_bounds:
        req_i64 = requests.to(torch.int64)
        valid_req = (req_i64 >= 0) & (req_i64 < num_requests)
        safe_req = req_i64.clamp(0, max(num_requests - 1, 0))
        valid = valid & valid_req.view(b, s, 1)
    else:
        safe_req = None
    if check_bounds:
        assert sequence_lengths is not None and safe_req is not None
        row_lens = (
            sequence_lengths.index_select(0, safe_req).to(torch.int64).view(b, s, 1)
            if num_requests > 0
            else torch.zeros((b, s, 1), dtype=torch.int64, device=routes.device)
        )
        valid = valid & (routes_i64 < row_lens)
    if translate:
        assert safe_req is not None
        row_starts = (
            starts.index_select(0, safe_req).to(torch.int64).view(b, s, 1)
            if num_requests > 0
            else torch.zeros((b, s, 1), dtype=torch.int64, device=routes.device)
        )
        phys = routes_i64 + row_starts
    else:
        phys = routes_i64
    if check_kv_rows:
        valid = valid & (phys >= 0) & (phys < kv_rows_i)
    work = torch.where(valid, phys.to(routes.dtype), torch.full_like(routes, -1))
    if compact:
        # Stable compaction of valid (>=0) entries to leading prefix with trailing -1 pad.
        order = torch.argsort((~valid).to(torch.int8), dim=-1, stable=True)
        bwd_routes = torch.gather(work, -1, order)
        bwd_routes = torch.where(bwd_routes >= 0, bwd_routes, torch.full_like(bwd_routes, -1))
    else:
        bwd_routes = work
    if compute_counts:
        counts = (bwd_routes >= 0).sum(-1, dtype=torch.int32)
    return bwd_routes, counts


@triton.jit(do_not_specialize=["tokens", "stride_dqgate_row"])
def _qwen38_qsa_copy_q_grad_into_qgate_kernel(
    drq_ptr,
    dqgate_ptr,
    stride_dqgate_row,
    tokens,
    BLOCK_C: tl.constexpr,
    NUM_Q_HEADS: tl.constexpr = 24,
) -> None:
    """128-bit coalesced copy of ``drq [T, Hq, 256]`` into ``dqgate [T, Hq, 512][:, :, :256]``."""
    tok_head = tl.program_id(0).to(tl.int64)
    tok = tok_head // NUM_Q_HEADS
    head = tok_head % NUM_Q_HEADS
    tokens_i64 = tokens + tl.zeros((), dtype=tl.int64)
    if tok >= tokens_i64:
        return
    stride_i64 = stride_dqgate_row + tl.zeros((), dtype=tl.int64)
    cols = tl.arange(0, BLOCK_C)
    src = drq_ptr + tok_head * 256 + cols
    dst = dqgate_ptr + tok * stride_i64 + head * 512 + cols
    tl.store(dst, tl.load(src))


def qwen38_qsa_copy_q_grad_into_qgate(
    drq: torch.Tensor,
    dqgate_out: torch.Tensor,
    tokens: int,
) -> None:
    """Copy ``drq [T, Hq, 256]`` into the Q half of ``dqgate_out [T, Hq, 512]``."""
    if tokens <= 0:
        return
    num_q_heads = drq.numel() // (tokens * 256)
    if drq.numel() != tokens * num_q_heads * 256 or dqgate_out.numel() != tokens * num_q_heads * 512:
        raise ValueError(
            f"qwen38_qsa_copy_q_grad_into_qgate shape mismatch: drq={tuple(drq.shape)}, "
            f"dqgate_out={tuple(dqgate_out.shape)}, tokens={tokens}"
        )
    if drq.is_cuda and dqgate_out.is_cuda:
        drq_c = drq.reshape(tokens, num_q_heads, 256).contiguous()
        dqgate_2d = dqgate_out.reshape(tokens, num_q_heads * 512)
        with torch.cuda.device(drq_c.device):
            _qwen38_qsa_copy_q_grad_into_qgate_kernel[(tokens * num_q_heads,)](
                drq_c,
                dqgate_2d,
                dqgate_2d.stride(0),
                tokens,
                BLOCK_C=256,
                NUM_Q_HEADS=num_q_heads,
                num_warps=2,
                num_stages=1,
            )
    else:
        dqgate_out.reshape(tokens, num_q_heads, 512)[:, :, :256].copy_(
            drq.reshape(tokens, num_q_heads, 256)
        )


@triton.jit(do_not_specialize=["total_tokens", "stride_gate_row", "stride_dgate_row"])
def _qwen38_qsa_gate_vjp_kernel(
    grad_ptr,
    out_ptr,
    gate_ptr,
    do_ptr,
    dgate_ptr,
    stride_gate_row,
    stride_dgate_row,
    total_tokens,
    BLOCK_C: tl.constexpr,
    WRITE_DGATE: tl.constexpr,
    NUM_Q_HEADS: tl.constexpr = 24,
) -> None:
    """Compute do = grad * sigmoid(gate) and dgate = grad * out * sig * (1 - sig) over [T, Hq, 256]."""
    tok_head = tl.program_id(0).to(tl.int64)
    tok = tok_head // NUM_Q_HEADS
    head = tok_head % NUM_Q_HEADS
    total_i64 = total_tokens + tl.zeros((), dtype=tl.int64)
    if tok >= total_i64:
        return
    s_gate_i64 = stride_gate_row + tl.zeros((), dtype=tl.int64)
    s_dgate_i64 = stride_dgate_row + tl.zeros((), dtype=tl.int64)
    cols = tl.arange(0, BLOCK_C)
    go_base = tok_head * 256 + cols
    g_base = tok * s_gate_i64 + head * 512 + 256 + cols

    g_val = tl.load(grad_ptr + go_base).to(tl.float32)
    gate_val = tl.load(gate_ptr + g_base).to(tl.float32)
    sig = tl.sigmoid(gate_val)
    sig_bf16 = sig.to(tl.bfloat16).to(tl.float32)
    do_val = (g_val * sig_bf16).to(tl.bfloat16)
    tl.store(do_ptr + go_base, do_val)
    if WRITE_DGATE:
        dg_base = tok * s_dgate_i64 + head * 512 + 256 + cols
        o_val = tl.load(out_ptr + go_base).to(tl.float32)
        dg_val = (g_val * o_val * sig * (1.0 - sig)).to(tl.bfloat16)
        tl.store(dgate_ptr + dg_base, dg_val)


def qwen38_qsa_fused_gate_vjp(
    grad_c: torch.Tensor,
    out: torch.Tensor,
    qgate_c: torch.Tensor,
    do: torch.Tensor,
    dqgate: torch.Tensor | None,
    *,
    tokens: int,
    need_qgate: bool,
) -> None:
    """Launch fused QSA output-gate VJP writing ``do`` and the gate half of ``dqgate``."""
    if tokens <= 0:
        return
    qgate_width = int(qgate_c.shape[-1])
    if qgate_width % 512 != 0:
        raise ValueError(f"qgate_c last dim must be a multiple of 512, got {qgate_width}")
    num_q_heads = qgate_width // 512
    write_dgate = bool(need_qgate and dqgate is not None)
    dqgate_2d = dqgate.reshape(-1, qgate_width) if write_dgate else qgate_c
    with torch.cuda.device(qgate_c.device):
        _qwen38_qsa_gate_vjp_kernel[(tokens * num_q_heads,)](
            grad_c,
            out,
            qgate_c,
            do,
            dqgate_2d,
            qgate_c.stride(0),
            dqgate_2d.stride(0) if write_dgate else 0,
            tokens,
            BLOCK_C=256,
            WRITE_DGATE=write_dgate,
            NUM_Q_HEADS=num_q_heads,
            num_warps=2,
            num_stages=1,
            enable_fp_fusion=False,
        )


@triton.jit
def _qwen38_qsa_standalone_gate_vjp_kernel(
    grad_ptr,
    ungated_ptr,
    gate_ptr,
    do_ptr,
    dgate_ptr,
    n_elements: tl.int64,
    BLOCK: tl.constexpr,
) -> None:
    pid = tl.program_id(0).to(tl.int64)
    offs = pid * BLOCK + tl.arange(0, BLOCK).to(tl.int64)
    mask = offs < n_elements
    g_val = tl.load(grad_ptr + offs, mask=mask, other=0.0).to(tl.float32)
    u_val = tl.load(ungated_ptr + offs, mask=mask, other=0.0).to(tl.float32)
    gate_val = tl.load(gate_ptr + offs, mask=mask, other=0.0).to(tl.float32)
    sig_f32 = tl.sigmoid(gate_val)
    sig_bf16 = sig_f32.to(tl.bfloat16).to(tl.float32)
    tl.store(do_ptr + offs, (g_val * sig_bf16).to(tl.bfloat16), mask=mask)
    tl.store(
        dgate_ptr + offs,
        (g_val * u_val * sig_f32 * (1.0 - sig_f32)).to(tl.bfloat16),
        mask=mask,
    )


def qwen38_qsa_gate_vjp(
    grad_out: torch.Tensor,
    ungated: torch.Tensor,
    gate: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Fused standalone output-gate VJP over contiguous [..., 24, 256] BF16 tensors."""
    grad_c = grad_out.contiguous()
    ung_c = ungated.contiguous()
    gate_c = gate.contiguous()
    do = torch.empty_like(ung_c)
    dgate = torch.empty_like(gate_c)
    n_elem = ung_c.numel()
    if n_elem > 0:
        block = 1024
        grid = ((n_elem + block - 1) // block,)
        with torch.cuda.device(ung_c.device):
            _qwen38_qsa_standalone_gate_vjp_kernel[grid](
                grad_c,
                ung_c,
                gate_c,
                do,
                dgate,
                n_elem,
                BLOCK=block,
                num_warps=4,
                enable_fp_fusion=False,
            )
    return do, dgate


__all__ = [
    "_qsa_prepare_routes_and_counts_kernel",
    "_qwen38_qsa_copy_q_grad_into_qgate_kernel",
    "_qwen38_qsa_gate_vjp_kernel",
    "_qwen38_qsa_standalone_gate_vjp_kernel",
    "qsa_prepare_routes_and_counts",
    "qwen38_qsa_copy_q_grad_into_qgate",
    "qwen38_qsa_fused_gate_vjp",
    "qwen38_qsa_gate_vjp",
]
