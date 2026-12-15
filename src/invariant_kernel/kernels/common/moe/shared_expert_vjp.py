# Copyright (c) 2026 ByteDance Ltd. and/or its affiliates
# SPDX-License-Identifier: MIT

"""Shared SM100 MoE router-softmax and shared-expert VJP Triton kernels (Qwen3.5 & Qwen3.8)."""

from __future__ import annotations

import torch
import triton
import triton.language as tl


@triton.jit(do_not_specialize=["rows", "s_logits", "s_ids", "s_droute"])
def _router_softmax_vjp_kernel(
    LOGITS_PTR,
    IDS_PTR,
    DROUTE_PTR,
    DLOGITS_PTR,
    rows,
    s_logits,
    s_ids,
    s_droute,
    NUM_EXPERTS: tl.constexpr,
    TOP_K: tl.constexpr,
    K_PAD: tl.constexpr,
) -> None:
    """Sparse exact softmax + normalized top-K gather VJP.

    Algebraic cancellation: for normalized routing weights
    ``w_k = probs[id_k] / sum_j probs[id_j]`` where ``probs = softmax(logits)``,
    the full-vocab softmax partition function cancels identically:
    ``w_k = exp(logits[id_k] - z_max_sel) / sum_j exp(logits[id_j] - z_max_sel)``.
    Hence ``d_logits[e] == 0`` for all unselected ``e``, and for selected ``id_k``,
    ``d_logits[id_k] += w_k * (droute_k - sum_j w_j * droute_j)``.
    """
    row = tl.program_id(0).to(tl.int64)
    rows_i64 = rows + tl.zeros((), dtype=tl.int64)
    if row >= rows_i64:
        return
    k_offs = tl.arange(0, K_PAD)
    k_mask = k_offs < TOP_K

    s_ids_i64 = s_ids + tl.zeros((), dtype=tl.int64)
    s_dr_i64 = s_droute + tl.zeros((), dtype=tl.int64)
    s_log_i64 = s_logits + tl.zeros((), dtype=tl.int64)
    ids_base = IDS_PTR + row * s_ids_i64
    dr_base = DROUTE_PTR + row * s_dr_i64
    logits_base = LOGITS_PTR + row * s_log_i64
    dlogits_base = DLOGITS_PTR + row * tl.full((), NUM_EXPERTS, tl.int64)

    idx = tl.load(ids_base + k_offs, mask=k_mask, other=-1).to(tl.int32)
    dr = tl.load(dr_base + k_offs, mask=k_mask, other=0.0).to(tl.float32)
    valid = k_mask & (idx >= 0) & (idx < NUM_EXPERTS)
    safe_idx = tl.where(valid, idx, 0).to(tl.int64)
    z = tl.load(logits_base + safe_idx, mask=valid, other=-float("inf")).to(tl.float32)

    has_valid = tl.max(valid.to(tl.int32), axis=0) > 0
    z_max = tl.max(z, axis=0)
    safe_z_max = tl.where(has_valid, z_max, 0.0)
    u = tl.where(valid, tl.exp(tl.where(valid, z - safe_z_max, -float("inf"))), 0.0)
    u_sum = tl.sum(u, axis=0)
    safe_u_sum = tl.where(u_sum > 0.0, u_sum, 1.0)
    w = tl.where(valid & (u_sum > 0.0), u / safe_u_sum, 0.0)
    dot = tl.sum(w * dr, axis=0)
    g = tl.where(valid & (u_sum > 0.0), w * (dr - dot), 0.0)

    # Aggregate any duplicate indices in registers so scatter store is race-free.
    dup = (idx[:, None] == idx[None, :]) & valid[:, None] & valid[None, :]
    g_agg = tl.sum(tl.where(dup, g[None, :], 0.0), axis=1)
    prior_dup = tl.sum(
        tl.where(dup & (k_offs[None, :] < k_offs[:, None]), 1, 0),
        axis=1,
    )
    first_occ = valid & (prior_dup == 0)
    tl.store(dlogits_base + safe_idx, g_agg.to(tl.bfloat16), mask=first_occ)


@triton.jit(do_not_specialize=["n_elems"])
def _shared_silu_mul_fwd_kernel(
    G_PTR,
    U_PTR,
    OUT_PTR,
    n_elems,
    BLOCK: tl.constexpr,
) -> None:
    pid = tl.program_id(0).to(tl.int64)
    n_i64 = n_elems + tl.zeros((), dtype=tl.int64)
    offs = pid * BLOCK + tl.arange(0, BLOCK).to(tl.int64)
    mask = offs < n_i64
    g = tl.load(G_PTR + offs, mask=mask, other=0.0).to(tl.float32)
    u = tl.load(U_PTR + offs, mask=mask, other=0.0).to(tl.float32)
    sg = (g * tl.sigmoid(g)).to(tl.bfloat16).to(tl.float32)
    tl.store(OUT_PTR + offs, (sg * u).to(tl.bfloat16), mask=mask)


@triton.jit(do_not_specialize=["n_elems"])
def _shared_silu_mul_bwd_kernel(
    G_PTR,
    U_PTR,
    DACT_PTR,
    DG_PTR,
    DU_PTR,
    n_elems,
    BLOCK: tl.constexpr,
) -> None:
    pid = tl.program_id(0).to(tl.int64)
    n_i64 = n_elems + tl.zeros((), dtype=tl.int64)
    offs = pid * BLOCK + tl.arange(0, BLOCK).to(tl.int64)
    mask = offs < n_i64
    g = tl.load(G_PTR + offs, mask=mask, other=0.0).to(tl.float32)
    u = tl.load(U_PTR + offs, mask=mask, other=0.0).to(tl.float32)
    da = tl.load(DACT_PTR + offs, mask=mask, other=0.0).to(tl.float32)
    sig = tl.sigmoid(g)
    silu_g = g * sig
    dsilu = sig * (1.0 + g * (1.0 - sig))
    tl.store(DU_PTR + offs, (da * silu_g).to(tl.bfloat16), mask=mask)
    tl.store(DG_PTR + offs, (da * u * dsilu).to(tl.bfloat16), mask=mask)


@triton.jit(do_not_specialize=["rows", "s_go", "s_do", "s_s"])
def _shared_scalar_gate_bwd_kernel(
    GO_PTR,
    DOWN_OUT_PTR,
    S_LOGIT_PTR,
    DDOWN_OUT_PTR,
    DS_LOGIT_PTR,
    rows,
    s_go,
    s_do,
    s_s,
    HIDDEN: tl.constexpr,
    NUM_CHUNKS: tl.constexpr,
    NEED_DDOWN: tl.constexpr,
    NEED_DS: tl.constexpr,
    FROM_SIG: tl.constexpr = False,
) -> None:
    """Single-pass backward for ``shared_out = down_out * sigmoid(s_logit)`` over ``[M, HIDDEN]``.

    When ``FROM_SIG`` is True, ``S_LOGIT_PTR`` holds forward-saved ``sig = sigmoid(s_logit)``
    directly instead of raw logits.
    """
    row = tl.program_id(0).to(tl.int64)
    rows_i64 = rows + tl.zeros((), dtype=tl.int64)
    if row >= rows_i64:
        return
    s_s_i64 = s_s + tl.zeros((), dtype=tl.int64)
    if FROM_SIG:
        sig = tl.load(S_LOGIT_PTR + row * s_s_i64).to(tl.float32)
        sig_bf16 = sig
    else:
        s_val = tl.load(S_LOGIT_PTR + row * s_s_i64).to(tl.float32)
        sig = tl.sigmoid(s_val)
        sig_bf16 = sig.to(tl.bfloat16).to(tl.float32)
    go_row = GO_PTR + row * (s_go + tl.zeros((), dtype=tl.int64))
    do_row = DOWN_OUT_PTR + row * (s_do + tl.zeros((), dtype=tl.int64))
    ddo_row = DDOWN_OUT_PTR + row * tl.full((), HIDDEN, tl.int64)
    offs = tl.arange(0, 512).to(tl.int64)
    dot_acc = tl.zeros((512,), dtype=tl.float32)
    for chunk in tl.static_range(NUM_CHUNKS):
        c = chunk * 512 + offs
        go = tl.load(go_row + c).to(tl.float32)
        if NEED_DDOWN:
            tl.store(ddo_row + c, (go * sig_bf16).to(tl.bfloat16))
        if NEED_DS:
            dout = tl.load(do_row + c).to(tl.float32)
            dot_acc += go * dout
    if NEED_DS:
        ds = tl.sum(dot_acc, axis=0) * sig * (1.0 - sig)
        tl.store(DS_LOGIT_PTR + row, ds.to(tl.bfloat16))


@triton.jit(do_not_specialize=["rows", "s_dx", "s_ds"])
def _shared_add_scalar_dx_kernel(
    DX_PTR,
    DS_PTR,
    SCALAR_PTR,
    rows,
    s_dx,
    s_ds,
    HIDDEN: tl.constexpr,
    BLOCK_C: tl.constexpr,
    BLOCK_R: tl.constexpr,
) -> None:
    """In-place ``dx[row, c] += ds[row, 0] * scalar[0, c]`` avoiding slow K=1 cuBLAS addmm."""
    pid = tl.program_id(0).to(tl.int64)
    rows_i64 = rows + tl.zeros((), dtype=tl.int64)
    s_dx_i64 = s_dx + tl.zeros((), dtype=tl.int64)
    s_ds_i64 = s_ds + tl.zeros((), dtype=tl.int64)
    chunks_per_row: tl.constexpr = HIDDEN // BLOCK_C
    row_tile = pid // chunks_per_row
    col = (pid % chunks_per_row) * BLOCK_C + tl.arange(0, BLOCK_C)
    sc = tl.load(SCALAR_PTR + col, eviction_policy="evict_last").to(tl.float32)
    r0 = row_tile * BLOCK_R
    for dr in tl.static_range(BLOCK_R):
        row = r0 + dr
        if row < rows_i64:
            ds = tl.load(DS_PTR + row * s_ds_i64).to(tl.float32)
            dx_ptr = DX_PTR + row * s_dx_i64 + col
            dx = tl.load(dx_ptr).to(tl.float32)
            tl.store(dx_ptr, (dx + ds * sc).to(tl.bfloat16))


def _ensure_bf16_contig(tensor: torch.Tensor) -> torch.Tensor:
    if tensor.dtype is torch.bfloat16 and tensor.is_contiguous():
        return tensor
    return tensor.to(torch.bfloat16).contiguous()


def router_softmax_vjp_sm100(
    x_c: torch.Tensor,
    router: torch.Tensor,
    ids: torch.Tensor,
    droute: torch.Tensor,
    *,
    num_experts: int,
    top_k: int,
    needs_x: bool,
    needs_router: bool,
    dx_accum: torch.Tensor | None = None,
) -> tuple[torch.Tensor | None, torch.Tensor | None]:
    """Compute exact normalized top-K router softmax VJP on CUDA BF16."""
    rows = int(x_c.shape[0])
    router_b = _ensure_bf16_contig(router)
    ids_c = ids.reshape(rows, top_k)
    if not ids_c.is_contiguous():
        ids_c = ids_c.contiguous()
    dr_c = droute.to(torch.float32).reshape(rows, top_k)
    if not dr_c.is_contiguous():
        dr_c = dr_c.contiguous()

    r_logits = torch.mm(x_c, router_b.t())
    d_logits = torch.zeros_like(r_logits)
    k_pad = triton.next_power_of_2(top_k)
    with torch.cuda.device(x_c.device):
        _router_softmax_vjp_kernel[(rows,)](
            r_logits,
            ids_c,
            dr_c,
            d_logits,
            rows,
            r_logits.stride(0),
            ids_c.stride(0),
            dr_c.stride(0),
            NUM_EXPERTS=num_experts,
            TOP_K=top_k,
            K_PAD=k_pad,
            num_warps=1,
            num_stages=1,
        )
    del r_logits, dr_c

    d_router = torch.mm(d_logits.t(), x_c).to(router.dtype) if needs_router else None
    dx: torch.Tensor | None = dx_accum
    if needs_x:
        if dx_accum is not None:
            torch.addmm(dx_accum, d_logits, router_b, out=dx_accum)
            dx = dx_accum
        else:
            dx = torch.mm(d_logits, router_b)
    del d_logits
    return dx, d_router


def shared_expert_vjp_sm100(
    x_c: torch.Tensor,
    gate: torch.Tensor,
    up: torch.Tensor,
    down: torch.Tensor,
    scalar: torch.Tensor,
    grad_out: torch.Tensor,
    *,
    need_x: bool,
    need_gate: bool,
    need_up: bool,
    need_down: bool,
    need_scalar: bool,
    dx_accum: torch.Tensor | None = None,
) -> tuple[torch.Tensor | None, torch.Tensor | None, torch.Tensor | None, torch.Tensor | None, torch.Tensor | None]:
    """Compute fused SM100 SwiGLU + scalar-sigmoid shared-expert VJP for hidden in {2048, 2560}."""
    rows, hidden = int(x_c.shape[0]), int(x_c.shape[1])
    num_chunks = hidden // 512
    go_c = _ensure_bf16_contig(grad_out)
    gate_b = _ensure_bf16_contig(gate)
    up_b = _ensure_bf16_contig(up)
    down_b = _ensure_bf16_contig(down)
    scalar_b = _ensure_bf16_contig(scalar)

    g_out = torch.mm(x_c, gate_b.t())
    u_out = torch.mm(x_c, up_b.t())
    s_logit = torch.mm(x_c, scalar_b.t())

    act = torch.empty_like(g_out)
    n_act = act.numel()
    block_act = 1024
    with torch.cuda.device(x_c.device):
        _shared_silu_mul_fwd_kernel[(triton.cdiv(n_act, block_act),)](
            g_out,
            u_out,
            act,
            n_act,
            BLOCK=block_act,
            num_warps=4,
            num_stages=1,
        )

    from ..dummy_buf import get_dummy_out_buf

    need_ds = bool(need_x or need_scalar)
    need_ddown = bool(need_x or need_gate or need_up or need_down)
    down_out = torch.mm(act, down_b.t()) if need_ds else go_c
    d_down_out = torch.empty_like(go_c) if need_ddown else get_dummy_out_buf(x_c.device, go_c.dtype)
    d_s_logit = (
        torch.empty((rows, 1), device=x_c.device, dtype=torch.bfloat16)
        if need_ds
        else get_dummy_out_buf(x_c.device, torch.bfloat16)
    )
    with torch.cuda.device(x_c.device):
        _shared_scalar_gate_bwd_kernel[(rows,)](
            go_c,
            down_out,
            s_logit,
            d_down_out,
            d_s_logit,
            rows,
            go_c.stride(0),
            down_out.stride(0),
            s_logit.stride(0),
            HIDDEN=hidden,
            NUM_CHUNKS=num_chunks,
            NEED_DDOWN=need_ddown,
            NEED_DS=need_ds,
            num_warps=4,
            num_stages=2,
        )
    if need_ds:
        del down_out
    del s_logit

    d_down = torch.mm(d_down_out.t(), act).to(down.dtype) if need_down else None
    del act

    dx: torch.Tensor | None = dx_accum if need_x else None
    d_gate = None
    d_up = None
    if need_x or need_gate or need_up:
        d_act = torch.mm(d_down_out, down_b)
        del d_down_out
        dg = torch.empty_like(g_out)
        du = torch.empty_like(u_out)
        with torch.cuda.device(x_c.device):
            _shared_silu_mul_bwd_kernel[(triton.cdiv(n_act, block_act),)](
                g_out,
                u_out,
                d_act,
                dg,
                du,
                n_act,
                BLOCK=block_act,
                num_warps=4,
                num_stages=1,
            )
        del g_out, u_out, d_act
        if need_gate:
            d_gate = torch.mm(dg.t(), x_c).to(gate.dtype)
        if need_up:
            d_up = torch.mm(du.t(), x_c).to(up.dtype)
        if need_x:
            if dx is None:
                dx = torch.mm(dg, gate_b)
            else:
                torch.addmm(dx, dg, gate_b, out=dx)
            torch.addmm(dx, du, up_b, out=dx)
        del dg, du
    else:
        del d_down_out, g_out, u_out

    d_scalar = torch.mm(d_s_logit.t(), x_c).to(scalar.dtype) if need_scalar else None
    if need_x:
        if dx is not None:
            if hidden == 2048:
                block_c, block_r, add_stages = 2048, 8, 1
                grid_n = triton.cdiv(rows, block_r)
            else:
                block_c, block_r, add_stages = 512, 1, 2
                grid_n = rows * (hidden // block_c)
            with torch.cuda.device(x_c.device):
                _shared_add_scalar_dx_kernel[(grid_n,)](
                    dx,
                    d_s_logit,
                    scalar_b,
                    rows,
                    dx.stride(0),
                    d_s_logit.stride(0),
                    HIDDEN=hidden,
                    BLOCK_C=block_c,
                    BLOCK_R=block_r,
                    num_warps=4,
                    num_stages=add_stages,
                )
        else:
            dx = torch.mm(d_s_logit, scalar_b)
    return dx, d_gate, d_up, d_down, d_scalar


__all__ = [
    "_router_softmax_vjp_kernel",
    "_shared_add_scalar_dx_kernel",
    "_shared_scalar_gate_bwd_kernel",
    "_shared_silu_mul_bwd_kernel",
    "_shared_silu_mul_fwd_kernel",
    "router_softmax_vjp_sm100",
    "shared_expert_vjp_sm100",
]
