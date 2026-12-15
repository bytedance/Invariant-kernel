# Copyright (c) 2026 ByteDance Ltd. and/or its affiliates
# SPDX-License-Identifier: MIT

"""SM100 0-ULP forward and Gate 2 backward glue kernels for Gemma 4 26B-A4B SFT.

Every forward kernel reproduces the exact BF16 materialization boundaries and
ordered 1024-lane RMSNorm reductions of the unfused Gemma 4 rollout/training
graph (0 bit diffs). Backward kernels fuse multi-branch residual/norm/scale/RoPE
derivatives into deterministic non-atomic reductions with 64-bit (``tl.int64``)
row addressing safe through 320K+ tokens and zero intermediate ``[M, H]``
allocations.
"""

from __future__ import annotations

import torch
import triton
import triton.language as tl

from ..common.arch import is_sm100, sm_count

GEMMA4_GLUE_HIDDEN_SIZE = 2816


@triton.jit
def _g4_norm_sum_2816(v):
    """Exact 3x1024 ordered reduction matching ``_sm100_rms_norm_resident_fast``."""
    p = tl.sum(tl.reshape(v, (4, 1024)), 1)
    t = tl.full((1,), 0, tl.float32)
    for j in tl.static_range(3):
        t = t + tl.gather(p, tl.full((1,), j, tl.int32), 0)
    return tl.sum(t, 0)


# ============================================================================
# Region 1: Post-Attention 3-Branch Fanout (H = 2816)
#   post = post_attn_ln(attn_out)
#   rb = residual + post
#   dense_in  = pre_ffn_ln(rb)
#   router_in = (router_norm(rb) * root_size_bf16) * router_scale
#   expert_in = pre_ffn_ln_2(rb)
# ============================================================================


@triton.jit
def _g4_post_attn_rms_norm_fwd_kernel(
    X,
    R,
    W0,
    W1,
    W2,
    W3,
    ROOT,
    Y0,
    Y1,
    Y2,
    Y3,
    INV0,
    INV1,
    EPS0,
    EPS1,
    H: tl.constexpr,
    SAVE_INV: tl.constexpr,
):
    r = tl.program_id(0).to(tl.int64)
    c = tl.arange(0, 4096)
    ok = c < H
    off = r * H + c

    x = tl.load(X + off, mask=ok, other=0).to(tl.float32)
    inv0 = 1.0 / tl.sqrt(_g4_norm_sum_2816(x * x) / H + EPS0)
    w0 = tl.load(W0 + c, mask=ok, other=1, eviction_policy="evict_last").to(tl.float32)
    post = (x * inv0 * w0).to(tl.bfloat16).to(tl.float32)

    res = tl.load(R + off, mask=ok, other=0).to(tl.float32)
    rb = (res + post).to(tl.bfloat16)
    rf = rb.to(tl.float32)

    inv1 = 1.0 / tl.sqrt(_g4_norm_sum_2816(tl.where(ok, rf * rf, 0.0)) / H + EPS1)
    n = rf * inv1

    w1 = tl.load(W1 + c, mask=ok, other=1, eviction_policy="evict_last").to(tl.float32)
    w2 = tl.load(W2 + c, mask=ok, other=1, eviction_policy="evict_last").to(tl.float32)
    w3 = tl.load(W3 + c, mask=ok, other=1, eviction_policy="evict_last").to(tl.float32)
    root = tl.load(ROOT).to(tl.bfloat16).to(tl.float32)

    a = (n * w1).to(tl.bfloat16)
    r_n = n.to(tl.bfloat16).to(tl.float32)
    b = (r_n * root).to(tl.bfloat16)
    b = (b.to(tl.float32) * w2).to(tl.bfloat16)
    d = (n * w3).to(tl.bfloat16)

    tl.store(Y0 + off, rb, mask=ok)
    tl.store(Y1 + off, a, mask=ok)
    tl.store(Y2 + off, b, mask=ok)
    tl.store(Y3 + off, d, mask=ok)
    if SAVE_INV:
        tl.store(INV0 + r, inv0)
        tl.store(INV1 + r, inv1)


@triton.jit(do_not_specialize=["rows"])
def _g4_post_attn_rms_norm_bwd_stage1(
    X,
    RB,
    W0,
    W1,
    W2,
    W3,
    ROOT,
    INV0,
    INV1,
    G0,
    G1,
    G2,
    G3,
    DX,
    DR,
    PARTIAL_W,
    rows,
    H: tl.constexpr,
    HAS_G0: tl.constexpr,
    HAS_G1: tl.constexpr,
    HAS_G2: tl.constexpr,
    HAS_G3: tl.constexpr,
    NEED_DX: tl.constexpr,
    NEED_DR: tl.constexpr,
    NEED_DW0: tl.constexpr,
    NEED_DW1: tl.constexpr,
    NEED_DW2: tl.constexpr,
    NEED_DW3: tl.constexpr,
):
    pid = tl.program_id(0).to(tl.int64)
    num_ctas = tl.num_programs(0).to(tl.int64)
    z64 = tl.zeros((), dtype=tl.int64)
    rows_i64 = rows + z64
    c = tl.arange(0, 4096)
    ok = c < H

    # Load 1D weights on-demand from L1 cache inside the loop rather than keeping
    # all four 4096-FP32 vectors live alongside dw0..dw3 accumulators.
    root = tl.load(ROOT).to(tl.bfloat16).to(tl.float32)

    dw0_acc = tl.zeros((4096,), dtype=tl.float32)
    dw1_acc = tl.zeros((4096,), dtype=tl.float32)
    dw2_acc = tl.zeros((4096,), dtype=tl.float32)
    dw3_acc = tl.zeros((4096,), dtype=tl.float32)

    rows_per_cta = (rows_i64 + num_ctas - 1) // num_ctas
    row_start = pid * rows_per_cta
    row_end = tl.minimum(row_start + rows_per_cta, rows_i64)

    for r in range(row_start, row_end):
        off = r * H + c
        rb = tl.load(RB + off, mask=ok, other=0).to(tl.float32)
        inv1 = tl.load(INV1 + r)
        norm_rb = rb * inv1

        gn_total = tl.zeros((4096,), dtype=tl.float32)
        if HAS_G1:
            g1 = tl.load(G1 + off, mask=ok, other=0).to(tl.float32)
            if NEED_DW1:
                dw1_acc += g1 * norm_rb
            w1 = tl.load(W1 + c, mask=ok, other=1, eviction_policy="evict_last").to(tl.bfloat16).to(tl.float32)
            gn_total += g1 * w1
        if HAS_G2:
            g2 = tl.load(G2 + off, mask=ok, other=0).to(tl.float32)
            if NEED_DW2:
                r_tmp = (norm_rb.to(tl.bfloat16).to(tl.float32) * root).to(tl.bfloat16).to(tl.float32)
                dw2_acc += g2 * r_tmp
            w2 = tl.load(W2 + c, mask=ok, other=1, eviction_policy="evict_last").to(tl.bfloat16).to(tl.float32)
            g_tmp = (g2 * w2).to(tl.bfloat16).to(tl.float32)
            g_rn = (g_tmp * root).to(tl.bfloat16).to(tl.float32)
            gn_total += g_rn
        if HAS_G3:
            g3 = tl.load(G3 + off, mask=ok, other=0).to(tl.float32)
            if NEED_DW3:
                dw3_acc += g3 * norm_rb
            w3 = tl.load(W3 + c, mask=ok, other=1, eviction_policy="evict_last").to(tl.bfloat16).to(tl.float32)
            gn_total += g3 * w3

        if HAS_G1 or HAS_G2 or HAS_G3:
            proj1 = tl.sum(tl.where(ok, gn_total * rb, 0.0), 0) / H
            d_rb = inv1 * (gn_total - rb * (inv1 * inv1 * proj1))
        else:
            d_rb = tl.zeros((4096,), dtype=tl.float32)

        if HAS_G0:
            d_rb = d_rb + tl.load(G0 + off, mask=ok, other=0).to(tl.float32)

        d_rb_bf16 = d_rb.to(tl.bfloat16)
        if NEED_DR:
            tl.store(DR + off, d_rb_bf16, mask=ok)

        if NEED_DX or NEED_DW0:
            d_post = d_rb_bf16.to(tl.float32)
            x0 = tl.load(X + off, mask=ok, other=0).to(tl.float32)
            inv0 = tl.load(INV0 + r)
            if NEED_DW0:
                dw0_acc += d_post * (x0 * inv0)
            if NEED_DX:
                w0 = tl.load(W0 + c, mask=ok, other=1, eviction_policy="evict_last").to(tl.bfloat16).to(tl.float32)
                gn0 = d_post * w0
                proj0 = tl.sum(tl.where(ok, gn0 * x0, 0.0), 0) / H
                dx_val = inv0 * (gn0 - x0 * (inv0 * inv0 * proj0))
                tl.store(DX + off, dx_val.to(tl.bfloat16), mask=ok)

    base = pid * (4 * H)
    if NEED_DW0:
        tl.store(PARTIAL_W + base + 0 * H + c, dw0_acc, mask=ok)
    if NEED_DW1:
        tl.store(PARTIAL_W + base + 1 * H + c, dw1_acc, mask=ok)
    if NEED_DW2:
        tl.store(PARTIAL_W + base + 2 * H + c, dw2_acc, mask=ok)
    if NEED_DW3:
        tl.store(PARTIAL_W + base + 3 * H + c, dw3_acc, mask=ok)


@triton.jit(do_not_specialize=["num_ctas"])
def _g4_reduce_rms_norm_weight_partials_kernel(
    PARTIAL_W,
    OUT,
    num_ctas,
    num_weights: tl.constexpr,
    weight_slot: tl.constexpr,
    H: tl.constexpr,
    BLOCK_H: tl.constexpr,
    ROUND_BF16: tl.constexpr,
):
    col = tl.program_id(0).to(tl.int64) * BLOCK_H + tl.arange(0, BLOCK_H).to(tl.int64)
    ok = col < H
    acc = tl.zeros((BLOCK_H,), dtype=tl.float32)
    stride = num_weights * H
    slot_off = weight_slot * H
    z64 = tl.zeros((), dtype=tl.int64)
    for cta in range(0, num_ctas):
        acc += tl.load(PARTIAL_W + (cta + z64) * stride + slot_off + col, mask=ok, other=0.0)
    if ROUND_BF16:
        acc = acc.to(tl.bfloat16).to(tl.float32)
    tl.store(OUT + col, acc, mask=ok)


def _reduce_partial_weight(
    partial_w: torch.Tensor,
    num_ctas: int,
    num_weights: int,
    slot: int,
    width: int,
    out_dtype: torch.dtype,
    *,
    round_bf16: bool = True,
) -> torch.Tensor:
    out = torch.empty((width,), device=partial_w.device, dtype=out_dtype)
    block_h = 128
    _g4_reduce_rms_norm_weight_partials_kernel[(triton.cdiv(width, block_h),)](
        partial_w,
        out,
        num_ctas,
        num_weights,
        slot,
        width,
        block_h,
        round_bf16,
        num_warps=4,
    )
    return out


def gemma4_post_attention_region_fwd(
    attn_out: torch.Tensor,
    residual: torch.Tensor,
    w_post_attn: torch.Tensor,
    w_pre_ffn: torch.Tensor,
    w_router_scale: torch.Tensor,
    w_pre_ffn_2: torch.Tensor,
    root_size_bf16: torch.Tensor,
    *,
    eps_post_attn: float = 1e-6,
    eps_pre_ffn: float = 1e-6,
    save_inv: bool = True,
) -> tuple[
    torch.Tensor,
    torch.Tensor,
    torch.Tensor,
    torch.Tensor,
    torch.Tensor | None,
    torch.Tensor | None,
]:
    """Run exact 0-ULP Gemma 4 post-attention 3-branch fanout in 1 launch."""
    if not attn_out.is_cuda or not is_sm100(attn_out.device):
        raise RuntimeError("Gemma 4 SFT post-attention glue requires SM100 CUDA")
    if attn_out.dtype is not torch.bfloat16 or residual.dtype is not torch.bfloat16:
        raise ValueError("Gemma 4 SFT post-attention glue requires BF16 activations")
    if attn_out.shape != residual.shape or attn_out.shape[-1] != GEMMA4_GLUE_HIDDEN_SIZE:
        raise ValueError(
            f"Gemma 4 SFT post-attention glue requires matching [..., {GEMMA4_GLUE_HIDDEN_SIZE}] inputs"
        )

    orig_shape = attn_out.shape
    x_2d = attn_out.reshape(-1, GEMMA4_GLUE_HIDDEN_SIZE).contiguous()
    r_2d = residual.reshape(-1, GEMMA4_GLUE_HIDDEN_SIZE).contiguous()
    rows = x_2d.shape[0]
    w0 = w_post_attn.to(device=x_2d.device, dtype=torch.bfloat16).contiguous()
    w1 = w_pre_ffn.to(device=x_2d.device, dtype=torch.bfloat16).contiguous()
    w2 = w_router_scale.to(device=x_2d.device, dtype=torch.bfloat16).contiguous()
    w3 = w_pre_ffn_2.to(device=x_2d.device, dtype=torch.bfloat16).contiguous()
    root_c = root_size_bf16.to(device=x_2d.device, dtype=torch.bfloat16).contiguous()

    y0 = torch.empty_like(x_2d)
    y1 = torch.empty_like(x_2d)
    y2 = torch.empty_like(x_2d)
    y3 = torch.empty_like(x_2d)
    inv0 = torch.empty((rows,), device=x_2d.device, dtype=torch.float32) if save_inv else None
    inv1 = torch.empty((rows,), device=x_2d.device, dtype=torch.float32) if save_inv else None

    if rows > 0:
        dummy_inv = inv0 if save_inv else y0
        with torch.cuda.device(x_2d.device):
            _g4_post_attn_rms_norm_fwd_kernel[(rows,)](
                x_2d,
                r_2d,
                w0,
                w1,
                w2,
                w3,
                root_c,
                y0,
                y1,
                y2,
                y3,
                dummy_inv,
                inv1 if save_inv else y0,
                float(eps_post_attn),
                float(eps_pre_ffn),
                GEMMA4_GLUE_HIDDEN_SIZE,
                save_inv,
                num_warps=4,
            )
    return (
        y0.view(orig_shape),
        y1.view(orig_shape),
        y2,  # router_in is already 2D [M, 2816]
        y3,  # expert_in is already 2D [M, 2816]
        inv0,
        inv1,
    )


def gemma4_post_attention_region_bwd(
    attn_out: torch.Tensor,
    rb: torch.Tensor,
    w_post_attn: torch.Tensor,
    w_pre_ffn: torch.Tensor,
    w_router_scale: torch.Tensor,
    w_pre_ffn_2: torch.Tensor,
    root_size_bf16: torch.Tensor,
    inv0: torch.Tensor,
    inv1: torch.Tensor,
    grad_rb: torch.Tensor | None,
    grad_dense_in: torch.Tensor | None,
    grad_router_in: torch.Tensor | None,
    grad_expert_in: torch.Tensor | None,
    needs: tuple[bool, bool, bool, bool, bool, bool],
) -> tuple[
    torch.Tensor | None,
    torch.Tensor | None,
    torch.Tensor | None,
    torch.Tensor | None,
    torch.Tensor | None,
    torch.Tensor | None,
]:
    """Fused deterministic Gate 2 backward for Gemma 4 post-attention 3-branch fanout."""
    need_dx, need_dr, need_dw0, need_dw1, need_dw2, need_dw3 = needs
    if not any(needs) or all(
        g is None for g in (grad_rb, grad_dense_in, grad_router_in, grad_expert_in)
    ):
        return (None,) * 6

    orig_shape = attn_out.shape
    x_2d = attn_out.reshape(-1, GEMMA4_GLUE_HIDDEN_SIZE).contiguous()
    rb_2d = rb.reshape(-1, GEMMA4_GLUE_HIDDEN_SIZE).contiguous()
    rows = x_2d.shape[0]
    if rows == 0:
        return (
            torch.empty(orig_shape, device=x_2d.device, dtype=x_2d.dtype) if need_dx else None,
            torch.empty(orig_shape, device=x_2d.device, dtype=x_2d.dtype) if need_dr else None,
            torch.zeros_like(w_post_attn) if need_dw0 else None,
            torch.zeros_like(w_pre_ffn) if need_dw1 else None,
            torch.zeros_like(w_router_scale) if need_dw2 else None,
            torch.zeros_like(w_pre_ffn_2) if need_dw3 else None,
        )

    def _prep_grad(g: torch.Tensor | None) -> tuple[torch.Tensor, bool]:
        if g is None:
            return x_2d, False
        return g.reshape(rows, GEMMA4_GLUE_HIDDEN_SIZE).to(torch.bfloat16).contiguous(), True

    g0, has_g0 = _prep_grad(grad_rb)
    g1, has_g1 = _prep_grad(grad_dense_in)
    g2, has_g2 = _prep_grad(grad_router_in)
    g3, has_g3 = _prep_grad(grad_expert_in)

    dx = torch.empty_like(x_2d) if need_dx else x_2d
    dr = torch.empty_like(x_2d) if need_dr else x_2d
    num_ctas = min(rows, max(1, sm_count(x_2d.device) * 4))
    any_dw = need_dw0 or need_dw1 or need_dw2 or need_dw3
    partial_w = (
        torch.empty((num_ctas, 4, GEMMA4_GLUE_HIDDEN_SIZE), device=x_2d.device, dtype=torch.float32)
        if any_dw
        else x_2d
    )

    with torch.cuda.device(x_2d.device):
        _g4_post_attn_rms_norm_bwd_stage1[(num_ctas,)](
            x_2d,
            rb_2d,
            w_post_attn.contiguous(),
            w_pre_ffn.contiguous(),
            w_router_scale.contiguous(),
            w_pre_ffn_2.contiguous(),
            root_size_bf16.contiguous(),
            inv0,
            inv1,
            g0,
            g1,
            g2,
            g3,
            dx,
            dr,
            partial_w,
            rows,
            GEMMA4_GLUE_HIDDEN_SIZE,
            has_g0,
            has_g1,
            has_g2,
            has_g3,
            need_dx,
            need_dr,
            need_dw0,
            need_dw1,
            need_dw2,
            need_dw3,
            num_warps=4,
        )
        dw0 = (
            _reduce_partial_weight(partial_w, num_ctas, 4, 0, GEMMA4_GLUE_HIDDEN_SIZE, w_post_attn.dtype)
            if need_dw0
            else None
        )
        dw1 = (
            _reduce_partial_weight(partial_w, num_ctas, 4, 1, GEMMA4_GLUE_HIDDEN_SIZE, w_pre_ffn.dtype)
            if need_dw1
            else None
        )
        dw2 = (
            _reduce_partial_weight(partial_w, num_ctas, 4, 2, GEMMA4_GLUE_HIDDEN_SIZE, w_router_scale.dtype)
            if need_dw2
            else None
        )
        dw3 = (
            _reduce_partial_weight(partial_w, num_ctas, 4, 3, GEMMA4_GLUE_HIDDEN_SIZE, w_pre_ffn_2.dtype)
            if need_dw3
            else None
        )

    return (
        dx.view(orig_shape) if need_dx else None,
        dr.view(orig_shape) if need_dr else None,
        dw0,
        dw1,
        dw2,
        dw3,
    )


# ============================================================================
# Region 2: FFN + Expert Tail (H = 2816)
#   nx = post_ffn_ln_1(dense_out)
#   nz = post_ffn_ln_2(expert_out)
#   combined = nx + nz
#   nf = post_ffn_ln(combined)
#   y = (residual + nf) * layer_scalar
# ============================================================================


@triton.jit
def _g4_ffn_tail_rms_norm_fwd_kernel(
    X,
    WX,
    Z,
    WZ,
    WF,
    R,
    SC,
    Y,
    INVX,
    INVZ,
    INVC,
    E0,
    E1,
    E2,
    H: tl.constexpr,
    SAVE_INV: tl.constexpr,
):
    r = tl.program_id(0).to(tl.int64)
    c = tl.arange(0, 4096)
    ok = c < H
    off = r * H + c

    x = tl.load(X + off, mask=ok, other=0).to(tl.float32)
    z = tl.load(Z + off, mask=ok, other=0).to(tl.float32)
    ix = 1.0 / tl.sqrt(_g4_norm_sum_2816(x * x) / H + E0)
    iz = 1.0 / tl.sqrt(_g4_norm_sum_2816(z * z) / H + E1)

    wx = tl.load(WX + c, mask=ok, other=1, eviction_policy="evict_last").to(tl.float32)
    wz = tl.load(WZ + c, mask=ok, other=1, eviction_policy="evict_last").to(tl.float32)
    wf = tl.load(WF + c, mask=ok, other=1, eviction_policy="evict_last").to(tl.float32)

    nx = (x * ix * wx).to(tl.bfloat16)
    nz = (z * iz * wz).to(tl.bfloat16)
    comb = (nx.to(tl.float32) + nz.to(tl.float32)).to(tl.bfloat16).to(tl.float32)

    ic = 1.0 / tl.sqrt(_g4_norm_sum_2816(tl.where(ok, comb * comb, 0.0)) / H + E2)
    nf = (comb * ic * wf).to(tl.bfloat16).to(tl.float32)
    res = tl.load(R + off, mask=ok, other=0).to(tl.float32)
    # Preserve exact precision of SC (BF16 or FP32 under FSDP2 output_dtype=bf16).
    sc = tl.load(SC).to(tl.float32)
    y = ((res + nf).to(tl.bfloat16).to(tl.float32) * sc).to(tl.bfloat16)

    tl.store(Y + off, y, mask=ok)
    if SAVE_INV:
        tl.store(INVX + r, ix)
        tl.store(INVZ + r, iz)
        tl.store(INVC + r, ic)


@triton.jit(do_not_specialize=["rows"])
def _g4_ffn_tail_rms_norm_bwd_stage1(
    X,
    WX,
    Z,
    WZ,
    WF,
    R,
    SC,
    INVX,
    INVZ,
    INVC,
    GO,
    DX,
    DZ,
    DR,
    PARTIAL_W,
    PARTIAL_SC,
    rows,
    H: tl.constexpr,
    NEED_DX: tl.constexpr,
    NEED_DZ: tl.constexpr,
    NEED_DR: tl.constexpr,
    NEED_DWX: tl.constexpr,
    NEED_DWZ: tl.constexpr,
    NEED_DWF: tl.constexpr,
    NEED_DSC: tl.constexpr,
):
    pid = tl.program_id(0).to(tl.int64)
    num_ctas = tl.num_programs(0).to(tl.int64)
    z64 = tl.zeros((), dtype=tl.int64)
    rows_i64 = rows + z64
    c = tl.arange(0, 4096)
    ok = c < H

    sc = tl.load(SC).to(tl.float32)

    dwx_acc = tl.zeros((4096,), dtype=tl.float32)
    dwz_acc = tl.zeros((4096,), dtype=tl.float32)
    dwf_acc = tl.zeros((4096,), dtype=tl.float32)
    dsc_acc = tl.zeros((), dtype=tl.float32)

    rows_per_cta = (rows_i64 + num_ctas - 1) // num_ctas
    row_start = pid * rows_per_cta
    row_end = tl.minimum(row_start + rows_per_cta, rows_i64)

    for r in range(row_start, row_end):
        off = r * H + c
        go = tl.load(GO + off, mask=ok, other=0).to(tl.float32)
        d_added_bf16 = (go * sc).to(tl.bfloat16)
        if NEED_DR:
            tl.store(DR + off, d_added_bf16, mask=ok)
        d_added = d_added_bf16.to(tl.float32)

        x = tl.load(X + off, mask=ok, other=0).to(tl.float32)
        ix = tl.load(INVX + r)
        norm_x = x * ix
        wx = tl.load(WX + c, mask=ok, other=1, eviction_policy="evict_last").to(tl.bfloat16).to(tl.float32)
        nx = (norm_x * wx).to(tl.bfloat16).to(tl.float32)

        z = tl.load(Z + off, mask=ok, other=0).to(tl.float32)
        iz = tl.load(INVZ + r)
        norm_z = z * iz
        wz = tl.load(WZ + c, mask=ok, other=1, eviction_policy="evict_last").to(tl.bfloat16).to(tl.float32)
        nz = (norm_z * wz).to(tl.bfloat16).to(tl.float32)

        comb = (nx + nz).to(tl.bfloat16).to(tl.float32)
        ic = tl.load(INVC + r)
        norm_c = comb * ic

        wf = tl.load(WF + c, mask=ok, other=1, eviction_policy="evict_last").to(tl.bfloat16).to(tl.float32)
        if NEED_DSC:
            nf = (norm_c * wf).to(tl.bfloat16).to(tl.float32)
            res = tl.load(R + off, mask=ok, other=0).to(tl.float32)
            added = (res + nf).to(tl.bfloat16).to(tl.float32)
            dsc_acc += tl.sum(tl.where(ok, go * added, 0.0), 0)

        if NEED_DWF:
            dwf_acc += d_added * norm_c

        if NEED_DX or NEED_DZ or NEED_DWX or NEED_DWZ:
            gn_c = d_added * wf
            proj_c = tl.sum(tl.where(ok, gn_c * comb, 0.0), 0) / H
            d_comb = (ic * (gn_c - comb * (ic * ic * proj_c))).to(tl.bfloat16).to(tl.float32)

            if NEED_DWX:
                dwx_acc += d_comb * norm_x
            if NEED_DX:
                gn_x = d_comb * wx
                proj_x = tl.sum(tl.where(ok, gn_x * x, 0.0), 0) / H
                dx_val = ix * (gn_x - x * (ix * ix * proj_x))
                tl.store(DX + off, dx_val.to(tl.bfloat16), mask=ok)

            if NEED_DWZ:
                dwz_acc += d_comb * norm_z
            if NEED_DZ:
                gn_z = d_comb * wz
                proj_z = tl.sum(tl.where(ok, gn_z * z, 0.0), 0) / H
                dz_val = iz * (gn_z - z * (iz * iz * proj_z))
                tl.store(DZ + off, dz_val.to(tl.bfloat16), mask=ok)

    base = pid * (3 * H)
    if NEED_DWX:
        tl.store(PARTIAL_W + base + 0 * H + c, dwx_acc, mask=ok)
    if NEED_DWZ:
        tl.store(PARTIAL_W + base + 1 * H + c, dwz_acc, mask=ok)
    if NEED_DWF:
        tl.store(PARTIAL_W + base + 2 * H + c, dwf_acc, mask=ok)
    if NEED_DSC:
        tl.store(PARTIAL_SC + pid, dsc_acc)


def gemma4_moe_tail_fwd(
    dense_out: torch.Tensor,
    expert_out: torch.Tensor,
    residual: torch.Tensor,
    w_dense: torch.Tensor,
    w_moe: torch.Tensor,
    w_final: torch.Tensor,
    layer_scalar: torch.Tensor,
    *,
    eps_dense: float = 1e-6,
    eps_moe: float = 1e-6,
    eps_final: float = 1e-6,
    save_inv: bool = True,
) -> tuple[torch.Tensor, torch.Tensor | None, torch.Tensor | None, torch.Tensor | None]:
    """Run exact 0-ULP Gemma 4 MoE+dense tail in 1 launch."""
    if not dense_out.is_cuda or not is_sm100(dense_out.device):
        raise RuntimeError("Gemma 4 SFT MoE tail glue requires SM100 CUDA")
    if (
        dense_out.dtype is not torch.bfloat16
        or expert_out.dtype is not torch.bfloat16
        or residual.dtype is not torch.bfloat16
    ):
        raise ValueError("Gemma 4 SFT MoE tail glue requires BF16 activations")
    if (
        dense_out.shape != residual.shape
        or expert_out.numel() != dense_out.numel()
        or dense_out.shape[-1] != GEMMA4_GLUE_HIDDEN_SIZE
    ):
        raise ValueError(
            f"Gemma 4 SFT MoE tail glue requires matching [..., {GEMMA4_GLUE_HIDDEN_SIZE}] inputs"
        )
    if layer_scalar.dtype not in (torch.bfloat16, torch.float32) or layer_scalar.numel() != 1:
        raise ValueError("Gemma 4 SFT MoE tail glue requires 1-element BF16/FP32 layer_scalar")

    orig_shape = dense_out.shape
    x_2d = dense_out.reshape(-1, GEMMA4_GLUE_HIDDEN_SIZE).contiguous()
    z_2d = expert_out.reshape(-1, GEMMA4_GLUE_HIDDEN_SIZE).contiguous()
    r_2d = residual.reshape(-1, GEMMA4_GLUE_HIDDEN_SIZE).contiguous()
    rows = x_2d.shape[0]
    wx = w_dense.to(device=x_2d.device, dtype=torch.bfloat16).contiguous()
    wz = w_moe.to(device=x_2d.device, dtype=torch.bfloat16).contiguous()
    wf = w_final.to(device=x_2d.device, dtype=torch.bfloat16).contiguous()
    sc = layer_scalar.to(device=x_2d.device).contiguous()

    y = torch.empty_like(x_2d)
    inv_x = torch.empty((rows,), device=x_2d.device, dtype=torch.float32) if save_inv else None
    inv_z = torch.empty((rows,), device=x_2d.device, dtype=torch.float32) if save_inv else None
    inv_c = torch.empty((rows,), device=x_2d.device, dtype=torch.float32) if save_inv else None

    if rows > 0:
        with torch.cuda.device(x_2d.device):
            _g4_ffn_tail_rms_norm_fwd_kernel[(rows,)](
                x_2d,
                wx,
                z_2d,
                wz,
                wf,
                r_2d,
                sc,
                y,
                inv_x if save_inv else y,
                inv_z if save_inv else y,
                inv_c if save_inv else y,
                float(eps_dense),
                float(eps_moe),
                float(eps_final),
                GEMMA4_GLUE_HIDDEN_SIZE,
                save_inv,
                num_warps=4,
            )
    return y.view(orig_shape), inv_x, inv_z, inv_c


def gemma4_moe_tail_bwd(
    dense_out: torch.Tensor,
    expert_out: torch.Tensor,
    residual: torch.Tensor,
    w_dense: torch.Tensor,
    w_moe: torch.Tensor,
    w_final: torch.Tensor,
    layer_scalar: torch.Tensor,
    inv_x: torch.Tensor,
    inv_z: torch.Tensor,
    inv_c: torch.Tensor,
    grad_out: torch.Tensor,
    needs: tuple[bool, bool, bool, bool, bool, bool, bool],
) -> tuple[
    torch.Tensor | None,
    torch.Tensor | None,
    torch.Tensor | None,
    torch.Tensor | None,
    torch.Tensor | None,
    torch.Tensor | None,
    torch.Tensor | None,
]:
    """Fused deterministic Gate 2 backward for Gemma 4 MoE+dense tail."""
    need_dx, need_dz, need_dr, need_dwx, need_dwz, need_dwf, need_dsc = needs
    if not any(needs):
        return (None,) * 7

    dense_shape = dense_out.shape
    expert_shape = expert_out.shape
    res_shape = residual.shape
    x_2d = dense_out.reshape(-1, GEMMA4_GLUE_HIDDEN_SIZE).contiguous()
    z_2d = expert_out.reshape(-1, GEMMA4_GLUE_HIDDEN_SIZE).contiguous()
    r_2d = residual.reshape(-1, GEMMA4_GLUE_HIDDEN_SIZE).contiguous()
    go_2d = grad_out.reshape(-1, GEMMA4_GLUE_HIDDEN_SIZE).to(torch.bfloat16).contiguous()
    rows = x_2d.shape[0]
    if rows == 0:
        return (
            torch.empty(dense_shape, device=x_2d.device, dtype=x_2d.dtype) if need_dx else None,
            torch.empty(expert_shape, device=x_2d.device, dtype=x_2d.dtype) if need_dz else None,
            torch.empty(res_shape, device=x_2d.device, dtype=x_2d.dtype) if need_dr else None,
            torch.zeros_like(w_dense) if need_dwx else None,
            torch.zeros_like(w_moe) if need_dwz else None,
            torch.zeros_like(w_final) if need_dwf else None,
            torch.zeros_like(layer_scalar) if need_dsc else None,
        )

    dx = torch.empty_like(x_2d) if need_dx else x_2d
    dz = torch.empty_like(x_2d) if need_dz else x_2d
    dr = torch.empty_like(x_2d) if need_dr else x_2d
    num_ctas = min(rows, max(1, sm_count(x_2d.device) * 4))
    any_dw = need_dwx or need_dwz or need_dwf
    partial_w = (
        torch.empty((num_ctas, 3, GEMMA4_GLUE_HIDDEN_SIZE), device=x_2d.device, dtype=torch.float32)
        if any_dw
        else x_2d
    )
    partial_sc = (
        torch.empty((num_ctas,), device=x_2d.device, dtype=torch.float32)
        if need_dsc
        else x_2d
    )

    with torch.cuda.device(x_2d.device):
        _g4_ffn_tail_rms_norm_bwd_stage1[(num_ctas,)](
            x_2d,
            w_dense.contiguous(),
            z_2d,
            w_moe.contiguous(),
            w_final.contiguous(),
            r_2d,
            layer_scalar.contiguous(),
            inv_x,
            inv_z,
            inv_c,
            go_2d,
            dx,
            dz,
            dr,
            partial_w,
            partial_sc,
            rows,
            GEMMA4_GLUE_HIDDEN_SIZE,
            need_dx,
            need_dz,
            need_dr,
            need_dwx,
            need_dwz,
            need_dwf,
            need_dsc,
            num_warps=4,
        )
        dwx = (
            _reduce_partial_weight(partial_w, num_ctas, 3, 0, GEMMA4_GLUE_HIDDEN_SIZE, w_dense.dtype)
            if need_dwx
            else None
        )
        dwz = (
            _reduce_partial_weight(partial_w, num_ctas, 3, 1, GEMMA4_GLUE_HIDDEN_SIZE, w_moe.dtype)
            if need_dwz
            else None
        )
        dwf = (
            _reduce_partial_weight(partial_w, num_ctas, 3, 2, GEMMA4_GLUE_HIDDEN_SIZE, w_final.dtype)
            if need_dwf
            else None
        )
        dsc = (
            partial_sc.sum().to(torch.bfloat16).to(layer_scalar.dtype).reshape(layer_scalar.shape)
            if need_dsc
            else None
        )

    return (
        dx.view(dense_shape) if need_dx else None,
        dz.view(expert_shape) if need_dz else None,
        dr.view(res_shape) if need_dr else None,
        dwx,
        dwz,
        dwf,
        dsc,
    )


# ============================================================================
# Region 3: Fused Q/K RMSNorm + DirectRoPE, Full-Attn K==V Fused Norm+RoPE,
#           and Zero-Copy Strided Unweighted V-Norm Backward (D in {256, 512})
# ============================================================================


@triton.jit(do_not_specialize=["rows", "tokens"])
def _g4_rms_norm_rope_fwd_kernel(
    X,
    W,
    COS,
    SIN,
    CACHE,
    Y,
    YV,
    INV,
    rows,
    tokens,
    COS_BATCH,
    COS_TOKEN,
    COS_COL,
    SIN_BATCH,
    SIN_TOKEN,
    SIN_COL,
    EPS,
    HEADS: tl.constexpr,
    DIM: tl.constexpr,
    HALF: tl.constexpr,
    BLOCK_R: tl.constexpr,
    COS_BROADCAST_BATCH: tl.constexpr,
    SAVE_CACHE: tl.constexpr,
    SAVE_INV: tl.constexpr,
    EMIT_V: tl.constexpr,
):
    pid = tl.program_id(0).to(tl.int64)
    z64 = tl.zeros((), dtype=tl.int64)
    rows_i64 = rows + z64
    tokens_i64 = tokens + z64
    r = pid * BLOCK_R + tl.arange(0, BLOCK_R).to(tl.int64)
    r_ok = r < rows_i64
    c = tl.arange(0, DIM)
    h_cols = tl.arange(0, HALF)

    # Full-row [BLOCK_R, DIM] load matches _sm100_rms_norm_block_2d_direct reduction tree.
    x_offs = r[:, None] * DIM + c[None, :]
    v = tl.load(X + x_offs, mask=r_ok[:, None], other=0).to(tl.float32)
    w2d = tl.load(W + tl.broadcast_to(c[None, :], (BLOCK_R, DIM)), eviction_policy="evict_last").to(tl.float32)

    total = tl.sum(v * v, axis=1)
    inv = 1.0 / tl.sqrt(total / DIM + EPS)
    if SAVE_INV:
        tl.store(INV + r, inv, mask=r_ok)

    v_norm = v * inv[:, None]
    if EMIT_V:
        tl.store(YV + x_offs, v_norm.to(tl.bfloat16), mask=r_ok[:, None])

    normed = (v_norm * w2d).to(tl.bfloat16)
    # Split [BLOCK_R, 2, HALF] -> (x0, x1) of shape [BLOCK_R, HALF] in registers.
    x0_b, x1_b = tl.split(tl.permute(tl.reshape(normed, (BLOCK_R, 2, HALF)), (0, 2, 1)))
    x0 = x0_b.to(tl.float32)
    x1 = x1_b.to(tl.float32)

    tok = r // HEADS
    head = r % HEADS
    batch = tok // tokens_i64
    pos = tok % tokens_i64

    if COS_BROADCAST_BATCH:
        cos_offs = (
            pos[:, None] * (COS_TOKEN + z64)
            + h_cols[None, :].to(tl.int64) * (COS_COL + z64)
        )
        sin_offs = (
            pos[:, None] * (SIN_TOKEN + z64)
            + h_cols[None, :].to(tl.int64) * (SIN_COL + z64)
        )
    else:
        cos_offs = (
            batch[:, None] * (COS_BATCH + z64)
            + pos[:, None] * (COS_TOKEN + z64)
            + h_cols[None, :].to(tl.int64) * (COS_COL + z64)
        )
        sin_offs = (
            batch[:, None] * (SIN_BATCH + z64)
            + pos[:, None] * (SIN_TOKEN + z64)
            + h_cols[None, :].to(tl.int64) * (SIN_COL + z64)
        )
    cos = tl.load(COS + cos_offs, mask=r_ok[:, None], other=0).to(tl.float32)
    sin = tl.load(SIN + sin_offs, mask=r_ok[:, None], other=0).to(tl.float32)

    if SAVE_CACHE:
        cache_row = pos if COS_BROADCAST_BATCH else tok
        save_row = (r_ok & (batch == 0) & (head == 0)) if COS_BROADCAST_BATCH else (r_ok & (head == 0))
        tl.store(CACHE + cache_row[:, None] * DIM + h_cols[None, :], cos.to(tl.bfloat16), mask=save_row[:, None])
        tl.store(CACHE + cache_row[:, None] * DIM + HALF + h_cols[None, :], sin.to(tl.bfloat16), mask=save_row[:, None])

    # Exact RoPE expression with enable_fp_fusion=True matching direct.py.
    ox = x0 * cos - x1 * sin
    oy = x1 * cos + x0 * sin
    out_base = r[:, None] * DIM + h_cols[None, :]
    tl.store(Y + out_base, ox.to(tl.bfloat16), mask=r_ok[:, None])
    tl.store(Y + out_base + HALF, oy.to(tl.bfloat16), mask=r_ok[:, None])


@triton.jit(do_not_specialize=["tokens", "tiles_per_bh"])
def _g4_rms_norm_rope_bwd_stage1(
    X,
    W,
    CACHE,
    INV,
    GO,
    GV,
    DX,
    PARTIAL_W,
    tokens,
    tiles_per_bh,
    GO_BATCH,
    GO_TOKEN,
    GO_HEAD,
    GV_BATCH,
    GV_TOKEN,
    GV_HEAD,
    HEADS: tl.constexpr,
    DIM: tl.constexpr,
    HALF: tl.constexpr,
    COS_BROADCAST_BATCH: tl.constexpr,
    HAS_GO: tl.constexpr,
    HAS_GV: tl.constexpr,
    NEED_DX: tl.constexpr,
    NEED_DW: tl.constexpr,
):
    # Each CTA owns a contiguous token slice for one (batch, head), making
    # transposed [B, H, S, D] grad_output/grad_v reads and cos/sin cache reads
    # 100% sequential along S while keeping register footprint tiny (1-row loop).
    pid = tl.program_id(0).to(tl.int64)
    z64 = tl.zeros((), dtype=tl.int64)
    tokens_i64 = tokens + z64
    tpbh = tiles_per_bh + z64
    bh = pid // tpbh
    tile = pid % tpbh
    b = bh // HEADS
    h = bh % HEADS

    chunk = (tokens_i64 + tpbh - 1) // tpbh
    t0 = tile * chunk
    t1 = tl.minimum(t0 + chunk, tokens_i64)

    hc = tl.arange(0, HALF)
    w0 = tl.load(W + hc, eviction_policy="evict_last").to(tl.bfloat16).to(tl.float32)
    w1 = tl.load(W + HALF + hc, eviction_policy="evict_last").to(tl.bfloat16).to(tl.float32)
    dw0 = tl.zeros((HALF,), dtype=tl.float32)
    dw1 = tl.zeros((HALF,), dtype=tl.float32)

    go_bh_base = b * (GO_BATCH + z64) + h * (GO_HEAD + z64)
    go_ts = GO_TOKEN + z64
    gv_bh_base = b * (GV_BATCH + z64) + h * (GV_HEAD + z64)
    gv_ts = GV_TOKEN + z64
    x_bh_base = (b * tokens_i64 * HEADS + h) * DIM
    x_ts = HEADS * DIM
    inv_bh_base = b * tokens_i64 * HEADS + h

    for t in range(t0, t1):
        x_off = x_bh_base + t * x_ts + hc
        x0 = tl.load(X + x_off).to(tl.float32)
        x1 = tl.load(X + x_off + HALF).to(tl.float32)
        inv = tl.load(INV + inv_bh_base + t * HEADS)

        gn0 = tl.zeros((HALF,), dtype=tl.float32)
        gn1 = tl.zeros((HALF,), dtype=tl.float32)

        if HAS_GO:
            go_off = go_bh_base + t * go_ts + hc
            d0 = tl.load(GO + go_off).to(tl.float32)
            d1 = tl.load(GO + go_off + HALF).to(tl.float32)

            c_row = t if COS_BROADCAST_BATCH else (b * tokens_i64 + t)
            cos = tl.load(CACHE + c_row * DIM + hc, eviction_policy="evict_last").to(tl.float32)
            sin = tl.load(CACHE + c_row * DIM + HALF + hc, eviction_policy="evict_last").to(tl.float32)

            # Inverse RoPE: sin -> -sin
            g0 = (d0 * cos + d1 * sin).to(tl.bfloat16).to(tl.float32)
            g1 = (d1 * cos - d0 * sin).to(tl.bfloat16).to(tl.float32)

            if NEED_DW:
                dw0 += g0 * (x0 * inv)
                dw1 += g1 * (x1 * inv)
            gn0 += g0 * w0
            gn1 += g1 * w1

        if HAS_GV:
            gv_off = gv_bh_base + t * gv_ts + hc
            gn0 += tl.load(GV + gv_off).to(tl.float32)
            gn1 += tl.load(GV + gv_off + HALF).to(tl.float32)

        if NEED_DX:
            dot = tl.sum(gn0 * x0 + gn1 * x1, axis=0) / DIM
            scale = inv * inv * dot
            tl.store(DX + x_off, (inv * (gn0 - x0 * scale)).to(tl.bfloat16))
            tl.store(DX + x_off + HALF, (inv * (gn1 - x1 * scale)).to(tl.bfloat16))

    if NEED_DW:
        tl.store(PARTIAL_W + pid * DIM + hc, dw0)
        tl.store(PARTIAL_W + pid * DIM + HALF + hc, dw1)


@triton.jit(do_not_specialize=["rows", "tokens"])
def _g4_unweighted_rms_norm_bwd_strided_kernel(
    X,
    GO,
    DX,
    rows,
    tokens,
    GO_BATCH,
    GO_TOKEN,
    GO_HEAD,
    EPS,
    HEADS: tl.constexpr,
    DIM: tl.constexpr,
    BLOCK_R: tl.constexpr,
    GO_CONTIG: tl.constexpr,
):
    pid = tl.program_id(0).to(tl.int64)
    z64 = tl.zeros((), dtype=tl.int64)
    rows_i64 = rows + z64
    tokens_i64 = tokens + z64
    r = pid * BLOCK_R + tl.arange(0, BLOCK_R).to(tl.int64)
    r_ok = r < rows_i64
    c = tl.arange(0, DIM)
    x_offs = r[:, None] * DIM + c[None, :]

    x = tl.load(X + x_offs, mask=r_ok[:, None], other=0).to(tl.float32)
    if GO_CONTIG:
        g_offs = x_offs
    else:
        tok = r // HEADS
        head = r % HEADS
        batch = tok // tokens_i64
        pos = tok % tokens_i64
        g_offs = (
            batch[:, None] * (GO_BATCH + z64)
            + pos[:, None] * (GO_TOKEN + z64)
            + head[:, None] * (GO_HEAD + z64)
            + c[None, :]
        )
    g = tl.load(GO + g_offs, mask=r_ok[:, None], other=0).to(tl.float32)

    inv = 1.0 / tl.sqrt(tl.sum(x * x, axis=1) / DIM + EPS)
    proj = tl.sum(g * x, axis=1) / DIM
    dx = inv[:, None] * (g - x * (inv * inv * proj)[:, None])
    tl.store(DX + x_offs, dx.to(tl.bfloat16), mask=r_ok[:, None])


def gemma4_rms_norm_rope_fwd(
    x: torch.Tensor,
    weight: torch.Tensor,
    cos: torch.Tensor,
    sin: torch.Tensor,
    *,
    eps: float = 1e-6,
    save_for_bwd: bool = True,
    emit_unweighted_v: bool = False,
) -> tuple[torch.Tensor, torch.Tensor | None, torch.Tensor | None, torch.Tensor | None, bool]:
    """Run exact 0-ULP fused RMSNorm + DirectRoPE (and optional unweighted V norm for k_eq_v)."""
    if not x.is_cuda or not is_sm100(x.device):
        raise RuntimeError("Gemma 4 fused RMSNorm+RoPE requires SM100 CUDA")
    if x.ndim != 4 or x.shape[-1] not in (256, 512) or x.dtype is not torch.bfloat16:
        raise ValueError("Gemma 4 fused RMSNorm+RoPE requires BF16 [B, S, H, 256|512]")
    batch, tokens, heads, dim = x.shape
    if (
        cos.ndim != 3
        or cos.shape[0] not in (1, batch)
        or cos.shape[1] != tokens
        or cos.shape[2] != dim
        or sin.shape != cos.shape
        or cos.dtype is not torch.bfloat16
        or sin.dtype is not torch.bfloat16
    ):
        raise ValueError("Gemma 4 fused RMSNorm+RoPE requires matching BF16 cos/sin")

    x_c = x if x.is_contiguous() else x.contiguous()
    w_c = weight.to(device=x.device, dtype=torch.bfloat16).contiguous()
    rows = batch * tokens * heads
    broadcast_batch = cos.shape[0] == 1 and batch > 1

    out = torch.empty((batch, tokens, heads, dim), device=x.device, dtype=x.dtype)
    out_v = torch.empty_like(out) if emit_unweighted_v else None
    cache = (
        torch.empty(
            (tokens if broadcast_batch else batch * tokens, dim),
            device=x.device,
            dtype=x.dtype,
        )
        if save_for_bwd
        else None
    )
    inv = torch.empty((rows,), device=x.device, dtype=torch.float32) if save_for_bwd else None

    if rows > 0:
        # Match _sm100_rms_norm_block_2d_direct lane reduction geometry (1 warp per 4 rows -> exact 0-ULP).
        block_r = 8 if rows >= 8 else (4 if rows >= 4 else (2 if rows >= 2 else 1))
        num_warps = 2 if (dim == 512 or block_r >= 2) else 1
        with torch.cuda.device(x.device):
            _g4_rms_norm_rope_fwd_kernel[(triton.cdiv(rows, block_r),)](
                x_c,
                w_c,
                cos,
                sin,
                cache if save_for_bwd else out,
                out,
                out_v if emit_unweighted_v else out,
                inv if save_for_bwd else out,
                rows,
                tokens,
                *cos.stride(),
                *sin.stride(),
                float(eps),
                heads,
                dim,
                dim // 2,
                block_r,
                broadcast_batch,
                save_for_bwd,
                save_for_bwd,
                emit_unweighted_v,
                num_warps=num_warps,
                num_stages=1,
                enable_fp_fusion=True,
            )
    return out, out_v, cache, inv, broadcast_batch


def gemma4_rms_norm_rope_bwd(
    x: torch.Tensor,
    weight: torch.Tensor,
    cache: torch.Tensor,
    inv: torch.Tensor,
    grad_out: torch.Tensor | None,
    *,
    grad_v: torch.Tensor | None = None,
    broadcast_batch: bool = False,
    needs_dx: bool = True,
    needs_dw: bool = True,
) -> tuple[torch.Tensor | None, torch.Tensor | None]:
    """Fused zero-copy strided-grad Gate 2 backward for RMSNorm + DirectRoPE (+ optional k_eq_v)."""
    if (not needs_dx and not needs_dw) or (grad_out is None and grad_v is None):
        return None, None

    batch, tokens, heads, dim = x.shape
    rows = batch * tokens * heads
    if rows == 0:
        return (
            torch.empty_like(x) if needs_dx else None,
            torch.zeros_like(weight) if needs_dw else None,
        )

    x_c = x if x.is_contiguous() else x.contiguous()
    has_go = grad_out is not None
    if has_go:
        go = grad_out.to(torch.bfloat16) if grad_out.dtype is not torch.bfloat16 else grad_out
        if go.stride(-1) != 1 or any(s < 0 for s in go.stride()):
            go = go.contiguous()
        go_strides = go.stride()[:3]
    else:
        go = x_c
        go_strides = (0, 0, 0)

    has_gv = grad_v is not None
    if has_gv:
        gv = grad_v.to(torch.bfloat16) if grad_v.dtype is not torch.bfloat16 else grad_v
        if gv.stride(-1) != 1 or any(s < 0 for s in gv.stride()):
            gv = gv.contiguous()
        gv_strides = gv.stride()[:3]
    else:
        gv = x_c
        gv_strides = (0, 0, 0)

    effective_need_dw = needs_dw and has_go
    dx = torch.empty((batch, tokens, heads, dim), device=x.device, dtype=x.dtype) if needs_dx else x_c
    # Target ~14 CTAs/SM (~2048 CTAs on B200) across (batch * heads * tiles_per_bh) for peak HBM3e bandwidth.
    target_ctas = max(1, sm_count(x.device) * 14)
    tiles_per_bh = max(1, min(tokens, triton.cdiv(target_ctas, max(1, batch * heads))))
    num_ctas = batch * heads * tiles_per_bh
    partial_w = (
        torch.empty((num_ctas, 1, dim), device=x.device, dtype=torch.float32)
        if effective_need_dw
        else x_c
    )

    with torch.cuda.device(x.device):
        _g4_rms_norm_rope_bwd_stage1[(num_ctas,)](
            x_c,
            weight.contiguous(),
            cache,
            inv,
            go,
            gv,
            dx,
            partial_w,
            tokens,
            tiles_per_bh,
            *go_strides,
            *gv_strides,
            heads,
            dim,
            dim // 2,
            broadcast_batch,
            has_go,
            has_gv,
            needs_dx,
            effective_need_dw,
            num_warps=2,
            enable_fp_fusion=True,
        )
        dw = (
            _reduce_partial_weight(partial_w, num_ctas, 1, 0, dim, weight.dtype)
            if effective_need_dw
            else (torch.zeros_like(weight) if needs_dw else None)
        )

    return (dx if needs_dx else None), dw


def gemma4_unweighted_rms_norm_bwd_strided(
    x: torch.Tensor,
    grad_out: torch.Tensor,
    eps: float = 1e-6,
) -> torch.Tensor:
    """Zero-copy strided-grad RMSNorm backward for unweighted V-norm (D in {256, 512})."""
    batch, tokens, heads, dim = x.shape
    rows = batch * tokens * heads
    dx = torch.empty((batch, tokens, heads, dim), device=x.device, dtype=x.dtype)
    if rows == 0:
        return dx
    x_c = x if x.is_contiguous() else x.contiguous()
    go = grad_out.to(torch.bfloat16) if grad_out.dtype is not torch.bfloat16 else grad_out
    if go.stride(-1) != 1 or any(s < 0 for s in go.stride()):
        go = go.contiguous()
    go_contig = go.is_contiguous()
    block_r = 8 if dim == 256 else 4
    with torch.cuda.device(x.device):
        _g4_unweighted_rms_norm_bwd_strided_kernel[(triton.cdiv(rows, block_r),)](
            x_c,
            go,
            dx,
            rows,
            tokens,
            *go.stride()[:3],
            float(eps),
            heads,
            dim,
            block_r,
            go_contig,
            num_warps=4,
        )
    return dx


__all__ = [
    "GEMMA4_GLUE_HIDDEN_SIZE",
    "gemma4_moe_tail_bwd",
    "gemma4_moe_tail_fwd",
    "gemma4_post_attention_region_bwd",
    "gemma4_post_attention_region_fwd",
    "gemma4_rms_norm_rope_bwd",
    "gemma4_rms_norm_rope_fwd",
    "gemma4_unweighted_rms_norm_bwd_strided",
]
