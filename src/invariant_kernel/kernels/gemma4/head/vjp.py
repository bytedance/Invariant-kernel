# Copyright (c) 2026 ByteDance Ltd. and/or its affiliates
# SPDX-License-Identifier: MIT

"""Candidate joint scoring VJP; the public head forward is unchanged.

Uses bounded row recomputation and a joint scoring derivative, following
Liger's fused scaled cross entropy design. Gemma retains its native entropy
softmax reduction, separate temperatures, suppression, BF16 rounding and
sum-pi-squared. Selected by the explicit training optimization path only.
"""
from __future__ import annotations

import torch
import triton
import triton.language as tl
from triton.language.extra.cuda import libdevice

from .selected import selected_forward
from .auxiliary import prepare_head_auxiliary
from .logsumexp import head_logsumexp
from ._vjp_cute_sm100 import try_launch_gemma4_scoring_vjp_cute


@triton.jit
def _joint_vjp(C, TANH, AUX, PROB, LSE, LSE2, SOFTMAX_GRAD, STATE, LABEL, TEMP,
               GSELECT, GENTROPY, GSUM, OUT, CAP: tl.constexpr,
               SELECT: tl.constexpr, ENTROPY: tl.constexpr,
               SUM_PI: tl.constexpr, BLOCK: tl.constexpr):
    row = tl.program_id(0).to(tl.int64)
    col = tl.program_id(1) * BLOCK + tl.arange(0, BLOCK)
    offset = row * 262144 + col
    temperature = tl.load(TEMP + row)
    dselected = tl.full((BLOCK,), 0., tl.float32)
    if SELECT:
        score = tl.div_rn(tl.load(C + offset).to(tl.float32), temperature)
        lp = (score - tl.load(STATE + row * 2)) - tl.load(STATE + row * 2 + 1)
        p = tl.where((col == 258880) | (col == 258884), 0., libdevice.exp(lp))
        upstream = tl.load(GSELECT + row).to(tl.float32)
        dselected = -p * upstream
        dselected = tl.where(col == tl.load(LABEL + row), dselected + upstream, dselected)
        dselected = tl.div_rn(dselected, temperature).to(tl.bfloat16).to(tl.float32)
    daux = tl.full((BLOCK,), 0., tl.float32)
    if ENTROPY or SUM_PI:
        value = tl.load(AUX + offset).to(tl.float32)
        lse = tl.load(LSE + row)
        p_lse = libdevice.exp(value - lse)
        if SUM_PI:
            lse2 = tl.load(LSE2 + row)
            gradient = tl.load(GSUM + row).to(tl.float32) * libdevice.exp(lse2 - 2. * lse)
            first = (-2. * gradient * p_lse).to(tl.bfloat16).to(tl.float32)
            second = (gradient * libdevice.exp(2. * value - lse2)).to(tl.bfloat16).to(tl.float32)
            second = (2. * second).to(tl.bfloat16).to(tl.float32)
            dsquare = (first + second).to(tl.bfloat16).to(tl.float32)
            daux = (daux + dsquare).to(tl.bfloat16).to(tl.float32)
        if ENTROPY:
            p = tl.load(PROB + offset)
            gradient = tl.load(GENTROPY + row).to(tl.float32)
            direct = (-gradient * p).to(tl.bfloat16).to(tl.float32)
            softmax = tl.load(SOFTMAX_GRAD + offset).to(tl.bfloat16).to(tl.float32)
            normalization = (gradient * p_lse).to(tl.bfloat16).to(tl.float32)
            # Native autograd reaches the newer sum-pi branch first, then
            # entropy's product, logsumexp and softmax branches. Preserve its
            # BF16 accumulation boundaries, particularly near uniform logits.
            daux = (daux + direct).to(tl.bfloat16).to(tl.float32)
            daux = (daux + normalization).to(tl.bfloat16).to(tl.float32)
            daux = (daux + softmax).to(tl.bfloat16).to(tl.float32)
        t_aux = temperature.to(tl.bfloat16).to(tl.float32)
        daux = tl.div_rn(daux, t_aux).to(tl.bfloat16).to(tl.float32)
    gradient = (dselected + daux).to(tl.bfloat16).to(tl.float32)
    if CAP is not None:
        tangent = tl.load(TANH + offset).to(tl.float32)
        gradient = (gradient * CAP).to(tl.bfloat16).to(tl.float32)
        # ATen's real-valued tanh backward uses scalar_t arithmetic, so both
        # the square and subtraction round to BF16 before multiplying dY.
        square = (tangent * tangent).to(tl.bfloat16).to(tl.float32)
        derivative = (1. - square).to(tl.bfloat16).to(tl.float32)
        gradient = (gradient * derivative).to(tl.bfloat16).to(tl.float32)
        # PyTorch's scalar-divide TensorIterator multiplies by the FP32
        # reciprocal. A correctly rounded divide has different BF16 ties.
        gradient = gradient * (1. / CAP)
    tl.store(OUT + offset, gradient)


@triton.jit
def _vjp_tanh_approx(x):
    return tl.inline_asm_elementwise(
        "tanh.approx.f32 $0, $1;", "=f,f", [x], dtype=tl.float32, is_pure=True, pack=1
    )


@triton.jit
def _vjp_softcap_approx_f32(x_f32, CAP: tl.constexpr):
    d = (x_f32 * (1.0 / CAP)).to(tl.bfloat16).to(tl.float32)
    tan_v = tl.where(tl.abs(d) < 1e-3, d, _vjp_tanh_approx(d)).to(tl.bfloat16).to(tl.float32)
    capped = (tan_v * CAP).to(tl.bfloat16).to(tl.float32)
    return tan_v, capped


@triton.jit
def _vjp_online_stats(Z, T, PM, PD, CAP: tl.constexpr, TILE: tl.constexpr):
    row = tl.program_id(0).to(tl.int64)
    tid = tl.program_id(1)
    row_z = Z + row * 262144
    t = tl.load(T + row)
    is_t1 = t == 1.0
    m = -float("inf")
    d = 0.0
    LOG2_E: tl.constexpr = 1.4426950408889634
    start = tid * TILE
    for off in range(0, TILE, 2048):
        col = tl.max_contiguous(start + off + tl.arange(0, 2048), 8)
        raw = tl.load(row_z + col).to(tl.float32)
        if CAP is not None:
            _, raw = _vjp_softcap_approx_f32(raw, CAP)
        val = raw if is_t1 else tl.div_rn(raw, t)
        val = tl.where((col == 258880) | (col == 258884), -float("inf"), val)
        bm = tl.max(val, 0)
        mn = tl.maximum(m, bm)
        scale = tl.where(mn == -float("inf"), 0.0, tl.exp2((m - mn) * LOG2_E))
        d = d * scale + tl.sum(tl.where(val == -float("inf"), 0.0, tl.exp2((val - mn) * LOG2_E)), 0)
        m = mn
    tl.store(PM + row * (262144 // TILE) + tid, m)
    tl.store(PD + row * (262144 // TILE) + tid, d)


@triton.jit
def _vjp_online_fold(PM, PD, ST, N_CTAS: tl.constexpr):
    row = tl.program_id(0).to(tl.int64)
    idx = tl.arange(0, N_CTAS)
    ms = tl.load(PM + row * N_CTAS + idx)
    ds = tl.load(PD + row * N_CTAS + idx)
    m = tl.max(ms, 0)
    LOG2_E: tl.constexpr = 1.4426950408889634
    d = tl.sum(ds * tl.where(ms == -float("inf"), 0.0, tl.exp2((ms - m) * LOG2_E)), 0)
    tl.store(ST + row * 2, m)
    tl.store(ST + row * 2 + 1, tl.log(d))


@triton.jit
def _vjp_write_fast(Z, ST, Y, T, G, OUT, CAP: tl.constexpr, BLOCK: tl.constexpr):
    row = tl.program_id(0).to(tl.int64)
    col = tl.max_contiguous(tl.program_id(1) * BLOCK + tl.arange(0, BLOCK), 8)
    t = tl.load(T + row)
    is_t1 = t == 1.0
    m = tl.load(ST + row * 2)
    lse = tl.load(ST + row * 2 + 1)
    y = tl.load(Y + row)
    up = tl.load(G + row).to(tl.float32)
    raw = tl.load(Z + row * 262144 + col).to(tl.float32)
    if CAP is not None:
        tan_v, capped = _vjp_softcap_approx_f32(raw, CAP)
    else:
        tan_v = tl.zeros((BLOCK,), dtype=tl.float32)
        capped = raw
    val = capped if is_t1 else tl.div_rn(capped, t)
    lp = (val - m) - lse
    p = tl.where((col == 258880) | (col == 258884), 0.0, tl.exp(lp))
    g_v = -p * up
    g_v = tl.where(col == y, g_v + up, g_v)
    grad = (g_v if is_t1 else tl.div_rn(g_v, t)).to(tl.bfloat16).to(tl.float32)
    if CAP is not None:
        grad = (grad * CAP).to(tl.bfloat16).to(tl.float32)
        sq = (tan_v * tan_v).to(tl.bfloat16).to(tl.float32)
        deriv = (1.0 - sq).to(tl.bfloat16).to(tl.float32)
        grad = (grad * deriv).to(tl.bfloat16).to(tl.float32)
        grad = grad * (1.0 / CAP)
    tl.store(OUT + row * 262144 + col, grad)


def _vjp_ws(workspace, key, shape, device, dtype):
    if workspace is None:
        return torch.empty(shape, device=device, dtype=dtype)
    buf = workspace.get(key)
    if buf is None or buf.device != device or buf.dtype != dtype or buf.shape[1:] != shape[1:] or buf.shape[0] < shape[0]:
        buf = torch.empty(shape, device=device, dtype=dtype)
        workspace[key] = buf
    return buf[:shape[0]]


def _fast_scoring_vjp(logits, labels, temperatures, fast_cap, gs, output, row_chunk, workspace=None):
    rows = logits.shape[0]
    if gs is None:
        output.zero_()
        return output
    y = labels.contiguous()
    t = temperatures.contiguous()
    g = gs.contiguous()
    t_f32 = t if t.dtype is torch.float32 else t.float().contiguous()
    g_f32 = g if g.dtype is torch.float32 else g.float().contiguous()
    if try_launch_gemma4_scoring_vjp_cute(
        logits, y, t_f32, fast_cap, g_f32, output, workspace, _vjp_ws
    ):
        return output
    n_ctas = 16
    tile = 262144 // n_ctas
    sub = min(rows, row_chunk)
    pm = _vjp_ws(workspace, "pm", (sub, n_ctas), logits.device, torch.float32)
    pd = _vjp_ws(workspace, "pd", (sub, n_ctas), logits.device, torch.float32)
    st = _vjp_ws(workspace, "st", (sub, 2), logits.device, torch.float32)
    with torch.no_grad(), torch.autocast("cuda", enabled=False):
        for start in range(0, rows, row_chunk):
            stop = min(rows, start + row_chunk)
            n = stop - start
            _vjp_online_stats[(n, n_ctas)](
                logits[start:stop], t[start:stop], pm[:n], pd[:n],
                fast_cap, tile, num_warps=4, enable_fp_fusion=True,
            )
            _vjp_online_fold[(n,)](pm[:n], pd[:n], st[:n], n_ctas, num_warps=1)
            _vjp_write_fast[(n, 128)](
                logits[start:stop], st[:n], y[start:stop], t[start:stop], g[start:stop],
                output[start:stop], fast_cap, 2048, num_warps=8, enable_fp_fusion=True,
            )
    return output


def scoring_vjp(logits, labels, temperatures, softcap, entropy, sum_pi_squared,
                gradients, *, row_chunk=128, out=None, workspace=None):
    rows = logits.shape[0]
    fast_cap = None if softcap is None else float(softcap)
    can_fast = (
        not entropy
        and not sum_pi_squared
        and logits.is_cuda
        and logits.dtype == torch.bfloat16
        and logits.ndim == 2
        and logits.shape[1] == 262144
        and logits.is_contiguous()
        and (fast_cap is None or (fast_cap > 0.0 and fast_cap != float("inf")))
        and (out is None or (out.is_cuda and out.dtype == logits.dtype and out.shape == logits.shape and out.is_contiguous()))
    )
    if can_fast:
        output = out if out is not None else torch.empty_like(logits)
        if rows == 0:
            return output
        return _fast_scoring_vjp(logits, labels, temperatures, fast_cap, gradients[0], output, row_chunk, workspace)
    res = _scoring_vjp_joint(logits, labels, temperatures, softcap, entropy, sum_pi_squared,
                             gradients, row_chunk=row_chunk)
    if out is not None:
        out.copy_(res)
        return out
    return res


def _scoring_vjp_joint(logits, labels, temperatures, softcap, entropy, sum_pi_squared,
                       gradients, *, row_chunk=128):
    """BF16-autocast backward candidate, returning a full BF16 dLogits."""
    if logits.dtype != torch.bfloat16 or logits.ndim != 2 or logits.shape[1] != 262144:
        raise ValueError("Gemma scoring VJP requires BF16 [rows,262144] logits")
    if row_chunk <= 0:
        raise ValueError("Gemma scoring VJP row chunk must be positive")
    if len(gradients) != 1 + int(entropy) + int(sum_pi_squared):
        raise ValueError("Gemma scoring VJP gradients must match every requested output")
    if all(gradient is None for gradient in gradients):
        return None
    output = torch.empty_like(logits)
    with torch.no_grad(), torch.autocast("cuda", enabled=False):
        for start in range(0, logits.shape[0], row_chunk):
            stop = min(logits.shape[0], start + row_chunk)
            z = logits[start:stop]
            if softcap is None:
                tangent, capped = z, z
            else:
                tangent = torch.tanh(z / softcap)
                capped = tangent * softcap
            t, y = temperatures[start:stop], labels[start:stop]
            gs = gradients[0][start:stop].contiguous() if gradients[0] is not None else None
            offset = 1
            ge = gradients[offset][start:stop].contiguous() if entropy and gradients[offset] is not None else None
            offset += int(entropy)
            gq = gradients[offset][start:stop].contiguous() if sum_pi_squared and gradients[offset] is not None else None
            state = selected_forward(capped, y, t)[1] if gs is not None else t
            aux = prob = lse = lse2 = softmax_grad = t
            if ge is not None or gq is not None:
                aux = capped / t.to(capped.dtype).unsqueeze(-1)
                # Both native reductions consume identical FP32 values. Reuse
                # that conversion, then release it before the softmax VJP so
                # it does not extend the peak temporary-storage lifetime.
                aux_fp32 = prepare_head_auxiliary(aux, 0, block=1024)
                lse = head_logsumexp(aux_fp32)
                if ge is not None:
                    prob = torch.softmax(aux_fp32, -1)
                del aux_fp32
                if ge is not None:
                    # Keep the native reduction of the actual upstream
                    # product. Factoring out ge changes FP32 cancellation at
                    # constant logits and extreme temperatures.
                    product_grad = (prepare_head_auxiliary(aux, 2, ge, block=1024)
                                    if ge.dtype == torch.float32 else -ge[:, None] * aux)
                    softmax_grad = torch.ops.aten._softmax_backward_data(
                        product_grad, prob, -1, torch.float32)
                    del product_grad
                if gq is not None:
                    lse2 = head_logsumexp(prepare_head_auxiliary(aux, 1, block=1024))
            _joint_vjp[(stop - start, 256)](
                capped, tangent, aux, prob, lse, lse2, softmax_grad, state, y, t,
                gs if gs is not None else t, ge if ge is not None else t,
                gq if gq is not None else t, output[start:stop], softcap,
                gs is not None, ge is not None, gq is not None, 1024,
                enable_fp_fusion=False,
            )
    return output


__all__ = ["scoring_vjp"]
