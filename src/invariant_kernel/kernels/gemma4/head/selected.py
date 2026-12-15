# Copyright (c) 2026 ByteDance Ltd. and/or its affiliates
# SPDX-License-Identifier: MIT

"""Selected head reduction without a full FP32 logits/log-softmax tensor.

The 1024-column reductions and ordered 256-partial fold are the existing
Gemma log-softmax DAG. Per-row temperature division precedes that DAG in FP32;
only the final backward result is rounded to the BF16 softcapped-logit dtype.
"""
from __future__ import annotations

import torch
import triton
import triton.language as tl
from triton.language.extra.cuda import libdevice

from .log_softmax import _gemma4_lsm_fold


@triton.jit
def _selected_max(X, T, P):
    row = tl.program_id(0).to(tl.int64)
    tile = tl.program_id(1)
    col = tl.max_contiguous(tile * 1024 + tl.arange(0, 1024), 4)
    t = tl.load(T + row)
    value = tl.div_rn(tl.load(X + row * 262144 + col).to(tl.float32), t)
    value = tl.where((col == 258880) | (col == 258884), -float("inf"), value)
    tl.store(P + row * 256 + tile, tl.max(value, 0))


@triton.jit
def _selected_exp(X, T, P, E):
    row = tl.program_id(0).to(tl.int64)
    tile = tl.program_id(1)
    maximum = tl.max(tl.load(P + row * 256 + tl.arange(0, 256)), 0)
    col = tl.max_contiguous(tile * 1024 + tl.arange(0, 1024), 4)
    t = tl.load(T + row)
    value = tl.div_rn(tl.load(X + row * 262144 + col).to(tl.float32), t)
    value = tl.where((col == 258880) | (col == 258884), -float("inf"), value)
    tl.store(E + row * 256 + tile, tl.sum(tl.exp(value - maximum), 0))


@triton.jit
def _selected_write(X, T, Y, S, OUT, N, B: tl.constexpr):
    row = tl.program_id(0).to(tl.int64) * B + tl.arange(0, B).to(tl.int64)
    in_rows = row < N
    label = tl.load(Y + row, in_rows, 0).to(tl.int64)
    valid_tok = (label >= 0) & (label < 262144)
    tl.device_assert(
        valid_tok | (label == -1) | (label == -100),
        "gemma4 selected_write: label out of bounds",
        mask=in_rows,
    )
    safe_label = tl.where(in_rows & valid_tok, label, 0)
    value = tl.div_rn(
        tl.load(X + row * 262144 + safe_label, in_rows & valid_tok, 0.0).to(tl.float32),
        tl.load(T + row, in_rows, 1),
    )
    maximum = tl.load(S + row * 2, in_rows, 0)
    logsum = tl.load(S + row * 2 + 1, in_rows, 0)
    suppressed = (~valid_tok) | (label == 258880) | (label == 258884)
    selected = tl.where(suppressed, -float("inf"), (value - maximum) - logsum)
    tl.store(OUT + row, selected, in_rows)


@triton.jit
def _selected_vjp(X, T, Y, S, G, DX, B: tl.constexpr):
    row = tl.program_id(0).to(tl.int64)
    col = tl.program_id(1) * B + tl.arange(0, B)
    t = tl.load(T + row)
    value = tl.div_rn(tl.load(X + row * 262144 + col).to(tl.float32), t)
    lp = (value - tl.load(S + row * 2)) - tl.load(S + row * 2 + 1)
    probability = tl.where((col == 258880) | (col == 258884), 0., libdevice.exp(lp))
    upstream = tl.load(G + row).to(tl.float32)
    gradient = -probability * upstream
    gradient = tl.where(col == tl.load(Y + row), gradient + upstream, gradient)
    tl.store(DX + row * 262144 + col, tl.div_rn(gradient, t))


@triton.jit
def _tanh_approx(x):
    return tl.inline_asm_elementwise(
        "tanh.approx.f32 $0, $1;", "=f,f", [x], dtype=tl.float32, is_pure=True, pack=1
    )


@triton.jit
def _softcap_approx(x_bf16, CAP: tl.constexpr):
    inv = 1.0 / CAP
    d = (x_bf16.to(tl.float32) * inv).to(tl.bfloat16).to(tl.float32)
    t = tl.where(tl.abs(d) < 1e-3, d, _tanh_approx(d)).to(tl.bfloat16).to(tl.float32)
    return (t * CAP).to(tl.bfloat16)


@triton.jit
def _max_inplace_mt(Z, T, P, CAP: tl.constexpr, INPLACE: tl.constexpr, TILES_PER_CTA: tl.constexpr):
    row = tl.program_id(0).to(tl.int64)
    base_tile = tl.program_id(1) * TILES_PER_CTA
    t = tl.load(T + row)
    is_t1 = t == 1.0
    for k in range(TILES_PER_CTA):
        tile = base_tile + k
        col = tl.max_contiguous(tile * 1024 + tl.arange(0, 1024), 16)
        raw = tl.load(Z + row * 262144 + col)
        if CAP is not None:
            raw = _softcap_approx(raw, CAP)
            if INPLACE:
                tl.store(Z + row * 262144 + col, raw)
        val = raw.to(tl.float32)
        if not is_t1:
            val = tl.div_rn(val, t)
        val = tl.where((col == 258880) | (col == 258884), -float("inf"), val)
        tl.store(P + row * 256 + tile, tl.max(val, 0))


@triton.jit
def _max_nocap_mt(Z, T, P, TILES_PER_CTA: tl.constexpr):
    row = tl.program_id(0).to(tl.int64)
    base_tile = tl.program_id(1) * TILES_PER_CTA
    t = tl.load(T + row)
    is_t1 = t == 1.0
    for k in range(TILES_PER_CTA):
        tile = base_tile + k
        col = tl.max_contiguous(tile * 1024 + tl.arange(0, 1024), 16)
        val = tl.load(Z + row * 262144 + col).to(tl.float32)
        if not is_t1:
            val = tl.div_rn(val, t)
        val = tl.where((col == 258880) | (col == 258884), -float("inf"), val)
        tl.store(P + row * 256 + tile, tl.max(val, 0))


@triton.jit
def _fold_max_1024(P, MX):
    row = tl.program_id(0).to(tl.int64)
    tl.store(MX + row, tl.max(tl.load(P + row * 256 + tl.arange(0, 256)), 0))


@triton.jit
def _exp_plain_mt(Z, T, MX, E, TILES_PER_CTA: tl.constexpr):
    row = tl.program_id(0).to(tl.int64)
    base_tile = tl.program_id(1) * TILES_PER_CTA
    maximum = tl.load(MX + row)
    t = tl.load(T + row)
    is_t1 = t == 1.0
    for k in range(TILES_PER_CTA):
        tile = base_tile + k
        col = tl.max_contiguous(tile * 1024 + tl.arange(0, 1024), 4)
        val = tl.load(Z + row * 262144 + col).to(tl.float32)
        if not is_t1:
            val = tl.div_rn(val, t)
        val = tl.where((col == 258880) | (col == 258884), -float("inf"), val)
        tl.store(E + row * 256 + tile, tl.sum(tl.exp(val - maximum), 0))


@triton.jit
def _lsm_fold_and_write(Z, T, Y, P, E, OUT, S, NEED_STATE: tl.constexpr):
    # Keep the exact ordered 256-partial warp-local fold from _gemma4_lsm_fold.
    row = tl.program_id(0).to(tl.int64)
    offsets = tl.arange(0, 256)
    mx = tl.max(tl.load(P + row * 256 + offsets), 0)
    partial = tl.load(E + row * 256 + offsets)
    total = tl.full((1,), 0, tl.float32)
    for j in tl.static_range(256):
        total = total + tl.gather(partial, tl.full((1,), j, tl.int32), 0)
    logsum = tl.log(tl.sum(total, 0))
    if NEED_STATE:
        tl.store(S + row * 2, mx)
        tl.store(S + row * 2 + 1, logsum)
    label = tl.load(Y + row).to(tl.int64)
    valid_tok = (label >= 0) & (label < 262144)
    tl.device_assert(
        valid_tok | (label == -1) | (label == -100),
        "gemma4 lsm_fold_and_write: label out of bounds",
    )
    safe_label = tl.where(valid_tok, label, 0)
    t = tl.load(T + row)
    val = tl.div_rn(
        tl.load(Z + row * 262144 + safe_label, mask=valid_tok, other=0.0).to(tl.float32),
        t,
    )
    suppressed = (~valid_tok) | (label == 258880) | (label == 258884)
    selected = tl.where(suppressed, -float("inf"), (val - mx) - logsum)
    tl.store(OUT + row, selected)


def _ws_buffer(workspace, key, shape, device, dtype):
    if workspace is None:
        return torch.empty(shape, device=device, dtype=dtype)
    buf = workspace.get(key)
    if buf is None or buf.device != device or buf.dtype != dtype or buf.shape[1:] != shape[1:] or buf.shape[0] < shape[0]:
        buf = torch.empty(shape, device=device, dtype=dtype)
        workspace[key] = buf
    return buf[:shape[0]]


def selected_forward(
    logits,
    labels,
    temperatures,
    *,
    softcap=None,
    inplace=False,
    out=None,
    need_state=True,
    workspace=None,
):
    rows = logits.shape[0]
    selected = out if out is not None else torch.empty(rows, device=logits.device, dtype=torch.float32)
    state = torch.empty((rows, 2), device=logits.device, dtype=torch.float32) if need_state else None
    if rows:
        fast_cap = None if softcap is None else float(softcap)
        use_fast = (
            logits.is_cuda
            and logits.dtype == torch.bfloat16
            and logits.is_contiguous()
            and logits.ndim == 2
            and logits.shape[1] == 262144
            and (fast_cap is None or (inplace and fast_cap == 30.0))
        )
        if fast_cap is not None and not use_fast:
            logits = torch.tanh(logits / fast_cap) * fast_cap
            fast_cap = None
        if use_fast:
            labels_c = labels if labels.is_contiguous() else labels.contiguous()
            temps_c = temperatures if temperatures.is_contiguous() else temperatures.contiguous()
            partial = _ws_buffer(workspace, "partial", (rows, 256), logits.device, torch.float32)
            exps = _ws_buffer(workspace, "exps", (rows, 256), logits.device, torch.float32)
            maximum = _ws_buffer(workspace, "maximum", (rows,), logits.device, torch.float32)
            if fast_cap is None:
                _max_nocap_mt[(rows, 64)](
                    logits, temps_c, partial, 4, num_warps=2, enable_fp_fusion=False
                )
            else:
                _max_inplace_mt[(rows, 64)](
                    logits, temps_c, partial, fast_cap, inplace, 4, num_warps=2, enable_fp_fusion=False
                )
            _fold_max_1024[(rows,)](partial, maximum, num_warps=4)
            _exp_plain_mt[(rows, 16)](
                logits, temps_c, maximum, exps, 16, num_warps=4, enable_fp_fusion=False
            )
            state_arg = state if state is not None else partial
            _lsm_fold_and_write[(rows,)](
                logits, temps_c, labels_c, partial, exps, selected, state_arg,
                state is not None, num_warps=1, enable_fp_fusion=False,
            )
        else:
            partial = torch.empty((rows, 256), device=logits.device, dtype=torch.float32)
            exps = torch.empty_like(partial)
            state_buf = (
                state if state is not None
                else torch.empty((rows, 2), device=logits.device, dtype=torch.float32)
            )
            _selected_max[(rows, 256)](logits, temperatures, partial, enable_fp_fusion=False)
            _selected_exp[(rows, 256)](logits, temperatures, partial, exps, enable_fp_fusion=False)
            _gemma4_lsm_fold[(rows,)](partial, exps, state_buf, num_warps=1)
            _selected_write[(triton.cdiv(rows, 128),)](
                logits, temperatures, labels, state_buf, selected, rows, 128, enable_fp_fusion=False
            )
    return selected, state


def selected_backward(logits, labels, temperatures, state, gradient):
    output = torch.empty_like(logits)
    if logits.shape[0]:
        _selected_vjp[(logits.shape[0], 256)](logits, temperatures, labels, state,
                                             gradient.contiguous(), output, 1024, enable_fp_fusion=False)
    return output


__all__ = ["selected_forward", "selected_backward"]
