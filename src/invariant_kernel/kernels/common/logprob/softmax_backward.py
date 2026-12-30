# Copyright (c) 2026 ByteDance Ltd. and/or its affiliates
# SPDX-License-Identifier: MIT
"""Selected-logprob derivative with the pinned native FP32 softmax reduction
and a fast 2-pass online Triton VJP with in-place output support.

``selected_logprob_logits_vjp`` follows Torch's large contiguous-row softmax:
1024 threads, four adjacent inputs per thread, sequential vector accumulation,
then the warp and block trees. FP32 input alignment changes that sequence; BF16
inputs follow the aligned FP32 sequence that native promotion would have
produced.

``selected_logprob_logits_vjp_fast`` uses a 2-pass online softmax Triton VJP
(32 CTAs/row stats -> 1-warp fold -> 32 CTAs/row exp2 write) supporting
race-free in-place ``out=logits`` overwrites and reusable workspaces.
"""
import torch
import triton
import triton.language as tl
from triton.experimental import gluon
from triton.experimental.gluon import language as gl
from triton.experimental.gluon.language._core import builtin
from triton.language.extra.cuda import libdevice

from .sm100_selected import _ws_1d


_exp = builtin(libdevice.exp)
_LOG2E = tl.constexpr(1.4426950408889634)
_EXACT_NATIVE_VJP_VOCABS = (154_880, 248_320)
_FAST_VJP_BLOCK = 2048
_FAST_VJP_CTAS = 32


@gluon.jit
def _consume_four(accumulator, values, IS_MAX: gl.constexpr):
    even, odd = gl.split(gl.reshape(values, (1024, 2, 2)))
    v0, v2 = gl.split(even)
    v1, v3 = gl.split(odd)
    # Each vector is folded left to right, rather than using a four-way tree.
    term = gl.convert_layout(v0, accumulator.type.layout, assert_trivial=True)
    if IS_MAX:
        accumulator = gl.maximum(accumulator, term)
    else:
        accumulator = accumulator + term
    term = gl.convert_layout(v1, accumulator.type.layout, assert_trivial=True)
    if IS_MAX:
        accumulator = gl.maximum(accumulator, term)
    else:
        accumulator = accumulator + term
    term = gl.convert_layout(v2, accumulator.type.layout, assert_trivial=True)
    if IS_MAX:
        accumulator = gl.maximum(accumulator, term)
    else:
        accumulator = accumulator + term
    term = gl.convert_layout(v3, accumulator.type.layout, assert_trivial=True)
    if IS_MAX:
        accumulator = gl.maximum(accumulator, term)
    else:
        accumulator = accumulator + term
    return accumulator


@gluon.jit
def _selected_logits_vjp(X, G, LABEL, OUTPUT, VOCAB: gl.constexpr):
    gl.static_assert((VOCAB == 248320) or (VOCAB == 154880))
    layout: gl.constexpr = gl.BlockedLayout([1, 4], [32, 1], [32, 1], [0, 1])
    thread = gl.arange(0, 1024, layout=gl.SliceLayout(1, layout))
    vector_element = gl.arange(0, 4, layout=gl.SliceLayout(0, layout))
    row = gl.program_id(0).to(gl.int64)
    base = row * VOCAB
    if X.dtype.element_ty == gl.float32:
        shift = ((X.to(gl.uint64) % 16) // 4).to(gl.int32)
    else:
        shift = 0
    head = gl.where(shift > 0, 1024 - shift, 0)
    vectors = (VOCAB - head) // 4096
    tail_start = VOCAB - (VOCAB - head) % 4096
    head_column = thread - shift
    head_mask = (shift > 0) & (thread >= shift) & (head_column < VOCAB)

    maximum = gl.full((1024,), -3.4028234663852886e38, gl.float32, layout=thread.type.layout)
    head_value = gl.load(X + base + head_column, head_mask, -float("inf")).to(gl.float32)
    maximum = gl.maximum(maximum, head_value)
    for step in range(vectors):
        column = head + (thread[:, None] + step * 1024) * 4 + vector_element[None, :]
        values = gl.load(X + base + column).to(gl.float32)
        maximum = _consume_four(maximum, values, True)
    # At fixed vocabulary widths (248320 -> 3 tail iters, 154880 -> 4 tail iters),
    # triton.cdiv(VOCAB % 4096, 1024) covers all alignments (shift in 0..3).
    # Masked additions contribute +0.
    for tail in gl.static_range(triton.cdiv(VOCAB % 4096, 1024)):
        tail_column = tail_start + thread + tail * 1024
        tail_value = gl.load(X + base + tail_column, tail_column < VOCAB, -float("inf")).to(gl.float32)
        maximum = gl.maximum(maximum, tail_value)
    row_maximum = gl.max(maximum, 0)

    total = gl.full((1024,), 0, gl.float32, layout=thread.type.layout)
    head_value = gl.load(X + base + head_column, head_mask, -float("inf")).to(gl.float32)
    total = total + gl.where(head_mask, _exp(head_value - row_maximum), 0.)
    for step in range(vectors):
        column = head + (thread[:, None] + step * 1024) * 4 + vector_element[None, :]
        values = gl.load(X + base + column).to(gl.float32)
        total = _consume_four(total, _exp(values - row_maximum), False)
    for tail in gl.static_range(triton.cdiv(VOCAB % 4096, 1024)):
        tail_column = tail_start + thread + tail * 1024
        tail_value = gl.load(X + base + tail_column, tail_column < VOCAB, -float("inf")).to(gl.float32)
        total = total + gl.where(tail_column < VOCAB, _exp(tail_value - row_maximum), 0.)
    denominator = gl.sum(total, 0)

    gradient = gl.load(G + row)
    label = gl.load(LABEL + row)
    for step in range(triton.cdiv(VOCAB, 4096)):
        column = (thread[:, None] + step * 1024) * 4 + vector_element[None, :]
        value = gl.load(X + base + column, column < VOCAB, -float("inf")).to(gl.float32)
        numerator = _exp(value - row_maximum)
        probability = gl.inline_asm_elementwise(
            "div.rn.f32 $0, $1, $2;", constraints="=f,f,f", args=[numerator, denominator],
            dtype=gl.float32, is_pure=True, pack=1,
        )
        negative = (probability.to(gl.uint32, bitcast=True) ^ 0x80000000).to(gl.float32, bitcast=True)
        result = negative * gradient
        # Match native scatter_add's global FP32 atomic FTZ arithmetic.
        selected = gl.inline_asm_elementwise(
            "add.ftz.f32 $0, $1, $2;", constraints="=f,f,f", args=[result, gradient],
            dtype=gl.float32, is_pure=True, pack=1,
        )
        result = gl.where(column == label, selected, result)
        gl.store(OUTPUT + base + column, result, column < VOCAB)


@triton.jit
def _vjp_online_stats_kernel(
    logits_ptr,
    logits_stride,
    pm_ptr,
    pl_ptr,
    vocab_size,
    N_CTAS: tl.constexpr,
    BLOCK: tl.constexpr,
    TPC: tl.constexpr,
):
    row = tl.program_id(0).to(tl.int64)
    pid_t = tl.program_id(1)
    stride_i64 = logits_stride + tl.zeros((), dtype=tl.int64)
    row_ptr = logits_ptr + row * stride_i64
    base_tile = pid_t * TPC
    m = float("-inf")
    l = 0.0
    for k in tl.static_range(TPC):
        col = tl.max_contiguous((base_tile + k) * BLOCK + tl.arange(0, BLOCK), 16)
        in_bounds = col < vocab_size
        v = tl.load(row_ptr + col, mask=in_bounds, other=float("-inf")).to(tl.float32)
        m_tile = tl.max(v, 0)
        m_new = tl.maximum(m, m_tile)
        scale_old = tl.where(m > float("-inf"), tl.exp2((m - m_new) * _LOG2E), 0.0)
        e_tile = tl.where(in_bounds & (v > float("-inf")), tl.exp2((v - m_new) * _LOG2E), 0.0)
        l = l * scale_old + tl.sum(e_tile, 0)
        m = m_new
    slot = row * N_CTAS + pid_t
    tl.store(pm_ptr + slot, m)
    tl.store(pl_ptr + slot, l)


@triton.jit
def _vjp_fold_stats_kernel(
    pm_ptr,
    pl_ptr,
    lse_log2_ptr,
    N_CTAS: tl.constexpr,
):
    row = tl.program_id(0).to(tl.int64)
    offs = tl.arange(0, N_CTAS)
    base = row * N_CTAS + offs
    pm = tl.load(pm_ptr + base)
    pl = tl.load(pl_ptr + base)
    rmax = tl.max(pm, 0)
    scale = tl.where(pm > float("-inf"), tl.exp2((pm - rmax) * _LOG2E), 0.0)
    l_tot = tl.sum(pl * scale, 0)
    lse_log2 = rmax * _LOG2E + tl.log2(l_tot)
    tl.store(lse_log2_ptr + row, lse_log2)


@triton.jit
def _vjp_write_grad_kernel(
    logits_ptr,
    logits_stride,
    out_ptr,
    out_stride,
    labels_ptr,
    grad_ptr,
    lse_log2_ptr,
    vocab_size,
    BLOCK: tl.constexpr,
    TPC: tl.constexpr,
):
    row = tl.program_id(0).to(tl.int64)
    pid_t = tl.program_id(1)
    l_stride_i64 = logits_stride + tl.zeros((), dtype=tl.int64)
    o_stride_i64 = out_stride + tl.zeros((), dtype=tl.int64)
    row_in = logits_ptr + row * l_stride_i64
    row_out = out_ptr + row * o_stride_i64
    lse_log2 = tl.load(lse_log2_ptr + row)
    g = tl.load(grad_ptr + row)
    lbl = tl.load(labels_ptr + row).to(tl.int64)
    base_tile = pid_t * TPC
    for k in tl.static_range(TPC):
        col = tl.max_contiguous((base_tile + k) * BLOCK + tl.arange(0, BLOCK), 16)
        in_bounds = col < vocab_size
        v = tl.load(row_in + col, mask=in_bounds, other=float("-inf")).to(tl.float32)
        p = tl.where(in_bounds & (v > float("-inf")), tl.exp2(v * _LOG2E - lse_log2), 0.0)
        res = -p * g
        res = tl.where(col == lbl, res + g, res)
        res = tl.where(v > float("-inf"), res, 0.0)
        tl.store(row_out + col, res, mask=in_bounds)


@triton.jit
def _tempered_vjp_online_stats_kernel(
    logits_ptr,
    logits_stride,
    temps_ptr,
    pm_ptr,
    pl_ptr,
    vocab_size,
    N_CTAS: tl.constexpr,
    BLOCK: tl.constexpr,
    TPC: tl.constexpr,
) -> None:
    """Pass-1 online softmax stats over ``logits_fp32 / temp`` directly from BF16 HBM.

    The running maximum stays in logit units and the gap to it is scaled afterwards:
    ``(raw - max) * inv_t`` is never positive and exactly ``0`` at the maximum. Shifting the
    scaled value instead (``raw * inv_t - max``) contracts to an FMA that returns the rounding
    residual of ``max / temp``, up to half an ULP of it, and ``exp`` of that overflows or
    underflows once ``|logit / temp| >= 2^31`` (a logit of ``21.5`` at the ``1e-8`` greedy clamp).
    """
    row = tl.program_id(0).to(tl.int64)
    pid_t = tl.program_id(1)
    stride_i64 = logits_stride + tl.zeros((), dtype=tl.int64)
    row_ptr = logits_ptr + row * stride_i64
    temp = tl.load(temps_ptr + row).to(tl.float32)
    inv_t = 1.0 / temp
    base_tile = pid_t * TPC
    m = float("-inf")
    l = 0.0
    for k in tl.static_range(TPC):
        col = tl.max_contiguous((base_tile + k) * BLOCK + tl.arange(0, BLOCK), 16)
        in_bounds = col < vocab_size
        raw = tl.load(row_ptr + col, mask=in_bounds, other=float("-inf")).to(tl.float32)
        m_tile = tl.max(raw, 0)
        m_new = tl.maximum(m, m_tile)
        scale_old = tl.where(m > float("-inf"), tl.exp2((m - m_new) * inv_t * _LOG2E), 0.0)
        e_tile = tl.where(
            in_bounds & (raw > float("-inf")), tl.exp2((raw - m_new) * inv_t * _LOG2E), 0.0
        )
        l = l * scale_old + tl.sum(e_tile, 0)
        m = m_new
    slot = row * N_CTAS + pid_t
    tl.store(pm_ptr + slot, m)
    tl.store(pl_ptr + slot, l)


@triton.jit
def _tempered_vjp_fold_stats_kernel(
    temps_ptr,
    pm_ptr,
    pl_ptr,
    rmax_out_ptr,
    log2_l_out_ptr,
    N_CTAS: tl.constexpr,
) -> None:
    """Fold per-CTA online stats into separate ``(rmax, log2_l)`` for low-T stability.

    ``rmax`` is the row maximum in logit units, as the statistics pass keeps it.
    """
    row = tl.program_id(0).to(tl.int64)
    offs = tl.arange(0, N_CTAS)
    inv_t = 1.0 / tl.load(temps_ptr + row).to(tl.float32)
    m = tl.load(pm_ptr + row * N_CTAS + offs)
    l = tl.load(pl_ptr + row * N_CTAS + offs)
    rmax = tl.max(m, 0)
    l_tot = tl.sum(
        tl.where(m > float("-inf"), l * tl.exp2((m - rmax) * inv_t * _LOG2E), 0.0),
        0,
    )
    tl.store(rmax_out_ptr + row, rmax)
    tl.store(log2_l_out_ptr + row, tl.log2(l_tot))


@triton.jit
def _tempered_vjp_write_grad_kernel(
    logits_ptr,
    logits_stride,
    out_ptr,
    out_stride,
    temps_ptr,
    labels_ptr,
    grad_ptr,
    rmax_ptr,
    log2_l_ptr,
    vocab_size,
    BLOCK: tl.constexpr,
    TPC: tl.constexpr,
) -> None:
    """Pass-2 in-place tempered softmax gradient ``dL/d(logits) = (dL/dz) / temp``."""
    row = tl.program_id(0).to(tl.int64)
    pid_t = tl.program_id(1)
    l_stride_i64 = logits_stride + tl.zeros((), dtype=tl.int64)
    o_stride_i64 = out_stride + tl.zeros((), dtype=tl.int64)
    row_in = logits_ptr + row * l_stride_i64
    row_out = out_ptr + row * o_stride_i64
    temp = tl.load(temps_ptr + row).to(tl.float32)
    inv_t = 1.0 / temp
    rmax = tl.load(rmax_ptr + row)
    log2_l = tl.load(log2_l_ptr + row)
    g_scaled = tl.load(grad_ptr + row) * inv_t
    lbl = tl.load(labels_ptr + row).to(tl.int64)
    base_tile = pid_t * TPC
    for k in tl.static_range(TPC):
        col = tl.max_contiguous((base_tile + k) * BLOCK + tl.arange(0, BLOCK), 16)
        in_bounds = col < vocab_size
        raw = tl.load(row_in + col, mask=in_bounds, other=float("-inf")).to(tl.float32)
        # Gap in logit units first, as the statistics pass: exactly 0 at the row maximum.
        p = tl.where(
            in_bounds & (raw > float("-inf")),
            tl.exp2(tl.fma((raw - rmax) * inv_t, _LOG2E, -log2_l)),
            0.0,
        )
        res = -p * g_scaled
        res = tl.where(col == lbl, res + g_scaled, res)
        grad_logit = tl.where(raw > float("-inf"), res, 0.0)
        tl.store(row_out + col, grad_logit, mask=in_bounds)


def selected_logprob_logits_vjp(logits, labels, grad_selected):
    """First-order VJP without a probability buffer or BF16-to-FP32 matrix.

    Labels must already be valid vocabulary indices, as required by the forward
    caller contract. The caller retains the native expression for higher derivatives.
    """
    if (logits.ndim != 2 or logits.shape[1] not in _EXACT_NATIVE_VJP_VOCABS or not logits.is_cuda
            or logits.dtype not in (torch.float32, torch.bfloat16)):
        raise ValueError(
            f"selected softmax VJP requires CUDA BF16/FP32 logits [R,V] with V in {_EXACT_NATIVE_VJP_VOCABS}"
        )
    rows = logits.shape[0]
    vocab_size = int(logits.shape[1])
    if (labels.shape != (rows,) or labels.dtype not in (torch.int32, torch.int64)
            or grad_selected.shape != (rows,) or grad_selected.dtype != torch.float32
            or labels.device != logits.device or grad_selected.device != logits.device):
        raise ValueError("selected softmax VJP requires matching labels and FP32 gradients")
    source = logits.contiguous()
    output = torch.empty_like(source)
    with torch.cuda.device(source.device):
        if 0 < rows <= 64:
            from .softmax_split import _split_selected_logits_vjp
            _split_selected_logits_vjp(source, grad_selected.contiguous(), labels.contiguous(), output)
        elif rows:
            _selected_logits_vjp[(rows,)](
                source, grad_selected.contiguous(), labels.contiguous(), output, vocab_size,
                num_warps=32, maxnreg=32, enable_fp_fusion=False,
            )
    return output


def selected_logprob_logits_vjp_fast(
    logits: torch.Tensor,
    labels: torch.Tensor,
    grad_selected: torch.Tensor,
    *,
    out: torch.Tensor | None = None,
    workspace: dict | None = None,
) -> torch.Tensor:
    """Fast 2-pass online Triton selected-logprob VJP with optional in-place ``out=logits``."""
    if (
        logits.ndim != 2
        or logits.shape[1] <= 0
        or not logits.is_cuda
        or logits.dtype not in (torch.float32, torch.bfloat16)
    ):
        raise ValueError("fast selected softmax VJP requires CUDA BF16/FP32 logits [R,V] with V > 0")
    rows = int(logits.shape[0])
    vocab_size = int(logits.shape[1])
    if (
        labels.shape != (rows,)
        or labels.dtype not in (torch.int32, torch.int64)
        or grad_selected.shape != (rows,)
        or grad_selected.dtype != torch.float32
        or labels.device != logits.device
        or grad_selected.device != logits.device
    ):
        raise ValueError("fast selected softmax VJP requires matching labels and FP32 gradients")
    source = logits if logits.is_contiguous() else logits.contiguous()
    if out is None:
        output = torch.empty_like(source)
    else:
        if (
            tuple(out.shape) != tuple(source.shape)
            or out.dtype != source.dtype
            or out.device != source.device
            or not out.is_contiguous()
        ):
            raise ValueError("fast selected softmax VJP output must match logits shape/dtype/device")
        output = out
    if rows == 0:
        return output

    tpc = max(1, triton.cdiv(vocab_size, _FAST_VJP_CTAS * _FAST_VJP_BLOCK))
    labels_c = labels if labels.is_contiguous() else labels.contiguous()
    grad_c = grad_selected if grad_selected.is_contiguous() else grad_selected.contiguous()
    with torch.cuda.device(source.device):
        pm = _ws_1d(workspace, "vjp_pm", rows * _FAST_VJP_CTAS, source.device, torch.float32)
        pl = _ws_1d(workspace, "vjp_pl", rows * _FAST_VJP_CTAS, source.device, torch.float32)
        lse_log2 = _ws_1d(workspace, "vjp_lse", rows, source.device, torch.float32)
        _vjp_online_stats_kernel[(rows, _FAST_VJP_CTAS)](
            source,
            source.stride(0),
            pm,
            pl,
            vocab_size,
            N_CTAS=_FAST_VJP_CTAS,
            BLOCK=_FAST_VJP_BLOCK,
            TPC=tpc,
            num_warps=4,
        )
        _vjp_fold_stats_kernel[(rows,)](
            pm,
            pl,
            lse_log2,
            N_CTAS=_FAST_VJP_CTAS,
            num_warps=1,
        )
        _vjp_write_grad_kernel[(rows, _FAST_VJP_CTAS)](
            source,
            source.stride(0),
            output,
            output.stride(0),
            labels_c,
            grad_c,
            lse_log2,
            vocab_size,
            BLOCK=_FAST_VJP_BLOCK,
            TPC=tpc,
            num_warps=4,
        )
    return output


def selected_logprob_tempered_vjp_fast(
    logits: torch.Tensor,
    labels: torch.Tensor,
    grad_selected: torch.Tensor,
    temperatures: torch.Tensor,
    *,
    out: torch.Tensor | None = None,
    workspace: dict | None = None,
) -> torch.Tensor:
    """Fast 2-pass online tempered selected-logprob VJP overwriting ``out`` in-place."""
    if (
        logits.ndim != 2
        or logits.shape[1] <= 0
        or not logits.is_cuda
        or logits.dtype not in (torch.float32, torch.bfloat16)
    ):
        raise ValueError(
            "fast tempered selected softmax VJP requires CUDA BF16/FP32 logits [R,V] with V > 0"
        )
    rows = int(logits.shape[0])
    vocab_size = int(logits.shape[1])
    if (
        labels.shape != (rows,)
        or labels.dtype not in (torch.int32, torch.int64)
        or grad_selected.shape != (rows,)
        or grad_selected.dtype != torch.float32
        or temperatures.shape != (rows,)
        or temperatures.dtype not in (torch.float32, torch.bfloat16)
        or labels.device != logits.device
        or grad_selected.device != logits.device
        or temperatures.device != logits.device
    ):
        raise ValueError(
            "fast tempered selected softmax VJP requires matching labels, FP32 gradients, and temperatures"
        )
    source = logits if logits.is_contiguous() else logits.contiguous()
    if out is None:
        output = torch.empty_like(source)
    else:
        if (
            tuple(out.shape) != tuple(source.shape)
            or out.dtype != source.dtype
            or out.device != source.device
            or not out.is_contiguous()
        ):
            raise ValueError(
                "fast tempered selected softmax VJP output must match logits shape/dtype/device"
            )
        output = out
    if rows == 0:
        return output
    tpc = max(1, triton.cdiv(vocab_size, _FAST_VJP_CTAS * _FAST_VJP_BLOCK))
    labels_c = labels if labels.is_contiguous() else labels.contiguous()
    grad_c = grad_selected if grad_selected.is_contiguous() else grad_selected.contiguous()
    temps_c = temperatures if temperatures.is_contiguous() else temperatures.contiguous()
    with torch.cuda.device(source.device):
        pm = _ws_1d(workspace, "vjp_pm", rows * _FAST_VJP_CTAS, source.device, torch.float32)
        pl = _ws_1d(workspace, "vjp_pl", rows * _FAST_VJP_CTAS, source.device, torch.float32)
        rmax = _ws_1d(workspace, "vjp_rmax", rows, source.device, torch.float32)
        log2_l = _ws_1d(workspace, "vjp_log2_l", rows, source.device, torch.float32)
        _tempered_vjp_online_stats_kernel[(rows, _FAST_VJP_CTAS)](
            source,
            source.stride(0),
            temps_c,
            pm,
            pl,
            vocab_size,
            N_CTAS=_FAST_VJP_CTAS,
            BLOCK=_FAST_VJP_BLOCK,
            TPC=tpc,
            num_warps=4,
        )
        _tempered_vjp_fold_stats_kernel[(rows,)](
            temps_c,
            pm,
            pl,
            rmax,
            log2_l,
            N_CTAS=_FAST_VJP_CTAS,
            num_warps=1,
        )
        _tempered_vjp_write_grad_kernel[(rows, _FAST_VJP_CTAS)](
            source,
            source.stride(0),
            output,
            output.stride(0),
            temps_c,
            labels_c,
            grad_c,
            rmax,
            log2_l,
            vocab_size,
            BLOCK=_FAST_VJP_BLOCK,
            TPC=tpc,
            num_warps=4,
        )
    return output


__all__ = [
    "_tempered_vjp_fold_stats_kernel",
    "_tempered_vjp_online_stats_kernel",
    "_tempered_vjp_write_grad_kernel",
    "selected_logprob_logits_vjp",
    "selected_logprob_logits_vjp_fast",
    "selected_logprob_tempered_vjp_fast",
]
