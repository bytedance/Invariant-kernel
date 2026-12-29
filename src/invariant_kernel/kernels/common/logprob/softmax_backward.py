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
from pathlib import Path
import threading
from typing import Any

import torch
import triton
import triton.language as tl
from triton.experimental import gluon
from triton.experimental.gluon import language as gl
from triton.experimental.gluon.language._core import builtin
from triton.language.extra.cuda import libdevice

from ..arch import (
    cute_arch_tag,
    cute_compile_options,
    is_sm100 as _arch_is_sm100,
    is_sm103 as _arch_is_sm103,
    sm_count as _arch_sm_count,
)
from ..cute_aot_cache import load_or_compile_cute_aot
from .sm100_selected import _ws_1d

try:
    import cutlass
    import cutlass.cute as cute
    from cutlass import Float32, Int32, Int64, Uint32
    from cutlass._mlir.dialects import llvm
    from cutlass.cutlass_dsl import dsl_user_op

    from .. import cute_ptx_math as _ptx_math
    from .. import cute_ptx_mem as _ptx_mem
    from ..cute_ptx_math import _mul_rn
    from ..cute_ptx_mem import (
        ld_global_f32,
        ld_global_nc_u64,
        ld_global_s32,
        st_global_cs_v4_u32,
    )

    _HAS_SM100_CUTE = True
    _VJP_AOT_SOURCES: tuple[Path, ...] = (
        Path(__file__).resolve(),
        Path(_ptx_math.__file__).resolve(),
        Path(_ptx_mem.__file__).resolve(),
    )
except Exception:  # pragma: no cover - CPU / non-CuTe environments
    _HAS_SM100_CUTE = False
    _VJP_AOT_SOURCES = (Path(__file__).resolve(),)


_exp = builtin(libdevice.exp)
_LOG2E = tl.constexpr(1.4426950408889634)
_LOG2E_F32 = 1.4426950408889634
_EXACT_NATIVE_VJP_VOCABS = (154_880, 248_320)
_FAST_VJP_BLOCK = 2048
_FAST_VJP_CTAS = 32
_OPT_VJP_BLOCK = 2048
_VJP_2B_BLOCK = 4096
_VJP_2A_THREADS = 256
_VJP_2A_GRID_MULT = 4
_VJP_2A_GRID_MULT_IP = 512
_VJP_2A_GRID_MULT_OOP_LARGE = 256
_VJP_2A_GRID_MULT_OOP_SMALL = 128
_VJP_2A_TILE_VECS = _VJP_2A_THREADS * 4
_VJP_2A_TILE_ELEMS = _VJP_2A_TILE_VECS * 8
_VJP_2A_STEP_BYTES = _VJP_2A_THREADS * 16
_VJP_CUTE_LOCK = threading.Lock()
_VJP_CUTE_RUNNERS: dict[tuple[Any, ...], Any] = {}


def _is_vjp_1pass_bf16_eligible(
    source: torch.Tensor,
    output: torch.Tensor,
    labels_c: torch.Tensor,
    grad_c: torch.Tensor,
    lse_c: torch.Tensor,
) -> bool:
    vocab_size = int(source.shape[1])
    if (
        source.dtype is not torch.bfloat16
        or output.dtype is not torch.bfloat16
        or vocab_size <= 0
        or (vocab_size & 7) != 0
        or source.stride(1) != 1
        or output.stride(1) != 1
        or (source.data_ptr() & 15) != 0
        or (output.data_ptr() & 15) != 0
        or ((int(source.stride(0)) * 2) & 15) != 0
        or ((int(output.stride(0)) * 2) & 15) != 0
        or (lse_c.data_ptr() & 3) != 0
        or (grad_c.data_ptr() & 3) != 0
        or labels_c.dtype not in (torch.int32, torch.int64)
    ):
        return False
    return (labels_c.data_ptr() & (7 if labels_c.dtype is torch.int64 else 3)) == 0


def _plan_vjp_2b_grid(rows: int, vocab_size: int) -> tuple[int, int, int]:
    block = _VJP_2B_BLOCK
    total_tiles = triton.cdiv(vocab_size, block)
    tpc = 2 if rows <= 32 else 4
    n_ctas = max(1, triton.cdiv(total_tiles, tpc))
    return block, tpc, n_ctas


def _plan_opt_vjp_grid(rows: int, vocab_size: int) -> tuple[int, int, int]:
    """Low-waste (BLOCK, TPC, N_CTAS) grid eliminating masked-tail CTA waste."""
    block = _OPT_VJP_BLOCK
    total_tiles = triton.cdiv(vocab_size, block)
    tpc = 2 if rows <= 32 else 4
    n_ctas = max(1, triton.cdiv(total_tiles, tpc))
    return block, tpc, n_ctas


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


@triton.jit(do_not_specialize=["num_rows"])
def _fold_forward_lse_stats_kernel(
    row_max_ptr,
    partial_sum_t_ptr,
    out_a_ptr,
    out_b_ptr,
    num_rows,
    NUM_TILES: tl.constexpr,
    BLOCK_R: tl.constexpr = 128,
    TEMPERED: tl.constexpr = False,
) -> None:
    """Fold forward split-tile (row_max, partial_sum_t) into backward LSE stats."""
    rows = tl.program_id(0).to(tl.int64) * BLOCK_R + tl.arange(0, BLOCK_R).to(tl.int64)
    nr_i64 = num_rows + tl.zeros((), dtype=tl.int64)
    mask = rows < nr_i64
    rmax = tl.load(row_max_ptr + rows, mask=mask, other=0.0)
    se = tl.zeros((BLOCK_R,), dtype=tl.float32)
    for t in range(NUM_TILES):
        se += tl.load(partial_sum_t_ptr + t * nr_i64 + rows, mask=mask, other=0.0)
    log2_se = tl.log2(se)
    if TEMPERED:
        tl.store(out_a_ptr + rows, rmax, mask=mask)
        tl.store(out_b_ptr + rows, log2_se, mask=mask)
    else:
        tl.store(out_a_ptr + rows, rmax * _LOG2E + log2_se, mask=mask)


def fold_forward_lse_stats(
    row_max: torch.Tensor,
    partial_sum_t: torch.Tensor,
    out_a: torch.Tensor,
    *,
    num_tiles: int,
    out_b: torch.Tensor | None = None,
) -> None:
    """Collect ``lse_log2`` (or ``(rmax, log2_l)`` when ``out_b`` is set) from L2-hot forward stats."""
    num_rows = int(row_max.shape[0])
    if num_rows == 0:
        return
    block_r = 128
    tempered = out_b is not None
    with torch.cuda.device(row_max.device):
        _fold_forward_lse_stats_kernel[(triton.cdiv(num_rows, block_r),)](
            row_max,
            partial_sum_t,
            out_a,
            out_b if tempered else out_a,
            num_rows,
            NUM_TILES=int(num_tiles),
            BLOCK_R=block_r,
            TEMPERED=tempered,
            num_warps=4,
        )


@triton.jit
def _vjp_online_stats_opt_kernel(
    logits_ptr,
    logits_stride,
    pm_ptr,
    pl_ptr,
    vocab_size,
    N_CTAS: tl.constexpr,
    BLOCK: tl.constexpr,
    TPC: tl.constexpr,
) -> None:
    """Low-waste Pass-1 online softmax stats with streaming .cs reads."""
    row = tl.program_id(0).to(tl.int64)
    pid_t = tl.program_id(1)
    stride_i64 = logits_stride + tl.zeros((), dtype=tl.int64)
    row_ptr = logits_ptr + row * stride_i64
    base_col = pid_t * (TPC * BLOCK)
    offs = tl.arange(0, BLOCK)
    m = float("-inf")
    l = 0.0
    if base_col + TPC * BLOCK <= vocab_size:
        for k in tl.static_range(TPC):
            col = tl.max_contiguous(base_col + k * BLOCK + offs, 16)
            v = tl.load(row_ptr + col, eviction_policy="evict_first").to(tl.float32)
            m_tile = tl.max(v, 0)
            m_new = tl.maximum(m, m_tile)
            scale_old = tl.where(m > float("-inf"), tl.exp2((m - m_new) * _LOG2E), 0.0)
            e_tile = tl.where(v > float("-inf"), tl.exp2((v - m_new) * _LOG2E), 0.0)
            l = l * scale_old + tl.sum(e_tile, 0)
            m = m_new
    else:
        for k in tl.static_range(TPC):
            tile_col = base_col + k * BLOCK
            if tile_col < vocab_size:
                col = tl.max_contiguous(tile_col + offs, 16)
                in_bounds = col < vocab_size
                v = tl.load(
                    row_ptr + col,
                    mask=in_bounds,
                    other=float("-inf"),
                    eviction_policy="evict_first",
                ).to(tl.float32)
                m_tile = tl.max(v, 0)
                m_new = tl.maximum(m, m_tile)
                scale_old = tl.where(m > float("-inf"), tl.exp2((m - m_new) * _LOG2E), 0.0)
                e_tile = tl.where(
                    in_bounds & (v > float("-inf")), tl.exp2((v - m_new) * _LOG2E), 0.0
                )
                l = l * scale_old + tl.sum(e_tile, 0)
                m = m_new
    slot = row * N_CTAS + pid_t
    tl.store(pm_ptr + slot, m)
    tl.store(pl_ptr + slot, l)


@triton.jit
def _vjp_fold_stats_opt_kernel(
    pm_ptr,
    pl_ptr,
    lse_log2_ptr,
    N_CTAS: tl.constexpr,
    N_CTAS_POW2: tl.constexpr,
) -> None:
    row = tl.program_id(0).to(tl.int64)
    offs = tl.arange(0, N_CTAS_POW2)
    valid = offs < N_CTAS
    base = row * N_CTAS + offs
    pm = tl.load(pm_ptr + base, mask=valid, other=float("-inf"))
    pl = tl.load(pl_ptr + base, mask=valid, other=0.0)
    rmax = tl.max(pm, 0)
    scale = tl.where(valid & (pm > float("-inf")), tl.exp2((pm - rmax) * _LOG2E), 0.0)
    l_tot = tl.sum(pl * scale, 0)
    tl.store(lse_log2_ptr + row, rmax * _LOG2E + tl.log2(l_tot))


@triton.jit
def _vjp_write_grad_opt_kernel(
    logits_ptr,
    logits_stride,
    out_ptr,
    out_stride,
    labels_ptr,
    grad_ptr,
    lse_ptr,
    vocab_size,
    BLOCK: tl.constexpr,
    TPC: tl.constexpr,
    IS_LOG2_LSE: tl.constexpr = True,
) -> None:
    """Single-pass streaming VJP writer using precomputed or folded LSE with .cs eviction."""
    row = tl.program_id(0).to(tl.int64)
    pid_t = tl.program_id(1)
    l_stride_i64 = logits_stride + tl.zeros((), dtype=tl.int64)
    o_stride_i64 = out_stride + tl.zeros((), dtype=tl.int64)
    row_in = logits_ptr + row * l_stride_i64
    row_out = out_ptr + row * o_stride_i64
    lse_val = tl.load(lse_ptr + row)
    lse_log2 = lse_val if IS_LOG2_LSE else lse_val * _LOG2E
    g = tl.load(grad_ptr + row)
    lbl = tl.load(labels_ptr + row).to(tl.int64)
    base_col = pid_t * (TPC * BLOCK)
    offs = tl.arange(0, BLOCK)
    if base_col + TPC * BLOCK <= vocab_size:
        for k in tl.static_range(TPC):
            tile_col = base_col + k * BLOCK
            col = tl.max_contiguous(tile_col + offs, 16)
            v = tl.load(row_in + col, eviction_policy="evict_first").to(tl.float32)
            finite = v > float("-inf")
            p = tl.where(finite, tl.exp2(v * _LOG2E - lse_log2), 0.0)
            res = -p * g
            if (lbl >= tile_col) & (lbl < tile_col + BLOCK):
                res = tl.where(col == lbl, res + g, res)
            res = tl.where(finite, res, 0.0)
            tl.store(row_out + col, res, eviction_policy="evict_first")
    else:
        for k in tl.static_range(TPC):
            tile_col = base_col + k * BLOCK
            if tile_col < vocab_size:
                col = tl.max_contiguous(tile_col + offs, 16)
                in_bounds = col < vocab_size
                v = tl.load(
                    row_in + col,
                    mask=in_bounds,
                    other=float("-inf"),
                    eviction_policy="evict_first",
                ).to(tl.float32)
                finite = in_bounds & (v > float("-inf"))
                p = tl.where(finite, tl.exp2(v * _LOG2E - lse_log2), 0.0)
                res = -p * g
                if (lbl >= tile_col) & (lbl < tile_col + BLOCK):
                    res = tl.where(col == lbl, res + g, res)
                res = tl.where(finite, res, 0.0)
                tl.store(row_out + col, res, mask=in_bounds, eviction_policy="evict_first")


@triton.jit
def _vjp_write_grad_2b_kernel(
    logits_ptr,
    logits_stride,
    out_ptr,
    out_stride,
    labels_ptr,
    grad_ptr,
    lse_ptr,
    vocab_size,
    BLOCK: tl.constexpr,
    TPC: tl.constexpr,
    IS_LOG2_LSE: tl.constexpr = True,
    IN_PLACE: tl.constexpr = False,
) -> None:
    """Route-2B 1-pass streaming VJP writer with single-pointer in-place specialization."""
    row = tl.program_id(0).to(tl.int64)
    pid_t = tl.program_id(1)
    l_stride_i64 = logits_stride + tl.zeros((), dtype=tl.int64)
    row_in = logits_ptr + row * l_stride_i64
    if IN_PLACE:
        row_out = row_in
    else:
        o_stride_i64 = out_stride + tl.zeros((), dtype=tl.int64)
        row_out = out_ptr + row * o_stride_i64
    lse_val = tl.load(lse_ptr + row)
    lse_log2 = lse_val if IS_LOG2_LSE else lse_val * _LOG2E
    neg_lse = -lse_log2
    g = tl.load(grad_ptr + row)
    neg_g = -g
    lbl = tl.load(labels_ptr + row).to(tl.int64)
    base_col = pid_t * (TPC * BLOCK)
    offs = tl.arange(0, BLOCK)
    if base_col + TPC * BLOCK <= vocab_size:
        for k in tl.static_range(TPC):
            tile_col = base_col + k * BLOCK
            col = tl.max_contiguous(tile_col + offs, 16)
            v = tl.load(row_in + col, eviction_policy="evict_first").to(tl.float32)
            finite = v > float("-inf")
            p = tl.exp2(v * _LOG2E + neg_lse)
            res = p * neg_g
            if (lbl >= tile_col) & (lbl < tile_col + BLOCK):
                res = tl.where(col == lbl, res + g, res)
            res = tl.where(finite, res, 0.0)
            tl.store(row_out + col, res, eviction_policy="evict_first")
    else:
        for k in tl.static_range(TPC):
            tile_col = base_col + k * BLOCK
            if tile_col < vocab_size:
                col = tl.max_contiguous(tile_col + offs, 16)
                in_bounds = col < vocab_size
                v = tl.load(
                    row_in + col,
                    mask=in_bounds,
                    other=float("-inf"),
                    eviction_policy="evict_first",
                ).to(tl.float32)
                finite = in_bounds & (v > float("-inf"))
                p = tl.exp2(v * _LOG2E + neg_lse)
                res = p * neg_g
                if (lbl >= tile_col) & (lbl < tile_col + BLOCK):
                    res = tl.where(col == lbl, res + g, res)
                res = tl.where(finite, res, 0.0)
                tl.store(row_out + col, res, mask=in_bounds, eviction_policy="evict_first")


if _HAS_SM100_CUTE:

    from ..cute_ptx_mem import ld_global_evict_first_v4_u32 as _ld_global_evict_first_v4_u32

    from ..cute_ptx_math import _neg_f32

    _VJP_BF16X8_NOLBL_PTX = (
        "{\n"
        + "\n".join(
            f"  .reg .u32 ul{k}, uh{k};\n"
            f"  .reg .f32 fl{k}, fh{k}, al{k}, ah{k}, pl{k}, ph{k}, rl{k}, rh{k};\n"
            f"  .reg .pred ql{k}, qh{k};"
            for k in range(4)
        )
        + "\n"
        + "\n".join(
            f"  shl.b32 ul{k}, ${4 + k}, 16;\n"
            f"  and.b32 uh{k}, ${4 + k}, 0xffff0000;\n"
            f"  mov.b32 fl{k}, ul{k};\n"
            f"  mov.b32 fh{k}, uh{k};\n"
            f"  fma.rn.f32 al{k}, fl{k}, 0f3FB8AA3B, $8;\n"
            f"  fma.rn.f32 ah{k}, fh{k}, 0f3FB8AA3B, $8;\n"
            f"  ex2.approx.ftz.f32 pl{k}, al{k};\n"
            f"  ex2.approx.ftz.f32 ph{k}, ah{k};\n"
            f"  mul.rn.f32 rl{k}, pl{k}, $9;\n"
            f"  mul.rn.f32 rh{k}, ph{k}, $9;\n"
            f"  setp.gt.f32 ql{k}, fl{k}, 0fFF800000;\n"
            f"  setp.gt.f32 qh{k}, fh{k}, 0fFF800000;\n"
            f"  selp.f32 rl{k}, rl{k}, 0f00000000, ql{k};\n"
            f"  selp.f32 rh{k}, rh{k}, 0f00000000, qh{k};\n"
            f"  cvt.rn.bf16x2.f32 ${k}, rh{k}, rl{k};"
            for k in range(4)
        )
        + "\n}"
    )

    @dsl_user_op
    def _vjp_bf16x8_nolbl(
        u0: Uint32,
        u1: Uint32,
        u2: Uint32,
        u3: Uint32,
        neg_lse: Float32,
        neg_g: Float32,
        *,
        loc=None,
        ip=None,
    ):
        u32 = Uint32.mlir_type
        struct_ty = llvm.StructType.get_literal([u32] * 4)
        res = llvm.inline_asm(
            struct_ty,
            [
                Uint32(u0).ir_value(loc=loc, ip=ip),
                Uint32(u1).ir_value(loc=loc, ip=ip),
                Uint32(u2).ir_value(loc=loc, ip=ip),
                Uint32(u3).ir_value(loc=loc, ip=ip),
                Float32(neg_lse).ir_value(loc=loc, ip=ip),
                Float32(neg_g).ir_value(loc=loc, ip=ip),
            ],
            _VJP_BF16X8_NOLBL_PTX,
            "=r,=r,=r,=r,r,r,r,r,f,f",
            has_side_effects=False,
            is_align_stack=False,
            loc=loc,
            ip=ip,
        )
        return tuple(Uint32(llvm.extractvalue(u32, res, [i], loc=loc, ip=ip)) for i in range(4))

    @dsl_user_op
    def _vjp_bf16x2_lbl(
        u: Uint32,
        col_even: Int64,
        lbl: Int64,
        neg_lse: Float32,
        neg_g: Float32,
        g: Float32,
        *,
        loc=None,
        ip=None,
    ) -> Uint32:
        return Uint32(
            llvm.inline_asm(
                Uint32.mlir_type,
                [
                    Uint32(u).ir_value(loc=loc, ip=ip),
                    Int64(col_even).ir_value(loc=loc, ip=ip),
                    Int64(lbl).ir_value(loc=loc, ip=ip),
                    Float32(neg_lse).ir_value(loc=loc, ip=ip),
                    Float32(neg_g).ir_value(loc=loc, ip=ip),
                    Float32(g).ir_value(loc=loc, ip=ip),
                ],
                """{
                    .reg .u32 ul, uh;
                    .reg .s64 col_odd;
                    .reg .f32 fl, fh, al, ah, pl, ph, rl, rh, rl_lbl, rh_lbl;
                    .reg .pred ql, qh, ml, mh;
                    shl.b32 ul, $1, 16;
                    and.b32 uh, $1, 0xffff0000;
                    mov.b32 fl, ul;
                    mov.b32 fh, uh;
                    fma.rn.f32 al, fl, 0f3FB8AA3B, $4;
                    fma.rn.f32 ah, fh, 0f3FB8AA3B, $4;
                    ex2.approx.ftz.f32 pl, al;
                    ex2.approx.ftz.f32 ph, ah;
                    mul.rn.f32 rl, pl, $5;
                    mul.rn.f32 rh, ph, $5;
                    add.rn.f32 rl_lbl, rl, $6;
                    add.rn.f32 rh_lbl, rh, $6;
                    setp.eq.s64 ml, $2, $3;
                    add.s64 col_odd, $2, 1;
                    setp.eq.s64 mh, col_odd, $3;
                    selp.f32 rl, rl_lbl, rl, ml;
                    selp.f32 rh, rh_lbl, rh, mh;
                    setp.gt.f32 ql, fl, 0fFF800000;
                    setp.gt.f32 qh, fh, 0fFF800000;
                    selp.f32 rl, rl, 0f00000000, ql;
                    selp.f32 rh, rh, 0f00000000, qh;
                    cvt.rn.bf16x2.f32 $0, rh, rl;
                }""",
                "=r,r,l,l,f,f,f",
                has_side_effects=False,
                is_align_stack=False,
                loc=loc,
                ip=ip,
            )
        )

    @cute.jit
    def _vjp_store_v4_maybe_lbl(
        p_out: Int64,
        u0: Uint32,
        u1: Uint32,
        u2: Uint32,
        u3: Uint32,
        col0: Int64,
        lbl: Int64,
        neg_lse: Float32,
        neg_g: Float32,
        g: Float32,
    ):
        o0, o1, o2, o3 = _vjp_bf16x8_nolbl(u0, u1, u2, u3, neg_lse, neg_g)
        if lbl >= col0 and lbl < col0 + Int64(8):
            o0 = _vjp_bf16x2_lbl(u0, col0, lbl, neg_lse, neg_g, g)
            o1 = _vjp_bf16x2_lbl(u1, col0 + Int64(2), lbl, neg_lse, neg_g, g)
            o2 = _vjp_bf16x2_lbl(u2, col0 + Int64(4), lbl, neg_lse, neg_g, g)
            o3 = _vjp_bf16x2_lbl(u3, col0 + Int64(6), lbl, neg_lse, neg_g, g)
        st_global_cs_v4_u32(p_out, o0, o1, o2, o3)

    @cute.jit
    def _run_vjp_1pass_persistent(
        in_base: Int64,
        out_base: Int64,
        lse_base: Int64,
        grad_base: Int64,
        lbl_base: Int64,
        rows: Int64,
        num_vecs: Int64,
        tiles_per_row: Int64,
        in_row_stride_bytes: Int64,
        out_row_stride_bytes: Int64,
        grid_x: Int32,
        is_log2_lse: cutlass.Constexpr[bool],
        lbl_is_i64: cutlass.Constexpr[bool],
    ):
        bidx, _, _ = cute.arch.block_idx()
        tidx, _, _ = cute.arch.thread_idx()
        tidx64 = Int64(tidx)
        tidx_byte_off = tidx64 * Int64(16)
        grid64 = Int64(grid_x)
        stride_rows = grid64 // tiles_per_row
        stride_chunks = grid64 - stride_rows * tiles_per_row
        row = Int64(bidx) // tiles_per_row
        chunk_idx = Int64(bidx) - row * tiles_per_row

        while row < rows:
            lse_val = ld_global_f32(lse_base + row * Int64(4))
            if cutlass.const_expr(not is_log2_lse):
                lse_val = _mul_rn(lse_val, Float32(_LOG2E_F32))
            neg_lse = _neg_f32(lse_val)
            g = ld_global_f32(grad_base + row * Int64(4))
            neg_g = _neg_f32(g)
            if cutlass.const_expr(lbl_is_i64):
                lbl = ld_global_nc_u64(lbl_base + row * Int64(8))
            else:
                lbl = Int64(ld_global_s32(lbl_base + row * Int64(4)))

            tile_vec_base = chunk_idx * Int64(_VJP_2A_TILE_VECS)
            tile_col_start = tile_vec_base * Int64(8)
            tile_byte_off = tile_vec_base * Int64(16)
            p_in0 = in_base + row * in_row_stride_bytes + tile_byte_off + tidx_byte_off
            p_out0 = out_base + row * out_row_stride_bytes + tile_byte_off + tidx_byte_off

            if tile_vec_base + Int64(_VJP_2A_TILE_VECS) <= num_vecs:
                a0, a1, a2, a3 = _ld_global_evict_first_v4_u32(p_in0)
                b0, b1, b2, b3 = _ld_global_evict_first_v4_u32(p_in0 + Int64(_VJP_2A_STEP_BYTES))
                c0, c1, c2, c3 = _ld_global_evict_first_v4_u32(p_in0 + Int64(2 * _VJP_2A_STEP_BYTES))
                d0, d1, d2, d3 = _ld_global_evict_first_v4_u32(p_in0 + Int64(3 * _VJP_2A_STEP_BYTES))
                if lbl >= tile_col_start and lbl < tile_col_start + Int64(_VJP_2A_TILE_ELEMS):
                    col_a = tile_col_start + tidx64 * Int64(8)
                    _vjp_store_v4_maybe_lbl(p_out0, a0, a1, a2, a3, col_a, lbl, neg_lse, neg_g, g)
                    _vjp_store_v4_maybe_lbl(
                        p_out0 + Int64(_VJP_2A_STEP_BYTES),
                        b0, b1, b2, b3, col_a + Int64(2048), lbl, neg_lse, neg_g, g,
                    )
                    _vjp_store_v4_maybe_lbl(
                        p_out0 + Int64(2 * _VJP_2A_STEP_BYTES),
                        c0, c1, c2, c3, col_a + Int64(4096), lbl, neg_lse, neg_g, g,
                    )
                    _vjp_store_v4_maybe_lbl(
                        p_out0 + Int64(3 * _VJP_2A_STEP_BYTES),
                        d0, d1, d2, d3, col_a + Int64(6144), lbl, neg_lse, neg_g, g,
                    )
                else:
                    oa0, oa1, oa2, oa3 = _vjp_bf16x8_nolbl(a0, a1, a2, a3, neg_lse, neg_g)
                    st_global_cs_v4_u32(p_out0, oa0, oa1, oa2, oa3)
                    ob0, ob1, ob2, ob3 = _vjp_bf16x8_nolbl(b0, b1, b2, b3, neg_lse, neg_g)
                    st_global_cs_v4_u32(p_out0 + Int64(_VJP_2A_STEP_BYTES), ob0, ob1, ob2, ob3)
                    oc0, oc1, oc2, oc3 = _vjp_bf16x8_nolbl(c0, c1, c2, c3, neg_lse, neg_g)
                    st_global_cs_v4_u32(p_out0 + Int64(2 * _VJP_2A_STEP_BYTES), oc0, oc1, oc2, oc3)
                    od0, od1, od2, od3 = _vjp_bf16x8_nolbl(d0, d1, d2, d3, neg_lse, neg_g)
                    st_global_cs_v4_u32(p_out0 + Int64(3 * _VJP_2A_STEP_BYTES), od0, od1, od2, od3)
            else:
                for k in cutlass.range_constexpr(4):
                    vec_idx = tile_vec_base + Int64(k * _VJP_2A_THREADS) + tidx64
                    if vec_idx < num_vecs:
                        step_off = Int64(k * _VJP_2A_STEP_BYTES)
                        u0, u1, u2, u3 = _ld_global_evict_first_v4_u32(p_in0 + step_off)
                        _vjp_store_v4_maybe_lbl(
                            p_out0 + step_off,
                            u0, u1, u2, u3, vec_idx * Int64(8), lbl, neg_lse, neg_g, g,
                        )

            row = row + stride_rows
            chunk_idx = chunk_idx + stride_chunks
            if chunk_idx >= tiles_per_row:
                chunk_idx = chunk_idx - tiles_per_row
                row = row + Int64(1)

    class _SelectedLogprobVjp1PassIpSm100:
        """Zero-SMEM persistent 1-pass BF16 selected-logprob VJP (single-pointer in-place)."""

        def __init__(self, is_log2_lse: bool = True, lbl_is_i64: bool = True):
            self.is_log2_lse = bool(is_log2_lse)
            self.lbl_is_i64 = bool(lbl_is_i64)

        @cute.jit
        def __call__(
            self,
            mBuf: cute.Tensor,
            mLse: cute.Tensor,
            mGrad: cute.Tensor,
            mLabels: cute.Tensor,
            rows: Int64,
            num_vecs: Int64,
            tiles_per_row: Int64,
            row_stride_bytes: Int64,
            grid_x: Int32,
            stream,
        ):
            self.kernel(
                mBuf, mLse, mGrad, mLabels,
                rows, num_vecs, tiles_per_row, row_stride_bytes, grid_x,
            ).launch(grid=(grid_x, 1, 1), block=(_VJP_2A_THREADS, 1, 1), stream=stream)

        @cute.kernel
        def kernel(
            self,
            mBuf,
            mLse,
            mGrad,
            mLabels,
            rows: Int64,
            num_vecs: Int64,
            tiles_per_row: Int64,
            row_stride_bytes: Int64,
            grid_x: Int32,
        ):
            buf_base = Int64(mBuf.iterator.toint())
            _run_vjp_1pass_persistent(
                buf_base,
                buf_base,
                Int64(mLse.iterator.toint()),
                Int64(mGrad.iterator.toint()),
                Int64(mLabels.iterator.toint()),
                rows,
                num_vecs,
                tiles_per_row,
                row_stride_bytes,
                row_stride_bytes,
                grid_x,
                self.is_log2_lse,
                self.lbl_is_i64,
            )

    class _SelectedLogprobVjp1PassOopSm100:
        """Zero-SMEM persistent 1-pass BF16 selected-logprob VJP (out-of-place)."""

        def __init__(self, is_log2_lse: bool = True, lbl_is_i64: bool = True):
            self.is_log2_lse = bool(is_log2_lse)
            self.lbl_is_i64 = bool(lbl_is_i64)

        @cute.jit
        def __call__(
            self,
            mIn: cute.Tensor,
            mOut: cute.Tensor,
            mLse: cute.Tensor,
            mGrad: cute.Tensor,
            mLabels: cute.Tensor,
            rows: Int64,
            num_vecs: Int64,
            tiles_per_row: Int64,
            in_row_stride_bytes: Int64,
            out_row_stride_bytes: Int64,
            grid_x: Int32,
            stream,
        ):
            self.kernel(
                mIn, mOut, mLse, mGrad, mLabels,
                rows, num_vecs, tiles_per_row, in_row_stride_bytes, out_row_stride_bytes, grid_x,
            ).launch(grid=(grid_x, 1, 1), block=(_VJP_2A_THREADS, 1, 1), stream=stream)

        @cute.kernel
        def kernel(
            self,
            mIn,
            mOut,
            mLse,
            mGrad,
            mLabels,
            rows: Int64,
            num_vecs: Int64,
            tiles_per_row: Int64,
            in_row_stride_bytes: Int64,
            out_row_stride_bytes: Int64,
            grid_x: Int32,
        ):
            _run_vjp_1pass_persistent(
                Int64(mIn.iterator.toint()),
                Int64(mOut.iterator.toint()),
                Int64(mLse.iterator.toint()),
                Int64(mGrad.iterator.toint()),
                Int64(mLabels.iterator.toint()),
                rows,
                num_vecs,
                tiles_per_row,
                in_row_stride_bytes,
                out_row_stride_bytes,
                grid_x,
                self.is_log2_lse,
                self.lbl_is_i64,
            )


def _get_cute_vjp_1pass_runner(
    *,
    in_place: bool,
    is_log2_lse: bool,
    lbl_is_i64: bool,
    device: torch.device,
) -> Any:
    arch_tag = cute_arch_tag(device)
    key = (
        "selected_logprob_vjp_1pass_sm100_v1",
        bool(in_place),
        bool(is_log2_lse),
        bool(lbl_is_i64),
        arch_tag,
    )
    cached = _VJP_CUTE_RUNNERS.get(key)
    if cached is not None:
        return cached
    if torch.cuda.is_current_stream_capturing():
        return None
    with _VJP_CUTE_LOCK:
        cached = _VJP_CUTE_RUNNERS.get(key)
        if cached is not None:
            return cached
        compile_opts = cute_compile_options("--opt-level 3 --enable-tvm-ffi", device=device)

        def _build():
            stream = cute.runtime.make_fake_stream(use_tvm_ffi_env_stream=True)
            fmat_in = cute.runtime.make_fake_tensor(
                cutlass.BFloat16,
                (cute.sym_int64(), cute.sym_int64()),
                (cute.sym_int64(), 1),
                assumed_align=16,
            )
            flse = cute.runtime.make_fake_tensor(
                Float32, (cute.sym_int64(),), (cute.sym_int64(),), assumed_align=4
            )
            fgrad = cute.runtime.make_fake_tensor(
                Float32, (cute.sym_int64(),), (cute.sym_int64(),), assumed_align=4
            )
            flbl = cute.runtime.make_fake_tensor(
                Int64 if lbl_is_i64 else Int32,
                (cute.sym_int64(),),
                (cute.sym_int64(),),
                assumed_align=8 if lbl_is_i64 else 4,
            )
            if in_place:
                return cute.compile(
                    _SelectedLogprobVjp1PassIpSm100(
                        is_log2_lse=is_log2_lse, lbl_is_i64=lbl_is_i64
                    ),
                    fmat_in, flse, fgrad, flbl,
                    Int64(2), Int64(1024), Int64(2), Int64(16), Int32(2),
                    stream,
                    options=compile_opts,
                )
            fmat_out = cute.runtime.make_fake_tensor(
                cutlass.BFloat16,
                (cute.sym_int64(), cute.sym_int64()),
                (cute.sym_int64(), 1),
                assumed_align=16,
            )
            return cute.compile(
                _SelectedLogprobVjp1PassOopSm100(
                    is_log2_lse=is_log2_lse, lbl_is_i64=lbl_is_i64
                ),
                fmat_in, fmat_out, flse, fgrad, flbl,
                Int64(2), Int64(1024), Int64(2), Int64(16), Int64(16), Int32(2),
                stream,
                options=compile_opts,
            )

        fn = load_or_compile_cute_aot(
            key_parts=key,
            source_files=_VJP_AOT_SOURCES,
            compile_options=compile_opts,
            cuda_arch=arch_tag,
            enable_tvm_ffi=True,
            build_fn=_build,
        )
        _VJP_CUTE_RUNNERS[key] = fn
        return fn


def _try_launch_cute_vjp_1pass(
    source: torch.Tensor,
    output: torch.Tensor,
    labels_c: torch.Tensor,
    grad_c: torch.Tensor,
    lse_c: torch.Tensor,
    *,
    is_log2_lse: bool,
) -> bool:
    if not _HAS_SM100_CUTE or not _arch_is_sm100(source.device):
        return False
    n_sm = _arch_sm_count(source.device)
    if n_sm <= 0:
        return False
    rows = int(source.shape[0])
    vocab_size = int(source.shape[1])
    lbl_is_i64 = labels_c.dtype is torch.int64
    in_place = output.data_ptr() == source.data_ptr()
    runner = _get_cute_vjp_1pass_runner(
        in_place=in_place,
        is_log2_lse=is_log2_lse,
        lbl_is_i64=lbl_is_i64,
        device=source.device,
    )
    if runner is None:
        return False
    num_vecs = vocab_size >> 3
    tiles_per_row = (num_vecs + _VJP_2A_TILE_VECS - 1) // _VJP_2A_TILE_VECS
    total_tiles = rows * tiles_per_row
    # In-place saturates at ~512*SM (near 1 tile/CTA); OOP peaks at 256*SM for large V, 128*SM for <=160K.
    grid_mult = (
        _VJP_2A_GRID_MULT_IP
        if in_place
        else (_VJP_2A_GRID_MULT_OOP_LARGE if vocab_size >= 200_000 else _VJP_2A_GRID_MULT_OOP_SMALL)
    )
    grid_x = max(1, min(total_tiles, grid_mult * n_sm))
    with torch.cuda.device(source.device):
        if in_place:
            runner(
                source,
                lse_c,
                grad_c,
                labels_c,
                rows,
                num_vecs,
                tiles_per_row,
                int(source.stride(0)) * 2,
                grid_x,
            )
        else:
            runner(
                source,
                output,
                lse_c,
                grad_c,
                labels_c,
                rows,
                num_vecs,
                tiles_per_row,
                int(source.stride(0)) * 2,
                int(output.stride(0)) * 2,
                grid_x,
            )
    return True


@triton.jit
def _tempered_vjp_online_stats_opt_kernel(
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
    """Low-waste Pass-1 online tempered softmax stats with streaming .cs reads."""
    row = tl.program_id(0).to(tl.int64)
    pid_t = tl.program_id(1)
    stride_i64 = logits_stride + tl.zeros((), dtype=tl.int64)
    row_ptr = logits_ptr + row * stride_i64
    temp = tl.load(temps_ptr + row).to(tl.float32)
    base_col = pid_t * (TPC * BLOCK)
    offs = tl.arange(0, BLOCK)
    m = float("-inf")
    l = 0.0
    if base_col + TPC * BLOCK <= vocab_size:
        for k in tl.static_range(TPC):
            col = tl.max_contiguous(base_col + k * BLOCK + offs, 16)
            raw = tl.load(row_ptr + col, eviction_policy="evict_first").to(tl.float32)
            v = tl.div_rn(raw, temp)
            m_tile = tl.max(v, 0)
            m_new = tl.maximum(m, m_tile)
            scale_old = tl.where(m > float("-inf"), tl.exp2((m - m_new) * _LOG2E), 0.0)
            e_tile = tl.where(raw > float("-inf"), tl.exp2((v - m_new) * _LOG2E), 0.0)
            l = l * scale_old + tl.sum(e_tile, 0)
            m = m_new
    else:
        for k in tl.static_range(TPC):
            tile_col = base_col + k * BLOCK
            if tile_col < vocab_size:
                col = tl.max_contiguous(tile_col + offs, 16)
                in_bounds = col < vocab_size
                raw = tl.load(
                    row_ptr + col,
                    mask=in_bounds,
                    other=float("-inf"),
                    eviction_policy="evict_first",
                ).to(tl.float32)
                v = tl.div_rn(raw, temp)
                m_tile = tl.max(v, 0)
                m_new = tl.maximum(m, m_tile)
                scale_old = tl.where(m > float("-inf"), tl.exp2((m - m_new) * _LOG2E), 0.0)
                e_tile = tl.where(
                    in_bounds & (raw > float("-inf")), tl.exp2((v - m_new) * _LOG2E), 0.0
                )
                l = l * scale_old + tl.sum(e_tile, 0)
                m = m_new
    slot = row * N_CTAS + pid_t
    tl.store(pm_ptr + slot, m)
    tl.store(pl_ptr + slot, l)


@triton.jit
def _tempered_vjp_fold_stats_opt_kernel(
    pm_ptr,
    pl_ptr,
    rmax_out_ptr,
    log2_l_out_ptr,
    N_CTAS: tl.constexpr,
    N_CTAS_POW2: tl.constexpr,
) -> None:
    row = tl.program_id(0).to(tl.int64)
    offs = tl.arange(0, N_CTAS_POW2)
    valid = offs < N_CTAS
    base = row * N_CTAS + offs
    m = tl.load(pm_ptr + base, mask=valid, other=float("-inf"))
    l = tl.load(pl_ptr + base, mask=valid, other=0.0)
    rmax = tl.max(m, 0)
    l_tot = tl.sum(
        tl.where(valid & (m > float("-inf")), l * tl.exp2((m - rmax) * _LOG2E), 0.0),
        0,
    )
    tl.store(rmax_out_ptr + row, rmax)
    tl.store(log2_l_out_ptr + row, tl.log2(l_tot))


@triton.jit
def _tempered_vjp_write_grad_opt_kernel(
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
    """Single-pass streaming tempered VJP writer using precomputed or folded (rmax, log2_l)."""
    row = tl.program_id(0).to(tl.int64)
    pid_t = tl.program_id(1)
    l_stride_i64 = logits_stride + tl.zeros((), dtype=tl.int64)
    o_stride_i64 = out_stride + tl.zeros((), dtype=tl.int64)
    row_in = logits_ptr + row * l_stride_i64
    row_out = out_ptr + row * o_stride_i64
    temp = tl.load(temps_ptr + row).to(tl.float32)
    rmax = tl.load(rmax_ptr + row)
    log2_l = tl.load(log2_l_ptr + row)
    g_scaled = tl.div_rn(tl.load(grad_ptr + row), temp)
    lbl = tl.load(labels_ptr + row).to(tl.int64)
    base_col = pid_t * (TPC * BLOCK)
    offs = tl.arange(0, BLOCK)
    if base_col + TPC * BLOCK <= vocab_size:
        for k in tl.static_range(TPC):
            tile_col = base_col + k * BLOCK
            col = tl.max_contiguous(tile_col + offs, 16)
            raw = tl.load(row_in + col, eviction_policy="evict_first").to(tl.float32)
            finite = raw > float("-inf")
            # Match forward div_rn(raw, temp) so small-t (v - rmax) never drifts > 0.
            v = tl.div_rn(raw, temp)
            p = tl.where(finite, tl.exp2((v - rmax) * _LOG2E - log2_l), 0.0)
            res = -p * g_scaled
            if (lbl >= tile_col) & (lbl < tile_col + BLOCK):
                res = tl.where(col == lbl, res + g_scaled, res)
            grad_logit = tl.where(finite, res, 0.0)
            tl.store(row_out + col, grad_logit, eviction_policy="evict_first")
    else:
        for k in tl.static_range(TPC):
            tile_col = base_col + k * BLOCK
            if tile_col < vocab_size:
                col = tl.max_contiguous(tile_col + offs, 16)
                in_bounds = col < vocab_size
                raw = tl.load(
                    row_in + col,
                    mask=in_bounds,
                    other=float("-inf"),
                    eviction_policy="evict_first",
                ).to(tl.float32)
                finite = in_bounds & (raw > float("-inf"))
                v = tl.div_rn(raw, temp)
                p = tl.where(finite, tl.exp2((v - rmax) * _LOG2E - log2_l), 0.0)
                res = -p * g_scaled
                if (lbl >= tile_col) & (lbl < tile_col + BLOCK):
                    res = tl.where(col == lbl, res + g_scaled, res)
                grad_logit = tl.where(finite, res, 0.0)
                tl.store(row_out + col, grad_logit, mask=in_bounds, eviction_policy="evict_first")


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
    precomputed_lse_log2: torch.Tensor | None = None,
    precomputed_lse: torch.Tensor | None = None,
) -> torch.Tensor:
    """Fast Triton selected-logprob VJP with optional in-place ``out=logits`` and single-pass LSE reuse."""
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

    inputs_contig = (
        logits.is_contiguous() and labels.is_contiguous() and grad_selected.is_contiguous()
    )
    labels_c = labels if labels.is_contiguous() else labels.contiguous()
    grad_c = grad_selected if grad_selected.is_contiguous() else grad_selected.contiguous()
    has_lse = precomputed_lse_log2 is not None or precomputed_lse is not None
    use_opt = True

    if use_opt:
        block, tpc, n_ctas = _plan_opt_vjp_grid(rows, vocab_size)
        with torch.cuda.device(source.device):
            if has_lse:
                is_log2 = precomputed_lse_log2 is not None
                lse_src = precomputed_lse_log2 if is_log2 else precomputed_lse
                assert lse_src is not None
                if (
                    lse_src.shape != (rows,)
                    or lse_src.dtype != torch.float32
                    or lse_src.device != source.device
                ):
                    raise ValueError("precomputed LSE must be FP32 [R] on logits device")
                lse_c = lse_src if lse_src.is_contiguous() else lse_src.contiguous()
                if (
                    inputs_contig
                    and lse_src.is_contiguous()
                    and _is_vjp_1pass_bf16_eligible(source, output, labels_c, grad_c, lse_c)
                ):
                    if _arch_is_sm100(source.device) and _try_launch_cute_vjp_1pass(
                        source,
                        output,
                        labels_c,
                        grad_c,
                        lse_c,
                        is_log2_lse=is_log2,
                    ):
                        return output
                    if _arch_is_sm103(source.device):
                        b2, tpc2, n_ctas2 = _plan_vjp_2b_grid(rows, vocab_size)
                        _vjp_write_grad_2b_kernel[(rows, n_ctas2)](
                            source,
                            source.stride(0),
                            output,
                            output.stride(0),
                            labels_c,
                            grad_c,
                            lse_c,
                            vocab_size,
                            BLOCK=b2,
                            TPC=tpc2,
                            IS_LOG2_LSE=is_log2,
                            IN_PLACE=(output.data_ptr() == source.data_ptr()),
                            num_warps=8,
                            num_stages=1,
                        )
                        return output
            else:
                is_log2 = True
                pm = _ws_1d(workspace, "vjp_pm", rows * n_ctas, source.device, torch.float32)
                pl = _ws_1d(workspace, "vjp_pl", rows * n_ctas, source.device, torch.float32)
                lse_c = _ws_1d(workspace, "vjp_lse", rows, source.device, torch.float32)
                n_ctas_pow2 = max(32, triton.next_power_of_2(n_ctas))
                _vjp_online_stats_opt_kernel[(rows, n_ctas)](
                    source,
                    source.stride(0),
                    pm,
                    pl,
                    vocab_size,
                    N_CTAS=n_ctas,
                    BLOCK=block,
                    TPC=tpc,
                    num_warps=4,
                    num_stages=2,
                )
                _vjp_fold_stats_opt_kernel[(rows,)](
                    pm,
                    pl,
                    lse_c,
                    N_CTAS=n_ctas,
                    N_CTAS_POW2=n_ctas_pow2,
                    num_warps=1,
                )
            _vjp_write_grad_opt_kernel[(rows, n_ctas)](
                source,
                source.stride(0),
                output,
                output.stride(0),
                labels_c,
                grad_c,
                lse_c,
                vocab_size,
                BLOCK=block,
                TPC=tpc,
                IS_LOG2_LSE=is_log2,
                num_warps=4,
                num_stages=2,
            )
        return output

    tpc = max(1, triton.cdiv(vocab_size, _FAST_VJP_CTAS * _FAST_VJP_BLOCK))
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
    precomputed_rmax: torch.Tensor | None = None,
    precomputed_log2_l: torch.Tensor | None = None,
) -> torch.Tensor:
    """Fast tempered selected-logprob VJP overwriting ``out`` in-place with optional single-pass reuse."""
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
    labels_c = labels if labels.is_contiguous() else labels.contiguous()
    grad_c = grad_selected if grad_selected.is_contiguous() else grad_selected.contiguous()
    temps_c = temperatures if temperatures.is_contiguous() else temperatures.contiguous()
    has_stats = precomputed_rmax is not None and precomputed_log2_l is not None
    use_opt = True

    if use_opt:
        block, tpc, n_ctas = _plan_opt_vjp_grid(rows, vocab_size)
        with torch.cuda.device(source.device):
            if has_stats:
                assert precomputed_rmax is not None and precomputed_log2_l is not None
                if (
                    precomputed_rmax.shape != (rows,)
                    or precomputed_log2_l.shape != (rows,)
                    or precomputed_rmax.dtype != torch.float32
                    or precomputed_log2_l.dtype != torch.float32
                    or precomputed_rmax.device != source.device
                    or precomputed_log2_l.device != source.device
                ):
                    raise ValueError("precomputed (rmax, log2_l) must be FP32 [R] on logits device")
                rmax_c = (
                    precomputed_rmax
                    if precomputed_rmax.is_contiguous()
                    else precomputed_rmax.contiguous()
                )
                log2_l_c = (
                    precomputed_log2_l
                    if precomputed_log2_l.is_contiguous()
                    else precomputed_log2_l.contiguous()
                )
            else:
                pm = _ws_1d(workspace, "vjp_pm", rows * n_ctas, source.device, torch.float32)
                pl = _ws_1d(workspace, "vjp_pl", rows * n_ctas, source.device, torch.float32)
                rmax_c = _ws_1d(workspace, "vjp_rmax", rows, source.device, torch.float32)
                log2_l_c = _ws_1d(workspace, "vjp_log2_l", rows, source.device, torch.float32)
                n_ctas_pow2 = max(32, triton.next_power_of_2(n_ctas))
                _tempered_vjp_online_stats_opt_kernel[(rows, n_ctas)](
                    source,
                    source.stride(0),
                    temps_c,
                    pm,
                    pl,
                    vocab_size,
                    N_CTAS=n_ctas,
                    BLOCK=block,
                    TPC=tpc,
                    num_warps=4,
                    num_stages=2,
                )
                _tempered_vjp_fold_stats_opt_kernel[(rows,)](
                    pm,
                    pl,
                    rmax_c,
                    log2_l_c,
                    N_CTAS=n_ctas,
                    N_CTAS_POW2=n_ctas_pow2,
                    num_warps=1,
                )
            _tempered_vjp_write_grad_opt_kernel[(rows, n_ctas)](
                source,
                source.stride(0),
                output,
                output.stride(0),
                temps_c,
                labels_c,
                grad_c,
                rmax_c,
                log2_l_c,
                vocab_size,
                BLOCK=block,
                TPC=tpc,
                num_warps=4,
                num_stages=2,
            )
        return output

    tpc = max(1, triton.cdiv(vocab_size, _FAST_VJP_CTAS * _FAST_VJP_BLOCK))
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
    "fold_forward_lse_stats",
    "selected_logprob_logits_vjp",
    "selected_logprob_logits_vjp_fast",
    "selected_logprob_tempered_vjp_fast",
]
