# Copyright (c) 2026 ByteDance Ltd. and/or its affiliates
# SPDX-License-Identifier: MIT
"""Small-row softmax VJP with the native sum distributed across CTAs.

Each of the native row's 32 logical warps owns one partial-sum CTA. Its
per-thread vector accumulation and warp tree are unchanged. Output CTAs fold
the 32 warp partials with the native final tree. Maxima and sums are private
to the invocation; no atomics or cross-invocation state are needed.
"""
import torch
import triton
import triton.language as tl
from triton.experimental import gluon
from triton.experimental.gluon import language as gl
from triton.experimental.gluon.language._core import builtin
from triton.language.extra.cuda import libdevice


_exp = builtin(libdevice.exp)


@triton.jit
def _partial_max(X, MAXIMUM, VOCAB: tl.constexpr, MAX_TILES: tl.constexpr):
    row = tl.program_id(0).to(tl.int64)
    tile = tl.program_id(1)
    column = tile * 4096 + tl.arange(0, 4096)
    value = tl.load(X + row * VOCAB + column,
                    column < VOCAB, -float("inf")).to(tl.float32)
    tl.store(MAXIMUM + row * MAX_TILES + tile, tl.max(value, 0))


@gluon.jit
def _fold_four(total, values):
    even, odd = gl.split(gl.reshape(values, (32, 2, 2)))
    v0, v2 = gl.split(even)
    v1, v3 = gl.split(odd)
    total = total + gl.convert_layout(v0, total.type.layout, assert_trivial=True)
    total = total + gl.convert_layout(v1, total.type.layout, assert_trivial=True)
    total = total + gl.convert_layout(v2, total.type.layout, assert_trivial=True)
    total = total + gl.convert_layout(v3, total.type.layout, assert_trivial=True)
    return total


@gluon.jit
def _partial_sum(
    X,
    MAXIMUM,
    SUM,
    VOCAB: gl.constexpr,
    MAX_TILES: gl.constexpr,
    MAX_PAD: gl.constexpr,
):
    gl.static_assert((VOCAB == 248320) or (VOCAB == 154880))
    layout: gl.constexpr = gl.BlockedLayout([1, 4], [32, 1], [1, 1], [0, 1])
    lane = gl.arange(0, 32, layout=gl.SliceLayout(1, layout))
    thread = gl.program_id(1) * 32 + lane
    vector_element = gl.arange(0, 4, layout=gl.SliceLayout(0, layout))
    row = gl.program_id(0).to(gl.int64)
    base = row * VOCAB
    maximum_index = gl.arange(0, MAX_PAD, layout=gl.BlockedLayout([1], [32], [1], [0]))
    maximum = gl.max(gl.load(MAXIMUM + row * MAX_TILES + maximum_index,
                             maximum_index < MAX_TILES, -float("inf")), 0)
    if X.dtype.element_ty == gl.float32:
        shift = ((X.to(gl.uint64) % 16) // 4).to(gl.int32)
    else:
        shift = 0
    head = gl.where(shift > 0, 1024 - shift, 0)
    vectors = (VOCAB - head) // 4096
    tail_start = VOCAB - (VOCAB - head) % 4096
    head_column = thread - shift
    head_mask = (shift > 0) & (thread >= shift) & (head_column < VOCAB)
    total = gl.full((32,), 0, gl.float32, layout=lane.type.layout)
    head_value = gl.load(X + base + head_column, head_mask, -float("inf")).to(gl.float32)
    total = total + gl.where(head_mask, _exp(head_value - maximum), 0.)
    for step in range(vectors):
        column = head + (thread[:, None] + step * 1024) * 4 + vector_element[None, :]
        values = gl.load(X + base + column).to(gl.float32)
        total = _fold_four(total, _exp(values - maximum))
    for tail in gl.static_range(triton.cdiv(VOCAB % 4096, 1024)):
        tail_column = tail_start + thread + tail * 1024
        tail_value = gl.load(X + base + tail_column,
                             tail_column < VOCAB, -float("inf")).to(gl.float32)
        total = total + gl.where(tail_column < VOCAB, _exp(tail_value - maximum), 0.)
    gl.store(SUM + row * 32 + gl.program_id(1), gl.sum(total, 0))


@gluon.jit
def _finish(
    X,
    MAXIMUM,
    SUM,
    G,
    LABEL,
    OUTPUT,
    VOCAB: gl.constexpr,
    MAX_TILES: gl.constexpr,
    MAX_PAD: gl.constexpr,
    BLOCK: gl.constexpr,
):
    row = gl.program_id(0).to(gl.int64)
    tile = gl.program_id(1)
    layout: gl.constexpr = gl.BlockedLayout([1], [32], [4], [0])
    maximum_index = gl.arange(0, MAX_PAD, layout=layout)
    maximum = gl.max(gl.load(MAXIMUM + row * MAX_TILES + maximum_index,
                             maximum_index < MAX_TILES, -float("inf")), 0)
    warp = gl.arange(0, 32, layout=layout)
    denominator = gl.sum(gl.load(SUM + row * 32 + warp), 0)
    column = tile * BLOCK + gl.arange(0, BLOCK, layout=layout)
    value = gl.load(X + row * VOCAB + column, column < VOCAB, -float("inf")).to(gl.float32)
    numerator = _exp(value - maximum)
    probability = gl.inline_asm_elementwise(
        "div.rn.f32 $0, $1, $2;", constraints="=f,f,f", args=[numerator, denominator],
        dtype=gl.float32, is_pure=True, pack=1,
    )
    gradient = gl.load(G + row)
    label = gl.load(LABEL + row)
    negative = (probability.to(gl.uint32, bitcast=True) ^ 0x80000000).to(gl.float32, bitcast=True)
    result = negative * gradient
    selected = gl.inline_asm_elementwise(
        "add.ftz.f32 $0, $1, $2;", constraints="=f,f,f", args=[result, gradient],
        dtype=gl.float32, is_pure=True, pack=1,
    )
    gl.store(OUTPUT + row * VOCAB + column,
             gl.where(column == label, selected, result), column < VOCAB)


def _split_selected_logits_vjp(source, gradient, labels, output):
    """Launch on already validated contiguous inputs of supported widths (154880, 248320)."""
    rows, vocab_size = int(source.shape[0]), int(source.shape[1])
    max_tiles = triton.cdiv(vocab_size, 4096)
    max_pad = max(32, triton.next_power_of_2(max_tiles))
    maximum = torch.empty((rows, max_tiles), device=source.device, dtype=torch.float32)
    partials = torch.empty((rows, 32), device=source.device, dtype=torch.float32)
    block = 1024 if rows <= 32 else 2048
    _partial_max[(rows, max_tiles)](
        source, maximum, vocab_size, max_tiles, num_warps=4, enable_fp_fusion=False,
    )
    _partial_sum[(rows, 32)](
        source, maximum, partials, vocab_size, max_tiles, max_pad,
        num_warps=1, enable_fp_fusion=False,
    )
    _finish[(rows, triton.cdiv(vocab_size, block))](
        source, maximum, partials, gradient, labels, output,
        vocab_size, max_tiles, max_pad, block,
        num_warps=4, enable_fp_fusion=False,
    )
