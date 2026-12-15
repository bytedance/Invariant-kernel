# Copyright (c) 2026 ByteDance Ltd. and/or its affiliates
# SPDX-License-Identifier: MIT

"""Shared SM100 selected-logprob forward reduction core (Qwen3.5, Qwen3.8, and GLM-5.3).

Preserves exact per-model vLLM reduction semantics (0-ULP):
- ``max_contiguous_4=True`` / ``scalar_topk=True``: Qwen3.5 vLLM-V1 & GLM-5.3 vLLM-V2
  ``tl.max_contiguous(..., 4)`` lane assignment and FP32 per-tile max promotion.
- ``max_contiguous_4=False`` / ``scalar_topk=False``: Qwen3.8 vLLM-V2 un-hinted
  ``tl.arange`` lane assignment, native-dtype max fold before ``.to(tl.float32)``, and ``topk >= 1`` IDs.
- For ``rows <= split_max_rows`` on configured vocab sizes:
  - ``V=248,320`` (Qwen3.5/3.8, ``243`` tiles of ``1024``): ``81`` CTAs/row (3 tiles/CTA, ``rows <= 64``)
    or ``27`` CTAs/row (9 tiles/CTA, ``64 < rows <= split_max_rows``), folding ``0..242`` sequentially.
  - ``V=154,880`` (GLM-5.3, ``152`` tiles of ``1024``): ``76`` CTAs/row (2 tiles/CTA, ``rows <= 64``)
    or ``19`` CTAs/row (8 tiles/CTA, ``64 < rows <= split_max_rows``), folding ``0..151`` sequentially.
- Accepts an optional ``precomputed_row_max`` (e.g. from a fused SM100 GEMM epilogue) to skip
  the Pass-1 max scan completely while keeping exact 0-ULP Pass-2 + sequential fold output.
"""

from __future__ import annotations

import torch
import triton
import triton.language as tl

QWEN_VOCAB_SIZE = 248_320
GLM5_VOCAB_SIZE = 154_880
QWEN_LOGPROB_BLOCK_SIZE = 1024
MAX_TOKEN_IDS_PER_ROW_BLOCK = 1024
_NUM_TILES = 243  # ceil(248320 / 1024) == 81 * 3 == 27 * 9
_SMALL_ROW_SPLIT_MAX = 64
_SMALL_TILES_PER_CTA = 3
_SMALL_GRID_Y = _NUM_TILES // _SMALL_TILES_PER_CTA  # 81
_LARGE_TILES_PER_CTA = 9
_LARGE_GRID_Y = _NUM_TILES // _LARGE_TILES_PER_CTA  # 27
DEFAULT_SPLIT_MAX_ROWS = 4096

# vocab_size -> (num_tiles, small_grid_y, small_tpc, small_pow2, large_grid_y, large_tpc, large_pow2)
_SPLIT_TILE_CONFIGS: dict[int, tuple[int, int, int, int, int, int, int]] = {
    QWEN_VOCAB_SIZE: (
        _NUM_TILES,
        _SMALL_GRID_Y,
        _SMALL_TILES_PER_CTA,
        128,
        _LARGE_GRID_Y,
        _LARGE_TILES_PER_CTA,
        32,
    ),
    # GLM-5.3: ceil(154880 / 1024) == 152 == 76 * 2 == 19 * 8
    GLM5_VOCAB_SIZE: (152, 76, 2, 128, 19, 8, 32),
}


@triton.jit
def _sm100_tile_max_kernel(
    logits_ptr,
    logits_stride,
    partial_max_ptr,
    grid_y,
    vocab_size,
    BLOCK_SIZE: tl.constexpr,
    TILES_PER_CTA: tl.constexpr,
    MAX_CONTIGUOUS_4: tl.constexpr = False,
):
    # max is associative/commutative across lane widths (0-ULP).
    row = tl.program_id(0).to(tl.int64)
    pid_t = tl.program_id(1)
    tile_base = pid_t * TILES_PER_CTA
    stride_i64 = logits_stride + tl.zeros((), dtype=tl.int64)
    grid_y_i64 = grid_y + tl.zeros((), dtype=tl.int64)
    row_ptr = logits_ptr + row * stride_i64
    acc = tl.full((BLOCK_SIZE,), float("-inf"), dtype=tl.float32)
    for k in tl.static_range(TILES_PER_CTA):
        tile = tile_base + k
        cols = tl.max_contiguous(tile * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE), 16)
        logits = tl.load(row_ptr + cols, mask=cols < vocab_size, other=float("-inf")).to(tl.float32)
        acc = tl.maximum(acc, logits)
    tl.store(partial_max_ptr + row * grid_y_i64 + pid_t, tl.max(acc, 0))


@triton.jit
def _sm100_fold_max_kernel(
    partial_max_ptr,
    row_max_ptr,
    grid_y,
    GRID_Y_POW2: tl.constexpr,
):
    row = tl.program_id(0).to(tl.int64)
    grid_y_i64 = grid_y + tl.zeros((), dtype=tl.int64)
    offs = tl.arange(0, GRID_Y_POW2)
    pmax = tl.load(
        partial_max_ptr + row * grid_y_i64 + offs,
        mask=offs < grid_y,
        other=float("-inf"),
    )
    tl.store(row_max_ptr + row, tl.max(pmax, 0))


@triton.jit(do_not_specialize=["num_rows"])
def _sm100_tile_exp_sum_kernel(
    logits_ptr,
    logits_stride,
    row_max_ptr,
    partial_sum_t_ptr,
    num_rows,
    vocab_size,
    BLOCK_SIZE: tl.constexpr,
    TILES_PER_CTA: tl.constexpr,
    MAX_CONTIGUOUS_4: tl.constexpr = False,
):
    row = tl.program_id(0).to(tl.int64)
    pid_t = tl.program_id(1)
    tile_base = pid_t * TILES_PER_CTA
    stride_i64 = logits_stride + tl.zeros((), dtype=tl.int64)
    nr_i64 = num_rows + tl.zeros((), dtype=tl.int64)
    row_ptr = logits_ptr + row * stride_i64
    max_val = tl.load(row_max_ptr + row)
    for k in tl.static_range(TILES_PER_CTA):
        tile = tile_base + k
        if MAX_CONTIGUOUS_4:
            cols = tl.max_contiguous(tile * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE), 4)
        else:
            cols = tile * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
        logits = tl.load(row_ptr + cols, mask=cols < vocab_size, other=0.0).to(tl.float32)
        e = tl.where(cols < vocab_size, tl.exp(logits - max_val), 0.0)
        tl.store(partial_sum_t_ptr + tile * nr_i64 + row, tl.sum(e, 0))


@triton.jit(do_not_specialize=["num_rows"])
def _sm100_fold_selected_logprob_vec_kernel(
    output_ptr,
    logits_ptr,
    logits_stride,
    topk_ids_ptr,
    row_max_ptr,
    partial_sum_t_ptr,
    num_rows,
    BLOCK_R: tl.constexpr = 128,
    NUM_TILES: tl.constexpr = 243,
    vocab_size=-1,
):
    rows = tl.program_id(0).to(tl.int64) * BLOCK_R + tl.arange(0, BLOCK_R).to(tl.int64)
    mask = rows < num_rows
    stride_i64 = logits_stride + tl.zeros((), dtype=tl.int64)
    nr_i64 = num_rows + tl.zeros((), dtype=tl.int64)
    eff_vocab = tl.where(
        vocab_size >= 0,
        vocab_size + tl.zeros((), dtype=tl.int64),
        (1 << 62) + tl.zeros((), dtype=tl.int64),
    )
    max_val = tl.load(row_max_ptr + rows, mask=mask, other=0.0)
    se = tl.zeros((BLOCK_R,), dtype=tl.float32)
    for t in range(NUM_TILES):
        se += tl.load(partial_sum_t_ptr + t * nr_i64 + rows, mask=mask, other=0.0)
    lse = tl.log(se)
    token_id = tl.load(topk_ids_ptr + rows, mask=mask, other=0).to(tl.int64)
    valid_tok = (token_id >= 0) & (token_id < eff_vocab)
    tl.device_assert(
        valid_tok | (token_id == -1) | (token_id == -100),
        "sm100_fold_selected_logprob_vec: token_id out of bounds",
        mask=mask,
    )
    safe_tok = tl.where(mask & valid_tok, token_id, 0)
    selected = tl.load(
        logits_ptr + rows * stride_i64 + safe_tok, mask=mask & valid_tok, other=0.0
    ).to(tl.float32)
    out_val = tl.where(valid_tok, selected - max_val - lse, float("-inf"))
    tl.store(output_ptr + rows, out_val, mask=mask)


@triton.jit(do_not_specialize=["num_rows"])
def _sm100_fold_selected_logprob_kernel(
    output_ptr,
    logits_ptr,
    logits_stride,
    topk_ids_ptr,
    topk,
    row_max_ptr,
    partial_sum_t_ptr,
    num_rows,
    TOPK_BLOCK_SIZE: tl.constexpr = 1,
    SCALAR_TOPK: tl.constexpr = False,
    NUM_TILES: tl.constexpr = 243,
    vocab_size=-1,
):
    row = tl.program_id(0).to(tl.int64)
    stride_i64 = logits_stride + tl.zeros((), dtype=tl.int64)
    nr_i64 = num_rows + tl.zeros((), dtype=tl.int64)
    eff_vocab = tl.where(
        vocab_size >= 0,
        vocab_size + tl.zeros((), dtype=tl.int64),
        (1 << 62) + tl.zeros((), dtype=tl.int64),
    )
    row_ptr = logits_ptr + row * stride_i64
    max_val = tl.load(row_max_ptr + row)
    se = 0.0
    for t in range(NUM_TILES):
        se += tl.load(partial_sum_t_ptr + t * nr_i64 + row)
    lse = tl.log(se)
    if SCALAR_TOPK:
        token_id = tl.load(topk_ids_ptr + row).to(tl.int64)
        valid_tok = (token_id >= 0) & (token_id < eff_vocab)
        tl.device_assert(
            valid_tok | (token_id == -1) | (token_id == -100),
            "sm100_fold_selected_logprob: token_id out of bounds",
        )
        safe_tok = tl.where(valid_tok, token_id, 0)
        selected = tl.load(row_ptr + safe_tok, mask=valid_tok, other=0.0).to(tl.float32)
        out_val = tl.where(valid_tok, selected - max_val - lse, float("-inf"))
        tl.store(output_ptr + row, out_val)
    else:
        topk_i64 = topk + tl.zeros((), dtype=tl.int64)
        for j in range(0, topk, TOPK_BLOCK_SIZE):
            k_offset = j + tl.arange(0, TOPK_BLOCK_SIZE)
            k_mask = k_offset < topk
            topk_ids = tl.load(
                topk_ids_ptr + row * topk_i64 + k_offset, mask=k_mask, other=0
            ).to(tl.int64)
            valid_tok = (topk_ids >= 0) & (topk_ids < eff_vocab)
            tl.device_assert(
                valid_tok | (topk_ids == -1) | (topk_ids == -100),
                "sm100_fold_selected_logprob: topk_ids out of bounds",
                mask=k_mask,
            )
            safe_ids = tl.where(k_mask & valid_tok, topk_ids, 0)
            logits = tl.load(row_ptr + safe_ids, mask=k_mask & valid_tok, other=0.0).to(tl.float32)
            out_val = tl.where(valid_tok, logits - max_val - lse, float("-inf"))
            tl.store(output_ptr + row * topk_i64 + k_offset, out_val, mask=k_mask)


@triton.jit
def _sm100_selected_logprob_kernel(
    output_ptr,
    logits_ptr,
    logits_stride,
    topk_ids_ptr,
    topk,
    vocab_size,
    BLOCK_SIZE: tl.constexpr,
    TOPK_BLOCK_SIZE: tl.constexpr = 1,
    MAX_CONTIGUOUS_4: tl.constexpr = False,
    SCALAR_TOPK: tl.constexpr = False,
):
    row = tl.program_id(0).to(tl.int64)
    row_ptr = logits_ptr + row * logits_stride.to(tl.int64)

    max_val = float("-inf")
    for start in range(0, vocab_size, BLOCK_SIZE):
        if MAX_CONTIGUOUS_4:
            cols = tl.max_contiguous(start + tl.arange(0, BLOCK_SIZE), 4)
            logits = tl.load(row_ptr + cols, mask=cols < vocab_size, other=float("-inf")).to(
                tl.float32
            )
        else:
            cols = start + tl.arange(0, BLOCK_SIZE)
            logits = tl.load(row_ptr + cols, mask=cols < vocab_size, other=float("-inf"))
        max_val = tl.max(tl.maximum(logits, max_val))
    max_val = max_val.to(tl.float32)

    se = 0.0
    for start in range(0, vocab_size, BLOCK_SIZE):
        if MAX_CONTIGUOUS_4:
            cols = tl.max_contiguous(start + tl.arange(0, BLOCK_SIZE), 4)
        else:
            cols = start + tl.arange(0, BLOCK_SIZE)
        logits = tl.load(row_ptr + cols, mask=cols < vocab_size, other=0.0).to(tl.float32)
        e = tl.where(cols < vocab_size, tl.exp(logits - max_val), 0.0)
        se += tl.sum(e)
    lse = tl.log(se)

    vocab_i64 = vocab_size + tl.zeros((), dtype=tl.int64)
    if SCALAR_TOPK:
        token_id = tl.load(topk_ids_ptr + row).to(tl.int64)
        valid_tok = (token_id >= 0) & (token_id < vocab_i64)
        tl.device_assert(
            valid_tok | (token_id == -1) | (token_id == -100),
            "sm100_selected_logprob: token_id out of bounds",
        )
        safe_tok = tl.where(valid_tok, token_id, 0)
        selected = tl.load(row_ptr + safe_tok, mask=valid_tok, other=0.0).to(tl.float32)
        out_val = tl.where(valid_tok, selected - max_val - lse, float("-inf"))
        tl.store(output_ptr + row, out_val)
    else:
        topk_i64 = topk + tl.zeros((), dtype=tl.int64)
        for j in range(0, topk, TOPK_BLOCK_SIZE):
            k_offset = j + tl.arange(0, TOPK_BLOCK_SIZE)
            k_mask = k_offset < topk
            topk_ids = tl.load(
                topk_ids_ptr + row * topk_i64 + k_offset, mask=k_mask, other=0
            ).to(tl.int64)
            valid_tok = (topk_ids >= 0) & (topk_ids < vocab_i64)
            tl.device_assert(
                valid_tok | (topk_ids == -1) | (topk_ids == -100),
                "sm100_selected_logprob: topk_ids out of bounds",
                mask=k_mask,
            )
            safe_ids = tl.where(k_mask & valid_tok, topk_ids, 0)
            logits = tl.load(row_ptr + safe_ids, mask=k_mask & valid_tok, other=0.0).to(tl.float32)
            out_val = tl.where(valid_tok, logits - max_val - lse, float("-inf"))
            tl.store(output_ptr + row * topk_i64 + k_offset, out_val, mask=k_mask)


def _ws_1d(
    workspace: dict | None,
    key: str,
    numel: int,
    device: torch.device,
    dtype: torch.dtype,
) -> torch.Tensor:
    if workspace is None:
        return torch.empty((numel,), dtype=dtype, device=device)
    buf = workspace.get(key)
    if buf is None or buf.device != device or buf.dtype != dtype or buf.numel() < numel:
        buf = torch.empty((numel,), dtype=dtype, device=device)
        workspace[key] = buf
    return buf[:numel]


@triton.jit
def _sm100_tempered_tile_max_kernel(
    logits_ptr,
    logits_stride,
    temps_ptr,
    partial_max_ptr,
    grid_y,
    vocab_size,
    BLOCK_SIZE: tl.constexpr,
    TILES_PER_CTA: tl.constexpr,
) -> None:
    """Exact 0-ULP per-tile max over ``logits_fp32 / temp`` without FP32 HBM materialization."""
    row = tl.program_id(0).to(tl.int64)
    pid_t = tl.program_id(1)
    tile_base = pid_t * TILES_PER_CTA
    stride_i64 = logits_stride + tl.zeros((), dtype=tl.int64)
    grid_y_i64 = grid_y + tl.zeros((), dtype=tl.int64)
    row_ptr = logits_ptr + row * stride_i64
    temp = tl.load(temps_ptr + row).to(tl.float32)
    acc = tl.full((BLOCK_SIZE,), float("-inf"), dtype=tl.float32)
    for k in tl.static_range(TILES_PER_CTA):
        tile = tile_base + k
        cols = tl.max_contiguous(tile * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE), 16)
        raw = tl.load(row_ptr + cols, mask=cols < vocab_size, other=float("-inf")).to(tl.float32)
        acc = tl.maximum(acc, raw)
    # IEEE-754 RN(x / t) is monotone for finite t > 0, so max_j RN(x_j / t) == RN(max_j x_j / t).
    tl.store(partial_max_ptr + row * grid_y_i64 + pid_t, tl.div_rn(tl.max(acc, 0), temp))


@triton.jit(do_not_specialize=["num_rows"])
def _sm100_tempered_tile_exp_sum_kernel(
    logits_ptr,
    logits_stride,
    temps_ptr,
    row_max_ptr,
    partial_sum_t_ptr,
    num_rows,
    vocab_size,
    BLOCK_SIZE: tl.constexpr,
    TILES_PER_CTA: tl.constexpr,
) -> None:
    """Exact 0-ULP vLLM-V1 ``max_contiguous(..., 4)`` tile exp-sum over ``logits_fp32 / temp``."""
    row = tl.program_id(0).to(tl.int64)
    pid_t = tl.program_id(1)
    tile_base = pid_t * TILES_PER_CTA
    stride_i64 = logits_stride + tl.zeros((), dtype=tl.int64)
    nr_i64 = num_rows + tl.zeros((), dtype=tl.int64)
    row_ptr = logits_ptr + row * stride_i64
    temp = tl.load(temps_ptr + row).to(tl.float32)
    max_val = tl.load(row_max_ptr + row)
    for k in tl.static_range(TILES_PER_CTA):
        tile = tile_base + k
        cols = tl.max_contiguous(tile * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE), 4)
        in_bounds = cols < vocab_size
        raw = tl.load(row_ptr + cols, mask=in_bounds, other=0.0).to(tl.float32)
        scaled = tl.div_rn(raw, temp)
        e = tl.where(in_bounds, tl.exp(scaled - max_val), 0.0)
        tl.store(partial_sum_t_ptr + tile * nr_i64 + row, tl.sum(e, 0))


@triton.jit(do_not_specialize=["num_rows"])
def _sm100_tempered_fold_selected_logprob_vec_kernel(
    output_ptr,
    logits_ptr,
    logits_stride,
    temps_ptr,
    topk_ids_ptr,
    row_max_ptr,
    partial_sum_t_ptr,
    num_rows,
    BLOCK_R: tl.constexpr = 128,
    NUM_TILES: tl.constexpr = 243,
    vocab_size=-1,
) -> None:
    """Sequential NUM_TILES-tile fold + tempered selected logit subtraction (0-ULP)."""
    rows = tl.program_id(0).to(tl.int64) * BLOCK_R + tl.arange(0, BLOCK_R).to(tl.int64)
    nr_i64 = num_rows + tl.zeros((), dtype=tl.int64)
    mask = rows < nr_i64
    stride_i64 = logits_stride + tl.zeros((), dtype=tl.int64)
    eff_vocab = tl.where(
        vocab_size >= 0,
        vocab_size + tl.zeros((), dtype=tl.int64),
        (1 << 62) + tl.zeros((), dtype=tl.int64),
    )
    max_val = tl.load(row_max_ptr + rows, mask=mask, other=0.0)
    temp = tl.load(temps_ptr + rows, mask=mask, other=1.0).to(tl.float32)
    se = tl.zeros((BLOCK_R,), dtype=tl.float32)
    for t in range(NUM_TILES):
        se += tl.load(partial_sum_t_ptr + t * nr_i64 + rows, mask=mask, other=0.0)
    lse = tl.log(se)
    token_id = tl.load(topk_ids_ptr + rows, mask=mask, other=0).to(tl.int64)
    valid_tok = (token_id >= 0) & (token_id < eff_vocab)
    tl.device_assert(
        valid_tok | (token_id == -1) | (token_id == -100),
        "sm100_tempered_fold_selected_logprob_vec: token_id out of bounds",
        mask=mask,
    )
    safe_tok = tl.where(mask & valid_tok, token_id, 0)
    raw_sel = tl.load(
        logits_ptr + rows * stride_i64 + safe_tok, mask=mask & valid_tok, other=0.0
    ).to(tl.float32)
    selected = tl.div_rn(raw_sel, temp)
    out_val = tl.where(valid_tok, selected - max_val - lse, float("-inf"))
    tl.store(output_ptr + rows, out_val, mask=mask)


@triton.jit
def _sm100_tempered_selected_logprob_kernel(
    output_ptr,
    logits_ptr,
    logits_stride,
    temps_ptr,
    topk_ids_ptr,
    vocab_size,
    BLOCK_SIZE: tl.constexpr,
) -> None:
    """1-CTA/row fallback for ``rows > split_max_rows`` with in-register ``div.rn.f32``."""
    row = tl.program_id(0).to(tl.int64)
    stride_i64 = logits_stride + tl.zeros((), dtype=tl.int64)
    row_ptr = logits_ptr + row * stride_i64
    temp = tl.load(temps_ptr + row).to(tl.float32)

    max_val = float("-inf")
    for start in range(0, vocab_size, BLOCK_SIZE):
        cols = tl.max_contiguous(start + tl.arange(0, BLOCK_SIZE), 4)
        raw = tl.load(row_ptr + cols, mask=cols < vocab_size, other=float("-inf")).to(tl.float32)
        scaled = tl.div_rn(raw, temp)
        max_val = tl.max(tl.maximum(scaled, max_val))
    max_val = max_val.to(tl.float32)

    se = 0.0
    for start in range(0, vocab_size, BLOCK_SIZE):
        cols = tl.max_contiguous(start + tl.arange(0, BLOCK_SIZE), 4)
        in_bounds = cols < vocab_size
        raw = tl.load(row_ptr + cols, mask=in_bounds, other=0.0).to(tl.float32)
        scaled = tl.div_rn(raw, temp)
        e = tl.where(in_bounds, tl.exp(scaled - max_val), 0.0)
        se += tl.sum(e)
    lse = tl.log(se)

    vocab_i64 = vocab_size + tl.zeros((), dtype=tl.int64)
    token_id = tl.load(topk_ids_ptr + row).to(tl.int64)
    valid_tok = (token_id >= 0) & (token_id < vocab_i64)
    tl.device_assert(
        valid_tok | (token_id == -1) | (token_id == -100),
        "sm100_tempered_selected_logprob: token_id out of bounds",
    )
    safe_tok = tl.where(valid_tok, token_id, 0)
    raw_sel = tl.load(row_ptr + safe_tok, mask=valid_tok, other=0.0).to(tl.float32)
    selected = tl.div_rn(raw_sel, temp)
    out_val = tl.where(valid_tok, selected - max_val - lse, float("-inf"))
    tl.store(output_ptr + row, out_val)


# Unaligned-vocab (`vocab_size % 16 != 0`) variants that suppress Triton's
# `divisible_by_16` specialization on `logits_stride`. Without this, a zero-copy
# padded view (`stride % 16 == 0`) compiles a different `BlockedEncoding` reduction
# tree for `tl.sum(e, 0)` than a contiguous unpadded tensor (`stride % 16 != 0`),
# causing 1-ULP drift against vLLM rollout. Vocabs divisible by 16 (Gemma 4,
# Qwen3.5/3.8, Qwen4-35B, GLM-5.3) continue using the original kernels untouched.
_sm100_tile_exp_sum_unaligned_stride_kernel = triton.jit(
    do_not_specialize=["num_rows", "logits_stride"]
)(_sm100_tile_exp_sum_kernel.fn)
_sm100_selected_logprob_unaligned_stride_kernel = triton.jit(
    do_not_specialize=["logits_stride"]
)(_sm100_selected_logprob_kernel.fn)
_sm100_tempered_tile_exp_sum_unaligned_stride_kernel = triton.jit(
    do_not_specialize=["num_rows", "logits_stride"]
)(_sm100_tempered_tile_exp_sum_kernel.fn)
_sm100_tempered_selected_logprob_unaligned_stride_kernel = triton.jit(
    do_not_specialize=["logits_stride"]
)(_sm100_tempered_selected_logprob_kernel.fn)


def launch_sm100_selected_logprobs(
    logits_2d: torch.Tensor,
    token_ids: torch.Tensor,
    output: torch.Tensor,
    *,
    num_token_ids: int,
    max_contiguous_4: bool,
    scalar_topk: bool,
    split_max_rows: int = DEFAULT_SPLIT_MAX_ROWS,
    precomputed_row_max: torch.Tensor | None = None,
    workspace: dict | None = None,
) -> torch.Tensor:
    """Launch adaptive split-tile reduction or 1-CTA/row scan on SM100."""
    num_rows = int(logits_2d.shape[0])
    if num_rows == 0:
        return output
    vocab_size = int(logits_2d.shape[1])
    split_cfg = _SPLIT_TILE_CONFIGS.get(vocab_size)
    token_ids_block_size = (
        1
        if scalar_topk
        else min(triton.next_power_of_2(num_token_ids), MAX_TOKEN_IDS_PER_ROW_BLOCK)
    )
    with torch.cuda.device(logits_2d.device):
        if (
            num_rows <= split_max_rows
            and num_token_ids <= MAX_TOKEN_IDS_PER_ROW_BLOCK
            and split_cfg is not None
        ):
            (
                num_tiles,
                small_grid_y,
                small_tpc,
                small_pow2,
                large_grid_y,
                large_tpc,
                large_pow2,
            ) = split_cfg
            if num_rows <= _SMALL_ROW_SPLIT_MAX:
                grid_y = small_grid_y
                tiles_per_cta = small_tpc
                grid_y_pow2 = small_pow2
            else:
                grid_y = large_grid_y
                tiles_per_cta = large_tpc
                grid_y_pow2 = large_pow2

            if precomputed_row_max is not None:
                row_max = (
                    precomputed_row_max
                    if precomputed_row_max.is_contiguous()
                    else precomputed_row_max.contiguous()
                )
            else:
                partial_max = _ws_1d(
                    workspace, "lp_pmax", num_rows * grid_y, logits_2d.device, torch.float32
                )
                row_max = _ws_1d(
                    workspace, "lp_rmax", num_rows, logits_2d.device, torch.float32
                )
                _sm100_tile_max_kernel[(num_rows, grid_y)](
                    logits_2d,
                    logits_2d.stride(0),
                    partial_max,
                    grid_y,
                    vocab_size,
                    BLOCK_SIZE=QWEN_LOGPROB_BLOCK_SIZE,
                    TILES_PER_CTA=tiles_per_cta,
                    MAX_CONTIGUOUS_4=max_contiguous_4,
                    num_warps=2,
                )
                _sm100_fold_max_kernel[(num_rows,)](
                    partial_max,
                    row_max,
                    grid_y,
                    GRID_Y_POW2=grid_y_pow2,
                    num_warps=1,
                )

            partial_sum_t = _ws_1d(
                workspace, "lp_psum_t", num_tiles * num_rows, logits_2d.device, torch.float32
            )
            exp_sum_kernel = (
                _sm100_tile_exp_sum_unaligned_stride_kernel
                if (vocab_size % 16) != 0
                else _sm100_tile_exp_sum_kernel
            )
            exp_sum_kernel[(num_rows, grid_y)](
                logits_2d,
                logits_2d.stride(0),
                row_max,
                partial_sum_t,
                num_rows,
                vocab_size,
                BLOCK_SIZE=QWEN_LOGPROB_BLOCK_SIZE,
                TILES_PER_CTA=tiles_per_cta,
                MAX_CONTIGUOUS_4=max_contiguous_4,
                num_warps=4,
            )
            if scalar_topk or num_token_ids == 1:
                block_r = 128
                _sm100_fold_selected_logprob_vec_kernel[(triton.cdiv(num_rows, block_r),)](
                    output,
                    logits_2d,
                    logits_2d.stride(0),
                    token_ids,
                    row_max,
                    partial_sum_t,
                    num_rows,
                    BLOCK_R=block_r,
                    NUM_TILES=num_tiles,
                    vocab_size=vocab_size,
                    num_warps=4,
                )
            else:
                fold_warps = 1 if token_ids_block_size <= 32 else 4
                _sm100_fold_selected_logprob_kernel[(num_rows,)](
                    output,
                    logits_2d,
                    logits_2d.stride(0),
                    token_ids,
                    num_token_ids,
                    row_max,
                    partial_sum_t,
                    num_rows,
                    TOPK_BLOCK_SIZE=token_ids_block_size,
                    SCALAR_TOPK=False,
                    NUM_TILES=num_tiles,
                    vocab_size=vocab_size,
                    num_warps=fold_warps,
                )
        else:
            selected_kernel = (
                _sm100_selected_logprob_unaligned_stride_kernel
                if (vocab_size % 16) != 0
                else _sm100_selected_logprob_kernel
            )
            selected_kernel[(num_rows,)](
                output,
                logits_2d,
                logits_2d.stride(0),
                token_ids,
                num_token_ids,
                vocab_size,
                BLOCK_SIZE=QWEN_LOGPROB_BLOCK_SIZE,
                TOPK_BLOCK_SIZE=token_ids_block_size,
                MAX_CONTIGUOUS_4=max_contiguous_4,
                SCALAR_TOPK=scalar_topk,
                num_warps=4,
            )
    return output


def launch_sm100_tempered_selected_logprobs(
    logits_2d: torch.Tensor,
    token_ids: torch.Tensor,
    temperatures: torch.Tensor,
    output: torch.Tensor,
    *,
    split_max_rows: int = DEFAULT_SPLIT_MAX_ROWS,
    workspace: dict | None = None,
) -> torch.Tensor:
    """Launch 0-ULP tempered selected-logprob forward directly from BF16 logits."""
    num_rows = int(logits_2d.shape[0])
    if num_rows == 0:
        return output
    vocab_size = int(logits_2d.shape[1])
    split_cfg = _SPLIT_TILE_CONFIGS.get(vocab_size)
    with torch.cuda.device(logits_2d.device):
        if num_rows <= split_max_rows and split_cfg is not None:
            (
                num_tiles,
                small_grid_y,
                small_tpc,
                small_pow2,
                large_grid_y,
                large_tpc,
                large_pow2,
            ) = split_cfg
            if num_rows <= _SMALL_ROW_SPLIT_MAX:
                grid_y = small_grid_y
                tiles_per_cta = small_tpc
                grid_y_pow2 = small_pow2
            else:
                grid_y = large_grid_y
                tiles_per_cta = large_tpc
                grid_y_pow2 = large_pow2

            partial_max = _ws_1d(
                workspace, "lp_pmax", num_rows * grid_y, logits_2d.device, torch.float32
            )
            row_max = _ws_1d(workspace, "lp_rmax", num_rows, logits_2d.device, torch.float32)
            _sm100_tempered_tile_max_kernel[(num_rows, grid_y)](
                logits_2d,
                logits_2d.stride(0),
                temperatures,
                partial_max,
                grid_y,
                vocab_size,
                BLOCK_SIZE=QWEN_LOGPROB_BLOCK_SIZE,
                TILES_PER_CTA=tiles_per_cta,
                num_warps=2,
            )
            _sm100_fold_max_kernel[(num_rows,)](
                partial_max,
                row_max,
                grid_y,
                GRID_Y_POW2=grid_y_pow2,
                num_warps=1,
            )
            partial_sum_t = _ws_1d(
                workspace, "lp_psum_t", num_tiles * num_rows, logits_2d.device, torch.float32
            )
            tempered_exp_sum_kernel = (
                _sm100_tempered_tile_exp_sum_unaligned_stride_kernel
                if (vocab_size % 16) != 0
                else _sm100_tempered_tile_exp_sum_kernel
            )
            tempered_exp_sum_kernel[(num_rows, grid_y)](
                logits_2d,
                logits_2d.stride(0),
                temperatures,
                row_max,
                partial_sum_t,
                num_rows,
                vocab_size,
                BLOCK_SIZE=QWEN_LOGPROB_BLOCK_SIZE,
                TILES_PER_CTA=tiles_per_cta,
                num_warps=4,
            )
            block_r = 128
            _sm100_tempered_fold_selected_logprob_vec_kernel[(triton.cdiv(num_rows, block_r),)](
                output,
                logits_2d,
                logits_2d.stride(0),
                temperatures,
                token_ids,
                row_max,
                partial_sum_t,
                num_rows,
                BLOCK_R=block_r,
                NUM_TILES=num_tiles,
                vocab_size=vocab_size,
                num_warps=4,
            )
        else:
            tempered_selected_kernel = (
                _sm100_tempered_selected_logprob_unaligned_stride_kernel
                if (vocab_size % 16) != 0
                else _sm100_tempered_selected_logprob_kernel
            )
            tempered_selected_kernel[(num_rows,)](
                output,
                logits_2d,
                logits_2d.stride(0),
                temperatures,
                token_ids,
                vocab_size,
                BLOCK_SIZE=QWEN_LOGPROB_BLOCK_SIZE,
                num_warps=4,
            )
    return output


__all__ = [
    "DEFAULT_SPLIT_MAX_ROWS",
    "GLM5_VOCAB_SIZE",
    "MAX_TOKEN_IDS_PER_ROW_BLOCK",
    "QWEN_LOGPROB_BLOCK_SIZE",
    "QWEN_VOCAB_SIZE",
    "_sm100_fold_max_kernel",
    "_sm100_fold_selected_logprob_kernel",
    "_sm100_fold_selected_logprob_vec_kernel",
    "_sm100_selected_logprob_kernel",
    "_sm100_tempered_fold_selected_logprob_vec_kernel",
    "_sm100_tempered_selected_logprob_kernel",
    "_sm100_tempered_tile_exp_sum_kernel",
    "_sm100_tempered_tile_max_kernel",
    "_sm100_tile_exp_sum_kernel",
    "_sm100_tile_max_kernel",
    "_ws_1d",
    "launch_sm100_selected_logprobs",
    "launch_sm100_tempered_selected_logprobs",
]
