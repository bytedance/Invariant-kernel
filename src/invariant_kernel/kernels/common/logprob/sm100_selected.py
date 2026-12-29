# Copyright (c) 2026 ByteDance Ltd. and/or its affiliates
# SPDX-License-Identifier: MIT

"""Shared SM100 selected-logprob forward reduction core (Qwen3.5, Qwen3.8, GLM-5.3, Inkling-2, DeepSeek-V4.1, and arbitrary vocabs).

Preserves exact per-model vLLM reduction semantics (0-ULP):
- ``max_contiguous_4=True`` / ``scalar_topk=True``: Qwen3.5 vLLM-V1, GLM-5.3 vLLM-V2,
  DeepSeek-V4.1, and Inkling-2 ``tl.max_contiguous(..., 4)`` lane assignment and FP32 per-tile max promotion.
- ``max_contiguous_4=False`` / ``scalar_topk=False``: Qwen3.8 vLLM-V2 un-hinted
  ``tl.arange`` lane assignment, native-dtype max fold before ``.to(tl.float32)``, and ``topk >= 1`` IDs.
- For ``rows <= split_max_rows`` on any ``vocab_size > 1024`` (via ``_resolve_split_tile_cfg``):
  - ``V=248,320`` (Qwen3.5/3.8, ``243`` tiles of ``1024``): ``81`` CTAs/row (3 tiles/CTA, ``rows <= 64``)
    or ``27`` CTAs/row (9 tiles/CTA, ``64 < rows <= split_max_rows``), folding ``0..242`` sequentially.
  - ``V=154,880`` (GLM-5.3, ``152`` tiles of ``1024``): ``76`` CTAs/row (2 tiles/CTA, ``rows <= 64``)
    or ``19`` CTAs/row (8 tiles/CTA, ``64 < rows <= split_max_rows``), folding ``0..151`` sequentially.
  - ``V=200,058`` (Inkling-2, ``196`` tiles of ``1024``): ``49`` CTAs/row (4 tiles/CTA, ``rows <= 64``)
    or ``28`` CTAs/row (7 tiles/CTA, ``64 < rows <= split_max_rows``), folding ``0..195`` sequentially.
  - ``V=129,280`` (DeepSeek-V4.1, prime ``127`` tiles of ``1024``) & arbitrary vocabs: resolved
    dynamically (e.g. ``64`` CTAs/row × 2 tiles for ``rows <= 64``, ``16`` CTAs/row × 8 tiles for
    ``64 < rows <= split_max_rows``), skipping trailing padded tiles ``>= num_tiles`` and folding
    ``0..num_tiles-1`` sequentially at exact 0-ULP vs the 1-CTA/row fallback.
- Optional ``softcap`` (e.g. ``30.0`` for Inkling-2): applies exact FP32
  ``mul_rn(softcap, tanh.approx.f32(div_rn(z, softcap)))`` in-register without
  materializing an FP32 logit tensor or altering the ``softcap=None`` code path.
- Accepts an optional ``precomputed_row_max`` (e.g. from a fused SM100 GEMM epilogue) to skip
  the Pass-1 max scan completely while keeping exact 0-ULP Pass-2 + sequential fold output.
"""

from __future__ import annotations

import math

import torch
import triton
import triton.language as tl

from ..triton_ptx_math import tl_mul_rn, tl_tanh_approx

QWEN_VOCAB_SIZE = 248_320
GLM5_VOCAB_SIZE = 154_880
INKLING2_VOCAB_SIZE = 200_058
INKLING2_LOGIT_SOFTCAP = 30.0
QWEN_LOGPROB_BLOCK_SIZE = 1024
MAX_TOKEN_IDS_PER_ROW_BLOCK = 1024
_NUM_TILES = 243  # ceil(248320 / 1024) == 81 * 3 == 27 * 9
_SMALL_ROW_SPLIT_MAX = 64
_SMALL_TILES_PER_CTA = 3
_SMALL_GRID_Y = _NUM_TILES // _SMALL_TILES_PER_CTA  # 81
_LARGE_TILES_PER_CTA = 9
_LARGE_GRID_Y = _NUM_TILES // _LARGE_TILES_PER_CTA  # 27
DEFAULT_SPLIT_MAX_ROWS = 4096

# Explicitly pinned vocab configs (checked first by `_resolve_split_tile_cfg` so
# historical Qwen/GLM-5/Inkling-2 launch geometries and monkeypatch tests stay identical).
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
    # Inkling-2: ceil(200058 / 1024) == 196 == 49 * 4 == 28 * 7
    INKLING2_VOCAB_SIZE: (196, 49, 4, 64, 28, 7, 32),
}


def _pick_split_dims(
    num_tiles: int,
    *,
    min_grid: int,
    max_grid: int,
    max_tpc: int,
) -> tuple[int, int, int]:
    """Select ``(grid_y, tiles_per_cta, grid_y_pow2)`` covering ``num_tiles`` with minimal tail waste."""
    if num_tiles <= min_grid:
        return num_tiles, 1, int(triton.next_power_of_2(num_tiles))

    min_tpc = max(1, (num_tiles + max_grid - 1) // max_grid)
    upper_tpc = max(min_tpc, min(max_tpc, (num_tiles + min_grid - 1) // min_grid))

    best_key: tuple[int, int, int] | None = None
    best_pair = (num_tiles, 1)
    for tpc in range(min_tpc, upper_tpc + 1):
        grid_y = (num_tiles + tpc - 1) // tpc
        waste = grid_y * tpc - num_tiles
        pow2 = int(triton.next_power_of_2(grid_y))
        key = (waste, pow2, -tpc)
        if best_key is None or key < best_key:
            best_key = key
            best_pair = (grid_y, tpc)

    grid_y, tpc = best_pair
    return grid_y, tpc, int(triton.next_power_of_2(grid_y))


def _resolve_split_tile_cfg(
    vocab_size: int,
) -> tuple[int, int, int, int, int, int, int] | None:
    """Resolve split-tile geometry for any ``vocab_size > 1024`` (zero vocab allowlist).

    Returns ``(num_tiles, small_grid_y, small_tpc, small_pow2, large_grid_y, large_tpc, large_pow2)``,
    or ``None`` when ``vocab_size <= QWEN_LOGPROB_BLOCK_SIZE`` (single-tile vocab better served by
    the 1-CTA kernel). Supports prime tile counts such as DeepSeek-V4.1 ``V=129,280``
    (``num_tiles=127`` -> ``small=(64, 2, 64)``, ``large=(16, 8, 16)``) at exact 0-ULP.
    """
    explicit = _SPLIT_TILE_CONFIGS.get(vocab_size)
    if explicit is not None:
        return explicit
    if vocab_size <= QWEN_LOGPROB_BLOCK_SIZE:
        return None
    num_tiles = (vocab_size + QWEN_LOGPROB_BLOCK_SIZE - 1) // QWEN_LOGPROB_BLOCK_SIZE
    small_grid_y, small_tpc, small_pow2 = _pick_split_dims(
        num_tiles, min_grid=48, max_grid=84, max_tpc=16
    )
    large_grid_y, large_tpc, large_pow2 = _pick_split_dims(
        num_tiles, min_grid=14, max_grid=32, max_tpc=16
    )
    return (
        num_tiles,
        small_grid_y,
        small_tpc,
        small_pow2,
        large_grid_y,
        large_tpc,
        large_pow2,
    )


def _validate_softcap(softcap: float | None) -> float:
    if softcap is None:
        return 0.0
    if isinstance(softcap, bool):
        raise ValueError(f"softcap must be a positive finite float or None, got {softcap!r}")
    val = float(softcap)
    if not math.isfinite(val) or val <= 0.0:
        raise ValueError(f"softcap must be a positive finite float or None, got {softcap!r}")
    return val


@triton.jit
def _apply_fp32_softcap(x, SOFTCAP: tl.constexpr):
    """Exact FP32 logit softcap ``mul_rn(softcap, tanh.approx.f32(div_rn(x, softcap)))``."""
    scaled = tl.div_rn(x, SOFTCAP)
    t = tl_tanh_approx(scaled)
    cap_vec = tl.zeros_like(t) + SOFTCAP
    return tl_mul_rn(cap_vec, t)


@triton.jit(do_not_specialize=["n_elements"])
def _sm100_fp32_softcap_kernel(
    x_ptr,
    out_ptr,
    n_elements,
    SOFTCAP: tl.constexpr,
    BLOCK_SIZE: tl.constexpr,
) -> None:
    """Exact 64-bit-indexed FP32 softcap ``mul_rn(softcap, tanh.approx.f32(div_rn(z, softcap)))``."""
    pid = tl.program_id(0).to(tl.int64)
    n_i64 = n_elements + tl.zeros((), dtype=tl.int64)
    idx = pid * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE).to(tl.int64)
    mask = idx < n_i64
    z = tl.load(x_ptr + idx, mask=mask, other=0.0).to(tl.float32)
    y = _apply_fp32_softcap(z, SOFTCAP)
    tl.store(out_ptr + idx, y, mask=mask)


def apply_sm100_fp32_softcap(
    logits: torch.Tensor,
    softcap: float,
    *,
    out: torch.Tensor | None = None,
) -> torch.Tensor:
    """Apply canonical SM100 FP32 ``softcap * tanh(z / softcap)`` with 64-bit indexing.

    Matches :func:`_apply_fp32_softcap` inside ``sm100_selected`` logprob kernels
    bit-for-bit on GPU (exact PTX ``tanh.approx.f32`` + ``mul.rn.f32`` with
    ``enable_fp_fusion=False`` and ``tl.int64`` element counts safe past
    ``T >= 10,738`` at ``V = 200,058`` through ``320K+``). Provides an exact
    FP32 CPU fallback when ``not logits.is_cuda``.
    """
    if softcap is None:
        raise ValueError("apply_sm100_fp32_softcap requires a positive finite float softcap, got None")
    cap = _validate_softcap(softcap)
    if out is not None:
        if tuple(out.shape) != tuple(logits.shape):
            raise ValueError(f"out shape {tuple(out.shape)} != logits shape {tuple(logits.shape)}")
        if out.dtype is not torch.float32:
            raise ValueError(f"apply_sm100_fp32_softcap requires float32 out, got {out.dtype}")
        if out.device != logits.device:
            raise ValueError("out and logits must share one device")

    n_elements = int(logits.numel())
    if n_elements == 0:
        return out if out is not None else torch.empty(logits.shape, dtype=torch.float32, device=logits.device)

    if not logits.is_cuda:
        z = logits if logits.dtype is torch.float32 else logits.to(torch.float32)
        res = float(cap) * torch.tanh(z / float(cap))
        if out is not None:
            out.copy_(res)
            return out
        return res

    dev = logits.device
    with torch.cuda.device(dev):
        x_c = (
            logits
            if (logits.dtype is torch.float32 and logits.is_contiguous())
            else logits.to(torch.float32).contiguous()
        )
        if out is not None and out.is_contiguous():
            out_c = out
        else:
            out_c = torch.empty(x_c.shape, dtype=torch.float32, device=dev)
        block_size = 1024
        grid = (triton.cdiv(n_elements, block_size),)
        _sm100_fp32_softcap_kernel[grid](
            x_c,
            out_c,
            n_elements,
            SOFTCAP=cap,
            BLOCK_SIZE=block_size,
            num_warps=4,
            enable_fp_fusion=False,
        )
        if out is not None and out_c is not out:
            out.copy_(out_c)
            return out
        return out_c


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
    SOFTCAP: tl.constexpr = 0.0,
    BF16_MAX: tl.constexpr = False,
):
    # max is associative/commutative across lane widths (0-ULP); native BF16 max is exact when SOFTCAP==0.
    row = tl.program_id(0).to(tl.int64)
    pid_t = tl.program_id(1)
    tile_base = pid_t * TILES_PER_CTA
    stride_i64 = logits_stride + tl.zeros((), dtype=tl.int64)
    grid_y_i64 = grid_y + tl.zeros((), dtype=tl.int64)
    row_ptr = logits_ptr + row * stride_i64
    offs = tl.arange(0, BLOCK_SIZE)
    if BF16_MAX:
        acc_b = tl.full((BLOCK_SIZE,), float("-inf"), dtype=tl.bfloat16)
        ninf_b = tl.full((BLOCK_SIZE,), float("-inf"), dtype=tl.bfloat16)
        for k in tl.static_range(TILES_PER_CTA):
            tile = tile_base + k
            tile_start = tile.to(tl.int64) * BLOCK_SIZE
            if tile_start < vocab_size:
                cols = tl.max_contiguous(tile * BLOCK_SIZE + offs, 16)
                if tile_start + BLOCK_SIZE <= vocab_size:
                    raw_b = tl.load(row_ptr + cols, eviction_policy="evict_first")
                else:
                    in_b = cols < vocab_size
                    raw_b = tl.where(
                        in_b,
                        tl.load(row_ptr + cols, mask=in_b, other=0, eviction_policy="evict_first").to(tl.bfloat16),
                        ninf_b,
                    )
                acc_b = tl.maximum(acc_b, raw_b).to(tl.bfloat16)
        tl.store(partial_max_ptr + row * grid_y_i64 + pid_t, tl.max(acc_b, 0).to(tl.float32))
        return
    acc = tl.full((BLOCK_SIZE,), float("-inf"), dtype=tl.float32)
    for k in tl.static_range(TILES_PER_CTA):
        tile = tile_base + k
        tile_start = tile.to(tl.int64) * BLOCK_SIZE
        if tile_start < vocab_size:
            cols = tl.max_contiguous(tile * BLOCK_SIZE + offs, 16)
            if tile_start + BLOCK_SIZE <= vocab_size:
                raw = tl.load(row_ptr + cols, eviction_policy="evict_first").to(tl.float32)
                if SOFTCAP is not None and SOFTCAP > 0.0:
                    logits = _apply_fp32_softcap(raw, SOFTCAP)
                else:
                    logits = raw
            else:
                in_bounds = cols < vocab_size
                if SOFTCAP is not None and SOFTCAP > 0.0:
                    raw = tl.load(
                        row_ptr + cols, mask=in_bounds, other=0.0, eviction_policy="evict_first"
                    ).to(tl.float32)
                    logits = tl.where(in_bounds, _apply_fp32_softcap(raw, SOFTCAP), float("-inf"))
                else:
                    logits = tl.load(
                        row_ptr + cols,
                        mask=in_bounds,
                        other=float("-inf"),
                        eviction_policy="evict_first",
                    ).to(tl.float32)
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
    SOFTCAP: tl.constexpr = 0.0,
):
    row = tl.program_id(0).to(tl.int64)
    pid_t = tl.program_id(1)
    tile_base = pid_t * TILES_PER_CTA
    stride_i64 = logits_stride + tl.zeros((), dtype=tl.int64)
    nr_i64 = num_rows + tl.zeros((), dtype=tl.int64)
    row_ptr = logits_ptr + row * stride_i64
    max_val = tl.load(row_max_ptr + row)
    offs = tl.arange(0, BLOCK_SIZE)
    for k in tl.static_range(TILES_PER_CTA):
        tile = tile_base + k
        tile_start = tile.to(tl.int64) * BLOCK_SIZE
        if tile_start < vocab_size:
            if MAX_CONTIGUOUS_4:
                cols = tl.max_contiguous(tile * BLOCK_SIZE + offs, 4)
            else:
                cols = tile * BLOCK_SIZE + offs
            if tile_start + BLOCK_SIZE <= vocab_size:
                logits = tl.load(row_ptr + cols, eviction_policy="evict_first").to(tl.float32)
                if SOFTCAP is not None and SOFTCAP > 0.0:
                    logits = _apply_fp32_softcap(logits, SOFTCAP)
                # Identical PTX (mul.f32 ..., 0f3FB8AA3B; ex2.approx.f32) to tl.exp (0-ULP across
                # all 65,536 BF16 values), batching FP32 muls ahead of SFU ex2 to overlap both pipes.
                e = tl.exp2((logits - max_val) * 1.4426950408889634)
            else:
                in_bounds = cols < vocab_size
                logits = tl.load(
                    row_ptr + cols, mask=in_bounds, other=0.0, eviction_policy="evict_first"
                ).to(tl.float32)
                if SOFTCAP is not None and SOFTCAP > 0.0:
                    logits = _apply_fp32_softcap(logits, SOFTCAP)
                e = tl.where(
                    in_bounds, tl.exp2((logits - max_val) * 1.4426950408889634), 0.0
                )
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
    SOFTCAP: tl.constexpr = 0.0,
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
    if SOFTCAP is not None and SOFTCAP > 0.0:
        selected = _apply_fp32_softcap(selected, SOFTCAP)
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
    SOFTCAP: tl.constexpr = 0.0,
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
        if SOFTCAP is not None and SOFTCAP > 0.0:
            selected = _apply_fp32_softcap(selected, SOFTCAP)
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
            if SOFTCAP is not None and SOFTCAP > 0.0:
                logits = _apply_fp32_softcap(logits, SOFTCAP)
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
    SOFTCAP: tl.constexpr = 0.0,
):
    row = tl.program_id(0).to(tl.int64)
    row_ptr = logits_ptr + row * logits_stride.to(tl.int64)

    max_val = float("-inf")
    for start in range(0, vocab_size, BLOCK_SIZE):
        if MAX_CONTIGUOUS_4:
            cols = tl.max_contiguous(start + tl.arange(0, BLOCK_SIZE), 4)
            in_bounds = cols < vocab_size
            if SOFTCAP is not None and SOFTCAP > 0.0:
                raw = tl.load(row_ptr + cols, mask=in_bounds, other=0.0).to(tl.float32)
                logits = tl.where(in_bounds, _apply_fp32_softcap(raw, SOFTCAP), float("-inf"))
            else:
                logits = tl.load(row_ptr + cols, mask=in_bounds, other=float("-inf")).to(
                    tl.float32
                )
        else:
            cols = start + tl.arange(0, BLOCK_SIZE)
            in_bounds = cols < vocab_size
            if SOFTCAP is not None and SOFTCAP > 0.0:
                raw = tl.load(row_ptr + cols, mask=in_bounds, other=0.0).to(tl.float32)
                logits = tl.where(in_bounds, _apply_fp32_softcap(raw, SOFTCAP), float("-inf"))
            else:
                logits = tl.load(row_ptr + cols, mask=in_bounds, other=float("-inf"))
        max_val = tl.max(tl.maximum(logits, max_val))
    max_val = max_val.to(tl.float32)

    se = 0.0
    for start in range(0, vocab_size, BLOCK_SIZE):
        if MAX_CONTIGUOUS_4:
            cols = tl.max_contiguous(start + tl.arange(0, BLOCK_SIZE), 4)
        else:
            cols = start + tl.arange(0, BLOCK_SIZE)
        in_bounds = cols < vocab_size
        logits = tl.load(row_ptr + cols, mask=in_bounds, other=0.0).to(tl.float32)
        if SOFTCAP is not None and SOFTCAP > 0.0:
            logits = _apply_fp32_softcap(logits, SOFTCAP)
        e = tl.where(in_bounds, tl.exp(logits - max_val), 0.0)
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
        if SOFTCAP is not None and SOFTCAP > 0.0:
            selected = _apply_fp32_softcap(selected, SOFTCAP)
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
            if SOFTCAP is not None and SOFTCAP > 0.0:
                logits = _apply_fp32_softcap(logits, SOFTCAP)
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
    SOFTCAP: tl.constexpr = 0.0,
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
        if tile.to(tl.int64) * BLOCK_SIZE < vocab_size:
            cols = tl.max_contiguous(tile * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE), 16)
            in_bounds = cols < vocab_size
            if SOFTCAP is not None and SOFTCAP > 0.0:
                raw = tl.load(row_ptr + cols, mask=in_bounds, other=0.0).to(tl.float32)
                capped = tl.where(in_bounds, _apply_fp32_softcap(raw, SOFTCAP), float("-inf"))
                acc = tl.maximum(acc, capped)
            else:
                raw = tl.load(row_ptr + cols, mask=in_bounds, other=float("-inf")).to(tl.float32)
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
    SOFTCAP: tl.constexpr = 0.0,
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
        if tile.to(tl.int64) * BLOCK_SIZE < vocab_size:
            cols = tl.max_contiguous(tile * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE), 4)
            in_bounds = cols < vocab_size
            raw = tl.load(row_ptr + cols, mask=in_bounds, other=0.0).to(tl.float32)
            if SOFTCAP is not None and SOFTCAP > 0.0:
                raw = _apply_fp32_softcap(raw, SOFTCAP)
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
    SOFTCAP: tl.constexpr = 0.0,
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
    if SOFTCAP is not None and SOFTCAP > 0.0:
        raw_sel = _apply_fp32_softcap(raw_sel, SOFTCAP)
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
    SOFTCAP: tl.constexpr = 0.0,
) -> None:
    """1-CTA/row fallback for ``rows > split_max_rows`` with in-register ``div.rn.f32``."""
    row = tl.program_id(0).to(tl.int64)
    stride_i64 = logits_stride + tl.zeros((), dtype=tl.int64)
    row_ptr = logits_ptr + row * stride_i64
    temp = tl.load(temps_ptr + row).to(tl.float32)

    max_val = float("-inf")
    for start in range(0, vocab_size, BLOCK_SIZE):
        cols = tl.max_contiguous(start + tl.arange(0, BLOCK_SIZE), 4)
        in_bounds = cols < vocab_size
        if SOFTCAP is not None and SOFTCAP > 0.0:
            raw = tl.load(row_ptr + cols, mask=in_bounds, other=0.0).to(tl.float32)
            capped = tl.where(in_bounds, _apply_fp32_softcap(raw, SOFTCAP), float("-inf"))
            scaled = tl.div_rn(capped, temp)
        else:
            raw = tl.load(row_ptr + cols, mask=in_bounds, other=float("-inf")).to(tl.float32)
            scaled = tl.div_rn(raw, temp)
        max_val = tl.max(tl.maximum(scaled, max_val))
    max_val = max_val.to(tl.float32)

    se = 0.0
    for start in range(0, vocab_size, BLOCK_SIZE):
        cols = tl.max_contiguous(start + tl.arange(0, BLOCK_SIZE), 4)
        in_bounds = cols < vocab_size
        raw = tl.load(row_ptr + cols, mask=in_bounds, other=0.0).to(tl.float32)
        if SOFTCAP is not None and SOFTCAP > 0.0:
            raw = _apply_fp32_softcap(raw, SOFTCAP)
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
    if SOFTCAP is not None and SOFTCAP > 0.0:
        raw_sel = _apply_fp32_softcap(raw_sel, SOFTCAP)
    selected = tl.div_rn(raw_sel, temp)
    out_val = tl.where(valid_tok, selected - max_val - lse, float("-inf"))
    tl.store(output_ptr + row, out_val)


# Unaligned-vocab (`vocab_size % 16 != 0`, e.g. Inkling-2 V=200,058) variants that
# suppress Triton's `divisible_by_16` specialization on `logits_stride`. Without this,
# a zero-copy padded view (`stride=200,064`, `% 16 == 0`) compiles a different
# `BlockedEncoding` reduction tree for `tl.sum(e, 0)` than a contiguous unpadded tensor
# (`stride=200,058`, `% 16 != 0`), causing 1-ULP drift against vLLM rollout. Vocabs
# divisible by 16 (Gemma 4, Qwen3.5/3.8, Qwen4-35B, GLM-5.3) continue using the
# original kernels untouched.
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
    softcap: float | None = None,
) -> torch.Tensor:
    """Launch adaptive split-tile reduction or 1-CTA/row scan on SM100."""
    softcap_val = _validate_softcap(softcap)
    num_rows = int(logits_2d.shape[0])
    if num_rows == 0:
        return output
    from .sm100_selected_cute import try_launch_sm100_selected_logprobs_0ulp_cute

    if try_launch_sm100_selected_logprobs_0ulp_cute(
        logits_2d,
        token_ids,
        output,
        num_token_ids=num_token_ids,
        max_contiguous_4=max_contiguous_4,
        split_max_rows=split_max_rows,
        precomputed_row_max=precomputed_row_max,
        softcap_val=softcap_val,
    ):
        return output
    vocab_size = int(logits_2d.shape[1])
    split_cfg = _resolve_split_tile_cfg(vocab_size)
    token_ids_block_size = (
        1
        if scalar_topk
        else min(triton.next_power_of_2(num_token_ids), MAX_TOKEN_IDS_PER_ROW_BLOCK)
    )
    softcap_kw = {"SOFTCAP": float(softcap_val)}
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
                    workspace,
                    "lp_pmax",
                    num_rows * (small_grid_y if softcap_val == 0.0 else grid_y),
                    logits_2d.device,
                    torch.float32,
                )
                row_max = _ws_1d(
                    workspace, "lp_rmax", num_rows, logits_2d.device, torch.float32
                )
                _sm100_tile_max_kernel[(num_rows, small_grid_y if softcap_val == 0.0 else grid_y)](
                    logits_2d,
                    logits_2d.stride(0),
                    partial_max,
                    small_grid_y if softcap_val == 0.0 else grid_y,
                    vocab_size,
                    BLOCK_SIZE=QWEN_LOGPROB_BLOCK_SIZE,
                    TILES_PER_CTA=small_tpc if softcap_val == 0.0 else tiles_per_cta,
                    MAX_CONTIGUOUS_4=max_contiguous_4,
                    BF16_MAX=(softcap_val == 0.0 and logits_2d.dtype is torch.bfloat16),
                    num_warps=2,
                    **softcap_kw,
                )
                _sm100_fold_max_kernel[(num_rows,)](
                    partial_max,
                    row_max,
                    small_grid_y if softcap_val == 0.0 else grid_y,
                    GRID_Y_POW2=small_pow2 if softcap_val == 0.0 else grid_y_pow2,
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
            exp_sum_grid_y = small_grid_y if softcap_val == 0.0 else grid_y
            exp_sum_tpc = small_tpc if softcap_val == 0.0 else tiles_per_cta
            exp_sum_warps = 4
            exp_sum_kernel[(num_rows, exp_sum_grid_y)](
                logits_2d,
                logits_2d.stride(0),
                row_max,
                partial_sum_t,
                num_rows,
                vocab_size,
                BLOCK_SIZE=QWEN_LOGPROB_BLOCK_SIZE,
                TILES_PER_CTA=exp_sum_tpc,
                MAX_CONTIGUOUS_4=max_contiguous_4,
                num_warps=exp_sum_warps,
                num_stages=1 if softcap_val == 0.0 else 3,
                **softcap_kw,
            )
            if scalar_topk or num_token_ids == 1:
                block_r = 32
                fold_vec_warps = 1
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
                    num_warps=fold_vec_warps,
                    **softcap_kw,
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
                    **softcap_kw,
                )
        else:
            selected_kernel = (
                _sm100_selected_logprob_unaligned_stride_kernel
                if (vocab_size % 16) != 0
                else _sm100_selected_logprob_kernel
            )
            selected_warps = 4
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
                num_warps=selected_warps,
                **softcap_kw,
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
    softcap: float | None = None,
) -> torch.Tensor:
    """Launch 0-ULP tempered selected-logprob forward directly from BF16 logits."""
    softcap_val = _validate_softcap(softcap)
    num_rows = int(logits_2d.shape[0])
    if num_rows == 0:
        return output
    vocab_size = int(logits_2d.shape[1])
    split_cfg = _resolve_split_tile_cfg(vocab_size)
    softcap_kw = {"SOFTCAP": float(softcap_val)}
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
                **softcap_kw,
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
                **softcap_kw,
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
                **softcap_kw,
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
                **softcap_kw,
            )
    return output


_VJP_LOG2E = tl.constexpr(1.4426950408889634)
_VJP_BLOCK = 2048
_VJP_CTAS = 32


@triton.jit
def _sm100_selected_vjp_online_stats_kernel(
    logits_ptr,
    logits_stride,
    temps_ptr,
    pm_ptr,
    pl_ptr,
    vocab_size,
    N_CTAS: tl.constexpr,
    BLOCK: tl.constexpr,
    TPC: tl.constexpr,
    HAS_TEMP: tl.constexpr = False,
) -> None:
    """Pass-1 online softmax stats over ``[R, V]`` (arbitrary row stride, int64 safe)."""
    row = tl.program_id(0).to(tl.int64)
    pid_t = tl.program_id(1).to(tl.int64)
    stride_i64 = logits_stride + tl.zeros((), dtype=tl.int64)
    row_ptr = logits_ptr + row * stride_i64
    if HAS_TEMP:
        inv_t = 1.0 / tl.load(temps_ptr + row).to(tl.float32)
    else:
        inv_t = 1.0
    base_tile = pid_t * TPC
    m = float("-inf")
    l = 0.0
    for k in tl.static_range(TPC):
        col = tl.max_contiguous((base_tile + k) * BLOCK + tl.arange(0, BLOCK).to(tl.int64), 16)
        in_bounds = col < vocab_size
        raw = tl.load(row_ptr + col, mask=in_bounds, other=float("-inf")).to(tl.float32)
        v = raw * inv_t if HAS_TEMP else raw
        m_tile = tl.max(v, 0)
        m_new = tl.maximum(m, m_tile)
        scale_old = tl.where(m > float("-inf"), tl.exp2((m - m_new) * _VJP_LOG2E), 0.0)
        e_tile = tl.where(
            in_bounds & (raw > float("-inf")),
            tl.exp2((v - m_new) * _VJP_LOG2E),
            0.0,
        )
        l = l * scale_old + tl.sum(e_tile, 0)
        m = m_new
    slot = row * N_CTAS + pid_t
    tl.store(pm_ptr + slot, m)
    tl.store(pl_ptr + slot, l)


@triton.jit
def _sm100_selected_vjp_fold_stats_kernel(
    pm_ptr,
    pl_ptr,
    rmax_out_ptr,
    log2_l_out_ptr,
    N_CTAS: tl.constexpr,
) -> None:
    """Fold per-CTA online stats into separate ``(rmax, log2_l)`` for low-T stability."""
    row = tl.program_id(0).to(tl.int64)
    offs = tl.arange(0, N_CTAS).to(tl.int64)
    base = row * N_CTAS + offs
    m = tl.load(pm_ptr + base)
    l = tl.load(pl_ptr + base)
    rmax = tl.max(m, 0)
    l_tot = tl.sum(
        tl.where(m > float("-inf"), l * tl.exp2((m - rmax) * _VJP_LOG2E), 0.0),
        0,
    )
    tl.store(rmax_out_ptr + row, rmax)
    tl.store(log2_l_out_ptr + row, tl.log2(l_tot))


@triton.jit
def _sm100_selected_softcap_vjp_write_bf16_pad_kernel(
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
    vocab_pad,
    BLOCK: tl.constexpr,
    TPC: tl.constexpr,
    HAS_TEMP: tl.constexpr = False,
    SOFTCAP: tl.constexpr = 0.0,
) -> None:
    """Fused Pass-2 selected-logprob VJP × softcap derivative + BF16 cast + ``[V..V_pad)`` zero-pad."""
    row = tl.program_id(0).to(tl.int64)
    pid_t = tl.program_id(1).to(tl.int64)
    l_stride_i64 = logits_stride + tl.zeros((), dtype=tl.int64)
    o_stride_i64 = out_stride + tl.zeros((), dtype=tl.int64)
    row_in = logits_ptr + row * l_stride_i64
    row_out = out_ptr + row * o_stride_i64
    rmax = tl.load(rmax_ptr + row)
    log2_l = tl.load(log2_l_ptr + row)
    g = tl.load(grad_ptr + row).to(tl.float32)
    if HAS_TEMP:
        inv_t = 1.0 / tl.load(temps_ptr + row).to(tl.float32)
        g_scaled = g * inv_t
    else:
        inv_t = 1.0
        g_scaled = g
    lbl = tl.load(labels_ptr + row).to(tl.int64)
    inv_cap = 1.0 / SOFTCAP if SOFTCAP is not None and SOFTCAP > 0.0 else 0.0
    base_tile = pid_t * TPC
    for k in tl.static_range(TPC):
        col = tl.max_contiguous((base_tile + k) * BLOCK + tl.arange(0, BLOCK).to(tl.int64), 16)
        in_pad = col < vocab_pad
        in_vocab = col < vocab_size
        raw = tl.load(row_in + col, mask=in_vocab, other=float("-inf")).to(tl.float32)
        valid = in_vocab & (raw > float("-inf"))
        v = raw * inv_t if HAS_TEMP else raw
        p = tl.where(valid, tl.exp2((v - rmax) * _VJP_LOG2E - log2_l), 0.0)
        res = -p * g_scaled
        res = tl.where(col == lbl, res + g_scaled, res)
        gy = tl.where(valid, res, 0.0)
        if SOFTCAP is not None and SOFTCAP > 0.0:
            t = tl.where(valid, raw * inv_cap, 0.0)
            gz = gy * (1.0 - t * t)
        else:
            gz = gy
        tl.store(row_out + col, gz.to(out_ptr.dtype.element_ty), mask=in_pad)


def launch_sm100_selected_softcap_vjp_bf16_padded(
    logits_2d: torch.Tensor,
    labels_1d: torch.Tensor,
    grad_selected_1d: torch.Tensor,
    out_pad_2d: torch.Tensor,
    *,
    softcap: float | None = None,
    temperatures: torch.Tensor | None = None,
    workspace: dict | None = None,
) -> torch.Tensor:
    """Compute fused selected-logprob + softcap VJP into a padded ``[R, V_pad]`` buffer.

    ``logits_2d`` holds the post-softcap (and optionally vocab-masked ``-inf``)
    ``[R, V]`` logits with unit column stride (e.g. a zero-copy ``[:, :V]`` view
    of a padded ``[R, V_pad]`` buffer). Writes ``dL/dz`` directly into
    ``out_pad_2d[:, :V]`` (casting to ``out_pad_2d.dtype``, typically BF16) and
    zeroes ``out_pad_2d[:, V:V_pad]`` in the same kernel pass so subsequent
    backward GEMMs run SM100 ``tcgen05`` ``align8`` with zero extra copies.
    """
    cap = _validate_softcap(softcap)
    if logits_2d.ndim != 2 or out_pad_2d.ndim != 2:
        raise ValueError("fused selected softcap VJP requires 2D logits and out_pad tensors")
    rows, vocab_size = int(logits_2d.shape[0]), int(logits_2d.shape[1])
    out_rows, vocab_pad = int(out_pad_2d.shape[0]), int(out_pad_2d.shape[1])
    if out_rows != rows or vocab_pad < vocab_size:
        raise ValueError(
            f"out_pad shape {tuple(out_pad_2d.shape)} incompatible with logits shape {tuple(logits_2d.shape)}"
        )
    if logits_2d.stride(1) != 1 or out_pad_2d.stride(1) != 1:
        raise ValueError("fused selected softcap VJP requires unit inner stride on logits and out_pad")
    if labels_1d.numel() != rows or grad_selected_1d.numel() != rows:
        raise ValueError("labels and grad_selected must match logits row count")
    if temperatures is not None and temperatures.numel() != rows:
        raise ValueError("temperatures must match logits row count")
    if rows == 0:
        return out_pad_2d

    if not logits_2d.is_cuda:
        y = logits_2d.to(torch.float32)
        valid = torch.isfinite(y)
        if temperatures is not None:
            t_col = temperatures.reshape(rows, 1).to(device=y.device, dtype=torch.float32)
            scaled = torch.where(valid, y / t_col, torch.tensor(float("-inf"), device=y.device))
            g_scaled = grad_selected_1d.reshape(rows, 1).to(device=y.device, dtype=torch.float32) / t_col
        else:
            scaled = y
            g_scaled = grad_selected_1d.reshape(rows, 1).to(device=y.device, dtype=torch.float32)
        probs = torch.softmax(scaled, dim=-1)
        probs = torch.where(valid, probs, torch.zeros_like(probs))
        gy = -probs * g_scaled
        lbl = labels_1d.reshape(rows, 1).to(device=y.device, dtype=torch.long)
        gy.scatter_add_(1, lbl, g_scaled)
        gy = torch.where(valid, gy, torch.zeros_like(gy))
        if cap > 0.0:
            t_ratio = torch.where(valid, y / float(cap), torch.zeros_like(y))
            gz = gy * (1.0 - t_ratio * t_ratio)
        else:
            gz = gy
        out_pad_2d[:, :vocab_size].copy_(gz.to(out_pad_2d.dtype))
        if vocab_pad > vocab_size:
            out_pad_2d[:, vocab_size:].zero_()
        return out_pad_2d

    dev = logits_2d.device
    labels_c = labels_1d.reshape(-1)
    if not labels_c.is_contiguous():
        labels_c = labels_c.contiguous()
    grad_c = grad_selected_1d.reshape(-1)
    if grad_c.dtype is not torch.float32 or not grad_c.is_contiguous():
        grad_c = grad_c.to(torch.float32).contiguous()
    has_temp = temperatures is not None
    if has_temp:
        assert temperatures is not None
        temps_c = temperatures.reshape(-1)
        if temps_c.dtype is not torch.float32 or not temps_c.is_contiguous():
            temps_c = temps_c.to(torch.float32).contiguous()
    else:
        temps_c = grad_c

    tpc_stats = max(1, triton.cdiv(vocab_size, _VJP_CTAS * _VJP_BLOCK))
    tpc_write = max(1, triton.cdiv(vocab_pad, _VJP_CTAS * _VJP_BLOCK))
    with torch.cuda.device(dev):
        pm = _ws_1d(workspace, "vjp_sc_pm", rows * _VJP_CTAS, dev, torch.float32)
        pl = _ws_1d(workspace, "vjp_sc_pl", rows * _VJP_CTAS, dev, torch.float32)
        rmax = _ws_1d(workspace, "vjp_sc_rmax", rows, dev, torch.float32)
        log2_l = _ws_1d(workspace, "vjp_sc_log2_l", rows, dev, torch.float32)
        _sm100_selected_vjp_online_stats_kernel[(rows, _VJP_CTAS)](
            logits_2d,
            logits_2d.stride(0),
            temps_c,
            pm,
            pl,
            vocab_size,
            N_CTAS=_VJP_CTAS,
            BLOCK=_VJP_BLOCK,
            TPC=tpc_stats,
            HAS_TEMP=has_temp,
            num_warps=4,
        )
        _sm100_selected_vjp_fold_stats_kernel[(rows,)](
            pm,
            pl,
            rmax,
            log2_l,
            N_CTAS=_VJP_CTAS,
            num_warps=1,
        )
        _sm100_selected_softcap_vjp_write_bf16_pad_kernel[(rows, _VJP_CTAS)](
            logits_2d,
            logits_2d.stride(0),
            out_pad_2d,
            out_pad_2d.stride(0),
            temps_c,
            labels_c,
            grad_c,
            rmax,
            log2_l,
            vocab_size,
            vocab_pad,
            BLOCK=_VJP_BLOCK,
            TPC=tpc_write,
            HAS_TEMP=has_temp,
            SOFTCAP=float(cap),
            num_warps=4,
        )
    return out_pad_2d


__all__ = [
    "DEFAULT_SPLIT_MAX_ROWS",
    "GLM5_VOCAB_SIZE",
    "INKLING2_LOGIT_SOFTCAP",
    "INKLING2_VOCAB_SIZE",
    "MAX_TOKEN_IDS_PER_ROW_BLOCK",
    "QWEN_LOGPROB_BLOCK_SIZE",
    "QWEN_VOCAB_SIZE",
    "_apply_fp32_softcap",
    "_resolve_split_tile_cfg",
    "_sm100_fold_max_kernel",
    "_sm100_fold_selected_logprob_kernel",
    "_sm100_fold_selected_logprob_vec_kernel",
    "_sm100_fp32_softcap_kernel",
    "_sm100_selected_logprob_kernel",
    "_sm100_selected_softcap_vjp_write_bf16_pad_kernel",
    "_sm100_selected_vjp_fold_stats_kernel",
    "_sm100_selected_vjp_online_stats_kernel",
    "_sm100_tempered_fold_selected_logprob_vec_kernel",
    "_sm100_tempered_selected_logprob_kernel",
    "_sm100_tempered_tile_exp_sum_kernel",
    "_sm100_tempered_tile_max_kernel",
    "_sm100_tile_exp_sum_kernel",
    "_sm100_tile_max_kernel",
    "_ws_1d",
    "apply_sm100_fp32_softcap",
    "launch_sm100_selected_logprobs",
    "launch_sm100_selected_softcap_vjp_bf16_padded",
    "launch_sm100_tempered_selected_logprobs",
]
