# Copyright (c) 2026 ByteDance Ltd. and/or its affiliates
# SPDX-License-Identifier: MIT

"""SM100 selected-token log-probabilities with same-pass entropy and ``sum(p^2)``.

The selected log-probability keeps the reduction DAG of ``sm100_selected`` bit for bit: the
row max comes from the same max kernels, each 1024-wide tile is exponentiated and summed by
the same expression, and the tiles are folded ``0..NUM_TILES-1`` in order. The auxiliary
metrics ride the exp-sum pass instead of a second full-vocabulary softmax:

- ``A = sum_j e_j * (z_j - max)`` with ``e_j = exp(z_j - max)`` gives the Shannon entropy
  ``H = log(S) - A / S`` (``S = sum_j e_j``);
- ``Q = sum_j e_j^2`` gives ``sum_j p_j^2 = Q / S^2``.

``z`` is the logit the log-probability is taken from: the BF16/FP32 logit, or
``RN(logit_fp32 / temperature)`` on the tempered route, so the metrics describe the same
distribution as the selected log-probability. Suppressed (``-inf``) entries contribute zero.
Both metrics are FP32 and batch-invariant (a row's bits depend on the row alone); they have
no external bitwise reference.

The VJP reuses the online softmax statistics of ``softmax_backward`` and adds
``dH/dz_j = -p_j (ln p_j + H)`` and ``d sum(p^2)/dz_j = 2 p_j (p_j - sum(p^2))`` to the
selected-logprob gradient in the same in-place write pass.
"""

from __future__ import annotations

import torch
import triton
import triton.language as tl

from . import sm100_selected as _selected
from .sm100_selected import (
    _SMALL_ROW_SPLIT_MAX,
    DEFAULT_SPLIT_MAX_ROWS,
    QWEN_LOGPROB_BLOCK_SIZE,
    _sm100_fold_max_kernel,
    _sm100_tempered_tile_max_kernel,
    _sm100_tile_max_kernel,
    _ws_1d,
)
from .softmax_backward import (
    _FAST_VJP_BLOCK,
    _FAST_VJP_CTAS,
    _tempered_vjp_fold_stats_kernel,
    _tempered_vjp_online_stats_kernel,
    _vjp_fold_stats_kernel,
    _vjp_online_stats_kernel,
)

_LOG2E = tl.constexpr(1.4426950408889634)
_LN2 = tl.constexpr(0.6931471805599453)


@triton.jit(do_not_specialize=["num_rows"])
def _sm100_tile_exp_sum_aux_kernel(
    logits_ptr,
    logits_stride,
    temps_ptr,
    row_max_ptr,
    partial_sum_t_ptr,
    partial_ent_t_ptr,
    partial_sq_t_ptr,
    num_rows,
    vocab_size,
    BLOCK_SIZE: tl.constexpr,
    TILES_PER_CTA: tl.constexpr,
    MAX_CONTIGUOUS_4: tl.constexpr = False,
    TEMPERED: tl.constexpr = False,
    WITH_SUM_PI_SQUARED: tl.constexpr = False,
):
    """Per-tile ``sum(e)``, ``sum(e * (z - max))`` and optional ``sum(e^2)`` in one read."""
    row = tl.program_id(0).to(tl.int64)
    pid_t = tl.program_id(1)
    tile_base = pid_t * TILES_PER_CTA
    stride_i64 = logits_stride + tl.zeros((), dtype=tl.int64)
    nr_i64 = num_rows + tl.zeros((), dtype=tl.int64)
    row_ptr = logits_ptr + row * stride_i64
    max_val = tl.load(row_max_ptr + row)
    if TEMPERED:
        temp = tl.load(temps_ptr + row).to(tl.float32)
    for k in tl.static_range(TILES_PER_CTA):
        tile = tile_base + k
        if tile.to(tl.int64) * BLOCK_SIZE < vocab_size:
            if MAX_CONTIGUOUS_4:
                cols = tl.max_contiguous(tile * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE), 4)
            else:
                cols = tile * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
            in_bounds = cols < vocab_size
            logits = tl.load(row_ptr + cols, mask=in_bounds, other=0.0).to(tl.float32)
            if TEMPERED:
                logits = tl.div_rn(logits, temp)
            shifted = logits - max_val
            e = tl.where(in_bounds, tl.exp(shifted), 0.0)
            slot = tile * nr_i64 + row
            tl.store(partial_sum_t_ptr + slot, tl.sum(e, 0))
            # e == 0 covers padding lanes and -inf logits, where e * shifted would be 0 * -inf.
            tl.store(partial_ent_t_ptr + slot, tl.sum(tl.where(e > 0.0, e * shifted, 0.0), 0))
            if WITH_SUM_PI_SQUARED:
                tl.store(partial_sq_t_ptr + slot, tl.sum(e * e, 0))


@triton.jit(do_not_specialize=["num_rows"])
def _sm100_fold_selected_logprob_aux_vec_kernel(
    output_ptr,
    entropy_ptr,
    sum_pi_squared_ptr,
    logits_ptr,
    logits_stride,
    temps_ptr,
    topk_ids_ptr,
    row_max_ptr,
    partial_sum_t_ptr,
    partial_ent_t_ptr,
    partial_sq_t_ptr,
    num_rows,
    BLOCK_R: tl.constexpr = 128,
    NUM_TILES: tl.constexpr = 243,
    TEMPERED: tl.constexpr = False,
    WITH_SUM_PI_SQUARED: tl.constexpr = False,
    vocab_size=-1,
):
    """Sequential tile fold of the three sums, then selected log-prob, entropy and ``sum(p^2)``."""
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
    se = tl.zeros((BLOCK_R,), dtype=tl.float32)
    ent = tl.zeros((BLOCK_R,), dtype=tl.float32)
    sq = tl.zeros((BLOCK_R,), dtype=tl.float32)
    for t in range(NUM_TILES):
        slot = t * nr_i64 + rows
        se += tl.load(partial_sum_t_ptr + slot, mask=mask, other=0.0)
        ent += tl.load(partial_ent_t_ptr + slot, mask=mask, other=0.0)
        if WITH_SUM_PI_SQUARED:
            sq += tl.load(partial_sq_t_ptr + slot, mask=mask, other=0.0)
    lse = tl.log(se)
    token_id = tl.load(topk_ids_ptr + rows, mask=mask, other=0).to(tl.int64)
    valid_tok = (token_id >= 0) & (token_id < eff_vocab)
    tl.device_assert(
        valid_tok | (token_id == -1) | (token_id == -100),
        "sm100_fold_selected_logprob_aux_vec: token_id out of bounds",
        mask=mask,
    )
    safe_tok = tl.where(mask & valid_tok, token_id, 0)
    selected = tl.load(
        logits_ptr + rows * stride_i64 + safe_tok, mask=mask & valid_tok, other=0.0
    ).to(tl.float32)
    if TEMPERED:
        temp = tl.load(temps_ptr + rows, mask=mask, other=1.0).to(tl.float32)
        selected = tl.div_rn(selected, temp)
    out_val = tl.where(valid_tok, selected - max_val - lse, float("-inf"))
    tl.store(output_ptr + rows, out_val, mask=mask)
    tl.store(entropy_ptr + rows, lse - ent / se, mask=mask)
    if WITH_SUM_PI_SQUARED:
        tl.store(sum_pi_squared_ptr + rows, sq / (se * se), mask=mask)


@triton.jit
def _sm100_selected_logprob_aux_kernel(
    output_ptr,
    entropy_ptr,
    sum_pi_squared_ptr,
    logits_ptr,
    logits_stride,
    temps_ptr,
    topk_ids_ptr,
    vocab_size,
    BLOCK_SIZE: tl.constexpr,
    MAX_CONTIGUOUS_4: tl.constexpr = False,
    TEMPERED: tl.constexpr = False,
    WITH_SUM_PI_SQUARED: tl.constexpr = False,
):
    """1-CTA/row ordered scan for general ``V`` or ``rows > split_max_rows``."""
    row = tl.program_id(0).to(tl.int64)
    stride_i64 = logits_stride + tl.zeros((), dtype=tl.int64)
    row_ptr = logits_ptr + row * stride_i64
    if TEMPERED:
        temp = tl.load(temps_ptr + row).to(tl.float32)

    max_val = float("-inf")
    for start in range(0, vocab_size, BLOCK_SIZE):
        if TEMPERED:
            cols = tl.max_contiguous(start + tl.arange(0, BLOCK_SIZE), 4)
            raw = tl.load(row_ptr + cols, mask=cols < vocab_size, other=float("-inf")).to(
                tl.float32
            )
            logits = tl.div_rn(raw, temp)
        elif MAX_CONTIGUOUS_4:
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
    ent = 0.0
    sq = 0.0
    for start in range(0, vocab_size, BLOCK_SIZE):
        if MAX_CONTIGUOUS_4 or TEMPERED:
            cols = tl.max_contiguous(start + tl.arange(0, BLOCK_SIZE), 4)
        else:
            cols = start + tl.arange(0, BLOCK_SIZE)
        in_bounds = cols < vocab_size
        logits = tl.load(row_ptr + cols, mask=in_bounds, other=0.0).to(tl.float32)
        if TEMPERED:
            logits = tl.div_rn(logits, temp)
        shifted = logits - max_val
        e = tl.where(in_bounds, tl.exp(shifted), 0.0)
        se += tl.sum(e)
        ent += tl.sum(tl.where(e > 0.0, e * shifted, 0.0))
        if WITH_SUM_PI_SQUARED:
            sq += tl.sum(e * e)
    lse = tl.log(se)

    vocab_i64 = vocab_size + tl.zeros((), dtype=tl.int64)
    token_id = tl.load(topk_ids_ptr + row).to(tl.int64)
    valid_tok = (token_id >= 0) & (token_id < vocab_i64)
    tl.device_assert(
        valid_tok | (token_id == -1) | (token_id == -100),
        "sm100_selected_logprob_aux: token_id out of bounds",
    )
    safe_tok = tl.where(valid_tok, token_id, 0)
    selected = tl.load(row_ptr + safe_tok, mask=valid_tok, other=0.0).to(tl.float32)
    if TEMPERED:
        selected = tl.div_rn(selected, temp)
    out_val = tl.where(valid_tok, selected - max_val - lse, float("-inf"))
    tl.store(output_ptr + row, out_val)
    tl.store(entropy_ptr + row, lse - ent / se)
    if WITH_SUM_PI_SQUARED:
        tl.store(sum_pi_squared_ptr + row, sq / (se * se))


# Same reason as the unaligned-stride wrappers in ``sm100_selected``: with ``vocab_size % 16
# != 0`` a ``divisible_by_16`` specialization on ``logits_stride`` would change the
# ``tl.sum(e, 0)`` reduction tree of a padded view against a contiguous tensor.
_sm100_tile_exp_sum_aux_unaligned_stride_kernel = triton.jit(
    do_not_specialize=["num_rows", "logits_stride"]
)(_sm100_tile_exp_sum_aux_kernel.fn)
_sm100_selected_logprob_aux_unaligned_stride_kernel = triton.jit(
    do_not_specialize=["logits_stride"]
)(_sm100_selected_logprob_aux_kernel.fn)


@triton.jit
def _vjp_write_grad_aux_kernel(
    logits_ptr,
    logits_stride,
    out_ptr,
    out_stride,
    temps_ptr,
    labels_ptr,
    grad_ptr,
    grad_entropy_ptr,
    grad_sum_pi_squared_ptr,
    entropy_ptr,
    sum_pi_squared_ptr,
    rmax_ptr,
    log2_l_ptr,
    vocab_size,
    BLOCK: tl.constexpr,
    TPC: tl.constexpr,
    TEMPERED: tl.constexpr = False,
    WITH_SUM_PI_SQUARED: tl.constexpr = False,
):
    """Pass-2 in-place gradient of selected log-prob, entropy and optional ``sum(p^2)``.

    The selected-logprob part is the expression of ``_vjp_write_grad_kernel`` (untempered,
    ``rmax_ptr`` holds its ``lse_log2``) or ``_tempered_vjp_write_grad_kernel``. A row whose
    auxiliary cotangent is exactly zero skips that term, so a non-finite forward metric
    cannot reach a gradient that does not ask for it. An entry with ``p == 0`` contributes
    nothing to the entropy term, as in the forward pass (``e > 0``): that includes a finite
    logit so low that its exponent overflows to ``-inf`` (a ``finfo.min`` mask).

    The tempered exponent takes the gap to the row maximum in logit units and scales it
    afterwards, ``(raw - rmax) * inv_t``, as the statistics pass does: exactly ``0`` at the
    maximum and never positive, at any temperature. The last step is an explicit ``tl.fma``,
    the form ``_tempered_vjp_write_grad_kernel`` writes and ``_vjp_write_grad_kernel``
    compiles to on every vector lane. Here ``log2_p`` has a second use, and contraction left
    to the compiler is not uniform across lanes (an earlier form of this exponent fused 16
    of 64), which moves ``p`` off the selected-only bits on the others.
    """
    row = tl.program_id(0).to(tl.int64)
    pid_t = tl.program_id(1)
    l_stride_i64 = logits_stride + tl.zeros((), dtype=tl.int64)
    o_stride_i64 = out_stride + tl.zeros((), dtype=tl.int64)
    row_in = logits_ptr + row * l_stride_i64
    row_out = out_ptr + row * o_stride_i64
    rmax = tl.load(rmax_ptr + row)
    g = tl.load(grad_ptr + row)
    g_ent = tl.load(grad_entropy_ptr + row)
    ent = tl.load(entropy_ptr + row)
    if WITH_SUM_PI_SQUARED:
        g_sq = tl.load(grad_sum_pi_squared_ptr + row)
        sq = tl.load(sum_pi_squared_ptr + row)
    if TEMPERED:
        # dL/d(logit) = (dL/dz) / temp: scale the per-row cotangents once, as the tempered VJP.
        inv_t = 1.0 / tl.load(temps_ptr + row).to(tl.float32)
        log2_l = tl.load(log2_l_ptr + row)
        g = g * inv_t
        g_ent = g_ent * inv_t
        if WITH_SUM_PI_SQUARED:
            g_sq = g_sq * inv_t
    lbl = tl.load(labels_ptr + row).to(tl.int64)
    base_tile = pid_t * TPC
    for k in tl.static_range(TPC):
        col = tl.max_contiguous((base_tile + k) * BLOCK + tl.arange(0, BLOCK), 16)
        in_bounds = col < vocab_size
        raw = tl.load(row_in + col, mask=in_bounds, other=float("-inf")).to(tl.float32)
        finite = in_bounds & (raw > float("-inf"))
        if TEMPERED:
            log2_p = tl.fma((raw - rmax) * inv_t, _LOG2E, -log2_l)
        else:
            log2_p = tl.fma(raw, _LOG2E, -rmax)
        p = tl.where(finite, tl.exp2(log2_p), 0.0)
        res = -p * g
        res = tl.where(col == lbl, res + g, res)
        ln_p = tl.where(finite, log2_p, 0.0) * _LN2
        # p == 0 also covers a finite logit whose exponent overflowed to -inf, where
        # p * ln(p) would be 0 * -inf instead of its limit 0. A NaN p is not 0 and still
        # propagates.
        ln_p_plus_ent = tl.where(p == 0.0, 0.0, ln_p + ent)
        res = tl.where(g_ent != 0.0, res - g_ent * p * ln_p_plus_ent, res)
        if WITH_SUM_PI_SQUARED:
            res = tl.where(g_sq != 0.0, res + g_sq * 2.0 * p * (p - sq), res)
        tl.store(row_out + col, tl.where(raw > float("-inf"), res, 0.0), mask=in_bounds)


def _split_geometry(vocab_size: int, num_rows: int, split_max_rows: int):
    # Read through the module so both launchers always share one split-tile resolver.
    split_cfg = _selected._resolve_split_tile_cfg(vocab_size)
    if split_cfg is None or num_rows > split_max_rows:
        return None
    num_tiles, small_grid_y, small_tpc, small_pow2, large_grid_y, large_tpc, large_pow2 = split_cfg
    if num_rows <= _SMALL_ROW_SPLIT_MAX:
        return num_tiles, small_grid_y, small_tpc, small_pow2
    return num_tiles, large_grid_y, large_tpc, large_pow2


def launch_sm100_selected_logprobs_aux(
    logits_2d: torch.Tensor,
    token_ids: torch.Tensor,
    output: torch.Tensor,
    entropy: torch.Tensor,
    *,
    max_contiguous_4: bool,
    sum_pi_squared: torch.Tensor | None = None,
    temperatures: torch.Tensor | None = None,
    split_max_rows: int = DEFAULT_SPLIT_MAX_ROWS,
    precomputed_row_max: torch.Tensor | None = None,
    workspace: dict | None = None,
) -> torch.Tensor:
    """Selected log-probs (bits of ``launch_sm100[_tempered]_selected_logprobs``) plus entropy.

    One 1-D token ID per row. ``temperatures`` selects the tempered DAG, which always uses the
    ``max_contiguous(..., 4)`` lane assignment like ``launch_sm100_tempered_selected_logprobs``.
    ``entropy`` and the optional ``sum_pi_squared`` are contiguous FP32 ``[rows]`` outputs.
    """
    num_rows = int(logits_2d.shape[0])
    if num_rows == 0:
        return output
    vocab_size = int(logits_2d.shape[1])
    device = logits_2d.device
    tempered = temperatures is not None
    with_sq = sum_pi_squared is not None
    if tempered and precomputed_row_max is not None:
        raise ValueError("precomputed_row_max holds untempered maxima; pass temperatures=None")
    lanes_4 = True if tempered else max_contiguous_4
    # Unused pointer arguments still need a valid tensor of the right element type. The
    # writable ones never alias a live output: nothing is stored through them while
    # ``WITH_SUM_PI_SQUARED`` is off, and a store that slipped past that switch must not
    # land in ``entropy`` or in the per-tile entropy sums.
    temps_arg = temperatures if tempered else entropy
    unused = None if with_sq else _ws_1d(workspace, "lp_unused", 1, device, torch.float32)
    sq_arg = sum_pi_squared if with_sq else unused
    unaligned = (vocab_size % 16) != 0
    geometry = _split_geometry(vocab_size, num_rows, split_max_rows)
    with torch.cuda.device(device):
        if geometry is None:
            kernel = (
                _sm100_selected_logprob_aux_unaligned_stride_kernel
                if unaligned
                else _sm100_selected_logprob_aux_kernel
            )
            kernel[(num_rows,)](
                output,
                entropy,
                sq_arg,
                logits_2d,
                logits_2d.stride(0),
                temps_arg,
                token_ids,
                vocab_size,
                BLOCK_SIZE=QWEN_LOGPROB_BLOCK_SIZE,
                MAX_CONTIGUOUS_4=lanes_4,
                TEMPERED=tempered,
                WITH_SUM_PI_SQUARED=with_sq,
                num_warps=4,
            )
            return output

        num_tiles, grid_y, tiles_per_cta, grid_y_pow2 = geometry
        if precomputed_row_max is not None:
            row_max = (
                precomputed_row_max
                if precomputed_row_max.is_contiguous()
                else precomputed_row_max.contiguous()
            )
        else:
            partial_max = _ws_1d(workspace, "lp_pmax", num_rows * grid_y, device, torch.float32)
            row_max = _ws_1d(workspace, "lp_rmax", num_rows, device, torch.float32)
            if tempered:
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
            else:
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

        tiles = num_tiles * num_rows
        partial_sum_t = _ws_1d(workspace, "lp_psum_t", tiles, device, torch.float32)
        partial_ent_t = _ws_1d(workspace, "lp_pent_t", tiles, device, torch.float32)
        partial_sq_t = (
            _ws_1d(workspace, "lp_psq_t", tiles, device, torch.float32)
            if with_sq
            else unused
        )
        exp_sum_kernel = (
            _sm100_tile_exp_sum_aux_unaligned_stride_kernel
            if unaligned
            else _sm100_tile_exp_sum_aux_kernel
        )
        exp_sum_grid_y = grid_y
        exp_sum_tpc = tiles_per_cta
        if not tempered:
            from .sm100_selected import _resolve_split_tile_cfg

            _cfg = _resolve_split_tile_cfg(vocab_size)
            if _cfg is not None:
                exp_sum_grid_y = _cfg[1]
                exp_sum_tpc = _cfg[2]
        exp_sum_kernel[(num_rows, exp_sum_grid_y)](
            logits_2d,
            logits_2d.stride(0),
            temps_arg,
            row_max,
            partial_sum_t,
            partial_ent_t,
            partial_sq_t,
            num_rows,
            vocab_size,
            BLOCK_SIZE=QWEN_LOGPROB_BLOCK_SIZE,
            TILES_PER_CTA=exp_sum_tpc,
            MAX_CONTIGUOUS_4=lanes_4,
            TEMPERED=tempered,
            WITH_SUM_PI_SQUARED=with_sq,
            num_warps=4,
        )
        block_r = 128
        _sm100_fold_selected_logprob_aux_vec_kernel[(triton.cdiv(num_rows, block_r),)](
            output,
            entropy,
            sq_arg,
            logits_2d,
            logits_2d.stride(0),
            temps_arg,
            token_ids,
            row_max,
            partial_sum_t,
            partial_ent_t,
            partial_sq_t,
            num_rows,
            BLOCK_R=block_r,
            NUM_TILES=num_tiles,
            TEMPERED=tempered,
            WITH_SUM_PI_SQUARED=with_sq,
            vocab_size=vocab_size,
            num_warps=4,
        )
    return output


def selected_logprob_aux_vjp_fast(
    logits: torch.Tensor,
    labels: torch.Tensor,
    grad_selected: torch.Tensor,
    grad_entropy: torch.Tensor,
    entropy: torch.Tensor,
    *,
    grad_sum_pi_squared: torch.Tensor | None = None,
    sum_pi_squared: torch.Tensor | None = None,
    temperatures: torch.Tensor | None = None,
    out: torch.Tensor | None = None,
    workspace: dict | None = None,
) -> torch.Tensor:
    """2-pass online VJP of ``(selected log-prob, entropy[, sum(p^2)])`` w.r.t. ``logits``.

    ``entropy`` / ``sum_pi_squared`` are the forward values of the same rows; a row's
    ``entropy`` is only used where its ``grad_entropy`` is non-zero. Supports the
    race-free in-place ``out=logits`` overwrite of ``selected_logprob_logits_vjp_fast``.
    """
    if (
        logits.ndim != 2
        or logits.shape[1] <= 0
        or not logits.is_cuda
        or logits.dtype not in (torch.float32, torch.bfloat16)
    ):
        raise ValueError("selected-logprob aux VJP requires CUDA BF16/FP32 logits [R,V] with V > 0")
    rows = int(logits.shape[0])
    vocab_size = int(logits.shape[1])
    with_sq = grad_sum_pi_squared is not None
    if with_sq != (sum_pi_squared is not None):
        raise ValueError("grad_sum_pi_squared and sum_pi_squared must be passed together")
    fp32_rows = [grad_selected, grad_entropy, entropy]
    if with_sq:
        fp32_rows += [grad_sum_pi_squared, sum_pi_squared]
    if (
        labels.shape != (rows,)
        or labels.dtype not in (torch.int32, torch.int64)
        or labels.device != logits.device
        or any(
            t.shape != (rows,) or t.dtype != torch.float32 or t.device != logits.device
            for t in fp32_rows
        )
        or (
            temperatures is not None
            and (
                temperatures.shape != (rows,)
                or temperatures.dtype not in (torch.float32, torch.bfloat16)
                or temperatures.device != logits.device
            )
        )
    ):
        raise ValueError(
            "selected-logprob aux VJP requires matching labels, FP32 per-row gradients/metrics, "
            "and temperatures"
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
            raise ValueError("selected-logprob aux VJP output must match logits shape/dtype/device")
        output = out
    if rows == 0:
        return output

    tempered = temperatures is not None
    tpc = max(1, triton.cdiv(vocab_size, _FAST_VJP_CTAS * _FAST_VJP_BLOCK))
    labels_c = labels if labels.is_contiguous() else labels.contiguous()
    grad_c, grad_ent_c, ent_c = (t if t.is_contiguous() else t.contiguous() for t in fp32_rows[:3])
    if with_sq:
        grad_sq_c, sq_c = (t if t.is_contiguous() else t.contiguous() for t in fp32_rows[3:])
    else:
        grad_sq_c, sq_c = grad_ent_c, ent_c
    temps_c = (
        (temperatures if temperatures.is_contiguous() else temperatures.contiguous())
        if tempered
        else ent_c
    )
    device = source.device
    with torch.cuda.device(device):
        pm = _ws_1d(workspace, "vjp_pm", rows * _FAST_VJP_CTAS, device, torch.float32)
        pl = _ws_1d(workspace, "vjp_pl", rows * _FAST_VJP_CTAS, device, torch.float32)
        # Row statistics exactly as the selected-logprob VJP of the same route takes them.
        if tempered:
            rmax = _ws_1d(workspace, "vjp_rmax", rows, device, torch.float32)
            log2_l = _ws_1d(workspace, "vjp_log2_l", rows, device, torch.float32)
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
        else:
            # ``rmax`` carries ``lse_log2``; the untempered write pass reads nothing else.
            rmax = _ws_1d(workspace, "vjp_lse", rows, device, torch.float32)
            log2_l = rmax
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
                rmax,
                N_CTAS=_FAST_VJP_CTAS,
                num_warps=1,
            )
        _vjp_write_grad_aux_kernel[(rows, _FAST_VJP_CTAS)](
            source,
            source.stride(0),
            output,
            output.stride(0),
            temps_c,
            labels_c,
            grad_c,
            grad_ent_c,
            grad_sq_c,
            ent_c,
            sq_c,
            rmax,
            log2_l,
            vocab_size,
            BLOCK=_FAST_VJP_BLOCK,
            TPC=tpc,
            TEMPERED=tempered,
            WITH_SUM_PI_SQUARED=with_sq,
            num_warps=4,
        )
    return output


__all__ = [
    "_sm100_fold_selected_logprob_aux_vec_kernel",
    "_sm100_selected_logprob_aux_kernel",
    "_sm100_tile_exp_sum_aux_kernel",
    "_vjp_write_grad_aux_kernel",
    "launch_sm100_selected_logprobs_aux",
    "selected_logprob_aux_vjp_fast",
]
