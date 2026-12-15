# Copyright (c) 2026 ByteDance Ltd. and/or its affiliates
# SPDX-License-Identifier: MIT

"""Fixed-DAG log-softmax shared by Gemma 4 rollout and training.

Tiles form the original 1024-element max/exp reductions in parallel. A single
warp folds exp partials in increasing tile order before parallel output stores.
The four launches preserve parent FP32 arithmetic and use 2056 bytes per row
of scratch; no workspace or activation survives the call except its output.
"""

from __future__ import annotations
from ...common.arch import is_sm100
from ...common.training_vision import register_log_softmax_width_override

import torch
import triton
import triton.language as tl


@triton.jit
def _gemma4_lsm_max(X, P, S0: tl.constexpr, S1: tl.constexpr):
    row = tl.program_id(0).to(tl.int64)
    tile = tl.program_id(1)
    c = tile * 1024 + tl.arange(0, 1024)
    v = tl.load(X + row * 262144 + c).to(tl.float32)
    v = tl.where((c == S0) | (c == S1), -float("inf"), v)
    tl.store(P + row * 256 + tile, tl.max(v, 0))


@triton.jit
def _gemma4_lsm_exp(X, P, E, S0: tl.constexpr, S1: tl.constexpr):
    row = tl.program_id(0).to(tl.int64)
    tile = tl.program_id(1)
    mx = tl.max(tl.load(P + row * 256 + tl.arange(0, 256)), 0)
    c = tile * 1024 + tl.arange(0, 1024)
    v = tl.load(X + row * 262144 + c).to(tl.float32)
    v = tl.where((c == S0) | (c == S1), -float("inf"), v)
    tl.store(E + row * 256 + tile, tl.sum(tl.exp(v - mx), 0))


@triton.jit
def _gemma4_lsm_fold(P, E, S):
    # Gather is warp-local (num_warps=1). Do not replace this recurrence with
    # tl.sum(partial): its tree changes the selected-logprob FP32 bytes.
    row = tl.program_id(0).to(tl.int64)
    offsets = tl.arange(0, 256)
    mx = tl.max(tl.load(P + row * 256 + offsets), 0)
    partial = tl.load(E + row * 256 + offsets)
    total = tl.full((1,), 0, tl.float32)
    for j in tl.static_range(256):
        total = total + tl.gather(partial, tl.full((1,), j, tl.int32), 0)
    tl.store(S + row * 2, mx)
    tl.store(S + row * 2 + 1, tl.log(tl.sum(total, 0)))


@triton.jit
def _gemma4_lsm_write(X, S, Y, S0: tl.constexpr, S1: tl.constexpr, BLOCK: tl.constexpr):
    row = tl.program_id(0).to(tl.int64)
    c = tl.program_id(1) * BLOCK + tl.arange(0, BLOCK)
    mx = tl.load(S + row * 2)
    logsum = tl.load(S + row * 2 + 1)
    v = tl.load(X + row * 262144 + c).to(tl.float32)
    out = tl.where((c == S0) | (c == S1), -float("inf"), v - mx - logsum)
    tl.store(Y + row * 262144 + c, out)


def gemma4_log_softmax(
    logits: torch.Tensor,
    dim: int = -1,
    *,
    suppress_token_ids: tuple[int, ...] = (),
) -> torch.Tensor:
    """Apply the fixed 1024-column tree and ordered 256-partial fold.

    ``suppress_token_ids`` is deliberately bounded to the two multimodal
    placeholder tokens instantiated by the target Gemma 4 26B-A4B graph.
    Suppression is part of the reduction itself, avoiding a full-vocabulary
    clone in the HF/FSDP selected-logprob frontend.
    """
    if dim not in (-1, logits.ndim - 1):
        raise ValueError("Gemma 4 invariant log-softmax supports only the final dim")
    if not logits.is_cuda or not is_sm100(logits.device):
        raise RuntimeError("Gemma 4 invariant log-softmax supports only B200/SM100")
    if logits.dtype not in (torch.float32, torch.bfloat16):
        raise ValueError("Gemma 4 invariant log-softmax requires FP32 or BF16 logits")
    if logits.ndim == 0 or logits.shape[-1] != 262144:
        raise ValueError(
            "Gemma 4 invariant log-softmax requires vocabulary width 262144"
        )
    if len(suppress_token_ids) > 2:
        raise ValueError(
            "Gemma 4 invariant log-softmax supports at most two suppressed tokens"
        )
    if len(set(suppress_token_ids)) != len(suppress_token_ids):
        raise ValueError("Gemma 4 suppressed token IDs must be unique")
    if any(
        token_id < 0 or token_id >= logits.shape[-1] for token_id in suppress_token_ids
    ):
        raise ValueError("Gemma 4 suppressed token ID is outside the vocabulary")
    suppress_token_id_0 = suppress_token_ids[0] if suppress_token_ids else -1
    suppress_token_id_1 = suppress_token_ids[1] if len(suppress_token_ids) > 1 else -1
    input_2d = logits.reshape(-1, logits.shape[-1]).contiguous()
    output = torch.empty_like(input_2d)
    rows = input_2d.shape[0]
    if rows:
        maxima = torch.empty((rows, 256), device=logits.device, dtype=torch.float32)
        partials = torch.empty_like(maxima)
        state = torch.empty((rows, 2), device=logits.device, dtype=torch.float32)
        _gemma4_lsm_max[(rows, 256)](
            input_2d, maxima, suppress_token_id_0, suppress_token_id_1
        )
        _gemma4_lsm_exp[(rows, 256)](
            input_2d, maxima, partials, suppress_token_id_0, suppress_token_id_1
        )
        _gemma4_lsm_fold[(rows,)](maxima, partials, state, num_warps=1)
        _gemma4_lsm_write[(rows, 64)](
            input_2d, state, output, suppress_token_id_0, suppress_token_id_1, 4096
        )
    return output.view(logits.shape)


register_log_softmax_width_override(262144, gemma4_log_softmax)

__all__ = ["gemma4_log_softmax"]
