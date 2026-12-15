# Copyright (c) 2026 ByteDance Ltd. and/or its affiliates
# SPDX-License-Identifier: MIT

"""Pinned FA4 forward for the frozen Gemma 4 BF16 vision tower."""

import torch
from flash_attn.cute.interface import _flash_attn_fwd


def vision_attention_forward(query, key, value, lengths):
    """BHSD Q/K/V -> BSHD output; noncausal, scale 1, native 72-wide heads.

    A fixed single KV reduction avoids batch-dependent split/combine choices.
    This is forward-only: the vision tower must be frozen; the downstream
    projector retains its own autograd implementation.
    """
    if (query.ndim != 4 or query.shape != key.shape or key.shape != value.shape
            or query.shape[1] != 16 or query.shape[-1] != 72):
        raise ValueError("Gemma 4 vision FA4 requires matching [B,16,S,72] Q/K/V")
    if any(x.dtype != torch.bfloat16 or x.device != query.device or not x.is_cuda
           for x in (query, key, value)):
        raise ValueError("Gemma 4 vision FA4 requires CUDA BF16 Q/K/V")
    if torch.is_grad_enabled() and any(x.requires_grad for x in (query, key, value)):
        raise RuntimeError("Gemma 4 vision FA4 supports only a frozen vision tower")
    if (lengths.dtype != torch.int32 or lengths.shape != (query.shape[0],)
            or lengths.device != query.device):
        raise ValueError("Gemma 4 vision FA4 requires per-frame INT32 key lengths")
    output, _lse, *_ = _flash_attn_fwd(
        query.transpose(1, 2), key.transpose(1, 2), value.transpose(1, 2),
        softmax_scale=1.0, causal=False, num_splits=1, pack_gqa=False,
        seqused_k=lengths, return_lse=True,
    )
    return output
