# Copyright (c) 2026 ByteDance Ltd. and/or its affiliates
# SPDX-License-Identifier: MIT
"""Q35 partial-NeoX input VJP delegating to ``kernels/common/rope_backward.py``."""

from __future__ import annotations

import torch

from ..common.rope_backward import launch_partial_neox_rope_vjp


def qwen35_text_rope_vjp(grad_query, grad_key, cos, sin, *, needs=(True, True)):
    if (
        grad_query.ndim != 3
        or grad_key.shape != (grad_query.shape[0], 2, 256)
        or grad_query.shape[1:] != (16, 256)
    ):
        raise ValueError("Q35 RoPE VJP requires Q[T,16,256], K[T,2,256]")
    if any(
        t.dtype != torch.bfloat16 or not t.is_cuda or t.device != grad_query.device
        for t in (grad_query, grad_key, cos, sin)
    ):
        raise ValueError("Q35 RoPE VJP requires BF16 on one CUDA device")
    tokens = grad_query.shape[0]
    if cos.numel() != tokens * 64 or sin.shape != cos.shape or len(needs) != 2:
        raise ValueError(
            "Q35 RoPE VJP requires cos/sin with 64 values per token and two gradient flags"
        )
    q, k = grad_query.contiguous(), grad_key.contiguous()
    c, s = cos.reshape(tokens, 64).contiguous(), sin.reshape(tokens, 64).contiguous()
    return launch_partial_neox_rope_vjp(
        q,
        k,
        c,
        s,
        q_heads=16,
        k_heads=2,
        head_dim=256,
        rotary_dim=64,
        need_q=bool(needs[0]),
        need_k=bool(needs[1]),
        repeat_half_freq=False,
    )


__all__ = ["qwen35_text_rope_vjp"]
