# Copyright (c) 2026 ByteDance Ltd. and/or its affiliates
# SPDX-License-Identifier: MIT

"""Q35 native FA4 VJP consuming explicitly mapped invariant forward state.

The gradient oracle is pinned native FlashAttention4 BF16 causal attention
(scale 1/16), followed by FP32 sigmoid -> BF16 and FP32 product -> BF16.
It is not the removed quadratic PyTorch replay's probability-rounding DAG.

Forward state is mathematically compatible: O is ungated BF16 [T,Hq,256],
LSE is natural-log FP32 [T,Hq], causal origins are given by the same int32
cu_seqlens for Q/K, and K/V remain GQA-compressed [T,Hkv,256]. The native
backward owns GQA summation. Invariant O/LSE differ numerically from its
native primal; bounded gradient fidelity must be qualified separately.
No state is recovered by dividing the rounded gated output (unsafe at zero).
"""

from __future__ import annotations

import torch

from invariant_kernel.kernels.qwen35.attention_ops import (
    qwen35_fused_gate_bwd_prep as _fused_gate_bwd_prep,
    qwen35_lse_heads_first as _lse_heads_first,
)


def gated_attention_vjp(q, k, v, gate, indptr, ungated, lse, grad_output, *,
                        max_seqlen, needs=(True, True, True, True)):
    """First-order VJP; saved tensors are per invocation and unpacked once."""
    need_attn = any(needs[:3]) and q.shape[0] > 0
    need_gate = bool(needs[3])
    grad_attention, grad_gate = _fused_gate_bwd_prep(
        gate,
        ungated,
        grad_output,
        need_attn=need_attn,
        need_gate=need_gate,
    )
    gradients = [None, None, None]
    if any(needs[:3]):
        if q.shape[0] == 0:
            gradients = [torch.zeros_like(t) for t in (q, k, v)]
        else:
            from flash_attn.cute.interface import _flash_attn_bwd

            gradients = _flash_attn_bwd(
                q, k, v, ungated, grad_attention, _lse_heads_first(lse),
                softmax_scale=1 / 16, causal=True, softcap=0.0,
                cu_seqlens_q=indptr, cu_seqlens_k=indptr,
                max_seqlen_q=max_seqlen, max_seqlen_k=max_seqlen,
                deterministic=False,
            )
    return tuple(gradient if need else None for gradient, need in zip(
        (*gradients, grad_gate), needs, strict=True))
