# Copyright 2025 The Qwen team, Alibaba Group and the HuggingFace Inc. team. All rights reserved.
# Copyright (c) 2025 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# Copyright (c) 2026 ByteDance Ltd. and/or its affiliates
# SPDX-License-Identifier: Apache-2.0
#
# This file has been modified by ByteDance Ltd. and/or its affiliates on 2026-12-15.
#
# Original file was released under the Apache License 2.0, with the full
# license text available at LICENSES/Apache-2.0.txt.
#
# This modified file is released under the same license.

"""Differentiable FP32 chunked gated delta-rule VJP reference helpers."""

from __future__ import annotations

import torch


def _torch_chunk_gdr_one(q, k, v, g, beta, initial_state, chunk_size):
    """Differentiable fp32 chunked delta rule for a batch of equal-length sequences.

    ``q..beta``: ``[B, T, H, D]``. B>1 is the micro_*_batch_size_per_gpu>1 trainer micro-forward;
    every sequence is advanced independently (the batch dim never enters a reduction), so row
    values match B=1 exactly.

    This is the megatron ``torch_chunk_gated_delta_rule`` reference, unchanged except that it takes
    ``initial_state`` in the kernel's ``[N, H, V, K]`` layout. It exists only to supply a
    vector-Jacobian product (see :class:`_GdnChunkAutograd`); it never runs in the forward.
    """
    q, k, v, beta, g = (x.transpose(1, 2).contiguous().float() for x in (q, k, v, beta, g))
    _, num_heads, T, k_dim = k.shape
    v_dim = v.shape[-1]

    pad = (chunk_size - T % chunk_size) % chunk_size
    q, k, v = (torch.nn.functional.pad(x, (0, 0, 0, pad)) for x in (q, k, v))
    beta, g = (torch.nn.functional.pad(x, (0, pad)) for x in (beta, g))
    Tp = T + pad
    q = q * (k_dim**-0.5)

    v_beta = v * beta.unsqueeze(-1)
    k_beta = k * beta.unsqueeze(-1)
    q, k, v, k_beta, v_beta = (
        x.reshape(x.shape[0], x.shape[1], -1, chunk_size, x.shape[-1]) for x in (q, k, v, k_beta, v_beta)
    )
    g = g.reshape(g.shape[0], g.shape[1], -1, chunk_size)

    eye_mask = torch.triu(torch.ones(chunk_size, chunk_size, dtype=torch.bool, device=q.device), 0)
    g = g.cumsum(dim=-1)
    decay_mask = (g.unsqueeze(-1) - g.unsqueeze(-2)).tril().exp().tril()
    # A is strictly lower triangular, and the inverse (I - A)^-1 is only ever used for the two matmuls
    # below -- which is a triangular solve. One batched `solve_triangular` (unitriangular, since I - A
    # has a unit diagonal by construction) replaces the reference's forward-substitution python loop.
    # This function is the VJP reference and never runs in the forward, so agreement to fp32 rounding
    # is enough; the backward only has to be the gradient of the forward to floating-point accuracy.
    A = -((k_beta @ k.transpose(-1, -2)) * decay_mask).masked_fill(eye_mask, 0)
    eye = torch.eye(chunk_size, dtype=A.dtype, device=A.device)
    rhs = torch.cat([v_beta, k_beta * g.exp().unsqueeze(-1)], dim=-1)
    sol = torch.linalg.solve_triangular(eye - A, rhs, upper=False, unitriangular=True)
    u, k_cumdecay = sol[..., :v_dim], sol[..., v_dim:]
    if initial_state is None:
        state = q.new_zeros(q.shape[0], num_heads, k_dim, v_dim)
    else:
        state = initial_state.transpose(-1, -2).float()  # [N,H,V,K] -> [N,H,K,V]

    # The chunk loop below is sequential (each step carries `state`) but launch-bound rather than
    # compute-bound, so everything that does not depend on `state` is hoisted and computed batched
    # across all chunks, leaving three matmuls inside the loop.
    strict_mask = torch.triu(torch.ones(chunk_size, chunk_size, dtype=torch.bool, device=q.device), 1)
    attn_all = (q @ k.transpose(-1, -2) * decay_mask).masked_fill(strict_mask, 0)  # [.., NC, C, C]
    qg_all = q * g.exp().unsqueeze(-1)  # [.., NC, C, K]
    g_last = g[..., -1:]  # [.., NC, 1]
    kg_all = (k * (g_last - g).exp().unsqueeze(-1)).transpose(-1, -2)  # [.., NC, K, C]
    decay_last = g_last.unsqueeze(-1).exp()  # [.., NC, 1, 1]

    outs = []
    for i in range(Tp // chunk_size):
        v_new = u[:, :, i] - k_cumdecay[:, :, i] @ state
        outs.append(qg_all[:, :, i] @ state + attn_all[:, :, i] @ v_new)
        state = state * decay_last[:, :, i] + kg_all[:, :, i] @ v_new

    o = torch.stack(outs, dim=2).reshape(q.shape[0], num_heads, Tp, v_dim)[:, :, :T]
    return o.transpose(1, 2)  # [B, T, H, V]


def _torch_chunk_gdr(q, k, v, g, beta, initial_state, cu_seqlens, chunk_size):
    if cu_seqlens is None:
        return _torch_chunk_gdr_one(q, k, v, g, beta, initial_state, chunk_size)
    from .packed_meta_cache import cu_list

    bounds = cu_list(cu_seqlens)  # memoized host read; the backward pays it once, not once/layer
    outs = []
    for n, (s, e) in enumerate(zip(bounds[:-1], bounds[1:])):
        s0 = None if initial_state is None else initial_state[n : n + 1]
        outs.append(_torch_chunk_gdr_one(q[:, s:e], k[:, s:e], v[:, s:e], g[:, s:e], beta[:, s:e], s0, chunk_size))
    return torch.cat(outs, dim=1)
