# Copyright (c) 2026 ByteDance Ltd. and/or its affiliates
# SPDX-License-Identifier: MIT
"""QSA saved-context VJP with fused SM100 RoPE + RMSNorm + output-gate VJPs."""

from __future__ import annotations

import torch

from invariant_kernel.kernels.common.rms_norm import sm100_rms_norm_backward
from invariant_kernel.kernels.common.rope_backward import launch_partial_neox_rope_vjp
from invariant_kernel.kernels.qwen38.qsa.backward import qsa_backward as cute_vjp
from invariant_kernel.kernels.qwen38.qsa.bwd_ops import (
    _qsa_prepare_routes_and_counts_kernel,
    _qwen38_qsa_copy_q_grad_into_qgate_kernel,
    qsa_prepare_routes_and_counts as _qsa_prepare_routes_and_counts,
    qwen38_qsa_copy_q_grad_into_qgate,
    qwen38_qsa_fused_gate_vjp,
    qwen38_qsa_gate_vjp as _qwen38_qsa_gate_vjp,
)
from invariant_kernel.kernels.qwen38.qsa.contiguous import qwen38_qsa_contiguous_qk_gate
from invariant_kernel.kernels.qwen38.qsa.cute_fwd import qwen38_qsa_apply_sigmoid_gate
from .qsa_checkpoint import saved_qsa_core as attention_with_lse


def qwen38_qsa_norm_rope_vjp(
    qgate: torch.Tensor,
    raw_k: torch.Tensor,
    dq: torch.Tensor,
    dk: torch.Tensor,
    cos: torch.Tensor,
    sin: torch.Tensor,
    qw: torch.Tensor,
    kw: torch.Tensor,
    eps: float,
    *,
    dqgate_out: torch.Tensor | None = None,
    need_qgate: bool = True,
    need_k: bool = True,
    need_qw: bool = True,
    need_kw: bool = True,
) -> tuple[torch.Tensor | None, torch.Tensor | None, torch.Tensor | None, torch.Tensor | None]:
    """Compute exact fused SM100 RoPE + zero-centered RMSNorm VJPs for QSA Q/K."""
    tokens = qgate.shape[0] * qgate.shape[1]
    want_q_rope = bool(need_qgate or need_qw)
    want_k_rope = bool(need_k or need_kw)
    if not (want_q_rope or want_k_rope):
        return None, None, None, None

    q_heads = int(qgate.shape[-1]) // 512
    k_heads = int(raw_k.shape[-1]) // 256

    dq_flat = dq.reshape(tokens, q_heads, 256).contiguous()
    dk_flat = dk.reshape(tokens, k_heads, 256).contiguous()
    cos_flat = cos.reshape(tokens, 64).contiguous()
    sin_flat = sin.reshape(tokens, 64).contiguous()

    dz_q, dz_k = launch_partial_neox_rope_vjp(
        dq_flat,
        dk_flat,
        cos_flat,
        sin_flat,
        q_heads=q_heads,
        k_heads=k_heads,
        head_dim=256,
        rotary_dim=64,
        need_q=want_q_rope,
        need_k=want_k_rope,
        repeat_half_freq=True,
        heads_per_block=4,
    )

    drq, dwq = (None, None)
    if want_q_rope:
        rq_view = qgate.reshape(tokens, q_heads, 512)[:, :, :256]
        drq, dwq = sm100_rms_norm_backward(
            rq_view,
            dz_q,
            qw,
            eps,
            needs_input_grad=need_qgate,
            needs_weight_grad=need_qw,
            zero_centered=True,
        )
        if need_qgate and dqgate_out is not None and drq is not None:
            qwen38_qsa_copy_q_grad_into_qgate(drq, dqgate_out, tokens)

    drk, dwk = (None, None)
    if want_k_rope:
        rk_view = raw_k.reshape(tokens, k_heads, 256)
        drk, dwk = sm100_rms_norm_backward(
            rk_view,
            dz_k,
            kw,
            eps,
            needs_input_grad=need_k,
            needs_weight_grad=need_kw,
            zero_centered=True,
        )

    return dqgate_out if (need_qgate and dqgate_out is not None) else drq, drk, dwq, dwk


class SavedQsaBody(torch.autograd.Function):
    @staticmethod
    def forward(
        ctx,
        qgate,
        raw_k,
        value,
        cos,
        sin,
        qw,
        kw,
        routes,
        counts,
        starts,
        lengths,
        requests,
        eps,
    ):
        b, s = qgate.shape[:2]
        tokens = b * s
        q_gate_width = int(qgate.shape[-1])
        q_heads = q_gate_width // 512
        q_width = q_heads * 256
        kv_width = int(raw_k.shape[-1])
        k_heads = kv_width // 256
        q, k, gate = qwen38_qsa_contiguous_qk_gate(
            qgate.reshape(tokens, q_gate_width),
            raw_k.reshape(tokens, kv_width),
            cos.reshape(tokens, 64),
            sin.reshape(tokens, 64),
            qw,
            kw,
            eps=eps,
        )
        out, lse = attention_with_lse(
            q,
            k,
            value.reshape(tokens, k_heads, 256),
            routes.reshape(tokens, -1),
            starts,
            lengths,
            requests,
            s,
        )
        # For packed [1, T_packed] batches, routes are sequence-local logical
        # positions [0, L_req). Translate valid entries to physical offsets in
        # [0, T_packed) and/or compute per-row valid counts in one fused pass so
        # the single-launch SM100 CuTe backward never bleeds across subsequences.
        need_translate = bool(b == 1 and starts.numel() > 1 and tokens > 0)
        need_counts = counts is None
        if need_translate or need_counts:
            bwd_routes, computed_counts = _qsa_prepare_routes_and_counts(
                routes,
                starts,
                requests,
                translate=need_translate,
                compute_counts=need_counts,
            )
            if need_counts:
                counts = computed_counts
        else:
            bwd_routes = routes
        # Do not materialize or save sigmoid (recomputed in-register inside gate kernels, saving 12 KiB/tok = 3 GiB @ 256K)
        ctx.save_for_backward(
            qgate,
            raw_k,
            value,
            cos,
            sin,
            qw,
            kw,
            bwd_routes,
            counts,
            q.reshape(b, s, q_heads, 256),
            k.reshape(b, s, k_heads, 256),
            out.reshape(b, s, q_heads, 256),
            lse.reshape(b, s, q_heads),
        )
        ctx.eps = float(eps)
        ctx.q_heads = q_heads
        ctx.k_heads = k_heads
        ctx.q_gate_width = q_gate_width
        if out.is_cuda:
            return qwen38_qsa_apply_sigmoid_gate(
                out.reshape(b, s, q_width), gate.reshape(b, s, q_width)
            )
        return out.reshape(b, s, q_width) * torch.sigmoid(gate.reshape(b, s, q_width))

    @staticmethod
    @torch.autograd.function.once_differentiable
    def backward(ctx, grad):
        qgate, raw_k, value, cos, sin, qw, kw, routes, counts, q, k, out, lse = ctx.saved_tensors
        b, s = qgate.shape[:2]
        tokens = b * s
        need_qgate, need_k, need_v, _, _, need_qw, need_kw = ctx.needs_input_grad[:7]

        grad_c = grad.contiguous()
        qgate_c = qgate.reshape(tokens, ctx.q_gate_width)
        do = torch.empty((b, s, ctx.q_heads, 256), device=qgate.device, dtype=torch.bfloat16)
        dqgate = torch.empty_like(qgate) if need_qgate else None

        qwen38_qsa_fused_gate_vjp(
            grad_c,
            out,
            qgate_c,
            do,
            dqgate,
            tokens=tokens,
            need_qgate=need_qgate,
        )

        dq, dk, dv = cute_vjp(q, k, value.reshape(b, s, ctx.k_heads, 256), out, do, lse, routes, counts)
        del do

        dqgate_res, drk, dwq, dwk = qwen38_qsa_norm_rope_vjp(
            qgate,
            raw_k,
            dq,
            dk,
            cos,
            sin,
            qw,
            kw,
            ctx.eps,
            dqgate_out=dqgate,
            need_qgate=need_qgate,
            need_k=need_k,
            need_qw=need_qw,
            need_kw=need_kw,
        )

        result = (
            dqgate_res.reshape_as(qgate) if need_qgate else None,
            drk.reshape_as(raw_k) if (need_k and drk is not None) else None,
            dv.reshape_as(value) if need_v else None,
            None,
            None,
            dwq if need_qw else None,
            dwk if need_kw else None,
        )
        return (*result, None, None, None, None, None, None)
