# Copyright (c) 2026 ByteDance Ltd. and/or its affiliates
# SPDX-License-Identifier: MIT

"""Tier-2 SM100 0-ULP model-specialized primitives for Qwen3.8 / Qwen4 (QSA, Virtual TP-Tree O-Proj, GR)."""

from __future__ import annotations

from collections.abc import Sequence
from typing import Any

import torch

from invariant_kernel.kernels.qwen38.gr.fused_ops import (
    gr_grouped_rms_norm_bwd_add_res_sm100,
    gr_inject_combine_bwd_sm100,
    gr_inject_combine_fwd,
    gr_inject_combine_norm_fwd,
)
from invariant_kernel.kernels.qwen38.gr.fused_up_gate import (
    gr_up_gate_forward,
    gr_up_gate_forward_with_logits,
)
from invariant_kernel.kernels.qwen38.gr.gate_pdl import gr_gate_pdl_backward
from invariant_kernel.kernels.qwen38.linear_fp8 import qwen38_fp8_fsdp_o_projection_autograd
from invariant_kernel.kernels.qwen38.o_projection_cute import qwen38_o_projection_cute_forward
from invariant_kernel.kernels.qwen38.qsa.backward import qsa_backward
from invariant_kernel.kernels.qwen38.qsa.bwd_ops import (
    qsa_prepare_routes_and_counts,
    qwen38_qsa_gate_vjp,
)
from invariant_kernel.kernels.qwen38.qsa.contiguous import (
    qwen38_qsa_contiguous_pre_indexer,
    qwen38_qsa_contiguous_qk_gate,
    qwen38_qsa_fixed_sparse_contiguous_attention,
    qwen38_qsa_select_contiguous_tokens,
)
from invariant_kernel.kernels.qwen38.qsa.qsa import (
    QWEN38_QSA_OUTPUT_WIDTH,
    qwen38_qsa_fixed_sparse_paged_attention,
)
from invariant_kernel.ops._validation import _require_sm100_cuda


def qsa_indexer(
    projected_q: torch.Tensor,
    raw_k: torch.Tensor,
    cos: torch.Tensor,
    sin: torch.Tensor,
    q_norm_weight: torch.Tensor,
    k_norm_weight: torch.Tensor,
    *,
    eps: float = 1e-6,
    cu_seqlens: torch.Tensor | None = None,
    packed_seq_lens: Sequence[int] | None = None,
    max_seq_len: int | None = None,
    return_global_indices: bool = False,
) -> torch.Tensor:
    """SM100 fused QSA pre-indexer + block-score + deterministic top-k + ordered token expansion.

    Runs the pinned vLLM 0.32 QSA pre-indexer (zero-centered Q/K RMSNorm + partial NeoX RoPE-64 +
    4-token mean key pooling) followed by unscaled FP32 ReLU block scoring, deterministic cutoff
    tie resolution, and ascending block-to-token expansion (`2048` block tokens + `3` causal self
    tail tokens, `-1` padded to width `2051`). Executes under ``torch.no_grad()`` because discrete
    ``int32`` routing indices have no derivative (`0-ULP` bitwise identical to vLLM rollout).

    Args:
        projected_q: Unnormalized index query projection ``[B, S, 512]`` in ``torch.bfloat16``
            (`4` index heads × `128` head dim) on SM100 CUDA.
        raw_k: Unnormalized index key projection ``[B, S, 128]`` in ``torch.bfloat16``.
        cos: Rotary cosine table ``[B, S, 64]`` in ``torch.bfloat16`` or ``torch.float32``.
        sin: Rotary sine table ``[B, S, 64]`` in ``torch.bfloat16`` or ``torch.float32``.
        q_norm_weight: Zero-centered Q RMSNorm weight ``[128]`` in ``torch.bfloat16`` or ``float32``.
        k_norm_weight: Zero-centered K RMSNorm weight ``[128]`` in ``torch.bfloat16`` or ``float32``.
        eps: RMSNorm epsilon (default ``1e-6``).
        cu_seqlens: Optional 1D cumulative segment lengths ``[num_seqs + 1]`` in ``int32`` or
            ``int64`` covering ``0..B*S`` for packed variable-length batches.
        packed_seq_lens: Optional host sequence of positive segment lengths summing to ``B*S``.
            When provided, validates segment bounds on host with zero device-to-host sync and
            derives both canonical ``cu_seqlens`` and ``max_seq_len`` from one SSOT.
        max_seq_len: Optional host upper bound on segment length (``>= max(diff(cu_seqlens))``).
            Validated against actual segment lengths before allocation.
        return_global_indices: When ``True`` and packed, offsets all ``>= 0`` selected token
            indices by each segment's within-batch start (``row_starts % S``), leaving ``-1``
            padding untouched.

    Returns:
        Contiguous selected token indices ``[B, S, 2051]`` in ``torch.int32`` (`-1` padded).
    """
    _require_sm100_cuda(projected_q, "qwen38.qsa_indexer")
    if projected_q.ndim != 3 or int(projected_q.shape[2]) != 512 or projected_q.dtype is not torch.bfloat16:
        raise ValueError(
            f"qwen38.qsa_indexer expects bfloat16 projected_q [B, S, 512], "
            f"got shape={tuple(projected_q.shape)} dtype={projected_q.dtype}"
        )
    batch, seq = int(projected_q.shape[0]), int(projected_q.shape[1])
    device = projected_q.device
    if (
        not isinstance(raw_k, torch.Tensor)
        or raw_k.device != device
        or raw_k.dtype is not torch.bfloat16
        or tuple(raw_k.shape) != (batch, seq, 128)
    ):
        raise ValueError(
            f"qwen38.qsa_indexer expects bfloat16 raw_k ({batch}, {seq}, 128) on {device}, "
            f"got shape={getattr(raw_k, 'shape', type(raw_k))} dtype={getattr(raw_k, 'dtype', None)}"
        )
    for name, table in (("cos", cos), ("sin", sin)):
        if (
            not isinstance(table, torch.Tensor)
            or table.device != device
            or table.dtype not in (torch.bfloat16, torch.float32)
            or tuple(table.shape) != (batch, seq, 64)
        ):
            raise ValueError(
                f"qwen38.qsa_indexer expects bfloat16/float32 {name} ({batch}, {seq}, 64) on {device}, "
                f"got shape={getattr(table, 'shape', type(table))} dtype={getattr(table, 'dtype', None)}"
            )
    for name, weight in (("q_norm_weight", q_norm_weight), ("k_norm_weight", k_norm_weight)):
        if (
            not isinstance(weight, torch.Tensor)
            or weight.device != device
            or weight.dtype not in (torch.bfloat16, torch.float32)
            or tuple(weight.shape) != (128,)
        ):
            raise ValueError(
                f"qwen38.qsa_indexer expects bfloat16/float32 {name} (128,) on {device}, "
                f"got shape={getattr(weight, 'shape', type(weight))} dtype={getattr(weight, 'dtype', None)}"
            )
    if cu_seqlens is not None and (
        not isinstance(cu_seqlens, torch.Tensor)
        or cu_seqlens.device != device
        or cu_seqlens.ndim != 1
        or cu_seqlens.dtype not in (torch.int32, torch.int64)
        or int(cu_seqlens.numel()) < 2
    ):
        raise ValueError(
            f"qwen38.qsa_indexer expects 1D int32/int64 cu_seqlens with length >= 2 on {device}, "
            f"got shape={getattr(cu_seqlens, 'shape', type(cu_seqlens))} "
            f"dtype={getattr(cu_seqlens, 'dtype', None)}"
        )
    if max_seq_len is not None and (
        isinstance(max_seq_len, bool) or not isinstance(max_seq_len, int) or max_seq_len < 0
    ):
        raise ValueError(
            f"qwen38.qsa_indexer expects non-negative int max_seq_len, got {max_seq_len!r}"
        )

    rows = batch * seq
    canonical_boundaries: list[int] | None = None
    trusted_max_seq: int | None = None
    if packed_seq_lens is not None:
        if len(packed_seq_lens) == 0:
            raise ValueError("qwen38.qsa_indexer requires non-empty packed_seq_lens")
        boundaries = [0]
        total = 0
        seg_max = 0
        for length in packed_seq_lens:
            if isinstance(length, bool) or not isinstance(length, int) or length <= 0:
                raise ValueError(
                    f"qwen38.qsa_indexer requires positive int packed_seq_lens, got {length!r}"
                )
            seg_start = total
            seg_end = total + length
            if batch > 1 and seq > 0 and ((seg_end - 1) // seq != seg_start // seq):
                raise ValueError(
                    "qwen38.qsa_indexer packed segments may not cross the batch dimension"
                )
            total = seg_end
            if length > seg_max:
                seg_max = length
            boundaries.append(total)
        if total != rows:
            raise ValueError(
                f"qwen38.qsa_indexer packed_seq_lens must sum to B*S ({rows}), got {total}"
            )
        if cu_seqlens is not None and cu_seqlens.shape != (len(boundaries),):
            raise ValueError(
                f"qwen38.qsa_indexer packed_seq_lens count ({len(packed_seq_lens)}) "
                f"disagrees with cu_seqlens shape={tuple(cu_seqlens.shape)}"
            )
        if max_seq_len is not None and max_seq_len < seg_max:
            raise ValueError(
                f"qwen38.qsa_indexer max_seq_len ({max_seq_len}) is smaller than "
                f"max(packed_seq_lens) ({seg_max})"
            )
        canonical_boundaries = boundaries
        trusted_max_seq = seg_max if max_seq_len is None else max_seq_len
    elif cu_seqlens is None and max_seq_len is not None and max_seq_len < seq:
        raise ValueError(
            f"qwen38.qsa_indexer max_seq_len ({max_seq_len}) must be >= seq ({seq}) for unpacked inputs"
        )

    if rows == 0:
        return torch.empty((batch, seq, QWEN38_QSA_OUTPUT_WIDTH), dtype=torch.int32, device=device)

    with torch.no_grad():
        pq = projected_q.detach()
        rk = raw_k.detach()
        cos_bf16 = cos.detach() if cos.dtype is torch.bfloat16 else cos.detach().to(torch.bfloat16)
        sin_bf16 = sin.detach() if sin.dtype is torch.bfloat16 else sin.detach().to(torch.bfloat16)
        q_w = (
            q_norm_weight.detach()
            if q_norm_weight.dtype is torch.bfloat16
            else q_norm_weight.detach().to(torch.bfloat16)
        ).contiguous()
        k_w = (
            k_norm_weight.detach()
            if k_norm_weight.dtype is torch.bfloat16
            else k_norm_weight.detach().to(torch.bfloat16)
        ).contiguous()

        physical_rows = torch.arange(rows, dtype=torch.int64, device=device)
        if cu_seqlens is None and canonical_boundaries is None:
            sequence_lengths = torch.full((batch,), seq, dtype=torch.int32, device=device)
            index_q, compressed_k = qwen38_qsa_contiguous_pre_indexer(
                pq,
                rk,
                cos_bf16,
                sin_bf16,
                q_w,
                k_w,
                sequence_lengths,
                eps=float(eps),
                cu_seqlens=None,
                max_seq_len=seq if max_seq_len is None else max_seq_len,
            )
            token_to_req = torch.div(physical_rows, seq, rounding_mode="floor").to(torch.int32)
            query_positions = physical_rows.remainder(seq)
            selected = qwen38_qsa_select_contiguous_tokens(
                index_q,
                compressed_k,
                token_to_req,
                query_positions,
                sequence_lengths,
            )
        else:
            if canonical_boundaries is not None:
                cu_i32 = torch.tensor(canonical_boundaries, dtype=torch.int32, device=device)
                cu_i64 = cu_i32.to(dtype=torch.int64)
                eff_max_seq: int | None = trusted_max_seq
            else:
                assert cu_seqlens is not None
                cu_i32 = cu_seqlens.detach().to(dtype=torch.int32).contiguous()
                cu_i64 = cu_seqlens.detach().to(dtype=torch.int64).contiguous()
                eff_max_seq = max_seq_len
            num_seqs = int(cu_i32.numel()) - 1
            sequence_lengths = (cu_i32[1:] - cu_i32[:-1]).contiguous()
            if canonical_boundaries is None:
                cu_vals = cu_i64.tolist()
                if cu_vals[0] != 0 or cu_vals[-1] != rows:
                    raise ValueError(
                        f"qwen38.qsa_indexer cu_seqlens must start at 0 and end at B*S ({rows}), "
                        f"got start={cu_vals[0]}, end={cu_vals[-1]}"
                    )
                actual_max_seq = 0
                for seg_start, seg_end in zip(cu_vals[:-1], cu_vals[1:], strict=True):
                    seg_len = seg_end - seg_start
                    if seg_len <= 0:
                        raise ValueError(
                            f"qwen38.qsa_indexer cu_seqlens must be strictly increasing, "
                            f"got segment [{seg_start}, {seg_end})"
                        )
                    if batch > 1 and ((seg_end - 1) // seq != seg_start // seq):
                        raise ValueError(
                            "qwen38.qsa_indexer cu_seqlens segments may not cross the batch dimension"
                        )
                    if seg_len > actual_max_seq:
                        actual_max_seq = seg_len
                if eff_max_seq is not None and eff_max_seq < actual_max_seq:
                    raise ValueError(
                        f"qwen38.qsa_indexer max_seq_len ({eff_max_seq}) is smaller than "
                        f"max segment length ({actual_max_seq}) in cu_seqlens"
                    )
                if eff_max_seq is None:
                    eff_max_seq = actual_max_seq
            index_q, compressed_k = qwen38_qsa_contiguous_pre_indexer(
                pq.reshape(1, rows, 512),
                rk.reshape(1, rows, 128),
                cos_bf16.reshape(1, rows, 64),
                sin_bf16.reshape(1, rows, 64),
                q_w,
                k_w,
                sequence_lengths,
                eps=float(eps),
                cu_seqlens=cu_i32,
                max_seq_len=eff_max_seq,
            )
            req_i64 = torch.clamp(
                torch.searchsorted(cu_i64[1:], physical_rows, right=True),
                0,
                num_seqs - 1,
            )
            token_to_req = req_i64.to(torch.int32)
            row_starts = cu_i64[req_i64]
            query_positions = physical_rows - row_starts
            selected = qwen38_qsa_select_contiguous_tokens(
                index_q,
                compressed_k,
                token_to_req,
                query_positions,
                sequence_lengths,
            )
            if return_global_indices:
                within_batch_starts = row_starts.remainder(seq).to(torch.int32).unsqueeze(-1)
                selected = torch.where(selected >= 0, selected + within_batch_starts, selected)

        return selected.reshape(batch, seq, QWEN38_QSA_OUTPUT_WIDTH).contiguous()


def qsa_qk_norm_rope_gate(
    q_gate: torch.Tensor,
    k: torch.Tensor,
    cos: torch.Tensor,
    sin: torch.Tensor,
    q_norm_weight: torch.Tensor,
    k_norm_weight: torch.Tensor,
    *,
    eps: float = 1e-6,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """SM100 CuTe fused QSA zero-centered Q/K RMSNorm + partial RoPE-64 + gate split.

    Forward-only inference/preprocessing primitive matching vLLM 0.32 QSA bit-for-bit.
    Head pairs supported: ``(24, 2), (16, 2), (8, 1), (6, 1)`` with ``head_dim=256``.

    Args:
        q_gate: Interleaved ``[q; gate]`` projection ``[T, H_q * 512]`` in ``torch.bfloat16``.
        k: Raw key projection ``[T, H_kv * 256]`` in ``torch.bfloat16``.
        cos: Rotary cosine table ``[T, 64]`` in ``torch.bfloat16`` or ``torch.float32``.
        sin: Rotary sine table ``[T, 64]`` in ``torch.bfloat16`` or ``torch.float32``.
        q_norm_weight: Zero-centered Q RMSNorm weight ``[256]`` BF16/FP32.
        k_norm_weight: Zero-centered K RMSNorm weight ``[256]`` BF16/FP32.
        eps: RMSNorm epsilon (default ``1e-6``).

    Returns:
        Tuple ``(q_out [T, H_q, 256], k_out [T, H_kv, 256], gate_out [T, H_q * 256])`` BF16.
    """
    _require_sm100_cuda(q_gate, "qwen38.qsa_qk_norm_rope_gate")
    if torch.is_grad_enabled() and any(
        isinstance(t, torch.Tensor) and t.requires_grad
        for t in (q_gate, k, q_norm_weight, k_norm_weight)
    ):
        raise RuntimeError("qwen38.qsa_qk_norm_rope_gate is a forward-only preprocessing primitive")
    return qwen38_qsa_contiguous_qk_gate(
        q_gate,
        k,
        cos,
        sin,
        q_norm_weight,
        k_norm_weight,
        eps=float(eps),
    )


class _QsaSparseAttentionContigFn(torch.autograd.Function):
    @staticmethod
    def forward(
        ctx: Any,
        q: torch.Tensor,
        k: torch.Tensor,
        v: torch.Tensor,
        logical_indices: torch.Tensor,
        sequence_starts: torch.Tensor,
        sequence_lengths: torch.Tensor,
        token_to_req: torch.Tensor,
        gate: torch.Tensor | None,
        counts: torch.Tensor | None,
        scale: float,
        return_lse: bool,
    ) -> torch.Tensor | tuple[torch.Tensor, torch.Tensor]:
        ctx.set_materialize_grads(False)
        rows, h_q, d_dim = int(q.shape[0]), int(q.shape[1]), int(q.shape[2])
        h_kv = int(k.shape[1])
        gate_3d = None if gate is None else gate.detach().reshape(rows, h_q, d_dim).contiguous()
        res = qwen38_qsa_fixed_sparse_contiguous_attention(
            q.detach().contiguous(),
            k.detach().contiguous(),
            v.detach().contiguous(),
            logical_indices.contiguous(),
            sequence_starts.contiguous(),
            sequence_lengths.contiguous(),
            token_to_req.contiguous(),
            gate=gate_3d,
            scale=float(scale),
            return_aux=True,
        )
        assert isinstance(res, tuple) and len(res) == 3
        final_out, ungated_out, lse = res
        k_width = int(logical_indices.shape[1])
        kv_rows = int(k.shape[0])
        if rows > 0:
            routes_3d = logical_indices.reshape(1, rows, k_width).contiguous()
            # Always translate (even single nonzero-base requests), enforce logical < seq_len
            # and physical < kv_rows bounds matching forward, and compact valid routes to prefix.
            bwd_routes, computed_counts = qsa_prepare_routes_and_counts(
                routes_3d,
                sequence_starts.contiguous(),
                token_to_req.contiguous(),
                translate=True,
                compute_counts=True,
                compact=True,
                sequence_lengths=sequence_lengths.contiguous(),
                kv_rows=kv_rows,
            )
            eff_counts = computed_counts
        else:
            bwd_routes = logical_indices.reshape(1, 0, k_width).contiguous()
            eff_counts = torch.empty((1, 0), dtype=torch.int32, device=q.device)
        assert eff_counts is not None

        empty_bf16 = torch.empty(0, dtype=torch.bfloat16, device=q.device)
        ctx.save_for_backward(
            q.detach().reshape(1, rows, h_q, d_dim).contiguous(),
            k.detach().reshape(1, rows, h_kv, d_dim).contiguous(),
            v.detach().reshape(1, rows, h_kv, d_dim).contiguous(),
            ungated_out.detach().reshape(1, rows, h_q, d_dim).contiguous(),
            lse.detach().reshape(1, rows, h_q).contiguous(),
            bwd_routes,
            eff_counts,
            gate_3d if gate_3d is not None else empty_bf16,
        )
        ctx.has_gate = gate is not None
        ctx.gate_shape = gate.shape if gate is not None else None
        ctx.scale = float(scale)
        out_3d = final_out.reshape(rows, h_q, d_dim)
        if return_lse:
            lse_out = lse.reshape(rows, h_q)
            ctx.mark_non_differentiable(lse_out)
            return out_3d, lse_out
        return out_3d

    @staticmethod
    def backward(
        ctx: Any,
        *grad_outputs: torch.Tensor | None,
    ) -> tuple[torch.Tensor | None, ...]:
        grad_out = grad_outputs[0]
        need_q = bool(ctx.needs_input_grad[0])
        need_k = bool(ctx.needs_input_grad[1])
        need_v = bool(ctx.needs_input_grad[2])
        need_g = bool(ctx.has_gate and ctx.needs_input_grad[7])
        if grad_out is None or not (need_q or need_k or need_v or need_g):
            return (None,) * 11

        q_4d, k_4d, v_4d, ungated_4d, lse_3d, bwd_routes, eff_counts, gate_saved = ctx.saved_tensors
        rows, h_q, d_dim = int(q_4d.shape[1]), int(q_4d.shape[2]), int(q_4d.shape[3])
        if rows == 0:
            return (
                torch.zeros_like(q_4d.squeeze(0)) if need_q else None,
                torch.zeros_like(k_4d.squeeze(0)) if need_k else None,
                torch.zeros_like(v_4d.squeeze(0)) if need_v else None,
                None,
                None,
                None,
                None,
                torch.zeros(ctx.gate_shape, dtype=gate_saved.dtype, device=gate_saved.device)
                if (need_g and ctx.gate_shape is not None)
                else None,
                None,
                None,
                None,
            )
        grad_c = grad_out.to(torch.bfloat16).contiguous()

        dgate_out: torch.Tensor | None = None
        if ctx.has_gate:
            d_ungated_3d, d_gate_3d = qwen38_qsa_gate_vjp(
                grad_c.reshape(rows, h_q, d_dim),
                ungated_4d.reshape(rows, h_q, d_dim),
                gate_saved,
            )
            dout_4d = d_ungated_3d.reshape(1, rows, h_q, d_dim).contiguous()
            if need_g and ctx.gate_shape is not None:
                dgate_out = d_gate_3d.reshape(ctx.gate_shape)
        else:
            dout_4d = grad_c.reshape(1, rows, h_q, d_dim)

        dq_out = dk_out = dv_out = None
        if need_q or need_k or need_v:
            dq_4d, dk_4d, dv_4d = qsa_backward(
                q_4d,
                k_4d,
                v_4d,
                ungated_4d,
                dout_4d,
                lse_3d,
                bwd_routes,
                eff_counts,
                scale=ctx.scale,
            )
            if need_q:
                dq_out = dq_4d.squeeze(0)
            if need_k:
                dk_out = dk_4d.squeeze(0)
            if need_v:
                dv_out = dv_4d.squeeze(0)

        return dq_out, dk_out, dv_out, None, None, None, None, dgate_out, None, None, None


def qsa_sparse_attention_contiguous(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    logical_indices: torch.Tensor,
    sequence_starts: torch.Tensor | None = None,
    sequence_lengths: torch.Tensor | None = None,
    token_to_req: torch.Tensor | None = None,
    *,
    gate: torch.Tensor | None = None,
    counts: torch.Tensor | None = None,
    sm_scale: float = 1.0 / 16.0,
    return_lse: bool = False,
) -> torch.Tensor | tuple[torch.Tensor, torch.Tensor]:
    """Autograd-enabled SM100 Qwen3.8 / Qwen4 QSA block-sparse contiguous attention (`D=256`).

    Executes the `BLOCK_N=64`, 8-split sequential-merge QSA sparse attention over ``2051``
    selected logical token slots (`2048` block-expanded top-k + `3` causal self tokens) with
    optional fused sigmoid output gating (`0-ULP` bitwise identical to
    :func:`qsa_sparse_attention_paged`). Head configs: ``24Q/2KV, 16Q/2KV, 8Q/1KV, 6Q/1KV``.

    Args:
        q: Query tensor ``[T, H_q, 256]`` in ``torch.bfloat16`` on SM100 CUDA.
        k: Key tensor ``[T_kv, H_kv, 256]`` in ``torch.bfloat16`` (`T_kv == T` required for backward).
        v: Value tensor ``[T_kv, H_kv, 256]`` in ``torch.bfloat16``.
        logical_indices: Selected request-local KV positions ``[T, 2051]`` in ``torch.int32`` (``-1`` pad).
        sequence_starts: Optional request start offsets ``[N]`` in ``torch.int64`` (defaults to single req).
        sequence_lengths: Optional request KV lengths ``[N]`` in ``torch.int32``.
        token_to_req: Optional token->request mapping ``[T]`` in ``torch.int32``.
        gate: Optional pre-sigmoid output gate ``[T, H_q, 256]`` or ``[T, H_q * 256]`` BF16.
        counts: Optional precomputed valid index counts ``[T]`` in ``torch.int32`` for backward.
        sm_scale: Softmax scale factor (default ``1/16``).
        return_lse: When ``True``, returns ``(out, lse)`` with natural-log ``lse [T, H_q]`` FP32
            (non-differentiable diagnostic/merge metadata with ``lse.requires_grad == False``).

    Returns:
        ``out [T, H_q, 256]`` BF16, or ``(out, lse)`` when ``return_lse=True``. Autograd is
        supported for ``(q, k, v, gate)`` through ``out`` when ``T == T_kv`` (``lse`` is
        non-differentiable).
    """
    _require_sm100_cuda(q, "qwen38.qsa_sparse_attention_contiguous")
    if q.ndim != 3 or int(q.shape[2]) != 256 or q.dtype is not torch.bfloat16:
        raise ValueError(
            f"Expected bfloat16 q [T, H_q, 256], got shape={tuple(q.shape)} dtype={q.dtype}"
        )
    if (
        not isinstance(k, torch.Tensor)
        or not isinstance(v, torch.Tensor)
        or k.ndim != 3
        or v.shape != k.shape
        or int(k.shape[2]) != 256
        or k.dtype is not torch.bfloat16
        or v.dtype is not torch.bfloat16
        or k.device != q.device
        or v.device != q.device
    ):
        raise ValueError("Expected bfloat16 k/v [T_kv, H_kv, 256] on q.device")
    rows, h_q, d_dim = int(q.shape[0]), int(q.shape[1]), int(q.shape[2])
    kv_rows = int(k.shape[0])
    if (
        not isinstance(logical_indices, torch.Tensor)
        or logical_indices.device != q.device
        or logical_indices.ndim != 2
        or int(logical_indices.shape[0]) != rows
    ):
        raise ValueError(
            f"logical_indices must be 2D [{rows}, num_selected] on q.device, "
            f"got {getattr(logical_indices, 'shape', type(logical_indices))}"
        )
    if gate is not None and (
        not isinstance(gate, torch.Tensor)
        or gate.device != q.device
        or gate.dtype is not torch.bfloat16
        or tuple(gate.shape) not in ((rows, h_q, d_dim), (rows, h_q * d_dim))
    ):
        raise ValueError(
            f"gate must be bfloat16 [{rows}, {h_q}, 256] or [{rows}, {h_q * d_dim}] on q.device"
        )
    if sequence_starts is None:
        sequence_starts = torch.zeros((1,), dtype=torch.int64, device=q.device)
    elif (
        not isinstance(sequence_starts, torch.Tensor)
        or sequence_starts.device != q.device
        or sequence_starts.ndim != 1
    ):
        raise ValueError("sequence_starts must be a 1D tensor on q.device")
    if sequence_lengths is None:
        sequence_lengths = torch.tensor([kv_rows], dtype=torch.int32, device=q.device)
    elif (
        not isinstance(sequence_lengths, torch.Tensor)
        or sequence_lengths.device != q.device
        or sequence_lengths.ndim != 1
    ):
        raise ValueError("sequence_lengths must be a 1D tensor on q.device")
    if sequence_lengths.shape != sequence_starts.shape:
        raise ValueError(
            f"sequence_lengths shape {tuple(sequence_lengths.shape)} must match "
            f"sequence_starts shape {tuple(sequence_starts.shape)}"
        )
    if token_to_req is None:
        token_to_req = torch.zeros((rows,), dtype=torch.int32, device=q.device)
    elif (
        not isinstance(token_to_req, torch.Tensor)
        or token_to_req.device != q.device
        or token_to_req.shape != (rows,)
    ):
        raise ValueError(f"token_to_req must be a 1D [{rows}] tensor on q.device")
    if counts is not None and (
        not isinstance(counts, torch.Tensor)
        or counts.device != q.device
        or counts.shape != (rows,)
    ):
        raise ValueError(f"counts must be a 1D [{rows}] tensor on q.device")

    needs_grad = torch.is_grad_enabled() and (
        q.requires_grad
        or k.requires_grad
        or v.requires_grad
        or (gate is not None and gate.requires_grad)
    )
    if needs_grad:
        if rows != kv_rows:
            raise ValueError(
                f"qwen38.qsa_sparse_attention_contiguous backward requires T_q == T_kv, "
                f"got T_q={rows}, T_kv={kv_rows}"
            )
        return _QsaSparseAttentionContigFn.apply(
            q,
            k,
            v,
            logical_indices,
            sequence_starts,
            sequence_lengths,
            token_to_req,
            gate,
            counts,
            float(sm_scale),
            bool(return_lse),
        )

    gate_3d = None if gate is None else gate.reshape(rows, h_q, d_dim).contiguous()
    if return_lse:
        res = qwen38_qsa_fixed_sparse_contiguous_attention(
            q,
            k,
            v,
            logical_indices,
            sequence_starts,
            sequence_lengths,
            token_to_req,
            gate=gate_3d,
            scale=float(sm_scale),
            return_aux=True,
        )
        assert isinstance(res, tuple) and len(res) == 3
        final_out, _, lse = res
        return final_out.reshape(rows, h_q, d_dim), lse.reshape(rows, h_q)

    out = qwen38_qsa_fixed_sparse_contiguous_attention(
        q,
        k,
        v,
        logical_indices,
        sequence_starts,
        sequence_lengths,
        token_to_req,
        gate=gate_3d,
        scale=float(sm_scale),
        return_aux=False,
    )
    assert isinstance(out, torch.Tensor)
    return out.reshape(rows, h_q, d_dim)


def qsa_sparse_attention_paged(
    q: torch.Tensor,
    k_cache: torch.Tensor,
    v_cache: torch.Tensor,
    logical_indices: torch.Tensor,
    block_table: torch.Tensor,
    token_to_req: torch.Tensor,
    *,
    gate: torch.Tensor | None = None,
    sm_scale: float = 1.0 / 16.0,
) -> torch.Tensor:
    """Paged-KV SM100 Qwen3.8 / Qwen4 QSA block-sparse attention (`0-ULP` vs contiguous).

    Forward-only rollout primitive.

    Args:
        q: Query tensor ``[T, H_q, 256]`` in ``torch.bfloat16`` on SM100 CUDA.
        k_cache: Paged key cache ``[num_blocks, block_size, H_kv, 256]`` in ``torch.bfloat16``.
        v_cache: Paged value cache ``[num_blocks, block_size, H_kv, 256]`` in ``torch.bfloat16``.
        logical_indices: Selected request-local KV positions ``[T, 2051]`` in ``torch.int32``.
        block_table: Page table ``[B, max_blocks]`` in ``torch.int32``.
        token_to_req: Token->request indices ``[T]`` in ``torch.int32``.
        gate: Optional pre-sigmoid output gate ``[T, H_q, 256]`` or ``[T, H_q * 256]`` BF16.
        sm_scale: Softmax scale factor (default ``1/16``).

    Returns:
        Output tensor ``[T, H_q, 256]`` in ``torch.bfloat16``.
    """
    _require_sm100_cuda(q, "qwen38.qsa_sparse_attention_paged")
    if torch.is_grad_enabled() and any(
        isinstance(t, torch.Tensor) and t.requires_grad for t in (q, k_cache, v_cache, gate)
    ):
        raise RuntimeError("qwen38.qsa_sparse_attention_paged is a forward-only paged KV primitive")
    if q.ndim != 3 or int(q.shape[2]) != 256 or q.dtype is not torch.bfloat16:
        raise ValueError(
            f"Expected bfloat16 q [T, H_q, 256], got shape={tuple(q.shape)} dtype={q.dtype}"
        )
    rows, h_q, d_dim = int(q.shape[0]), int(q.shape[1]), int(q.shape[2])
    if (
        not isinstance(k_cache, torch.Tensor)
        or not isinstance(v_cache, torch.Tensor)
        or k_cache.device != q.device
        or v_cache.device != q.device
        or k_cache.ndim != 4
        or v_cache.shape != k_cache.shape
        or int(k_cache.shape[3]) != 256
        or k_cache.dtype is not torch.bfloat16
        or v_cache.dtype is not torch.bfloat16
    ):
        raise ValueError(
            "Expected bfloat16 k_cache/v_cache [num_blocks, block_size, H_kv, 256] on q.device"
        )
    if (
        not isinstance(logical_indices, torch.Tensor)
        or logical_indices.device != q.device
        or logical_indices.ndim != 2
        or int(logical_indices.shape[0]) != rows
    ):
        raise ValueError(f"logical_indices must be 2D [{rows}, num_selected] on q.device")
    if (
        not isinstance(block_table, torch.Tensor)
        or block_table.device != q.device
        or block_table.ndim != 2
    ):
        raise ValueError("block_table must be a 2D tensor on q.device")
    if (
        not isinstance(token_to_req, torch.Tensor)
        or token_to_req.device != q.device
        or token_to_req.shape != (rows,)
    ):
        raise ValueError(f"token_to_req must be a 1D [{rows}] tensor on q.device")
    if gate is not None and (
        not isinstance(gate, torch.Tensor)
        or gate.device != q.device
        or gate.dtype is not torch.bfloat16
        or tuple(gate.shape) not in ((rows, h_q, d_dim), (rows, h_q * d_dim))
    ):
        raise ValueError(
            f"gate must be bfloat16 [{rows}, {h_q}, 256] or [{rows}, {h_q * d_dim}] on q.device"
        )
    from invariant_kernel.kernels.qwen38.qsa.cute_fwd import try_qwen38_qsa_cute_paged_forward

    gate_3d = None if gate is None else gate.reshape(rows, h_q, d_dim).contiguous()
    out = torch.empty((rows, h_q, d_dim), dtype=torch.bfloat16, device=q.device)
    if try_qwen38_qsa_cute_paged_forward(
        q,
        k_cache,
        v_cache,
        logical_indices,
        block_table,
        token_to_req,
        out,
        gate=gate_3d,
        scale=float(sm_scale),
    ):
        return out.reshape(rows, h_q, d_dim)
    if float(sm_scale) != 1.0 / 16.0:
        raise ValueError(f"QSA Triton fallback requires sm_scale=1/16, got {sm_scale}")
    res = qwen38_qsa_fixed_sparse_paged_attention(
        q,
        k_cache,
        v_cache,
        logical_indices,
        block_table,
        token_to_req,
        out=out,
        output_gate=gate_3d,
    )
    return res.reshape(rows, h_q, d_dim)


class _VirtualTpTreeOProjFn(torch.autograd.Function):
    @staticmethod
    def forward(
        ctx: Any,
        hidden_states: torch.Tensor,
        weight: torch.Tensor,
        tp_size: int | None,
    ) -> torch.Tensor:
        input_shape = hidden_states.shape
        k_size = int(input_shape[-1])
        m_rows = int(hidden_states.numel() // k_size)
        hidden_size = int(weight.shape[0])
        x_2d = (
            hidden_states
            if (hidden_states.ndim == 2 and hidden_states.is_contiguous())
            else hidden_states.reshape(m_rows, k_size).contiguous()
        )
        w_bf16 = (
            weight
            if (weight.dtype is torch.bfloat16 and weight.is_contiguous())
            else weight.to(torch.bfloat16).contiguous()
        )
        out_2d = torch.empty((m_rows, hidden_size), dtype=torch.bfloat16, device=x_2d.device)
        qwen38_o_projection_cute_forward(x_2d, w_bf16, out_2d, tp_size=tp_size)
        ctx.save_for_backward(x_2d, weight)
        ctx.input_shape = input_shape
        return out_2d if len(input_shape) == 2 else out_2d.view(*input_shape[:-1], hidden_size)

    @staticmethod
    def backward(
        ctx: Any,
        grad_output: torch.Tensor,
    ) -> tuple[torch.Tensor | None, torch.Tensor | None, None]:
        x_2d, weight = ctx.saved_tensors
        grad_2d = grad_output.reshape(-1, int(grad_output.shape[-1]))
        if grad_2d.dtype is not torch.bfloat16 or not grad_2d.is_contiguous():
            grad_2d = grad_2d.to(torch.bfloat16).contiguous()
        dx = dw = None
        if ctx.needs_input_grad[0]:
            w_bf16 = (
                weight
                if (weight.dtype is torch.bfloat16 and weight.is_contiguous())
                else weight.to(torch.bfloat16).contiguous()
            )
            dx = torch.mm(grad_2d, w_bf16).view(ctx.input_shape)
        if ctx.needs_input_grad[1]:
            dw = torch.mm(grad_2d.t(), x_2d).to(torch.bfloat16).to(weight.dtype)
        return dx, dw, None


def virtual_tp_tree_o_projection(
    hidden_states: torch.Tensor,
    weight: torch.Tensor,
    *,
    tp_size: int | None = None,
) -> torch.Tensor:
    """Autograd-enabled SM100 CuTe BF16 Virtual K-Tree O-Projection for FSDP/TP parity.

    Replays the exact ``tp_size``-rank BF16 binary reduction tree inside a single unsharded
    SM100 CuTe kernel so FSDP (`TP=1`) forward outputs match `TP=2/4` vLLM rollout at `0-ULP`.
    Supported checkpoint shapes: ``(2560, 6144)`` (`tp_size in {1, 2, 4}`, default `4`) and
    ``(2048, 4096)`` (`tp_size in {1, 2, 4}`, default `2`).

    Args:
        hidden_states: Attention output ``[..., K]`` in ``torch.bfloat16`` on SM100 CUDA.
        weight: Unsharded O-projection weight ``[H, K]`` in ``torch.bfloat16`` or ``float32``.
        tp_size: Virtual TP reduction leaf count in ``{1, 2, 4}`` (auto-inferred when ``None``).

    Returns:
        Projected tensor ``[..., H]`` in ``torch.bfloat16``. Autograd is supported.
    """
    _require_sm100_cuda(hidden_states, "qwen38.virtual_tp_tree_o_projection")
    if hidden_states.ndim < 2 or hidden_states.dtype is not torch.bfloat16:
        raise ValueError(
            f"Expected >=2D bfloat16 hidden_states, got {tuple(hidden_states.shape)} ({hidden_states.dtype})"
        )
    if not isinstance(weight, torch.Tensor) or weight.ndim != 2:
        raise ValueError(
            f"qwen38.virtual_tp_tree_o_projection expects 2D weight [H, K], "
            f"got {getattr(weight, 'shape', type(weight))}"
        )
    if weight.device != hidden_states.device:
        raise ValueError(
            f"qwen38.virtual_tp_tree_o_projection device mismatch: "
            f"hidden_states={hidden_states.device}, weight={weight.device}"
        )
    if weight.dtype not in (torch.bfloat16, torch.float32):
        raise ValueError(
            f"qwen38.virtual_tp_tree_o_projection requires weight in bfloat16 or float32, "
            f"got {weight.dtype}"
        )
    hidden_size, k_size = int(weight.shape[0]), int(weight.shape[1])
    if (hidden_size, k_size) not in ((2560, 6144), (2048, 4096)):
        raise ValueError(
            f"qwen38.virtual_tp_tree_o_projection supports weight shapes "
            f"(2560, 6144) and (2048, 4096), got {(hidden_size, k_size)}"
        )
    if int(hidden_states.shape[-1]) != k_size:
        raise ValueError(
            f"qwen38.virtual_tp_tree_o_projection K mismatch: "
            f"hidden_states={tuple(hidden_states.shape)} vs weight={tuple(weight.shape)}"
        )
    if tp_size is not None and int(tp_size) not in (1, 2, 4):
        raise ValueError(f"tp_size must be None or in (1, 2, 4), got {tp_size}")
    if torch.is_grad_enabled() and (hidden_states.requires_grad or weight.requires_grad):
        return _VirtualTpTreeOProjFn.apply(hidden_states, weight, tp_size)
    shape = hidden_states.shape
    m_rows = int(hidden_states.numel() // k_size)
    x_2d = (
        hidden_states
        if (hidden_states.ndim == 2 and hidden_states.is_contiguous())
        else hidden_states.reshape(m_rows, k_size).contiguous()
    )
    w_bf16 = (
        weight
        if (weight.dtype is torch.bfloat16 and weight.is_contiguous())
        else weight.to(torch.bfloat16).contiguous()
    )
    out_2d = torch.empty((m_rows, hidden_size), dtype=torch.bfloat16, device=x_2d.device)
    qwen38_o_projection_cute_forward(x_2d, w_bf16, out_2d, tp_size=tp_size)
    return out_2d if len(shape) == 2 else out_2d.view(*shape[:-1], hidden_size)


def fp8_virtual_tp_tree_o_projection(
    hidden_states: torch.Tensor,
    weight: torch.Tensor,
    *,
    tp_size: int = 4,
) -> torch.Tensor:
    """Autograd-enabled SM100 FP8 W8A8 Virtual K-Tree O-Projection (`tp_size in {1, 2, 4, 8}`).

    Replays ``tp_size`` FP8 W8A8 TP shards + canonical BF16 binary tree reduction inside one
    fused SM100 CuTe kernel with BF16 STE autograd backward (`0-ULP` FSDP == TP rollout).
    """
    _require_sm100_cuda(hidden_states, "qwen38.fp8_virtual_tp_tree_o_projection")
    return qwen38_fp8_fsdp_o_projection_autograd(
        hidden_states,
        weight,
        tp_size=int(tp_size),
        use_ue8m0=True,
    )


class _GrInjectCombineOnlyFn(torch.autograd.Function):
    @staticmethod
    def forward(
        ctx: Any,
        hyper_input: torch.Tensor,
        block_output: torch.Tensor,
        injection_weights: torch.Tensor,
    ) -> torch.Tensor:
        b_c = block_output if block_output.stride(-1) == 1 else block_output.contiguous()
        w_c = injection_weights if injection_weights.stride(-1) == 1 else injection_weights.contiguous()
        out = gr_inject_combine_fwd(hyper_input, b_c, w_c)
        ctx.save_for_backward(b_c, w_c)
        ctx.iw_dtype = injection_weights.dtype
        return out

    @staticmethod
    def backward(
        ctx: Any,
        grad_output: torch.Tensor,
    ) -> tuple[torch.Tensor | None, torch.Tensor | None, torch.Tensor | None]:
        need_h, need_b, need_w = (bool(ctx.needs_input_grad[i]) for i in range(3))
        b_c, w_c = ctx.saved_tensors
        d_hyper = grad_output if need_h else None
        d_block, d_weights = (None, None)
        if need_b or need_w:
            d_block, d_weights = gr_inject_combine_bwd_sm100(
                grad_output,
                b_c,
                w_c,
                need_db=need_b,
                need_dw=need_w,
            )
            if d_weights is not None and d_weights.dtype is not ctx.iw_dtype:
                d_weights = d_weights.to(ctx.iw_dtype)
        return d_hyper, d_block, d_weights


class _GrInjectCombineNormFn(torch.autograd.Function):
    @staticmethod
    def forward(
        ctx: Any,
        hyper_input: torch.Tensor,
        block_output: torch.Tensor,
        injection_weights: torch.Tensor,
        norm_weight: torch.Tensor,
        eps: float,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        ctx.set_materialize_grads(False)
        b_c = block_output if block_output.stride(-1) == 1 else block_output.contiguous()
        w_c = injection_weights if injection_weights.stride(-1) == 1 else injection_weights.contiguous()
        hyper_out, normed_2d, rstd = gr_inject_combine_norm_fwd(
            hyper_input,
            b_c,
            w_c,
            norm_weight,
            float(eps),
            store_rstd=True,
        )
        assert rstd is not None
        ctx.save_for_backward(hyper_out, b_c, w_c, norm_weight, rstd)
        ctx.eps = float(eps)
        ctx.iw_dtype = injection_weights.dtype
        return hyper_out, normed_2d.view_as(hyper_out)

    @staticmethod
    def backward(
        ctx: Any,
        grad_hyper: torch.Tensor | None,
        grad_normed: torch.Tensor | None,
    ) -> tuple[torch.Tensor | None, ...]:
        need_h, need_b, need_iw, need_nw = (bool(ctx.needs_input_grad[i]) for i in range(4))
        if not (need_h or need_b or need_iw or need_nw):
            return (None,) * 5
        hyper_out, b_c, w_c, norm_weight, rstd = ctx.saved_tensors
        need_combined = need_h or need_b or need_iw

        d_combined: torch.Tensor | None = None
        d_nw: torch.Tensor | None = None
        if grad_normed is not None and (need_combined or need_nw):
            d_combined, d_nw = gr_grouped_rms_norm_bwd_add_res_sm100(
                hyper_out,
                grad_normed.reshape(-1, int(hyper_out.shape[-1])).contiguous(),
                norm_weight,
                ctx.eps,
                needs_input_grad=need_combined,
                needs_weight_grad=need_nw,
                rstd=rstd,
                grad_residual=grad_hyper,
            )
        elif need_combined and grad_hyper is not None:
            d_combined = grad_hyper
        elif need_nw:
            d_nw = torch.zeros_like(norm_weight)

        d_block = d_iw = None
        if d_combined is not None and (need_b or need_iw):
            d_block, d_iw = gr_inject_combine_bwd_sm100(
                d_combined.view_as(hyper_out),
                b_c,
                w_c,
                need_db=need_b,
                need_dw=need_iw,
            )
            if d_iw is not None and d_iw.dtype is not ctx.iw_dtype:
                d_iw = d_iw.to(ctx.iw_dtype)
        d_hyper_in = d_combined.view_as(hyper_out) if (need_h and d_combined is not None) else None
        return d_hyper_in, d_block, d_iw, d_nw, None


def gated_residual_inject_combine_norm(
    hyper_input: torch.Tensor,
    block_output: torch.Tensor,
    injection_weights: torch.Tensor,
    norm_weight: torch.Tensor | None = None,
    *,
    eps: float = 1e-6,
) -> torch.Tensor | tuple[torch.Tensor, torch.Tensor]:
    """Autograd-enabled SM100 Qwen3.8 / Qwen4 Gated-Residual stream injection (+ grouped RMSNorm).

    Computes ``hyper_out = hyper_input + (block_output.unsqueeze(-2) * injection_weights.unsqueeze(-1)).flatten(-2)``
    at `0-ULP`, and when ``norm_weight`` is provided, fuses the next sublayer's 4-stream grouped
    RMSNorm into the same pass returning ``(hyper_out, normed_out)``.

    Args:
        hyper_input: Hyper-residual stream ``[..., hc * H]`` (`hc=4`, `H in {2048, 2560}`) BF16.
        block_output: Sublayer output ``[..., H]`` BF16 matching ``hyper_input.shape[:-1]``.
        injection_weights: Per-stream injection scales ``[..., hc]`` BF16 or FP32.
        norm_weight: Optional contiguous grouped RMSNorm weight ``[hc, H]`` or ``[hc * H]`` BF16/FP32.
        eps: Grouped RMSNorm epsilon (default ``1e-6``).

    Returns:
        ``hyper_out`` when ``norm_weight is None``, else ``(hyper_out, normed_out)`` BF16.
        Autograd is supported for all tensor inputs.
    """
    _require_sm100_cuda(hyper_input, "qwen38.gated_residual_inject_combine_norm")
    if (
        hyper_input.ndim < 2
        or hyper_input.dtype is not torch.bfloat16
        or int(hyper_input.shape[-1]) not in (8192, 10240)
    ):
        raise ValueError(
            f"qwen38.gated_residual_inject_combine_norm expects >=2D bfloat16 hyper_input "
            f"[..., 8192|10240], got shape={tuple(hyper_input.shape)} dtype={hyper_input.dtype}"
        )
    hc = 4
    hyper_dim = int(hyper_input.shape[-1])
    hidden_dim = hyper_dim // hc
    lead_shape = tuple(hyper_input.shape[:-1])
    if (
        not isinstance(block_output, torch.Tensor)
        or block_output.device != hyper_input.device
        or block_output.dtype is not torch.bfloat16
        or tuple(block_output.shape) != (*lead_shape, hidden_dim)
    ):
        raise ValueError(
            f"qwen38.gated_residual_inject_combine_norm expects bfloat16 block_output "
            f"{(*lead_shape, hidden_dim)} on {hyper_input.device}, "
            f"got shape={getattr(block_output, 'shape', type(block_output))} "
            f"dtype={getattr(block_output, 'dtype', None)}"
        )
    if (
        not isinstance(injection_weights, torch.Tensor)
        or injection_weights.device != hyper_input.device
        or injection_weights.dtype not in (torch.bfloat16, torch.float32)
        or tuple(injection_weights.shape) != (*lead_shape, hc)
    ):
        raise ValueError(
            f"qwen38.gated_residual_inject_combine_norm expects bfloat16/float32 injection_weights "
            f"{(*lead_shape, hc)} on {hyper_input.device}, "
            f"got shape={getattr(injection_weights, 'shape', type(injection_weights))} "
            f"dtype={getattr(injection_weights, 'dtype', None)}"
        )
    if norm_weight is None:
        needs_grad = torch.is_grad_enabled() and (
            hyper_input.requires_grad
            or block_output.requires_grad
            or injection_weights.requires_grad
        )
        if needs_grad:
            return _GrInjectCombineOnlyFn.apply(hyper_input, block_output, injection_weights)
        return gr_inject_combine_fwd(hyper_input, block_output, injection_weights)

    if (
        not isinstance(norm_weight, torch.Tensor)
        or norm_weight.device != hyper_input.device
        or norm_weight.dtype not in (torch.bfloat16, torch.float32)
        or norm_weight.ndim not in (1, 2)
        or int(norm_weight.numel()) != hyper_dim
        or (norm_weight.ndim == 2 and tuple(norm_weight.shape) != (hc, hidden_dim))
        or not norm_weight.is_contiguous()
    ):
        raise ValueError(
            f"qwen38.gated_residual_inject_combine_norm expects contiguous bfloat16/float32 "
            f"norm_weight of shape ({hyper_dim},) or ({hc}, {hidden_dim}) on {hyper_input.device}, "
            f"got shape={getattr(norm_weight, 'shape', type(norm_weight))} "
            f"dtype={getattr(norm_weight, 'dtype', None)} "
            f"contiguous={getattr(norm_weight, 'is_contiguous', lambda: False)()}"
        )

    needs_grad = torch.is_grad_enabled() and (
        hyper_input.requires_grad
        or block_output.requires_grad
        or injection_weights.requires_grad
        or norm_weight.requires_grad
    )
    if needs_grad:
        return _GrInjectCombineNormFn.apply(
            hyper_input, block_output, injection_weights, norm_weight, float(eps)
        )
    hyper_out, normed_2d, _ = gr_inject_combine_norm_fwd(
        hyper_input,
        block_output,
        injection_weights,
        norm_weight,
        float(eps),
        store_rstd=False,
    )
    return hyper_out, normed_2d.view_as(hyper_input)


class _GrUpGateFn(torch.autograd.Function):
    @staticmethod
    def forward(
        ctx: Any,
        lora: torch.Tensor,
        w_up: torch.Tensor,
        normalized: torch.Tensor,
    ) -> torch.Tensor:
        lead_shape = normalized.shape[:-1]
        hyper_dim = int(normalized.shape[-1])
        low_rank = int(lora.shape[-1])
        rows = int(normalized.numel() // hyper_dim)
        lora_2d = lora.reshape(rows, low_rank).contiguous()
        norm_2d = normalized.reshape(rows, hyper_dim).contiguous()
        w_up_bf16 = (
            w_up
            if (w_up.dtype is torch.bfloat16 and w_up.is_contiguous())
            else w_up.to(torch.bfloat16).contiguous()
        )
        mixed_2d, gate_logits = gr_up_gate_forward_with_logits(lora_2d, w_up_bf16, norm_2d)
        ctx.save_for_backward(lora_2d, w_up, norm_2d, gate_logits)
        ctx.lora_shape = lora.shape
        ctx.norm_shape = normalized.shape
        return mixed_2d.view(*lead_shape, int(mixed_2d.shape[-1]))

    @staticmethod
    def backward(
        ctx: Any,
        grad_mixed: torch.Tensor,
    ) -> tuple[torch.Tensor | None, torch.Tensor | None, torch.Tensor | None]:
        need_lora, need_wup, need_norm = (bool(ctx.needs_input_grad[i]) for i in range(3))
        if not (need_lora or need_wup or need_norm):
            return None, None, None
        lora_2d, w_up, norm_2d, gate_logits = ctx.saved_tensors
        rows, hyper_dim = int(norm_2d.shape[0]), int(norm_2d.shape[1])
        if rows == 0:
            return (
                torch.zeros(ctx.lora_shape, dtype=lora_2d.dtype, device=lora_2d.device) if need_lora else None,
                torch.zeros_like(w_up) if need_wup else None,
                torch.zeros(ctx.norm_shape, dtype=norm_2d.dtype, device=norm_2d.device) if need_norm else None,
            )
        need_dg = need_lora or need_wup
        dn_2d, d_gate_logits = gr_gate_pdl_backward(
            norm_2d,
            gate_logits,
            grad_mixed.contiguous(),
            need_dn=need_norm,
            need_dg=need_dg,
        )
        d_lora = d_wup = None
        if d_gate_logits is not None:
            dg_2d = d_gate_logits.view(rows, hyper_dim)
            if need_wup:
                d_wup = torch.mm(dg_2d.t(), lora_2d).to(w_up.dtype)
            if need_lora:
                w_up_bf16 = (
                    w_up
                    if (w_up.dtype is torch.bfloat16 and w_up.is_contiguous())
                    else w_up.to(torch.bfloat16).contiguous()
                )
                d_lora = torch.mm(dg_2d, w_up_bf16).view(ctx.lora_shape)
        d_norm = dn_2d.view(ctx.norm_shape) if (need_norm and dn_2d is not None) else None
        return d_lora, d_wup, d_norm


def gated_residual_up_gate(
    lora: torch.Tensor,
    w_up: torch.Tensor,
    normalized: torch.Tensor,
) -> torch.Tensor:
    """Autograd-enabled SM100 CuTe 2-CTA Qwen3.8 / Qwen4 Gated-Residual up-projection + 4-stream mix.

    Fuses ``gate_logits = lora @ w_up.T`` with 4-stream sigmoid gating ``sum_{c=0..3}
    sigmoid(gate_logits_c) * normalized_c`` (`0-ULP` across batch sizes).

    Args:
        lora: Activated low-rank hidden states ``[..., R]`` (`R = H // 8`, i.e. `256` for
            `H=2048` or `320` for `H=2560`) in ``torch.bfloat16``.
        w_up: Up-projection matrix ``[hc * H, R]`` (`hc=4, H in {2048, 2560}`) BF16/FP32.
        normalized: Grouped-RMSNorm hyper-residual stream ``[..., hc * H]`` BF16.

    Returns:
        Mixed single-stream hidden states ``[..., H]`` in ``torch.bfloat16``. Autograd is supported.
    """
    _require_sm100_cuda(lora, "qwen38.gated_residual_up_gate")
    if lora.shape[:-1] != normalized.shape[:-1]:
        raise ValueError(
            f"Leading shape mismatch: lora={tuple(lora.shape)} vs normalized={tuple(normalized.shape)}"
        )
    needs_grad = torch.is_grad_enabled() and (
        lora.requires_grad or w_up.requires_grad or normalized.requires_grad
    )
    if needs_grad:
        return _GrUpGateFn.apply(lora, w_up, normalized)
    lead_shape = normalized.shape[:-1]
    hyper_dim = int(normalized.shape[-1])
    rows = int(normalized.numel() // hyper_dim)
    w_up_bf16 = (
        w_up
        if (w_up.dtype is torch.bfloat16 and w_up.is_contiguous())
        else w_up.to(torch.bfloat16).contiguous()
    )
    mixed_2d = gr_up_gate_forward(
        lora.reshape(rows, int(lora.shape[-1])).contiguous(),
        w_up_bf16,
        normalized.reshape(rows, hyper_dim).contiguous(),
    )
    return mixed_2d.view(*lead_shape, int(mixed_2d.shape[-1]))


__all__ = [
    "fp8_virtual_tp_tree_o_projection",
    "gated_residual_inject_combine_norm",
    "gated_residual_up_gate",
    "qsa_indexer",
    "qsa_qk_norm_rope_gate",
    "qsa_sparse_attention_contiguous",
    "qsa_sparse_attention_paged",
    "virtual_tp_tree_o_projection",
]
