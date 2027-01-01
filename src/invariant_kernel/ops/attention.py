# Copyright (c) 2026 ByteDance Ltd. and/or its affiliates
# SPDX-License-Identifier: MIT

"""Public SM100 0-ULP Fixed-Region GQA Attention (FA4) and Absorbed Sparse MLA operators."""

from __future__ import annotations

from typing import Any

import torch

from invariant_kernel.kernels.glm5.sparse_mla import (
    _Glm5SparseMlaAutogradFn,
    glm5_mla_absorb_q,
    glm5_mla_project_v,
    glm5_sparse_mla_autograd,
    glm5_sparse_mla_forward_contiguous,
    glm5_sparse_mla_forward_paged,
)
from invariant_kernel.kernels.qwen35.attention import qwen35_ragged_attention_forward
from invariant_kernel.kernels.qwen35.attention_ops import (
    qwen35_fused_gate_bwd_prep,
    qwen35_lse_heads_first,
)
from invariant_kernel.ops._validation import (
    _ensure_16b_aligned_bf16,
    _require_sm100_cuda,
)


class _GatedFixedRegionAttentionVarlenFn(torch.autograd.Function):
    @staticmethod
    def forward(
        ctx: Any,
        q: torch.Tensor,
        k: torch.Tensor,
        v: torch.Tensor,
        gate: torch.Tensor,
        cu_seqlens: torch.Tensor,
        region_size: int,
        lengths: tuple[int, ...] | None,
        return_lse: bool,
    ) -> torch.Tensor | tuple[torch.Tensor, torch.Tensor]:
        ctx.set_materialize_grads(False)
        q_c = _ensure_16b_aligned_bf16(q.detach())
        k_c = _ensure_16b_aligned_bf16(k.detach())
        v_c = _ensure_16b_aligned_bf16(v.detach())
        g_c = _ensure_16b_aligned_bf16(gate.detach())
        cu_c = cu_seqlens if cu_seqlens.is_contiguous() else cu_seqlens.contiguous()
        out, lse, ungated, max_seqlen = qwen35_ragged_attention_forward(
            q_c,
            k_c,
            v_c,
            g_c,
            cu_c,
            return_aux=True,
            lengths=lengths,
            region_size=int(region_size),
        )
        ctx.save_for_backward(q_c, k_c, v_c, g_c, cu_c, ungated, lse)
        ctx.max_seqlen = int(max_seqlen)
        ctx.return_lse = bool(return_lse)
        if return_lse:
            lse_out = lse
            ctx.mark_non_differentiable(lse_out)
            return out, lse_out
        return out

    @staticmethod
    def backward(
        ctx: Any,
        *grad_outputs: torch.Tensor | None,
    ) -> tuple[torch.Tensor | None, ...]:
        grad_out = grad_outputs[0]
        needs = tuple(bool(ctx.needs_input_grad[i]) for i in range(4))
        if grad_out is None or not any(needs):
            return (None,) * 8

        q_c, k_c, v_c, g_c, cu_c, ungated, lse = ctx.saved_tensors
        grad_c = _ensure_16b_aligned_bf16(grad_out)
        need_attn = any(needs[:3]) and int(q_c.shape[0]) > 0
        need_gate = needs[3]
        grad_attention, grad_gate = qwen35_fused_gate_bwd_prep(
            g_c,
            ungated,
            grad_c,
            need_attn=need_attn,
            need_gate=need_gate,
        )
        dq: torch.Tensor | None = None
        dk: torch.Tensor | None = None
        dv: torch.Tensor | None = None
        if any(needs[:3]):
            if int(q_c.shape[0]) == 0:
                dq, dk, dv = torch.zeros_like(q_c), torch.zeros_like(k_c), torch.zeros_like(v_c)
            else:
                from flash_attn.cute.interface import _flash_attn_bwd

                dq, dk, dv = _flash_attn_bwd(
                    q_c,
                    k_c,
                    v_c,
                    ungated,
                    grad_attention,
                    qwen35_lse_heads_first(lse),
                    softmax_scale=1.0 / 16.0,
                    causal=True,
                    softcap=0.0,
                    cu_seqlens_q=cu_c,
                    cu_seqlens_k=cu_c,
                    max_seqlen_q=ctx.max_seqlen,
                    max_seqlen_k=ctx.max_seqlen,
                    deterministic=True,
                )
        return (
            dq if needs[0] else None,
            dk if needs[1] else None,
            dv if needs[2] else None,
            grad_gate if needs[3] else None,
            None,
            None,
            None,
            None,
        )


def gated_fixed_region_attention_varlen(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    gate: torch.Tensor,
    cu_seqlens: torch.Tensor,
    *,
    region_size: int = 512,
    lengths: tuple[int, ...] | None = None,
    return_lse: bool = False,
) -> torch.Tensor | tuple[torch.Tensor, torch.Tensor]:
    """Autograd-enabled SM100 virtual-split fixed-region (`R=512`) gated GQA varlen attention.

    Partitions each causal sequence into fixed ``region_size`` KV regions folded sequentially
    inside the SM100 FA4 CTA, followed by FP32 sigmoid gating ``out = ungated * sigmoid(gate)``,
    guaranteeing ``0-ULP`` forward parity with :func:`gated_fixed_region_attention_paged_prefill`
    and :func:`gated_fixed_region_attention_paged_decode`.

    Geometry: ``16`` query heads, ``2`` KV heads (`GQA=8`), ``head_dim=256``, ``scale=1/16``.

    Args:
        q: Query tensor ``[T, 16, 256]`` in ``torch.bfloat16`` on SM100 CUDA.
        k: Key tensor ``[T, 2, 256]`` in ``torch.bfloat16``.
        v: Value tensor ``[T, 2, 256]`` in ``torch.bfloat16``.
        gate: Pre-sigmoid output gate ``[T, 16, 256]`` in ``torch.bfloat16``.
        cu_seqlens: Cumulative sequence lengths ``[N + 1]`` in ``torch.int32`` on device.
        region_size: Fixed causal reduction region size in ``{256, 512}`` (default ``512``).
        lengths: Optional pre-validated host tuple of sequence lengths ``(L_0, ..., L_{N-1})``
            to avoid a device-to-host ``cu_seqlens`` sync.
        return_lse: When ``True``, returns ``(out, lse)`` where ``lse`` is ``[T, 16]`` FP32
            natural-log softmax normalizer (returned as non-differentiable diagnostic/merge
            metadata with ``lse.requires_grad == False``).

    Returns:
        ``out [T, 16, 256]`` BF16, or ``(out, lse)`` when ``return_lse=True``. Autograd is
        supported for ``(q, k, v, gate)`` through ``out`` (``lse`` is non-differentiable).
    """
    _require_sm100_cuda(q, "gated_fixed_region_attention_varlen")
    if int(region_size) not in (256, 512):
        raise ValueError(
            f"gated_fixed_region_attention_varlen region_size must be 256 or 512, got {region_size}"
        )
    if q.ndim != 3 or tuple(q.shape[1:]) != (16, 256) or q.dtype is not torch.bfloat16:
        raise ValueError(
            f"Expected bfloat16 q [T, 16, 256], got shape={tuple(q.shape)} dtype={q.dtype}"
        )
    t_len = int(q.shape[0])
    if (
        not all(isinstance(t, torch.Tensor) for t in (k, v, gate))
        or k.shape != (t_len, 2, 256)
        or v.shape != (t_len, 2, 256)
        or gate.shape != (t_len, 16, 256)
        or any(t.dtype is not torch.bfloat16 or t.device != q.device for t in (k, v, gate))
    ):
        raise ValueError(
            "Expected bfloat16 k/v [T, 2, 256] and gate [T, 16, 256] on q.device"
        )
    if (
        not isinstance(cu_seqlens, torch.Tensor)
        or cu_seqlens.device != q.device
        or cu_seqlens.ndim != 1
        or int(cu_seqlens.numel()) < 2
        or cu_seqlens.dtype not in (torch.int32, torch.int64)
    ):
        raise ValueError("cu_seqlens must be 1D int32/int64 [N + 1] on q.device")
    cu_i32 = cu_seqlens if cu_seqlens.dtype is torch.int32 else cu_seqlens.to(torch.int32)

    if torch.is_grad_enabled() and any(t.requires_grad for t in (q, k, v, gate)):
        return _GatedFixedRegionAttentionVarlenFn.apply(
            q, k, v, gate, cu_i32, int(region_size), lengths, bool(return_lse)
        )

    out, lse = qwen35_ragged_attention_forward(
        _ensure_16b_aligned_bf16(q),
        _ensure_16b_aligned_bf16(k),
        _ensure_16b_aligned_bf16(v),
        _ensure_16b_aligned_bf16(gate),
        cu_i32 if cu_i32.is_contiguous() else cu_i32.contiguous(),
        return_aux=False,
        lengths=lengths,
        region_size=int(region_size),
    )
    return (out, lse) if return_lse else out


class _FixedRegionAttentionVarlenFn(torch.autograd.Function):
    @staticmethod
    def forward(
        ctx: Any,
        q: torch.Tensor,
        k: torch.Tensor,
        v: torch.Tensor,
        cu_seqlens: torch.Tensor,
        region_size: int,
        lengths: tuple[int, ...] | None,
        return_lse: bool,
    ) -> torch.Tensor | tuple[torch.Tensor, torch.Tensor]:
        ctx.set_materialize_grads(False)
        q_c = _ensure_16b_aligned_bf16(q.detach())
        k_c = _ensure_16b_aligned_bf16(k.detach())
        v_c = _ensure_16b_aligned_bf16(v.detach())
        cu_c = cu_seqlens if cu_seqlens.is_contiguous() else cu_seqlens.contiguous()
        out, lse, _, max_seqlen = qwen35_ragged_attention_forward(
            q_c,
            k_c,
            v_c,
            None,
            cu_c,
            return_aux=True,
            lengths=lengths,
            region_size=int(region_size),
        )
        ctx.save_for_backward(q_c, k_c, v_c, cu_c, out, lse)
        ctx.max_seqlen = int(max_seqlen)
        ctx.return_lse = bool(return_lse)
        if return_lse:
            lse_out = lse
            ctx.mark_non_differentiable(lse_out)
            return out, lse_out
        return out

    @staticmethod
    def backward(
        ctx: Any,
        *grad_outputs: torch.Tensor | None,
    ) -> tuple[torch.Tensor | None, ...]:
        grad_out = grad_outputs[0]
        needs = tuple(bool(ctx.needs_input_grad[i]) for i in range(3))
        if grad_out is None or not any(needs):
            return (None,) * 7

        q_c, k_c, v_c, cu_c, out, lse = ctx.saved_tensors
        grad_c = _ensure_16b_aligned_bf16(grad_out)
        if int(q_c.shape[0]) == 0:
            dq, dk, dv = torch.zeros_like(q_c), torch.zeros_like(k_c), torch.zeros_like(v_c)
        else:
            from flash_attn.cute.interface import _flash_attn_bwd

            with torch.cuda.device(q_c.device):
                dq, dk, dv = _flash_attn_bwd(
                    q_c,
                    k_c,
                    v_c,
                    out,
                    grad_c,
                    qwen35_lse_heads_first(lse),
                    softmax_scale=1.0 / 16.0,
                    causal=True,
                    softcap=0.0,
                    cu_seqlens_q=cu_c,
                    cu_seqlens_k=cu_c,
                    max_seqlen_q=ctx.max_seqlen,
                    max_seqlen_k=ctx.max_seqlen,
                    deterministic=True,
                )
        return (
            dq if needs[0] else None,
            dk if needs[1] else None,
            dv if needs[2] else None,
            None,
            None,
            None,
            None,
        )


def fixed_region_attention_varlen(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    cu_seqlens: torch.Tensor,
    *,
    region_size: int = 512,
    lengths: tuple[int, ...] | None = None,
    return_lse: bool = False,
) -> torch.Tensor | tuple[torch.Tensor, torch.Tensor]:
    """Autograd-enabled SM100 ungated virtual-split fixed-region (``R=512``) GQA varlen attention.

    Executes the exact same ``0-ULP`` causal fixed-region FA4 virtual split as
    :func:`gated_fixed_region_attention_varlen` without the output-gate epilogue.
    Geometry: ``16`` query heads, ``2`` KV heads (``GQA=8``), ``head_dim=256``, ``scale=1/16``.

    Args:
        q: Query tensor ``[T, 16, 256]`` in ``torch.bfloat16`` on SM100 CUDA.
        k: Key tensor ``[T, 2, 256]`` in ``torch.bfloat16``.
        v: Value tensor ``[T, 2, 256]`` in ``torch.bfloat16``.
        cu_seqlens: Cumulative sequence lengths ``[N + 1]`` in ``torch.int32`` on device.
        region_size: Fixed causal reduction region size in ``{256, 512}`` (default ``512``).
        lengths: Optional pre-validated host tuple of sequence lengths ``(L_0, ..., L_{N-1})``.
        return_lse: When ``True``, returns ``(out, lse)`` with non-differentiable FP32 ``lse``.

    Returns:
        ``out [T, 16, 256]`` BF16, or ``(out, lse)`` when ``return_lse=True``.
    """
    _require_sm100_cuda(q, "fixed_region_attention_varlen")
    if int(region_size) not in (256, 512):
        raise ValueError(
            f"fixed_region_attention_varlen region_size must be 256 or 512, got {region_size}"
        )
    if q.ndim != 3 or tuple(q.shape[1:]) != (16, 256) or q.dtype is not torch.bfloat16:
        raise ValueError(
            f"Expected bfloat16 q [T, 16, 256], got shape={tuple(q.shape)} dtype={q.dtype}"
        )
    t_len = int(q.shape[0])
    if (
        not all(isinstance(t, torch.Tensor) for t in (k, v))
        or k.shape != (t_len, 2, 256)
        or v.shape != (t_len, 2, 256)
        or any(t.dtype is not torch.bfloat16 or t.device != q.device for t in (k, v))
    ):
        raise ValueError("Expected bfloat16 k/v [T, 2, 256] on q.device")
    if (
        not isinstance(cu_seqlens, torch.Tensor)
        or cu_seqlens.device != q.device
        or cu_seqlens.ndim != 1
        or int(cu_seqlens.numel()) < 2
        or cu_seqlens.dtype not in (torch.int32, torch.int64)
    ):
        raise ValueError("cu_seqlens must be 1D int32/int64 [N + 1] on q.device")
    cu_i32 = cu_seqlens if cu_seqlens.dtype is torch.int32 else cu_seqlens.to(torch.int32)

    if torch.is_grad_enabled() and any(t.requires_grad for t in (q, k, v)):
        return _FixedRegionAttentionVarlenFn.apply(
            q, k, v, cu_i32, int(region_size), lengths, bool(return_lse)
        )

    out, lse = qwen35_ragged_attention_forward(
        _ensure_16b_aligned_bf16(q),
        _ensure_16b_aligned_bf16(k),
        _ensure_16b_aligned_bf16(v),
        None,
        cu_i32 if cu_i32.is_contiguous() else cu_i32.contiguous(),
        return_aux=False,
        lengths=lengths,
        region_size=int(region_size),
    )
    return (out, lse) if return_lse else out


def gated_fixed_region_attention_paged_prefill(
    q: torch.Tensor,
    k_cache: torch.Tensor,
    v_cache: torch.Tensor,
    gate: torch.Tensor,
    cu_seqlens_q: torch.Tensor,
    seqused_k: torch.Tensor,
    page_table: torch.Tensor,
    *,
    region_size: int = 512,
    return_lse: bool = False,
) -> torch.Tensor | tuple[torch.Tensor, torch.Tensor]:
    """Single-launch SM100 ragged varlen query + paged KV fixed-region gated GQA prefill.

    Zero host-sync, zero per-request loop paged KV prefill producing ``0-ULP`` bitwise
    identical outputs to :func:`gated_fixed_region_attention_varlen` and
    :func:`gated_fixed_region_attention_paged_decode`. Forward-only rollout primitive.

    Args:
        q: Packed query tokens ``[T, 16, 256]`` in ``torch.bfloat16`` on SM100 CUDA.
        k_cache: Paged key cache ``[num_blocks, page_size, 2, 256]`` BF16 (``page_size in {64, 128}``).
        v_cache: Paged value cache ``[num_blocks, page_size, 2, 256]`` BF16.
        gate: Packed pre-sigmoid output gate ``[T, 16, 256]`` in ``torch.bfloat16``.
        cu_seqlens_q: Cumulative query lengths ``[B + 1]`` in ``torch.int32`` on device.
        seqused_k: Total valid KV length per request ``[B]`` in ``torch.int32`` on device.
        page_table: Block indices ``[B, max_pages]`` in ``torch.int32`` on device.
        region_size: Fixed causal reduction region size in ``{256, 512}`` (default ``512``).
        return_lse: When ``True``, returns ``(out, lse)`` with ``lse [T, 16]`` FP32.

    Returns:
        ``out [T, 16, 256]`` BF16, or ``(out, lse)`` when ``return_lse=True``.
    """
    _require_sm100_cuda(q, "gated_fixed_region_attention_paged_prefill")
    if torch.is_grad_enabled() and any(
        isinstance(t, torch.Tensor) and t.requires_grad for t in (q, k_cache, v_cache, gate)
    ):
        raise RuntimeError(
            "gated_fixed_region_attention_paged_prefill is a forward-only paged KV primitive; "
            "use gated_fixed_region_attention_varlen for autograd training"
        )
    if int(region_size) not in (256, 512):
        raise ValueError(f"region_size must be 256 or 512, got {region_size}")
    if q.ndim != 3 or tuple(q.shape[1:]) != (16, 256) or q.dtype is not torch.bfloat16:
        raise ValueError(f"Expected bfloat16 q [T, 16, 256], got {tuple(q.shape)} ({q.dtype})")
    if (
        not isinstance(gate, torch.Tensor)
        or gate.device != q.device
        or gate.dtype is not torch.bfloat16
        or gate.shape != q.shape
    ):
        raise ValueError("Expected bfloat16 gate [T, 16, 256] matching q on q.device")
    if (
        not isinstance(k_cache, torch.Tensor)
        or not isinstance(v_cache, torch.Tensor)
        or k_cache.device != q.device
        or v_cache.device != q.device
        or k_cache.shape != v_cache.shape
        or k_cache.ndim != 4
        or int(k_cache.shape[1]) not in (64, 128)
        or tuple(k_cache.shape[2:]) != (2, 256)
        or k_cache.dtype is not torch.bfloat16
        or v_cache.dtype is not torch.bfloat16
    ):
        raise ValueError(
            "Expected bfloat16 paged k_cache/v_cache [num_blocks, 64|128, 2, 256] on q.device"
        )
    if (
        not isinstance(cu_seqlens_q, torch.Tensor)
        or cu_seqlens_q.device != q.device
        or cu_seqlens_q.ndim != 1
        or int(cu_seqlens_q.numel()) < 2
        or cu_seqlens_q.dtype not in (torch.int32, torch.int64)
    ):
        raise ValueError("cu_seqlens_q must be 1D int32/int64 [B + 1] on q.device")
    batch = int(cu_seqlens_q.numel()) - 1
    if (
        not isinstance(seqused_k, torch.Tensor)
        or seqused_k.device != q.device
        or seqused_k.shape != (batch,)
        or seqused_k.dtype not in (torch.int32, torch.int64)
    ):
        raise ValueError(f"seqused_k must be 1D int32/int64 [{batch}] on q.device")
    if (
        not isinstance(page_table, torch.Tensor)
        or page_table.device != q.device
        or page_table.ndim != 2
        or int(page_table.shape[0]) != batch
        or page_table.dtype not in (torch.int32, torch.int64)
    ):
        raise ValueError(f"page_table must be 2D int32/int64 [{batch}, max_pages] on q.device")
    q_c = _ensure_16b_aligned_bf16(q)
    g_c = _ensure_16b_aligned_bf16(gate)
    cu_q = (
        cu_seqlens_q
        if (cu_seqlens_q.dtype is torch.int32 and cu_seqlens_q.is_contiguous())
        else cu_seqlens_q.to(torch.int32).contiguous()
    )
    seq_k = (
        seqused_k
        if (seqused_k.dtype is torch.int32 and seqused_k.is_contiguous())
        else seqused_k.to(torch.int32).contiguous()
    )
    pt_c = (
        page_table
        if (page_table.dtype is torch.int32 and page_table.is_contiguous())
        else page_table.to(torch.int32).contiguous()
    )
    out = torch.empty_like(q_c)
    lse = torch.empty((int(q_c.shape[0]), 16), dtype=torch.float32, device=q_c.device)
    from invariant_kernel.kernels.qwen35.fa4.runtime import Config, run_varlen_paged_virtual

    run_varlen_paged_virtual(
        q_c,
        k_cache,
        v_cache,
        cu_q,
        seq_k,
        pt_c,
        output=out,
        lse=lse,
        gate=g_c,
        config=Config(region_size=int(region_size)),
    )
    return (out, lse) if return_lse else out


def gated_fixed_region_attention_paged_decode(
    q: torch.Tensor,
    k_cache: torch.Tensor,
    v_cache: torch.Tensor,
    gate: torch.Tensor,
    page_table: torch.Tensor,
    seqused_k: torch.Tensor,
    *,
    max_kv_len: int,
    region_size: int = 512,
    workspace: torch.Tensor | None = None,
    return_lse: bool = False,
) -> torch.Tensor | tuple[torch.Tensor, torch.Tensor]:
    """Stateless SM100 ``tcgen05`` paged KV fixed-region gated GQA decode.

    Executes the split-region ``tcgen05`` SM100 decode + PDL phase-merge/gate epilogue with
    zero host sync and ``0-ULP`` bitwise parity against
    :func:`gated_fixed_region_attention_varlen` and
    :func:`gated_fixed_region_attention_paged_prefill`. Forward-only rollout primitive.

    Args:
        q: Decode query ``[B, 16, 256]`` (1 token/req) or ``[B, Q_len, 16, 256]`` BF16 on SM100.
        k_cache: Paged key cache ``[num_blocks, page_size, 2, 256]`` BF16 (``page_size in {64, 128}``).
        v_cache: Paged value cache ``[num_blocks, page_size, 2, 256]`` BF16.
        gate: Pre-sigmoid output gate matching ``q.shape`` in ``torch.bfloat16``.
        page_table: Block indices ``[B, max_pages]`` in ``torch.int32`` on device.
        seqused_k: Total valid KV length per request ``[B]`` in ``torch.int32`` on device.
        max_kv_len: Upper bound on ``seqused_k`` across the batch (``>= max(seqused_k)``),
            used to size split-region CTAs without a device-to-host sync.
        region_size: Fixed causal reduction region size in ``{256, 512}`` (default ``512``).
        workspace: Optional preallocated 16B-aligned ``uint8`` scratch buffer for CUDA Graphs.
        return_lse: When ``True``, returns ``(out, lse)`` where ``lse`` matches ``(*q.shape[:-2], 16)``.

    Returns:
        ``out`` matching ``q.shape`` in ``torch.bfloat16``, or ``(out, lse)`` when ``return_lse=True``.
    """
    _require_sm100_cuda(q, "gated_fixed_region_attention_paged_decode")
    if torch.is_grad_enabled() and any(
        isinstance(t, torch.Tensor) and t.requires_grad for t in (q, k_cache, v_cache, gate)
    ):
        raise RuntimeError(
            "gated_fixed_region_attention_paged_decode is a forward-only paged KV primitive"
        )
    if int(region_size) not in (256, 512):
        raise ValueError(f"region_size must be 256 or 512, got {region_size}")
    if int(max_kv_len) <= 0:
        raise ValueError(f"max_kv_len must be positive, got {max_kv_len}")
    if (
        not isinstance(gate, torch.Tensor)
        or gate.device != q.device
        or q.dtype is not torch.bfloat16
        or gate.dtype is not torch.bfloat16
        or gate.shape != q.shape
    ):
        raise ValueError(
            f"Expected matching bfloat16 q and gate on one device, got q={tuple(q.shape)} ({q.dtype}) "
            f"gate={getattr(gate, 'shape', type(gate))} ({getattr(gate, 'dtype', None)})"
        )
    was_3d = q.ndim == 3
    if was_3d:
        if tuple(q.shape[1:]) != (16, 256):
            raise ValueError(f"Expected 3D q [B, 16, 256], got {tuple(q.shape)}")
        q_4d = _ensure_16b_aligned_bf16(q).unsqueeze(1)
        g_4d = _ensure_16b_aligned_bf16(gate).unsqueeze(1)
    elif q.ndim == 4 and tuple(q.shape[2:]) == (16, 256) and int(q.shape[1]) >= 1:
        q_4d = _ensure_16b_aligned_bf16(q)
        g_4d = _ensure_16b_aligned_bf16(gate)
    else:
        raise ValueError(
            f"Expected q [B, 16, 256] or [B, Q_len, 16, 256], got {tuple(q.shape)}"
        )

    batch, q_len = int(q_4d.shape[0]), int(q_4d.shape[1])
    if (
        not isinstance(k_cache, torch.Tensor)
        or not isinstance(v_cache, torch.Tensor)
        or k_cache.device != q.device
        or v_cache.device != q.device
        or k_cache.shape != v_cache.shape
        or k_cache.ndim != 4
        or int(k_cache.shape[1]) not in (64, 128)
        or tuple(k_cache.shape[2:]) != (2, 256)
        or k_cache.dtype is not torch.bfloat16
        or v_cache.dtype is not torch.bfloat16
    ):
        raise ValueError(
            f"Expected bfloat16 paged k_cache/v_cache [num_blocks, 64|128, 2, 256] on q.device, "
            f"got {getattr(k_cache, 'shape', type(k_cache))}"
        )
    if (
        not isinstance(page_table, torch.Tensor)
        or not isinstance(seqused_k, torch.Tensor)
        or page_table.device != q.device
        or seqused_k.device != q.device
        or page_table.dtype not in (torch.int32, torch.int64)
        or seqused_k.dtype not in (torch.int32, torch.int64)
    ):
        raise ValueError("page_table and seqused_k must be int32/int64 tensors on q.device")
    pt_c = (
        page_table
        if (page_table.dtype is torch.int32 and page_table.is_contiguous())
        else page_table.to(torch.int32).contiguous()
    )
    seq_k = (
        seqused_k
        if (seqused_k.dtype is torch.int32 and seqused_k.is_contiguous())
        else seqused_k.to(torch.int32).contiguous()
    )
    if pt_c.ndim != 2 or int(pt_c.shape[0]) != batch or seq_k.shape != (batch,):
        raise ValueError(
            f"page_table {tuple(pt_c.shape)} and seqused_k {tuple(seq_k.shape)} must match batch={batch}"
        )

    if q_len > 1:
        from invariant_kernel.kernels.qwen35.fa4.runtime import Config, run_varlen_paged_virtual

        cu_q = torch.arange(0, (batch + 1) * q_len, q_len, dtype=torch.int32, device=q.device)
        out_3d = torch.empty((batch * q_len, 16, 256), dtype=torch.bfloat16, device=q.device)
        lse_2d = torch.empty((batch * q_len, 16), dtype=torch.float32, device=q.device)
        run_varlen_paged_virtual(
            q_4d.view(batch * q_len, 16, 256),
            k_cache,
            v_cache,
            cu_q,
            seq_k,
            pt_c,
            output=out_3d,
            lse=lse_2d,
            gate=g_4d.view(batch * q_len, 16, 256),
            config=Config(region_size=int(region_size)),
        )
        out_ret = out_3d.view(batch, q_len, 16, 256)
        return (out_ret, lse_2d.view(batch, q_len, 16)) if return_lse else out_ret

    out_4d = torch.empty_like(q_4d)
    lse_2d = torch.empty((batch, 16), dtype=torch.float32, device=q.device)
    from invariant_kernel.kernels.qwen35.fa4.decode_sm100 import run_sm100_decode

    run_sm100_decode(
        q_4d,
        k_cache,
        v_cache,
        g_4d,
        out_4d,
        lse_2d,
        pt_c,
        seq_k,
        capacity=int(max_kv_len),
        region=int(region_size),
        workspace=workspace,
    )
    out_ret = out_4d.squeeze(1) if was_3d else out_4d
    lse_ret = lse_2d if was_3d else lse_2d.unsqueeze(1)
    return (out_ret, lse_ret) if return_lse else out_ret


class _AbsorbedSparseMlaWithLseFn(torch.autograd.Function):
    @staticmethod
    def forward(
        ctx: Any,
        q_nope: torch.Tensor,
        q_pe: torch.Tensor,
        kv_latent: torch.Tensor,
        topk_indices: torch.Tensor,
        sm_scale: float,
        cu_seqlens_q: torch.Tensor | None,
        cu_seqlens_k: torch.Tensor | None,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        ctx.set_materialize_grads(False)
        out, lse = glm5_sparse_mla_forward_contiguous(
            q_nope,
            q_pe,
            kv_latent,
            topk_indices,
            sm_scale,
            cu_seqlens_q=cu_seqlens_q,
            cu_seqlens_k=cu_seqlens_k,
            return_lse=True,
        )
        empty_i32 = torch.empty(0, device=q_nope.device, dtype=torch.int32)
        ctx.save_for_backward(
            q_nope,
            q_pe,
            kv_latent,
            topk_indices,
            out,
            lse,
            cu_seqlens_q if cu_seqlens_q is not None else empty_i32,
            cu_seqlens_k if cu_seqlens_k is not None else empty_i32,
        )
        ctx.sm_scale = float(sm_scale)
        ctx.has_cu_q = cu_seqlens_q is not None
        ctx.has_cu_k = cu_seqlens_k is not None
        ctx.kv_was_3d = kv_latent.ndim == 3
        lse_out = lse
        ctx.mark_non_differentiable(lse_out)
        return out, lse_out

    @staticmethod
    def backward(
        ctx: Any,
        grad_out: torch.Tensor | None,
        _grad_lse: torch.Tensor | None,
    ) -> tuple[torch.Tensor | None, ...]:
        if grad_out is None:
            return (None,) * 7
        return _Glm5SparseMlaAutogradFn.backward(ctx, grad_out)


def absorbed_sparse_mla(
    q_nope: torch.Tensor,
    q_pe: torch.Tensor,
    kv_latent: torch.Tensor,
    topk_indices: torch.Tensor,
    *,
    sm_scale: float,
    cu_seqlens_q: torch.Tensor | None = None,
    cu_seqlens_k: torch.Tensor | None = None,
    return_lse: bool = False,
) -> torch.Tensor | tuple[torch.Tensor, torch.Tensor]:
    """Autograd-enabled SM100 Absorbed Sparse Multi-Head Latent Attention (`D_qk=576, D_v=512`).

    Computes sparse causal MLA directly over the compressed ``kv_latent [T_kv, 576]`` (`512`
    latent + `64` RoPE) gathered by ``topk_indices [T_q, K_top]`` for **any head count
    ``H >= 1``**, with ``0-ULP`` forward parity against :func:`absorbed_sparse_mla_paged`.
    Backward uses SM100 cuDNN FE DSA backward when eligible (`H in {16, 32, 64, 96, 128}`) and
    falls back cleanly to a memory-bounded Triton sparse VJP otherwise.

    Args:
        q_nope: Absorbed query content ``[T_q, H, 512]`` in ``torch.bfloat16`` on SM100.
        q_pe: Query RoPE slice ``[T_q, H, 64]`` in ``torch.bfloat16``.
        kv_latent: Compressed KV latent + K-RoPE ``[T_kv, 576]`` (or ``[T_kv, 1, 576]``) BF16.
        topk_indices: Selected KV indices ``[T_q, K_top]`` in ``torch.int32`` (``-1`` for masked).
        sm_scale: Softmax scale factor (e.g. ``head_dim**-0.5``).
        cu_seqlens_q: Optional cumulative query offsets ``[N + 1]`` in ``torch.int32`` when
            ``topk_indices`` are document-local offsets.
        cu_seqlens_k: Optional cumulative KV offsets ``[N + 1]`` in ``torch.int32``.
        return_lse: When ``True``, returns ``(out, lse)`` with natural-log ``lse`` (returned as
            non-differentiable diagnostic/merge metadata with ``lse.requires_grad == False``).

    Returns:
        ``out [T_q, H, 512]`` BF16, or ``(out, lse)`` when ``return_lse=True``. Autograd is
        supported for ``(q_nope, q_pe, kv_latent)`` through ``out`` (``lse`` is non-differentiable).
    """
    _require_sm100_cuda(q_nope, "absorbed_sparse_mla")
    needs_grad = torch.is_grad_enabled() and (
        q_nope.requires_grad or q_pe.requires_grad or kv_latent.requires_grad
    )
    if not needs_grad:
        return glm5_sparse_mla_forward_contiguous(
            q_nope,
            q_pe,
            kv_latent,
            topk_indices,
            float(sm_scale),
            cu_seqlens_q=cu_seqlens_q,
            cu_seqlens_k=cu_seqlens_k,
            return_lse=bool(return_lse),
        )
    if return_lse:
        return _AbsorbedSparseMlaWithLseFn.apply(
            q_nope,
            q_pe,
            kv_latent,
            topk_indices,
            float(sm_scale),
            cu_seqlens_q,
            cu_seqlens_k,
        )
    return glm5_sparse_mla_autograd(
        q_nope,
        q_pe,
        kv_latent,
        topk_indices,
        float(sm_scale),
        cu_seqlens_q=cu_seqlens_q,
        cu_seqlens_k=cu_seqlens_k,
    )


def absorbed_sparse_mla_paged(
    q_nope: torch.Tensor,
    q_pe: torch.Tensor,
    kv_cache: torch.Tensor,
    block_table: torch.Tensor,
    seq_lens: torch.Tensor,
    topk_indices: torch.Tensor,
    *,
    sm_scale: float,
    query_start_loc: torch.Tensor | None = None,
    return_lse: bool = False,
) -> torch.Tensor | tuple[torch.Tensor, torch.Tensor]:
    """Paged-KV SM100 Absorbed Sparse MLA (`0-ULP` bitwise identical to :func:`absorbed_sparse_mla`).

    Forward-only inference/rollout primitive supporting single-step decode and chunked prefill.

    Args:
        q_nope: Absorbed query content ``[T_q, H, 512]`` in ``torch.bfloat16`` on SM100.
        q_pe: Query RoPE slice ``[T_q, H, 64]`` in ``torch.bfloat16``.
        kv_cache: Paged compressed KV cache ``[num_blocks, block_size, 576]`` (or 4D ``[..., 1, 576]``) BF16.
        block_table: Page table ``[B, max_blocks]`` in ``torch.int32``.
        seq_lens: Valid KV lengths ``[B]`` in ``torch.int32``.
        topk_indices: Request-local KV token indices ``[T_q, K_top]`` in ``torch.int32``.
        sm_scale: Softmax scale factor.
        query_start_loc: Optional cumulative query offsets ``[B + 1]`` in ``torch.int32``
            (defaults to ``1`` query token per request when ``T_q == B``).
        return_lse: When ``True``, returns ``(out, lse)``.

    Returns:
        ``out [T_q, H, 512]`` BF16, or ``(out, lse)`` when ``return_lse=True``.
    """
    _require_sm100_cuda(q_nope, "absorbed_sparse_mla_paged")
    if torch.is_grad_enabled() and any(
        isinstance(t, torch.Tensor) and t.requires_grad for t in (q_nope, q_pe, kv_cache)
    ):
        raise RuntimeError(
            "absorbed_sparse_mla_paged is a forward-only paged KV primitive; "
            "use absorbed_sparse_mla for autograd training"
        )
    return glm5_sparse_mla_forward_paged(
        q_nope,
        q_pe,
        kv_cache,
        block_table,
        seq_lens,
        topk_indices,
        float(sm_scale),
        query_start_loc=query_start_loc,
        return_lse=bool(return_lse),
    )


def mla_absorb_q(q_nope: torch.Tensor, w_uk: torch.Tensor) -> torch.Tensor:
    """Batch-invariant SM100 batched BF16 query absorption ``[T, H, D_q] x [H, D_q, D_latent] -> [T, H, D_latent]``.

    Both ``q_nope [T, H, D_q]`` and ``w_uk [H, D_q, D_latent]`` must be ``torch.bfloat16`` on
    SM100 CUDA. Autograd-enabled helper pairing with :func:`absorbed_sparse_mla`.
    """
    _require_sm100_cuda(q_nope, "mla_absorb_q")
    return glm5_mla_absorb_q(q_nope, w_uk)


def mla_project_v(attn_out: torch.Tensor, w_uv: torch.Tensor) -> torch.Tensor:
    """Batch-invariant SM100 batched BF16 latent-value projection ``[T, H, D_latent] x [H, D_latent, D_v] -> [T, H, D_v]``.

    Both ``attn_out [T, H, D_latent]`` and ``w_uv [H, D_latent, D_v]`` must be ``torch.bfloat16``
    on SM100 CUDA. Autograd-enabled helper pairing with :func:`absorbed_sparse_mla`.
    """
    _require_sm100_cuda(attn_out, "mla_project_v")
    return glm5_mla_project_v(attn_out, w_uv)


__all__ = [
    "absorbed_sparse_mla",
    "absorbed_sparse_mla_paged",
    "fixed_region_attention_varlen",
    "gated_fixed_region_attention_paged_decode",
    "gated_fixed_region_attention_paged_prefill",
    "gated_fixed_region_attention_varlen",
    "mla_absorb_q",
    "mla_project_v",
]
