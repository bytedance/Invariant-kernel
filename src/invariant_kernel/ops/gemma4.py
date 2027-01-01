# Copyright (c) 2026 ByteDance Ltd. and/or its affiliates
# SPDX-License-Identifier: MIT

"""Tier-2 SM100 0-ULP model-specialized primitives for Gemma 4 (SWA, D=512 FA4, GeGLU MoE)."""

from __future__ import annotations

from typing import Any

import torch

from invariant_kernel.attention_config import (
    get_gemma4_full_attention_region_size,
)
from invariant_kernel.kernels.gemma4.gated_gelu import gemma4_gated_gelu
from invariant_kernel.kernels.gemma4.moe.backward import gemma4_moe_route_vjp
from invariant_kernel.kernels.gemma4.moe.moe import gemma4_26b_a4b_complete_expert_forward
from invariant_kernel.kernels.gemma4.moe.routing import gemma4_26b_a4b_routing_forward
from invariant_kernel.kernels.gemma4.swa.fa4 import (
    gemma4_swa_fa4_contiguous_forward,
    gemma4_swa_fa4_paged_forward,
    gemma4_swa_fa4_varlen_forward,
)
from invariant_kernel.ops._validation import (
    _ensure_16b_aligned_bf16,
    _require_sm100_cuda,
)


class _Gemma4SwaVarlenFn(torch.autograd.Function):
    @staticmethod
    def forward(
        ctx: Any,
        q: torch.Tensor,
        k: torch.Tensor,
        v: torch.Tensor,
        cu_seqlens: torch.Tensor,
        max_seqlen: int,
        return_lse: bool,
    ) -> torch.Tensor | tuple[torch.Tensor, torch.Tensor]:
        ctx.set_materialize_grads(False)
        q_c = _ensure_16b_aligned_bf16(q.detach())
        k_c = _ensure_16b_aligned_bf16(k.detach())
        v_c = _ensure_16b_aligned_bf16(v.detach())
        cu_c = cu_seqlens if cu_seqlens.is_contiguous() else cu_seqlens.contiguous()
        out, lse = gemma4_swa_fa4_varlen_forward(
            q_c,
            k_c,
            v_c,
            cu_seqlens=cu_c,
            max_query_len=int(max_seqlen),
        )
        ctx.save_for_backward(q_c, k_c, v_c, out.detach(), lse, cu_c)
        ctx.max_seqlen = int(max_seqlen)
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
        needs = (
            bool(ctx.needs_input_grad[0]),
            bool(ctx.needs_input_grad[1]),
            bool(ctx.needs_input_grad[2]),
        )
        if grad_out is None or not any(needs):
            return (None,) * 6
        q_c, k_c, v_c, out_c, lse, cu_c = ctx.saved_tensors
        if int(q_c.shape[0]) == 0:
            return (
                torch.zeros_like(q_c) if needs[0] else None,
                torch.zeros_like(k_c) if needs[1] else None,
                torch.zeros_like(v_c) if needs[2] else None,
                None,
                None,
                None,
            )
        do_c = _ensure_16b_aligned_bf16(grad_out)
        q_bhnd = q_c.unsqueeze(0).transpose(1, 2)
        k_bhnd = k_c.unsqueeze(0).transpose(1, 2)
        v_bhnd = v_c.unsqueeze(0).transpose(1, 2)
        o_bhnd = out_c.unsqueeze(0).transpose(1, 2)
        do_bhnd = do_c.unsqueeze(0).transpose(1, 2)
        lse_bht = lse.transpose(0, 1).unsqueeze(0).contiguous()
        from invariant_kernel.kernels.gemma4.swa.backward_cute import (
            gemma4_swa_backward_cute_varlen,
        )

        dq_bhnd, dk_bhnd, dv_bhnd = gemma4_swa_backward_cute_varlen(
            q_bhnd,
            k_bhnd,
            v_bhnd,
            o_bhnd,
            lse_bht,
            do_bhnd,
            cu_c,
            cu_c,
            ctx.max_seqlen,
            ctx.max_seqlen,
        )
        return (
            dq_bhnd.squeeze(0).transpose(0, 1).contiguous() if needs[0] else None,
            dk_bhnd.squeeze(0).transpose(0, 1).contiguous() if needs[1] else None,
            dv_bhnd.squeeze(0).transpose(0, 1).contiguous() if needs[2] else None,
            None,
            None,
            None,
        )


def swa_attention_varlen(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    cu_seqlens: torch.Tensor,
    *,
    max_seqlen: int | None = None,
    return_lse: bool = False,
) -> torch.Tensor | tuple[torch.Tensor, torch.Tensor]:
    """Autograd-enabled SM100 Gemma 4 Sliding-Window (`W=1024, R=128`) varlen attention.

    Geometry: ``16`` query heads, ``8`` KV heads (`GQA=2`), ``head_dim=256``, pre-scaled ``scale=1.0``.

    Args:
        q: Packed query tensor ``[T, 16, 256]`` in ``torch.bfloat16`` on SM100 CUDA (pre-scaled).
        k: Packed key tensor ``[T, 8, 256]`` in ``torch.bfloat16``.
        v: Packed value tensor ``[T, 8, 256]`` in ``torch.bfloat16``.
        cu_seqlens: Cumulative sequence lengths ``[B + 1]`` in ``torch.int32`` on device.
        max_seqlen: Optional maximum sequence length in ``cu_seqlens``. When ``None``, computed
            via a device-to-host ``.item()`` sync; pass an explicit integer when capturing CUDA
            Graphs.
        return_lse: When ``True``, returns ``(out, lse)`` with natural-log ``lse [T, 16]`` FP32
            (non-differentiable diagnostic/merge metadata with ``lse.requires_grad == False``).

    Returns:
        ``out [T, 16, 256]`` BF16, or ``(out, lse)`` when ``return_lse=True``. Autograd is
        supported for ``(q, k, v)`` through ``out`` (``lse`` is non-differentiable).
    """
    _require_sm100_cuda(q, "gemma4.swa_attention_varlen")
    if q.ndim != 3 or tuple(q.shape[1:]) != (16, 256) or q.dtype is not torch.bfloat16:
        raise ValueError(f"Expected bfloat16 q [T, 16, 256], got {tuple(q.shape)} ({q.dtype})")
    t_len = int(q.shape[0])
    if (
        not isinstance(k, torch.Tensor)
        or not isinstance(v, torch.Tensor)
        or k.shape != (t_len, 8, 256)
        or v.shape != (t_len, 8, 256)
        or k.dtype is not torch.bfloat16
        or v.dtype is not torch.bfloat16
        or k.device != q.device
        or v.device != q.device
    ):
        raise ValueError("Expected bfloat16 k/v [T, 8, 256] on q.device")
    if (
        not isinstance(cu_seqlens, torch.Tensor)
        or cu_seqlens.device != q.device
        or cu_seqlens.ndim != 1
        or int(cu_seqlens.numel()) < 2
        or cu_seqlens.dtype not in (torch.int32, torch.int64)
    ):
        raise ValueError("cu_seqlens must be 1D int32/int64 [B + 1] on q.device")
    cu_i32 = cu_seqlens if cu_seqlens.dtype is torch.int32 else cu_seqlens.to(torch.int32)
    resolved_max = (
        int(max_seqlen)
        if max_seqlen is not None
        else max(1, int((cu_i32[1:] - cu_i32[:-1]).max().item()))
    )
    if torch.is_grad_enabled() and (q.requires_grad or k.requires_grad or v.requires_grad):
        return _Gemma4SwaVarlenFn.apply(q, k, v, cu_i32, resolved_max, bool(return_lse))
    out, lse = gemma4_swa_fa4_varlen_forward(
        _ensure_16b_aligned_bf16(q),
        _ensure_16b_aligned_bf16(k),
        _ensure_16b_aligned_bf16(v),
        cu_seqlens=cu_i32 if cu_i32.is_contiguous() else cu_i32.contiguous(),
        max_query_len=resolved_max,
    )
    return (out, lse) if return_lse else out


class _Gemma4SwaContigFn(torch.autograd.Function):
    @staticmethod
    def forward(
        ctx: Any,
        q: torch.Tensor,
        k: torch.Tensor,
        v: torch.Tensor,
        return_lse: bool,
    ) -> torch.Tensor | tuple[torch.Tensor, torch.Tensor]:
        ctx.set_materialize_grads(False)
        q_c = _ensure_16b_aligned_bf16(q.detach())
        k_c = _ensure_16b_aligned_bf16(k.detach())
        v_c = _ensure_16b_aligned_bf16(v.detach())
        b_sz, s_len = int(q_c.shape[0]), int(q_c.shape[1])
        out_bshd = torch.empty_like(q_c)
        lse_bhs = torch.empty((b_sz, 16, s_len), dtype=torch.float32, device=q_c.device)
        gemma4_swa_fa4_contiguous_forward(
            q_c.transpose(1, 2),
            k_c.transpose(1, 2),
            v_c.transpose(1, 2),
            output=out_bshd.transpose(1, 2),
            lse=lse_bhs,
        )
        ctx.save_for_backward(q_c, k_c, v_c, out_bshd.detach(), lse_bhs)
        ctx.seq_len = s_len
        if return_lse:
            lse_out = lse_bhs.transpose(1, 2).contiguous()
            ctx.mark_non_differentiable(lse_out)
            return out_bshd, lse_out
        return out_bshd

    @staticmethod
    def backward(
        ctx: Any,
        *grad_outputs: torch.Tensor | None,
    ) -> tuple[torch.Tensor | None, ...]:
        grad_out = grad_outputs[0]
        needs = (
            bool(ctx.needs_input_grad[0]),
            bool(ctx.needs_input_grad[1]),
            bool(ctx.needs_input_grad[2]),
        )
        if grad_out is None or not any(needs):
            return None, None, None, None
        q_c, k_c, v_c, out_bshd, lse_bhs = ctx.saved_tensors
        do_c = _ensure_16b_aligned_bf16(grad_out)
        if ctx.seq_len < 16:
            with torch.enable_grad():
                qr = q_c.detach().float().requires_grad_(True)
                kr = k_c.detach().float().requires_grad_(True)
                vr = v_c.detach().float().requires_grad_(True)
                ke = kr.repeat_interleave(2, dim=2)
                ve = vr.repeat_interleave(2, dim=2)
                idx = torch.arange(ctx.seq_len, device=q_c.device)
                mask = (idx[None, :] <= idx[:, None]) & ((idx[:, None] - idx[None, :]) < 1024)
                scores = torch.einsum("bshd,bthd->bhst", qr, ke).masked_fill(~mask, float("-inf"))
                probs = torch.softmax(scores, dim=-1)
                ref_out = torch.einsum("bhst,bthd->bshd", probs, ve)
                dq, dk, dv = torch.autograd.grad(ref_out, (qr, kr, vr), do_c.float())
            return (
                dq.to(torch.bfloat16) if needs[0] else None,
                dk.to(torch.bfloat16) if needs[1] else None,
                dv.to(torch.bfloat16) if needs[2] else None,
                None,
            )
        from invariant_kernel.kernels.gemma4.swa.backward_cute import gemma4_swa_backward_cute

        dq_bhnd, dk_bhnd, dv_bhnd = gemma4_swa_backward_cute(
            q_c.transpose(1, 2),
            k_c.transpose(1, 2),
            v_c.transpose(1, 2),
            out_bshd.transpose(1, 2),
            lse_bhs,
            do_c.transpose(1, 2),
        )
        return (
            dq_bhnd.transpose(1, 2).contiguous() if needs[0] else None,
            dk_bhnd.transpose(1, 2).contiguous() if needs[1] else None,
            dv_bhnd.transpose(1, 2).contiguous() if needs[2] else None,
            None,
        )


def swa_attention_contiguous(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    *,
    return_lse: bool = False,
) -> torch.Tensor | tuple[torch.Tensor, torch.Tensor]:
    """Autograd-enabled SM100 Gemma 4 Sliding-Window (`W=1024, R=128`) dense contiguous attention.

    Args:
        q: Query tensor ``[B, S, 16, 256]`` in ``torch.bfloat16`` on SM100 CUDA (pre-scaled).
        k: Key tensor ``[B, S, 8, 256]`` in ``torch.bfloat16``.
        v: Value tensor ``[B, S, 8, 256]`` in ``torch.bfloat16``.
        return_lse: When ``True``, returns ``(out, lse)`` with natural-log ``lse [B, S, 16]``
            FP32 (non-differentiable diagnostic/merge metadata with ``lse.requires_grad == False``).

    Returns:
        ``out [B, S, 16, 256]`` BF16, or ``(out, lse)`` when ``return_lse=True``. Autograd is
        supported for ``(q, k, v)`` through ``out`` (``lse`` is non-differentiable).
    """
    _require_sm100_cuda(q, "gemma4.swa_attention_contiguous")
    if q.ndim != 4 or tuple(q.shape[2:]) != (16, 256) or q.dtype is not torch.bfloat16:
        raise ValueError(f"Expected bfloat16 q [B, S, 16, 256], got {tuple(q.shape)} ({q.dtype})")
    b_sz, s_len = int(q.shape[0]), int(q.shape[1])
    if (
        not isinstance(k, torch.Tensor)
        or not isinstance(v, torch.Tensor)
        or k.shape != (b_sz, s_len, 8, 256)
        or v.shape != (b_sz, s_len, 8, 256)
        or k.dtype is not torch.bfloat16
        or v.dtype is not torch.bfloat16
        or k.device != q.device
        or v.device != q.device
    ):
        raise ValueError("Expected bfloat16 k/v [B, S, 8, 256] on q.device")
    if torch.is_grad_enabled() and (q.requires_grad or k.requires_grad or v.requires_grad):
        return _Gemma4SwaContigFn.apply(q, k, v, bool(return_lse))
    q_c = _ensure_16b_aligned_bf16(q)
    k_c = _ensure_16b_aligned_bf16(k)
    v_c = _ensure_16b_aligned_bf16(v)
    out_bshd = torch.empty_like(q_c)
    lse_bhs = torch.empty((b_sz, 16, s_len), dtype=torch.float32, device=q_c.device)
    gemma4_swa_fa4_contiguous_forward(
        q_c.transpose(1, 2),
        k_c.transpose(1, 2),
        v_c.transpose(1, 2),
        output=out_bshd.transpose(1, 2),
        lse=lse_bhs,
    )
    if return_lse:
        return out_bshd, lse_bhs.transpose(1, 2).contiguous()
    return out_bshd


def swa_attention_paged(
    q: torch.Tensor,
    k_cache: torch.Tensor,
    v_cache: torch.Tensor,
    *,
    query_start_loc: torch.Tensor,
    seq_lens: torch.Tensor,
    block_table: torch.Tensor,
    max_query_len: int | None = None,
    return_lse: bool = False,
) -> torch.Tensor | tuple[torch.Tensor, torch.Tensor]:
    """Paged-KV SM100 Gemma 4 Sliding-Window (`W=1024, R=128, page_size=16`) attention.

    Forward-only rollout primitive (`0-ULP` bitwise identical to :func:`swa_attention_varlen`
    and :func:`swa_attention_contiguous`).

    Args:
        q: Packed query tokens ``[T, 16, 256]`` in ``torch.bfloat16`` on SM100 CUDA (pre-scaled).
        k_cache: Paged key cache ``[num_blocks, 16, 8, 256]`` in ``torch.bfloat16``.
        v_cache: Paged value cache ``[num_blocks, 16, 8, 256]`` in ``torch.bfloat16``.
        query_start_loc: Cumulative query offsets ``[B + 1]`` in ``torch.int32``.
        seq_lens: Total valid KV lengths ``[B]`` in ``torch.int32``.
        block_table: Page indices ``[B, max_blocks]`` in ``torch.int32``.
        max_query_len: Optional maximum query length across requests. When ``None``, computed via
            a device-to-host ``.item()`` sync; pass an explicit integer when capturing CUDA Graphs.
        return_lse: When ``True``, returns ``(out, lse)`` with ``lse [T, 16]`` FP32.

    Returns:
        ``out [T, 16, 256]`` BF16, or ``(out, lse)`` when ``return_lse=True``.
    """
    _require_sm100_cuda(q, "gemma4.swa_attention_paged")
    if torch.is_grad_enabled() and any(
        isinstance(t, torch.Tensor) and t.requires_grad for t in (q, k_cache, v_cache)
    ):
        raise RuntimeError("gemma4.swa_attention_paged is a forward-only paged KV primitive")
    if q.ndim != 3 or tuple(q.shape[1:]) != (16, 256) or q.dtype is not torch.bfloat16:
        raise ValueError(f"Expected bfloat16 q [T, 16, 256], got {tuple(q.shape)}")
    if (
        not isinstance(k_cache, torch.Tensor)
        or not isinstance(v_cache, torch.Tensor)
        or k_cache.device != q.device
        or v_cache.device != q.device
        or k_cache.ndim != 4
        or tuple(k_cache.shape[1:]) != (16, 8, 256)
        or v_cache.shape != k_cache.shape
        or k_cache.dtype is not torch.bfloat16
        or v_cache.dtype is not torch.bfloat16
    ):
        raise ValueError(
            f"Expected bfloat16 k_cache/v_cache [num_blocks, 16, 8, 256] on q.device, "
            f"got {getattr(k_cache, 'shape', type(k_cache))}"
        )
    if (
        not isinstance(query_start_loc, torch.Tensor)
        or query_start_loc.device != q.device
        or query_start_loc.ndim != 1
        or int(query_start_loc.numel()) < 2
        or query_start_loc.dtype not in (torch.int32, torch.int64)
    ):
        raise ValueError("query_start_loc must be 1D int32/int64 [B + 1] on q.device")
    num_reqs = int(query_start_loc.numel()) - 1
    if (
        not isinstance(seq_lens, torch.Tensor)
        or seq_lens.device != q.device
        or seq_lens.shape != (num_reqs,)
        or seq_lens.dtype not in (torch.int32, torch.int64)
    ):
        raise ValueError(f"seq_lens must be 1D int32/int64 [{num_reqs}] on q.device")
    if (
        not isinstance(block_table, torch.Tensor)
        or block_table.device != q.device
        or block_table.ndim != 2
        or int(block_table.shape[0]) != num_reqs
        or block_table.dtype not in (torch.int32, torch.int64)
    ):
        raise ValueError(f"block_table must be 2D int32/int64 [{num_reqs}, max_blocks] on q.device")
    qsl = query_start_loc.to(torch.int32).contiguous()
    sl = seq_lens.to(torch.int32).contiguous()
    bt = block_table.to(torch.int32).contiguous()
    resolved_max_q = (
        int(max_query_len)
        if max_query_len is not None
        else max(1, int((qsl[1:] - qsl[:-1]).max().item()))
    )
    out, lse = gemma4_swa_fa4_paged_forward(
        _ensure_16b_aligned_bf16(q),
        k_cache,
        v_cache,
        query_start_loc=qsl,
        seq_lens=sl,
        block_table=bt,
        max_query_len=resolved_max_q,
    )
    return (out, lse) if return_lse else out


class _Gemma4D512VarlenFn(torch.autograd.Function):
    @staticmethod
    def forward(
        ctx: Any,
        q: torch.Tensor,
        k: torch.Tensor,
        v: torch.Tensor,
        cu_seqlens: torch.Tensor,
        max_seqlen: int,
        region_size: int,
        return_lse: bool,
    ) -> torch.Tensor | tuple[torch.Tensor, torch.Tensor]:
        ctx.set_materialize_grads(False)
        q_c = _ensure_16b_aligned_bf16(q.detach())
        k_c = _ensure_16b_aligned_bf16(k.detach())
        v_c = _ensure_16b_aligned_bf16(v.detach())
        cu_c = cu_seqlens if cu_seqlens.is_contiguous() else cu_seqlens.contiguous()
        from invariant_kernel.kernels.gemma4.attention.fa4.runtime import (
            Config as _Gemma4D512Config,
            run_varlen_contiguous_virtual,
        )

        out = torch.empty_like(q_c)
        lse = torch.empty((int(q_c.shape[0]), 16), dtype=torch.float32, device=q_c.device)
        run_varlen_contiguous_virtual(
            q_c,
            k_c,
            v_c,
            cu_c,
            cu_c,
            output=out,
            lse=lse,
            config=_Gemma4D512Config(region_size=int(region_size)),
        )
        ctx.save_for_backward(q_c, k_c, v_c, out.detach(), lse, cu_c)
        ctx.max_seqlen = int(max_seqlen)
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
        needs = (
            bool(ctx.needs_input_grad[0]),
            bool(ctx.needs_input_grad[1]),
            bool(ctx.needs_input_grad[2]),
        )
        if grad_out is None or not any(needs):
            return (None,) * 7
        q_c, k_c, v_c, out_c, lse, cu_c = ctx.saved_tensors
        if int(q_c.shape[0]) == 0:
            return (
                torch.zeros_like(q_c) if needs[0] else None,
                torch.zeros_like(k_c) if needs[1] else None,
                torch.zeros_like(v_c) if needs[2] else None,
                None,
                None,
                None,
                None,
            )
        from invariant_kernel.kernels.gemma4.attention.bwd_sm100 import (
            gemma4_d512_backward_sm100_varlen,
        )

        do_c = _ensure_16b_aligned_bf16(grad_out)
        dq_bhnd, dk_bhnd, dv_bhnd = gemma4_d512_backward_sm100_varlen(
            q_c.unsqueeze(0).transpose(1, 2),
            k_c.unsqueeze(0).transpose(1, 2),
            v_c.unsqueeze(0).transpose(1, 2),
            out_c.unsqueeze(0).transpose(1, 2),
            lse.transpose(0, 1).unsqueeze(0).contiguous(),
            do_c.unsqueeze(0).transpose(1, 2),
            cu_c,
            cu_c,
            ctx.max_seqlen,
            ctx.max_seqlen,
            scale=1.0,
        )
        return (
            dq_bhnd.squeeze(0).transpose(0, 1).contiguous() if needs[0] else None,
            dk_bhnd.squeeze(0).transpose(0, 1).contiguous() if needs[1] else None,
            dv_bhnd.squeeze(0).transpose(0, 1).contiguous() if needs[2] else None,
            None,
            None,
            None,
            None,
        )


def global_attention_d512_varlen(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    cu_seqlens: torch.Tensor,
    *,
    max_seqlen: int | None = None,
    region_size: int | None = None,
    return_lse: bool = False,
) -> torch.Tensor | tuple[torch.Tensor, torch.Tensor]:
    """Autograd-enabled SM100 Gemma 4 global fixed-region (`D=512, R=512`) varlen attention.

    Runs Gemma 4's ``16Q / 2KV`` (`GQA=8`, `D=512`) two-slice `PV256` virtual-split FA4 forward
    and 2-CTA SM100 CuTe DSL `D=512` backward.

    Args:
        q: Packed query tensor ``[T, 16, 512]`` in ``torch.bfloat16`` on SM100 CUDA (pre-scaled).
        k: Packed key tensor ``[T, 2, 512]`` in ``torch.bfloat16``.
        v: Packed value tensor ``[T, 2, 512]`` in ``torch.bfloat16``.
        cu_seqlens: Cumulative sequence lengths ``[B + 1]`` in ``torch.int32`` on device.
        max_seqlen: Optional maximum sequence length in ``cu_seqlens``. When ``None``, computed
            via a device-to-host ``.item()`` sync; pass an explicit integer when capturing CUDA
            Graphs.
        region_size: Optional fixed causal reduction region size in ``{256, 512}`` (defaults to
            ``get_gemma4_full_attention_region_size()`` == ``512``).
        return_lse: When ``True``, returns ``(out, lse)`` with natural-log ``lse [T, 16]`` FP32
            (non-differentiable diagnostic/merge metadata with ``lse.requires_grad == False``).

    Returns:
        ``out [T, 16, 512]`` BF16, or ``(out, lse)`` when ``return_lse=True``. Autograd is
        supported for ``(q, k, v)`` through ``out`` (``lse`` is non-differentiable).
    """
    _require_sm100_cuda(q, "gemma4.global_attention_d512_varlen")
    resolved_region = get_gemma4_full_attention_region_size(region_size)
    if q.ndim != 3 or tuple(q.shape[1:]) != (16, 512) or q.dtype is not torch.bfloat16:
        raise ValueError(f"Expected bfloat16 q [T, 16, 512], got {tuple(q.shape)} ({q.dtype})")
    t_len = int(q.shape[0])
    if (
        not isinstance(k, torch.Tensor)
        or not isinstance(v, torch.Tensor)
        or k.shape != (t_len, 2, 512)
        or v.shape != (t_len, 2, 512)
        or k.dtype is not torch.bfloat16
        or v.dtype is not torch.bfloat16
        or k.device != q.device
        or v.device != q.device
    ):
        raise ValueError("Expected bfloat16 k/v [T, 2, 512] on q.device")
    if (
        not isinstance(cu_seqlens, torch.Tensor)
        or cu_seqlens.device != q.device
        or cu_seqlens.ndim != 1
        or int(cu_seqlens.numel()) < 2
        or cu_seqlens.dtype not in (torch.int32, torch.int64)
    ):
        raise ValueError("cu_seqlens must be 1D int32/int64 [B + 1] on q.device")
    cu_i32 = cu_seqlens.to(torch.int32).contiguous()
    resolved_max = (
        int(max_seqlen)
        if max_seqlen is not None
        else max(1, int((cu_i32[1:] - cu_i32[:-1]).max().item()))
    )
    if torch.is_grad_enabled() and (q.requires_grad or k.requires_grad or v.requires_grad):
        return _Gemma4D512VarlenFn.apply(
            q, k, v, cu_i32, resolved_max, resolved_region, bool(return_lse)
        )
    from invariant_kernel.kernels.gemma4.attention.fa4.runtime import (
        Config as _Gemma4D512Config,
        run_varlen_contiguous_virtual,
    )

    q_c = _ensure_16b_aligned_bf16(q)
    k_c = _ensure_16b_aligned_bf16(k)
    v_c = _ensure_16b_aligned_bf16(v)
    out = torch.empty_like(q_c)
    lse = torch.empty((t_len, 16), dtype=torch.float32, device=q_c.device)
    run_varlen_contiguous_virtual(
        q_c,
        k_c,
        v_c,
        cu_i32,
        cu_i32,
        output=out,
        lse=lse,
        config=_Gemma4D512Config(region_size=resolved_region),
    )
    return (out, lse) if return_lse else out


def global_attention_d512_paged(
    q: torch.Tensor,
    k_cache: torch.Tensor,
    v_cache: torch.Tensor,
    cu_seqlens_q: torch.Tensor,
    seqused_k: torch.Tensor,
    page_table: torch.Tensor,
    *,
    region_size: int | None = None,
    return_lse: bool = False,
) -> torch.Tensor | tuple[torch.Tensor, torch.Tensor]:
    """Paged-KV SM100 Gemma 4 global fixed-region (`D=512, R=512`) attention.

    Forward-only rollout primitive (`0-ULP` bitwise identical to
    :func:`global_attention_d512_varlen`).

    Args:
        q: Packed query tokens ``[T, 16, 512]`` in ``torch.bfloat16`` on SM100 CUDA (pre-scaled).
        k_cache: Paged key cache ``[num_blocks, page_size, 2, 512]`` BF16.
        v_cache: Paged value cache ``[num_blocks, page_size, 2, 512]`` BF16.
        cu_seqlens_q: Cumulative query offsets ``[B + 1]`` in ``torch.int32``.
        seqused_k: Total valid KV lengths ``[B]`` in ``torch.int32``.
        page_table: Block indices ``[B, max_pages]`` in ``torch.int32``.
        region_size: Optional fixed causal reduction region size in ``{256, 512}`` (defaults to
            ``get_gemma4_full_attention_region_size()`` == ``512``).
        return_lse: When ``True``, returns ``(out, lse)`` with ``lse [T, 16]`` FP32.

    Returns:
        ``out [T, 16, 512]`` BF16, or ``(out, lse)`` when ``return_lse=True``.
    """
    _require_sm100_cuda(q, "gemma4.global_attention_d512_paged")
    if torch.is_grad_enabled() and any(
        isinstance(t, torch.Tensor) and t.requires_grad for t in (q, k_cache, v_cache)
    ):
        raise RuntimeError("gemma4.global_attention_d512_paged is a forward-only paged KV primitive")
    resolved_region = get_gemma4_full_attention_region_size(region_size)
    if q.ndim != 3 or tuple(q.shape[1:]) != (16, 512) or q.dtype is not torch.bfloat16:
        raise ValueError(f"Expected bfloat16 q [T, 16, 512], got {tuple(q.shape)} ({q.dtype})")
    if (
        not isinstance(k_cache, torch.Tensor)
        or not isinstance(v_cache, torch.Tensor)
        or k_cache.device != q.device
        or v_cache.device != q.device
        or k_cache.ndim != 4
        or v_cache.shape != k_cache.shape
        or tuple(k_cache.shape[2:]) != (2, 512)
        or k_cache.dtype is not torch.bfloat16
        or v_cache.dtype is not torch.bfloat16
    ):
        raise ValueError(
            "Expected bfloat16 k_cache/v_cache [num_blocks, page_size, 2, 512] on q.device"
        )
    if (
        not isinstance(cu_seqlens_q, torch.Tensor)
        or cu_seqlens_q.device != q.device
        or cu_seqlens_q.ndim != 1
        or int(cu_seqlens_q.numel()) < 2
        or cu_seqlens_q.dtype not in (torch.int32, torch.int64)
    ):
        raise ValueError("cu_seqlens_q must be 1D int32/int64 [B + 1] on q.device")
    num_reqs = int(cu_seqlens_q.numel()) - 1
    if (
        not isinstance(seqused_k, torch.Tensor)
        or seqused_k.device != q.device
        or seqused_k.shape != (num_reqs,)
        or seqused_k.dtype not in (torch.int32, torch.int64)
    ):
        raise ValueError(f"seqused_k must be 1D int32/int64 [{num_reqs}] on q.device")
    if (
        not isinstance(page_table, torch.Tensor)
        or page_table.device != q.device
        or page_table.ndim != 2
        or int(page_table.shape[0]) != num_reqs
        or page_table.dtype not in (torch.int32, torch.int64)
    ):
        raise ValueError(f"page_table must be 2D int32/int64 [{num_reqs}, max_pages] on q.device")
    from invariant_kernel.kernels.gemma4.attention.fa4.runtime import (
        Config as _Gemma4D512Config,
        run_varlen_paged_virtual as _run_d512_paged_virtual,
    )

    q_c = _ensure_16b_aligned_bf16(q)
    out = torch.empty_like(q_c)
    lse = torch.empty((int(q_c.shape[0]), 16), dtype=torch.float32, device=q_c.device)
    _run_d512_paged_virtual(
        q_c,
        k_cache,
        v_cache,
        cu_seqlens_q.to(torch.int32).contiguous(),
        seqused_k.to(torch.int32).contiguous(),
        page_table.to(torch.int32).contiguous(),
        output=out,
        lse=lse,
        config=_Gemma4D512Config(region_size=resolved_region),
    )
    return (out, lse) if return_lse else out


def expert_scaled_topk_routing(
    router_logits: torch.Tensor,
    per_expert_scale: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Deterministic SM100 Gemma 4 ``128``-expert ``top_k=8`` routing with per-expert scaling.

    Computes softmax over ``128`` experts in FP32, selects top ``8`` with ascending expert-ID
    tie-break, renormalizes over the ``8`` selected slots, and multiplies by
    ``per_expert_scale [128]`` (`0-ULP` across ``bs=1 == bs=N``). Forward-only discrete routing
    primitive (rejects ``requires_grad=True`` inputs under grad mode).

    Args:
        router_logits: Router logits ``[M, 128]`` in ``torch.float32`` (or ``torch.bfloat16``
            losslessly widened to ``torch.float32``) on SM100.
        per_expert_scale: Per-expert scale vector ``[128]`` in ``torch.bfloat16`` or ``torch.float32``.

    Returns:
        Tuple ``(topk_weights [M, 8] float32, topk_ids [M, 8] int32)``.
    """
    if torch.is_grad_enabled() and any(
        isinstance(t, torch.Tensor) and t.requires_grad
        for t in (router_logits, per_expert_scale)
    ):
        raise RuntimeError(
            "gemma4.expert_scaled_topk_routing is a forward-only discrete routing primitive "
            "and rejects requires_grad=True inputs; pass router_logits.detach() and "
            "per_expert_scale.detach() for discrete selection, or gather differentiable "
            "Top-K softmax weights scaled by per_expert_scale[topk_ids.long()] for training"
        )
    _require_sm100_cuda(router_logits, "gemma4.expert_scaled_topk_routing")
    logits_f32 = (
        router_logits.float() if router_logits.dtype is torch.bfloat16 else router_logits
    )
    return gemma4_26b_a4b_routing_forward(logits_f32, per_expert_scale)


class _Gemma4GeGLUMoEFn(torch.autograd.Function):
    @staticmethod
    def forward(
        ctx: Any,
        hidden_states: torch.Tensor,
        gate_up_weight: torch.Tensor,
        down_weight: torch.Tensor,
        topk_weights: torch.Tensor,
        topk_ids: torch.Tensor,
    ) -> torch.Tensor:
        input_shape = hidden_states.shape
        x_2d = hidden_states.reshape(-1, int(input_shape[-1])).contiguous()
        w13_bf16 = (
            gate_up_weight
            if (gate_up_weight.dtype is torch.bfloat16 and gate_up_weight.is_contiguous())
            else gate_up_weight.to(torch.bfloat16).contiguous()
        )
        w2_bf16 = (
            down_weight
            if (down_weight.dtype is torch.bfloat16 and down_weight.is_contiguous())
            else down_weight.to(torch.bfloat16).contiguous()
        )
        tw_2d = topk_weights.reshape(int(x_2d.shape[0]), int(topk_weights.shape[-1]))
        if tw_2d.dtype is not torch.float32 or not tw_2d.is_contiguous():
            tw_2d = tw_2d.to(torch.float32).contiguous()
        ids_2d = topk_ids.reshape(int(x_2d.shape[0]), int(topk_ids.shape[-1]))
        if ids_2d.dtype is not torch.int32 or not ids_2d.is_contiguous():
            ids_2d = ids_2d.to(torch.int32).contiguous()
        out_2d = gemma4_26b_a4b_complete_expert_forward(x_2d, w13_bf16, w2_bf16, tw_2d, ids_2d)
        ctx.save_for_backward(hidden_states, gate_up_weight, down_weight, tw_2d, ids_2d)
        ctx.weights_shape = topk_weights.shape
        ctx.weights_dtype = topk_weights.dtype
        return out_2d.view(input_shape)

    @staticmethod
    def backward(
        ctx: Any,
        grad_output: torch.Tensor,
    ) -> tuple[torch.Tensor | None, ...]:
        needs = tuple(bool(ctx.needs_input_grad[i]) for i in range(4))
        if not any(needs):
            return (None,) * 5
        hidden_states, gate_up_weight, down_weight, tw_2d, ids_2d = ctx.saved_tensors
        if hidden_states.numel() == 0:
            return (
                torch.zeros_like(hidden_states) if needs[0] else None,
                torch.zeros_like(gate_up_weight) if needs[1] else None,
                torch.zeros_like(down_weight) if needs[2] else None,
                torch.zeros(ctx.weights_shape, dtype=ctx.weights_dtype, device=hidden_states.device)
                if needs[3]
                else None,
                None,
            )
        with torch.cuda.device(hidden_states.device):
            dx, dw13, dw2, droute = gemma4_moe_route_vjp(
                (hidden_states, gate_up_weight, down_weight, tw_2d),
                needs,
                grad_output.contiguous(),
                ids_2d,
            )
        droute_out = (
            droute.to(ctx.weights_dtype).view(ctx.weights_shape)
            if (needs[3] and droute is not None)
            else None
        )
        return dx, dw13, dw2, droute_out, None


def geglu_moe(
    hidden_states: torch.Tensor,
    gate_up_weight: torch.Tensor,
    down_weight: torch.Tensor,
    topk_weights: torch.Tensor,
    topk_ids: torch.Tensor,
) -> torch.Tensor:
    """Autograd-enabled SM100 Gemma 4 ``128``-expert ``GeGLU(tanh)`` MoE (`H=2816, I=704, K=8`).

    Args:
        hidden_states: Input activations ``[M, 2816]`` (or ``[..., 2816]``) BF16 on SM100.
        gate_up_weight: Packed ``[gate; up]`` weights ``[128, 1408, 2816]`` BF16/FP32.
        down_weight: Down-projection weights ``[128, 2816, 704]`` BF16/FP32.
        topk_weights: Scaled routing weights ``[M, 8]`` (or ``[..., 8]``) FP32 (or BF16 widened to FP32).
        topk_ids: Selected expert IDs ``[M, 8]`` (or ``[..., 8]``) int32/int64.

    Returns:
        Combined expert output matching ``hidden_states.shape`` in ``torch.bfloat16``.
        Autograd is supported for ``(hidden_states, gate_up_weight, down_weight, topk_weights)``.
    """
    _require_sm100_cuda(hidden_states, "gemma4.geglu_moe")
    if hidden_states.ndim < 2 or hidden_states.dtype is not torch.bfloat16:
        raise ValueError(
            f"gemma4.geglu_moe requires >=2D bfloat16 hidden_states [..., 2816], "
            f"got {tuple(hidden_states.shape)} ({hidden_states.dtype})"
        )
    needs_grad = torch.is_grad_enabled() and (
        hidden_states.requires_grad
        or gate_up_weight.requires_grad
        or down_weight.requires_grad
        or topk_weights.requires_grad
    )
    if needs_grad:
        return _Gemma4GeGLUMoEFn.apply(
            hidden_states, gate_up_weight, down_weight, topk_weights, topk_ids
        )
    shape = hidden_states.shape
    x_2d = hidden_states.reshape(-1, int(shape[-1])).contiguous()
    w13_bf16 = (
        gate_up_weight
        if (gate_up_weight.dtype is torch.bfloat16 and gate_up_weight.is_contiguous())
        else gate_up_weight.to(torch.bfloat16).contiguous()
    )
    w2_bf16 = (
        down_weight
        if (down_weight.dtype is torch.bfloat16 and down_weight.is_contiguous())
        else down_weight.to(torch.bfloat16).contiguous()
    )
    tw_2d = topk_weights.reshape(int(x_2d.shape[0]), int(topk_weights.shape[-1])).to(torch.float32).contiguous()
    ids_2d = topk_ids.reshape(int(x_2d.shape[0]), int(topk_ids.shape[-1])).to(torch.int32).contiguous()
    return gemma4_26b_a4b_complete_expert_forward(x_2d, w13_bf16, w2_bf16, tw_2d, ids_2d).view(shape)


def gated_gelu(gate: torch.Tensor, up: torch.Tensor) -> torch.Tensor:
    """Autograd-enabled SM100 fused GeGLU(tanh) activation ``gelu(gate, approximate='tanh') * up``.

    Preserves Gemma 4's exact ATen BF16 rounding boundaries in forward and backward without
    materializing intermediate GELU tensors.

    Args:
        gate: Gate projection output ``[..., I]`` in ``torch.bfloat16`` on SM100 CUDA.
        up: Up projection output matching ``gate.shape`` in ``torch.bfloat16`` on ``gate.device``.

    Returns:
        Activated tensor matching ``gate.shape`` in ``torch.bfloat16``. Autograd is supported.
    """
    _require_sm100_cuda(gate, "gemma4.gated_gelu")
    if (
        not isinstance(up, torch.Tensor)
        or gate.dtype is not torch.bfloat16
        or up.dtype is not torch.bfloat16
        or up.device != gate.device
        or up.shape != gate.shape
    ):
        raise ValueError(
            f"gemma4.gated_gelu requires matching bfloat16 gate and up on one SM100 device, "
            f"got gate={tuple(gate.shape)} ({gate.dtype}) up={getattr(up, 'shape', type(up))} "
            f"({getattr(up, 'dtype', None)})"
        )
    g_c = gate if gate.is_contiguous() else gate.contiguous()
    u_c = up if up.is_contiguous() else up.contiguous()
    return gemma4_gated_gelu(g_c, u_c)


__all__ = [
    "expert_scaled_topk_routing",
    "gated_gelu",
    "geglu_moe",
    "global_attention_d512_paged",
    "global_attention_d512_varlen",
    "swa_attention_contiguous",
    "swa_attention_paged",
    "swa_attention_varlen",
]
