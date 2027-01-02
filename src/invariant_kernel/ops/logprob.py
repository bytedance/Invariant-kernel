# Copyright (c) 2026 ByteDance Ltd. and/or its affiliates
# SPDX-License-Identifier: MIT

"""Public SM100 0-ULP selected-token log-probability and bounded-memory chunked LM head operators."""

from __future__ import annotations

import math
from typing import Any

import torch

from invariant_kernel.kernels.common.logprob.sm100_selected import (
    launch_sm100_selected_logprobs,
    launch_sm100_tempered_selected_logprobs,
)
from invariant_kernel.kernels.common.logprob.sm100_selected_aux import (
    launch_sm100_selected_logprobs_aux,
    selected_logprob_aux_vjp_fast,
)
from invariant_kernel.kernels.common.logprob.softmax_backward import (
    selected_logprob_logits_vjp_fast,
    selected_logprob_tempered_vjp_fast,
)
from invariant_kernel.kernels.common.logprob.vocab_ops import (
    apply_softcap_bf16_inplace,
    apply_softcap_vjp_inplace,
    apply_sparse_vocab_mask,
)
from invariant_kernel.ops._validation import _require_sm100_cuda
from invariant_kernel.ops.linear import bf16_linear_2d_into


def _plan_row_chunks(rows: int, chunk_size: int) -> list[tuple[int, int]]:
    if rows <= 0:
        return []
    if chunk_size <= 0:
        raise ValueError(f"chunk_size must be positive, got {chunk_size}")
    if rows <= chunk_size:
        return [(0, rows)]
    return [(start, min(rows, start + chunk_size)) for start in range(0, rows, chunk_size)]


def _can_use_max_contiguous_4(logits_2d: torch.Tensor) -> bool:
    vocab_size = int(logits_2d.shape[1])
    return (
        logits_2d.is_contiguous()
        and (vocab_size % 4 == 0)
        and ((logits_2d.data_ptr() % 16) == 0)
    )


class _SelectedLogprobsFn(torch.autograd.Function):
    @staticmethod
    def forward(
        ctx: Any,
        logits: torch.Tensor,
        token_ids: torch.Tensor,
        temperatures: torch.Tensor | None,
    ) -> torch.Tensor:
        orig_shape = logits.shape
        vocab_size = int(orig_shape[-1])
        rows = int(logits.numel() // vocab_size)
        logits_2d = (
            logits
            if (logits.ndim == 2 and logits.is_contiguous())
            else logits.reshape(rows, vocab_size).contiguous()
        )
        ids_1d = token_ids.reshape(rows)
        if not ids_1d.is_contiguous():
            ids_1d = ids_1d.contiguous()
        out_1d = torch.empty((rows,), dtype=torch.float32, device=logits.device)
        if temperatures is None:
            launch_sm100_selected_logprobs(
                logits_2d,
                ids_1d,
                out_1d,
                num_token_ids=1,
                max_contiguous_4=_can_use_max_contiguous_4(logits_2d),
                scalar_topk=True,
            )
            ctx.has_temps = False
            ctx.save_for_backward(logits_2d, ids_1d)
        else:
            temps_1d = temperatures.reshape(rows)
            if not temps_1d.is_contiguous():
                temps_1d = temps_1d.contiguous()
            launch_sm100_tempered_selected_logprobs(
                logits_2d,
                ids_1d,
                temps_1d,
                out_1d,
            )
            ctx.has_temps = True
            ctx.save_for_backward(logits_2d, ids_1d, temps_1d)
        ctx.orig_shape = orig_shape
        return out_1d.view(orig_shape[:-1])

    @staticmethod
    def backward(
        ctx: Any,
        grad_output: torch.Tensor,
    ) -> tuple[torch.Tensor | None, None, None]:
        if not ctx.needs_input_grad[0]:
            return None, None, None
        if ctx.has_temps:
            logits_2d, ids_1d, temps_1d = ctx.saved_tensors
        else:
            logits_2d, ids_1d = ctx.saved_tensors
            temps_1d = None
        rows, vocab_size = int(logits_2d.shape[0]), int(logits_2d.shape[1])
        grad_1d = grad_output.reshape(rows)
        if grad_1d.dtype is not torch.float32 or not grad_1d.is_contiguous():
            grad_1d = grad_1d.to(dtype=torch.float32).contiguous()
        if rows > 0:
            valid = (ids_1d >= 0) & (ids_1d < vocab_size)
            safe_ids = torch.where(
                valid,
                ids_1d.to(torch.int64),
                torch.zeros((), dtype=torch.int64, device=ids_1d.device),
            )
            target_logits = logits_2d.gather(1, safe_ids.unsqueeze(1)).squeeze(1)
            valid = valid & (target_logits > float("-inf"))
            grad_1d = torch.where(valid, grad_1d, torch.zeros_like(grad_1d)).contiguous()
        if temps_1d is None:
            dlogits_2d = selected_logprob_logits_vjp_fast(logits_2d, ids_1d, grad_1d)
        else:
            dlogits_2d = selected_logprob_tempered_vjp_fast(
                logits_2d, ids_1d, grad_1d, temps_1d
            )
        return dlogits_2d.view(ctx.orig_shape), None, None


def selected_logprobs(
    logits: torch.Tensor,
    token_ids: torch.Tensor,
    *,
    temperatures: torch.Tensor | None = None,
) -> torch.Tensor:
    """Batch-invariant SM100 selected-token log-softmax over arbitrary vocabulary width ``V > 0``.

    Uses a 2-stage split-tile SM100 fastpath on ``V in {154880, 248320}`` and an exact
    1-CTA/row 1024-tile ordered FP32 scan on general ``V`` (including ``V % 16 != 0``),
    guaranteeing ``0-ULP`` forward batch invariance (``bs=1 == bs=N``).

    Args:
        logits: Unnormalized logits ``[..., V]`` (``V > 0``) in ``torch.bfloat16`` or
            ``torch.float32`` on an SM100 CUDA device.
        token_ids: Target token indices in ``torch.int32`` or ``torch.int64``. Either
            ``token_ids.shape == logits.shape[:-1]`` (1 selected label per row; supports
            autograd backward with respect to ``logits``), OR ``[rows, k]`` with 2D
            ``logits [rows, V]`` and ``temperatures=None`` (multi-k forward-only).
            Ignore sentinels ``-1`` and ``-100`` (or out-of-range / ``-inf``-masked targets)
            emit ``-inf`` in forward (so masked losses must use
            ``torch.where(token_ids >= 0, logp, 0.0)`` rather than ``logp * mask`` to avoid
            ``-inf * 0.0 == NaN``) and receive exact zero gradients in backward.
        temperatures: Optional strictly positive (``temperatures > 0``) per-row sampling
            temperatures matching ``logits.shape[:-1]`` in ``torch.float32`` or
            ``torch.bfloat16`` (non-differentiable).

    Returns:
        Selected log-probabilities in ``torch.float32`` matching ``token_ids.shape``
        (``-inf`` on sentinel ``-1`` / ``-100`` rows).
    """
    _require_sm100_cuda(logits, "selected_logprobs")
    if logits.ndim < 2 or int(logits.shape[-1]) <= 0:
        raise ValueError(
            f"selected_logprobs expects >=2D logits [..., V] with V > 0, got {tuple(logits.shape)}"
        )
    if logits.dtype not in (torch.bfloat16, torch.float32):
        raise ValueError(
            f"selected_logprobs requires logits in bfloat16 or float32, got {logits.dtype}"
        )
    if not isinstance(token_ids, torch.Tensor) or token_ids.device != logits.device:
        raise ValueError("selected_logprobs requires token_ids on the same device as logits")
    if token_ids.dtype not in (torch.int32, torch.int64):
        raise ValueError(
            f"selected_logprobs requires token_ids in int32 or int64, got {token_ids.dtype}"
        )

    lead_shape = logits.shape[:-1]
    vocab_size = int(logits.shape[-1])
    rows = int(logits.numel() // vocab_size)

    if temperatures is not None:
        if not isinstance(temperatures, torch.Tensor) or temperatures.device != logits.device:
            raise ValueError("selected_logprobs requires temperatures on the same device as logits")
        if temperatures.dtype not in (torch.float32, torch.bfloat16):
            raise ValueError(
                f"selected_logprobs requires temperatures in float32 or bfloat16, got {temperatures.dtype}"
            )
        if tuple(temperatures.shape) != tuple(lead_shape):
            raise ValueError(
                f"selected_logprobs temperatures shape {tuple(temperatures.shape)} must match "
                f"logits leading shape {tuple(lead_shape)}"
            )
        if torch.is_grad_enabled() and temperatures.requires_grad:
            raise RuntimeError("selected_logprobs does not differentiate with respect to temperatures")

    # Case 1: 1 label per row matching logits.shape[:-1] (autograd-capable).
    if tuple(token_ids.shape) == tuple(lead_shape):
        if torch.is_grad_enabled() and logits.requires_grad:
            return _SelectedLogprobsFn.apply(logits, token_ids, temperatures)
        logits_2d = (
            logits
            if (logits.ndim == 2 and logits.is_contiguous())
            else logits.reshape(rows, vocab_size).contiguous()
        )
        ids_1d = token_ids.reshape(rows)
        if not ids_1d.is_contiguous():
            ids_1d = ids_1d.contiguous()
        out_1d = torch.empty((rows,), dtype=torch.float32, device=logits.device)
        if temperatures is None:
            launch_sm100_selected_logprobs(
                logits_2d,
                ids_1d,
                out_1d,
                num_token_ids=1,
                max_contiguous_4=_can_use_max_contiguous_4(logits_2d),
                scalar_topk=True,
            )
        else:
            temps_1d = temperatures.reshape(rows)
            if not temps_1d.is_contiguous():
                temps_1d = temps_1d.contiguous()
            launch_sm100_tempered_selected_logprobs(logits_2d, ids_1d, temps_1d, out_1d)
        return out_1d.view(lead_shape)

    # Case 2: Multi-k 2D [rows, k] forward-only query on 2D [rows, V] logits.
    if (
        logits.ndim == 2
        and token_ids.ndim == 2
        and int(token_ids.shape[0]) == rows
        and int(token_ids.shape[1]) >= 1
    ):
        if temperatures is not None:
            raise ValueError(
                "Multi-k selected_logprobs (token_ids [rows, k]) is only supported when temperatures=None"
            )
        if torch.is_grad_enabled() and logits.requires_grad:
            raise RuntimeError(
                "Multi-k selected_logprobs (token_ids [rows, k]) is forward-only; "
                "use 1D token_ids [rows] for autograd backward"
            )
        logits_2d = logits if logits.is_contiguous() else logits.contiguous()
        ids_2d = token_ids if token_ids.is_contiguous() else token_ids.contiguous()
        k = int(ids_2d.shape[1])
        out_2d = torch.empty((rows, k), dtype=torch.float32, device=logits.device)
        return launch_sm100_selected_logprobs(
            logits_2d,
            ids_2d,
            out_2d,
            num_token_ids=k,
            max_contiguous_4=_can_use_max_contiguous_4(logits_2d),
            scalar_topk=(k == 1),
        )

    raise ValueError(
        f"selected_logprobs token_ids shape {tuple(token_ids.shape)} is incompatible with "
        f"logits shape {tuple(logits.shape)}"
    )


def tempered_selected_logprobs(
    logits: torch.Tensor,
    token_ids: torch.Tensor,
    temperatures: torch.Tensor,
) -> torch.Tensor:
    """Batch-invariant SM100 temperature-scaled selected-token log-softmax.

    Convenience alias for ``selected_logprobs(logits, token_ids, temperatures=temperatures)``
    with online 2-pass Triton VJP autograd support on ``logits``. Requires strictly positive
    ``temperatures > 0``; sentinel ``-1`` / ``-100`` labels emit ``-inf`` in forward (mask via
    ``torch.where(token_ids >= 0, logp, 0.0)``) and receive exact zero backward gradients.
    """
    if temperatures is None:
        raise ValueError("tempered_selected_logprobs requires a non-None temperatures tensor")
    return selected_logprobs(logits, token_ids, temperatures=temperatures)


def _chunked_lm_head_forward_2d(
    h_2d: torch.Tensor,
    w_bf16: torch.Tensor,
    labels_1d: torch.Tensor,
    temps_1d: torch.Tensor | None,
    mask_1d: torch.Tensor | None,
    chunk_size: int,
    entropy_1d: torch.Tensor | None = None,
    sum_pi_squared_1d: torch.Tensor | None = None,
    softcap: float | None = None,
) -> torch.Tensor:
    rows = int(h_2d.shape[0])
    hidden_dim = int(h_2d.shape[1])
    vocab_size = int(w_bf16.shape[0])
    out_1d = torch.empty((rows,), dtype=torch.float32, device=h_2d.device)
    if rows == 0:
        return out_1d

    chunks = _plan_row_chunks(rows, chunk_size)
    max_span = max(stop - start for start, stop in chunks)
    logits_buf = torch.empty((max_span, vocab_size), dtype=torch.bfloat16, device=h_2d.device)
    max_c4 = _can_use_max_contiguous_4(logits_buf)
    ws: dict[str, torch.Tensor] = {}
    use_fused_softcap30 = (
        softcap is not None
        and float(softcap) == 30.0
        and hidden_dim == 2816
        and vocab_size == 262144
    )
    run_softcap30_into = None
    if use_fused_softcap30:
        from invariant_kernel.kernels.gemma4.linear_sm100 import run_sm100_linear_softcap30_into

        run_softcap30_into = run_sm100_linear_softcap30_into

    with torch.cuda.device(h_2d.device):
        for start, stop in chunks:
            n = stop - start
            l_slice = logits_buf[:n]
            if run_softcap30_into is not None and n > 256:
                run_softcap30_into(h_2d[start:stop], w_bf16, l_slice)
            else:
                bf16_linear_2d_into(h_2d[start:stop], w_bf16, l_slice)
                if softcap is not None:
                    apply_softcap_bf16_inplace(l_slice, softcap)
            if mask_1d is not None:
                apply_sparse_vocab_mask(l_slice, mask_1d)
            if entropy_1d is not None:
                launch_sm100_selected_logprobs_aux(
                    l_slice,
                    labels_1d[start:stop],
                    out_1d[start:stop],
                    entropy_1d[start:stop],
                    max_contiguous_4=max_c4,
                    sum_pi_squared=(
                        None if sum_pi_squared_1d is None else sum_pi_squared_1d[start:stop]
                    ),
                    temperatures=None if temps_1d is None else temps_1d[start:stop],
                    workspace=ws,
                )
            elif temps_1d is None:
                launch_sm100_selected_logprobs(
                    l_slice,
                    labels_1d[start:stop],
                    out_1d[start:stop],
                    num_token_ids=1,
                    max_contiguous_4=max_c4,
                    scalar_topk=True,
                    workspace=ws,
                )
            else:
                launch_sm100_tempered_selected_logprobs(
                    l_slice,
                    labels_1d[start:stop],
                    temps_1d[start:stop],
                    out_1d[start:stop],
                    workspace=ws,
                )
    return out_1d


class _ChunkedSelectedLmHeadFn(torch.autograd.Function):
    @staticmethod
    def forward(
        ctx: Any,
        hidden_states: torch.Tensor,
        weight: torch.Tensor,
        labels: torch.Tensor,
        temperatures: torch.Tensor | None,
        vocabulary_mask: torch.Tensor | None,
        chunk_size: int,
        softcap: float | None,
    ) -> torch.Tensor:
        ctx.set_materialize_grads(False)
        lead_shape = hidden_states.shape[:-1]
        hidden_dim = int(hidden_states.shape[-1])
        rows = int(hidden_states.numel() // hidden_dim)
        h_2d = (
            hidden_states
            if (hidden_states.ndim == 2 and hidden_states.is_contiguous())
            else hidden_states.reshape(rows, hidden_dim).contiguous()
        )
        w_bf16 = (
            weight
            if (weight.dtype is torch.bfloat16 and weight.is_contiguous())
            else weight.to(dtype=torch.bfloat16).contiguous()
        )
        labels_1d = labels.reshape(rows)
        if not labels_1d.is_contiguous():
            labels_1d = labels_1d.contiguous()
        temps_1d = None
        if temperatures is not None:
            temps_1d = temperatures.reshape(rows)
            if not temps_1d.is_contiguous():
                temps_1d = temps_1d.contiguous()
        mask_1d = None
        if vocabulary_mask is not None:
            mask_1d = vocabulary_mask if vocabulary_mask.is_contiguous() else vocabulary_mask.contiguous()

        out_1d = _chunked_lm_head_forward_2d(
            h_2d, w_bf16, labels_1d, temps_1d, mask_1d, int(chunk_size), softcap=softcap
        )
        empty_u8 = torch.empty(0, dtype=torch.uint8, device=hidden_states.device)
        ctx.save_for_backward(
            h_2d,
            weight,
            labels_1d,
            temps_1d if temps_1d is not None else empty_u8,
            mask_1d if mask_1d is not None else empty_u8,
        )
        ctx.has_temps = temps_1d is not None
        ctx.has_mask = mask_1d is not None
        ctx.chunk_size = int(chunk_size)
        ctx.softcap = softcap
        ctx.input_shape = hidden_states.shape
        return out_1d.view(lead_shape)

    @staticmethod
    def backward(
        ctx: Any,
        grad_selected: torch.Tensor | None,
    ) -> tuple[torch.Tensor | None, torch.Tensor | None, None, None, None, None, None]:
        need_h = bool(ctx.needs_input_grad[0])
        need_w = bool(ctx.needs_input_grad[1])
        if grad_selected is None or not (need_h or need_w):
            return None, None, None, None, None, None, None

        h_2d, weight, labels_1d, temps_saved, mask_saved = ctx.saved_tensors
        temps_1d = temps_saved if ctx.has_temps else None
        mask_1d = mask_saved if ctx.has_mask else None
        rows, hidden_dim = int(h_2d.shape[0]), int(h_2d.shape[1])
        vocab_size = int(weight.shape[0])

        if rows == 0:
            dh_empty = torch.empty(ctx.input_shape, dtype=h_2d.dtype, device=h_2d.device) if need_h else None
            dw_empty = torch.zeros_like(weight) if need_w else None
            return dh_empty, dw_empty, None, None, None, None, None

        w_bf16 = (
            weight
            if (weight.dtype is torch.bfloat16 and weight.is_contiguous())
            else weight.to(dtype=torch.bfloat16).contiguous()
        )
        grad_1d = grad_selected.reshape(rows)
        if grad_1d.dtype is not torch.float32 or not grad_1d.is_contiguous():
            grad_1d = grad_1d.to(dtype=torch.float32).contiguous()
        valid = (labels_1d >= 0) & (labels_1d < vocab_size)
        if mask_1d is not None:
            safe_ids = torch.where(
                valid,
                labels_1d.to(torch.int64),
                torch.zeros((), dtype=torch.int64, device=labels_1d.device),
            )
            valid = valid & (~mask_1d[safe_ids])
        grad_1d = torch.where(valid, grad_1d, torch.zeros_like(grad_1d)).contiguous()

        chunks = _plan_row_chunks(rows, ctx.chunk_size)
        max_span = max(stop - start for start, stop in chunks)
        logits_buf = torch.empty((max_span, vocab_size), dtype=torch.bfloat16, device=h_2d.device)
        tanh_buf = (
            torch.empty((max_span, vocab_size), dtype=torch.bfloat16, device=h_2d.device)
            if ctx.softcap is not None
            else None
        )
        dh_2d = torch.empty_like(h_2d) if need_h else None
        dw_fp32 = (
            torch.empty((vocab_size, hidden_dim), dtype=torch.float32, device=h_2d.device)
            if need_w
            else None
        )
        vjp_ws: dict[str, torch.Tensor] = {}

        with torch.cuda.device(h_2d.device), torch.autocast("cuda", enabled=False):
            for idx, (start, stop) in enumerate(chunks):
                n = stop - start
                h_slice = h_2d[start:stop]
                l_slice = logits_buf[:n]
                bf16_linear_2d_into(h_slice, w_bf16, l_slice)
                if ctx.softcap is not None:
                    assert tanh_buf is not None
                    t_slice = tanh_buf[:n]
                    apply_softcap_bf16_inplace(l_slice, ctx.softcap, tanh_out=t_slice)
                else:
                    t_slice = None
                if mask_1d is not None:
                    apply_sparse_vocab_mask(l_slice, mask_1d)
                if temps_1d is None:
                    dz = selected_logprob_logits_vjp_fast(
                        l_slice,
                        labels_1d[start:stop],
                        grad_1d[start:stop],
                        out=l_slice,
                        workspace=vjp_ws,
                    )
                else:
                    dz = selected_logprob_tempered_vjp_fast(
                        l_slice,
                        labels_1d[start:stop],
                        grad_1d[start:stop],
                        temps_1d[start:stop],
                        out=l_slice,
                        workspace=vjp_ws,
                    )
                if t_slice is not None:
                    apply_softcap_vjp_inplace(dz, t_slice)
                if need_h and dh_2d is not None:
                    torch.mm(dz, w_bf16, out=dh_2d[start:stop])
                if need_w and dw_fp32 is not None:
                    torch.addmm(
                        dw_fp32,
                        dz.t(),
                        h_slice,
                        beta=0 if idx == 0 else 1,
                        out_dtype=torch.float32,
                        out=dw_fp32,
                    )

        dh_out = dh_2d.view(ctx.input_shape) if (need_h and dh_2d is not None) else None
        dw_out = dw_fp32.to(weight.dtype) if (need_w and dw_fp32 is not None) else None
        return dh_out, dw_out, None, None, None, None, None


def _prepare_chunked_head_inputs(
    hidden_states: torch.Tensor,
    weight: torch.Tensor,
    labels: torch.Tensor,
    temperatures: torch.Tensor | None,
    vocabulary_mask: torch.Tensor | None,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor | None, torch.Tensor | None]:
    """Flatten to contiguous 2D hidden / BF16 weight / 1D labels, temperatures and mask."""
    hidden_dim = int(hidden_states.shape[-1])
    rows = int(hidden_states.numel() // hidden_dim)
    h_2d = (
        hidden_states
        if (hidden_states.ndim == 2 and hidden_states.is_contiguous())
        else hidden_states.reshape(rows, hidden_dim).contiguous()
    )
    w_bf16 = (
        weight
        if (weight.dtype is torch.bfloat16 and weight.is_contiguous())
        else weight.to(dtype=torch.bfloat16).contiguous()
    )
    labels_1d = labels.reshape(rows)
    if not labels_1d.is_contiguous():
        labels_1d = labels_1d.contiguous()
    temps_1d = None
    if temperatures is not None:
        temps_1d = temperatures.reshape(rows)
        if not temps_1d.is_contiguous():
            temps_1d = temps_1d.contiguous()
    mask_1d = None
    if vocabulary_mask is not None:
        mask_1d = vocabulary_mask if vocabulary_mask.is_contiguous() else vocabulary_mask.contiguous()
    return h_2d, w_bf16, labels_1d, temps_1d, mask_1d


def _mask_invalid_label_grads(
    grad_1d: torch.Tensor,
    labels_1d: torch.Tensor,
    mask_1d: torch.Tensor | None,
    vocab_size: int,
) -> torch.Tensor:
    """Zero the selected-logprob gradient of sentinel, out-of-range or masked-target rows."""
    valid = (labels_1d >= 0) & (labels_1d < vocab_size)
    if mask_1d is not None:
        safe_ids = torch.where(
            valid,
            labels_1d.to(torch.int64),
            torch.zeros((), dtype=torch.int64, device=labels_1d.device),
        )
        valid = valid & (~mask_1d[safe_ids])
    return torch.where(valid, grad_1d, torch.zeros_like(grad_1d)).contiguous()


class _ChunkedSelectedLmHeadAuxFn(torch.autograd.Function):
    """``_ChunkedSelectedLmHeadFn`` that also returns same-pass entropy and/or ``sum(p^2)``."""

    @staticmethod
    def forward(
        ctx: Any,
        hidden_states: torch.Tensor,
        weight: torch.Tensor,
        labels: torch.Tensor,
        temperatures: torch.Tensor | None,
        vocabulary_mask: torch.Tensor | None,
        chunk_size: int,
        calculate_entropy: bool,
        calculate_sum_pi_squared: bool,
        softcap: float | None,
    ) -> tuple[torch.Tensor, ...]:
        ctx.set_materialize_grads(False)
        lead_shape = hidden_states.shape[:-1]
        h_2d, w_bf16, labels_1d, temps_1d, mask_1d = _prepare_chunked_head_inputs(
            hidden_states, weight, labels, temperatures, vocabulary_mask
        )
        rows = int(h_2d.shape[0])
        entropy_1d = torch.empty((rows,), dtype=torch.float32, device=h_2d.device)
        sq_1d = (
            torch.empty((rows,), dtype=torch.float32, device=h_2d.device)
            if calculate_sum_pi_squared
            else None
        )
        out_1d = _chunked_lm_head_forward_2d(
            h_2d,
            w_bf16,
            labels_1d,
            temps_1d,
            mask_1d,
            int(chunk_size),
            entropy_1d,
            sq_1d,
            softcap=softcap,
        )
        empty_u8 = torch.empty(0, dtype=torch.uint8, device=hidden_states.device)
        outputs = [out_1d.view(lead_shape)]
        saved_entropy = empty_u8
        if calculate_entropy:
            outputs.append(entropy_1d.view(lead_shape))
            saved_entropy = outputs[-1]
        saved_sq = empty_u8
        if sq_1d is not None:
            outputs.append(sq_1d.view(lead_shape))
            saved_sq = outputs[-1]
        ctx.save_for_backward(
            h_2d,
            weight,
            labels_1d,
            temps_1d if temps_1d is not None else empty_u8,
            mask_1d if mask_1d is not None else empty_u8,
            saved_entropy,
            saved_sq,
        )
        ctx.has_temps = temps_1d is not None
        ctx.has_mask = mask_1d is not None
        ctx.has_entropy = bool(calculate_entropy)
        ctx.has_sq = sq_1d is not None
        ctx.chunk_size = int(chunk_size)
        ctx.softcap = softcap
        ctx.input_shape = hidden_states.shape
        return tuple(outputs)

    @staticmethod
    def backward(ctx: Any, *grads: torch.Tensor | None) -> tuple[torch.Tensor | None, ...]:
        need_h = bool(ctx.needs_input_grad[0])
        need_w = bool(ctx.needs_input_grad[1])
        no_grad = (None,) * 9
        if all(g is None for g in grads) or not (need_h or need_w):
            return no_grad

        h_2d, weight, labels_1d, temps_saved, mask_saved, ent_saved, sq_saved = ctx.saved_tensors
        temps_1d = temps_saved if ctx.has_temps else None
        mask_1d = mask_saved if ctx.has_mask else None
        rows, hidden_dim = int(h_2d.shape[0]), int(h_2d.shape[1])
        vocab_size = int(weight.shape[0])
        if rows == 0:
            dh_empty = torch.empty(ctx.input_shape, dtype=h_2d.dtype, device=h_2d.device) if need_h else None
            dw_empty = torch.zeros_like(weight) if need_w else None
            return (dh_empty, dw_empty) + no_grad[2:]

        def _row_grad(grad: torch.Tensor | None) -> torch.Tensor:
            if grad is None:
                return torch.zeros((rows,), dtype=torch.float32, device=h_2d.device)
            return grad.reshape(rows).to(dtype=torch.float32).contiguous()

        grad_iter = iter(grads)
        grad_1d = _row_grad(next(grad_iter))
        raw_grad_ent = next(grad_iter) if ctx.has_entropy else None
        raw_grad_sq = next(grad_iter) if ctx.has_sq else None
        use_aux_vjp = (raw_grad_ent is not None) or (raw_grad_sq is not None)
        grad_ent_1d = _row_grad(raw_grad_ent) if use_aux_vjp else None
        # Without an entropy cotangent its gradient is zero and the VJP never uses the forward
        # value, so zeros stand in when only sum(p^2) carries a gradient.
        ent_1d = (
            (ent_saved.reshape(rows) if raw_grad_ent is not None else grad_ent_1d)
            if use_aux_vjp
            else None
        )
        grad_sq_1d = _row_grad(raw_grad_sq) if raw_grad_sq is not None else None
        sq_1d = sq_saved.reshape(rows) if raw_grad_sq is not None else None

        w_bf16 = (
            weight
            if (weight.dtype is torch.bfloat16 and weight.is_contiguous())
            else weight.to(dtype=torch.bfloat16).contiguous()
        )
        grad_1d = _mask_invalid_label_grads(grad_1d, labels_1d, mask_1d, vocab_size)

        chunks = _plan_row_chunks(rows, ctx.chunk_size)
        max_span = max(stop - start for start, stop in chunks)
        logits_buf = torch.empty((max_span, vocab_size), dtype=torch.bfloat16, device=h_2d.device)
        tanh_buf = (
            torch.empty((max_span, vocab_size), dtype=torch.bfloat16, device=h_2d.device)
            if ctx.softcap is not None
            else None
        )
        dh_2d = torch.empty_like(h_2d) if need_h else None
        dw_fp32 = (
            torch.empty((vocab_size, hidden_dim), dtype=torch.float32, device=h_2d.device)
            if need_w
            else None
        )
        vjp_ws: dict[str, torch.Tensor] = {}

        with torch.cuda.device(h_2d.device), torch.autocast("cuda", enabled=False):
            for idx, (start, stop) in enumerate(chunks):
                n = stop - start
                h_slice = h_2d[start:stop]
                l_slice = logits_buf[:n]
                bf16_linear_2d_into(h_slice, w_bf16, l_slice)
                if ctx.softcap is not None:
                    assert tanh_buf is not None
                    t_slice = tanh_buf[:n]
                    apply_softcap_bf16_inplace(l_slice, ctx.softcap, tanh_out=t_slice)
                else:
                    t_slice = None
                if mask_1d is not None:
                    apply_sparse_vocab_mask(l_slice, mask_1d)
                if use_aux_vjp:
                    assert grad_ent_1d is not None and ent_1d is not None
                    dz = selected_logprob_aux_vjp_fast(
                        l_slice,
                        labels_1d[start:stop],
                        grad_1d[start:stop],
                        grad_ent_1d[start:stop],
                        ent_1d[start:stop],
                        grad_sum_pi_squared=None if grad_sq_1d is None else grad_sq_1d[start:stop],
                        sum_pi_squared=None if sq_1d is None else sq_1d[start:stop],
                        temperatures=None if temps_1d is None else temps_1d[start:stop],
                        out=l_slice,
                        workspace=vjp_ws,
                    )
                elif temps_1d is None:
                    dz = selected_logprob_logits_vjp_fast(
                        l_slice,
                        labels_1d[start:stop],
                        grad_1d[start:stop],
                        out=l_slice,
                        workspace=vjp_ws,
                    )
                else:
                    dz = selected_logprob_tempered_vjp_fast(
                        l_slice,
                        labels_1d[start:stop],
                        grad_1d[start:stop],
                        temps_1d[start:stop],
                        out=l_slice,
                        workspace=vjp_ws,
                    )
                if t_slice is not None:
                    apply_softcap_vjp_inplace(dz, t_slice)
                if need_h and dh_2d is not None:
                    torch.mm(dz, w_bf16, out=dh_2d[start:stop])
                if need_w and dw_fp32 is not None:
                    torch.addmm(
                        dw_fp32,
                        dz.t(),
                        h_slice,
                        beta=0 if idx == 0 else 1,
                        out_dtype=torch.float32,
                        out=dw_fp32,
                    )

        dh_out = dh_2d.view(ctx.input_shape) if (need_h and dh_2d is not None) else None
        dw_out = dw_fp32.to(weight.dtype) if (need_w and dw_fp32 is not None) else None
        return (dh_out, dw_out) + no_grad[2:]


def chunked_selected_lm_head(
    hidden_states: torch.Tensor,
    weight: torch.Tensor,
    labels: torch.Tensor,
    *,
    temperatures: torch.Tensor | None = None,
    vocabulary_mask: torch.Tensor | None = None,
    chunk_size: int = 1024,
    calculate_entropy: bool = False,
    calculate_sum_pi_squared: bool = False,
    softcap: float | None = None,
) -> torch.Tensor | tuple[torch.Tensor, ...]:
    """Bounded-memory SM100 chunked LM-head projection + selected-token log-probabilities.

    Streams row chunks through a single ``[min(T, chunk_size), V]`` BF16 buffer without ever
    materializing the full ``[T, V]`` logits tensor in HBM, while producing ``0-ULP`` bitwise
    identical FP32 log-probabilities to ``selected_logprobs(bf16_linear(hidden_states, weight),
    labels, temperatures=temperatures)`` for any ``chunk_size > 0``.

    Args:
        hidden_states: Backbone hidden states ``[..., H]`` in ``torch.bfloat16`` on SM100.
        weight: LM-head weight matrix ``[V, H]`` in ``torch.bfloat16`` or ``torch.float32``.
        labels: Selected token IDs ``[...]`` matching ``hidden_states.shape[:-1]`` in
            ``torch.int32`` or ``torch.int64``. Ignore sentinels ``-1`` and ``-100`` emit
            ``-inf`` in forward (use ``torch.where(labels >= 0, logp, 0.0)`` rather than
            ``logp * mask`` to avoid ``-inf * 0.0 == NaN``) and receive exact zero backward
            gradients (as do rows whose target label is masked in ``vocabulary_mask``).
        temperatures: Optional strictly positive (``temperatures > 0``) per-token temperatures
            ``[...]`` in ``float32`` or ``bfloat16`` (non-differentiable).
        vocabulary_mask: Optional boolean mask ``[V]`` (``True`` entries masked to ``-inf``).
        chunk_size: Maximum token rows materialized per chunk (default ``1024``).
        calculate_entropy: Also return the Shannon entropy ``[...]`` (FP32) of each row's
            (tempered, masked) distribution, accumulated in the same exp-sum pass as the
            log-probability instead of a second full-vocabulary softmax.
        calculate_sum_pi_squared: Also return ``sum_j p_j^2`` ``[...]`` (FP32) the same way.

    Returns:
        Selected log-probabilities ``[...]`` in ``torch.float32`` (``-inf`` on sentinel ``-1`` /
        ``-100`` or ``vocabulary_mask``-masked target rows). Autograd is supported for
        ``hidden_states`` and ``weight`` (using in-place online Triton VJP and FP32 ``dW``).
        With ``calculate_entropy`` and/or ``calculate_sum_pi_squared`` the result is the tuple
        ``(log_probs[, entropy][, sum_pi_squared])``: the log-probabilities keep their bits,
        the metrics are batch-invariant FP32 (``0-ULP`` across ``chunk_size`` and batch size)
        without an external bitwise reference, and all returned values are differentiable.
    """
    _require_sm100_cuda(hidden_states, "chunked_selected_lm_head")
    if hidden_states.ndim < 2 or hidden_states.dtype is not torch.bfloat16:
        raise ValueError(
            f"chunked_selected_lm_head requires >=2D bfloat16 hidden_states [..., H], "
            f"got shape={tuple(hidden_states.shape)} dtype={hidden_states.dtype}"
        )
    if not isinstance(weight, torch.Tensor) or weight.ndim != 2:
        raise ValueError(
            f"chunked_selected_lm_head requires 2D weight [V, H], "
            f"got {getattr(weight, 'shape', type(weight))}"
        )
    if weight.device != hidden_states.device:
        raise ValueError("chunked_selected_lm_head hidden_states and weight must share a device")
    if weight.dtype not in (torch.bfloat16, torch.float32):
        raise ValueError(
            f"chunked_selected_lm_head requires weight in bfloat16 or float32, got {weight.dtype}"
        )
    vocab_size, h_w = int(weight.shape[0]), int(weight.shape[1])
    hidden_dim = int(hidden_states.shape[-1])
    if vocab_size <= 0 or hidden_dim <= 0 or hidden_dim != h_w:
        raise ValueError(
            f"chunked_selected_lm_head shape mismatch: hidden_states={tuple(hidden_states.shape)} "
            f"vs weight={tuple(weight.shape)}"
        )
    lead_shape = hidden_states.shape[:-1]
    if (
        not isinstance(labels, torch.Tensor)
        or labels.device != hidden_states.device
        or labels.dtype not in (torch.int32, torch.int64)
        or tuple(labels.shape) != tuple(lead_shape)
    ):
        raise ValueError(
            f"chunked_selected_lm_head requires int32/int64 labels of shape {tuple(lead_shape)} "
            f"on {hidden_states.device}"
        )
    if temperatures is not None:
        if (
            not isinstance(temperatures, torch.Tensor)
            or temperatures.device != hidden_states.device
            or temperatures.dtype not in (torch.float32, torch.bfloat16)
            or tuple(temperatures.shape) != tuple(lead_shape)
        ):
            raise ValueError(
                f"chunked_selected_lm_head requires float32/bfloat16 temperatures of shape "
                f"{tuple(lead_shape)} on {hidden_states.device}"
            )
        if torch.is_grad_enabled() and temperatures.requires_grad:
            raise RuntimeError(
                "chunked_selected_lm_head does not differentiate with respect to temperatures"
            )
    if vocabulary_mask is not None:
        if (
            not isinstance(vocabulary_mask, torch.Tensor)
            or vocabulary_mask.device != hidden_states.device
            or vocabulary_mask.dtype is not torch.bool
            or tuple(vocabulary_mask.shape) != (vocab_size,)
        ):
            raise ValueError(
                f"chunked_selected_lm_head vocabulary_mask must be bool [{vocab_size}] "
                f"on {hidden_states.device}"
            )
    if int(chunk_size) <= 0:
        raise ValueError(f"chunk_size must be positive, got {chunk_size}")
    resolved_softcap: float | None = None
    if softcap is not None:
        if isinstance(softcap, bool) or not isinstance(softcap, (int, float)):
            raise ValueError(f"softcap must be a positive finite float or None, got {softcap!r}")
        resolved_softcap = float(softcap)
        if not math.isfinite(resolved_softcap) or resolved_softcap <= 0.0:
            raise ValueError(f"softcap must be a positive finite float or None, got {softcap!r}")

    with_aux = bool(calculate_entropy) or bool(calculate_sum_pi_squared)
    if torch.is_grad_enabled() and (hidden_states.requires_grad or weight.requires_grad):
        if with_aux:
            return _ChunkedSelectedLmHeadAuxFn.apply(
                hidden_states,
                weight,
                labels,
                temperatures,
                vocabulary_mask,
                int(chunk_size),
                bool(calculate_entropy),
                bool(calculate_sum_pi_squared),
                resolved_softcap,
            )
        return _ChunkedSelectedLmHeadFn.apply(
            hidden_states,
            weight,
            labels,
            temperatures,
            vocabulary_mask,
            int(chunk_size),
            resolved_softcap,
        )

    h_2d, w_bf16, labels_1d, temps_1d, mask_1d = _prepare_chunked_head_inputs(
        hidden_states, weight, labels, temperatures, vocabulary_mask
    )
    if not with_aux:
        out_1d = _chunked_lm_head_forward_2d(
            h_2d, w_bf16, labels_1d, temps_1d, mask_1d, int(chunk_size), softcap=resolved_softcap
        )
        return out_1d.view(lead_shape)

    rows = int(h_2d.shape[0])
    entropy_1d = torch.empty((rows,), dtype=torch.float32, device=h_2d.device)
    sq_1d = (
        torch.empty((rows,), dtype=torch.float32, device=h_2d.device)
        if calculate_sum_pi_squared
        else None
    )
    out_1d = _chunked_lm_head_forward_2d(
        h_2d,
        w_bf16,
        labels_1d,
        temps_1d,
        mask_1d,
        int(chunk_size),
        entropy_1d,
        sq_1d,
        softcap=resolved_softcap,
    )
    outputs = [out_1d.view(lead_shape)]
    if calculate_entropy:
        outputs.append(entropy_1d.view(lead_shape))
    if sq_1d is not None:
        outputs.append(sq_1d.view(lead_shape))
    return tuple(outputs)


__all__ = [
    "chunked_selected_lm_head",
    "selected_logprobs",
    "tempered_selected_logprobs",
]
