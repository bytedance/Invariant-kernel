# Copyright (c) 2026 ByteDance Ltd. and/or its affiliates
# SPDX-License-Identifier: MIT

"""Bounded-memory Inkling-2 FP32 softcapped LM-head scoring (``V=200,058, softcap=30.0``).

Calls ``lm_head`` through its native FSDP2 module boundary so a separately sharded head
gathers its own Parameters before chunked scoring. Projects hidden states directly to
FP32 via the frozen 0-ULP linear provider (NO intermediate BF16 logit cast) and applies
exact FP32 ``30.0 * tanh(z / 30.0)`` softcapping before optional vocabulary masking,
FP32 temperature division, and 196-tile selected-logprob reduction.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import torch
import torch.nn.functional as F

from invariant_kernel.kernels.common.arch import is_sm100
from invariant_kernel.kernels.common.logprob.sm100_selected import (
    apply_sm100_fp32_softcap,
    launch_sm100_selected_logprobs,
    launch_sm100_selected_softcap_vjp_bf16_padded,
    launch_sm100_tempered_selected_logprobs,
)
from invariant_kernel.kernels.common.logprob.vocab_ops import apply_sparse_vocab_mask
from invariant_kernel.kernels.inkling2.router import inkling2_router_logits as inkling2_bf16_linear_f32out

from .._chunked_output_base import (
    ensure_device_contiguous,
    ensure_head_weight_dtype,
    install_chunked_output_hooks,
    make_chunked_head_forward,
    plan_head_chunks,
    resolve_untempered_temperatures,
    score_chunked_lm_head_rows,
    validate_and_select_scoring_rows,
)
from .invariant_logprob import (
    INKLING2_FINAL_LOGIT_SOFTCAP,
    INKLING2_VOCAB_SIZE,
    _inkling2_entropy_from_logits,
    _inkling2_logprobs_from_logits,
    apply_inkling2_logit_softcap_fp32,
)

INKLING2_HEAD_HIDDEN_SIZE: int = 4608
INKLING2_DEFAULT_OUTPUT_CHUNK_SIZE: int = 2048
INKLING2_HEAD_BWD_VOCAB_ALIGN: int = 128


def align_inkling2_vocab_dim(
    vocab_size: int,
    align: int = INKLING2_HEAD_BWD_VOCAB_ALIGN,
) -> int:
    """Round ``vocab_size`` up to a multiple of ``align`` (e.g. ``200058 -> 200064``)."""
    if vocab_size <= 0 or align <= 0:
        raise ValueError(f"vocab_size ({vocab_size}) and align ({align}) must be positive")
    return ((int(vocab_size) + int(align) - 1) // int(align)) * int(align)


def aligned_bf16_head_linear_backward(
    grad_output: torch.Tensor,
    x_2d: torch.Tensor,
    weight: torch.Tensor,
    *,
    need_x: bool,
    need_w: bool,
    align: int = INKLING2_HEAD_BWD_VOCAB_ALIGN,
) -> tuple[torch.Tensor | None, torch.Tensor | None]:
    """Compute ``lm_head`` ``(dx_2d, dw)`` via ``align``-multiple GEMMs (SM100 ``tcgen05`` ``align8``).

    Inkling-2's unpadded vocabulary ``V = 200,058`` has ``V % 8 == 2``, which forces
    cuBLASLt into slow SM80 ``s16816 ... align2`` kernels if passed directly to
    ``torch.mm``. Padding ``g_2d`` to ``V_pad = 200,064`` (``% 128 == 0``, +6 zero
    columns) and splitting ``d_x`` into a zero-copy ``V_main = 199,936`` main GEMM
    plus a tiny ``128``-row padded tail eliminates SM80 ``align2`` fallback and
    avoids copying the full ``[V, H]`` weight matrix while keeping ``d_x`` and
    ``d_W`` mathematically identical to unpadded ``V``.
    """
    if not (need_x or need_w):
        return None, None
    compute_dtype = (
        x_2d.dtype
        if x_2d.dtype in (torch.bfloat16, torch.float32, torch.float64)
        else torch.bfloat16
    )
    g_raw = grad_output.reshape(-1, int(grad_output.shape[-1]))
    m, v = int(g_raw.shape[0]), int(g_raw.shape[1])
    h = int(x_2d.shape[1])
    x_c = x_2d if (x_2d.dtype is compute_dtype and x_2d.is_contiguous()) else x_2d.to(compute_dtype).contiguous()
    w_c = (
        weight
        if (weight.dtype is compute_dtype and weight.device == x_c.device and weight.is_contiguous())
        else weight.to(device=x_c.device, dtype=compute_dtype).contiguous()
    )

    if v == 0 or m == 0:
        dx_empty = torch.zeros((m, h), device=x_c.device, dtype=compute_dtype) if need_x else None
        dw_empty = torch.zeros((v, h), device=x_c.device, dtype=compute_dtype) if need_w else None
        return dx_empty, dw_empty

    v_pad = align_inkling2_vocab_dim(v, align)
    if v_pad == v:
        g_c = g_raw if (g_raw.dtype is compute_dtype and g_raw.is_contiguous()) else g_raw.to(compute_dtype).contiguous()
        dx_2d = torch.mm(g_c, w_c) if need_x else None
        dw = torch.mm(g_c.t(), x_c) if need_w else None
        return dx_2d, dw

    g_pad = torch.empty((m, v_pad), device=x_c.device, dtype=compute_dtype)
    g_pad[:, :v].copy_(g_raw)
    g_pad[:, v:].zero_()

    dx_2d: torch.Tensor | None = None
    if need_x:
        v_main = (v // align) * align
        v_tail = v - v_main
        w_tail = torch.zeros((v_pad - v_main, h), device=x_c.device, dtype=compute_dtype)
        w_tail[:v_tail].copy_(w_c[v_main:])
        if v_main > 0:
            dx_2d = torch.mm(g_pad[:, :v_main], w_c[:v_main])
            dx_2d.addmm_(g_pad[:, v_main:], w_tail)
        else:
            dx_2d = torch.mm(g_pad, w_tail)

    dw: torch.Tensor | None = None
    if need_w:
        dw_pad = torch.mm(g_pad.t(), x_c)
        dw = dw_pad[:v].clone()
    return dx_2d, dw


class _Inkling2AlignedFp32HeadLinearFn(torch.autograd.Function):
    """0-ULP BF16->FP32 ``lm_head`` forward with ``align=128`` SM100 ``tcgen05`` backward."""

    @staticmethod
    def forward(ctx: Any, hidden_states: torch.Tensor, weight: torch.Tensor) -> torch.Tensor:
        orig_shape = hidden_states.shape
        x_2d = hidden_states.reshape(-1, int(orig_shape[-1])).contiguous()
        out_2d = inkling2_bf16_linear_f32out(x_2d, weight)
        ctx.x_shape = orig_shape
        ctx.x_dtype = hidden_states.dtype
        ctx.w_dtype = weight.dtype
        if ctx.needs_input_grad[0] or ctx.needs_input_grad[1]:
            ctx.save_for_backward(x_2d, weight)
        return out_2d.view(*orig_shape[:-1], int(out_2d.shape[-1]))

    @staticmethod
    def backward(ctx: Any, grad_output: torch.Tensor):
        need_x = bool(ctx.needs_input_grad[0])
        need_w = bool(ctx.needs_input_grad[1])
        if not (need_x or need_w):
            return None, None
        if grad_output.is_cuda:
            torch.cuda.set_device(grad_output.device)
        x_2d, weight = ctx.saved_tensors
        dx_2d, dw = aligned_bf16_head_linear_backward(
            grad_output,
            x_2d,
            weight,
            need_x=need_x,
            need_w=need_w,
        )
        dx = None
        if dx_2d is not None:
            if dx_2d.dtype is not ctx.x_dtype:
                dx_2d = dx_2d.to(ctx.x_dtype)
            dx = dx_2d.view(ctx.x_shape)
        if dw is not None and dw.dtype is not ctx.w_dtype:
            dw = dw.to(ctx.w_dtype)
        return dx, dw


@dataclass(frozen=True)
class ScoringRequest:
    """Per-valid-row Inkling-2 scoring inputs with optional vocabulary mask."""

    indices: torch.Tensor
    labels: torch.Tensor
    temperatures: torch.Tensor | float | None = None
    calculate_entropy: bool = False
    calculate_sum_pi_squared: bool = False
    chunk_size: int = INKLING2_DEFAULT_OUTPUT_CHUNK_SIZE
    vocabulary_mask: torch.Tensor | None = None
    temperature_is_one: bool | None = None
    fused_aux_metrics: bool = True


def _head_linear_fp32(hidden_states: torch.Tensor, weight: torch.Tensor) -> torch.Tensor:
    """Project hidden states directly to FP32 logits with ``align=128`` backward GEMMs."""
    return _Inkling2AlignedFp32HeadLinearFn.apply(hidden_states, weight)


def _pad_head_weight_bf16(weight_bf16: torch.Tensor, v_pad: int) -> torch.Tensor:
    """Return a single ``[v_pad, H]`` zero-padded BF16 LM-head weight tensor."""
    v, h = int(weight_bf16.shape[0]), int(weight_bf16.shape[1])
    if v_pad == v:
        return weight_bf16 if weight_bf16.is_contiguous() else weight_bf16.contiguous()
    w_pad = torch.zeros((v_pad, h), device=weight_bf16.device, dtype=torch.bfloat16)
    w_pad[:v].copy_(weight_bf16)
    return w_pad


def _inkling2_fused_selected_head_forward(
    hidden: torch.Tensor,
    weight_bf16: torch.Tensor,
    labels: torch.Tensor,
    *,
    softcap: float | None,
    temperatures: torch.Tensor | None = None,
    chunk_size: int = INKLING2_DEFAULT_OUTPUT_CHUNK_SIZE,
    vocabulary_mask: torch.Tensor | None = None,
) -> torch.Tensor:
    """0-ULP SM100 chunked FP32 softcapped selected-logprob forward with once-padded weight."""
    rows = int(hidden.shape[0])
    vocab_size = int(weight_bf16.shape[0])
    selected_out = torch.empty((rows,), device=hidden.device, dtype=torch.float32)
    if rows == 0:
        return selected_out

    h_contig = hidden if hidden.is_contiguous() else hidden.contiguous()
    labels_c = labels.reshape(-1)
    if labels_c.dtype is not torch.int64 or not labels_c.is_contiguous():
        labels_c = labels_c.to(device=hidden.device, dtype=torch.int64).contiguous()
    temps_c = (
        None
        if temperatures is None
        else temperatures.reshape(-1).to(device=hidden.device, dtype=torch.float32).contiguous()
    )
    mask_c = ensure_device_contiguous(vocabulary_mask, hidden.device)
    cap = float(softcap) if (softcap is not None and float(softcap) > 0.0) else None
    v_pad = align_inkling2_vocab_dim(vocab_size, INKLING2_HEAD_BWD_VOCAB_ALIGN)
    chunks = plan_head_chunks(rows, chunk_size, mode="forward", error_prefix="Inkling-2")
    ws: dict[str, torch.Tensor] = {}

    with torch.cuda.device(hidden.device):
        # Pad LM-head weight ONCE across all chunks so inkling2_bf16_linear_f32out
        # takes the zero-copy aligned path (no per-chunk 1.84 GB w_pad / 1.64 GB slice copy)
        # while remaining 0-ULP bitwise identical on columns [:vocab_size].
        w_pad = _pad_head_weight_bf16(weight_bf16, v_pad)
        for start, stop in chunks:
            h_slice = h_contig[start:stop]
            z_pad = inkling2_bf16_linear_f32out(h_slice, w_pad)
            if mask_c is not None:
                if cap is not None:
                    apply_sm100_fp32_softcap(z_pad, cap, out=z_pad)
                z_view = z_pad[:, :vocab_size]
                apply_sparse_vocab_mask(z_view, mask_c)
                inline_cap = None
            else:
                z_view = z_pad[:, :vocab_size]
                inline_cap = cap
            if temps_c is None:
                launch_sm100_selected_logprobs(
                    z_view,
                    labels_c[start:stop],
                    selected_out[start:stop],
                    num_token_ids=1,
                    max_contiguous_4=True,
                    scalar_topk=True,
                    softcap=inline_cap,
                    workspace=ws,
                )
            else:
                launch_sm100_tempered_selected_logprobs(
                    z_view,
                    labels_c[start:stop],
                    temps_c[start:stop],
                    selected_out[start:stop],
                    softcap=inline_cap,
                    workspace=ws,
                )
            del z_pad
        del w_pad
    return selected_out


def _inkling2_fused_selected_head_backward(
    hidden: torch.Tensor,
    weight_bf16: torch.Tensor,
    labels: torch.Tensor,
    grad_selected: torch.Tensor,
    *,
    softcap: float | None,
    temperatures: torch.Tensor | None = None,
    chunk_size: int = INKLING2_DEFAULT_OUTPUT_CHUNK_SIZE,
    vocabulary_mask: torch.Tensor | None = None,
    need_h: bool = True,
    need_w: bool = True,
) -> tuple[torch.Tensor | None, torch.Tensor | None]:
    """SM100 fused softcap+selected VJP backward with ``align=128`` ``tcgen05`` GEMMs & FP32 ``dW``."""
    rows = int(hidden.shape[0])
    vocab_size, hidden_size = int(weight_bf16.shape[0]), int(weight_bf16.shape[1])
    dh = (
        torch.empty(hidden.shape, device=hidden.device, dtype=hidden.dtype)
        if need_h
        else None
    )
    if rows == 0:
        dw_empty = (
            torch.zeros((vocab_size, hidden_size), device=hidden.device, dtype=torch.float32)
            if need_w
            else None
        )
        return dh, dw_empty

    h_contig = hidden if hidden.is_contiguous() else hidden.contiguous()
    labels_c = labels.reshape(-1)
    if labels_c.dtype is not torch.int64 or not labels_c.is_contiguous():
        labels_c = labels_c.to(device=hidden.device, dtype=torch.int64).contiguous()
    grad_c = grad_selected.reshape(-1).to(device=hidden.device, dtype=torch.float32).contiguous()
    temps_c = (
        None
        if temperatures is None
        else temperatures.reshape(-1).to(device=hidden.device, dtype=torch.float32).contiguous()
    )
    mask_c = ensure_device_contiguous(vocabulary_mask, hidden.device)
    cap = float(softcap) if (softcap is not None and float(softcap) > 0.0) else None
    v_pad = align_inkling2_vocab_dim(vocab_size, INKLING2_HEAD_BWD_VOCAB_ALIGN)
    chunks = plan_head_chunks(rows, chunk_size, mode="backward", error_prefix="Inkling-2")
    max_span = max(stop - start for start, stop in chunks)
    vjp_ws: dict[str, torch.Tensor] = {}

    with torch.cuda.device(hidden.device), torch.autocast("cuda", enabled=False):
        w_pad = _pad_head_weight_bf16(weight_bf16, v_pad)
        dz_pad = torch.empty((max_span, v_pad), device=hidden.device, dtype=torch.bfloat16)
        dw_pad = (
            torch.empty((v_pad, hidden_size), device=hidden.device, dtype=torch.float32)
            if need_w
            else None
        )
        for idx, (start, stop) in enumerate(chunks):
            n = stop - start
            h_slice = h_contig[start:stop]
            z_pad = inkling2_bf16_linear_f32out(h_slice, w_pad)
            if cap is not None:
                apply_sm100_fp32_softcap(z_pad, cap, out=z_pad)
            z_view = z_pad[:, :vocab_size]
            if mask_c is not None:
                apply_sparse_vocab_mask(z_view, mask_c)
            dz_slice = dz_pad[:n]
            launch_sm100_selected_softcap_vjp_bf16_padded(
                z_view,
                labels_c[start:stop],
                grad_c[start:stop],
                dz_slice,
                softcap=cap,
                temperatures=None if temps_c is None else temps_c[start:stop],
                workspace=vjp_ws,
            )
            del z_pad
            if need_h and dh is not None:
                torch.mm(dz_slice, w_pad, out=dh[start:stop])
            if need_w and dw_pad is not None:
                torch.addmm(
                    dw_pad,
                    dz_slice.t(),
                    h_slice,
                    beta=0 if idx == 0 else 1,
                    out_dtype=torch.float32,
                    out=dw_pad,
                )
        del w_pad, dz_pad
    dw = dw_pad[:vocab_size] if dw_pad is not None else None
    return dh, dw


class _Inkling2FusedSelectedHead(torch.autograd.Function):
    @staticmethod
    def forward(ctx: Any, hidden, weight, labels, temperatures, vocabulary_mask, softcap, chunk_size):
        ctx.save_for_backward(hidden, weight, labels, temperatures, vocabulary_mask)
        ctx.softcap = softcap
        ctx.chunk_size = int(chunk_size)
        ctx.set_materialize_grads(False)
        w_bf16 = ensure_head_weight_dtype(weight, device=hidden.device, dtype=torch.bfloat16)
        return _inkling2_fused_selected_head_forward(
            hidden,
            w_bf16,
            labels,
            softcap=softcap,
            temperatures=temperatures,
            chunk_size=ctx.chunk_size,
            vocabulary_mask=vocabulary_mask,
        )

    @staticmethod
    def backward(ctx: Any, grad_output: torch.Tensor | None):
        hidden, weight, labels, temperatures, vocabulary_mask = ctx.saved_tensors
        need_h, need_w = ctx.needs_input_grad[:2]
        if grad_output is None:
            return (
                torch.zeros_like(hidden) if need_h else None,
                torch.zeros_like(weight) if need_w else None,
                None,
                None,
                None,
                None,
                None,
            )
        w_bf16 = ensure_head_weight_dtype(weight, device=hidden.device, dtype=torch.bfloat16)
        dh, dw_fp32 = _inkling2_fused_selected_head_backward(
            hidden,
            w_bf16,
            labels,
            grad_output,
            softcap=ctx.softcap,
            temperatures=temperatures,
            chunk_size=ctx.chunk_size,
            vocabulary_mask=vocabulary_mask,
            need_h=need_h,
            need_w=need_w,
        )
        if need_w and dw_fp32 is not None:
            dw_out = dw_fp32.to(weight.dtype) if weight.dtype is not torch.float32 else dw_fp32.clone()
        else:
            dw_out = None
        return dh, dw_out, None, None, None, None, None


def _run_inkling2_fused_selected_head(
    valid: torch.Tensor,
    weight: torch.Tensor,
    labels: torch.Tensor,
    *,
    softcap: float | None,
    temperatures: torch.Tensor | None = None,
    vocabulary_mask: torch.Tensor | None = None,
    chunk_size: int = INKLING2_DEFAULT_OUTPUT_CHUNK_SIZE,
) -> torch.Tensor:
    if torch.is_grad_enabled() and (valid.requires_grad or weight.requires_grad):
        return _Inkling2FusedSelectedHead.apply(
            valid,
            weight,
            labels,
            temperatures,
            vocabulary_mask,
            softcap,
            chunk_size,
        )
    w_bf16 = ensure_head_weight_dtype(weight, device=valid.device, dtype=torch.bfloat16)
    return _inkling2_fused_selected_head_forward(
        valid,
        w_bf16,
        labels,
        softcap=softcap,
        temperatures=temperatures,
        chunk_size=chunk_size,
        vocabulary_mask=vocabulary_mask,
    )


def _score_logprobs_from_logits(
    logits: torch.Tensor,
    labels: torch.Tensor,
    inplace_backward: bool = True,
) -> torch.Tensor:
    if logits.is_cuda and logits.shape[-1] == INKLING2_VOCAB_SIZE:
        return _inkling2_logprobs_from_logits(logits, labels, inplace_backward=inplace_backward)
    try:
        return _inkling2_logprobs_from_logits(logits, labels, inplace_backward=inplace_backward)
    except RuntimeError:
        log_probs = F.log_softmax(logits.float(), dim=-1)
        return log_probs.gather(-1, labels.long().unsqueeze(-1)).squeeze(-1)


def _score_entropy_from_logits(logits: torch.Tensor) -> torch.Tensor:
    return _inkling2_entropy_from_logits(logits)


def score_hidden_rows(
    hidden: torch.Tensor,
    weight: torch.Tensor,
    request: Any,
    *,
    softcap: float | None = INKLING2_FINAL_LOGIT_SOFTCAP,
    linear=None,
) -> dict[str, torch.Tensor]:
    """Score valid Inkling-2 rows in bounded chunks with FP32 ``lm_head`` + FP32 softcap."""
    vocab_mask = getattr(request, "vocabulary_mask", None)
    has_mask = vocab_mask is not None
    hidden_dim = int(hidden.shape[-1])
    if (
        (linear is None or linear is _head_linear_fp32)
        and not request.calculate_entropy
        and not request.calculate_sum_pi_squared
        and hidden.is_cuda
        and hidden.dtype is torch.bfloat16
        and hidden_dim >= 64
        and hidden_dim % 64 == 0
        and weight.ndim == 2
        and weight.shape == (INKLING2_VOCAB_SIZE, hidden_dim)
        and weight.dtype in (torch.bfloat16, torch.float32)
        and weight.device == hidden.device
        and is_sm100(hidden.device)
    ):
        valid, temperatures = validate_and_select_scoring_rows(
            hidden,
            weight,
            request,
            error_prefix="Inkling-2",
            require_vocabulary_mask=has_mask,
            reject_empty_in_metadata=True,
            require_nonempty=True,
        )
        temps_arg = resolve_untempered_temperatures(
            temperatures,
            temperature_is_one=getattr(request, "temperature_is_one", None),
            raw_temperatures=request.temperatures,
        )
        labels = request.labels.reshape(-1).to(device=valid.device, dtype=torch.int64).contiguous()
        selected = _run_inkling2_fused_selected_head(
            valid,
            weight,
            labels,
            softcap=softcap,
            temperatures=temps_arg,
            vocabulary_mask=vocab_mask,
            chunk_size=request.chunk_size,
        )
        return {"log_probs": selected}

    base_linear = _head_linear_fp32 if linear is None else linear

    def _softcapped_fp32_linear(h: torch.Tensor, w: torch.Tensor) -> torch.Tensor:
        z = base_linear(h, w)
        return apply_inkling2_logit_softcap_fp32(z, softcap)

    # Pass softcap=None to score_chunked_lm_head_rows because _softcapped_fp32_linear
    # applies Inkling-2's exact FP32 softcap (avoiding Gemma's BF16 softcap path).
    return score_chunked_lm_head_rows(
        hidden,
        weight,
        request,
        linear=_softcapped_fp32_linear,
        logprobs_fn=_score_logprobs_from_logits,
        entropy_fn=_score_entropy_from_logits,
        error_prefix="Inkling-2",
        softcap=None,
        require_vocabulary_mask=has_mask,
        reject_empty_in_metadata=True,
    )


_head_forward = make_chunked_head_forward(
    module_name=__name__,
    scoring_kwarg="_inkling2_scoring",
    dense_head_attr="_inkling2_dense_head_forward",
    linear_fn=_head_linear_fp32,
    softcap_attr="_inkling2_output_softcap",
)


def _setup_inkling2_head(model: torch.nn.Module, head: torch.nn.Module) -> None:
    cfg = getattr(model, "config", None)
    text_cfg = cfg.get_text_config() if cfg is not None and hasattr(cfg, "get_text_config") else cfg
    softcap = getattr(text_cfg, "final_logit_softcapping", INKLING2_FINAL_LOGIT_SOFTCAP)
    head._inkling2_output_softcap = float(softcap) if softcap is not None else None


def install_chunked_output(model: torch.nn.Module) -> None:
    """Install bounded-memory chunked FP32 softcapped LM-head scoring hooks on ``model``."""
    install_chunked_output_hooks(
        model,
        error_prefix="Inkling-2",
        scoring_kwarg="_inkling2_scoring",
        score_result_key="inkling2_scores",
        installed_attr="_inkling2_chunked_output_installed",
        dense_head_attr="_inkling2_dense_head_forward",
        head_forward_fn=_head_forward,
        setup_head_fn=_setup_inkling2_head,
        pop_extra_kwargs=("num_items_in_batch",),
        check_installed_first=True,
    )


__all__ = [
    "INKLING2_DEFAULT_OUTPUT_CHUNK_SIZE",
    "INKLING2_FINAL_LOGIT_SOFTCAP",
    "INKLING2_HEAD_BWD_VOCAB_ALIGN",
    "INKLING2_HEAD_HIDDEN_SIZE",
    "INKLING2_VOCAB_SIZE",
    "ScoringRequest",
    "_head_linear_fp32",
    "align_inkling2_vocab_dim",
    "aligned_bf16_head_linear_backward",
    "install_chunked_output",
    "score_hidden_rows",
]
