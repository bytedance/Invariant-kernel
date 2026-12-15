# Copyright (c) 2026 ByteDance Ltd. and/or its affiliates
# SPDX-License-Identifier: MIT

"""Opt-in streaming head retaining the current Gemma scoring semantics.

Preserves controlled forward GEMM, BF16 softcap, FP32 per-row selected-logprob
temperatures, the two suppressed IDs, and VeRL's unchanged entropy and
sum-pi-squared branches under the caller's autocast policy. Backward recomputes
one vocabulary chunk and bounded scoring-row slices, streaming its weight
gradient into an FP32 accumulator. No Parameter is replaced.
"""
from __future__ import annotations
from invariant_kernel.kernels.common.arch import is_sm100

from types import MethodType

import torch

from invariant_kernel.kernels.gemma4.head import selected as _gemma4_selected_head
from .._chunked_output_base import (
    as_fp32,
    ensure_head_weight_dtype,
    entropy_from_logits,
    sum_pi_squared_from_logits,
    validate_and_select_scoring_rows,
)
from ._installation import modules_before_fsdp
from .chunked_output import install_chunked_output, score_hidden_rows
from .invariant_linear import gemma4_controlled_linear


class _Selected(torch.autograd.Function):
    @staticmethod
    def forward(ctx, logits, labels, temperatures):
        from invariant_kernel.kernels.gemma4.head.selected import selected_forward
        selected, state = selected_forward(logits, labels, temperatures)
        ctx.save_for_backward(logits, labels, temperatures, state)
        return selected

    @staticmethod
    def backward(ctx, gradient):
        from invariant_kernel.kernels.gemma4.head.selected import selected_backward
        logits, labels, temperatures, state = ctx.saved_tensors
        return selected_backward(logits, labels, temperatures, state, gradient), None, None


def _scores(logits, labels, temperatures, softcap, entropy, sum_pi_squared):
    if softcap is not None:
        logits = torch.tanh(logits / softcap) * softcap
    outputs = [_Selected.apply(logits, labels, temperatures)]
    if entropy or sum_pi_squared:
        aux = logits / temperatures.to(logits.dtype).unsqueeze(-1)
        if entropy:
            outputs.append(entropy_from_logits(aux))
        if sum_pi_squared:
            outputs.append(sum_pi_squared_from_logits(aux))
    return tuple(outputs)


def _forward_scores(logits, labels, temperatures, softcap, entropy, sum_pi_squared):
    """Reuse the identical native normalization in the two auxiliary scores.

    This runs inside the custom Function's no-grad forward. Keep ``_scores``
    unchanged for the autograd fallback: sharing a node there would change the
    order of BF16 gradient accumulation. The native forward primitives, their
    input dtypes, and every arithmetic rounding boundary remain the same.
    """
    if not (entropy and sum_pi_squared):
        return _scores(logits, labels, temperatures, softcap, entropy, sum_pi_squared)
    if softcap is not None:
        logits = torch.tanh(logits / softcap) * softcap
    selected = _Selected.apply(logits, labels, temperatures)
    aux = logits / temperatures.to(logits.dtype).unsqueeze(-1)
    vectorized = (not torch.is_grad_enabled() and torch.is_autocast_enabled("cuda")
                  and torch.get_autocast_dtype("cuda") == torch.bfloat16
                  and aux.dtype == torch.bfloat16 and aux.is_contiguous())
    if vectorized:
        from invariant_kernel.kernels.gemma4.head.auxiliary import prepare_head_auxiliary
        from invariant_kernel.kernels.gemma4.head.logsumexp import head_logsumexp
        # Autocast normally converts this same BF16 input independently for
        # both native reductions. Keep their exact FP32 inputs and arithmetic,
        # sharing only the conversion and releasing it before the product.
        aux_fp32 = prepare_head_auxiliary(aux, 0, block=1024)
        normalization = head_logsumexp(aux_fp32)
        probabilities = torch.nn.functional.softmax(aux_fp32, dim=-1)
        del aux_fp32
    else:
        probabilities = torch.nn.functional.softmax(aux, dim=-1)
        normalization = torch.logsumexp(aux, dim=-1)
    entropy_value = normalization - torch.sum(probabilities * aux, dim=-1)
    del probabilities
    doubled = prepare_head_auxiliary(aux, 1, block=1024) if vectorized else 2.0 * aux
    doubled_normalization = head_logsumexp(doubled) if vectorized else torch.logsumexp(doubled, dim=-1)
    squared = torch.exp(doubled_normalization - 2.0 * normalization)
    return selected, entropy_value, squared


def _autograd_scoring_vjp(logits, labels, temperatures, softcap, entropy, sum_pi_squared,
                         gradients, autocast_options):
    """Bound vocabulary intermediates while retaining the joint scoring VJP.

    Each row is independent. Only backward's temporary scoring graph is split
    into 128-row slices; forward and the controlled GEMM/dW chunk are unchanged.
    This avoids overlapping a full 1024-row auxiliary VJP with persistent dW.
    """
    if all(gradient is None for gradient in gradients):
        return None
    rows = logits.shape[0]
    output = torch.empty_like(logits) if rows > 128 else None
    for start in range(0, rows, 128):
        stop = min(rows, start + 128)
        with torch.enable_grad(), torch.autocast(
            "cuda", enabled=autocast_options[0], dtype=autocast_options[1]
        ):
            leaf = logits[start:stop].detach().requires_grad_(True)
            scores = _scores(leaf, labels[start:stop], temperatures[start:stop], softcap,
                             entropy, sum_pi_squared)
            active = [(score, gradient[start:stop]) for score, gradient in zip(scores, gradients)
                      if gradient is not None]
            contribution, = torch.autograd.grad(tuple(score for score, _ in active), leaf,
                                                tuple(gradient for _, gradient in active))
        if output is None:
            return contribution
        output[start:stop].copy_(contribution)
        del leaf, scores, active, contribution
    return output


def _scoring_vjp(logits, labels, temperatures, softcap, entropy, sum_pi_squared,
                 gradients, autocast_options, *, out=None, row_chunk=128, workspace=None):
    # Selected-only softcap + log-softmax VJP runs identical BF16/FP32 math
    # regardless of CUDA autocast (only entropy/sum_pi_squared depend on
    # autocast promotion). VeOmni FSDP2 runs without an outer torch.autocast,
    # so enabling scoring_vjp for selected-only avoids the 512-slice eager VJP.
    if autocast_options == (True, torch.bfloat16) or (not entropy and not sum_pi_squared):
        from invariant_kernel.kernels.gemma4.head.vjp import scoring_vjp
        return scoring_vjp(logits, labels, temperatures, softcap, entropy,
                           sum_pi_squared, gradients, row_chunk=row_chunk, out=out,
                           workspace=workspace)
    return _autograd_scoring_vjp(logits, labels, temperatures, softcap, entropy,
                                 sum_pi_squared, gradients, autocast_options)


class _FusedHead(torch.autograd.Function):
    @staticmethod
    def forward(ctx, hidden, weight, labels, temperatures, softcap, chunk, entropy, sum_pi_squared):
        ctx.save_for_backward(hidden, weight, labels, temperatures)
        ctx.options = (softcap, chunk, entropy, sum_pi_squared)
        # VeRL invokes this head under BF16 autocast. Its unchanged auxiliary
        # callbacks then produce FP32; direct callers without autocast retain
        # the existing BF16 branch. Recompute must restore this forward policy.
        ctx.autocast_options = (torch.is_autocast_enabled("cuda"), torch.get_autocast_dtype("cuda"))
        ctx.set_materialize_grads(False)
        materialized_weight = ensure_head_weight_dtype(
            weight, device=hidden.device, dtype=hidden.dtype
        )
        fast_selected = not entropy and not sum_pi_squared
        if (
            fast_selected
            and hidden.is_cuda
            and hidden.dtype == torch.bfloat16
            and hidden.ndim == 2
            and hidden.shape[1] == 2816
            and materialized_weight.shape == (262144, 2816)
            and is_sm100(hidden.device)
            and (softcap is None or float(softcap) == 30.0)
        ):
            from invariant_kernel.kernels.gemma4.linear_sm100 import (
                run_sm100_linear_into,
                run_sm100_linear_softcap30_into,
            )
            from invariant_kernel.kernels.gemma4.linear import _load_deep_gemm

            rows = hidden.shape[0]
            selected_out = torch.empty(rows, device=hidden.device, dtype=torch.float32)
            if rows == 0:
                return (selected_out,)
            torch.cuda.set_device(hidden.device)
            # Packed varlen 32K/64K microbatches score (T - num_seqs) rows (e.g. 32760 / 65520),
            # so threshold at 32000 to avoid dropping from 2048-row chunks back to 1024-row chunks.
            fwd_chunk = 2048 if (chunk >= 1024 and rows >= 32000) else min(rows, chunk)
            logits_buf = torch.empty((fwd_chunk, 262144), device=hidden.device, dtype=torch.bfloat16)
            ws = {}
            h_contig = hidden if hidden.is_contiguous() else hidden.contiguous()
            for start in range(0, rows, fwd_chunk):
                stop = min(rows, start + fwd_chunk)
                n = stop - start
                h_slice = h_contig[start:stop]
                l_slice = logits_buf[:n]
                if softcap is not None and n > 256:
                    run_sm100_linear_softcap30_into(
                        h_slice, materialized_weight, l_slice, load_deep_gemm_fn=_load_deep_gemm
                    )
                    slice_cap = None
                    slice_inplace = False
                else:
                    run_sm100_linear_into(
                        h_slice, materialized_weight, l_slice, load_deep_gemm_fn=_load_deep_gemm
                    )
                    slice_cap = softcap
                    slice_inplace = True
                _gemma4_selected_head.selected_forward(
                    l_slice,
                    labels[start:stop],
                    temperatures[start:stop],
                    softcap=slice_cap,
                    inplace=slice_inplace,
                    out=selected_out[start:stop],
                    need_state=False,
                    workspace=ws,
                )
            return (selected_out,)
        pieces = []
        for start in range(0, hidden.shape[0], chunk):
            stop = min(hidden.shape[0], start+chunk)
            logits = gemma4_controlled_linear(hidden[start:stop], materialized_weight)
            if (
                fast_selected
                and logits.is_cuda
                and logits.dtype == torch.bfloat16
                and logits.is_contiguous()
                and logits.ndim == 2
                and logits.shape[1] == 262144
            ):
                pieces.append(
                    (
                        _gemma4_selected_head.selected_forward(
                            logits,
                            labels[start:stop],
                            temperatures[start:stop],
                            softcap=softcap,
                            inplace=True,
                        )[0],
                    )
                )
            else:
                pieces.append(_forward_scores(logits, labels[start:stop], temperatures[start:stop], softcap,
                                      entropy, sum_pi_squared))
        return tuple(torch.cat([piece[index] for piece in pieces])
                     for index in range(1+int(entropy)+int(sum_pi_squared)))

    @staticmethod
    def backward(ctx, *gradients):
        hidden, weight, labels, temperatures = ctx.saved_tensors
        softcap, chunk, entropy, sum_pi_squared = ctx.options
        need_h, need_w = ctx.needs_input_grad[:2]
        fast_selected = not entropy and not sum_pi_squared
        bwd_chunk = (
            2048
            if (
                fast_selected
                and chunk >= 1024
                and hidden.shape[0] >= 32000
                and hidden.is_cuda
                and hidden.dtype == torch.bfloat16
                and is_sm100(hidden.device)
            )
            else chunk
        )
        multi_chunk = hidden.shape[0] > bwd_chunk
        dw = None
        with torch.cuda.device(hidden.device), torch.autocast("cuda", enabled=False):
            if all(grad is None for grad in gradients):
                return (torch.zeros_like(hidden) if need_h else None,
                        torch.zeros_like(weight) if need_w else None, None, None, None, None, None, None)
            dh = torch.empty_like(hidden) if need_h else None
            materialized_weight = ensure_head_weight_dtype(
                weight, device=hidden.device, dtype=hidden.dtype
            )
            vjp_ws = {}
            for start in range(0, hidden.shape[0], bwd_chunk):
                stop = min(hidden.shape[0], start+bwd_chunk)
                h = hidden[start:stop]
                # GEMM is recomputed with the same controlled provider. Only
                # the post-GEMM scoring graph is needed for its VJP.
                logits = gemma4_controlled_linear(h, materialized_weight)
                vjp_out = (
                    logits
                    if (
                        fast_selected
                        and logits.is_cuda
                        and logits.dtype == torch.bfloat16
                        and logits.is_contiguous()
                        and logits.ndim == 2
                        and logits.shape[1] == 262144
                    )
                    else None
                )
                dz = _scoring_vjp(
                    logits, labels[start:stop], temperatures[start:stop], softcap,
                    entropy, sum_pi_squared,
                    tuple(grad[start:stop] if grad is not None else None for grad in gradients),
                    ctx.autocast_options,
                    out=vjp_out,
                    row_chunk=(stop - start) if vjp_out is not None else 128,
                    workspace=vjp_ws if vjp_out is not None else None,
                )
                del logits
                if need_h:
                    torch.mm(dz, materialized_weight, out=dh[start:stop])
                if need_w:
                    if dw is None:
                        # A single chunk needs no accumulator. Match the
                        # controlled linear's BF16 dW before any master cast.
                        dw = torch.empty_like(weight, dtype=torch.float32 if multi_chunk else hidden.dtype)
                    if multi_chunk:
                        torch.addmm(dw, dz.t(), h, beta=0 if start == 0 else 1,
                                    out_dtype=torch.float32, out=dw)
                    else:
                        torch.mm(dz.t(), h, out=dw)
                del dz
        return dh, dw.to(weight.dtype) if need_w else None, None, None, None, None, None, None


def fused_score_hidden_rows(hidden, weight, request, *, softcap=None):
    # Preserve the complete existing behavior outside the explicitly fused
    # CUDA/BF16 path, including differentiable temperature on direct callers.
    def linear(x, w):
        return gemma4_controlled_linear(x, w, allow_reference_on_cpu=not x.is_cuda)
    temperatures = as_fp32(request.temperatures, "temperatures")
    if (not hidden.is_cuda or hidden.dtype != torch.bfloat16
            or weight.shape[0] != 262144 or temperatures.requires_grad):
        return score_hidden_rows(hidden, weight, request, softcap=softcap, linear=linear)
    if not is_sm100(hidden.device):
        raise RuntimeError("Gemma fused head requires B200/SM100")
    if weight.dtype not in (torch.bfloat16, torch.float32) or weight.device != hidden.device:
        raise ValueError("Gemma fused head weight must be BF16/FP32 on the hidden device")
    valid, temperatures = validate_and_select_scoring_rows(
        hidden,
        weight,
        request,
        error_prefix="Gemma",
        reject_empty_in_metadata=True,
    )
    labels = request.labels.reshape(-1).long().contiguous()
    temperatures = temperatures.reshape(-1).clamp(min=1e-8).contiguous()
    if labels.device != hidden.device or temperatures.device != hidden.device:
        raise ValueError("Gemma scoring metadata must be on the hidden device")
    # Keep invalid-label behavior fail-closed before the selected-only device
    # gather. The async assertion remains capture-compatible.
    torch._assert_async(((labels >= 0) & (labels < weight.shape[0])).all(),
                        "Gemma scoring label is outside the vocabulary")
    with torch.cuda.device(hidden.device):
        values = _FusedHead.apply(valid, weight, labels, temperatures, softcap, request.chunk_size,
                                  request.calculate_entropy, request.calculate_sum_pi_squared)
    names = ["log_probs"]
    if request.calculate_entropy:
        names.append("entropy")
    if request.calculate_sum_pi_squared:
        names.append("sum_pi_squared")
    return dict(zip(names, values))


def _fused_head_forward(self, hidden_states, *, _gemma4_scoring=None):
    if _gemma4_scoring is None:
        return self._gemma4_dense_head_forward(hidden_states)
    return fused_score_hidden_rows(hidden_states, self.weight, _gemma4_scoring,
                                   softcap=self._gemma4_output_softcap)


def install_gemma4_fused_head(model):
    """Install explicitly before FSDP, preserving tied weight/module hooks."""
    modules_before_fsdp(model, "install Gemma fused head")
    if getattr(model, "_gemma4_fused_head_installed", False):
        if getattr(model.lm_head.forward, "__func__", None) is not _fused_head_forward:
            raise RuntimeError("Gemma fused head installation flag differs from the actual forward")
        return {"installed": 0, "already_installed": 1}
    install_chunked_output(model)
    from .chunked_output import _head_forward
    head = model.lm_head
    if getattr(head.forward, "__func__", None) is not _head_forward:
        raise RuntimeError("Gemma fused head requires the existing chunked scoring head")
    head.forward = MethodType(_fused_head_forward, head)
    model._gemma4_fused_head_installed = True
    return {"installed": 1, "already_installed": 0}


__all__ = ["fused_score_hidden_rows", "install_gemma4_fused_head"]
