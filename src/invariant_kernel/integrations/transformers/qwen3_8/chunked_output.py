# Copyright (c) 2026 ByteDance Ltd. and/or its affiliates
# SPDX-License-Identifier: MIT

"""Bounded-memory Qwen3.8 HF scoring using the unchanged invariant providers.

This VeRL scoring seam calls the LM-head module through its native FSDP boundary,
so a separately sharded head gathers its own Parameters before block scoring.
Decoder inputs/residuals remain dense/right-padded.
On SM100/B200, un-tempered selected-only scoring routes through the shared fused
chunked autograd path in ``_chunked_output_base`` using the 0-ULP SM100 LM-head
projection (with fused per-row max when unmasked), the split-tile 0-ULP
selected-logprob reduction, tail-absorbing chunk scheduling, and the fast
in-place 2-pass online VJP. Entropy and ``sum(p^2)`` requests stay on that path
when every temperature is exactly ``1`` (the metrics ride the exp-sum pass);
greedy ``0`` rows, and requests with ``fused_aux_metrics=False``, keep the chunked
route and its BF16, clamped-temperature metrics. The route is chosen for the whole
request, so with the default a ``T = 1`` row's metrics depend on whether its request
also holds a ``T != 1`` row; ``fused_aux_metrics=False`` removes that dependence.
"""
from __future__ import annotations

from typing import Any

import torch

from invariant_kernel.kernels.common.arch import is_sm100
from invariant_kernel.kernels.qwen38.spec import ALL_QWEN4_SPECS
from .._chunked_output_base import (
    FusedSelectedHeadSpec,
    VocabularyScoringRequest as ScoringRequest,
    as_fp32,
    entropy_from_logits,
    fused_aux_kwargs,
    fused_head_admits_aux_metrics,
    fused_scores_to_dict,
    fused_selected_head_backward,
    fused_selected_head_forward,
    install_chunked_output_hooks,
    make_chunked_head_forward,
    plan_head_chunks,
    run_fused_selected_head,
    score_chunked_lm_head_rows,
    validate_and_select_scoring_rows,
)
from .._invariant_logprob_base import masked_vocab_entropy_from_logits
from .invariant_logprob import _QWEN38_VOCAB_SIZE, _qwen38_logprobs_from_logits

verl_entropy_from_logits = entropy_from_logits

_ALLOWED_HEAD_HIDDEN_SIZES: frozenset[int] = frozenset(
    s.hidden_size for s in ALL_QWEN4_SPECS
)


def _qwen38_head_spec(hidden_size: int) -> FusedSelectedHeadSpec:
    from invariant_kernel.kernels.qwen38.linear_sm100 import (
        run_qwen38_head_sm100_linear_into,
        run_qwen38_head_sm100_linear_with_rowmax_into,
    )

    return FusedSelectedHeadSpec(
        vocab_size=_QWEN38_VOCAB_SIZE,
        hidden_size=int(hidden_size),
        error_prefix="Qwen3.8",
        max_contiguous_4=False,
        linear_into=run_qwen38_head_sm100_linear_into,
        linear_with_rowmax_into=run_qwen38_head_sm100_linear_with_rowmax_into,
    )


def _plan_head_chunks(
    rows: int,
    chunk_size: int,
    *,
    mode: str = "forward",
) -> list[tuple[int, int]]:
    return plan_head_chunks(rows, chunk_size, mode=mode, error_prefix="Qwen3.8")


def qwen38_fused_selected_head_forward(
    hidden: torch.Tensor,
    weight_bf16: torch.Tensor,
    labels: torch.Tensor,
    *,
    chunk_size: int = 1024,
    vocabulary_mask: torch.Tensor | None = None,
) -> torch.Tensor:
    """0-ULP SM100 chunked selected-logprob forward for Qwen4-family ``(248320, H)``."""
    return fused_selected_head_forward(
        hidden,
        weight_bf16,
        labels,
        spec=_qwen38_head_spec(int(weight_bf16.shape[1])),
        chunk_size=chunk_size,
        vocabulary_mask=vocabulary_mask,
    )


def qwen38_fused_selected_head_backward(
    hidden: torch.Tensor,
    weight_bf16: torch.Tensor,
    labels: torch.Tensor,
    grad_selected: torch.Tensor,
    *,
    chunk_size: int = 1024,
    vocabulary_mask: torch.Tensor | None = None,
    need_h: bool = True,
    need_w: bool = True,
) -> tuple[torch.Tensor | None, torch.Tensor | None]:
    """SM100 chunked selected-logprob backward with in-place online VJP and FP32 ``dW``."""
    return fused_selected_head_backward(
        hidden,
        weight_bf16,
        labels,
        grad_selected,
        spec=_qwen38_head_spec(int(weight_bf16.shape[1])),
        chunk_size=chunk_size,
        vocabulary_mask=vocabulary_mask,
        need_h=need_h,
        need_w=need_w,
    )


def _qwen38_entropy_from_logits(logits: torch.Tensor) -> torch.Tensor:
    return masked_vocab_entropy_from_logits(
        logits,
        vocab_size=_QWEN38_VOCAB_SIZE,
        original_entropy=verl_entropy_from_logits,
    )


class _RolloutTemperature(torch.autograd.Function):
    """vLLM V2's FP32 temperature kernel, with the ordinary divide VJP.

    Model Runner V2 copies the logits to FP32 once any request needs logits
    processing and divides them in place with its Triton ``apply_temperature``
    (rows at T = 0 or 1 are left untouched). The same kernel runs here on an
    FP32 copy; its in-place store is invisible to autograd, hence the wrapper.
    """

    @staticmethod
    def forward(ctx, logits, temperature):
        scaled = logits.detach().to(torch.float32, copy=True).contiguous()
        temperature = temperature.detach().float().contiguous()
        if scaled.is_cuda:
            from vllm.v1.worker.gpu.sample.gumbel import apply_temperature

            rows = torch.arange(scaled.shape[0], device=scaled.device, dtype=torch.int32)
            apply_temperature(scaled, rows, temperature)
        else:  # CPU reference for tests
            skip = (temperature == 0) | (temperature == 1)
            scaled = scaled / torch.where(skip, torch.ones_like(temperature), temperature).unsqueeze(-1)
        ctx.save_for_backward(temperature)
        ctx.logits_dtype = logits.dtype
        return scaled

    @staticmethod
    def backward(ctx, grad):
        temperature, = ctx.saved_tensors
        divisor = torch.where((temperature == 0) | (temperature == 1), torch.ones_like(temperature), temperature)
        return (grad / divisor.unsqueeze(-1)).to(ctx.logits_dtype), None


# Temperature classes of one scoring request, ordered so a row's class is a max-reduction.
_TEMPERATURE_UNIT = 0  # every row samples at exactly T == 1
_TEMPERATURE_GREEDY = 1  # T in {0, 1} with at least one greedy 0 row
_TEMPERATURE_PROCESSED = 2  # some row needs vLLM V2 FP32 temperature scaling


def _qwen38_temperature_class(request: Any) -> int:
    """Classify ``request.temperatures`` as unit / greedy / processed with at most one sync.

    Resolves on CPU with zero GPU->CPU sync whenever ``request.temperature_is_one``
    is ``True`` or ``request.temperatures`` is ``None`` / a Python scalar. When
    ``temperature_is_one`` is ``False`` on a tensor, VeRL may still have packed
    greedy ``0.0`` or per-sample ``{0.0, 1.0}`` temperatures, so inspect values
    rather than assuming ``T not in {0, 1}``.
    """
    if getattr(request, "temperature_is_one", None) is True:
        return _TEMPERATURE_UNIT
    raw_temps = request.temperatures
    if raw_temps is None:
        return _TEMPERATURE_UNIT
    if isinstance(raw_temps, (int, float)) and not isinstance(raw_temps, bool):
        value = float(raw_temps)
        if value == 1.0:
            return _TEMPERATURE_UNIT
        return _TEMPERATURE_GREEDY if value == 0.0 else _TEMPERATURE_PROCESSED
    if isinstance(raw_temps, torch.Tensor):
        temperatures = as_fp32(raw_temps, "temperatures")
        if temperatures.numel() == 0:
            return _TEMPERATURE_UNIT
        per_row = (temperatures != 1).to(torch.int8) + (
            (temperatures != 0) & (temperatures != 1)
        ).to(torch.int8)
        return int(per_row.max().item())
    return _TEMPERATURE_GREEDY


def _is_qwen38_temperature_processed(request: Any) -> bool:
    """Return True when any row needs vLLM V2 FP32 temperature scaling (``T not in {0, 1}``)."""
    return _qwen38_temperature_class(request) == _TEMPERATURE_PROCESSED


def score_hidden_rows(hidden, weight, request: ScoringRequest, *, linear=None):
    if linear is None:
        linear = _head_linear
    # vLLM V2 decides per step: any row needing processing sends FP32 logits to
    # the logprob kernel, otherwise the BF16 logits go directly.
    temperature_class = _qwen38_temperature_class(request)
    processed = temperature_class == _TEMPERATURE_PROCESSED

    hidden_dim = int(hidden.shape[-1])
    if (
        linear is _head_linear
        and not processed
        and fused_head_admits_aux_metrics(request)
        # The fused head takes auxiliary metrics from the logits the log-probability uses,
        # which for a greedy row are the raw logits; the chunked route reports that row's
        # metrics at the clamped temperature, so only all-unit requests may move.
        and (
            not (request.calculate_entropy or request.calculate_sum_pi_squared)
            or temperature_class == _TEMPERATURE_UNIT
        )
        and hidden.is_cuda
        and hidden.dtype is torch.bfloat16
        and hidden_dim in _ALLOWED_HEAD_HIDDEN_SIZES
        and weight.shape == (_QWEN38_VOCAB_SIZE, hidden_dim)
        and weight.dtype in (torch.bfloat16, torch.float32)
        and weight.device == hidden.device
        and is_sm100(hidden.device)
    ):
        valid, _ = validate_and_select_scoring_rows(
            hidden,
            weight,
            request,
            error_prefix="Qwen3.8",
            require_vocabulary_mask=True,
            require_nonempty=True,
        )
        labels = request.labels.reshape(-1).long().contiguous()
        scores = run_fused_selected_head(
            valid,
            weight,
            labels,
            spec=_qwen38_head_spec(hidden_dim),
            vocabulary_mask=request.vocabulary_mask,
            chunk_size=request.chunk_size,
            **fused_aux_kwargs(request),
        )
        return fused_scores_to_dict(scores, request)

    return score_chunked_lm_head_rows(
        hidden,
        weight,
        request,
        linear=linear,
        logprobs_fn=_qwen38_logprobs_from_logits,
        entropy_fn=_qwen38_entropy_from_logits,
        error_prefix="Qwen3.8",
        require_vocabulary_mask=True,
        temper_fn=_RolloutTemperature.apply if processed else None,
        clamp_temperature_before_logprob=False,
        clamp_aux_temperature=True,
    )


def _head_linear(hidden_states, weight):
    """Score the head through the shared wrapper and Qwen3.8's own 0-ULP kernel.

    On SM100/B200 with BF16 ``(248320, 2560)`` head projections, dispatches to
    ``run_qwen38_head_sm100_linear_into`` (Lean UMMA / QuACK / DeepGEMM), which
    preserves exact ``UMMA_K = 16`` BF16->FP32 TMEM accumulation and 0-ULP bitwise
    parity with vLLM's ``matmul_persistent(..., block_k=128)`` on TP4 ``(62080, 2560)``
    shards. Off-SM100 or non-standard shapes fall back to ``matmul_persistent(..., block_k=128)``.
    """
    from invariant_kernel.kernels.common.training_vision import matmul_persistent

    from ..controlled_linear import controlled_linear

    def _forward_gemm(x: torch.Tensor, w: torch.Tensor) -> torch.Tensor:
        if (
            x.is_cuda
            and x.dtype is torch.bfloat16
            and w.dtype is torch.bfloat16
            and x.ndim == 2
            and int(x.shape[1]) in _ALLOWED_HEAD_HIDDEN_SIZES
            and w.shape == (_QWEN38_VOCAB_SIZE, int(x.shape[1]))
            and is_sm100(x.device)
        ):
            from invariant_kernel.kernels.qwen38.linear_sm100 import (
                run_qwen38_head_sm100_linear_into,
            )

            x_c = x if x.is_contiguous() else x.contiguous()
            w_c = w if w.is_contiguous() else w.contiguous()
            out = torch.empty((x_c.shape[0], _QWEN38_VOCAB_SIZE), device=x_c.device, dtype=torch.bfloat16)
            run_qwen38_head_sm100_linear_into(x_c, w_c, out)
            return out
        # BLOCK_K=128 fallback matches QWEN38_TP4_SM100_LINEAR_CONFIGS[(62080, 2560)].block_k.
        return matmul_persistent(x, w.t(), block_k=128)

    return controlled_linear(
        hidden_states,
        weight,
        _forward_gemm,
        allow_cpu_reference=not hidden_states.is_cuda,
    )


_head_forward = make_chunked_head_forward(
    module_name=__name__,
    scoring_kwarg="_qwen38_scoring",
    dense_head_attr="_qwen38_dense_head_forward",
    linear_fn=_head_linear,
)


def _validate_qwen38_head(head: torch.nn.Module) -> None:
    if not isinstance(head, torch.nn.Linear) or head.bias is not None:
        raise RuntimeError("Qwen3.8 scoring requires the native bias-free Linear head")


def install_chunked_output(model):
    # VeRL separately shards untied lm_head. Calling the module is mandatory:
    # direct access to lm_head.weight from the root would bypass its all-gather.
    install_chunked_output_hooks(
        model,
        error_prefix="Qwen3.8",
        scoring_kwarg="_qwen38_scoring",
        score_result_key="qwen38_scores",
        installed_attr="_qwen38_chunked_output_installed",
        dense_head_attr="_qwen38_dense_head_forward",
        head_forward_fn=_head_forward,
        validate_head_fn=_validate_qwen38_head,
    )
