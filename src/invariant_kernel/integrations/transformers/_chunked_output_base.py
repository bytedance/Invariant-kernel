# Copyright (c) 2026 ByteDance Ltd. and/or its affiliates
# SPDX-License-Identifier: MIT

"""Shared bounded-memory chunked LM-head scoring and FSDP hook installation."""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass
import sys
from types import MethodType
from typing import Any

import torch
from torch.utils.checkpoint import checkpoint

from invariant_kernel.kernels.common.logprob.vocab_ops import (
    _sparse_vocab_mask_fill_kernel,
    apply_sparse_vocab_mask,
)


def plan_head_chunks(
    rows: int,
    chunk_size: int,
    *,
    mode: str = "forward",
    error_prefix: str = "Output",
) -> list[tuple[int, int]]:
    """Plan bounded-memory row chunks with large-M scaling and small-tail absorption.

    Small remainder tails (``<= base // 4``) are absorbed into the preceding chunk so
    ``+1`` / non-aligned lengths (e.g. ``1025``, ``8193``, ``16385``) never trigger an
    extra full LM-head weight / dW scan.
    """
    if rows <= 0:
        return []
    if chunk_size <= 0:
        raise ValueError(f"{error_prefix} output chunk size must be positive")
    if mode == "forward":
        if chunk_size >= 1024 and rows >= 262_144:
            base = 4096
        elif chunk_size >= 1024 and rows >= 32_768:
            base = 2048
        else:
            base = chunk_size
    else:
        base = 2048 if (chunk_size >= 1024 and rows >= 32_768) else chunk_size

    if rows <= base:
        return [(0, rows)]

    rem = rows % base
    chunks: list[tuple[int, int]] = []
    if 0 < rem <= base // 4:
        stop_regular = rows - base - rem
        for start in range(0, stop_regular, base):
            chunks.append((start, start + base))
        chunks.append((stop_regular, rows))
    else:
        for start in range(0, rows, base):
            chunks.append((start, min(rows, start + base)))
    return chunks


# BF16 in-place dW accumulation cap: <=16 chunks bounds random-walk drift (1-cos <= 1.5e-5) while saving 3.0+ GiB HBM.
_MAX_BF16_DW_CHUNKS = 16


def entropy_from_logits(logits: torch.Tensor) -> torch.Tensor:
    """Compute Shannon entropy from logits in pure PyTorch without ``0 * -inf`` NaNs."""
    probabilities = torch.nn.functional.softmax(logits, dim=-1)
    finite_operand = logits.masked_fill(torch.isneginf(logits), 0.0)
    return torch.logsumexp(logits, dim=-1) - torch.sum(probabilities * finite_operand, dim=-1)


def sum_pi_squared_from_logits(logits: torch.Tensor) -> torch.Tensor:
    """Compute exact ``sum(p^2)`` from logits in pure PyTorch without framework dependencies."""
    return torch.exp(
        torch.logsumexp(2.0 * logits, dim=-1) - 2.0 * torch.logsumexp(logits, dim=-1)
    )


verl_entropy_from_logits = entropy_from_logits


def ensure_head_weight_dtype(
    weight: torch.Tensor,
    *,
    device: torch.device,
    dtype: torch.dtype,
) -> torch.Tensor:
    """Return a contiguous LM-head weight tensor on ``device`` with ``dtype``."""
    if weight.dtype is dtype and weight.device == device and weight.is_contiguous():
        return weight
    return weight.to(device=device, dtype=dtype).contiguous()


def ensure_device_contiguous(
    tensor: torch.Tensor | None,
    device: torch.device,
) -> torch.Tensor | None:
    """Return a contiguous copy of ``tensor`` on ``device`` (or ``None``)."""
    if tensor is None:
        return None
    if tensor.device == device and tensor.is_contiguous():
        return tensor
    return tensor.to(device=device).contiguous()


def fp32_bits(value: torch.Tensor) -> torch.Tensor:
    """FP32 values as int32 bits, which FSDP's floating-input cast leaves alone."""
    return value.to(torch.float32).contiguous().view(torch.int32)


def as_fp32(value: torch.Tensor, name: str) -> torch.Tensor:
    """Decode ``fp32_bits``; plain FP32 from direct callers passes through."""
    if value.dtype == torch.int32:
        return value.view(torch.float32)
    if value.dtype == torch.float32:
        return value
    raise ValueError(f"scoring {name} arrived as {value.dtype}; a forward-input cast rounded it")


@dataclass(frozen=True)
class ScoringRequestBase:
    """Per-valid-row scoring inputs, passed through the model's forward kwargs.

    ``temperatures`` travel as the int32 bits of their FP32 values
    (``rollout_sampling.fp32_bits``): FSDP2 ``cast_forward_inputs`` would round
    a floating tensor here to BF16. Plain FP32, scalar float, or ``None`` (unit
    temperature) are accepted for direct callers.

    ``fused_aux_metrics`` keeps requested entropy / ``sum(p^2)`` on the fused SM100
    selected-logprob head: FP32 metrics of the distribution the log-probability uses.
    ``False`` restores the chunked route's BF16 metrics of BF16-tempered logits; the two
    definitions differ per token. An adapter picks the route per request (Qwen3.8 fuses
    only all-unit-temperature requests), so with the default a row's metrics can depend on
    the other rows' temperatures; with ``False`` they do not.
    """

    indices: torch.Tensor
    labels: torch.Tensor
    temperatures: torch.Tensor | float | None
    calculate_entropy: bool
    calculate_sum_pi_squared: bool = False
    chunk_size: int = 1024
    temperature_is_one: bool | None = None
    fused_aux_metrics: bool = True


@dataclass(frozen=True)
class VocabularyScoringRequest:
    """Per-valid-row scoring inputs with an optional vocabulary mask.

    ``fused_aux_metrics`` has the meaning it has on ``ScoringRequestBase``.
    """

    indices: torch.Tensor
    labels: torch.Tensor
    temperatures: torch.Tensor | float | None
    vocabulary_mask: torch.Tensor | None
    calculate_entropy: bool
    calculate_sum_pi_squared: bool = False
    chunk_size: int = 1024
    temperature_is_one: bool | None = None
    fused_aux_metrics: bool = True


def resolve_untempered_temperatures(
    temperatures: torch.Tensor,
    *,
    temperature_is_one: bool | None = None,
    raw_temperatures: Any = None,
) -> torch.Tensor | None:
    """Return ``None`` when all temperatures equal ``1.0``, avoiding GPU->CPU sync when known."""
    if temperature_is_one is True:
        return None
    if temperature_is_one is False:
        return temperatures.clamp(min=1e-8)
    if raw_temperatures is None or (
        isinstance(raw_temperatures, (int, float))
        and not isinstance(raw_temperatures, bool)
        and float(raw_temperatures) == 1.0
    ):
        return None
    if isinstance(raw_temperatures, (int, float)) and not isinstance(raw_temperatures, bool):
        return temperatures.clamp(min=1e-8)
    clamped = temperatures.clamp(min=1e-8)
    return None if bool(torch.all(clamped == 1.0).item()) else clamped


def rollout_tempered_logits_fp32(
    logits: torch.Tensor,
    temperature: torch.Tensor,
) -> torch.Tensor:
    """Cast logits to FP32 and divide in place by FP32 temperature, matching vLLM Sampler."""
    scaled = logits.to(torch.float32, copy=True)
    return scaled.div_(temperature.float().unsqueeze(-1))


def append_auxiliary_metrics(
    outputs: list[torch.Tensor],
    logits: torch.Tensor,
    temperature: torch.Tensor,
    *,
    calculate_entropy: bool,
    calculate_sum_pi_squared: bool,
    entropy_fn: Callable[[torch.Tensor], torch.Tensor],
    clamp_temperature: bool = False,
) -> tuple[torch.Tensor, ...]:
    """Append optional BF16-tempered entropy and sum(p^2) metrics to chunk outputs."""
    if not (calculate_entropy or calculate_sum_pi_squared):
        return tuple(outputs)
    temp = temperature.clamp(min=1e-8) if clamp_temperature else temperature
    scaled_logits = logits / temp.to(logits.dtype).unsqueeze(-1)
    if calculate_entropy:
        outputs.append(entropy_fn(scaled_logits))
    if calculate_sum_pi_squared:
        outputs.append(sum_pi_squared_from_logits(scaled_logits))
    return tuple(outputs)


def validate_and_select_scoring_rows(
    hidden: torch.Tensor,
    weight: torch.Tensor,
    request: Any,
    *,
    error_prefix: str,
    require_vocabulary_mask: bool = False,
    reject_empty_in_metadata: bool = False,
    require_nonempty: bool = False,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Validate chunked scoring metadata, gather valid hidden rows, and decode temperatures."""
    if request.chunk_size <= 0:
        raise ValueError(f"{error_prefix} output chunk size must be positive")
    valid = hidden.reshape(-1, hidden.shape[-1]).index_select(0, request.indices)
    raw_temps = request.temperatures
    temp_is_tensor = isinstance(raw_temps, torch.Tensor)
    if (
        (reject_empty_in_metadata and valid.shape[0] == 0)
        or valid.shape[0] != request.labels.numel()
        or (temp_is_tensor and raw_temps.numel() != valid.shape[0])
    ):
        raise ValueError(f"{error_prefix} scoring metadata must describe every valid hidden row")
    if require_vocabulary_mask and request.vocabulary_mask.shape != (weight.shape[0],):
        raise ValueError(f"{error_prefix} vocabulary mask does not match LM-head width")
    if require_nonempty and valid.shape[0] == 0:
        raise ValueError(f"{error_prefix} scoring requires at least one valid token")
    if temp_is_tensor:
        temperatures = as_fp32(raw_temps, "temperatures")
    elif raw_temps is None:
        temperatures = torch.ones((valid.shape[0],), device=valid.device, dtype=torch.float32)
    elif isinstance(raw_temps, (int, float)) and not isinstance(raw_temps, bool):
        temperatures = torch.full(
            (valid.shape[0],), float(raw_temps), device=valid.device, dtype=torch.float32
        )
    else:
        raise ValueError(f"scoring temperatures must be a Tensor, float, or None, got {type(raw_temps).__name__}")
    return valid, temperatures


def run_chunked_hidden_scoring(
    hidden: torch.Tensor,
    weight: torch.Tensor,
    request: Any,
    *,
    block_fn: Callable[
        [torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor],
        tuple[torch.Tensor, ...],
    ],
    error_prefix: str,
    require_vocabulary_mask: bool = False,
    reject_empty_in_metadata: bool = False,
) -> dict[str, torch.Tensor]:
    """Validate scoring metadata, run checkpointed row chunks, and assemble outputs."""
    valid, temperatures = validate_and_select_scoring_rows(
        hidden,
        weight,
        request,
        error_prefix=error_prefix,
        require_vocabulary_mask=require_vocabulary_mask,
        reject_empty_in_metadata=reject_empty_in_metadata,
    )

    pieces = []
    for start in range(0, valid.shape[0], request.chunk_size):
        end = start + request.chunk_size
        args = (valid[start:end], weight, request.labels[start:end], temperatures[start:end])
        if torch.is_grad_enabled() and (valid.requires_grad or weight.requires_grad):
            values = checkpoint(block_fn, *args, use_reentrant=False, preserve_rng_state=False)
        else:
            values = block_fn(*args)
        pieces.append(values)

    names = ["log_probs"]
    if request.calculate_entropy:
        names.append("entropy")
    if request.calculate_sum_pi_squared:
        names.append("sum_pi_squared")
    if not pieces:
        raise ValueError(f"{error_prefix} scoring requires at least one valid token")
    return {name: torch.cat([piece[i] for piece in pieces]) for i, name in enumerate(names)}


def score_chunked_lm_head_rows(
    hidden: torch.Tensor,
    weight: torch.Tensor,
    request: Any,
    *,
    linear: Callable[[torch.Tensor, torch.Tensor], torch.Tensor],
    logprobs_fn: Callable[[torch.Tensor, torch.Tensor], torch.Tensor],
    entropy_fn: Callable[[torch.Tensor], torch.Tensor],
    error_prefix: str,
    softcap: float | None = None,
    require_vocabulary_mask: bool = False,
    temper_fn: Callable[[torch.Tensor, torch.Tensor], torch.Tensor] | None = rollout_tempered_logits_fp32,
    clamp_temperature_before_logprob: bool = True,
    clamp_aux_temperature: bool = False,
    reject_empty_in_metadata: bool = False,
) -> dict[str, torch.Tensor]:
    """Score valid hidden rows through parameterized LM-head projection, masking/softcap, and metrics."""

    def block(x, w, labels, temperature):
        logits = linear(x, w)
        if softcap is not None:
            logits = torch.tanh(logits / softcap) * softcap
        if require_vocabulary_mask:
            logits = logits.masked_fill(request.vocabulary_mask, float("-inf"))
        if clamp_temperature_before_logprob:
            temperature = temperature.clamp(min=1e-8)
        scored = logits if temper_fn is None else temper_fn(logits, temperature)
        selected = logprobs_fn(scored, labels)
        return append_auxiliary_metrics(
            [selected],
            logits,
            temperature,
            calculate_entropy=request.calculate_entropy,
            calculate_sum_pi_squared=request.calculate_sum_pi_squared,
            entropy_fn=entropy_fn,
            clamp_temperature=clamp_aux_temperature,
        )

    return run_chunked_hidden_scoring(
        hidden,
        weight,
        request,
        block_fn=block,
        error_prefix=error_prefix,
        require_vocabulary_mask=require_vocabulary_mask,
        reject_empty_in_metadata=reject_empty_in_metadata,
    )


@dataclass(frozen=True)
class FusedSelectedHeadSpec:
    """Model-specific geometry and 0-ULP SM100 linear provider for fused LM-head scoring."""

    vocab_size: int
    hidden_size: int
    error_prefix: str
    max_contiguous_4: bool
    linear_into: Callable[[torch.Tensor, torch.Tensor, torch.Tensor], Any]
    linear_with_rowmax_into: Callable[..., Any] | None = None


def _canonical_head_gemm_m(
    n: int,
    *,
    total_rows: int,
    chunk_size: int,
    is_cuda: bool,
) -> int:
    """Snap CUDA LM-head chunk ``M`` to a tiny canonical set (eliminating DeepGEMM BLOCK_M JIT).

    Preserves ``plan_head_chunks`` small-tail absorption while mapping every dynamic-``T``
    chunk (both non-absorbed tails ``n < chunk_size`` and absorbed tails ``chunk_size < n <=
    chunk_size + chunk_size // 4``) onto at most two fixed ``M`` values (``2048`` and ``2560``
    for ``chunk_size=2048``), avoiding mid-training ~2.6s DeepGEMM ``BLOCK_M`` recompiles.
    Small batches (``total_rows < 512``) stay unpadded to keep unit-test HBM tiny.
    """
    if not is_cuda or n <= 0 or total_rows < 512 or chunk_size < 512:
        return n
    if n <= chunk_size:
        return chunk_size
    tail_step = max(128, chunk_size // 4)
    return ((n + tail_step - 1) // tail_step) * tail_step


def fused_selected_head_forward(
    hidden: torch.Tensor,
    weight_bf16: torch.Tensor,
    labels: torch.Tensor,
    *,
    spec: FusedSelectedHeadSpec,
    temperatures: torch.Tensor | None = None,
    chunk_size: int = 1024,
    vocabulary_mask: torch.Tensor | None = None,
    calculate_entropy: bool = False,
    calculate_sum_pi_squared: bool = False,
    return_bwd_stats: bool = False,
) -> (
    torch.Tensor
    | tuple[torch.Tensor, torch.Tensor, torch.Tensor | None]
    | tuple[torch.Tensor, tuple[torch.Tensor, torch.Tensor | None] | None]
):
    """0-ULP SM100 chunked selected-logprob forward parameterized by ``spec``.

    With ``calculate_entropy`` and/or ``calculate_sum_pi_squared`` the exp-sum pass also
    accumulates the two auxiliary sums and the result is ``(selected, entropy,
    sum_pi_squared | None)``; the selected log-probabilities keep their bits.
    """
    from invariant_kernel.kernels.common.logprob.sm100_selected import (
        DEFAULT_SPLIT_MAX_ROWS,
        _SPLIT_TILE_CONFIGS,
        launch_sm100_selected_logprobs,
        launch_sm100_tempered_selected_logprobs,
    )
    from invariant_kernel.kernels.common.logprob.sm100_selected_aux import (
        launch_sm100_selected_logprobs_aux,
    )

    rows = int(hidden.shape[0])
    selected_out = torch.empty((rows,), device=hidden.device, dtype=torch.float32)
    with_aux = bool(calculate_entropy) or bool(calculate_sum_pi_squared)
    entropy_out = (
        torch.empty((rows,), device=hidden.device, dtype=torch.float32) if with_aux else None
    )
    sq_out = (
        torch.empty((rows,), device=hidden.device, dtype=torch.float32)
        if calculate_sum_pi_squared
        else None
    )
    if rows == 0:
        if with_aux:
            return (selected_out, entropy_out, sq_out)
        return (selected_out, None) if return_bwd_stats else selected_out

    h_contig = hidden if hidden.is_contiguous() else hidden.contiguous()
    w_contig = weight_bf16 if weight_bf16.is_contiguous() else weight_bf16.contiguous()
    labels_c = labels.reshape(-1)
    if not labels_c.is_contiguous():
        labels_c = labels_c.contiguous()
    temps_c = (
        None
        if temperatures is None
        else temperatures.reshape(-1).to(device=hidden.device, dtype=torch.float32).contiguous()
    )
    mask_c = ensure_device_contiguous(vocabulary_mask, hidden.device)

    chunks = plan_head_chunks(rows, chunk_size, mode="forward", error_prefix=spec.error_prefix)
    chunk_gemm_ms = [
        _canonical_head_gemm_m(
            stop - start,
            total_rows=rows,
            chunk_size=chunk_size,
            is_cuda=h_contig.is_cuda,
        )
        for start, stop in chunks
    ]
    max_span = max(chunk_gemm_ms)
    logits_buf = torch.empty(
        (max_span, spec.vocab_size), device=hidden.device, dtype=torch.bfloat16
    )
    row_max_buf: torch.Tensor | None = None
    h_pad: torch.Tensor | None = None
    ws: dict[str, torch.Tensor] = {}

    split_cfg = _SPLIT_TILE_CONFIGS.get(spec.vocab_size)
    collect_stats = (
        return_bwd_stats
        and split_cfg is not None
        and max_span <= DEFAULT_SPLIT_MAX_ROWS
    )
    stat_a: torch.Tensor | None = None
    stat_b: torch.Tensor | None = None
    num_tiles = split_cfg[0] if split_cfg is not None else 0
    if collect_stats:
        from invariant_kernel.kernels.common.logprob.softmax_backward import (
            fold_forward_lse_stats,
        )

        stat_a = torch.empty((rows,), device=hidden.device, dtype=torch.float32)
        if temps_c is not None:
            stat_b = torch.empty((rows,), device=hidden.device, dtype=torch.float32)

    with torch.cuda.device(hidden.device):
        for (start, stop), gemm_m in zip(chunks, chunk_gemm_ms):
            n = stop - start
            h_slice = h_contig[start:stop]
            l_slice = logits_buf[:n]
            used_rowmax_epilogue = False
            if (
                temps_c is None
                and mask_c is None
                and spec.linear_with_rowmax_into is not None
                and n >= 512
                and n % 256 == 0
            ):
                used_rowmax_epilogue = True
                if row_max_buf is None:
                    row_max_buf = torch.empty(
                        (max_span,), device=hidden.device, dtype=torch.float32
                    )
                rm_slice = row_max_buf[:n]
                spec.linear_with_rowmax_into(h_slice, w_contig, l_slice, rm_slice, workspace=ws)
                if entropy_out is not None:
                    launch_sm100_selected_logprobs_aux(
                        l_slice,
                        labels_c[start:stop],
                        selected_out[start:stop],
                        entropy_out[start:stop],
                        max_contiguous_4=spec.max_contiguous_4,
                        sum_pi_squared=None if sq_out is None else sq_out[start:stop],
                        precomputed_row_max=rm_slice,
                        workspace=ws,
                    )
                else:
                    launch_sm100_selected_logprobs(
                        l_slice,
                        labels_c[start:stop],
                        selected_out[start:stop],
                        num_token_ids=1,
                        max_contiguous_4=spec.max_contiguous_4,
                        scalar_topk=True,
                        precomputed_row_max=rm_slice,
                        workspace=ws,
                    )
            else:
                if gemm_m > n:
                    if h_pad is None or int(h_pad.shape[0]) < gemm_m:
                        h_pad = torch.empty(
                            (max_span, spec.hidden_size),
                            device=h_contig.device,
                            dtype=h_contig.dtype,
                        )
                    h_pad_cur = h_pad[:gemm_m]
                    h_pad_cur[:n].copy_(h_slice)
                    h_pad_cur[n:].zero_()
                    spec.linear_into(h_pad_cur, w_contig, logits_buf[:gemm_m])
                else:
                    spec.linear_into(h_slice, w_contig, l_slice)
                if mask_c is not None:
                    apply_sparse_vocab_mask(l_slice, mask_c)
                if entropy_out is not None:
                    launch_sm100_selected_logprobs_aux(
                        l_slice,
                        labels_c[start:stop],
                        selected_out[start:stop],
                        entropy_out[start:stop],
                        max_contiguous_4=spec.max_contiguous_4,
                        sum_pi_squared=None if sq_out is None else sq_out[start:stop],
                        temperatures=None if temps_c is None else temps_c[start:stop],
                        workspace=ws,
                    )
                elif temps_c is None:
                    launch_sm100_selected_logprobs(
                        l_slice,
                        labels_c[start:stop],
                        selected_out[start:stop],
                        num_token_ids=1,
                        max_contiguous_4=spec.max_contiguous_4,
                        scalar_topk=True,
                        workspace=ws,
                    )
                else:
                    launch_sm100_tempered_selected_logprobs(
                        l_slice,
                        labels_c[start:stop],
                        temps_c[start:stop],
                        selected_out[start:stop],
                        workspace=ws,
                    )
            if collect_stats and not with_aux and stat_a is not None:
                # L2-hot workspace fold: 128 KB/256 KB per step, zero impact on 0-ULP forward output.
                rm_src = row_max_buf[:n] if (used_rowmax_epilogue and row_max_buf is not None) else ws["lp_rmax"][:n]
                psum_t = ws["lp_psum_t"][: num_tiles * n]
                fold_forward_lse_stats(
                    rm_src,
                    psum_t,
                    stat_a[start:stop],
                    num_tiles=num_tiles,
                    out_b=None if stat_b is None else stat_b[start:stop],
                )
    if with_aux:
        return (selected_out, entropy_out, sq_out)
    if return_bwd_stats:
        return selected_out, ((stat_a, stat_b) if (collect_stats and stat_a is not None) else None)
    return selected_out


def fused_selected_head_backward(
    hidden: torch.Tensor,
    weight_bf16: torch.Tensor,
    labels: torch.Tensor,
    grad_selected: torch.Tensor,
    *,
    spec: FusedSelectedHeadSpec,
    temperatures: torch.Tensor | None = None,
    chunk_size: int = 1024,
    vocabulary_mask: torch.Tensor | None = None,
    need_h: bool = True,
    need_w: bool = True,
    entropy: torch.Tensor | None = None,
    grad_entropy: torch.Tensor | None = None,
    sum_pi_squared: torch.Tensor | None = None,
    grad_sum_pi_squared: torch.Tensor | None = None,
    precomputed_lse_log2: torch.Tensor | None = None,
    precomputed_rmax: torch.Tensor | None = None,
    precomputed_log2_l: torch.Tensor | None = None,
    dw_dtype: torch.dtype | None = None,
) -> tuple[torch.Tensor | None, torch.Tensor | None]:
    """SM100 chunked selected-logprob backward with in-place online VJP and FP32/BF16 ``dW``.

    Passing the forward ``entropy`` and/or ``sum_pi_squared`` of the same rows switches to the
    joint VJP, which adds ``grad_entropy`` / ``grad_sum_pi_squared`` (``None`` means zero) to
    the selected-logprob gradient in the same write pass. ``entropy`` is only read where its
    cotangent is non-zero, so a request without an entropy output passes ``None``.
    """
    from invariant_kernel.kernels.common.logprob.sm100_selected_aux import (
        selected_logprob_aux_vjp_fast,
    )
    from invariant_kernel.kernels.common.logprob.softmax_backward import (
        selected_logprob_logits_vjp_fast,
        selected_logprob_tempered_vjp_fast,
    )

    eff_dw_dtype = torch.float32 if dw_dtype is None else dw_dtype
    rows = int(hidden.shape[0])
    dh = torch.empty_like(hidden) if need_h else None
    if rows == 0:
        dw_empty = (
            torch.zeros(
                (spec.vocab_size, spec.hidden_size),
                device=hidden.device,
                dtype=eff_dw_dtype,
            )
            if need_w
            else None
        )
        return dh, dw_empty

    h_contig = hidden if hidden.is_contiguous() else hidden.contiguous()
    w_contig = weight_bf16 if weight_bf16.is_contiguous() else weight_bf16.contiguous()
    labels_c = labels.reshape(-1)
    if not labels_c.is_contiguous():
        labels_c = labels_c.contiguous()
    grad_c = grad_selected.reshape(-1).float()
    if not grad_c.is_contiguous():
        grad_c = grad_c.contiguous()
    temps_c = (
        None
        if temperatures is None
        else temperatures.reshape(-1).to(device=hidden.device, dtype=torch.float32).contiguous()
    )
    mask_c = ensure_device_contiguous(vocabulary_mask, hidden.device)
    lse_c = ensure_device_contiguous(precomputed_lse_log2, hidden.device)
    rmax_c = ensure_device_contiguous(precomputed_rmax, hidden.device)
    log2_l_c = ensure_device_contiguous(precomputed_log2_l, hidden.device)

    def _fp32_rows(value: torch.Tensor | None) -> torch.Tensor:
        if value is None:
            return torch.zeros((rows,), device=hidden.device, dtype=torch.float32)
        return value.reshape(-1).to(device=hidden.device, dtype=torch.float32).contiguous()

    with_aux = entropy is not None or sum_pi_squared is not None
    grad_ent_c = _fp32_rows(grad_entropy if entropy is not None else None) if with_aux else None
    # Without the forward entropy its cotangent is zero, and those zeros stand in for it.
    ent_c = grad_ent_c if entropy is None else _fp32_rows(entropy)
    sq_c = None if sum_pi_squared is None else _fp32_rows(sum_pi_squared)
    grad_sq_c = None if sq_c is None else _fp32_rows(grad_sum_pi_squared)

    chunks = plan_head_chunks(rows, chunk_size, mode="backward", error_prefix=spec.error_prefix)
    chunk_gemm_ms = [
        _canonical_head_gemm_m(
            stop - start,
            total_rows=rows,
            chunk_size=chunk_size,
            is_cuda=h_contig.is_cuda,
        )
        for start, stop in chunks
    ]
    max_span = max(chunk_gemm_ms)
    logits_buf = torch.empty(
        (max_span, spec.vocab_size), device=hidden.device, dtype=torch.bfloat16
    )
    dw = (
        torch.empty(
            (spec.vocab_size, spec.hidden_size),
            device=hidden.device,
            dtype=eff_dw_dtype,
        )
        if need_w
        else None
    )
    h_pad: torch.Tensor | None = None
    vjp_ws: dict[str, torch.Tensor] = {}

    with torch.cuda.device(hidden.device), torch.autocast("cuda", enabled=False):
        for idx, ((start, stop), gemm_m) in enumerate(zip(chunks, chunk_gemm_ms)):
            n = stop - start
            h_slice = h_contig[start:stop]
            l_slice = logits_buf[:n]
            if gemm_m > n:
                if h_pad is None or int(h_pad.shape[0]) < gemm_m:
                    h_pad = torch.empty(
                        (max_span, spec.hidden_size),
                        device=h_contig.device,
                        dtype=h_contig.dtype,
                    )
                h_pad_cur = h_pad[:gemm_m]
                h_pad_cur[:n].copy_(h_slice)
                h_pad_cur[n:].zero_()
                spec.linear_into(h_pad_cur, w_contig, logits_buf[:gemm_m])
            else:
                spec.linear_into(h_slice, w_contig, l_slice)
            if mask_c is not None:
                apply_sparse_vocab_mask(l_slice, mask_c)
            if ent_c is not None:
                dz = selected_logprob_aux_vjp_fast(
                    l_slice,
                    labels_c[start:stop],
                    grad_c[start:stop],
                    grad_ent_c[start:stop],
                    ent_c[start:stop],
                    grad_sum_pi_squared=None if grad_sq_c is None else grad_sq_c[start:stop],
                    sum_pi_squared=None if sq_c is None else sq_c[start:stop],
                    temperatures=None if temps_c is None else temps_c[start:stop],
                    out=l_slice,
                    workspace=vjp_ws,
                )
            elif temps_c is None:
                dz = selected_logprob_logits_vjp_fast(
                    l_slice,
                    labels_c[start:stop],
                    grad_c[start:stop],
                    out=l_slice,
                    workspace=vjp_ws,
                    precomputed_lse_log2=None if lse_c is None else lse_c[start:stop],
                )
            else:
                dz = selected_logprob_tempered_vjp_fast(
                    l_slice,
                    labels_c[start:stop],
                    grad_c[start:stop],
                    temps_c[start:stop],
                    out=l_slice,
                    workspace=vjp_ws,
                    precomputed_rmax=None if rmax_c is None else rmax_c[start:stop],
                    precomputed_log2_l=None if log2_l_c is None else log2_l_c[start:stop],
                )

            if need_h and dh is not None:
                torch.mm(dz, w_contig, out=dh[start:stop])
            if need_w and dw is not None:
                if eff_dw_dtype == torch.bfloat16:
                    # BF16 in-place accumulation halves dW HBM traffic and drops the 3.63 GiB FP32 buffer.
                    if idx == 0:
                        torch.mm(dz.t(), h_slice, out=dw)
                    else:
                        torch.addmm(dw, dz.t(), h_slice, beta=1, out=dw)
                else:
                    torch.addmm(
                        dw,
                        dz.t(),
                        h_slice,
                        beta=0 if idx == 0 else 1,
                        out_dtype=torch.float32,
                        out=dw,
                    )

    return dh, dw


class _FusedSelectedHead(torch.autograd.Function):
    @staticmethod
    def forward(ctx, hidden, weight, labels, temperatures, vocabulary_mask, chunk_size, spec):
        ctx.chunk_size = int(chunk_size)
        ctx.spec = spec
        ctx.set_materialize_grads(False)
        w_bf16 = ensure_head_weight_dtype(weight, device=hidden.device, dtype=torch.bfloat16)
        out, bwd_stats = fused_selected_head_forward(
            hidden,
            w_bf16,
            labels,
            spec=spec,
            temperatures=temperatures,
            chunk_size=ctx.chunk_size,
            vocabulary_mask=vocabulary_mask,
            return_bwd_stats=True,
        )
        stat_a, stat_b = bwd_stats if bwd_stats is not None else (None, None)
        ctx.save_for_backward(hidden, weight, labels, temperatures, vocabulary_mask, stat_a, stat_b)
        return out

    @staticmethod
    def backward(ctx, grad_output):
        hidden, weight, labels, temperatures, vocabulary_mask, stat_a, stat_b = ctx.saved_tensors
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
        rows = int(hidden.shape[0])
        num_chunks = (
            len(
                plan_head_chunks(
                    rows, ctx.chunk_size, mode="backward", error_prefix=ctx.spec.error_prefix
                )
            )
            if rows > 0
            else 0
        )
        dw_dtype = (
            torch.bfloat16
            if (weight.dtype == torch.bfloat16 and num_chunks <= _MAX_BF16_DW_CHUNKS)
            else torch.float32
        )
        dh, dw = fused_selected_head_backward(
            hidden,
            w_bf16,
            labels,
            grad_output,
            spec=ctx.spec,
            temperatures=temperatures,
            chunk_size=ctx.chunk_size,
            vocabulary_mask=vocabulary_mask,
            need_h=need_h,
            need_w=need_w,
            precomputed_lse_log2=stat_a if temperatures is None else None,
            precomputed_rmax=stat_a if temperatures is not None else None,
            precomputed_log2_l=stat_b if temperatures is not None else None,
            dw_dtype=dw_dtype,
        )
        dw_out = (
            None
            if (not need_w or dw is None)
            else (dw if dw.dtype == weight.dtype else dw.to(weight.dtype))
        )
        return dh, dw_out, None, None, None, None, None


class _FusedSelectedHeadAux(torch.autograd.Function):
    """``_FusedSelectedHead`` returning ``(selected[, entropy][, sum_pi_squared])``."""

    @staticmethod
    def forward(
        ctx,
        hidden,
        weight,
        labels,
        temperatures,
        vocabulary_mask,
        chunk_size,
        spec,
        calculate_entropy,
        calculate_sum_pi_squared,
    ):
        ctx.chunk_size = int(chunk_size)
        ctx.spec = spec
        ctx.set_materialize_grads(False)
        w_bf16 = ensure_head_weight_dtype(weight, device=hidden.device, dtype=torch.bfloat16)
        selected, entropy, sum_pi_squared = fused_selected_head_forward(
            hidden,
            w_bf16,
            labels,
            spec=spec,
            temperatures=temperatures,
            chunk_size=ctx.chunk_size,
            vocabulary_mask=vocabulary_mask,
            calculate_entropy=calculate_entropy,
            calculate_sum_pi_squared=calculate_sum_pi_squared,
        )
        outputs = [selected]
        if calculate_entropy:
            outputs.append(entropy)
        if calculate_sum_pi_squared:
            outputs.append(sum_pi_squared)
        ctx.has_entropy = bool(calculate_entropy)
        ctx.has_sum_pi_squared = bool(calculate_sum_pi_squared)
        ctx.save_for_backward(hidden, weight, labels, temperatures, vocabulary_mask, *outputs[1:])
        return tuple(outputs)

    @staticmethod
    def backward(ctx, *grads):
        hidden, weight, labels, temperatures, vocabulary_mask, *aux = ctx.saved_tensors
        need_h, need_w = ctx.needs_input_grad[:2]
        tail = (None,) * 7
        if all(grad is None for grad in grads):
            return (
                torch.zeros_like(hidden) if need_h else None,
                torch.zeros_like(weight) if need_w else None,
                *tail,
            )
        grad_iter = iter(grads)
        aux_iter = iter(aux)
        grad_selected = next(grad_iter)
        if grad_selected is None:
            grad_selected = torch.zeros(
                (hidden.shape[0],), device=hidden.device, dtype=torch.float32
            )
        entropy = next(aux_iter) if ctx.has_entropy else None
        grad_entropy = next(grad_iter) if ctx.has_entropy else None
        if grad_entropy is None:
            entropy = None
        sum_pi_squared = next(aux_iter) if ctx.has_sum_pi_squared else None
        grad_sum_pi_squared = next(grad_iter) if ctx.has_sum_pi_squared else None
        if grad_sum_pi_squared is None:
            sum_pi_squared = None
        w_bf16 = ensure_head_weight_dtype(weight, device=hidden.device, dtype=torch.bfloat16)
        dh, dw_fp32 = fused_selected_head_backward(
            hidden,
            w_bf16,
            labels,
            grad_selected,
            spec=ctx.spec,
            temperatures=temperatures,
            chunk_size=ctx.chunk_size,
            vocabulary_mask=vocabulary_mask,
            need_h=need_h,
            need_w=need_w,
            entropy=entropy,
            grad_entropy=grad_entropy,
            sum_pi_squared=sum_pi_squared,
            grad_sum_pi_squared=grad_sum_pi_squared,
        )
        dw_out = dw_fp32.to(weight.dtype) if (need_w and dw_fp32 is not None) else None
        return (dh, dw_out, *tail)


def run_fused_selected_head(
    valid: torch.Tensor,
    weight: torch.Tensor,
    labels: torch.Tensor,
    *,
    spec: FusedSelectedHeadSpec,
    temperatures: torch.Tensor | None = None,
    vocabulary_mask: torch.Tensor | None = None,
    chunk_size: int = 1024,
    calculate_entropy: bool = False,
    calculate_sum_pi_squared: bool = False,
) -> torch.Tensor | tuple[torch.Tensor, ...]:
    """Dispatch fused SM100 selected-logprob scoring with autograd only when grads are required.

    Returns the selected log-probabilities, or ``(selected[, entropy][, sum_pi_squared])``
    when an auxiliary metric is requested.
    """
    if calculate_entropy or calculate_sum_pi_squared:
        if torch.is_grad_enabled() and (valid.requires_grad or weight.requires_grad):
            return _FusedSelectedHeadAux.apply(
                valid,
                weight,
                labels,
                temperatures,
                vocabulary_mask,
                chunk_size,
                spec,
                bool(calculate_entropy),
                bool(calculate_sum_pi_squared),
            )
        w_bf16 = ensure_head_weight_dtype(weight, device=valid.device, dtype=torch.bfloat16)
        selected, entropy, sum_pi_squared = fused_selected_head_forward(
            valid,
            w_bf16,
            labels,
            spec=spec,
            temperatures=temperatures,
            chunk_size=chunk_size,
            vocabulary_mask=vocabulary_mask,
            calculate_entropy=calculate_entropy,
            calculate_sum_pi_squared=calculate_sum_pi_squared,
        )
        outputs = [selected]
        if calculate_entropy:
            outputs.append(entropy)
        if calculate_sum_pi_squared:
            outputs.append(sum_pi_squared)
        return tuple(outputs)
    if torch.is_grad_enabled() and (valid.requires_grad or weight.requires_grad):
        return _FusedSelectedHead.apply(
            valid,
            weight,
            labels,
            temperatures,
            vocabulary_mask,
            chunk_size,
            spec,
        )
    w_bf16 = ensure_head_weight_dtype(weight, device=valid.device, dtype=torch.bfloat16)
    return fused_selected_head_forward(
        valid,
        w_bf16,
        labels,
        spec=spec,
        temperatures=temperatures,
        chunk_size=chunk_size,
        vocabulary_mask=vocabulary_mask,
    )


def fused_scores_to_dict(
    scores: torch.Tensor | tuple[torch.Tensor, ...],
    request: Any,
) -> dict[str, torch.Tensor]:
    """Name ``run_fused_selected_head`` results like ``run_chunked_hidden_scoring`` does."""
    if isinstance(scores, torch.Tensor):
        return {"log_probs": scores}
    names = ["log_probs"]
    if request.calculate_entropy:
        names.append("entropy")
    if request.calculate_sum_pi_squared:
        names.append("sum_pi_squared")
    return dict(zip(names, scores, strict=True))


def fused_aux_kwargs(request: Any) -> dict[str, bool]:
    """Auxiliary-metric kwargs for ``run_fused_selected_head`` (empty for selected-only)."""
    kwargs: dict[str, bool] = {}
    if request.calculate_entropy:
        kwargs["calculate_entropy"] = True
    if request.calculate_sum_pi_squared:
        kwargs["calculate_sum_pi_squared"] = True
    return kwargs


def fused_head_admits_aux_metrics(request: Any) -> bool:
    """Whether ``request`` may take the fused head with the metrics it asks for.

    A selected-only request always may. One that asks for entropy / ``sum(p^2)`` does unless
    it clears ``fused_aux_metrics``: the fused head defines them differently from the chunked
    route, and a caller may need the chunked definition.
    """
    if not (request.calculate_entropy or request.calculate_sum_pi_squared):
        return True
    return bool(getattr(request, "fused_aux_metrics", True))


def score_hidden_rows_with_sm100_fastpath(
    hidden: torch.Tensor,
    weight: torch.Tensor,
    request: Any,
    *,
    vocab_size: int,
    hidden_size: int,
    error_prefix: str,
    spec_fn: Callable[[], FusedSelectedHeadSpec],
    default_linear: Callable[[torch.Tensor, torch.Tensor], torch.Tensor],
    fastpath_linears: tuple[Callable[..., Any], ...],
    logprobs_fn: Callable[[torch.Tensor, torch.Tensor], torch.Tensor],
    entropy_fn: Callable[[torch.Tensor], torch.Tensor],
    linear: Callable[[torch.Tensor, torch.Tensor], torch.Tensor] | None = None,
    require_vocabulary_mask: bool | None = None,
) -> dict[str, torch.Tensor]:
    """Route SM100 scoring to ``run_fused_selected_head`` without host sync.

    Requested entropy / ``sum(p^2)`` ride the fused head's exp-sum pass: FP32, taken from the
    distribution the selected log-probability uses (FP32 ``logit / temperature``). A request
    with ``fused_aux_metrics=False`` keeps the chunked route and its BF16 metrics instead.
    """
    from invariant_kernel.kernels.common.arch import is_sm100

    vocab_mask = getattr(request, "vocabulary_mask", None)
    has_mask = (vocab_mask is not None) if require_vocabulary_mask is None else require_vocabulary_mask

    if (
        (linear is None or linear in fastpath_linears)
        and fused_head_admits_aux_metrics(request)
        and hidden.is_cuda
        and hidden.dtype is torch.bfloat16
        and hidden.shape[-1] == hidden_size
        and weight.shape == (vocab_size, hidden_size)
        and weight.dtype in (torch.bfloat16, torch.float32)
        and weight.device == hidden.device
        and is_sm100(hidden.device)
    ):
        valid, temperatures = validate_and_select_scoring_rows(
            hidden,
            weight,
            request,
            error_prefix=error_prefix,
            require_vocabulary_mask=has_mask,
            require_nonempty=True,
        )
        temps_arg = resolve_untempered_temperatures(
            temperatures,
            temperature_is_one=getattr(request, "temperature_is_one", None),
            raw_temperatures=request.temperatures,
        )
        labels = request.labels.reshape(-1).long().contiguous()
        scores = run_fused_selected_head(
            valid,
            weight,
            labels,
            spec=spec_fn(),
            temperatures=temps_arg,
            vocabulary_mask=vocab_mask,
            chunk_size=request.chunk_size,
            **fused_aux_kwargs(request),
        )
        return fused_scores_to_dict(scores, request)

    return score_chunked_lm_head_rows(
        hidden,
        weight,
        request,
        linear=default_linear if linear is None else linear,
        logprobs_fn=logprobs_fn,
        entropy_fn=entropy_fn,
        error_prefix=error_prefix,
        require_vocabulary_mask=has_mask,
    )


def make_chunked_head_forward(
    *,
    module_name: str,
    scoring_kwarg: str,
    dense_head_attr: str,
    linear_fn: Callable[[torch.Tensor, torch.Tensor], torch.Tensor],
    softcap_attr: str | None = None,
) -> Callable[..., Any]:
    """Build a cloudpickle-safe LM-head forward hook dispatching to ``score_hidden_rows``."""

    def _head_forward(self, hidden_states, **kwargs):
        scoring = kwargs.pop(scoring_kwarg, None)
        if scoring is None:
            return getattr(self, dense_head_attr)(hidden_states, **kwargs)
        score_fn = sys.modules[module_name].score_hidden_rows
        extra: dict[str, Any] = {"linear": linear_fn}
        if softcap_attr is not None:
            extra["softcap"] = getattr(self, softcap_attr)
        return score_fn(hidden_states, self.weight, scoring, **extra)

    return _head_forward


def install_chunked_output_hooks(
    model: torch.nn.Module,
    *,
    error_prefix: str,
    scoring_kwarg: str,
    score_result_key: str,
    installed_attr: str,
    dense_head_attr: str,
    head_forward_fn: Callable[..., Any],
    validate_head_fn: Callable[[torch.nn.Module], None] | None = None,
    setup_head_fn: Callable[[torch.nn.Module, torch.nn.Module], None] | None = None,
    pop_extra_kwargs: tuple[str, ...] = (),
    check_installed_first: bool = False,
) -> None:
    """Install LM-head and root-model forward hooks for bounded-memory chunked scoring."""
    if check_installed_first and getattr(model, installed_attr, False):
        return
    head = model.lm_head
    if validate_head_fn is not None:
        validate_head_fn(head)
    if getattr(head.forward, "__func__", None) is not head_forward_fn:
        setattr(head, dense_head_attr, head.forward)
        if setup_head_fn is not None:
            setup_head_fn(model, head)
        head.forward = MethodType(head_forward_fn, head)
    if getattr(model, installed_attr, False):
        return
    original = model.forward

    def forward(self, *args, **kwargs):
        scoring = kwargs.pop(scoring_kwarg, None)
        if scoring is None:
            return original(*args, **kwargs)
        if args or kwargs.get("labels") is not None or kwargs.get("output_router_logits", False):
            raise RuntimeError(
                f"{error_prefix} chunked scoring requires keyword inputs without auxiliary loss"
            )
        if kwargs.pop("logits_to_keep", 0) != 0:
            raise RuntimeError(f"{error_prefix} chunked scoring owns valid-row selection")
        kwargs.pop("labels", None)
        for extra_key in pop_extra_kwargs:
            kwargs.pop(extra_key, None)
        kwargs["return_dict"] = True
        outputs = self.model(**kwargs)
        scores = self.lm_head(outputs.last_hidden_state, **{scoring_kwarg: scoring})
        # A standard pytree allows FSDP's output hooks to see every tensor.
        return {score_result_key: scores}

    model.forward = MethodType(forward, model)
    setattr(model, installed_attr, True)


__all__ = [
    "FusedSelectedHeadSpec",
    "ScoringRequestBase",
    "VocabularyScoringRequest",
    "_sparse_vocab_mask_fill_kernel",
    "append_auxiliary_metrics",
    "apply_sparse_vocab_mask",
    "as_fp32",
    "ensure_device_contiguous",
    "ensure_head_weight_dtype",
    "entropy_from_logits",
    "fp32_bits",
    "fused_aux_kwargs",
    "fused_head_admits_aux_metrics",
    "fused_scores_to_dict",
    "fused_selected_head_backward",
    "fused_selected_head_forward",
    "install_chunked_output_hooks",
    "make_chunked_head_forward",
    "plan_head_chunks",
    "resolve_untempered_temperatures",
    "rollout_tempered_logits_fp32",
    "run_chunked_hidden_scoring",
    "run_fused_selected_head",
    "score_chunked_lm_head_rows",
    "score_hidden_rows_with_sm100_fastpath",
    "sum_pi_squared_from_logits",
    "validate_and_select_scoring_rows",
    "verl_entropy_from_logits",
]
