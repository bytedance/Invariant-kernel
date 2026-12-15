# Copyright (c) 2026 ByteDance Ltd. and/or its affiliates
# SPDX-License-Identifier: MIT

from __future__ import annotations

import os
from dataclasses import dataclass
from typing import Any, Literal, Mapping

import torch
from invariant_kernel.integrations.transformers.gemma4.lm_objective import (
    compute_target_nll,
    compute_target_token_nll,
    cut_cross_entropy_unavailable_reason,
    dtensor_vocab_parallel_local_weight,
    liger_fused_ce_unavailable_reason,
    select_shifted_targets,
)


SFTLossMode = Literal["per_token", "per_sample"]
SFT_PER_TOKEN: SFTLossMode = "per_token"
SFT_PER_SAMPLE: SFTLossMode = "per_sample"
SFT_PER_SAMPLE_LOSS_BACKEND_LIGER_SEGMENT_MEAN = "liger_segment_mean"
SFT_PER_SAMPLE_LOSS_BACKEND_LIGER_WEIGHTED_SUM = "liger_weighted_sum"
SFT_PER_SAMPLE_LOSS_BACKEND_DEFAULT = SFT_PER_SAMPLE_LOSS_BACKEND_LIGER_WEIGHTED_SUM
SFTPerSampleLossBackend = Literal["liger_segment_mean", "liger_weighted_sum"]


def validate_sft_loss_mode(mode: str) -> SFTLossMode:
    if mode not in {SFT_PER_TOKEN, SFT_PER_SAMPLE}:
        raise ValueError("SFT loss mode must be 'per_token' or 'per_sample'")
    return mode  # type: ignore[return-value]


def validate_sft_per_sample_loss_backend(backend: str) -> SFTPerSampleLossBackend:
    if backend not in {
        SFT_PER_SAMPLE_LOSS_BACKEND_LIGER_SEGMENT_MEAN,
        SFT_PER_SAMPLE_LOSS_BACKEND_LIGER_WEIGHTED_SUM,
    }:
        raise ValueError(
            "SFT per-sample loss backend must be 'liger_segment_mean' or "
            f"'liger_weighted_sum', got {backend!r}"
        )
    return backend  # type: ignore[return-value]


@dataclass(frozen=True)
class SFTObjectiveConfig:
    loss_mode: SFTLossMode = SFT_PER_TOKEN
    per_sample_backend: SFTPerSampleLossBackend = SFT_PER_SAMPLE_LOSS_BACKEND_DEFAULT
    use_global_token_weighted_loss: bool = True

    def __post_init__(self) -> None:
        validate_sft_loss_mode(self.loss_mode)
        validate_sft_per_sample_loss_backend(self.per_sample_backend)


@dataclass(frozen=True)
class SparseSFTLossWithStats:
    """Primary differentiable loss plus observer-only per-sample statistics."""

    loss: torch.Tensor
    sample_nll_sums: torch.Tensor
    sample_supervised_token_counts: torch.Tensor


SFT_PER_DATASET_LOSS_STATS_KEY = "sft_per_dataset_loss_stats"


def split_sparse_sft_loss_result(
    result: torch.Tensor | SparseSFTLossWithStats,
    sample_dataset_ids: torch.Tensor | None,
) -> tuple[torch.Tensor, dict[str, torch.Tensor] | None]:
    """Split the shared objective result and validate its reporting sidecar."""

    if isinstance(result, torch.Tensor):
        if sample_dataset_ids is not None:
            raise RuntimeError(
                "SFT dataset-loss reporting requested statistics that the sparse "
                "objective did not return"
            )
        return result, None
    if sample_dataset_ids is None:
        raise RuntimeError(
            "SFT sparse objective returned per-sample statistics without dataset IDs"
        )

    dataset_ids = sample_dataset_ids.detach().reshape(-1).to(
        device=result.sample_nll_sums.device,
        dtype=torch.long,
    )
    nll_sums = result.sample_nll_sums.detach().reshape(-1)
    token_counts = result.sample_supervised_token_counts.detach().reshape(-1)
    if not (dataset_ids.numel() == nll_sums.numel() == token_counts.numel()):
        raise RuntimeError(
            "SFT per-dataset loss metadata count does not match the materialized "
            "sample count"
        )
    return result.loss, {
        "dataset_indices": dataset_ids,
        "sample_nll_sums": nll_sums,
        "sample_supervised_token_counts": token_counts,
    }


def attach_sparse_sft_loss_stats(
    output: Mapping[str, Any],
    stats: dict[str, torch.Tensor] | None,
) -> Mapping[str, Any]:
    """Use an explicit mapping entry so the optional sidecar survives FSDP2."""

    if stats is None:
        return output
    reported_output = dict(output)
    reported_output[SFT_PER_DATASET_LOSS_STATS_KEY] = stats
    return reported_output


def resolve_loss_denominator(
    denominator: torch.Tensor | int | float,
    *,
    device: torch.device,
    dtype: torch.dtype,
    description: str,
) -> torch.Tensor:
    if torch.is_tensor(denominator):
        resolved_denominator = denominator.to(device=device, dtype=dtype)
    else:
        resolved_denominator = torch.tensor(denominator, device=device, dtype=dtype)
    resolved_denominator = resolved_denominator.reshape(-1).sum()
    if resolved_denominator <= 0:
        raise RuntimeError(f"{description} received a non-positive denominator")
    return resolved_denominator


def normalize_loss_sum(
    loss_sum: torch.Tensor | float,
    denominator: torch.Tensor | int | float,
    *,
    description: str,
) -> torch.Tensor | float:
    if torch.is_tensor(loss_sum):
        resolved_denominator = resolve_loss_denominator(
            denominator,
            device=loss_sum.device,
            dtype=loss_sum.dtype,
            description=description,
        )
        return loss_sum / resolved_denominator
    if torch.is_tensor(denominator):
        denominator = float(denominator.reshape(-1).sum().detach().cpu().item())
    if denominator <= 0:
        raise RuntimeError(f"{description} received a non-positive denominator")
    return loss_sum / float(denominator)


def derive_token_sample_ids_from_position_ids(position_ids: torch.Tensor) -> torch.Tensor:
    if position_ids.dim() != 2:
        raise RuntimeError(
            "SFT per-sample loss expects 2D position_ids, "
            f"got shape={tuple(position_ids.shape)}"
        )
    if position_ids.shape[-1] > 1 and bool(position_ids[:, 1:].eq(0).any().item()):
        raise RuntimeError(
            "Gemma 4 public training support excludes packed position resets"
        )
    return _unpacked_token_sample_ids(position_ids)


def _unpacked_token_sample_ids(labels: torch.Tensor) -> torch.Tensor:
    if labels.dim() != 2:
        raise RuntimeError(
            "SFT per-sample loss expects 2D labels, "
            f"got shape={tuple(labels.shape)}"
        )
    batch_size, seq_len = labels.shape
    return torch.arange(
        batch_size,
        device=labels.device,
        dtype=torch.long,
    ).unsqueeze(-1).expand(batch_size, seq_len)


def _resolve_num_samples(
    num_samples: torch.Tensor | int | None,
    token_sample_ids: torch.Tensor,
) -> int:
    if num_samples is not None:
        if torch.is_tensor(num_samples):
            if num_samples.numel() != 1:
                raise RuntimeError(
                    "SFT per-sample loss metadata sft_num_samples must be a scalar, "
                    f"got shape={tuple(num_samples.shape)}"
                )
            return int(num_samples.detach().cpu().item())
        return int(num_samples)

    non_negative = token_sample_ids.ge(0)
    if not non_negative.any():
        return 0
    return int(token_sample_ids[non_negative].max().detach().cpu().item()) + 1


def _validate_sample_token_counts(
    sample_token_counts: torch.Tensor | None,
    *,
    num_samples: int,
    token_sample_ids: torch.Tensor,
) -> None:
    if sample_token_counts is None:
        return
    if sample_token_counts.numel() != num_samples:
        raise RuntimeError(
            "SFT per-sample loss metadata sft_sample_token_counts length does not match "
            f"sft_num_samples: {sample_token_counts.numel()} != {num_samples}"
        )
    non_padding_tokens = int(token_sample_ids.ge(0).sum().detach().cpu().item())
    metadata_tokens = int(sample_token_counts.to(device="cpu", dtype=torch.long).sum().item())
    if metadata_tokens != non_padding_tokens:
        raise RuntimeError(
            "SFT per-sample loss metadata token count does not match sft_token_sample_ids: "
            f"sum(sft_sample_token_counts)={metadata_tokens}, non_padding_sample_ids={non_padding_tokens}"
        )


def resolve_valid_target_sample_ids(
    labels: torch.Tensor,
    *,
    valid_target_mask: torch.Tensor,
    position_ids: torch.Tensor | None = None,
    token_sample_ids: torch.Tensor | None = None,
    num_samples: torch.Tensor | int | None = None,
    sample_token_counts: torch.Tensor | None = None,
) -> tuple[torch.Tensor, int]:
    if token_sample_ids is not None and token_sample_ids.shape != labels.shape:
        raise RuntimeError(
            "SFT per-sample loss metadata sft_token_sample_ids must have the same shape as labels, "
            f"got {tuple(token_sample_ids.shape)} and {tuple(labels.shape)}"
        )

    if position_ids is not None and position_ids.shape == labels.shape:
        resolved_token_sample_ids = derive_token_sample_ids_from_position_ids(
            position_ids.to(device=labels.device)
        )
        if token_sample_ids is not None:
            metadata_target_sample_ids = token_sample_ids[..., 1:].to(device=labels.device)
            position_target_sample_ids = resolved_token_sample_ids[..., 1:]
            if not torch.equal(
                metadata_target_sample_ids[valid_target_mask],
                position_target_sample_ids[valid_target_mask],
            ):
                raise RuntimeError(
                    "SFT per-sample loss metadata sft_token_sample_ids does not match "
                    "the ordinary dense batch rows"
                )
    elif token_sample_ids is not None:
        resolved_token_sample_ids = token_sample_ids.to(device=labels.device, dtype=torch.long)
    else:
        resolved_token_sample_ids = _unpacked_token_sample_ids(labels)

    resolved_num_samples = _resolve_num_samples(num_samples, resolved_token_sample_ids)
    if resolved_num_samples <= 0:
        raise RuntimeError("SFT per-sample loss received an empty sample denominator")

    inferred_num_samples = int(resolved_token_sample_ids.max().detach().cpu().item()) + 1
    if inferred_num_samples != resolved_num_samples:
        raise RuntimeError(
            "SFT per-sample loss metadata sample count does not match segment ids: "
            f"sft_num_samples={resolved_num_samples}, inferred_segments={inferred_num_samples}"
        )
    _validate_sample_token_counts(
        sample_token_counts,
        num_samples=resolved_num_samples,
        token_sample_ids=resolved_token_sample_ids,
    )

    target_sample_ids = resolved_token_sample_ids[..., 1:]
    valid_target_sample_ids = target_sample_ids[valid_target_mask]
    if valid_target_sample_ids.numel() == 0:
        raise RuntimeError("SFT per-sample loss received no valid supervised labels")
    if valid_target_sample_ids.min() < 0 or valid_target_sample_ids.max() >= resolved_num_samples:
        raise RuntimeError(
            "SFT per-sample loss received target sample ids outside the metadata range"
        )
    return valid_target_sample_ids, resolved_num_samples


def per_sample_token_counts(
    valid_target_sample_ids: torch.Tensor,
    *,
    num_samples: int,
    device: torch.device,
    dtype: torch.dtype = torch.float32,
) -> torch.Tensor:
    target_sample_ids = valid_target_sample_ids.to(device=device, dtype=torch.long)
    sample_target_counts = torch.zeros(num_samples, device=device, dtype=dtype)
    sample_target_counts.scatter_add_(
        0,
        target_sample_ids,
        torch.ones(target_sample_ids.shape, device=device, dtype=dtype),
    )

    zero_token_samples = sample_target_counts <= 0
    if zero_token_samples.any():
        zero_ids = torch.nonzero(zero_token_samples, as_tuple=False).view(-1).detach().cpu().tolist()
        raise RuntimeError(
            "SFT per-sample loss received sample segment(s) with no valid supervised labels: "
            f"{zero_ids}"
        )
    return sample_target_counts


def per_sample_nll_sums_and_token_counts(
    target_token_losses: torch.Tensor,
    valid_target_sample_ids: torch.Tensor,
    *,
    num_samples: int,
) -> tuple[torch.Tensor, torch.Tensor]:
    sample_loss_sums = torch.zeros(
        num_samples,
        device=target_token_losses.device,
        dtype=target_token_losses.dtype,
    )
    target_sample_ids = valid_target_sample_ids.to(
        device=target_token_losses.device,
        dtype=torch.long,
    )
    sample_target_counts = per_sample_token_counts(
        target_sample_ids,
        num_samples=num_samples,
        device=target_token_losses.device,
        dtype=target_token_losses.dtype,
    )
    sample_loss_sums.scatter_add_(0, target_sample_ids, target_token_losses)
    return sample_loss_sums, sample_target_counts


def per_sample_loss_from_token_losses(
    target_token_losses: torch.Tensor,
    valid_target_sample_ids: torch.Tensor,
    *,
    num_samples: int,
    sample_loss_denominator: torch.Tensor | int | float,
    return_stats: bool = False,
) -> torch.Tensor | tuple[torch.Tensor, dict[str, torch.Tensor | int]]:
    sample_loss_sums, sample_target_counts = per_sample_nll_sums_and_token_counts(
        target_token_losses,
        valid_target_sample_ids,
        num_samples=num_samples,
    )

    sample_mean_loss_sum = (sample_loss_sums / sample_target_counts).sum()
    loss = normalize_loss_sum(
        sample_mean_loss_sum,
        sample_loss_denominator,
        description="SFT per-sample loss",
    )
    if not return_stats:
        return loss
    return loss, {
        "local_num_samples": num_samples,
        "local_valid_target_count": sample_target_counts.sum().detach(),
        "local_sample_mean_loss_sum": sample_mean_loss_sum.detach(),
    }


def compute_sft_loss_with_per_sample_stats(
    *,
    loss_mode: str,
    per_sample_backend: str,
    use_global_token_weighted_loss: bool,
    lm_head: torch.nn.Module,
    selected_hidden_states: torch.Tensor,
    selected_target_labels: torch.Tensor,
    labels: torch.Tensor,
    valid_target_mask: torch.Tensor,
    position_ids: torch.Tensor | None,
    sft_token_sample_ids: torch.Tensor | None,
    sft_num_samples: torch.Tensor | int | None,
    sft_sample_token_counts: torch.Tensor | None,
    trainer_loss_denominator: torch.Tensor | int | float | None,
    final_logit_softcapping: float | None,
) -> SparseSFTLossWithStats:
    """Derive the primary loss and reporting stats from one unreduced CCE call."""

    mode = validate_sft_loss_mode(loss_mode)
    validate_sft_per_sample_loss_backend(per_sample_backend)
    unavailable_reason = cut_cross_entropy_unavailable_reason(
        lm_head.weight,
        selected_hidden_states,
    )
    if unavailable_reason is not None:
        raise RuntimeError(
            "--report-per-dataset-loss requires Cut Cross Entropy: "
            f"{unavailable_reason}"
        )

    valid_target_sample_ids, local_num_samples = resolve_valid_target_sample_ids(
        labels,
        valid_target_mask=valid_target_mask,
        position_ids=position_ids,
        token_sample_ids=sft_token_sample_ids,
        num_samples=sft_num_samples,
        sample_token_counts=sft_sample_token_counts,
    )
    target_token_losses = compute_target_token_nll(
        lm_head,
        selected_hidden_states,
        selected_target_labels,
        final_logit_softcapping=final_logit_softcapping,
    )
    reporting_token_losses = (
        target_token_losses
        if mode == SFT_PER_SAMPLE
        else target_token_losses.detach()
    )
    sample_nll_sums, sample_target_counts = per_sample_nll_sums_and_token_counts(
        reporting_token_losses,
        valid_target_sample_ids,
        num_samples=local_num_samples,
    )

    if mode == SFT_PER_SAMPLE:
        if trainer_loss_denominator is None:
            raise RuntimeError("SFT per_sample loss requires num_items_in_batch")
        loss = normalize_loss_sum(
            (sample_nll_sums / sample_target_counts).sum(),
            trainer_loss_denominator,
            description="SFT per-sample loss",
        )
    else:
        use_global_token_average = (
            use_global_token_weighted_loss
            and trainer_loss_denominator is not None
        )
        loss = target_token_losses.sum() if use_global_token_average else target_token_losses.mean()
        if use_global_token_average:
            loss = normalize_loss_sum(
                loss,
                trainer_loss_denominator,
                description="SFT token-weighted sparse loss",
            )

    if not torch.is_tensor(loss):
        raise TypeError("SFT loss normalization must return a tensor")
    return SparseSFTLossWithStats(
        loss=loss,
        sample_nll_sums=sample_nll_sums.detach(),
        sample_supervised_token_counts=sample_target_counts.detach(),
    )


def compute_per_token_sft_loss(
    lm_head: torch.nn.Module,
    selected_hidden_states: torch.Tensor,
    selected_target_labels: torch.Tensor,
    *,
    use_global_token_weighted_loss: bool,
    trainer_loss_denominator: torch.Tensor | int | float | None,
    final_logit_softcapping: float | None,
) -> torch.Tensor:
    use_global_token_average = (
        use_global_token_weighted_loss
        and trainer_loss_denominator is not None
    )
    token_ce_reduction = "sum" if use_global_token_average else "mean"
    loss = compute_target_nll(
        lm_head,
        selected_hidden_states,
        selected_target_labels,
        final_logit_softcapping=final_logit_softcapping,
        reduction=token_ce_reduction,
    )

    if use_global_token_average:
        loss = normalize_loss_sum(
            loss,
            trainer_loss_denominator,
            description="SFT token-weighted sparse loss",
        )
    return loss


def compute_per_sample_torch_sft_loss(
    lm_head: torch.nn.Module,
    selected_hidden_states: torch.Tensor,
    selected_target_labels: torch.Tensor,
    valid_target_sample_ids: torch.Tensor,
    *,
    local_num_samples: int,
    sample_loss_denominator: torch.Tensor | int | float,
    final_logit_softcapping: float | None,
    return_stats: bool = False,
) -> torch.Tensor | tuple[torch.Tensor, dict[str, torch.Tensor | int]]:
    target_token_losses = compute_target_token_nll(
        lm_head,
        selected_hidden_states,
        selected_target_labels,
        final_logit_softcapping=final_logit_softcapping,
    )
    return per_sample_loss_from_token_losses(
        target_token_losses,
        valid_target_sample_ids,
        num_samples=local_num_samples,
        sample_loss_denominator=sample_loss_denominator,
        return_stats=return_stats,
    )


def compute_per_sample_sft_loss(
    lm_head: torch.nn.Module,
    selected_hidden_states: torch.Tensor,
    selected_target_labels: torch.Tensor,
    *,
    per_sample_backend: str = SFT_PER_SAMPLE_LOSS_BACKEND_DEFAULT,
    labels: torch.Tensor,
    valid_target_mask: torch.Tensor,
    position_ids: torch.Tensor | None,
    sft_token_sample_ids: torch.Tensor | None,
    sft_num_samples: torch.Tensor | int | None,
    sft_sample_token_counts: torch.Tensor | None,
    trainer_loss_denominator: torch.Tensor | int | float | None,
    final_logit_softcapping: float | None,
) -> torch.Tensor:
    validate_sft_per_sample_loss_backend(per_sample_backend)
    if trainer_loss_denominator is None:
        raise RuntimeError("SFT per_sample loss requires num_items_in_batch")

    valid_target_sample_ids, local_num_samples = resolve_valid_target_sample_ids(
        labels,
        valid_target_mask=valid_target_mask,
        position_ids=position_ids,
        token_sample_ids=sft_token_sample_ids,
        num_samples=sft_num_samples,
        sample_token_counts=sft_sample_token_counts,
    )
    return compute_per_sample_torch_sft_loss(
        lm_head,
        selected_hidden_states,
        selected_target_labels,
        valid_target_sample_ids,
        local_num_samples=local_num_samples,
        sample_loss_denominator=trainer_loss_denominator,
        final_logit_softcapping=final_logit_softcapping,
        return_stats=False,
    )


def compute_sft_loss(
    *,
    loss_mode: str,
    per_sample_backend: str = SFT_PER_SAMPLE_LOSS_BACKEND_DEFAULT,
    use_global_token_weighted_loss: bool,
    lm_head: torch.nn.Module,
    selected_hidden_states: torch.Tensor,
    selected_target_labels: torch.Tensor,
    labels: torch.Tensor,
    valid_target_mask: torch.Tensor,
    position_ids: torch.Tensor | None,
    sft_token_sample_ids: torch.Tensor | None,
    sft_num_samples: torch.Tensor | int | None,
    sft_sample_token_counts: torch.Tensor | None,
    trainer_loss_denominator: torch.Tensor | int | float | None,
    final_logit_softcapping: float | None,
) -> torch.Tensor:
    mode = validate_sft_loss_mode(loss_mode)
    if mode == SFT_PER_SAMPLE:
        return compute_per_sample_sft_loss(
            lm_head,
            selected_hidden_states,
            selected_target_labels,
            per_sample_backend=per_sample_backend,
            labels=labels,
            valid_target_mask=valid_target_mask,
            position_ids=position_ids,
            sft_token_sample_ids=sft_token_sample_ids,
            sft_num_samples=sft_num_samples,
            sft_sample_token_counts=sft_sample_token_counts,
            trainer_loss_denominator=trainer_loss_denominator,
            final_logit_softcapping=final_logit_softcapping,
        )

    return compute_per_token_sft_loss(
        lm_head,
        selected_hidden_states,
        selected_target_labels,
        use_global_token_weighted_loss=use_global_token_weighted_loss,
        trainer_loss_denominator=trainer_loss_denominator,
        final_logit_softcapping=final_logit_softcapping,
    )


def compute_sparse_sft_loss_from_hidden_states(
    *,
    loss_mode: str,
    per_sample_backend: str = SFT_PER_SAMPLE_LOSS_BACKEND_DEFAULT,
    use_global_token_weighted_loss: bool,
    lm_head: torch.nn.Module,
    hidden_states: torch.Tensor,
    labels: torch.Tensor,
    attention_mask: torch.Tensor | None,
    position_ids: torch.Tensor | None,
    sft_token_sample_ids: torch.Tensor | None,
    sft_num_samples: torch.Tensor | int | None,
    sft_sample_token_counts: torch.Tensor | None,
    trainer_loss_denominator: torch.Tensor | int | float | None,
    final_logit_softcapping: float | None,
    return_per_sample_stats: bool = False,
) -> torch.Tensor | SparseSFTLossWithStats:
    """Shared sparse shifted-LM path used by every model-family wrapper."""

    selection = select_shifted_targets(
        hidden_states,
        labels,
        attention_mask=attention_mask,
    )
    if trainer_loss_denominator is None:
        if loss_mode == SFT_PER_SAMPLE:
            trainer_loss_denominator = sft_num_samples
        else:
            trainer_loss_denominator = selection.valid_target_mask.sum()

    if return_per_sample_stats:
        return compute_sft_loss_with_per_sample_stats(
            loss_mode=loss_mode,
            per_sample_backend=per_sample_backend,
            use_global_token_weighted_loss=use_global_token_weighted_loss,
            lm_head=lm_head,
            selected_hidden_states=selection.selected_hidden_states,
            selected_target_labels=selection.selected_target_labels,
            labels=labels,
            valid_target_mask=selection.valid_target_mask,
            position_ids=position_ids,
            sft_token_sample_ids=sft_token_sample_ids,
            sft_num_samples=sft_num_samples,
            sft_sample_token_counts=sft_sample_token_counts,
            trainer_loss_denominator=trainer_loss_denominator,
            final_logit_softcapping=final_logit_softcapping,
        )

    return compute_sft_loss(
        loss_mode=loss_mode,
        per_sample_backend=per_sample_backend,
        use_global_token_weighted_loss=use_global_token_weighted_loss,
        lm_head=lm_head,
        selected_hidden_states=selection.selected_hidden_states,
        selected_target_labels=selection.selected_target_labels,
        labels=labels,
        valid_target_mask=selection.valid_target_mask,
        position_ids=position_ids,
        sft_token_sample_ids=sft_token_sample_ids,
        sft_num_samples=sft_num_samples,
        sft_sample_token_counts=sft_sample_token_counts,
        trainer_loss_denominator=trainer_loss_denominator,
        final_logit_softcapping=final_logit_softcapping,
    )
