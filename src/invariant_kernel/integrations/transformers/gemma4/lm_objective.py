# Copyright (c) 2026 ByteDance Ltd. and/or its affiliates
# SPDX-License-Identifier: MIT

from __future__ import annotations

from dataclasses import dataclass

import torch
import torch.nn.functional as F

try:
    from liger_kernel.transformers.fused_linear_cross_entropy import (
        LigerFusedLinearCrossEntropyLoss,
    )
except ImportError:
    LigerFusedLinearCrossEntropyLoss = None

try:
    from cut_cross_entropy import VocabParallelOptions
    from cut_cross_entropy import linear_cross_entropy as cut_linear_cross_entropy
except ImportError:
    VocabParallelOptions = None
    cut_linear_cross_entropy = None

try:
    from torch.distributed.tensor import DTensor, Shard
except ImportError:
    DTensor = None
    Shard = None


@dataclass(frozen=True)
class ShiftedTargetSelection:
    """Sparse shifted-LM targets shared by SFT and preference objectives."""

    selected_hidden_states: torch.Tensor
    selected_target_labels: torch.Tensor
    valid_target_mask: torch.Tensor


@dataclass(frozen=True)
class SparseTargetLogps:
    """Per-sample target log-probabilities without materializing dense logits."""

    logps: torch.Tensor
    token_counts: torch.Tensor


@dataclass
class SparseTargetLogpModelOutput:
    response_logps: torch.Tensor
    response_token_counts: torch.Tensor
    aux_loss: torch.Tensor | None = None


def _partition_n_into_range(n: int, rank: int, world_size: int) -> tuple[int, int]:
    start = rank * (n // world_size) + min(rank, n % world_size)
    stop = start + n // world_size + (1 if rank < n % world_size else 0)
    return start, stop


def dtensor_vocab_parallel_local_weight(
    lm_head_weight: torch.Tensor,
    *,
    target_device: torch.device,
) -> tuple[torch.Tensor, object, torch.device] | None:
    """Resolve a vocab-sharded FSDP2 head to the local Cut-CE contract."""

    if DTensor is None or Shard is None or VocabParallelOptions is None:
        return None
    if not isinstance(lm_head_weight, DTensor):
        return None

    placements = tuple(getattr(lm_head_weight, "placements", ()))
    shard_mesh_dim = None
    for mesh_dim, placement in enumerate(placements):
        if isinstance(placement, Shard) and int(getattr(placement, "dim", -1)) == 0:
            if shard_mesh_dim is not None:
                return None
            shard_mesh_dim = mesh_dim
    if shard_mesh_dim is None:
        return None

    mesh = lm_head_weight.device_mesh
    try:
        group = mesh.get_group(shard_mesh_dim if getattr(mesh, "ndim", 1) > 1 else None)
    except Exception:
        group = None

    if torch.distributed.is_available() and torch.distributed.is_initialized():
        rank = torch.distributed.get_rank(group)
        world_size = torch.distributed.get_world_size(group)
    else:
        rank = 0
        world_size = 1

    vocab_size = int(lm_head_weight.shape[0])
    start, stop = _partition_n_into_range(vocab_size, int(rank), int(world_size))
    local_weight = lm_head_weight.to_local()
    if int(local_weight.shape[0]) != stop - start:
        return None

    original_device = local_weight.device
    if local_weight.device != target_device:
        local_weight = local_weight.to(device=target_device, non_blocking=True)

    options = VocabParallelOptions(start=start, stop=stop, group=group)
    return local_weight, options, original_device


def liger_fused_ce_unavailable_reason(
    lm_head_weight: torch.nn.Parameter,
    selected_hidden_states: torch.Tensor,
) -> str | None:
    if LigerFusedLinearCrossEntropyLoss is None:
        return "liger-kernel is not available"
    if DTensor is not None and isinstance(lm_head_weight, DTensor):
        return "liger fused CE does not support FSDP2 DTensor lm_head weights"
    if lm_head_weight.device.type != "cuda" or selected_hidden_states.device.type != "cuda":
        return "liger fused CE requires CUDA tensors"
    if hasattr(lm_head_weight, "ds_id") and hasattr(lm_head_weight, "ds_status"):
        return "lm_head.weight is partitioned by DeepSpeed ZeRO-3"
    return None


def cut_cross_entropy_unavailable_reason(
    lm_head_weight: torch.nn.Parameter,
    selected_hidden_states: torch.Tensor,
) -> str | None:
    if cut_linear_cross_entropy is None:
        return "cut-cross-entropy is not available"
    if selected_hidden_states.device.type != "cuda":
        return "cut-cross-entropy requires CUDA selected hidden states"
    if DTensor is not None and isinstance(lm_head_weight, DTensor):
        return None
    if lm_head_weight.device.type != "cuda":
        return "cut-cross-entropy requires a CUDA lm_head weight"
    if hasattr(lm_head_weight, "ds_id") and hasattr(lm_head_weight, "ds_status"):
        return "cut-cross-entropy does not support a DeepSpeed ZeRO-3 partitioned lm_head"
    return None


def select_shifted_targets(
    hidden_states: torch.Tensor,
    labels: torch.Tensor,
    *,
    attention_mask: torch.Tensor | None = None,
) -> ShiftedTargetSelection:
    """Select valid next-token hidden states and labels for a sparse LM objective."""

    if hidden_states.ndim < 3 or labels.ndim != 2:
        raise ValueError(
            "Sparse shifted targets require hidden_states=[batch, seq, hidden] and "
            f"labels=[batch, seq], got {tuple(hidden_states.shape)} and {tuple(labels.shape)}"
        )
    if hidden_states.shape[:2] != labels.shape:
        raise ValueError(
            "Sparse shifted targets require matching batch/sequence dimensions, got "
            f"{tuple(hidden_states.shape[:2])} and {tuple(labels.shape)}"
        )

    shifted_hidden_states = hidden_states[..., :-1, :]
    shifted_labels = labels[..., 1:]
    valid_target_mask = shifted_labels.ne(-100)
    if attention_mask is not None:
        if attention_mask.shape != labels.shape:
            raise ValueError(
                "attention_mask must match labels for sparse shifted targets, got "
                f"{tuple(attention_mask.shape)} and {tuple(labels.shape)}"
            )
        valid_target_mask = valid_target_mask & attention_mask[..., 1:].to(
            device=valid_target_mask.device,
            dtype=torch.bool,
        )
    if not bool(valid_target_mask.any()):
        raise RuntimeError("Sparse shifted target selection received no valid labels")

    hidden_mask = valid_target_mask.to(device=shifted_hidden_states.device)
    selected_hidden_states = shifted_hidden_states[hidden_mask]
    selected_target_labels = shifted_labels[valid_target_mask].to(
        device=selected_hidden_states.device,
        dtype=torch.long,
    )
    return ShiftedTargetSelection(
        selected_hidden_states=selected_hidden_states,
        selected_target_labels=selected_target_labels.reshape(-1),
        valid_target_mask=valid_target_mask,
    )


def apply_final_logit_softcap(
    logits: torch.Tensor,
    final_logit_softcapping: float | None,
) -> torch.Tensor:
    if final_logit_softcapping is None:
        return logits
    softcap = float(final_logit_softcapping)
    return torch.tanh(logits / softcap) * softcap


def compute_target_token_nll(
    lm_head: torch.nn.Module,
    selected_hidden_states: torch.Tensor,
    selected_target_labels: torch.Tensor,
    *,
    final_logit_softcapping: float | None,
) -> torch.Tensor:
    """Compute one NLL per token with Cut-CE, never Liger's unsupported none-backward."""

    return compute_target_nll(
        lm_head,
        selected_hidden_states,
        selected_target_labels,
        final_logit_softcapping=final_logit_softcapping,
        reduction="none",
    )


def compute_target_nll(
    lm_head: torch.nn.Module,
    selected_hidden_states: torch.Tensor,
    selected_target_labels: torch.Tensor,
    *,
    final_logit_softcapping: float | None,
    reduction: str,
) -> torch.Tensor:
    """Compute sparse target NLL with a reduction-aware fused backend policy."""

    if selected_hidden_states.ndim != 2 or selected_target_labels.ndim != 1:
        raise ValueError("Selected hidden states must be 2D and target labels must be 1D")
    if selected_hidden_states.shape[0] != selected_target_labels.shape[0]:
        raise ValueError("Selected hidden-state and target-label counts must match")

    if reduction not in {"none", "sum", "mean"}:
        raise ValueError(f"Unsupported target NLL reduction: {reduction!r}")

    weight = lm_head.weight
    # Liger's fused linear CE currently returns per-token values for `none`,
    # but its own source states that none-reduction backward is unsupported.
    if reduction != "none" and liger_fused_ce_unavailable_reason(
        weight,
        selected_hidden_states,
    ) is None:
        loss_fct = LigerFusedLinearCrossEntropyLoss(
            softcap=final_logit_softcapping,
            reduction=reduction,
        )
        return loss_fct(
            weight,
            selected_hidden_states.contiguous(),
            selected_target_labels.contiguous(),
        )

    cut_cross_entropy_available = (
        cut_cross_entropy_unavailable_reason(weight, selected_hidden_states) is None
    )
    if cut_cross_entropy_available:
        dtensor_vp_weight = dtensor_vocab_parallel_local_weight(
            weight,
            target_device=selected_hidden_states.device,
        )
        if dtensor_vp_weight is not None and dtensor_vp_weight[2].type != "cuda":
            local_weight, vocab_parallel_options, _ = dtensor_vp_weight
            return cut_linear_cross_entropy(
                selected_hidden_states.contiguous(),
                local_weight,
                selected_target_labels.contiguous(),
                softcap=final_logit_softcapping,
                reduction=reduction,
                impl="torch_compile",
                vocab_parallel_options=vocab_parallel_options,
            )
        return cut_linear_cross_entropy(
            selected_hidden_states.contiguous(),
            weight,
            selected_target_labels.contiguous(),
            softcap=final_logit_softcapping,
            reduction=reduction,
            impl="cce_exact",
        )

    selected_logits = apply_final_logit_softcap(
        lm_head(selected_hidden_states),
        final_logit_softcapping,
    )
    return F.cross_entropy(
        selected_logits.float(),
        selected_target_labels,
        reduction=reduction,
    )


def compute_sparse_target_logps(
    lm_head: torch.nn.Module,
    hidden_states: torch.Tensor,
    labels: torch.Tensor,
    *,
    attention_mask: torch.Tensor | None = None,
    final_logit_softcapping: float | None = None,
    reduction: str = "sum",
) -> SparseTargetLogps:
    """Compute per-row target log-probabilities for DPO/reference scoring."""

    if reduction not in {"sum", "mean"}:
        raise ValueError(f"target logp reduction must be 'sum' or 'mean', got {reduction!r}")
    selection = select_shifted_targets(
        hidden_states,
        labels,
        attention_mask=attention_mask,
    )
    token_logps = -compute_target_token_nll(
        lm_head,
        selection.selected_hidden_states,
        selection.selected_target_labels,
        final_logit_softcapping=final_logit_softcapping,
    )

    batch_size = int(labels.shape[0])
    row_ids = torch.arange(batch_size, device=selection.valid_target_mask.device).unsqueeze(1)
    row_ids = row_ids.expand_as(selection.valid_target_mask)[selection.valid_target_mask]
    row_ids = row_ids.to(device=token_logps.device, dtype=torch.long)
    logps = torch.zeros(batch_size, device=token_logps.device, dtype=token_logps.dtype)
    logps.scatter_add_(0, row_ids, token_logps)

    token_counts = selection.valid_target_mask.sum(dim=1).to(
        device=token_logps.device,
        dtype=torch.long,
    )
    if bool(token_counts.le(0).any()):
        empty_rows = torch.nonzero(token_counts.le(0), as_tuple=False).view(-1).tolist()
        raise RuntimeError(f"Sparse target logprob received rows with no valid labels: {empty_rows}")
    if reduction == "mean":
        logps = logps / token_counts.to(dtype=logps.dtype)
    return SparseTargetLogps(logps=logps, token_counts=token_counts)
