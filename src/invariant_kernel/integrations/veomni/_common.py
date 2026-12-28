# Copyright (c) 2026 ByteDance Ltd. and/or its affiliates
# SPDX-License-Identifier: MIT

"""Shared VeOmni adapter utilities parameterized by ``VeOmniModelSpec``."""

from __future__ import annotations

from collections.abc import Callable, Iterable
from contextlib import contextmanager
from dataclasses import dataclass, replace
from functools import wraps
import json
import os
from types import MethodType
from typing import Any

import torch

from invariant_kernel.integrations.transformers._gradient_checkpointing import (
    call_with_gradient_checkpointing,
    unwrap_gradient_checkpointing_forward,
)
from invariant_kernel.integrations.verl._common import native_fp32_param_groups
from .compat import (
    _has_non_cpu_tensor,
    _reclaim_veomni_actor_hbm,
    install_veomni_verl_compat,
)

_VEOMNI_VARLEN_KWARGS: tuple[str, ...] = (
    "cu_seq_lens_q",
    "cu_seq_lens_k",
    "max_length_q",
    "max_length_k",
    "packed_seq_lens",
    "tail_padding_length",
    "qsa_metadata",
)
_COLOCATED_ROLLOUT_EP_ATTR = "_veomni_colocated_rollout_ep_config"
_COLOCATED_ROLLOUT_EP_PATCH_ATTR = "_veomni_colocated_ep_refit_patched"
_SUPPORTED_COLOCATED_ROLLOUT_EP_SIZES: tuple[int, ...] = (2, 4, 8)
_COLOCATED_ROLLOUT_EP_MODEL_TYPES: frozenset[str] = frozenset(
    {"qwen4_exp", "qwen4_moe", "glm_moe_dsa", "inkling2", "inkling2_text"}
)


@dataclass(frozen=True)
class ColocatedRolloutEpConfig:
    """Validated colocated vLLM rollout EP geometry for filtered 3D MoE weight refit."""

    rollout_ep_size: int
    rollout_ep_rank: int
    bucket_size_bytes: int | None = None
    use_shm: bool = False


def _cfg_get(obj: Any, key: str, default: Any = None) -> Any:
    if obj is None:
        return default
    if isinstance(obj, dict):
        return obj.get(key, default)
    getter = getattr(obj, "get", None)
    if callable(getter):
        try:
            return getter(key, default)
        except TypeError:
            pass
    return getattr(obj, key, default)


def resolve_colocated_rollout_ep_config(
    worker: Any,
    *,
    mode: str = "auto",
) -> ColocatedRolloutEpConfig | None:
    """Resolve colocated vLLM EP refit config from an ``ActorRolloutRefWorker``, or ``None``.

    Returns ``None`` (falling back to full-expert broadcast) whenever the sync is
    disaggregated, non-vLLM, PD-disaggregated, LoRA-enabled, DP/PP > 1, non-Qwen3.8,
    or cannot verify 1-to-1 rank colocation between actor and rollout workers.
    """
    config = getattr(worker, "config", None)
    rollout_cfg = _cfg_get(config, "rollout")
    if rollout_cfg is None:
        return None

    ckpt_cfg = _cfg_get(rollout_cfg, "checkpoint_engine")
    backend = _cfg_get(ckpt_cfg, "backend", "naive")
    effective_mode = backend if mode == "auto" else mode
    if effective_mode != "naive":
        return None

    rollout_name = str(_cfg_get(rollout_cfg, "name", "") or "").lower()
    if rollout_name != "vllm":
        return None

    disagg = _cfg_get(rollout_cfg, "disaggregation")
    if disagg is not None and bool(_cfg_get(disagg, "enabled", False)):
        return None
    rollout_adapter = getattr(worker, "rollout", None)
    if rollout_adapter is None or getattr(rollout_adapter, "_pd_role", None) is not None:
        return None

    engine = getattr(getattr(worker, "actor", None), "engine", None)
    module = getattr(engine, "module", None)
    model_type = getattr(getattr(module, "config", None), "model_type", None)
    if model_type not in _COLOCATED_ROLLOUT_EP_MODEL_TYPES:
        return None

    model_cfg = _cfg_get(config, "model")
    lora_rank = int(_cfg_get(model_cfg, "lora_rank", 0) or 0)
    lora_sub = int(_cfg_get(_cfg_get(model_cfg, "lora"), "rank", 0) or 0)
    if lora_rank > 0 or lora_sub > 0 or bool(getattr(engine, "_is_lora", False)):
        return None

    rollout_tp = int(_cfg_get(rollout_cfg, "tensor_model_parallel_size", 1) or 1)
    rollout_dp = int(_cfg_get(rollout_cfg, "data_parallel_size", 1) or 1)
    rollout_pp = int(_cfg_get(rollout_cfg, "pipeline_model_parallel_size", 1) or 1)
    rollout_ep = int(_cfg_get(rollout_cfg, "expert_parallel_size", 1) or 1)
    if rollout_dp != 1 or rollout_pp != 1:
        return None
    if rollout_ep not in _SUPPORTED_COLOCATED_ROLLOUT_EP_SIZES or rollout_ep != rollout_tp:
        return None

    raw_rollout_rank = getattr(rollout_adapter, "rollout_rank", None)
    if raw_rollout_rank is None or isinstance(raw_rollout_rank, bool):
        return None
    rollout_ep_rank = int(raw_rollout_rank)
    if not (0 <= rollout_ep_rank < rollout_ep):
        return None

    if torch.distributed.is_initialized():
        if rollout_ep_rank != (torch.distributed.get_rank() % rollout_ep):
            return None

    raw_bucket_mb = _cfg_get(ckpt_cfg, "update_weights_bucket_megabytes")
    bucket_size_bytes = int(raw_bucket_mb) << 20 if raw_bucket_mb is not None else None
    use_shm = bool(getattr(rollout_adapter, "use_shm", False))
    return ColocatedRolloutEpConfig(
        rollout_ep_size=rollout_ep,
        rollout_ep_rank=rollout_ep_rank,
        bucket_size_bytes=bucket_size_bytes,
        use_shm=use_shm,
    )


def _resolve_colocated_ep_group_owners(
    ep_group: Any,
    *,
    actor_ep_size: int,
    actor_ep_rank: int,
    rollout_ep_size: int,
    rollout_ep_rank: int,
) -> tuple[int, ...] | None:
    """Resolve each EP-group member's colocated vLLM EP rank, or ``None`` if unsafe."""
    if actor_ep_size < 1 or rollout_ep_size < 1:
        return None
    if not (0 <= actor_ep_rank < actor_ep_size and 0 <= rollout_ep_rank < rollout_ep_size):
        return None
    if actor_ep_size == 1:
        return (rollout_ep_rank,)
    if (actor_ep_size % rollout_ep_size != 0) and (rollout_ep_size % actor_ep_size != 0):
        return None

    group_ranks: tuple[int, ...] | None = None
    if ep_group is not None and torch.distributed.is_initialized():
        try:
            raw_ranks = torch.distributed.get_process_group_ranks(ep_group)
        except Exception:
            raw_ranks = None
        if raw_ranks is not None and len(raw_ranks) == actor_ep_size:
            group_ranks = tuple(int(r) for r in raw_ranks)

    if group_ranks is None:
        test_ranks = getattr(ep_group, "_test_global_ranks", None)
        if test_ranks is not None and len(test_ranks) == actor_ep_size:
            group_ranks = tuple(int(r) for r in test_ranks)
        elif (
            not torch.distributed.is_initialized()
            and actor_ep_size % rollout_ep_size == 0
            and actor_ep_rank % rollout_ep_size == rollout_ep_rank
        ):
            return tuple(r % rollout_ep_size for r in range(actor_ep_size))
        else:
            return None

    owners = tuple(g % rollout_ep_size for g in group_ranks)
    if owners[actor_ep_rank] != rollout_ep_rank:
        return None
    if torch.distributed.is_initialized():
        if group_ranks[actor_ep_rank] != torch.distributed.get_rank():
            return None
    return owners


def plan_colocated_ep_p2p(
    actor_ep_size: int,
    actor_ep_rank: int,
    rollout_ep_size: int,
    group_owners: tuple[int, ...],
) -> tuple[tuple[tuple[int, int, int], ...], tuple[tuple[int, int, int, int], ...]]:
    """Compute matched P2P send/recv descriptors for colocated actor-EP -> rollout-EP refit.

    Returns ``(sends, recvs)`` where:
    - Each send entry is ``(dst_ep_rank, src_sub_idx, num_sub_slices)`` for ``dst_ep_rank != actor_ep_rank``.
    - Each recv entry is ``(src_ep_rank, dst_slot_idx, src_sub_idx, num_sub_slices)`` in ascending
      local-expert order (including local self-copies when ``src_ep_rank == actor_ep_rank``).
    """
    if len(group_owners) != actor_ep_size:
        raise ValueError(
            f"group_owners length ({len(group_owners)}) must match actor_ep_size ({actor_ep_size})"
        )
    if not (0 <= actor_ep_rank < actor_ep_size):
        raise ValueError(f"actor_ep_rank={actor_ep_rank} out of range for actor_ep_size={actor_ep_size}")
    if rollout_ep_size < 1:
        raise ValueError(f"rollout_ep_size must be >= 1, got {rollout_ep_size}")
    if any(owner < 0 or owner >= rollout_ep_size for owner in group_owners):
        raise ValueError(f"group_owners {group_owners} out of range for rollout_ep_size={rollout_ep_size}")

    dst_owner = group_owners[actor_ep_rank]
    if actor_ep_size % rollout_ep_size == 0:
        k = actor_ep_size // rollout_ep_size
        src_start = dst_owner * k
        recvs = tuple((src_start + slot, slot, 0, 1) for slot in range(k))
        my_shard_owner = actor_ep_rank // k
        sends = tuple(
            (dst_ep, 0, 1)
            for dst_ep in range(actor_ep_size)
            if dst_ep != actor_ep_rank and group_owners[dst_ep] == my_shard_owner
        )
        return sends, recvs

    if rollout_ep_size % actor_ep_size == 0:
        s = rollout_ep_size // actor_ep_size
        recvs = ((dst_owner // s, 0, dst_owner % s, s),)
        sends = tuple(
            (dst_ep, group_owners[dst_ep] % s, s)
            for dst_ep in range(actor_ep_size)
            if dst_ep != actor_ep_rank and (group_owners[dst_ep] // s) == actor_ep_rank
        )
        return sends, recvs

    raise ValueError(
        f"actor_ep_size={actor_ep_size} and rollout_ep_size={rollout_ep_size} must be mutually divisible"
    )


def gather_colocated_ep_expert_tensor(
    local_tensor: torch.Tensor,
    *,
    actor_ep_size: int,
    actor_ep_rank: int,
    ep_group: Any,
    rollout_ep_size: int,
    group_owners: tuple[int, ...],
) -> torch.Tensor:
    """Assemble only this rank's colocated rollout experts ``[E_rollout, ...]`` via deadlock-free P2P."""
    send_src = local_tensor if local_tensor.is_contiguous() else local_tensor.contiguous()
    e_shard = int(send_src.size(0))
    if actor_ep_size == 1:
        if e_shard % rollout_ep_size != 0:
            raise ValueError(
                f"Expert shard dim-0 ({e_shard}) is not divisible by rollout_ep_size ({rollout_ep_size})"
            )
        e_rollout = e_shard // rollout_ep_size
        owner = group_owners[0]
        return send_src[owner * e_rollout : (owner + 1) * e_rollout].contiguous()

    sends, recvs = plan_colocated_ep_p2p(
        actor_ep_size=actor_ep_size,
        actor_ep_rank=actor_ep_rank,
        rollout_ep_size=rollout_ep_size,
        group_owners=group_owners,
    )
    if not sends and len(recvs) == 1 and recvs[0][0] == actor_ep_rank:
        _, _, src_sub, num_sub = recvs[0]
        if num_sub == 1:
            return send_src
        if e_shard % num_sub != 0:
            raise ValueError(f"Expert shard dim-0 ({e_shard}) is not divisible by {num_sub}")
        sub_e = e_shard // num_sub
        return send_src[src_sub * sub_e : (src_sub + 1) * sub_e].contiguous()

    num_sub_recv = recvs[0][3]
    if e_shard % num_sub_recv != 0:
        raise ValueError(f"Expert shard dim-0 ({e_shard}) is not divisible by {num_sub_recv}")
    slot_e = e_shard // num_sub_recv
    e_rollout = len(recvs) * slot_e
    out = torch.empty(
        (e_rollout, *send_src.shape[1:]),
        dtype=send_src.dtype,
        device=send_src.device,
    )

    ops: list[torch.distributed.P2POp] = []
    keepalive: list[torch.Tensor] = [send_src]

    for src_ep, dst_slot, src_sub, num_sub in recvs:
        dst_slice = out[dst_slot * slot_e : (dst_slot + 1) * slot_e]
        if src_ep == actor_ep_rank:
            src_slice = (
                send_src
                if num_sub == 1
                else send_src[src_sub * slot_e : (src_sub + 1) * slot_e]
            )
            dst_slice.copy_(src_slice)
        else:
            ops.append(
                torch.distributed.P2POp(
                    torch.distributed.irecv,
                    dst_slice,
                    group=ep_group,
                    group_peer=src_ep,
                )
            )

    for dst_ep, src_sub, num_sub in sends:
        if num_sub == 1:
            tx = send_src
        else:
            sub_e = e_shard // num_sub
            tx = send_src[src_sub * sub_e : (src_sub + 1) * sub_e].contiguous()
            keepalive.append(tx)
        ops.append(
            torch.distributed.P2POp(
                torch.distributed.isend,
                tx,
                group=ep_group,
                group_peer=dst_ep,
            )
        )

    if ops:
        if send_src.is_cuda:
            with torch.cuda.device(send_src.device):
                reqs = torch.distributed.batch_isend_irecv(ops)
        else:
            reqs = torch.distributed.batch_isend_irecv(ops)
        for req in reqs:
            req.wait()
    del keepalive
    return out


def _patch_verl_colocated_rollout_ep_context() -> None:
    """Scope validated colocated rollout EP geometry on ``actor.engine`` during ``update_weights``."""
    try:
        from verl.workers.engine_workers import ActorRolloutRefWorker
    except ModuleNotFoundError:
        return

    current_update = getattr(ActorRolloutRefWorker, "update_weights", None)
    if current_update is None or getattr(current_update, _COLOCATED_ROLLOUT_EP_PATCH_ATTR, False):
        return

    @wraps(current_update)
    async def _wrapped_update_weights(self, *args, **kwargs):
        from invariant_kernel.integrations.veomni._common import (
            _COLOCATED_ROLLOUT_EP_ATTR as attr_name,
            resolve_colocated_rollout_ep_config as resolve_ep_cfg,
        )

        mode = kwargs.get("mode", args[1] if len(args) > 1 else "auto")
        engine = getattr(getattr(self, "actor", None), "engine", None)
        plan = resolve_ep_cfg(self, mode=mode)
        if engine is None or plan is None:
            return await current_update(self, *args, **kwargs)
        prev_plan = getattr(engine, attr_name, None)
        setattr(engine, attr_name, plan)
        try:
            return await current_update(self, *args, **kwargs)
        finally:
            if prev_plan is None:
                try:
                    delattr(engine, attr_name)
                except AttributeError:
                    pass
            else:
                setattr(engine, attr_name, prev_plan)

    setattr(_wrapped_update_weights, _COLOCATED_ROLLOUT_EP_PATCH_ATTR, True)
    ActorRolloutRefWorker.update_weights = _wrapped_update_weights


@dataclass(frozen=True)
class VeOmniModelSpec:
    """Declarative specification for binding a model onto VeOmni FSDP2."""

    model_label: str
    attr_prefix: str
    candidate_name: str
    log_prefix: str
    selected_logprob_provider: str
    is_target_config: Callable[[Any], bool]
    text_model_fn: Callable[[torch.nn.Module], torch.nn.Module]
    active_rows_var: Any
    prepare_rows_fn: Callable[..., Any]
    row_validator: Callable[..., Any]
    install_forward_fn: Callable[..., dict[str, Any]]
    wrap_text_only_output_fn: Callable[[Any, Any], Any] | None
    num_experts: int
    expected_a_log_count: int
    expected_a_log_scalars: int
    rows_kwarg: str
    publication_patch_attr: str
    pop_rows_in_decoder: bool = False
    reject_shared_prefix_plan: bool = False
    strip_text_kwargs: tuple[str, ...] = ()
    set_packed_seq_lens: bool = False
    mask_mapping_keys: tuple[str, ...] = ("full_attention", "linear_attention")
    pop_mm_keys: tuple[str, ...] = ("image_mask", "video_mask", "multimodal_metadata")
    pass_ple_input_ids: bool = False
    export_trainable_only: bool = False
    export_frozen_on_initial_sync: bool = False
    colocated_ep_3d_refit: bool = False
    supports_expert_parallel: bool = False
    extra_parallel_stream_load: bool = False
    align_rope_inv_freq: bool = True
    validate_num_experts_from_config: bool = False
    fp32_params_fn: Callable[[torch.nn.Module], list[torch.nn.Parameter]] | None = None
    ensure_meta_fp32_fn: Callable[[torch.nn.Module], None] | None = None
    is_fp32_state_name_fn: Callable[[str], bool] | None = None
    fp32_param_label: str = "A_log"
    fp32_audit_count_key: str = "fsdp_managed_fp32_a_log_parameters"
    fp32_audit_scalar_key: str = "fsdp_managed_fp32_a_log_scalars"
    fp32_census_count_key: str = "fp32_A_log"
    pre_build_fn: Callable[[Any], None] | None = None
    default_strict_census_fn: Callable[[Any], bool] | None = None
    install_forward_kwargs_fn: Callable[[Any, torch.nn.Module, bool], dict[str, Any]] | None = None
    extra_audit_fn: Callable[[Any, torch.nn.Module], dict[str, Any]] | None = None
    is_frozen_param_name: Callable[[str], bool] | None = None
    freeze_before_forward_fn: Callable[[torch.nn.Module, bool], dict[str, int]] | None = None
    prepare_cpu_offloaded_params_fn: (
        Callable[[torch.nn.Module, str | None], tuple[list[torch.nn.Parameter], set[str], dict[str, Any]]]
        | None
    ) = None
    post_parallelize_fn: Callable[[torch.nn.Module, Any], None] | None = None
    post_optimizer_fn: Callable[[Any, torch.nn.Module, Any], None] | None = None


def print_rank0(message: str) -> None:
    """Print ``message`` on global rank 0 only."""
    if os.environ.get("RANK", "0") == "0":
        print(message, flush=True)


def resolve_veomni_ep_state() -> tuple[int, int, Any | None]:
    """Resolve active VeOmni Expert Parallelism ``(ep_size, ep_rank, ep_group)``."""
    from veomni.distributed import parallel_state

    if not parallel_state.is_parallel_state_initialized():
        return 1, 0, None
    ps = parallel_state.get_parallel_state()
    if ps is None or not getattr(ps, "ep_enabled", False):
        return 1, 0, None
    ep_size = int(ps.ep_size)
    if ep_size <= 1:
        return 1, 0, None
    return ep_size, int(ps.ep_rank), ps.ep_group


def resolve_veomni_sp_state() -> tuple[bool, Any | None]:
    """Resolve active VeOmni sequence-parallel ``(sp_enabled, sp_group)`` without side effects."""
    try:
        from veomni.distributed import parallel_state
    except Exception:
        return False, None
    if not parallel_state.is_parallel_state_initialized():
        return False, None
    ps = parallel_state.get_parallel_state()
    if ps is None or not bool(getattr(ps, "sp_enabled", False)):
        return False, None
    return True, getattr(ps, "sp_group", None)


class _FallbackReduceLoss(torch.autograd.Function):
    """Autograd fallback matching ``veomni.distributed.sequence_parallel.loss.ReduceLoss``."""

    @staticmethod
    def forward(
        ctx: Any,
        loss: torch.Tensor,
        num_valid_tokens: torch.Tensor,
        group: Any = None,
    ) -> torch.Tensor:
        loss = torch.where(num_valid_tokens > 0, loss, torch.zeros_like(loss))
        local_num_tokens = num_valid_tokens.detach().clone()
        total_loss = loss * num_valid_tokens
        global_num_tokens = num_valid_tokens.detach().clone()
        torch.distributed.all_reduce(total_loss, group=group)
        torch.distributed.all_reduce(global_num_tokens, group=group)
        ctx.save_for_backward(local_num_tokens, global_num_tokens)
        ctx.sp_world_size = (
            torch.distributed.get_world_size(group)
            if group is not None
            else torch.distributed.get_world_size()
        )
        return total_loss / global_num_tokens.clamp_min(1)

    @staticmethod
    def backward(ctx: Any, grad_output: torch.Tensor):
        local_num_tokens, global_num_tokens = ctx.saved_tensors
        grad_loss = (
            ctx.sp_world_size
            * local_num_tokens
            * grad_output
            / global_num_tokens.clamp_min(1)
        )
        return grad_loss, None, None


def _reduce_veomni_chunked_loss(
    local_mean_loss: torch.Tensor,
    num_valid_tokens: torch.Tensor,
    *,
    group: Any = None,
    sp_group: Any = None,
) -> torch.Tensor:
    """Reduce per-rank mean CE loss via VeOmni ``reduce_sequence_parallel_loss`` or fallback."""
    try:
        from veomni.distributed.sequence_parallel import (
            get_unified_sequence_parallel_group,
            reduce_sequence_parallel_loss,
        )
    except Exception:
        return _FallbackReduceLoss.apply(
            local_mean_loss,
            num_valid_tokens,
            group if group is not None else sp_group,
        )
    if group is not None or get_unified_sequence_parallel_group() is not None:
        return reduce_sequence_parallel_loss(local_mean_loss, num_valid_tokens, group=group)
    return _FallbackReduceLoss.apply(local_mean_loss, num_valid_tokens, sp_group)


def resolve_veomni_causal_targets(
    hidden_states: torch.Tensor,
    *,
    labels: torch.Tensor | None = None,
    shift_labels: torch.Tensor | None = None,
    ignore_index: int = -100,
    sp_enabled: bool | None = None,
    error_prefix: str = "VeOmni",
    missing_target_message: str | None = None,
) -> tuple[torch.Tensor, torch.Tensor, torch.Size, bool, Any | None]:
    """Resolve flattened hidden rows and aligned causal targets under VeOmni SP/non-SP semantics.

    Target precedence matches ``veomni.models.loss_utils.cross_entropy_loss._select_causal_target``:
    ``shift_labels`` > SP-pre-shifted ``labels`` (1:1 with ``hidden_states``) >
    non-SP causal shift (``pad(labels, (0, 1), ignore_index)[..., 1:]``).
    """
    if sp_enabled is None:
        resolved_sp_enabled, resolved_sp_group = resolve_veomni_sp_state()
    else:
        resolved_sp_enabled = bool(sp_enabled)
        _, resolved_sp_group = resolve_veomni_sp_state() if resolved_sp_enabled else (False, None)

    if shift_labels is not None:
        target = shift_labels
    elif labels is not None:
        if resolved_sp_enabled:
            target = labels
        else:
            target = torch.nn.functional.pad(labels, (0, 1), value=ignore_index)[..., 1:]
    else:
        raise ValueError(
            missing_target_message
            or f"Either labels or shift_labels must be provided for {error_prefix} loss computation."
        )

    flat_hidden = hidden_states.reshape(-1, hidden_states.shape[-1])
    flat_targets = target.reshape(-1).to(device=flat_hidden.device, dtype=torch.long)
    if flat_hidden.shape[0] != flat_targets.numel():
        raise ValueError(
            f"{error_prefix} chunked CE token count mismatch: "
            f"hidden_states has {flat_hidden.shape[0]} rows vs "
            f"{flat_targets.numel()} target labels."
        )
    return flat_hidden, flat_targets, target.shape, resolved_sp_enabled, resolved_sp_group


def compute_veomni_chunked_ce_loss(
    hidden_states: torch.Tensor,
    score_valid_logprobs_fn: Callable[[torch.Tensor, torch.Tensor, torch.Tensor], torch.Tensor],
    *,
    labels: torch.Tensor | None = None,
    shift_labels: torch.Tensor | None = None,
    ignore_index: int = -100,
    num_items_in_batch: torch.Tensor | int | None = None,
    loss_reduction_group: Any | None = None,
    sp_enabled: bool | None = None,
    error_prefix: str = "VeOmni",
) -> torch.Tensor:
    """Compute bounded-memory chunked FP32 CE matching VeOmni ``ForCausalLMLoss`` semantics.

    Target selection matches ``veomni.models.loss_utils.cross_entropy_loss._select_causal_target``:
    ``shift_labels`` > non-SP causal shift (``pad(labels, (0, 1), ignore_index)[..., 1:]``) >
    SP-pre-shifted ``labels`` (1:1 with ``hidden_states``).

    Every rank—including ranks with ``n_valid == 0``—crosses ``score_valid_logprobs_fn``
    (and therefore any FSDP2-wrapped ``lm_head``) symmetrically once via a 1-row
    zero-contribution probe so FSDP2 forward ``all_gather`` and backward ``reduce_scatter``
    never deadlock, maintains autograd connectivity with exact zero gradients, and
    participates in ``reduce_sequence_parallel_loss`` when ``num_items_in_batch is None``
    and ``loss_reduction_group is not None or sp_enabled``.
    """
    flat_hidden, flat_targets, _, resolved_sp_enabled, resolved_sp_group = (
        resolve_veomni_causal_targets(
            hidden_states,
            labels=labels,
            shift_labels=shift_labels,
            ignore_index=ignore_index,
            sp_enabled=sp_enabled,
            error_prefix=error_prefix,
        )
    )

    valid_indices = torch.nonzero(flat_targets != ignore_index, as_tuple=False).squeeze(-1)
    n_valid = int(valid_indices.numel())
    if n_valid == 0:
        # Cross the scoring callback (and FSDP2-wrapped lm_head) symmetrically with a
        # single 0-weight probe row so all-ignored ranks participate in the exact same
        # FSDP2 all_gather/reduce_scatter collectives as peers with n_valid > 0 while
        # contributing exact 0.0 to loss and gradients.
        probe_hidden = (
            flat_hidden[:1]
            if flat_hidden.shape[0] > 0
            else flat_hidden.new_zeros((1, flat_hidden.shape[-1]))
        )
        probe_indices = flat_hidden.new_zeros((1,), dtype=torch.long)
        probe_labels = flat_hidden.new_zeros((1,), dtype=torch.long)
        probe_log_probs = score_valid_logprobs_fn(probe_hidden, probe_indices, probe_labels)
        local_loss = (
            flat_hidden.sum().to(torch.float32) * 0.0
            + probe_log_probs.to(torch.float32).sum() * 0.0
        )
    else:
        valid_labels = flat_targets.index_select(0, valid_indices)
        log_probs = score_valid_logprobs_fn(flat_hidden, valid_indices, valid_labels)
        total_loss = -log_probs.to(torch.float32).sum()
        if num_items_in_batch is not None:
            if isinstance(num_items_in_batch, torch.Tensor):
                denom = num_items_in_batch.to(device=total_loss.device, dtype=torch.float32)
                denom = torch.where(denom == 0, torch.ones_like(denom), denom)
            else:
                denom = 1.0 if float(num_items_in_batch) == 0.0 else float(num_items_in_batch)
            return total_loss / denom
        local_loss = total_loss / float(n_valid)

    if (
        num_items_in_batch is None
        and (loss_reduction_group is not None or resolved_sp_enabled)
        and torch.distributed.is_available()
        and torch.distributed.is_initialized()
    ):
        n_valid_tensor = flat_hidden.new_tensor(n_valid, dtype=torch.long)
        return _reduce_veomni_chunked_loss(
            local_loss,
            n_valid_tensor,
            group=loss_reduction_group,
            sp_group=resolved_sp_group,
        )
    return local_loss


def compute_veomni_chunked_log_probs(
    hidden_states: torch.Tensor,
    score_valid_fn: Callable[
        [torch.Tensor, torch.Tensor, torch.Tensor, bool], dict[str, torch.Tensor]
    ],
    *,
    labels: torch.Tensor | None = None,
    shift_labels: torch.Tensor | None = None,
    ignore_index: int = -100,
    compute_entropy: bool = True,
    sp_enabled: bool | None = None,
    error_prefix: str = "VeOmni",
) -> tuple[torch.Tensor, torch.Tensor | None]:
    """Compute bounded-memory per-token ``log_probs`` (and optional ``entropy``) with SP parity.

    Shares :func:`resolve_veomni_causal_targets` with :func:`compute_veomni_chunked_ce_loss`
    so ``sp_enabled=True`` preserves collator-shifted ``labels`` without double shifting, and
    all-ignored ranks (``n_valid == 0``) still cross ``score_valid_fn`` (and FSDP2 ``lm_head``)
    symmetrically once with a zero-contribution probe preserving autograd graph connectivity.
    """
    flat_hidden, flat_targets, target_shape, _, _ = resolve_veomni_causal_targets(
        hidden_states,
        labels=labels,
        shift_labels=shift_labels,
        ignore_index=ignore_index,
        sp_enabled=sp_enabled,
        error_prefix=error_prefix,
        missing_target_message="return_log_probs=True requires labels or shift_labels.",
    )
    n_tokens = int(flat_targets.shape[0])
    valid_indices = torch.nonzero(flat_targets != ignore_index, as_tuple=False).squeeze(-1)
    log_probs_flat = flat_hidden.new_zeros((n_tokens,), dtype=torch.float32)
    entropy_flat = (
        flat_hidden.new_zeros((n_tokens,), dtype=torch.float32) if compute_entropy else None
    )
    if int(valid_indices.numel()) > 0:
        valid_labels = flat_targets.index_select(0, valid_indices)
        scores = score_valid_fn(
            flat_hidden, valid_indices, valid_labels, bool(compute_entropy)
        )
        log_probs_flat = log_probs_flat.index_copy(
            0, valid_indices, scores["log_probs"].to(torch.float32)
        )
        if compute_entropy and entropy_flat is not None:
            entropy_flat = entropy_flat.index_copy(
                0, valid_indices, scores["entropy"].to(torch.float32)
            )
    else:
        probe_hidden = (
            flat_hidden[:1]
            if flat_hidden.shape[0] > 0
            else flat_hidden.new_zeros((1, flat_hidden.shape[-1]))
        )
        probe_indices = flat_hidden.new_zeros((1,), dtype=torch.long)
        probe_labels = flat_hidden.new_zeros((1,), dtype=torch.long)
        probe_scores = score_valid_fn(
            probe_hidden, probe_indices, probe_labels, bool(compute_entropy)
        )
        zero_lp_anchor = (
            flat_hidden.sum().to(torch.float32) * 0.0
            + probe_scores["log_probs"].to(torch.float32).sum() * 0.0
        )
        log_probs_flat = log_probs_flat + zero_lp_anchor
        if compute_entropy and entropy_flat is not None:
            zero_ent_anchor = (
                flat_hidden.sum().to(torch.float32) * 0.0
                + probe_scores["entropy"].to(torch.float32).sum() * 0.0
            )
            entropy_flat = entropy_flat + zero_ent_anchor

    log_probs = log_probs_flat.reshape(target_shape)
    entropy = entropy_flat.reshape(target_shape) if entropy_flat is not None else None
    return log_probs, entropy


def verify_veomni_ep_local_experts(
    module: torch.nn.Module,
    *,
    ep_size: int,
    num_experts: int,
    expert_class_name: str,
    model_label: str,
) -> None:
    """Verify EP-sharded expert ``gate_up_proj`` and ``down_proj`` dim-0 equals ``num_experts // ep_size``."""
    if ep_size <= 1:
        return
    expected_local = num_experts // ep_size
    for mod_name, mod in module.named_modules():
        if mod.__class__.__name__ != expert_class_name:
            continue
        for proj_name in ("gate_up_proj", "down_proj"):
            proj = getattr(mod, proj_name, None)
            if proj is None or int(proj.shape[0]) != expected_local:
                raise RuntimeError(
                    f"{model_label} EP={ep_size} expected {mod_name}.{proj_name} dim-0 == "
                    f"{expected_local}, got {None if proj is None else tuple(proj.shape)}"
                )


def make_veomni_gdn_forward(
    gdn_forward_fn: Callable[..., torch.Tensor],
    *,
    rows_kwarg: str,
    current_rows_fn: Callable[[], Any],
    model_label: str,
    pop_varlen: bool = False,
    validate_only_if_packed: bool = False,
) -> Callable[..., torch.Tensor]:
    """Build a VeOmni GDN forward shim binding invocation ``RowMetadata`` from ContextVar."""

    def _veomni_gdn_forward(
        self,
        hidden_states: torch.Tensor,
        cache_params: Any | None = None,
        attention_mask: torch.Tensor | None = None,
        **kwargs: Any,
    ) -> torch.Tensor:
        bind_veomni_rows_kwarg(
            kwargs,
            rows_kwarg=rows_kwarg,
            current_rows_fn=current_rows_fn,
            model_label=model_label,
            pop_varlen=pop_varlen,
            validate_only_if_packed=validate_only_if_packed,
        )
        return gdn_forward_fn(
            self,
            hidden_states,
            cache_params=cache_params,
            attention_mask=attention_mask,
            **kwargs,
        )

    return _veomni_gdn_forward


def layer_type(layer: torch.nn.Module) -> str | None:
    """Resolve layer kind across VeOmni (``block_type``) and HF (``layer_type``)."""
    return getattr(layer, "block_type", getattr(layer, "layer_type", None))


def text_model(model: torch.nn.Module) -> torch.nn.Module:
    """Resolve the text backbone from a VeOmni multimodal or text-only wrapper."""
    inner = getattr(model, "model", None)
    if inner is not None and hasattr(inner, "language_model"):
        return inner.language_model
    if hasattr(model, "language_model"):
        return model.language_model
    if inner is not None and hasattr(inner, "layers"):
        return inner
    return model


def visual_module(model: torch.nn.Module) -> torch.nn.Module | None:
    """Resolve the optional vision tower from a VeOmni model."""
    inner = getattr(model, "model", None)
    visual = getattr(inner, "visual", None) if inner is not None else None
    if visual is None:
        visual = getattr(model, "visual", None)
    return visual


def freeze_visual_encoder_keep_merger(
    module: torch.nn.Module,
    *,
    is_ref: bool = False,
) -> dict[str, int]:
    """Freeze the vision encoder while keeping ``visual.merger`` trainable on actor ranks."""
    visual = visual_module(module)
    if visual is None or not hasattr(visual, "requires_grad_"):
        return {}
    visual.requires_grad_(False)
    if not is_ref:
        merger = getattr(visual, "merger", None)
        if merger is not None and hasattr(merger, "requires_grad_"):
            merger.requires_grad_(True)
    return {
        "frozen_visual_parameters": sum(
            p.numel() for p in visual.parameters() if not p.requires_grad
        ),
        "trainable_visual_merger_parameters": sum(
            p.numel() for p in visual.parameters() if p.requires_grad
        ),
    }


def build_veomni_eager_ops_config() -> Any:
    """Build a dependency-free VeOmni ``OpsImplementationConfig`` for invariant init."""
    from veomni.arguments import OpsImplementationConfig

    return OpsImplementationConfig(
        attn_implementation="sdpa",
        moe_implementation="eager",
        cross_entropy_loss_implementation="eager",
        rms_norm_implementation="eager",
        gated_mlp_implementation="eager",
        rotary_pos_emb_implementation="eager",
        rotary_pos_emb_vision_implementation="eager",
        load_balancing_loss_implementation="eager",
        rms_norm_gated_implementation="eager",
        causal_conv1d_implementation="eager",
        chunk_gated_delta_rule_implementation="eager",
        qsa_attention_implementation="eager",
        dsa_indexer_implementation="eager",
        dsa_attention_implementation="eager",
        mhc_implementation="eager",
        kv_round_implementation="none",
    )


def normalize_veomni_position_ids(
    position_ids: torch.Tensor | None,
    *,
    batch_size: int | None = None,
) -> torch.Tensor | None:
    """Normalize 2D ``[B, S]``, 3D ``[3|4, B, S]``, or VeOmni ``[B, 3|4, S]`` positions."""
    if position_ids is None:
        return None
    if position_ids.ndim == 3:
        if batch_size is not None:
            if position_ids.shape[0] in (3, 4) and position_ids.shape[1] == batch_size:
                return position_ids[0]
            if position_ids.shape[0] == batch_size and position_ids.shape[1] in (3, 4):
                return position_ids[:, 0, :]
        if position_ids.shape[0] in (3, 4):
            return position_ids[0]
        if position_ids.shape[1] in (3, 4):
            return position_ids[:, 0, :]
    return position_ids


def tensor_version(tensor: torch.Tensor | None) -> int | None:
    """Return ``int(tensor._version)`` or ``None`` for inference-mode tensors."""
    if tensor is None:
        return None
    try:
        return int(tensor._version)
    except RuntimeError:  # inference-mode inputs do not expose version counters
        return None


def validate_explicit_cu_seqlens(
    cu_seq_lens_q: torch.Tensor | None,
    expected: torch.Tensor,
    *,
    rows: Any | None = None,
    model_label: str = "Qwen3.5",
) -> None:
    """Validate explicit ``cu_seq_lens_q`` against ``rows.cu_seqlens`` with version caching."""
    if cu_seq_lens_q is None or cu_seq_lens_q is expected:
        return
    actual_ver = tensor_version(cu_seq_lens_q)
    expected_ver = tensor_version(expected)
    validated: list[tuple[torch.Tensor, int | None, torch.Tensor, int | None]] | None = None
    if rows is not None and actual_ver is not None and expected_ver is not None:
        validated = getattr(rows, "_validated_cu_seqlens", None)
        if validated is None:
            validated = []
            rows._validated_cu_seqlens = validated
        elif any(
            cu_seq_lens_q is prev_cu
            and actual_ver == prev_cu_ver
            and expected is prev_exp
            and expected_ver == prev_exp_ver
            for prev_cu, prev_cu_ver, prev_exp, prev_exp_ver in validated
        ):
            return
    actual = cu_seq_lens_q.to(device=expected.device, dtype=expected.dtype).reshape(-1)
    if actual.shape != expected.shape or not torch.equal(actual, expected):
        raise RuntimeError(
            f"{model_label} VeOmni invariant forward received cu_seq_lens_q="
            f"{actual.tolist()} disagreeing with validated rows cu_seqlens="
            f"{expected.tolist()}"
        )
    if validated is not None:
        validated.append((cu_seq_lens_q, actual_ver, expected, expected_ver))


def pop_veomni_varlen_kwargs(kwargs: dict[str, Any]) -> torch.Tensor | None:
    """Remove VeOmni varlen kwargs before invoking HF attention/GDN forwards."""
    cu_seq_lens_q = kwargs.pop("cu_seq_lens_q", None)
    for key in _VEOMNI_VARLEN_KWARGS[1:]:
        kwargs.pop(key, None)
    return cu_seq_lens_q


def bind_veomni_rows_kwarg(
    kwargs: dict[str, Any],
    *,
    rows_kwarg: str,
    current_rows_fn: Callable[[], Any],
    model_label: str,
    pop_varlen: bool = False,
    validate_only_if_packed: bool = False,
) -> Any:
    """Recover invocation-owned ``RowMetadata`` and validate any explicit ``cu_seq_lens_q``."""
    if pop_varlen:
        cu_seq_lens_q = pop_veomni_varlen_kwargs(kwargs)
        has_cu = cu_seq_lens_q is not None
    else:
        has_cu = "cu_seq_lens_q" in kwargs
        cu_seq_lens_q = kwargs.get("cu_seq_lens_q")
    rows = kwargs.get(rows_kwarg)
    if rows is None:
        rows = current_rows_fn()
        if rows is not None:
            kwargs[rows_kwarg] = rows
    if rows is not None and has_cu and (not validate_only_if_packed or rows.packed):
        validate_explicit_cu_seqlens(
            cu_seq_lens_q,
            rows.cu_seqlens,
            rows=rows,
            model_label=model_label,
        )
    return rows


def install_veomni_row_metadata(text: torch.nn.Module, spec: VeOmniModelSpec) -> None:
    """Bind packed/padded ``RowMetadata`` preparation and layer ContextVar propagation."""
    installed_attr = f"{spec.attr_prefix}_veomni_row_metadata_installed"
    if getattr(text, installed_attr, False):
        return
    decoder_forward_attr = f"{spec.attr_prefix}_veomni_decoder_forward"

    def _veomni_decoder_layer_body(self, *args, **kwargs):
        if kwargs.get("return_router_logits", False) or kwargs.get("output_router_logits", False):
            raise RuntimeError(
                f"{spec.model_label} VeOmni invariant forward does not admit auxiliary router-logit loss"
            )
        rows = (
            kwargs.pop(spec.rows_kwarg, None)
            if spec.pop_rows_in_decoder
            else kwargs.get(spec.rows_kwarg)
        )
        token = spec.active_rows_var.set(rows)
        try:
            return getattr(self, decoder_forward_attr)(*args, **kwargs)
        finally:
            spec.active_rows_var.reset(token)

    def _veomni_decoder_layer_forward(self, *args, **kwargs):
        return call_with_gradient_checkpointing(
            self, _veomni_decoder_layer_body, *args, **kwargs
        )

    original = text.forward
    for layer in getattr(text, "layers", ()):
        if not hasattr(layer, decoder_forward_attr):
            setattr(
                layer,
                decoder_forward_attr,
                unwrap_gradient_checkpointing_forward(layer.forward),
            )
        layer.forward = MethodType(_veomni_decoder_layer_forward, layer)

    def _text_forward(
        self,
        input_ids=None,
        attention_mask=None,
        position_ids=None,
        past_key_values=None,
        inputs_embeds=None,
        **kwargs,
    ):
        if past_key_values is not None or kwargs.get("use_cache", False):
            raise RuntimeError(f"{spec.model_label} invariant VeOmni forward is stateless")
        if spec.reject_shared_prefix_plan and kwargs.get("shared_prefix_plan") is not None:
            raise RuntimeError(
                f"{spec.model_label} invariant VeOmni forward does not admit shared_prefix_plan"
            )
        for key in spec.strip_text_kwargs:
            kwargs.pop(key, None)
        values = input_ids if input_ids is not None else inputs_embeds
        if values is None:
            raise ValueError(f"{spec.model_label} VeOmni forward requires input_ids or inputs_embeds")

        raw_mask = attention_mask
        if isinstance(raw_mask, dict):
            for key in ("full_attention", "indexed_attention", "linear_attention"):
                if key in raw_mask:
                    raw_mask = raw_mask[key]
                    break
            else:
                raw_mask = None

        norm_pos = normalize_veomni_position_ids(position_ids, batch_size=int(values.shape[0]))
        rows = spec.prepare_rows_fn(
            raw_mask,
            *values.shape[:2],
            values.device,
            validator=spec.row_validator,
            position_ids=norm_pos,
        )
        explicit_cu = kwargs.get("cu_seq_lens_q")
        if spec.set_packed_seq_lens:
            if rows.packed and values.shape[0] == 1 and rows.valid_tokens == values.shape[1]:
                if explicit_cu is not None:
                    validate_explicit_cu_seqlens(
                        explicit_cu,
                        rows.cu_seqlens,
                        rows=rows,
                        model_label=spec.model_label,
                    )
                else:
                    kwargs["cu_seq_lens_q"] = rows.cu_seqlens
                kwargs["packed_seq_lens"] = list(rows.lengths)
            else:
                pop_veomni_varlen_kwargs(kwargs)
        else:
            if explicit_cu is not None:
                validate_explicit_cu_seqlens(
                    explicit_cu,
                    rows.cu_seqlens,
                    rows=rows,
                    model_label=spec.model_label,
                )
            else:
                kwargs["cu_seq_lens_q"] = rows.cu_seqlens

        kwargs[spec.rows_kwarg] = rows
        mask_mapping = {key: raw_mask for key in spec.mask_mapping_keys}
        return original(
            input_ids=input_ids,
            attention_mask=mask_mapping,
            position_ids=position_ids,
            past_key_values=past_key_values,
            inputs_embeds=inputs_embeds,
            **kwargs,
        )

    text.forward = MethodType(_text_forward, text)
    setattr(text, installed_attr, True)


def install_veomni_multimodal_text_only_guard(
    model: torch.nn.Module,
    spec: VeOmniModelSpec,
) -> None:
    """Bypass VeOmni's FSDP dummy ViT ``+ 0.0`` injection when vision is frozen."""
    inner = getattr(model, "model", None)
    if inner is None or not (hasattr(inner, "visual") and hasattr(inner, "language_model")):
        return
    guard_attr = f"{spec.attr_prefix}_veomni_dummy_vit_guard_installed"
    if getattr(inner, guard_attr, False):
        return

    original = inner.forward

    def _guarded_multimodal_forward(
        self,
        input_ids=None,
        attention_mask=None,
        position_ids=None,
        past_key_values=None,
        inputs_embeds=None,
        pixel_values=None,
        pixel_values_videos=None,
        image_grid_thw=None,
        video_grid_thw=None,
        mm_token_type_ids=None,
        **kwargs,
    ):
        has_media = pixel_values is not None or pixel_values_videos is not None
        visual_trainable = any(p.requires_grad for p in self.visual.parameters())
        if has_media or visual_trainable:
            return original(
                input_ids=input_ids,
                attention_mask=attention_mask,
                position_ids=position_ids,
                past_key_values=past_key_values,
                inputs_embeds=inputs_embeds,
                pixel_values=pixel_values,
                pixel_values_videos=pixel_values_videos,
                image_grid_thw=image_grid_thw,
                video_grid_thw=video_grid_thw,
                mm_token_type_ids=mm_token_type_ids,
                **kwargs,
            )

        if (input_ids is None) ^ (inputs_embeds is not None):
            raise ValueError("You must specify exactly one of input_ids or inputs_embeds")

        if spec.pass_ple_input_ids:
            ple_input_ids = None
            if getattr(self.config.text_config, "ple_layer_ids", None):
                ple_input_ids = (
                    input_ids.clone()
                    if input_ids is not None
                    else self.language_model.reverse_embedding(inputs_embeds)
                )
            kwargs["ple_input_ids"] = ple_input_ids

        if inputs_embeds is None:
            inputs_embeds = self.get_input_embeddings()(input_ids)

        pos_layout = kwargs.get("qwen4_exp_position_ids_layout")
        for key in spec.pop_mm_keys:
            kwargs.pop(key, None)

        batch_size = int(inputs_embeds.shape[0])
        if position_ids is not None and position_ids.dim() == 3:
            is_batch_first = pos_layout == "batch_first" or (
                position_ids.shape[0] == batch_size
                and position_ids.shape[1] in (3, 4)
                and position_ids.shape[1] != batch_size
            )
            if is_batch_first:
                position_ids = position_ids.transpose(0, 1).contiguous()

        outputs = self.language_model(
            input_ids=None,
            position_ids=position_ids,
            attention_mask=attention_mask,
            past_key_values=past_key_values,
            inputs_embeds=inputs_embeds,
            **kwargs,
        )
        if not kwargs.get("return_dict", True):
            return tuple(outputs)
        if spec.wrap_text_only_output_fn is None:
            return outputs
        return spec.wrap_text_only_output_fn(self, outputs)

    inner.forward = MethodType(_guarded_multimodal_forward, inner)
    setattr(inner, guard_attr, True)


def align_text_rope_inv_freq_cpu_fp32(
    model: torch.nn.Module,
    spec: VeOmniModelSpec,
) -> None:
    """Compute text RoPE ``inv_freq`` in CPU FP32 to match vLLM and HF."""
    text = spec.text_model_fn(model)
    rotary_emb = getattr(text, "rotary_emb", None)
    if rotary_emb is None:
        return
    cfg = getattr(rotary_emb, "config", None)
    rope = getattr(cfg, "rope_parameters", None) if cfg is not None else None
    if not isinstance(rope, dict):
        return
    if rope.get("rope_type", "default") != "default":
        raise RuntimeError(
            f"{spec.model_label} VeOmni invariant forward requires default RoPE, got {rope.get('rope_type')!r}"
        )
    base = float(rope["rope_theta"])
    partial_rotary_factor = float(rope.get("partial_rotary_factor", 1.0))
    head_dim = getattr(cfg, "head_dim", None) or (cfg.hidden_size // cfg.num_attention_heads)
    dim = int(head_dim * partial_rotary_factor)
    inv_freq_cpu = 1.0 / (
        base ** (torch.arange(0, dim, 2, dtype=torch.float32, device="cpu") / dim)
    )

    existing = getattr(rotary_emb, "inv_freq", None)
    if isinstance(existing, torch.Tensor) and not existing.is_meta:
        target_device = existing.device
    else:
        target_device = torch.device("cpu")
        for param in text.parameters():
            if not param.is_meta:
                target_device = param.device
                break

    inv_freq = inv_freq_cpu.to(device=target_device, dtype=torch.float32)
    rotary_emb.register_buffer("inv_freq", inv_freq, persistent=False)
    if "original_inv_freq" in rotary_emb._buffers or hasattr(rotary_emb, "original_inv_freq"):
        rotary_emb.register_buffer("original_inv_freq", inv_freq.clone(), persistent=False)


def refresh_veomni_vision_cache(model: torch.nn.Module) -> None:
    """Materialize or restore ``visual._qwen35_vllm_cos_sin_cache`` in BF16 on active device."""
    from invariant_kernel.integrations.transformers.qwen3_5.invariant_vision import (
        ensure_qwen_vllm_vision_cos_sin_cache,
    )

    visual = visual_module(model)
    if visual is None or not getattr(visual, "_qwen35_vllm_vision_frontend", False):
        return
    param_device = visual.pos_embed.weight.device
    target_device = torch.device("cpu") if param_device.type == "meta" else param_device
    ensure_qwen_vllm_vision_cos_sin_cache(visual, target_device=target_device)


def a_log_parameters(model: torch.nn.Module) -> list[torch.nn.Parameter]:
    """Return all GDN ``*.A_log`` Parameters on ``model``."""
    return [
        parameter
        for name, parameter in model.named_parameters()
        if name.endswith(".A_log")
    ]


def ensure_meta_a_log_fp32(model: torch.nn.Module) -> None:
    """Ensure meta-initialized ``A_log`` Parameters are FP32 before checkpoint load."""
    with torch.no_grad():
        for parameter in a_log_parameters(model):
            if parameter.is_meta and parameter.dtype is not torch.float32:
                parameter.data = parameter.data.to(dtype=torch.float32)


@contextmanager
def exclude_cpu_params_from_fsdp2(
    ignored_params: Iterable[torch.nn.Parameter],
    preloaded_names: Iterable[str] = (),
):
    """Exclude CPU-resident frozen parameters from VeOmni FSDP2 sharding and weight broadcast.

    During ``build_parallelize_model``:
    1. Injects ``ignored_params`` into every ``fully_shard`` call whose subtree
       owns any of those parameters so FSDP2 never wraps, shards, or all-gathers
       them on GPU.
    2. When ``preloaded_names`` is non-empty (e.g. zero-copy ``mmap``-loaded
       safetensors PLE tables), skips reading and NCCL-broadcasting those keys in
       VeOmni's weight loader and drops them from ``parameter_names_left`` so
       ``post_process_after_weight_loading`` never re-initializes them.
    """
    params = tuple(ignored_params)
    preloaded = frozenset(preloaded_names)
    if not params and not preloaded:
        yield
        return

    from veomni.distributed import torch_parallelize as tp_mod
    from veomni.models.checkpoint import weights as weights_mod

    ignored_ids = {id(p) for p in params}
    orig_fully_shard = tp_mod.fully_shard
    orig_skip_fn = weights_mod._skip_without_loading_fn
    orig_post_process = weights_mod.post_process_after_weight_loading

    def _wrapped_fully_shard(module, *args, **kwargs):
        targets = module if isinstance(module, (list, tuple)) else [module]
        matched = {p for target in targets for p in target.parameters() if id(p) in ignored_ids}
        if matched:
            kwargs["ignored_params"] = set(kwargs.get("ignored_params") or ()) | matched
        return orig_fully_shard(module, *args, **kwargs)

    def _wrapped_skip_without_loading_fn(model, converter):
        base_skip = orig_skip_fn(model, converter)

        def _skip_key(raw_key: str) -> bool:
            key = weights_mod._convert_weight_key(raw_key, model)
            if key in preloaded:
                return True
            return bool(base_skip(raw_key)) if base_skip is not None else False

        return _skip_key

    def _wrapped_post_process(
        model,
        buffer_dict,
        parameter_names_left=None,
        dtensor_factory=None,
        dtensor_to_cpu=False,
    ):
        if parameter_names_left is not None and preloaded:
            parameter_names_left = set(parameter_names_left) - preloaded
        return orig_post_process(
            model,
            buffer_dict,
            parameter_names_left=parameter_names_left,
            dtensor_factory=dtensor_factory,
            dtensor_to_cpu=dtensor_to_cpu,
        )

    tp_mod.fully_shard = _wrapped_fully_shard
    if preloaded:
        weights_mod._skip_without_loading_fn = _wrapped_skip_without_loading_fn
        weights_mod.post_process_after_weight_loading = _wrapped_post_process
    try:
        yield
    finally:
        tp_mod.fully_shard = orig_fully_shard
        if preloaded:
            weights_mod._skip_without_loading_fn = orig_skip_fn
            weights_mod.post_process_after_weight_loading = orig_post_process


def validate_veomni_engine_config(engine: Any, spec: VeOmniModelSpec) -> None:
    """Fail closed when VeOmni engine/model flags violate the invariant contract."""
    engine_config = engine.engine_config
    model_config = engine.model_config
    label = spec.model_label
    ep_size = int(getattr(engine_config, "expert_parallel_size", 1))
    if ep_size < 1:
        raise RuntimeError(
            f"{label} invariant VeOmni engine requires expert_parallel_size >= 1, got {ep_size}"
        )
    if ep_size != 1:
        if not spec.supports_expert_parallel:
            raise RuntimeError(
                f"{label} invariant VeOmni engine requires expert_parallel_size=1 "
                f"(canonical SM100 SwiGLU MoE operates on the full {spec.num_experts}-expert stack under FSDP2)"
            )
        if spec.num_experts % ep_size != 0:
            raise RuntimeError(
                f"{label} invariant VeOmni engine requires expert_parallel_size to divide "
                f"num_experts={spec.num_experts}, got expert_parallel_size={ep_size}"
            )
        fsdp_size = int(getattr(engine_config, "fsdp_size", -1))
        if fsdp_size > 0 and fsdp_size % ep_size != 0:
            raise RuntimeError(
                f"{label} invariant VeOmni engine requires fsdp_size ({fsdp_size}) to be "
                f"divisible by expert_parallel_size ({ep_size})"
            )
    if int(getattr(engine_config, "ulysses_parallel_size", 1)) != 1:
        raise RuntimeError(
            f"{label} invariant VeOmni engine does not admit Ulysses sequence parallelism"
        )
    if bool(getattr(engine_config, "use_fused_kernels", False)) or bool(
        getattr(model_config, "use_fused_kernels", False)
    ):
        raise RuntimeError(
            f"{label} invariant VeOmni engine requires use_fused_kernels=false "
            "(invariant chunked LM-head owns bounded-memory logprob scoring)"
        )
    if bool(getattr(model_config, "use_liger", False)):
        raise RuntimeError(f"{label} invariant VeOmni engine requires model.use_liger=false")
    if bool(getattr(engine_config, "pad_to_length", False)):
        raise RuntimeError(f"{label} invariant VeOmni engine requires pad_to_length=false")
    router_replay = getattr(engine_config, "router_replay", None)
    rr_mode = getattr(router_replay, "mode", "disabled") if router_replay is not None else "disabled"
    if rr_mode != "disabled":
        raise RuntimeError(
            f"{label} invariant VeOmni engine requires router_replay.mode='disabled' "
            "(bitwise invariant forward already matches rollout routing exactly)"
        )


def install_veomni_invariant_engine(spec: VeOmniModelSpec) -> None:
    """Install model-scoped VeOmniEngine build, FSDP2 mixed-precision, and export hooks."""
    install_veomni_verl_compat()

    from torch.distributed.tensor import DTensor
    from veomni.arguments import MixedPrecisionConfig
    from veomni.distributed.torch_parallelize import build_parallelize_model
    from veomni.models.auto import build_foundation_model
    from verl.workers.engine.veomni import transformer_impl as veomni_ti
    from verl.workers.engine.veomni import utils as veomni_utils

    engine_cls = veomni_ti.VeOmniEngine
    build_patch_attr = f"{spec.attr_prefix}_veomni_invariant_patched"
    strict_attr = f"{spec.attr_prefix}_veomni_strict_census"
    installed_attr = f"{spec.attr_prefix}_veomni_invariant_installed"
    census_attr = f"{spec.attr_prefix}_veomni_operator_census"
    audit_attr = f"{spec.attr_prefix}_veomni_invariant_route_audit"

    current_build = engine_cls._build_model_optimizer
    if not getattr(current_build, build_patch_attr, False):

        @wraps(current_build)
        def _wrapped_build_model_optimizer(self):
            hf_config = getattr(getattr(self, "model_config", None), "hf_config", None)
            if not spec.is_target_config(hf_config):
                return current_build(self)

            if spec.validate_num_experts_from_config:
                cfg_num_experts = int(
                    getattr(
                        hf_config,
                        "n_routed_experts",
                        getattr(hf_config, "num_local_experts", spec.num_experts),
                    )
                    or spec.num_experts
                )
                validate_veomni_engine_config(self, replace(spec, num_experts=cfg_num_experts))
            else:
                validate_veomni_engine_config(self, spec)

            if spec.pre_build_fn is not None:
                spec.pre_build_fn(self)

            veomni_mixed_precision_config = MixedPrecisionConfig(
                enable=self.engine_config.mixed_precision
            )
            ops_implementation = build_veomni_eager_ops_config()

            module = build_foundation_model(
                config_path=self._get_model_config_path(),
                weights_path=self.model_config.local_path,
                torch_dtype="float32" if veomni_mixed_precision_config.enable else "bfloat16",
                attn_implementation="sdpa",
                ops_implementation=ops_implementation,
                init_device=self.engine_config.init_device,
            )
            veomni_ti.log_gpu_memory_usage(
                f"After load base model ({spec.model_label} VeOmni invariant)",
                logger=veomni_ti.logger,
            )

            (spec.ensure_meta_fp32_fn or ensure_meta_a_log_fp32)(module)

            is_ref = bool(self.engine_config.forward_only)
            freeze_audit: dict[str, int] = {}
            if spec.freeze_before_forward_fn is not None:
                freeze_audit = spec.freeze_before_forward_fn(module, is_ref)

            default_strict = (
                bool(spec.default_strict_census_fn(hf_config))
                if spec.default_strict_census_fn is not None
                else True
            )
            strict_census = bool(getattr(self, strict_attr, default_strict))
            visual = visual_module(module)
            if spec.install_forward_kwargs_fn is not None:
                fwd_kwargs = spec.install_forward_kwargs_fn(self, module, strict_census)
            else:
                fwd_kwargs = {"strict": strict_census, "install_vision": visual is not None}
            census = spec.install_forward_fn(module, **fwd_kwargs)

            self._maybe_apply_async_activation_offload(module)

            fp32_params = (spec.fp32_params_fn or a_log_parameters)(module)
            if strict_census and (
                spec.expected_a_log_count > 0 or spec.expected_a_log_scalars > 0
            ):
                if (
                    len(fp32_params) != spec.expected_a_log_count
                    or sum(p.numel() for p in fp32_params) != spec.expected_a_log_scalars
                ):
                    raise RuntimeError(
                        f"{spec.model_label} VeOmni invariant engine expected "
                        f"{spec.expected_a_log_count} FP32 {spec.fp32_param_label} Parameters / "
                        f"{spec.expected_a_log_scalars} scalars"
                    )
            if any(p.dtype is not torch.float32 for p in fp32_params):
                raise RuntimeError(
                    f"{spec.model_label} VeOmni invariant engine requires FP32 "
                    f"{spec.fp32_param_label} Parameters"
                )

            basic_modules = list(
                set(getattr(module, "_no_split_modules", None) or [])
                | set(self.engine_config.basic_modules)
            )
            if visual is not None and "Embedding" in basic_modules:
                raise RuntimeError(
                    f"{spec.model_label} VeOmni invariant engine forbids 'Embedding' in basic_modules "
                    "(visual.pos_embed.weight is read directly by vLLM's interpolation kernel)"
                )

            cpu_ignored_params: list[torch.nn.Parameter] = []
            cpu_preloaded_names: set[str] = set()
            cpu_offload_audit: dict[str, Any] = {}
            if spec.prepare_cpu_offloaded_params_fn is not None:
                (
                    cpu_ignored_params,
                    cpu_preloaded_names,
                    cpu_offload_audit,
                ) = spec.prepare_cpu_offloaded_params_fn(module, self.model_config.local_path)

            veomni_ti.log_gpu_memory_usage(
                f"Before parallelize model ({spec.model_label} VeOmni invariant)",
                logger=veomni_ti.logger,
            )
            use_ep_stream_load = bool(
                spec.extra_parallel_stream_load
                and int(getattr(self.engine_config, "expert_parallel_size", 1) or 1) > 1
            )
            parallelize_extra: dict[str, Any] = {}
            if use_ep_stream_load:
                from .fast_stream_load import install_veomni_fast_ep_stream_load

                install_veomni_fast_ep_stream_load()
                parallelize_extra["extra_parallel_stream_load"] = True
            with (
                native_fp32_param_groups(fp32_params),
                exclude_cpu_params_from_fsdp2(cpu_ignored_params, cpu_preloaded_names),
            ):
                module = build_parallelize_model(
                    module,
                    init_device=self.engine_config.init_device,
                    weights_path=self.model_config.local_path,
                    enable_reshard_after_forward=self.engine_config.enable_full_shard,
                    mixed_precision=veomni_mixed_precision_config,
                    enable_gradient_checkpointing=self.model_config.enable_gradient_checkpointing,
                    enable_fsdp_offload=self.engine_config.enable_fsdp_offload,
                    basic_modules=basic_modules,
                    enable_reentrant=self.engine_config.enable_reentrant,
                    enable_forward_prefetch=self.engine_config.forward_prefetch,
                    broadcast_model_weights_from_rank0=not use_ep_stream_load,
                    fqn_to_index_mapping=veomni_ti.load_safetensors_index(
                        self.model_config.local_path
                    ),
                    **parallelize_extra,
                )
            veomni_ti.log_gpu_memory_usage(
                f"After parallelize model ({spec.model_label} VeOmni invariant)",
                logger=veomni_ti.logger,
            )

            if spec.post_parallelize_fn is not None:
                spec.post_parallelize_fn(module, self)
            if spec.align_rope_inv_freq:
                align_text_rope_inv_freq_cpu_fp32(module, spec)
            refresh_veomni_vision_cache(module)

            if not is_ref:
                optimizer = self._build_optimizer(module)
                if spec.post_optimizer_fn is not None:
                    spec.post_optimizer_fn(optimizer, module, self)
                lr_scheduler = self._build_lr_scheduler(optimizer)
            else:
                optimizer = None
                lr_scheduler = None

            self.module = module
            self.optimizer = optimizer
            self.lr_scheduler = lr_scheduler

            extra_audit = (
                spec.extra_audit_fn(self, module) if spec.extra_audit_fn is not None else {}
            )
            audit = {
                "engine": "veomni",
                "candidate": spec.candidate_name,
                "census": census,
                "expert_parallel_size": int(getattr(self.engine_config, "expert_parallel_size", 1)),
                "mixed_precision": bool(veomni_mixed_precision_config.enable),
                "use_remove_padding": bool(self.use_remove_padding),
                **freeze_audit,
                **cpu_offload_audit,
                **extra_audit,
                spec.fp32_audit_count_key: len(fp32_params),
                spec.fp32_audit_scalar_key: sum(p.numel() for p in fp32_params),
                "selected_logprob_provider": spec.selected_logprob_provider,
            }
            setattr(module, audit_attr, audit)
            print_rank0(
                f"{spec.log_prefix} " + json.dumps(audit, sort_keys=True, separators=(",", ":"))
            )

        setattr(_wrapped_build_model_optimizer, build_patch_attr, True)
        _wrapped_build_model_optimizer._original_build_model_optimizer = current_build
        engine_cls._build_model_optimizer = _wrapped_build_model_optimizer

    current_export = engine_cls.get_per_tensor_param
    if not getattr(current_export, spec.publication_patch_attr, False):
        is_fp32_state_name = spec.is_fp32_state_name_fn or (lambda n: n.endswith(".A_log"))

        @wraps(current_export)
        def _wrapped_get_per_tensor_param(self, *args, **kwargs):
            if not getattr(self.module, installed_attr, False):
                return current_export(self, *args, **kwargs)
            from .fsdp2_cpu_offload_opt import (
                drain_async_cpu_grad_acc,
                drain_forward_pipelined_cpu_adamw,
            )

            drain_async_cpu_grad_acc()
            drain_forward_pipelined_cpu_adamw()

            def _normalize_exported_tensor(
                name: str, tensor: torch.Tensor, fp32_seen: int
            ) -> tuple[torch.Tensor, int]:
                if is_fp32_state_name(name):
                    if tensor.dtype is not torch.float32:
                        raise RuntimeError(
                            f"{spec.model_label} VeOmni publication requires FP32 {name}, "
                            f"got {tensor.dtype}"
                        )
                    return tensor, fp32_seen + 1
                if tensor.is_floating_point() and tensor.dtype is not torch.bfloat16:
                    return tensor.to(torch.bfloat16), fp32_seen
                return tensor, fp32_seen

            def _check_fp32_count(fp32_seen: int) -> None:
                if not spec.fp32_census_count_key:
                    return
                expected_fp32 = int(
                    getattr(self.module, census_attr, {}).get(spec.fp32_census_count_key, 0)
                )
                if expected_fp32 and fp32_seen != expected_fp32:
                    raise RuntimeError(
                        f"{spec.model_label} VeOmni publication expected {expected_fp32} FP32 "
                        f"{spec.fp32_param_label} tensors, exported {fp32_seen}"
                    )

            def _stream_items_with_colocated_ep(
                items: Iterable[tuple[str, torch.Tensor]],
                *,
                ps: Any,
                process_func: Any,
                device: Any,
                colocated_plan: ColocatedRolloutEpConfig | None,
                colocated_group_owners: tuple[int, ...] | None,
                reclaim_hbm_on_exit: bool,
                on_complete: Callable[[], None] | None = None,
            ):
                actor_ep_size = int(ps.ep_size) if ps.ep_enabled else 1
                actor_ep_rank = int(ps.ep_rank) if ps.ep_enabled else 0
                fp32_seen = 0
                tensor = None
                local_3d = None
                bcast_tensor = None
                try:
                    for name, param in items:
                        tensor = param.detach().to(device, non_blocking=True)
                        if isinstance(tensor, DTensor):
                            tensor = tensor.full_tensor()
                        # Normalize BF16 BEFORE bucket-size checks & P2P gather so FP32 master
                        # expert tensors (e.g. GLM-5 [32, 4096, 6144] = 3072 MiB FP32 vs 1536 MiB BF16)
                        # fit cleanly inside 2048 MiB buckets and halve NVLink/SHM traffic.
                        tensor, fp32_seen = _normalize_exported_tensor(name, tensor, fp32_seen)
                        is_expert_layer = "mlp.experts." in name
                        is_proj = any(
                            proj in name
                            for proj in ("down_proj", "gate_proj", "up_proj", "gate_up_proj")
                        )
                        if (
                            colocated_plan is not None
                            and colocated_group_owners is not None
                            and is_expert_layer
                            and tensor.ndim == 3
                            and name.endswith(("gate_up_proj", "down_proj"))
                        ):
                            e_shard = int(tensor.size(0))
                            num_experts_global = e_shard * actor_ep_size
                            rollout_ep_size = colocated_plan.rollout_ep_size
                            if (
                                num_experts_global > 0
                                and (num_experts_global % rollout_ep_size) == 0
                            ):
                                e_rollout = num_experts_global // rollout_ep_size
                                out_nbytes = (
                                    e_rollout
                                    * (tensor.numel() // max(e_shard, 1))
                                    * tensor.element_size()
                                )
                                shm_ok = (
                                    (not colocated_plan.use_shm)
                                    or (colocated_plan.bucket_size_bytes is None)
                                    or (out_nbytes <= colocated_plan.bucket_size_bytes)
                                )
                                if shm_ok:
                                    local_3d = gather_colocated_ep_expert_tensor(
                                        tensor,
                                        actor_ep_size=actor_ep_size,
                                        actor_ep_rank=actor_ep_rank,
                                        ep_group=ps.ep_group if ps.ep_enabled else None,
                                        rollout_ep_size=rollout_ep_size,
                                        group_owners=colocated_group_owners,
                                    )
                                    tensor = None
                                    yield name, local_3d
                                    local_3d = None
                                    continue

                        if is_expert_layer and is_proj and ps.ep_enabled:
                            ep_rank, ep_size = ps.ep_rank, ps.ep_size
                            for src_ep_rank in range(ep_size):
                                # Fresh buffer per src rank prevents bucketed weight-sync
                                # consumers from aliasing overwritten broadcast storage.
                                bcast_tensor = (
                                    tensor if src_ep_rank == ep_rank else torch.empty_like(tensor)
                                )
                                torch.distributed.broadcast(
                                    bcast_tensor, group_src=src_ep_rank, group=ps.ep_group
                                )
                                yield from process_func(
                                    name,
                                    bcast_tensor,
                                    expert_id_base=src_ep_rank * bcast_tensor.size(0),
                                )
                                bcast_tensor = None
                        elif is_expert_layer:
                            yield from process_func(name, tensor, expert_id_base=0)
                        else:
                            yield name, tensor
                        tensor = None

                    _check_fp32_count(fp32_seen)
                    if on_complete is not None:
                        on_complete()
                finally:
                    items = ()
                    tensor = None
                    local_3d = None
                    bcast_tensor = None
                    if reclaim_hbm_on_exit:
                        _reclaim_veomni_actor_hbm(self.module)

            if spec.export_trainable_only:
                if self.engine_config.forward_only:
                    raise RuntimeError(
                        f"{spec.model_label} VeOmni reference engine cannot publish actor weights"
                    )
                is_frozen = spec.is_frozen_param_name or (lambda _name: False)
                initial_frozen_done_attr = f"{spec.attr_prefix}_initial_frozen_export_done"
                include_initial_frozen = bool(
                    spec.export_frozen_on_initial_sync
                    and not getattr(self, initial_frozen_done_attr, False)
                )
                trainable = [
                    (name, param)
                    for name, param in self.module.named_parameters()
                    if param.requires_grad and not is_frozen(name)
                ]
                if not trainable:
                    raise RuntimeError(
                        f"{spec.model_label} VeOmni publication found zero trainable parameters"
                    )
                if include_initial_frozen:
                    frozen_params = [
                        (name, param)
                        for name, param in self.module.named_parameters()
                        if is_frozen(name)
                    ]
                    if frozen_params:
                        trainable.extend(frozen_params)
                        print_rank0(
                            f"{spec.log_prefix}: Step-0 initial sync including "
                            f"{len(frozen_params)} frozen parameters "
                            "(subsequent steps export trainable only)"
                        )
                non_persistent_buffers: set[str] = set()
                for mod_prefix, submod in self.module.named_modules():
                    for buf_key in getattr(submod, "_non_persistent_buffers_set", ()):
                        non_persistent_buffers.add(
                            f"{mod_prefix}.{buf_key}" if mod_prefix else buf_key
                        )
                persistent_buffers = [
                    (name, buf)
                    for name, buf in self.module.named_buffers()
                    if name not in non_persistent_buffers and not is_frozen(name)
                ]
                if persistent_buffers:
                    trainable.extend(persistent_buffers)

                ps = veomni_ti.parallel_state.get_parallel_state()
                model_type = getattr(self.module.config, "model_type", "default")
                process_func = veomni_utils.get_moe_param_handler(model_type, ps.ep_enabled)
                device = veomni_ti.get_device_id()

                colocated_plan: ColocatedRolloutEpConfig | None = kwargs.pop(
                    "colocated_rollout_ep", None
                )
                if colocated_plan is None:
                    colocated_plan = getattr(self, _COLOCATED_ROLLOUT_EP_ATTR, None)

                actor_ep_size = int(ps.ep_size) if ps.ep_enabled else 1
                actor_ep_rank = int(ps.ep_rank) if ps.ep_enabled else 0
                colocated_group_owners: tuple[int, ...] | None = None
                if colocated_plan is not None and model_type in _COLOCATED_ROLLOUT_EP_MODEL_TYPES:
                    colocated_group_owners = _resolve_colocated_ep_group_owners(
                        ps.ep_group if ps.ep_enabled else None,
                        actor_ep_size=actor_ep_size,
                        actor_ep_rank=actor_ep_rank,
                        rollout_ep_size=colocated_plan.rollout_ep_size,
                        rollout_ep_rank=colocated_plan.rollout_ep_rank,
                    )

                def _mark_initial_frozen_done() -> None:
                    setattr(self, initial_frozen_done_attr, True)

                return (
                    _stream_items_with_colocated_ep(
                        trainable,
                        ps=ps,
                        process_func=process_func,
                        device=device,
                        colocated_plan=colocated_plan,
                        colocated_group_owners=colocated_group_owners,
                        reclaim_hbm_on_exit=True,
                        on_complete=_mark_initial_frozen_done if include_initial_frozen else None,
                    ),
                    None,
                )

            if spec.colocated_ep_3d_refit:
                colocated_plan = kwargs.pop("colocated_rollout_ep", None)
                if colocated_plan is None:
                    colocated_plan = getattr(self, _COLOCATED_ROLLOUT_EP_ATTR, None)
                if colocated_plan is not None:
                    get_conv = getattr(veomni_ti, "get_checkpoint_tensor_converter", None)
                    converter = get_conv(self.module) if callable(get_conv) else None
                    if not (converter is not None and hasattr(converter, "export_weights")):
                        ps = veomni_ti.parallel_state.get_parallel_state()
                        model_type = getattr(
                            getattr(self.module, "config", None), "model_type", "default"
                        )
                        actor_ep_size = int(ps.ep_size) if ps.ep_enabled else 1
                        actor_ep_rank = int(ps.ep_rank) if ps.ep_enabled else 0
                        colocated_group_owners = (
                            _resolve_colocated_ep_group_owners(
                                ps.ep_group if ps.ep_enabled else None,
                                actor_ep_size=actor_ep_size,
                                actor_ep_rank=actor_ep_rank,
                                rollout_ep_size=colocated_plan.rollout_ep_size,
                                rollout_ep_rank=colocated_plan.rollout_ep_rank,
                            )
                            if model_type in _COLOCATED_ROLLOUT_EP_MODEL_TYPES
                            else None
                        )
                        if colocated_group_owners is not None:
                            if (
                                getattr(self, "_is_offload_param", False)
                                and not getattr(self, "_uses_fsdp2_cpu_offload_policy", False)
                                and _has_non_cpu_tensor(self.module)
                            ):
                                veomni_ti.offload_veomni_model_to_cpu(self.module)
                            params_sd = self.module.state_dict()
                            convert_keys = getattr(veomni_ti, "convert_weight_keys", None)
                            if callable(convert_keys):
                                params_sd = convert_keys(
                                    params_sd,
                                    getattr(self.module, "_fsdp_wrapped_module", self.module),
                                )
                            process_func = veomni_utils.get_moe_param_handler(
                                model_type, ps.ep_enabled
                            )
                            device = veomni_ti.get_device_id()
                            return (
                                _stream_items_with_colocated_ep(
                                    list(params_sd.items()),
                                    ps=ps,
                                    process_func=process_func,
                                    device=device,
                                    colocated_plan=colocated_plan,
                                    colocated_group_owners=colocated_group_owners,
                                    reclaim_hbm_on_exit=True,
                                ),
                                None,
                            )

            gen, meta = current_export(self, *args, **kwargs)

            def _typed_generator():
                fp32_seen = 0
                for name, tensor in gen:
                    tensor, fp32_seen = _normalize_exported_tensor(name, tensor, fp32_seen)
                    yield name, tensor
                _check_fp32_count(fp32_seen)

            return _typed_generator(), meta

        setattr(_wrapped_get_per_tensor_param, spec.publication_patch_attr, True)
        _wrapped_get_per_tensor_param._original_get_per_tensor_param = current_export
        engine_cls.get_per_tensor_param = _wrapped_get_per_tensor_param

    if (spec.export_trainable_only or spec.colocated_ep_3d_refit) and spec.supports_expert_parallel:
        _patch_verl_colocated_rollout_ep_context()


def install_qwen4_moe_veomni_verl_bridges() -> None:
    """Install zero-arithmetic HF + VeOmni + VeRL runtime bridges for ``qwen4_moe`` (idempotent).

    Safe for both ``native_veomni`` and ``invariant_veomni`` arms:
    1. Registers ``qwen4_moe{,_text,_vision}`` in pinned HF Transformers registries.
    2. Wraps ``veomni.models.registry.MODELING_REGISTRY["qwen4_exp"]`` to accept
       ``Qwen4MoeForConditionalGeneration`` and aliases ``"qwen4_moe"`` to the same factory.
    3. Installs ``install_veomni_verl_compat()`` before importing ``verl.workers.engine.veomni.utils``.
    4. Wraps ``verl.utils.tokenizer.tokenizer.hf_processor`` (and re-exports) so
       ``Qwen4VLProcessor`` binds ``Qwen4ExpModel.get_rope_index`` instead of falling back to ``None``.
    5. Registers ``"qwen4_exp"`` and ``"qwen4_moe"`` vision placeholder token IDs in
       ``verl.workers.engine.veomni.utils.VL_TYPE2INDEX``.
    """
    from invariant_kernel.integrations.transformers.qwen3_8.qwen4_moe_bridge import (
        install_hf_qwen4_moe_bridge,
    )
    from invariant_kernel.integrations.verl.qwen3_8.worker import (
        patch_verl_qwen4_dedup_image_tokens_module,
        patch_verl_qwen4_hf_processor_module,
        patch_verl_qwen4_vl_type2index_module,
    )

    install_hf_qwen4_moe_bridge()

    try:
        from veomni.models.registry import MODELING_REGISTRY
        import veomni.models.transformers.qwen4_exp  # noqa: F401
    except ModuleNotFoundError as exc:
        if not (exc.name and exc.name.startswith("veomni")):
            raise
    else:
        valid_keys = set(MODELING_REGISTRY.valid_keys())
        if "qwen4_exp" in valid_keys:
            orig_register = MODELING_REGISTRY["qwen4_exp"]
            if getattr(orig_register, "_qwen4_moe_wrapped", False):
                wrapped_register = orig_register
            else:

                @wraps(orig_register)
                def _register_qwen4_family_modeling(architecture: str):
                    if architecture == "Qwen4MoeForConditionalGeneration":
                        architecture = "Qwen4ExpForConditionalGeneration"
                    return orig_register(architecture)

                _register_qwen4_family_modeling._qwen4_moe_wrapped = True
                _register_qwen4_family_modeling._original_register = orig_register
                MODELING_REGISTRY.register("qwen4_exp", _register_qwen4_family_modeling)
                if "qwen4_exp" in getattr(MODELING_REGISTRY, "_local_mapping", {}):
                    MODELING_REGISTRY["qwen4_exp"] = _register_qwen4_family_modeling
                wrapped_register = _register_qwen4_family_modeling
            if (
                "qwen4_moe" not in valid_keys
                or MODELING_REGISTRY["qwen4_moe"] is not wrapped_register
            ):
                MODELING_REGISTRY.register("qwen4_moe", wrapped_register)
                if "qwen4_moe" in getattr(MODELING_REGISTRY, "_local_mapping", {}):
                    MODELING_REGISTRY["qwen4_moe"] = wrapped_register

        # Fix upstream VeOmni typo: Qwen4ExpForConditionalGeneration leaves
        # _no_split_modules=None and Qwen4ExpModel names "Qwen4ExpDecoderLayer"
        # instead of "Qwen4ExpTextDecoderLayer", preventing per-layer FSDP2
        # sharding and MixedPrecisionPolicy bf16 input casting on native arms.
        try:
            from veomni.models.transformers.qwen4_exp.modeling_qwen4_exp import (
                Qwen4ExpForConditionalGeneration,
                Qwen4ExpModel,
            )
        except Exception:
            pass
        else:
            q4_no_split = ["Qwen4ExpTextDecoderLayer", "Qwen4ExpVisionBlock"]
            if not getattr(Qwen4ExpForConditionalGeneration, "_no_split_modules", None):
                Qwen4ExpForConditionalGeneration._no_split_modules = list(q4_no_split)
            model_ns = getattr(Qwen4ExpModel, "_no_split_modules", None)
            if not model_ns or "Qwen4ExpTextDecoderLayer" not in model_ns:
                Qwen4ExpModel._no_split_modules = list(q4_no_split)

    install_veomni_verl_compat()

    try:
        import verl.utils  # noqa: F401
        import verl.utils.tokenizer  # noqa: F401
        import verl.utils.tokenizer.tokenizer as verl_tok_mod
    except ModuleNotFoundError as exc:
        if not (exc.name and exc.name.startswith("verl")):
            raise
    else:
        try:
            import verl.workers.config.model  # noqa: F401
        except Exception:
            pass
        patch_verl_qwen4_hf_processor_module(verl_tok_mod)

    try:
        from verl.workers.engine.veomni import utils as verl_veomni_utils
    except ModuleNotFoundError as exc:
        if not (exc.name and exc.name.startswith(("verl", "veomni"))):
            raise
    else:
        patch_verl_qwen4_vl_type2index_module(verl_veomni_utils)

    try:
        from verl.workers.rollout import utils as verl_rollout_utils
    except ModuleNotFoundError as exc:
        if not (exc.name and exc.name.startswith("verl")):
            raise
    else:
        patch_verl_qwen4_dedup_image_tokens_module(verl_rollout_utils)


def extract_rollout_tree_forward_kwargs(
    engine: Any,
    strict_census: bool,
    *,
    attr_prefix: str,
    default_tp_leaves: int = 1,
    default_ep_leaves: int = 0,
) -> dict[str, Any]:
    """Extract canonical rollout TP/EP binary-tree leaf counts from engine config."""
    hf_config = getattr(getattr(engine, "model_config", None), "hf_config", None)
    override_cfg = getattr(getattr(engine, "model_config", None), "override_config", None) or {}
    tp_key = f"{attr_prefix}_rollout_tp_tree_leaves"
    ep_key = f"{attr_prefix}_rollout_ep_tree_leaves"
    tp_tree_leaves = int(
        override_cfg.get(tp_key, getattr(hf_config, tp_key, default_tp_leaves)) or 1
    )
    raw_ep_leaves = override_cfg.get(ep_key, getattr(hf_config, ep_key, default_ep_leaves))
    ep_tree_leaves = int(0 if raw_ep_leaves is None else raw_ep_leaves)
    return {
        "strict": strict_census,
        "tp_tree_leaves": tp_tree_leaves,
        "ep_tree_leaves": ep_tree_leaves,
    }


def run_veomni_fp8_post_parallelize(
    module: torch.nn.Module,
    engine: Any,
    *,
    attr_prefix: str,
    is_fp32_param_name_fn: Callable[[str], bool] | None = None,
    keep_dense_unsharded_after_forward: bool = False,
) -> None:
    """Install FSDP2 comm overlap, coalesced FP8 AllGather, and BF16 grad D2H hooks."""
    from .fp8_all_gather import (
        configure_glm5_fsdp2_comm_overlap,
        install_fsdp2_bf16_grad_d2h_patch,
        register_glm5_fp8_all_gather,
    )

    comm_summary = configure_glm5_fsdp2_comm_overlap(
        module,
        keep_dense_unsharded_after_forward=keep_dense_unsharded_after_forward,
    )
    fp8_ag_count = 0
    if comm_summary.get("fsdp_modules", 0) > 0:
        reg_kwargs: dict[str, Any] = {
            "gpu_fp8_cache": True,
            "gpu_l2_cache": False,
        }
        if is_fp32_param_name_fn is not None:
            reg_kwargs["is_fp32_param_name_fn"] = is_fp32_param_name_fn
        fp8_ag_count = register_glm5_fp8_all_gather(module, **reg_kwargs)
    if bool(getattr(getattr(engine, "engine_config", None), "enable_fsdp_offload", False)):
        install_fsdp2_bf16_grad_d2h_patch(enabled=True)
    setattr(module, f"{attr_prefix}_fsdp2_comm_overlap", comm_summary)
    setattr(module, f"{attr_prefix}_fp8_all_gather_registered", fp8_ag_count)


def run_veomni_fp8_post_optimizer(
    optimizer: Any,
    module: torch.nn.Module,
    *,
    attr_prefix: str,
    is_fp32_param_name_fn: Callable[[str], bool] | None = None,
) -> None:
    """Hook optimizer step FP8 cache invalidation & record CPU AdamW state summary."""
    from .fp8_all_gather import hook_optimizer_fp8_cache_invalidation
    from .fsdp2_cpu_offload_opt import summarize_cpu_offload_adamw_state_config

    hook_kwargs: dict[str, Any] = {"bf16_optimizer_states": True}
    if is_fp32_param_name_fn is not None:
        hook_kwargs["is_fp32_param_name_fn"] = is_fp32_param_name_fn
    hook_optimizer_fp8_cache_invalidation(optimizer, module, **hook_kwargs)
    setattr(
        module,
        f"{attr_prefix}_cpu_adamw_state_summary",
        summarize_cpu_offload_adamw_state_config(optimizer),
    )


def build_veomni_fp8_extra_audit(
    module: torch.nn.Module,
    *,
    attr_prefix: str,
    include_fp8_backward: bool = True,
) -> dict[str, Any]:
    """Build structured FP8 AllGather / FSDP2 comm-overlap / CPU AdamW audit payload."""
    from .fp8_all_gather import glm5_fp8_cache_stats

    stats = glm5_fp8_cache_stats(module)
    comm = dict(getattr(module, f"{attr_prefix}_fsdp2_comm_overlap", {}) or {})
    adamw_summary = dict(getattr(module, f"{attr_prefix}_cpu_adamw_state_summary", {}) or {})
    payload: dict[str, Any] = {"fp8_w8a8": True}
    if include_fp8_backward:
        payload["fp8_backward"] = True
    payload.update(
        {
            "fp8_all_gather_params": int(
                getattr(module, f"{attr_prefix}_fp8_all_gather_registered", 0)
            ),
            "fsdp2_comm_overlap": comm,
            "fp32_groups_coalesced_from": int(comm.get("fp32_groups_coalesced_from", 0)),
            "fp32_groups_coalesced_to": int(comm.get("fp32_groups_coalesced_to", 0)),
            "fp32_params_coalesced": int(comm.get("fp32_params_coalesced", 0)),
            "fp32_prefetch_pruned": int(comm.get("fp32_prefetch_pruned", 0)),
            "dense_groups_kept_unsharded_after_forward": int(
                comm.get("dense_groups_kept_unsharded_after_forward", 0)
            ),
            "forward_prefetch_blocks_configured": int(
                comm.get("forward_prefetch_blocks_configured", 0)
            ),
            "fp8_cpu_cache_enabled_params": int(stats["cpu_cache_enabled_params"]),
            "fp8_gpu_l2_cache_enabled_params": int(stats["gpu_l2_cache_enabled_params"]),
            "fp8_cpu_cache_prefilled_params": int(stats["valid_cpu_cached_params"]),
            "cpu_adamw_state_dtype": str(adamw_summary.get("state_dtype", "unset")),
            "cpu_adamw_bf16_elems_pct": float(adamw_summary.get("bf16_state_elems_pct", 0.0)),
        }
    )
    return payload


def patch_verl_model_veomni_engine(
    target_spec: VeOmniModelSpec,
    *,
    fp8_w8a8: bool = False,
) -> None:
    """Install or re-mode a model's ``VeOmniEngine._build_model_optimizer`` hook."""
    from verl.workers.engine.veomni import transformer_impl as veomni_ti

    prefix = target_spec.attr_prefix
    patch_attr = f"{prefix}_veomni_invariant_patched"
    mode_attr = f"{prefix}_veomni_mode_key"
    spec_attr = f"{prefix}_veomni_spec"

    mode_key = bool(fp8_w8a8)
    engine_cls = veomni_ti.VeOmniEngine
    current_build = engine_cls._build_model_optimizer
    if (
        getattr(current_build, patch_attr, False)
        and getattr(current_build, mode_attr, None) != mode_key
    ):
        orig = getattr(current_build, "_original_build_model_optimizer", None)
        if orig is not None:
            engine_cls._build_model_optimizer = orig

    install_veomni_invariant_engine(target_spec)
    if getattr(engine_cls._build_model_optimizer, patch_attr, False):
        setattr(engine_cls._build_model_optimizer, mode_attr, mode_key)
        setattr(engine_cls._build_model_optimizer, spec_attr, target_spec)


def dict_compilation_config(value: Any) -> dict[str, Any]:
    """Normalize a vLLM ``compilation_config`` value (dict, JSON string, or model) into a dict."""
    if value is None:
        return {}
    if isinstance(value, str):
        return json.loads(value)
    if isinstance(value, dict):
        return dict(value)
    if hasattr(value, "model_dump"):
        return dict(value.model_dump())
    if hasattr(value, "to_dict"):
        return dict(value.to_dict())
    return dict(value)


def patch_verl_vllm_invariant_runtime(
    *,
    model_label: str,
    attr_prefix: str,
    is_target_config: Callable[[Any], bool],
    compilation_config_fn: Callable[..., dict[str, Any]],
    fp8_w8a8: bool,
    fp8_config_prefix: str,
    sleep_preserve_patterns_fn: Callable[[Any, dict[str, Any]], list[str]] | None = None,
) -> None:
    """Enforce model-scoped invariant vLLM rollout settings inside VeRL's ``vLLMHttpServer``."""
    from verl.workers.rollout.vllm_rollout import vllm_async_server

    patch_attr = f"{attr_prefix}_invariant_patched"
    mode_attr = f"{attr_prefix}_vllm_mode_key"

    server_cls = vllm_async_server.vLLMHttpServer
    mode_key = bool(fp8_w8a8)
    current = server_cls._preprocess_engine_kwargs
    if getattr(current, patch_attr, False):
        if getattr(current, mode_attr, None) == mode_key:
            return
        orig = getattr(current, "_original_preprocess_engine_kwargs", None)
        if orig is not None:
            current = orig

    def _wrapped_preprocess(self, engine_kwargs):
        current(self, engine_kwargs)
        hf_config = getattr(getattr(self, "model_config", None), "hf_config", None)
        if not is_target_config(hf_config):
            return

        os.environ["VLLM_BATCH_INVARIANT"] = "1"
        if engine_kwargs.get("enforce_eager", False):
            raise RuntimeError(f"{model_label} invariant VeRL rollout requires CUDA Graphs")
        if engine_kwargs.get("speculative_config") is not None:
            raise RuntimeError(
                f"{model_label} invariant VeRL rollout does not admit speculative decoding"
            )
        if int(engine_kwargs.get("pipeline_parallel_size", 1)) != 1:
            raise RuntimeError(f"{model_label} invariant VeRL rollout requires PP=1")

        requested = dict_compilation_config(engine_kwargs.get("compilation_config"))
        graph_mode = str(
            requested.get("cudagraph_mode", "FULL_AND_PIECEWISE")
            if isinstance(requested, dict)
            else "FULL_AND_PIECEWISE"
        ).strip()

        additional = dict(engine_kwargs.get("additional_config") or {})
        if mode_key:
            additional[f"{fp8_config_prefix}_fp8_w8a8"] = True
            additional.setdefault(f"{fp8_config_prefix}_fp8_use_ue8m0", True)

        updates: dict[str, Any] = {
            "dtype": "bfloat16",
            "kv_cache_dtype": "bfloat16",
            "enforce_eager": False,
            "compilation_config": compilation_config_fn(
                requested, cudagraph_mode=graph_mode
            ),
        }
        if additional:
            updates["additional_config"] = additional

        if sleep_preserve_patterns_fn is not None:
            preserve_patterns = sleep_preserve_patterns_fn(hf_config, engine_kwargs)
            if preserve_patterns:
                try:
                    from invariant_kernel.integrations.verl.sleep_preserve import (
                        merge_preserve_patterns,
                        vllm_supports_sleep_preserve_parameter_names,
                    )

                    if vllm_supports_sleep_preserve_parameter_names():
                        updates["sleep_preserve_parameter_names"] = merge_preserve_patterns(
                            engine_kwargs.get("sleep_preserve_parameter_names"),
                            preserve_patterns,
                        )
                except Exception:
                    pass

        engine_kwargs.update(updates)

    setattr(_wrapped_preprocess, patch_attr, True)
    setattr(_wrapped_preprocess, mode_attr, mode_key)
    _wrapped_preprocess._original_preprocess_engine_kwargs = current
    server_cls._preprocess_engine_kwargs = _wrapped_preprocess


__all__ = [
    "ColocatedRolloutEpConfig",
    "VeOmniModelSpec",
    "a_log_parameters",
    "align_text_rope_inv_freq_cpu_fp32",
    "bind_veomni_rows_kwarg",
    "build_veomni_eager_ops_config",
    "build_veomni_fp8_extra_audit",
    "compute_veomni_chunked_ce_loss",
    "compute_veomni_chunked_log_probs",
    "dict_compilation_config",
    "ensure_meta_a_log_fp32",
    "exclude_cpu_params_from_fsdp2",
    "extract_rollout_tree_forward_kwargs",
    "freeze_visual_encoder_keep_merger",
    "gather_colocated_ep_expert_tensor",
    "install_qwen4_moe_veomni_verl_bridges",
    "install_veomni_invariant_engine",
    "install_veomni_multimodal_text_only_guard",
    "install_veomni_row_metadata",
    "layer_type",
    "make_veomni_gdn_forward",
    "normalize_veomni_position_ids",
    "patch_verl_model_veomni_engine",
    "patch_verl_vllm_invariant_runtime",
    "plan_colocated_ep_p2p",
    "pop_veomni_varlen_kwargs",
    "print_rank0",
    "refresh_veomni_vision_cache",
    "resolve_colocated_rollout_ep_config",
    "resolve_veomni_causal_targets",
    "resolve_veomni_ep_state",
    "resolve_veomni_sp_state",
    "run_veomni_fp8_post_optimizer",
    "run_veomni_fp8_post_parallelize",
    "tensor_version",
    "text_model",
    "validate_explicit_cu_seqlens",
    "validate_veomni_engine_config",
    "verify_veomni_ep_local_experts",
    "visual_module",
]
