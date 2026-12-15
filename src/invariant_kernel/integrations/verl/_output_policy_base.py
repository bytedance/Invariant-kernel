# Copyright (c) 2026 ByteDance Ltd. and/or its affiliates
# SPDX-License-Identifier: MIT

"""Shared VeRL FSDP output-policy and packed chunked-scoring helpers."""

from __future__ import annotations

from collections.abc import Callable
from copy import copy
from functools import wraps
from typing import Any

import torch

from ..transformers._invariant_logprob_base import masked_vocab_entropy_from_logits
from .rollout_sampling import fp32_bits

DEFAULT_OUTPUT_CHUNK_SIZE = 1024


def mask_output_logits(
    logits: torch.Tensor,
    *,
    vocab_size: int,
    banned_token_ids: list[int] | tuple[int, ...],
) -> torch.Tensor:
    """Keep raw model outputs unchanged; masked columns have zero gradient."""
    if not 0 < vocab_size <= logits.shape[-1]:
        raise ValueError("Tokenizer vocabulary must fit the model output vocabulary")
    if any(i < 0 or i >= vocab_size for i in banned_token_ids):
        raise ValueError("Suppressed token IDs must belong to the tokenizer vocabulary")
    mask = torch.arange(logits.shape[-1], device=logits.device) >= vocab_size
    mask[list(banned_token_ids)] = True
    return logits.masked_fill(mask, float("-inf"))


def extract_packed_indices_and_temperatures(
    model_inputs: dict[str, Any],
    output_args: dict[str, Any],
    micro_batch: Any,
    *,
    error_prefix: str,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Validate packed ``[1, T_packed]`` scoring inputs and expand per-token temperatures."""
    ids = model_inputs["input_ids"]
    if ids.ndim != 2 or ids.shape[0] != 1:
        raise RuntimeError(f"{error_prefix} expects [1, T_packed] input_ids")
    if model_inputs.get("attention_mask") is not None:
        raise RuntimeError(f"{error_prefix} requires attention_mask=None")
    total_tokens = ids.shape[1]
    offsets = micro_batch["input_ids"].offsets().to(device=ids.device)
    if int(offsets[0].item()) != 0 or int(offsets[-1].item()) != total_tokens:
        raise RuntimeError(f"{error_prefix} offsets do not match packed tokens")
    indices = torch.arange(total_tokens, dtype=torch.long, device=ids.device)
    if "temperature_rmpad" in output_args and output_args["temperature_rmpad"] is not None:
        temperatures = output_args["temperature_rmpad"].reshape(-1)
    else:
        seq_lengths = (offsets[1:] - offsets[:-1]).to(device=ids.device)
        temperatures = torch.repeat_interleave(
            output_args["temperature"].reshape(-1),
            seq_lengths,
        )
    return indices, temperatures


def unpad_scores_to_nested(
    scores: dict[str, torch.Tensor],
    micro_batch: Any,
) -> dict[str, torch.Tensor]:
    """Convert flat per-valid-row score tensors back to VeRL jagged nested tensors."""
    offsets = micro_batch["input_ids"].offsets()
    return {
        key: torch.nested.nested_tensor_from_jagged(value, offsets)
        for key, value in scores.items()
    }


def _resolve_temperature_is_one(output_args: dict[str, Any]) -> bool | None:
    """Resolve unit-temperature flag on CPU from VeRL ``output_args`` without GPU sync."""
    flag = output_args.get("temperature_is_one")
    if flag is not None:
        return bool(flag)
    if output_args.get("temperature_rmpad") is not None:
        return None
    raw = output_args.get("temperature")
    if raw is None:
        return True
    if isinstance(raw, (int, float)) and not isinstance(raw, bool):
        return float(raw) == 1.0
    return None


def resolve_engine_output_policy(
    engine: Any,
    *,
    policy_attr: str,
    owners_attr: str,
    masks_attr: str,
    error_prefix: str,
    get_vision_placeholder_token_ids: Callable[[Any], list[int]] | None = None,
    expected_policy: dict[str, Any] | None = None,
    expected_policy_error_prefix: str | None = None,
    text_only: bool = False,
    default_vocab_width: int | None = None,
) -> dict[str, Any]:
    """Resolve and cache tokenizer/processor vocabulary policy on a VeRL FSDP engine."""
    config = engine.model_config
    tokenizer = getattr(config, "tokenizer", None)
    if text_only:
        hf_config = getattr(config, "hf_config", None)
        vocab_width = int(
            getattr(hf_config, "vocab_size", default_vocab_width or 0) or default_vocab_width or 0
        )
        owners = getattr(engine, owners_attr, None)
        if owners is None or owners != (config, tokenizer):
            tok_vocab = len(tokenizer) if tokenizer is not None else vocab_width
            if vocab_width > 0 and not 0 < tok_vocab <= vocab_width:
                tok_vocab = vocab_width
            setattr(
                engine,
                policy_attr,
                {
                    "vocab_size": tok_vocab,
                    "banned_token_ids": [],
                },
            )
            setattr(engine, owners_attr, (config, tokenizer))
            setattr(engine, masks_attr, {})
    else:
        processor = getattr(config, "processor", None)
        if tokenizer is None or processor is None:
            raise RuntimeError(f"{error_prefix} output policy requires the rollout tokenizer/processor")
        assert get_vision_placeholder_token_ids is not None
        owners = getattr(engine, owners_attr, None)
        if owners is None or any(
            previous is not current
            for previous, current in zip(owners, (config, tokenizer, processor))
        ):
            setattr(
                engine,
                policy_attr,
                {
                    "vocab_size": len(tokenizer),
                    "banned_token_ids": get_vision_placeholder_token_ids(processor),
                },
            )
            setattr(engine, owners_attr, (config, tokenizer, processor))
            setattr(engine, masks_attr, {})
    policy = getattr(engine, policy_attr)
    if expected_policy is not None and policy != expected_policy:
        prefix = expected_policy_error_prefix or error_prefix
        raise RuntimeError(f"{prefix} tokenizer output policy changed: {policy}")
    return policy


def install_chunked_output_policy(
    *,
    model_prefix: str,
    attr_prefix: str,
    patch_marker_attr: str,
    is_target_config: Callable[[Any], bool],
    score_result_key: str,
    scoring_kwarg: str,
    load_scoring_deps: Callable[[], tuple[type[Any], Callable[..., Any], Callable[..., Any]]],
    vocab_width: int = 248_320,
    enabled: bool = True,
    chunk_size: int = DEFAULT_OUTPUT_CHUNK_SIZE,
    expected_policy: dict[str, Any] | None = None,
    expected_policy_error_prefix: str | None = None,
    prepare_error_prefix: str | None = None,
    check_sp_in_prepare: bool = False,
    require_bf16_logits_in_prepare: bool = False,
    patch_entropy: bool = False,
    record_original_attrs: bool = False,
    text_only: bool = False,
) -> None:
    """Install FSDP output-policy and chunked-scoring hooks in VeRL (multimodal or text-only)."""
    from verl.utils import tensordict_utils as tu
    from verl.workers.engine.fsdp.transformer_impl import FSDPEngineWithLMHead

    get_vision_placeholder_token_ids = None
    if not text_only:
        from verl.workers.rollout.utils import get_vision_placeholder_token_ids

    current = FSDPEngineWithLMHead.prepare_model_outputs
    if getattr(current, patch_marker_attr, False):
        return

    original_inputs = FSDPEngineWithLMHead.prepare_model_inputs
    functional = None
    original_entropy = None
    if patch_entropy:
        from verl.utils import torch_functional as functional

        original_entropy = functional.entropy_from_logits
    policy_attr = f"{attr_prefix}_output_policy"
    owners_attr = f"{attr_prefix}_output_policy_owners"
    masks_attr = f"{attr_prefix}_vocabulary_masks"
    chunked_attr = f"{attr_prefix}_chunked_output"
    chunk_size_attr = f"{attr_prefix}_output_chunk_size"
    prep_prefix = prepare_error_prefix or f"{model_prefix} output policy"

    def policy_for(self):
        return resolve_engine_output_policy(
            self,
            policy_attr=policy_attr,
            owners_attr=owners_attr,
            masks_attr=masks_attr,
            error_prefix=model_prefix,
            get_vision_placeholder_token_ids=get_vision_placeholder_token_ids,
            expected_policy=expected_policy,
            expected_policy_error_prefix=expected_policy_error_prefix,
            text_only=text_only,
            default_vocab_width=vocab_width,
        )

    def inputs(self, micro_batch):
        model_inputs, output_args = original_inputs(self, micro_batch)
        hf_config = getattr(getattr(self, "model_config", None), "hf_config", None)
        if not is_target_config(hf_config):
            return model_inputs, output_args
        if not getattr(self, chunked_attr, enabled):
            return model_inputs, output_args
        is_packed = bool(tu.get_non_tensor_data(micro_batch, "use_remove_padding", default=True))
        if tu.get_non_tensor_data(micro_batch, "use_fused_kernels", default=False):
            raise RuntimeError(f"{model_prefix} chunked scoring preserves the invariant providers")
        if getattr(self, "use_ulysses_sp", False):
            raise RuntimeError(f"{model_prefix} chunked scoring does not admit sequence parallelism")
        # Distillation consumes logits directly and retains the original path.
        if any(
            tu.get_non_tensor_data(micro_batch, key, default=False)
            for key in ("distillation_use_topk", "distillation_only")
        ):
            return model_inputs, output_args

        scoring_cls, prepare_rows, validator = load_scoring_deps()
        policy = policy_for(self)
        ids = model_inputs["input_ids"]
        eff_vocab_width = (
            int(getattr(hf_config, "vocab_size", vocab_width) or vocab_width)
            if text_only
            else vocab_width
        )
        need_vocab_mask = (
            not text_only
            or policy["vocab_size"] < eff_vocab_width
            or bool(policy["banned_token_ids"])
        )
        if need_vocab_mask:
            masks = getattr(self, masks_attr)
            key = (ids.device, eff_vocab_width)
            if key not in masks:
                # Reuse the checked public policy, once per engine/device.
                masks[key] = torch.isneginf(
                    mask_output_logits(torch.zeros(eff_vocab_width, device=ids.device), **policy)
                )
            vocab_mask: torch.Tensor | None = masks[key]
        else:
            vocab_mask = None

        if is_packed:
            indices, temperatures = extract_packed_indices_and_temperatures(
                model_inputs,
                output_args,
                micro_batch,
                error_prefix=f"{model_prefix} packed chunked scoring",
            )
        else:
            rows = prepare_rows(
                model_inputs["attention_mask"],
                *ids.shape,
                ids.device,
                validator=validator,
            )
            indices = rows.indices
            temperatures = torch.repeat_interleave(
                output_args["temperature"],
                torch.tensor(rows.lengths, device=ids.device),
            )
        model_inputs[scoring_kwarg] = scoring_cls(
            indices=indices,
            labels=output_args["input_ids_rmpad_rolled"].reshape(-1),
            temperatures=fp32_bits(temperatures),
            vocabulary_mask=vocab_mask,
            calculate_entropy=tu.get_non_tensor_data(
                micro_batch, "calculate_entropy", default=False
            ),
            calculate_sum_pi_squared=tu.get_non_tensor_data(
                micro_batch, "calculate_sum_pi_squared", default=False
            ),
            chunk_size=int(getattr(self, chunk_size_attr, chunk_size)),
            temperature_is_one=_resolve_temperature_is_one(output_args),
        )
        return model_inputs, output_args

    @wraps(current)
    def prepare(self, output, output_args, micro_batch, logits_processor_func):
        config = getattr(self, "model_config", None)
        hf_config = getattr(config, "hf_config", None)
        if not is_target_config(hf_config):
            return current(self, output, output_args, micro_batch, logits_processor_func)
        if check_sp_in_prepare and getattr(self, "use_ulysses_sp", False):
            raise RuntimeError(f"{prep_prefix} does not admit sequence parallelism")
        if tu.get_non_tensor_data(micro_batch, "use_fused_kernels", default=False):
            raise RuntimeError(f"{prep_prefix} requires materialized logits")
        if isinstance(output, dict) and score_result_key in output:
            return unpad_scores_to_nested(output[score_result_key], micro_batch)
        policy = policy_for(self)
        eff_vocab_width = (
            int(getattr(hf_config, "vocab_size", vocab_width) or vocab_width)
            if text_only
            else vocab_width
        )
        if require_bf16_logits_in_prepare and (
            output.logits.dtype != torch.bfloat16 or output.logits.shape[-1] != eff_vocab_width
        ):
            raise RuntimeError(
                f"{model_prefix} RL scorer requires BF16 logits with vocabulary {eff_vocab_width}"
            )
        if (
            not text_only
            or policy["vocab_size"] < eff_vocab_width
            or bool(policy["banned_token_ids"])
        ):
            masked_output = copy(output)
            masked_output.logits = mask_output_logits(output.logits, **policy)
            output = masked_output
        setattr(self, policy_attr, policy)
        return current(self, output, output_args, micro_batch, logits_processor_func)

    setattr(prepare, patch_marker_attr, True)
    if record_original_attrs:
        prepare._original_prepare_model_outputs = current
        setattr(inputs, patch_marker_attr, True)
        inputs._original_prepare_model_inputs = original_inputs
    if patch_entropy:

        @wraps(original_entropy)
        def entropy(logits):
            return masked_vocab_entropy_from_logits(
                logits,
                vocab_size=vocab_width,
                original_entropy=original_entropy,
            )

        functional.entropy_from_logits = entropy
    FSDPEngineWithLMHead.prepare_model_outputs = prepare
    FSDPEngineWithLMHead.prepare_model_inputs = inputs


install_qwen_output_policy = install_chunked_output_policy


__all__ = [
    "DEFAULT_OUTPUT_CHUNK_SIZE",
    "extract_packed_indices_and_temperatures",
    "install_chunked_output_policy",
    "install_qwen_output_policy",
    "mask_output_logits",
    "resolve_engine_output_policy",
    "unpad_scores_to_nested",
]
