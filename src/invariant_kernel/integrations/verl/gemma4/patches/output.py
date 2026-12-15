# Copyright (c) 2026 ByteDance Ltd. and/or its affiliates
# SPDX-License-Identifier: MIT

"""Use Gemma's bounded output scoring in native VeRL dense FSDP consumers."""

from __future__ import annotations

from ..._output_policy_base import (
    extract_packed_indices_and_temperatures,
    unpad_scores_to_nested,
)
from ...rollout_sampling import fp32_bits
from .common import _is_gemma4_config

DEFAULT_OUTPUT_CHUNK_SIZE = 1024


def _patch_verl_gemma4_chunked_output(
    *,
    enabled: bool = True,
    chunk_size: int = DEFAULT_OUTPUT_CHUNK_SIZE,
):
    from verl.utils import tensordict_utils as tu
    from verl.workers.engine.fsdp.transformer_impl import FSDPEngineWithLMHead

    original_inputs = FSDPEngineWithLMHead.prepare_model_inputs
    original_outputs = FSDPEngineWithLMHead.prepare_model_outputs
    if getattr(original_inputs, "_gemma4_chunked_output_patched", False):
        return

    def inputs(self, micro_batch):
        model_inputs, output_args = original_inputs(self, micro_batch)
        if not _is_gemma4_config(getattr(self.model_config, "hf_config", None)):
            return model_inputs, output_args
        if not getattr(self, "_gemma4_chunked_output", enabled):
            return model_inputs, output_args
        is_packed = bool(tu.get_non_tensor_data(micro_batch, "use_remove_padding", default=True))
        if self.use_ulysses_sp:
            raise RuntimeError("Gemma chunked output requires SP1")
        if tu.get_non_tensor_data(micro_batch, "use_fused_kernels", default=False):
            raise RuntimeError("Gemma chunked output retains the original logprob provider")
        if any(
            tu.get_non_tensor_data(micro_batch, key, default=False)
            for key in ("distillation_use_topk", "distillation_only")
        ):
            return model_inputs, output_args
        from invariant_kernel.integrations.transformers.gemma4.chunked_output import ScoringRequest

        if is_packed:
            indices, temperatures = extract_packed_indices_and_temperatures(
                model_inputs,
                output_args,
                micro_batch,
                error_prefix="Gemma packed chunked output",
            )
        else:
            mask = model_inputs["attention_mask"]
            indices = mask.reshape(-1).bool().nonzero().flatten()
            temperatures = (
                output_args["temperature"][:, None]
                .expand_as(mask)
                .reshape(-1)
                .index_select(0, indices)
            )
        model_inputs["_gemma4_scoring"] = ScoringRequest(
            indices=indices,
            labels=output_args["input_ids_rmpad_rolled"].reshape(-1),
            temperatures=fp32_bits(temperatures),
            calculate_entropy=tu.get_non_tensor_data(
                micro_batch, "calculate_entropy", default=False
            ),
            calculate_sum_pi_squared=tu.get_non_tensor_data(
                micro_batch, "calculate_sum_pi_squared", default=False
            ),
            chunk_size=int(getattr(self, "_gemma4_output_chunk_size", chunk_size)),
        )
        return model_inputs, output_args

    def outputs(self, output, output_args, micro_batch, logits_processor_func):
        if (
            _is_gemma4_config(getattr(self.model_config, "hf_config", None))
            and isinstance(output, dict)
            and "gemma4_scores" in output
        ):
            return unpad_scores_to_nested(output["gemma4_scores"], micro_batch)
        return original_outputs(self, output, output_args, micro_batch, logits_processor_func)

    inputs._gemma4_chunked_output_patched = True
    inputs._original_prepare_model_inputs = original_inputs
    outputs._original_prepare_model_outputs = original_outputs
    FSDPEngineWithLMHead.prepare_model_inputs = inputs
    FSDPEngineWithLMHead.prepare_model_outputs = outputs
