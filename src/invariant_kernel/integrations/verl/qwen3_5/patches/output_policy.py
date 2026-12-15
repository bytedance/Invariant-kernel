# Copyright (c) 2026 ByteDance Ltd. and/or its affiliates
# SPDX-License-Identifier: MIT

"""Apply VeRL's rollout vocabulary policy to Qwen3.5 FSDP consumers."""

from __future__ import annotations

from ..._output_policy_base import (
    install_qwen_output_policy,
    mask_output_logits as mask_qwen35_output_logits,
)
from ..._common import is_qwen35_config

DEFAULT_OUTPUT_CHUNK_SIZE = 1024


def _load_qwen35_scoring_deps():
    from invariant_kernel.integrations.transformers.qwen3_5.chunked_output import ScoringRequest
    from invariant_kernel.integrations.transformers.qwen3_5.modeling import _right_padded_lengths
    from invariant_kernel.integrations.transformers.qwen3_5.row_metadata import prepare_rows

    return ScoringRequest, prepare_rows, _right_padded_lengths


def _patch_verl_qwen35_output_policy(
    *,
    enabled: bool = True,
    chunk_size: int = DEFAULT_OUTPUT_CHUNK_SIZE,
):
    install_qwen_output_policy(
        model_prefix="Qwen3.5",
        attr_prefix="_qwen35",
        patch_marker_attr="_qwen35_output_policy_patched",
        is_target_config=is_qwen35_config,
        score_result_key="qwen35_scores",
        scoring_kwarg="_qwen35_scoring",
        load_scoring_deps=_load_qwen35_scoring_deps,
        enabled=enabled,
        chunk_size=chunk_size,
        record_original_attrs=True,
    )
