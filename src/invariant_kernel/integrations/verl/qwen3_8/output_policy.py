# Copyright (c) 2026 ByteDance Ltd. and/or its affiliates
# SPDX-License-Identifier: MIT

"""Apply the shared legal-vocabulary/entropy policy to Qwen3.8 & Qwen4-35B RL."""

from __future__ import annotations

from .._common import is_qwen38_flash_next_config, is_qwen4_35b_config
from .._output_policy_base import install_qwen_output_policy

DEFAULT_OUTPUT_CHUNK_SIZE = 1024

_EXPECTED_QWEN38_POLICY = {
    "vocab_size": 248077,
    "banned_token_ids": [248056, 248057],
}
_EXPECTED_QWEN4_35B_POLICY = {
    "vocab_size": 248320,
    "banned_token_ids": [248056, 248057],
}


def _load_qwen38_scoring_deps():
    from invariant_kernel.integrations.transformers.qwen3_8.attention import (
        _gdn_right_padded_lengths as _right_padded_lengths,
    )
    from invariant_kernel.integrations.transformers.qwen3_8.chunked_output import ScoringRequest
    from invariant_kernel.integrations.transformers.qwen3_8.row_metadata import prepare_rows

    return ScoringRequest, prepare_rows, _right_padded_lengths


def install_qwen38_output_policy(
    *,
    enabled: bool = True,
    chunk_size: int = DEFAULT_OUTPUT_CHUNK_SIZE,
):
    install_qwen_output_policy(
        model_prefix="Qwen3.8",
        attr_prefix="_qwen38",
        patch_marker_attr="_qwen38_output_policy",
        is_target_config=is_qwen38_flash_next_config,
        score_result_key="qwen38_scores",
        scoring_kwarg="_qwen38_scoring",
        load_scoring_deps=_load_qwen38_scoring_deps,
        enabled=enabled,
        chunk_size=chunk_size,
        expected_policy=_EXPECTED_QWEN38_POLICY,
        expected_policy_error_prefix="Qwen3.8 RL",
        prepare_error_prefix="Qwen3.8 RL output policy",
        check_sp_in_prepare=True,
        require_bf16_logits_in_prepare=True,
        patch_entropy=True,
    )
    install_qwen_output_policy(
        model_prefix="Qwen4-35B",
        attr_prefix="_qwen38",
        patch_marker_attr="_qwen4_35b_output_policy",
        is_target_config=is_qwen4_35b_config,
        score_result_key="qwen38_scores",
        scoring_kwarg="_qwen38_scoring",
        load_scoring_deps=_load_qwen38_scoring_deps,
        enabled=enabled,
        chunk_size=chunk_size,
        expected_policy=_EXPECTED_QWEN4_35B_POLICY,
        expected_policy_error_prefix="Qwen4-35B RL",
        prepare_error_prefix="Qwen4-35B RL output policy",
        check_sp_in_prepare=True,
        require_bf16_logits_in_prepare=True,
        patch_entropy=False,
    )


install_qwen4_output_policy = install_qwen38_output_policy
