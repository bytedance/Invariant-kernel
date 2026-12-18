# Copyright (c) 2026 ByteDance Ltd. and/or its affiliates
# SPDX-License-Identifier: MIT

"""Bounded-memory Qwen3.5 HF scoring using the unchanged invariant providers.

This opt-in VeRL seam calls the LM-head module through its native FSDP boundary,
so a separately sharded head gathers its own Parameters before block scoring.
Decoder inputs/residuals remain dense/right-padded. On SM100/B200, selected-only
scoring routes through the shared fused chunked autograd path in
``_chunked_output_base`` using the 0-ULP SM100 LM-head projection, zero-read
sparse vocabulary masking, fused in-register FP32 IEEE-754 temperature division
(``kernels/common/logprob/{sm100_selected,softmax_backward}.py``), tail-absorbing
chunk scheduling, and the fast in-place 2-pass online VJP with FP32 ``addmm``
weight accumulation. Requested entropy / ``sum(p^2)`` stay on that path, computed
in the exp-sum pass (``kernels/common/logprob/sm100_selected_aux.py``), unless
``ScoringRequest.fused_aux_metrics`` is ``False``, which keeps the chunked route.
"""
from __future__ import annotations

import torch

from .._chunked_output_base import (
    FusedSelectedHeadSpec,
    VocabularyScoringRequest as ScoringRequest,
    install_chunked_output_hooks,
    make_chunked_head_forward,
    plan_head_chunks,
    score_hidden_rows_with_sm100_fastpath,
)
from .invariant_logprob import (
    _QWEN35_VOCAB_SIZE,
    _qwen35_entropy_from_logits,
    _qwen35_logprobs_from_logits,
)

_QWEN35_HEAD_HIDDEN_SIZE = 2048


def _qwen35_head_spec() -> FusedSelectedHeadSpec:
    from invariant_kernel.kernels.qwen35.linear_sm100 import (
        run_qwen35_sm100_linear_into,
    )

    return FusedSelectedHeadSpec(
        vocab_size=_QWEN35_VOCAB_SIZE,
        hidden_size=_QWEN35_HEAD_HIDDEN_SIZE,
        error_prefix="Qwen3.5",
        max_contiguous_4=True,
        linear_into=run_qwen35_sm100_linear_into,
    )


def _plan_head_chunks(
    rows: int,
    chunk_size: int,
    *,
    mode: str = "forward",
) -> list[tuple[int, int]]:
    return plan_head_chunks(rows, chunk_size, mode=mode, error_prefix="Qwen3.5")


def score_hidden_rows(hidden, weight, request: ScoringRequest, *, linear=None):
    from .modeling import _SharedLinear

    return score_hidden_rows_with_sm100_fastpath(
        hidden,
        weight,
        request,
        vocab_size=_QWEN35_VOCAB_SIZE,
        hidden_size=_QWEN35_HEAD_HIDDEN_SIZE,
        error_prefix="Qwen3.5",
        spec_fn=_qwen35_head_spec,
        default_linear=_head_linear,
        fastpath_linears=(_head_linear, _SharedLinear.apply),
        logprobs_fn=_qwen35_logprobs_from_logits,
        entropy_fn=_qwen35_entropy_from_logits,
        linear=linear,
        require_vocabulary_mask=True,
    )


def _head_linear(hidden_states, weight):
    """Score the head through the shared wrapper and Qwen3.5's own kernel.

    ``modeling._SharedLinear`` is the established provider for every Qwen3.5
    text linear, the head shape included, and this is the same forward behind
    the wrapper the three models share. The scoring path takes the weight
    directly rather than calling the module, so it must name the provider;
    otherwise it falls back to cuBLAS, whose kernel selection depends on the
    batch height.
    """
    from invariant_kernel.kernels.qwen35.linear import qwen35_bf16_linear_forward

    from ..controlled_linear import controlled_linear

    return controlled_linear(
        hidden_states,
        weight,
        qwen35_bf16_linear_forward,
        allow_cpu_reference=not hidden_states.is_cuda,
    )


_head_forward = make_chunked_head_forward(
    module_name=__name__,
    scoring_kwarg="_qwen35_scoring",
    dense_head_attr="_qwen35_dense_head_forward",
    linear_fn=_head_linear,
)


def install_chunked_output(model):
    # VeRL separately shards untied lm_head. Calling the module is mandatory:
    # direct access to lm_head.weight from the root would bypass its all-gather.
    install_chunked_output_hooks(
        model,
        error_prefix="Qwen3.5",
        scoring_kwarg="_qwen35_scoring",
        score_result_key="qwen35_scores",
        installed_attr="_qwen35_chunked_output_installed",
        dense_head_attr="_qwen35_dense_head_forward",
        head_forward_fn=_head_forward,
    )
