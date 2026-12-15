# Copyright (c) 2026 ByteDance Ltd. and/or its affiliates
# SPDX-License-Identifier: MIT

"""Rollout sampling that training scoring reproduces, shared by the three models.

Training scores the selected token of ``log_softmax(FP32 logits / FP32 T)``,
which is what vLLM records as processed logprobs when no filter is active.

Two pieces keep that true:

- ``fp32_bits`` / ``as_fp32``: the per-row temperature reaches the scorer inside
  a dataclass forward kwarg, and FSDP2 ``cast_forward_inputs`` casts every
  floating tensor there to the BF16 parameter dtype (T = 0.7 arrived as
  0.69921875). FP32 values therefore travel as int32 bits.
- ``check_rollout_sampling``: top-k/top-p are not reproduced by training scoring
  (vLLM also switches its filter implementation with the batch size), raw or
  logits modes record another quantity, and a greedy rollout records
  untempered logprobs. Those settings fail at startup instead of Gate 1.
"""

from __future__ import annotations

from ..transformers._chunked_output_base import as_fp32, fp32_bits


def check_rollout_sampling(rollout, model: str) -> None:
    """Reject training-rollout settings whose recorded logprob training cannot score."""
    temperature = float(rollout.get("temperature", 1.0))
    top_k, top_p = int(rollout.get("top_k", -1)), float(rollout.get("top_p", 1.0))
    mode = rollout.get("logprobs_mode", "processed_logprobs")
    if temperature <= 0:
        raise RuntimeError(f"{model} invariant RL needs a rollout temperature > 0; greedy rollouts "
                           "record untempered logprobs")
    if top_p != 1 or top_k > 0:
        raise RuntimeError(f"{model} invariant RL does not support rollout top_p={top_p} / top_k={top_k}; "
                           "training scores the unfiltered tempered distribution (use top_p=1, top_k=-1)")
    if mode != "processed_logprobs":
        raise RuntimeError(f"{model} invariant RL requires rollout logprobs_mode='processed_logprobs', "
                           f"got {mode!r}")
