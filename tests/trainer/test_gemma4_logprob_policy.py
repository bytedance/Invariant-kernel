# Copyright (c) 2026 ByteDance Ltd. and/or its affiliates
# SPDX-License-Identifier: MIT

"""IT vocabulary-policy regression; device arithmetic has separate GPU evidence."""
import pytest
import torch

from invariant_kernel.integrations.transformers.gemma4 import invariant_logprob as adapter


def test_the_two_multimodal_placeholders_are_the_suppressed_set():
    # `<|image|>` and `<|video|>`. Rollout's selected log-probabilities behave as
    # if these carry no mass; normalizing over them here made the HF denominator
    # heavier and produced every differing token observed on this boundary.
    assert adapter._GEMMA4_SUPPRESSED_TOKEN_IDS == (258880, 258884)


@pytest.mark.parametrize("target", [7, 11, 4660])
def test_selected_logprob_and_gradient_follow_the_suppressed_distribution(monkeypatch, target):
    # Give the suppressed entries substantial probability so a regression that
    # normalizes over them cannot hide below an FP32 rounding threshold.
    values = torch.zeros((1, 262144), dtype=torch.float32)
    values[0, 258880] = 12.0
    values[0, 258884] = 11.0
    labels = torch.tensor([target])

    def reduction(logits, dim=-1, *, suppress_token_ids=()):
        x = logits.clone()
        if suppress_token_ids:
            x[..., list(suppress_token_ids)] = -float("inf")
        return torch.log_softmax(x, dim=dim)

    monkeypatch.setattr(adapter, "_load_shared_log_softmax", lambda: reduction)
    x = values.clone().requires_grad_()
    selected = adapter._InvariantSelectedLogprobs.apply(x, labels)
    expected = reduction(
        values, suppress_token_ids=adapter._GEMMA4_SUPPRESSED_TOKEN_IDS
    ).gather(1, labels[:, None]).squeeze(1)
    assert torch.equal(selected, expected)
    # The unsuppressed denominator is a different number, which is the bug this
    # test exists to catch.
    assert not torch.equal(selected, reduction(values).gather(1, labels[:, None]).squeeze(1))

    selected.sum().backward()
    masked = values.double()
    masked[0, list(adapter._GEMMA4_SUPPRESSED_TOKEN_IDS)] = -float("inf")
    expected_grad = -torch.softmax(masked, dim=-1)
    expected_grad[0, target] += 1.0
    torch.testing.assert_close(x.grad.double(), expected_grad, rtol=1e-4, atol=2e-7)
    # A suppressed entry has zero probability, so it takes no gradient.
    assert x.grad[0, 258880] == 0 and x.grad[0, 258884] == 0
